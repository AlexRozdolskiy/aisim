// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Factory for one logical mock engine.

use std::num::NonZeroU32;
use std::sync::Arc;

use anyhow::Result;

use crate::engine::belady::BeladyOracle;
use crate::engine::external_kv_connector::KvConnector;
use crate::engine::generalized::{EngineIdentity, GeneralizedMockerEngine, RankIdentity};
use crate::engine::host_offload::{G2Binding, SharedG2Pool};
use crate::engine::scheduler::{Scheduler, SchedulerBuilder, SchedulerRank, engine_seed_offset};
use crate::engine::{Backend, EngineConfig, TimingModel};

/// A single-rank or attention-DP engine.
pub type Engine = GeneralizedMockerEngine<SchedulerRank>;

impl Engine {
    /// The ranks' external KV connectors in DP-rank order; empty without
    /// `kv_connector`. The pass driver calls `start_load` on each before the
    /// modeled forward and `wait_for_save` after it.
    pub fn kv_connectors(&self) -> Vec<Arc<KvConnector>> {
        self.ranks()
            .filter_map(|rank| rank.kv_connector().cloned())
            .collect()
    }

    /// Whether vLLM would run this engine's KV connector steps in the engine
    /// process behind a committed batch: a connector, async scheduling and
    /// one rank in all, with the tensor-parallel size from
    /// [`EngineFactory::with_tensor_parallel_size`]. Such a step blocks the
    /// engine thread, so the scheduler admits a request that arrives during
    /// it in the next pass, and vLLM processes the previous pass's outputs
    /// only after it.
    pub fn kv_connector_runs_in_process(&self) -> bool {
        self.ranks()
            .any(SchedulerRank::kv_connector_runs_in_process)
    }
}

/// Constructs engines with one process-local timing provider.
///
/// The serializable engine configuration contains only a provider descriptor.
/// A Runner resolves external timing providers before constructing this
/// factory, which then shares the provider across all attention-DP ranks.
#[derive(Clone)]
pub struct EngineFactory {
    // Runtime-only value; the serializable replay descriptor retains the declaration.
    config: EngineConfig,
    timing: Arc<dyn TimingModel>,
    belady_oracle: Option<BeladyOracle>,
    g2: Option<G2Binding>,
    /// Replaces the backend's built-in scheduler on every rank.
    scheduler: Option<SchedulerBuilder>,
    tensor_parallel_size: Option<u32>,
    /// Physical headroom is checked against each actual request, not timing references.
    afd_request_kv_capacity: Option<usize>,
}

impl EngineFactory {
    #[cfg(test)]
    pub(crate) fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Limit individual requests without changing the pooled scheduler budget.
    pub(crate) fn with_afd_request_kv_capacity(mut self, capacity: usize) -> Self {
        if let Some(tokens) = &mut self.afd_request_kv_capacity {
            *tokens = (*tokens).min(capacity);
        }
        self
    }

    /// Construct a factory for a built-in timing model.
    pub fn new(config: EngineConfig) -> Result<Self> {
        let afd_request_kv_capacity = config.afd_request_kv_capacity()?;
        let config = config.into_runtime_config()?;
        let timing = config.built_in_timing_model()?;
        Ok(Self {
            config,
            timing,
            belady_oracle: None,
            g2: None,
            scheduler: None,
            tensor_parallel_size: None,
            afd_request_kv_capacity,
        })
    }

    /// Construct a factory with a process-local timing provider.
    pub fn with_timing_model(config: EngineConfig, timing: Arc<dyn TimingModel>) -> Result<Self> {
        let afd_request_kv_capacity = config.afd_request_kv_capacity()?;
        let config = config.into_runtime_config()?;
        if config.worker_type == crate::engine::WorkerType::Decode
            && config.enable_prefix_caching
            && crate::engine::GroupedPrefixRules::can_resume_before_transfer(
                &config.kv_cache_groups,
                config.prefix_match_unit,
                config.vllm_version.as_deref(),
                config.max_model_len,
            )
        {
            timing.validate_decode_prefill_timing()?;
        }
        Ok(Self {
            config,
            timing,
            belady_oracle: None,
            g2: None,
            scheduler: None,
            tensor_parallel_size: None,
            afd_request_kv_capacity,
        })
    }

    pub(crate) fn with_belady_oracle(mut self, oracle: BeladyOracle) -> Self {
        self.belady_oracle = Some(oracle);
        self
    }

    /// Bind cluster-shared G2 ranks to their deployment pool.
    pub(crate) fn with_g2_binding(mut self, binding: G2Binding) -> Self {
        self.g2 = Some(binding);
        self
    }

    /// Join ranks configured with `host_offload.scope = cluster_shared` to
    /// `pool`. `tensor_parallel_size` is part of the pool contract. Ranks with
    /// private or no G2 ignore the pool.
    pub fn with_shared_g2_pool(self, pool: &SharedG2Pool, tensor_parallel_size: u32) -> Self {
        self.with_g2_binding(G2Binding {
            registry: Arc::clone(&pool.0),
            tensor_parallel_size,
        })
    }

    /// Put the scheduler `build` returns behind every rank this factory
    /// builds, in place of the backend's own. `build` receives the rank's
    /// identity and this factory's timing provider. The scheduler owns its KV
    /// tiers and its pass launch: the configuration's `native_host_offload`,
    /// `kv_connector` and `launch` must be unset, and its KV cache fields are not read.
    /// It also owns pass timing: `speedup_ratio` must be 0 or 1 and
    /// `decode_speedup_ratio` must be 1 (unscaled).
    /// SGLang `frontend` stages run inside the SGLang scheduler, so `frontend`
    /// must be unset too.
    pub fn with_scheduler(
        self,
        build: impl Fn(RankIdentity, Arc<dyn TimingModel>) -> Result<Box<dyn Scheduler>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.with_scheduler_builder(Arc::new(build))
    }

    pub(crate) fn with_scheduler_builder(mut self, build: SchedulerBuilder) -> Self {
        self.scheduler = Some(build);
        self
    }

    /// State the tensor-parallel size of the engines this factory builds.
    /// Only a KV connector reads it, see
    /// [`Engine::kv_connector_runs_in_process`]; unset, the engines are taken
    /// to step their workers in worker processes.
    pub fn with_tensor_parallel_size(mut self, tensor_parallel_size: u32) -> Self {
        self.tensor_parallel_size = Some(tensor_parallel_size);
        self
    }

    pub(crate) fn reset_timing_evidence(&self) -> Result<()> {
        self.timing.reset_evidence()
    }

    /// Whether any rank built by this factory can produce internal deadlines.
    /// This is a configuration capability, not whether work is currently pending.
    pub(crate) fn can_have_internal_deadlines(&self) -> bool {
        // G3 also uses the native host-offload adapter and requires it during validation.
        // Frontend stages deliver parked requests to the scheduler inbox between passes.
        self.config.native_host_offload.is_some()
            || self.config.sglang.hicache.is_some()
            || self.config.frontend.is_some()
            || self.scheduler.is_some()
    }

    /// Whether ranks built by this factory can hold outputs past their pass
    /// (vLLM `launch`).
    pub(crate) fn can_hold_outputs(&self) -> bool {
        self.config.launch.is_some()
    }

    pub(crate) fn uses_sglang_host_loop(&self) -> bool {
        self.scheduler.is_none()
            && self.config.backend == Backend::Sglang
            && self.config.sglang.host_loop
    }

    /// Build one scheduler/KV/timing rank with an explicit identity.
    pub fn build_rank(&self, identity: RankIdentity) -> Result<SchedulerRank> {
        anyhow::ensure!(
            self.config.sglang.mamba_cache.is_none() || identity.dp_size.get() == 1,
            "sglang.mamba_cache currently requires dp_size=1"
        );
        if let Some(build) = &self.scheduler {
            anyhow::ensure!(
                self.config.speedup_ratio == 0.0 || self.config.speedup_ratio == 1.0,
                "a custom scheduler owns its pass timing; speedup_ratio must be 0 or 1 (unscaled)"
            );
            anyhow::ensure!(
                self.config.decode_speedup_ratio == 1.0,
                "a custom scheduler owns its pass timing; decode_speedup_ratio must be 1 (unscaled)"
            );
            anyhow::ensure!(
                self.config.frontend.is_none(),
                "frontend stages run inside the SGLang scheduler and do not reach a custom \
                 scheduler; unset frontend"
            );
            anyhow::ensure!(
                self.config.native_host_offload.is_none()
                    && self.config.kv_connector.is_none()
                    && self.belady_oracle.is_none()
                    && self.config.launch.is_none()
                    && self.config.attention_dp_balance.is_none(),
                "a custom scheduler owns its KV tiers and its pass launch; unset host_offload, \
                 kv_connector, launch, attention_dp_balance and the Belady policy"
            );
            return SchedulerRank::with_scheduler(
                identity,
                &self.config,
                Arc::clone(&self.timing),
                build(identity, Arc::clone(&self.timing))?,
            );
        }
        let seed_offset = engine_seed_offset(identity)?;
        let mut rank = SchedulerRank::new_with_g2(
            identity,
            &self.config,
            Arc::clone(&self.timing),
            seed_offset,
            self.g2.as_ref(),
        )?;
        rank.set_afd_request_kv_capacity(self.afd_request_kv_capacity, self.config.worker_type);
        if let Some(oracle) = &self.belady_oracle {
            rank.set_belady_oracle(oracle.clone());
        }
        if self
            .config
            .kv_connector_runs_in_process(self.tensor_parallel_size, identity.dp_size.get())
        {
            rank.set_kv_connector_in_process();
        }
        Ok(rank)
    }

    /// Build a single-rank or attention-DP logical engine.
    pub fn build(&self, identity: EngineIdentity, dp_size: NonZeroU32) -> Result<Engine> {
        anyhow::ensure!(
            self.config.sglang.mamba_cache.is_none() || dp_size.get() == 1,
            "sglang.mamba_cache currently requires dp_size=1"
        );
        Ok(GeneralizedMockerEngine::new_with_rank_factory(
            identity,
            dp_size,
            |rank_identity| self.build_rank(rank_identity),
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::TimingModelConfig;

    #[test]
    fn mamba_cache_dp_size_validation_covers_both_factory_entry_points() {
        for cache_enabled in [false, true] {
            let mut config: EngineConfig = serde_json::from_value(serde_json::json!({
                "backend": "sglang",
                "block_size": 64,
                "enable_prefix_caching": true
            }))
            .unwrap();
            if cache_enabled {
                config.sglang.mamba_cache = Some(crate::engine::SglangMambaCacheConfig {
                    prefill_checkpoint_interval: 64,
                    decode_checkpoint_interval: 256,
                    max_states: 16,
                });
            }
            let factory = EngineFactory::new(config).unwrap();
            for size in [1, 2] {
                let dp_size = NonZeroU32::new(size).unwrap();
                let identity = EngineIdentity::new(0);
                let engine = factory.build(identity, dp_size);
                if cache_enabled && size > 1 {
                    assert_eq!(
                        engine.err().unwrap().to_string(),
                        "sglang.mamba_cache currently requires dp_size=1"
                    );
                } else {
                    assert!(engine.is_ok());
                }
                for dp_rank in 0..size {
                    let rank = factory.build_rank(identity.rank(dp_rank, dp_size));
                    if cache_enabled && size > 1 {
                        assert_eq!(
                            rank.err().unwrap().to_string(),
                            "sglang.mamba_cache currently requires dp_size=1"
                        );
                    } else {
                        assert!(rank.is_ok());
                    }
                }
            }
        }
    }

    fn afd_declaration(window: Option<usize>) -> EngineConfig {
        serde_json::from_value(serde_json::json!({
            "backend": "sglang", "max_model_len": window,
            "afd": {
                "a_pool": {"system": "h200_sxm", "a_tp_size": 1, "n_a_nodes": 1, "batch_size_per_a_replica": 18},
                "f_pool": {"system": "h200_sxm", "f_moe_ep_size": 8, "n_f_nodes": 1},
                "gpus_per_node": 8, "num_microbatches": 3,
                "comm_overhead_factor": 1.0
            },
            "timing_model": {"type": "external", "provider": "afd", "config": {"isl": 16, "osl": 128}}
        })).unwrap()
    }

    #[test]
    fn afd_runtime_limit_does_not_replace_the_serialized_declaration() {
        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        // Only an absent window derives scheduler headroom. Explicit limits
        // and the serialized memory declaration survive saving and reloading.
        for window in [None, Some(144), Some(146), Some(2048)] {
            let declaration = afd_declaration(window);
            let saved = serde_json::to_value(&declaration).unwrap();
            let factory =
                EngineFactory::with_timing_model(declaration.clone(), Arc::clone(&timing)).unwrap();
            assert_eq!(factory.config.max_model_len, Some(window.unwrap_or(146)));
            assert_eq!(serde_json::to_value(&declaration).unwrap(), saved);
            let restored: EngineConfig = serde_json::from_value(saved.clone()).unwrap();
            assert_eq!(restored.max_model_len, window);
            let factory = EngineFactory::with_timing_model(restored, Arc::clone(&timing)).unwrap();
            assert_eq!(factory.config.max_model_len, Some(window.unwrap_or(146)));
            assert_eq!(serde_json::to_value(&declaration).unwrap(), saved);
        }
    }

    #[test]
    fn afd_derived_scheduler_window_preserves_workload_and_reserved_positions() {
        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        for (osl, worker_type, expected) in [
            (4, crate::engine::WorkerType::Aggregated, 23),
            (4, crate::engine::WorkerType::Prefill, 23),
            (7, crate::engine::WorkerType::Prefill, 23),
            (8, crate::engine::WorkerType::Prefill, 24),
            (4, crate::engine::WorkerType::Decode, 22),
            (128, crate::engine::WorkerType::Aggregated, 146),
            (128, crate::engine::WorkerType::Prefill, 144),
            (128, crate::engine::WorkerType::Decode, 146),
        ] {
            let mut declaration = afd_declaration(None);
            declaration.worker_type = worker_type;
            if let TimingModelConfig::External { config, .. } = &mut declaration.timing_model {
                config["osl"] = serde_json::json!(osl);
                // Legacy descriptors still encode isl+osl, without headroom.
                assert_eq!(EngineConfig::afd_workload_window(config).unwrap(), 16 + osl);
            }
            let factory =
                EngineFactory::with_timing_model(declaration, Arc::clone(&timing)).unwrap();
            assert_eq!(factory.config.max_model_len, Some(expected));
        }
    }

    #[test]
    fn afd_omitted_window_requires_physical_kv_headroom() {
        use crate::engine::generalized::SchedulerCommand;
        use crate::engine::{Command, Request, WorkerType};

        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        for (osl, worker_type, minimum) in [
            (4, WorkerType::Aggregated, 23),
            (4, WorkerType::Prefill, 23),
            (4, WorkerType::Decode, 22),
            (128, WorkerType::Aggregated, 146),
            // Prefill hands off after one output token; its admission floor
            // of isl+osl must not become a physical KV requirement.
            (128, WorkerType::Prefill, 23),
            (128, WorkerType::Decode, 146),
        ] {
            for capacity in [minimum - 1, minimum, minimum + 1] {
                let mut declaration = afd_declaration(None);
                declaration.worker_type = worker_type;
                declaration.block_size = 1;
                declaration.num_gpu_blocks = capacity;
                if let TimingModelConfig::External { config, .. } = &mut declaration.timing_model {
                    config["osl"] = serde_json::json!(osl);
                }
                let saved = serde_json::to_value(&declaration).unwrap();
                let factory =
                    EngineFactory::with_timing_model(declaration.clone(), Arc::clone(&timing))
                        .unwrap();
                let mut engine = factory
                    .build(EngineIdentity::new(0), NonZeroU32::MIN)
                    .unwrap();
                let request = Request {
                    request_id: uuid::Uuid::from_u128(1),
                    tokens: vec![1; 16],
                    max_output_tokens: osl,
                    output_token_ids: None,
                    session_id: None,
                    cache_salt: None,
                    images: Vec::new(),
                    kv_hint: None,
                };
                let result = engine
                    .apply_command_effects(SchedulerCommand::new(0, Command::Submit(request)), 0.0);
                // A plain submission to a decode rank is a fresh prompt. The
                // 22-position decode window of osl=4 admits fresh prompts
                // below 16 tokens, so SGLang rejects this one by itself.
                let over_context = worker_type == WorkerType::Decode && osl == 4;
                assert_eq!(result.is_ok(), over_context || capacity >= minimum);
                if let Err(error) = result {
                    assert!(
                        format!("{error:#}").contains("AFD KV capacity"),
                        "{error:#}"
                    );
                    assert!(engine.is_drained());
                }
                assert_eq!(serde_json::to_value(&declaration).unwrap(), saved);
            }
        }
    }

    #[test]
    fn afd_over_context_fresh_prompt_keeps_per_request_rejection() {
        use crate::engine::generalized::SchedulerCommand;
        use crate::engine::{Command, HandoffId, Request, WorkerType};

        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        // Reference lengths 16 and 128: the aggregated and decode windows are
        // 146 and the prefill window 144, so fresh prompts are limited to 139
        // and 137. A plain submission to a decode rank is a fresh prompt too.
        for (role, limit) in [
            (WorkerType::Aggregated, 140),
            (WorkerType::Prefill, 138),
            (WorkerType::Decode, 140),
        ] {
            let mut declaration = afd_declaration(None);
            declaration.worker_type = role;
            declaration.block_size = 1;
            declaration.num_gpu_blocks = 140;
            let factory =
                EngineFactory::with_timing_model(declaration, Arc::clone(&timing)).unwrap();
            let mut engine = factory
                .build(EngineIdentity::new(0), NonZeroU32::MIN)
                .unwrap();
            let command = |id: u128, prompt: usize| {
                let request = Request {
                    request_id: uuid::Uuid::from_u128(id),
                    tokens: vec![1; prompt],
                    max_output_tokens: 4,
                    output_token_ids: None,
                    session_id: None,
                    cache_salt: None,
                    images: Vec::new(),
                    kv_hint: None,
                };
                let command = if role == WorkerType::Prefill {
                    Command::SubmitHandoffPrefill {
                        handoff_id: HandoffId::new(uuid::Uuid::from_u128(id + 100)),
                        request,
                    }
                } else {
                    Command::Submit(request)
                };
                SchedulerCommand::new(0, command)
            };
            // Under the context limit the pool is genuinely too small.
            let error = engine
                .apply_command_effects(command(1, limit - 1), 0.0)
                .unwrap_err();
            assert!(format!("{error:#}").contains("AFD KV capacity 140 tokens"));
            assert!(engine.is_drained());
            // At and over the limit SGLang rejects the request by itself.
            for (id, prompt) in [(2, limit), (3, 200)] {
                engine
                    .apply_command_effects(command(id, prompt), 0.0)
                    .unwrap();
            }
            let pass = engine
                .execute_pass(0.0)
                .unwrap()
                .expect("rejections are reported by a pass");
            let done = engine.complete_pass(pass.pass_id, pass.end_ms).unwrap();
            let mut rejected: Vec<_> = done
                .effects
                .by_rank
                .into_iter()
                .flat_map(|rank| rank.effects.outputs)
                .filter(|output| output.rejected)
                .map(|output| output.request_id.as_u128())
                .collect();
            rejected.sort_unstable();
            assert_eq!(rejected, [2, 3], "{role:?}");
            assert!(engine.is_drained());
        }
    }

    #[test]
    fn afd_kv_headroom_uses_context_capped_output_and_keeps_rejections_atomic() {
        use crate::engine::generalized::SchedulerCommand;
        use crate::engine::{Command, HandoffId, Request, WorkerType};

        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        for (role, destination) in [
            (WorkerType::Aggregated, false),
            (WorkerType::Decode, false),
            (WorkerType::Prefill, false),
            (WorkerType::Aggregated, true),
            (WorkerType::Decode, true),
        ] {
            for capacity in [145, 146, 200] {
                for exact_output in [None, Some(4), Some(256)] {
                    let mut declaration = afd_declaration(None);
                    declaration.worker_type = role;
                    declaration.block_size = 1;
                    declaration.num_gpu_blocks = capacity;
                    declaration.sglang.num_reserved_decode_tokens = 0;
                    let factory =
                        EngineFactory::with_timing_model(declaration, Arc::clone(&timing)).unwrap();
                    let mut engine = factory
                        .build(EngineIdentity::new(0), NonZeroU32::MIN)
                        .unwrap();
                    let request = Request {
                        request_id: uuid::Uuid::from_u128(1),
                        tokens: vec![1; 16],
                        max_output_tokens: 256,
                        output_token_ids: exact_output.map(|n| vec![2; n]),
                        session_id: None,
                        cache_salt: None,
                        images: Vec::new(),
                        kv_hint: None,
                    };
                    let command = |request| {
                        if destination {
                            Command::ReserveDestination {
                                handoff_id: HandoffId::new(uuid::Uuid::from_u128(2)),
                                request,
                            }
                        } else if role == WorkerType::Prefill {
                            Command::SubmitHandoffPrefill {
                                handoff_id: HandoffId::new(uuid::Uuid::from_u128(2)),
                                request,
                            }
                        } else {
                            Command::Submit(request)
                        }
                    };
                    let result = engine.apply_command_effects(
                        SchedulerCommand::new(0, command(request.clone())),
                        0.0,
                    );
                    // A 146-position context caps this 16-token prompt at
                    // 128 outputs even when its maximum or plan is 256.
                    let required = if role == WorkerType::Prefill {
                        23
                    } else if exact_output == Some(4) {
                        22
                    } else {
                        146
                    };
                    assert_eq!(result.is_ok(), capacity >= required, "{result:?}");
                    if let Err(error) = result {
                        assert!(format!("{error:#}").contains("AFD KV capacity"));
                        assert!(engine.is_drained());
                        let mut retry = request;
                        retry.max_output_tokens = 4;
                        retry.output_token_ids = None;
                        engine
                            .apply_command_effects(SchedulerCommand::new(0, command(retry)), 0.0)
                            .expect("capacity rejection must not claim request or handoff IDs");
                    }
                }
            }
        }
    }

    #[rstest::rstest]
    fn afd_zero_output_destination_keeps_native_capacity_checks(
        #[values(
            crate::engine::WorkerType::Decode,
            crate::engine::WorkerType::Aggregated
        )]
        worker_type: crate::engine::WorkerType,
    ) {
        use crate::engine::generalized::SchedulerCommand;
        use crate::engine::{Command, HandoffId, Request};

        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        for exact_empty_plan in [false, true] {
            for reserve in [0, 1, 2] {
                for capacity in [15, 16, 17, 18] {
                    let mut declaration = afd_declaration(None);
                    declaration.worker_type = worker_type;
                    declaration.block_size = 1;
                    declaration.num_gpu_blocks = capacity;
                    declaration.sglang.num_reserved_decode_tokens = reserve;
                    let factory =
                        EngineFactory::with_timing_model(declaration, Arc::clone(&timing)).unwrap();
                    let mut engine = factory
                        .build(EngineIdentity::new(0), NonZeroU32::MIN)
                        .unwrap();
                    let handoff_id = HandoffId::new(uuid::Uuid::from_u128(2));
                    let request = Request {
                        request_id: uuid::Uuid::from_u128(1),
                        tokens: vec![1; 16],
                        max_output_tokens: if exact_empty_plan { 4 } else { 0 },
                        output_token_ids: exact_empty_plan.then(Vec::new),
                        session_id: None,
                        cache_salt: None,
                        images: Vec::new(),
                        kv_hint: None,
                    };
                    let result = engine.apply_command_effects(
                        SchedulerCommand::new(
                            0,
                            Command::ReserveDestination {
                                handoff_id,
                                request,
                            },
                        ),
                        0.0,
                    );
                    if capacity < 16 + reserve {
                        let error = result.unwrap_err();
                        // AFD validates the prompt; the backend still checks
                        // its configured reserve before taking ownership.
                        let expected = if capacity < 16 {
                            "AFD KV capacity"
                        } else {
                            "destination prompt"
                        };
                        assert!(format!("{error:#}").contains(expected), "{error:#}");
                    } else {
                        result.expect("zero output needs no generation headroom");
                        assert!(!engine.is_drained());
                        engine
                            .apply_command_effects(
                                SchedulerCommand::new(0, Command::CancelDestination { handoff_id }),
                                0.0,
                            )
                            .unwrap();
                    }
                    assert!(engine.is_drained());
                }
            }
        }
    }

    #[rstest::rstest]
    fn afd_zero_output_destination_enforces_per_replica_prompt_capacity(
        #[values(
            crate::engine::WorkerType::Decode,
            crate::engine::WorkerType::Aggregated
        )]
        worker_type: crate::engine::WorkerType,
        #[values(false, true)] exact_empty_plan: bool,
    ) {
        use crate::engine::generalized::SchedulerCommand;
        use crate::engine::{Command, HandoffId, Request};

        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        let mut declaration = afd_declaration(None);
        declaration.worker_type = worker_type;
        declaration.block_size = 1;
        declaration.num_gpu_blocks = 32;
        declaration.sglang.num_reserved_decode_tokens = 0;
        let factory = EngineFactory::with_timing_model(declaration, timing)
            .unwrap()
            .with_afd_request_kv_capacity(16);
        let mut engine = factory
            .build(EngineIdentity::new(0), NonZeroU32::MIN)
            .unwrap();
        let handoff_id = HandoffId::new(uuid::Uuid::from_u128(2));
        let mut request = Request {
            request_id: uuid::Uuid::from_u128(1),
            tokens: vec![1; 17],
            max_output_tokens: if exact_empty_plan { 4 } else { 0 },
            output_token_ids: exact_empty_plan.then(Vec::new),
            session_id: None,
            cache_salt: None,
            images: Vec::new(),
            kv_hint: None,
        };
        let reserve = |request| {
            SchedulerCommand::new(
                0,
                Command::ReserveDestination {
                    handoff_id,
                    request,
                },
            )
        };
        let error = engine
            .apply_command_effects(reserve(request.clone()), 0.0)
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("16 tokens cannot hold 17"),
            "{error:#}"
        );
        assert!(engine.is_drained());
        // Rejection must leave both IDs reusable; an exactly fitting prompt
        // requires no generation headroom and can still be cancelled cleanly.
        request.tokens.pop();
        engine.apply_command_effects(reserve(request), 0.0).unwrap();
        engine
            .apply_command_effects(
                SchedulerCommand::new(0, Command::CancelDestination { handoff_id }),
                0.0,
            )
            .unwrap();
        assert!(engine.is_drained());
    }

    #[rstest::rstest]
    fn afd_destination_uses_decode_headroom_and_rejection_allows_retry(
        #[values(
            crate::engine::WorkerType::Decode,
            crate::engine::WorkerType::Aggregated
        )]
        worker_type: crate::engine::WorkerType,
        #[values(false, true)] exact_output_plan: bool,
        #[values(21, 22, 23)] capacity: usize,
    ) {
        use crate::engine::generalized::SchedulerCommand;
        use crate::engine::{Command, CommandResult, HandoffId, Request};

        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        let mut declaration = afd_declaration(None);
        declaration.worker_type = worker_type;
        declaration.block_size = 1;
        declaration.num_gpu_blocks = capacity;
        declaration.sglang.num_reserved_decode_tokens = 4;
        let factory = EngineFactory::with_timing_model(declaration, timing).unwrap();
        let mut engine = factory
            .build(EngineIdentity::new(0), NonZeroU32::MIN)
            .unwrap();
        let handoff_id = HandoffId::new(uuid::Uuid::from_u128(2));
        let mut request = Request {
            request_id: uuid::Uuid::from_u128(1),
            tokens: vec![1; 16],
            max_output_tokens: if exact_output_plan { 128 } else { 4 },
            output_token_ids: exact_output_plan.then(|| vec![2, 3, 4, 5]),
            session_id: None,
            cache_salt: None,
            images: Vec::new(),
            kv_hint: None,
        };
        let reserve = |request| {
            SchedulerCommand::new(
                0,
                Command::ReserveDestination {
                    handoff_id,
                    request,
                },
            )
        };
        let result = engine.apply_command_effects(reserve(request.clone()), 0.0);
        // Transferred KV skips prefill: 16 prompt + 4 output + 2 decode
        // positions need 22 tokens, even when the rank can also prefill.
        // The prefill floor (16 + 7 = 23) applies only to fresh submissions.
        if capacity == 21 {
            let error = result.unwrap_err();
            assert!(
                format!("{error:#}").contains("21 tokens cannot hold 22"),
                "{error:#}"
            );
            assert!(engine.is_drained());
            // Reuse the rejected request and handoff IDs with a fitting prompt.
            request.tokens.pop();
            engine
                .apply_command_effects(reserve(request.clone()), 0.0)
                .unwrap();
        } else {
            assert!(matches!(
                result.unwrap().by_rank[0].effects.result,
                CommandResult::DestinationAccepted { request_id } if request_id == request.request_id
            ));
        }
        engine
            .apply_command_effects(
                SchedulerCommand::new(0, Command::ActivateDestination { handoff_id }),
                0.0,
            )
            .unwrap();
        let mut now_ms = 0.0;
        let mut tokens = Vec::new();
        let mut completed = 0;
        for _ in 0..8 {
            if engine.is_drained() {
                break;
            }
            let pass = engine
                .execute_pass(now_ms)
                .unwrap()
                .expect("activated destination must progress");
            now_ms = pass.end_ms;
            let done = engine.complete_pass(pass.pass_id, now_ms).unwrap();
            for output in done
                .effects
                .by_rank
                .into_iter()
                .flat_map(|rank| rank.effects.outputs)
            {
                assert_eq!(output.request_id, request.request_id);
                completed += usize::from(output.completed);
                tokens.extend(output.token_id);
            }
        }
        assert!(engine.is_drained());
        assert_eq!(completed, 1);
        assert_eq!(tokens.len(), 4);
        if exact_output_plan {
            assert_eq!(tokens, [2, 3, 4, 5]);
        }
    }

    #[test]
    fn afd_kv_headroom_uses_actual_requests_and_rejection_allows_retry() {
        use crate::engine::generalized::SchedulerCommand;
        use crate::engine::{Command, Request};

        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        for provider in ["afd", "aic-afd"] {
            let mut declaration = afd_declaration(None);
            declaration.block_size = 1;
            declaration.num_gpu_blocks = 144;
            if let TimingModelConfig::External { provider: name, .. } =
                &mut declaration.timing_model
            {
                *name = provider.into();
            }
            let factory =
                EngineFactory::with_timing_model(declaration, Arc::clone(&timing)).unwrap();
            let mut engine = factory
                .build(EngineIdentity::new(0), NonZeroU32::MIN)
                .unwrap();
            let mut request = Request {
                request_id: uuid::Uuid::from_u128(1),
                tokens: vec![1; 16],
                max_output_tokens: 128,
                output_token_ids: None,
                session_id: None,
                cache_salt: None,
                images: Vec::new(),
                kv_hint: None,
            };
            let error = engine
                .apply_command_effects(
                    SchedulerCommand::new(0, Command::Submit(request.clone())),
                    0.0,
                )
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("144 tokens cannot hold 146"),
                "{error:#}"
            );
            assert!(engine.is_drained());
            // The same ID can be retried. An exact output plan overrides the
            // maximum, just as it does in the scheduler and replay contracts.
            request.output_token_ids = Some(vec![2, 3, 4, 5]);
            engine
                .apply_command_effects(SchedulerCommand::new(0, Command::Submit(request)), 0.0)
                .unwrap();
            let mut now_ms = 0.0;
            let mut tokens = Vec::new();
            for _ in 0..16 {
                if engine.is_drained() {
                    break;
                }
                let pass = engine
                    .execute_pass(now_ms)
                    .unwrap()
                    .expect("request must progress");
                now_ms = pass.end_ms;
                let done = engine.complete_pass(pass.pass_id, now_ms).unwrap();
                tokens.extend(done.effects.by_rank.into_iter().flat_map(|rank| {
                    rank.effects
                        .outputs
                        .into_iter()
                        .filter_map(|output| output.token_id)
                }));
            }
            assert!(engine.is_drained());
            assert_eq!(tokens, [2, 3, 4, 5]);
        }
    }

    #[test]
    fn afd_kv_headroom_rejects_handoffs_without_claiming_the_request() {
        use crate::engine::generalized::SchedulerCommand;
        use crate::engine::{Command, HandoffId, Request, WorkerType};

        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        for (role, capacity) in [(WorkerType::Prefill, 22), (WorkerType::Decode, 21)] {
            let mut declaration = afd_declaration(None);
            declaration.worker_type = role;
            declaration.block_size = 1;
            declaration.num_gpu_blocks = capacity;
            // The destination's separately configured reservation must fit
            // this small pool as well as the request's scheduler headroom.
            declaration.sglang.num_reserved_decode_tokens = 4;
            let factory =
                EngineFactory::with_timing_model(declaration, Arc::clone(&timing)).unwrap();
            let mut engine = factory
                .build(EngineIdentity::new(0), NonZeroU32::MIN)
                .unwrap();
            let request_id = uuid::Uuid::from_u128(1);
            let handoff_id = HandoffId::new(uuid::Uuid::from_u128(2));
            for input in [16, 15] {
                let request = Request {
                    request_id,
                    tokens: vec![1; input],
                    max_output_tokens: 4,
                    output_token_ids: None,
                    session_id: None,
                    cache_salt: None,
                    images: Vec::new(),
                    kv_hint: None,
                };
                let command = if role == WorkerType::Prefill {
                    Command::SubmitHandoffPrefill {
                        handoff_id,
                        request,
                    }
                } else {
                    Command::ReserveDestination {
                        handoff_id,
                        request,
                    }
                };
                let result = engine.apply_command_effects(SchedulerCommand::new(0, command), 0.0);
                if input == 16 {
                    let error = result.unwrap_err();
                    assert!(
                        format!("{error:#}").contains("AFD KV capacity"),
                        "{error:#}"
                    );
                    assert!(engine.is_drained());
                } else {
                    result
                        .expect("rejected request and handoff IDs must remain available for retry");
                }
            }
        }
    }

    #[test]
    fn legacy_afd_provider_preserves_the_runtime_window_and_explicit_limits() {
        let timing = EngineConfig::default().built_in_timing_model().unwrap();
        for window in [None, Some(144), Some(2048)] {
            let mut saved = serde_json::to_value(afd_declaration(window)).unwrap();
            saved["timing_model"]["provider"] = serde_json::json!("aic-afd");
            let restored: EngineConfig = serde_json::from_value(saved).unwrap();
            assert_eq!(restored.max_model_len, window);
            assert_eq!(
                serde_json::to_value(&restored).unwrap()["timing_model"]["provider"],
                "afd"
            );
            let factory = EngineFactory::with_timing_model(restored, Arc::clone(&timing)).unwrap();
            assert_eq!(factory.config.max_model_len, Some(window.unwrap_or(146)));
        }
        // Process-local callers may still construct the legacy name directly.
        let mut config = afd_declaration(None);
        if let TimingModelConfig::External { provider, .. } = &mut config.timing_model {
            *provider = "aic-afd".into();
        }
        assert_eq!(
            EngineFactory::with_timing_model(config, timing)
                .unwrap()
                .config
                .max_model_len,
            Some(146)
        );
    }

    #[test]
    fn afd_runtime_limit_rejects_invalid_workload_windows() {
        for workload in [
            serde_json::json!({"isl": 0, "osl": 128}),
            serde_json::json!({"isl": 16, "osl": 0}),
            serde_json::json!({"isl": 16}),
            serde_json::json!({"isl": -1, "osl": 128}),
            serde_json::json!({"isl": u64::from(u32::MAX) + 1, "osl": 128}),
        ] {
            let mut declaration = afd_declaration(None);
            declaration.timing_model = TimingModelConfig::External {
                provider: "afd".into(),
                config: workload,
            };
            let timing = EngineConfig::default().built_in_timing_model().unwrap();
            assert!(EngineFactory::with_timing_model(declaration, timing).is_err());
        }
    }

    #[test]
    fn kv_connector_ranks_connect_to_their_own_endpoints() {
        use std::io::{BufRead, BufReader, Write};
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let config = |endpoint: &str| EngineConfig {
            kv_connector: Some(crate::engine::KvConnectorConfig {
                endpoint: dir.path().join(endpoint).to_str().unwrap().into(),
                timeout_ms: 30_000,
            }),
            ..EngineConfig::default()
        };
        let build = |endpoint: &str, dp_size: u32| {
            EngineFactory::new(config(endpoint))
                .unwrap()
                .build(EngineIdentity::new(3), NonZeroU32::new(dp_size).unwrap())
                .map_err(|error| format!("{error:#}"))
        };
        // Each rank's worker accepts its own socket and answers the hello.
        let workers = ["3-0.sock", "3-1.sock", "solo.sock"].map(|name| {
            let listener = UnixListener::bind(dir.path().join(name));
            std::thread::spawn(move || {
                let (mut stream, _) = listener.unwrap().accept().unwrap();
                BufReader::new(&stream)
                    .read_line(&mut String::new())
                    .unwrap();
                stream.write_all(b"{\"ok\":true,\"v\":1}\n").unwrap();
            })
        });

        let engine = build("{worker}-{dp_rank}.sock", 2).unwrap();
        assert_eq!(engine.kv_connectors().len(), 2);
        assert!(!engine.kv_connector_runs_in_process());
        // One rank in all, as the driver states it: the step runs in process.
        let solo = EngineFactory::new(config("solo.sock"))
            .unwrap()
            .with_tensor_parallel_size(1)
            .build(EngineIdentity::new(3), NonZeroU32::MIN)
            .unwrap();
        assert!(solo.kv_connector_runs_in_process());
        workers
            .into_iter()
            .for_each(|worker| worker.join().unwrap());
        let shared = build("{worker}.sock", 2).err().unwrap();
        assert!(shared.contains("needs {dp_rank}"), "{shared}");
        // A rank without its worker does not run without a connector.
        assert!(build("absent.sock", 1).is_err());
    }

    #[test]
    fn composed_ranks_auto_wire_and_validate_attention_dp_balance() {
        let balance = crate::engine::AttentionDpBalanceConfig {
            timeout_iters: 50,
            batching_wait_iters: 0,
        };
        let config = |attention_dp_balance| EngineConfig {
            backend: crate::engine::Backend::Trtllm,
            attention_dp_balance,
            ..EngineConfig::default()
        };
        let dp_size = NonZeroU32::new(2).unwrap();
        let identity = EngineIdentity::new(0);
        let factory = EngineFactory::new(config(Some(balance))).unwrap();
        let engine = Engine::new_with_rank_factory(identity, dp_size, |rank_identity| {
            factory.build_rank(rank_identity)
        })
        .unwrap();
        assert!(engine.has_attention_dp_balance());

        let unbalanced = EngineFactory::new(config(None)).unwrap();
        let error = Engine::new_with_rank_factory(identity, dp_size, |rank_identity| {
            if rank_identity.dp_rank == 0 {
                factory.build_rank(rank_identity)
            } else {
                unbalanced.build_rank(rank_identity)
            }
        })
        .err()
        .unwrap();
        assert!(
            error
                .to_string()
                .contains("all attention-DP ranks must agree on attention_dp_balance"),
            "{error:#}"
        );
    }

    #[test]
    fn custom_scheduler_rejects_attention_dp_balance() {
        let config = EngineConfig {
            backend: crate::engine::Backend::Trtllm,
            attention_dp_balance: Some(crate::engine::AttentionDpBalanceConfig {
                timeout_iters: 50,
                batching_wait_iters: 0,
            }),
            ..EngineConfig::default()
        };
        let error = EngineFactory::new(config)
            .unwrap()
            .with_scheduler(|_, _| {
                unreachable!("validation must reject the custom scheduler first")
            })
            .build(EngineIdentity::new(0), NonZeroU32::MIN)
            .err()
            .unwrap();
        let error = format!("{error:#}");
        assert!(error.contains("attention_dp_balance"), "{error}");
    }

    #[test]
    fn ordinary_runtime_keeps_an_undeclared_limit_unbounded() {
        let factory = EngineFactory::new(EngineConfig::default()).unwrap();
        assert_eq!(factory.config.max_model_len, None);
    }

    #[test]
    fn trtllm_forced_draws_follow_group_forwards_and_generation_slots() {
        use crate::engine::generalized::SchedulerCommand;
        use crate::engine::{Command, Request};

        let config: EngineConfig = serde_json::from_value(serde_json::json!({
            "backend": "trtllm",
            "num_gpu_blocks": 64,
            "block_size": 16,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 512,
            "enable_prefix_caching": false,
            "async_scheduling": false,
            "aic_nextn": 3,
            "aic_nextn_accept_rates": "1,0.6,0",
            "nextn_acceptance_sampling": "trtllm_forced",
        }))
        .unwrap();
        // Output counts by request ID, from the one-based counter and slot
        // formula. IDs enter out of order, a context row joins the second
        // pass, and rank 1 goes from idle to active on the third pass.
        let passes: [(&[(u32, u128)], [usize; 5]); 6] = [
            (&[(0, 1), (0, 0)], [1, 1, 0, 0, 0]),
            (&[(0, 2)], [2, 2, 1, 0, 0]),
            (&[(1, 4), (1, 3)], [3, 2, 3, 1, 1]),
            (&[], [3, 3, 3, 3, 3]),
            (&[], [0, 1, 2, 3, 3]),
            (&[], [0, 0, 0, 2, 2]),
        ];
        let factory = EngineFactory::new(config).unwrap();
        for dp_size in [1, 2] {
            let mut engine = factory
                .build(EngineIdentity::new(0), NonZeroU32::new(dp_size).unwrap())
                .unwrap();
            let mut now_ms = 0.0;
            for (arrivals, mut expected) in passes {
                if dp_size == 1 {
                    expected[3..].fill(0);
                }
                if expected == [0; 5] {
                    break;
                }
                for &(rank, id) in arrivals.iter().filter(|(rank, _)| *rank < dp_size) {
                    let request = Request {
                        cache_salt: None,
                        request_id: uuid::Uuid::from_u128(id),
                        tokens: vec![id as u32; 32],
                        max_output_tokens: 9,
                        output_token_ids: None,
                        session_id: None,
                        images: Vec::new(),
                        kv_hint: None,
                    };
                    engine
                        .apply_command_effects(
                            SchedulerCommand::new(rank, Command::Submit(request)),
                            now_ms,
                        )
                        .unwrap();
                }
                let started = engine.execute_pass(now_ms).unwrap().unwrap();
                now_ms = started.end_ms;
                let completed = engine.complete_pass(started.pass_id, now_ms).unwrap();
                let mut counts = [0; 5];
                for output in completed
                    .effects
                    .by_rank
                    .into_iter()
                    .flat_map(|rank| rank.effects.outputs)
                {
                    counts[output.request_id.as_u128() as usize] +=
                        usize::from(output.token_id.is_some());
                }
                assert_eq!(counts, expected, "DP{dp_size} at {now_ms} ms");
            }
            assert!(engine.execute_pass(now_ms).unwrap().is_none());
        }
    }

    #[test]
    fn trtllm_forced_empty_overlap_retry_does_not_advance_group_forwards() {
        use crate::engine::generalized::{SameTimestampRetry, SchedulerCommand};
        use crate::engine::{Command, Request};

        let config: EngineConfig = serde_json::from_value(serde_json::json!({
            "backend": "trtllm",
            "num_gpu_blocks": 4,
            "block_size": 16,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 512,
            "enable_prefix_caching": false,
            "aic_nextn": 3,
            "aic_nextn_accept_rates": "1,0.6,0",
            "nextn_acceptance_sampling": "trtllm_forced",
        }))
        .unwrap();
        let factory = EngineFactory::new(config).unwrap();
        let mut engine = factory
            .build(EngineIdentity::new(0), NonZeroU32::MIN)
            .unwrap();
        let request = |id, max_output_tokens| Request {
            cache_salt: None,
            request_id: uuid::Uuid::from_u128(id),
            tokens: vec![id as u32; 32],
            max_output_tokens,
            output_token_ids: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        };
        let mut now_ms = 0.0;
        engine
            .apply_command_effects(
                SchedulerCommand::new(0, Command::Submit(request(0, 1))),
                now_ms,
            )
            .unwrap();
        let first = engine.execute_pass(now_ms).unwrap().unwrap();
        engine
            .apply_command_effects(
                SchedulerCommand::new(0, Command::Submit(request(1, 9))),
                now_ms,
            )
            .unwrap();
        now_ms = first.end_ms;
        engine.complete_pass(first.pass_id, now_ms).unwrap();

        let step = |engine: &mut Engine, now_ms: &mut f64| {
            let started = engine.execute_pass(*now_ms).unwrap().unwrap();
            *now_ms = started.end_ms;
            let done = engine.complete_pass(started.pass_id, *now_ms).unwrap();
            let tokens = done.effects.by_rank[0]
                .effects
                .outputs
                .iter()
                .filter(|output| output.token_id.is_some())
                .count();
            (started, tokens)
        };

        // With default TRT-LLM overlap scheduling, request 0's blocks remain
        // held until this empty retry pass processes the previous batch.
        let retry_start = now_ms;
        let (retry, retry_tokens) = step(&mut engine, &mut now_ms);
        assert_eq!(retry.same_timestamp_retry, SameTimestampRetry::Retry);
        assert_eq!(retry.end_ms, retry_start);
        assert_eq!(retry_tokens, 0);

        // Forward 2 prefills request 1; forward 3 draws slot 0 at counter 3 (2
        // tokens), whereas advancing on the empty retry would draw counter 4 (3).
        assert_eq!(step(&mut engine, &mut now_ms).1, 1);
        assert_eq!(step(&mut engine, &mut now_ms).1, 2);
    }
}
