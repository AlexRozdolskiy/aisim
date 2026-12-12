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
}

impl EngineFactory {
    #[cfg(test)]
    pub(crate) fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Construct a factory for a built-in timing model.
    pub fn new(config: EngineConfig) -> Result<Self> {
        let config = config.into_runtime_config()?;
        let timing = config.built_in_timing_model()?;
        Ok(Self {
            config,
            timing,
            belady_oracle: None,
            g2: None,
            scheduler: None,
            tensor_parallel_size: None,
        })
    }

    /// Construct a factory with a process-local timing provider.
    pub fn with_timing_model(config: EngineConfig, timing: Arc<dyn TimingModel>) -> Result<Self> {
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
                    && self.config.launch.is_none(),
                "a custom scheduler owns its KV tiers and its pass launch; unset host_offload, \
                 kv_connector, launch and the Belady policy"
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
        GeneralizedMockerEngine::new_with_rank_factory(identity, dp_size, |rank_identity| {
            self.build_rank(rank_identity)
        })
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
