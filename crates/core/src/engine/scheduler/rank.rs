// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
// SPDX-License-Identifier: Apache-2.0
// Hybrid checkpoint contract adapted and modified from SGLang (Apache-2.0).
// Copyright 2023-2026 SGLang Team.
// Source: https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/runtime_context.py
// See THIRD_PARTY_NOTICES.md for the complete source list and modification scope.
// Modified behavioral adaptation of SGLang v0.5.22; see THIRD_PARTY_NOTICES.md.
// Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d

//! Thin neutral contract adapter over the mechanically moved scheduler cores.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use uuid::Uuid;

use crate::engine::common::perf_model::PerfModel;
use crate::engine::common::protocols::{
    DirectRequest, EngineType, KvTransferTimingMode, MockEngineArgs,
    PreemptionMode as CorePreemptionMode, SglangArgs, WorkerType as CoreWorkerType,
};
use crate::engine::external_kv_connector::KvConnector;
use crate::engine::generalized::{
    AttentionDpBalanceRankStatus, CommandContext, RankEngine, RankIdentity, RankPass, ScheduledPass,
};
use crate::engine::host_offload::{G2Binding, HostTierHandle};
use crate::engine::{
    Admission, AttentionDpBalanceConfig, Backend, Command, CommandEffects, CommandResult,
    EngineConfig, ForwardPassMetrics, HandoffId, HostOffloadObserver, IterationMs, KvHintSource,
    LifecycleEvent, Metrics, Output, PassCompletionEffects, PassStartEffects, PendingPass,
    PreemptionMode, RankWork, Request, TimingModel, TransferTimingMode, WorkerType,
    predict_group_iteration_ms,
};

use super::{
    EngineCore, EnginePassResult, KvEventVisibility, MockerMetrics, Scheduler,
    SchedulerCommand as CoreCommand, SchedulerCommandEffects as CoreCommandEffects,
    SchedulerCommandResult as CoreCommandResult, SchedulerLifecycleEvent as CoreLifecycle,
    SglangCore, VllmCore,
};

pub fn engine_seed_offset(identity: RankIdentity) -> Result<u64> {
    identity
        .worker_id
        .checked_mul(u64::from(identity.dp_size.get()))
        .and_then(|base| base.checked_add(u64::from(identity.dp_rank)))
        .ok_or_else(|| anyhow!("native mock-engine seed offset overflow"))
}

#[derive(Clone, Copy)]
pub(crate) struct RankForwardBatch {
    pub(crate) prefill: bool,
    pub(crate) decode: bool,
    pub(crate) duration_ms: f64,
}

impl RankForwardBatch {
    fn for_work(prefill: bool, decode: bool) -> Option<Self> {
        (prefill || decode).then_some(Self {
            prefill,
            decode,
            duration_ms: 0.0,
        })
    }
}

/// One preserved vLLM/SGLang scheduler rank behind the neutral contract.
pub struct SchedulerRank {
    core: EngineCore,
    handoff_requests: HashMap<HandoffId, Uuid>,
    /// `handoff_requests` by request: a finished or cancelled request drops
    /// its handoffs by key, without a scan of every tracked handoff. Boxed
    /// so that `SchedulerRank` keeps its size.
    #[allow(clippy::box_collection)]
    request_handoffs: Box<HashMap<Uuid, Vec<HandoffId>>>,
    /// The timing provider every rank of the logical engine shares.
    timing: Arc<dyn TimingModel>,
    dp_rank: u32,
    /// Whether a group pass may be priced as one iteration: only while the
    /// decode speedup is 1, so the shared duration takes one speedup. With
    /// another decode speedup, every rank keeps its own phase pricing.
    group_pricing: bool,
    phase_priced_forward_ns: u128,
    tracks_attention_dp_wait: bool,
    /// When the scheduled pass started, until it is resolved.
    scheduled_at_ms: Option<f64>,
    capture_forward_batches: bool,
    forward_batch: Option<RankForwardBatch>,
    /// Steps between the prefill cadence steps of an attention-DP group.
    prefill_schedule_interval: usize,
    /// Whether the prepared group step defers new prefills.
    throttle_prefills: bool,
    attention_dp_balance: Option<AttentionDpBalanceConfig>,
    /// vLLM `launch`: outputs the engine loop has not returned yet.
    held_outputs: Option<HeldOutputs>,
    afd_request_kv_capacity: Option<(usize, WorkerType)>,
}

/// vLLM's engine loop returns a pass's outputs only after it launches the
/// next pass (`launch`), which may be after the pass ends.
#[derive(Default)]
struct HeldOutputs {
    /// The latest pass's end and outputs, until the next pass is formed.
    latest: Option<(f64, Vec<Output>)>,
    /// Outputs by the time the engine loop returns them, in pass order.
    returned: VecDeque<(f64, Vec<Output>)>,
}

impl HeldOutputs {
    /// Drop a cancelled request's outputs; true when any was held.
    fn discard(&mut self, request_id: Uuid) -> bool {
        let mut dropped = false;
        for (_, outputs) in self.latest.iter_mut().chain(self.returned.iter_mut()) {
            let before = outputs.len();
            outputs.retain(|output| output.request_id != request_id);
            dropped |= outputs.len() != before;
        }
        self.latest.take_if(|(_, outputs)| outputs.is_empty());
        self.returned.retain(|(_, outputs)| !outputs.is_empty());
        dropped
    }

    fn is_empty(&self) -> bool {
        self.latest.is_none() && self.returned.is_empty()
    }
}

impl SchedulerRank {
    pub(crate) fn set_afd_request_kv_capacity(
        &mut self,
        capacity: Option<usize>,
        worker_type: WorkerType,
    ) {
        self.afd_request_kv_capacity = capacity.map(|tokens| (tokens, worker_type));
    }

    pub(crate) fn enable_forward_batch_telemetry(&mut self) {
        self.capture_forward_batches = true;
    }

    pub(crate) fn take_forward_batch(&mut self) -> Option<RankForwardBatch> {
        self.forward_batch.take()
    }

    /// vLLM `launch`: whether the engine loop launches another pass now, so
    /// that the outputs it has not returned wait for that launch.
    fn launches_next_pass(&self) -> bool {
        self.core.is_ready() && !self.core.waiting_for_external_command()
    }

    pub(crate) fn set_belady_oracle(&mut self, oracle: crate::engine::belady::BeladyOracle) {
        match &mut self.core {
            EngineCore::Vllm(core) => core.set_belady_oracle(oracle),
            EngineCore::Custom(_) => {}
            EngineCore::Sglang(core) => core.set_belady_oracle(oracle),
        }
    }

    pub(crate) fn set_g3_offload(
        &mut self,
        registry: crate::engine::g3_offload::SharedG3Tier,
        node: usize,
    ) {
        self.core.set_g3_offload(registry, node);
    }

    /// Pull hinted prefixes from peer ranks' G2. Returns this rank's own G2,
    /// or `None` for an engine without KVCR. A G2 block holds the KV of one
    /// of the rank's `gpus_per_rank` GPUs.
    pub(crate) fn set_kvcr(
        &mut self,
        registry: crate::engine::kvcr::SharedKvcrRegistry,
        rank: KvHintSource,
        gpus_per_rank: usize,
    ) -> Option<anyhow::Result<HostTierHandle>> {
        self.core.set_kvcr(registry, rank, gpus_per_rank)
    }

    pub(crate) fn set_host_offload_observer(&mut self, observer: Arc<dyn HostOffloadObserver>) {
        self.core.set_host_offload_observer(observer);
    }

    pub(crate) fn kv_connector(&self) -> Option<&Arc<KvConnector>> {
        match &self.core {
            EngineCore::Vllm(core) => core.kv_connector(),
            EngineCore::Sglang(_) | EngineCore::Custom(_) => None,
        }
    }

    pub(crate) fn set_kv_connector_in_process(&mut self) {
        if let EngineCore::Vllm(core) = &mut self.core {
            core.set_kv_connector_in_process();
        }
    }

    pub(crate) fn kv_connector_runs_in_process(&self) -> bool {
        match &self.core {
            EngineCore::Vllm(core) => core.kv_connector_runs_in_process(),
            EngineCore::Sglang(_) | EngineCore::Custom(_) => false,
        }
    }

    /// The tokens and requests the rank holds as a P/D decode rank, when its
    /// scheduler reports them.
    pub fn decode_load(&self) -> Option<(usize, usize)> {
        match &self.core {
            EngineCore::Sglang(core) => Some(core.decode_load()),
            EngineCore::Custom(scheduler) => scheduler.decode_load(),
            EngineCore::Vllm(_) => None,
        }
    }

    pub(crate) fn try_for_each_running_request(
        &self,
        visit: impl FnMut(&Uuid) -> Option<()>,
    ) -> Option<()> {
        match &self.core {
            EngineCore::Vllm(core) => core.running_request_ids().iter().try_for_each(visit),
            EngineCore::Sglang(core) => core.running_request_ids().try_for_each(visit),
            EngineCore::Custom(_) => None,
        }
    }

    pub(crate) fn sampled_prompt_tokens(&self) -> u64 {
        match &self.core {
            EngineCore::Vllm(core) => core.sampled_prompt_tokens,
            EngineCore::Sglang(_) | EngineCore::Custom(_) => 0,
        }
    }

    /// Per-rank G2 only. Shared G2 is observed through its deployment registry.
    pub(crate) fn per_rank_host_cache_metrics(&self) -> Option<crate::engine::HostCacheMetrics> {
        match &self.core {
            EngineCore::Vllm(core) => Scheduler::per_rank_host_cache_metrics(core),
            EngineCore::Custom(core) => core.per_rank_host_cache_metrics(),
            EngineCore::Sglang(core) => core.host_cache_metrics(),
        }
    }

    /// Construct a low-level rank with an already resolved timing model.
    ///
    /// AFD is unsupported through this constructor or [`RankEngine::new`].
    /// Use [`crate::engine::EngineFactory::build_rank`] for AFD so the factory
    /// resolves the scheduler window and installs per-request KV capacity checks.
    pub fn new_with_timing_model(
        identity: RankIdentity,
        config: &EngineConfig,
        timing: Arc<dyn TimingModel>,
        seed_offset: u64,
    ) -> Result<Self> {
        Self::new_with_g2(identity, config, timing, seed_offset, None)
    }

    /// `g2` binds a cluster-shared G2 configuration to its deployment pool.
    pub(crate) fn new_with_g2(
        identity: RankIdentity,
        config: &EngineConfig,
        timing: Arc<dyn TimingModel>,
        seed_offset: u64,
        g2: Option<&G2Binding>,
    ) -> Result<Self> {
        config.validate()?;
        ensure!(
            config.g3_offload.is_none(),
            "g3_offload is Replay-owned; construct it through ReplaySpec"
        );
        ensure!(
            config.kvcr.is_none(),
            "kvcr is Replay-owned; construct it through ReplaySpec"
        );
        let mut args = core_args(config, Arc::clone(&timing));
        if config.backend == Backend::Sglang {
            normalize_sglang_attention_dp(&mut args, identity.dp_size.get())?;
        }
        let capture_kv_events = config.emit_kv_events;
        let prefill_schedule_interval = args.prefill_schedule_interval;
        let mut core = match config.backend {
            Backend::Vllm | Backend::Trtllm => EngineCore::Vllm(VllmCore::new_with_worker_rank(
                args,
                identity.worker_id,
                identity.dp_rank,
                seed_offset,
                capture_kv_events,
                g2,
            )?),
            Backend::Sglang => EngineCore::Sglang(SglangCore::new_with_worker_rank(
                args,
                identity.worker_id,
                identity.dp_rank,
                seed_offset,
                capture_kv_events,
            )),
        };
        if let (Some(connector), EngineCore::Vllm(core)) = (&config.kv_connector, &mut core) {
            ensure!(
                identity.dp_size.get() == 1 || connector.endpoint.contains("{dp_rank}"),
                "kv_connector.endpoint needs {{dp_rank}} when attention DP is above 1"
            );
            core.set_kv_connector(KvConnector::connect(
                connector,
                identity.worker_id,
                identity.dp_rank,
                config.block_size,
            )?);
        }
        let tracks_attention_dp_wait =
            identity.dp_size.get() > 1 && timing.tracks_attention_dp_wait();
        Ok(Self {
            core,
            handoff_requests: HashMap::new(),
            request_handoffs: Box::default(),
            timing,
            dp_rank: identity.dp_rank,
            group_pricing: config.decode_speedup_ratio == 1.0,
            phase_priced_forward_ns: 0,
            tracks_attention_dp_wait,
            scheduled_at_ms: None,
            capture_forward_batches: false,
            forward_batch: None,
            prefill_schedule_interval,
            throttle_prefills: false,
            attention_dp_balance: config.attention_dp_balance,
            held_outputs: config.launch.map(|_| HeldOutputs::default()),
            afd_request_kv_capacity: None,
        })
    }

    /// A rank around `scheduler`. The scheduler owns its KV tiers, and its
    /// outputs leave when their pass ends.
    pub(crate) fn with_scheduler(
        identity: RankIdentity,
        config: &EngineConfig,
        timing: Arc<dyn TimingModel>,
        scheduler: Box<dyn Scheduler>,
    ) -> Result<Self> {
        config.validate()?;
        let tracks_attention_dp_wait =
            identity.dp_size.get() > 1 && timing.tracks_attention_dp_wait();
        Ok(Self {
            core: EngineCore::Custom(scheduler),
            handoff_requests: HashMap::new(),
            request_handoffs: Box::default(),
            timing,
            dp_rank: identity.dp_rank,
            group_pricing: config.decode_speedup_ratio == 1.0,
            phase_priced_forward_ns: 0,
            tracks_attention_dp_wait,
            scheduled_at_ms: None,
            capture_forward_batches: false,
            forward_batch: None,
            prefill_schedule_interval: config.prefill_schedule_interval,
            throttle_prefills: false,
            attention_dp_balance: None,
            held_outputs: None,
            afd_request_kv_capacity: None,
        })
    }

    fn core_command(command: Command) -> CoreCommand {
        match command {
            Command::Submit(request) => CoreCommand::Submit(core_request(request)),
            Command::CancelRequest { request_id, .. } => CoreCommand::CancelRequest { request_id },
            Command::SubmitHandoffPrefill {
                handoff_id,
                request,
            } => CoreCommand::SubmitHandoffPrefill {
                handoff_id,
                request: core_request(request),
            },
            Command::ReserveDestination {
                handoff_id,
                request,
            } => CoreCommand::ReserveDestination {
                handoff_id,
                request: core_request(request),
            },
            Command::ActivateDestination { handoff_id } => {
                CoreCommand::ActivateDestination { handoff_id }
            }
            Command::ReleaseSource { handoff_id } => CoreCommand::ReleaseSource { handoff_id },
            Command::CancelSource { handoff_id } => CoreCommand::CancelSource { handoff_id },
            Command::CancelDestination { handoff_id } => {
                CoreCommand::CancelDestination { handoff_id }
            }
        }
    }

    fn metrics(&self) -> Metrics {
        let metrics = match &self.core {
            EngineCore::Vllm(core) => Scheduler::make_stats(core),
            EngineCore::Sglang(core) => core.mocker_metrics(),
            // The rank owns its identity: telemetry rejects a snapshot whose
            // rank differs from the rank it came from.
            EngineCore::Custom(core) => MockerMetrics {
                dp_rank: self.dp_rank,
                ..core.make_stats()
            },
        };
        map_metrics(metrics)
    }
}

impl RankEngine for SchedulerRank {
    type Config = EngineConfig;
    type Command = Command;
    type CommandEffects = CommandEffects;
    type PassStartEffects = PassStartEffects;
    type PendingPass = PendingPass;
    type PassCompletionEffects = PassCompletionEffects;
    type InternalEffects = PassStartEffects;

    /// Low-level construction; AFD requires [`crate::engine::EngineFactory`].
    fn new(identity: RankIdentity, config: &Self::Config) -> Result<Self> {
        let timing = config.built_in_timing_model()?;
        let seed_offset = engine_seed_offset(identity)?;
        Self::new_with_timing_model(identity, config, timing, seed_offset)
    }

    fn apply_command_effects(
        &mut self,
        command: Self::Command,
        context: CommandContext,
        pending_pass: Option<&mut Self::PendingPass>,
    ) -> Result<Self::CommandEffects> {
        if let Command::Submit(request)
        | Command::SubmitHandoffPrefill { request, .. }
        | Command::ReserveDestination { request, .. } = &command
        {
            if let Some((capacity, role)) = self.afd_request_kv_capacity {
                // Transferred KV bypasses prefill even on an aggregated rank.
                let role = if matches!(command, Command::ReserveDestination { .. }) {
                    WorkerType::Decode
                } else {
                    role
                };
                let input = request.tokens.len();
                let output = request
                    .output_token_ids
                    .as_ref()
                    .map_or(request.max_output_tokens, Vec::len);
                // Native output is a maximum: SGLang first caps it by the
                // resolved context. Keep physical capacity out of that cap
                // so genuine pool shortages still reject the request.
                let output = match &self.core {
                    EngineCore::Sglang(core) => output.min(core.context_output_limit(input)),
                    EngineCore::Vllm(_) | EngineCore::Custom(_) => output,
                };
                let required = match role {
                    // No generation headroom, but the prompt must still fit
                    // one A replica. The backend checks its decode reserve
                    // separately against the pooled scheduler capacity.
                    WorkerType::Decode if output == 0 => Some(input),
                    WorkerType::Prefill => input.checked_add(7),
                    WorkerType::Decode => input.checked_add(output).and_then(|n| n.checked_add(2)),
                    // max(input + 7, input + output + 2), without overflowing.
                    WorkerType::Aggregated => input
                        .checked_add(output.max(5))
                        .and_then(|n| n.checked_add(2)),
                }
                .context("AFD request scheduler positions exceed usize range")?;
                // A fresh prompt at or over the context limit is not charged:
                // SGLang rejects that request alone and the replay goes on.
                // Only a destination reservation holds transferred KV; a plain
                // submission to a decode rank is a fresh prompt as well.
                let over_context = !matches!(command, Command::ReserveDestination { .. })
                    && match &self.core {
                        EngineCore::Sglang(core) => input >= core.context_input_limit(),
                        EngineCore::Vllm(_) | EngineCore::Custom(_) => false,
                    };
                // Reject before any scheduler, handoff or pending-pass mutation.
                ensure!(
                    over_context || capacity >= required,
                    "AFD KV capacity {capacity} tokens cannot hold {required} required scheduler positions for {role:?}"
                );
            }
            ensure!(
                matches!(self.core, EngineCore::Sglang(_))
                    || request.cache_salt.as_deref().is_none_or(str::is_empty),
                "cache_salt is supported only for backend=sglang"
            );
        }
        let pending_suppression = pending_output_suppression(&command, &self.handoff_requests);
        let handoff_update = handoff_tracking_update(&command);
        let core_command = Self::core_command(command);
        let mut effects = self.core.apply_command_effects_at(
            core_command,
            context.allow_immediate_admission(),
            context.now_ms,
        )?;
        // Preserve the scheduler's command boundary when no model step is in
        // flight: native G1 mutations produced by the command belong to its
        // returned effects. Mid-pass mutations remain buffered so neither a
        // command nor a due physical transfer can expose KV state before the
        // shared completion boundary.
        if !context.pass_in_flight {
            effects.kv_events.extend(self.core.drain_kv_events());
        }
        let suppressed_pending_output = if let (Some((request_id, discard_on_noop)), Some(pending)) =
            (pending_suppression, pending_pass)
            && (effects.result != CoreCommandResult::Noop || discard_on_noop)
        {
            pending.effects.discard_request(request_id)
        } else {
            false
        };
        let suppressed_pending_output = suppressed_pending_output
            | match (pending_suppression, self.held_outputs.as_mut()) {
                (Some((request_id, discard_on_noop)), Some(held))
                    if effects.result != CoreCommandResult::Noop || discard_on_noop =>
                {
                    held.discard(request_id)
                }
                _ => false,
            };
        if suppressed_pending_output
            && let Some((request_id, _)) = pending_suppression
            && !effects.retired_requests.contains(&request_id)
        {
            // A final output can be suppressed after the native scheduler has
            // already retired its request. Replay still owns its accounting
            // until the pass completion is observed, so publish the same
            // retirement delta that completion would have carried.
            effects.retired_requests.push(request_id);
        }
        // vLLM `launch`: outputs wait for the next pass's launch. When a command
        // leaves no next pass, the engine loop returns them at once, never
        // before their pass ended.
        if self
            .held_outputs
            .as_ref()
            .is_some_and(|held| held.latest.is_some())
            && !self.launches_next_pass()
            && let Some(held) = self.held_outputs.as_mut()
            && let Some((end_ms, outputs)) = held.latest.take()
        {
            held.returned
                .push_back((end_ms.max(context.now_ms), outputs));
        }
        if effects.result != CoreCommandResult::Noop || suppressed_pending_output {
            self.apply_handoff_tracking_update(handoff_update);
        }
        for request_id in &effects.retired_requests {
            self.forget_request_handoffs(*request_id);
        }
        map_command_effects(
            effects,
            self.metrics_after_destination_retry(),
            suppressed_pending_output,
        )
    }

    fn is_ready(&self) -> bool {
        self.core.is_ready()
    }

    fn waiting_for_external_command(&self) -> bool {
        self.core.waiting_for_external_command()
    }

    fn prepare_group_pass(&mut self, wave_step: u64, dp_size: std::num::NonZeroU32) {
        self.throttle_prefills = super::interface::throttles_prefills(
            wave_step,
            dp_size.get(),
            self.prefill_schedule_interval,
        );
        self.core.prepare_group_pass(wave_step);
    }

    fn attention_dp_balance_config(&self) -> Option<AttentionDpBalanceConfig> {
        self.attention_dp_balance
    }

    fn adp_balance_status(&mut self, now_ms: f64) -> Option<AttentionDpBalanceRankStatus> {
        self.core.adp_balance_status(now_ms)
    }

    fn set_adp_balance_defer_prefills(&mut self, defer: bool) {
        self.throttle_prefills = defer;
    }

    fn prefill_in_pass(&self) -> bool {
        self.core.prefill_in_pass()
    }

    fn model_work_in_pass(&self) -> bool {
        self.core.model_work_in_pass()
    }

    fn finish_group_pass(&mut self, any_rank_prefilled: bool, any_rank_ran_model: bool) {
        self.core
            .finish_group_pass(any_rank_prefilled, any_rank_ran_model);
    }

    /// A pass of this rank alone: a one-rank group.
    fn execute_pass(
        &mut self,
        now_ms: f64,
    ) -> Result<RankPass<Self::PassStartEffects, Self::PendingPass>> {
        let ScheduledPass::Unpriced(work) = self.schedule_pass(now_ms)? else {
            unreachable!("scheduler ranks leave their passes to the group price");
        };
        let iteration = self.price_group_pass(std::slice::from_ref(&work))?;
        self.resolve_pass(iteration.as_ref())
    }

    fn schedule_pass(
        &mut self,
        now_ms: f64,
    ) -> Result<ScheduledPass<Self::PassStartEffects, Self::PendingPass>> {
        let work = self.core.schedule_pass(now_ms, self.throttle_prefills)?;
        self.scheduled_at_ms = Some(now_ms);
        if self.capture_forward_batches {
            self.forward_batch =
                RankForwardBatch::for_work(work.prefill.is_some(), work.decode.is_some());
        }
        Ok(ScheduledPass::Unpriced(work))
    }

    fn idle_pass_work(&self) -> Option<RankWork> {
        Some(RankWork::idle(self.dp_rank))
    }

    /// One timing query for the whole group. Providers without iteration
    /// pricing return `None`, so every rank prices its own phases, as it also
    /// does under a decode speedup other than 1 and in an all-idle group.
    fn price_group_pass(&self, ranks: &[RankWork]) -> Result<Option<IterationMs>> {
        if !self.group_pricing {
            return Ok(None);
        }
        predict_group_iteration_ms(self.timing.as_ref(), ranks)
            .context("external iteration prediction failed")
    }

    fn tracks_attention_dp_wait(&self) -> bool {
        self.tracks_attention_dp_wait
    }

    fn phase_priced_forward_ns(&self) -> u128 {
        self.phase_priced_forward_ns
    }

    fn record_phase_priced_wait(&self, wait_ms: f64) -> Result<()> {
        self.timing.record_phase_priced_wait(wait_ms)
    }

    fn resolve_pass(
        &mut self,
        iteration: Option<&IterationMs>,
    ) -> Result<RankPass<Self::PassStartEffects, Self::PendingPass>> {
        let started_at_ms = self
            .scheduled_at_ms
            .take()
            .ok_or_else(|| anyhow!("scheduler rank has no scheduled pass to resolve"))?;
        let pass = self.core.resolve_pass(iteration)?;
        if self.capture_forward_batches
            && self.forward_batch.is_none()
            && matches!(self.core, EngineCore::Custom(_))
            && let Some(metrics) = &pass.fpm
        {
            // A self-priced scheduler can report its work in the result alone.
            self.forward_batch = RankForwardBatch::for_work(
                metrics.num_prefill_requests != 0,
                metrics.num_decode_requests != 0,
            );
        }
        if let Some(batch) = &mut self.forward_batch {
            batch.duration_ms = match self.core {
                // A supplied scheduler reports its forward as the pass duration.
                EngineCore::Custom(_) => (pass.end_ms - started_at_ms).max(0.0),
                EngineCore::Vllm(_) | EngineCore::Sglang(_) => pass.forward_time.end_ms(0.0),
            };
        }
        if self.tracks_attention_dp_wait && iteration.is_none() {
            self.phase_priced_forward_ns = match self.core {
                // A supplied scheduler reports no phase times. Its pass has
                // no launch, so the forward spans the pass.
                EngineCore::Custom(_) => {
                    let forward_ms = (pass.end_ms - started_at_ms).max(0.0);
                    std::time::Duration::try_from_secs_f64(forward_ms / 1_000.0)
                        .map_err(|_| {
                            anyhow!(
                                "custom scheduler pass end time {} is not finite",
                                pass.end_ms
                            )
                        })?
                        .as_nanos()
                }
                EngineCore::Vllm(_) | EngineCore::Sglang(_) => {
                    pass.forward_time.prefill.as_nanos() + pass.forward_time.decode.as_nanos()
                }
            };
        }
        let end_ms = pass.end_ms;
        let end_without_selection_ms = pass.end_without_selection_ms;
        let previous_returned_ms = pass.previous_returned_ms;
        let (same_timestamp_retry, start_effects, completion_effects) = split_pass(pass)?;
        if let Some(held) = self.held_outputs.as_mut()
            && let Some((previous_end_ms, outputs)) = held.latest.take()
        {
            held.returned
                .push_back((previous_returned_ms.unwrap_or(previous_end_ms), outputs));
        }
        Ok(RankPass {
            end_ms,
            same_timestamp_retry,
            start_effects,
            pending: PendingPass {
                started_at_ms,
                end_without_selection_ms,
                effects: completion_effects,
            },
        })
    }

    fn complete_pass(
        &mut self,
        mut pending: Self::PendingPass,
        end_ms: f64,
    ) -> Result<Self::PassCompletionEffects> {
        self.core.complete_engine_boundary(end_ms);
        // The preserved scheduler retries deferred destination reservations
        // when a forward pass releases capacity. Keep that wakeup at the
        // pass-completion boundary: command-time retry is suppressed while a
        // pass is in flight, and waiting until an unrelated later pass can
        // leave disaggregated replay permanently asleep.
        pending.effects.lifecycle_events.extend(
            self.core
                .retry_pending_destinations()
                .into_iter()
                .map(map_lifecycle),
        );
        let completion_kv_events = self.core.drain_kv_events();
        pending.effects.kv_events.extend(completion_kv_events);
        // Occupancy is authoritative at the shared completion boundary, but
        // SGLang cache hit/total are transient observations from this pass.
        // Preserve those fields while refreshing the rest of the snapshot;
        // a later live adapter latches the last non-empty observation.
        let sglang_cache_hit_tokens = pending.effects.metrics.sglang_cache_hit_tokens;
        let sglang_cache_total_tokens = pending.effects.metrics.sglang_cache_total_tokens;
        pending.effects.metrics = self.metrics_after_destination_retry();
        // Preserve a supplied scheduler's statistics and forward duration,
        // which excludes any wait at the shared attention-DP boundary.
        if !matches!(self.core, EngineCore::Custom(_)) {
            pending.effects.metrics.sglang_cache_hit_tokens = sglang_cache_hit_tokens;
            pending.effects.metrics.sglang_cache_total_tokens = sglang_cache_total_tokens;
            // SGLang passes can include preselection write-back waits or end before
            // their forward under the host loop. FPM telemetry wants the forward itself.
            pending.effects.forward_pass_metrics.duration_ms = self
                .core
                .last_forward_ms()
                .unwrap_or((end_ms - pending.started_at_ms).max(0.0));
        }
        for output in &pending.effects.outputs {
            if output.completed {
                self.forget_request_handoffs(output.request_id);
            }
        }
        // vLLM `launch`: the engine loop returns this pass's outputs once it
        // has launched the next pass, which it forms now if it has work.
        if self.held_outputs.is_some()
            && !pending.effects.outputs.is_empty()
            && self.launches_next_pass()
            && let Some(held) = self.held_outputs.as_mut()
        {
            held.latest = Some((end_ms, std::mem::take(&mut pending.effects.outputs)));
        }
        Ok(pending.effects)
    }

    fn idle_telemetry_end_ms(&self, pending: &Self::PendingPass, end_ms: f64) -> f64 {
        pending.end_without_selection_ms.unwrap_or(end_ms)
    }

    fn complete_idle_group_pass(
        &mut self,
        started_at_ms: f64,
        end_ms: f64,
    ) -> Result<Option<Self::PassCompletionEffects>> {
        self.complete_idle_group_pass_with_telemetry(started_at_ms, end_ms, end_ms)
    }

    fn complete_idle_group_pass_with_telemetry(
        &mut self,
        started_at_ms: f64,
        end_ms: f64,
        telemetry_end_ms: f64,
    ) -> Result<Option<Self::PassCompletionEffects>> {
        self.core.complete_engine_boundary(end_ms);
        let lifecycle_events = self
            .core
            .retry_pending_destinations()
            .into_iter()
            .map(map_lifecycle)
            .collect::<Vec<_>>();
        let kv_events = self.core.drain_kv_events();
        Ok(Some(PassCompletionEffects {
            lifecycle_events,
            kv_events,
            metrics: self.metrics_after_destination_retry(),
            forward_pass_metrics: ForwardPassMetrics {
                duration_ms: (telemetry_end_ms - started_at_ms).max(0.0),
                ..Default::default()
            },
            ..PassCompletionEffects::default()
        }))
    }

    fn next_internal_deadline_ms(&self) -> Option<f64> {
        self.core.next_internal_deadline_ms()
    }

    fn process_internal_work(
        &mut self,
        now_ms: f64,
        pass_in_flight: bool,
    ) -> Result<Self::InternalEffects> {
        if pass_in_flight {
            return Ok(PassStartEffects::default());
        }
        self.core.process_internal_work(now_ms);
        Ok(PassStartEffects {
            kv_events: self.core.drain_kv_events(),
            ..PassStartEffects::default()
        })
    }

    fn is_drained(&self) -> bool {
        self.core.is_drained() && self.held_outputs.as_ref().is_none_or(HeldOutputs::is_empty)
    }

    fn next_emission_ms(&self) -> Option<f64> {
        let held = self.held_outputs.as_ref()?;
        held.returned.front().map(|(at_ms, _)| *at_ms)
    }

    fn take_due_emissions(&mut self, now_ms: f64) -> Result<Option<Self::PassCompletionEffects>> {
        let Some(held) = self.held_outputs.as_mut() else {
            return Ok(None);
        };
        let mut outputs = Vec::new();
        while held
            .returned
            .front()
            .is_some_and(|(at_ms, _)| *at_ms <= now_ms)
        {
            let (_, due) = held.returned.pop_front().expect("peeked returned outputs");
            outputs.extend(due);
        }
        if outputs.is_empty() {
            return Ok(None);
        }
        Ok(Some(PassCompletionEffects {
            outputs,
            metrics: self.metrics(),
            ..PassCompletionEffects::default()
        }))
    }
}

#[derive(Clone, Copy)]
enum HandoffTrackingUpdate {
    None,
    Insert(HandoffId, Uuid),
    RemoveHandoff(HandoffId),
    RemoveRequest(Uuid),
}

impl SchedulerRank {
    fn metrics_after_destination_retry(&mut self) -> Metrics {
        let mut metrics = self.metrics();
        if let EngineCore::Vllm(core) = &mut self.core {
            metrics.g1_destination_lookup = core.destination_lookup.take();
        }
        metrics
    }

    fn apply_handoff_tracking_update(&mut self, update: HandoffTrackingUpdate) {
        match update {
            HandoffTrackingUpdate::None => {}
            HandoffTrackingUpdate::Insert(handoff_id, request_id) => {
                // A handoff id that is tracked again first leaves the list of
                // the request it was tracked for.
                if let Some(previous) = self.handoff_requests.insert(handoff_id, request_id) {
                    self.unlink_request_handoff(previous, handoff_id);
                }
                self.request_handoffs
                    .entry(request_id)
                    .or_default()
                    .push(handoff_id);
            }
            HandoffTrackingUpdate::RemoveHandoff(handoff_id) => {
                if let Some(request_id) = self.handoff_requests.remove(&handoff_id) {
                    self.unlink_request_handoff(request_id, handoff_id);
                }
            }
            HandoffTrackingUpdate::RemoveRequest(request_id) => {
                self.forget_request_handoffs(request_id);
            }
        }
    }

    /// Stop tracking every handoff of a finished or cancelled request.
    fn forget_request_handoffs(&mut self, request_id: Uuid) {
        for handoff_id in self
            .request_handoffs
            .remove(&request_id)
            .unwrap_or_default()
        {
            let tracked = self.handoff_requests.remove(&handoff_id);
            debug_assert_eq!(
                tracked,
                Some(request_id),
                "request index lists a handoff that is not tracked for its request"
            );
        }
        // Debug builds still run the scan that the index replaces.
        debug_assert!(
            !self
                .handoff_requests
                .values()
                .any(|tracked| *tracked == request_id),
            "request index missed a tracked handoff"
        );
    }

    /// Drop one handoff from its request's entry in the request index.
    fn unlink_request_handoff(&mut self, request_id: Uuid, handoff_id: HandoffId) {
        if let Some(handoffs) = self.request_handoffs.get_mut(&request_id) {
            handoffs.retain(|tracked| *tracked != handoff_id);
            if handoffs.is_empty() {
                self.request_handoffs.remove(&request_id);
            }
        }
    }
}

fn handoff_tracking_update(command: &Command) -> HandoffTrackingUpdate {
    match command {
        Command::SubmitHandoffPrefill {
            handoff_id,
            request,
        }
        | Command::ReserveDestination {
            handoff_id,
            request,
        } => HandoffTrackingUpdate::Insert(*handoff_id, request.request_id),
        Command::ReleaseSource { handoff_id }
        | Command::CancelSource { handoff_id }
        | Command::CancelDestination { handoff_id } => {
            HandoffTrackingUpdate::RemoveHandoff(*handoff_id)
        }
        Command::CancelRequest { request_id, .. } => {
            HandoffTrackingUpdate::RemoveRequest(*request_id)
        }
        Command::Submit(_) | Command::ActivateDestination { .. } => HandoffTrackingUpdate::None,
    }
}

fn core_args(config: &EngineConfig, timing: Arc<dyn TimingModel>) -> MockEngineArgs {
    MockEngineArgs {
        engine_type: match config.backend {
            Backend::Vllm => EngineType::Vllm,
            Backend::Sglang => EngineType::Sglang,
            Backend::Trtllm => EngineType::Trtllm,
        },
        num_gpu_blocks: config.num_gpu_blocks,
        block_size: config.block_size,
        max_model_len: config.max_model_len,
        max_num_seqs: (config.backend != Backend::Sglang || config.max_num_seqs != usize::MAX)
            .then_some(config.max_num_seqs),
        max_num_batched_tokens: Some(config.max_num_batched_tokens),
        prefill_schedule_interval: config.prefill_schedule_interval,
        prefill_decode_interval: config.prefill_decode_interval,
        max_concurrent_batches: config.max_concurrent_batches(),
        launch: config.launch,
        enable_prefix_caching: config.enable_prefix_caching,
        enable_chunked_prefill: config.enable_chunked_prefill,
        speedup_ratio: config.speedup_ratio,
        decode_speedup_ratio: config.decode_speedup_ratio,
        pipeline_fill_passes: config.pipeline_fill_passes,
        worker_type: match config.worker_type {
            WorkerType::Aggregated => CoreWorkerType::Aggregated,
            WorkerType::Prefill => CoreWorkerType::Prefill,
            WorkerType::Decode => CoreWorkerType::Decode,
        },
        perf_model: Arc::new(PerfModel::External { timing }),
        aic_nextn: config.aic_nextn,
        aic_nextn_accept_rates: config.aic_nextn_accept_rates.clone(),
        aic_mtp_seed: config.aic_mtp_seed,
        nextn_acceptance_sampling: config.nextn_acceptance_sampling,
        disable_eagle_block_drop: config.disable_eagle_block_drop,
        kv_transfer_bytes_per_token: config.kv_transfer_bytes_per_token,
        kv_cache_bytes_per_token: config.kv_cache_bytes_per_token,
        kv_cache_groups: config.kv_cache_groups.clone(),
        kv_cache_capacity_bytes: config.kv_cache_capacity_bytes,
        vllm_version: config.vllm_version.clone(),
        native_host_offload: config.resolved_host_offload(),
        state_cache: config.state_cache,
        trtllm_hybrid_snapshots: config.trtllm.hybrid_snapshots.clone(),
        trtllm_sparse_kv_offload: config.trtllm.sparse_kv_offload.clone(),
        prefix_match_unit: config.prefix_match_unit,
        kv_transfer_bandwidth: config.kv_transfer_bandwidth,
        kv_transfer_timing_mode: match config.kv_transfer_timing_mode {
            TransferTimingMode::FullPrompt => KvTransferTimingMode::FullPrompt,
            TransferTimingMode::DestinationMissing => KvTransferTimingMode::DestinationMissing,
        },
        preemption_mode: match config.preemption_mode {
            PreemptionMode::Lifo => CorePreemptionMode::Lifo,
            PreemptionMode::Fifo => CorePreemptionMode::Fifo,
        },
        sglang: Some(SglangArgs {
            mamba_cache: config.sglang.mamba_cache,
            hicache: config.sglang.hicache,
            schedule_policy: Some(
                match config.sglang.schedule_policy {
                    crate::engine::SglangSchedulePolicy::Fifo => "fifo",
                    crate::engine::SglangSchedulePolicy::Lpm => "lpm",
                }
                .to_string(),
            ),
            page_size: Some(config.block_size),
            max_prefill_tokens: Some(config.sglang.max_prefill_tokens),
            chunked_prefill_size: Some(config.sglang.chunked_prefill_size),
            clip_max_new_tokens: Some(config.sglang.clip_max_new_tokens),
            schedule_conservativeness: Some(config.sglang.schedule_conservativeness),
            scheduler_select_time_ms: config.sglang.scheduler_select_time_ms,
            vlm_cache_bytes: Some(config.sglang.vlm_cache_bytes),
            host_loop: config.sglang.host_loop,
            disaggregation_decode_enable_radix_cache: config
                .sglang
                .disaggregation_decode_enable_radix_cache,
            num_reserved_decode_tokens: Some(config.sglang.num_reserved_decode_tokens),
            disaggregation_decode_extra_slots: config.sglang.disaggregation_decode_extra_slots,
            swa_prefix_tails: config.sglang.swa_prefix_tails,
            frontend: config.frontend.clone(),
        }),
        emit_kv_events: config.emit_kv_events,
        emit_kv_token_ids: config.emit_kv_token_ids,
    }
}

/// Mirror SGLang's `handle_data_parallelism` launch-time DP-attention normalization before
/// cloning the rank-local scheduler configuration. Replay's `dp_size` is specifically attention
/// DP, so every SGLang rank receives the same normalized per-rank controls exactly once during
/// construction.
fn normalize_sglang_attention_dp(args: &mut MockEngineArgs, dp_size: u32) -> Result<()> {
    if dp_size == 1 {
        return Ok(());
    }
    let sglang = args
        .sglang
        .as_mut()
        .expect("materialized SGLang engine arguments must include scheduler controls");
    let dp_size = usize::try_from(dp_size).expect("u32 always fits usize on supported platforms");
    let chunked_prefill_size = sglang
        .chunked_prefill_size
        .expect("materialized SGLang chunked-prefill size");
    let per_rank_chunked_prefill_size = chunked_prefill_size / dp_size;
    ensure!(
        per_rank_chunked_prefill_size > 0,
        "SGLang attention DP size {dp_size} reduces chunked_prefill_size={chunked_prefill_size} to zero"
    );
    sglang.chunked_prefill_size = Some(per_rank_chunked_prefill_size);
    sglang.schedule_conservativeness = Some(
        sglang
            .schedule_conservativeness
            .expect("materialized SGLang schedule conservativeness")
            * 0.3,
    );
    Ok(())
}

fn core_request(request: Request) -> DirectRequest {
    DirectRequest {
        tokens: request.tokens,
        max_output_tokens: request.max_output_tokens,
        output_token_ids: request.output_token_ids,
        uuid: Some(request.request_id),
        arrival_timestamp_ms: None,
        session_id: request.session_id,
        cache_salt: request.cache_salt.filter(|salt| !salt.is_empty()),
        images: request.images,
        kv_hint: request.kv_hint,
    }
}

fn pending_output_suppression(
    command: &Command,
    handoffs: &HashMap<HandoffId, Uuid>,
) -> Option<(Uuid, bool)> {
    match *command {
        Command::CancelRequest {
            request_id,
            discard_pending_output,
        } => Some((request_id, discard_pending_output)),
        Command::CancelSource { handoff_id } | Command::CancelDestination { handoff_id } => {
            handoffs
                .get(&handoff_id)
                .copied()
                .map(|request_id| (request_id, false))
        }
        _ => None,
    }
}

fn map_command_effects(
    effects: CoreCommandEffects,
    metrics: Metrics,
    suppressed_pending_output: bool,
) -> Result<CommandEffects> {
    let result = match effects.result {
        CoreCommandResult::Submitted(id) => CommandResult::Submitted(id),
        CoreCommandResult::DestinationAccepted { request_id } => {
            CommandResult::DestinationAccepted { request_id }
        }
        CoreCommandResult::Applied => CommandResult::Applied,
        CoreCommandResult::Noop => CommandResult::Noop,
    };
    Ok(CommandEffects {
        result,
        lifecycle_events: effects
            .lifecycle_events
            .into_iter()
            .map(map_lifecycle)
            .collect(),
        kv_events: effects.kv_events,
        retired_requests: effects.retired_requests,
        metrics,
        suppressed_pending_output,
    })
}

fn map_lifecycle(event: CoreLifecycle) -> LifecycleEvent {
    match event {
        CoreLifecycle::SourceHeld {
            handoff_id,
            request_id,
            transfer_timing,
        } => LifecycleEvent::SourceHeld {
            handoff_id,
            request_id,
            transfer_timing,
        },
        CoreLifecycle::DestinationReserved {
            handoff_id,
            request_id,
            transferable_prompt_tokens,
        } => LifecycleEvent::DestinationReserved {
            handoff_id,
            request_id,
            transferable_prompt_tokens,
        },
        CoreLifecycle::TtftMilestone {
            request_id,
            stage,
            at_ms,
        } => LifecycleEvent::TtftMilestone {
            request_id,
            stage,
            at_ms,
        },
    }
}

fn map_metrics(metrics: MockerMetrics) -> Metrics {
    Metrics {
        dp_rank: metrics.dp_rank,
        active_blocks: metrics.active_decode_blocks,
        inactive_blocks: metrics.inactive_decode_blocks,
        total_blocks: metrics.total_blocks,
        kv_cache_used_bytes: metrics.kv_cache_used_bytes,
        kv_cache_capacity_bytes: metrics.kv_cache_capacity_bytes,
        kv_cache_cached_bytes: metrics.kv_cache_cached_bytes,
        cache_usage: metrics.gpu_cache_usage_perc,
        physical_cache_usage: metrics.physical_gpu_cache_usage_perc,
        running_requests: metrics.running_requests,
        waiting_requests: metrics.waiting_requests,
        preemptions_total: metrics.vllm_preemptions_total,
        g1_destination_lookup: None,
        sglang_cache_hit_tokens: metrics.sglang_cache_hit_tokens,
        sglang_cache_total_tokens: metrics.sglang_cache_total_tokens,
        sglang_token_usage: metrics.sglang_token_usage,
    }
}

fn split_pass(
    pass: EnginePassResult,
) -> Result<(
    crate::engine::generalized::SameTimestampRetry,
    PassStartEffects,
    PassCompletionEffects,
)> {
    let EnginePassResult {
        committed_requests,
        same_timestamp_retry,
        output_signals,
        admissions,
        g1_prefix_cache_lookup,
        pressure_events,
        lifecycle_events,
        mocker_metrics,
        kv_event_visibility,
        kv_events,
        fpm,
        decode_acceptance,
        ..
    } = pass;
    let (start_kv, completion_kv) = match kv_event_visibility {
        KvEventVisibility::PassEnd => (Vec::new(), kv_events),
    };
    let start = PassStartEffects {
        committed_requests,
        admissions: admissions
            .into_iter()
            .map(|admission| Admission {
                request_id: admission.uuid,
                reused_input_tokens: admission.reused_input_tokens,
                cache_tier_attribution: admission.cache_tier_attribution,
            })
            .collect(),
        pressure_events,
        kv_events: start_kv,
        g1_prefix_cache_lookup,
    };
    let completion = PassCompletionEffects {
        outputs: output_signals
            .into_iter()
            .map(|output| Output {
                request_id: output.uuid,
                token_id: output.token_id,
                completed: output.completed,
                rejected: output.rejected,
                cached_tokens: output.cached_tokens,
            })
            .collect(),
        lifecycle_events: lifecycle_events.into_iter().map(map_lifecycle).collect(),
        kv_events: completion_kv,
        metrics: map_metrics(mocker_metrics),
        forward_pass_metrics: fpm.map(map_fpm).unwrap_or_default(),
        decode_acceptance,
    };
    Ok((same_timestamp_retry, start, completion))
}

fn map_fpm(fpm: crate::engine::common::protocols::ForwardPassSnapshot) -> ForwardPassMetrics {
    ForwardPassMetrics {
        num_prefill_requests: fpm.num_prefill_requests,
        sum_prefill_tokens: fpm.sum_prefill_tokens,
        var_prefill_length: fpm.var_prefill_length,
        sum_prefill_kv_tokens: fpm.sum_prefill_kv_tokens,
        num_decode_requests: fpm.num_decode_requests,
        sum_decode_kv_tokens: fpm.sum_decode_kv_tokens,
        var_decode_kv_tokens: fpm.var_decode_kv_tokens,
        num_queued_prefill: fpm.num_queued_prefill,
        sum_queued_prefill_tokens: fpm.sum_queued_prefill_tokens,
        var_queued_prefill_length: fpm.var_queued_prefill_length,
        num_queued_decode: fpm.num_queued_decode,
        sum_queued_decode_kv_tokens: fpm.sum_queued_decode_kv_tokens,
        var_queued_decode_kv_tokens: fpm.var_queued_decode_kv_tokens,
        duration_ms: fpm.wall_time_secs * 1_000.0,
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::sync::Mutex;

    use super::*;
    use crate::engine::{
        EncoderShape, HostOffloadObservation, HostOffloadObservationData, ImageSpec,
        NativeHostOffloadConfig, PressureKind, TimingModelConfig,
    };

    #[test]
    fn attention_dp_prefill_cadence_reaches_the_vllm_scheduler() {
        let config = EngineConfig {
            num_gpu_blocks: 64,
            block_size: 4,
            prefill_schedule_interval: 4,
            ..EngineConfig::for_backend(Backend::Vllm)
        };
        let dp_size = NonZeroU32::new(2).unwrap();
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 0,
                dp_rank: 0,
                dp_size,
            },
            &config,
        )
        .unwrap();
        let mut now_ms = 0.0;
        let submit = |rank: &mut SchedulerRank, id: u128, now_ms: f64| {
            let request: Request = serde_json::from_value(serde_json::json!({
                "request_id": Uuid::from_u128(id),
                "tokens": vec![id as u32; 4],
                "max_output_tokens": 8,
            }))
            .unwrap();
            let context = CommandContext {
                now_ms,
                pass_in_flight: false,
            };
            rank.apply_command_effects(Command::Submit(request), context, None)
                .unwrap();
        };
        // (prefills scheduled, prefills left waiting) in the pass of a step.
        let mut prefills_at = |rank: &mut SchedulerRank, wave_step: u64| {
            rank.prepare_group_pass(wave_step, dp_size);
            let pass = rank.execute_pass(now_ms).unwrap();
            let effects = rank.complete_pass(pass.pending, pass.end_ms).unwrap();
            now_ms = pass.end_ms;
            let metrics = effects.forward_pass_metrics;
            (metrics.num_prefill_requests, metrics.num_queued_prefill)
        };

        submit(&mut rank, 1, 0.0);
        assert_eq!(prefills_at(&mut rank, 0), (1, 0));
        submit(&mut rank, 2, 0.0);
        // Off the cadence the waiting prefill stays deferred behind the
        // running decode. Three passes is longer than a new arrival waits
        // for admission without the cadence.
        for wave_step in [5, 6, 7] {
            assert_eq!(prefills_at(&mut rank, wave_step), (0, 1), "{wave_step}");
        }
        assert_eq!(prefills_at(&mut rank, 8), (1, 0));
    }

    #[test]
    fn trtllm_sparse_offload_config_reaches_rank_admission() {
        let mut config = EngineConfig {
            num_gpu_blocks: 20,
            block_size: 4,
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            enable_prefix_caching: false,
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 1.0,
                decode_ms: 1.0,
            },
            ..EngineConfig::for_backend(Backend::Trtllm)
        };
        config.trtllm.sparse_kv_offload = Some(crate::engine::SparseKvOffloadConfig {
            host_history_blocks: 3,
            arena_blocks_per_request: 1,
        });
        config.validate().unwrap();
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 0,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        for id in [910_001u128, 910_002] {
            let request: Request = serde_json::from_value(serde_json::json!({
                "request_id": Uuid::from_u128(id),
                "tokens": [1, 2, 3, 4],
                "max_output_tokens": 4,
            }))
            .unwrap();
            rank.apply_command_effects(
                Command::Submit(request),
                CommandContext {
                    now_ms: 0.0,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        }
        let pass = rank.execute_pass(0.0).unwrap();
        assert_eq!(
            pass.start_effects
                .admissions
                .iter()
                .map(|entry| entry.request_id)
                .collect::<Vec<_>>(),
            [Uuid::from_u128(910_001)]
        );
        rank.complete_pass(pass.pending, pass.end_ms).unwrap();
        rank.apply_command_effects(
            Command::CancelRequest {
                request_id: Uuid::from_u128(910_001),
                discard_pending_output: true,
            },
            CommandContext {
                now_ms: pass.end_ms,
                pass_in_flight: false,
            },
            None,
        )
        .unwrap();
        let next = rank.execute_pass(pass.end_ms).unwrap();
        assert_eq!(
            next.start_effects
                .admissions
                .iter()
                .map(|entry| entry.request_id)
                .collect::<Vec<_>>(),
            [Uuid::from_u128(910_002)]
        );
    }

    #[test]
    fn trtllm_hybrid_disagg_rank_transfers_prompt_and_state() {
        let config = EngineConfig {
            worker_type: WorkerType::Prefill,
            num_gpu_blocks: 8,
            block_size: 4,
            max_num_seqs: 2,
            max_num_batched_tokens: 16,
            enable_prefix_caching: false,
            kv_transfer_bytes_per_token: Some(1_000_000),
            kv_transfer_bandwidth: Some(1.0),
            state_cache: Some(crate::engine::StateCacheConfig {
                bytes_per_request: 2_000_000,
                max_state_slots: Some(1),
                sliding_window: None,
                num_speculative_states: None,
                prefill_checkpoint: false,
                junction_checkpoints: false,
            }),
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 1.0,
                decode_ms: 1.0,
            },
            ..EngineConfig::for_backend(Backend::Trtllm)
        };
        config.validate().unwrap();
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 0,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        let request_id = Uuid::from_u128(920_001);
        let handoff_id = HandoffId::from(Uuid::from_u128(920_002));
        let request: Request = serde_json::from_value(serde_json::json!({
            "request_id": request_id,
            "tokens": [1, 2, 3, 4, 5, 6, 7, 8],
            "max_output_tokens": 1,
        }))
        .unwrap();
        rank.apply_command_effects(
            Command::SubmitHandoffPrefill {
                handoff_id,
                request,
            },
            CommandContext {
                now_ms: 0.0,
                pass_in_flight: false,
            },
            None,
        )
        .unwrap();
        let pass = rank.execute_pass(0.0).unwrap();
        let completion = rank.complete_pass(pass.pending, pass.end_ms).unwrap();
        let timing = completion
            .lifecycle_events
            .iter()
            .find_map(|event| match event {
                LifecycleEvent::SourceHeld {
                    request_id: id,
                    transfer_timing,
                    ..
                } if *id == request_id => Some(transfer_timing),
                _ => None,
            })
            .expect("source handoff");
        assert_eq!(timing.full_prompt_tokens, 8);
        assert_eq!(timing.state_bytes, 2_000_000);
        assert_eq!(timing.full_prompt_delay_ms(), Some(10.0));
    }

    #[test]
    fn trtllm_fixed_state_pool_config_reaches_rank_admission() {
        let config = EngineConfig {
            num_gpu_blocks: 20,
            block_size: 4,
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            enable_prefix_caching: false,
            async_scheduling: Some(false),
            state_cache: Some(crate::engine::StateCacheConfig {
                bytes_per_request: 64,
                max_state_slots: Some(1),
                sliding_window: None,
                num_speculative_states: None,
                prefill_checkpoint: false,
                junction_checkpoints: false,
            }),
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 1.0,
                decode_ms: 1.0,
            },
            ..EngineConfig::for_backend(Backend::Trtllm)
        };
        config.validate().unwrap();
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 0,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        for id in [930_001u128, 930_002] {
            let request: Request = serde_json::from_value(serde_json::json!({
                "request_id": Uuid::from_u128(id),
                "tokens": [1, 2, 3, 4],
                "max_output_tokens": 4,
            }))
            .unwrap();
            rank.apply_command_effects(
                Command::Submit(request),
                CommandContext {
                    now_ms: 0.0,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        }
        let pass = rank.execute_pass(0.0).unwrap();
        assert_eq!(
            pass.start_effects
                .admissions
                .iter()
                .map(|a| a.request_id)
                .collect::<Vec<_>>(),
            [Uuid::from_u128(930_001)]
        );
        rank.complete_pass(pass.pending, pass.end_ms).unwrap();
        rank.apply_command_effects(
            Command::CancelRequest {
                request_id: Uuid::from_u128(930_001),
                discard_pending_output: true,
            },
            CommandContext {
                now_ms: pass.end_ms,
                pass_in_flight: false,
            },
            None,
        )
        .unwrap();
        let next = rank.execute_pass(pass.end_ms).unwrap();
        assert_eq!(
            next.start_effects
                .admissions
                .iter()
                .map(|a| a.request_id)
                .collect::<Vec<_>>(),
            [Uuid::from_u128(930_002)]
        );
    }

    #[test]
    fn trtllm_hybrid_g2_config_restores_coupled_prefix_on_rank() {
        let mut config = EngineConfig {
            num_gpu_blocks: 4,
            block_size: 4,
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            enable_prefix_caching: true,
            async_scheduling: Some(false),
            kv_cache_bytes_per_token: Some(16),
            prefix_match_unit: Some(4),
            state_cache: Some(crate::engine::StateCacheConfig {
                bytes_per_request: 64,
                max_state_slots: Some(4),
                sliding_window: None,
                num_speculative_states: None,
                prefill_checkpoint: false,
                junction_checkpoints: false,
            }),
            native_host_offload: Some(
                crate::engine::NativeHostOffloadConfig::new(32)
                    .with_connector(crate::engine::G2Connector::TrtllmKvcmV2)
                    .with_bandwidths(0.0, 0.0),
            ),
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 1.0,
                decode_ms: 1.0,
            },
            ..EngineConfig::for_backend(Backend::Trtllm)
        };
        config.trtllm.hybrid_snapshots = Some(crate::engine::TrtllmHybridSnapshotConfig {
            periodic_snapshot_interval: Some(8),
            ..Default::default()
        });
        config.validate().unwrap();
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 0,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        let mut now_ms = 0.0;
        for (id, tokens, output) in [
            (940_001u128, (0..12).collect::<Vec<_>>(), 0),
            (940_002u128, (100..112).collect(), 0),
            (940_003u128, (0..12).collect(), 1),
        ] {
            let request_id = Uuid::from_u128(id);
            let request: Request = serde_json::from_value(serde_json::json!({
                "request_id": request_id,
                "tokens": tokens,
                "max_output_tokens": output,
            }))
            .unwrap();
            rank.apply_command_effects(
                Command::Submit(request),
                CommandContext {
                    now_ms,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
            let mut admission = None;
            let mut completed = false;
            for _ in 0..12 {
                let pass = rank.execute_pass(now_ms).unwrap();
                admission = pass
                    .start_effects
                    .admissions
                    .iter()
                    .find(|a| a.request_id == request_id)
                    .copied()
                    .or(admission);
                now_ms = pass.end_ms;
                let result = rank.complete_pass(pass.pending, now_ms).unwrap();
                completed |= result
                    .outputs
                    .iter()
                    .any(|output| output.request_id == request_id && output.completed);
                if let Some(deadline) = rank.next_internal_deadline_ms() {
                    now_ms = now_ms.max(deadline);
                    rank.process_internal_work(now_ms, false).unwrap();
                }
                if completed {
                    break;
                }
            }
            assert!(completed);
            if id == 940_003 {
                let admission = admission.expect("G2-restored admission");
                assert_eq!(admission.reused_input_tokens, 8);
                assert_eq!(
                    admission
                        .cache_tier_attribution
                        .unwrap()
                        .host_reused_input_tokens,
                    8
                );
            }
        }
    }

    #[rstest::rstest]
    fn cache_salt_rejects_unsupported_backends_before_mutating_request_state(
        #[values(Backend::Vllm, Backend::Trtllm)] backend: Backend,
        #[values(WorkerType::Aggregated, WorkerType::Prefill, WorkerType::Decode)]
        worker_type: WorkerType,
    ) {
        let config = EngineConfig {
            worker_type,
            num_gpu_blocks: 16,
            block_size: 4,
            ..EngineConfig::for_backend(backend)
        };
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 0,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        let request_id = Uuid::from_u128(1);
        let handoff_id = HandoffId::from(Uuid::from_u128(2));
        let mut request: Request = serde_json::from_value(serde_json::json!({
            "request_id": request_id,
            "tokens": [1, 2, 3, 4],
            "max_output_tokens": 2,
            "cache_salt": "alpha",
        }))
        .unwrap();
        let command = |request| match worker_type {
            WorkerType::Aggregated => Command::Submit(request),
            WorkerType::Prefill => Command::SubmitHandoffPrefill {
                handoff_id,
                request,
            },
            WorkerType::Decode => Command::ReserveDestination {
                handoff_id,
                request,
            },
        };
        let context = CommandContext {
            now_ms: 0.0,
            pass_in_flight: false,
        };
        let before = rank.metrics();
        let error = rank
            .apply_command_effects(command(request.clone()), context, None)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cache_salt is supported only for backend=sglang")
        );
        assert_eq!(rank.metrics(), before);
        assert!(rank.is_drained());
        assert!(rank.handoff_requests.is_empty());
        request.cache_salt = Some(String::new());
        let effects = rank
            .apply_command_effects(command(request), context, None)
            .unwrap();
        let expected = if worker_type == WorkerType::Decode {
            CommandResult::DestinationAccepted { request_id }
        } else {
            CommandResult::Submitted(request_id)
        };
        assert_eq!(effects.result, expected);
    }

    #[rstest::rstest]
    #[case::unset(serde_json::json!({}), 6)]
    #[case::zero(serde_json::json!({"disaggregation_decode_extra_slots": 0}), 2)]
    #[case::explicit(serde_json::json!({"disaggregation_decode_extra_slots": 1}), 3)]
    fn json_decode_extra_slots_control_destination_admission(
        #[case] sglang: serde_json::Value,
        #[case] limit: u128,
    ) {
        let config: EngineConfig = serde_json::from_value(serde_json::json!({
            "backend": "sglang",
            "worker_type": "decode",
            "num_gpu_blocks": 16384,
            "block_size": 1,
            "max_num_seqs": 2,
            "sglang": sglang,
            "timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
        }))
        .unwrap();
        let mut core = SglangCore::new(core_args(&config, config.built_in_timing_model().unwrap()));
        for id in 1..=limit + 1 {
            let handoff_id = HandoffId::from(Uuid::from_u128(id));
            let effects = core
                .apply_command_effects(
                    CoreCommand::ReserveDestination {
                        handoff_id,
                        request: DirectRequest {
                            uuid: Some(Uuid::from_u128(id)),
                            tokens: vec![id as u32; 8],
                            max_output_tokens: 1,
                            ..Default::default()
                        },
                    },
                    true,
                )
                .unwrap();
            assert_eq!(effects.lifecycle_events.len(), usize::from(id <= limit));
            if id <= limit {
                core.apply_command(CoreCommand::ActivateDestination { handoff_id })
                    .unwrap();
            }
        }
        let released = core
            .apply_command_effects(
                CoreCommand::CancelDestination {
                    handoff_id: HandoffId::from(Uuid::from_u128(1)),
                },
                true,
            )
            .unwrap();
        assert_eq!(released.lifecycle_events.len(), 1);
        core.apply_command(CoreCommand::ActivateDestination {
            handoff_id: HandoffId::from(Uuid::from_u128(limit + 1)),
        })
        .unwrap();
        let mut outputs = 0;
        let mut now = 0.0;
        for _ in 0..10 {
            let pass = core.execute_hidden_pass(now);
            now = pass.end_ms;
            outputs += pass
                .output_signals
                .iter()
                .filter(|signal| signal.token_id.is_some())
                .count();
            if core.is_drained() {
                break;
            }
        }
        assert!(core.is_drained());
        assert_eq!(outputs, limit as usize);
    }

    #[rstest::rstest]
    fn unsupported_native_images_reject_without_consuming_request_or_handoff_ids(
        #[values(Backend::Vllm, Backend::Trtllm)] backend: Backend,
        #[values(WorkerType::Aggregated, WorkerType::Prefill, WorkerType::Decode)]
        worker_type: WorkerType,
    ) {
        let config = EngineConfig {
            backend,
            worker_type,
            num_gpu_blocks: 8,
            block_size: 4,
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 1.0,
                decode_ms: 1.0,
            },
            ..EngineConfig::default()
        };
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 0,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        let request_id = Uuid::from_u128(1);
        let handoff_id = HandoffId::from(Uuid::from_u128(2));
        let mut request = Request {
            cache_salt: None,
            request_id,
            tokens: (0..8).collect(),
            max_output_tokens: 1,
            output_token_ids: None,
            session_id: None,
            images: vec![ImageSpec {
                identity: 1,
                token_start: 4,
                token_end: 8,
                encoder: EncoderShape {
                    sequences: 1,
                    patch_tokens: 16,
                    transformer_tokens: 16,
                    output_tokens: 4,
                },
                embedding_bytes: 128,
            }],
            kv_hint: None,
        };
        let command = |request| match worker_type {
            WorkerType::Aggregated => Command::Submit(request),
            WorkerType::Prefill => Command::SubmitHandoffPrefill {
                handoff_id,
                request,
            },
            WorkerType::Decode => Command::ReserveDestination {
                handoff_id,
                request,
            },
        };
        let context = CommandContext {
            now_ms: 0.0,
            pass_in_flight: false,
        };
        let before = rank.metrics();
        let error = rank
            .apply_command_effects(command(request.clone()), context, None)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("images require the SGLang backend"),
            "{error:#}"
        );
        assert_eq!(rank.metrics(), before);
        assert!(rank.is_drained());
        assert!(rank.handoff_requests.is_empty());

        // The same request and handoff IDs remain usable for a text request.
        request.images.clear();
        let effects = rank
            .apply_command_effects(command(request), context, None)
            .unwrap();
        let expected = if worker_type == WorkerType::Decode {
            CommandResult::DestinationAccepted { request_id }
        } else {
            CommandResult::Submitted(request_id)
        };
        assert_eq!(effects.result, expected);
        if worker_type == WorkerType::Decode {
            rank.apply_command_effects(Command::ActivateDestination { handoff_id }, context, None)
                .unwrap();
        }
        let pass = rank.execute_pass(0.0).unwrap();
        let completion = rank.complete_pass(pass.pending, pass.end_ms).unwrap();
        if worker_type == WorkerType::Prefill {
            assert!(completion.lifecycle_events.iter().any(|event| matches!(
                event,
                LifecycleEvent::SourceHeld { handoff_id: id, .. } if *id == handoff_id
            )));
            rank.apply_command_effects(
                Command::ReleaseSource { handoff_id },
                CommandContext {
                    now_ms: pass.end_ms,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        } else {
            assert!(
                completion
                    .outputs
                    .iter()
                    .any(|output| output.request_id == request_id && output.completed)
            );
        }
        assert!(rank.is_drained());
    }

    #[test]
    fn state_cache_parameters_reach_rank_local_args() {
        let config: EngineConfig = serde_json::from_value(serde_json::json!({
            "num_gpu_blocks":8,"block_size":64,"kv_cache_bytes_per_token":16,
            "state_cache": {"bytes_per_request":1500}
        }))
        .unwrap();
        let args = core_args(&config, config.built_in_timing_model().unwrap());
        assert_eq!(args.state_cache, config.state_cache);
        assert_eq!(args.num_gpu_blocks, 8);
        assert_eq!(args.block_size, 64);

        let legacy = EngineConfig::default();
        let args = core_args(&legacy, legacy.built_in_timing_model().unwrap());
        assert!(args.state_cache.is_none());
        assert_eq!(args.num_gpu_blocks, legacy.num_gpu_blocks);
        assert_eq!(args.block_size, legacy.block_size);
    }

    #[test]
    fn kvcr_is_replay_owned() {
        let config = EngineConfig {
            kv_cache_bytes_per_token: Some(250_000),
            native_host_offload: Some(NativeHostOffloadConfig::new(4)),
            kvcr: Some(crate::engine::KvcrConfig::default()),
            ..EngineConfig::default()
        };
        let identity = RankIdentity {
            worker_id: 1,
            dp_rank: 0,
            dp_size: NonZeroU32::MIN,
        };
        let timing = config.built_in_timing_model().unwrap();
        let error = SchedulerRank::new_with_g2(identity, &config, timing, 0, None)
            .err()
            .expect("a bare rank must reject kvcr");
        assert_eq!(
            error.to_string(),
            "kvcr is Replay-owned; construct it through ReplaySpec"
        );
    }

    #[test]
    fn sglang_attention_dp_normalizes_per_rank_scheduler_controls_once() {
        let args = MockEngineArgs::builder()
            .engine_type(EngineType::Sglang)
            .sglang(Some(SglangArgs {
                chunked_prefill_size: Some(16),
                schedule_conservativeness: Some(2.0),
                ..Default::default()
            }))
            .build()
            .unwrap();

        let mut dp1 = args.clone();
        normalize_sglang_attention_dp(&mut dp1, 1).unwrap();
        let dp1 = dp1.sglang.unwrap();
        assert_eq!(dp1.chunked_prefill_size, Some(16));
        assert_eq!(dp1.schedule_conservativeness, Some(2.0));

        let mut dp4 = args;
        normalize_sglang_attention_dp(&mut dp4, 4).unwrap();
        let dp4 = dp4.sglang.unwrap();
        assert_eq!(dp4.chunked_prefill_size, Some(4));
        assert_eq!(dp4.schedule_conservativeness, Some(0.6));
    }

    #[test]
    fn sglang_attention_dp_normalizes_memory_pressure_admission() {
        let second_request_admitted = |dp_size| {
            let config = EngineConfig {
                backend: Backend::Sglang,
                num_gpu_blocks: 8,
                block_size: 4,
                max_num_seqs: 4,
                max_num_batched_tokens: 64,
                sglang: crate::engine::SglangConfig {
                    chunked_prefill_size: 64,
                    schedule_conservativeness: 1.0,
                    ..Default::default()
                },
                timing_model: TimingModelConfig::Fixed {
                    prefill_ms: 1.0,
                    decode_ms: 1.0,
                },
                ..EngineConfig::default()
            };
            let mut rank = SchedulerRank::new(
                RankIdentity {
                    worker_id: 1,
                    dp_rank: 0,
                    dp_size: NonZeroU32::new(dp_size).unwrap(),
                },
                &config,
            )
            .unwrap();
            let first = Uuid::from_u128(94_001);
            rank.apply_command_effects(
                Command::Submit(Request {
                    cache_salt: None,
                    request_id: first,
                    tokens: vec![1, 2, 3, 4],
                    max_output_tokens: 20,
                    output_token_ids: None,
                    session_id: None,
                    images: Vec::new(),
                    kv_hint: None,
                }),
                CommandContext {
                    now_ms: 0.0,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
            let first_pass = rank.execute_pass(0.0).unwrap();
            let first_end_ms = first_pass.end_ms;
            rank.complete_pass(first_pass.pending, first_end_ms)
                .unwrap();

            let second = Uuid::from_u128(94_002);
            rank.apply_command_effects(
                Command::Submit(Request {
                    cache_salt: None,
                    request_id: second,
                    tokens: (10..22).collect(),
                    max_output_tokens: 1,
                    output_token_ids: None,
                    session_id: None,
                    images: Vec::new(),
                    kv_hint: None,
                }),
                CommandContext {
                    now_ms: first_end_ms,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
            rank.execute_pass(first_end_ms)
                .unwrap()
                .start_effects
                .admissions
                .iter()
                .any(|admission| admission.request_id == second)
        };

        assert!(!second_request_admitted(1));
        assert!(second_request_admitted(4));
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct CapturedHostEvent {
        request_id: Uuid,
        kind: &'static str,
        at_ms: f64,
    }

    #[derive(Default)]
    struct HostEventCapture(Mutex<Vec<CapturedHostEvent>>);

    impl HostEventCapture {
        fn snapshot(&self) -> Vec<CapturedHostEvent> {
            self.0.lock().expect("host event capture poisoned").clone()
        }
    }

    impl HostOffloadObserver for HostEventCapture {
        fn record(&self, observation: HostOffloadObservation<'_>) {
            let (kind, at_ms) = match observation.event {
                HostOffloadObservationData::LoadQueued { at_ms, .. } => ("load_queued", at_ms),
                HostOffloadObservationData::LoadCompleted { at_ms, .. } => {
                    ("load_completed", at_ms)
                }
                HostOffloadObservationData::LoadCancelled { at_ms, .. } => {
                    ("load_cancelled", at_ms)
                }
                _ => return,
            };
            self.0
                .lock()
                .expect("host event capture poisoned")
                .push(CapturedHostEvent {
                    request_id: observation.request_id,
                    kind,
                    at_ms,
                });
        }
    }

    fn rank() -> SchedulerRank {
        rank_for_worker(WorkerType::Aggregated)
    }

    fn rank_config(worker_type: WorkerType) -> EngineConfig {
        EngineConfig {
            worker_type,
            num_gpu_blocks: 8,
            block_size: 4,
            max_num_seqs: 2,
            max_num_batched_tokens: 16,
            speedup_ratio: 0.0,
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 10.0,
                decode_ms: 10.0,
            },
            ..EngineConfig::default()
        }
    }

    fn rank_for_worker(worker_type: WorkerType) -> SchedulerRank {
        let config = rank_config(worker_type);
        SchedulerRank::new(
            RankIdentity {
                worker_id: 1,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap()
    }

    fn host_rank(observer: Arc<HostEventCapture>) -> SchedulerRank {
        host_rank_with_capacity(observer, 2, 4)
    }

    fn host_rank_with_capacity(
        observer: Arc<HostEventCapture>,
        g1_blocks: usize,
        host_blocks: usize,
    ) -> SchedulerRank {
        let config = EngineConfig {
            num_gpu_blocks: g1_blocks,
            block_size: 4,
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            kv_cache_bytes_per_token: Some(250_000),
            native_host_offload: Some(
                NativeHostOffloadConfig::new(host_blocks).with_bandwidths(1.0, 1.0),
            ),
            speedup_ratio: 0.0,
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 10.0,
                decode_ms: 10.0,
            },
            ..EngineConfig::default()
        };
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 2,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        rank.set_host_offload_observer(observer);
        rank
    }

    fn submit_completed_prompt(
        rank: &mut SchedulerRank,
        request_id: Uuid,
        tokens: Vec<u32>,
        now_ms: f64,
    ) -> f64 {
        let effects = rank
            .apply_command_effects(
                Command::Submit(Request {
                    cache_salt: None,
                    request_id,
                    tokens,
                    max_output_tokens: 0,
                    output_token_ids: None,
                    session_id: None,
                    images: Vec::new(),
                    kv_hint: None,
                }),
                CommandContext {
                    now_ms,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        assert_eq!(effects.result, CommandResult::Submitted(request_id));
        let pass = rank.execute_pass(now_ms).unwrap();
        let end_ms = pass.end_ms;
        rank.complete_pass(pass.pending, end_ms).unwrap();
        end_ms
    }

    /// Seed G2 with one prompt, evict it from G1, then queue an H2D owned by a
    /// still-pending source handoff. Returns `(handoff_id, request_id, due_ms)`.
    fn queue_source_h2d(rank: &mut SchedulerRank) -> (HandoffId, Uuid, f64) {
        let seed_id = Uuid::from_u128(93_001);
        let seed_end = submit_completed_prompt(rank, seed_id, vec![1, 2, 3, 4], 0.0);
        let store_due = rank.next_internal_deadline_ms().unwrap();
        assert!(store_due >= seed_end);
        rank.process_internal_work(store_due, false).unwrap();

        let evict_id = Uuid::from_u128(93_002);
        let evict_end =
            submit_completed_prompt(rank, evict_id, vec![5, 6, 7, 8, 9, 10, 11, 12], store_due);
        let mut restore_at_ms = evict_end;
        while let Some(deadline) = rank.next_internal_deadline_ms() {
            restore_at_ms = restore_at_ms.max(deadline);
            rank.process_internal_work(restore_at_ms, false).unwrap();
        }

        let handoff_id = HandoffId::from(Uuid::from_u128(93_003));
        let restore_id = Uuid::from_u128(93_004);
        let effects = rank
            .apply_command_effects(
                Command::SubmitHandoffPrefill {
                    handoff_id,
                    request: Request {
                        cache_salt: None,
                        request_id: restore_id,
                        tokens: vec![1, 2, 3, 4],
                        max_output_tokens: 0,
                        output_token_ids: None,
                        session_id: None,
                        images: Vec::new(),
                        kv_hint: None,
                    },
                },
                CommandContext {
                    now_ms: restore_at_ms,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        assert_eq!(effects.result, CommandResult::Submitted(restore_id));
        let pass = rank.execute_pass(restore_at_ms).unwrap();
        rank.complete_pass(pass.pending, pass.end_ms).unwrap();
        let due_ms = rank.next_internal_deadline_ms().unwrap();
        (handoff_id, restore_id, due_ms)
    }

    fn start_request_pass(
        rank: &mut SchedulerRank,
        request_id: Uuid,
        output_token_ids: Vec<u32>,
    ) -> PendingPass {
        let effects = rank
            .apply_command_effects(
                Command::Submit(Request {
                    cache_salt: None,
                    request_id,
                    tokens: vec![1, 2, 3, 4],
                    max_output_tokens: output_token_ids.len(),
                    output_token_ids: Some(output_token_ids),
                    session_id: None,
                    images: Vec::new(),
                    kv_hint: None,
                }),
                CommandContext {
                    now_ms: 0.0,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        assert_eq!(effects.result, CommandResult::Submitted(request_id));
        let pass = rank.execute_pass(0.0).unwrap();
        assert!(
            pass.pending
                .effects
                .outputs
                .iter()
                .any(|output| output.request_id == request_id)
        );
        pass.pending
    }

    #[test]
    fn ordinary_cancel_suppresses_pending_output_when_scheduler_state_is_removed() {
        let request_id = Uuid::from_u128(90_001);
        let mut rank = rank();
        let mut pending = start_request_pass(&mut rank, request_id, vec![5, 6]);

        let effects = rank
            .apply_command_effects(
                Command::CancelRequest {
                    request_id,
                    discard_pending_output: false,
                },
                CommandContext {
                    now_ms: 1.0,
                    pass_in_flight: true,
                },
                Some(&mut pending),
            )
            .unwrap();

        assert_eq!(effects.result, CommandResult::Applied);
        assert!(effects.suppressed_pending_output);
        assert_eq!(effects.retired_requests, vec![request_id]);
        assert!(pending.effects.outputs.is_empty());
    }

    #[test]
    fn a_cancel_drops_outputs_vllm_has_not_returned() {
        // With `launch`, the first pass's output waits in the rank for the
        // next pass's launch; cancelling the request drops it.
        let request_id = Uuid::from_u128(90_002);
        let config = EngineConfig {
            launch: Some(crate::engine::PassLaunchConfig {
                decode_ms: 1.0,
                piecewise_ms: 1.0,
                eager_ms: 1.0,
                max_cudagraph_capture_size: 16,
                eager_queue_fraction: 0.0,
            }),
            ..rank_config(WorkerType::Aggregated)
        };
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 1,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        let pending = start_request_pass(&mut rank, request_id, vec![5, 6]);
        assert!(rank.complete_pass(pending, 0.0).unwrap().outputs.is_empty());
        let effects = rank
            .apply_command_effects(
                Command::CancelRequest {
                    request_id,
                    discard_pending_output: false,
                },
                CommandContext {
                    now_ms: 0.0,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        assert!(effects.suppressed_pending_output);
        assert!(rank.is_drained());
    }

    /// The case from review: fixed 100/10 ms passes, launches of 150 ms, and
    /// requests A, B and C with 1, 2 and 4 output tokens (and D with 4 when
    /// `with_d`). Runs two passes: A's output leaves at 110 ms, and B's final
    /// output then waits for the next pass's launch.
    fn hold_b_final_output(with_d: bool) -> (SchedulerRank, [Uuid; 3]) {
        let [a, b, c, d] = [1, 2, 3, 4].map(|n| Uuid::from_u128(96_000 + n));
        let config = EngineConfig {
            num_gpu_blocks: 16,
            max_num_seqs: 4,
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 100.0,
                decode_ms: 10.0,
            },
            launch: Some(crate::engine::PassLaunchConfig {
                decode_ms: 150.0,
                piecewise_ms: 1.0,
                eager_ms: 150.0,
                max_cudagraph_capture_size: 16,
                eager_queue_fraction: 0.0,
            }),
            ..rank_config(WorkerType::Aggregated)
        };
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 1,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        let mut requests = vec![(a, vec![5]), (b, vec![5, 6]), (c, vec![5, 6, 7, 8])];
        if with_d {
            requests.push((d, vec![5, 6, 7, 8]));
        }
        for (request_id, outputs) in requests {
            let submitted = rank
                .apply_command_effects(
                    Command::Submit(Request {
                        cache_salt: None,
                        request_id,
                        tokens: vec![1, 2, 3, 4],
                        max_output_tokens: outputs.len(),
                        output_token_ids: Some(outputs),
                        session_id: None,
                        images: Vec::new(),
                        kv_hint: None,
                    }),
                    CommandContext {
                        now_ms: 0.0,
                        pass_in_flight: false,
                    },
                    None,
                )
                .unwrap();
            assert_eq!(submitted.result, CommandResult::Submitted(request_id));
        }
        let first = rank.execute_pass(0.0).unwrap();
        assert_eq!(first.end_ms, 100.0);
        assert!(
            rank.complete_pass(first.pending, 100.0)
                .unwrap()
                .outputs
                .is_empty()
        );
        let second = rank.execute_pass(100.0).unwrap();
        assert_eq!(second.end_ms, 110.0);
        assert_eq!(rank.next_emission_ms(), Some(110.0));
        let returned = rank.take_due_emissions(110.0).unwrap().unwrap().outputs;
        assert!(
            returned
                .iter()
                .any(|output| output.request_id == a && output.completed)
        );
        assert!(
            rank.complete_pass(second.pending, 110.0)
                .unwrap()
                .outputs
                .is_empty()
        );
        assert_eq!(rank.next_emission_ms(), None);
        (rank, [a, b, c])
    }

    fn cancel(rank: &mut SchedulerRank, request_id: Uuid, now_ms: f64) -> bool {
        rank.apply_command_effects(
            Command::CancelRequest {
                request_id,
                discard_pending_output: false,
            },
            CommandContext {
                now_ms,
                pass_in_flight: false,
            },
            None,
        )
        .unwrap()
        .suppressed_pending_output
    }

    #[test]
    fn a_cancel_that_leaves_no_next_pass_returns_the_held_outputs() {
        // Cancelling C leaves nothing to launch, so vLLM returns B's final
        // output at once instead of holding it for a launch that never comes.
        let (mut rank, [_, b, c]) = hold_b_final_output(false);
        assert!(cancel(&mut rank, c, 110.0));
        assert_eq!(rank.next_emission_ms(), Some(110.0));
        assert!(!rank.is_ready());
        assert!(!rank.is_drained());
        let returned = rank.take_due_emissions(110.0).unwrap().unwrap().outputs;
        assert_eq!(returned.len(), 1);
        assert_eq!(returned[0].request_id, b);
        assert!(returned[0].completed);
        assert!(rank.is_drained());
        assert_eq!(rank.next_emission_ms(), None);
    }

    #[test]
    fn a_cancel_that_leaves_a_next_pass_keeps_the_held_outputs_for_its_launch() {
        // D still runs after C is cancelled, so B's final output waits for the
        // launch of D's next pass, which ends with that pass at 120 ms.
        let (mut rank, [_, b, c]) = hold_b_final_output(true);
        assert!(cancel(&mut rank, c, 110.0));
        assert_eq!(rank.next_emission_ms(), None);
        rank.execute_pass(110.0).unwrap();
        assert_eq!(rank.next_emission_ms(), Some(120.0));
        let returned = rank.take_due_emissions(120.0).unwrap().unwrap().outputs;
        assert!(
            returned
                .iter()
                .any(|output| output.request_id == b && output.completed)
        );
        assert!(returned.iter().all(|output| output.request_id != c));
    }

    #[test]
    fn ordinary_noop_cancel_preserves_pending_output() {
        let request_id = Uuid::from_u128(90_002);
        let mut rank = rank();
        let mut pending = start_request_pass(&mut rank, request_id, vec![5]);

        let effects = rank
            .apply_command_effects(
                Command::CancelRequest {
                    request_id,
                    discard_pending_output: false,
                },
                CommandContext {
                    now_ms: 1.0,
                    pass_in_flight: true,
                },
                Some(&mut pending),
            )
            .unwrap();

        assert_eq!(effects.result, CommandResult::Noop);
        assert!(!effects.suppressed_pending_output);
        assert_eq!(pending.effects.outputs.len(), 1);
    }

    #[test]
    fn explicit_discard_suppresses_pending_output_after_noop_cancellation() {
        let request_id = Uuid::from_u128(90_003);
        let mut rank = rank();
        let mut pending = start_request_pass(&mut rank, request_id, vec![5]);

        let effects = rank
            .apply_command_effects(
                Command::CancelRequest {
                    request_id,
                    discard_pending_output: true,
                },
                CommandContext {
                    now_ms: 1.0,
                    pass_in_flight: true,
                },
                Some(&mut pending),
            )
            .unwrap();

        assert_eq!(effects.result, CommandResult::Noop);
        assert!(effects.suppressed_pending_output);
        assert_eq!(effects.retired_requests, vec![request_id]);
        assert!(pending.effects.outputs.is_empty());
    }

    #[test]
    fn mid_pass_command_and_internal_call_keep_due_h2d_hidden() {
        let observer = Arc::new(HostEventCapture::default());
        let mut rank = host_rank(Arc::clone(&observer));
        let (_handoff_id, restore_id, h2d_due_ms) = queue_source_h2d(&mut rank);
        assert!(
            observer
                .snapshot()
                .iter()
                .any(|event| { event.request_id == restore_id && event.kind == "load_queued" })
        );

        let busy_id = Uuid::from_u128(93_005);
        let submission = rank
            .apply_command_effects(
                Command::Submit(Request {
                    cache_salt: None,
                    request_id: busy_id,
                    tokens: vec![21, 22, 23, 24],
                    max_output_tokens: 0,
                    output_token_ids: None,
                    session_id: None,
                    images: Vec::new(),
                    kv_hint: None,
                }),
                CommandContext {
                    now_ms: h2d_due_ms - 0.5,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        assert_eq!(submission.result, CommandResult::Submitted(busy_id));
        let pass = rank.execute_pass(h2d_due_ms - 0.5).unwrap();
        assert!(pass.end_ms > h2d_due_ms);
        let mut pending = pass.pending;

        let arrival_id = Uuid::from_u128(93_006);
        let arrival = rank
            .apply_command_effects(
                Command::Submit(Request {
                    cache_salt: None,
                    request_id: arrival_id,
                    tokens: vec![31, 32, 33, 34],
                    max_output_tokens: 0,
                    output_token_ids: None,
                    session_id: None,
                    images: Vec::new(),
                    kv_hint: None,
                }),
                CommandContext {
                    now_ms: h2d_due_ms + 0.5,
                    pass_in_flight: true,
                },
                Some(&mut pending),
            )
            .unwrap();
        assert_eq!(arrival.result, CommandResult::Submitted(arrival_id));
        assert!(arrival.kv_events.is_empty());
        assert!(
            !observer
                .snapshot()
                .iter()
                .any(|event| { event.request_id == restore_id && event.kind == "load_completed" })
        );

        let internal = rank.process_internal_work(h2d_due_ms + 0.5, true).unwrap();
        assert_eq!(internal, PassStartEffects::default());
        assert!(
            !observer
                .snapshot()
                .iter()
                .any(|event| { event.request_id == restore_id && event.kind == "load_completed" })
        );

        rank.complete_pass(pending, pass.end_ms).unwrap();
        let events = observer.snapshot();
        assert!(
            events.iter().any(|event| {
                event.request_id == restore_id
                    && event.kind == "load_completed"
                    // The observation retains the physical completion timestamp,
                    // even though it is emitted only at the later model boundary.
                    && event.at_ms == h2d_due_ms
            }),
            "events: {events:?}, pass end: {}",
            pass.end_ms
        );
    }

    #[test]
    fn rejected_submit_at_due_deadline_does_not_settle_host_work() {
        let observer = Arc::new(HostEventCapture::default());
        let mut rank = host_rank(Arc::clone(&observer));
        let (_handoff_id, restore_id, h2d_due_ms) = queue_source_h2d(&mut rank);
        let events_before = observer.snapshot();
        let metrics_before = rank.metrics();
        let deadline_before = rank.next_internal_deadline_ms();

        let error = rank
            .apply_command_effects(
                Command::Submit(Request {
                    cache_salt: None,
                    request_id: restore_id,
                    tokens: vec![41, 42, 43, 44],
                    max_output_tokens: 0,
                    output_token_ids: None,
                    session_id: None,
                    images: Vec::new(),
                    kv_hint: None,
                }),
                CommandContext {
                    now_ms: h2d_due_ms + 1.0,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("already active"));
        assert_eq!(rank.metrics(), metrics_before);
        assert_eq!(rank.next_internal_deadline_ms(), deadline_before);
        assert_eq!(observer.snapshot(), events_before);
        assert!(rank.core.drain_kv_events().is_empty());
    }

    #[test]
    fn same_pass_queues_multiple_host_loads_with_checked_headroom_updates() {
        let observer = Arc::new(HostEventCapture::default());
        let mut rank = host_rank_with_capacity(Arc::clone(&observer), 4, 8);
        let mut now_ms = 0.0;
        for (request_id, tokens) in [
            (Uuid::from_u128(95_001), vec![1, 2, 3, 4]),
            (Uuid::from_u128(95_002), vec![11, 12, 13, 14]),
        ] {
            now_ms = submit_completed_prompt(&mut rank, request_id, tokens, now_ms);
            while let Some(deadline) = rank.next_internal_deadline_ms() {
                now_ms = now_ms.max(deadline);
                rank.process_internal_work(now_ms, false).unwrap();
            }
        }
        now_ms = submit_completed_prompt(
            &mut rank,
            Uuid::from_u128(95_003),
            (100..116).collect(),
            now_ms,
        );
        while let Some(deadline) = rank.next_internal_deadline_ms() {
            now_ms = now_ms.max(deadline);
            rank.process_internal_work(now_ms, false).unwrap();
        }

        let loads = [
            (Uuid::from_u128(95_004), vec![1, 2, 3, 4, 21, 22, 23, 24]),
            (
                Uuid::from_u128(95_005),
                vec![11, 12, 13, 14, 31, 32, 33, 34],
            ),
        ];
        for (request_id, tokens) in &loads {
            let effects = rank
                .apply_command_effects(
                    Command::Submit(Request {
                        cache_salt: None,
                        request_id: *request_id,
                        tokens: tokens.clone(),
                        max_output_tokens: 0,
                        output_token_ids: None,
                        session_id: None,
                        images: Vec::new(),
                        kv_hint: None,
                    }),
                    CommandContext {
                        now_ms,
                        pass_in_flight: false,
                    },
                    None,
                )
                .unwrap();
            assert_eq!(effects.result, CommandResult::Submitted(*request_id));
        }

        let pass = rank.execute_pass(now_ms).unwrap();
        let events = observer.snapshot();
        for (request_id, _) in loads {
            assert!(events.iter().any(|event| {
                event.request_id == request_id
                    && event.kind == "load_queued"
                    && event.at_ms == now_ms
            }));
        }
        rank.complete_pass(pass.pending, pass.end_ms).unwrap();
    }

    #[test]
    fn mid_pass_request_and_source_cancel_observe_command_time_without_completing_h2d() {
        for cancel_source in [false, true] {
            let observer = Arc::new(HostEventCapture::default());
            let mut rank = host_rank(Arc::clone(&observer));
            let (handoff_id, restore_id, h2d_due_ms) = queue_source_h2d(&mut rank);

            let busy_id = Uuid::from_u128(94_000 + u128::from(cancel_source));
            rank.apply_command_effects(
                Command::Submit(Request {
                    cache_salt: None,
                    request_id: busy_id,
                    tokens: vec![21, 22, 23, 24],
                    max_output_tokens: 0,
                    output_token_ids: None,
                    session_id: None,
                    images: Vec::new(),
                    kv_hint: None,
                }),
                CommandContext {
                    now_ms: h2d_due_ms - 0.5,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
            let pass = rank.execute_pass(h2d_due_ms - 0.5).unwrap();
            assert!(pass.end_ms > h2d_due_ms);
            let mut pending = pass.pending;
            let cancel_at_ms = h2d_due_ms + 0.5;
            let command = if cancel_source {
                Command::CancelSource { handoff_id }
            } else {
                Command::CancelRequest {
                    request_id: restore_id,
                    discard_pending_output: false,
                }
            };
            let effects = rank
                .apply_command_effects(
                    command,
                    CommandContext {
                        now_ms: cancel_at_ms,
                        pass_in_flight: true,
                    },
                    Some(&mut pending),
                )
                .unwrap();
            assert_eq!(effects.result, CommandResult::Applied);
            let events = observer.snapshot();
            assert!(events.iter().any(|event| {
                event.request_id == restore_id
                    && event.kind == "load_cancelled"
                    && event.at_ms == cancel_at_ms
            }));
            assert!(
                !events.iter().any(|event| {
                    event.request_id == restore_id && event.kind == "load_completed"
                })
            );

            rank.complete_pass(pending, pass.end_ms).unwrap();
            assert!(
                !observer.snapshot().iter().any(|event| {
                    event.request_id == restore_id && event.kind == "load_completed"
                })
            );
        }
    }

    #[test]
    fn cancel_source_uses_command_time_outside_a_pass() {
        let observer = Arc::new(HostEventCapture::default());
        let mut rank = host_rank(Arc::clone(&observer));
        let (handoff_id, restore_id, h2d_due_ms) = queue_source_h2d(&mut rank);
        let cancel_at_ms = h2d_due_ms - 0.25;

        let effects = rank
            .apply_command_effects(
                Command::CancelSource { handoff_id },
                CommandContext {
                    now_ms: cancel_at_ms,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        assert_eq!(effects.result, CommandResult::Applied);
        assert!(observer.snapshot().iter().any(|event| {
            event.request_id == restore_id
                && event.kind == "load_cancelled"
                && event.at_ms == cancel_at_ms
        }));
    }

    #[test]
    fn handoff_tracking_is_inserted_on_success_and_cleared_by_cancel() {
        let mut rank = rank_for_worker(WorkerType::Decode);
        let handoff_id = HandoffId::from(Uuid::from_u128(91_001));
        let request_id = Uuid::from_u128(91_002);
        let reservation = rank
            .apply_command_effects(
                Command::ReserveDestination {
                    handoff_id,
                    request: Request {
                        cache_salt: None,
                        request_id,
                        tokens: vec![1, 2, 3, 4],
                        max_output_tokens: 1,
                        output_token_ids: Some(vec![5]),
                        session_id: None,
                        images: Vec::new(),
                        kv_hint: None,
                    },
                },
                CommandContext {
                    now_ms: 0.0,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        assert!(matches!(
            reservation.result,
            CommandResult::DestinationAccepted { .. }
        ));
        assert_eq!(rank.handoff_requests.get(&handoff_id), Some(&request_id));

        let cancellation = rank
            .apply_command_effects(
                Command::CancelDestination { handoff_id },
                CommandContext {
                    now_ms: 0.0,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        assert_eq!(cancellation.result, CommandResult::Applied);
        assert!(!rank.handoff_requests.contains_key(&handoff_id));
    }

    #[test]
    fn pass_start_exposes_vllm_preemption_pressure_event() {
        let config = EngineConfig {
            num_gpu_blocks: 6,
            block_size: 4,
            max_num_seqs: 2,
            max_num_batched_tokens: 16,
            enable_prefix_caching: false,
            enable_chunked_prefill: true,
            speedup_ratio: 0.0,
            preemption_mode: PreemptionMode::Lifo,
            timing_model: TimingModelConfig::Fixed {
                prefill_ms: 10.0,
                decode_ms: 10.0,
            },
            ..EngineConfig::default()
        };
        let mut rank = SchedulerRank::new(
            RankIdentity {
                worker_id: 7,
                dp_rank: 0,
                dp_size: NonZeroU32::MIN,
            },
            &config,
        )
        .unwrap();
        let first = Uuid::from_u128(92_001);
        let second = Uuid::from_u128(92_002);
        for (request_id, tokens) in [
            (first, (0..8).collect::<Vec<_>>()),
            (second, (100..108).collect::<Vec<_>>()),
        ] {
            let effects = rank
                .apply_command_effects(
                    Command::Submit(Request {
                        cache_salt: None,
                        request_id,
                        tokens,
                        max_output_tokens: 8,
                        output_token_ids: None,
                        session_id: None,
                        images: Vec::new(),
                        kv_hint: None,
                    }),
                    CommandContext {
                        now_ms: 0.0,
                        pass_in_flight: false,
                    },
                    None,
                )
                .unwrap();
            assert_eq!(effects.result, CommandResult::Submitted(request_id));
        }

        let mut now_ms = 0.0;
        let mut observed = None;
        for _ in 0..16 {
            let pass = rank.execute_pass(now_ms).unwrap();
            if let Some(event) = pass.start_effects.pressure_events.first() {
                assert_eq!(pass.start_effects.pressure_events.len(), 1);
                observed = Some(event.clone());
            }
            let end_ms = pass.end_ms;
            rank.complete_pass(pass.pending, end_ms).unwrap();
            if observed.is_some() {
                break;
            }
            now_ms = end_ms.max(now_ms + 1.0);
        }

        let event = observed.expect("tight native G1 capacity should preempt one vLLM request");
        assert_eq!(event.at_ms, now_ms);
        assert_eq!(event.kind, PressureKind::VllmPreemption);
        assert_eq!(event.request_id, second);
        assert_eq!(event.state_before.running_requests, 2);
        assert_eq!(event.state_before.waiting_requests, Some(0));
        assert_eq!(event.state_after.running_requests, 1);
        assert_eq!(event.state_after.waiting_requests, Some(1));
        assert!(event.request_active_blocks_before > 0);
        assert!(event.state_after.active_blocks < event.state_before.active_blocks);
        assert_eq!(event.logical_available_blocks_before, None);
        assert_eq!(event.required_blocks_before, None);
    }

    #[test]
    fn terminal_handoff_output_clears_tracking() {
        let mut rank = rank_for_worker(WorkerType::Prefill);
        let handoff_id = HandoffId::from(Uuid::from_u128(92_001));
        let request_id = Uuid::from_u128(92_002);
        let submission = rank
            .apply_command_effects(
                Command::SubmitHandoffPrefill {
                    handoff_id,
                    request: Request {
                        cache_salt: None,
                        request_id,
                        tokens: vec![1, 2, 3, 4],
                        max_output_tokens: 1,
                        output_token_ids: Some(vec![5]),
                        session_id: None,
                        images: Vec::new(),
                        kv_hint: None,
                    },
                },
                CommandContext {
                    now_ms: 0.0,
                    pass_in_flight: false,
                },
                None,
            )
            .unwrap();
        assert_eq!(submission.result, CommandResult::Submitted(request_id));
        assert_eq!(rank.handoff_requests.get(&handoff_id), Some(&request_id));

        let pass = rank.execute_pass(0.0).unwrap();
        let completion = rank.complete_pass(pass.pending, pass.end_ms).unwrap();
        assert!(
            completion
                .outputs
                .iter()
                .any(|output| output.request_id == request_id && output.completed)
        );
        assert!(!rank.handoff_requests.contains_key(&handoff_id));
    }

    #[test]
    fn cancel_that_retires_a_request_clears_its_other_handoff_tracking() {
        let mut rank = rank_for_worker(WorkerType::Decode);
        let first_handoff = HandoffId::from(Uuid::from_u128(95_001));
        let second_handoff = HandoffId::from(Uuid::from_u128(95_002));
        let request_id = Uuid::from_u128(95_003);
        let reserve = |handoff_id| Command::ReserveDestination {
            handoff_id,
            request: Request {
                cache_salt: None,
                request_id,
                tokens: vec![1, 2, 3, 4],
                max_output_tokens: 1,
                output_token_ids: Some(vec![5]),
                session_id: None,
                images: Vec::new(),
                kv_hint: None,
            },
        };
        let idle = CommandContext {
            now_ms: 0.0,
            pass_in_flight: false,
        };
        rank.apply_command_effects(reserve(first_handoff), idle, None)
            .unwrap();
        rank.apply_command_effects(
            Command::ActivateDestination {
                handoff_id: first_handoff,
            },
            idle,
            None,
        )
        .unwrap();
        // The pass in flight carries the request's final output, so the
        // scheduler accepts a second reservation for the same request.
        let pass = rank.execute_pass(0.0).unwrap();
        let mut pending = pass.pending;
        let mid_pass = CommandContext {
            now_ms: 1.0,
            pass_in_flight: true,
        };
        rank.apply_command_effects(reserve(second_handoff), mid_pass, Some(&mut pending))
            .unwrap();
        assert_eq!(rank.handoff_requests.get(&first_handoff), Some(&request_id));
        assert_eq!(
            rank.handoff_requests.get(&second_handoff),
            Some(&request_id)
        );

        // Cancelling the second reservation drops that final output and
        // retires the request, so no later completion clears the first one.
        let cancellation = rank
            .apply_command_effects(
                Command::CancelDestination {
                    handoff_id: second_handoff,
                },
                mid_pass,
                Some(&mut pending),
            )
            .unwrap();
        assert!(cancellation.suppressed_pending_output);
        assert_eq!(cancellation.retired_requests, vec![request_id]);
        assert!(rank.handoff_requests.is_empty());
    }

    #[test]
    fn request_index_drops_the_same_handoffs_as_the_scan_it_replaces() {
        let mut rank = rank_for_worker(WorkerType::Decode);
        let mut reference: HashMap<HandoffId, Uuid> = HashMap::new();
        let mut moved_between_requests = false;
        let mut several_per_request = false;
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..20_000 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // 64 handoffs over 16 requests: a request holds several handoffs,
            // and a handoff is tracked again for another request.
            let handoff_id = HandoffId::from(Uuid::from_u128(u128::from((rng >> 33) % 64)));
            let request_id = Uuid::from_u128(1_000 + u128::from((rng >> 20) % 16));
            let update = match (rng >> 60) % 5 {
                0..=2 => {
                    let previous = reference.insert(handoff_id, request_id);
                    moved_between_requests |= previous.is_some_and(|tracked| tracked != request_id);
                    HandoffTrackingUpdate::Insert(handoff_id, request_id)
                }
                3 => {
                    reference.remove(&handoff_id);
                    HandoffTrackingUpdate::RemoveHandoff(handoff_id)
                }
                _ => {
                    reference.retain(|_, tracked| *tracked != request_id);
                    HandoffTrackingUpdate::RemoveRequest(request_id)
                }
            };
            rank.apply_handoff_tracking_update(update);
            assert_eq!(rank.handoff_requests, reference);
            // The index lists every tracked handoff once, under its request,
            // and keeps no entry for a request without handoffs.
            let indexed: HashMap<HandoffId, Uuid> = rank
                .request_handoffs
                .iter()
                .flat_map(|(request_id, handoffs)| {
                    handoffs.iter().map(|handoff_id| (*handoff_id, *request_id))
                })
                .collect();
            assert_eq!(indexed, reference);
            let listed: usize = rank.request_handoffs.values().map(Vec::len).sum();
            assert_eq!(listed, reference.len());
            assert!(rank.request_handoffs.values().all(|list| !list.is_empty()));
            several_per_request |= rank.request_handoffs.values().any(|list| list.len() > 1);
        }
        assert!(moved_between_requests && several_per_request);
    }

    #[test]
    #[ignore = "explicit release-mode handoff tracking timing"]
    fn handoff_tracking_large_table_benchmark() {
        use std::hint::black_box;
        use std::time::Instant;
        const N: u128 = 100_000;
        const CALLS: u128 = 200;
        let mut rank = rank_for_worker(WorkerType::Decode);
        for i in 0..N {
            rank.apply_handoff_tracking_update(HandoffTrackingUpdate::Insert(
                HandoffId::from(Uuid::from_u128(i)),
                Uuid::from_u128(N + i),
            ));
        }
        // Finished requests spread over the table, one tracked handoff each.
        let finished = |call: u128| Uuid::from_u128(N + call * (N / CALLS));
        let mut scanned = rank.handoff_requests.clone();
        let start = Instant::now();
        for call in 0..CALLS {
            let request_id = black_box(finished(call));
            scanned.retain(|_, tracked| *tracked != request_id);
        }
        let reference = start.elapsed();
        let start = Instant::now();
        for call in 0..CALLS {
            rank.forget_request_handoffs(black_box(finished(call)));
        }
        let optimized = start.elapsed();
        assert_eq!(rank.handoff_requests, scanned);
        assert_eq!(scanned.len(), (N - CALLS) as usize);
        eprintln!(
            "handoff_tracking_benchmark entries={N} calls={CALLS} reference_s={} optimized_s={}",
            reference.as_secs_f64(),
            optimized.as_secs_f64()
        );
    }

    #[test]
    fn cold_prefill_restores_decode_owned_g2_without_a_handoff_to_the_consumer() {
        use crate::engine::host_offload::G2Binding;

        for (shared, h2d_bandwidth_gbps) in [(false, 1.0), (true, 1.0), (true, 0.01)] {
            let binding = G2Binding {
                registry: Arc::default(),
                tensor_parallel_size: 1,
            };
            let build = |worker_type, worker_id| {
                let host = NativeHostOffloadConfig::new(8).with_bandwidths(1.0, h2d_bandwidth_gbps);
                let config = EngineConfig {
                    worker_type,
                    num_gpu_blocks: 4,
                    block_size: 4,
                    max_num_seqs: 1,
                    max_num_batched_tokens: 16,
                    kv_cache_bytes_per_token: Some(250_000),
                    native_host_offload: Some(if shared {
                        host.cluster_shared("cross-role-tp1")
                    } else {
                        host
                    }),
                    timing_model: TimingModelConfig::Fixed {
                        prefill_ms: 2.0,
                        decode_ms: 1.0,
                    },
                    ..EngineConfig::default()
                };
                SchedulerRank::new_with_g2(
                    RankIdentity {
                        worker_id,
                        dp_rank: 0,
                        dp_size: NonZeroU32::MIN,
                    },
                    &config,
                    config.built_in_timing_model().unwrap(),
                    0,
                    Some(&binding),
                )
                .unwrap()
            };
            // Exactly one P rank and one D rank. Seed only D through the typed
            // native destination handshake, representing historical incoming
            // prompt KV. P has never computed or received any of these tokens.
            let mut prefill = build(WorkerType::Prefill, 0);
            let mut decode = build(WorkerType::Decode, 1);
            let history = Uuid::from_u128(95_001);
            let historical_handoff = HandoffId::from(Uuid::from_u128(95_002));
            let command = |rank: &mut SchedulerRank, command, now_ms| {
                rank.apply_command_effects(
                    command,
                    CommandContext {
                        now_ms,
                        pass_in_flight: false,
                    },
                    None,
                )
                .unwrap()
            };
            command(
                &mut decode,
                Command::ReserveDestination {
                    handoff_id: historical_handoff,
                    request: Request {
                        cache_salt: None,
                        images: Vec::new(),
                        request_id: history,
                        tokens: (1..=9).collect(),
                        max_output_tokens: 2,
                        output_token_ids: None,
                        session_id: None,
                        kv_hint: None,
                    },
                },
                0.0,
            );
            command(
                &mut decode,
                Command::ActivateDestination {
                    handoff_id: historical_handoff,
                },
                0.0,
            );
            let mut now_ms = 0.0;
            let mut completed = false;
            for _ in 0..8 {
                let pass = decode.execute_pass(now_ms).unwrap();
                now_ms = pass.end_ms;
                let effects = decode.complete_pass(pass.pending, now_ms).unwrap();
                completed |= effects
                    .outputs
                    .iter()
                    .any(|output| output.request_id == history && output.completed);
                if completed {
                    break;
                }
            }
            assert!(completed, "historical decode must finish");
            while let Some(deadline) = decode.next_internal_deadline_ms() {
                now_ms = now_ms.max(deadline);
                decode.process_internal_work(now_ms, false).unwrap();
            }
            assert!(prefill.core.is_drained());
            if shared {
                assert_eq!(binding.registry.occupancy(), Some((8, 2, 2)));
            }

            // The consumer enters P as a new source request, not a destination
            // activation. Its only possible reuse is D's completed host copy.
            let consumer = Uuid::from_u128(95_003);
            let consumer_handoff = HandoffId::from(Uuid::from_u128(95_004));
            command(
                &mut prefill,
                Command::SubmitHandoffPrefill {
                    handoff_id: consumer_handoff,
                    request: Request {
                        cache_salt: None,
                        images: Vec::new(),
                        request_id: consumer,
                        tokens: (1..=9).collect(),
                        max_output_tokens: 1,
                        output_token_ids: None,
                        session_id: None,
                        kv_hint: None,
                    },
                },
                now_ms,
            );
            let submitted_at_ms = now_ms;
            let mut admission = None;
            let mut admitted_at_ms = None;
            for _ in 0..8 {
                let pass = prefill.execute_pass(now_ms).unwrap();
                admission = pass
                    .start_effects
                    .admissions
                    .iter()
                    .find(|admission| admission.request_id == consumer)
                    .copied()
                    .or(admission);
                if admission.is_some() {
                    admitted_at_ms = Some(now_ms);
                }
                now_ms = pass.end_ms;
                prefill.complete_pass(pass.pending, now_ms).unwrap();
                if admission.is_some() {
                    break;
                }
                if let Some(deadline) = prefill.next_internal_deadline_ms() {
                    now_ms = now_ms.max(deadline);
                    prefill.process_internal_work(now_ms, false).unwrap();
                }
            }
            let attribution = admission.unwrap().cache_tier_attribution.unwrap();
            assert_eq!(attribution.g1_reused_input_tokens, 0);
            assert_eq!(
                attribution.host_reused_input_tokens,
                if shared { 8 } else { 0 }
            );
            // Two 1 MB blocks must finish H2D before admission. Observe the
            // start of the admitted pass, excluding its fixed 2 ms computation.
            // The slow-link case rules out an unrelated scheduler wait.
            let expected_wait_ms = if shared {
                2.0 / h2d_bandwidth_gbps
            } else {
                0.0
            };
            let actual_wait_ms = admitted_at_ms.unwrap() - submitted_at_ms;
            assert!(
                (actual_wait_ms - expected_wait_ms).abs() < 1e-9,
                "shared={shared}, H2D={h2d_bandwidth_gbps} GB/s: admission wait {actual_wait_ms} ms, expected {expected_wait_ms} ms"
            );
            command(
                &mut prefill,
                Command::ReleaseSource {
                    handoff_id: consumer_handoff,
                },
                now_ms,
            );
        }
    }
}
