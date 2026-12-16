// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-specific scheduling implementations.

mod interface;
mod kv_event_sink;
mod queue_metrics;
mod rank;
#[path = "sglang/mod.rs"]
pub mod sglang;
mod source_holds;
pub mod vllm;

pub(crate) use rank::RankForwardBatch;
pub use rank::{SchedulerRank, engine_seed_offset};

#[cfg(test)]
use crate::engine::common::protocols::DirectRequest;
pub(crate) use crate::engine::common::protocols::ForwardPassSnapshot;
use crate::engine::common::protocols::OutputSignal;
use crate::engine::generalized::SameTimestampRetry;
use crate::engine::host_offload::HostTierHandle;
use crate::engine::{
    CacheTierAttribution, DecodeAcceptance, ForwardPassMetrics, HostOffloadObserver, IterationMs,
    KvEvent, KvHintSource, PressureEvent, RankWork, modeled_duration_ms,
};
pub use interface::{HandoffCommand, Scheduler, SchedulerBuilder};
pub(crate) use kv_event_sink::{CapturedKvEventBuffer, capture_kv_event_sink};
pub(crate) use source_holds::{
    ActiveHandoffRequests, DestinationHolds, PendingDestinations, RemovedSource, SourceCompletion,
    SourceHolds,
};
pub use source_holds::{
    SchedulerCommand, SchedulerCommandEffects, SchedulerCommandResult, SchedulerLifecycleEvent,
};
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

/// Welford's online algorithm for count / sum / population-variance.
///
/// Mirrors the Python `WelfordAccumulator` in `forward_pass_metrics.py`.
#[derive(Default)]
pub(crate) struct WelfordAcc {
    pub(crate) count: u32,
    pub(crate) sum: f64,
    mean: f64,
    m2: f64,
}

impl WelfordAcc {
    pub(crate) fn add(&mut self, v: f64) {
        self.count += 1;
        self.sum += v;
        let delta = v - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = v - self.mean;
        self.m2 += delta * delta2;
    }

    pub(crate) fn variance(&self) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        self.m2 / self.count as f64
    }
}

/// Build a [`ForwardPassSnapshot`] from engine-agnostic iterators.
///
/// Each engine (vLLM, SGLang) calls this with its own iterators, avoiding
/// duplicated variance/accumulation logic.
///
/// - `scheduled_prefills`: `(prompt_len, prefix_tokens, tokens_computed)` per request
/// - `scheduled_decodes`: `sequence_len` per request
/// - `queued_prefills`: `prompt_len` per waiting prefill request
/// - `queued_decodes`: `kv_tokens` per preempted decode request
pub(crate) fn build_fpm_snapshot(
    scheduled_prefills: impl Iterator<Item = (u64, u64, u64)>,
    scheduled_decodes: impl Iterator<Item = u64>,
    queued_prefills: impl Iterator<Item = u64>,
    queued_decodes: impl Iterator<Item = u64>,
    wall_time_secs: f64,
) -> ForwardPassSnapshot {
    let mut prefill_acc = WelfordAcc::default();
    let mut decode_acc = WelfordAcc::default();
    let mut sum_prefill_tokens: u64 = 0;
    let mut sum_prefill_kv_tokens: u64 = 0;

    for (prompt_len, prefix_tokens, tokens_computed) in scheduled_prefills {
        sum_prefill_tokens += tokens_computed;
        sum_prefill_kv_tokens += prefix_tokens;
        prefill_acc.add(prompt_len as f64);
    }

    for sequence_len in scheduled_decodes {
        decode_acc.add(sequence_len as f64);
    }

    let mut queued_prefill_acc = WelfordAcc::default();
    let mut queued_decode_acc = WelfordAcc::default();

    for prompt_len in queued_prefills {
        queued_prefill_acc.add(prompt_len as f64);
    }

    for kv_tokens in queued_decodes {
        queued_decode_acc.add(kv_tokens as f64);
    }

    ForwardPassSnapshot {
        num_prefill_requests: prefill_acc.count,
        sum_prefill_tokens,
        var_prefill_length: prefill_acc.variance(),
        sum_prefill_kv_tokens,
        num_decode_requests: decode_acc.count,
        sum_decode_kv_tokens: decode_acc.sum as u64,
        var_decode_kv_tokens: decode_acc.variance(),
        num_queued_prefill: queued_prefill_acc.count,
        sum_queued_prefill_tokens: queued_prefill_acc.sum as u64,
        var_queued_prefill_length: queued_prefill_acc.variance(),
        num_queued_decode: queued_decode_acc.count,
        sum_queued_decode_kv_tokens: queued_decode_acc.sum as u64,
        var_queued_decode_kv_tokens: queued_decode_acc.variance(),
        wall_time_secs,
    }
}

pub(crate) use sglang::SglangCore;
pub(crate) use vllm::VllmCore;

/// A pass's forward time: its prefill, then the decode work it adds.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ForwardTime {
    /// The prefill, or the whole forward of a group iteration.
    pub(crate) prefill: Duration,
    pub(crate) decode: Duration,
}

impl ForwardTime {
    /// End of the forward started at `start_ms`, adding prefill, then decode.
    pub(crate) fn end_ms(self, start_ms: f64) -> f64 {
        start_ms + self.prefill.as_secs_f64() * 1000.0 + self.decode.as_secs_f64() * 1000.0
    }

    /// The shared forward time of a group iteration under `speedup_ratio`.
    /// A group is priced as one iteration only while `decode_speedup_ratio`
    /// is 1, so prefill and decode work take the same speedup and the
    /// iteration needs no split.
    pub(crate) fn from_iteration(
        iteration: &IterationMs,
        speedup_ratio: f64,
        decode_speedup_ratio: f64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            decode_speedup_ratio == 1.0,
            "a group iteration takes one speedup; decode_speedup_ratio {decode_speedup_ratio} \
             requires per-rank phase pricing"
        );
        Ok(Self {
            prefill: modeled_duration(iteration.total_ms, speedup_ratio)?,
            decode: Duration::ZERO,
        })
    }
}

/// `raw_ms` of provider time under a modeled speedup, at the nanosecond
/// resolution every scheduler duration uses.
pub(crate) fn modeled_duration(raw_ms: f64, speedup_ratio: f64) -> anyhow::Result<Duration> {
    let modeled_ms = modeled_duration_ms(raw_ms, speedup_ratio)?;
    Ok(Duration::from_secs_f64(modeled_ms / 1_000.0))
}
pub(crate) mod afd;

/// Rank-local scheduler and native-G1 occupancy metrics.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct MockerMetrics {
    pub dp_rank: u32,
    /// Backend-native legacy occupancy: active references for vLLM, occupied
    /// page-pool blocks (including radix-resident pages) for SGLang.
    pub active_decode_blocks: u64,
    /// Resident reusable blocks excluded from `active_decode_blocks`. vLLM
    /// populates this; SGLang reports zero by construction.
    pub inactive_decode_blocks: u64,
    /// Zero for a grouped cache, whose heterogeneous pages have no fixed
    /// total block capacity. The byte fields are authoritative in that case.
    pub total_blocks: u64,
    pub kv_cache_used_bytes: Option<u64>,
    pub kv_cache_capacity_bytes: Option<u64>,
    /// Bytes of cached grouped-cache blocks that no request holds. Only a
    /// grouped cache with prefix caching reports it.
    pub kv_cache_cached_bytes: Option<u64>,
    pub gpu_cache_usage_perc: f64,
    pub physical_gpu_cache_usage_perc: f64,
    pub running_requests: u64,
    pub waiting_requests: u64,
    pub vllm_preemptions_total: u64,
    pub sglang_cache_hit_tokens: u64,
    pub sglang_cache_total_tokens: u64,
    /// SGLang full-pool token usage. Unlike `gpu_cache_usage_perc`, evictable
    /// radix-cache tokens count as free. Other backends report zero.
    pub sglang_token_usage: f64,
}

impl MockerMetrics {
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        dp_rank: u32,
        active_decode_blocks: u64,
        total_blocks: u64,
        running_requests: u64,
        waiting_requests: u64,
        vllm_preemptions_total: u64,
        sglang_cache_hit_tokens: u64,
        sglang_cache_total_tokens: u64,
    ) -> Self {
        Self::from_parts_with_inactive(
            dp_rank,
            active_decode_blocks,
            0,
            total_blocks,
            running_requests,
            waiting_requests,
            vllm_preemptions_total,
            sglang_cache_hit_tokens,
            sglang_cache_total_tokens,
        )
    }

    /// Construct scheduler metrics with an explicit inactive reusable-cache
    /// population. [`Self::from_parts`] remains the compatibility constructor
    /// for backends whose resident occupancy is identical to active occupancy.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts_with_inactive(
        dp_rank: u32,
        active_decode_blocks: u64,
        inactive_decode_blocks: u64,
        total_blocks: u64,
        running_requests: u64,
        waiting_requests: u64,
        vllm_preemptions_total: u64,
        sglang_cache_hit_tokens: u64,
        sglang_cache_total_tokens: u64,
    ) -> Self {
        let gpu_cache_usage_perc = if total_blocks == 0 {
            0.0
        } else {
            active_decode_blocks as f64 / total_blocks as f64
        };
        let physical_gpu_cache_usage_perc = if total_blocks == 0 {
            0.0
        } else {
            active_decode_blocks.saturating_add(inactive_decode_blocks) as f64 / total_blocks as f64
        };
        Self {
            dp_rank,
            active_decode_blocks,
            inactive_decode_blocks,
            total_blocks,
            kv_cache_used_bytes: None,
            kv_cache_capacity_bytes: None,
            kv_cache_cached_bytes: None,
            gpu_cache_usage_perc,
            physical_gpu_cache_usage_perc,
            running_requests,
            waiting_requests,
            vllm_preemptions_total,
            sglang_cache_hit_tokens,
            sglang_cache_total_tokens,
            sglang_token_usage: 0.0,
        }
    }
}

/// A request's admission into a pass.
#[derive(Debug, Clone)]
pub struct AdmissionEvent {
    pub uuid: Uuid,
    /// Prompt tokens the request reuses from all KV-cache tiers.
    pub reused_input_tokens: usize,
    /// Which tiers they came from, when the scheduler tracks it.
    pub cache_tier_attribution: Option<CacheTierAttribution>,
}

/// What one scheduler pass produced, from [`Scheduler::resolve_pass`].
///
/// Build it with [`Self::new`]; the fields a scheduler outside this crate may
/// set are public, and more can be added.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EnginePassResult {
    pub(crate) forward_time: ForwardTime,
    /// All requests the pass carries, including those with no output. Supplied
    /// schedulers must populate this so cancellation waits for the pass to end
    /// before reporting quiescence; see [`Scheduler::resolve_pass`].
    pub committed_requests: Vec<Uuid>,
    /// Requests that the forward this pass observes ran or kept KV for
    /// (SGLang host loop); empty otherwise.
    pub(crate) observed_requests: Vec<Uuid>,
    /// When the pass's forward ends.
    pub end_ms: f64,
    /// Modeled pass boundary with serial batch selection excluded, when charged.
    pub(crate) end_without_selection_ms: Option<f64>,
    /// Scheduler-owned same-timestamp convergence status. This is not an
    /// externally observable effect or ordinary progress.
    pub(crate) same_timestamp_retry: SameTimestampRetry,
    #[cfg(test)]
    pub(crate) completed_requests: usize,
    /// The tokens and completions of the pass, released when its forward
    /// ends.
    pub output_signals: Vec<OutputSignal>,
    /// The requests the pass admits. The replay counts a request's tokens
    /// and completion only once it has been admitted.
    pub admissions: Vec<AdmissionEvent>,
    pub(crate) g1_prefix_cache_lookup: Option<crate::engine::PrefixCacheLookupCounts>,
    /// KV-pressure actions committed while selecting this pass.
    pub(crate) pressure_events: Vec<PressureEvent>,
    pub(crate) lifecycle_events: Vec<SchedulerLifecycleEvent>,
    pub(crate) mocker_metrics: MockerMetrics,
    /// Controls when replay/live schedulers should expose this pass's buffered
    /// KV events to the event observer or publisher sink.
    pub(crate) kv_event_visibility: KvEventVisibility,
    /// Observer-visible KV events emitted during this pass.
    pub(crate) kv_events: Vec<KvEvent>,
    /// Forward pass metrics snapshot for this iteration.
    pub(crate) fpm: Option<ForwardPassSnapshot>,
    /// Tokens the pass's decode accepted and the request-forwards behind
    /// them; a plain decode accepts one token per request. The replay
    /// averages these into `avg_accept_length` and skips a pass with none.
    pub decode_acceptance: DecodeAcceptance,
    /// vLLM `launch`: when the engine loop returns the previous pass's
    /// outputs, after launching this pass. `None` when the previous pass's
    /// outputs left at its end.
    pub(crate) previous_returned_ms: Option<f64>,
}

impl EnginePassResult {
    /// Set this pass's scheduling statistics for replay observers and scaling
    /// policies. Report the work selected for this pass and the requests still
    /// queued after selection, even when the scheduler prices the pass itself.
    /// `duration_ms` is the forward duration, excluding time waiting at an
    /// attention-DP barrier. This does not change the pass's `end_ms` or price.
    pub fn set_forward_pass_metrics(&mut self, metrics: ForwardPassMetrics) {
        self.fpm = Some(ForwardPassSnapshot {
            num_prefill_requests: metrics.num_prefill_requests,
            sum_prefill_tokens: metrics.sum_prefill_tokens,
            var_prefill_length: metrics.var_prefill_length,
            sum_prefill_kv_tokens: metrics.sum_prefill_kv_tokens,
            num_decode_requests: metrics.num_decode_requests,
            sum_decode_kv_tokens: metrics.sum_decode_kv_tokens,
            var_decode_kv_tokens: metrics.var_decode_kv_tokens,
            num_queued_prefill: metrics.num_queued_prefill,
            sum_queued_prefill_tokens: metrics.sum_queued_prefill_tokens,
            var_queued_prefill_length: metrics.var_queued_prefill_length,
            num_queued_decode: metrics.num_queued_decode,
            sum_queued_decode_kv_tokens: metrics.sum_queued_decode_kv_tokens,
            var_queued_decode_kv_tokens: metrics.var_queued_decode_kv_tokens,
            wall_time_secs: metrics.duration_ms / 1_000.0,
        });
    }

    /// A pass whose forward ends at `end_ms` and yields `output_signals`.
    /// For a supplied [`Scheduler`], the forward spans from the `now_ms`
    /// passed to `schedule` through `end_ms`. Replay uses that duration to
    /// account for attention-DP wait when the scheduler prices its own pass.
    pub fn new(end_ms: f64, output_signals: Vec<OutputSignal>) -> Self {
        Self {
            forward_time: ForwardTime::default(),
            committed_requests: Vec::new(),
            observed_requests: Vec::new(),
            end_ms,
            end_without_selection_ms: None,
            same_timestamp_retry: SameTimestampRetry::NotApplicable,
            #[cfg(test)]
            completed_requests: output_signals
                .iter()
                .filter(|signal| signal.completed)
                .count(),
            output_signals,
            admissions: Vec::new(),
            g1_prefix_cache_lookup: None,
            pressure_events: Vec::new(),
            lifecycle_events: Vec::new(),
            mocker_metrics: MockerMetrics::default(),
            kv_event_visibility: KvEventVisibility::PassEnd,
            kv_events: Vec::new(),
            fpm: None,
            decode_acceptance: DecodeAcceptance::default(),
            previous_returned_ms: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvEventVisibility {
    /// Expose buffered KV events when the pass finishes, before output flush.
    PassEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdmissionStage {
    Materialized,
    PendingDestinationHead,
    FreshKv,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AdmissionInvariant {
    pending_destination: bool,
}

impl AdmissionInvariant {
    pub(crate) fn new(pending_destination: bool) -> Self {
        Self {
            pending_destination,
        }
    }

    pub(crate) fn stage_for(self, materialized: bool) -> AdmissionStage {
        if materialized {
            AdmissionStage::Materialized
        } else if self.pending_destination {
            AdmissionStage::PendingDestinationHead
        } else {
            AdmissionStage::FreshKv
        }
    }
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum EngineCore {
    /// vLLM and TRT-LLM. Its per-pass and command methods are called through
    /// the scheduler interface by static dispatch, so the built-in core costs
    /// what a direct call does.
    Vllm(VllmCore),
    Sglang(SglangCore),
    /// Any other scheduler behind the interface, from
    /// `EngineFactory::with_scheduler`. The replay's shared tiers and
    /// observers are not wired into it.
    Custom(Box<dyn Scheduler>),
}

/// Reject work from a supplied scheduler whose totals disagree with its
/// per-request shapes. Providers price the totals and report the shapes, so
/// a mismatch would be priced in one mode and rejected in another.
fn ensure_consistent_work(work: &RankWork) -> anyhow::Result<()> {
    if let Some(prefill) = &work.prefill {
        let (new, prefix) = prefill
            .requests
            .iter()
            .fold((0, 0), |(new, prefix), request| {
                (new + request.0, prefix + request.1)
            });
        anyhow::ensure!(
            (prefill.requests.len(), new, prefix)
                == (
                    prefill.totals.batch_size,
                    prefill.totals.new_tokens,
                    prefill.totals.prefix_tokens
                ),
            "prefill work totals {:?} disagree with its {} requests ({new} new and {prefix} \
             prefix tokens)",
            prefill.totals,
            prefill.requests.len()
        );
    }
    if let Some(decode) = &work.decode {
        let lengths: usize = decode.lengths.iter().sum();
        anyhow::ensure!(
            decode.lengths.len() == decode.batch_size
                && decode.widths.len() == decode.batch_size
                && lengths == decode.active_kv_tokens
                && decode.lengths.iter().all(|length| *length > 0)
                && lengths.checked_div(decode.batch_size) == Some(decode.mean_context_length)
                && (decode.widths.iter()).all(|width| (1..=decode.verify_width).contains(width)),
            "decode work of {} requests, {} KV tokens, mean context {} and verify width {} \
             disagrees with its lengths {:?} (each including its current token) and widths {:?}",
            decode.batch_size,
            decode.active_kv_tokens,
            decode.mean_context_length,
            decode.verify_width,
            decode.lengths,
            decode.widths
        );
    }
    Ok(())
}

impl EngineCore {
    pub(crate) fn prepare_group_pass(&mut self, wave_step: u64) {
        match self {
            Self::Sglang(core) => core.prepare_group_pass(wave_step),
            Self::Vllm(core) => core.begin_group_pass(),
            Self::Custom(_) => {}
        }
    }

    pub(crate) fn prefill_in_pass(&self) -> bool {
        match self {
            Self::Sglang(core) => core.prefill_in_pass(),
            Self::Vllm(_) => false,
            Self::Custom(_) => false,
        }
    }

    pub(crate) fn model_work_in_pass(&self) -> bool {
        match self {
            Self::Sglang(core) => core.model_work_in_pass(),
            Self::Vllm(core) => core.model_work_in_pass(),
            Self::Custom(_) => false,
        }
    }

    /// Duration of the last resolved SGLang forward, excluding preselection waits.
    pub(crate) fn last_forward_ms(&self) -> Option<f64> {
        match self {
            Self::Sglang(core) => core.last_forward_ms(),
            Self::Vllm(_) => None,
            Self::Custom(_) => None,
        }
    }

    pub(crate) fn finish_group_pass(&mut self, any_rank_prefilled: bool, any_rank_ran_model: bool) {
        match self {
            Self::Sglang(core) => core.finish_group_pass(any_rank_prefilled, any_rank_ran_model),
            Self::Vllm(core) => core.finish_group_pass(any_rank_ran_model),
            Self::Custom(_) => {}
        }
    }

    pub(crate) fn set_g3_offload(
        &mut self,
        registry: crate::engine::g3_offload::SharedG3Tier,
        node: usize,
    ) {
        match self {
            Self::Vllm(core) => core.set_g3_offload(registry, node),
            Self::Sglang(_) | Self::Custom(_) => {}
        }
    }

    /// The rank's own G2 for peers to pull from; `None` for SGLang.
    pub(crate) fn set_kvcr(
        &mut self,
        registry: crate::engine::kvcr::SharedKvcrRegistry,
        rank: KvHintSource,
        gpus_per_rank: usize,
    ) -> Option<anyhow::Result<HostTierHandle>> {
        match self {
            Self::Vllm(core) => Some(core.set_kvcr(registry, rank, gpus_per_rank)),
            Self::Sglang(_) | Self::Custom(_) => None,
        }
    }

    pub(crate) fn set_host_offload_observer(&mut self, observer: Arc<dyn HostOffloadObserver>) {
        match self {
            Self::Vllm(core) => core.set_host_offload_observer(observer),
            Self::Sglang(core) => core.set_host_offload_observer(observer),
            Self::Custom(_) => {}
        }
    }

    #[cfg(test)]
    pub(crate) fn receive(&mut self, request: DirectRequest) -> Uuid {
        match self {
            Self::Vllm(core) => core.receive(request),
            Self::Custom(_) => unreachable!("tests build the native cores"),
            Self::Sglang(core) => core.receive(request),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::Vllm(core) => core.is_empty(),
            Self::Custom(_) => unreachable!("tests build the native cores"),
            Self::Sglang(core) => core.is_empty(),
        }
    }

    pub(crate) fn is_drained(&self) -> bool {
        match self {
            Self::Vllm(core) => Scheduler::is_drained(core),
            Self::Custom(core) => core.is_drained(),
            Self::Sglang(core) => core.is_drained(),
        }
    }

    pub(crate) fn has_deferred_cancellation(&self, request_id: Uuid) -> bool {
        match self {
            Self::Vllm(_) | Self::Custom(_) => false,
            Self::Sglang(core) => core.has_deferred_cancellation(request_id),
        }
    }

    pub(crate) fn is_ready(&self) -> bool {
        match self {
            Self::Vllm(core) => Scheduler::has_requests(core),
            Self::Custom(core) => core.has_requests(),
            Self::Sglang(core) => core.is_ready(),
        }
    }

    pub(crate) fn next_internal_deadline_ms(&self) -> Option<f64> {
        match self {
            Self::Vllm(core) => Scheduler::next_internal_deadline_ms(core),
            Self::Custom(core) => core.next_internal_deadline_ms(),
            Self::Sglang(core) => core.next_internal_deadline_ms(),
        }
    }

    pub(crate) fn process_internal_work(&mut self, now_ms: f64) {
        match self {
            Self::Vllm(core) => Scheduler::process_internal_work(core, now_ms),
            Self::Custom(core) => core.process_internal_work(now_ms),
            Self::Sglang(core) => core.process_internal_work(now_ms),
        }
    }

    pub(crate) fn complete_engine_boundary(&mut self, now_ms: f64) {
        match self {
            Self::Vllm(core) => Scheduler::update_from_output(core, now_ms),
            Self::Custom(core) => core.update_from_output(now_ms),
            Self::Sglang(core) => core.complete_engine_boundary(now_ms),
        }
    }

    pub(crate) fn waiting_for_external_command(&self) -> bool {
        match self {
            Self::Vllm(core) => Scheduler::waiting_for_external_command(core),
            Self::Custom(core) => core.waiting_for_external_command(),
            Self::Sglang(core) => core.waiting_for_external_command(),
        }
    }

    #[cfg(test)]
    pub(crate) fn apply_command(
        &mut self,
        command: SchedulerCommand,
    ) -> anyhow::Result<SchedulerCommandResult> {
        match self {
            Self::Vllm(core) => {
                interface::apply_command(core, command, true, None).map(|effects| effects.result)
            }
            Self::Custom(core) => interface::apply_command(core.as_mut(), command, true, None)
                .map(|effects| effects.result),
            Self::Sglang(core) => core.apply_command(command),
        }
    }

    #[cfg(test)]
    pub(crate) fn apply_command_effects(
        &mut self,
        command: SchedulerCommand,
        allow_destination_admission: bool,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        match self {
            Self::Vllm(core) => {
                interface::apply_command(core, command, allow_destination_admission, None)
            }
            Self::Custom(core) => {
                interface::apply_command(core.as_mut(), command, allow_destination_admission, None)
            }
            Self::Sglang(core) => core.apply_command_effects(command, allow_destination_admission),
        }
    }

    pub(crate) fn apply_command_effects_at(
        &mut self,
        command: SchedulerCommand,
        allow_destination_admission: bool,
        now_ms: f64,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        match self {
            Self::Vllm(core) => {
                interface::apply_command(core, command, allow_destination_admission, Some(now_ms))
            }
            Self::Custom(core) => interface::apply_command(
                core.as_mut(),
                command,
                allow_destination_admission,
                Some(now_ms),
            ),
            Self::Sglang(core) => {
                core.apply_command_effects_at(command, allow_destination_admission, Some(now_ms))
            }
        }
    }

    pub(crate) fn retry_pending_destinations(&mut self) -> Vec<SchedulerLifecycleEvent> {
        match self {
            Self::Vllm(core) => Scheduler::retry_pending_destinations(core),
            Self::Custom(core) => core.retry_pending_destinations(),
            Self::Sglang(core) => core.retry_pending_destinations(),
        }
    }

    pub(crate) fn drain_kv_events(&self) -> Vec<KvEvent> {
        match self {
            Self::Vllm(core) => Scheduler::drain_kv_events(core),
            Self::Custom(core) => core.drain_kv_events(),
            Self::Sglang(core) => core.drain_kv_events(),
        }
    }

    #[cfg(test)]
    pub(crate) fn num_requests(&self) -> usize {
        match self {
            Self::Vllm(core) => core.num_requests(),
            Self::Custom(_) => unreachable!("tests build the native cores"),
            Self::Sglang(core) => core.num_requests(),
        }
    }

    #[cfg(test)]
    pub(crate) fn execute_hidden_pass(&mut self, now_ms: f64) -> EnginePassResult {
        self.try_execute_hidden_pass(now_ms)
            .expect("engine hidden scheduler pass failed")
    }

    #[cfg(test)]
    pub(crate) fn try_execute_hidden_pass(
        &mut self,
        now_ms: f64,
    ) -> anyhow::Result<EnginePassResult> {
        match self {
            Self::Vllm(core) => core.try_execute_hidden_pass(now_ms),
            Self::Custom(_) => unreachable!("tests build the native cores"),
            Self::Sglang(core) => core.try_execute_hidden_pass(now_ms),
        }
    }

    /// Commit one pass's scheduling and return its model work, leaving the
    /// pass unpriced until [`Self::resolve_pass`].
    pub(crate) fn schedule_pass(
        &mut self,
        now_ms: f64,
        throttle_prefills: bool,
    ) -> anyhow::Result<RankWork> {
        match self {
            Self::Vllm(core) => Scheduler::schedule(core, now_ms, throttle_prefills),
            Self::Custom(core) => {
                let work = core.schedule(now_ms, throttle_prefills)?;
                ensure_consistent_work(&work)?;
                Ok(work)
            }
            Self::Sglang(core) => core.schedule_pass(None, now_ms),
        }
    }

    /// Finish the scheduled pass with a group iteration's shared price, or
    /// with the core's own phase pricing when `iteration` is `None`.
    pub(crate) fn resolve_pass(
        &mut self,
        iteration: Option<&IterationMs>,
    ) -> anyhow::Result<EnginePassResult> {
        match self {
            Self::Vllm(core) => Scheduler::resolve_pass(core, iteration),
            Self::Custom(core) => core.resolve_pass(iteration),
            Self::Sglang(core) => core.resolve_pass(iteration),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::HandoffId;
    use crate::engine::common::protocols::{EngineType, MockEngineArgs, SglangArgs, WorkerType};

    #[test]
    fn supplied_work_is_rejected_when_one_derived_field_is_wrong() {
        use crate::engine::{DecodeWork, PrefillTotals, PrefillWork};
        let totals = PrefillTotals {
            batch_size: 2,
            new_tokens: 5,
            prefix_tokens: 3,
        };
        let mut base = RankWork::idle(0);
        base.prefill = Some(PrefillWork::new(totals, vec![(2, 3, 9), (3, 0, 3)]));
        base.decode = Some(DecodeWork::new(2, 6, 3, 64, vec![2, 4], vec![1, 2], 2));
        ensure_consistent_work(&base).unwrap();

        // Each row breaks one field of otherwise consistent work.
        type Break = fn(&mut PrefillWork, &mut DecodeWork);
        let rows: [(&str, Break); 9] = [
            ("prefill requests", |prefill, _| {
                prefill.totals.batch_size = 1
            }),
            ("prefill new tokens", |prefill, _| {
                prefill.totals.new_tokens = 6
            }),
            ("prefill prefix tokens", |prefill, _| {
                prefill.requests[0].1 = 0
            }),
            ("decode lengths", |_, decode| decode.batch_size = 3),
            ("decode widths", |_, decode| decode.widths = vec![1]),
            ("decode KV tokens", |_, decode| decode.active_kv_tokens = 7),
            ("zero length", |_, decode| decode.lengths = vec![0, 6]),
            ("mean context", |_, decode| decode.mean_context_length = 4),
            ("width above verify width", |_, decode| {
                decode.verify_width = 1
            }),
        ];
        for (name, break_one) in rows {
            let mut work = base.clone();
            break_one(
                work.prefill.as_mut().unwrap(),
                work.decode.as_mut().unwrap(),
            );
            let error = ensure_consistent_work(&work).expect_err(name).to_string();
            assert!(error.contains("disagree"), "{name}: {error}");
        }
        let mut zero_width = base.clone();
        zero_width.decode.as_mut().unwrap().widths = vec![0, 2];
        assert!(ensure_consistent_work(&zero_width).is_err());
    }

    fn test_core_args(
        engine_type: EngineType,
        worker_type: WorkerType,
        blocks: usize,
    ) -> MockEngineArgs {
        MockEngineArgs::builder()
            .engine_type(engine_type)
            .block_size(4)
            .num_gpu_blocks(blocks)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(1))
            .enable_prefix_caching(true)
            .worker_type(worker_type)
            .sglang(Some(SglangArgs {
                num_reserved_decode_tokens: Some(0),
                ..Default::default()
            }))
            .speedup_ratio(0.0)
            .build()
            .unwrap()
    }

    fn core(engine_type: EngineType, worker_type: WorkerType, blocks: usize) -> EngineCore {
        let args = test_core_args(engine_type, worker_type, blocks);
        match engine_type {
            EngineType::Vllm | EngineType::Trtllm => EngineCore::Vllm(VllmCore::new(args)),
            EngineType::Sglang => EngineCore::Sglang(SglangCore::new(args)),
        }
    }

    fn request(uuid: Uuid, tokens: Vec<u32>) -> DirectRequest {
        DirectRequest {
            tokens,
            max_output_tokens: 2,
            uuid: Some(uuid),
            arrival_timestamp_ms: None,
            ..Default::default()
        }
    }

    #[test]
    fn physical_cache_usage_includes_inactive_blocks_without_changing_legacy_usage() {
        let legacy = MockerMetrics::from_parts(0, 4, 10, 1, 2, 3, 5, 8);
        assert_eq!(legacy.inactive_decode_blocks, 0);
        assert_eq!(legacy.gpu_cache_usage_perc, 0.4);
        assert_eq!(legacy.physical_gpu_cache_usage_perc, 0.4);
        assert_eq!(legacy.sglang_token_usage, 0.0);

        let with_inactive = MockerMetrics::from_parts_with_inactive(0, 4, 3, 10, 1, 2, 3, 5, 8);
        assert_eq!(with_inactive.gpu_cache_usage_perc, 0.4);
        assert_eq!(with_inactive.physical_gpu_cache_usage_perc, 0.7);
    }

    fn destination_reservation_attempts(core: &EngineCore) -> usize {
        match core {
            EngineCore::Vllm(core) => core.destination_reservation_attempts(),
            EngineCore::Sglang(core) => core.destination_reservation_attempts(),
            EngineCore::Custom(_) => unreachable!("tests build the native cores"),
        }
    }

    fn request_metrics(core: &EngineCore) -> MockerMetrics {
        match core {
            EngineCore::Vllm(core) => core.mocker_metrics(),
            EngineCore::Sglang(core) => core.mocker_metrics(),
            EngineCore::Custom(core) => core.make_stats(),
        }
    }

    #[test]
    fn request_cancellation_removes_waiting_and_running_requests_for_each_engine() {
        for (case, engine_type) in [EngineType::Vllm, EngineType::Sglang]
            .into_iter()
            .enumerate()
        {
            let mut core = core(engine_type, WorkerType::Aggregated, 16);
            let waiting_id = Uuid::from_u128(20_000 + case as u128);
            core.receive(request(waiting_id, (0..4).collect()));
            assert_eq!(request_metrics(&core).waiting_requests, 1);
            assert_eq!(
                core.apply_command(SchedulerCommand::CancelRequest {
                    request_id: waiting_id,
                })
                .unwrap(),
                SchedulerCommandResult::Applied
            );
            assert_eq!(
                core.apply_command(SchedulerCommand::CancelRequest {
                    request_id: waiting_id,
                })
                .unwrap(),
                SchedulerCommandResult::Noop
            );
            assert_eq!(core.num_requests(), 0);

            let running_id = Uuid::from_u128(20_100 + case as u128);
            // A partial last prompt page stays request-owned, even when complete pages are cached.
            let mut running_request = request(running_id, (100..109).collect());
            running_request.max_output_tokens = 32;
            core.receive(running_request);
            core.execute_hidden_pass(0.0);
            assert_eq!(request_metrics(&core).running_requests, 1);
            let active_blocks_before_cancel = request_metrics(&core).active_decode_blocks;
            assert!(
                active_blocks_before_cancel > 0,
                "{engine_type:?} running request should own KV blocks"
            );
            assert_eq!(
                core.apply_command(SchedulerCommand::CancelRequest {
                    request_id: running_id,
                })
                .unwrap(),
                SchedulerCommandResult::Applied
            );
            assert_eq!(core.num_requests(), 0);
            let active_blocks_after_cancel = request_metrics(&core).active_decode_blocks;
            assert!(
                active_blocks_after_cancel < active_blocks_before_cancel,
                "{engine_type:?} cancellation should release request-owned KV blocks"
            );
            if engine_type == EngineType::Vllm {
                assert_eq!(active_blocks_after_cancel, 0);
            }
        }
    }
    #[test]
    fn welford_acc_empty() {
        let acc = WelfordAcc::default();
        assert_eq!(acc.count, 0);
        assert_eq!(acc.sum, 0.0);
        assert_eq!(acc.variance(), 0.0);
    }

    #[test]
    fn welford_acc_single_value() {
        let mut acc = WelfordAcc::default();
        acc.add(42.0);
        assert_eq!(acc.count, 1);
        assert_eq!(acc.sum, 42.0);
        assert_eq!(acc.variance(), 0.0);
    }

    #[test]
    fn welford_acc_population_variance() {
        let mut acc = WelfordAcc::default();
        // Values: 2, 4, 4, 4, 5, 5, 7, 9
        // Mean = 5, Population variance = 4.0
        for v in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            acc.add(v);
        }
        assert_eq!(acc.count, 8);
        assert_eq!(acc.sum, 40.0);
        assert!((acc.variance() - 4.0).abs() < 1e-10);
    }

    #[test]
    fn welford_acc_matches_python() {
        // Reproduce the Python WelfordAccumulator behavior:
        // values = [100, 200, 300], mean = 200,
        // population variance = ((100-200)^2 + (200-200)^2 + (300-200)^2) / 3
        //                     = (10000 + 0 + 10000) / 3 = 6666.666...
        let mut acc = WelfordAcc::default();
        acc.add(100.0);
        acc.add(200.0);
        acc.add(300.0);
        assert_eq!(acc.count, 3);
        assert_eq!(acc.sum, 600.0);
        let expected = 20000.0 / 3.0;
        assert!(
            (acc.variance() - expected).abs() < 1e-10,
            "expected {expected}, got {}",
            acc.variance()
        );
    }

    #[test]
    fn unavailable_destination_keeps_source_held_until_both_owners_are_cancelled() {
        for (case, engine_type) in [EngineType::Vllm, EngineType::Sglang]
            .into_iter()
            .enumerate()
        {
            let mut source = core(engine_type, WorkerType::Prefill, 8);
            let mut destination = core(engine_type, WorkerType::Decode, 2);
            let held_handoff = HandoffId::from(Uuid::from_u128(30_000 + case as u128));
            let capacity_handoff = HandoffId::from(Uuid::from_u128(30_100 + case as u128));
            let request_id = Uuid::from_u128(30_200 + case as u128);

            assert!(matches!(
                destination
                    .apply_command(SchedulerCommand::ReserveDestination {
                        handoff_id: capacity_handoff,
                        request: request(
                            Uuid::from_u128(30_300 + case as u128),
                            (100..108).collect(),
                        ),
                    })
                    .unwrap(),
                SchedulerCommandResult::DestinationAccepted { .. }
            ));
            source
                .apply_command(SchedulerCommand::SubmitHandoffPrefill {
                    handoff_id: held_handoff,
                    request: request(request_id, (0..8).collect()),
                })
                .unwrap();
            let mut now_ms = 0.0;
            for _ in 0..8 {
                let pass = source.execute_hidden_pass(now_ms);
                now_ms = pass.end_ms;
                if source.is_empty() {
                    break;
                }
            }
            assert!(source.is_empty());
            assert!(!source.is_drained());

            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::ReserveDestination {
                        handoff_id: held_handoff,
                        request: request(request_id, (0..4).collect()),
                    })
                    .unwrap(),
                SchedulerCommandResult::DestinationAccepted { request_id }
            );
            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::CancelDestination {
                        handoff_id: held_handoff,
                    })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::CancelDestination {
                        handoff_id: capacity_handoff,
                    })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            assert_eq!(
                source
                    .apply_command(SchedulerCommand::CancelSource {
                        handoff_id: held_handoff,
                    })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            assert!(source.is_empty());
            assert!(source.is_drained());
            assert!(destination.is_empty());
            assert!(destination.is_drained());
        }
    }

    #[test]
    fn destination_cancellation_retries_the_blocked_fifo_head() {
        for (case, engine_type) in [EngineType::Vllm, EngineType::Sglang]
            .into_iter()
            .enumerate()
        {
            let mut destination = core(engine_type, WorkerType::Decode, 2);
            let first_handoff = HandoffId::from(Uuid::from_u128(35_000 + case as u128));
            let second_handoff = HandoffId::from(Uuid::from_u128(35_100 + case as u128));
            let second_request = Uuid::from_u128(35_200 + case as u128);

            let first = destination
                .apply_command_effects(
                    SchedulerCommand::ReserveDestination {
                        handoff_id: first_handoff,
                        request: request(
                            Uuid::from_u128(35_300 + case as u128),
                            (100..108).collect(),
                        ),
                    },
                    true,
                )
                .unwrap();
            assert!(matches!(
                first.lifecycle_events.as_slice(),
                [SchedulerLifecycleEvent::DestinationReserved {
                    handoff_id,
                    ..
                }] if *handoff_id == first_handoff
            ));

            let second = destination
                .apply_command_effects(
                    SchedulerCommand::ReserveDestination {
                        handoff_id: second_handoff,
                        request: request(second_request, (200..204).collect()),
                    },
                    true,
                )
                .unwrap();
            assert!(second.lifecycle_events.is_empty());

            let canceled = destination
                .apply_command_effects(
                    SchedulerCommand::CancelDestination {
                        handoff_id: first_handoff,
                    },
                    true,
                )
                .unwrap();
            assert_eq!(canceled.result, SchedulerCommandResult::Applied);
            assert!(matches!(
                canceled.lifecycle_events.as_slice(),
                [SchedulerLifecycleEvent::DestinationReserved {
                    handoff_id,
                    request_id,
                    ..
                }] if *handoff_id == second_handoff && *request_id == second_request
            ));
        }
    }

    #[test]
    fn blocked_destination_head_prevents_fresh_kv_admission_without_spinning() {
        for (case, engine_type) in [EngineType::Vllm, EngineType::Sglang]
            .into_iter()
            .enumerate()
        {
            let mut destination = core(engine_type, WorkerType::Decode, 4);
            let owner_handoff = HandoffId::from(Uuid::from_u128(36_000 + case as u128));
            let blocked_handoff = HandoffId::from(Uuid::from_u128(36_100 + case as u128));
            let owner_request = Uuid::from_u128(36_200 + case as u128);
            let fresh_request = Uuid::from_u128(36_400 + case as u128);

            let owner = destination
                .apply_command_effects(
                    SchedulerCommand::ReserveDestination {
                        handoff_id: owner_handoff,
                        request: request(owner_request, (100..108).collect()),
                    },
                    true,
                )
                .unwrap();
            assert_eq!(owner.lifecycle_events.len(), 1);
            let occupied_before = request_metrics(&destination).active_decode_blocks;
            assert!(occupied_before > 0);

            let blocked = destination
                .apply_command_effects(
                    SchedulerCommand::ReserveDestination {
                        handoff_id: blocked_handoff,
                        request: request(
                            Uuid::from_u128(36_300 + case as u128),
                            (200..212).collect(),
                        ),
                    },
                    true,
                )
                .unwrap();
            assert!(blocked.lifecycle_events.is_empty());
            assert!(destination.is_empty());
            assert!(!destination.is_drained());
            let pending_only = destination.execute_hidden_pass(0.0);
            assert_eq!(pending_only.end_ms, 0.0);
            assert!(pending_only.admissions.is_empty());
            assert!(pending_only.output_signals.is_empty());

            destination.receive(request(fresh_request, (300..304).collect()));
            let pass = destination.execute_hidden_pass(0.0);
            assert!(pass.admissions.is_empty());
            assert!(pass.output_signals.is_empty());
            assert_eq!(pass.end_ms, 0.0);
            assert_eq!(destination.num_requests(), 1);
            let occupied_after = request_metrics(&destination).active_decode_blocks;
            assert_eq!(occupied_after, occupied_before);

            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::ActivateDestination {
                        handoff_id: owner_handoff,
                    })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            let materialized = destination.execute_hidden_pass(0.0);
            assert!(
                materialized
                    .admissions
                    .iter()
                    .any(|admission| admission.uuid == owner_request)
            );
            assert!(
                materialized
                    .admissions
                    .iter()
                    .all(|admission| admission.uuid != fresh_request)
            );

            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::CancelDestination {
                        handoff_id: blocked_handoff,
                    })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::CancelDestination {
                        handoff_id: owner_handoff,
                    })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            let fresh = destination.execute_hidden_pass(1.0);
            assert!(
                fresh
                    .admissions
                    .iter()
                    .any(|admission| admission.uuid == fresh_request)
            );
        }
    }

    #[test]
    fn unchanged_capacity_generation_does_not_reprobe_pending_destination() {
        for (case, engine_type) in [EngineType::Vllm, EngineType::Sglang]
            .into_iter()
            .enumerate()
        {
            let mut destination = core(engine_type, WorkerType::Decode, 2);
            let owner_handoff = HandoffId::from(Uuid::from_u128(36_500 + case as u128));
            let pending_handoff = HandoffId::from(Uuid::from_u128(36_600 + case as u128));
            let pending_request = Uuid::from_u128(36_700 + case as u128);

            let owner = destination
                .apply_command_effects(
                    SchedulerCommand::ReserveDestination {
                        handoff_id: owner_handoff,
                        request: request(Uuid::from_u128(36_800 + case as u128), (0..8).collect()),
                    },
                    true,
                )
                .unwrap();
            assert_eq!(owner.lifecycle_events.len(), 1);
            let pending = destination
                .apply_command_effects(
                    SchedulerCommand::ReserveDestination {
                        handoff_id: pending_handoff,
                        request: request(pending_request, (100..104).collect()),
                    },
                    true,
                )
                .unwrap();
            assert!(pending.lifecycle_events.is_empty());

            let attempts_after_initial_failure = destination_reservation_attempts(&destination);
            for _ in 0..3 {
                assert!(destination.retry_pending_destinations().is_empty());
            }
            assert_eq!(
                destination_reservation_attempts(&destination),
                attempts_after_initial_failure
            );

            let cancellation = destination
                .apply_command_effects(
                    SchedulerCommand::CancelDestination {
                        handoff_id: owner_handoff,
                    },
                    true,
                )
                .unwrap();
            assert!(matches!(
                cancellation.lifecycle_events.as_slice(),
                [SchedulerLifecycleEvent::DestinationReserved {
                    handoff_id,
                    request_id,
                    ..
                }] if *handoff_id == pending_handoff && *request_id == pending_request
            ));
            assert_eq!(
                destination_reservation_attempts(&destination),
                attempts_after_initial_failure + 1
            );
            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::CancelDestination {
                        handoff_id: pending_handoff,
                    })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
        }
    }

    #[test]
    fn vllm_prebuilt_waiting_request_runs_before_blocked_pending_destination() {
        let mut destination = core(EngineType::Vllm, WorkerType::Decode, 4);
        let ready_handoff = HandoffId::from(Uuid::from_u128(36_900));
        let pending_handoff = HandoffId::from(Uuid::from_u128(36_901));
        let ready_request = Uuid::from_u128(36_902);
        let pending_request = Uuid::from_u128(36_903);
        let fresh_request = Uuid::from_u128(36_904);

        destination.receive(request(fresh_request, (200..204).collect()));

        assert_eq!(
            destination
                .apply_command(SchedulerCommand::ReserveDestination {
                    handoff_id: ready_handoff,
                    request: request(ready_request, (0..8).collect()),
                })
                .unwrap(),
            SchedulerCommandResult::DestinationAccepted {
                request_id: ready_request
            }
        );
        assert_eq!(
            destination
                .apply_command(SchedulerCommand::ActivateDestination {
                    handoff_id: ready_handoff,
                })
                .unwrap(),
            SchedulerCommandResult::Applied
        );
        let pending = destination
            .apply_command_effects(
                SchedulerCommand::ReserveDestination {
                    handoff_id: pending_handoff,
                    request: request(pending_request, (100..112).collect()),
                },
                true,
            )
            .unwrap();
        assert!(pending.lifecycle_events.is_empty());

        let first_pass = destination.execute_hidden_pass(0.0);
        assert!(
            first_pass
                .admissions
                .iter()
                .any(|admission| admission.uuid == ready_request)
        );
        assert!(
            first_pass
                .admissions
                .iter()
                .all(|admission| admission.uuid != fresh_request)
        );

        let mut reservation_events = Vec::new();
        for now_ms in 1..=4 {
            destination.execute_hidden_pass(f64::from(now_ms));
            reservation_events.extend(destination.retry_pending_destinations());
            if !reservation_events.is_empty() {
                break;
            }
        }
        assert!(matches!(
            reservation_events.as_slice(),
            [SchedulerLifecycleEvent::DestinationReserved {
                handoff_id,
                request_id,
                ..
            }] if *handoff_id == pending_handoff && *request_id == pending_request
        ));
        assert_eq!(
            destination
                .apply_command(SchedulerCommand::CancelDestination {
                    handoff_id: pending_handoff,
                })
                .unwrap(),
            SchedulerCommandResult::Applied
        );
    }

    #[test]
    fn activated_waiting_destination_cancels_without_consuming_the_running_slot() {
        for (case, engine_type) in [EngineType::Vllm, EngineType::Sglang]
            .into_iter()
            .enumerate()
        {
            let mut destination = core(engine_type, WorkerType::Decode, 16);
            let handoff_id = HandoffId::from(Uuid::from_u128(38_000 + case as u128));
            let request_id = Uuid::from_u128(38_100 + case as u128);
            let reserved = destination
                .apply_command_effects(
                    SchedulerCommand::ReserveDestination {
                        handoff_id,
                        request: request(request_id, (0..8).collect()),
                    },
                    true,
                )
                .unwrap();
            assert_eq!(reserved.lifecycle_events.len(), 1);
            let reserved_occupancy = request_metrics(&destination).active_decode_blocks;
            assert!(reserved_occupancy > 0);

            destination.receive(DirectRequest {
                tokens: (100..108).collect(),
                max_output_tokens: 8,
                uuid: Some(Uuid::from_u128(38_200 + case as u128)),
                ..Default::default()
            });
            let pass = destination.execute_hidden_pass(0.0);
            assert_eq!(pass.admissions.len(), 1);
            let before_activation = request_metrics(&destination).active_decode_blocks;
            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::ActivateDestination { handoff_id })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            let activated_occupancy = request_metrics(&destination).active_decode_blocks;
            assert_eq!(activated_occupancy, before_activation);
            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::CancelDestination { handoff_id })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            assert_eq!(
                destination
                    .apply_command(SchedulerCommand::CancelDestination { handoff_id })
                    .unwrap(),
                SchedulerCommandResult::Noop
            );
            assert_eq!(destination.num_requests(), 1);
        }
    }

    #[test]
    fn preterminal_source_cancel_removes_scheduled_request_once() {
        for (case, engine_type) in [EngineType::Vllm, EngineType::Sglang]
            .into_iter()
            .enumerate()
        {
            let mut source = core(engine_type, WorkerType::Prefill, 8);
            let handoff_id = HandoffId::from(Uuid::from_u128(40_000 + case as u128));
            let request_id = Uuid::from_u128(40_100 + case as u128);
            source
                .apply_command(SchedulerCommand::SubmitHandoffPrefill {
                    handoff_id,
                    request: request(request_id, (0..8).collect()),
                })
                .unwrap();
            assert_eq!(source.num_requests(), 1);

            assert_eq!(
                source
                    .apply_command(SchedulerCommand::CancelSource { handoff_id })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            assert!(source.is_empty());
            assert!(source.is_drained());
            assert_eq!(
                source
                    .apply_command(SchedulerCommand::CancelSource { handoff_id })
                    .unwrap(),
                SchedulerCommandResult::Noop
            );
        }
    }

    /// The KV handoff command `kind` for `handoff_id`, with a request of
    /// `request_id` where the command carries one.
    fn handoff_command(kind: &str, handoff_id: HandoffId, request_id: Uuid) -> SchedulerCommand {
        match kind {
            "SubmitHandoffPrefill" => SchedulerCommand::SubmitHandoffPrefill {
                handoff_id,
                request: request(request_id, (0..8).collect()),
            },
            "ReleaseSource" => SchedulerCommand::ReleaseSource { handoff_id },
            "CancelSource" => SchedulerCommand::CancelSource { handoff_id },
            "ReserveDestination" => SchedulerCommand::ReserveDestination {
                handoff_id,
                request: request(request_id, (0..8).collect()),
            },
            "ActivateDestination" => SchedulerCommand::ActivateDestination { handoff_id },
            "CancelDestination" => SchedulerCommand::CancelDestination { handoff_id },
            _ => unreachable!("{kind} is no KV handoff command"),
        }
    }

    /// Step `source` until it holds the prefill of its one handoff request.
    fn hold_source(source: &mut EngineCore) {
        let mut now_ms = 0.0;
        for _ in 0..8 {
            now_ms = source.execute_hidden_pass(now_ms).end_ms;
            if source.is_empty() {
                break;
            }
        }
        assert!(source.is_empty());
        assert!(!source.is_drained());
    }

    /// Step `rank` until it drains, starting at `now_ms`, and describe each
    /// pass by its end, admissions, outputs, events and metrics.
    fn passes_to_the_end(rank: &mut EngineCore, mut now_ms: f64) -> (Vec<String>, usize) {
        let mut passes = Vec::new();
        let mut kv_event_count = 0;
        for _ in 0..32 {
            if rank.is_drained() {
                return (passes, kv_event_count);
            }
            let pass = rank.execute_hidden_pass(now_ms);
            now_ms = pass.end_ms;
            kv_event_count += pass.kv_events.len();
            passes.push(format!(
                "{} {:?} {:?} {:?} {:?} {:?} {:?}",
                pass.end_ms,
                pass.committed_requests,
                pass.admissions,
                pass.output_signals,
                pass.lifecycle_events,
                pass.kv_events,
                pass.mocker_metrics,
            ));
        }
        panic!("the rank did not drain in 32 passes");
    }

    #[test]
    fn rank_refuses_kv_handoff_commands_of_the_opposite_role() {
        let captured = |engine_type, role| {
            let args = test_core_args(engine_type, role, 16);
            match engine_type {
                EngineType::Vllm | EngineType::Trtllm => {
                    EngineCore::Vllm(VllmCore::new_with_kv_capture(args, 0))
                }
                EngineType::Sglang => EngineCore::Sglang(SglangCore::new_with_kv_capture(args, 0)),
            }
        };
        let cases = [
            (WorkerType::Decode, "SubmitHandoffPrefill"),
            (WorkerType::Decode, "ReleaseSource"),
            (WorkerType::Decode, "CancelSource"),
            (WorkerType::Prefill, "ReserveDestination"),
            (WorkerType::Prefill, "ActivateDestination"),
            (WorkerType::Prefill, "CancelDestination"),
        ];
        for (engine, engine_type) in [EngineType::Vllm, EngineType::Trtllm, EngineType::Sglang]
            .into_iter()
            .enumerate()
        {
            let mut observed_publication = false;
            for (case, (opposite, kind)) in cases.into_iter().enumerate() {
                let id = 50_000 + 100 * engine as u128 + 10 * case as u128;
                let handoff_id = HandoffId::from(Uuid::from_u128(id));
                let request_id = Uuid::from_u128(id + 1);
                let (refusal, taker) = if opposite == WorkerType::Decode {
                    (
                        format!(
                            "a decode rank holds no KV handoff source, so it refuses {kind}; a prefill rank takes it"
                        ),
                        WorkerType::Prefill,
                    )
                } else {
                    (
                        format!(
                            "a prefill rank loads no KV handoff destination, so it refuses {kind}; a decode rank takes it"
                        ),
                        WorkerType::Decode,
                    )
                };
                let refused = |rank: &mut EngineCore| {
                    rank.apply_command_effects(handoff_command(kind, handoff_id, request_id), true)
                        .unwrap_err()
                        .to_string()
                };

                // The rank of the opposite role refuses the command and keeps
                // nothing of it.
                let mut rank = captured(engine_type, opposite);
                assert_eq!(refused(&mut rank), refusal, "{engine_type:?}");
                assert_eq!(rank.num_requests(), 0, "{engine_type:?} {kind}");
                assert!(rank.is_empty(), "{engine_type:?} {kind}");
                assert!(rank.is_drained(), "{engine_type:?} {kind}");
                assert!(
                    rank.retry_pending_destinations().is_empty(),
                    "{engine_type:?} {kind}"
                );
                assert!(rank.drain_kv_events().is_empty(), "{engine_type:?} {kind}");
                let pass = rank.execute_hidden_pass(0.0);
                assert!(pass.lifecycle_events.is_empty(), "{engine_type:?} {kind}");
                assert!(pass.admissions.is_empty(), "{engine_type:?} {kind}");
                // The request ID is still free.
                assert_eq!(
                    rank.apply_command(SchedulerCommand::Submit(request(
                        request_id,
                        (0..8).collect()
                    )))
                    .unwrap(),
                    SchedulerCommandResult::Submitted(request_id),
                    "{engine_type:?} {kind}"
                );
                // The role comes before the request ID, which is now active.
                assert_eq!(refused(&mut rank), refusal, "{engine_type:?}");
                assert_eq!(rank.num_requests(), 1, "{engine_type:?} {kind}");
                // The request then runs to its end as on a rank that never
                // got the refused command.
                let mut untouched = captured(engine_type, opposite);
                untouched.execute_hidden_pass(0.0);
                untouched
                    .apply_command(SchedulerCommand::Submit(request(
                        request_id,
                        (0..8).collect(),
                    )))
                    .unwrap();
                let reference = passes_to_the_end(&mut untouched, pass.end_ms);
                observed_publication |= reference.1 > 0;
                assert_eq!(
                    passes_to_the_end(&mut rank, pass.end_ms),
                    reference,
                    "{engine_type:?} {kind}"
                );

                // A rank of the other role takes the same command with the
                // same IDs.
                let mut rank = core(engine_type, taker, 16);
                let apply = |rank: &mut EngineCore, kind: &str| {
                    rank.apply_command(handoff_command(kind, handoff_id, request_id))
                        .unwrap()
                };
                let taken = match kind {
                    "ReleaseSource" => {
                        apply(&mut rank, "SubmitHandoffPrefill");
                        hold_source(&mut rank);
                        apply(&mut rank, kind)
                    }
                    "CancelSource" => {
                        apply(&mut rank, "SubmitHandoffPrefill");
                        apply(&mut rank, kind)
                    }
                    "ActivateDestination" | "CancelDestination" => {
                        apply(&mut rank, "ReserveDestination");
                        apply(&mut rank, kind)
                    }
                    _ => apply(&mut rank, kind),
                };
                let expected = match kind {
                    "SubmitHandoffPrefill" => SchedulerCommandResult::Submitted(request_id),
                    "ReserveDestination" => {
                        SchedulerCommandResult::DestinationAccepted { request_id }
                    }
                    _ => SchedulerCommandResult::Applied,
                };
                assert_eq!(taken, expected, "{engine_type:?} {kind}");
            }

            assert!(
                observed_publication,
                "{engine_type:?} must publish KV for a valid request"
            );
            // A request cancel is no KV handoff command: a rank of either
            // role takes it.
            for worker_type in [WorkerType::Prefill, WorkerType::Decode] {
                let request_id = Uuid::from_u128(50_090 + 100 * engine as u128);
                let mut rank = core(engine_type, worker_type, 16);
                rank.apply_command(SchedulerCommand::Submit(request(
                    request_id,
                    (0..8).collect(),
                )))
                .unwrap();
                assert_eq!(
                    rank.apply_command(SchedulerCommand::CancelRequest { request_id })
                        .unwrap(),
                    SchedulerCommandResult::Applied,
                    "{engine_type:?} {worker_type:?}"
                );
                assert!(rank.is_drained(), "{engine_type:?} {worker_type:?}");
            }
        }
    }

    #[test]
    fn linear_aggregated_rank_takes_both_sides_of_a_kv_handoff() {
        for (engine, engine_type) in [EngineType::Vllm, EngineType::Trtllm, EngineType::Sglang]
            .into_iter()
            .enumerate()
        {
            let id = 60_000 + 100 * engine as u128;
            let request_id = |handoff: u128| Uuid::from_u128(id + 10 + handoff);
            // A source that is held and released, a source that is canceled,
            // and a destination that is activated and canceled: the six KV
            // handoff commands, each with the number of its handoff.
            let steps = [
                (
                    "SubmitHandoffPrefill",
                    0,
                    SchedulerCommandResult::Submitted(request_id(0)),
                ),
                ("ReleaseSource", 0, SchedulerCommandResult::Applied),
                (
                    "SubmitHandoffPrefill",
                    1,
                    SchedulerCommandResult::Submitted(request_id(1)),
                ),
                ("CancelSource", 1, SchedulerCommandResult::Applied),
                (
                    "ReserveDestination",
                    2,
                    SchedulerCommandResult::DestinationAccepted {
                        request_id: request_id(2),
                    },
                ),
                ("ActivateDestination", 2, SchedulerCommandResult::Applied),
                ("CancelDestination", 2, SchedulerCommandResult::Applied),
            ];
            let mut rank = core(engine_type, WorkerType::Aggregated, 16);
            for (kind, handoff, expected) in steps {
                if kind == "ReleaseSource" {
                    hold_source(&mut rank);
                }
                let handoff_id = HandoffId::from(Uuid::from_u128(id + handoff));
                assert_eq!(
                    rank.apply_command(handoff_command(kind, handoff_id, request_id(handoff)))
                        .unwrap(),
                    expected,
                    "{engine_type:?} {kind}"
                );
            }
            assert!(rank.is_drained(), "{engine_type:?}");
        }
    }

    #[test]
    fn admission_invariant_distinguishes_materialized_and_pending_requests() {
        assert_eq!(
            AdmissionInvariant::new(false).stage_for(true),
            AdmissionStage::Materialized
        );
        assert_eq!(
            AdmissionInvariant::new(true).stage_for(false),
            AdmissionStage::PendingDestinationHead
        );
        assert_eq!(
            AdmissionInvariant::new(false).stage_for(false),
            AdmissionStage::FreshKv
        );
    }
}
