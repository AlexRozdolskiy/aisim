// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// SPDX-License-Identifier: Apache-2.0
// Cache-salt behavior adapted from SGLang v0.5.22; see THIRD_PARTY_NOTICES.md.
// Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
// `trtllm_adp` adapts TensorRT-LLM 7a44720abe0f72f78f45a9db4cf95d1d443aec77
// (Apache-2.0); see THIRD_PARTY_NOTICES.md.

//! Public replay facade over the mechanically moved topology runtimes.

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::time::Instant;

use anyhow::Result as AnyResult;
use uuid::Uuid;

use crate::engine::belady::BeladyOracle;
#[cfg(test)]
use crate::engine::belady::input_sequence_hashes;
use crate::engine::{KvEvictionPolicy, NextnAcceptanceSampling};
use crate::replay::OfflineDisaggReplayConfig;
use crate::replay::agg::AggRuntimeImpl;
use crate::replay::artifact::{
    ReplayArtifactKvEventVisibility, ReplayArtifactSink, ReplayArtifacts,
};
use crate::replay::components::{
    AdmissionQueue, DEFAULT_MAX_SOURCE_STEPS_PER_INSTANT, DetokenizationLatency,
    DetokenizationStage, DpRankLimits, ExtraCpuOverhead, NoReplayMetadata, ReplayAdmissionMetadata,
    ReplayEngineObservation, ReplayMode, TokenizationLatency,
};
use crate::replay::core::round_robin::{AggregatedRoundRobinPlacement, PoolRoundRobinPlacement};
use crate::replay::core::{NoEngineEvents, PlacementPolicy, ReplayWorkloadSource, WorkerTopology};
use crate::replay::disagg::DisaggRuntimeImpl;
use crate::replay::engine::{ReplayEngineConfig, ReplayEngineFactory, ReplayRoleConfig};
use crate::replay::error::{
    placement_boundary, runtime_error, scaling_boundary, telemetry_boundary,
};
use crate::replay::loadgen::ReplayRequestPayload;
use crate::replay::loadgen::WorkloadDriver;
use crate::replay::protocol::{DirectRequest, ReplayPromptTokenSource, ReplayRequestContext};
use crate::replay::scaling::ReplayScalingPolicy;
use crate::replay::telemetry::{
    ReplayTelemetryCaptureSink, ReplayTelemetryObserver, ReplayTelemetrySnapshot,
};
use crate::replay::{
    ReplayCaptureOptions, ReplayDeterminism, ReplayError, ReplayReport, ReplayResult, ReplaySpec,
    ReplayTopology, WorkerStage,
};

/// Runtime composition supplied by the built-in engine stack or a Dynamo
/// adapter. The adapter owns concrete Router/Planner construction; Replay only
/// sees the already-neutral placement and scaling contracts.
pub trait ReplayComposition {
    type Metadata: ReplayAdmissionMetadata;
    type Observation: ReplayEngineObservation;
    type AggregatedPlacement: PlacementPolicy<
            ReplayRequestPayload,
            Metadata = Self::Metadata,
            Observation = <Self::Observation as ReplayEngineObservation>::Batch,
        >;
    type DisaggregatedPlacement: PlacementPolicy<
            ReplayRequestPayload,
            Metadata = Self::Metadata,
            Observation = <Self::Observation as ReplayEngineObservation>::Batch,
        >;

    fn validate_spec(&self, _spec: &ReplaySpec) -> ReplayResult<()> {
        Ok(())
    }

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> AnyResult<Self::AggregatedPlacement>;

    fn create_disaggregated_placements(
        &mut self,
        prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> AnyResult<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)>;

    /// Return the run-owned scaling policy, if this composition has one.
    fn take_scaling_policy(&mut self) -> AnyResult<Option<Box<dyn ReplayScalingPolicy>>> {
        Ok(None)
    }

    /// Inform policy construction about explicitly requested deterministic
    /// selection. Implementations should use
    /// [`ReplayDeterminism::selector_seed`] and leave normal runs unseeded.
    fn set_determinism(&mut self, _determinism: ReplayDeterminism) -> ReplayResult<()> {
        Ok(())
    }
}

/// Classifies every fallible callback from a placement policy at the boundary
/// where the policy enters the otherwise policy-neutral runtime.
struct PlacementPolicyBoundary<P>(P);

impl<Request, P> PlacementPolicy<Request> for PlacementPolicyBoundary<P>
where
    P: PlacementPolicy<Request>,
{
    type Metadata = P::Metadata;
    type Observation = P::Observation;

    fn place(
        &mut self,
        request: &Request,
        metadata: Self::Metadata,
        session_id: Option<String>,
        now_ms: f64,
    ) -> AnyResult<crate::replay::core::PlacementEffects> {
        self.0
            .place(request, metadata, session_id, now_ms)
            .map_err(placement_boundary)
    }

    fn observe(
        &mut self,
        observation: Self::Observation,
        now_ms: f64,
    ) -> AnyResult<Vec<crate::replay::core::Placement>> {
        self.0
            .observe(observation, now_ms)
            .map_err(placement_boundary)
    }

    fn needs_scheduler_load(&self, scheduler_id: usize, now_ms: f64, terminal: bool) -> bool {
        self.0.needs_scheduler_load(scheduler_id, now_ms, terminal)
    }

    fn observe_scheduler_load(
        &mut self,
        scheduler_id: usize,
        tokens: usize,
        requests: usize,
        now_ms: f64,
    ) {
        self.0
            .observe_scheduler_load(scheduler_id, tokens, requests, now_ms);
    }

    fn cancel_pending(&mut self, request_id: Uuid) -> bool {
        self.0.cancel_pending(request_id)
    }

    fn dispatch_committed(&mut self, request_id: Uuid, now_ms: f64) -> AnyResult<()> {
        self.0
            .dispatch_committed(request_id, now_ms)
            .map_err(placement_boundary)
    }

    fn dispatch_aborted(&mut self, request_id: Uuid, now_ms: f64) -> AnyResult<()> {
        self.0
            .dispatch_aborted(request_id, now_ms)
            .map_err(placement_boundary)
    }

    fn advance_clock(&mut self, now_ms: f64) -> AnyResult<Vec<crate::replay::core::Placement>> {
        self.0.advance_clock(now_ms).map_err(placement_boundary)
    }

    fn request_terminal(
        &mut self,
        request_id: Uuid,
        now_ms: f64,
    ) -> AnyResult<Vec<crate::replay::core::Placement>> {
        self.0
            .request_terminal(request_id, now_ms)
            .map_err(placement_boundary)
    }

    fn prefill_started(
        &mut self,
        request_id: Uuid,
        reused_input_tokens: usize,
        now_ms: f64,
    ) -> AnyResult<Vec<crate::replay::core::Placement>> {
        self.0
            .prefill_started(request_id, reused_input_tokens, now_ms)
            .map_err(placement_boundary)
    }

    fn prefill_completed(
        &mut self,
        request_id: Uuid,
        now_ms: f64,
    ) -> AnyResult<Vec<crate::replay::core::Placement>> {
        self.0
            .prefill_completed(request_id, now_ms)
            .map_err(placement_boundary)
    }

    fn pending_count(&self) -> usize {
        self.0.pending_count()
    }

    fn worker_ready(
        &mut self,
        worker: WorkerTopology,
        now_ms: f64,
    ) -> AnyResult<Vec<crate::replay::core::Placement>> {
        self.0
            .worker_ready(worker, now_ms)
            .map_err(placement_boundary)
    }

    fn worker_draining(
        &mut self,
        worker: WorkerTopology,
        now_ms: f64,
    ) -> AnyResult<Vec<crate::replay::core::Placement>> {
        self.0
            .worker_draining(worker, now_ms)
            .map_err(placement_boundary)
    }

    fn worker_removed(
        &mut self,
        worker: WorkerTopology,
        now_ms: f64,
    ) -> AnyResult<Vec<crate::replay::core::Placement>> {
        self.0
            .worker_removed(worker, now_ms)
            .map_err(placement_boundary)
    }

    fn topology_settled(&mut self, now_ms: f64) -> AnyResult<Vec<crate::replay::core::Placement>> {
        self.0.topology_settled(now_ms).map_err(placement_boundary)
    }
}

/// Classifies Planner/scaling callbacks without exposing policy-specific types
/// to the aggregated or disaggregated runtime.
struct ScalingPolicyBoundary(Box<dyn ReplayScalingPolicy>);

impl ReplayScalingPolicy for ScalingPolicyBoundary {
    fn capture_lifecycle_evidence(&self) -> bool {
        self.0.capture_lifecycle_evidence()
    }

    fn initial_tick_ms(&mut self) -> AnyResult<f64> {
        self.0.initial_tick_ms().map_err(scaling_boundary)
    }

    fn on_tick(
        &mut self,
        snapshot: crate::replay::scaling::ReplayScalingSnapshot,
    ) -> AnyResult<crate::replay::scaling::ReplayScalingDecision> {
        self.0.on_tick(snapshot).map_err(scaling_boundary)
    }
}

/// Classifies observer failures without exposing adapter-specific types to the
/// topology runtimes.
struct TelemetryObserverBoundary(Box<dyn ReplayTelemetryObserver>);

impl ReplayTelemetryObserver for TelemetryObserverBoundary {
    fn on_sample(&mut self, snapshot: ReplayTelemetrySnapshot) -> AnyResult<()> {
        self.0.on_sample(snapshot).map_err(telemetry_boundary)
    }
}

/// Replay-owned runtime input used by compatibility runners that already
/// lowered a trace into the shared workload driver.
///
/// Serializable callers should keep using [`ReplaySpec::requests`]. Dynamo's
/// legacy entrypoints use this seam to preserve multi-turn, concurrency, and
/// agentic scheduling without recompiling Replay sources in the Dynamo crate.
#[doc(hidden)]
#[allow(clippy::large_enum_variant)] // Preserve the inline workload through runtime construction.
pub enum ReplayRuntimeInput {
    Requests(VecDeque<DirectRequest>),
    /// Generate the next request only when a concurrency slot is available.
    /// Requires `ReplaySpec::max_in_flight`; open-loop inputs remain unchanged.
    GeneratedRequests(crate::replay::loadgen::GeneratedRequests),
    Workload(WorkloadDriver),
}

/// Built-in engine-only composition: Round-robin placement and fixed capacity.
#[derive(Debug, Default, Clone, Copy, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoundRobinComposition {
    pub session_affinity: bool,
    /// How the aggregated pool, or the disaggregated decode pool, picks a
    /// request's attention-DP rank.
    pub load_balance_method: LoadBalanceMethod,
}

/// SGLang `--load-balance-method` for the decode pool's attention-DP ranks.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadBalanceMethod {
    /// Ranks in turn.
    #[default]
    RoundRobin,
    /// The rank holding the fewest placed prompt tokens.
    TotalTokens,
    /// TensorRT-LLM's `DefaultADPRouter` on an aggregated worker: workers in
    /// turn, then, within the worker, the attention-DP rank with the fewest
    /// active prompt tokens among the ranks below the expected request count.
    TrtllmAdp,
}

impl ReplayComposition for RoundRobinComposition {
    type Metadata = NoReplayMetadata;
    type Observation = NoEngineEvents;
    type AggregatedPlacement = AggregatedRoundRobinPlacement<()>;
    type DisaggregatedPlacement = PoolRoundRobinPlacement<()>;

    fn validate_spec(&self, spec: &ReplaySpec) -> ReplayResult<()> {
        if spec.adapters.placement.provider != "round_robin" {
            return Err(ReplayError::InvalidSpec(format!(
                "engine composition requires round_robin placement, got {:?}",
                spec.adapters.placement.provider
            )));
        }
        if spec.adapters.scaling.provider != "none" {
            return Err(ReplayError::InvalidSpec(format!(
                "engine composition does not provide scaling, got {:?}",
                spec.adapters.scaling.provider
            )));
        }
        if self.load_balance_method == LoadBalanceMethod::TrtllmAdp {
            let aggregated_trtllm = matches!(spec.topology, ReplayTopology::Aggregated { .. })
                && ReplayEngineConfig::parse(&spec.engine)?
                    .role(WorkerStage::Aggregated)
                    .rank
                    .backend
                    == crate::engine::Backend::Trtllm;
            if !aggregated_trtllm {
                return Err(ReplayError::InvalidSpec(
                    "load_balance_method trtllm_adp is supported only for aggregated workers with backend=trtllm"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> AnyResult<Self::AggregatedPlacement> {
        Ok(AggregatedRoundRobinPlacement::new(dp_size, topology)
            .with_session_affinity(self.session_affinity)
            .with_token_balance(self.load_balance_method == LoadBalanceMethod::TotalTokens)
            .with_trtllm_adp_balance(self.load_balance_method == LoadBalanceMethod::TrtllmAdp))
    }

    fn create_disaggregated_placements(
        &mut self,
        _prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        _decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> AnyResult<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        Ok((
            PoolRoundRobinPlacement::new(prefill_topology)
                .with_session_affinity(self.session_affinity),
            PoolRoundRobinPlacement::new(decode_topology)
                .with_session_affinity(self.session_affinity)
                .with_token_balance(self.load_balance_method == LoadBalanceMethod::TotalTokens),
        ))
    }
}

/// Owns one replay execution: canonical spec, engine construction, and
/// the selected placement/scaling composition.
pub struct Replayer<C = RoundRobinComposition> {
    spec: ReplaySpec,
    factory: ReplayEngineFactory,
    composition: C,
    runtime_input: Option<ReplayRuntimeInput>,
    capture: ReplayCaptureOptions,
    telemetry: Option<(f64, Box<dyn ReplayTelemetryObserver>)>,
    telemetry_capture_interval_ms: Option<f64>,
    tokenization: Option<(usize, f64, f64)>,
    extra_cpu_overhead: Option<ExtraCpuOverhead>,
    detokenization: Option<DetokenizationLatency>,
    max_source_steps_per_instant: NonZeroU32,
    wall_clock: bool,
}

impl Replayer<RoundRobinComposition> {
    pub fn new(spec: ReplaySpec, factory: ReplayEngineFactory) -> ReplayResult<Self> {
        let placement = &spec.adapters.placement;
        // Other providers get the default so `validate_spec` reports the provider mismatch.
        let composition = if placement.provider != "round_robin" || placement.config.is_null() {
            RoundRobinComposition::default()
        } else {
            serde_json::from_value(placement.config.clone())
                .map_err(|error| ReplayError::InvalidSpec(error.to_string()))?
        };
        Self::with_composition(spec, factory, composition)
    }

    /// Run a fixed, aggregated single-worker replay and retain detailed
    /// request/output/native-KV observations from the same Replayer-owned
    /// aggregated runtime that produces the normal report.
    ///
    /// This contract intentionally targets one worker artifact. Multi-worker,
    /// scaling, and disaggregated runs should consume the normal report and
    /// placement/scaling observation contracts instead of creating a second
    /// scheduler loop solely for artifact generation.
    pub fn run_with_artifacts(
        self,
        visibility: ReplayArtifactKvEventVisibility,
    ) -> ReplayResult<(ReplayReport, ReplayArtifacts)> {
        let sink = ReplayArtifactSink::new(visibility);
        let report = self.run_inner(Some(sink.clone()), None)?;
        Ok((report, sink.take()?))
    }
}

impl<C: ReplayComposition> Replayer<C> {
    pub fn with_composition(
        spec: ReplaySpec,
        factory: ReplayEngineFactory,
        composition: C,
    ) -> ReplayResult<Self> {
        spec.validate()?;
        composition.validate_spec(&spec)?;
        Ok(Self {
            spec,
            factory,
            composition,
            runtime_input: None,
            capture: ReplayCaptureOptions::default(),
            telemetry: None,
            telemetry_capture_interval_ms: None,
            tokenization: None,
            extra_cpu_overhead: None,
            detokenization: None,
            max_source_steps_per_instant: DEFAULT_MAX_SOURCE_STEPS_PER_INSTANT,
            wall_clock: false,
        })
    }

    /// Pace the run by the wall clock: an event at virtual time `t` is
    /// processed no earlier than `t` after the run starts. Required by a KV
    /// connector, whose loads and saves take real time.
    pub fn with_wall_clock(mut self) -> Self {
        self.wall_clock = true;
        self.factory.set_wall_clock();
        self
    }

    /// Override the serializable request list with an already-lowered,
    /// Replay-owned runtime input.
    #[doc(hidden)]
    pub fn with_runtime_input(mut self, input: ReplayRuntimeInput) -> Self {
        self.runtime_input = Some(input);
        self
    }

    /// Configure detailed capture and canonical determinism for this run.
    pub fn with_capture_options(mut self, options: ReplayCaptureOptions) -> Self {
        self.capture = options;
        self
    }

    /// Attach a policy-neutral observer sampled at a fixed virtual-time
    /// interval. Telemetry remains disabled unless this method is called.
    pub fn with_telemetry_observer(
        mut self,
        sample_interval_ms: f64,
        observer: Box<dyn ReplayTelemetryObserver>,
    ) -> ReplayResult<Self> {
        if !sample_interval_ms.is_finite() || sample_interval_ms <= 0.0 {
            return Err(ReplayError::InvalidSpec(format!(
                "telemetry sample interval must be finite and positive, got {sample_interval_ms}"
            )));
        }
        self.telemetry = Some((sample_interval_ms, observer));
        Ok(self)
    }

    /// Capture requests, scheduler samples and lifecycle across every replay phase.
    /// Existing summary and per-request output keep their profile-only contracts.
    pub fn with_telemetry_capture(mut self, sample_interval_ms: f64) -> ReplayResult<Self> {
        if !sample_interval_ms.is_finite() || sample_interval_ms <= 0.0 {
            return Err(ReplayError::InvalidSpec(
                "telemetry sample interval must be finite and positive".into(),
            ));
        }
        self.telemetry_capture_interval_ms = Some(sample_interval_ms);
        Ok(self)
    }

    /// Tokenize each request on the worker it was placed on before that
    /// worker's engine sees it. Every worker of the entry role (aggregated or
    /// prefill) has `workers` first-come, first-served tokenizer servers, and a
    /// request takes `base_ms + per_input_token_ms * input_tokens` on one of
    /// them. Latency metrics still start at arrival. Both costs zero, the
    /// default, keeps direct dispatch.
    pub fn with_tokenization(
        mut self,
        workers: usize,
        base_ms: f64,
        per_input_token_ms: f64,
    ) -> ReplayResult<Self> {
        if workers == 0 {
            return Err(ReplayError::InvalidSpec(
                "tokenization workers must be positive".to_string(),
            ));
        }
        for (name, value) in [
            ("tokenization base_ms", base_ms),
            ("tokenization per_input_token_ms", per_input_token_ms),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(ReplayError::InvalidSpec(format!(
                    "{name} must be finite and non-negative, got {value}"
                )));
            }
        }
        self.tokenization = Some((workers, base_ms, per_input_token_ms));
        Ok(self)
    }

    /// Add an unqueued CPU overhead before the engine sees each request:
    /// `base_ms + per_input_token_ms * input_tokens`.
    pub fn with_extra_cpu_overhead(
        self,
        base_ms: f64,
        per_input_token_ms: f64,
    ) -> ReplayResult<Self> {
        self.with_extra_cpu_overhead_jitter(base_ms, per_input_token_ms, 0.0)
    }

    /// Add unqueued CPU overhead and a uniform per-request delay in
    /// `[0, jitter_ms)`. Latency metrics start at arrival, and the delay
    /// composes with [`Self::with_tokenization`].
    pub fn with_extra_cpu_overhead_jitter(
        mut self,
        base_ms: f64,
        per_input_token_ms: f64,
        jitter_ms: f64,
    ) -> ReplayResult<Self> {
        for (name, value) in [
            ("extra_cpu_overhead base_ms", base_ms),
            ("extra_cpu_overhead per_input_token_ms", per_input_token_ms),
            ("extra_cpu_overhead jitter_ms", jitter_ms),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(ReplayError::InvalidSpec(format!(
                    "{name} must be finite and non-negative, got {value}"
                )));
            }
        }
        self.extra_cpu_overhead = Some(ExtraCpuOverhead {
            base_ms,
            per_input_token_ms,
            jitter_ms,
        });
        Ok(self)
    }

    /// Detokenize each pass's outputs before the client receives them. Every
    /// worker that emits tokens (aggregated, or decode) has `workers`
    /// detokenizer servers, shared by its attention-DP ranks, and each request
    /// belongs to one of them. A server takes the outputs of one pass that
    /// belong to it as one job, after its earlier jobs, for
    /// `base_ms + per_output_ms * outputs`, and the client receives them when
    /// the job ends. Token times, latency metrics and request completion use
    /// the client's receive time. Both costs zero, the default, keeps every
    /// output at its pass end.
    pub fn with_detokenization(
        mut self,
        workers: usize,
        base_ms: f64,
        per_output_ms: f64,
    ) -> ReplayResult<Self> {
        if workers == 0 {
            return Err(ReplayError::InvalidSpec(
                "detokenization workers must be positive".to_string(),
            ));
        }
        for (name, value) in [
            ("detokenization base_ms", base_ms),
            ("detokenization per_output_ms", per_output_ms),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(ReplayError::InvalidSpec(format!(
                    "{name} must be finite and non-negative, got {value}"
                )));
            }
        }
        self.detokenization = DetokenizationLatency::new(workers, base_ms, per_output_ms);
        Ok(self)
    }

    pub fn run(self) -> ReplayResult<ReplayReport> {
        self.run_inner(None, None)
    }

    /// Run an external reactive workload with no spec-authored requests.
    ///
    /// The source owns concurrency and duration. It is consumed here rather
    /// than stored, so a non-`Send` source does not affect `Replayer`'s `Send` bound.
    #[doc(hidden)]
    pub fn run_with_source(
        self,
        source: Box<dyn ReplayWorkloadSource>,
    ) -> ReplayResult<ReplayReport> {
        self.run_inner(None, Some(source))
    }

    /// Bound the external workload source's steps at one instant (default
    /// 1,000,000). Exceeding it, which only a same-instant reaction loop can,
    /// fails [`Self::run_with_source`] with `ReplayError::ResourceLimited`
    /// naming the budget and the instant. Runs without a source ignore it.
    #[doc(hidden)]
    pub fn with_max_source_steps_per_instant(mut self, limit: NonZeroU32) -> Self {
        self.max_source_steps_per_instant = limit;
        self
    }

    fn refuse_with_external_source(&self, engine_config: &ReplayEngineConfig) -> ReplayResult<()> {
        if self.runtime_input.is_some() || !self.spec.requests.is_empty() {
            return Err(ReplayError::InvalidSpec(
                "an external workload source cannot be combined with another request input".into(),
            ));
        }
        if self.spec.max_in_flight.is_some() || self.spec.max_sim_time_ms.is_some() {
            return Err(ReplayError::InvalidSpec(
                "an external workload source owns its concurrency and duration; \
                 max_in_flight and max_sim_time_ms are refused"
                    .into(),
            ));
        }
        if self.capture.determinism == ReplayDeterminism::CanonicalV1 {
            return Err(ReplayError::InvalidSpec(
                "an external workload source owns request identity; canonical replay \
                 determinism (CanonicalV1) would rewrite its request IDs and is refused"
                    .into(),
            ));
        }
        if engine_config.kv_eviction_policy == KvEvictionPolicy::Belady {
            return Err(ReplayError::InvalidSpec(
                "belady eviction needs the whole workload up front and cannot use an external \
                 workload source"
                    .into(),
            ));
        }
        if self.detokenization.is_some() {
            return Err(ReplayError::InvalidSpec(
                "detokenization latency (Replayer::with_detokenization) cannot be combined \
                 with an external workload source: the source would observe tokens before \
                 the client receives them"
                    .into(),
            ));
        }
        Ok(())
    }

    fn run_inner(
        mut self,
        artifact_sink: Option<ReplayArtifactSink>,
        workload_source: Option<Box<dyn ReplayWorkloadSource>>,
    ) -> ReplayResult<ReplayReport> {
        let wall_start = Instant::now();
        let engine_config = ReplayEngineConfig::parse(&self.spec.engine)?;
        let cross_tp_transfer = engine_config.validate_topology(&self.spec.topology)?;
        if should_warn_forced_attention_dp(
            &self.spec.topology,
            &engine_config,
            self.extra_cpu_overhead,
        ) {
            tracing::warn!(
                "TensorRT-LLM forced acceptance with attention DP and zero request-path jitter can keep ranks in lockstep. Set engine.extra_cpu_overhead.jitter_ms to the serving path's measured spread."
            );
        }
        let ranks = dp_rank_limits(&self.spec, &engine_config);
        validate_request_dp_ranks(&self.spec, ranks)?;
        if workload_source.is_some() {
            self.refuse_with_external_source(&engine_config)?;
        }
        self.composition.set_determinism(self.capture.determinism)?;
        let mut runtime_input = match self.runtime_input.take() {
            Some(mut input) => {
                apply_runtime_determinism(&mut input, self.capture.determinism);
                input
            }
            None => {
                ReplayRuntimeInput::Requests(lower_requests(&self.spec, self.capture.determinism)?)
            }
        };
        let mode = self
            .spec
            .max_in_flight
            .map_or(ReplayMode::Trace, |max_in_flight| ReplayMode::Concurrency {
                max_in_flight,
            });
        let scaling = self
            .composition
            .take_scaling_policy()
            .map_err(|error| ReplayError::Scaling(format!("{error:#}")))?;
        let belady_oracle = if engine_config.kv_eviction_policy == KvEvictionPolicy::Belady {
            if self.spec.max_in_flight.is_some()
                || self.spec.adapters.scaling.provider != "none"
                || scaling.is_some()
            {
                return Err(ReplayError::InvalidSpec(
                    "belady requires fixed workers and open-loop traffic without max_in_flight or scaling"
                        .into(),
                ));
            }
            Some(prepare_belady_oracle(
                &mut runtime_input,
                engine_config.rank.block_size,
            )?)
        } else {
            None
        };
        let admission = match workload_source {
            Some(source) => AdmissionInput::External {
                source,
                ranks,
                max_steps_per_instant: self.max_source_steps_per_instant,
            },
            None => AdmissionInput::Runtime {
                input: runtime_input,
                mode,
            },
        };
        let telemetry = self.telemetry.take();
        if telemetry.is_some() && self.telemetry_capture_interval_ms.is_some() {
            return Err(ReplayError::InvalidSpec(
                "telemetry capture and an external telemetry observer cannot be combined".into(),
            ));
        }
        let telemetry_capture = self
            .telemetry_capture_interval_ms
            .map(ReplayTelemetryCaptureSink::new);
        let retain_per_request =
            self.spec.record_per_request || self.capture.effective_per_request();
        let encoder = match &self.spec.encoder {
            None => None,
            Some(encoder) => {
                let timing = self.factory.encoder_timing().ok_or_else(|| {
                    ReplayError::InvalidSpec(
                        "an encoder pool requires a timing model installed through \
                         ReplayEngineFactory::with_encoder_timing"
                            .into(),
                    )
                })?;
                Some((encoder.clone(), timing.clone()))
            }
        };
        let tokenization = TokenizationLatency::new(self.tokenization, self.extra_cpu_overhead);
        if tokenization.is_some()
            && (scaling.is_some() || self.spec.adapters.scaling.provider != "none")
        {
            return Err(ReplayError::InvalidSpec(
                "tokenization does not support worker scaling".to_string(),
            ));
        }
        let detokenization = self.detokenization.map(DetokenizationStage::new);
        if detokenization.is_some()
            && (scaling.is_some() || self.spec.adapters.scaling.provider != "none")
        {
            return Err(ReplayError::InvalidSpec(
                "detokenization does not support worker scaling".to_string(),
            ));
        }

        let collector = match &self.spec.topology {
            ReplayTopology::Aggregated { workers } => {
                let mut role_factory = self.factory.role_factory(
                    &engine_config,
                    WorkerStage::Aggregated,
                    C::Observation::capture_engine_kv_events(WorkerStage::Aggregated)
                        || artifact_sink.is_some(),
                )?;
                if let Some(oracle) = belady_oracle {
                    role_factory = role_factory.with_belady_oracle(oracle);
                }
                let startup_time_ms = positive_delay(workers.startup_delay_ms);
                if artifact_sink.is_some()
                    && (workers.initial_workers != 1
                        || role_factory.dp_size() != 1
                        || scaling.is_some())
                {
                    return Err(ReplayError::InvalidSpec(
                        "detailed replay artifacts require fixed aggregated topology with one logical DP1 worker"
                            .to_string(),
                    ));
                }
                // Shared-pool transfers have no fixed completion time to record.
                if artifact_sink.is_some()
                    && engine_config
                        .rank
                        .native_host_offload
                        .as_ref()
                        .is_some_and(|host| host.scope == crate::engine::G2Scope::ClusterShared)
                {
                    return Err(ReplayError::InvalidSpec(
                        "detailed replay artifacts require dp_rank_local host_offload".to_string(),
                    ));
                }

                let mut runtime = AggRuntimeImpl::<
                    PlacementPolicyBoundary<C::AggregatedPlacement>,
                    C::Observation,
                    C::Metadata,
                >::new_composed(
                    role_factory,
                    admission_queue(admission)?,
                    workers.initial_workers,
                    startup_time_ms,
                    |dp_size, topology| {
                        self.composition
                            .create_aggregated_placement(dp_size, topology)
                            .map(PlacementPolicyBoundary)
                            .map_err(placement_boundary)
                    },
                )
                .map_err(runtime_error)?
                .with_capture_options(self.capture)
                .with_sla_thresholds(self.spec.sla)
                .with_per_request_records(retain_per_request || telemetry_capture.is_some())
                .with_max_sim_time_ms(self.spec.max_sim_time_ms)
                .with_encoder(encoder.clone())
                .with_tokenization(tokenization)
                .with_detokenization(detokenization)
                .with_wall_clock(self.wall_clock);
                if let Some(sink) = artifact_sink {
                    runtime = runtime.with_artifact_sink(sink);
                }
                if let Some(policy) = scaling {
                    runtime = runtime.with_scaling_policy(Box::new(ScalingPolicyBoundary(policy)));
                }
                if let (Some(sink), Some(interval)) =
                    (&telemetry_capture, self.telemetry_capture_interval_ms)
                {
                    runtime = runtime.with_telemetry_capture(interval, sink.clone());
                }
                if let Some((sample_interval_ms, observer)) = telemetry {
                    runtime = runtime.with_telemetry_observer(
                        sample_interval_ms,
                        Box::new(TelemetryObserverBoundary(observer)),
                    );
                }
                runtime.run().map_err(runtime_error)?.0
            }
            ReplayTopology::Disaggregated {
                prefill,
                decode,
                handoff_latency_ms,
            } => {
                if artifact_sink.is_some() {
                    return Err(ReplayError::InvalidSpec(
                        "detailed replay artifacts require aggregated topology".to_string(),
                    ));
                }
                let prefill_factory = self.factory.role_factory(
                    &engine_config,
                    WorkerStage::Prefill,
                    C::Observation::capture_engine_kv_events(WorkerStage::Prefill),
                )?;
                let decode_factory = self.factory.role_factory(
                    &engine_config,
                    WorkerStage::Decode,
                    C::Observation::capture_engine_kv_events(WorkerStage::Decode),
                )?;
                let config = OfflineDisaggReplayConfig {
                    prefill_factory,
                    decode_factory,
                    prefill_startup_time_ms: positive_delay(prefill.startup_delay_ms),
                    decode_startup_time_ms: positive_delay(decode.startup_delay_ms),
                    num_prefill_workers: prefill.initial_workers,
                    num_decode_workers: decode.initial_workers,
                    handoff_latency_ms: *handoff_latency_ms,
                    cross_tp_transfer: cross_tp_transfer.clone(),
                };
                let mut runtime = DisaggRuntimeImpl::<
                    PlacementPolicyBoundary<C::DisaggregatedPlacement>,
                    C::Observation,
                    C::Metadata,
                >::new_composed(
                    &config,
                    admission_queue(admission)?,
                    false,
                    |prefill_dp, prefill_topology, decode_dp, decode_topology| {
                        self.composition
                            .create_disaggregated_placements(
                                prefill_dp,
                                prefill_topology,
                                decode_dp,
                                decode_topology,
                            )
                            .map(|(prefill, decode)| {
                                (
                                    PlacementPolicyBoundary(prefill),
                                    PlacementPolicyBoundary(decode),
                                )
                            })
                            .map_err(placement_boundary)
                    },
                )
                .map_err(runtime_error)?
                .with_capture_options(self.capture)
                .with_sla_thresholds(self.spec.sla)
                .with_per_request_records(retain_per_request || telemetry_capture.is_some())
                .with_max_sim_time_ms(self.spec.max_sim_time_ms)
                .with_encoder(encoder.clone())
                .with_tokenization(tokenization)
                .with_detokenization(detokenization)
                .with_wall_clock(self.wall_clock);
                if let Some(policy) = scaling {
                    runtime = runtime.with_scaling_policy(Box::new(ScalingPolicyBoundary(policy)));
                }
                if let (Some(sink), Some(interval)) =
                    (&telemetry_capture, self.telemetry_capture_interval_ms)
                {
                    runtime = runtime.with_telemetry_capture(interval, sink.clone());
                }
                if let Some((sample_interval_ms, observer)) = telemetry {
                    runtime = runtime.with_telemetry_observer(
                        sample_interval_ms,
                        Box::new(TelemetryObserverBoundary(observer)),
                    );
                }
                runtime.run().map_err(runtime_error)?.0
            }
        };

        let mut report = collector
            .finish()
            .with_wall_time_ms(wall_start.elapsed().as_secs_f64() * 1_000.0);
        if let Some(capture) = telemetry_capture {
            report.telemetry = Some(capture.finish(&mut report, retain_per_request));
        }
        report.kv_eviction_policy = engine_config.kv_eviction_policy;
        report.kv_transfer_provenance = cross_tp_transfer;
        report.kv_eviction_assumption = (engine_config.kv_eviction_policy
            == KvEvictionPolicy::Belady)
            .then_some("global_input_trace_order_v1");
        Ok(report)
    }
}

fn prepare_belady_oracle(
    input: &mut ReplayRuntimeInput,
    engine_block_size: usize,
) -> ReplayResult<BeladyOracle> {
    let block_size = u32::try_from(engine_block_size)
        .ok()
        .filter(|size| *size > 0)
        .ok_or_else(|| {
            ReplayError::InvalidSpec("belady requires a positive u32 block size".into())
        })?;
    // This external, noncausal forecast only ranks native eviction candidates.
    // It never populates KV, changes arrivals, or predicts future routing. Demand
    // means input occurrences, not actual chunk/recomputation/output accesses;
    // refining it from simulated execution would change the deliberate contract.
    let requests = match input {
        ReplayRuntimeInput::Requests(requests) => {
            let mut previous_arrival = 0.0;
            let mut forecast = Vec::with_capacity(requests.len());
            for request in requests {
                if !request.prompt_tokens_are_placement_safe() {
                    return Err(ReplayError::InvalidSpec(
                        "belady requires materialized input tokens or trace block hashes; length-only prompts are unsupported"
                            .into(),
                    ));
                }
                let arrival = request.arrival_timestamp_ms.ok_or_else(|| {
                    ReplayError::InvalidSpec("belady requires fixed request arrival times".into())
                })?;
                if !arrival.is_finite() || arrival < previous_arrival {
                    return Err(ReplayError::InvalidSpec(
                        "belady runtime requests must have finite, nonnegative arrival times in queue order"
                            .into(),
                    ));
                }
                previous_arrival = arrival;
                let request_id = *request.uuid.get_or_insert_with(Uuid::new_v4);
                forecast.push((
                    request_id,
                    crate::replay::loadgen::ReplayRequestHashes::from_tokens_with_cache_salt(
                        &request.tokens,
                        block_size,
                        request.cache_salt.as_deref(),
                    )
                    .sequence_hashes,
                ));
            }
            forecast
        }
        ReplayRuntimeInput::Workload(driver) => {
            driver
                .prepare_belady_requests(engine_block_size)
                .map_err(|error| ReplayError::InvalidSpec(format!("{error:#}")))?
        }
        ReplayRuntimeInput::GeneratedRequests(_) => {
            return Err(ReplayError::InvalidSpec(
                "belady requires a complete open-loop input trace; generated requests are unsupported"
                    .into(),
            ));
        }
    };
    BeladyOracle::new(requests).map_err(|error| ReplayError::InvalidSpec(format!("{error:#}")))
}

fn validate_request_dp_ranks(spec: &ReplaySpec, limits: DpRankLimits) -> ReplayResult<()> {
    for request in &spec.requests {
        // A peer-fetch hint's source worker is not checked: workers come and go under
        // scaling, so placement drops a hint whose source worker is not live instead.
        limits
            .check(
                request.dp_rank,
                request.prefill_dp_rank,
                request.kv_hints.map(|hints| hints.source_dp_rank),
            )
            .map_err(|message| {
                ReplayError::InvalidSpec(format!("request {:?} {message}", request.id))
            })?;
    }
    Ok(())
}

fn should_warn_forced_attention_dp(
    topology: &ReplayTopology,
    engine: &ReplayEngineConfig,
    extra_cpu_overhead: Option<ExtraCpuOverhead>,
) -> bool {
    if extra_cpu_overhead.is_some_and(|extra| extra.jitter_ms > 0.0) {
        return false;
    }
    let uses_forced = |role: Option<&ReplayRoleConfig>| {
        let (dp, rank) = role.map_or((engine.dp_size, &engine.rank), |role| {
            (role.dp_size, &role.rank)
        });
        dp > 1 && rank.nextn_acceptance_sampling == NextnAcceptanceSampling::TrtllmForced
    };
    match topology {
        ReplayTopology::Aggregated { .. } => uses_forced(None),
        ReplayTopology::Disaggregated { .. } => uses_forced(engine.decode.as_ref()),
    }
}

fn dp_rank_limits(spec: &ReplaySpec, engine_config: &ReplayEngineConfig) -> DpRankLimits {
    // `role` clones the rank config, so read each stage's dp_size once.
    let [aggregated, prefill, decode] = [
        WorkerStage::Aggregated,
        WorkerStage::Prefill,
        WorkerStage::Decode,
    ]
    .map(|stage| engine_config.role(stage).dp_size);
    DpRankLimits {
        disaggregated: matches!(spec.topology, ReplayTopology::Disaggregated { .. }),
        aggregated,
        prefill,
        decode,
    }
}

#[allow(clippy::large_enum_variant)] // Built once per run and consumed at once; boxing only adds an allocation.
enum AdmissionInput {
    Runtime {
        input: ReplayRuntimeInput,
        mode: ReplayMode,
    },
    External {
        source: Box<dyn ReplayWorkloadSource>,
        ranks: DpRankLimits,
        max_steps_per_instant: NonZeroU32,
    },
}

fn admission_queue<Metadata: ReplayAdmissionMetadata>(
    admission: AdmissionInput,
) -> ReplayResult<AdmissionQueue<Metadata>> {
    let (input, mode) = match admission {
        AdmissionInput::External {
            source,
            ranks,
            max_steps_per_instant,
        } => {
            return Ok(AdmissionQueue::new_external(
                source,
                ranks,
                max_steps_per_instant,
            ));
        }
        AdmissionInput::Runtime { input, mode } => (input, mode),
    };
    Ok(match input {
        ReplayRuntimeInput::Requests(requests) => AdmissionQueue::new_requests(requests, mode),
        ReplayRuntimeInput::GeneratedRequests(requests) => {
            let ReplayMode::Concurrency { max_in_flight } = mode else {
                return Err(ReplayError::InvalidSpec(
                    "generated requests require max_in_flight".into(),
                ));
            };
            AdmissionQueue::new_generated_requests(requests, max_in_flight)
        }
        ReplayRuntimeInput::Workload(driver) => AdmissionQueue::new_workload(driver, mode),
    })
}

fn positive_delay(delay_ms: f64) -> Option<f64> {
    (delay_ms > 0.0).then_some(delay_ms)
}

fn lower_requests(
    spec: &ReplaySpec,
    determinism: ReplayDeterminism,
) -> ReplayResult<VecDeque<DirectRequest>> {
    let mut pending = spec
        .requests
        .iter()
        .enumerate()
        .map(|(index, request)| -> ReplayResult<_> {
            let request_id = match determinism {
                ReplayDeterminism::Random => Uuid::new_v4(),
                ReplayDeterminism::CanonicalV1 => Uuid::from_u128(
                    u128::try_from(index)
                        .expect("usize always fits u128")
                        .checked_add(1)
                        .expect("replay request index overflow"),
                ),
            };
            let (tokens, prompt_token_source) = match &request.input_token_ids {
                Some(tokens) => (tokens.clone(), ReplayPromptTokenSource::Materialized),
                None => {
                    let seed = u32::try_from(index)
                        .unwrap_or(u32::MAX)
                        .wrapping_mul(1_000_003);
                    (
                        (0..request.input_tokens)
                            .map(|offset| {
                                seed.wrapping_add(u32::try_from(offset).unwrap_or(u32::MAX))
                            })
                            .collect(),
                        ReplayPromptTokenSource::LengthOnlySynthetic,
                    )
                }
            };
            let routing = request.routing_metadata()?;
            Ok(DirectRequest {
                tokens,
                cache_salt: request.cache_salt.clone().filter(|salt| !salt.is_empty()),
                max_output_tokens: request.output_tokens,
                output_token_ids: request.output_token_ids.clone(),
                uuid: Some(request_id),
                dp_rank: 0,
                preferred_dp_rank: request.dp_rank,
                preferred_prefill_dp_rank: request.prefill_dp_rank,
                kv_hints: request.kv_hints,
                arrival_timestamp_ms: Some(request.arrival_time_ms),
                priority: routing.priority,
                strict_priority: routing.strict_priority,
                policy_class: routing.policy_class,
                replay_context: Some(ReplayRequestContext {
                    authored_id: request.id.clone(),
                    session_id: request.session_id.clone(),
                    turn_index: request.turn_index,
                    metadata: request.metadata.clone(),
                    prompt_token_source,
                    agentic: None,
                }),
                images: Vec::new(),
            })
        })
        .collect::<ReplayResult<Vec<_>>>()?;
    pending.sort_by(|left, right| {
        left.arrival_timestamp_ms
            .expect("ReplaySpec request always has an arrival")
            .total_cmp(
                &right
                    .arrival_timestamp_ms
                    .expect("ReplaySpec request always has an arrival"),
            )
    });
    Ok(pending.into())
}

fn apply_runtime_determinism(input: &mut ReplayRuntimeInput, determinism: ReplayDeterminism) {
    if determinism != ReplayDeterminism::CanonicalV1 {
        return;
    }
    match input {
        ReplayRuntimeInput::Requests(requests) => {
            for (index, request) in requests.iter_mut().enumerate() {
                request.uuid = Some(Uuid::from_u128(
                    u128::try_from(index)
                        .expect("usize always fits u128")
                        .checked_add(1)
                        .expect("replay request index overflow"),
                ));
            }
        }
        ReplayRuntimeInput::GeneratedRequests(requests) => requests.set_canonical_ids(),
        ReplayRuntimeInput::Workload(driver) => {
            driver.set_deterministic_request_ids(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::protocol::AuthoredKvHints;
    use crate::replay::{
        ProviderSpec, ReplayAdapters, ReplayRequest, ReplayTopology, WorkerPoolSpec,
    };

    #[test]
    fn cache_salt_keeps_belady_demand_in_the_request_namespace() {
        let salts = [Some("alpha"), Some("beta"), None];
        let mut input = ReplayRuntimeInput::Requests(
            salts
                .iter()
                .enumerate()
                .map(|(index, salt)| DirectRequest {
                    tokens: vec![1, 2, 3, 4],
                    cache_salt: salt.map(str::to_owned),
                    uuid: Some(Uuid::from_u128(index as u128 + 1)),
                    arrival_timestamp_ms: Some(index as f64),
                    ..Default::default()
                })
                .collect(),
        );
        let oracle = prepare_belady_oracle(&mut input, 2).unwrap();
        for (index, salt) in salts.into_iter().enumerate() {
            let hashes = crate::replay::loadgen::ReplayRequestHashes::from_tokens_with_cache_salt(
                &[1, 2, 3, 4],
                2,
                salt,
            );
            for hash in &hashes.sequence_hashes {
                assert_eq!(oracle.next_use(*hash), index);
            }
            oracle.retire_requests([Uuid::from_u128(index as u128 + 1)]);
            for hash in hashes.sequence_hashes {
                assert_eq!(oracle.next_use(hash), usize::MAX);
            }
        }
    }

    #[test]
    fn belady_native_forecast_preserves_queue_identity_and_rejects_unordered_arrivals() {
        let first_id = Uuid::from_u128(91);
        let mut input = ReplayRuntimeInput::Requests(VecDeque::from([
            DirectRequest {
                tokens: vec![11, 12, 13, 14],
                uuid: Some(first_id),
                arrival_timestamp_ms: Some(1.0),
                ..Default::default()
            },
            DirectRequest {
                tokens: vec![11, 12, 21, 22],
                arrival_timestamp_ms: Some(1.0),
                ..Default::default()
            },
        ]));
        let oracle = prepare_belady_oracle(&mut input, 2).unwrap();
        let ReplayRuntimeInput::Requests(requests) = &mut input else {
            unreachable!()
        };
        assert_eq!(requests[0].uuid, Some(first_id));
        assert_eq!(requests[0].arrival_timestamp_ms, Some(1.0));
        assert_eq!(requests[1].arrival_timestamp_ms, Some(1.0));
        let second_id = requests[1].uuid.unwrap();
        let shared_hash = input_sequence_hashes(&requests[0].tokens, 2)[0];
        assert_eq!(oracle.next_use(shared_hash), 0);
        oracle.retire_requests([second_id]);
        assert_eq!(oracle.next_use(shared_hash), 0);
        oracle.retire_requests([first_id]);
        assert_eq!(oracle.next_use(shared_hash), usize::MAX);

        requests[1].arrival_timestamp_ms = Some(0.0);
        assert!(prepare_belady_oracle(&mut input, 2).is_err());
        let ReplayRuntimeInput::Requests(requests) = &input else {
            unreachable!()
        };
        assert_eq!(requests[0].uuid, Some(first_id));
        assert_eq!(requests[1].uuid, Some(second_id));
    }

    #[test]
    fn belady_native_forecast_rejects_duplicate_ids_and_invalid_arrivals() {
        for arrival in [None, Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
            let mut input = ReplayRuntimeInput::Requests(VecDeque::from([DirectRequest {
                tokens: vec![1, 2],
                arrival_timestamp_ms: arrival,
                ..Default::default()
            }]));
            assert!(prepare_belady_oracle(&mut input, 2).is_err());
        }
        let request = DirectRequest {
            tokens: vec![1, 2],
            uuid: Some(Uuid::from_u128(1)),
            arrival_timestamp_ms: Some(0.0),
            ..Default::default()
        };
        let mut input = ReplayRuntimeInput::Requests(VecDeque::from([request.clone(), request]));
        assert!(prepare_belady_oracle(&mut input, 2).is_err());
    }

    #[test]
    fn replay_spec_lowering_preserves_correlation_routing_and_prompt_provenance() {
        let spec = ReplaySpec {
            version: 1,
            encoder: None,
            topology: ReplayTopology::Aggregated {
                workers: WorkerPoolSpec::default(),
            },
            engine: serde_json::Value::Null,
            adapters: ReplayAdapters {
                placement: ProviderSpec::round_robin(),
                scaling: ProviderSpec::no_scaling(),
            },
            max_sim_time_ms: None,
            max_in_flight: None,
            record_per_request: true,
            sla: Default::default(),
            requests: vec![
                ReplayRequest {
                    cache_salt: None,
                    id: "length-only".into(),
                    arrival_time_ms: 0.0,
                    input_tokens: 3,
                    input_token_ids: None,
                    output_tokens: 2,
                    output_token_ids: None,
                    dp_rank: Some(2),
                    prefill_dp_rank: Some(1),
                    kv_hints: None,
                    session_id: Some("session-a".into()),
                    turn_index: Some(4),
                    metadata: serde_json::json!({
                        "priority": -7,
                        "strict_priority": 9,
                        "policy_class": "latency",
                        "caller_tag": "preserved"
                    }),
                },
                ReplayRequest {
                    cache_salt: None,
                    id: "materialized".into(),
                    arrival_time_ms: 1.0,
                    input_tokens: 2,
                    input_token_ids: Some(vec![41, 42]),
                    output_tokens: 1,
                    output_token_ids: None,
                    dp_rank: None,
                    prefill_dp_rank: None,
                    kv_hints: None,
                    session_id: None,
                    turn_index: None,
                    metadata: serde_json::Value::Null,
                },
            ],
        };

        let lowered = lower_requests(&spec, ReplayDeterminism::CanonicalV1)
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>();
        let first = &lowered[0];
        assert_eq!(first.uuid, Some(Uuid::from_u128(1)));
        assert_eq!(first.priority, -7);
        assert_eq!(first.strict_priority, 9);
        assert_eq!(first.policy_class.as_deref(), Some("latency"));
        assert_eq!(first.preferred_dp_rank, Some(2));
        assert_eq!(first.preferred_prefill_dp_rank, Some(1));
        assert!(!first.prompt_tokens_are_placement_safe());
        let context = first.replay_context.as_ref().unwrap();
        assert_eq!(context.authored_id, "length-only");
        assert_eq!(context.session_id.as_deref(), Some("session-a"));
        assert_eq!(context.turn_index, Some(4));
        assert_eq!(context.metadata["caller_tag"], "preserved");

        assert_eq!(lowered[1].tokens, vec![41, 42]);
        assert!(lowered[1].prompt_tokens_are_placement_safe());
    }

    #[test]
    fn random_lowering_does_not_use_ordinal_request_uuids() {
        let spec = ReplaySpec {
            version: 1,
            encoder: None,
            topology: ReplayTopology::aggregated(1),
            engine: serde_json::Value::Null,
            adapters: ReplayAdapters::default(),
            max_sim_time_ms: None,
            max_in_flight: None,
            record_per_request: false,
            sla: Default::default(),
            requests: vec![ReplayRequest {
                cache_salt: None,
                id: "random".into(),
                arrival_time_ms: 0.0,
                input_tokens: 1,
                input_token_ids: Some(vec![1]),
                output_tokens: 1,
                output_token_ids: None,
                dp_rank: None,
                prefill_dp_rank: None,
                kv_hints: None,
                session_id: None,
                turn_index: None,
                metadata: serde_json::Value::Null,
            }],
        };

        let first = lower_requests(&spec, ReplayDeterminism::Random)
            .unwrap()
            .pop_front()
            .unwrap();
        assert_ne!(first.uuid, Some(Uuid::from_u128(1)));
    }

    #[test]
    fn authored_kv_hints_round_trip_and_are_omitted_when_absent() {
        let spec: ReplaySpec = serde_json::from_value(serde_json::json!({
            "topology": {"kind": "aggregated", "workers": {"initial_workers": 2}},
            "requests": [
                {
                    "id": "hinted",
                    "arrival_time_ms": 0.0,
                    "input_tokens": 4,
                    "output_tokens": 1,
                    "kv_hints": {"source_worker": 0, "source_dp_rank": 1},
                },
                {"id": "plain", "arrival_time_ms": 1.0, "input_tokens": 4, "output_tokens": 1},
            ],
        }))
        .unwrap();
        let hints = AuthoredKvHints {
            source_worker: 0,
            source_dp_rank: 1,
        };
        assert_eq!(spec.requests[0].kv_hints, Some(hints));
        assert_eq!(spec.requests[1].kv_hints, None);

        // The field round-trips, and a request without it serializes exactly as before.
        let value = serde_json::to_value(&spec).unwrap();
        assert_eq!(
            value["requests"][0]["kv_hints"],
            serde_json::json!({"source_worker": 0, "source_dp_rank": 1})
        );
        assert_eq!(
            value["requests"][1],
            serde_json::json!({
                "id": "plain",
                "arrival_time_ms": 1.0,
                "input_tokens": 4,
                "output_tokens": 1,
            })
        );
        assert_eq!(serde_json::from_value::<ReplaySpec>(value).unwrap(), spec);
    }

    #[test]
    fn authored_kv_hint_rank_outside_dp_size_is_rejected_at_spec_load() {
        let run = |topology: serde_json::Value, engine: serde_json::Value| {
            let spec: ReplaySpec = serde_json::from_value(serde_json::json!({
                "topology": topology,
                "engine": engine,
                "requests": [{
                    "id": "hinted",
                    "arrival_time_ms": 0.0,
                    "input_tokens": 4,
                    "output_tokens": 1,
                    "kv_hints": {"source_worker": 0, "source_dp_rank": 1},
                }],
            }))
            .unwrap();
            match Replayer::new(spec, ReplayEngineFactory::new())
                .unwrap()
                .run()
            {
                Err(ReplayError::InvalidSpec(message)) => message,
                other => panic!("an out-of-range hint rank must be an invalid spec: {other:?}"),
            }
        };
        let aggregated = run(
            serde_json::json!({"kind": "aggregated", "workers": {"initial_workers": 2}}),
            serde_json::json!({"dp_size": 1}),
        );
        // P/D checks the prefill pool, even when the decode pool has the rank.
        let disaggregated = run(
            serde_json::json!({
                "kind": "disaggregated",
                "prefill": {"initial_workers": 1},
                "decode": {"initial_workers": 1},
            }),
            serde_json::json!({"prefill": {"dp_size": 1}, "decode": {"dp_size": 2}}),
        );
        for (message, pool) in [(aggregated, "aggregated"), (disaggregated, "prefill")] {
            assert!(message.contains("request \"hinted\""), "{message}");
            assert!(message.contains(&format!("{pool} placement")), "{message}");
            assert!(
                message.contains("rank 1 is out of range for dp_size 1"),
                "{message}"
            );
        }
    }
}

#[cfg(test)]
mod generated_replay_tests {
    use super::*;
    use crate::engine::{Backend, EngineConfig, TimingModelConfig};
    use crate::replay::SlaThresholds;
    use crate::replay::loadgen::GeneratedRequests;
    use crate::replay::{
        CanonicalReplayCoverage, CanonicalReplayRecord, ReplayRoleConfig, WorkerPoolSpec,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    fn request(index: usize) -> DirectRequest {
        DirectRequest {
            tokens: (0..16 + index % 3)
                .map(|offset| (index * 100 + offset) as u32)
                .collect(),
            output_token_ids: Some(vec![17, 18, 19]),
            max_output_tokens: 3,
            uuid: Some(Uuid::from_u128(index as u128 + 100)),
            arrival_timestamp_ms: Some(index as f64 * 1000.0),
            ..Default::default()
        }
    }

    fn spec(backend: Backend, disagg: bool, cap: usize, prefix_caching: bool) -> ReplaySpec {
        let mut rank = EngineConfig::for_backend(backend);
        rank.block_size = 4;
        rank.num_gpu_blocks = 128;
        rank.max_num_seqs = 2;
        rank.max_num_batched_tokens = 16;
        rank.enable_prefix_caching = prefix_caching;
        rank.timing_model = TimingModelConfig::Fixed {
            prefill_ms: 1.0,
            decode_ms: 1.0,
        };
        let role = ReplayRoleConfig {
            rank: rank.clone(),
            ..Default::default()
        };
        let engine = ReplayEngineConfig {
            rank,
            prefill: disagg.then(|| role.clone()),
            decode: disagg.then_some(role),
            ..Default::default()
        };
        ReplaySpec {
            version: 1,
            encoder: None,
            topology: if disagg {
                ReplayTopology::Disaggregated {
                    prefill: WorkerPoolSpec {
                        initial_workers: 2,
                        startup_delay_ms: 2.0,
                    },
                    decode: WorkerPoolSpec {
                        initial_workers: 1,
                        startup_delay_ms: 0.0,
                    },
                    handoff_latency_ms: 1.0,
                }
            } else {
                ReplayTopology::aggregated(2)
            },
            engine: serde_json::to_value(engine).unwrap(),
            adapters: Default::default(),
            max_sim_time_ms: None,
            max_in_flight: Some(cap),
            record_per_request: true,
            sla: Default::default(),
            requests: Vec::new(),
        }
    }

    fn canonical(report: &ReplayReport, capture: ReplayCaptureOptions) -> Vec<u8> {
        CanonicalReplayRecord::build(
            report,
            serde_json::json!({}),
            &CanonicalReplayCoverage::from_report(report, capture),
            serde_json::json!({}),
        )
        .unwrap()
        .into_json_line()
        .unwrap()
    }

    #[test]
    fn forced_attention_dp_warns_only_without_jitter() {
        let topology = ReplayTopology::aggregated(1);
        let mut engine = ReplayEngineConfig {
            dp_size: 2,
            ..Default::default()
        };
        assert!(!should_warn_forced_attention_dp(&topology, &engine, None));
        engine.rank.nextn_acceptance_sampling = NextnAcceptanceSampling::TrtllmForced;
        assert!(should_warn_forced_attention_dp(&topology, &engine, None));
        let overhead = ExtraCpuOverhead {
            base_ms: 1.0,
            per_input_token_ms: 0.0,
            jitter_ms: 0.0,
        };
        assert!(should_warn_forced_attention_dp(
            &topology,
            &engine,
            Some(overhead)
        ));
        assert!(!should_warn_forced_attention_dp(
            &topology,
            &engine,
            Some(ExtraCpuOverhead {
                jitter_ms: 2.0,
                ..overhead
            }),
        ));
        engine.dp_size = 1;
        assert!(!should_warn_forced_attention_dp(&topology, &engine, None));

        let disagg = ReplayTopology::Disaggregated {
            prefill: WorkerPoolSpec {
                initial_workers: 1,
                startup_delay_ms: 0.0,
            },
            decode: WorkerPoolSpec {
                initial_workers: 1,
                startup_delay_ms: 0.0,
            },
            handoff_latency_ms: 0.0,
        };
        let forced_role = |dp_size| ReplayRoleConfig {
            dp_size,
            rank: engine.rank.clone(),
            ..Default::default()
        };
        let disagg_engine = ReplayEngineConfig {
            prefill: Some(forced_role(2)),
            decode: Some(forced_role(1)),
            ..Default::default()
        };
        assert!(!should_warn_forced_attention_dp(
            &disagg,
            &disagg_engine,
            None
        ));
        let disagg_decode_dp = ReplayEngineConfig {
            prefill: Some(forced_role(1)),
            decode: Some(forced_role(2)),
            ..Default::default()
        };
        assert!(should_warn_forced_attention_dp(
            &disagg,
            &disagg_decode_dp,
            None
        ));
    }

    #[test]
    fn generated_concurrency_matches_eager_reports_across_backends_and_topologies() {
        for backend in [Backend::Vllm, Backend::Sglang] {
            for disagg in [false, true] {
                for cap in [1, 4, 32] {
                    for prefix_caching in [false, true] {
                        for determinism in
                            [ReplayDeterminism::Random, ReplayDeterminism::CanonicalV1]
                        {
                            let spec = spec(backend, disagg, cap, prefix_caching);
                            let capture = ReplayCaptureOptions {
                                capture_per_request: true,
                                determinism,
                                ..Default::default()
                            };
                            let eager = Replayer::new(spec.clone(), ReplayEngineFactory::new())
                                .unwrap()
                                .with_runtime_input(ReplayRuntimeInput::Requests(
                                    (0..11).map(request).collect(),
                                ))
                                .with_capture_options(capture)
                                .run()
                                .unwrap();
                            let lazy = Replayer::new(spec, ReplayEngineFactory::new())
                                .unwrap()
                                .with_runtime_input(ReplayRuntimeInput::GeneratedRequests(
                                    GeneratedRequests::new(11, |index| Ok(request(index))),
                                ))
                                .with_capture_options(capture)
                                .run()
                                .unwrap();
                            assert_eq!(
                                canonical(&eager, capture),
                                canonical(&lazy, capture),
                                "{backend:?} disagg={disagg} cap={cap} prefix={prefix_caching} determinism={determinism:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_summary_matches_detailed_output_and_sla() {
        for backend in [Backend::Vllm, Backend::Sglang] {
            for disagg in [false, true] {
                for cutoff in [None, Some(0.0), Some(8.0)] {
                    let mut spec = spec(backend, disagg, 4, true);
                    spec.max_sim_time_ms = cutoff;
                    spec.sla = SlaThresholds {
                        ttft_ms: Some(3.0),
                        ..Default::default()
                    };
                    let mut reports = Vec::new();
                    for detailed in [false, true] {
                        spec.record_per_request = detailed;
                        let report = Replayer::new(spec.clone(), ReplayEngineFactory::new())
                            .unwrap()
                            .with_runtime_input(ReplayRuntimeInput::GeneratedRequests(
                                GeneratedRequests::new(41, |index| Ok(request(index))),
                            ))
                            .run()
                            .unwrap()
                            .with_wall_time_ms(0.0);
                        reports.push(serde_json::to_value(report).unwrap());
                    }
                    // Exact counts, goodput, rates, quantiles, and worker seconds.
                    // Mean/std accumulation order may differ at floating-point roundoff.
                    fn compare(a: &serde_json::Value, b: &serde_json::Value) {
                        if let (Some(a), Some(b)) = (a.as_f64(), b.as_f64()) {
                            assert!(
                                (a - b).abs() <= 1e-10 * a.abs().max(b.abs()).max(1.0),
                                "{a} != {b}"
                            );
                        } else if let (Some(a), Some(b)) = (a.as_object(), b.as_object()) {
                            assert_eq!(a.len(), b.len());
                            for (key, value) in a {
                                compare(value, &b[key]);
                            }
                        } else {
                            assert_eq!(a, b);
                        }
                    }
                    compare(&reports[0], &reports[1]);
                }
            }
        }
    }

    #[test]
    fn cutoff_does_not_generate_the_unadmitted_tail() {
        for disagg in [false, true] {
            let mut spec = spec(Backend::Vllm, disagg, 3, false);
            spec.max_sim_time_ms = Some(0.0);
            let generated = Arc::new(AtomicUsize::new(0));
            let counter = generated.clone();
            let source = GeneratedRequests::new(10_000_000, move |index| {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(request(index))
            });
            Replayer::new(spec, ReplayEngineFactory::new())
                .unwrap()
                .with_runtime_input(ReplayRuntimeInput::GeneratedRequests(source))
                .run()
                .unwrap();
            assert_eq!(generated.load(Ordering::SeqCst), 3);
        }
    }

    #[test]
    fn non_round_robin_placement_reports_provider_before_config() {
        let mut spec = spec(Backend::Vllm, false, 1, false);
        spec.adapters.placement = crate::replay::ProviderSpec {
            provider: "kv_router".into(),
            config: serde_json::json!({"overlap_weight": 1.0}),
        };
        let Err(error) = Replayer::new(spec, ReplayEngineFactory::new()) else {
            panic!("non-round_robin placement must be rejected");
        };
        assert!(
            error
                .to_string()
                .contains("engine composition requires round_robin placement"),
            "{error}"
        );
    }

    #[test]
    fn generated_requests_reject_open_loop_without_invoking_the_factory() {
        let mut spec = spec(Backend::Vllm, false, 1, false);
        spec.max_in_flight = None;
        let source = GeneratedRequests::new(1, |_| panic!("must validate mode before generation"));
        let error = Replayer::new(spec, ReplayEngineFactory::new())
            .unwrap()
            .with_runtime_input(ReplayRuntimeInput::GeneratedRequests(source))
            .run()
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("generated requests require max_in_flight")
        );
    }
}

#[cfg(test)]
mod wall_clock_tests {
    use super::*;
    use crate::engine::kv_connector_tests::{ok, serve};
    use crate::engine::{
        Backend, EngineConfig, KvConnectorConfig, PassLaunchConfig, TimingModelConfig,
    };
    use crate::replay::{ReplayRequest, ReplayRoleConfig, ReplayTopology, WorkerPoolSpec};
    use std::os::unix::net::UnixListener;
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::Duration;

    const FORWARD_MS: f64 = 5.0;
    const LOAD_MS: u64 = 100;
    const SAVE_MS: u64 = 50;
    /// A pass with a connector step: its loads, forward and saves. No test
    /// asserts a tight upper bound on a time, which a busy host does not keep.
    const STEP_PASS_MS: f64 = LOAD_MS as f64 + FORWARD_MS + SAVE_MS as f64;

    fn engine(connector: Option<&Path>) -> ReplayEngineConfig {
        let mut rank = EngineConfig::for_backend(Backend::Vllm);
        rank.block_size = 4;
        rank.num_gpu_blocks = 128;
        rank.max_num_seqs = 4;
        rank.max_num_batched_tokens = 64;
        rank.enable_prefix_caching = true;
        rank.timing_model = TimingModelConfig::Fixed {
            prefill_ms: FORWARD_MS,
            decode_ms: FORWARD_MS,
        };
        rank.kv_connector = connector.map(|endpoint| KvConnectorConfig {
            endpoint: endpoint.to_str().unwrap().into(),
            timeout_ms: 30_000,
        });
        ReplayEngineConfig {
            rank,
            ..Default::default()
        }
    }

    fn request(index: usize, arrival_time_ms: f64) -> ReplayRequest {
        ReplayRequest {
            cache_salt: None,
            id: format!("r{index}"),
            arrival_time_ms,
            input_tokens: 8,
            input_token_ids: Some((0..8).map(|token| (index * 100 + token) as u32).collect()),
            output_tokens: 3,
            output_token_ids: None,
            dp_rank: None,
            prefill_dp_rank: None,
            kv_hints: None,
            session_id: None,
            turn_index: None,
            metadata: serde_json::Value::Null,
        }
    }

    fn spec(
        mut engine: ReplayEngineConfig,
        topology: ReplayTopology,
        requests: Vec<ReplayRequest>,
    ) -> ReplaySpec {
        if matches!(topology, ReplayTopology::Disaggregated { .. }) {
            let role = ReplayRoleConfig {
                rank: engine.rank.clone(),
                ..Default::default()
            };
            engine.prefill = Some(role.clone());
            engine.decode = Some(role);
        }
        ReplaySpec {
            version: 1,
            encoder: None,
            topology,
            engine: serde_json::to_value(engine).unwrap(),
            adapters: Default::default(),
            max_sim_time_ms: None,
            max_in_flight: None,
            record_per_request: true,
            sla: Default::default(),
            requests,
        }
    }

    fn arrivals(arrivals_ms: &[f64]) -> Vec<ReplayRequest> {
        arrivals_ms
            .iter()
            .enumerate()
            .map(|(index, &arrival_time_ms)| request(index, arrival_time_ms))
            .collect()
    }

    fn run(spec: ReplaySpec, wall_clock: bool) -> ReplayResult<ReplayReport> {
        let replayer = Replayer::new(spec, ReplayEngineFactory::new())?;
        if wall_clock {
            replayer.with_wall_clock().run()
        } else {
            replayer.run()
        }
    }

    fn first_tokens_ms(report: &ReplayReport) -> Vec<f64> {
        let mut records = report.per_request.iter().collect::<Vec<_>>();
        records.sort_by(|a, b| a.request_id.cmp(&b.request_id));
        records
            .iter()
            .map(|record| record.first_token_ms.unwrap())
            .collect()
    }

    /// What a connector worker served: its operations, when its first load
    /// started and ended, and the failure its `close` carried.
    struct Served {
        ops: Vec<String>,
        first_load: Option<(Instant, Instant)>,
        close_error: Option<String>,
    }

    /// A connector worker that loads nothing and takes `LOAD_MS` and
    /// `SAVE_MS` for a step, or fails its loads with `load_error`.
    fn connector_worker(socket: &Path, load_error: Option<&'static str>) -> JoinHandle<Served> {
        connector_worker_with_loads(socket, load_error, |_| LOAD_MS)
    }

    /// As [`connector_worker`], with its `index`th load taking
    /// `load_ms(index)`. A load of 0 ms is a step that moves no KV data.
    fn connector_worker_with_loads(
        socket: &Path,
        load_error: Option<&'static str>,
        load_ms: fn(usize) -> u64,
    ) -> JoinHandle<Served> {
        let listener = UnixListener::bind(socket).unwrap();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut first_load = None;
            let mut loads = 0;
            let messages = serve(stream, |message| {
                Some(match message["op"].as_str().unwrap() {
                    "lookup" => serde_json::json!({"external": 0}),
                    "start_load" => {
                        let started = Instant::now();
                        let load_ms = load_ms(loads);
                        std::thread::sleep(Duration::from_millis(load_ms));
                        loads += 1;
                        first_load.get_or_insert((started, Instant::now()));
                        match load_error {
                            Some(error) => serde_json::json!({"error": error}),
                            None => serde_json::json!({"ok": true, "transfers": load_ms > 0}),
                        }
                    }
                    "wait_for_save" => {
                        std::thread::sleep(Duration::from_millis(SAVE_MS));
                        ok()
                    }
                    _ => ok(),
                })
            });
            Served {
                ops: messages
                    .iter()
                    .map(|message| message["op"].as_str().unwrap().to_string())
                    .collect(),
                first_load,
                close_error: messages
                    .last()
                    .and_then(|message| message["error"].as_str().map(str::to_string)),
            }
        })
    }

    #[rstest::rstest]
    #[case::aggregated(ReplayTopology::aggregated(2))]
    #[case::disaggregated(ReplayTopology::Disaggregated {
        prefill: WorkerPoolSpec { initial_workers: 1, startup_delay_ms: 0.0 },
        decode: WorkerPoolSpec { initial_workers: 1, startup_delay_ms: 0.0 },
        handoff_latency_ms: 1.0,
    })]
    fn a_wall_clock_run_reports_the_virtual_times_and_takes_as_long(
        #[case] topology: ReplayTopology,
    ) {
        let requests = arrivals(&[0.0, 3.0, 120.0]);
        let offline = run(
            spec(engine(None), topology.clone(), requests.clone()),
            false,
        )
        .unwrap();
        let started = Instant::now();
        let online = run(spec(engine(None), topology, requests), true).unwrap();
        let wall_ms = started.elapsed().as_secs_f64() * 1_000.0;

        // Without real I/O the clock only paces the run.
        let times = |report: &ReplayReport| {
            report
                .per_request
                .iter()
                .map(|record| (record.first_token_ms, record.terminal_time_ms))
                .collect::<Vec<_>>()
        };
        assert_eq!(times(&online), times(&offline));
        let last_ms = online
            .per_request
            .iter()
            .map(|record| record.terminal_time_ms)
            .fold(0.0, f64::max);
        assert!(last_ms > 120.0, "{last_ms}");
        assert!(wall_ms >= last_ms, "{wall_ms} < {last_ms}");
    }

    const LAUNCH: PassLaunchConfig = PassLaunchConfig {
        decode_ms: 8.0,
        piecewise_ms: 12.0,
        eager_ms: 20.0,
        max_cudagraph_capture_size: 512,
        eager_queue_fraction: 0.4,
    };

    #[rstest::rstest]
    #[case::aggregated(ReplayTopology::aggregated(1), None)]
    #[case::disaggregated(ReplayTopology::Disaggregated {
        prefill: WorkerPoolSpec { initial_workers: 1, startup_delay_ms: 0.0 },
        decode: WorkerPoolSpec { initial_workers: 1, startup_delay_ms: 0.0 },
        handoff_latency_ms: 1.0,
    }, None)]
    #[case::aggregated_with_launch(ReplayTopology::aggregated(1), Some(LAUNCH))]
    fn a_wall_clock_run_with_cpu_stages_reports_the_virtual_times(
        #[case] topology: ReplayTopology,
        #[case] launch: Option<PassLaunchConfig>,
    ) {
        let run = |wall_clock: bool| {
            let mut engine = engine(None);
            engine.rank.launch = launch;
            let spec = spec(engine, topology.clone(), arrivals(&[0.0, 3.0, 120.0]));
            let replayer = Replayer::new(spec, ReplayEngineFactory::new())
                .unwrap()
                .with_tokenization(1, 20.0, 1.0)
                .unwrap()
                .with_extra_cpu_overhead(2.0, 0.0)
                .unwrap()
                .with_detokenization(1, 3.0, 0.5)
                .unwrap();
            let report = if wall_clock {
                replayer.with_wall_clock().run()
            } else {
                replayer.run()
            }
            .unwrap();
            let mut records = report.per_request;
            records.sort_by(|a, b| a.request_id.cmp(&b.request_id));
            records
                .iter()
                .map(|record| {
                    (
                        record.tokenized_ms,
                        record.first_token_ms,
                        record.terminal_time_ms,
                    )
                })
                .collect::<Vec<_>>()
        };
        let online = run(true);
        assert_eq!(online, run(false));
        // 28 ms on the one tokenizer server, which the second request waits
        // for, then 2 ms that no request waits for.
        let tokenized_ms = online.iter().map(|times| times.0).collect::<Vec<_>>();
        assert_eq!(tokenized_ms, [Some(30.0), Some(58.0), Some(150.0)]);
    }

    #[test]
    fn a_connector_step_adds_its_loads_and_saves_to_the_pass() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("kv.sock");
        let worker = connector_worker(&socket, None);

        let report = run(
            spec(
                engine(Some(&socket)),
                ReplayTopology::aggregated(1),
                arrivals(&[0.0]),
            ),
            true,
        )
        .unwrap();

        // Only the prefill pass admits a request, so only it has a step.
        assert_eq!(
            worker.join().unwrap().ops,
            [
                "hello",
                "request",
                "lookup",
                "start_load",
                "wait_for_save",
                "close"
            ]
        );
        let first_token_ms = first_tokens_ms(&report)[0];
        assert!(first_token_ms >= STEP_PASS_MS, "{first_token_ms}");
    }

    struct TelemetrySamples(Arc<Mutex<Vec<ReplayTelemetrySnapshot>>>);

    impl ReplayTelemetryObserver for TelemetrySamples {
        fn on_sample(&mut self, sample: ReplayTelemetrySnapshot) -> anyhow::Result<()> {
            self.0.lock().unwrap().push(sample);
            Ok(())
        }
    }

    #[rstest::rstest]
    #[case::capture(true)]
    #[case::observer(false)]
    fn telemetry_ticks_preserve_pending_connector_io(#[case] capture: bool) {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("kv.sock");
        let worker = connector_worker(&socket, None);
        let samples = Arc::new(Mutex::new(Vec::new()));
        let replayer = Replayer::new(
            spec(
                engine(Some(&socket)),
                ReplayTopology::aggregated(1),
                arrivals(&[0.0]),
            ),
            ReplayEngineFactory::new(),
        )
        .unwrap()
        .with_wall_clock();
        let report = if capture {
            replayer.with_telemetry_capture(10.0).unwrap().run()
        } else {
            replayer
                .with_telemetry_observer(10.0, Box::new(TelemetrySamples(samples.clone())))
                .unwrap()
                .run()
        }
        .unwrap();
        assert_eq!(worker.join().unwrap().ops.last().unwrap(), "close");
        assert_eq!(report.request_counts.completed_requests, 1);
        assert_eq!(report.committed_prefill_tokens, 8);
        assert_eq!(report.request_counts.total_output_tokens, 3);
        assert!(first_tokens_ms(&report)[0] >= STEP_PASS_MS);
        let observed = if capture {
            report
                .telemetry
                .unwrap()
                .samples
                .into_iter()
                .map(|row| row.sample)
                .collect()
        } else {
            std::mem::take(&mut *samples.lock().unwrap())
        };
        // Several observational ticks occur while the only future semantic
        // wakeup is the connector load; none may retire or retry that pass.
        for at_ms in [10.0, 20.0, 30.0] {
            let sample = observed
                .iter()
                .find(|row| row.sampled_at_ms == at_ms)
                .unwrap();
            assert_eq!(sample.traffic.committed_prefill_tokens, 0);
            assert_eq!(sample.traffic.completed_requests, 0);
        }
        assert_eq!(
            observed
                .iter()
                .map(|row| row.traffic.committed_prefill_tokens)
                .sum::<u64>(),
            8
        );
    }

    #[rstest::rstest]
    #[case::no_canonical_event(&[0.0])]
    #[case::later_arrival(&[0.0, 500.0])]
    fn telemetry_ticks_during_connector_io_respect_the_time_limit(#[case] arrivals_ms: &[f64]) {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("kv.sock");
        let worker = connector_worker_with_loads(&socket, None, |_| 600);
        let mut spec = spec(
            engine(Some(&socket)),
            ReplayTopology::aggregated(1),
            arrivals(arrivals_ms),
        );
        spec.max_sim_time_ms = Some(30.0);
        let report = Replayer::new(spec, ReplayEngineFactory::new())
            .unwrap()
            .with_wall_clock()
            .with_telemetry_capture(10.0)
            .unwrap()
            .run()
            .unwrap();
        let returned = Instant::now();
        // The run does not wait for the load, which a busy host may not even
        // have started by the limit.
        let first_load = worker.join().unwrap().first_load;
        assert!(first_load.is_none_or(|(_, ended)| returned < ended));
        assert_eq!(report.committed_prefill_tokens, 0);
        assert_eq!(report.request_counts.completed_requests, 0);
        let capture = report.telemetry.unwrap();
        assert_eq!(capture.completion_status, "time_limited");
        let times: Vec<_> = capture
            .samples
            .iter()
            .map(|row| row.sample.sampled_at_ms)
            .collect();
        assert!(
            times.contains(&10.0) && times.contains(&20.0) && times.contains(&30.0),
            "{times:?}"
        );
        assert!(times.iter().all(|&at_ms| at_ms <= 30.0), "{times:?}");
    }

    #[rstest::rstest]
    #[case::workers(2, 1)]
    #[case::attention_dp_ranks(1, 2)]
    fn connector_steps_run_at_the_same_time(#[case] workers: usize, #[case] dp_size: u32) {
        let directory = tempfile::tempdir().unwrap();
        let socket = |worker: usize, dp_rank: u32| {
            directory.path().join(format!("kv-{worker}-{dp_rank}.sock"))
        };
        let served = [(0, 0), (workers - 1, dp_size - 1)]
            .map(|(worker, dp_rank)| connector_worker(&socket(worker, dp_rank), None));
        let mut engine = engine(Some(&directory.path().join("kv-{worker}-{dp_rank}.sock")));
        engine.dp_size = dp_size;
        let mut requests = arrivals(&[0.0, 0.0]);
        requests[1].dp_rank = Some(dp_size - 1);

        run(
            spec(engine, ReplayTopology::aggregated(workers), requests),
            true,
        )
        .unwrap();

        let [(first_start, first_end), (second_start, second_end)] =
            served.map(|worker| worker.join().unwrap().first_load.unwrap());
        // One after the other, a load would start when the other has ended.
        assert!(first_start < second_end && second_start < first_end);
    }

    #[test]
    fn an_arrival_during_a_connector_step_does_not_wait_for_it() {
        let directory = tempfile::tempdir().unwrap();
        let served = [0, 1].map(|worker| {
            connector_worker(&directory.path().join(format!("kv-{worker}.sock")), None)
        });
        let mut spec = spec(
            engine(Some(&directory.path().join("kv-{worker}.sock"))),
            ReplayTopology::aggregated(2),
            arrivals(&[0.0, 10.0, 20.0]),
        );
        // The second request joins the first on its worker, during that
        // worker's load; the third is the other worker's first.
        spec.adapters.placement.config = serde_json::json!({"session_affinity": true});
        for (index, session) in ["a", "a", "b"].into_iter().enumerate() {
            spec.requests[index].session_id = Some(session.into());
            spec.requests[index].turn_index = Some(index % 2);
        }

        run(spec, true).unwrap();

        let [(_, first_end), (second_start, _)] =
            served.map(|worker| worker.join().unwrap().first_load.unwrap());
        assert!(second_start < first_end);
    }

    #[test]
    fn a_tokenized_request_during_a_connector_step_does_not_wait_for_it() {
        let directory = tempfile::tempdir().unwrap();
        let served = [0, 1].map(|worker| {
            connector_worker(&directory.path().join(format!("kv-{worker}.sock")), None)
        });
        let mut spec = spec(
            engine(Some(&directory.path().join("kv-{worker}.sock"))),
            ReplayTopology::aggregated(2),
            arrivals(&[0.0, 25.0]),
        );
        spec.adapters.placement.config = serde_json::json!({"session_affinity": true});
        for (index, session) in ["a", "b"].into_iter().enumerate() {
            spec.requests[index].session_id = Some(session.into());
            spec.requests[index].turn_index = Some(0);
        }

        // The first request leaves its tokenizer at 20 ms and its worker
        // loads until 120 ms. The second leaves the other worker's tokenizer
        // at 45 ms, when that release is the only scheduled event.
        let report = Replayer::new(spec, ReplayEngineFactory::new())
            .unwrap()
            .with_tokenization(1, 20.0, 0.0)
            .unwrap()
            .with_wall_clock()
            .run()
            .unwrap();

        let mut records = report.per_request.iter().collect::<Vec<_>>();
        records.sort_by(|a, b| a.request_id.cmp(&b.request_id));
        assert_eq!(records[1].tokenized_ms, Some(45.0));
        let [(_, first_end), (second_start, _)] =
            served.map(|worker| worker.join().unwrap().first_load.unwrap());
        assert!(second_start < first_end);
    }

    #[rstest::rstest]
    #[case::in_the_engine_process(true, |_| LOAD_MS, true)]
    #[case::in_a_worker_process(false, |_| LOAD_MS, false)]
    // The second pass's step loads and saves nothing, as when LMCache has no
    // request to act on (a prefill continued short of its next chunk).
    #[case::without_kv_data_to_move(true, |index| [LOAD_MS, 0][index], false)]
    fn an_in_process_connector_step_delays_the_outputs_of_the_pass_before_it(
        #[case] async_scheduling: bool,
        #[case] load_ms: fn(usize) -> u64,
        #[case] delayed: bool,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("kv.sock");
        let worker = connector_worker_with_loads(&socket, None, load_ms);
        let mut engine = engine(Some(&socket));
        engine.rank.async_scheduling = Some(async_scheduling);

        // The second request arrives during the first pass, so the second
        // pass admits it and has a step.
        let report = run(
            spec(
                engine,
                ReplayTopology::aggregated(1),
                arrivals(&[0.0, 10.0]),
            ),
            true,
        )
        .unwrap();
        worker.join().unwrap();

        // Releasing a held completion must count each pass's prefill once.
        assert_eq!(report.committed_prefill_tokens, 16);

        // The first request's first token leaves the first pass and the
        // second's the second pass. vLLM processes the first pass's outputs
        // after the second pass's step when it runs that step itself and the
        // step moves KV data, which is when it processes the second pass's,
        // and before it otherwise.
        let first_tokens_ms = first_tokens_ms(&report);
        let second_step_ms = load_ms(1) as f64 + FORWARD_MS + SAVE_MS as f64;
        assert!(
            first_tokens_ms[1] >= STEP_PASS_MS + second_step_ms,
            "{first_tokens_ms:?}"
        );
        if delayed {
            assert_eq!(first_tokens_ms[0], first_tokens_ms[1]);
        } else {
            assert!(
                first_tokens_ms[0] < first_tokens_ms[1],
                "{first_tokens_ms:?}"
            );
        }
    }

    #[test]
    fn outputs_a_connector_worker_held_are_detokenized_when_it_releases_them() {
        const DETOKENIZE_MS: f64 = 7.0;
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("kv.sock");
        let worker = connector_worker(&socket, None);
        let mut engine = engine(Some(&socket));
        engine.rank.async_scheduling = Some(true);

        // The worker holds the first pass's outputs until the second pass's
        // step has run, as in the in-process case above.
        let report = Replayer::new(
            spec(
                engine,
                ReplayTopology::aggregated(1),
                arrivals(&[0.0, 10.0]),
            ),
            ReplayEngineFactory::new(),
        )
        .unwrap()
        .with_detokenization(1, DETOKENIZE_MS, 0.0)
        .unwrap()
        .with_wall_clock()
        .run()
        .unwrap();
        worker.join().unwrap();

        // The one detokenizer server takes the held outputs at their release
        // and the second pass's outputs after them. Taken at the first pass's
        // end, the held outputs would have reached the client before the
        // second step ended.
        let first_tokens_ms = first_tokens_ms(&report);
        assert!(
            first_tokens_ms[0] >= 2.0 * STEP_PASS_MS + DETOKENIZE_MS,
            "{first_tokens_ms:?}"
        );
        let apart_ms = first_tokens_ms[1] - first_tokens_ms[0];
        assert!(
            (apart_ms - DETOKENIZE_MS).abs() < 1e-6,
            "{first_tokens_ms:?}"
        );
    }

    #[rstest::rstest]
    // The limit falls in the first pass's load, and in the second pass's load
    // while the worker holds the first pass's outputs. Each load that the
    // limit cuts is long, so that a busy host does not move the limit past it.
    // A request that arrives during the cut load is never written to the
    // worker, even before the load's thread has sent anything; one that
    // arrives during a load that completes is.
    #[case::during_the_first_pass(&[0.0, 1.0], |_| 800, 200.0, false, 1)]
    #[case::while_outputs_are_held(&[0.0, 10.0], |index| [LOAD_MS, 1_200][index], 600.0, true, 2)]
    fn a_time_limit_ends_a_run_during_a_connector_step_and_counts_completed_passes(
        #[case] arrivals_ms: &[f64],
        #[case] load_ms: fn(usize) -> u64,
        #[case] max_sim_time_ms: f64,
        #[case] first_pass_completes: bool,
        #[case] requests_written: usize,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("kv.sock");
        let worker = connector_worker_with_loads(&socket, None, load_ms);
        let mut engine = engine(Some(&socket));
        engine.rank.async_scheduling = Some(true);
        let mut spec = spec(engine, ReplayTopology::aggregated(1), arrivals(arrivals_ms));
        spec.max_sim_time_ms = Some(max_sim_time_ms);

        let report = Replayer::new(spec, ReplayEngineFactory::new())
            .unwrap()
            .with_wall_clock()
            .with_telemetry_capture(100.0)
            .unwrap()
            .run()
            .unwrap();
        let returned = Instant::now();

        assert_eq!(
            report.committed_prefill_tokens,
            if first_pass_completes { 8 } else { 0 }
        );
        // A completed pass's prefill work is sampled when the pass completes,
        // not when its held outputs leave or the run ends.
        let sampled_by_400_ms = report
            .telemetry
            .unwrap()
            .samples
            .iter()
            .filter(|row| row.sample.sampled_at_ms <= 400.0)
            .map(|row| row.sample.traffic.committed_prefill_tokens)
            .sum::<u64>();
        assert_eq!(sampled_by_400_ms, report.committed_prefill_tokens);
        let served = worker.join().unwrap();
        // The run does not wait for a load that outlasts its limit.
        assert_eq!(
            returned < served.first_load.unwrap().1,
            !first_pass_completes
        );
        let requests = served.ops.iter().filter(|op| *op == "request").count();
        assert_eq!(requests, requests_written, "{:?}", served.ops);
        let told = served.close_error.unwrap();
        assert!(told.contains("time limit"), "{told}");
    }

    #[test]
    fn a_time_limit_during_the_forward_of_a_connector_step_tells_the_worker() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("kv.sock");
        let worker = connector_worker(&socket, None);
        let mut engine = engine(Some(&socket));
        engine.rank.timing_model = TimingModelConfig::Fixed {
            prefill_ms: 2_000.0,
            decode_ms: FORWARD_MS,
        };
        let mut spec = spec(engine, ReplayTopology::aggregated(1), arrivals(&[0.0]));
        spec.max_sim_time_ms = Some(600.0);

        run(spec, true).unwrap();

        // No load or save is running then, and the step is still open.
        let served = worker.join().unwrap();
        assert_eq!(
            served.ops,
            ["hello", "request", "lookup", "start_load", "close"]
        );
        let told = served.close_error.unwrap();
        assert!(told.contains("time limit"), "{told}");
    }

    struct SlowObserver;

    impl ReplayTelemetryObserver for SlowObserver {
        fn on_sample(&mut self, _: ReplayTelemetrySnapshot) -> anyhow::Result<()> {
            std::thread::sleep(Duration::from_millis(600));
            Ok(())
        }
    }

    #[rstest::rstest]
    #[case::fails(Some("disk full"))]
    #[case::succeeds(None)]
    fn a_late_replay_loop_ends_the_run_at_its_time_limit_whatever_the_cut_load_does(
        #[case] load_error: Option<&'static str>,
    ) {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("kv.sock");
        let worker = connector_worker_with_loads(&socket, load_error, |_| 400);
        // The second request arrives during the load, well after it started.
        let mut spec = spec(
            engine(Some(&socket)),
            ReplayTopology::aggregated(1),
            arrivals(&[0.0, 100.0]),
        );
        spec.max_sim_time_ms = Some(200.0);

        // The observer keeps the replay loop away from 150 ms until 750 ms,
        // past the limit and the load's reply.
        let report = Replayer::new(spec, ReplayEngineFactory::new())
            .unwrap()
            .with_wall_clock()
            .with_telemetry_observer(150.0, Box::new(SlowObserver))
            .unwrap()
            .run()
            .unwrap();

        assert_eq!(report.request_counts.completed_requests, 0);
        // The reply came after the limit, so the request registered during
        // the load is not written after it.
        let served = worker.join().unwrap();
        let requests = served.ops.iter().filter(|op| *op == "request").count();
        assert_eq!(requests, 1, "{:?}", served.ops);
    }

    #[test]
    fn the_wall_clock_reads_its_lag_after_a_wait() {
        let mut clock = crate::replay::runtime_utils::WallClock::default();
        clock.start();
        clock.wait_until(5.0);
        assert!(clock.max_lag_ms() > 0.0);
    }

    #[test]
    fn a_blocked_prompt_fails_an_in_process_connector_run_as_it_fails_offline() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("kv.sock");
        let worker = connector_worker(&socket, None);
        let mut engine = engine(Some(&socket));
        engine.rank.async_scheduling = Some(true);
        // The eight-token prompt never fits: every pass is empty, and the
        // worker holds each empty completion.
        engine.rank.max_num_batched_tokens = 4;
        engine.rank.enable_chunked_prefill = false;

        let error = run(
            spec(engine, ReplayTopology::aggregated(1), arrivals(&[0.0])),
            true,
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("effect-free zero-duration pass"), "{error}");
        worker.join().unwrap();
    }

    #[test]
    fn a_failed_connector_step_fails_the_run_and_every_session_with_the_workers_error() {
        let directory = tempfile::tempdir().unwrap();
        let [failing, idle] = [(0, Some("disk full")), (1, None)].map(|(worker, load_error)| {
            connector_worker(
                &directory.path().join(format!("kv-{worker}.sock")),
                load_error,
            )
        });

        // The one request goes to the first worker, whose load fails.
        let error = run(
            spec(
                engine(Some(&directory.path().join("kv-{worker}.sock"))),
                ReplayTopology::aggregated(2),
                arrivals(&[0.0]),
            ),
            true,
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("kv_connector step of worker 0"), "{error}");
        assert!(error.contains("disk full"), "{error}");
        failing.join().unwrap();
        let told = idle.join().unwrap().close_error.unwrap();
        assert!(told.contains("disk full"), "{told}");
    }
}
