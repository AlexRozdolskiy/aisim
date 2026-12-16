// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A pool's engine configuration, and the AISim replay it becomes.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use anyhow::{Result as AnyResult, bail};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::engine::{Backend, EngineConfig, TimingModelConfig};
use crate::replay::{
    AggregatedRoundRobinPlacement, CURRENT_REPLAY_SPEC_VERSION, NoEngineEvents, NoReplayMetadata,
    Placement, PlacementDecision, PlacementEffects, PlacementPolicy, PoolRoundRobinPlacement,
    ReplayAdapters, ReplayComposition, ReplayEngineConfig, ReplayRoleConfig, ReplayScalingDecision,
    ReplayScalingPolicy, ReplayScalingSnapshot, ReplaySpec, ReplayTopology, SlaThresholds,
    WorkerPoolSpec, WorkerTopology,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineMode {
    #[default]
    Aggregated,
    Disaggregated,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineBackend {
    #[default]
    Vllm,
    Sglang,
    Trtllm,
}

impl From<EngineBackend> for Backend {
    fn from(backend: EngineBackend) -> Self {
        match backend {
            EngineBackend::Vllm => Backend::Vllm,
            EngineBackend::Sglang => Backend::Sglang,
            EngineBackend::Trtllm => Backend::Trtllm,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParallelismConfig {
    pub tensor: u32,
    pub attention_data: u32,
}

impl Default for ParallelismConfig {
    fn default() -> Self {
        Self {
            tensor: 1,
            attention_data: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KvCacheConfig {
    pub block_size: usize,
    pub prefix_caching: bool,
    /// Per worker.
    pub num_gpu_blocks: Option<usize>,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            block_size: 64,
            prefix_caching: true,
            num_gpu_blocks: None,
        }
    }
}

const DEFAULT_GPU_BLOCKS: usize = 16_384;

/// A pool's engine configuration. Unknown keys are ignored.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PoolEngineConfig {
    pub mode: EngineMode,
    /// GPU class, which scales the timing model; see [`hardware_speedup`].
    pub hardware: String,
    pub backend: EngineBackend,
    pub context_length: Option<usize>,
    pub max_batched_tokens: usize,
    pub max_sequences: usize,
    /// Workers of an aggregated pool, and the default role size of a
    /// disaggregated one.
    pub replicas: usize,
    pub prefill_replicas: Option<usize>,
    pub decode_replicas: Option<usize>,
    pub parallelism: Option<ParallelismConfig>,
    pub kv_cache: KvCacheConfig,
    pub speedup_ratio: f64,
    pub timing_model: TimingModelConfig,
    /// Applies to workers added by scaling; a pool generation joins the
    /// router this long after it starts.
    pub startup_delay_ms: f64,
    pub handoff_latency_ms: f64,
    /// Native prefill-to-decode transfer bandwidth in decimal GB/s.
    pub kv_transfer_bandwidth: Option<f64>,
    /// Payload size for a linear KV cache, in bytes per token.
    pub kv_transfer_bytes_per_token: Option<usize>,
    /// Native rank settings, including grouped KV cache geometry.
    /// When supplied, these replace the Fleet rank presets.
    pub rank: Option<EngineConfig>,
}

impl Default for PoolEngineConfig {
    fn default() -> Self {
        Self {
            mode: EngineMode::Aggregated,
            hardware: "h100_sxm".into(),
            backend: EngineBackend::Vllm,
            context_length: None,
            max_batched_tokens: 8192,
            max_sequences: 256,
            replicas: 1,
            prefill_replicas: None,
            decode_replicas: None,
            parallelism: None,
            kv_cache: KvCacheConfig::default(),
            speedup_ratio: 1.0,
            timing_model: TimingModelConfig::Polynomial,
            startup_delay_ms: 0.0,
            handoff_latency_ms: 0.0,
            kv_transfer_bandwidth: None,
            kv_transfer_bytes_per_token: None,
            rank: None,
        }
    }
}

/// Relative (prefill, decode) speed of a GPU class against H100.
pub fn hardware_speedup(hardware: &str) -> (f64, f64) {
    const PROFILES: [(&str, f64, f64); 8] = [
        ("gb300", 2.8, 2.1),
        ("gb200", 2.25, 1.733),
        ("b200", 1.9, 1.467),
        ("h200", 1.3, 1.167),
        ("h100", 1.0, 1.0),
        ("a100", 0.6, 0.667),
        ("l40s", 0.5, 0.6),
        ("cpu", 0.8, 1.067),
    ];
    let hw = hardware.to_ascii_lowercase();
    PROFILES
        .iter()
        .find(|(prefix, _, _)| hw.contains(prefix))
        .map(|&(_, p, d)| (p, d))
        .unwrap_or((0.9, 0.933))
}

impl PoolEngineConfig {
    pub fn mode_name(&self) -> &'static str {
        match self.mode {
            EngineMode::Aggregated => "aggregated",
            EngineMode::Disaggregated => "disaggregated",
        }
    }

    pub fn prefill_workers(&self) -> usize {
        self.prefill_replicas.unwrap_or(self.replicas).max(1)
    }

    pub fn decode_workers(&self) -> usize {
        match self.mode {
            EngineMode::Aggregated => self.replicas.max(1),
            EngineMode::Disaggregated => self.decode_replicas.unwrap_or(self.replicas).max(1),
        }
    }

    /// Total GPUs provisioned by this pool configuration.
    pub fn total_gpus(&self) -> usize {
        let p = self.parallelism.as_ref();
        let tp = p.map_or(1, |x| x.tensor.max(1)) as usize;
        let dp = p.map_or(1, |x| x.attention_data.max(1)) as usize;
        let per_worker = tp * dp;
        match self.mode {
            EngineMode::Aggregated => self.decode_workers() * per_worker,
            EngineMode::Disaggregated => {
                (self.prefill_workers() + self.decode_workers()) * per_worker
            }
        }
    }

    /// Sequences the pool can run at once, or `None` when the native rank
    /// leaves its scheduler unbounded.
    pub fn max_concurrency(&self) -> Option<u64> {
        let dp = self
            .parallelism
            .as_ref()
            .map_or(1, |p| p.attention_data.max(1));
        let per_rank = match &self.rank {
            Some(rank) => rank.effective_max_num_seqs()?,
            None => self.max_sequences,
        };
        let total = per_rank
            .saturating_mul(self.decode_workers())
            .saturating_mul(dp as usize)
            .max(1);
        Some(u64::try_from(total).unwrap_or(u64::MAX))
    }

    /// KV blocks across the pool's decode (or aggregated) workers.
    pub fn total_kv_blocks(&self) -> u64 {
        let dp = self
            .parallelism
            .as_ref()
            .map_or(1, |p| p.attention_data.max(1));
        let per_worker = self.rank.as_ref().map_or_else(
            || self.kv_cache.num_gpu_blocks.unwrap_or(DEFAULT_GPU_BLOCKS),
            |rank| rank.num_gpu_blocks,
        );
        (per_worker * self.decode_workers() * dp as usize).max(1) as u64
    }

    /// Set the worker count of an aggregated pool, or scale both roles of a
    /// disaggregated pool by the same factor.
    pub fn scale_to(&mut self, workers: usize) {
        let workers = workers.max(1);
        match self.mode {
            EngineMode::Aggregated => self.replicas = workers,
            EngineMode::Disaggregated => {
                let factor = workers as f64 / self.decode_workers() as f64;
                let prefill = ((self.prefill_workers() as f64) * factor).round() as usize;
                self.prefill_replicas = Some(prefill.max(1));
                self.decode_replicas = Some(workers);
            }
        }
    }

    pub fn rank_config(&self) -> EngineConfig {
        let mut rank = self
            .rank
            .clone()
            .unwrap_or_else(|| self.default_rank_config());
        if let Some(bandwidth) = self.kv_transfer_bandwidth {
            rank.kv_transfer_bandwidth = Some(bandwidth);
        }
        if let Some(bytes) = self.kv_transfer_bytes_per_token {
            rank.kv_transfer_bytes_per_token = Some(bytes);
        }
        rank
    }

    fn default_rank_config(&self) -> EngineConfig {
        let mut cfg = EngineConfig::for_backend(self.backend.into());
        cfg.block_size = self.kv_cache.block_size.max(1);
        cfg.num_gpu_blocks = self.kv_cache.num_gpu_blocks.unwrap_or(DEFAULT_GPU_BLOCKS);
        cfg.max_num_seqs = self.max_sequences.max(1);
        cfg.max_num_batched_tokens = self.max_batched_tokens.max(1);
        cfg.max_model_len = self.context_length;
        cfg.enable_prefix_caching = self.kv_cache.prefix_caching;
        cfg.enable_chunked_prefill = true;
        let (prefill, decode) = hardware_speedup(&self.hardware);
        cfg.speedup_ratio = prefill * self.speedup_ratio.max(1e-3);
        cfg.decode_speedup_ratio = decode / prefill;
        cfg.timing_model = self.timing_model.clone();
        cfg
    }

    /// The replay spec of one generation of this pool. Requests come from
    /// the fleet, so the spec carries none.
    pub(crate) fn replay_spec(&self, record_per_request: bool) -> AnyResult<ReplaySpec> {
        let parallelism = self.parallelism.clone().unwrap_or_default();
        let dp_size = parallelism.attention_data.max(1);
        let tensor_parallel_size = parallelism.tensor.max(1);
        let rank = self.rank_config();
        let workers = |count: usize| WorkerPoolSpec {
            initial_workers: count,
            startup_delay_ms: self.startup_delay_ms.max(0.0),
        };
        let (topology, engine) = match self.mode {
            EngineMode::Aggregated => (
                ReplayTopology::Aggregated {
                    workers: workers(self.decode_workers()),
                },
                ReplayEngineConfig {
                    dp_size,
                    tensor_parallel_size,
                    rank,
                    ..ReplayEngineConfig::default()
                },
            ),
            EngineMode::Disaggregated => {
                let role = |rank: EngineConfig| ReplayRoleConfig {
                    dp_size,
                    tensor_parallel_size,
                    rank,
                    ..ReplayRoleConfig::default()
                };
                (
                    ReplayTopology::Disaggregated {
                        prefill: workers(self.prefill_workers()),
                        decode: workers(self.decode_workers()),
                        handoff_latency_ms: self.handoff_latency_ms.max(0.0),
                    },
                    ReplayEngineConfig {
                        dp_size,
                        tensor_parallel_size,
                        rank: rank.clone(),
                        prefill: Some(role(rank.clone())),
                        decode: Some(role(rank)),
                        ..ReplayEngineConfig::default()
                    },
                )
            }
        };
        if !(self.speedup_ratio.is_finite() && self.speedup_ratio > 0.0) {
            bail!("speedup_ratio must be positive, got {}", self.speedup_ratio);
        }
        Ok(ReplaySpec {
            version: CURRENT_REPLAY_SPEC_VERSION,
            topology,
            engine: serde_json::to_value(engine)?,
            adapters: ReplayAdapters::default(),
            max_sim_time_ms: None,
            max_in_flight: None,
            record_per_request,
            sla: SlaThresholds::default(),
            encoder: None,
            requests: Vec::new(),
        })
    }
}

/// Worker targets handed from the fleet to a running replay.
#[derive(Debug, Default)]
pub(crate) struct ScaleTarget {
    pending: Mutex<VecDeque<WorkerTarget>>,
}

#[derive(Debug)]
struct WorkerTarget {
    prefill: Option<usize>,
    decode: usize,
}

impl ScaleTarget {
    pub(crate) fn request(&self, engine: &PoolEngineConfig) {
        self.pending.lock().unwrap().push_back(WorkerTarget {
            prefill: (engine.mode == EngineMode::Disaggregated).then(|| engine.prefill_workers()),
            decode: engine.decode_workers(),
        });
    }

    pub(crate) fn pending_count(&self) -> usize {
        self.pending.lock().unwrap().len()
    }
}

pub(crate) struct FleetScaling(pub(crate) Arc<ScaleTarget>);

impl ReplayScalingPolicy for FleetScaling {
    fn initial_tick_ms(&mut self) -> anyhow::Result<f64> {
        Ok(f64::INFINITY)
    }

    fn on_tick(
        &mut self,
        _snapshot: ReplayScalingSnapshot,
    ) -> anyhow::Result<ReplayScalingDecision> {
        let pending = self.0.pending.lock().unwrap().pop_front();
        Ok(ReplayScalingDecision {
            target_prefill: pending.as_ref().and_then(|target| target.prefill),
            target_decode: pending.map(|target| target.decode),
            next_tick_ms: None,
        })
    }
}

/// Real-time per-request observations captured from AISim placement & prefill
/// hooks without needing unbounded in-memory `PerRequestRecord` retention.
#[derive(Debug, Default, Clone, Copy)]
pub struct RequestObservation {
    pub worker_id: Option<usize>,
    pub reused_input_tokens: Option<usize>,
}

pub type RequestObservations = Arc<Mutex<HashMap<Uuid, RequestObservation>>>;

/// Wraps a pool [`PlacementPolicy`] to observe worker placement and
/// `prefill_started` KV cache reuse in real time.
pub struct ObservingPlacement<Inner> {
    inner: Inner,
    observations: RequestObservations,
    scheduler_to_worker: HashMap<usize, usize>,
    record_worker: bool,
}

impl<Inner> ObservingPlacement<Inner> {
    pub fn new(
        inner: Inner,
        topology: &[WorkerTopology],
        observations: RequestObservations,
        record_worker: bool,
    ) -> Self {
        let mut scheduler_to_worker = HashMap::new();
        for w in topology {
            for &sid in &w.scheduler_ids {
                scheduler_to_worker.insert(sid, w.worker_id);
            }
        }
        Self {
            inner,
            observations,
            scheduler_to_worker,
            record_worker,
        }
    }

    fn record_placement(&self, placement: &Placement) {
        if !self.record_worker {
            return;
        }
        let worker_id = self
            .scheduler_to_worker
            .get(&placement.scheduler_id)
            .copied()
            .unwrap_or(placement.scheduler_id);
        let mut guard = self.observations.lock().unwrap();
        guard.entry(placement.request_id).or_default().worker_id = Some(worker_id);
    }

    fn record_released(&self, released: &[Placement]) {
        if !self.record_worker || released.is_empty() {
            return;
        }
        let mut guard = self.observations.lock().unwrap();
        for p in released {
            let worker_id = self
                .scheduler_to_worker
                .get(&p.scheduler_id)
                .copied()
                .unwrap_or(p.scheduler_id);
            guard.entry(p.request_id).or_default().worker_id = Some(worker_id);
        }
    }
}

impl<Request, Inner: PlacementPolicy<Request>> PlacementPolicy<Request>
    for ObservingPlacement<Inner>
{
    type Metadata = Inner::Metadata;
    type Observation = Inner::Observation;

    fn place(
        &mut self,
        request: &Request,
        metadata: Self::Metadata,
        session_id: Option<String>,
        now_ms: f64,
    ) -> AnyResult<PlacementEffects> {
        let effects = self.inner.place(request, metadata, session_id, now_ms)?;
        if let PlacementDecision::Immediate(p) = &effects.decision {
            self.record_placement(p);
        }
        self.record_released(&effects.released);
        Ok(effects)
    }

    fn observe(
        &mut self,
        observation: Self::Observation,
        now_ms: f64,
    ) -> AnyResult<Vec<Placement>> {
        let released = self.inner.observe(observation, now_ms)?;
        self.record_released(&released);
        Ok(released)
    }

    fn dispatch_committed(&mut self, request_id: Uuid, now_ms: f64) -> AnyResult<()> {
        self.inner.dispatch_committed(request_id, now_ms)
    }

    fn dispatch_aborted(&mut self, request_id: Uuid, now_ms: f64) -> AnyResult<()> {
        self.inner.dispatch_aborted(request_id, now_ms)
    }

    fn advance_clock(&mut self, now_ms: f64) -> AnyResult<Vec<Placement>> {
        let released = self.inner.advance_clock(now_ms)?;
        self.record_released(&released);
        Ok(released)
    }

    fn needs_scheduler_load(&self, scheduler_id: usize, now_ms: f64, terminal: bool) -> bool {
        self.inner
            .needs_scheduler_load(scheduler_id, now_ms, terminal)
    }

    fn observe_scheduler_load(
        &mut self,
        scheduler_id: usize,
        tokens: usize,
        requests: usize,
        now_ms: f64,
    ) {
        self.inner
            .observe_scheduler_load(scheduler_id, tokens, requests, now_ms);
    }

    fn cancel_pending(&mut self, request_id: Uuid) -> bool {
        self.inner.cancel_pending(request_id)
    }

    fn request_terminal(&mut self, request_id: Uuid, now_ms: f64) -> AnyResult<Vec<Placement>> {
        let released = self.inner.request_terminal(request_id, now_ms)?;
        self.record_released(&released);
        Ok(released)
    }

    fn prefill_started(
        &mut self,
        request_id: Uuid,
        reused_input_tokens: usize,
        now_ms: f64,
    ) -> AnyResult<Vec<Placement>> {
        {
            let mut guard = self.observations.lock().unwrap();
            let entry = guard.entry(request_id).or_default();
            entry.reused_input_tokens = Some(
                entry
                    .reused_input_tokens
                    .map_or(reused_input_tokens, |prev| prev.max(reused_input_tokens)),
            );
        }
        let released = self
            .inner
            .prefill_started(request_id, reused_input_tokens, now_ms)?;
        self.record_released(&released);
        Ok(released)
    }

    fn prefill_completed(&mut self, request_id: Uuid, now_ms: f64) -> AnyResult<Vec<Placement>> {
        let released = self.inner.prefill_completed(request_id, now_ms)?;
        self.record_released(&released);
        Ok(released)
    }

    fn pending_count(&self) -> usize {
        self.inner.pending_count()
    }

    fn worker_ready(&mut self, worker: WorkerTopology, now_ms: f64) -> AnyResult<Vec<Placement>> {
        for &sid in &worker.scheduler_ids {
            self.scheduler_to_worker.insert(sid, worker.worker_id);
        }
        let released = self.inner.worker_ready(worker, now_ms)?;
        self.record_released(&released);
        Ok(released)
    }

    fn worker_draining(
        &mut self,
        worker: WorkerTopology,
        now_ms: f64,
    ) -> AnyResult<Vec<Placement>> {
        let released = self.inner.worker_draining(worker, now_ms)?;
        self.record_released(&released);
        Ok(released)
    }

    fn worker_removed(&mut self, worker: WorkerTopology, now_ms: f64) -> AnyResult<Vec<Placement>> {
        for &sid in &worker.scheduler_ids {
            self.scheduler_to_worker.remove(&sid);
        }
        let released = self.inner.worker_removed(worker, now_ms)?;
        self.record_released(&released);
        Ok(released)
    }

    fn topology_settled(&mut self, now_ms: f64) -> AnyResult<Vec<Placement>> {
        let released = self.inner.topology_settled(now_ms)?;
        self.record_released(&released);
        Ok(released)
    }
}

/// Round-robin local placement (session-sticky), plus fleet-driven scaling and
/// real-time KV reuse / worker placement observation.
pub(crate) struct FleetPoolComposition {
    pub(crate) scale: Arc<ScaleTarget>,
    pub(crate) observations: RequestObservations,
}

impl ReplayComposition for FleetPoolComposition {
    type Metadata = NoReplayMetadata;
    type Observation = NoEngineEvents;
    type AggregatedPlacement = ObservingPlacement<AggregatedRoundRobinPlacement<()>>;
    type DisaggregatedPlacement = ObservingPlacement<PoolRoundRobinPlacement<()>>;

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> AnyResult<Self::AggregatedPlacement> {
        let inner = AggregatedRoundRobinPlacement::new(dp_size, topology.clone())
            .with_session_affinity(true);
        Ok(ObservingPlacement::new(
            inner,
            &topology,
            Arc::clone(&self.observations),
            true,
        ))
    }

    fn create_disaggregated_placements(
        &mut self,
        _prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        _decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> AnyResult<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        let prefill_inner =
            PoolRoundRobinPlacement::new(prefill_topology.clone()).with_session_affinity(true);
        let decode_inner =
            PoolRoundRobinPlacement::new(decode_topology.clone()).with_session_affinity(true);
        Ok((
            ObservingPlacement::new(
                prefill_inner,
                &prefill_topology,
                Arc::clone(&self.observations),
                false,
            ),
            ObservingPlacement::new(
                decode_inner,
                &decode_topology,
                Arc::clone(&self.observations),
                true,
            ),
        ))
    }

    fn take_scaling_policy(&mut self) -> AnyResult<Option<Box<dyn ReplayScalingPolicy>>> {
        Ok(Some(Box::new(FleetScaling(Arc::clone(&self.scale)))))
    }
}
