// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fleet simulation runner driven on a single virtual clock.
//!
//! [`FleetReplayer`] orchestrates one AISim [`PoolReplay`] per active pool
//! generation in timestamp order, routes traffic across regions via a pluggable
//! [`FleetRouter`] and optional [`FleetRoutingPolicy`], tracks inter-region
//! network latency/bandwidth/egress, executes scheduled perturbations and
//! agent plan changes, and harvests AISim-equivalent telemetry & events.

use std::any::Any;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::mem;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::fleet::config::{
    EventCaptureConfig, FleetSimConfig, LocalRouter, PoolConfig, ScheduledEvent, SessionConfig,
    SlaTierConfig, TraceRequestConfig,
};
use crate::fleet::engine::PoolEngineConfig;
use crate::fleet::network::{GIB, Network, Rng};
use crate::fleet::output::{
    EventExecutionRecord, FleetSimOutput, PoolGenerationRecord, RequestRecord,
};
use crate::fleet::pool::{
    Arrival, FleetPoolRunner, PoolCaptureConfig, PoolEventKind, PoolReplay, PoolReplayArtifacts,
    Progress,
};
use crate::fleet::router::{
    BuiltinFleetRouter, FleetArrivalContext, FleetPoolCandidate, FleetPoolDescriptor,
    FleetPoolLoad, FleetRouter, FleetRoutingPolicy, FleetRoutingRequest, NoOpRoutingPolicy,
};
use crate::fleet::telemetry::{
    AisimPoolTelemetryCapture, CapturedPoolRequest, CapturedPoolSample, FleetLifecycleEvent,
    FleetTelemetryCapture, FleetTimelineEvent, LIFECYCLE_EVENT_SCHEMA_VERSION,
    PoolCaptureGeneration, PoolPressureRecord, PoolWorkerLifecycleRecord, REPLAY_TELEMETRY_CLOCK,
    REPLAY_TELEMETRY_SCHEMA_VERSION, TelemetryPhaseBoundary, TelemetryUnits,
};
use crate::fleet::trace::{TracePlaybackSummary, load_trace_requests};
use crate::replay::{
    DirectRequest, ReplayRequestContext, ReplayTelemetrySnapshot, ReplayTerminalStatus,
};

const BYTES_PER_TOKEN: u64 = 4;
const REQUEST_HEADER_BYTES: u64 = 512;
const RESPONSE_HEADER_BYTES: u64 = 256;
const VOCAB: u64 = 100_000;

/// Run a fleet simulation using AISim's built-in [`BuiltinFleetRouter`] and
/// [`NoOpRoutingPolicy`].
pub fn run_simulation(cfg: FleetSimConfig) -> Result<FleetSimOutput> {
    let regions = collect_regions(&cfg);
    let router = BuiltinFleetRouter::new(&cfg.routing.policy, &regions)?;
    let policy = NoOpRoutingPolicy;
    FleetReplayer::new(cfg, router, policy)?.run()
}

/// Run a fleet simulation with custom pluggable [`FleetRouter`] and
/// [`FleetRoutingPolicy`] adapters (for example, Dynamo's Global Router and
/// `RoutingPolicy`).
pub fn run_simulation_with_adapters<R, P>(
    cfg: FleetSimConfig,
    router: R,
    policy: P,
) -> Result<FleetSimOutput>
where
    R: FleetRouter,
    P: FleetRoutingPolicy,
{
    FleetReplayer::new(cfg, router, policy)?.run()
}

/// Collect all distinct regions referenced by `cfg`.
pub fn collect_regions(cfg: &FleetSimConfig) -> Vec<String> {
    let mut regions = cfg.regions.clone();
    for p in &cfg.pools {
        if !regions.contains(&p.region) {
            regions.push(p.region.clone());
        }
    }
    for s in &cfg.sessions {
        if !regions.contains(&s.client_region) {
            regions.push(s.client_region.clone());
        }
    }
    for r in &cfg.requests {
        if !r.client_region.is_empty() && !regions.contains(&r.client_region) {
            regions.push(r.client_region.clone());
        }
    }
    if let Some(trace) = &cfg.trace {
        if let Some(r) = &trace.default_region
            && !regions.contains(r)
        {
            regions.push(r.clone());
        }
        if let Some(r) = &trace.override_region
            && !regions.contains(r)
        {
            regions.push(r.clone());
        }
    }
    for ev in &cfg.events {
        if let Some(p) = &ev.pool
            && !regions.contains(&p.region)
        {
            regions.push(p.region.clone());
        }
        if let Some(pools) = &ev.pools {
            for p in pools {
                if !regions.contains(&p.region) {
                    regions.push(p.region.clone());
                }
            }
        }
    }
    if regions.is_empty() {
        regions.push("us-east".into());
    }
    regions
}

#[derive(Debug)]
struct SimEvent {
    at_ms: f64,
    seq: u64,
    kind: EventKind,
}

impl Eq for SimEvent {}
impl PartialEq for SimEvent {
    fn eq(&self, other: &Self) -> bool {
        self.at_ms.to_bits() == other.at_ms.to_bits() && self.seq == other.seq
    }
}
impl Ord for SimEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .at_ms
            .total_cmp(&self.at_ms)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}
impl PartialOrd for SimEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug)]
enum EventKind {
    SessionTurn {
        session_idx: usize,
        turn_idx: usize,
    },
    ResponseArrives {
        client_id: u64,
    },
    RequestDropped {
        client_id: u64,
    },
    RelayTick {
        pool_id: String,
        generation: u64,
    },
    RelayDeliver {
        target_region: String,
        pool_id: String,
        load: FleetPoolLoad,
    },
    PoolReady {
        pool_id: String,
        generation: u64,
    },
    Scheduled {
        idx: usize,
    },
    ScheduledEnd {
        idx: usize,
        outage_generation: Option<u64>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolStatus {
    Healthy,
    Down,
}

struct PoolMetaSnapshot {
    pool_id: String,
    generation: u64,
    region: String,
    hardware: String,
    mode: String,
}

struct DrainingGeneration {
    meta: PoolMetaSnapshot,
    replay: PoolReplay,
    in_flight: u64,
    /// Network arrivals waiting to be forwarded to this replay.
    pending_arrivals: Vec<Arrival>,
}

struct PoolState {
    id: String,
    region: String,
    model: String,
    engine: PoolEngineConfig,
    local_router: LocalRouter,
    max_concurrency_override: Option<u64>,
    relay_window_ms: u64,
    status: PoolStatus,
    ready_at_ms: Option<f64>,
    runtime_id: u64,
    generation: u64,
    replay: PoolReplay,
    in_flight: u64,
    peak_in_flight: u64,
    generating: u64,
    kv_active_blocks: u64,
    kv_total_blocks: u64,
    pending_arrivals: Vec<Arrival>,
    /// Outages with a duration that have taken this generation down and not
    /// yet ended.
    timed_outages: usize,
    /// An outage without a duration took this generation down.
    open_ended_outage: bool,
}

impl PoolState {
    /// Validated by [`ensure_pool_capacity`] whenever the pool's config changes.
    fn max_concurrency(&self) -> u64 {
        self.max_concurrency_override
            .or_else(|| self.engine.max_concurrency())
            .unwrap_or(u64::MAX)
    }

    fn is_routable(&self) -> bool {
        self.status == PoolStatus::Healthy && self.ready_at_ms.is_none()
    }

    fn meta_snapshot(&self) -> PoolMetaSnapshot {
        PoolMetaSnapshot {
            pool_id: self.id.clone(),
            generation: self.generation,
            region: self.region.clone(),
            hardware: self.engine.hardware.clone(),
            mode: self.engine.mode_name().to_owned(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum RequestSource {
    Session { session_idx: usize, turn_idx: usize },
    Trace,
}

struct ActiveRequest {
    uuid: Uuid,
    source: RequestSource,
    request_id: String,
    session_id: Option<String>,
    stream_id: String,
    tenant_id: String,
    app_id: Option<String>,
    sla_tier: Option<String>,
    client_region: String,
    model: String,
    input_tokens: usize,
    output_tokens: usize,
    sent_at_ms: f64,
    affinity_overhead_ms: f64,
    net_req_ms: f64,
    pool_arrival_ms: f64,
    pool_id: String,
    matched_rule_id: Option<String>,
    spilled_over: bool,
    pool_region: String,
    pool_generation: u64,
    egress_bytes: u64,
    first_token_at_ms: Option<f64>,
    /// When the first token reaches the client, fixed by the network state
    /// when the pool emits it.
    first_token_client_ms: Option<f64>,
    pool_finished_at_ms: Option<f64>,
    /// Output tokens the pool actually generated, which a context limit can
    /// keep below the requested `output_tokens`.
    generated_tokens: Option<usize>,
    reused_input_tokens: Option<usize>,
    worker_id: Option<usize>,
    status: u16,
    error: Option<String>,
    _guard: Option<Box<dyn Any + Send>>,
}

/// Deterministic multi-pool fleet simulator with pluggable [`FleetRouter`] and
/// [`FleetRoutingPolicy`] adapters.
pub struct FleetReplayer<R: FleetRouter, P: FleetRoutingPolicy> {
    cfg: FleetSimConfig,
    router: R,
    routing_policy: P,
    regions: Vec<String>,
    net: Network,
    rng: Rng,
    pools: BTreeMap<String, PoolState>,
    pool_peaks: BTreeMap<String, u64>,
    draining: Vec<DrainingGeneration>,
    pool_records: Vec<PoolGenerationRecord>,
    sessions: Vec<SessionConfig>,
    trace_requests: VecDeque<TraceRequestConfig>,
    trace_summary: Option<TracePlaybackSummary>,
    sla_by_tier: HashMap<String, SlaTierConfig>,
    events: Vec<ScheduledEvent>,
    queue: BinaryHeap<SimEvent>,
    next_seq: u64,
    next_req_num: u64,
    next_runtime_id: u64,
    next_client_id: u64,
    now_ms: f64,
    explicit_horizon_ms: Option<f64>,
    horizon_ms: f64,
    requests_after_horizon: u64,
    hard_stop_ms: f64,
    arrivals_done: bool,
    in_flight: HashMap<Uuid, ActiveRequest>,
    returning: HashMap<u64, ActiveRequest>,
    records: Vec<RequestRecord>,
    /// Index into `records` of each request that reached a pool.
    record_index_by_uuid: HashMap<Uuid, usize>,
    single_token_ids: HashMap<u64, u32>,
    telemetry: Option<FleetTelemetryCapture>,
    events_executed: Vec<EventExecutionRecord>,
    lifecycle_seq: u64,
    timeline_seq: u64,
    capture_cfg: EventCaptureConfig,
    total_egress_bytes: u64,
    total_egress_cost: f64,
    dispatched_count: u64,
    completed_count: u64,
    pool_runner: Option<Arc<dyn FleetPoolRunner>>,
}

impl<R: FleetRouter, P: FleetRoutingPolicy> FleetReplayer<R, P> {
    pub fn new(cfg: FleetSimConfig, router: R, routing_policy: P) -> Result<Self> {
        Self::new_with_pool_runner(cfg, router, routing_policy, None)
    }

    pub fn new_with_pool_runner(
        mut cfg: FleetSimConfig,
        mut router: R,
        mut routing_policy: P,
        pool_runner: Option<Arc<dyn FleetPoolRunner>>,
    ) -> Result<Self> {
        if !cfg.duration_ms.is_finite() || cfg.duration_ms < 0.0 {
            bail!("duration_ms must be finite and non-negative");
        }
        if !cfg.drain_limit_ms.is_finite() || cfg.drain_limit_ms < 0.0 {
            bail!("drain_limit_ms must be finite and non-negative");
        }
        if cfg.capture.enabled
            && !(cfg.capture.sample_interval_ms.is_finite() && cfg.capture.sample_interval_ms > 0.0)
        {
            bail!(
                "capture.sample_interval_ms must be positive, got {}",
                cfg.capture.sample_interval_ms
            );
        }

        let mut regions = collect_regions(&cfg);
        let fallback_region = regions
            .first()
            .cloned()
            .unwrap_or_else(|| "us-east".to_owned());
        let fallback_model = cfg
            .pools
            .first()
            .map(|p| p.model.clone())
            .unwrap_or_else(|| "default".to_owned());

        let mut trace_requests = Vec::new();
        let mut trace_summary = None;
        if let Some(trace_cfg) = &cfg.trace {
            let (loaded, summary) = load_trace_requests(
                trace_cfg,
                &fallback_region,
                &fallback_model,
                cfg.prefix_block_tokens,
            )?;
            for req in &loaded {
                if !regions.contains(&req.client_region) {
                    regions.push(req.client_region.clone());
                }
            }
            trace_requests.extend(loaded);
            trace_summary = Some(summary);
        }
        for (i, mut req) in mem::take(&mut cfg.requests).into_iter().enumerate() {
            if req.request_id.is_empty() {
                req.request_id = format!("inline-req-{}", i + 1);
            }
            if req.client_region.is_empty() {
                req.client_region = fallback_region.clone();
            }
            if !regions.contains(&req.client_region) {
                regions.push(req.client_region.clone());
            }
            trace_requests.push(req);
        }
        trace_requests.sort_by(|a, b| {
            a.arrival_ms
                .total_cmp(&b.arrival_ms)
                .then_with(|| a.request_id.cmp(&b.request_id))
        });

        if trace_summary.is_none() && !trace_requests.is_empty() {
            let mut summary = TracePlaybackSummary {
                loaded_requests: trace_requests.len(),
                effective_start_ms: trace_requests.first().map(|r| r.arrival_ms),
                effective_end_ms: trace_requests.last().map(|r| r.arrival_ms),
                time_scale: 1.0,
                ..TracePlaybackSummary::default()
            };
            for r in &trace_requests {
                *summary.models.entry(r.model.clone()).or_insert(0) += 1;
                *summary.regions.entry(r.client_region.clone()).or_insert(0) += 1;
                if let Some(tier) = &r.sla_tier {
                    *summary.sla_tiers.entry(tier.clone()).or_insert(0) += 1;
                }
            }
            trace_summary = Some(summary);
        }
        let derived_horizon = trace_requests.last().map(|r| r.arrival_ms + 1.0);
        let trace_requests = VecDeque::from(trace_requests);

        if let Some(policy_val) = &cfg.routing_policy {
            routing_policy
                .update_policy(policy_val)
                .context("initialize routing policy")?;
        }

        let net = Network::new(
            &cfg.links,
            &regions,
            cfg.default_rtt_ms,
            cfg.default_bandwidth_gbps,
        );
        for src in &regions {
            router.ensure_region(src);
        }
        for src in &regions {
            let mut map = BTreeMap::new();
            for dst in &regions {
                if src != dst {
                    map.insert(dst.clone(), net.rtt_ms(src, dst));
                }
            }
            router.set_region_rtts(src, &map);
        }

        let sla_by_tier = cfg
            .sla_tiers
            .iter()
            .cloned()
            .map(|s| (s.tier.clone(), s))
            .collect();

        let capture_cfg = cfg.capture.clone();
        let telemetry = capture_cfg
            .enabled
            .then(|| FleetTelemetryCapture::new(capture_cfg.sample_interval_ms));
        let explicit_horizon_ms = (cfg.duration_ms > 0.0).then_some(cfg.duration_ms);
        // Later turns follow simulated completions, so no horizon can be
        // derived for sessions.
        anyhow::ensure!(
            explicit_horizon_ms.is_some() || cfg.sessions.is_empty(),
            "sessions require a positive duration_ms"
        );
        let horizon_ms = explicit_horizon_ms.or(derived_horizon).unwrap_or(1.0);
        let hard_stop_ms = horizon_ms + cfg.drain_limit_ms;
        anyhow::ensure!(hard_stop_ms.is_finite(), "fleet cutoff must be finite");

        let pool_configs = cfg.pools.clone();
        let sessions = cfg.sessions.clone();
        let events = cfg.events.clone();

        let mut sim = Self {
            rng: Rng::new(cfg.seed),
            cfg,
            router,
            routing_policy,
            regions,
            net,
            pools: BTreeMap::new(),
            pool_peaks: BTreeMap::new(),
            draining: Vec::new(),
            pool_records: Vec::new(),
            sessions,
            trace_requests,
            trace_summary,
            sla_by_tier,
            events,
            queue: BinaryHeap::new(),
            next_seq: 0,
            next_req_num: 0,
            next_runtime_id: 1,
            next_client_id: 1,
            now_ms: 0.0,
            explicit_horizon_ms,
            horizon_ms,
            requests_after_horizon: 0,
            hard_stop_ms,
            arrivals_done: false,
            in_flight: HashMap::new(),
            returning: HashMap::new(),
            records: Vec::new(),
            record_index_by_uuid: HashMap::new(),
            single_token_ids: HashMap::new(),
            telemetry,
            events_executed: Vec::new(),
            lifecycle_seq: 0,
            timeline_seq: 0,
            capture_cfg,
            total_egress_bytes: 0,
            total_egress_cost: 0.0,
            dispatched_count: 0,
            completed_count: 0,
            pool_runner,
        };

        for p in &pool_configs {
            sim.spawn_pool(p, 0.0, true)?;
        }

        if sim.telemetry.is_some() {
            let mut details = BTreeMap::new();
            details.insert(
                "pools".into(),
                json!(
                    sim.pools
                        .values()
                        .map(|p| json!({
                            "id": p.id,
                            "region": p.region,
                            "model": p.model,
                            "hardware": p.engine.hardware,
                            "mode": p.engine.mode_name(),
                            "replicas": p.engine.decode_workers(),
                            "prefill_replicas": p.engine.prefill_workers(),
                            "decode_replicas": p.engine.decode_workers(),
                            "total_gpus": p.engine.total_gpus(),
                            "max_concurrency": p.max_concurrency(),
                        }))
                        .collect::<Vec<_>>()
                ),
            );
            if let Some(policy_json) = sim.routing_policy.active_policy_json() {
                details.insert("routing_policy".into(), policy_json);
            }
            sim.push_timeline_event(
                0.0,
                "topology",
                "fleet_init",
                "system",
                None,
                None,
                format!("Fleet initialized with {} pool(s)", sim.pools.len()),
                None,
                None,
                details,
            );
        }

        for idx in 0..sim.sessions.len() {
            let at = sim.sessions[idx].start_ms;
            if at > sim.horizon_ms {
                sim.requests_after_horizon += sim.sessions[idx].turns.len() as u64;
            } else if !sim.sessions[idx].turns.is_empty() {
                sim.schedule(
                    at,
                    EventKind::SessionTurn {
                        session_idx: idx,
                        turn_idx: 0,
                    },
                );
            }
        }
        for (idx, ev) in sim.events.iter().enumerate() {
            validate_scheduled_event(idx, ev)?;
        }
        for idx in 0..sim.events.len() {
            let at = sim.events[idx].at_ms;
            sim.schedule(at, EventKind::Scheduled { idx });
        }

        Ok(sim)
    }

    fn pool_capture_config(&self, relay_window_ms: u64) -> PoolCaptureConfig {
        if self.capture_cfg.enabled {
            PoolCaptureConfig {
                telemetry_interval_ms: self.capture_cfg.sample_interval_ms.max(10.0),
                capture_samples: self.capture_cfg.include_aisim_pool_captures,
                capture_per_request: self.capture_cfg.include_per_request_details,
                capture_lifecycle_evidence: true,
            }
        } else {
            PoolCaptureConfig {
                telemetry_interval_ms: relay_window_ms.max(10) as f64,
                capture_samples: false,
                capture_per_request: false,
                capture_lifecycle_evidence: false,
            }
        }
    }

    fn spawn_pool(&mut self, cfg: &PoolConfig, now_ms: f64, apply_startup: bool) -> Result<()> {
        anyhow::ensure!(
            cfg.relay_report_window_ms > 0,
            "pool {}: relay_report_window_ms must be positive",
            cfg.id
        );
        anyhow::ensure!(
            !self.pools.contains_key(&cfg.id),
            "duplicate pool ID {}",
            cfg.id
        );
        ensure_pool_capacity(cfg)?;
        let runtime_id = self.next_runtime_id;
        self.next_runtime_id += 1;
        let desc = FleetPoolDescriptor {
            pool_id: cfg.id.clone(),
            region: cfg.region.clone(),
            model: cfg.model.clone(),
        };
        self.router.register_pool(&desc)?;

        let generation = self
            .pool_records
            .iter()
            .rev()
            .find(|record| record.pool_id == cfg.id)
            .map_or(1, |record| record.generation + 1);
        let capture = self.pool_capture_config(cfg.relay_report_window_ms);
        let replay = PoolReplay::spawn(
            cfg.id.clone(),
            generation,
            now_ms,
            cfg.local_router,
            &cfg.engine,
            capture,
            self.pool_runner.clone(),
        )?;
        let startup = if apply_startup {
            cfg.engine.startup_delay_ms.max(0.0)
        } else {
            0.0
        };
        let ready_at = (startup > 0.0).then_some(now_ms + startup);
        let kv_total_blocks = cfg.engine.total_kv_blocks();
        let state = PoolState {
            id: cfg.id.clone(),
            region: cfg.region.clone(),
            model: cfg.model.clone(),
            engine: cfg.engine.clone(),
            local_router: cfg.local_router,
            max_concurrency_override: cfg.max_concurrency,
            relay_window_ms: cfg.relay_report_window_ms,
            status: PoolStatus::Healthy,
            ready_at_ms: ready_at,
            runtime_id,
            generation,
            replay,
            in_flight: 0,
            peak_in_flight: 0,
            generating: 0,
            kv_active_blocks: 0,
            kv_total_blocks,
            pending_arrivals: Vec::new(),
            timed_outages: 0,
            open_ended_outage: false,
        };
        self.pool_peaks.entry(cfg.id.clone()).or_insert(0);
        self.pool_records.push(PoolGenerationRecord {
            pool_id: cfg.id.clone(),
            region: Some(cfg.region.clone()),
            hardware: Some(cfg.engine.hardware.clone()),
            mode: Some(cfg.engine.mode_name().to_owned()),
            total_gpus: Some(cfg.engine.total_gpus()),
            generation,
            started_ms: now_ms,
            joined_ms: now_ms + startup,
            draining_ms: None,
            retired_ms: None,
            requests: 0,
        });
        if let Some(at) = ready_at {
            self.schedule(
                at,
                EventKind::PoolReady {
                    pool_id: cfg.id.clone(),
                    generation,
                },
            );
        }
        self.pools.insert(cfg.id.clone(), state);
        self.schedule(
            now_ms,
            EventKind::RelayTick {
                pool_id: cfg.id.clone(),
                generation,
            },
        );
        Ok(())
    }

    fn schedule(&mut self, at_ms: f64, kind: EventKind) {
        self.next_seq += 1;
        self.queue.push(SimEvent {
            at_ms,
            seq: self.next_seq,
            kind,
        });
    }

    fn ensure_region_registered(&mut self, region: &str) {
        if self.regions.iter().any(|r| r == region) {
            return;
        }
        self.regions.push(region.to_owned());
        self.router.ensure_region(region);
        self.sync_router_rtts();
    }

    fn emit_record(&mut self, uuid: Option<Uuid>, rec: RequestRecord) -> Result<()> {
        self.completed_count += 1;
        if let Some(uuid) = uuid {
            self.record_index_by_uuid.insert(uuid, self.records.len());
        }
        self.records.push(rec);
        Ok(())
    }

    fn emit_samples(
        &mut self,
        meta: &PoolMetaSnapshot,
        samples: Vec<ReplayTelemetrySnapshot>,
    ) -> Result<()> {
        if samples.is_empty() || !self.capture_cfg.include_aisim_pool_captures {
            return Ok(());
        }
        let interval_ms = self.capture_cfg.sample_interval_ms.max(10.0);
        let sim_now = self.now_ms;
        let Some(tel) = &mut self.telemetry else {
            return Ok(());
        };
        let entry = pool_capture_entry(tel, meta, interval_ms, sim_now);
        if let Some(boundary) = entry.phase_boundaries.first_mut() {
            boundary.end_ms = boundary.end_ms.max(sim_now);
        }
        for sample in samples {
            entry.samples.push(CapturedPoolSample {
                pool_id: meta.pool_id.clone(),
                generation: meta.generation,
                phase: "profile",
                sample,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_lifecycle_event(
        &mut self,
        at_ms: f64,
        event: &'static str,
        request_uuid: Uuid,
        request_id: String,
        session_id: Option<String>,
        pool_id: Option<String>,
        generation: Option<u64>,
        status: Option<ReplayTerminalStatus>,
    ) -> Result<()> {
        if !self.capture_cfg.include_request_lifecycle {
            return Ok(());
        }
        let Some(tel) = &mut self.telemetry else {
            return Ok(());
        };
        self.lifecycle_seq += 1;
        tel.lifecycle.push(FleetLifecycleEvent {
            schema: LIFECYCLE_EVENT_SCHEMA_VERSION,
            ordinal: self.lifecycle_seq,
            phase: "profile",
            at_ms,
            event,
            request_uuid: request_uuid.to_string(),
            request_id: Some(request_id),
            session_id,
            pool_id,
            generation,
            status,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_timeline_event(
        &mut self,
        at_ms: f64,
        category: &str,
        event_type: &str,
        actor: &str,
        plan_id: Option<String>,
        pool_id: Option<String>,
        summary: String,
        reason: Option<String>,
        reasoning: Option<String>,
        details: BTreeMap<String, Value>,
    ) {
        if self.telemetry.is_none() {
            return;
        }
        self.timeline_seq += 1;
        let generation = pool_id
            .as_deref()
            .and_then(|id| self.pools.get(id))
            .map(|p| p.generation);
        let details_val = if details.is_empty() {
            Value::Null
        } else {
            Value::Object(details.into_iter().collect())
        };
        let ev = FleetTimelineEvent {
            ordinal: self.timeline_seq,
            at_ms,
            category: category.to_owned(),
            event_type: event_type.to_owned(),
            actor: Some(actor.to_owned()),
            pool_id,
            generation,
            plan_id,
            summary,
            reason,
            reasoning,
            details: details_val,
        };
        if let Some(tel) = &mut self.telemetry {
            tel.timeline_events.push(ev);
        }
    }

    fn next_trace_arrival(&self) -> Option<f64> {
        self.trace_requests
            .front()
            .map(|request| request.arrival_ms)
            .filter(|&at_ms| {
                self.explicit_horizon_ms
                    .is_none_or(|horizon| at_ms <= horizon)
            })
    }

    fn execute_loop(&mut self) -> Result<f64> {
        let wall_start = Instant::now();

        loop {
            let next_trace = self.next_trace_arrival();
            self.arrivals_done = next_trace.is_none();
            let next_replay = self
                .pools
                .values()
                .filter_map(|pool| pool.replay.next_ms())
                .chain(
                    self.draining
                        .iter()
                        .filter_map(|pool| pool.replay.next_ms()),
                )
                .min_by(f64::total_cmp);
            let next_event = [
                self.queue.peek().map(|event| event.at_ms),
                next_trace,
                next_replay,
            ]
            .into_iter()
            .flatten()
            .min_by(f64::total_cmp);

            let any_requests = !self.in_flight.is_empty() || !self.returning.is_empty();
            let replays_quiescent = self
                .pools
                .values()
                .all(|pool| pool.status == PoolStatus::Down || pool.replay.is_quiescent())
                && self.draining.iter().all(|pool| pool.replay.is_quiescent());
            let stop_ms = if self.arrivals_done && !any_requests && replays_quiescent {
                self.horizon_ms
            } else {
                self.hard_stop_ms
            };
            if self.now_ms >= stop_ms && next_event.is_none_or(|next| next > self.now_ms) {
                break;
            }
            let at_ms = next_event.map_or(stop_ms, |next| next.min(stop_ms.max(self.now_ms)));
            anyhow::ensure!(
                at_ms.is_finite() && at_ms >= self.now_ms,
                "invalid fleet event timestamp {at_ms} at {}",
                self.now_ms
            );
            self.now_ms = at_ms;

            // At a tie handle fleet control and deliveries, then ingress, then pool work.
            while self.queue.peek().is_some_and(|event| event.at_ms <= at_ms) {
                let event = self.queue.pop().unwrap();
                self.handle(event.kind)?;
            }
            while self
                .next_trace_arrival()
                .is_some_and(|arrival_ms| arrival_ms <= at_ms)
            {
                let request = self.trace_requests.pop_front().unwrap();
                self.on_trace_request(request)?;
            }
            self.advance_pools(at_ms)?;
        }

        let mut incomplete: Vec<_> = self
            .in_flight
            .drain()
            .map(|(_, request)| request)
            .chain(self.returning.drain().map(|(_, request)| request))
            .collect();
        incomplete.sort_by_key(|request| request.uuid);
        let truncated = !incomplete.is_empty();
        for request in incomplete {
            self.record_interrupted(request, None, "fleet drain cutoff reached")?;
        }

        let mut harvested = Vec::new();
        for (id, mut pool) in mem::take(&mut self.pools) {
            let entry = self.pool_peaks.entry(id).or_insert(0);
            *entry = (*entry).max(pool.peak_in_flight);
            if pool.status != PoolStatus::Down {
                let meta = pool.meta_snapshot();
                let incomplete = pool.in_flight > 0 || !pool.replay.is_quiescent();
                let (tail, artifacts) = pool.replay.finish(self.now_ms)?;
                self.emit_samples(&meta, tail.samples)?;
                harvested.push((meta, artifacts, incomplete.then_some("time_limited")));
            }
        }
        for mut drain in mem::take(&mut self.draining) {
            let incomplete = drain.in_flight > 0 || !drain.replay.is_quiescent();
            let (tail, artifacts) = drain.replay.finish(self.now_ms)?;
            self.emit_samples(&drain.meta, tail.samples)?;
            harvested.push((drain.meta, artifacts, incomplete.then_some("time_limited")));
        }
        self.merge_pool_artifacts(harvested);
        if truncated && let Some(telemetry) = &mut self.telemetry {
            telemetry.phase_boundaries[0].completion_status = "time_limited";
        }
        Ok(wall_start.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn run(mut self) -> Result<FleetSimOutput> {
        let simulated_wall_ms = self.execute_loop()?;
        let router_stats_by_region = self.router.stats_by_region();

        let mut records = self.records;
        let telemetry = self.telemetry;

        records.sort_by(|a, b| {
            a.sent_at_ms
                .total_cmp(&b.sent_at_ms)
                .then_with(|| a.session_id.cmp(&b.session_id))
                .then_with(|| a.request_id.cmp(&b.request_id))
        });

        Ok(FleetSimOutput {
            records,
            router_stats_by_region,
            events: self.events_executed,
            pool_peaks: self.pool_peaks,
            pool_generations: self.pool_records,
            total_egress_gb: self.total_egress_bytes as f64 / GIB,
            estimated_egress_cost_usd: self.total_egress_cost,
            simulated_wall_ms,
            requests_after_horizon: self.requests_after_horizon + self.trace_requests.len() as u64,
            trace_summary: self.trace_summary,
            telemetry,
        })
    }

    fn merge_pool_artifacts(
        &mut self,
        harvested: Vec<(PoolMetaSnapshot, PoolReplayArtifacts, Option<&'static str>)>,
    ) {
        let interval_ms = self.capture_cfg.sample_interval_ms.max(10.0);
        let sim_end_ms = self.now_ms;

        // Authored request IDs need not be unique; Replay reports the
        // fleet-assigned UUID of each request.
        for (_, artifacts, _) in &harvested {
            for pr in &artifacts.per_request {
                if let Ok(uuid) = Uuid::parse_str(&pr.uuid)
                    && let Some(&index) = self.record_index_by_uuid.get(&uuid)
                {
                    let rec = &mut self.records[index];
                    rec.reused_input_tokens = Some(pr.reused_input_tokens);
                    rec.worker_id = pr.decode_worker_idx.or(pr.prefill_worker_idx);
                }
            }
        }

        let Some(tel) = &mut self.telemetry else {
            return;
        };
        for (meta, artifacts, status) in harvested {
            for op in artifacts.runtime_evidence.lifecycle_operations {
                tel.worker_transitions.push(PoolWorkerLifecycleRecord {
                    pool_id: meta.pool_id.clone(),
                    generation: meta.generation,
                    operation: op,
                });
            }
            if let Some(pressure) = artifacts.runtime_evidence.pressure {
                for rec in pressure.records {
                    tel.pressure_events.push(PoolPressureRecord {
                        pool_id: meta.pool_id.clone(),
                        generation: meta.generation,
                        record: rec,
                    });
                }
            }
            if self.capture_cfg.include_aisim_pool_captures {
                let entry = pool_capture_entry(tel, &meta, interval_ms, sim_end_ms);
                if let Some(boundary) = entry.phase_boundaries.first_mut() {
                    boundary.end_ms = boundary.end_ms.max(sim_end_ms);
                }
                // A cutoff outranks an earlier interruption of the same pool.
                if let Some(status) = status
                    && (status == "time_limited" || entry.completion_status == "completed")
                {
                    entry.completion_status = status;
                    if let Some(boundary) = entry.phase_boundaries.first_mut() {
                        boundary.completion_status = status;
                    }
                }
                if self.capture_cfg.include_per_request_details {
                    for request in artifacts.per_request {
                        entry.requests.push(CapturedPoolRequest {
                            phase: "profile",
                            pool_id: meta.pool_id.clone(),
                            generation: meta.generation,
                            request,
                        });
                    }
                }
            }
        }
        tel.phase_boundaries = vec![TelemetryPhaseBoundary {
            phase: "profile",
            start_ms: 0.0,
            end_ms: sim_end_ms,
            completion_status: "completed",
        }];
        for capture in tel.pool_telemetry.values_mut() {
            capture
                .samples
                .sort_by(|a, b| a.sample.sampled_at_ms.total_cmp(&b.sample.sampled_at_ms));
            capture.requests.sort_by(|a, b| {
                a.request
                    .dispatched_at_ms
                    .unwrap_or(0.0)
                    .total_cmp(&b.request.dispatched_at_ms.unwrap_or(0.0))
            });
        }
        tel.timeline_events.sort_by(|a, b| {
            a.at_ms
                .total_cmp(&b.at_ms)
                .then_with(|| a.ordinal.cmp(&b.ordinal))
        });
        tel.worker_transitions
            .sort_by(|a, b| a.operation.at_ms.total_cmp(&b.operation.at_ms));
        tel.pressure_events
            .sort_by(|a, b| a.record.at_ms.total_cmp(&b.record.at_ms));
    }

    fn advance_pools(&mut self, at_ms: f64) -> Result<()> {
        let mut active_ids = Vec::new();
        for (id, pool) in &mut self.pools {
            if pool.status != PoolStatus::Down
                && (pool.replay.next_ms() == Some(at_ms)
                    || !pool.pending_arrivals.is_empty()
                    || pool.replay.has_scale_target())
            {
                pool.replay
                    .advance(at_ms, mem::take(&mut pool.pending_arrivals))?;
                active_ids.push(id.clone());
            }
        }

        let mut active_draining = Vec::new();
        for (idx, drain) in self.draining.iter_mut().enumerate() {
            if drain.replay.next_ms() == Some(at_ms)
                || !drain.pending_arrivals.is_empty()
                || drain.replay.has_scale_target()
            {
                drain
                    .replay
                    .advance(at_ms, mem::take(&mut drain.pending_arrivals))?;
                active_draining.push(idx);
            }
        }

        let mut progresses: Vec<(String, Progress)> = Vec::with_capacity(active_ids.len());
        for id in active_ids {
            let progress = self.pools.get_mut(&id).unwrap().replay.progress()?;
            progresses.push((id, progress));
        }

        let mut draining_progresses: Vec<(usize, Progress)> =
            Vec::with_capacity(active_draining.len());
        for idx in active_draining {
            let progress = self.draining[idx].replay.progress()?;
            draining_progresses.push((idx, progress));
        }

        for (id, progress) in progresses {
            if let Some(kv) = progress.kv
                && let Some(pool) = self.pools.get_mut(&id)
            {
                pool.kv_active_blocks = kv.active_blocks;
                pool.kv_total_blocks = kv.total_blocks.max(1);
            }
            if !progress.samples.is_empty()
                && let Some(meta) = self.pools.get(&id).map(PoolState::meta_snapshot)
            {
                self.emit_samples(&meta, progress.samples)?;
            }
            for event in progress.events {
                self.apply_pool_event(&id, None, event)?;
            }
        }

        for (idx, progress) in draining_progresses {
            let meta = PoolMetaSnapshot {
                pool_id: self.draining[idx].meta.pool_id.clone(),
                generation: self.draining[idx].meta.generation,
                region: self.draining[idx].meta.region.clone(),
                hardware: self.draining[idx].meta.hardware.clone(),
                mode: self.draining[idx].meta.mode.clone(),
            };
            if !progress.samples.is_empty() {
                self.emit_samples(&meta, progress.samples)?;
            }
            for event in progress.events {
                self.apply_pool_event(&meta.pool_id, Some(idx), event)?;
            }
        }

        let mut still_draining = Vec::with_capacity(self.draining.len());
        let mut finished_artifacts = Vec::new();
        for mut drain in mem::take(&mut self.draining) {
            if drain.in_flight == 0 && drain.replay.is_quiescent() {
                let pool_id = drain.meta.pool_id.clone();
                let generation = drain.meta.generation;
                if let Some(rec) = self
                    .pool_records
                    .iter_mut()
                    .find(|r| r.pool_id == pool_id && r.generation == generation)
                {
                    rec.retired_ms = Some(at_ms);
                }
                let (tail, artifacts) = drain.replay.finish(at_ms)?;
                self.emit_samples(&drain.meta, tail.samples)?;
                finished_artifacts.push((drain.meta, artifacts, None));
            } else {
                still_draining.push(drain);
            }
        }
        self.draining = still_draining;
        if !finished_artifacts.is_empty() {
            self.merge_pool_artifacts(finished_artifacts);
        }

        Ok(())
    }

    fn apply_pool_event(
        &mut self,
        pool_id: &str,
        draining_idx: Option<usize>,
        event: crate::fleet::pool::PoolEvent,
    ) -> Result<()> {
        match event.kind {
            PoolEventKind::FirstToken => {
                if let Some(req) = self.in_flight.get_mut(&event.uuid)
                    && req.first_token_at_ms.is_none()
                {
                    req.first_token_at_ms = Some(event.at_ms);
                    let head_bytes = RESPONSE_HEADER_BYTES + BYTES_PER_TOKEN;
                    let tx = self.net.transmit_stream_head(
                        &req.pool_region,
                        &req.client_region,
                        event.at_ms,
                        head_bytes,
                        &mut self.rng,
                    );
                    req.first_token_client_ms = Some(event.at_ms + tx.delay_ms);
                    if req.pool_region != req.client_region {
                        req.egress_bytes += head_bytes;
                        self.total_egress_bytes += head_bytes;
                        self.total_egress_cost += tx.cost_usd;
                    }
                    let req_id = req.request_id.clone();
                    let sess_id = req.session_id.clone();
                    let pool_gen = req.pool_generation;
                    if draining_idx.is_none()
                        && let Some(pool) = self.pools.get_mut(pool_id)
                        && pool.generation == req.pool_generation
                    {
                        pool.generating += 1;
                    }
                    self.push_lifecycle_event(
                        event.at_ms,
                        "first_token",
                        event.uuid,
                        req_id,
                        sess_id,
                        Some(pool_id.to_owned()),
                        Some(pool_gen),
                        None,
                    )?;
                }
            }
            PoolEventKind::Finished {
                status,
                generated_tokens,
                reused_input_tokens,
                worker_id,
            } => {
                let Some(mut req) = self.in_flight.remove(&event.uuid) else {
                    return Ok(());
                };
                if let Some(idx) = draining_idx {
                    if let Some(drain) = self.draining.get_mut(idx) {
                        drain.in_flight = drain.in_flight.saturating_sub(1);
                    }
                } else if let Some(pool) = self.pools.get_mut(pool_id)
                    && pool.generation == req.pool_generation
                {
                    pool.in_flight = pool.in_flight.saturating_sub(1);
                    if req.first_token_at_ms.is_some() {
                        pool.generating = pool.generating.saturating_sub(1);
                    }
                }
                req.pool_finished_at_ms = Some(event.at_ms);
                req.generated_tokens = Some(generated_tokens);
                req.reused_input_tokens = reused_input_tokens;
                req.worker_id = worker_id;
                req.status = match status {
                    ReplayTerminalStatus::Completed => 200,
                    ReplayTerminalStatus::Rejected => 429,
                    ReplayTerminalStatus::Failed | ReplayTerminalStatus::Canceled => 503,
                };
                if req.status != 200 {
                    req.error = Some(format!("pool terminated with status {:?}", status));
                }
                self.push_lifecycle_event(
                    event.at_ms,
                    "causal_terminal",
                    event.uuid,
                    req.request_id.clone(),
                    req.session_id.clone(),
                    Some(req.pool_id.clone()),
                    Some(req.pool_generation),
                    Some(status),
                )?;
                let mut resp_bytes =
                    (generated_tokens as u64) * BYTES_PER_TOKEN + RESPONSE_HEADER_BYTES;
                if req.first_token_client_ms.is_some() {
                    resp_bytes = resp_bytes.saturating_sub(RESPONSE_HEADER_BYTES + BYTES_PER_TOKEN);
                }
                let tx = self.net.transmit(
                    &req.pool_region,
                    &req.client_region,
                    event.at_ms,
                    resp_bytes,
                    &mut self.rng,
                );
                if req.pool_region != req.client_region && !tx.dropped {
                    req.egress_bytes += resp_bytes;
                    self.total_egress_bytes += resp_bytes;
                    self.total_egress_cost += tx.cost_usd;
                }
                if tx.dropped {
                    req.status = 504;
                    req.error = Some("response dropped on inter-region link".into());
                }
                // A stream delivers in order: the last byte cannot overtake
                // the first token, even if the link has since become faster.
                let arrives_at = (event.at_ms + tx.delay_ms)
                    .max(req.first_token_client_ms.unwrap_or(f64::NEG_INFINITY));
                let client_id = self.next_client_id;
                self.next_client_id += 1;
                self.returning.insert(client_id, req);
                self.schedule(arrives_at, EventKind::ResponseArrives { client_id });
            }
        }
        Ok(())
    }

    fn handle(&mut self, kind: EventKind) -> Result<()> {
        match kind {
            EventKind::SessionTurn {
                session_idx,
                turn_idx,
            } => self.on_session_turn(session_idx, turn_idx)?,
            EventKind::ResponseArrives { client_id } => self.on_response_arrives(client_id)?,
            EventKind::RequestDropped { client_id } => self.on_request_dropped(client_id)?,
            EventKind::RelayTick {
                pool_id,
                generation,
            } => self.on_relay_tick(&pool_id, generation),
            EventKind::RelayDeliver {
                target_region,
                pool_id,
                load,
            } => {
                if self
                    .pools
                    .get(&pool_id)
                    .is_some_and(|pool| pool.generation == load.incarnation && pool.is_routable())
                {
                    self.router
                        .on_load_report(&target_region, &pool_id, load, self.now_ms);
                }
            }
            EventKind::PoolReady {
                pool_id,
                generation,
            } => {
                if let Some(pool) = self.pools.get_mut(&pool_id)
                    && pool.generation == generation
                    && pool.status == PoolStatus::Healthy
                {
                    pool.ready_at_ms = None;
                    self.push_timeline_event(
                        self.now_ms,
                        "lifecycle",
                        "pool_ready",
                        "system",
                        None,
                        Some(pool_id),
                        format!("Pool generation #{generation} ready for traffic"),
                        None,
                        None,
                        BTreeMap::new(),
                    );
                }
            }
            EventKind::Scheduled { idx } => self.on_scheduled(idx)?,
            EventKind::ScheduledEnd {
                idx,
                outage_generation,
            } => self.on_scheduled_end(idx, outage_generation)?,
        }
        Ok(())
    }

    fn on_session_turn(&mut self, session_idx: usize, turn_idx: usize) -> Result<()> {
        if self.now_ms > self.horizon_ms {
            self.requests_after_horizon +=
                (self.sessions[session_idx].turns.len() - turn_idx) as u64;
            return Ok(());
        }
        let s = self.sessions[session_idx].clone();
        let turn = s.turns[turn_idx].clone();
        let request_id = format!("{}#t{}", s.session_id, turn_idx);
        let default_sla = self.cfg.default_sla_tier.clone();
        let empty_params = BTreeMap::new();
        let arrival_ctx = FleetArrivalContext {
            model: &turn.model,
            org_id: Some(&s.tenant_id),
            app_id: Some(&s.stream_id),
            region: Some(&s.client_region),
            sla_tier: default_sla.as_deref(),
            input_tokens: turn.input_tokens as u64,
            max_tokens: None,
            stream: true,
            has_session: s.use_session_header,
            prefix_reuse: None,
            request_params: &empty_params,
        };
        let session_header = s.use_session_header.then_some(s.session_id.clone());
        self.dispatch_request(
            RequestSource::Session {
                session_idx,
                turn_idx,
            },
            request_id,
            Some(s.session_id.clone()),
            s.stream_id.clone(),
            s.tenant_id.clone(),
            None,
            default_sla.clone(),
            Some(turn_idx),
            s.client_region.clone(),
            turn.model.clone(),
            s.credential_id.clone(),
            session_header,
            turn.input_tokens,
            turn.output_tokens,
            &turn.prefix_hashes,
            None,
            &arrival_ctx,
        )
    }

    fn on_trace_request(&mut self, r: TraceRequestConfig) -> Result<()> {
        if self.now_ms > self.horizon_ms {
            self.requests_after_horizon += 1;
            return Ok(());
        }
        if !self.regions.iter().any(|reg| reg == &r.client_region) {
            self.ensure_region_registered(&r.client_region);
        }
        let sla_tier = r
            .sla_tier
            .clone()
            .or_else(|| self.cfg.default_sla_tier.clone());
        let arrival_ctx = FleetArrivalContext {
            model: &r.model,
            org_id: Some(&r.tenant_id),
            app_id: r.app_id.as_deref(),
            region: Some(&r.client_region),
            sla_tier: sla_tier.as_deref(),
            input_tokens: r.input_tokens as u64,
            max_tokens: r.max_tokens,
            stream: r.stream,
            has_session: r.has_session,
            prefix_reuse: r.prefix_reuse,
            request_params: &r.request_params,
        };
        let session_header = r.has_session.then(|| r.session_id.clone()).flatten();
        self.dispatch_request(
            RequestSource::Trace,
            r.request_id.clone(),
            r.session_id.clone(),
            r.stream_id.clone(),
            r.tenant_id.clone(),
            r.app_id.clone(),
            sla_tier.clone(),
            None,
            r.client_region.clone(),
            r.model.clone(),
            r.credential_id.clone(),
            session_header,
            r.input_tokens,
            r.output_tokens,
            &r.prefix_hashes,
            r.trace_block_size,
            &arrival_ctx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_request(
        &mut self,
        source: RequestSource,
        request_id: String,
        session_id: Option<String>,
        stream_id: String,
        tenant_id: String,
        app_id: Option<String>,
        sla_tier: Option<String>,
        turn_index: Option<usize>,
        client_region: String,
        model: String,
        credential_id: Option<String>,
        session_header: Option<String>,
        input_tokens: usize,
        output_tokens: usize,
        prefix_hashes: &[u64],
        trace_block_size: Option<usize>,
        arrival_ctx: &FleetArrivalContext<'_>,
    ) -> Result<()> {
        let sent_at_ms = self.now_ms;
        self.dispatched_count += 1;
        self.next_req_num += 1;
        let req_num = self.next_req_num;
        let uuid = Uuid::from_u128(req_num as u128);

        let (candidate_ids, matched_rule_id, spilled_over) =
            self.select_candidate_pools(&model, arrival_ctx);

        let candidates: Vec<FleetPoolCandidate<'_>> = candidate_ids
            .iter()
            .filter_map(|id| self.pools.get(id))
            .map(|p| FleetPoolCandidate {
                pool_id: &p.id,
                region: &p.region,
                model: &p.model,
                in_flight: p.in_flight,
                max_concurrency: p.max_concurrency(),
            })
            .collect();

        let routing_req = FleetRoutingRequest {
            client_region: &client_region,
            model: &model,
            session_id: session_header.as_deref(),
            credential_id: credential_id.as_deref(),
            tenant_id: &tenant_id,
            input_tokens,
        };

        let decision = self
            .router
            .select_pool(self.now_ms, &routing_req, &candidates);

        let Some(decision) = decision else {
            let meets_sla = sla_tier
                .as_deref()
                .and_then(|t| self.sla_by_tier.contains_key(t).then_some(false));
            self.emit_record(
                None,
                RequestRecord {
                    request_id: Some(request_id.clone()),
                    stream_id,
                    tenant_id,
                    app_id,
                    client_region,
                    model,
                    session_id: session_id.clone(),
                    sla_tier,
                    ok: false,
                    status_code: Some(503),
                    pool_id: None,
                    pool_region: None,
                    matched_rule_id,
                    spilled_over: spilled_over.then_some(true),
                    sent_at_ms,
                    first_token_at_ms: None,
                    completed_at_ms: Some(sent_at_ms),
                    ttft_ms: None,
                    itl_ms: None,
                    tpot_ms: None,
                    e2e_ms: None,
                    meets_sla,
                    input_tokens,
                    output_tokens,
                    reused_input_tokens: None,
                    worker_id: None,
                    egress_bytes: 0,
                    error: Some("no healthy candidate pool".into()),
                },
            )?;
            self.push_lifecycle_event(
                sent_at_ms,
                "causal_terminal",
                uuid,
                request_id,
                session_id,
                None,
                None,
                Some(ReplayTerminalStatus::Rejected),
            )?;
            return Ok(());
        };

        let pool_id = decision.pool_id;
        anyhow::ensure!(
            candidate_ids.contains(&pool_id),
            "fleet router selected pool {pool_id} for request {request_id}, \
             which is not among its candidates {candidate_ids:?}"
        );
        let pool_snapshot = &self.pools[&pool_id];
        let pool_region = pool_snapshot.region.clone();
        let pool_generation = pool_snapshot.generation;
        let dispatched_ms = sent_at_ms + decision.affinity_overhead_ms;

        let req_bytes = (input_tokens as u64) * BYTES_PER_TOKEN + REQUEST_HEADER_BYTES;
        let tx = self.net.transmit(
            &client_region,
            &pool_region,
            dispatched_ms,
            req_bytes,
            &mut self.rng,
        );
        let mut egress_bytes = 0u64;
        if client_region != pool_region && !tx.dropped {
            egress_bytes = req_bytes;
            self.total_egress_bytes += req_bytes;
            self.total_egress_cost += tx.cost_usd;
        }
        let pool_arrival_ms = dispatched_ms + tx.delay_ms;
        if tx.dropped {
            // The client learns of the loss at its modeled time, so the fleet
            // cutoff can still leave the request incomplete.
            let client_id = self.next_client_id;
            self.next_client_id += 1;
            self.returning.insert(
                client_id,
                ActiveRequest {
                    uuid,
                    source,
                    request_id,
                    session_id,
                    stream_id,
                    tenant_id,
                    app_id,
                    sla_tier,
                    client_region,
                    model,
                    input_tokens,
                    output_tokens,
                    sent_at_ms,
                    affinity_overhead_ms: decision.affinity_overhead_ms,
                    net_req_ms: tx.delay_ms,
                    pool_arrival_ms,
                    pool_id,
                    matched_rule_id,
                    spilled_over,
                    pool_region,
                    pool_generation,
                    egress_bytes,
                    first_token_at_ms: None,
                    first_token_client_ms: None,
                    pool_finished_at_ms: None,
                    generated_tokens: None,
                    reused_input_tokens: None,
                    worker_id: None,
                    status: 504,
                    error: Some("request dropped on inter-region link".into()),
                    _guard: None,
                },
            );
            self.schedule(pool_arrival_ms, EventKind::RequestDropped { client_id });
            return Ok(());
        }

        let block_tokens = trace_block_size
            .filter(|&v| v > 0)
            .unwrap_or(self.cfg.prefix_block_tokens);
        let tokens = prompt_tokens(
            prefix_hashes,
            input_tokens,
            block_tokens,
            req_num,
            &mut self.single_token_ids,
        )?;
        let direct = DirectRequest {
            tokens,
            max_output_tokens: output_tokens.max(1),
            uuid: Some(uuid),
            arrival_timestamp_ms: Some(pool_arrival_ms),
            replay_context: Some(ReplayRequestContext {
                authored_id: request_id.clone(),
                session_id: session_header,
                turn_index,
                ..ReplayRequestContext::default()
            }),
            ..DirectRequest::default()
        };

        let pool = self.pools.get_mut(&pool_id).unwrap();
        pool.in_flight += 1;
        pool.peak_in_flight = pool.peak_in_flight.max(pool.in_flight);
        if let Some(rec) = self
            .pool_records
            .iter_mut()
            .find(|r| r.pool_id == pool_id && r.generation == pool_generation)
        {
            rec.requests += 1;
        }
        pool.pending_arrivals.push(Arrival {
            at_ms: pool_arrival_ms,
            request: direct,
        });

        self.push_lifecycle_event(
            dispatched_ms,
            "dispatch",
            uuid,
            request_id.clone(),
            session_id.clone(),
            Some(pool_id.clone()),
            Some(pool_generation),
            None,
        )?;

        self.in_flight.insert(
            uuid,
            ActiveRequest {
                uuid,
                source,
                request_id,
                session_id,
                stream_id,
                tenant_id,
                app_id,
                sla_tier,
                client_region,
                model,
                input_tokens,
                output_tokens,
                sent_at_ms,
                affinity_overhead_ms: decision.affinity_overhead_ms,
                net_req_ms: tx.delay_ms,
                pool_arrival_ms,
                pool_id,
                matched_rule_id,
                spilled_over,
                pool_region,
                pool_generation,
                egress_bytes,
                first_token_at_ms: None,
                first_token_client_ms: None,
                pool_finished_at_ms: None,
                generated_tokens: None,
                reused_input_tokens: None,
                worker_id: None,
                status: 200,
                error: None,
                _guard: decision.in_flight_guard,
            },
        );
        Ok(())
    }

    fn select_candidate_pools(
        &self,
        model: &str,
        ctx: &FleetArrivalContext<'_>,
    ) -> (Vec<String>, Option<String>, bool) {
        let mut all_routable: Vec<&PoolState> = self
            .pools
            .values()
            .filter(|p| p.model == model && p.is_routable())
            .collect();
        all_routable.sort_by(|a, b| a.id.cmp(&b.id));

        if !self.routing_policy.has_policy() {
            return (
                all_routable.into_iter().map(|p| p.id.clone()).collect(),
                None,
                false,
            );
        }

        let Some(matched) = self.routing_policy.evaluate(ctx) else {
            return (
                all_routable.into_iter().map(|p| p.id.clone()).collect(),
                None,
                false,
            );
        };

        let targets = std::iter::once(&matched.target_pool_id).chain(&matched.spillover_pool_ids);
        let candidates: Vec<_> = targets
            .enumerate()
            .filter_map(|(index, id)| {
                all_routable
                    .iter()
                    .find(|pool| &pool.id == id)
                    .map(|&pool| (index, pool))
            })
            .collect();
        let selected = candidates
            .iter()
            .find(|(_, pool)| pool.in_flight < pool.max_concurrency())
            .or_else(|| candidates.first());
        match selected {
            Some((index, pool)) => (vec![pool.id.clone()], matched.matched_rule_id, *index > 0),
            None => (Vec::new(), matched.matched_rule_id, false),
        }
    }

    fn on_request_dropped(&mut self, client_id: u64) -> Result<()> {
        let Some(req) = self.returning.remove(&client_id) else {
            return Ok(());
        };
        let meets_sla = req
            .sla_tier
            .as_deref()
            .and_then(|t| self.sla_by_tier.contains_key(t).then_some(false));
        self.push_lifecycle_event(
            self.now_ms,
            "causal_terminal",
            req.uuid,
            req.request_id.clone(),
            req.session_id.clone(),
            Some(req.pool_id.clone()),
            Some(req.pool_generation),
            Some(ReplayTerminalStatus::Failed),
        )?;
        self.emit_record(
            Some(req.uuid),
            RequestRecord {
                request_id: Some(req.request_id),
                stream_id: req.stream_id,
                tenant_id: req.tenant_id,
                app_id: req.app_id,
                client_region: req.client_region,
                model: req.model,
                session_id: req.session_id,
                sla_tier: req.sla_tier,
                ok: false,
                status_code: Some(req.status),
                pool_id: Some(req.pool_id),
                pool_region: Some(req.pool_region),
                matched_rule_id: req.matched_rule_id,
                spilled_over: req.spilled_over.then_some(true),
                sent_at_ms: req.sent_at_ms,
                first_token_at_ms: None,
                completed_at_ms: Some(self.now_ms),
                ttft_ms: None,
                itl_ms: None,
                tpot_ms: None,
                e2e_ms: None,
                meets_sla,
                input_tokens: req.input_tokens,
                output_tokens: req.output_tokens,
                reused_input_tokens: None,
                worker_id: None,
                egress_bytes: req.egress_bytes,
                error: req.error,
            },
        )
    }

    fn on_response_arrives(&mut self, client_id: u64) -> Result<()> {
        let Some(req) = self.returning.remove(&client_id) else {
            return Ok(());
        };
        let ok = req.status == 200;
        let finished_ms = req.pool_finished_at_ms.unwrap_or(self.now_ms);
        let pool_e2e_ms = (finished_ms - req.pool_arrival_ms).max(0.0);
        let pool_ttft_ms = req
            .first_token_at_ms
            .map(|t| (t - req.pool_arrival_ms).max(0.0))
            .unwrap_or(pool_e2e_ms);
        let ttft_ms = match req.first_token_client_ms {
            Some(at_ms) => at_ms - req.sent_at_ms,
            None => {
                req.affinity_overhead_ms
                    + req.net_req_ms
                    + pool_ttft_ms
                    + self.net.one_way_ms(&req.pool_region, &req.client_region)
            }
        };
        let e2e_ms = self.now_ms - req.sent_at_ms;
        let generated = req.generated_tokens.unwrap_or(req.output_tokens);
        let itl_ms = if generated > 1 {
            Some(((pool_e2e_ms - pool_ttft_ms).max(0.0)) / ((generated - 1) as f64))
        } else {
            Some(0.0)
        };
        let meets_sla = req.sla_tier.as_deref().and_then(|tier| {
            self.sla_by_tier.get(tier).map(|sla| {
                ok && ttft_ms <= sla.max_ttft_ms && itl_ms.unwrap_or(0.0) <= sla.max_tpot_ms
            })
        });

        let source = req.source;
        let status = req.status;

        self.push_lifecycle_event(
            self.now_ms,
            "quiescent",
            req.uuid,
            req.request_id.clone(),
            req.session_id.clone(),
            Some(req.pool_id.clone()),
            Some(req.pool_generation),
            Some(if ok {
                ReplayTerminalStatus::Completed
            } else if status == 429 {
                ReplayTerminalStatus::Rejected
            } else {
                ReplayTerminalStatus::Failed
            }),
        )?;

        self.emit_record(
            Some(req.uuid),
            RequestRecord {
                request_id: Some(req.request_id),
                stream_id: req.stream_id,
                tenant_id: req.tenant_id,
                app_id: req.app_id,
                client_region: req.client_region,
                model: req.model,
                session_id: req.session_id,
                sla_tier: req.sla_tier,
                ok,
                status_code: Some(status),
                pool_id: Some(req.pool_id),
                pool_region: Some(req.pool_region),
                matched_rule_id: req.matched_rule_id,
                spilled_over: req.spilled_over.then_some(true),
                sent_at_ms: req.sent_at_ms,
                first_token_at_ms: req.first_token_at_ms,
                completed_at_ms: Some(self.now_ms),
                ttft_ms: ok.then_some(ttft_ms),
                itl_ms: ok.then_some(itl_ms).flatten(),
                tpot_ms: ok.then_some(itl_ms).flatten(),
                e2e_ms: ok.then_some(e2e_ms),
                meets_sla,
                input_tokens: req.input_tokens,
                output_tokens: req.output_tokens,
                reused_input_tokens: req.reused_input_tokens,
                worker_id: req.worker_id,
                egress_bytes: req.egress_bytes,
                error: req.error,
            },
        )?;

        if let RequestSource::Session {
            session_idx,
            turn_idx,
        } = source
            && ok
        {
            let next_turn = turn_idx + 1;
            if next_turn < self.sessions[session_idx].turns.len() {
                let wait = self.sessions[session_idx].turns[turn_idx].tool_wait_ms;
                let next_at = self.now_ms + wait;
                if next_at <= self.horizon_ms {
                    self.schedule(
                        next_at,
                        EventKind::SessionTurn {
                            session_idx,
                            turn_idx: next_turn,
                        },
                    );
                } else {
                    self.requests_after_horizon +=
                        (self.sessions[session_idx].turns.len() - next_turn) as u64;
                }
            }
        }
        Ok(())
    }

    fn on_relay_tick(&mut self, pool_id: &str, generation: u64) {
        let Some(p) = self
            .pools
            .get(pool_id)
            .filter(|pool| pool.generation == generation && pool.status != PoolStatus::Down)
        else {
            return;
        };
        let window_ms = p.relay_window_ms;
        if p.is_routable() {
            let load = FleetPoolLoad {
                runtime_id: p.runtime_id,
                incarnation: p.generation,
                in_flight: p.in_flight,
                generating: p.generating,
                max_concurrency: p.max_concurrency(),
                window_ms,
                kv_active_blocks: p.kv_active_blocks,
                kv_total_blocks: p.kv_total_blocks,
            };
            let pool_region = p.region.clone();
            let targets: Vec<String> = self.regions.clone();
            for target_region in targets {
                let delay = self.net.one_way_ms(&pool_region, &target_region);
                self.schedule(
                    self.now_ms + delay,
                    EventKind::RelayDeliver {
                        target_region,
                        pool_id: pool_id.to_owned(),
                        load,
                    },
                );
            }
        }
        if !self.arrivals_done || self.now_ms < self.horizon_ms {
            self.schedule(
                self.now_ms + (window_ms as f64),
                EventKind::RelayTick {
                    pool_id: pool_id.to_owned(),
                    generation,
                },
            );
        }
    }

    fn record_executed(&mut self, event_type: &str, detail: String) {
        self.events_executed.push(EventExecutionRecord {
            at_ms: self.now_ms,
            event_type: event_type.to_owned(),
            status: "executed".into(),
            reason: Some(detail),
        });
    }

    fn on_scheduled(&mut self, idx: usize) -> Result<()> {
        let ev = self.events[idx].clone();
        let actor = ev
            .actor
            .clone()
            .unwrap_or_else(|| match ev.event_type.as_str() {
                "plan_change" | "agent_action" => "agent".to_owned(),
                "routing_update" => "controller".to_owned(),
                _ => "scenario".to_owned(),
            });

        let mut outage_generation = None;
        match ev.event_type.as_str() {
            "pool_down" | "pool_outage" => {
                if let Some(id) = ev.pool_id.as_deref() {
                    if let Some(pool) = self.pools.get_mut(id) {
                        // Overlapping outages keep the pool down until the last
                        // one ends.
                        outage_generation = Some(pool.generation);
                        if ev.duration_ms.is_some_and(|dur| dur > 0.0) {
                            pool.timed_outages += 1;
                        } else {
                            pool.open_ended_outage = true;
                        }
                    }
                    if let Some(pool) = self.pools.get_mut(id)
                        && pool.status != PoolStatus::Down
                    {
                        pool.status = PoolStatus::Down;
                        let meta = pool.meta_snapshot();
                        let interrupted = pool.in_flight > 0;
                        let (tail, artifacts) = pool.replay.finish(self.now_ms)?;
                        self.router.on_pool_retired(id);
                        self.mark_retired(id, meta.generation);
                        self.fail_pool_in_flight(
                            id,
                            meta.generation,
                            "pool outage during in-flight generation",
                        )?;
                        self.emit_samples(&meta, tail.samples)?;
                        self.merge_pool_artifacts(vec![(
                            meta,
                            artifacts,
                            interrupted.then_some("interrupted"),
                        )]);
                    }
                    self.record_executed(&ev.event_type, format!("pool {id} down"));
                    self.push_timeline_event(
                        self.now_ms,
                        "incident",
                        &ev.event_type,
                        &actor,
                        ev.plan_id.clone(),
                        Some(id.to_owned()),
                        ev.summary
                            .clone()
                            .unwrap_or_else(|| format!("Pool {id} outage")),
                        ev.reason.clone(),
                        ev.reasoning.clone(),
                        meta_to_details(ev.metadata.clone()),
                    );
                }
            }
            "pool_restart" => {
                if let Some(id) = ev.pool_id.as_deref() {
                    self.restart_pool(id, false)?;
                    self.push_timeline_event(
                        self.now_ms,
                        "lifecycle",
                        "pool_restart",
                        &actor,
                        ev.plan_id.clone(),
                        Some(id.to_owned()),
                        ev.summary
                            .clone()
                            .unwrap_or_else(|| format!("Pool {id} restarted")),
                        ev.reason.clone(),
                        ev.reasoning.clone(),
                        meta_to_details(ev.metadata.clone()),
                    );
                }
            }
            "pool_scale" => {
                if let (Some(id), Some(replicas)) = (ev.pool_id.as_deref(), ev.replicas)
                    && let Some(p) = self.pools.get_mut(id)
                {
                    let before_gpus = p.engine.total_gpus();
                    p.engine.scale_to(replicas);
                    let after_gpus = p.engine.total_gpus();
                    p.kv_total_blocks = p.engine.total_kv_blocks();
                    if p.status != PoolStatus::Down {
                        p.replay.set_workers(&p.engine);
                    }
                    self.record_executed(
                        "pool_scale",
                        format!("pool {id} scaled to {replicas} replicas"),
                    );
                    let mut details = meta_to_details(ev.metadata.clone());
                    details.insert("replicas".into(), json!(replicas));
                    details.insert("before_gpus".into(), json!(before_gpus));
                    details.insert("after_gpus".into(), json!(after_gpus));
                    self.push_timeline_event(
                        self.now_ms,
                        "topology",
                        "pool_scale",
                        &actor,
                        ev.plan_id.clone(),
                        Some(id.to_owned()),
                        ev.summary
                            .clone()
                            .unwrap_or_else(|| format!("Scaled pool {id} to {replicas} worker(s)")),
                        ev.reason.clone(),
                        ev.reasoning.clone(),
                        details,
                    );
                }
            }
            "pool_add" => {
                if let Some(pool_cfg) = ev.pool.clone() {
                    let pool_id = pool_cfg.id.clone();
                    let deferred = self.stage_on_down_pool(&pool_cfg)?.is_some();
                    if !deferred {
                        if self.pools.contains_key(&pool_id) {
                            self.retire_pool(&pool_id, ev.graceful.unwrap_or(true))?;
                        }
                        self.spawn_pool(&pool_cfg, self.now_ms, true)?;
                    }
                    self.record_executed(
                        "pool_add",
                        format!(
                            "pool {pool_id} added (hw={}, gpus={}){}",
                            pool_cfg.engine.hardware,
                            pool_cfg.engine.total_gpus(),
                            if deferred {
                                "; starts when its outage ends"
                            } else {
                                ""
                            }
                        ),
                    );
                    let mut details = meta_to_details(ev.metadata.clone());
                    details.insert("pool".into(), serde_json::to_value(&pool_cfg)?);
                    self.push_timeline_event(
                        self.now_ms,
                        "topology",
                        "pool_add",
                        &actor,
                        ev.plan_id.clone(),
                        Some(pool_id.clone()),
                        ev.summary
                            .clone()
                            .unwrap_or_else(|| format!("Added pool {pool_id}")),
                        ev.reason.clone(),
                        ev.reasoning.clone(),
                        details,
                    );
                }
            }
            "pool_retire" => {
                if let Some(id) = ev.pool_id.as_deref() {
                    let graceful = ev.graceful.unwrap_or(true);
                    self.retire_pool(id, graceful)?;
                    self.record_executed(
                        "pool_retire",
                        format!("pool {id} retired (graceful={graceful})"),
                    );
                    let mut details = meta_to_details(ev.metadata.clone());
                    details.insert("graceful".into(), json!(graceful));
                    self.push_timeline_event(
                        self.now_ms,
                        "topology",
                        "pool_retire",
                        &actor,
                        ev.plan_id.clone(),
                        Some(id.to_owned()),
                        ev.summary
                            .clone()
                            .unwrap_or_else(|| format!("Retired pool {id}")),
                        ev.reason.clone(),
                        ev.reasoning.clone(),
                        details,
                    );
                }
            }
            "routing_update" => {
                if let Some(policy_val) = ev.routing_policy.clone() {
                    let before = self.routing_policy.active_policy_json();
                    self.routing_policy
                        .update_policy(&policy_val)
                        .context("apply routing_update policy")?;
                    self.record_executed("routing_update", "updated routing policy".into());
                    let mut details = meta_to_details(ev.metadata.clone());
                    if let Some(prev) = before {
                        details.insert("before_routing_policy".into(), prev);
                    }
                    details.insert("after_routing_policy".into(), policy_val);
                    self.push_timeline_event(
                        self.now_ms,
                        "routing",
                        "routing_update",
                        &actor,
                        ev.plan_id.clone(),
                        ev.pool_id.clone(),
                        ev.summary
                            .clone()
                            .unwrap_or_else(|| "Updated arrival-time routing policy".to_owned()),
                        ev.reason.clone(),
                        ev.reasoning.clone(),
                        details,
                    );
                }
            }
            "plan_change" | "agent_action" => {
                self.apply_plan_change(&ev, &actor)?;
            }
            "link_degrade" => {
                if let (Some(a), Some(b)) = (ev.from_region.as_deref(), ev.to_region.as_deref()) {
                    self.net.degrade(
                        a,
                        b,
                        idx,
                        ev.override_rtt_ms,
                        ev.override_bandwidth_gbps,
                        ev.loss_rate,
                    );
                    self.sync_router_rtts();
                    self.record_executed("link_degrade", format!("{a}<->{b} degraded"));
                    let mut details = meta_to_details(ev.metadata.clone());
                    details.insert("from_region".into(), json!(a));
                    details.insert("to_region".into(), json!(b));
                    details.insert("override_rtt_ms".into(), json!(ev.override_rtt_ms));
                    details.insert("loss_rate".into(), json!(ev.loss_rate));
                    self.push_timeline_event(
                        self.now_ms,
                        "incident",
                        "link_degrade",
                        &actor,
                        ev.plan_id.clone(),
                        None,
                        ev.summary
                            .clone()
                            .unwrap_or_else(|| format!("Link {a} <-> {b} degraded")),
                        ev.reason.clone(),
                        ev.reasoning.clone(),
                        details,
                    );
                }
            }
            "affinity_store_outage" => {
                self.router
                    .on_affinity_store_outage(ev.region.as_deref(), true);
                self.record_executed(
                    "affinity_store_outage",
                    format!(
                        "affinity store down (region={})",
                        ev.region.as_deref().unwrap_or("all")
                    ),
                );
                self.push_timeline_event(
                    self.now_ms,
                    "incident",
                    "affinity_store_outage",
                    &actor,
                    ev.plan_id.clone(),
                    None,
                    ev.summary
                        .clone()
                        .unwrap_or_else(|| "Affinity store outage".to_owned()),
                    ev.reason.clone(),
                    ev.reasoning.clone(),
                    meta_to_details(ev.metadata.clone()),
                );
            }
            other => bail!("unknown scheduled event type: {other}"),
        }
        if let Some(dur) = ev.duration_ms
            && dur > 0.0
        {
            self.schedule(
                self.now_ms + dur,
                EventKind::ScheduledEnd {
                    idx,
                    outage_generation,
                },
            );
        }
        Ok(())
    }

    fn apply_plan_change(&mut self, ev: &ScheduledEvent, actor: &str) -> Result<()> {
        let graceful = ev.graceful.unwrap_or(true);
        let before_pools: Vec<Value> = self
            .pools
            .values()
            .filter(|p| p.status == PoolStatus::Healthy)
            .map(|p| {
                json!({
                    "id": p.id,
                    "region": p.region,
                    "model": p.model,
                    "hardware": p.engine.hardware,
                    "mode": p.engine.mode_name(),
                    "replicas": p.engine.decode_workers(),
                    "prefill_replicas": p.engine.prefill_workers(),
                    "decode_replicas": p.engine.decode_workers(),
                    "total_gpus": p.engine.total_gpus(),
                    "max_concurrency": p.max_concurrency(),
                })
            })
            .collect();
        let before_policy = self.routing_policy.active_policy_json();

        let mut added = Vec::new();
        let mut retired = Vec::new();
        let mut updated = Vec::new();

        if let Some(target_pools) = ev.pools.clone() {
            let mut target_ids: HashMap<String, PoolConfig> =
                HashMap::with_capacity(target_pools.len());
            for target in target_pools {
                ensure_pool_capacity(&target)?;
                anyhow::ensure!(
                    target.relay_report_window_ms > 0,
                    "pool {}: relay_report_window_ms must be positive",
                    target.id
                );
                if target_ids.contains_key(&target.id) {
                    bail!("{} lists pool {} more than once", ev.event_type, target.id);
                }
                target_ids.insert(target.id.clone(), target);
            }

            let existing_ids: Vec<String> = self.pools.keys().cloned().collect();
            for id in existing_ids {
                if !target_ids.contains_key(&id) {
                    self.retire_pool(&id, graceful)?;
                    retired.push(id);
                }
            }

            let mut sorted_targets: Vec<PoolConfig> = target_ids.into_values().collect();
            sorted_targets.sort_by(|a, b| a.id.cmp(&b.id));
            for target in sorted_targets {
                if let Some(changed) = self.stage_on_down_pool(&target)? {
                    if changed {
                        updated.push(target.id.clone());
                    }
                    continue;
                }
                if let Some(existing) = self.pools.get(&target.id) {
                    let same_topology = existing.status == PoolStatus::Healthy
                        && existing.region == target.region
                        && existing.model == target.model
                        && existing.local_router == target.local_router
                        && existing.relay_window_ms == target.relay_report_window_ms
                        && existing.engine.hardware == target.engine.hardware
                        && existing.engine.mode == target.engine.mode
                        && existing.engine.parallelism == target.engine.parallelism
                        && existing.engine.startup_delay_ms == target.engine.startup_delay_ms
                        && existing.engine.handoff_latency_ms == target.engine.handoff_latency_ms
                        && existing.engine.rank_config() == target.engine.rank_config();
                    if same_topology {
                        let resized = existing.engine.decode_workers()
                            != target.engine.decode_workers()
                            || existing.engine.prefill_workers() != target.engine.prefill_workers();
                        if resized || existing.max_concurrency_override != target.max_concurrency {
                            let p = self.pools.get_mut(&target.id).unwrap();
                            p.engine = target.engine.clone();
                            p.max_concurrency_override = target.max_concurrency;
                            p.kv_total_blocks = p.engine.total_kv_blocks();
                            if resized {
                                p.replay.set_workers(&p.engine);
                            }
                            updated.push(target.id.clone());
                        }
                    } else {
                        self.retire_pool(&target.id, graceful)?;
                        self.spawn_pool(&target, self.now_ms, true)?;
                        updated.push(target.id.clone());
                    }
                } else {
                    self.spawn_pool(&target, self.now_ms, true)?;
                    added.push(target.id.clone());
                }
            }
        }

        if let Some(policy_val) = ev.routing_policy.clone() {
            self.routing_policy
                .update_policy(&policy_val)
                .context("apply plan_change routing policy")?;
        }

        let after_pools: Vec<Value> = self
            .pools
            .values()
            .filter(|p| p.status == PoolStatus::Healthy)
            .map(|p| {
                json!({
                    "id": p.id,
                    "region": p.region,
                    "model": p.model,
                    "hardware": p.engine.hardware,
                    "mode": p.engine.mode_name(),
                    "replicas": p.engine.decode_workers(),
                    "prefill_replicas": p.engine.prefill_workers(),
                    "decode_replicas": p.engine.decode_workers(),
                    "total_gpus": p.engine.total_gpus(),
                    "max_concurrency": p.max_concurrency(),
                })
            })
            .collect();

        let plan_label = ev
            .plan_id
            .clone()
            .unwrap_or_else(|| format!("plan@{}", self.now_ms.round() as u64));
        let detail = format!(
            "applied {plan_label} (+{} added, ~{} updated, -{} retired, routing_updated={})",
            added.len(),
            updated.len(),
            retired.len(),
            ev.routing_policy.is_some()
        );
        self.record_executed(&ev.event_type, detail.clone());

        let mut details = meta_to_details(ev.metadata.clone());
        details.insert("added_pools".into(), json!(added));
        details.insert("updated_pools".into(), json!(updated));
        details.insert("retired_pools".into(), json!(retired));
        details.insert("before_pools".into(), json!(before_pools));
        details.insert("after_pools".into(), json!(after_pools));
        if let Some(prev) = before_policy {
            details.insert("before_routing_policy".into(), prev);
        }
        if let Some(curr) = self.routing_policy.active_policy_json() {
            details.insert("after_routing_policy".into(), curr);
        }

        self.push_timeline_event(
            self.now_ms,
            "agent",
            &ev.event_type,
            actor,
            Some(plan_label),
            ev.pool_id.clone(),
            ev.summary.clone().unwrap_or(detail),
            ev.reason.clone(),
            ev.reasoning.clone(),
            details,
        );
        Ok(())
    }

    fn retire_pool(&mut self, pool_id: &str, graceful: bool) -> Result<()> {
        let Some(mut pool) = self.pools.remove(pool_id) else {
            return Ok(());
        };
        let entry = self.pool_peaks.entry(pool_id.to_owned()).or_insert(0);
        *entry = (*entry).max(pool.peak_in_flight);
        if pool.status == PoolStatus::Down {
            return Ok(());
        }
        self.router.on_pool_retired(pool_id);

        let meta = pool.meta_snapshot();
        if graceful && (pool.in_flight > 0 || !pool.replay.is_quiescent()) {
            if let Some(rec) = self
                .pool_records
                .iter_mut()
                .find(|rec| rec.pool_id == pool.id && rec.generation == pool.generation)
            {
                rec.draining_ms = Some(self.now_ms);
            }
            self.draining.push(DrainingGeneration {
                meta,
                replay: pool.replay,
                in_flight: pool.in_flight,
                pending_arrivals: pool.pending_arrivals,
            });
        } else {
            self.mark_retired(pool_id, pool.generation);
            let interrupted = pool.in_flight > 0;
            if !graceful {
                self.fail_pool_in_flight(pool_id, pool.generation, "pool retired ungracefully")?;
            }
            let (tail, artifacts) = pool.replay.finish(self.now_ms)?;
            self.emit_samples(&meta, tail.samples)?;
            self.merge_pool_artifacts(vec![(
                meta,
                artifacts,
                interrupted.then_some("interrupted"),
            )]);
        }
        Ok(())
    }

    fn mark_retired(&mut self, pool_id: &str, generation: u64) {
        if let Some(rec) = self
            .pool_records
            .iter_mut()
            .find(|rec| rec.pool_id == pool_id && rec.generation == generation)
        {
            rec.retired_ms.get_or_insert(self.now_ms);
        }
    }

    fn on_scheduled_end(&mut self, idx: usize, outage_generation: Option<u64>) -> Result<()> {
        let ev = self.events[idx].clone();
        match ev.event_type.as_str() {
            "pool_down" | "pool_outage" => {
                if let Some(id) = ev.pool_id.as_deref()
                    && let Some(pool) = self.pools.get_mut(id)
                    && Some(pool.generation) == outage_generation
                {
                    pool.timed_outages = pool.timed_outages.saturating_sub(1);
                    if pool.timed_outages == 0 && !pool.open_ended_outage {
                        self.restart_pool(id, true)?;
                    }
                }
            }
            "link_degrade" => {
                if let (Some(a), Some(b)) = (ev.from_region.as_deref(), ev.to_region.as_deref()) {
                    self.net.restore(a, b, idx);
                    self.sync_router_rtts();
                    self.record_executed("link_restore", format!("{a}<->{b} restored"));
                    self.push_timeline_event(
                        self.now_ms,
                        "incident",
                        "link_restore",
                        "system",
                        None,
                        None,
                        format!("Link {a} <-> {b} restored"),
                        None,
                        None,
                        BTreeMap::new(),
                    );
                }
            }
            "affinity_store_outage" => {
                self.router
                    .on_affinity_store_outage(ev.region.as_deref(), false);
                self.record_executed("affinity_store_restore", "affinity store restored".into());
                self.push_timeline_event(
                    self.now_ms,
                    "incident",
                    "affinity_store_restore",
                    "system",
                    None,
                    None,
                    "Affinity store restored".into(),
                    None,
                    None,
                    BTreeMap::new(),
                );
            }
            _ => {}
        }
        Ok(())
    }

    /// A pool taken down by an outage stays down: a config for it takes
    /// effect when the outage ends. Returns whether the pool was down and, if
    /// so, whether the config changed.
    fn stage_on_down_pool(&mut self, target: &PoolConfig) -> Result<Option<bool>> {
        let Some(pool) = self.pools.get_mut(&target.id) else {
            return Ok(None);
        };
        if pool.status != PoolStatus::Down {
            return Ok(None);
        }
        ensure_pool_capacity(target)?;
        let changed = pool.region != target.region
            || pool.model != target.model
            || serde_json::to_value(&pool.engine)? != serde_json::to_value(&target.engine)?
            || pool.local_router != target.local_router
            || pool.max_concurrency_override != target.max_concurrency
            || pool.relay_window_ms != target.relay_report_window_ms;
        pool.region = target.region.clone();
        pool.model = target.model.clone();
        pool.engine = target.engine.clone();
        pool.local_router = target.local_router;
        pool.max_concurrency_override = target.max_concurrency;
        pool.relay_window_ms = target.relay_report_window_ms;
        Ok(Some(changed))
    }

    fn restart_pool(&mut self, pool_id: &str, from_outage: bool) -> Result<()> {
        let Some(pool) = self.pools.get(pool_id) else {
            return Ok(());
        };
        if from_outage && pool.status != PoolStatus::Down {
            return Ok(());
        }
        let config = PoolConfig {
            id: pool.id.clone(),
            region: pool.region.clone(),
            model: pool.model.clone(),
            engine: pool.engine.clone(),
            local_router: pool.local_router,
            max_concurrency: pool.max_concurrency_override,
            relay_report_window_ms: pool.relay_window_ms,
        };
        self.retire_pool(pool_id, false)?;
        self.spawn_pool(&config, self.now_ms, true)?;
        let generation = self.pools[pool_id].generation;
        self.record_executed(
            if from_outage {
                "pool_up"
            } else {
                "pool_restart"
            },
            format!("pool {pool_id} now generation {generation}"),
        );
        Ok(())
    }

    fn fail_pool_in_flight(&mut self, pool_id: &str, generation: u64, reason: &str) -> Result<()> {
        let mut victims: Vec<_> = self
            .in_flight
            .iter()
            .filter(|(_, r)| r.pool_id == pool_id && r.pool_generation == generation)
            .map(|(&uuid, _)| uuid)
            .collect();
        victims.sort_unstable();
        for uuid in victims {
            let request = self.in_flight.remove(&uuid).unwrap();
            self.record_interrupted(request, Some(503), reason)?;
        }
        if let Some(pool) = self.pools.get_mut(pool_id)
            && pool.generation == generation
        {
            pool.in_flight = 0;
            pool.generating = 0;
            pool.pending_arrivals.clear();
        }
        Ok(())
    }

    fn record_interrupted(
        &mut self,
        req: ActiveRequest,
        status_code: Option<u16>,
        reason: &str,
    ) -> Result<()> {
        let meets_sla = req
            .sla_tier
            .as_deref()
            .and_then(|tier| self.sla_by_tier.contains_key(tier).then_some(false));
        self.push_lifecycle_event(
            self.now_ms,
            if status_code.is_some() {
                "causal_terminal"
            } else {
                "incomplete"
            },
            req.uuid,
            req.request_id.clone(),
            req.session_id.clone(),
            Some(req.pool_id.clone()),
            Some(req.pool_generation),
            status_code.map(|_| ReplayTerminalStatus::Failed),
        )?;
        self.emit_record(
            Some(req.uuid),
            RequestRecord {
                request_id: Some(req.request_id),
                stream_id: req.stream_id,
                tenant_id: req.tenant_id,
                app_id: req.app_id,
                client_region: req.client_region,
                model: req.model,
                session_id: req.session_id,
                sla_tier: req.sla_tier,
                ok: false,
                status_code,
                pool_id: Some(req.pool_id),
                pool_region: Some(req.pool_region),
                matched_rule_id: req.matched_rule_id,
                spilled_over: req.spilled_over.then_some(true),
                sent_at_ms: req.sent_at_ms,
                first_token_at_ms: req.first_token_at_ms,
                completed_at_ms: status_code.map(|_| self.now_ms),
                ttft_ms: None,
                itl_ms: None,
                tpot_ms: None,
                e2e_ms: None,
                meets_sla,
                input_tokens: req.input_tokens,
                output_tokens: req.output_tokens,
                reused_input_tokens: req.reused_input_tokens,
                worker_id: req.worker_id,
                egress_bytes: req.egress_bytes,
                error: Some(reason.to_owned()),
            },
        )
    }

    fn sync_router_rtts(&mut self) {
        for src in &self.regions {
            let mut map = BTreeMap::new();
            for dst in &self.regions {
                if src != dst {
                    map.insert(dst.clone(), self.net.rtt_ms(src, dst));
                }
            }
            self.router.set_region_rtts(src, &map);
        }
    }
}

/// Routing compares pool capacities, so every pool needs a finite one.
fn validate_scheduled_event(idx: usize, ev: &ScheduledEvent) -> Result<()> {
    anyhow::ensure!(
        ev.at_ms.is_finite() && ev.at_ms >= 0.0,
        "events[{idx}] ({}): at_ms must be finite and non-negative",
        ev.event_type
    );
    if let Some(dur) = ev.duration_ms {
        anyhow::ensure!(
            dur.is_finite() && dur > 0.0,
            "events[{idx}] ({}): duration_ms must be positive; omit it for an open-ended event",
            ev.event_type
        );
    }
    if ev.event_type == "pool_scale" {
        anyhow::ensure!(
            ev.replicas.is_some_and(|r| r > 0),
            "events[{idx}] (pool_scale): replicas must be at least 1"
        );
    }
    Ok(())
}

fn ensure_pool_capacity(cfg: &PoolConfig) -> Result<()> {
    anyhow::ensure!(
        cfg.max_concurrency.is_some() || cfg.engine.max_concurrency().is_some(),
        "pool {}: engine.rank leaves max_num_seqs unbounded; set max_concurrency",
        cfg.id
    );
    Ok(())
}

fn meta_to_details(meta: Option<Value>) -> BTreeMap<String, Value> {
    let mut details = BTreeMap::new();
    match meta {
        Some(Value::Object(map)) => {
            for (k, v) in map {
                details.insert(k, v);
            }
        }
        Some(other) => {
            details.insert("metadata".into(), other);
        }
        None => {}
    }
    details
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The capture of `meta`'s pool. Its header describes the latest generation;
/// `generations` keeps every one.
fn pool_capture_entry<'a>(
    tel: &'a mut FleetTelemetryCapture,
    meta: &PoolMetaSnapshot,
    interval_ms: f64,
    now_ms: f64,
) -> &'a mut AisimPoolTelemetryCapture {
    let entry = tel
        .pool_telemetry
        .entry(meta.pool_id.clone())
        .or_insert_with(|| AisimPoolTelemetryCapture {
            schema: REPLAY_TELEMETRY_SCHEMA_VERSION,
            clock: REPLAY_TELEMETRY_CLOCK,
            clock_origin_ms: 0.0,
            units: TelemetryUnits::default(),
            completion_status: "completed",
            phase_boundaries: vec![TelemetryPhaseBoundary {
                phase: "profile",
                start_ms: 0.0,
                end_ms: now_ms,
                completion_status: "completed",
            }],
            sample_interval_ms: interval_ms,
            profile_start_ms: Some(0.0),
            pool_id: meta.pool_id.clone(),
            region: meta.region.clone(),
            hardware: meta.hardware.clone(),
            mode: meta.mode.clone(),
            generations: Vec::new(),
            requests: Vec::new(),
            samples: Vec::new(),
            lifecycle: Vec::new(),
        });
    if let Err(index) = entry
        .generations
        .binary_search_by_key(&meta.generation, |g| g.generation)
    {
        entry.generations.insert(
            index,
            PoolCaptureGeneration {
                generation: meta.generation,
                region: meta.region.clone(),
                hardware: meta.hardware.clone(),
                mode: meta.mode.clone(),
            },
        );
        if index + 1 == entry.generations.len() {
            entry.region = meta.region.clone();
            entry.hardware = meta.hardware.clone();
            entry.mode = meta.mode.clone();
        }
    }
    entry
}

/// Prompt tokens for a request: `block_tokens` tokens per entry of
/// `prefix_hashes` (matching AISim trace replay `input_sequence_hashes` +
/// `trace_block_size` semantics), then deterministic tokens unique to
/// `req_id` for any uncovered tail. Blocks of two or more tokens carry both
/// hash halves; a one-token block cannot, so `single_token_ids` assigns each
/// distinct hash its own token ID for the run.
pub(crate) fn prompt_tokens(
    prefix_hashes: &[u64],
    input_tokens: usize,
    block_tokens: usize,
    req_id: u64,
    single_token_ids: &mut HashMap<u64, u32>,
) -> Result<Vec<u32>> {
    let len = input_tokens.max(1);
    let block_len = block_tokens.max(1);
    let mut tokens = Vec::with_capacity(len);
    for &hash in prefix_hashes {
        let remaining = len - tokens.len();
        if remaining == 0 {
            break;
        }
        let count = remaining.min(block_len);
        if block_len == 1 {
            let next_id = single_token_ids.len();
            let id = match single_token_ids.get(&hash) {
                Some(&id) => id,
                None => {
                    // Above the vocabulary of the unique tail tokens.
                    let id = u32::try_from(next_id as u64 + VOCAB + 1)
                        .context("too many distinct one-token prefix blocks")?;
                    single_token_ids.insert(hash, id);
                    id
                }
            };
            tokens.push(id);
        } else {
            let lo = hash as u32;
            let hi = (hash >> 32) as u32;
            let pairs = count / 2;
            for _ in 0..pairs {
                tokens.push(lo);
                tokens.push(hi);
            }
            if count % 2 == 1 {
                tokens.push(lo);
            }
        }
    }
    if tokens.len() < len {
        let unique_seed = splitmix64(req_id ^ 0x05EE_D0FF_1EE7);
        let token = |seed: u64, i: u64| (splitmix64(seed ^ splitmix64(i)) % VOCAB) as u32 + 1;
        let mut i = 0;
        while tokens.len() < len {
            tokens.push(token(unique_seed, i));
            i += 1;
        }
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_prefix_hashes_give_shared_tokens() {
        let mut ids = HashMap::new();
        let a = prompt_tokens(&[7, 8], 200, 64, 1, &mut ids).unwrap();
        let b = prompt_tokens(&[7, 9], 200, 64, 2, &mut ids).unwrap();
        assert_eq!(a.len(), 200);
        assert_eq!(a[..64], b[..64]);
        assert_ne!(a[64..128], b[64..128]);
        assert_ne!(a[128..], b[128..]);
        assert_eq!(
            prompt_tokens(&[7, 8], 100, 64, 1, &mut ids).unwrap(),
            a[..100]
        );
    }

    #[test]
    fn high_64bit_prefix_hashes_stay_distinct() {
        let mut ids = HashMap::new();
        let h1 = 0x1111_0000_0000_0001u64;
        let h2 = 0x2222_0000_0000_0001u64;
        let a = prompt_tokens(&[h1], 64, 64, 1, &mut ids).unwrap();
        let b = prompt_tokens(&[h2], 64, 64, 2, &mut ids).unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn one_token_blocks_keep_distinct_hashes_distinct() {
        let mut ids = HashMap::new();
        // Both halves XOR to the same 32-bit value.
        let h1 = 0x0000_0001_0000_0001u64;
        let h2 = 0x0000_0002_0000_0002u64;
        let a = prompt_tokens(&[h1, h2], 2, 1, 1, &mut ids).unwrap();
        let b = prompt_tokens(&[h1, h1], 2, 1, 2, &mut ids).unwrap();
        assert_ne!(a[0], a[1]);
        assert_eq!(a[0], b[0]);
        assert_eq!(b[0], b[1]);
        assert!(a.iter().all(|&t| u64::from(t) > VOCAB));
    }
}
