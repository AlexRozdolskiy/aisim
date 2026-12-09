// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fleet simulation runner driven on a single virtual clock.
//!
//! [`FleetReplayer`] orchestrates one AISim [`PoolReplay`] per active pool
//! generation in lockstep, routes traffic across regions via a pluggable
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
    EventCaptureConfig, FleetSimConfig, PoolConfig, ScheduledEvent, SessionConfig, SlaTierConfig,
    TraceRequestConfig,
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
    FleetTelemetryCapture, FleetTimelineEvent, LIFECYCLE_EVENT_SCHEMA_VERSION, PoolPressureRecord,
    PoolWorkerLifecycleRecord, REPLAY_TELEMETRY_CLOCK, REPLAY_TELEMETRY_SCHEMA_VERSION,
    TelemetryPhaseBoundary, TelemetryUnits,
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
    let router = BuiltinFleetRouter::new(cfg.routing.policy.clone(), &regions);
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
        self.at_ms == other.at_ms && self.seq == other.seq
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
    RelayTick {
        pool_id: String,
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
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolStatus {
    Healthy,
    Down,
    Retired,
}

struct PoolMetaSnapshot {
    pool_id: String,
    virtual_pool_id: String,
    generation: u64,
    region: String,
    hardware: String,
    mode: String,
}

struct DrainingGeneration {
    meta: PoolMetaSnapshot,
    replay: PoolReplay,
    in_flight: u64,
    has_arrivals: bool,
    /// Requests dispatched in the current window before the pool was retired.
    pending_arrivals: Vec<Arrival>,
}

struct PoolState {
    id: String,
    virtual_pool_id: String,
    region: String,
    model: String,
    engine: PoolEngineConfig,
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
    has_arrivals: bool,
}

impl PoolState {
    fn max_concurrency(&self) -> u64 {
        self.max_concurrency_override
            .unwrap_or_else(|| self.engine.max_concurrency())
    }

    fn is_routable(&self) -> bool {
        self.status == PoolStatus::Healthy && self.ready_at_ms.is_none()
    }

    fn meta_snapshot(&self) -> PoolMetaSnapshot {
        PoolMetaSnapshot {
            pool_id: self.id.clone(),
            virtual_pool_id: self.virtual_pool_id.clone(),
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
    virtual_pool_id: String,
    matched_rule_id: Option<String>,
    spilled_over: bool,
    pool_region: String,
    pool_generation: u64,
    egress_bytes: u64,
    first_token_at_ms: Option<f64>,
    pool_finished_at_ms: Option<f64>,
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
    arrivals_done: bool,
    last_trace_arrival_ms: Option<f64>,
    in_flight: HashMap<Uuid, ActiveRequest>,
    returning: HashMap<u64, ActiveRequest>,
    records: Vec<RequestRecord>,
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
        if !(cfg.sync_interval_ms.is_finite() && cfg.sync_interval_ms > 0.0) {
            bail!(
                "sync_interval_ms must be positive, got {}",
                cfg.sync_interval_ms
            );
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
        let horizon_ms = explicit_horizon_ms.or(derived_horizon).unwrap_or(1.0);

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
            arrivals_done: false,
            last_trace_arrival_ms: None,
            in_flight: HashMap::new(),
            returning: HashMap::new(),
            records: Vec::new(),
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
                            "virtual_pool_id": p.virtual_pool_id,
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
            if !sim.sessions[idx].turns.is_empty() {
                let at = sim.sessions[idx].start_ms;
                sim.schedule(
                    at,
                    EventKind::SessionTurn {
                        session_idx: idx,
                        turn_idx: 0,
                    },
                );
            }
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
        let runtime_id = self.next_runtime_id;
        self.next_runtime_id += 1;
        let virtual_pool_id = cfg.effective_virtual_pool_id().to_owned();
        let desc = FleetPoolDescriptor {
            pool_id: cfg.id.clone(),
            virtual_pool_id: virtual_pool_id.clone(),
            region: cfg.region.clone(),
            model: cfg.model.clone(),
        };
        self.router.register_pool(&desc)?;

        let generation = 1u64;
        let capture = self.pool_capture_config(cfg.relay_report_window_ms);
        let replay = PoolReplay::spawn(
            cfg.id.clone(),
            generation,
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
            virtual_pool_id: virtual_pool_id.clone(),
            region: cfg.region.clone(),
            model: cfg.model.clone(),
            engine: cfg.engine.clone(),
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
            has_arrivals: false,
        };
        self.pool_peaks.entry(cfg.id.clone()).or_insert(0);
        self.pool_records.push(PoolGenerationRecord {
            pool_id: cfg.id.clone(),
            virtual_pool_id: Some(virtual_pool_id),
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

    fn emit_record(&mut self, rec: RequestRecord) -> Result<()> {
        self.completed_count += 1;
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
                    end_ms: sim_now,
                    completion_status: "completed",
                }],
                sample_interval_ms: interval_ms,
                profile_start_ms: Some(0.0),
                pool_id: meta.pool_id.clone(),
                virtual_pool_id: meta.virtual_pool_id.clone(),
                region: meta.region.clone(),
                hardware: meta.hardware.clone(),
                mode: meta.mode.clone(),
                requests: Vec::new(),
                samples: Vec::new(),
                lifecycle: Vec::new(),
            });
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
        virtual_pool_id: Option<String>,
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
            virtual_pool_id,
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
        let virtual_pool_id = pool_id
            .as_deref()
            .and_then(|id| self.pools.get(id))
            .map(|p| p.virtual_pool_id.clone());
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
            virtual_pool_id,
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

    fn execute_loop(&mut self) -> Result<f64> {
        let wall_start = Instant::now();
        let quantum = self.cfg.sync_interval_ms.max(0.1);
        let mut window_end = quantum;

        loop {
            loop {
                let next_q = self.queue.peek().map(|ev| ev.at_ms);
                let next_t = self
                    .trace_requests
                    .front()
                    .map(|r| r.arrival_ms)
                    .filter(|&t| self.explicit_horizon_ms.is_none_or(|h| t <= h));
                match (next_q, next_t) {
                    (Some(qt), Some(tt)) if qt < window_end && qt <= tt => {
                        let ev = self.queue.pop().unwrap();
                        self.now_ms = ev.at_ms;
                        self.handle(ev.kind)?;
                    }
                    (_, Some(tt)) if tt < window_end => {
                        let req = self.trace_requests.pop_front().unwrap();
                        self.now_ms = req.arrival_ms;
                        self.last_trace_arrival_ms = Some(req.arrival_ms);
                        self.on_trace_request(req)?;
                    }
                    (Some(qt), _) if qt < window_end => {
                        let ev = self.queue.pop().unwrap();
                        self.now_ms = ev.at_ms;
                        self.handle(ev.kind)?;
                    }
                    _ => break,
                }
            }

            if !self.arrivals_done {
                let more_trace = self
                    .trace_requests
                    .front()
                    .map(|r| r.arrival_ms)
                    .is_some_and(|t| self.explicit_horizon_ms.is_none_or(|h| t <= h));
                if !more_trace {
                    self.arrivals_done = true;
                    if !self.horizon_ms.is_finite() {
                        self.horizon_ms = self
                            .explicit_horizon_ms
                            .unwrap_or_else(|| self.last_trace_arrival_ms.map_or(1.0, |t| t + 1.0));
                    }
                }
            }

            self.advance_pools(window_end)?;
            self.now_ms = window_end;

            let hard_stop = if self.horizon_ms.is_finite() {
                self.horizon_ms + self.cfg.drain_limit_ms
            } else {
                f64::INFINITY
            };
            let draining = self.arrivals_done && self.now_ms >= self.horizon_ms;
            if draining && self.in_flight.is_empty() && self.returning.is_empty() {
                break;
            }
            if self.now_ms >= hard_stop {
                break;
            }

            window_end = self.next_window_end(window_end, quantum, hard_stop)?;
        }

        // Snapshot peak concurrency for every pool before draining/finishing.
        for (id, pool) in &self.pools {
            let entry = self.pool_peaks.entry(id.clone()).or_insert(0);
            *entry = (*entry).max(pool.peak_in_flight);
        }

        let mut harvested: Vec<(PoolMetaSnapshot, PoolReplayArtifacts)> = Vec::new();
        for (_, pool) in mem::take(&mut self.pools) {
            let meta = pool.meta_snapshot();
            let (tail, artifacts) = pool.replay.finish()?;
            self.emit_samples(&meta, tail.samples)?;
            harvested.push((meta, artifacts));
        }
        for drain in mem::take(&mut self.draining) {
            let (tail, artifacts) = drain.replay.finish()?;
            self.emit_samples(&drain.meta, tail.samples)?;
            harvested.push((drain.meta, artifacts));
        }
        self.merge_pool_artifacts(harvested);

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
            trace_summary: self.trace_summary,
            telemetry,
        })
    }

    fn merge_pool_artifacts(&mut self, harvested: Vec<(PoolMetaSnapshot, PoolReplayArtifacts)>) {
        let interval_ms = self.capture_cfg.sample_interval_ms.max(10.0);
        let sim_end_ms = self.now_ms;

        let mut per_req_lookup: HashMap<String, (usize, Option<usize>)> = HashMap::new();
        for (_, artifacts) in &harvested {
            for pr in &artifacts.per_request {
                if let Some(req_id) = &pr.request_id {
                    let worker = pr.decode_worker_idx.or(pr.prefill_worker_idx);
                    per_req_lookup.insert(req_id.clone(), (pr.reused_input_tokens, worker));
                }
            }
        }
        if !per_req_lookup.is_empty() {
            for rec in self.records.iter_mut() {
                if let Some(req_id) = &rec.request_id
                    && let Some(&(reused, worker_id)) = per_req_lookup.get(req_id)
                {
                    rec.reused_input_tokens = Some(reused);
                    rec.worker_id = worker_id;
                }
            }
        }

        let Some(tel) = &mut self.telemetry else {
            return;
        };
        for (meta, artifacts) in harvested {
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
                            end_ms: sim_end_ms,
                            completion_status: "completed",
                        }],
                        sample_interval_ms: interval_ms,
                        profile_start_ms: Some(0.0),
                        pool_id: meta.pool_id.clone(),
                        virtual_pool_id: meta.virtual_pool_id.clone(),
                        region: meta.region.clone(),
                        hardware: meta.hardware.clone(),
                        mode: meta.mode.clone(),
                        requests: Vec::new(),
                        samples: Vec::new(),
                        lifecycle: Vec::new(),
                    });
                if let Some(boundary) = entry.phase_boundaries.first_mut() {
                    boundary.end_ms = boundary.end_ms.max(sim_end_ms);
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

    fn next_window_end(&mut self, now_ms: f64, quantum: f64, hard_stop: f64) -> Result<f64> {
        let any_active = self.pools.values().any(|p| p.in_flight > 0)
            || self.draining.iter().any(|d| d.in_flight > 0);
        if any_active {
            return Ok((now_ms + quantum).min(hard_stop));
        }
        let next_q = self.queue.peek().map(|ev| ev.at_ms);
        let next_t = self
            .trace_requests
            .front()
            .map(|r| r.arrival_ms)
            .filter(|&t| self.explicit_horizon_ms.is_none_or(|h| t <= h));
        let earliest = match (next_q, next_t) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Ok(match earliest {
            Some(at_ms) if at_ms > now_ms + quantum => (at_ms + quantum).min(hard_stop),
            _ => (now_ms + quantum).min(hard_stop),
        })
    }

    fn advance_pools(&mut self, until_ms: f64) -> Result<()> {
        let mut active_ids = Vec::new();
        for (id, pool) in &mut self.pools {
            // A down pool's replay has been told to finish; it is collected on
            // restore or at the end of the run and must not be advanced.
            if pool.status == PoolStatus::Down {
                continue;
            }
            let arrivals = mem::take(&mut pool.pending_arrivals);
            if !arrivals.is_empty() {
                pool.has_arrivals = true;
            }
            if pool.has_arrivals {
                pool.replay.advance(until_ms, arrivals)?;
                active_ids.push(id.clone());
            }
        }

        let mut active_draining = Vec::new();
        for (idx, drain) in self.draining.iter_mut().enumerate() {
            if drain.has_arrivals && drain.in_flight > 0 {
                let arrivals = mem::take(&mut drain.pending_arrivals);
                drain.replay.advance(until_ms, arrivals)?;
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
                virtual_pool_id: self.draining[idx].meta.virtual_pool_id.clone(),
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
        for drain in mem::take(&mut self.draining) {
            if drain.in_flight == 0 {
                let pool_id = drain.meta.pool_id.clone();
                let generation = drain.meta.generation;
                if let Some(rec) = self
                    .pool_records
                    .iter_mut()
                    .find(|r| r.pool_id == pool_id && r.generation == generation)
                {
                    rec.retired_ms = Some(until_ms);
                }
                let (tail, artifacts) = drain.replay.finish()?;
                self.emit_samples(&drain.meta, tail.samples)?;
                finished_artifacts.push((drain.meta, artifacts));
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
                    let req_id = req.request_id.clone();
                    let sess_id = req.session_id.clone();
                    let vpool = req.virtual_pool_id.clone();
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
                        Some(vpool),
                        Some(pool_gen),
                        None,
                    )?;
                }
            }
            PoolEventKind::Finished {
                status,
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
                    Some(req.virtual_pool_id.clone()),
                    Some(req.pool_generation),
                    Some(status),
                )?;
                let resp_bytes =
                    (req.output_tokens as u64) * BYTES_PER_TOKEN + RESPONSE_HEADER_BYTES;
                let tx = self.net.transmit(
                    &req.pool_region,
                    &req.client_region,
                    event.at_ms,
                    resp_bytes,
                    &mut self.rng,
                );
                if req.pool_region != req.client_region {
                    req.egress_bytes += resp_bytes;
                    self.total_egress_bytes += resp_bytes;
                    self.total_egress_cost += tx.cost_usd;
                }
                if tx.dropped {
                    req.status = 504;
                    req.error = Some("response dropped on inter-region link".into());
                }
                let arrives_at = event.at_ms + tx.delay_ms;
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
            EventKind::RelayTick { pool_id } => self.on_relay_tick(&pool_id),
            EventKind::RelayDeliver {
                target_region,
                pool_id,
                load,
            } => {
                self.router
                    .on_load_report(&target_region, &pool_id, load, self.now_ms);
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
            EventKind::ScheduledEnd { idx } => self.on_scheduled_end(idx)?,
        }
        Ok(())
    }

    fn on_session_turn(&mut self, session_idx: usize, turn_idx: usize) -> Result<()> {
        if self.now_ms > self.horizon_ms {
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
                virtual_pool_id: &p.virtual_pool_id,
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
            self.emit_record(RequestRecord {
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
                virtual_pool_id: None,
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
            })?;
            self.push_lifecycle_event(
                sent_at_ms,
                "causal_terminal",
                uuid,
                request_id,
                session_id,
                None,
                None,
                None,
                Some(ReplayTerminalStatus::Rejected),
            )?;
            return Ok(());
        };

        let pool_id = decision.pool_id;
        let Some(pool_snapshot) = self.pools.get(&pool_id) else {
            return Ok(());
        };
        let pool_region = pool_snapshot.region.clone();
        let virtual_pool_id = pool_snapshot.virtual_pool_id.clone();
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
        if client_region != pool_region {
            egress_bytes = req_bytes;
            self.total_egress_bytes += req_bytes;
            self.total_egress_cost += tx.cost_usd;
        }
        if tx.dropped {
            let meets_sla = sla_tier
                .as_deref()
                .and_then(|t| self.sla_by_tier.contains_key(t).then_some(false));
            self.emit_record(RequestRecord {
                request_id: Some(request_id.clone()),
                stream_id,
                tenant_id,
                app_id,
                client_region,
                model,
                session_id: session_id.clone(),
                sla_tier,
                ok: false,
                status_code: Some(504),
                pool_id: Some(pool_id.clone()),
                virtual_pool_id: Some(virtual_pool_id.clone()),
                pool_region: Some(pool_region),
                matched_rule_id,
                spilled_over: spilled_over.then_some(true),
                sent_at_ms,
                first_token_at_ms: None,
                completed_at_ms: Some(dispatched_ms + tx.delay_ms),
                ttft_ms: None,
                itl_ms: None,
                tpot_ms: None,
                e2e_ms: None,
                meets_sla,
                input_tokens,
                output_tokens,
                reused_input_tokens: None,
                worker_id: None,
                egress_bytes,
                error: Some("request dropped on inter-region link".into()),
            })?;
            self.push_lifecycle_event(
                dispatched_ms + tx.delay_ms,
                "causal_terminal",
                uuid,
                request_id,
                session_id,
                Some(pool_id),
                Some(virtual_pool_id),
                Some(pool_generation),
                Some(ReplayTerminalStatus::Failed),
            )?;
            return Ok(());
        }

        let pool_arrival_ms = dispatched_ms + tx.delay_ms;
        let block_tokens = trace_block_size
            .filter(|&v| v > 0)
            .unwrap_or(self.cfg.prefix_block_tokens);
        let tokens = prompt_tokens(prefix_hashes, input_tokens, block_tokens, req_num);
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
            Some(virtual_pool_id.clone()),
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
                virtual_pool_id,
                matched_rule_id,
                spilled_over,
                pool_region,
                pool_generation,
                egress_bytes,
                first_token_at_ms: None,
                pool_finished_at_ms: None,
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

        let matching_vpool = |vpool: &str| -> Vec<&PoolState> {
            all_routable
                .iter()
                .copied()
                .filter(|p| p.virtual_pool_id == vpool || p.id == vpool)
                .collect()
        };

        let primary = matching_vpool(&matched.target_virtual_pool);
        let primary_has_headroom = primary.iter().any(|p| p.in_flight < p.max_concurrency());

        if !primary.is_empty()
            && (primary_has_headroom || matched.spillover_virtual_pools.is_empty())
        {
            return (
                primary.into_iter().map(|p| p.id.clone()).collect(),
                matched.matched_rule_id,
                false,
            );
        }

        for spill_vp in &matched.spillover_virtual_pools {
            let spill = matching_vpool(spill_vp);
            if spill.iter().any(|p| p.in_flight < p.max_concurrency()) {
                return (
                    spill.into_iter().map(|p| p.id.clone()).collect(),
                    matched.matched_rule_id,
                    true,
                );
            }
        }

        if !primary.is_empty() {
            return (
                primary.into_iter().map(|p| p.id.clone()).collect(),
                matched.matched_rule_id,
                false,
            );
        }
        for spill_vp in &matched.spillover_virtual_pools {
            let spill = matching_vpool(spill_vp);
            if !spill.is_empty() {
                return (
                    spill.into_iter().map(|p| p.id.clone()).collect(),
                    matched.matched_rule_id,
                    true,
                );
            }
        }

        (Vec::new(), matched.matched_rule_id, false)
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
        let resp_first_token_net = self.net.one_way_ms(&req.pool_region, &req.client_region);
        let ttft_ms =
            req.affinity_overhead_ms + req.net_req_ms + pool_ttft_ms + resp_first_token_net;
        let e2e_ms = self.now_ms - req.sent_at_ms;
        let itl_ms = if req.output_tokens > 1 {
            Some(((pool_e2e_ms - pool_ttft_ms).max(0.0)) / ((req.output_tokens - 1) as f64))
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
            Some(req.virtual_pool_id.clone()),
            Some(req.pool_generation),
            Some(if ok {
                ReplayTerminalStatus::Completed
            } else if status == 429 {
                ReplayTerminalStatus::Rejected
            } else {
                ReplayTerminalStatus::Failed
            }),
        )?;

        self.emit_record(RequestRecord {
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
            virtual_pool_id: Some(req.virtual_pool_id),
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
        })?;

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
                }
            }
        }
        Ok(())
    }

    fn on_relay_tick(&mut self, pool_id: &str) {
        if self.horizon_ms.is_finite() && self.now_ms > self.horizon_ms + self.cfg.drain_limit_ms {
            return;
        }
        let Some(p) = self.pools.get(pool_id) else {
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

        match ev.event_type.as_str() {
            "pool_down" | "pool_outage" => {
                if let Some(id) = ev.pool_id.as_deref() {
                    let old_gen = self.pools.get(id).map(|p| p.generation);
                    if let Some(p) = self.pools.get_mut(id) {
                        p.status = PoolStatus::Down;
                        p.replay.retire();
                    }
                    self.router.on_pool_retired(id);
                    if let Some(g) = old_gen
                        && let Some(rec) = self
                            .pool_records
                            .iter_mut()
                            .find(|r| r.pool_id == id && r.generation == g)
                    {
                        rec.retired_ms = Some(self.now_ms);
                    }
                    self.fail_pool_in_flight(id, "pool outage during in-flight generation")?;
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
                    p.replay.set_workers(&p.engine);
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
                    if self.pools.contains_key(&pool_id) {
                        self.retire_pool(&pool_id, ev.graceful.unwrap_or(true))?;
                    }
                    self.spawn_pool(&pool_cfg, self.now_ms, true)?;
                    self.record_executed(
                        "pool_add",
                        format!(
                            "pool {pool_id} added (virtual={}, hw={}, gpus={})",
                            pool_cfg.effective_virtual_pool_id(),
                            pool_cfg.engine.hardware,
                            pool_cfg.engine.total_gpus()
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
            self.schedule(self.now_ms + dur, EventKind::ScheduledEnd { idx });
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
                    "virtual_pool_id": p.virtual_pool_id,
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
            let target_ids: HashMap<String, PoolConfig> = target_pools
                .into_iter()
                .map(|p| (p.id.clone(), p))
                .collect();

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
                if let Some(existing) = self.pools.get(&target.id) {
                    let same_topology = existing.status == PoolStatus::Healthy
                        && existing.region == target.region
                        && existing.model == target.model
                        && existing.virtual_pool_id == target.effective_virtual_pool_id()
                        && existing.engine.hardware == target.engine.hardware
                        && existing.engine.mode == target.engine.mode
                        && existing.engine.backend == target.engine.backend
                        && existing.engine.max_sequences == target.engine.max_sequences
                        && existing.engine.max_batched_tokens == target.engine.max_batched_tokens
                        && existing.engine.kv_cache.num_gpu_blocks
                            == target.engine.kv_cache.num_gpu_blocks;
                    if same_topology {
                        if existing.engine.decode_workers() != target.engine.decode_workers()
                            || existing.engine.prefill_workers() != target.engine.prefill_workers()
                        {
                            let p = self.pools.get_mut(&target.id).unwrap();
                            p.engine = target.engine.clone();
                            p.max_concurrency_override = target.max_concurrency;
                            p.kv_total_blocks = p.engine.total_kv_blocks();
                            p.replay.set_workers(&p.engine);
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
                    "virtual_pool_id": p.virtual_pool_id,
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
        pool.status = PoolStatus::Retired;
        self.router.on_pool_retired(pool_id);

        if graceful {
            let meta = pool.meta_snapshot();
            if let Some(rec) = self
                .pool_records
                .iter_mut()
                .find(|r| r.pool_id == pool.id && r.generation == pool.generation)
            {
                rec.draining_ms = Some(self.now_ms);
            }
            if pool.in_flight > 0 {
                self.draining.push(DrainingGeneration {
                    meta,
                    replay: pool.replay,
                    in_flight: pool.in_flight,
                    has_arrivals: pool.has_arrivals || !pool.pending_arrivals.is_empty(),
                    pending_arrivals: pool.pending_arrivals,
                });
            } else {
                if let Some(rec) = self
                    .pool_records
                    .iter_mut()
                    .find(|r| r.pool_id == pool.id && r.generation == pool.generation)
                {
                    rec.retired_ms = Some(self.now_ms);
                }
                let (tail, artifacts) = pool.replay.finish()?;
                self.emit_samples(&meta, tail.samples)?;
                self.merge_pool_artifacts(vec![(meta, artifacts)]);
            }
        } else {
            let meta = pool.meta_snapshot();
            pool.replay.retire();
            if let Some(rec) = self
                .pool_records
                .iter_mut()
                .find(|r| r.pool_id == pool.id && r.generation == pool.generation)
            {
                rec.retired_ms = Some(self.now_ms);
            }
            self.fail_pool_in_flight(pool_id, "pool retired ungracefully")?;
            let (tail, artifacts) = pool.replay.finish()?;
            self.emit_samples(&meta, tail.samples)?;
            self.merge_pool_artifacts(vec![(meta, artifacts)]);
        }
        Ok(())
    }

    fn on_scheduled_end(&mut self, idx: usize) -> Result<()> {
        let ev = self.events[idx].clone();
        match ev.event_type.as_str() {
            "pool_down" | "pool_outage" => {
                if let Some(id) = ev.pool_id.as_deref() {
                    self.restart_pool(id, true)?;
                }
            }
            "link_degrade" => {
                if let (Some(a), Some(b)) = (ev.from_region.as_deref(), ev.to_region.as_deref()) {
                    self.net.restore(a, b);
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

    fn restart_pool(&mut self, pool_id: &str, from_outage: bool) -> Result<()> {
        let Some(p) = self.pools.get(pool_id) else {
            return Ok(());
        };
        let old_gen = p.generation;
        let new_gen = old_gen + 1;
        let engine = p.engine.clone();
        let relay_window_ms = p.relay_window_ms;
        let region = p.region.clone();
        let virtual_pool_id = p.virtual_pool_id.clone();
        let old_meta = p.meta_snapshot();
        let startup = engine.startup_delay_ms.max(0.0);
        let capture = self.pool_capture_config(relay_window_ms);
        let fresh = PoolReplay::spawn(
            pool_id.to_owned(),
            new_gen,
            &engine,
            capture,
            self.pool_runner.clone(),
        )?;

        let old_replay = {
            let p = self.pools.get_mut(pool_id).unwrap();
            p.status = PoolStatus::Healthy;
            p.ready_at_ms = (startup > 0.0).then_some(self.now_ms + startup);
            p.generation = new_gen;
            p.in_flight = 0;
            p.generating = 0;
            p.kv_active_blocks = 0;
            p.kv_total_blocks = engine.total_kv_blocks();
            p.pending_arrivals.clear();
            p.has_arrivals = false;
            mem::replace(&mut p.replay, fresh)
        };
        let (tail, artifacts) = old_replay.finish()?;
        self.emit_samples(&old_meta, tail.samples)?;
        self.merge_pool_artifacts(vec![(old_meta, artifacts)]);
        self.fail_pool_in_flight(pool_id, "pool restarted during in-flight generation")?;

        if let Some(rec) = self
            .pool_records
            .iter_mut()
            .find(|r| r.pool_id == pool_id && r.generation == old_gen)
            && rec.retired_ms.is_none()
        {
            rec.retired_ms = Some(self.now_ms);
        }
        self.pool_records.push(PoolGenerationRecord {
            pool_id: pool_id.to_owned(),
            virtual_pool_id: Some(virtual_pool_id),
            region: Some(region),
            hardware: Some(engine.hardware.clone()),
            mode: Some(engine.mode_name().to_owned()),
            total_gpus: Some(engine.total_gpus()),
            generation: new_gen,
            started_ms: self.now_ms,
            joined_ms: self.now_ms + startup,
            draining_ms: None,
            retired_ms: None,
            requests: 0,
        });
        if startup > 0.0 {
            self.schedule(
                self.now_ms + startup,
                EventKind::PoolReady {
                    pool_id: pool_id.to_owned(),
                    generation: new_gen,
                },
            );
        }
        self.record_executed(
            if from_outage {
                "pool_up"
            } else {
                "pool_restart"
            },
            format!("pool {pool_id} now generation {new_gen}"),
        );
        Ok(())
    }

    fn fail_pool_in_flight(&mut self, pool_id: &str, reason: &str) -> Result<()> {
        let victims: Vec<Uuid> = self
            .in_flight
            .iter()
            .filter(|(_, r)| r.pool_id == pool_id)
            .map(|(&uuid, _)| uuid)
            .collect();
        for uuid in victims {
            if let Some(req) = self.in_flight.remove(&uuid) {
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
                    Some(req.virtual_pool_id.clone()),
                    Some(req.pool_generation),
                    Some(ReplayTerminalStatus::Failed),
                )?;
                self.emit_record(RequestRecord {
                    request_id: Some(req.request_id),
                    stream_id: req.stream_id,
                    tenant_id: req.tenant_id,
                    app_id: req.app_id,
                    client_region: req.client_region,
                    model: req.model,
                    session_id: req.session_id,
                    sla_tier: req.sla_tier,
                    ok: false,
                    status_code: Some(503),
                    pool_id: Some(req.pool_id),
                    virtual_pool_id: Some(req.virtual_pool_id),
                    pool_region: Some(req.pool_region),
                    matched_rule_id: req.matched_rule_id,
                    spilled_over: req.spilled_over.then_some(true),
                    sent_at_ms: req.sent_at_ms,
                    first_token_at_ms: req.first_token_at_ms,
                    completed_at_ms: Some(self.now_ms),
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
                })?;
            }
        }
        if let Some(p) = self.pools.get_mut(pool_id) {
            p.in_flight = 0;
            p.generating = 0;
            p.pending_arrivals.clear();
        }
        Ok(())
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

/// Prompt tokens for a request: `block_tokens` tokens per entry of
/// `prefix_hashes` (matching AISim trace replay `input_sequence_hashes` +
/// `trace_block_size` semantics without a global hash interner map), then
/// deterministic tokens unique to `req_id` for any uncovered tail.
pub(crate) fn prompt_tokens(
    prefix_hashes: &[u64],
    input_tokens: usize,
    block_tokens: usize,
    req_id: u64,
) -> Vec<u32> {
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
            tokens.push((hash as u32) ^ ((hash >> 32) as u32));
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
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_prefix_hashes_give_shared_tokens() {
        let a = prompt_tokens(&[7, 8], 200, 64, 1);
        let b = prompt_tokens(&[7, 9], 200, 64, 2);
        assert_eq!(a.len(), 200);
        assert_eq!(a[..64], b[..64]);
        assert_ne!(a[64..128], b[64..128]);
        assert_ne!(a[128..], b[128..]);
        assert_eq!(prompt_tokens(&[7, 8], 100, 64, 1), a[..100]);
    }

    #[test]
    fn high_64bit_prefix_hashes_stay_distinct() {
        let h1 = 0x1111_0000_0000_0001u64;
        let h2 = 0x2222_0000_0000_0001u64;
        let a = prompt_tokens(&[h1], 64, 64, 1);
        let b = prompt_tokens(&[h2], 64, 64, 2);
        assert_ne!(a, b);
    }
}
