// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fleet simulation input configuration, read as JSON.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::fleet::engine::PoolEngineConfig;

#[derive(Debug, Clone, Deserialize)]
pub struct FleetSimConfig {
    /// Simulation arrival horizon in milliseconds. When `0.0` (or omitted) and
    /// open-loop trace requests are supplied, the horizon is derived from the
    /// last request arrival.
    #[serde(default)]
    pub duration_ms: f64,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub regions: Vec<String>,
    #[serde(default)]
    pub links: Vec<LinkConfig>,
    #[serde(default = "default_rtt")]
    pub default_rtt_ms: f64,
    #[serde(default = "default_bw")]
    pub default_bandwidth_gbps: f64,
    pub pools: Vec<PoolConfig>,
    #[serde(default = "default_replicas")]
    pub ingress_replicas_per_region: usize,
    #[serde(default)]
    pub routing: RoutingConfig,
    /// Optional arrival-time routing policy document interpreted by the
    /// plugged-in [`crate::fleet::FleetRoutingPolicy`] adapter.
    #[serde(default)]
    pub routing_policy: Option<Value>,
    /// Closed-loop multi-turn sessions.
    #[serde(default)]
    pub sessions: Vec<SessionConfig>,
    /// Inline open-loop trace requests scheduled at their arrival timestamps.
    #[serde(default)]
    pub requests: Vec<TraceRequestConfig>,
    /// Optional external real trace file (JSONL/Mooncake) loaded as
    /// open-loop trace requests.
    #[serde(default)]
    pub trace: Option<TraceSourceConfig>,
    /// Optional per-tier SLA targets used for goodrate / SLA evaluation.
    #[serde(default)]
    pub sla_tiers: Vec<SlaTierConfig>,
    /// Optional default SLA tier when a request carries no `sla_tier`.
    #[serde(default)]
    pub default_sla_tier: Option<String>,
    /// Scheduled perturbations, pool lifecycle actions, routing updates, and
    /// annotated agent plan changes.
    #[serde(default)]
    pub events: Vec<ScheduledEvent>,
    /// AISim-equivalent telemetry and event capture settings.
    #[serde(default)]
    pub capture: EventCaptureConfig,
    /// Tokens synthesized per entry of [`TurnConfig::prefix_hashes`] or
    /// [`TraceRequestConfig::prefix_hashes`].
    #[serde(default = "default_prefix_block_tokens")]
    pub prefix_block_tokens: usize,
    /// Lockstep quantum: pools advance together in windows of this length,
    /// and the router sees a pool's completions at the end of the window
    /// they fall in.
    #[serde(default = "default_sync_interval")]
    pub sync_interval_ms: f64,
    /// How long past `duration_ms` in-flight requests may run before the
    /// simulation stops and records them as incomplete.
    #[serde(default = "default_drain_limit")]
    pub drain_limit_ms: f64,
}

fn default_seed() -> u64 {
    42
}
fn default_rtt() -> f64 {
    60.0
}
fn default_bw() -> f64 {
    10.0
}
fn default_replicas() -> usize {
    1
}
fn default_prefix_block_tokens() -> usize {
    64
}
fn default_sync_interval() -> f64 {
    5.0
}
fn default_drain_limit() -> f64 {
    600_000.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct LinkConfig {
    pub from_region: String,
    pub to_region: String,
    pub rtt_ms: f64,
    #[serde(default)]
    pub jitter_ms: f64,
    #[serde(default = "default_bw")]
    pub bandwidth_gbps: f64,
    #[serde(default)]
    pub per_conn_mbps: Option<f64>,
    #[serde(default)]
    pub loss_rate: f64,
    #[serde(default)]
    pub egress_cost_per_gb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolConfig {
    pub id: String,
    /// Optional logical virtual pool targeted by [`crate::fleet::FleetRoutingPolicy`].
    /// Defaults to `id` when omitted.
    #[serde(default)]
    pub virtual_pool_id: Option<String>,
    pub region: String,
    pub model: String,
    #[serde(default)]
    pub engine: PoolEngineConfig,
    /// Capacity the pool's Relay reports; defaults to
    /// `max_sequences * replicas`.
    #[serde(default)]
    pub max_concurrency: Option<u64>,
    #[serde(default = "default_relay_window")]
    pub relay_report_window_ms: u64,
}

impl PoolConfig {
    pub fn effective_virtual_pool_id(&self) -> &str {
        self.virtual_pool_id.as_deref().unwrap_or(&self.id)
    }
}

fn default_relay_window() -> u64 {
    1000
}

#[derive(Debug, Clone, Deserialize)]
pub struct RoutingConfig {
    #[serde(default = "default_routing_policy")]
    pub policy: String,
    /// Local pool router mode (`"kv_router"` for KV-aware routing when a
    /// Dynamo local router adapter is plugged in, or `"round_robin"`).
    #[serde(default = "default_local_router")]
    pub local_router: String,
    #[serde(default = "default_headroom")]
    pub headroom_factor: f64,
    #[serde(default = "default_idle_ttl")]
    pub idle_ttl_sec: u64,
    #[serde(default)]
    pub cache_ttl_sec: Option<u64>,
    #[serde(default = "default_cache_cap")]
    pub cache_capacity: usize,
    #[serde(default = "default_breaker_failures")]
    pub breaker_failures: u32,
    #[serde(default = "default_breaker_cooldown")]
    pub breaker_cooldown_ms: u64,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default)]
    pub affinity_store: AffinityStoreConfig,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            policy: default_routing_policy(),
            local_router: default_local_router(),
            headroom_factor: default_headroom(),
            idle_ttl_sec: default_idle_ttl(),
            cache_ttl_sec: None,
            cache_capacity: default_cache_cap(),
            breaker_failures: default_breaker_failures(),
            breaker_cooldown_ms: default_breaker_cooldown(),
            timeout_ms: default_timeout_ms(),
            affinity_store: AffinityStoreConfig::default(),
        }
    }
}

fn default_routing_policy() -> String {
    "least_in_flight".into()
}
fn default_local_router() -> String {
    "kv_router".into()
}
fn default_headroom() -> f64 {
    2.0
}
fn default_idle_ttl() -> u64 {
    300
}
fn default_cache_cap() -> usize {
    100_000
}
fn default_breaker_failures() -> u32 {
    5
}
fn default_breaker_cooldown() -> u64 {
    5000
}
fn default_timeout_ms() -> u64 {
    20
}

#[derive(Debug, Clone, Deserialize)]
pub struct AffinityStoreConfig {
    /// `memory`, `dynamodb`, or `dynamodb_mrec` (eventually consistent).
    #[serde(default = "default_store_kind")]
    pub kind: String,
    #[serde(default = "default_read_lat")]
    pub read_latency_ms: f64,
    #[serde(default = "default_write_lat")]
    pub write_latency_ms: f64,
    #[serde(default)]
    pub mrec_replication_lag_ms: f64,
}

fn default_store_kind() -> String {
    "memory".into()
}
fn default_read_lat() -> f64 {
    3.0
}
fn default_write_lat() -> f64 {
    8.0
}

impl Default for AffinityStoreConfig {
    fn default() -> Self {
        Self {
            kind: default_store_kind(),
            read_latency_ms: default_read_lat(),
            write_latency_ms: default_write_lat(),
            mrec_replication_lag_ms: 0.0,
        }
    }
}

/// A closed-loop session: each turn is sent once the previous one completes
/// and its `tool_wait_ms` elapses.
#[derive(Debug, Clone, Deserialize)]
pub struct SessionConfig {
    pub session_id: String,
    pub stream_id: String,
    pub tenant_id: String,
    #[serde(default)]
    pub credential_id: Option<String>,
    pub client_region: String,
    pub start_ms: f64,
    #[serde(default = "default_true")]
    pub use_session_header: bool,
    pub turns: Vec<TurnConfig>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct TurnConfig {
    pub model: String,
    pub input_tokens: usize,
    pub output_tokens: usize,
    /// Prompt block hashes; equal hashes become equal token blocks, so the
    /// pool's KV cache sees the shared prefix.
    #[serde(default)]
    pub prefix_hashes: Vec<u64>,
    #[serde(default)]
    pub tool_wait_ms: f64,
}

/// Supported real-trace input file formats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceFormat {
    #[default]
    Auto,
    Jsonl,
}

/// External trace file loaded for open-loop real trace playback.
#[derive(Debug, Clone, Deserialize)]
pub struct TraceSourceConfig {
    pub path: String,
    #[serde(default)]
    pub format: TraceFormat,
    /// Shift earliest request arrival to `0.0` (before applying `start_offset_ms`).
    #[serde(default = "default_true")]
    pub normalize_timestamps: bool,
    /// Speed multiplier applied to inter-arrival times (`> 1.0` accelerates load).
    #[serde(default = "default_time_scale")]
    pub time_scale: f64,
    /// Constant virtual-time offset added to every arrival after normalization.
    #[serde(default)]
    pub start_offset_ms: f64,
    /// Optional cap on the number of loaded trace requests (earliest `max_requests`).
    #[serde(default)]
    pub max_requests: Option<usize>,
    /// Region assigned to trace rows that omit `region`/`client_region`.
    #[serde(default)]
    pub default_region: Option<String>,
    /// Force every trace row into this client region (overrides row `region`).
    #[serde(default)]
    pub override_region: Option<String>,
    /// Model assigned to trace rows that omit `model`.
    #[serde(default)]
    pub default_model: Option<String>,
    /// Force every trace row to target this model (overrides row `model`).
    #[serde(default)]
    pub override_model: Option<String>,
    #[serde(default = "default_stream_id")]
    pub default_stream_id: String,
    /// Optional block size override when expanding `prefix_hashes`.
    #[serde(default)]
    pub prefix_block_tokens: Option<usize>,
}

fn default_time_scale() -> f64 {
    1.0
}
fn default_stream_id() -> String {
    "trace".into()
}

/// One open-loop request from a real trace (or inline config).
#[derive(Debug, Clone, Deserialize)]
pub struct TraceRequestConfig {
    #[serde(default)]
    pub request_id: String,
    pub arrival_ms: f64,
    pub model: String,
    pub input_tokens: usize,
    pub output_tokens: usize,
    #[serde(default)]
    pub client_region: String,
    #[serde(default = "default_stream_id")]
    pub stream_id: String,
    #[serde(default = "default_tenant_id")]
    pub tenant_id: String,
    #[serde(default)]
    pub credential_id: Option<String>,
    #[serde(default)]
    pub app_id: Option<String>,
    #[serde(default)]
    pub sla_tier: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default = "default_true")]
    pub stream: bool,
    #[serde(default)]
    pub has_session: bool,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub prefix_reuse: Option<f64>,
    #[serde(default)]
    pub prefix_hashes: Vec<u64>,
    /// Optional per-request trace block size (tokens per entry of
    /// `prefix_hashes`), e.g. `trace_block_size` from `dynamo.request.trace.v1`
    /// traces. Falls back to `FleetSimConfig::prefix_block_tokens`.
    #[serde(default)]
    pub trace_block_size: Option<usize>,
    #[serde(default)]
    pub request_params: BTreeMap<String, Value>,
}

fn default_tenant_id() -> String {
    "default".into()
}

/// Per-tier SLA thresholds for goodrate evaluation and dashboard overlays.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlaTierConfig {
    pub tier: String,
    pub max_ttft_ms: f64,
    pub max_tpot_ms: f64,
    #[serde(default = "default_target_goodrate")]
    pub target_goodrate: f64,
}

fn default_target_goodrate() -> f64 {
    0.95
}

/// Controls AISim-equivalent telemetry and event capture.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct EventCaptureConfig {
    /// Emit `telemetry` (`aisimulate.fleet.telemetry.v1` + per-pool
    /// `aisimulate.replay.telemetry.v1`) in [`crate::fleet::FleetSimOutput`].
    pub enabled: bool,
    /// Virtual-time telemetry sampling cadence for every AISim pool replay.
    pub sample_interval_ms: f64,
    /// Capture AISim `PerRequestRecord`s per pool (enables `record_per_request`
    /// on each pool's `Replayer`) and merge KV reuse / worker placement into
    /// fleet `RequestRecord`s.
    pub include_per_request_details: bool,
    /// Record fine-grained per-request `dispatch` / `first_token` /
    /// `causal_terminal` / `quiescent` lifecycle events (AISim lifecycle stream).
    pub include_request_lifecycle: bool,
    /// Include per-pool `aisimulate.replay.telemetry.v1` captures inside
    /// `FleetTelemetryCapture::pool_telemetry`.
    pub include_aisim_pool_captures: bool,
}

impl Default for EventCaptureConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            sample_interval_ms: 1000.0,
            include_per_request_details: true,
            include_request_lifecycle: false,
            include_aisim_pool_captures: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScheduledEvent {
    pub at_ms: f64,
    #[serde(default)]
    pub duration_ms: Option<f64>,
    #[serde(rename = "type")]
    pub event_type: String,
    #[serde(default)]
    pub pool_id: Option<String>,
    #[serde(default)]
    pub replicas: Option<usize>,
    #[serde(default)]
    pub from_region: Option<String>,
    #[serde(default)]
    pub to_region: Option<String>,
    #[serde(default)]
    pub override_rtt_ms: Option<f64>,
    #[serde(default)]
    pub override_bandwidth_gbps: Option<f64>,
    #[serde(default)]
    pub loss_rate: Option<f64>,
    #[serde(default)]
    pub region: Option<String>,
    /// New pool specification for `pool_add`.
    #[serde(default)]
    pub pool: Option<PoolConfig>,
    /// Target fleet pools for `plan_change` / `agent_action`.
    #[serde(default)]
    pub pools: Option<Vec<PoolConfig>>,
    /// New arrival-time routing policy document for `routing_update` / `plan_change` / `agent_action`.
    #[serde(default)]
    pub routing_policy: Option<Value>,
    /// Whether `pool_retire` / `plan_change` drains in-flight requests cleanly
    /// (default `true`) rather than failing them with 503.
    #[serde(default)]
    pub graceful: Option<bool>,
    /// Who initiated this event (e.g., `"planner-agent"`, `"operator"`, `"chaos"`).
    #[serde(default)]
    pub actor: Option<String>,
    /// Optional plan identifier associated with a `plan_change` or `agent_action`.
    #[serde(default)]
    pub plan_id: Option<String>,
    /// Short headline shown on the playback timeline.
    #[serde(default)]
    pub summary: Option<String>,
    /// Concise reason for the event or change.
    #[serde(default)]
    pub reason: Option<String>,
    /// Detailed reasoning captured from an agent trace (`thinking` / `text` / tool rationale).
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Arbitrary structured metadata (scorecard comparison, plan diff, tool trace).
    #[serde(default)]
    pub metadata: Option<Value>,
}
