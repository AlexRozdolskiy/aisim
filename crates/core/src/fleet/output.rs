// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fleet simulation output, written as JSON.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::fleet::telemetry::FleetTelemetryCapture;
use crate::fleet::trace::TracePlaybackSummary;

#[derive(Debug, Clone, Serialize)]
pub struct RequestRecord {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    pub stream_id: String,
    pub tenant_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    pub client_region: String,
    pub model: String,
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sla_tier: Option<String>,
    pub ok: bool,
    pub status_code: Option<u16>,
    pub pool_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub virtual_pool_id: Option<String>,
    pub pool_region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_rule_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spilled_over: Option<bool>,
    /// Virtual time the client sent the request.
    pub sent_at_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_token_at_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub itl_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tpot_ms: Option<f64>,
    pub e2e_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meets_sla: Option<bool>,
    pub input_tokens: usize,
    pub output_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reused_input_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worker_id: Option<usize>,
    pub egress_bytes: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EventExecutionRecord {
    pub at_ms: f64,
    #[serde(rename = "type")]
    pub event_type: String,
    pub status: String,
    pub reason: Option<String>,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct RegionStats {
    pub affinity_hits: u64,
    pub affinity_misses: u64,
    pub affinity_creates: u64,
    pub affinity_moves: u64,
    pub affinity_refreshes: u64,
    pub affinity_conflicts: u64,
    pub affinity_failures: u64,
    pub affinity_timeouts: u64,
    pub affinity_skipped: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub per_replica_requests: Vec<u64>,
}

/// One replay of one pool: from spawn until it is retired, or the end.
#[derive(Debug, Clone, Serialize)]
pub struct PoolGenerationRecord {
    pub pool_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub virtual_pool_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_gpus: Option<usize>,
    pub generation: u64,
    pub started_ms: f64,
    /// When the router could first select it.
    pub joined_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draining_ms: Option<f64>,
    pub retired_ms: Option<f64>,
    pub requests: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FleetSimOutput {
    pub records: Vec<RequestRecord>,
    pub router_stats_by_region: BTreeMap<String, RegionStats>,
    pub events: Vec<EventExecutionRecord>,
    pub pool_peaks: BTreeMap<String, u64>,
    pub pool_generations: Vec<PoolGenerationRecord>,
    pub total_egress_gb: f64,
    pub estimated_egress_cost_usd: f64,
    pub simulated_wall_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_summary: Option<TracePlaybackSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<FleetTelemetryCapture>,
}
