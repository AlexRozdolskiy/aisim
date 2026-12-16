// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AISim-compatible telemetry and unified event capture for fleet simulations.
//!
//! Captures:
//! - Per-pool AISim [`ReplayTelemetrySnapshot`]s, [`PerRequestRecord`]s,
//!   worker [`LifecycleOperation`]s, and [`PressureRecord`]s in the exact
//!   `aisimulate.replay.telemetry.v1` schema (with null-for-absent-observation
//!   semantics matching [`crate::replay::telemetry`]).
//! - Fleet-level chronological timeline events (pool generations, scaling,
//!   perturbations, routing policy changes, and annotated agent decisions with
//!   reasoning captured from agent traces).
//! - Optional fine-grained per-request lifecycle events (`dispatch`,
//!   `first_token`, `causal_terminal`, `quiescent`).

use std::collections::BTreeMap;

use serde::{Serialize, Serializer};
use serde_json::Value;

use crate::replay::{
    LifecycleOperation, PerRequestRecord, PressureRecord, ReplayTelemetrySnapshot,
    ReplayTerminalStatus,
};

pub const FLEET_TELEMETRY_SCHEMA_VERSION: &str = "aisimulate.fleet.telemetry.v1";
pub const REPLAY_TELEMETRY_SCHEMA_VERSION: &str = "aisimulate.replay.telemetry.v1";
pub const REPLAY_TELEMETRY_CLOCK: &str = "absolute_virtual_ms";
pub const LIFECYCLE_EVENT_SCHEMA_VERSION: &str = "aisimulate.replay.lifecycle.v1";

/// Units contract matching `aisimulate.replay.telemetry.v1`.
#[derive(Debug, Clone, Serialize)]
pub struct TelemetryUnits {
    pub timestamps: &'static str,
    pub durations: &'static str,
    pub traffic_duration: &'static str,
    pub tokens: &'static str,
    pub cache_blocks: &'static str,
    pub cache_bytes: &'static str,
    pub cache_usage: &'static str,
}

impl Default for TelemetryUnits {
    fn default() -> Self {
        Self {
            timestamps: "ms",
            durations: "ms",
            traffic_duration: "s",
            tokens: "tokens",
            cache_blocks: "blocks",
            cache_bytes: "bytes",
            cache_usage: "ratio",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TelemetryPhaseBoundary {
    pub phase: &'static str,
    pub start_ms: f64,
    pub end_ms: f64,
    pub completion_status: &'static str,
}

/// One AISim telemetry sample row serialized with AISim's `aisimulate.replay.telemetry.v1`
/// null-when-unobserved semantics.
#[derive(Debug, Clone)]
pub struct CapturedPoolSample {
    pub pool_id: String,
    pub generation: u64,
    pub phase: &'static str,
    pub sample: ReplayTelemetrySnapshot,
}

impl Serialize for CapturedPoolSample {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut value = serde_json::to_value(&self.sample).map_err(serde::ser::Error::custom)?;
        value["phase"] = self.phase.into();
        value["pool_id"] = self.pool_id.clone().into();
        value["generation"] = self.generation.into();
        // Omit observer-only closed-loop feedback field to match AISim capture exports.
        if let Some(obj) = value.as_object_mut() {
            obj.remove("completion_feedback");
        }
        let traffic = &self.sample.traffic;
        for (name, count) in [
            ("avg_isl", traffic.completed_requests),
            ("avg_osl", traffic.completed_requests),
            ("avg_ttft_ms", traffic.ttft_count),
            ("avg_itl_ms", traffic.itl_count),
            ("avg_router_kv_hit_rate", traffic.router_kv_hit_rate_count),
        ] {
            if count == 0 {
                value["traffic"][name] = Value::Null;
            }
        }
        for (name, metrics) in [
            (
                "prefill_interval_metrics",
                &self.sample.prefill_interval_metrics,
            ),
            (
                "decode_interval_metrics",
                &self.sample.decode_interval_metrics,
            ),
        ] {
            if metrics.cache_total_tokens == 0 {
                value[name]["cache_hit_tokens"] = Value::Null;
                value[name]["cache_total_tokens"] = Value::Null;
            }
        }
        for (name, rows) in [
            (
                "prefill_scheduler_metrics",
                &self.sample.prefill_scheduler_metrics,
            ),
            (
                "decode_scheduler_metrics",
                &self.sample.decode_scheduler_metrics,
            ),
        ] {
            for (index, row) in rows.iter().enumerate() {
                if row.kv_cache_capacity_bytes.is_some() {
                    value[name][index]["total_blocks"] = Value::Null;
                }
            }
        }
        value.serialize(serializer)
    }
}

/// Per-request AISim record tagged with phase (`"profile"`) and pool generation,
/// matching `aisimulate.replay.telemetry.v1`'s `requests` stream.
#[derive(Debug, Clone, Serialize)]
pub struct CapturedPoolRequest {
    pub phase: &'static str,
    pub pool_id: String,
    pub generation: u64,
    #[serde(flatten)]
    pub request: PerRequestRecord,
}

/// AISim-compatible lifecycle event (`dispatch`, `first_token`, `causal_terminal`,
/// `quiescent`) on the unified `absolute_virtual_ms` clock.
#[derive(Debug, Clone, Serialize)]
pub struct FleetLifecycleEvent {
    pub schema: &'static str,
    pub ordinal: u64,
    pub phase: &'static str,
    pub at_ms: f64,
    pub event: &'static str,
    pub request_uuid: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<ReplayTerminalStatus>,
}

/// Per-pool AISim-compatible telemetry envelope (`aisimulate.replay.telemetry.v1`).
#[derive(Debug, Clone, Serialize)]
pub struct AisimPoolTelemetryCapture {
    pub schema: &'static str,
    pub clock: &'static str,
    pub clock_origin_ms: f64,
    pub units: TelemetryUnits,
    pub completion_status: &'static str,
    pub phase_boundaries: Vec<TelemetryPhaseBoundary>,
    pub sample_interval_ms: f64,
    pub profile_start_ms: Option<f64>,
    pub pool_id: String,
    pub region: String,
    pub hardware: String,
    pub mode: String,
    /// Each generation of the pool in this capture, in order.
    pub generations: Vec<PoolCaptureGeneration>,
    pub requests: Vec<CapturedPoolRequest>,
    pub samples: Vec<CapturedPoolSample>,
    pub lifecycle: Vec<FleetLifecycleEvent>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PoolCaptureGeneration {
    pub generation: u64,
    pub region: String,
    pub hardware: String,
    pub mode: String,
}

/// Worker lifecycle operation captured from a pool's AISim `OfflineRuntimeEvidence`.
#[derive(Debug, Clone, Serialize)]
pub struct PoolWorkerLifecycleRecord {
    pub pool_id: String,
    pub generation: u64,
    #[serde(flatten)]
    pub operation: LifecycleOperation,
}

/// Preemption / retraction pressure event captured from a pool's AISim `OfflineRuntimeEvidence`.
#[derive(Debug, Clone, Serialize)]
pub struct PoolPressureRecord {
    pub pool_id: String,
    pub generation: u64,
    #[serde(flatten)]
    pub record: PressureRecord,
}

/// Major chronological event on the fleet playback timeline (pool lifecycle,
/// scaling, perturbations, routing updates, and agent decisions with reasoning).
#[derive(Debug, Clone, Serialize)]
pub struct FleetTimelineEvent {
    pub ordinal: u64,
    pub at_ms: f64,
    /// `"agent"`, `"topology"`, `"routing"`, `"incident"`, `"lifecycle"`.
    pub category: String,
    #[serde(rename = "type")]
    pub event_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan_id: Option<String>,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(skip_serializing_if = "Value::is_null")]
    pub details: Value,
}

/// Complete fleet-wide telemetry and event capture emitted by [`crate::fleet::FleetReplayer`].
#[derive(Debug, Clone, Serialize)]
pub struct FleetTelemetryCapture {
    pub schema: &'static str,
    pub clock: &'static str,
    pub clock_origin_ms: f64,
    pub units: TelemetryUnits,
    pub completion_status: &'static str,
    pub sample_interval_ms: f64,
    pub phase_boundaries: Vec<TelemetryPhaseBoundary>,
    /// Per-pool AISim-compatible captures (`aisimulate.replay.telemetry.v1`).
    pub pool_telemetry: BTreeMap<String, AisimPoolTelemetryCapture>,
    /// Chronological fleet-level event stream (pool lifecycle, perturbations,
    /// routing updates, agent changes + reasoning).
    pub timeline_events: Vec<FleetTimelineEvent>,
    /// Optional per-request lifecycle events on the fleet clock.
    pub lifecycle: Vec<FleetLifecycleEvent>,
    /// Worker-level lifecycle transitions collected from AISim `OfflineRuntimeEvidence`.
    pub worker_transitions: Vec<PoolWorkerLifecycleRecord>,
    /// Preemption / retraction events collected from AISim `OfflineRuntimeEvidence`.
    pub pressure_events: Vec<PoolPressureRecord>,
}

impl FleetTelemetryCapture {
    pub fn new(sample_interval_ms: f64) -> Self {
        Self {
            schema: FLEET_TELEMETRY_SCHEMA_VERSION,
            clock: REPLAY_TELEMETRY_CLOCK,
            clock_origin_ms: 0.0,
            units: TelemetryUnits::default(),
            completion_status: "completed",
            sample_interval_ms,
            phase_boundaries: Vec::new(),
            pool_telemetry: BTreeMap::new(),
            timeline_events: Vec::new(),
            lifecycle: Vec::new(),
            worker_transitions: Vec::new(),
            pressure_events: Vec::new(),
        }
    }
}
