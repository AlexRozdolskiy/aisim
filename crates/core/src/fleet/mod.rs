// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multi-pool, multi-region fleet simulator built on [`crate::replay`].
//!
//! Mirrors [`crate::replay::ReplayComposition`]: `aisim-core` owns the
//! deterministic multi-pool virtual-clock runtime, inter-region network model,
//! JSONL/inline real trace playback, and `aisimulate.replay.telemetry.v1`
//! telemetry capture, while external global routers and arrival-time routing
//! policies plug in via [`FleetRouter`] and [`FleetRoutingPolicy`].

pub mod config;
pub mod engine;
pub mod network;
pub mod output;
pub mod pool;
pub mod router;
pub mod runner;
pub mod telemetry;
pub mod trace;

pub use config::{
    AffinityStoreConfig, EventCaptureConfig, FleetSimConfig, LinkConfig, LocalRouter, PoolConfig,
    RoutingConfig, ScheduledEvent, SessionConfig, SlaTierConfig, TraceFormat, TraceRequestConfig,
    TraceSourceConfig, TurnConfig,
};
pub use engine::{
    EngineBackend, EngineMode, KvCacheConfig, ObservingPlacement, ParallelismConfig,
    PoolEngineConfig, RequestObservation, RequestObservations, hardware_speedup,
};
pub use output::{
    EventExecutionRecord, FleetSimOutput, PoolGenerationRecord, RegionStats, RequestRecord,
};
pub use pool::{FleetPoolRunner, PoolReplayRequest};
pub use router::{
    BuiltinFleetRouter, FleetArrivalContext, FleetPolicyMatch, FleetPoolCandidate,
    FleetPoolDescriptor, FleetPoolLoad, FleetRouter, FleetRoutingDecision, FleetRoutingPolicy,
    FleetRoutingRequest, NoOpRoutingPolicy,
};
pub use runner::{FleetReplayer, collect_regions, run_simulation, run_simulation_with_adapters};
pub use telemetry::{
    AisimPoolTelemetryCapture, CapturedPoolRequest, CapturedPoolSample,
    FLEET_TELEMETRY_SCHEMA_VERSION, FleetLifecycleEvent, FleetTelemetryCapture, FleetTimelineEvent,
    LIFECYCLE_EVENT_SCHEMA_VERSION, PoolCaptureGeneration, PoolPressureRecord,
    PoolWorkerLifecycleRecord, REPLAY_TELEMETRY_CLOCK, REPLAY_TELEMETRY_SCHEMA_VERSION,
    TelemetryPhaseBoundary, TelemetryUnits,
};
pub use trace::{TracePlaybackSummary, load_trace_requests};
