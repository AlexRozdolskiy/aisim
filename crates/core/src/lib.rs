// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-neutral inference simulation, deterministic replay, and performance
//! modeling.
//!
//! [`engine`] owns scheduling, native GPU KV accounting, preemption, timing,
//! and attention-DP composition. [`replay`] owns virtual time, logical-worker
//! lifecycle, placement/scaling composition, and report collection.
//! [`perfmodel`] is the imported AIConfigurator latency and memory model. It is
//! deliberately namespaced so its `EngineConfig` and compiled engine do not
//! collide with the replay engine's public API. [`colocation`] reads
//! measured share curves for engines on fractional GPUs; it is independent
//! of the other three.
//!
//! The crate root exposes the stable, commonly used configuration and replay
//! surface. Advanced engine and adapter contracts remain available through
//! their explicit module paths.

// jemalloc as the Rust global allocator. Its symbols are prefixed (`_rjem_`), so
// CPython and C code keep the system allocator.
#[cfg(feature = "jemalloc")]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

pub mod colocation;
pub mod engine;
// The mirror contains compatibility and diagnostics helpers that are reached
// only from the optional Python surface or parity harnesses.
#[allow(dead_code)]
pub mod perfmodel;
#[cfg(feature = "python")]
mod python;
pub mod replay;
#[cfg(test)]
pub(crate) mod test_systems;

pub use engine::{
    EngineConfig as ReplayEngineConfig, TimingEvidenceSource, TimingEvidenceSummary, TimingModel,
    TimingModelConfig, TimingOperationEvidence, TimingPhaseEvidence,
};
pub use replay::{ReplayReport, ReplaySpec, Replayer};

/// Draw the zero-based entry of a seeded SplitMix64 stream without storing RNG state.
pub(crate) fn splitmix64_at(seed: u64, entry: u64) -> u64 {
    let mut bits = seed.wrapping_add(entry.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    bits ^ (bits >> 31)
}

// Preserve the former published AIC crate-root surface. Replay's conflicting
// engine configuration remains available as `engine::EngineConfig` and under
// the explicit `ReplayEngineConfig` alias above.
pub use perfmodel::{
    AfdExecutionPlan, AfdLayerTemplate, AfdPhasePlan, AfdPipelineLayout, AfdPoolRole,
    AfdRoutingLocation,
};
pub use perfmodel::{
    AicError, BackendKind, CorrectionConfig, CorrectionMode, DataType, DatabaseMode,
    ENGINE_CONFIG_SCHEMA_VERSION, ENGINE_SPEC_SCHEMA_VERSION, EncoderImageShape, EncoderParallel,
    EstimateSource, EstimationMode, EstimatorConfig, FPM_VERSION, ForwardPassFallbackPolicy,
    ForwardPassMetrics, ForwardPassPerfDiagnostics, ForwardPassPerfModel,
    ForwardPassPerfModelConfig, ForwardPassPerfOptions, ForwardPassPerfProvenance,
    ForwardPassPerfReadiness, ForwardPassPerfSource, ForwardPassRegressionStoreDiagnostics,
    ForwardPassRegressionWorkloadKind, ForwardPassSpeculationConfig, ForwardPassSplineDiagnostics,
    ForwardPassWorkerType, FpmRegressionConfig, KvCacheEstimate, KvCacheEstimateAdjusted,
    KvCacheEstimateError, KvCacheEstimateOptions, KvCacheEstimateRequest, KvCacheMemoryFraction,
    LEARNED_SCHEMA_VERSION, MemoryBreakdown, ParallelMapping, QuantizationConfig,
    QueuedRequestMetrics, RegressionFeatureWeights, SamplingConfig, ScheduledRequestMetrics,
    SpeculativeConfig,
};
pub use perfmodel::{
    CorrectionFactorBounds, CorrectionFeatureSpace, FpmInterpolationConfig, FpmInterpolationMethod,
    FpmLearnedConfig, FpmQueryCoverage, FpmQueryCoverageCounts, FpmQueryGap, FpmQueryPurpose,
    LearnedAdaptation, LearnedDerivativeRefresh, LearnedUpdateMode, LinearFitConfig, OpLevelConfig,
    RegressionFeatureAxis, RegressionFeatureSet, RegressionFitConfig, RegressionFitKind,
    RegressionSamplingConfig, RegressionUpdatePolicy, SelectorConfig, SplineFitConfig,
    SplineSearchConfig, UnrecordedFpmQuantMode, VisualLanguageStepConfig,
};
pub use perfmodel::{DeploymentLimit, DeploymentLimits, UNKNOWN_IDENTITY, UNKNOWN_SIZE};
pub use perfmodel::{EngineConfig, OpLevelSparseKvOffload};
pub use perfmodel::{
    FPM_SPECULATIVE_ROUND_PREFIX, FpmExecutionBinding, FpmExecutionKind, FpmExecutionProfile,
    FpmSpeculativeMethod, FpmTimingScope,
};
pub use perfmodel::{
    ForwardPassCorrectionLimits, ForwardPassCorrectionQueryType, ForwardPassCorrectionReadiness,
    ForwardPassDeploymentTopology, ForwardPassReadinessReport, ForwardPassStateSnapshotSummary,
    ForwardPassStoreNotReadyReason, ForwardPassStoreReadiness, STATE_SNAPSHOT_LAYOUT_VERSION,
    StateSnapshotConfig, StateSnapshotKind, StateSnapshotOptions, StateSnapshotTuning,
};
pub use perfmodel::{FpmSeedTargetNormalization, FpmSeedTargetRow};

#[cfg(feature = "python")]
pub use perfmodel::{
    AicEngine,
    // Low-level Rust embedder API for compiled step-latency handles. This is
    // deliberately not registered on the Python module and is not an
    // alternative ForwardPassPerfModel construction boundary.
    AicEngineBuilder,
    estimate_kv_cache,
};

// The imported perf-model sources historically used additional crate-root
// module paths. Keep these module aliases crate-private so the mirror subtree
// can stay mechanically syncable while external users use `perfmodel::*` for
// advanced APIs.
#[allow(unused_imports)]
pub(crate) use perfmodel::{
    common, config, fpm, memo, memory, operators, perf_database, repo_relative, session,
    validate_forward_pass_metrics,
};

#[cfg(feature = "python")]
#[allow(unused_imports)]
pub(crate) use perfmodel::{py, py_ops};

pub use perfmodel::{
    DirectFpmQueryEvidence, ForwardPassEstimate, FpmCoordinates, FpmEstimateEvidence,
    FpmMeasurementSupport, FpmQueryResolution, FpmRankEstimate, SpeculativeForwardPassEstimate,
};
