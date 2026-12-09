// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SM shares of fractional GPUs, the measured curves at each share, the SLA
//! survival chain of a queueing worker, and the admission of aggregated
//! engines and disaggregated workers.
//!
//! The curves are user measurements, never derived from an AISim performance
//! model.
//!
//! - `share` holds the share ϕ as an exact number of parts per thousand.
//! - `curves` holds the measured times and memory at each share and looks
//!   them up.
//! - `queueing` holds the SLA survival chain of a queueing worker under
//!   Poisson arrivals and tests a reliability target against it.
//! - `aggregated` evaluates an aggregated engine at every measured share,
//!   for deterministic or Poisson arrivals, solving its decode batch with
//!   `fixed_point`.
//! - `disaggregated` evaluates a prefill worker and a decode worker at
//!   every measured share, for deterministic or Poisson arrivals.
//! - `types` holds the SLA, arrival, reliability-target and policy inputs
//!   and the checks, verdict and per-share report an evaluation produces;
//!   `error` holds the errors every module shares.

// The sizing layer, the first caller of the evaluators outside the tests,
// follows in a later change.
#[allow(dead_code)]
mod aggregated;
mod curves;
#[allow(dead_code)]
mod disaggregated;
mod error;
mod fixed_point;
mod queueing;
mod share;
#[cfg(test)]
mod test_support;
mod types;

pub use curves::{
    BatchLookup, BatchSeries, CurveIdentity, SHARE_CURVES_SCHEMA, ShareCurve, ShareCurveEntry,
    ShareCurves, ShareCurvesFile, Workload,
};
pub use error::{
    AdmissionError, AdmissionResult, ColocationError, ColocationResult, CurveLookupError,
    ReliabilityError, ReliabilityResult,
};
pub use queueing::{
    MAX_QUEUE_CEILING, ReliabilityEvaluation, ReliabilityMeasure, SurvivalChain,
    evaluate_reliability,
};
pub use share::Share;
pub use types::{
    ArrivalProcess, Arrivals, Check, Comparison, ItlPolicy, ReliabilityTarget, Sizing, Sla, Verdict,
};
