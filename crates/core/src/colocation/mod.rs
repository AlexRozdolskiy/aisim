// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sizing LLM inference engines on shares of a GPU and packing them onto
//! GPUs: SM shares, the measured curves at each share, the SLA survival
//! chain of a queueing worker, the admission of aggregated engines and
//! disaggregated workers, and the planning that places them.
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
//! - `sizing` turns those evaluations into the options a packer may place a
//!   worker with, and `packing` holds the per-GPU compute and memory tests
//!   and first fit.
//! - `api` and `plan` read and answer the JSON requests of
//!   [`evaluate_json`], [`admit_json`] and [`plan_json`].
//! - `types` holds the SLA, arrival, reliability-target and policy inputs
//!   and the checks, verdict and per-share report an evaluation produces;
//!   `error` holds the errors every module shares.
//!
//! Python (`aisim._runtime`) and `aisim colocate` call the three entry
//! points; every decision is made here.

mod aggregated;
mod api;
mod curves;
mod disaggregated;
mod error;
mod fixed_point;
mod packing;
mod plan;
mod queueing;
mod share;
mod sizing;
#[cfg(test)]
mod test_support;
mod types;

pub use api::{admit_json, evaluate_json, plan_json};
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
