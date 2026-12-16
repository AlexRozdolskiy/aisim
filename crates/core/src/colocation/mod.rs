// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SM shares of fractional GPUs and the measured curves at each share.
//!
//! This implements the shared parts of "Many-Model Inequalities: Packing LLM
//! Inference Engines onto One GPU" (K. McGill, NVIDIA, 2026), which doc
//! comments cite by section and equation. The curves are user measurements,
//! never derived from an AISim performance model.
//!
//! - `share` holds the share ϕ as an exact number of parts per thousand.
//! - `curves` holds the measured times and memory at each share and looks
//!   them up.
//! - `error` holds the errors both share.

mod curves;
mod error;
mod share;
#[cfg(test)]
mod test_support;

pub use curves::{
    BatchLookup, BatchSeries, CurveIdentity, SHARE_CURVES_SCHEMA, ShareCurve, ShareCurveEntry,
    ShareCurves, ShareCurvesFile, Workload,
};
pub use error::{ColocationError, ColocationResult, CurveLookupError};
pub use share::Share;
