// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use thiserror::Error;

pub type ColocationResult<T> = Result<T, ColocationError>;

/// A rejected co-location input.
///
/// These are errors of the request, not admission outcomes: a share whose
/// curve lacks a needed measurement is reported through `CurveLookupError`.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum ColocationError {
    /// A share that is not an exact per-mille value in `(0, 1]`.
    #[error("invalid share: {0}")]
    InvalidShare(String),

    /// A share-curve file that fails validation. The message names the share
    /// and the field.
    #[error("invalid share curves: {0}")]
    InvalidCurves(String),
}

/// Why a measured share cannot answer a timing lookup.
///
/// This is a property of one share, not of the curve file: one file may serve
/// only one deployment, so an evaluator reports the share inadmissible with
/// this error's message as the reason and continues with the next share.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum CurveLookupError {
    /// The share was not measured for this quantity.
    #[error("missing {field}")]
    MissingSeries { field: &'static str },

    /// The requested batch is larger than every measured batch. The curve is
    /// never extrapolated.
    #[error(
        "batch {batch} is beyond the largest measured batch {max_measured_batch} of {field}; \
         the curve is not extrapolated"
    )]
    BatchBeyondMeasured {
        field: &'static str,
        batch: u32,
        max_measured_batch: u32,
    },

    /// Batch sizes start at one request.
    #[error("batch 0 is not a valid lookup for {field}; batch sizes start at 1")]
    ZeroBatch { field: &'static str },
}

impl CurveLookupError {
    /// The name of a block that is a missing series.
    pub const MISSING_MEASUREMENT: &'static str = "missing_measurement";
    /// The name of a block that is a batch past the measured range.
    pub const BATCH_BEYOND_MEASURED: &'static str = "batch_beyond_measured";
    /// The name of a lookup at batch 0.
    pub const ZERO_BATCH: &'static str = "zero_batch";

    /// The stable, machine-readable name of this reason, which an evaluator
    /// reports as the share's `blocking_check`. The message is the
    /// `blocking_reason`.
    ///
    /// The evaluators start their batch iteration at one request, so they
    /// never report [`CurveLookupError::ZERO_BATCH`].
    pub fn name(&self) -> &'static str {
        match self {
            Self::MissingSeries { .. } => Self::MISSING_MEASUREMENT,
            Self::BatchBeyondMeasured { .. } => Self::BATCH_BEYOND_MEASURED,
            Self::ZeroBatch { .. } => Self::ZERO_BATCH,
        }
    }
}
