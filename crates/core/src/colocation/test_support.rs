// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Helpers the test modules of the colocation module share.

use super::curves::{
    CurveIdentity, SHARE_CURVES_SCHEMA, ShareCurveEntry, ShareCurves, ShareCurvesFile, Workload,
};
use super::share::Share;

/// A share given as ϕ, which must be on the 0.001 grid.
pub(super) fn share(phi: f64) -> Share {
    Share::from_fraction(phi).expect("a valid share")
}

pub(super) fn workload(isl: u32, osl: u32, chunk_tokens: u32) -> Workload {
    Workload {
        isl,
        osl,
        chunk_tokens: chunk_tokens.try_into().expect("a positive chunk size"),
    }
}

/// Validated curves of a test model on a test GPU.
pub(super) fn curves(
    workload: Workload,
    kv_bytes_per_token: f64,
    shares: Vec<ShareCurveEntry>,
) -> ShareCurves {
    ShareCurves::try_from(ShareCurvesFile {
        schema: SHARE_CURVES_SCHEMA.to_owned(),
        identity: CurveIdentity {
            model: "test-model".to_owned(),
            hardware: "test-gpu".to_owned(),
            backend: None,
            partitioning: None,
            power_cap_w: None,
        },
        workload,
        kv_bytes_per_token,
        shares,
    })
    .expect("valid curves")
}
