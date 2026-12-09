// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Helpers the test modules of the colocation module share.

// Not every test module uses every helper.
#![allow(dead_code)]

use std::fmt::Debug;

use super::api::GpuSpec;
use super::curves::{
    CurveIdentity, SHARE_CURVES_SCHEMA, ShareCurveEntry, ShareCurves, ShareCurvesFile, Workload,
};
use super::error::{AdmissionError, AdmissionResult, ReliabilityError};
use super::share::Share;
use super::types::{Check, ReliabilityTarget, Sla, Verdict};

/// A share given as ϕ, which must be on the 0.001 grid.
pub(super) fn share(phi: f64) -> Share {
    Share::from_fraction(phi).expect("a valid share")
}

/// An SLA that gives both ceilings.
pub(super) fn sla(rate_rps: f64, ttft_max_s: f64, itl_max_s: f64) -> Sla {
    Sla {
        rate_rps,
        ttft_max_s: Some(ttft_max_s),
        itl_max_s: Some(itl_max_s),
    }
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

/// The one element of a result that must have exactly one.
pub(super) fn only<T>(mut items: Vec<T>) -> T {
    assert_eq!(items.len(), 1, "exactly one element");
    items.remove(0)
}

/// The check of `verdict` named `name`.
pub(super) fn check<'a>(verdict: &'a Verdict, name: &str) -> &'a Check {
    verdict
        .checks
        .iter()
        .find(|check| check.name == name)
        .unwrap_or_else(|| panic!("no check named {name} in {:?}", verdict.checks))
}

/// The names of the checks of `verdict`, in the order they were recorded.
pub(super) fn check_names(verdict: &Verdict) -> Vec<&str> {
    verdict
        .checks
        .iter()
        .map(|check| check.name.as_str())
        .collect()
}

/// The message of an [`AdmissionError::InvalidInput`], which `result`
/// must be.
pub(super) fn message<T: Debug>(result: AdmissionResult<T>) -> String {
    match result {
        Err(AdmissionError::InvalidInput(message)) => message,
        other => panic!("expected an invalid-input error, found {other:?}"),
    }
}

/// The message of an [`AdmissionError::Reliability`] holding a
/// [`ReliabilityError::InvalidInput`], which `result` must be: an arrival
/// or reliability-target input the reliability model refuses.
pub(super) fn reliability_message<T: Debug>(result: AdmissionResult<T>) -> String {
    match result {
        Err(AdmissionError::Reliability(ReliabilityError::InvalidInput(message))) => message,
        other => panic!("expected an invalid reliability input, found {other:?}"),
    }
}

/// `actual` is within `tolerance` of `expected`.
pub(super) fn assert_within(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected} within {tolerance}, found {actual}"
    );
}

/// `actual` is within `relative × |expected|` of `expected`.
pub(super) fn assert_close(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "expected {expected}, found {actual} (relative tolerance {relative})"
    );
}

// ----- Models of the sizing, admission and planning tests -----

pub(super) const GIB: f64 = 1_073_741_824.0;
pub(super) const GB: f64 = 1.0e9;

/// The KV footprint per token of a Qwen3-4B-sized model: 36 layers × 8 KV
/// heads × 128 dimensions × 2 (K and V) × 2 bytes.
pub(super) const QWEN3_4B_GAMMA: f64 = 147_456.0;

/// `(ϕ, prefill s, decode step s)` of a Qwen3-4B-sized model at ISL 2048
/// and OSL 256, one prefill chunk and a decode batch of one. The rows are
/// test fixtures: each share is faster than the one below it, as a larger
/// share of the same GPU is.
const QWEN3_4B_MEASURED: [(f64, f64, f64); 4] = [
    (0.15, 0.415, 0.0198),
    (0.20, 0.269, 0.0150),
    (0.50, 0.110, 0.0070),
    (1.00, 0.060, 0.0045),
];

/// The Qwen3-4B-sized model measured at `shares` only, with K_oh = 8 GiB
/// at every share.
pub(super) fn qwen3_4b_curves(shares: &[f64]) -> ShareCurves {
    let entries = shares
        .iter()
        .map(|&phi| {
            let &(_, prefill_s, decode_step_s) = QWEN3_4B_MEASURED
                .iter()
                .find(|(measured, _, _)| *measured == phi)
                .expect("a share of the fixture");
            ShareCurveEntry {
                phi,
                fixed_overhead_bytes: 8.0 * GIB,
                prefill_chunk_s: Some(prefill_s),
                batch: vec![1],
                mixed_s: Some(vec![prefill_s]),
                decode_gpu_s: Some(vec![decode_step_s]),
                decode_real_s: Some(vec![decode_step_s]),
            }
        })
        .collect();
    curves(workload(2048, 256, 2048), QWEN3_4B_GAMMA, entries)
}

/// The SLA the Qwen3-4B-sized model is sized for: R = 0.1 requests/s,
/// TTFT_max = 20 s, ITL_max = 100 ms.
pub(super) fn qwen3_4b_sla() -> Sla {
    sla(0.1, 20.0, 0.1)
}

/// A horizon-free reliability target: τ_min = 1 h.
pub(super) fn one_hour() -> ReliabilityTarget {
    ReliabilityTarget::MeanTimeToViolation { tau_min_s: 3600.0 }
}

/// One share of a disaggregated model with times that do not depend on
/// the batch, measured to a batch of 128.
pub(super) fn flat_entry(
    phi: f64,
    fixed_overhead_bytes: f64,
    prefill_chunk_s: f64,
    decode_real_s: f64,
) -> ShareCurveEntry {
    ShareCurveEntry {
        phi,
        fixed_overhead_bytes,
        prefill_chunk_s: Some(prefill_chunk_s),
        batch: vec![1, 128],
        mixed_s: None,
        decode_gpu_s: None,
        decode_real_s: Some(vec![decode_real_s; 2]),
    }
}

/// ISL 900, OSL 100, one chunk: a request holds 1000 tokens at its peak.
pub(super) fn round_workload() -> Workload {
    workload(900, 100, 900)
}

/// γ = 1 MB per token, so a request in decode holds 1 GB at its peak.
pub(super) const ROUND_GAMMA: f64 = 1.0e6;

/// A model whose decode worker trades compute for memory, with
/// round numbers. K_oh = 10 GB at both shares.
///
/// Decode at a handoff rate of 10 requests/s, with the batch
/// `b_d = ⌈R_d · OSL · F_d^real⌉` and memory `K_d = K_oh + b_d γ (ISL + OSL)`:
///
/// | ϕ   | F_d^real | b_d = ⌈10 × 100 × F_d⌉ | K_d = 10 GB + b_d × 1 GB |
/// |-----|----------|------------------------|--------------------------|
/// | 0.2 | 49.3 ms  | ⌈49.3⌉ = 50            | 60 GB                    |
/// | 0.4 | 19.3 ms  | ⌈19.3⌉ = 20            | 30 GB                    |
///
/// Prefill, with `T_p = n_F F_p` and `K_p = K_oh + b_p γ ISL`: T_p = F_p =
/// 50 ms at 0.2 and 20 ms at 0.4, b_p = 1, K_p = 10 GB + 900 × 1 MB =
/// 10.9 GB at both.
pub(super) fn trade_off_curves() -> ShareCurves {
    curves(
        round_workload(),
        ROUND_GAMMA,
        vec![
            flat_entry(0.2, 10.0 * GB, 0.050, 0.0493),
            flat_entry(0.4, 10.0 * GB, 0.020, 0.0193),
        ],
    )
}

/// R = 10 requests/s, TTFT_max = 1 s, ITL_max = 100 ms.
pub(super) fn trade_off_sla() -> Sla {
    sla(10.0, 1.0, 0.1)
}

/// A GPU with 100 GB, the capacity the round model is packed on.
pub(super) const GPU_100_GB: GpuSpec = GpuSpec {
    hbm_bytes: 100.0e9,
    sm_count: None,
};
