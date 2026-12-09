// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Requests, responses and the JSON entry points of co-location planning
//! (`docs/perf-model/methods/gpu-colocation.md`):
//!
//! - [`evaluate`] / [`evaluate_json`]: size one worker at every measured
//!   share: the per-model half of admission, a lookup on the measured
//!   curve.
//! - [`admit`] / [`admit_json`]: test one candidate against one GPU's
//!   residents.
//! - [`plan()`] / [`plan_json`]: size every model and pack every worker
//!   onto GPUs.
//!
//! A request's `schema` is checked before anything else is read, and
//! requests reject unknown fields. A worker that cannot be served or placed
//! is a result; an error is a request that cannot be read or a quantity that
//! cannot be computed.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::curves::{CurveIdentity, ShareCurves, Workload};
use super::error::{AdmissionError, AdmissionResult};
use super::packing::{Demand, Occupancy, whole_bytes_available};
use super::plan::{PLAN_REQUEST_SCHEMA, PlanRequest, plan};
use super::share::Share;
use super::sizing::{Handoff, HandoffBasis, SizingInputs, WorkerKind, WorkerSizing};
use super::types::{ArrivalProcess, Check, Comparison, ItlPolicy, ReliabilityTarget, Sizing, Sla};

/// The `schema` of an [`EvaluateRequest`].
pub const EVALUATE_REQUEST_SCHEMA: &str = "aisim-colocation-evaluate-request/v1";
/// The `schema` of an [`EvaluateResponse`].
pub const EVALUATE_RESPONSE_SCHEMA: &str = "aisim-colocation-evaluate/v1";
/// The `schema` of an [`AdmitRequest`].
pub const ADMIT_REQUEST_SCHEMA: &str = "aisim-colocation-admit-request/v1";
/// The `schema` of an [`AdmitResponse`].
pub const ADMIT_RESPONSE_SCHEMA: &str = "aisim-colocation-admit/v1";

/// The GPU every worker of a request is placed on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuSpec {
    /// Memory capacity `µ` of one GPU, in bytes.
    pub hbm_bytes: f64,
    /// SM count `Φ` of one GPU. It is only used to report the SM count a
    /// share corresponds to; the compute test is `Σ ϕ ≤ 1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_count: Option<u32>,
}

impl GpuSpec {
    /// The capacity in whole bytes, after checking both fields.
    pub(super) fn capacity_bytes(&self) -> AdmissionResult<u64> {
        require_sm_count("gpu.sm_count", self.sm_count)?;
        whole_bytes_available("gpu.hbm_bytes", self.hbm_bytes)
    }
}

/// A worker already on a GPU: what it takes of the two per-GPU resources.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resident {
    /// The resident's SM share ϕ.
    pub share: Share,
    /// The memory the resident reserves, in bytes.
    pub memory_bytes: f64,
}

/// One worker to size: its measured curves, its SLA and how to read them.
/// The candidate of an [`EvaluateRequest`] and of an [`AdmitRequest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerRequest {
    /// Which worker the curves are sized as.
    pub worker: WorkerKind,
    /// The measured curves, inline.
    pub curves: ShareCurves,
    /// The SLA of this one worker. `rate_rps` is the rate it serves, so a
    /// caller that tracks load passes a new rate on each call. Only the
    /// ceilings it reads are required: both for an aggregated engine,
    /// `ttft_max_s` for a prefill worker and `itl_max_s` for a decode
    /// worker. A ceiling given and not read is still validated.
    pub sla: Sla,
    /// How requests arrive.
    pub arrivals: ArrivalProcess,
    /// Required for an aggregated engine and a prefill worker under Poisson
    /// arrivals, and refused under deterministic ones. A decode worker has
    /// no queue: its target is validated and not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reliability: Option<ReliabilityTarget>,
    /// How an aggregated engine's decode batch is sized for memory.
    /// Read for an aggregated engine only.
    #[serde(default)]
    pub sizing: Sizing,
    /// Which passes the inter-token ceiling bounds. Read for an aggregated
    /// engine only.
    #[serde(default)]
    pub itl_policy: ItlPolicy,
    /// For a decode worker: the rate it is sized for, in requests per
    /// second. When absent it is `1 / T_p` of `prefill_share`, or
    /// `sla.rate_rps` under deterministic arrivals. Give at
    /// most one of the two.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff_rate_rps: Option<f64>,
    /// For a decode worker under Poisson arrivals: the share chosen for the
    /// prefill worker, a measured share of `curves` with a prefill time.
    /// The handoff rate is then `1 / T_p` of that share.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_share: Option<Share>,
}

/// Size one worker at every measured share.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluateRequest {
    /// Must be [`EVALUATE_REQUEST_SCHEMA`].
    pub schema: String,
    /// SM count `Φ` of the GPU, to report the SM count of each share.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm_count: Option<u32>,
    /// The worker to size.
    pub candidate: WorkerRequest,
}

/// One worker sized at every measured share.
///
/// "No admissible share" is a normal response: `options` is empty and
/// `blocking_reason` says why.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvaluateResponse {
    /// [`EVALUATE_RESPONSE_SCHEMA`].
    pub schema: String,
    /// Where the curves come from, as the request gave it.
    pub identity: CurveIdentity,
    /// The request shape the curves were measured for.
    pub workload: Workload,
    /// The worker sized at every measured share, with its options.
    #[serde(flatten)]
    pub sizing: WorkerSizing,
    /// Measurements that are valid but physically surprising
    /// ([`ShareCurves::warnings`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub curve_warnings: Vec<String>,
}

/// Test one candidate against one GPU's residents.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdmitRequest {
    /// Must be [`ADMIT_REQUEST_SCHEMA`].
    pub schema: String,
    /// The GPU.
    pub gpu: GpuSpec,
    /// What the GPU already holds.
    #[serde(default)]
    pub residents: Vec<Resident>,
    /// The worker to admit.
    pub candidate: WorkerRequest,
}

/// Which test turned a candidate away.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectionTest {
    /// No measured share meets the SLA, whatever the GPU holds.
    Sla,
    /// No admissible share fits the GPU's free compute.
    Compute,
    /// Some admissible share fits the free compute, and none of those fits
    /// the free memory.
    Memory,
}

/// Why a candidate was not admitted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rejection {
    /// The test that turned the candidate away.
    pub test: RejectionTest,
    /// The sentence that reports it, with the figures.
    pub reason: String,
}

/// What a GPU's residents take, before the candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuOccupancy {
    /// `Σ ϕ` of the residents, in parts per thousand.
    pub share_per_mille_used: u64,
    /// `1000 − Σ ϕ`, or zero when the residents already exceed the GPU.
    pub share_per_mille_free: u64,
    /// `Σ K` of the residents, in whole bytes; each footprint is rounded
    /// up.
    pub memory_used_bytes: u64,
    /// `µ − Σ K`, or zero when the residents already exceed the GPU.
    pub memory_free_bytes: u64,
}

impl GpuOccupancy {
    pub(super) fn new(occupancy: Occupancy, capacity_bytes: u64) -> Self {
        Self {
            share_per_mille_used: occupancy.per_mille,
            share_per_mille_free: u64::from(Share::PER_MILLE_PER_GPU)
                .saturating_sub(occupancy.per_mille),
            memory_used_bytes: occupancy.bytes,
            memory_free_bytes: capacity_bytes.saturating_sub(occupancy.bytes),
        }
    }
}

/// One admissible share of the candidate against the two per-GPU tests.
/// The memory the candidate needs there is that share's in `evaluation`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdmitCandidate {
    /// The admissible share ϕ.
    pub share: Share,
    /// The compute test with the candidate on the GPU: `Σ per-mille ≤ 1000`.
    pub compute: Check,
    /// The memory test with the candidate on the GPU: `Σ bytes ≤ µ`.
    pub memory: Check,
    /// Whether both tests pass.
    pub fits: bool,
}

/// The outcome of admitting one candidate to one GPU.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdmitResponse {
    /// [`ADMIT_RESPONSE_SCHEMA`].
    pub schema: String,
    /// Whether the candidate can be scheduled on this GPU.
    pub admitted: bool,
    /// The smallest admissible share that passes both tests. Its memory and
    /// SM count are in that share's report in `evaluation`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<Share>,
    /// Why the candidate was not admitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection: Option<Rejection>,
    /// What the residents take.
    pub gpu: GpuOccupancy,
    /// Every admissible share against the two tests, in ascending order of
    /// ϕ.
    pub candidates: Vec<AdmitCandidate>,
    /// The candidate sized at every measured share.
    pub evaluation: EvaluateResponse,
}

/// Size one worker at every measured share: the per-model half of
/// admission. `shares` depends only on the curve document, so a
/// caller can index it across calls; nothing is packed.
pub fn evaluate(request: &EvaluateRequest) -> AdmissionResult<EvaluateResponse> {
    require_schema("evaluate", EVALUATE_REQUEST_SCHEMA, &request.schema)?;
    require_sm_count("sm_count", request.sm_count)?;
    request.candidate.evaluate(request.sm_count)
}

/// Test one candidate against one GPU's residents: the placement is the
/// smallest admissible share that passes the compute test and the memory
/// test. A larger share can pass where a smaller one does not, because it
/// may need less memory.
pub fn admit(request: &AdmitRequest) -> AdmissionResult<AdmitResponse> {
    require_schema("admit", ADMIT_REQUEST_SCHEMA, &request.schema)?;
    let capacity_bytes = request.gpu.capacity_bytes()?;
    let mut residents = Occupancy::default();
    for (index, resident) in request.residents.iter().enumerate() {
        residents = residents.with(Demand::new(
            resident.share.per_mille(),
            resident.memory_bytes,
            &format!("residents[{index}].memory_bytes"),
        )?);
    }
    let evaluation = request.candidate.evaluate(request.gpu.sm_count)?;

    let mut candidates = Vec::new();
    let mut placement = None;
    for (share, memory_bytes) in evaluation.sizing.admissible() {
        let with_candidate = residents.with(Demand::new(
            share.per_mille(),
            memory_bytes,
            "the candidate's memory",
        )?);
        let fits = with_candidate.fits(capacity_bytes);
        candidates.push(AdmitCandidate {
            share,
            compute: gpu_check(
                "gpu_compute_per_mille",
                with_candidate.per_mille,
                u64::from(Share::PER_MILLE_PER_GPU),
                with_candidate.compute_fits(),
            ),
            memory: gpu_check(
                "gpu_memory_bytes",
                with_candidate.bytes,
                capacity_bytes,
                with_candidate.memory_fits(capacity_bytes),
            ),
            fits,
        });
        if fits && placement.is_none() {
            placement = Some(share);
        }
    }

    let gpu = GpuOccupancy::new(residents, capacity_bytes);
    let rejection = match placement {
        Some(_) => None,
        None => Some(rejection(&evaluation.sizing, &candidates, gpu)),
    };
    Ok(AdmitResponse {
        schema: ADMIT_RESPONSE_SCHEMA.to_owned(),
        admitted: placement.is_some(),
        placement,
        rejection,
        gpu,
        candidates,
        evaluation,
    })
}

/// `evaluate` on a JSON request, returning the response as JSON.
pub fn evaluate_json(request: &str) -> AdmissionResult<String> {
    let request: EvaluateRequest = read_request("evaluate", EVALUATE_REQUEST_SCHEMA, request)?;
    write_response("evaluate", &evaluate(&request)?)
}

/// `admit` on a JSON request, returning the response as JSON.
pub fn admit_json(request: &str) -> AdmissionResult<String> {
    let request: AdmitRequest = read_request("admit", ADMIT_REQUEST_SCHEMA, request)?;
    write_response("admit", &admit(&request)?)
}

/// `plan` on a JSON request, returning the response as JSON.
pub fn plan_json(request: &str) -> AdmissionResult<String> {
    let request: PlanRequest = read_request("plan", PLAN_REQUEST_SCHEMA, request)?;
    write_response("plan", &plan(&request)?)
}

impl WorkerRequest {
    /// Size the worker at every measured share, reporting the SM count of
    /// each for a GPU of `sm_count` SMs: the one path of [`evaluate`] and
    /// [`admit`].
    fn evaluate(&self, sm_count: Option<u32>) -> AdmissionResult<EvaluateResponse> {
        let inputs = SizingInputs {
            curves: &self.curves,
            sla: &self.sla,
            arrivals: self.arrivals,
            reliability: self.reliability.as_ref(),
            sizing: self.sizing,
            itl_policy: self.itl_policy,
            sm_count,
        };
        let sizing = match self.worker {
            WorkerKind::Aggregated | WorkerKind::Prefill => {
                for (field, given) in [
                    ("handoff_rate_rps", self.handoff_rate_rps.is_some()),
                    ("prefill_share", self.prefill_share.is_some()),
                ] {
                    if given {
                        return Err(AdmissionError::InvalidInput(format!(
                            "{field} applies only to a decode worker"
                        )));
                    }
                }
                if self.worker == WorkerKind::Aggregated {
                    inputs.aggregated()?
                } else {
                    inputs.prefill()?
                }
            }
            WorkerKind::Decode => {
                // A decode worker has no queue and reads no target; a target
                // is still refused or validated as for the other workers.
                if self.arrivals == ArrivalProcess::Deterministic || self.reliability.is_some() {
                    self.arrivals.with_target(self.reliability.as_ref())?;
                }
                inputs.decode(self.handoff(&inputs)?)?
            }
        };
        Ok(EvaluateResponse {
            schema: EVALUATE_RESPONSE_SCHEMA.to_owned(),
            identity: self.curves.identity().clone(),
            workload: self.curves.workload(),
            sizing,
            curve_warnings: self.curves.warnings(),
        })
    }

    /// The handoff rate a decode worker is sized for.
    fn handoff(&self, inputs: &SizingInputs<'_>) -> AdmissionResult<Handoff> {
        match (self.handoff_rate_rps, self.prefill_share, self.arrivals) {
            (Some(_), Some(_), _) => Err(AdmissionError::InvalidInput(
                "give handoff_rate_rps or prefill_share for a decode worker, not both".to_owned(),
            )),
            (Some(rate_rps), None, _) => Ok(Handoff {
                rate_rps,
                basis: HandoffBasis::Given,
                prefill_share: None,
            }),
            (None, Some(prefill_share), ArrivalProcess::Poisson) => {
                inputs.handoff_from_prefill_share(prefill_share)
            }
            (None, Some(_), ArrivalProcess::Deterministic) => Err(AdmissionError::InvalidInput(
                "prefill_share gives the handoff rate of a prefill worker that queues; under \
                 deterministic arrivals the handoff rate is sla.rate_rps"
                    .to_owned(),
            )),
            (None, None, ArrivalProcess::Deterministic) => Ok(Handoff {
                rate_rps: self.sla.rate_rps,
                basis: HandoffBasis::ArrivalRate,
                prefill_share: None,
            }),
            (None, None, ArrivalProcess::Poisson) => Err(AdmissionError::InvalidInput(
                "a decode worker under poisson arrivals needs handoff_rate_rps or prefill_share: \
                 its handoff rate is 1/T_p of the prefill share that was chosen"
                    .to_owned(),
            )),
        }
    }
}

/// A per-GPU test as a [`Check`]. The outcome is the integer comparison;
/// the figures are reported as floats.
fn gpu_check(name: &str, total: u64, limit: u64, passed: bool) -> Check {
    Check {
        name: name.to_owned(),
        value: total as f64,
        comparison: Comparison::AtMost,
        limit: limit as f64,
        passed,
    }
}

/// Why no admissible share of a candidate fits the GPU. `candidates` are
/// the admissible shares of `sizing`, in the same order.
fn rejection(sizing: &WorkerSizing, candidates: &[AdmitCandidate], gpu: GpuOccupancy) -> Rejection {
    let Some(smallest) = candidates.first() else {
        return Rejection {
            test: RejectionTest::Sla,
            reason: sizing
                .blocking_reason
                .clone()
                .unwrap_or_else(|| "no measured share is admissible".to_owned()),
        };
    };
    // Among the shares the free compute can hold, the least memory needed.
    let least_memory = sizing
        .admissible()
        .zip(candidates)
        .filter(|(_, candidate)| candidate.compute.passed)
        .map(|(admissible, _)| admissible)
        .min_by(|(_, left), (_, right)| left.total_cmp(right));
    match least_memory {
        None => Rejection {
            test: RejectionTest::Compute,
            reason: format!(
                "no admissible share fits the free compute: the smallest admissible share {} \
                 needs {} per mille and {} per mille are free",
                smallest.share,
                smallest.share.per_mille(),
                gpu.share_per_mille_free
            ),
        },
        Some((share, memory_bytes)) => Rejection {
            test: RejectionTest::Memory,
            reason: format!(
                "no admissible share that fits the free compute fits the free memory: the \
                 least needed is {memory_bytes} bytes at share {share}, and {} bytes are free",
                gpu.memory_free_bytes
            ),
        },
    }
}

/// Refuse a request whose schema is not the expected one.
pub(super) fn require_schema(what: &str, expected: &str, found: &str) -> AdmissionResult<()> {
    if found == expected {
        Ok(())
    } else {
        Err(AdmissionError::InvalidInput(format!(
            "{what} request: schema must be \"{expected}\", found \"{found}\""
        )))
    }
}

/// An SM count, when given, is at least one.
pub(super) fn require_sm_count(field: &str, sm_count: Option<u32>) -> AdmissionResult<()> {
    match sm_count {
        Some(0) => Err(AdmissionError::InvalidInput(format!(
            "{field} must be at least 1"
        ))),
        _ => Ok(()),
    }
}

/// Only the `schema` of a request, read before the rest.
#[derive(Deserialize)]
struct SchemaOnly {
    #[serde(default)]
    schema: Option<String>,
}

/// Read a JSON request of the expected schema.
///
/// The schema is checked first, on its own, so that a request of another
/// version is refused for its version and not for whichever of its fields
/// this version does not know.
fn read_request<T: DeserializeOwned>(what: &str, schema: &str, text: &str) -> AdmissionResult<T> {
    let invalid =
        |detail: String| AdmissionError::InvalidInput(format!("{what} request: {detail}"));
    let found: SchemaOnly = serde_json::from_str(text)
        .map_err(|error| invalid(format!("not a JSON object with a `schema`: {error}")))?;
    match found.schema {
        None => {
            return Err(invalid(format!(
                "`schema` is missing; expected \"{schema}\""
            )));
        }
        Some(found) => require_schema(what, schema, &found)?,
    }
    let mut deserializer = serde_json::Deserializer::from_str(text);
    serde_path_to_error::deserialize(&mut deserializer).map_err(|error| {
        let path = error.path().to_string();
        invalid(format!("{path}: {}", error.inner()))
    })
}

/// Write a response as JSON. A response holds no NaN, so a failure here is
/// a quantity that should not have been computed.
fn write_response<T: Serialize>(what: &str, response: &T) -> AdmissionResult<String> {
    serde_json::to_string(response).map_err(|error| {
        AdmissionError::Numerical(format!("the {what} response cannot be written: {error}"))
    })
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::super::curves::{ShareCurveEntry, ShareCurvesFile};
    use super::super::test_support::*;
    use super::*;

    fn worker(worker: WorkerKind, curves: ShareCurves, sla: Sla) -> WorkerRequest {
        WorkerRequest {
            worker,
            curves,
            sla,
            arrivals: ArrivalProcess::Deterministic,
            reliability: None,
            sizing: Sizing::default(),
            itl_policy: ItlPolicy::default(),
            handoff_rate_rps: None,
            prefill_share: None,
        }
    }

    fn evaluate_request(candidate: WorkerRequest) -> EvaluateRequest {
        EvaluateRequest {
            schema: EVALUATE_REQUEST_SCHEMA.to_owned(),
            sm_count: None,
            candidate,
        }
    }

    /// The request under Poisson arrivals with the target τ_min = 1 h.
    fn queueing(request: WorkerRequest) -> WorkerRequest {
        WorkerRequest {
            arrivals: ArrivalProcess::Poisson,
            reliability: Some(one_hour()),
            ..request
        }
    }

    /// The decode worker of the round model at R = 10 requests/s: 60 GB at
    /// share 0.2 and 30 GB at share 0.4 (see `trade_off_curves`).
    fn decode_candidate() -> WorkerRequest {
        worker(WorkerKind::Decode, trade_off_curves(), trade_off_sla())
    }

    /// The Qwen3-4B-sized model as an aggregated engine under Poisson
    /// arrivals.
    fn qwen3_4b_candidate(shares: &[f64]) -> WorkerRequest {
        queueing(worker(
            WorkerKind::Aggregated,
            qwen3_4b_curves(shares),
            qwen3_4b_sla(),
        ))
    }

    /// `(ϕ, GB)` for each resident.
    fn admit_request(
        gpu: GpuSpec,
        residents: &[(f64, f64)],
        candidate: WorkerRequest,
    ) -> AdmitRequest {
        AdmitRequest {
            schema: ADMIT_REQUEST_SCHEMA.to_owned(),
            gpu,
            residents: residents
                .iter()
                .map(|&(phi, gigabytes)| Resident {
                    share: share(phi),
                    memory_bytes: gigabytes * GB,
                })
                .collect(),
            candidate,
        }
    }

    /// The Qwen3-4B-sized model through `evaluate`: every measured share is
    /// reported, the smallest admitted share is 0.20, and share 0.15 is
    /// reported with the reliability target that rejects it (τ̄ ≈ 34 min,
    /// against 1 h).
    #[test]
    fn evaluate_sizes_an_aggregated_engine_at_every_measured_share() {
        let mut request = evaluate_request(qwen3_4b_candidate(&[0.20, 0.15]));
        request.sm_count = Some(148);
        let response = evaluate(&request).unwrap();

        assert_eq!(response.schema, EVALUATE_RESPONSE_SCHEMA);
        assert_eq!(response.sizing.worker, WorkerKind::Aggregated);
        assert_eq!(response.identity, *request.candidate.curves.identity());
        assert_eq!(response.workload, request.candidate.curves.workload());
        assert_eq!(response.sizing.handoff, None);
        assert_eq!(response.sizing.options, [share(0.20)]);
        assert_eq!(
            (
                &response.sizing.blocking_check,
                &response.sizing.blocking_reason
            ),
            (&None, &None)
        );

        let [overpack, optimal] = response.sizing.shares.as_slice() else {
            panic!("both measured shares are reported");
        };
        assert_eq!((overpack.share, optimal.share), (share(0.15), share(0.20)));
        assert!(!overpack.verdict.admissible && optimal.verdict.admissible);
        assert_eq!(
            overpack.verdict.blocking_check.as_deref(),
            Some("mean_time_to_violation_s")
        );
        // At R = 0.1 both shares have n_c < 1 and a decode batch of one, so
        // T_eff = T_p,max + OSL · F_d^GPU: 0.415 + 256 × 0.0198 = 5.4838 s
        // at 0.15 and 0.269 + 256 × 0.015 = 4.109 s at 0.20. Then
        // l_max = ⌊(20 − 0.415) / 5.4838⌋ = ⌊3.57⌋ = 3 and
        // ⌊(20 − 0.269) / 4.109⌋ = ⌊4.80⌋ = 4.
        assert_eq!(
            (
                overpack.queue.map(|queue| queue.ceiling),
                optimal.queue.map(|queue| queue.ceiling)
            ),
            (Some(3), Some(4))
        );
        assert!(!optimal.queue.unwrap().capped && !optimal.oscillated);
        assert_eq!(
            (optimal.prefill_batch, optimal.decode_batch),
            (Some(1), Some(1))
        );
        // ⌈0.15 × 148⌉ = ⌈22.2⌉ = 23 SMs.
        assert_eq!(overpack.sm_count, Some(23));
    }

    /// A prefill worker of the round model under Poisson arrivals at
    /// R = 10 requests/s with TTFT_max = 1 s:
    ///
    /// | ϕ   | T_p   | ρ = R T_p | l_max = ⌊1 / T_p⌋ − 1 | handoff 1 / T_p |
    /// |-----|-------|-----------|------------------------|-----------------|
    /// | 0.2 | 50 ms | 0.5       | 19                     | 20 requests/s   |
    /// | 0.4 | 20 ms | 0.2       | 49                     | 50 requests/s   |
    ///
    /// Both are admissible. Share 0.4 needs the same 10.9 GB and hands off
    /// faster, so share 0.2 is the only option.
    #[test]
    fn evaluate_sizes_a_prefill_worker_at_every_measured_share() {
        let request = evaluate_request(queueing(worker(
            WorkerKind::Prefill,
            trade_off_curves(),
            trade_off_sla(),
        )));
        let response = evaluate(&request).unwrap();

        assert_eq!(response.sizing.worker, WorkerKind::Prefill);
        assert!(
            response
                .sizing
                .shares
                .iter()
                .all(|report| report.verdict.admissible)
        );
        let utilization: Vec<_> = response
            .sizing
            .shares
            .iter()
            .map(|report| report.utilization.unwrap())
            .collect();
        assert_eq!(utilization, [0.5, 0.2]);
        assert_eq!(response.sizing.shares[0].queue.unwrap().ceiling, 19);
        assert!(response.sizing.shares.iter().all(|report| {
            report.queue.unwrap().reliability.is_some()
                && report.prefill_batch == Some(1)
                && report.decode_batch.is_none()
                && report.memory.unwrap().total_bytes == 10.9 * GB
        }));

        assert_eq!(response.sizing.options, [share(0.2)]);
        assert_eq!(
            response.sizing.options_with_memory().collect::<Vec<_>>(),
            [(share(0.2), 10.9 * GB)]
        );
    }

    /// A decode worker is sized for a handoff rate, and the request says
    /// which. With the round model (b_d = ⌈rate × 100 × F_d⌉, K_d = 10 GB +
    /// b_d × 1 GB):
    ///
    /// - Deterministic arrivals: the arrival rate, 10 requests/s. b_d = 50
    ///   and 20: 60 GB and 30 GB.
    /// - Poisson arrivals downstream of prefill share 0.2: 1 / 0.05 s = 20
    ///   requests/s. b_d = ⌈98.6⌉ = 99 and ⌈38.6⌉ = 39: 109 GB and
    ///   49 GB. The pessimistic rate doubles the batch.
    /// - A rate given outright, 12.5 requests/s: b_d = ⌈61.625⌉ = 62 and
    ///   ⌈24.125⌉ = 25.
    #[test]
    fn evaluate_sizes_a_decode_worker_for_its_handoff_rate() {
        let batches = |response: &EvaluateResponse| -> Vec<u32> {
            response
                .sizing
                .shares
                .iter()
                .map(|report| report.decode_batch.unwrap())
                .collect()
        };
        let memory = |response: &EvaluateResponse| -> Vec<f64> {
            response
                .sizing
                .options_with_memory()
                .map(|(_, memory_bytes)| memory_bytes)
                .collect()
        };

        let deterministic = evaluate(&evaluate_request(decode_candidate())).unwrap();
        assert_eq!(
            deterministic.sizing.handoff,
            Some(Handoff {
                rate_rps: 10.0,
                basis: HandoffBasis::ArrivalRate,
                prefill_share: None,
            })
        );
        assert_eq!(batches(&deterministic), [50, 20]);
        assert_eq!(deterministic.sizing.options, [share(0.2), share(0.4)]);
        assert_eq!(memory(&deterministic), [60.0 * GB, 30.0 * GB]);

        let downstream = evaluate(&evaluate_request(WorkerRequest {
            prefill_share: Some(share(0.2)),
            ..queueing(decode_candidate())
        }))
        .unwrap();
        assert_eq!(
            downstream.sizing.handoff,
            Some(Handoff {
                rate_rps: 20.0,
                basis: HandoffBasis::PrefillServiceTime,
                prefill_share: Some(share(0.2)),
            })
        );
        assert_eq!(batches(&downstream), [99, 39]);
        assert_eq!(memory(&downstream), [109.0 * GB, 49.0 * GB]);

        // A decode worker has no queue, so a reliability target is not
        // needed to size it.
        let given = evaluate(&evaluate_request(WorkerRequest {
            arrivals: ArrivalProcess::Poisson,
            handoff_rate_rps: Some(12.5),
            ..decode_candidate()
        }))
        .unwrap();
        assert_eq!(given.sizing.handoff.unwrap().basis, HandoffBasis::Given);
        assert_eq!(batches(&given), [62, 25]);
    }

    /// The handoff fields are refused wherever they would be ignored or
    /// ambiguous.
    #[test]
    fn evaluate_refuses_a_handoff_it_cannot_apply() {
        let neither = message(evaluate(&evaluate_request(queueing(decode_candidate()))));
        assert!(
            neither.contains("needs handoff_rate_rps or prefill_share"),
            "{neither}"
        );

        let both = message(evaluate(&evaluate_request(WorkerRequest {
            handoff_rate_rps: Some(20.0),
            prefill_share: Some(share(0.2)),
            ..queueing(decode_candidate())
        })));
        assert!(both.contains("not both"), "{both}");

        let no_queue = message(evaluate(&evaluate_request(WorkerRequest {
            prefill_share: Some(share(0.2)),
            ..decode_candidate()
        })));
        assert!(
            no_queue.contains("under deterministic arrivals"),
            "{no_queue}"
        );

        let unmeasured = message(evaluate(&evaluate_request(WorkerRequest {
            prefill_share: Some(share(0.3)),
            ..queueing(decode_candidate())
        })));
        assert!(unmeasured.contains("not a measured share"), "{unmeasured}");

        for kind in [WorkerKind::Aggregated, WorkerKind::Prefill] {
            let misplaced = message(evaluate(&evaluate_request(WorkerRequest {
                worker: kind,
                handoff_rate_rps: Some(20.0),
                ..decode_candidate()
            })));
            assert!(
                misplaced.contains("applies only to a decode worker"),
                "{misplaced}"
            );
        }

        // A target with deterministic arrivals is refused for a decode
        // worker as it is for the others.
        let target = reliability_message(evaluate(&evaluate_request(WorkerRequest {
            reliability: Some(one_hour()),
            ..decode_candidate()
        })));
        assert!(target.contains("only to poisson arrivals"), "{target}");

        let no_sms = message(evaluate(&EvaluateRequest {
            sm_count: Some(0),
            ..evaluate_request(decode_candidate())
        }));
        assert!(no_sms.contains("sm_count must be at least 1"), "{no_sms}");
    }

    /// "No admissible share" is a response, for each worker kind: every
    /// share is still reported, there is no option, and the response names
    /// what blocks the largest measured share.
    ///
    /// - Aggregated: the Qwen3-4B-sized model measured at share 0.15 only,
    ///   where the
    ///   reliability target fails.
    /// - Prefill: TTFT_max = 10 ms, below T_p = 20 ms at the largest share.
    /// - Decode: ITL_max = 1 ms, below F_d^real = 19.3 ms at the largest
    ///   share.
    #[test]
    fn no_admissible_share_is_a_response_for_every_worker_kind() {
        let cases = [
            (qwen3_4b_candidate(&[0.15]), "mean_time_to_violation_s"),
            (
                worker(
                    WorkerKind::Prefill,
                    trade_off_curves(),
                    sla(10.0, 0.01, 0.1),
                ),
                "ttft_ceiling",
            ),
            (
                worker(
                    WorkerKind::Decode,
                    trade_off_curves(),
                    sla(10.0, 1.0, 0.001),
                ),
                "itl_ceiling",
            ),
        ];
        for (candidate, blocking_check) in cases {
            let kind = candidate.worker;
            let request = evaluate_request(candidate);
            let response = evaluate(&request).unwrap();
            assert_eq!(response.sizing.worker, kind);
            assert_eq!(
                response.sizing.shares.len(),
                request.candidate.curves.shares().len()
            );
            assert!(
                response
                    .sizing
                    .shares
                    .iter()
                    .all(|report| !report.verdict.admissible)
            );
            assert!(response.sizing.options.is_empty(), "{kind:?}");
            assert_eq!(
                response.sizing.blocking_check.as_deref(),
                Some(blocking_check)
            );
            let reason = response.sizing.blocking_reason.as_deref().unwrap();
            assert!(
                reason.starts_with("no measured share is admissible"),
                "{reason}"
            );

            // The JSON entry point answers too, and leaves the share out.
            let json = evaluate_json(&serde_json::to_string(&request).unwrap()).unwrap();
            let value: Value = serde_json::from_str(&json).unwrap();
            assert_eq!(value["options"], json!([]));
            assert_eq!(value["blocking_check"], json!(blocking_check));
        }
    }

    /// A queue ceiling above the largest supported one is evaluated at that
    /// maximum, and the response says so in a field and in a note.
    ///
    /// F_p = 5 ms, TTFT_max = 20 s: l_max = ⌊20 / 0.005⌋ − 1 = 3999, above
    /// 1023. ρ = 10 × 0.005 = 0.05.
    #[test]
    fn evaluate_reports_a_capped_queue_ceiling() {
        let curves = curves(
            round_workload(),
            ROUND_GAMMA,
            vec![flat_entry(0.2, 10.0 * GB, 0.005, 0.0493)],
        );
        let request = evaluate_request(queueing(worker(
            WorkerKind::Prefill,
            curves,
            sla(10.0, 20.0, 0.1),
        )));
        let response = evaluate(&request).unwrap();
        let report = &response.sizing.shares[0];
        assert!(
            report.verdict.admissible,
            "{:?}",
            report.verdict.blocking_reason
        );
        let queue = report.queue.unwrap();
        assert_eq!(queue.ceiling, 3999);
        assert!(queue.capped);
        assert_eq!(
            queue.reliability.unwrap().l_max(),
            super::super::queueing::MAX_QUEUE_CEILING
        );
        let [note] = report.notes.as_slice() else {
            panic!("one note: {:?}", report.notes);
        };
        assert!(
            note.contains("l_max = 3999") && note.contains("1023"),
            "{note}"
        );
    }

    /// A measurement that is valid but surprising is passed on with the
    /// result: here a client-observed decode time shorter than the device
    /// time.
    #[test]
    fn curve_warnings_are_passed_on() {
        let curves = ShareCurves::try_from(ShareCurvesFile {
            shares: vec![ShareCurveEntry {
                decode_gpu_s: Some(vec![0.06; 2]),
                ..flat_entry(0.2, 10.0 * GB, 0.05, 0.0493)
            }],
            ..ShareCurvesFile::from(trade_off_curves())
        })
        .unwrap();
        let candidate = worker(WorkerKind::Decode, curves, trade_off_sla());
        let response = evaluate(&evaluate_request(candidate.clone())).unwrap();
        assert_eq!(
            response.curve_warnings.len(),
            2,
            "{:?}",
            response.curve_warnings
        );
        assert!(response.curve_warnings[0].contains("shorter than"));

        let admitted = admit(&admit_request(GPU_100_GB, &[], candidate)).unwrap();
        assert_eq!(admitted.evaluation.curve_warnings, response.curve_warnings);
    }

    /// On an empty GPU the candidate is placed with its smallest admissible
    /// share, and both tests are reported for every admissible share.
    #[test]
    fn admit_places_the_smallest_admissible_share_that_passes_both_tests() {
        let response = admit(&admit_request(GPU_100_GB, &[], decode_candidate())).unwrap();
        assert_eq!(response.schema, ADMIT_RESPONSE_SCHEMA);
        assert!(response.admitted);
        assert_eq!(response.rejection, None);
        assert_eq!(response.placement, Some(share(0.2)));
        let placed = &response.evaluation.sizing.shares[0];
        assert_eq!(placed.share, share(0.2));
        assert_eq!(placed.memory.unwrap().total_bytes, 60.0 * GB);
        assert_eq!(placed.decode_batch, Some(50));
        assert_eq!(
            response.gpu,
            GpuOccupancy {
                share_per_mille_used: 0,
                share_per_mille_free: 1000,
                memory_used_bytes: 0,
                memory_free_bytes: 100_000_000_000,
            }
        );
        let fits: Vec<_> = response
            .candidates
            .iter()
            .map(|candidate| (candidate.share, candidate.fits))
            .collect();
        assert_eq!(fits, [(share(0.2), true), (share(0.4), true)]);
        let smallest = &response.candidates[0];
        assert_eq!(
            (
                smallest.compute.name.as_str(),
                smallest.memory.name.as_str()
            ),
            ("gpu_compute_per_mille", "gpu_memory_bytes")
        );
        assert_eq!(
            (smallest.compute.value, smallest.compute.limit),
            (200.0, 1000.0)
        );
        assert_eq!(
            (smallest.memory.value, smallest.memory.limit),
            (60.0e9, 100.0e9)
        );
        assert_eq!(response.evaluation.sizing.worker, WorkerKind::Decode);
    }

    /// Memory blocks the smallest share and a larger share is admitted. The
    /// GPU holds one resident with share 0.3 and 50 GB.
    ///
    /// - Share 0.2: 0.3 + 0.2 = 0.5 passes; 50 + 60 = 110 GB > 100 GB fails.
    /// - Share 0.4: 0.3 + 0.4 = 0.7 passes; 50 + 30 = 80 GB passes.
    #[test]
    fn admit_moves_up_the_curve_when_memory_blocks_the_smallest_share() {
        let response = admit(&admit_request(
            GPU_100_GB,
            &[(0.3, 50.0)],
            decode_candidate(),
        ))
        .unwrap();
        assert!(response.admitted);
        assert_eq!(response.placement, Some(share(0.4)));
        let placed = &response.evaluation.sizing.shares[1];
        assert_eq!(placed.share, share(0.4));
        assert_eq!(placed.memory.unwrap().total_bytes, 30.0 * GB);

        let [smallest, larger] = response.candidates.as_slice() else {
            panic!("two admissible shares");
        };
        assert!(smallest.compute.passed && !smallest.memory.passed && !smallest.fits);
        assert_eq!(
            (smallest.compute.value, smallest.memory.value),
            (500.0, 110.0e9)
        );
        assert!(larger.compute.passed && larger.memory.passed && larger.fits);
        assert_eq!((larger.compute.value, larger.memory.value), (700.0, 80.0e9));
        assert_eq!(
            (
                response.gpu.share_per_mille_free,
                response.gpu.memory_free_bytes
            ),
            (700, 50_000_000_000)
        );
    }

    /// A candidate that is turned away names the test, and each admissible
    /// share reports both tests:
    ///
    /// - Compute: a resident with share 0.9 and 1 GB leaves 0.1 of the SMs.
    ///   0.9 + 0.2 and 0.9 + 0.4 both exceed 1, though 61 GB and
    ///   31 GB both fit.
    /// - Memory: a resident with share 0.1 and 80 GB leaves 20 GB. Both
    ///   shares fit the SMs; 80 + 60 = 140 GB and 80 + 30 = 110 GB both
    ///   exceed 100 GB.
    /// - SLA: with ITL_max = 1 ms no share is admissible, so nothing is
    ///   tested against the GPU.
    #[test]
    fn admit_names_the_test_that_turns_a_candidate_away() {
        let tight_itl = worker(
            WorkerKind::Decode,
            trade_off_curves(),
            sla(10.0, 1.0, 0.001),
        );
        let cases = [
            (
                &[(0.9, 1.0)][..],
                decode_candidate(),
                RejectionTest::Compute,
                Some((false, true)),
                "needs 200 per mille and 100 per mille are free",
            ),
            (
                &[(0.1, 80.0)],
                decode_candidate(),
                RejectionTest::Memory,
                Some((true, false)),
                "the least needed is 30000000000 bytes at share 0.400, and 20000000000 bytes are \
                 free",
            ),
            (
                &[],
                tight_itl,
                RejectionTest::Sla,
                None,
                "itl_ceiling failed",
            ),
        ];
        for (residents, candidate, test, passed, reason) in cases {
            let response = admit(&admit_request(GPU_100_GB, residents, candidate)).unwrap();
            assert!(!response.admitted, "{test:?}");
            assert_eq!(response.placement, None);
            match passed {
                Some((compute, memory)) => assert!(
                    !response.candidates.is_empty()
                        && response.candidates.iter().all(|candidate| {
                            (candidate.compute.passed, candidate.memory.passed) == (compute, memory)
                        }),
                    "{test:?}"
                ),
                None => assert!(response.candidates.is_empty()),
            }
            let rejection = response.rejection.unwrap();
            assert_eq!(rejection.test, test);
            assert!(rejection.reason.contains(reason), "{}", rejection.reason);
        }
    }

    /// The compute test is exact at the boundary. An aggregated engine
    /// admissible at share 0.1 joins nine residents at 0.1: 900 + 100 = 1000
    /// per mille, exactly one GPU. With ten residents the GPU is
    /// full: 1000 + 100 = 1100.
    ///
    /// The engine, by hand at R = 0.1 requests/s: T_p,max = 0.5 s ≤ 10 s;
    /// T_decode = 9.5 s; ν = 9.5 / 0.02 + 1 = 476; n_c = 256 / 476 < 1, so
    /// b_d = 1; u_p + u_d = 0.05 + 0.1 × 256 × 0.02 = 0.562 ≤ 1.
    #[test]
    fn the_compute_test_is_exact_at_one_gpu() {
        let curves = curves(
            qwen3_4b_curves(&[0.20]).workload(),
            QWEN3_4B_GAMMA,
            vec![ShareCurveEntry {
                phi: 0.1,
                fixed_overhead_bytes: GIB,
                prefill_chunk_s: None,
                batch: vec![1],
                mixed_s: Some(vec![0.5]),
                decode_gpu_s: Some(vec![0.02]),
                decode_real_s: Some(vec![0.02]),
            }],
        );
        let candidate = worker(WorkerKind::Aggregated, curves, qwen3_4b_sla());
        let tenths = [(0.1, 1.0); 10];

        let tenth = admit(&admit_request(GPU_100_GB, &tenths[..9], candidate.clone())).unwrap();
        assert!(tenth.admitted, "{:?}", tenth.rejection);
        assert_eq!(tenth.placement, Some(share(0.1)));
        let compute = &tenth.candidates[0].compute;
        assert_eq!(
            (compute.value, compute.limit, compute.passed),
            (1000.0, 1000.0, true)
        );

        let eleventh = admit(&admit_request(GPU_100_GB, &tenths, candidate)).unwrap();
        assert!(!eleventh.admitted);
        assert_eq!(eleventh.gpu.share_per_mille_free, 0);
        assert_eq!(eleventh.candidates[0].compute.value, 1100.0);
        assert_eq!(eleventh.rejection.unwrap().test, RejectionTest::Compute);
    }

    /// The memory test is exact to the byte, and rounds against the fit.
    /// A resident with 40 GB and the candidate's 60 GB are exactly 100 GB.
    #[test]
    fn the_memory_test_is_exact_to_the_byte() {
        let placed_share = |gpu: GpuSpec, resident_bytes: f64| {
            let mut request = admit_request(gpu, &[(0.1, 40.0)], decode_candidate());
            request.residents[0].memory_bytes = resident_bytes;
            admit(&request).unwrap().placement.unwrap()
        };
        // 40 GB + 60 GB = 100 GB: fits at the smallest share.
        assert_eq!(placed_share(GPU_100_GB, 40.0e9), share(0.2));
        // One byte less capacity: share 0.2 no longer fits, share 0.4 does.
        let one_byte_less = GpuSpec {
            hbm_bytes: 100.0e9 - 1.0,
            sm_count: None,
        };
        assert_eq!(placed_share(one_byte_less, 40.0e9), share(0.4));
        // Half a byte more on the resident is a whole byte.
        assert_eq!(placed_share(GPU_100_GB, 40.0e9 + 0.5), share(0.4));
        // A capacity of 100 GB and half a byte holds 100 GB.
        let half_a_byte_more = GpuSpec {
            hbm_bytes: 100.0e9 + 0.5,
            sm_count: None,
        };
        assert_eq!(placed_share(half_a_byte_more, 40.0e9), share(0.2));
    }

    /// A GPU or a resident that cannot be read is an error, not a
    /// rejection.
    #[test]
    fn admit_refuses_a_gpu_or_a_resident_it_cannot_read() {
        for hbm_bytes in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let gpu = GpuSpec {
                hbm_bytes,
                sm_count: None,
            };
            let error = message(admit(&admit_request(gpu, &[], decode_candidate())));
            assert!(error.contains("gpu.hbm_bytes"), "{error}");
        }
        let no_sms = GpuSpec {
            hbm_bytes: 100.0e9,
            sm_count: Some(0),
        };
        let error = message(admit(&admit_request(no_sms, &[], decode_candidate())));
        assert!(error.contains("gpu.sm_count must be at least 1"), "{error}");

        let mut request = admit_request(GPU_100_GB, &[(0.1, 1.0), (0.1, 1.0)], decode_candidate());
        request.residents[1].memory_bytes = -5.0;
        let error = message(admit(&request));
        assert!(error.contains("residents[1].memory_bytes"), "{error}");
    }

    /// The JSON entry points are the typed functions behind a parser and a
    /// writer: the same answer, and requests and responses that survive a
    /// round trip unchanged.
    #[test]
    fn json_entry_points_match_the_typed_functions_and_round_trip() {
        let request = evaluate_request(qwen3_4b_candidate(&[0.15, 0.20]));
        let request_json = serde_json::to_string(&request).unwrap();
        assert_eq!(
            serde_json::from_str::<EvaluateRequest>(&request_json).unwrap(),
            request
        );
        let response_json = evaluate_json(&request_json).unwrap();
        let response: EvaluateResponse = serde_json::from_str(&response_json).unwrap();
        assert_eq!(response, evaluate(&request).unwrap());
        assert_eq!(serde_json::to_string(&response).unwrap(), response_json);

        let request = admit_request(GPU_100_GB, &[(0.3, 50.0)], decode_candidate());
        let request_json = serde_json::to_string(&request).unwrap();
        assert_eq!(
            serde_json::from_str::<AdmitRequest>(&request_json).unwrap(),
            request
        );
        let response_json = admit_json(&request_json).unwrap();
        let response: AdmitResponse = serde_json::from_str(&response_json).unwrap();
        assert_eq!(response, admit(&request).unwrap());
        assert_eq!(serde_json::to_string(&response).unwrap(), response_json);
    }

    /// A request written by hand, with only the required fields, in the
    /// units the field names give. Defaults: nominal sizing, the mean ITL
    /// policy, no SM count, no residents.
    #[test]
    fn a_minimal_hand_written_request_is_read() {
        let curves = json!({
            "schema": "aisim-share-curves/v1",
            "identity": {"model": "test-model", "hardware": "test-gpu"},
            "workload": {"isl": 900, "osl": 100, "chunk_tokens": 900},
            "kv_bytes_per_token": 1.0e6,
            "shares": [
                {"phi": 0.2, "fixed_overhead_bytes": 10.0e9, "batch": [1, 128],
                 "decode_real_s": [0.0493, 0.0493]},
                {"phi": 0.4, "fixed_overhead_bytes": 10.0e9, "batch": [1, 128],
                 "decode_real_s": [0.0193, 0.0193]},
            ],
        });
        let sla = json!({"rate_rps": 10.0, "ttft_max_s": 1.0, "itl_max_s": 0.1});
        let evaluated: Value = serde_json::from_str(
            &evaluate_json(
                &json!({
                    "schema": "aisim-colocation-evaluate-request/v1",
                    "candidate": {
                        "worker": "decode",
                        "curves": curves,
                        "sla": sla,
                        "arrivals": "deterministic",
                    },
                })
                .to_string(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(evaluated["schema"], "aisim-colocation-evaluate/v1");
        assert_eq!(evaluated["options"], json!([0.2, 0.4]));
        assert_eq!(evaluated["handoff"]["basis"], "arrival_rate");
        assert_eq!(
            evaluated["shares"][1]["memory"]["total_bytes"],
            json!(30.0e9)
        );
        assert!(evaluated["shares"][0].get("sm_count").is_none());

        let admitted: Value = serde_json::from_str(
            &admit_json(
                &json!({
                    "schema": "aisim-colocation-admit-request/v1",
                    "gpu": {"hbm_bytes": 100.0e9, "sm_count": 148},
                    "candidate": {
                        "worker": "decode",
                        "curves": curves,
                        "sla": sla,
                        "arrivals": "deterministic",
                    },
                })
                .to_string(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(admitted["schema"], "aisim-colocation-admit/v1");
        assert_eq!(admitted["admitted"], json!(true));
        assert_eq!(admitted["placement"], json!(0.2));
        // ⌈0.2 × 148⌉ = 30 SMs.
        assert_eq!(admitted["evaluation"]["shares"][0]["sm_count"], json!(30));
    }

    /// An unknown field is refused wherever it is, and the error says
    /// where.
    #[test]
    fn unknown_fields_are_refused_with_their_path() {
        let evaluate_request: Value =
            serde_json::to_value(evaluate_request(decode_candidate())).unwrap();
        let admit_request: Value = serde_json::to_value(admit_request(
            GPU_100_GB,
            &[(0.3, 50.0)],
            decode_candidate(),
        ))
        .unwrap();
        assert!(evaluate_json(&evaluate_request.to_string()).is_ok());
        assert!(admit_json(&admit_request.to_string()).is_ok());

        let with = |request: &Value, pointer: &str, field: &str| {
            let mut request = request.clone();
            request
                .pointer_mut(pointer)
                .and_then(Value::as_object_mut)
                .unwrap_or_else(|| panic!("no object at {pointer}"))
                .insert(field.to_owned(), json!(1));
            request.to_string()
        };
        let cases = [
            ("", "max_gpus", "max_gpus"),
            ("/candidate", "hbm_bytes", "candidate"),
            ("/candidate/sla", "burst_rps", "candidate.sla"),
            ("/candidate/curves", "notes", "candidate.curves"),
            ("/candidate/curves/shares/0", "ttft_s", "candidate.curves"),
        ];
        for (pointer, field, path) in cases {
            let error = message(evaluate_json(&with(&evaluate_request, pointer, field)));
            assert!(error.starts_with("evaluate request: "), "{error}");
            assert!(error.contains(field) && error.contains(path), "{error}");
        }
        let cases = [
            ("", "pools", "pools"),
            ("/gpu", "hbm_gb", "gpu"),
            ("/residents/0", "name", "residents[0]"),
            ("/candidate", "sm_count", "candidate"),
            ("/candidate/sla", "burst_rps", "candidate.sla"),
        ];
        for (pointer, field, path) in cases {
            let error = message(admit_json(&with(&admit_request, pointer, field)));
            assert!(error.starts_with("admit request: "), "{error}");
            assert!(error.contains(field) && error.contains(path), "{error}");
        }

        // A field of the wrong type and a missing field are named too.
        let mut wrong_type = evaluate_request.clone();
        wrong_type["candidate"]["sla"]["rate_rps"] = json!("fast");
        let error = message(evaluate_json(&wrong_type.to_string()));
        assert!(error.contains("candidate.sla.rate_rps"), "{error}");
        let mut missing = evaluate_request.clone();
        missing["candidate"]
            .as_object_mut()
            .unwrap()
            .remove("arrivals");
        let error = message(evaluate_json(&missing.to_string()));
        assert!(error.contains("arrivals"), "{error}");
    }

    /// A request of another schema is refused for its schema, before any
    /// other field is read, by the JSON entry points and by the typed
    /// functions.
    #[test]
    fn an_unknown_schema_is_refused_before_anything_else() {
        let request = evaluate_request(decode_candidate());
        let mut newer: Value = serde_json::to_value(&request).unwrap();
        newer["schema"] = json!("aisim-colocation-evaluate-request/v3");
        // A field this version does not know must not be what is reported.
        newer["cost_per_gpu_hour"] = json!(1.0);
        let error = message(evaluate_json(&newer.to_string()));
        assert_eq!(
            error,
            "evaluate request: schema must be \"aisim-colocation-evaluate-request/v1\", found \
             \"aisim-colocation-evaluate-request/v3\""
        );

        // Another entry point's request is another schema.
        let error = message(admit_json(&serde_json::to_string(&request).unwrap()));
        assert!(
            error
                .starts_with("admit request: schema must be \"aisim-colocation-admit-request/v1\""),
            "{error}"
        );
        let error = message(plan_json(&serde_json::to_string(&request).unwrap()));
        assert!(
            error.starts_with("plan request: schema must be \"aisim-colocation-plan-request/v1\""),
            "{error}"
        );

        let mut missing: Value = serde_json::to_value(&request).unwrap();
        missing.as_object_mut().unwrap().remove("schema");
        let error = message(evaluate_json(&missing.to_string()));
        assert!(error.contains("`schema` is missing"), "{error}");

        for not_a_request in ["", "[]", "{\"schema\": 1}", "{\"schema\": "] {
            let error = message(evaluate_json(not_a_request));
            assert!(error.starts_with("evaluate request: "), "{error}");
        }

        // The typed functions check it as well.
        let error = message(evaluate(&EvaluateRequest {
            schema: ADMIT_REQUEST_SCHEMA.to_owned(),
            ..request
        }));
        assert!(error.contains("schema must be"), "{error}");
        let error = message(admit(&AdmitRequest {
            schema: String::new(),
            ..admit_request(GPU_100_GB, &[], decode_candidate())
        }));
        assert!(error.contains("schema must be"), "{error}");
    }

    /// The same request gives the same bytes, and the order of the shares
    /// in the curve document does not matter: they are reported ascending.
    #[test]
    fn responses_do_not_depend_on_the_order_of_the_curve_document() {
        let ascending = evaluate_request(qwen3_4b_candidate(&[0.15, 0.20, 0.50, 1.00]));
        let shuffled = evaluate_request(qwen3_4b_candidate(&[0.50, 0.15, 1.00, 0.20]));
        let first = evaluate_json(&serde_json::to_string(&ascending).unwrap()).unwrap();
        let again = evaluate_json(&serde_json::to_string(&ascending).unwrap()).unwrap();
        let reordered = evaluate_json(&serde_json::to_string(&shuffled).unwrap()).unwrap();
        assert_eq!(first, again);
        assert_eq!(first, reordered);

        let response: EvaluateResponse = serde_json::from_str(&first).unwrap();
        let shares: Vec<u16> = response
            .sizing
            .shares
            .iter()
            .map(|report| report.share.per_mille())
            .collect();
        assert_eq!(shares, [150, 200, 500, 1000]);
        // Shares 0.50 and 1.00 are admissible with the memory of share
        // 0.20, so they are dominated.
        assert_eq!(response.sizing.options, [share(0.20)]);
    }

    /// Each share reports the time one request occupies the worker: `T_eff`
    /// for an aggregated engine (4.109 s for the Qwen3-4B-sized model at
    /// 0.20, not its 0.269 s prefill), `T_p` for a prefill worker, and none
    /// for a decode worker. It does not depend on the arrival process.
    #[test]
    fn every_share_reports_the_occupancy_time_of_one_request() {
        let occupancy = |candidate: WorkerRequest| -> Vec<Option<f64>> {
            evaluate(&evaluate_request(candidate))
                .unwrap()
                .sizing
                .shares
                .iter()
                .map(|report| report.occupancy_time_s)
                .collect()
        };

        let aggregated = occupancy(qwen3_4b_candidate(&[0.15, 0.20]));
        assert!(aggregated.iter().all(Option::is_some), "{aggregated:?}");

        let prefill = worker(WorkerKind::Prefill, trade_off_curves(), trade_off_sla());
        assert_eq!(occupancy(prefill.clone()), [Some(0.05), Some(0.02)]);
        assert_eq!(occupancy(queueing(prefill)), [Some(0.05), Some(0.02)]);

        assert_eq!(occupancy(decode_candidate()), [None, None]);

        // It is a field of the share in the JSON, beside the verdict.
        let json = evaluate_json(
            &serde_json::to_string(&evaluate_request(qwen3_4b_candidate(&[0.20]))).unwrap(),
        )
        .unwrap();
        let value: Value = serde_json::from_str(&json).unwrap();
        let reported = value["shares"][0]["occupancy_time_s"].as_f64().unwrap();
        assert_within(reported, 4.109, 1e-12);
    }

    /// A share that is admissible under Poisson arrivals keeps its worker
    /// below saturation: `rate_rps × occupancy_time_s < 1`, which is
    /// ρ_agg < 1 for an aggregated engine and ρ < 1 for a prefill
    /// worker.
    ///
    /// The product is formed here, from the two reported values, and not
    /// read from the reported utilization. The rates run from idle to past
    /// saturation, so both outcomes occur for both worker kinds.
    #[test]
    fn an_admissible_share_under_poisson_arrivals_is_below_saturation() {
        let workers = [
            (
                WorkerKind::Aggregated,
                qwen3_4b_curves(&[0.15, 0.20, 0.50, 1.00]),
            ),
            (
                WorkerKind::Prefill,
                qwen3_4b_curves(&[0.15, 0.20, 0.50, 1.00]),
            ),
            (WorkerKind::Prefill, trade_off_curves()),
        ];
        let rates = [
            0.01, 0.05, 0.1, 0.2, 0.24, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 19.0, 30.0, 60.0,
        ];
        let (mut admissible, mut saturated) = (0, 0);
        for (kind, curves) in workers {
            for rate_rps in rates {
                let request = evaluate_request(queueing(worker(
                    kind,
                    curves.clone(),
                    sla(rate_rps, 20.0, 0.1),
                )));
                let response = evaluate(&request).unwrap();
                for report in &response.sizing.shares {
                    let Some(occupancy_time_s) = report.occupancy_time_s else {
                        // An engine whose prefill alone exceeds the arrival
                        // interval has no cycle, and so no occupancy time.
                        assert_eq!(kind, WorkerKind::Aggregated);
                        assert!(!report.verdict.admissible);
                        saturated += 1;
                        continue;
                    };
                    let load = rate_rps * occupancy_time_s;
                    if report.verdict.admissible {
                        admissible += 1;
                        assert!(
                            load < 1.0,
                            "{kind:?} share {} at {rate_rps} requests/s: load {load}",
                            report.share
                        );
                    } else if load >= 1.0 {
                        saturated += 1;
                    }
                }
            }
        }
        assert!(
            admissible > 20 && saturated > 20,
            "{admissible} admissible, {saturated} saturated"
        );
    }

    /// The shares of a response depend only on the curve document: the same
    /// shares, ascending, for every worker kind, rate and arrival process,
    /// whether a share is admissible, blocked, or was not measured for the
    /// worker. A caller that calls again when the rate changes can index
    /// them. The workload is repeated in every response.
    ///
    /// The document here lists its shares out of order, share 0.1 has no
    /// prefill time and share 0.3 has no decode series.
    #[test]
    fn the_reported_shares_depend_only_on_the_curve_document() {
        let mut no_prefill = flat_entry(0.1, 10.0 * GB, 0.05, 0.0493);
        no_prefill.prefill_chunk_s = None;
        let mut no_decode = flat_entry(0.3, 10.0 * GB, 0.03, 0.0293);
        no_decode.batch = Vec::new();
        no_decode.decode_real_s = None;
        let curves = curves(
            round_workload(),
            ROUND_GAMMA,
            vec![
                flat_entry(0.4, 10.0 * GB, 0.02, 0.0193),
                no_decode,
                flat_entry(0.2, 10.0 * GB, 0.05, 0.0493),
                no_prefill,
            ],
        );

        let mut outcomes = std::collections::BTreeSet::new();
        for kind in [WorkerKind::Prefill, WorkerKind::Decode] {
            // From a rate every measured share carries to one none does.
            for rate_rps in [0.5, 10.0, 30.0, 400.0] {
                for arrivals in [ArrivalProcess::Deterministic, ArrivalProcess::Poisson] {
                    let mut candidate = worker(kind, curves.clone(), sla(rate_rps, 1.0, 0.1));
                    if arrivals == ArrivalProcess::Poisson {
                        candidate = queueing(candidate);
                        if kind == WorkerKind::Decode {
                            candidate.handoff_rate_rps = Some(rate_rps);
                        }
                    }
                    let response = evaluate(&evaluate_request(candidate)).unwrap();
                    let shares: Vec<(Share, u16)> = response
                        .sizing
                        .shares
                        .iter()
                        .map(|report| (report.share, report.share.per_mille()))
                        .collect();
                    assert_eq!(
                        shares,
                        [
                            (share(0.1), 100),
                            (share(0.2), 200),
                            (share(0.3), 300),
                            (share(0.4), 400)
                        ],
                        "{kind:?} at {rate_rps} requests/s"
                    );
                    assert_eq!(response.workload, round_workload());
                    for report in &response.sizing.shares {
                        outcomes.insert((
                            kind,
                            report.share.per_mille(),
                            report.verdict.admissible,
                            report.verdict.blocking_check.clone(),
                        ));
                    }
                }
            }
        }
        // The list held shares in every state: admissible, blocked by a
        // check, blocked by a missing series, and blocked by a batch past
        // the measured range (400 requests/s × 100 tokens × 19.3 ms = 772
        // requests in decode, and the curve stops at 128).
        for (kind, per_mille, admissible, blocking_check) in [
            (WorkerKind::Prefill, 200, true, None),
            (WorkerKind::Prefill, 200, false, Some("prefill_utilization")),
            (WorkerKind::Prefill, 100, false, Some("missing_measurement")),
            (WorkerKind::Decode, 400, true, None),
            (WorkerKind::Decode, 300, false, Some("missing_measurement")),
            (
                WorkerKind::Decode,
                400,
                false,
                Some("batch_beyond_measured"),
            ),
        ] {
            let expected = (
                kind,
                per_mille,
                admissible,
                blocking_check.map(str::to_owned),
            );
            assert!(outcomes.contains(&expected), "{expected:?} in {outcomes:?}");
        }

        // The workload is in the JSON under the names of the curve file.
        let request = evaluate_request(worker(WorkerKind::Prefill, curves, trade_off_sla()));
        let json = evaluate_json(&serde_json::to_string(&request).unwrap()).unwrap();
        let value: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(
            value["workload"],
            json!({"isl": 900, "osl": 100, "chunk_tokens": 900})
        );
    }

    /// A document every worker kind can be sized from, with a share in each
    /// state a worker can find one in. Times do not depend on the batch,
    /// which is measured to 128.
    ///
    /// | ϕ    | F_p = F_mixed | F_d^real = F_d^gpu | what is missing        |
    /// |------|---------------|--------------------|------------------------|
    /// | 0.05 | 300 ms        | 200 ms             | nothing                |
    /// | 0.1  | —             | 90 ms              | prefill and mixed time |
    /// | 0.2  | 50 ms         | 49.3 ms            | nothing                |
    /// | 0.3  | 30 ms         | —                  | every batch series     |
    /// | 0.4  | 20 ms         | 19.3 ms            | nothing                |
    fn every_state_curves() -> ShareCurves {
        let full = |phi, prefill_s: f64, decode_s: f64| ShareCurveEntry {
            mixed_s: Some(vec![prefill_s; 2]),
            decode_gpu_s: Some(vec![decode_s; 2]),
            ..flat_entry(phi, 10.0 * GB, prefill_s, decode_s)
        };
        let mut no_prefill = flat_entry(0.1, 10.0 * GB, 0.09, 0.09);
        no_prefill.prefill_chunk_s = None;
        let mut no_series = flat_entry(0.3, 10.0 * GB, 0.03, 0.0293);
        no_series.batch = Vec::new();
        no_series.decode_real_s = None;
        curves(
            round_workload(),
            ROUND_GAMMA,
            vec![
                full(0.05, 0.3, 0.2),
                no_prefill,
                full(0.2, 0.05, 0.0493),
                no_series,
                full(0.4, 0.02, 0.0193),
            ],
        )
    }

    /// Every share that is not admissible names what blocks it, and an
    /// admissible share names nothing. The name is one of the documented
    /// ones, whether the block is a failed check, a missing series or
    /// a batch past the measured range, and it is the name the share's own
    /// verdict carries.
    #[test]
    fn every_inadmissible_share_names_what_blocks_it() {
        const DOCUMENTED: [&str; 12] = [
            "arrival_interval",
            "ttft_ceiling",
            "itl_ceiling",
            "itl_ceiling_mixed_pass",
            "duty_cycle",
            "stability",
            "queue_ceiling",
            "sla_survival_probability",
            "mean_time_to_violation_s",
            "prefill_utilization",
            "missing_measurement",
            "batch_beyond_measured",
        ];
        let curves = every_state_curves();
        let mut seen = std::collections::BTreeSet::new();
        let mut inadmissible = 0;
        for kind in [
            WorkerKind::Aggregated,
            WorkerKind::Prefill,
            WorkerKind::Decode,
        ] {
            // From a rate most shares carry to one no share carries.
            for rate_rps in [0.5, 4.0, 10.0, 30.0, 400.0] {
                for arrivals in [ArrivalProcess::Deterministic, ArrivalProcess::Poisson] {
                    for ttft_max_s in [1.0, 0.04] {
                        let mut candidate =
                            worker(kind, curves.clone(), sla(rate_rps, ttft_max_s, 0.1));
                        candidate.itl_policy = ItlPolicy::EveryGap;
                        if arrivals == ArrivalProcess::Poisson {
                            candidate = queueing(candidate);
                            if kind == WorkerKind::Decode {
                                candidate.handoff_rate_rps = Some(rate_rps);
                            }
                        }
                        let request = serde_json::to_string(&evaluate_request(candidate)).unwrap();
                        let response: Value =
                            serde_json::from_str(&evaluate_json(&request).unwrap()).unwrap();
                        let shares = response["shares"].as_array().unwrap();
                        assert_eq!(shares.len(), 5);
                        for report in shares {
                            let context = format!(
                                "{kind:?} at {rate_rps} requests/s, {arrivals:?}, share {}",
                                report["share"]
                            );
                            let verdict = &report["verdict"];
                            if verdict["admissible"] == json!(true) {
                                for field in ["blocking_check", "blocking_reason"] {
                                    assert!(verdict.get(field).is_none(), "{context}");
                                }
                                continue;
                            }
                            inadmissible += 1;
                            let name = verdict["blocking_check"]
                                .as_str()
                                .unwrap_or_else(|| panic!("no blocking_check: {context}"));
                            assert!(DOCUMENTED.contains(&name), "{name}: {context}");
                            let reason = verdict["blocking_reason"].as_str().unwrap();
                            assert!(!reason.is_empty(), "{context}");
                            // A failed comparison is named by its check.
                            let failed_check =
                                verdict["checks"].as_array().unwrap().iter().any(|check| {
                                    check["name"] == json!(name) && check["passed"] == json!(false)
                                });
                            let not_a_comparison =
                                ["missing_measurement", "batch_beyond_measured"].contains(&name);
                            assert_ne!(failed_check, not_a_comparison, "{name}: {context}");
                            seen.insert(name.to_owned());
                        }
                        // The worker's own block is that of its largest share.
                        if response["options"].as_array().unwrap().is_empty() {
                            assert_eq!(
                                response["blocking_check"], shares[4]["verdict"]["blocking_check"],
                                "{kind:?} at {rate_rps} requests/s"
                            );
                        }
                    }
                }
            }
        }
        assert!(inadmissible > 100, "{inadmissible}");
        for name in [
            "missing_measurement",
            "batch_beyond_measured",
            "arrival_interval",
            "ttft_ceiling",
            "itl_ceiling",
            "prefill_utilization",
            "queue_ceiling",
        ] {
            assert!(seen.contains(name), "{name} in {seen:?}");
        }
    }

    /// A worker needs only the SLA ceilings it reads: a prefill worker
    /// `ttft_max_s`, a decode worker `itl_max_s`, an aggregated engine
    /// both. The other ceiling may be left out, and the answer is then the
    /// one with it; when it is given it must still be a valid number. A
    /// ceiling the worker reads and does not find is an error that names
    /// it.
    #[test]
    fn a_worker_requires_only_the_ceilings_it_reads() {
        let curves = every_state_curves();
        let cases: [(WorkerKind, &str, &[&str], &[&str]); 3] = [
            (
                WorkerKind::Aggregated,
                "an aggregated engine",
                &["ttft_max_s", "itl_max_s"],
                &[],
            ),
            (
                WorkerKind::Prefill,
                "a prefill worker",
                &["ttft_max_s"],
                &["itl_max_s"],
            ),
            (
                WorkerKind::Decode,
                "a decode worker",
                &["itl_max_s"],
                &["ttft_max_s"],
            ),
        ];
        for (kind, reader, read, unread) in cases {
            let candidate = worker(kind, curves.clone(), sla(4.0, 1.0, 0.1));
            let request = serde_json::to_value(evaluate_request(candidate.clone())).unwrap();
            let run = |request: &Value| evaluate_json(&request.to_string());
            let complete = run(&request).unwrap();

            for field in read {
                let mut without = request.clone();
                without["candidate"]["sla"]
                    .as_object_mut()
                    .unwrap()
                    .remove(*field);
                assert_eq!(
                    run(&without).unwrap_err().to_string(),
                    format!("invalid co-location input: sla.{field} is required for {reader}"),
                );
            }
            for field in unread {
                let mut without = request.clone();
                without["candidate"]["sla"]
                    .as_object_mut()
                    .unwrap()
                    .remove(*field);
                assert_eq!(run(&without).unwrap(), complete, "{kind:?} without {field}");

                let mut invalid = request.clone();
                invalid["candidate"]["sla"][*field] = json!(-1.0);
                let error = run(&invalid).unwrap_err().to_string();
                assert!(error.contains(&format!("sla.{field} must be")), "{error}");
            }

            // The rate is required for every worker.
            let mut no_rate = request.clone();
            no_rate["candidate"]["sla"]
                .as_object_mut()
                .unwrap()
                .remove("rate_rps");
            let error = run(&no_rate).unwrap_err().to_string();
            assert!(error.contains("rate_rps"), "{error}");

            // `admit` sizes its candidate the same way.
            let mut admit =
                serde_json::to_value(admit_request(GPU_100_GB, &[], candidate)).unwrap();
            let sla = admit["candidate"]["sla"].as_object_mut().unwrap();
            sla.remove(read[0]);
            assert_eq!(
                admit_json(&admit.to_string()).unwrap_err().to_string(),
                format!(
                    "invalid co-location input: sla.{} is required for {reader}",
                    read[0]
                ),
            );
        }
    }

    /// A decode worker that is given its handoff rate does not read
    /// `sla.rate_rps`: the answer is the same at any rate. The field is
    /// still required and must be a valid rate.
    #[test]
    fn a_decode_worker_with_a_given_handoff_rate_ignores_the_arrival_rate() {
        let sized_at = |rate_rps: Value| {
            let mut candidate = decode_candidate();
            candidate.handoff_rate_rps = Some(10.0);
            let mut request = serde_json::to_value(evaluate_request(candidate)).unwrap();
            let sla = request["candidate"]["sla"].as_object_mut().unwrap();
            sla.remove("ttft_max_s");
            if rate_rps.is_null() {
                sla.remove("rate_rps");
            } else {
                sla.insert("rate_rps".to_owned(), rate_rps);
            }
            evaluate_json(&request.to_string())
        };
        let at_ten = sized_at(json!(10.0)).unwrap();
        assert_eq!(sized_at(json!(0.25)).unwrap(), at_ten);
        let value: Value = serde_json::from_str(&at_ten).unwrap();
        assert_eq!(value["handoff"]["rate_rps"], json!(10.0));
        assert_eq!(value["options"][0], json!(0.2));

        let error = sized_at(json!(0.0)).unwrap_err().to_string();
        assert!(error.contains("sla.rate_rps must be"), "{error}");
        let error = sized_at(Value::Null).unwrap_err().to_string();
        assert!(error.contains("rate_rps"), "{error}");
    }
}
