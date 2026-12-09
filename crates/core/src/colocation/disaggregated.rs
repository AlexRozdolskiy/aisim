// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Admission of disaggregated prefill and decode workers at each measured
//! share.
//!
//! Prefill and decode run as separate workers on separate slices. Each
//! evaluator fills one [`ShareReport`] per measured share, in ascending
//! order of ϕ, as the aggregated engine does: inputs checked at the request
//! boundary, then every share evaluated whether or not it is admissible.
//!
//! - [`PrefillWorker`] serves requests one prompt at a time, under
//!   deterministic or Poisson arrivals.
//! - [`DecodeWorker`] carries every request handed to it until its last
//!   token. It is sized at a handoff rate: `R` under deterministic arrivals,
//!   or [`pessimistic_handoff_rate_rps`] of the chosen prefill share when
//!   prefill queues, so that decode never queues behind a burst.
//!
//! The per-GPU compute and memory tests belong to the packing step.
//!
//! # Choices this module makes
//!
//! - **Prefill is not batched.** `F_p` is one chunk alone, so a worker that
//!   keeps up carries `b_p = ⌈R T_p⌉ = 1`; batched prefill is not modelled.
//! - **The arrival-interval ceiling is tested as a utilization**, `ρ ≤ 1`,
//!   which is the same test as `T_p ≤ 1/R`, so one quantity sits
//!   behind the zero-queueing ceiling, stability and `b_p`.
//! - **The inter-token ceiling is tested at the batch the worker carries.**
//!   The per-token time depends on the batch, so `F_d^real ≤ ITL_max` is
//!   tested once the batch is solved, not at a batch of one.
//! - **A queue ceiling above the largest one the chain is built for is
//!   evaluated at that maximum**, which can only lower survival: a pass is
//!   valid and a failure is reported as a conservative refusal.

use super::curves::{BatchSeries, ShareCurve, ShareCurves, Workload};
use super::error::{AdmissionError, AdmissionResult, CurveLookupError};
use super::fixed_point::{BatchFixedPoint, solve_batch_fixed_point};
use super::queueing::evaluate_reliability;
use super::types::{Arrivals, Check, Comparison, QueueReport, ShareReport, WorkerMemory};

/// `2^53`: every whole number below it is an exact `f64` and fits an `i64`.
const LARGEST_EXACT_COUNT: f64 = 9_007_199_254_740_992.0;

/// A dedicated prefill worker as its request gives it, checked at the
/// request boundary: the curves, and what the evaluation reads of the
/// request. Inter-token latency belongs to the decode worker.
pub(super) struct PrefillWorker<'a> {
    pub curves: &'a ShareCurves,
    /// `R`, in requests per second.
    pub rate_rps: f64,
    /// `TTFT_max`, in seconds.
    pub ttft_max_s: f64,
    pub arrivals: Arrivals<'a>,
    /// The largest queue ceiling the survival chain is built for.
    pub ceiling_cap: u32,
}

impl PrefillWorker<'_> {
    /// Evaluate the worker at every measured share, in ascending order of ϕ.
    ///
    /// With the service time `T_p = n_F F_p`, reported as the occupancy
    /// time, and the utilization `ρ = R T_p`:
    ///
    /// - **Deterministic arrivals**: `ρ ≤ 1`, which is `T_p ≤ 1/R`, and
    ///   `T_p ≤ TTFT_max`.
    /// - **Poisson arrivals**: stability `ρ < 1`; the queue ceiling
    ///   `l_max = ⌊TTFT_max / T_p⌋ − 1 ≥ 0`; and the reliability target on
    ///   the survival chain with tick `Δt = T_p` and `λ = ρ`. The chain is
    ///   built only when the first two hold.
    ///
    /// Memory is `K_p = K_oh + b_p γ ISL` with `b_p = ⌈R T_p⌉`, present with
    /// `b_p`, which is 1, or absent when the utilization check fails.
    /// Requests waiting in the queue have not been prefilled and hold no KV
    /// entries, so the queue adds nothing.
    ///
    /// A share without `prefill_chunk_s` is not admissible, with the reason
    /// `missing prefill_chunk_s`; it is not an error, because one curve file
    /// may serve only one deployment.
    pub fn evaluate(&self) -> AdmissionResult<Vec<ShareReport>> {
        self.curves
            .shares()
            .iter()
            .map(|curve| self.evaluate_share(curve))
            .collect()
    }

    fn evaluate_share(&self, curve: &ShareCurve) -> AdmissionResult<ShareReport> {
        let workload = self.curves.workload();
        let mut report = ShareReport::unevaluated(curve.share());
        let prefill_chunk_s = match curve.prefill_chunk_s() {
            Ok(prefill_chunk_s) => prefill_chunk_s,
            Err(error) => {
                report.verdict.block(error.name(), error.to_string());
                return Ok(report);
            }
        };
        let service_time_s = f64::from(workload.prefill_passes()) * prefill_chunk_s;
        let utilization = self.rate_rps * service_time_s;
        report.measured.prefill_chunk_s = Some(prefill_chunk_s);
        report.occupancy_time_s = Some(service_time_s);
        report.utilization = Some(utilization);

        let share = report.share;
        let verdict = &mut report.verdict;
        let keeps_up = match self.arrivals {
            Arrivals::Deterministic => {
                let keeps_up = verdict.record(Check::new(
                    "prefill_utilization",
                    utilization,
                    Comparison::AtMost,
                    1.0,
                ));
                verdict.record(Check::new(
                    "ttft_ceiling",
                    service_time_s,
                    Comparison::AtMost,
                    self.ttft_max_s,
                ));
                keeps_up
            }
            Arrivals::Poisson(target) => {
                let stable = verdict.record(Check::new(
                    "prefill_utilization",
                    utilization,
                    Comparison::LessThan,
                    1.0,
                ));
                let l_max = queue_ceiling(self.ttft_max_s, service_time_s)
                    .map_err(|error| error.scoped(format_args!("share {share}")))?;
                // Exact: `queue_ceiling` returns a whole number below 2^53.
                let within_ttft = verdict.record(Check::new(
                    "queue_ceiling",
                    l_max as f64,
                    Comparison::AtLeast,
                    0.0,
                ));
                let mut queue = QueueReport {
                    ceiling: l_max,
                    capped: false,
                    reliability: None,
                };
                if stable && within_ttft {
                    let capped = l_max > i64::from(self.ceiling_cap);
                    // In `0..=ceiling_cap`.
                    let evaluated_l_max = l_max.min(i64::from(self.ceiling_cap)) as u32;
                    let reliability =
                        evaluate_reliability(utilization, evaluated_l_max, service_time_s, target)
                            .map_err(|error| {
                                AdmissionError::from(error).scoped(format_args!("share {share}"))
                            })?;
                    let check = reliability.check();
                    if capped && !check.passed {
                        verdict.block(
                            check.name.clone(),
                            format!(
                                "{}; the survival chain was built for the largest supported \
                                 queue ceiling {evaluated_l_max} instead of l_max = {l_max}, so \
                                 this is a conservative refusal",
                                check.failure_reason()
                            ),
                        );
                    }
                    verdict.record(check);
                    if capped {
                        report.notes.push(format!(
                            "the queue ceiling l_max = {l_max} exceeds the largest supported \
                             ceiling; reliability was evaluated at {}. A lower ceiling can only \
                             lower survival, so a pass is valid and a failure is a conservative \
                             refusal",
                            reliability.l_max()
                        ));
                    }
                    queue.capped = capped;
                    queue.reliability = Some(reliability);
                }
                report.queue = Some(queue);
                stable
            }
        };

        if keeps_up {
            // ρ ≤ 1 here, so b_p = ⌈ρ⌉ = 1: prefill is not batched.
            let batch = 1;
            report.prefill_batch = Some(batch);
            report.memory = Some(WorkerMemory::new(
                curve.fixed_overhead_bytes(),
                prefill_kv_bytes(batch, self.curves.kv_bytes_per_token(), workload),
            ));
        }
        Ok(report)
    }
}

/// The most a queueing prefill worker can hand to decode,
/// `R_d^max = 1 / T_p`, for the [`ShareReport::occupancy_time_s`] of the
/// chosen prefill share: a busy prefill worker completes one request per
/// service time, however the arrivals bunch. A decode worker sized at this
/// rate never queues behind a burst.
pub fn pessimistic_handoff_rate_rps(prefill_service_time_s: f64) -> AdmissionResult<f64> {
    let rate_rps = 1.0 / prefill_service_time_s;
    if prefill_service_time_s > 0.0 && rate_rps.is_finite() && rate_rps > 0.0 {
        Ok(rate_rps)
    } else {
        Err(AdmissionError::InvalidInput(format!(
            "prefill_service_time_s must be finite and greater than 0 with a finite reciprocal, \
             found {prefill_service_time_s}"
        )))
    }
}

/// A dedicated decode worker as its request gives it, checked at the
/// request boundary: the curves, `ITL_max` and the rate at which requests
/// are handed to it.
pub(super) struct DecodeWorker<'a> {
    pub curves: &'a ShareCurves,
    /// `ITL_max`, in seconds.
    pub itl_max_s: f64,
    /// `R_d`, in requests per second.
    pub handoff_rate_rps: f64,
}

impl DecodeWorker<'_> {
    /// Evaluate the worker at every measured share, in ascending order of ϕ.
    ///
    /// By Little's law the batch is the handoff rate times the residency,
    /// `b_d = ⌈R_d · OSL · F_d^real(ϕ, b_d)⌉`, solved by iteration from a
    /// batch of one. At that batch the share must meet
    /// `F_d^real ≤ ITL_max`; the residency is `T_d = OSL · F_d^real`, and
    /// memory is `K_d = K_oh + b_d γ (ISL + OSL)`. Nothing ties `T_d` to
    /// `1/R`: the batch absorbs a long residency.
    ///
    /// `handoff_rate_rps` is `R` under deterministic arrivals and
    /// [`pessimistic_handoff_rate_rps`] of the chosen prefill share under
    /// Poisson arrivals, where the fixed point is `b_d = ⌈T_d / T_p⌉`.
    ///
    /// A share is not admissible, with the lookup's message as the reason, when
    /// it has no `decode_real_s` (`missing_measurement`) or when the iteration
    /// asks for a batch beyond the largest measured one
    /// (`batch_beyond_measured`). The curve is never extrapolated.
    pub fn evaluate(&self) -> Vec<ShareReport> {
        self.curves
            .shares()
            .iter()
            .map(|curve| self.evaluate_share(curve))
            .collect()
    }

    fn evaluate_share(&self, curve: &ShareCurve) -> ShareReport {
        let osl = f64::from(self.curves.workload().osl);
        // Little's law: requests in flight = handoff rate × residency.
        let solved = solve_batch_fixed_point(|batch| {
            let per_token = curve
                .series_at(BatchSeries::DecodeReal, batch)
                .map_err(|error| (error.name(), error.to_string()))?;
            // A batch too large to count is beyond every measured batch.
            whole_requests(self.handoff_rate_rps * osl * per_token.value_s)
                .map_err(|reason| (CurveLookupError::BATCH_BEYOND_MEASURED, reason))
        });
        match solved {
            Ok(fixed_point) => self.evaluate_at(curve, fixed_point),
            Err((name, reason)) => {
                let mut report = ShareReport::unevaluated(curve.share());
                report.verdict.block(name, reason);
                report
            }
        }
    }

    /// The worker at the batch the iteration stopped at. When the iteration
    /// cycled, that is the largest batch of the cycle, and a note says so.
    fn evaluate_at(&self, curve: &ShareCurve, fixed_point: BatchFixedPoint) -> ShareReport {
        let mut report = ShareReport::unevaluated(curve.share());
        let per_token = match curve.series_at(BatchSeries::DecodeReal, fixed_point.batch) {
            Ok(per_token) => per_token,
            Err(error) => {
                report.verdict.block(error.name(), error.to_string());
                return report;
            }
        };
        let workload = self.curves.workload();
        report.decode_batch = Some(fixed_point.batch);
        report.oscillated = fixed_point.oscillated;
        report.measured.decode_real = Some(per_token);
        report.decode_residency_s = Some(f64::from(workload.osl) * per_token.value_s);
        report.memory = Some(WorkerMemory::new(
            curve.fixed_overhead_bytes(),
            decode_kv_bytes(
                fixed_point.batch,
                self.curves.kv_bytes_per_token(),
                workload,
            ),
        ));
        report.verdict.record(Check::new(
            "itl_ceiling",
            per_token.value_s,
            Comparison::AtMost,
            self.itl_max_s,
        ));
        if fixed_point.oscillated {
            report.notes.push(format!(
                "the decode batch did not settle: the iteration cycles, and the worker was \
                 evaluated at the largest batch of the cycle, {}",
                fixed_point.batch
            ));
        }
        report
    }
}

/// `l_max = ⌊TTFT_max / T_p⌋ − 1`: a request that finds `l` waiting has a
/// TTFT of `(l + 1) T_p`, its own prefill after theirs. `-1` means one
/// prefill alone exceeds `TTFT_max`.
fn queue_ceiling(ttft_max_s: f64, service_time_s: f64) -> AdmissionResult<i64> {
    let services_within_ttft = (ttft_max_s / service_time_s).floor();
    if !(0.0..LARGEST_EXACT_COUNT).contains(&services_within_ttft) {
        return Err(AdmissionError::Numerical(format!(
            "TTFT_max / T_p = {ttft_max_s} / {service_time_s} is not a usable queue ceiling"
        )));
    }
    Ok(services_within_ttft as i64 - 1)
}

/// The whole requests that carry a mean of `in_flight` requests: `⌈·⌉`, and
/// at least one.
fn whole_requests(in_flight: f64) -> Result<u32, String> {
    let batch = in_flight.ceil().max(1.0);
    if batch <= f64::from(u32::MAX) {
        Ok(batch as u32)
    } else {
        Err(format!(
            "a batch of {in_flight} requests is beyond any measurable batch"
        ))
    }
}

/// `b_p γ ISL`: at the end of prefill each request in service holds KV
/// entries for its whole prompt.
fn prefill_kv_bytes(batch: u32, kv_bytes_per_token: f64, workload: Workload) -> f64 {
    f64::from(batch) * kv_bytes_per_token * f64::from(workload.isl)
}

/// `b_d γ (ISL + OSL)`: at peak each request in flight holds KV entries for
/// its prompt and every generated token.
fn decode_kv_bytes(batch: u32, kv_bytes_per_token: f64, workload: Workload) -> f64 {
    f64::from(batch) * kv_bytes_per_token * (f64::from(workload.isl) + f64::from(workload.osl))
}

#[cfg(test)]
mod tests {
    use super::super::curves::{BatchLookup, ShareCurveEntry};
    use super::super::queueing::{MAX_QUEUE_CEILING, ReliabilityMeasure};
    use super::super::share::Share;
    use super::super::test_support::{
        assert_close, check, check_names, curves, only, share, sla, workload,
    };
    use super::super::types::{ReliabilityTarget, Sla};
    use super::*;

    /// γ and K_oh of every test curve: 147 456 bytes per token and 8 GB.
    const GAMMA: f64 = 147_456.0;
    const K_OH: f64 = 8.0e9;

    /// A measured prefill curve: the forward-pass time of a 16384-token
    /// prompt at six shares, as `(ϕ, F_p in seconds)`, listed from the
    /// largest share down.
    const PREFILL_CURVE: [(f64, f64); 6] = [
        (1.00, 1.0079),
        (0.75, 1.8550),
        (0.50, 2.3471),
        (0.37, 3.4148),
        (0.25, 4.1821),
        (0.12, 10.4354),
    ];

    fn entry(phi: f64) -> ShareCurveEntry {
        ShareCurveEntry {
            phi,
            fixed_overhead_bytes: K_OH,
            prefill_chunk_s: None,
            batch: Vec::new(),
            mixed_s: None,
            decode_gpu_s: None,
            decode_real_s: None,
        }
    }

    fn prefill_share(phi: f64, prefill_chunk_s: f64) -> ShareCurveEntry {
        ShareCurveEntry {
            prefill_chunk_s: Some(prefill_chunk_s),
            ..entry(phi)
        }
    }

    fn decode_share(phi: f64, batch: &[u32], decode_real_s: &[f64]) -> ShareCurveEntry {
        ShareCurveEntry {
            batch: batch.to_vec(),
            decode_real_s: Some(decode_real_s.to_vec()),
            ..entry(phi)
        }
    }

    /// [`PREFILL_CURVE`] as a curve file: one pass prefills the whole
    /// 16384-token prompt, so `T_p = F_p`.
    fn prefill_curves() -> ShareCurves {
        curves(
            workload(16_384, 256, 16_384),
            GAMMA,
            PREFILL_CURVE
                .iter()
                .map(|&(phi, prefill_chunk_s)| prefill_share(phi, prefill_chunk_s))
                .collect(),
        )
    }

    fn tau_min(tau_min_s: f64) -> ReliabilityTarget {
        ReliabilityTarget::MeanTimeToViolation { tau_min_s }
    }

    /// A target any stable worker meets: survive one tick with probability
    /// one half. For tests that are about something other than reliability.
    fn lenient() -> ReliabilityTarget {
        ReliabilityTarget::WindowTicks {
            p_tol: 0.5,
            window_ticks: 1,
        }
    }

    /// The prefill worker of `curves` at the rate and TTFT ceiling of `sla`.
    fn prefill<'a>(curves: &'a ShareCurves, sla: &Sla, arrivals: Arrivals<'a>) -> Vec<ShareReport> {
        PrefillWorker {
            curves,
            rate_rps: sla.rate_rps,
            ttft_max_s: sla.ttft_max_s.unwrap(),
            arrivals,
            ceiling_cap: MAX_QUEUE_CEILING,
        }
        .evaluate()
        .unwrap()
    }

    fn deterministic(curves: &ShareCurves, sla: &Sla) -> Vec<ShareReport> {
        prefill(curves, sla, Arrivals::Deterministic)
    }

    fn poisson(curves: &ShareCurves, sla: &Sla, target: ReliabilityTarget) -> Vec<ShareReport> {
        prefill(curves, sla, Arrivals::Poisson(&target))
    }

    /// The decode worker of `curves` at `ITL_max` and a handoff rate.
    fn decode(curves: &ShareCurves, itl_max_s: f64, handoff_rate_rps: f64) -> Vec<ShareReport> {
        DecodeWorker {
            curves,
            itl_max_s,
            handoff_rate_rps,
        }
        .evaluate()
    }

    fn mean_time_to_violation_s(evaluation: &ShareReport) -> f64 {
        let reliability = evaluation
            .queue
            .and_then(|queue| queue.reliability)
            .expect("a reliability evaluation");
        match reliability.measure() {
            ReliabilityMeasure::MeanTimeToViolation {
                mean_time_to_violation_s,
                ..
            } => mean_time_to_violation_s,
            other => panic!("expected a mean time to violation, found {other:?}"),
        }
    }

    // ----- Prefill worker, deterministic arrivals -----

    /// With R = 0.3 req/s and TTFT_max = 3 s the binding ceiling is
    /// min(1/R, TTFT_max) = 3 s. Reading the curve, T_p ≤ 3 s at ϕ = 1.00,
    /// 0.75 and 0.50 only, so the smallest admissible share is 0.50.
    ///
    /// A straight line between the neighbors (0.37, 3.4148 s) and
    /// (0.50, 2.3471 s) reaches 3 s at ϕ ≈ 0.42. That share was never
    /// measured, and its time is unknown; the evaluator must not return it,
    /// or anything else that is not a measured point of the curve.
    #[test]
    fn prefill_selection_returns_a_measured_share_and_never_interpolates() {
        let curves = prefill_curves();
        let evaluations = deterministic(&curves, &sla(0.3, 3.0, 0.05));

        // Every measured share, ascending; the file listed them descending.
        let measured: Vec<(Share, f64)> = PREFILL_CURVE
            .iter()
            .rev()
            .map(|&(phi, prefill_chunk_s)| (share(phi), prefill_chunk_s))
            .collect();
        let evaluated: Vec<(Share, f64)> = evaluations
            .iter()
            .map(|evaluation| (evaluation.share, evaluation.occupancy_time_s.unwrap()))
            .collect();
        assert_eq!(evaluated, measured);

        let admissible: Vec<bool> = evaluations
            .iter()
            .map(|evaluation| evaluation.verdict.admissible)
            .collect();
        assert_eq!(admissible, [false, false, false, true, true, true]);

        let chosen = evaluations.iter().find(|e| e.verdict.admissible).unwrap();
        assert_eq!(chosen.share, share(0.50));
        assert_eq!(chosen.occupancy_time_s, Some(2.3471));
        assert_eq!(chosen.measured.prefill_chunk_s, Some(2.3471));
        assert!(curves.get(chosen.share).is_some());
    }

    /// The measured curve read against min(1/R, TTFT_max) by hand.
    ///
    /// - R = 0.25 (1/R = 4 s), TTFT_max = 3.5 s: ceiling 3.5 s admits 0.37
    ///   (3.4148 s) and not 0.25 (4.1821 s).
    /// - R = 0.3 (1/R = 3.33 s), TTFT_max = 3.5 s: the arrival interval now
    ///   binds, 3.4148 s > 3.33 s, so the choice moves up to 0.50.
    /// - R = 0.25, TTFT_max = 1 s: even the whole GPU needs 1.0079 s.
    #[test]
    fn prefill_selection_follows_the_tighter_of_the_two_ceilings() {
        let curves = prefill_curves();
        for (rate_rps, ttft_max_s, expected) in [
            (0.25, 3.5, Some(0.37)),
            (0.3, 3.5, Some(0.50)),
            (0.25, 1.0, None),
        ] {
            let evaluations = deterministic(&curves, &sla(rate_rps, ttft_max_s, 0.05));
            let chosen = evaluations
                .iter()
                .find(|e| e.verdict.admissible)
                .map(|chosen| chosen.share);
            assert_eq!(
                chosen,
                expected.map(share),
                "R = {rate_rps}, TTFT_max = {ttft_max_s}"
            );
        }
    }

    /// By hand: ISL = 4096 in chunks of 2048 is n_F = 2 passes of 0.4 s, so
    /// T_p = 0.8 s and, at R = 1 req/s, ρ = 0.8. Both ceilings (1/R = 1 s,
    /// TTFT_max = 1 s) hold. One more token, ISL = 4097, needs a third pass:
    /// T_p = 1.2 s and ρ = 1.2, and both fail.
    #[test]
    fn deterministic_prefill_reports_its_quantities_and_both_ceilings() {
        let sla = sla(1.0, 1.0, 0.05);
        let fits = only(deterministic(
            &curves(
                workload(4096, 256, 2048),
                GAMMA,
                vec![prefill_share(0.5, 0.4)],
            ),
            &sla,
        ));
        assert_eq!(fits.share, share(0.5));
        assert_eq!(fits.measured.prefill_chunk_s, Some(0.4));
        assert_eq!(fits.occupancy_time_s, Some(0.8));
        assert_eq!(fits.utilization, Some(0.8));
        assert_eq!(fits.prefill_batch, Some(1));
        assert!(fits.verdict.admissible);
        assert_eq!(
            check_names(&fits.verdict),
            ["prefill_utilization", "ttft_ceiling"]
        );
        let utilization = check(&fits.verdict, "prefill_utilization");
        assert_eq!(utilization.comparison, Comparison::AtMost);
        assert_eq!((utilization.value, utilization.limit), (0.8, 1.0));
        let ttft = check(&fits.verdict, "ttft_ceiling");
        assert_eq!((ttft.value, ttft.limit), (0.8, 1.0));
        // Zero queueing: no queue ceiling and no survival chain.
        assert_eq!(fits.queue.map(|queue| queue.ceiling), None);
        assert!(!fits.queue.is_some_and(|queue| queue.capped));
        assert_eq!(fits.queue.and_then(|queue| queue.reliability), None);

        let late = only(deterministic(
            &curves(
                workload(4097, 256, 2048),
                GAMMA,
                vec![prefill_share(0.5, 0.4)],
            ),
            &sla,
        ));
        assert_close(late.occupancy_time_s.unwrap(), 1.2, 1e-12);
        assert!(!late.verdict.admissible);
        assert!(!check(&late.verdict, "prefill_utilization").passed);
        assert!(!check(&late.verdict, "ttft_ceiling").passed);
        // The first failed check is the reason.
        let reason = late.verdict.blocking_reason.as_deref().unwrap();
        assert!(reason.starts_with("prefill_utilization failed"), "{reason}");
        // More than one request in prefill would be batched prefill.
        assert_eq!(late.prefill_batch, None);
        assert_eq!(late.memory.map(|memory| memory.total_bytes), None);
    }

    /// Admissibility is read per measured point. Here the middle share is
    /// slower than the one below it, as measured curves can be: prefill
    /// time need not fall as the share grows. With
    /// R = 1 req/s and TTFT_max = 1 s, T_p of 0.5 s, 2.0 s and 0.4 s at
    /// ϕ = 0.2, 0.3 and 0.4 admit 0.2 and 0.4.
    #[test]
    fn admissibility_is_read_per_measured_share() {
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![
                prefill_share(0.2, 0.5),
                prefill_share(0.3, 2.0),
                prefill_share(0.4, 0.4),
            ],
        );
        let evaluations = deterministic(&curves, &sla(1.0, 1.0, 0.05));
        let admissible: Vec<bool> = evaluations
            .iter()
            .map(|evaluation| evaluation.verdict.admissible)
            .collect();
        assert_eq!(admissible, [true, false, true]);
    }

    // ----- Prefill worker, Poisson arrivals -----

    /// With T_p = 1 s and TTFT_max = 7 s the queue ceiling is
    /// ⌊7 / 1⌋ − 1 = 6 and each tick is Δt = T_p = 1 s. At R = 0.7 req/s,
    /// λ = 0.7, the survival chain with l_max = 6 has a mean time to
    /// violation of about 15.4 minutes.
    #[test]
    fn a_one_second_prefill_at_utilization_0_7_violates_after_15_4_minutes() {
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![prefill_share(0.5, 1.0)],
        );
        let sla = sla(0.7, 7.0, 0.05);

        let fifteen_minutes = only(poisson(&curves, &sla, tau_min(900.0)));
        assert_eq!(fifteen_minutes.occupancy_time_s, Some(1.0));
        assert_eq!(fifteen_minutes.utilization, Some(0.7));
        assert_eq!(fifteen_minutes.queue.map(|queue| queue.ceiling), Some(6));
        assert!(!fifteen_minutes.queue.is_some_and(|queue| queue.capped));
        let reliability = fifteen_minutes
            .queue
            .and_then(|queue| queue.reliability)
            .unwrap();
        assert_eq!(
            (
                reliability.utilization(),
                reliability.l_max(),
                reliability.tick_s()
            ),
            (0.7, 6, 1.0)
        );
        let minutes = mean_time_to_violation_s(&fifteen_minutes) / 60.0;
        assert!((minutes - 15.4).abs() < 0.05, "{minutes} min");
        assert!(fifteen_minutes.verdict.admissible);
        assert_eq!(
            check_names(&fifteen_minutes.verdict),
            [
                "prefill_utilization",
                "queue_ceiling",
                "mean_time_to_violation_s"
            ]
        );
        let stability = check(&fifteen_minutes.verdict, "prefill_utilization");
        assert_eq!(stability.comparison, Comparison::LessThan);
        let ceiling = check(&fifteen_minutes.verdict, "queue_ceiling");
        assert_eq!((ceiling.value, ceiling.limit), (6.0, 0.0));
        assert_eq!(fifteen_minutes.prefill_batch, Some(1));

        // 15.4 minutes does not meet a one-hour target. The share is
        // rejected, and its quantities are still reported.
        let one_hour = only(poisson(&curves, &sla, tau_min(3600.0)));
        assert!(!one_hour.verdict.admissible);
        let reason = one_hour.verdict.blocking_reason.as_deref().unwrap();
        assert!(
            reason.starts_with("mean_time_to_violation_s failed"),
            "{reason}"
        );
        assert!(!reason.contains("conservative"), "{reason}");
        assert_eq!(one_hour.queue.map(|queue| queue.ceiling), Some(6));
        assert_eq!(one_hour.prefill_batch, Some(1));
        assert!(one_hour.queue.and_then(|queue| queue.reliability).is_some());
    }

    /// A dedicated prefill worker with T_p = 0.705 s and TTFT_max = 10 s
    /// tolerates ⌊10 / 0.705⌋ − 1 = ⌊14.18⌋ − 1 = 13 waiting requests: the
    /// fourteenth prefill in line, its own, completes at 9.87 s.
    #[test]
    fn a_dedicated_prefill_worker_tolerates_thirteen_waiting() {
        let curves = curves(
            workload(2048, 64, 2048),
            GAMMA,
            vec![prefill_share(0.5, 0.705)],
        );
        let evaluation = only(poisson(&curves, &sla(0.25, 10.0, 0.05), lenient()));
        assert_eq!(evaluation.queue.map(|queue| queue.ceiling), Some(13));
        assert_eq!(
            evaluation
                .queue
                .and_then(|queue| queue.reliability)
                .unwrap()
                .l_max(),
            13
        );
        assert!(!evaluation.queue.is_some_and(|queue| queue.capped));
        assert!(evaluation.verdict.admissible);
    }

    /// The survival chain at λ = 0.7 and l_max = 6 survives 40 ticks with
    /// probability `P_SLA(40) = 0.96652`.
    ///
    /// The tick of a prefill worker is its service time. With T_p = 0.5 s,
    /// R = 1.4 req/s gives ρ = 0.7, TTFT_max = 3.5 s gives
    /// l_max = 3.5/0.5 − 1 = 6, and a 20 s window is 40 ticks. Any other
    /// tick would count a different number of ticks in the window.
    #[test]
    fn a_wall_clock_window_is_counted_in_prefill_service_times() {
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![prefill_share(0.5, 0.5)],
        );
        let sla = sla(1.4, 3.5, 0.05);
        let window = |p_tol| ReliabilityTarget::WindowSeconds {
            p_tol,
            window_s: 20.0,
        };

        let met = only(poisson(&curves, &sla, window(0.96)));
        assert_eq!(met.utilization, Some(0.7));
        assert_eq!(met.queue.map(|queue| queue.ceiling), Some(6));
        let reliability = met.queue.and_then(|queue| queue.reliability).unwrap();
        assert_eq!(reliability.tick_s(), 0.5);
        let ReliabilityMeasure::Window {
            p_sla,
            window_ticks,
            ..
        } = reliability.measure()
        else {
            panic!("a windowed target reports the survival probability");
        };
        assert_eq!(window_ticks, 40);
        assert!((p_sla - 0.96652).abs() < 5.0e-6, "{p_sla}");
        assert!(met.verdict.admissible);

        let missed = only(poisson(&curves, &sla, window(0.97)));
        assert!(!missed.verdict.admissible);
        let reason = missed.verdict.blocking_reason.as_deref().unwrap();
        assert!(
            reason.starts_with("sla_violation_probability failed"),
            "{reason}"
        );
    }

    /// At T_p = 1/R exactly the two arrival processes part ways: zero
    /// queueing allows ρ ≤ 1, a stationary queue needs ρ < 1. R = 0.5 req/s
    /// and T_p = 2 s are exact in binary, so ρ is exactly 1.
    #[test]
    fn utilization_of_exactly_one_passes_deterministic_and_fails_poisson() {
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![prefill_share(0.5, 2.0)],
        );
        let sla = sla(0.5, 10.0, 0.05);

        let zero_queueing = only(deterministic(&curves, &sla));
        assert_eq!(zero_queueing.utilization, Some(1.0));
        assert!(check(&zero_queueing.verdict, "prefill_utilization").passed);
        assert!(zero_queueing.verdict.admissible);
        assert_eq!(zero_queueing.prefill_batch, Some(1));

        let queueing = only(poisson(&curves, &sla, lenient()));
        assert_eq!(queueing.utilization, Some(1.0));
        let stability = check(&queueing.verdict, "prefill_utilization");
        assert!(!stability.passed);
        assert_eq!(stability.comparison, Comparison::LessThan);
        assert!(!queueing.verdict.admissible);
        let reason = queueing.verdict.blocking_reason.as_deref().unwrap();
        assert!(reason.starts_with("prefill_utilization failed"), "{reason}");
        // l_max = ⌊10/2⌋ − 1 = 4 is still reported, but no chain is built
        // for an unstable worker, and it carries no batch.
        assert_eq!(queueing.queue.map(|queue| queue.ceiling), Some(4));
        assert_eq!(queueing.queue.and_then(|queue| queue.reliability), None);
        assert_eq!(
            check_names(&queueing.verdict),
            ["prefill_utilization", "queue_ceiling"]
        );
        assert_eq!(queueing.prefill_batch, None);
        assert_eq!(queueing.memory.map(|memory| memory.total_bytes), None);
    }

    /// A request that finds `l` waiting has TTFT `(l + 1) T_p`. With
    /// T_p = 2 s and TTFT_max = 1.5 s even l = 0 misses, so the queue
    /// ceiling is ⌊0.75⌋ − 1 = −1. With TTFT_max = 2 s exactly, l = 0 just
    /// fits: l_max = 0, a single-state chain.
    #[test]
    fn a_prefill_longer_than_the_ttft_ceiling_has_a_negative_queue_ceiling() {
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![prefill_share(0.5, 2.0)],
        );

        let too_slow = only(poisson(&curves, &sla(0.1, 1.5, 0.05), lenient()));
        assert_eq!(too_slow.queue.map(|queue| queue.ceiling), Some(-1));
        let ceiling = check(&too_slow.verdict, "queue_ceiling");
        assert!(!ceiling.passed);
        assert_eq!((ceiling.value, ceiling.limit), (-1.0, 0.0));
        assert!(!too_slow.verdict.admissible);
        let reason = too_slow.verdict.blocking_reason.as_deref().unwrap();
        assert!(reason.starts_with("queue_ceiling failed"), "{reason}");
        // The worker is stable (ρ = 0.2), so its batch is defined, but no
        // chain is built below a ceiling of zero.
        assert!(check(&too_slow.verdict, "prefill_utilization").passed);
        assert_eq!(too_slow.queue.and_then(|queue| queue.reliability), None);
        assert_eq!(too_slow.prefill_batch, Some(1));

        // The same share under zero queueing fails the TTFT ceiling itself.
        let zero_queueing = only(deterministic(&curves, &sla(0.1, 1.5, 0.05)));
        assert!(!zero_queueing.verdict.admissible);
        let reason = zero_queueing.verdict.blocking_reason.as_deref().unwrap();
        assert!(reason.starts_with("ttft_ceiling failed"), "{reason}");

        let just_fits = only(poisson(&curves, &sla(0.1, 2.0, 0.05), lenient()));
        assert_eq!(just_fits.queue.map(|queue| queue.ceiling), Some(0));
        assert_eq!(
            just_fits
                .queue
                .and_then(|queue| queue.reliability)
                .unwrap()
                .l_max(),
            0
        );
        assert!(check(&just_fits.verdict, "queue_ceiling").passed);
    }

    /// With T_p = 1 ms and TTFT_max = 10 s the queue ceiling is
    /// l_max = 10000 − 1 = 9999, above `MAX_QUEUE_CEILING` = 1023, which the
    /// survival chain refuses. The chain is built for 1023 instead and both
    /// ceilings are reported.
    #[test]
    fn a_queue_ceiling_above_the_supported_maximum_is_evaluated_at_the_maximum() {
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![prefill_share(0.5, 0.001)],
        );
        let one_tick = ReliabilityTarget::WindowTicks {
            p_tol: 0.99,
            window_ticks: 1,
        };
        let evaluation = only(poisson(&curves, &sla(500.0, 10.0, 0.05), one_tick));
        assert_eq!(evaluation.utilization, Some(0.5));
        assert_eq!(evaluation.queue.map(|queue| queue.ceiling), Some(9999));
        assert!(evaluation.queue.is_some_and(|queue| queue.capped));
        assert_eq!(MAX_QUEUE_CEILING, 1023);
        assert_eq!(
            evaluation
                .queue
                .and_then(|queue| queue.reliability)
                .unwrap()
                .l_max(),
            1023
        );
        assert_eq!(check(&evaluation.verdict, "queue_ceiling").value, 9999.0);
        assert!(evaluation.verdict.admissible);
    }

    /// The same rule with a small cap, so a chain with a known mean time to
    /// violation applies. T_p = 1 s and TTFT_max = 20 s give l_max = 19.
    /// Capped at 6 with ρ = 0.7 the chain is the one whose mean time to
    /// violation is about 15.4 minutes.
    ///
    /// - A 15-minute target is met at the cap, so it is met at 19.
    /// - A one-hour target is missed at the cap. The true ceiling tolerates
    ///   more and might have met it, so the refusal is labelled
    ///   conservative.
    #[test]
    fn a_capped_queue_ceiling_passes_validly_and_refuses_conservatively() {
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![prefill_share(0.5, 1.0)],
        );
        let sla = sla(0.7, 20.0, 0.05);
        let capped_at_6 = |target: ReliabilityTarget| {
            let prefill = PrefillWorker {
                curves: &curves,
                rate_rps: sla.rate_rps,
                ttft_max_s: 20.0,
                arrivals: Arrivals::Poisson(&target),
                ceiling_cap: 6,
            };
            prefill.evaluate_share(&curves.shares()[0]).unwrap()
        };

        let met = capped_at_6(tau_min(900.0));
        assert_eq!(met.queue.map(|queue| queue.ceiling), Some(19));
        assert!(met.queue.is_some_and(|queue| queue.capped));
        assert_eq!(
            met.queue
                .and_then(|queue| queue.reliability)
                .unwrap()
                .l_max(),
            6
        );
        let capped_minutes = mean_time_to_violation_s(&met) / 60.0;
        assert!((capped_minutes - 15.4).abs() < 0.05, "{capped_minutes} min");
        assert!(met.verdict.admissible);

        let refused = capped_at_6(tau_min(3600.0));
        assert!(!refused.verdict.admissible);
        let reason = refused.verdict.blocking_reason.as_deref().unwrap();
        assert!(
            reason.starts_with("mean_time_to_violation_s failed"),
            "{reason}"
        );
        assert!(reason.contains("queue ceiling 6"), "{reason}");
        assert!(reason.contains("l_max = 19"), "{reason}");
        assert!(reason.contains("conservative refusal"), "{reason}");

        // Without the cap the chain is built for 19, which survives longer:
        // lowering the ceiling can only shorten the time to violation.
        let uncapped = only(poisson(&curves, &sla, tau_min(3600.0)));
        assert_eq!(uncapped.queue.map(|queue| queue.ceiling), Some(19));
        assert!(!uncapped.queue.is_some_and(|queue| queue.capped));
        assert_eq!(
            uncapped
                .queue
                .and_then(|queue| queue.reliability)
                .unwrap()
                .l_max(),
            19
        );
        assert!(mean_time_to_violation_s(&uncapped) / 60.0 > capped_minutes);
    }

    // ----- Decode worker -----

    /// Little's law by hand: requests arriving at R = 0.7 req/s that each
    /// stay resident for T_d = 9 s put R T_d = 6.3 requests in flight on
    /// average, so the worker carries b_d = ⌈6.3⌉ = 7. OSL = 100 tokens at
    /// 0.09 s per token is the 9 s residency.
    #[test]
    fn a_nine_second_residency_at_0_7_requests_per_second_needs_a_batch_of_seven() {
        let curves = curves(
            workload(2048, 100, 2048),
            GAMMA,
            vec![decode_share(0.5, &[1, 8], &[0.09, 0.09])],
        );
        let evaluation = only(decode(&curves, 0.1, 0.7));
        assert_eq!(evaluation.share, share(0.5));
        assert_eq!(evaluation.decode_batch, Some(7));
        assert!(!evaluation.oscillated);
        assert_close(evaluation.decode_residency_s.unwrap(), 9.0, 1e-12);
        assert_eq!(
            evaluation.measured.decode_real,
            Some(BatchLookup {
                value_s: 0.09,
                measured_batch: 8,
                envelope_batch: 1
            })
        );
        assert_eq!(check_names(&evaluation.verdict), ["itl_ceiling"]);
        let itl = check(&evaluation.verdict, "itl_ceiling");
        assert_eq!((itl.value, itl.limit), (0.09, 0.1));
        assert!(evaluation.verdict.admissible);
    }

    /// At the pessimistic handoff rate `1 / T_p` the decode batch settles at
    /// `b_d = ⌈T_d / T_p⌉`: Little's law with the rate written as one request
    /// per prefill service time.
    ///
    /// Prefill: two passes of 0.4 s, T_p = 0.8 s, so R_d^max = 1/0.8 =
    /// 1.25 req/s. Decode, OSL = 256, by hand on the measured
    /// curve: from b = 1, ⌈1.25 · 256 · 0.020⌉ = ⌈6.4⌉ = 7; a batch of 7
    /// reads the measurement at 8, ⌈320 · 0.024⌉ = ⌈7.68⌉ = 8; a batch of 8
    /// gives 8 again. So b_d = 8, T_d = 256 · 0.024 = 6.144 s, and
    /// ⌈T_d / T_p⌉ = ⌈7.68⌉ = 8.
    ///
    /// At the arrival rate itself, R = 1 req/s: ⌈5.12⌉ = 6,
    /// then ⌈256 · 0.024⌉ = ⌈6.144⌉ = 7, then 7 again. The pessimistic rate
    /// carries one request more.
    #[test]
    fn the_pessimistic_decode_batch_is_decode_residency_over_prefill_service_time() {
        let both = ShareCurveEntry {
            prefill_chunk_s: Some(0.4),
            ..decode_share(0.5, &[1, 2, 4, 8, 16], &[0.020, 0.021, 0.022, 0.024, 0.030])
        };
        let curves = curves(workload(4096, 256, 2048), GAMMA, vec![both]);
        let sla = sla(1.0, 8.0, 0.05);

        let prefill = only(poisson(&curves, &sla, lenient()));
        assert!(prefill.verdict.admissible);
        let prefill_service_time_s = prefill.occupancy_time_s.unwrap();
        assert_eq!(prefill_service_time_s, 0.8);
        let handoff_rate_rps = pessimistic_handoff_rate_rps(prefill_service_time_s).unwrap();
        assert_eq!(handoff_rate_rps, 1.25);

        let queueing = only(decode(&curves, sla.itl_max_s.unwrap(), handoff_rate_rps));
        assert_eq!(queueing.decode_batch, Some(8));
        let decode_service_time_s = queueing.decode_residency_s.unwrap();
        assert_close(decode_service_time_s, 6.144, 1e-12);
        assert_eq!((decode_service_time_s / prefill_service_time_s).ceil(), 8.0);
        assert!(queueing.verdict.admissible);

        let smooth = only(decode(&curves, sla.itl_max_s.unwrap(), sla.rate_rps));
        assert_eq!(smooth.decode_batch, Some(7));
        assert_close(smooth.decode_residency_s.unwrap(), 6.144, 1e-12);
    }

    /// The inter-token ceiling is tested at the batch the worker carries.
    /// By hand, OSL = 100 and R = 2.2 req/s: from b = 1, ⌈220 · 0.020⌉ =
    /// ⌈4.4⌉ = 5; a batch of 5 reads the measurement at 16, ⌈220 · 0.040⌉ =
    /// ⌈8.8⌉ = 9; a batch of 9 gives 9 again. The per-token time is 20 ms at
    /// a batch of one and 40 ms at the batch of 9 the worker must carry, so
    /// a 30 ms ceiling rejects the share and a 50 ms ceiling admits it.
    #[test]
    fn itl_ceiling_is_tested_at_the_converged_batch_not_at_batch_one() {
        let curves = curves(
            workload(2048, 100, 2048),
            GAMMA,
            vec![decode_share(0.5, &[1, 16], &[0.020, 0.040])],
        );
        let at_batch_one = curves.shares()[0]
            .series_at(BatchSeries::DecodeReal, 1)
            .unwrap();
        assert_eq!(at_batch_one.value_s, 0.020);

        let rejected = only(decode(&curves, 0.030, 2.2));
        assert_eq!(rejected.decode_batch, Some(9));
        assert_eq!(
            rejected.measured.decode_real,
            Some(BatchLookup {
                value_s: 0.040,
                measured_batch: 16,
                envelope_batch: 16
            })
        );
        let itl = check(&rejected.verdict, "itl_ceiling");
        assert_eq!((itl.value, itl.limit), (0.040, 0.030));
        assert!(!itl.passed);
        assert!(!rejected.verdict.admissible);
        let reason = rejected.verdict.blocking_reason.as_deref().unwrap();
        assert!(reason.starts_with("itl_ceiling failed"), "{reason}");
        // The quantities of the rejected share are still reported.
        assert_close(rejected.decode_residency_s.unwrap(), 4.0, 1e-12);
        assert!(rejected.memory.map(|memory| memory.total_bytes).is_some());

        let admitted = only(decode(&curves, 0.050, 2.2));
        assert_eq!(admitted.decode_batch, Some(9));
        assert!(admitted.verdict.admissible);
    }

    /// By hand, OSL = 256 and R = 1 req/s: from b = 1, ⌈256 · 0.020⌉ =
    /// ⌈5.12⌉ = 6, and the largest measured batch is 4. The curve is not
    /// extrapolated: the share is rejected with the lookup's own message.
    #[test]
    fn a_batch_beyond_the_measured_range_is_inadmissible() {
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![decode_share(0.5, &[1, 4], &[0.020, 0.025])],
        );
        let evaluation = only(decode(&curves, 0.05, 1.0));
        assert!(!evaluation.verdict.admissible);
        let expected = CurveLookupError::BatchBeyondMeasured {
            field: "decode_real_s",
            batch: 6,
            max_measured_batch: 4,
        };
        assert_eq!(
            evaluation.verdict.blocking_reason,
            Some(expected.to_string())
        );
        assert!(evaluation.verdict.checks.is_empty());
        assert_eq!(evaluation.decode_batch, None);
        assert_eq!(evaluation.measured.decode_real, None);
        assert_eq!(evaluation.decode_residency_s, None);
        assert_eq!(evaluation.memory.map(|memory| memory.total_bytes), None);
    }

    /// One file may serve only one deployment: here ϕ = 0.2 was measured for
    /// decode only and ϕ = 0.4 for prefill only. Each evaluator rejects the
    /// share it has no curve for, with the lookup's message, and still
    /// evaluates the other.
    #[test]
    fn a_share_without_the_needed_series_is_inadmissible_not_an_error() {
        let curves = curves(
            workload(2048, 100, 2048),
            GAMMA,
            vec![
                decode_share(0.2, &[1, 8], &[0.09, 0.09]),
                prefill_share(0.4, 1.0),
            ],
        );
        let sla = sla(0.7, 7.0, 0.1);

        let prefill = deterministic(&curves, &sla);
        assert_eq!(prefill.len(), 2);
        assert_eq!(prefill[0].share, share(0.2));
        assert!(!prefill[0].verdict.admissible);
        assert_eq!(
            prefill[0].verdict.blocking_reason.as_deref(),
            Some("missing prefill_chunk_s")
        );
        assert!(prefill[0].verdict.checks.is_empty());
        assert_eq!(prefill[0].measured.prefill_chunk_s, None);
        assert_eq!(prefill[0].occupancy_time_s, None);
        assert_eq!(prefill[0].utilization, None);
        assert_eq!(prefill[0].prefill_batch, None);
        assert_eq!(prefill[0].memory.map(|memory| memory.total_bytes), None);
        assert!(prefill[1].verdict.admissible);

        let decode = decode(&curves, sla.itl_max_s.unwrap(), 0.7);
        assert_eq!(decode.len(), 2);
        assert!(decode[0].verdict.admissible);
        assert_eq!(decode[1].share, share(0.4));
        assert!(!decode[1].verdict.admissible);
        assert_eq!(
            decode[1].verdict.blocking_reason.as_deref(),
            Some("missing decode_real_s")
        );
        assert_eq!(decode[1].decode_batch, None);
    }

    /// A batch iteration that cycles is evaluated at the largest batch of
    /// the cycle and flagged; it is not an admission failure.
    ///
    /// The cycle is handed in, because a curve file cannot produce one (see
    /// the next test). On the curve of the next test, a per-token time that
    /// fell as the batch grew would cycle between 3 and 5 at OSL = 100 and
    /// R = 1 req/s; at 5, the batch lookup reads 45 ms.
    #[test]
    fn an_oscillating_batch_is_evaluated_at_the_largest_batch_of_the_cycle() {
        let curves = curves(
            workload(2048, 100, 2048),
            GAMMA,
            vec![decode_share(0.5, &[1, 3, 5], &[0.025, 0.045, 0.025])],
        );
        let decode = DecodeWorker {
            curves: &curves,
            itl_max_s: 0.1,
            handoff_rate_rps: 1.0,
        };
        let cycle_of_batches = BatchFixedPoint {
            batch: 5,
            iterations: 3,
            oscillated: true,
        };
        let evaluation = decode.evaluate_at(&curves.shares()[0], cycle_of_batches);
        assert!(evaluation.oscillated);
        assert_eq!(evaluation.decode_batch, Some(5));
        assert_eq!(evaluation.measured.decode_real.unwrap().value_s, 0.045);
        assert_close(evaluation.decode_residency_s.unwrap(), 4.5, 1e-12);
        // K_d = K_oh + 5 γ (2048 + 100) = 8e9 + 5 · 147456 · 2148.
        assert_eq!(
            evaluation.memory.map(|memory| memory.total_bytes),
            Some(9_583_677_440.0)
        );
        assert_eq!(check(&evaluation.verdict, "itl_ceiling").value, 0.045);
        assert!(evaluation.verdict.admissible);
    }

    /// The same three measurements in a curve file do not oscillate. The
    /// batch lookup is the running maximum, so a batch of 5 reads the 45 ms
    /// measured at 3 and not the shorter 25 ms measured at 5: from b = 1,
    /// ⌈2.5⌉ = 3, ⌈4.5⌉ = 5, and ⌈4.5⌉ = 5 again.
    #[test]
    fn measured_curves_settle_because_the_batch_lookup_never_decreases() {
        let curves = curves(
            workload(2048, 100, 2048),
            GAMMA,
            vec![decode_share(0.5, &[1, 3, 5], &[0.025, 0.045, 0.025])],
        );
        let evaluation = only(decode(&curves, 0.1, 1.0));
        assert!(!evaluation.oscillated);
        assert_eq!(evaluation.decode_batch, Some(5));
        assert_eq!(
            evaluation.measured.decode_real,
            Some(BatchLookup {
                value_s: 0.045,
                measured_batch: 5,
                envelope_batch: 3
            })
        );
        assert_close(evaluation.decode_residency_s.unwrap(), 4.5, 1e-12);
    }

    // ----- Memory -----

    /// By hand with γ = 147 456 bytes/token, ISL = 2048, OSL = 256:
    ///
    /// - Prefill, `K_p = K_oh + b_p γ ISL` with b_p = 1: γ · ISL =
    ///   301 989 888 bytes, so K_p = K_oh + 301 989 888.
    /// - Decode, `K_d = K_oh + b_d γ (ISL + OSL)` with b_d = 7 (R = 1.05 req/s,
    ///   ⌈1.05 · 256 · 0.025⌉ = ⌈6.72⌉):
    ///   γ · (ISL + OSL) = 339 738 624 bytes, times 7 is 2 378 170 368, so
    ///   K_d = K_oh + 2 378 170 368.
    ///
    /// K_oh is read per share: 8 GB at ϕ = 0.2 and 9 GB at ϕ = 0.4.
    #[test]
    fn worker_memory_is_the_overhead_of_each_share_plus_the_kv_of_its_batch() {
        let measured = |phi: f64, fixed_overhead_bytes: f64| ShareCurveEntry {
            fixed_overhead_bytes,
            prefill_chunk_s: Some(0.5),
            ..decode_share(phi, &[1, 8], &[0.025, 0.025])
        };
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![measured(0.2, 8.0e9), measured(0.4, 9.0e9)],
        );
        let sla = sla(1.05, 7.0, 0.05);

        let prefill = deterministic(&curves, &sla);
        assert_eq!(prefill[0].prefill_batch, Some(1));
        assert_eq!(
            prefill[0].memory.map(|memory| memory.total_bytes),
            Some(8_301_989_888.0)
        );
        assert_eq!(
            prefill[1].memory.map(|memory| memory.total_bytes),
            Some(9_301_989_888.0)
        );

        // Requests waiting for prefill hold no KV entries: Poisson arrivals
        // size the prefill worker's memory the same way.
        let queueing = poisson(&curves, &sla, lenient());
        assert_eq!(
            queueing[0].memory.map(|memory| memory.total_bytes),
            Some(8_301_989_888.0)
        );

        let decode = decode(&curves, sla.itl_max_s.unwrap(), sla.rate_rps);
        assert_eq!(decode[0].decode_batch, Some(7));
        assert_eq!(
            decode[0].memory.map(|memory| memory.total_bytes),
            Some(10_378_170_368.0)
        );
        assert_eq!(
            decode[1].memory.map(|memory| memory.total_bytes),
            Some(11_378_170_368.0)
        );
    }

    // ----- Inputs and serialized form -----

    #[test]
    fn the_pessimistic_handoff_rate_needs_a_usable_service_time() {
        for prefill_service_time_s in [0.0, -1.0, f64::NAN, f64::INFINITY, 1.0e-320] {
            let error = pessimistic_handoff_rate_rps(prefill_service_time_s).unwrap_err();
            assert!(matches!(error, AdmissionError::InvalidInput(_)));
            assert!(
                error.to_string().contains("prefill_service_time_s"),
                "{error}"
            );
        }
        // 1/T_p: 4 ms of prefill hands off at most 250 req/s.
        assert_eq!(pessimistic_handoff_rate_rps(0.004).unwrap(), 250.0);
    }

    /// The wire form omits what was not computed. The round trip itself is
    /// tested through the JSON entry points.
    #[test]
    fn the_wire_form_omits_what_was_not_computed() {
        let both = ShareCurveEntry {
            prefill_chunk_s: Some(1.0),
            ..decode_share(0.5, &[1, 8], &[0.09, 0.09])
        };
        let curves = curves(
            workload(2048, 100, 2048),
            GAMMA,
            vec![both, decode_share(0.25, &[1, 4], &[0.09, 0.09])],
        );
        let sla = sla(0.7, 7.0, 0.1);

        let value = serde_json::to_value(poisson(&curves, &sla, tau_min(900.0))).unwrap();
        // ϕ = 0.25 has no prefill curve: its absent quantities are omitted.
        assert_eq!(value[0]["share"], 0.25);
        assert_eq!(value[0]["verdict"]["admissible"], false);
        for absent in ["occupancy_time_s", "queue", "memory", "measured"] {
            assert!(value[0].get(absent).is_none(), "{absent}");
        }
        assert_eq!(value[1]["share"], 0.5);
        assert_eq!(value[1]["queue"]["ceiling"], 6);
        assert_eq!(value[1]["queue"]["capped"], false);
        assert_eq!(value[1]["prefill_batch"], 1);
        assert_eq!(value[1]["queue"]["reliability"]["l_max"], 6);
        assert_eq!(
            value[1]["queue"]["reliability"]["measure"]["criterion"],
            "mean_time_to_violation"
        );

        // ϕ = 0.25 measured batches up to 4 only, and b_d = 7.
        let value = serde_json::to_value(decode(&curves, sla.itl_max_s.unwrap(), 0.7)).unwrap();
        assert!(value[0].get("oscillated").is_none());
        assert!(value[0].get("decode_batch").is_none());
        assert_eq!(value[1]["decode_batch"], 7);
        assert_eq!(value[1]["measured"]["decode_real"]["measured_batch"], 8);
        assert_eq!(value[1]["verdict"]["checks"][0]["name"], "itl_ceiling");
    }
}
