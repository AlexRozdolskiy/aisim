// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One worker sized at every measured share, and the options it leaves a
//! packer.
//!
//! Admission separates into a per-model lookup on a measured curve and a
//! per-GPU test over SM fraction and bytes. This module is the first half
//! in the form the second half reads: a [`WorkerSizing`] holds the [`ShareReport`] of every
//! measured share and the worker's options, its admissible shares with the
//! dominated ones dropped. Moving along the options trades compute for
//! memory.
//!
//! Admissibility is read per measured share and is not assumed monotone in
//! the share, because a measured curve need not be: a share can be slower
//! than the one below it.

use serde::{Deserialize, Serialize};

use super::aggregated::AggregatedEngine;
use super::curves::ShareCurves;
use super::disaggregated::{DecodeWorker, PrefillWorker, pessimistic_handoff_rate_rps};
use super::error::{AdmissionError, AdmissionResult};
use super::queueing::MAX_QUEUE_CEILING;
use super::share::Share;
use super::types::{ArrivalProcess, ItlPolicy, ReliabilityTarget, ShareReport, Sizing, Sla};

/// Which worker of a deployment is sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerKind {
    /// One engine that performs prefill and decode.
    Aggregated,
    /// A dedicated prefill worker.
    Prefill,
    /// A dedicated decode worker.
    Decode,
}

/// Where a decode worker's handoff rate comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffBasis {
    /// The arrival rate `R`: deterministic arrivals.
    ArrivalRate,
    /// `1 / T_p` of a prefill share: prefill that queues completes requests
    /// back to back at most.
    PrefillServiceTime,
    /// A rate the request stated.
    Given,
}

/// The rate at which requests are handed to a decode worker.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Handoff {
    /// The handoff rate `R_d`, in requests per second.
    pub rate_rps: f64,
    /// Where the rate comes from.
    pub basis: HandoffBasis,
    /// The prefill share whose service time gives the rate, for
    /// [`HandoffBasis::PrefillServiceTime`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_share: Option<Share>,
}

/// One worker sized at every measured share.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkerSizing {
    /// The worker that was sized.
    pub worker: WorkerKind,
    /// The handoff rate a decode worker was sized for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff: Option<Handoff>,
    /// Every measured share, in ascending order of ϕ.
    pub shares: Vec<ShareReport>,
    /// The admissible shares with the dominated ones dropped, in ascending
    /// order of ϕ. The first is the smallest admissible share, the one the
    /// admission chooses. Empty when no measured share is admissible.
    ///
    /// A share is dominated when another admissible share is no larger and
    /// needs no more memory, with one of the two strictly smaller. For a
    /// prefill worker under Poisson arrivals the handoff rate `1 / T_p` it
    /// imposes on decode is a third such quantity: a larger,
    /// slower prefill share is kept, because its decode worker may then be
    /// cheaper. A dominated share is never needed: wherever it fits a GPU,
    /// the share that dominates it fits too.
    pub options: Vec<Share>,
    /// When no measured share is admissible: what blocks the largest
    /// measured share, by its `verdict.blocking_check`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocking_check: Option<String>,
    /// When no measured share is admissible: why, naming what blocks the
    /// largest measured share.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocking_reason: Option<String>,
}

impl WorkerSizing {
    /// Every admissible share with the memory the worker reserves there, in
    /// ascending order of ϕ, the dominated ones included.
    pub(super) fn admissible(&self) -> impl Iterator<Item = (Share, f64)> + '_ {
        self.shares.iter().filter_map(placeable)
    }

    /// The options with the memory the worker reserves at each.
    pub(super) fn options_with_memory(&self) -> impl Iterator<Item = (Share, f64)> + '_ {
        self.admissible()
            .filter(|(share, _)| self.options.contains(share))
    }
}

/// A share a packer may place the worker with, and the memory it reserves
/// there: an admissible share whose memory was computed.
fn placeable(report: &ShareReport) -> Option<(Share, f64)> {
    let memory = report.memory.filter(|_| report.verdict.admissible)?;
    Some((report.share, memory.total_bytes))
}

/// What every worker of one model is sized from, as the request gives it.
/// Each worker checks what it reads of it before it is evaluated.
#[derive(Clone, Copy, Debug)]
pub(super) struct SizingInputs<'a> {
    pub curves: &'a ShareCurves,
    pub sla: &'a Sla,
    pub arrivals: ArrivalProcess,
    pub reliability: Option<&'a ReliabilityTarget>,
    pub sizing: Sizing,
    pub itl_policy: ItlPolicy,
    /// The GPU's SM count `Φ`, for [`ShareReport::sm_count`].
    pub sm_count: Option<u32>,
}

impl SizingInputs<'_> {
    /// An aggregated engine at every measured share. It
    /// reads both ceilings, and a reliability target exactly under Poisson
    /// arrivals.
    pub fn aggregated(&self) -> AdmissionResult<WorkerSizing> {
        let sla = self.sla;
        sla.validate()?;
        let ttft_max_s = sla.required_ttft_max_s("an aggregated engine")?;
        let itl_max_s = sla.required_itl_max_s("an aggregated engine")?;
        let arrivals = self.arrivals.with_target(self.reliability)?;
        let arrival_interval_s = 1.0 / sla.rate_rps;
        if !arrival_interval_s.is_finite() {
            return Err(AdmissionError::InvalidInput(format!(
                "sla.rate_rps = {} is too small: the arrival interval 1/R is not finite",
                sla.rate_rps
            )));
        }
        let engine = AggregatedEngine {
            curves: self.curves,
            ttft_max_s,
            itl_max_s,
            arrival_interval_s,
            arrivals,
            sizing: self.sizing,
            itl_policy: self.itl_policy,
        };
        self.sized(WorkerKind::Aggregated, None, engine.evaluate()?)
    }

    /// A prefill worker at every measured share. It reads
    /// `ttft_max_s`, and a reliability target exactly under Poisson
    /// arrivals.
    pub fn prefill(&self) -> AdmissionResult<WorkerSizing> {
        self.sla.validate()?;
        let worker = PrefillWorker {
            curves: self.curves,
            rate_rps: self.sla.rate_rps,
            ttft_max_s: self.sla.required_ttft_max_s("a prefill worker")?,
            arrivals: self.arrivals.with_target(self.reliability)?,
            ceiling_cap: MAX_QUEUE_CEILING,
        };
        self.sized(WorkerKind::Prefill, None, worker.evaluate()?)
    }

    /// A decode worker at every measured share for one handoff rate. It
    /// reads `itl_max_s`; `sla.rate_rps` must be
    /// valid and is not read.
    pub fn decode(&self, handoff: Handoff) -> AdmissionResult<WorkerSizing> {
        self.sla.validate()?;
        let itl_max_s = self.sla.required_itl_max_s("a decode worker")?;
        let handoff_rate_rps = handoff.rate_rps;
        if !(handoff_rate_rps.is_finite() && handoff_rate_rps > 0.0) {
            return Err(AdmissionError::InvalidInput(format!(
                "handoff_rate_rps must be finite and greater than 0, found {handoff_rate_rps}"
            )));
        }
        let worker = DecodeWorker {
            curves: self.curves,
            itl_max_s,
            handoff_rate_rps,
        };
        self.sized(WorkerKind::Decode, Some(handoff), worker.evaluate())
    }

    /// The handoff of a decode worker downstream of a prefill worker on
    /// `prefill_share`: `1 / T_p` with `T_p = n_F F_p` of that
    /// share.
    ///
    /// The share must be a measured one with a prefill time. It is the
    /// caller's choice of prefill share, so it is not required to be
    /// admissible here.
    pub fn handoff_from_prefill_share(&self, prefill_share: Share) -> AdmissionResult<Handoff> {
        let curve = self.curves.get(prefill_share).ok_or_else(|| {
            AdmissionError::InvalidInput(format!(
                "prefill_share {prefill_share} is not a measured share of the curves; the handoff \
                 rate is read from a measured prefill time and is never interpolated"
            ))
        })?;
        let prefill_chunk_s = curve.prefill_chunk_s().map_err(|error| {
            AdmissionError::InvalidInput(format!(
                "prefill_share {prefill_share} cannot give a handoff rate: {error}"
            ))
        })?;
        let service_time_s = f64::from(self.curves.workload().prefill_passes()) * prefill_chunk_s;
        Ok(Handoff {
            rate_rps: pessimistic_handoff_rate_rps(service_time_s)?,
            basis: HandoffBasis::PrefillServiceTime,
            prefill_share: Some(prefill_share),
        })
    }

    /// Assemble a [`WorkerSizing`] from the reports of every share,
    /// ascending: the SM count of each share with memory, the options, and
    /// what blocks the worker when it has none.
    fn sized(
        &self,
        worker: WorkerKind,
        handoff: Option<Handoff>,
        mut shares: Vec<ShareReport>,
    ) -> AdmissionResult<WorkerSizing> {
        if let Some(total_sms) = self.sm_count {
            for report in shares.iter_mut().filter(|report| report.memory.is_some()) {
                report.sm_count = Some(report.share.sm_count(total_sms));
            }
        }
        // A prefill worker that queues hands requests to decode at up to
        // 1 / T_p.
        let hands_off = worker == WorkerKind::Prefill && self.arrivals == ArrivalProcess::Poisson;
        let mut admissible = Vec::new();
        for report in &shares {
            let Some((share, memory_bytes)) = placeable(report) else {
                continue;
            };
            let handoff_rate_rps = if hands_off {
                report
                    .occupancy_time_s
                    .map(pessimistic_handoff_rate_rps)
                    .transpose()?
            } else {
                None
            };
            admissible.push(Footprint {
                share,
                memory_bytes,
                handoff_rate_rps,
            });
        }
        let options = non_dominated(admissible)
            .into_iter()
            .map(|footprint| footprint.share)
            .collect::<Vec<_>>();
        let (blocking_check, blocking_reason) = match (options.is_empty(), shares.last()) {
            (true, Some(largest)) => (
                largest.verdict.blocking_check.clone(),
                Some(format!(
                    "no measured share is admissible; the largest measured share {} is blocked: {}",
                    largest.share,
                    largest
                        .verdict
                        .blocking_reason
                        .as_deref()
                        .unwrap_or("its memory could not be computed")
                )),
            ),
            _ => (None, None),
        };
        Ok(WorkerSizing {
            worker,
            handoff,
            shares,
            options,
            blocking_check,
            blocking_reason,
        })
    }
}

/// What an admissible share costs: the quantities dominance compares.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Footprint {
    share: Share,
    memory_bytes: f64,
    /// For a prefill worker under Poisson arrivals: the rate at which this
    /// share hands requests to decode at most, `1 / T_p`. A lower
    /// rate is better.
    handoff_rate_rps: Option<f64>,
}

/// Drop every footprint another footprint dominates, keeping ascending
/// order of ϕ.
///
/// A footprint is dominated when another has a share no larger, memory no
/// larger and, where both carry one, a handoff rate no larger, with at
/// least one of them strictly smaller.
///
/// With shares and memory alone, the footprints that remain need strictly
/// less memory as the share grows: a larger share runs the same load with
/// a smaller batch, trading compute for memory.
fn non_dominated(mut footprints: Vec<Footprint>) -> Vec<Footprint> {
    footprints.sort_by_key(|footprint| footprint.share);
    let dominates = |better: &Footprint, worse: &Footprint| {
        let handoff = match (better.handoff_rate_rps, worse.handoff_rate_rps) {
            (Some(better), Some(worse)) => Some((better <= worse, better < worse)),
            _ => None,
        };
        let no_worse = better.share <= worse.share
            && better.memory_bytes <= worse.memory_bytes
            && handoff.is_none_or(|(no_worse, _)| no_worse);
        let strictly_better = better.share < worse.share
            || better.memory_bytes < worse.memory_bytes
            || handoff.is_some_and(|(_, strictly)| strictly);
        no_worse && strictly_better
    };
    let kept: Vec<bool> = footprints
        .iter()
        .map(|footprint| !footprints.iter().any(|other| dominates(other, footprint)))
        .collect();
    let mut kept = kept.into_iter();
    footprints.retain(|_| kept.next().unwrap_or(false));
    footprints
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;

    fn inputs<'a>(curves: &'a ShareCurves, sla: &'a Sla) -> SizingInputs<'a> {
        SizingInputs {
            curves,
            sla,
            arrivals: ArrivalProcess::Deterministic,
            reliability: None,
            sizing: Sizing::Nominal,
            itl_policy: ItlPolicy::Mean,
            sm_count: None,
        }
    }

    fn option(phi: f64, memory_gb: f64, handoff_rate_rps: Option<f64>) -> Footprint {
        Footprint {
            share: share(phi),
            memory_bytes: memory_gb * GB,
            handoff_rate_rps,
        }
    }

    fn shares_of(footprints: &[Footprint]) -> Vec<Share> {
        footprints.iter().map(|footprint| footprint.share).collect()
    }

    /// Dominance by hand, on (ϕ, GB):
    ///
    /// - (0.2, 60): kept; nothing has a share at most 0.2 other than itself.
    /// - (0.3, 60): dropped; (0.2, 60) has a smaller share and equal memory.
    /// - (0.4, 30): kept; every smaller share needs more memory.
    /// - (0.5, 35): dropped; (0.4, 30) is smaller on both.
    /// - (0.6, 30): dropped; (0.4, 30) has a smaller share and equal memory.
    /// - (0.8, 12): kept; every smaller share needs more memory.
    ///
    /// The input order does not matter and the output ascends in ϕ, with
    /// memory strictly falling.
    #[test]
    fn dominated_options_are_dropped() {
        let options = vec![
            option(0.6, 30.0, None),
            option(0.2, 60.0, None),
            option(0.8, 12.0, None),
            option(0.5, 35.0, None),
            option(0.3, 60.0, None),
            option(0.4, 30.0, None),
        ];
        let kept = non_dominated(options);
        assert_eq!(shares_of(&kept), [share(0.2), share(0.4), share(0.8)]);
        assert!(
            kept.windows(2)
                .all(|pair| pair[0].memory_bytes > pair[1].memory_bytes)
        );
        assert!(non_dominated(Vec::new()).is_empty());
    }

    /// A prefill option also carries the handoff rate it imposes on its
    /// decode worker, and a lower rate is better. With equal memory:
    ///
    /// - (0.2, 20 rps): kept.
    /// - (0.3, 12.5 rps): kept; it is larger than 0.2 but hands off more
    ///   slowly, so its decode worker carries a smaller batch.
    /// - (0.4, 25 rps): dropped; 0.2 is smaller and hands off more slowly.
    /// - (0.5, 12.5 rps): dropped; 0.3 is smaller at the same rate.
    #[test]
    fn a_larger_prefill_share_is_kept_only_if_it_hands_off_more_slowly() {
        let kept = non_dominated(vec![
            option(0.2, 10.9, Some(20.0)),
            option(0.3, 10.9, Some(12.5)),
            option(0.4, 10.9, Some(25.0)),
            option(0.5, 10.9, Some(12.5)),
        ]);
        assert_eq!(shares_of(&kept), [share(0.2), share(0.3)]);
    }

    /// The options of a decode worker are its admissible shares with the
    /// dominated ones dropped, and admissibility is read share by share.
    ///
    /// R = 10 requests/s, OSL = 100, γ(ISL + OSL) = 1 GB, K_oh = 10 GB,
    /// ITL_max = 100 ms. With `b_d = ⌈R · OSL · F_d^real⌉`, the ITL ceiling
    /// `F_d^real ≤ ITL_max` and `K_d = K_oh + b_d γ (ISL + OSL)`:
    ///
    /// | ϕ   | F_d^real | b_d | K_d    | result                             |
    /// |-----|----------|-----|--------|------------------------------------|
    /// | 0.2 | 49.3 ms  | 50  | 60 GB  | option                             |
    /// | 0.3 | 49.3 ms  | 50  | 60 GB  | admissible, dominated by 0.2       |
    /// | 0.4 | 19.3 ms  | 20  | 30 GB  | option                             |
    /// | 0.5 | 120 ms   | 120 | 130 GB | not admissible: above ITL_max      |
    /// | 0.6 | 19.3 ms  | 20  | 30 GB  | admissible, dominated by 0.4       |
    ///
    /// Share 0.5 is slower than its neighbours, as a measured curve may be;
    /// it does not hide share 0.6.
    #[test]
    fn options_are_the_admissible_shares_that_no_other_share_beats() {
        let curves = curves(
            round_workload(),
            ROUND_GAMMA,
            vec![
                flat_entry(0.2, 10.0 * GB, 0.05, 0.0493),
                flat_entry(0.3, 10.0 * GB, 0.05, 0.0493),
                flat_entry(0.4, 10.0 * GB, 0.05, 0.0193),
                flat_entry(0.5, 10.0 * GB, 0.05, 0.1200),
                flat_entry(0.6, 10.0 * GB, 0.05, 0.0193),
            ],
        );
        let sla = trade_off_sla();
        let sizing = inputs(&curves, &sla)
            .decode(Handoff {
                rate_rps: 10.0,
                basis: HandoffBasis::ArrivalRate,
                prefill_share: None,
            })
            .unwrap();

        let admissible: Vec<bool> = sizing
            .shares
            .iter()
            .map(|report| report.verdict.admissible)
            .collect();
        assert_eq!(admissible, [true, true, true, false, true]);
        let memory: Vec<Option<f64>> = sizing
            .shares
            .iter()
            .map(|report| report.memory.map(|memory| memory.total_bytes))
            .collect();
        assert_eq!(
            memory,
            [60.0, 60.0, 30.0, 130.0, 30.0].map(|gigabytes| Some(gigabytes * GB))
        );
        assert_eq!(
            sizing.shares[3].verdict.blocking_check.as_deref(),
            Some("itl_ceiling")
        );

        assert_eq!(sizing.options, [share(0.2), share(0.4)]);
        assert_eq!(
            sizing.options_with_memory().collect::<Vec<_>>(),
            [(share(0.2), 60.0 * GB), (share(0.4), 30.0 * GB)]
        );
        assert_eq!(
            (&sizing.blocking_check, &sizing.blocking_reason),
            (&None, &None)
        );
    }

    /// Each worker checks what it reads of the request before a share is
    /// evaluated. A subnormal rate is positive and finite, but the
    /// aggregated engine's arrival interval `1/R` is not; a decode worker's
    /// handoff rate must be a rate; and an SLA field that is given must be
    /// valid for every worker.
    #[test]
    fn each_worker_checks_what_it_reads_before_it_is_evaluated() {
        let curves = trade_off_curves();
        let at_rate = |rate_rps| sla(rate_rps, 1.0, 0.1);
        let zero = at_rate(0.0);
        assert!(message(inputs(&curves, &zero).aggregated()).contains("sla.rate_rps"));
        let subnormal = at_rate(1e-320);
        assert!(
            message(inputs(&curves, &subnormal).aggregated())
                .contains("arrival interval 1/R is not finite")
        );

        let valid = trade_off_sla();
        for rate_rps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let handoff = Handoff {
                rate_rps,
                basis: HandoffBasis::Given,
                prefill_share: None,
            };
            let error = message(inputs(&curves, &valid).decode(handoff));
            assert!(error.contains("handoff_rate_rps"), "{error}");
        }

        let invalid = sla(10.0, 1.0, 0.0);
        let handoff = Handoff {
            rate_rps: 10.0,
            basis: HandoffBasis::Given,
            prefill_share: None,
        };
        assert!(inputs(&curves, &invalid).decode(handoff).is_err());
        assert!(inputs(&curves, &invalid).prefill().is_err());
    }

    /// A report states what to configure on the engine at its share.
    ///
    /// Aggregated, the Qwen3-4B-sized model at share 0.20 on a GPU with 148
    /// SMs:
    /// ⌈0.2 × 148⌉ = ⌈29.6⌉ = 30 SMs, b_agg = b_p + b_d = 2 sequences, and a
    /// KV pool of 2 × 147456 × 2304 = 679,477,248 bytes.
    ///
    /// Prefill and decode, the round model at share 0.2: one sequence and
    /// 1 × 1 MB × 900 = 0.9 GB; 50 sequences and 50 × 1 GB.
    #[test]
    fn a_report_states_the_sm_count_the_batches_and_the_kv_pool() {
        let qwen3_4b = qwen3_4b_curves(&[0.15, 0.20]);
        let qwen3_4b_sla = qwen3_4b_sla();
        let target = one_hour();
        let aggregated = SizingInputs {
            arrivals: ArrivalProcess::Poisson,
            reliability: Some(&target),
            sm_count: Some(148),
            ..inputs(&qwen3_4b, &qwen3_4b_sla)
        }
        .aggregated()
        .unwrap();
        assert_eq!(aggregated.options, [share(0.20)]);
        let option = &aggregated.shares[1];
        assert_eq!(option.share, share(0.20));
        let memory = option.memory.unwrap();
        assert_eq!(memory.total_bytes, 9_269_411_840.0);
        assert_eq!(option.sm_count, Some(30));
        assert_eq!(memory.kv_cache_bytes, 679_477_248.0);
        assert_eq!(
            option.prefill_batch.unwrap() + option.decode_batch.unwrap(),
            2
        );
        // The memory a packer places is the pool plus the fixed overhead.
        assert_eq!(memory.total_bytes, 8.0 * GIB + memory.kv_cache_bytes);

        let curves = trade_off_curves();
        let sla = trade_off_sla();
        let inputs = inputs(&curves, &sla);
        let prefill = inputs.prefill().unwrap();
        assert_eq!(prefill.options[0], share(0.2));
        let option = &prefill.shares[0];
        assert_eq!(option.sm_count, None);
        assert_eq!(option.memory.unwrap().kv_cache_bytes, 0.9 * GB);
        assert_eq!(option.prefill_batch, Some(1));
        let decode = inputs
            .decode(Handoff {
                rate_rps: 10.0,
                basis: HandoffBasis::ArrivalRate,
                prefill_share: None,
            })
            .unwrap();
        assert_eq!(decode.options[0], share(0.2));
        let option = &decode.shares[0];
        assert_eq!(option.memory.unwrap().kv_cache_bytes, 50.0 * GB);
        assert_eq!(option.decode_batch, Some(50));
    }

    /// A worker with no admissible share names the check that blocks its
    /// largest measured share, which is the one most likely to serve it.
    /// A reason that is not a failed comparison names no check.
    #[test]
    fn a_worker_without_an_admissible_share_names_what_blocks_it() {
        // The Qwen3-4B-sized model measured at share 0.15 only: the
        // reliability target fails (τ̄ ≈ 34 min against 1 h).
        let curves = qwen3_4b_curves(&[0.15]);
        let sla = qwen3_4b_sla();
        let target = one_hour();
        let sizing = SizingInputs {
            arrivals: ArrivalProcess::Poisson,
            reliability: Some(&target),
            ..inputs(&curves, &sla)
        }
        .aggregated()
        .unwrap();
        assert!(sizing.options.is_empty());
        assert_eq!(
            sizing.blocking_check.as_deref(),
            Some("mean_time_to_violation_s")
        );
        let reason = sizing.blocking_reason.as_deref().unwrap();
        assert!(
            reason.starts_with(
                "no measured share is admissible; the largest measured share 0.150 is blocked: \
                 mean_time_to_violation_s failed"
            ),
            "{reason}"
        );

        // A curve file without prefill times cannot size a prefill worker.
        let mut entry = flat_entry(0.2, 10.0 * GB, 0.05, 0.0493);
        entry.prefill_chunk_s = None;
        let curves = super::super::test_support::curves(round_workload(), ROUND_GAMMA, vec![entry]);
        let sla = trade_off_sla();
        let sizing = inputs(&curves, &sla).prefill().unwrap();
        assert!(sizing.options.is_empty());
        assert_eq!(
            sizing.blocking_check.as_deref(),
            Some("missing_measurement")
        );
        assert_eq!(
            sizing.shares[0].verdict.blocking_check.as_deref(),
            Some("missing_measurement")
        );
        let reason = sizing.blocking_reason.as_deref().unwrap();
        assert!(reason.contains("missing prefill_chunk_s"), "{reason}");
    }

    /// Under Poisson arrivals a prefill share imposes the handoff rate
    /// `1 / T_p` on decode: 1 / 0.05 s = 20 requests/s at share
    /// 0.2. Share 0.4 hands off at 1 / 0.02 s = 50 requests/s with the same
    /// memory, so it is dominated.
    #[test]
    fn a_queueing_prefill_share_hands_off_at_one_over_its_service_time() {
        let curves = trade_off_curves();
        let sla = trade_off_sla();
        let target = one_hour();
        let poisson = SizingInputs {
            arrivals: ArrivalProcess::Poisson,
            reliability: Some(&target),
            ..inputs(&curves, &sla)
        };
        let prefill = poisson.prefill().unwrap();
        assert_eq!(prefill.options, [share(0.2)]);
        assert_eq!(
            poisson
                .handoff_from_prefill_share(share(0.2))
                .unwrap()
                .rate_rps,
            20.0
        );

        let handoff = poisson.handoff_from_prefill_share(share(0.4)).unwrap();
        assert_eq!(
            handoff,
            Handoff {
                rate_rps: 50.0,
                basis: HandoffBasis::PrefillServiceTime,
                prefill_share: Some(share(0.4)),
            }
        );
        let error = poisson
            .handoff_from_prefill_share(share(0.3))
            .unwrap_err()
            .to_string();
        assert!(error.contains("not a measured share"), "{error}");
    }
}
