// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The per-GPU tests and first-fit placement.
//!
//! A worker fits a GPU when its share and its memory both fit next to what
//! is already there. The tests are the same for aggregated engines and for
//! disaggregated workers:
//!
//! - **Compute**, `Σ ϕ_m ≤ 1` in fraction form, evaluated in
//!   integers as `Σ per-mille ≤ 1000`.
//! - **Memory**, `Σ K_m ≤ µ`, evaluated in whole bytes:
//!   each footprint is rounded up and the capacity down before they are
//!   compared, so the sum is exact and does not depend on its order.
//!
//! [`Gpus::place`] is first fit over a worker's options. The order in which
//! workers are offered, largest smallest-share first, is the caller's.

use super::error::{AdmissionError, AdmissionResult};
use super::share::Share;

/// `2^53`: every whole number of bytes up to it is an exact `f64`.
const LARGEST_EXACT_BYTES: f64 = 9_007_199_254_740_992.0;

/// What one worker needs from a GPU under one of its options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Demand {
    /// The share, in parts per thousand.
    pub per_mille: u16,
    /// The memory, in whole bytes.
    pub bytes: u64,
}

impl Demand {
    /// A share and a memory in bytes, rounded up to whole bytes so that
    /// per-GPU sums are exact integers. `what` names the memory when it is
    /// not a valid number of bytes.
    pub fn new(per_mille: u16, memory_bytes: f64, what: &str) -> AdmissionResult<Self> {
        if memory_bytes.is_finite() && (0.0..=LARGEST_EXACT_BYTES).contains(&memory_bytes) {
            Ok(Self {
                per_mille,
                bytes: memory_bytes.ceil() as u64,
            })
        } else {
            Err(AdmissionError::InvalidInput(format!(
                "{what} must be a finite number of bytes in [0, 2^53], found {memory_bytes}"
            )))
        }
    }
}

/// A memory capacity as whole bytes, rounded down.
pub(super) fn whole_bytes_available(what: &str, bytes: f64) -> AdmissionResult<u64> {
    if bytes.is_finite() && (1.0..=LARGEST_EXACT_BYTES).contains(&bytes) {
        Ok(bytes.floor() as u64)
    } else {
        Err(AdmissionError::InvalidInput(format!(
            "{what} must be a finite number of bytes in [1, 2^53], found {bytes}"
        )))
    }
}

/// What is taken on one GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Occupancy {
    /// `Σ ϕ` of everything on the GPU, in parts per thousand.
    pub per_mille: u64,
    /// `Σ K` of everything on the GPU, in whole bytes.
    pub bytes: u64,
}

impl Occupancy {
    /// The occupancy of a GPU that holds `demands`.
    pub fn of(demands: impl IntoIterator<Item = Demand>) -> Self {
        demands
            .into_iter()
            .fold(Self::default(), |occupancy, demand| occupancy.with(demand))
    }

    /// This occupancy with one more worker.
    pub fn with(self, demand: Demand) -> Self {
        Self {
            per_mille: self.per_mille + u64::from(demand.per_mille),
            bytes: self.bytes.saturating_add(demand.bytes),
        }
    }

    /// The compute test, `Σ per-mille ≤ 1000`.
    pub fn compute_fits(self) -> bool {
        self.per_mille <= u64::from(Share::PER_MILLE_PER_GPU)
    }

    /// The memory test, `Σ bytes ≤ µ`.
    pub fn memory_fits(self, capacity_bytes: u64) -> bool {
        self.bytes <= capacity_bytes
    }

    /// Both per-GPU tests.
    pub fn fits(self, capacity_bytes: u64) -> bool {
        self.compute_fits() && self.memory_fits(capacity_bytes)
    }
}

/// Where a worker was placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Placement {
    /// The index of the GPU.
    pub gpu: usize,
    /// The index of the option that was used.
    pub option: usize,
}

/// The GPUs of one pool, each with what it holds.
#[derive(Clone, Debug)]
pub(super) struct Gpus {
    capacity_bytes: u64,
    occupancy: Vec<Occupancy>,
}

impl Gpus {
    /// A pool of GPUs with `capacity_bytes` of memory each, starting from
    /// the GPUs that already hold `residents`.
    pub fn new(capacity_bytes: u64, residents: impl IntoIterator<Item = Occupancy>) -> Self {
        Self {
            capacity_bytes,
            occupancy: residents.into_iter().collect(),
        }
    }

    /// What each GPU holds, in the order the GPUs were added.
    pub fn occupancy(&self) -> &[Occupancy] {
        &self.occupancy
    }

    /// Place one worker by first fit and return where it went.
    ///
    /// `options` are the worker's options in ascending order of share, the
    /// first being the one admission chooses. The worker goes to the
    /// first GPU that passes both tests with the first option. If no GPU
    /// does, the next larger option is tried on every GPU in turn: it helps
    /// exactly where memory was what blocked the smaller one, because it
    /// needs less memory and more compute. Only when no option fits
    /// any GPU is a new GPU opened, with the first option that fits an
    /// empty one.
    ///
    /// Trying every GPU with a smaller share before any GPU with a larger
    /// one keeps SMs free: a worker is moved up its curve only when that
    /// saves a GPU.
    ///
    /// Returns `None` when no option fits even an empty GPU. The pool is
    /// then unchanged.
    pub fn place(&mut self, options: &[Demand]) -> Option<Placement> {
        for (option, &demand) in options.iter().enumerate() {
            let fit = self
                .occupancy
                .iter()
                .position(|occupancy| occupancy.with(demand).fits(self.capacity_bytes));
            if let Some(gpu) = fit {
                self.occupancy[gpu] = self.occupancy[gpu].with(demand);
                return Some(Placement { gpu, option });
            }
        }
        let (option, &demand) = options
            .iter()
            .enumerate()
            .find(|(_, demand)| Occupancy::of([**demand]).fits(self.capacity_bytes))?;
        self.occupancy.push(Occupancy::of([demand]));
        Some(Placement {
            gpu: self.occupancy.len() - 1,
            option,
        })
    }
}

/// A lower bound on the GPUs a pool needs, in each resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LowerBound {
    /// `⌈Σ smallest share / 1⌉`: no packing uses less compute.
    pub compute: u64,
    /// `⌈Σ smallest memory / µ⌉`: no packing uses less memory.
    pub memory: u64,
}

impl LowerBound {
    /// The bound for a pool that holds `demands`: each resident, and for
    /// each worker the smallest share and the smallest memory among its
    /// options. The two minima of a worker may belong to different options,
    /// so no packing does better in either resource.
    pub fn of(capacity_bytes: u64, demands: impl IntoIterator<Item = Demand>) -> Self {
        let total = Occupancy::of(demands);
        Self {
            compute: total
                .per_mille
                .div_ceil(u64::from(Share::PER_MILLE_PER_GPU)),
            memory: total.bytes.div_ceil(capacity_bytes.max(1)),
        }
    }

    /// The larger of the two bounds.
    pub fn gpus(self) -> u64 {
        self.compute.max(self.memory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    fn demand(per_mille: u16, gigabytes: u64) -> Demand {
        Demand {
            per_mille,
            bytes: gigabytes * GB,
        }
    }

    fn place_all(gpus: &mut Gpus, workers: &[&[Demand]]) -> Vec<Placement> {
        workers
            .iter()
            .map(|options| gpus.place(options).expect("fits an empty GPU"))
            .collect()
    }

    /// Hand calculation: ten shares of 0.1 are 1000 per mille, exactly one
    /// GPU. As floats they sum to 0.9999999999999999, and eleven of them to
    /// 1.0999999999999999, so a float test could not be trusted at the
    /// boundary. In integers the tenth fits and the eleventh does not.
    #[test]
    fn ten_tenths_fill_one_gpu_exactly_and_an_eleventh_opens_another() {
        let tenth = [demand(100, 1)];
        let mut gpus = Gpus::new(100 * GB, []);
        let placements = place_all(&mut gpus, &[&tenth[..]; 10]);
        assert!(placements.iter().all(|placement| placement.gpu == 0));
        assert_eq!(gpus.occupancy().len(), 1);
        assert_eq!(gpus.occupancy()[0].per_mille, 1000);
        assert!(gpus.occupancy()[0].compute_fits());

        let eleventh = gpus.place(&tenth).unwrap();
        assert_eq!(eleventh, Placement { gpu: 1, option: 0 });
        assert_eq!(gpus.occupancy()[0].per_mille, 1000);
        assert_eq!(gpus.occupancy()[1].per_mille, 100);
    }

    /// Each test blocks on its own. Hand calculation on a 100 GB GPU:
    /// 0.6 + 0.5 = 1.1 fails compute though 20 GB fits; 60 + 50 = 110 GB
    /// fails memory though 0.2 fits; and a sum exactly at either limit
    /// fits.
    #[test]
    fn compute_and_memory_are_tested_separately() {
        let capacity = 100 * GB;
        let half_full = Occupancy::of([demand(600, 60)]);
        let over_compute = half_full.with(demand(500, 10));
        assert!(!over_compute.compute_fits() && over_compute.memory_fits(capacity));
        assert!(!over_compute.fits(capacity));
        let over_memory = half_full.with(demand(100, 50));
        assert!(over_memory.compute_fits() && !over_memory.memory_fits(capacity));
        assert!(!over_memory.fits(capacity));
        let exact = half_full.with(demand(400, 40));
        assert_eq!((exact.per_mille, exact.bytes), (1000, capacity));
        assert!(exact.fits(capacity));
        let one_byte_over = exact.with(Demand {
            per_mille: 0,
            bytes: 1,
        });
        assert!(!one_byte_over.memory_fits(capacity));
    }

    /// Moving up the curve saves a GPU. Three identical decode
    /// workers on 100 GB GPUs, each with two options: share 0.2 with 60 GB,
    /// or share 0.4 with 30 GB.
    ///
    /// Smallest share only: 60 + 60 = 120 GB > 100 GB, so each worker needs
    /// its own GPU: 3 GPUs, with 0.8 of each GPU's SMs idle.
    ///
    /// With the larger option: the first worker takes GPU 0 at 0.2 / 60 GB.
    /// The second does not fit there at 0.2 (120 GB), but does at 0.4:
    /// 0.6 of the SMs and 90 GB. The third fits GPU 0 at neither option
    /// (0.2: 150 GB; 0.4: 1.0 of the SMs fits, 120 GB does not) and opens
    /// GPU 1 at its smallest share. 2 GPUs.
    #[test]
    fn a_larger_share_is_used_where_memory_blocks_the_smallest() {
        let capacity = 100 * GB;
        let smallest_only = [demand(200, 60)];
        let mut gpus = Gpus::new(capacity, []);
        place_all(&mut gpus, &[&smallest_only[..]; 3]);
        assert_eq!(gpus.occupancy().len(), 3);

        let both = [demand(200, 60), demand(400, 30)];
        let mut gpus = Gpus::new(capacity, []);
        let placements = place_all(&mut gpus, &[&both[..]; 3]);
        assert_eq!(
            placements,
            [
                Placement { gpu: 0, option: 0 },
                Placement { gpu: 0, option: 1 },
                Placement { gpu: 1, option: 0 },
            ]
        );
        assert_eq!(
            gpus.occupancy(),
            [
                Occupancy {
                    per_mille: 600,
                    bytes: 90 * GB
                },
                Occupancy {
                    per_mille: 200,
                    bytes: 60 * GB
                },
            ]
        );
    }

    /// The smallest share is tried on every GPU before a larger share is
    /// tried on any. GPU 0 holds 50 GB and GPU 1 holds 10 GB; a worker with
    /// options 0.2 / 60 GB and 0.4 / 30 GB fits GPU 0 only at 0.4 (80 GB)
    /// and GPU 1 at 0.2 (70 GB). It goes to GPU 1 and keeps 0.2 of a GPU's
    /// SMs free.
    #[test]
    fn a_smaller_share_on_a_later_gpu_wins_over_a_larger_share_on_an_earlier_one() {
        let residents = [
            Occupancy::of([demand(100, 50)]),
            Occupancy::of([demand(100, 10)]),
        ];
        let mut gpus = Gpus::new(100 * GB, residents);
        let placement = gpus.place(&[demand(200, 60), demand(400, 30)]).unwrap();
        assert_eq!(placement, Placement { gpu: 1, option: 0 });
    }

    /// A larger share cannot help where compute is what blocks. GPU 0 holds
    /// 0.9 of its SMs: the worker fits it at neither 0.2 nor 0.4 and opens
    /// a GPU at its smallest share.
    #[test]
    fn a_new_gpu_is_opened_with_the_smallest_share_that_fits_it() {
        let mut gpus = Gpus::new(100 * GB, [Occupancy::of([demand(900, 1)])]);
        let placement = gpus.place(&[demand(200, 60), demand(400, 30)]).unwrap();
        assert_eq!(placement, Placement { gpu: 1, option: 0 });

        // The smallest share needs more memory than a GPU has; the next
        // option is the first that fits an empty GPU.
        let mut gpus = Gpus::new(100 * GB, []);
        let placement = gpus.place(&[demand(200, 120), demand(400, 80)]).unwrap();
        assert_eq!(placement, Placement { gpu: 0, option: 1 });

        // No option fits an empty GPU: nothing is placed.
        let before = gpus.occupancy().to_vec();
        assert_eq!(gpus.place(&[demand(200, 120), demand(400, 101)]), None);
        assert_eq!(gpus.place(&[]), None);
        assert_eq!(gpus.occupancy(), before);
    }

    /// Residents count against both tests. GPU 0 holds residents with 0.7
    /// of its SMs and 40 GB of 100 GB. By hand: a 0.3 / 50 GB worker fits
    /// (1.0 and 90 GB); a second 0.3 worker does not (1.3) and opens GPU 1.
    #[test]
    fn residents_count_against_both_tests() {
        let residents = Occupancy::of([demand(500, 30), demand(200, 10)]);
        assert_eq!((residents.per_mille, residents.bytes), (700, 40 * GB));
        let mut gpus = Gpus::new(100 * GB, [residents]);
        let worker = [demand(300, 50)];
        assert_eq!(gpus.place(&worker).unwrap().gpu, 0);
        assert_eq!(gpus.place(&worker).unwrap().gpu, 1);
        assert_eq!(
            gpus.occupancy()[0],
            Occupancy {
                per_mille: 1000,
                bytes: 90 * GB
            }
        );
    }

    /// Hand calculation of the bound on 100 GB GPUs. Three workers whose
    /// smallest share is 0.2 and smallest memory 30 GB: Σ share = 0.6 → 1
    /// GPU, Σ memory = 90 GB → 1 GPU. With a resident of 0.5 / 20 GB:
    /// 1.1 → 2 GPUs by compute, 110 GB → 2 GPUs by memory. Seven workers of
    /// 0.1 / 40 GB: 0.7 → 1 GPU by compute, 280 GB → 3 GPUs by memory.
    #[test]
    fn lower_bound_is_the_larger_of_the_compute_and_memory_bounds() {
        let capacity = 100 * GB;
        // The two minima come from different options.
        let smallest = demand(200, 30);
        let bound = LowerBound::of(capacity, [smallest; 3]);
        assert_eq!((bound.compute, bound.memory, bound.gpus()), (1, 1, 1));

        let resident = demand(500, 20);
        let bound = LowerBound::of(capacity, [resident, smallest, smallest, smallest]);
        assert_eq!((bound.compute, bound.memory, bound.gpus()), (2, 2, 2));

        let bound = LowerBound::of(capacity, [demand(100, 40); 7]);
        assert_eq!((bound.compute, bound.memory, bound.gpus()), (1, 3, 3));

        let empty = LowerBound::of(capacity, []);
        assert_eq!(empty.gpus(), 0);
    }

    /// Memory is compared in whole bytes, rounded against the fit: a need
    /// up, a capacity down.
    #[test]
    fn bytes_are_rounded_against_the_fit() {
        let needed = |bytes| Demand::new(1, bytes, "x").map(|demand| demand.bytes);
        assert_eq!(needed(0.0).unwrap(), 0);
        assert_eq!(needed(0.25).unwrap(), 1);
        assert_eq!(needed(7.0).unwrap(), 7);
        assert_eq!(whole_bytes_available("x", 7.75).unwrap(), 7);
        assert_eq!(
            whole_bytes_available("x", LARGEST_EXACT_BYTES).unwrap(),
            1 << 53
        );
        for bytes in [-1.0, f64::NAN, f64::INFINITY, 2.0 * LARGEST_EXACT_BYTES] {
            let error = Demand::new(1, bytes, "the need").unwrap_err().to_string();
            assert!(error.contains("the need"), "{error}");
            assert!(whole_bytes_available("x", bytes).is_err());
        }
        // A capacity below one byte holds nothing.
        assert!(whole_bytes_available("x", 0.5).is_err());
    }
}
