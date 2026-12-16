// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project.
// Modified Rust simulation of vLLM b3563fc65ae0f5359802593d78e7ea097e1fed31
// scheduling contracts; immutable sources and license: THIRD_PARTY_NOTICES.md.
// `TrtllmForcedAcceptance` adapts TensorRT-LLM's forced speculative acceptance
// (`tensorrt_llm/_torch/speculative/{interface.py,fused_accept.py}`) at commit
// 7a44720abe0f72f78f45a9db4cf95d1d443aec77 (Apache-2.0); see THIRD_PARTY_NOTICES.md.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use crate::splitmix64_at;

const DEFAULT_CONDITIONAL_ACCEPT_RATES: [f64; 5] = [0.85, 0.3, 0.0, 0.0, 0.0];

/// Parse and normalize MTP/EAGLE conditional draft-token acceptance rates.
///
/// The result always has exactly `nextn` entries. Missing trailing rates are
/// zero-filled and extra entries are ignored, matching scheduler semantics.
pub fn normalize_conditional_accept_rates(
    nextn: usize,
    rates: Option<&str>,
) -> anyhow::Result<Vec<f64>> {
    anyhow::ensure!(
        (1..=7).contains(&nextn),
        "aic_nextn must be in 1..=7, got {nextn}"
    );
    let mut parsed = match rates.map(str::trim).filter(|rates| !rates.is_empty()) {
        Some(rates) => rates
            .split(',')
            .map(|rate| {
                rate.trim().parse::<f64>().map_err(|error| {
                    anyhow::anyhow!("invalid aic_nextn_accept_rates value {rate:?}: {error}")
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?,
        None => DEFAULT_CONDITIONAL_ACCEPT_RATES.to_vec(),
    };

    for (index, rate) in parsed.iter().copied().enumerate() {
        anyhow::ensure!(
            rate.is_finite() && (0.0..=1.0).contains(&rate),
            "aic_nextn_accept_rates[{index}] must be finite and in [0, 1], got {rate}"
        );
    }

    parsed.resize(nextn, 0.0);
    Ok(parsed)
}

/// Seeded draft-acceptance sampler. `SmallRng` keeps per-round sampling cheap,
/// but its algorithm, and so the stream for a seed, may change with `rand`.
pub(crate) struct SpeculativeDecodeSampler {
    conditional_accept_rates: Vec<f64>,
    rng: SmallRng,
}

impl SpeculativeDecodeSampler {
    pub(crate) fn new(conditional_accept_rates: Vec<f64>, seed: u64) -> Self {
        Self {
            conditional_accept_rates,
            rng: SmallRng::seed_from_u64(seed),
        }
    }

    /// Sample verification acceptance including the base token. Callers clamp
    /// emitted output separately so telemetry retains pre-truncation acceptance.
    pub(crate) fn sample_accepted_tokens(&mut self) -> usize {
        self.sample_accepted_tokens_up_to(usize::MAX)
    }

    /// Verification cannot accept drafts that were excluded by the scheduler's
    /// token budget. Do not consume RNG draws for those unscheduled positions.
    pub(crate) fn sample_accepted_tokens_up_to(&mut self, max_tokens: usize) -> usize {
        debug_assert!(max_tokens > 0);
        let mut output_tokens = 1;
        for rate in self
            .conditional_accept_rates
            .iter()
            .take(max_tokens.saturating_sub(1))
        {
            if !self.rng.random_bool(*rate) {
                break;
            }
            output_tokens += 1;
        }
        output_tokens
    }
}

/// TensorRT-LLM's forced draft count, shared by ranks at the same forward and slot.
pub(crate) struct TrtllmForcedAcceptance {
    int_part: usize,
    frac: f32,
}

impl TrtllmForcedAcceptance {
    /// A forced count has leading ones, at most one fraction, then zeros.
    pub(crate) fn from_conditional_rates(rates: &[f64]) -> anyhow::Result<Self> {
        let int_part = rates.iter().take_while(|rate| **rate == 1.0).count();
        let frac = rates.get(int_part).copied().unwrap_or(0.0);
        anyhow::ensure!(
            rates.iter().skip(int_part + 1).all(|rate| *rate == 0.0),
            "nextn_acceptance_sampling=trtllm_forced requires conditional acceptance rates of the \
             form [1, ..., 1, fraction, 0, ..., 0] (a forced accepted-draft count), got {rates:?}"
        );
        Ok(Self {
            int_part,
            frac: frac as f32,
        })
    }

    /// Includes the base token. The one-based counter advances on all ranks.
    pub(crate) fn total_tokens(&self, counter: u64, slot: usize, limit: usize) -> usize {
        let base = (self.int_part + 1).min(limit);
        if self.frac == 0.0 || base == limit {
            return base;
        }
        let index = counter
            .wrapping_mul(6007)
            .wrapping_add((slot as u64).wrapping_mul(1009));
        base + usize::from(forced_acceptance_draw(index) < self.frac)
    }
}

/// Use TensorRT-LLM's 65,536-entry layout, seed, and float32 precision with
/// SplitMix64 values in place of its torch.rand values.
fn forced_acceptance_draw(index: u64) -> f32 {
    let bits = splitmix64_at(0xACCE9D, index & 0xffff);
    (bits >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_and_one_rates_are_exact() {
        let mut zero = SpeculativeDecodeSampler::new(vec![0.0, 1.0], 42);
        assert_eq!(zero.sample_accepted_tokens(), 1);

        let mut one = SpeculativeDecodeSampler::new(vec![1.0, 1.0], 42);
        assert_eq!(one.sample_accepted_tokens(), 3);
    }

    #[test]
    fn sampling_stops_at_first_rejection() {
        let mut sampler = SpeculativeDecodeSampler::new(vec![1.0, 0.0, 1.0], 42);
        assert_eq!(sampler.sample_accepted_tokens(), 2);
    }

    #[test]
    fn depth_seven_accepts_all_drafts_when_the_budget_allows() {
        let curve = Some("1,1,1,1,1,1,1");
        let mut sampler = SpeculativeDecodeSampler::new(
            normalize_conditional_accept_rates(7, curve).unwrap(),
            42,
        );
        assert_eq!(sampler.sample_accepted_tokens(), 8);
        assert_eq!(sampler.sample_accepted_tokens_up_to(7), 7);
        assert!(normalize_conditional_accept_rates(8, curve).is_err());
    }

    #[test]
    fn unscheduled_drafts_do_not_advance_the_rng() {
        let rates = vec![0.7, 0.5, 0.2];
        let mut clipped = SpeculativeDecodeSampler::new(rates.clone(), 42);
        let mut untouched = SpeculativeDecodeSampler::new(rates, 42);
        assert_eq!(clipped.sample_accepted_tokens_up_to(1), 1);
        assert_eq!(
            clipped.sample_accepted_tokens(),
            untouched.sample_accepted_tokens()
        );
        let mut full_accept = SpeculativeDecodeSampler::new(vec![1.0; 3], 42);
        assert_eq!(full_accept.sample_accepted_tokens_up_to(2), 2);
    }

    #[test]
    fn equal_seeds_produce_equal_streams() {
        let rates = vec![0.8, 0.6, 0.4];
        let mut left = SpeculativeDecodeSampler::new(rates.clone(), 123);
        let mut right = SpeculativeDecodeSampler::new(rates, 123);
        let left_samples: Vec<_> = (0..100).map(|_| left.sample_accepted_tokens()).collect();
        let right_samples: Vec<_> = (0..100).map(|_| right.sample_accepted_tokens()).collect();
        assert_eq!(left_samples, right_samples);
    }

    #[test]
    fn worker_seed_offsets_produce_distinct_streams() {
        let rates = vec![0.8, 0.6, 0.4];
        let mut left = SpeculativeDecodeSampler::new(rates.clone(), 42);
        let mut right = SpeculativeDecodeSampler::new(rates, 43);
        let left_samples: Vec<_> = (0..100).map(|_| left.sample_accepted_tokens()).collect();
        let right_samples: Vec<_> = (0..100).map(|_| right.sample_accepted_tokens()).collect();
        assert_ne!(left_samples, right_samples);
    }

    #[test]
    fn empirical_mean_matches_conditional_expectation() {
        let rates = vec![0.7, 0.5, 0.2];
        let expected = 1.0 + 0.7 + 0.7 * 0.5 + 0.7 * 0.5 * 0.2;
        let mut sampler = SpeculativeDecodeSampler::new(rates, 42);
        let samples = 200_000;
        let mean = (0..samples)
            .map(|_| sampler.sample_accepted_tokens() as f64)
            .sum::<f64>()
            / samples as f64;
        assert!(
            (mean - expected).abs() < 0.01,
            "mean={mean}, expected={expected}"
        );
    }

    #[test]
    fn rates_are_validated_then_padded_or_truncated() {
        assert_eq!(
            normalize_conditional_accept_rates(3, Some("1, 0.5")).unwrap(),
            vec![1.0, 0.5, 0.0]
        );
        assert_eq!(
            normalize_conditional_accept_rates(2, Some("1,0.5,0.25")).unwrap(),
            vec![1.0, 0.5]
        );
        for rates in ["nan", "inf", "-0.1", "1.1", "not-a-rate"] {
            assert!(normalize_conditional_accept_rates(1, Some(rates)).is_err());
        }
    }

    #[test]
    fn forced_acceptance_pool_has_stable_draws() {
        // Pool entries in units of 2^-24, including the wrap to slot zero.
        let draws = [0, 1, 2, 65535, 65536]
            .map(|index| (forced_acceptance_draw(index) * (1u32 << 24) as f32) as u32);
        assert_eq!(draws, [3219816, 5444248, 6582567, 10792512, 3219816]);
    }

    #[test]
    fn forced_acceptance_handles_integer_and_fractional_counts() {
        for (rates, total) in [([0.0, 0.0], 1), ([1.0, 0.0], 2), ([1.0, 1.0], 3)] {
            let sampler = TrtllmForcedAcceptance::from_conditional_rates(&rates).unwrap();
            assert_eq!(sampler.total_tokens(1, 0, 3), total);
            assert_eq!(sampler.total_tokens(1, 0, 2), total.min(2));
        }

        let sampler = TrtllmForcedAcceptance::from_conditional_rates(&[1.0, 0.6, 0.0]).unwrap();
        // At forward 3 the first draw is about 0.944 and the second 0.526.
        assert_eq!(sampler.total_tokens(3, 0, 4), 2);
        assert_eq!(sampler.total_tokens(3, 1, 4), 3);
    }
}
