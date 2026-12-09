// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SLA survival of a single-server queue under Poisson arrivals.
//!
//! The same analysis covers an aggregated engine and a dedicated prefill
//! worker; the two differ only in what the tick and the queue ceiling are,
//! which the caller supplies. The normalization is always one service per tick:
//! the tick `Δt` is the worker's service time (`T_eff` or `T_p`) and the mean
//! number of arrivals per tick is the utilization, `λ = ρ`.
//!
//! The queue length follows Lindley's recursion `L ← max(0, L + a − 1)`.
//! An SLA violation is the first time the queue exceeds the ceiling `l_max`,
//! so compliance is a first-passage event, evaluated with the sub-stochastic
//! one-step kernel `Q` on states `0..=l_max`:
//!
//! - [`SurvivalChain::p_sla`] is `P_SLA(N) = Σ_l (π_0 Q^N)(l)`.
//! - [`SurvivalChain::mean_time_to_violation_s`] is the horizon-free
//!   `Δt / (1 − θ_1)` with `θ_1` the Perron root of `Q`.
//! - [`evaluate_reliability`] tests a [`ReliabilityTarget`] against either.
//!
//! Numerical choices, none of which change the model:
//!
//! - The kernel is built in closed form, rather than by accumulating arrival
//!   counts up to a fixed `amax`: every entry is one Poisson term or an
//!   exact partial sum, so there is no truncation parameter.
//! - `Q^N` uses binary exponentiation, because a wall-clock window can be
//!   millions of ticks. A short window is stepped tick by tick instead, over
//!   the non-zero entries of `Q`, when that is the cheaper of the two. A
//!   single state (`l_max = 0`) uses the closed form `(1 − d_0)^N`.
//! - The mass dropped above the ceiling is kept in an absorbing "violated"
//!   state instead of being discarded, so `1 − P_SLA(N)` is a sum of
//!   non-negative terms rather than a difference from one. After every
//!   product, each row's surviving and violated mass are made to sum to
//!   exactly one, deriving the larger side from the smaller; without this, a
//!   survival probability that rounds to one beside an accurately stored
//!   escape probability lets the violated mass grow linearly in `N` instead
//!   of as `1 − (1 − d)^N`.
//! - `1 − θ_1` is computed as the escape rate `Σ_j v_j d_j`, where `v` is the
//!   left Perron vector normalized to sum to one and `d_j` is the probability
//!   of leaving `[0, l_max]` from state `j`. Summing `v Q = θ_1 v` over all
//!   states gives `1 − θ_1 = Σ_j v_j d_j` exactly, and that sum has no
//!   cancellation. Subtracting an eigenvalue from one loses every digit once
//!   `θ_1` is within 1e-16 of one, which is the regime of a well-provisioned
//!   worker.
//! - The left Perron vector is solved directly rather than by iterating `Q`.
//!   From state `j` the queue drops by at most one per tick, so `Q` is upper
//!   Hessenberg, and balancing the probability that crosses each level gives
//!   the vector by a forward recursion in the queue length
//!   ([`SurvivalChain::quasi_stationary`]). The cost is a few passes over the
//!   kernel instead of tens of matrix squarings. Power iteration remains as
//!   the fallback.

use serde::ser::Error as _;
use serde::{Deserialize, Serialize, Serializer};

use super::error::{ReliabilityError, ReliabilityResult};
use super::types::{
    Check, Comparison, ReliabilityTarget, require_consistent, require_probability, unbounded_f64,
};

/// The largest supported queue ceiling `l_max`.
///
/// The chain holds a dense `(l_max + 1)²` kernel. The horizon-free measure
/// costs a few passes over it. A windowed measure steps a short window tick
/// by tick and otherwise multiplies `(l_max + 2)²` matrices, about 0.2 s per
/// squaring at this maximum in an optimized build and up to `log2 N`
/// squarings. Typical ceilings are of order tens to hundreds. A larger
/// ceiling is refused rather than truncated.
pub const MAX_QUEUE_CEILING: u32 = 1023;

/// Newton steps after which the direct Perron solve gives up and power
/// iteration takes over. The steps observed are at most six.
const MAX_NEWTON_STEPS: u32 = 64;

/// Relative size of a Newton step at which the escape rate is taken as
/// converged.
const NEWTON_TOLERANCE: f64 = 1e-15;

/// Largest componentwise relative difference between `v Q` and `θ_1 v` at
/// which the directly solved Perron vector is accepted. A correct solve is
/// within 1e-13; anything else falls back to power iteration.
const DIRECT_SOLVE_TOLERANCE: f64 = 1e-9;

/// Doublings after which the Perron iteration gives up: `2^64` plain
/// power-iteration steps.
const MAX_PERRON_DOUBLINGS: u32 = 64;

/// Largest componentwise relative change at which the Perron vector is
/// taken as converged.
const PERRON_TOLERANCE: f64 = 1e-12;

/// Components of the normalized Perron vector below this are in or near the
/// subnormal range, where relative change is rounding noise. They are left
/// out of the convergence test. Their contribution to the escape rate is
/// below 1e-280 per tick.
const PERRON_NEGLIGIBLE: f64 = 1e-280;

/// A bound on one state's contribution `v_j d_j` to the escape rate when
/// that contribution rounds to zero: `2^-1072`, four times the smallest
/// subnormal `2^-1074`. In the subnormal range the Poisson terms and the
/// product round to multiples of `2^-1074`, each off by at most half of one,
/// so a contribution computed as zero is below a few of those units.
const ESCAPE_UNDERFLOW_PER_STATE: f64 = f64::from_bits(4);

/// The first tick count at which a window in seconds is refused, `2^53`.
/// Below it every whole number is a double, so the count that covers a
/// window can be found exactly; from it on, neighboring doubles are more
/// than one tick apart.
const MAX_WINDOW_TICKS_FROM_SECONDS: f64 = 9_007_199_254_740_992.0;

/// How far a stored `p_sla + p_violation` may be from one: `4ε = 2^-50`.
/// [`SurvivalChain::survival_and_violation`] forms one probability as one
/// minus the other, off by at most half an ulp of one (`ε/2`), or both from
/// one exponent with `exp` and `expm1`, each within about an ulp of a value
/// at most one (`ε/2`). Adding the pair rounds once more, by at most `ε/2`,
/// so a computed pair is within about `1.5ε` of one, and `4ε` leaves room
/// for a libm a little less accurate than that. A violation probability far
/// below `ε` beside a survival probability of one sums to one exactly.
const PROBABILITY_PAIR_TOLERANCE: f64 = 4.0 * f64::EPSILON;

/// A Poisson tail is summed until the next term is below this fraction of
/// the sum, once the terms are shrinking at least geometrically.
const TAIL_RELATIVE_CUTOFF: f64 = 1e-18;

/// Poisson probability of exactly `k` arrivals, `p_λ(k) = λ^k e^{−λ} / k!`.
fn poisson_pmf(k: u32, lambda: f64) -> f64 {
    let mut probability = (-lambda).exp();
    for arrivals in 1..=k {
        probability *= lambda / f64::from(arrivals);
    }
    probability
}

/// Probability of at most `k` arrivals, `Σ_{a=0}^{k} p_λ(a)`.
fn poisson_lower_sum(k: u32, lambda: f64) -> f64 {
    let mut term = (-lambda).exp();
    let mut sum = term;
    for arrivals in 1..=k {
        term *= lambda / f64::from(arrivals);
        sum += term;
    }
    sum
}

/// Probability of more than `k` arrivals, `Σ_{a>k} p_λ(a)`.
///
/// The tail terms are added directly. Computing `1 − Pr(a ≤ k)` instead
/// would cancel to zero for every tail below 1e-16, and those tails are the
/// escape probabilities that decide the mean time to violation.
fn poisson_upper_tail(k: u32, lambda: f64) -> f64 {
    let mut arrivals = u64::from(k) + 1;
    let mut term = poisson_pmf(k + 1, lambda);
    let mut sum = 0.0;
    while term > 0.0 {
        sum += term;
        arrivals += 1;
        let ratio = lambda / arrivals as f64;
        term *= ratio;
        // Once successive terms at least halve, what remains is below twice
        // the next term.
        if ratio <= 0.5 && term <= sum * TAIL_RELATIVE_CUTOFF {
            break;
        }
    }
    sum
}

/// The first-passage chain of one queueing worker: the kernel `Q` on queue
/// lengths `0..=l_max` at utilization `λ`, with one service per tick.
///
/// `Q(j → l)` is the probability that a queue of length `j` has length `l`
/// one tick later, with one service per tick:
///
/// - `Q(j → l) = p_λ(l − j + 1)` for `1 ≤ l ≤ l_max`,
/// - `Q(j → 0) = Σ_{a=0}^{1−j} p_λ(a)`: `p(0) + p(1)` from an empty queue,
///   `p(0)` from one waiting request, and zero otherwise. This is the
///   reflection at zero: unused service capacity is lost, not banked.
///
/// Mass that would land above `l_max` is dropped. The dropped mass from
/// state `j` is the escape probability `d_j = Pr(a > l_max − j + 1)`, and it
/// makes `Q` sub-stochastic.
#[derive(Clone, Debug)]
pub struct SurvivalChain {
    utilization: f64,
    l_max: u32,
    /// Number of states, `l_max + 1`.
    size: usize,
    /// Row-major `Q`: `kernel[j * size + l] = Q(j → l)`.
    kernel: Vec<f64>,
    /// `escape[j] = d_j`.
    escape: Vec<f64>,
    /// How many arrival counts `0, 1, 2, …` have a non-zero probability in
    /// double precision. A row of `Q` is zero beyond this many entries from
    /// its first non-zero one, because `p_λ(a)` underflows for large `a`.
    band: usize,
}

impl SurvivalChain {
    /// Build the chain for utilization `λ = ρ` and queue ceiling `l_max`.
    ///
    /// `utilization` must satisfy `0 < λ < 1`. A worker at `λ ≥ 1` has no
    /// stationary queue; that is the caller's stability failure (`ρ < 1`)
    /// to report before building a chain, so it is an
    /// input error here. `l_max` may be 0, a single state: any request that
    /// would have to wait violates the SLA. `l_max` above
    /// [`MAX_QUEUE_CEILING`] is refused.
    pub fn new(utilization: f64, l_max: u32) -> ReliabilityResult<Self> {
        require_chain_domain(utilization, l_max)?;
        let size = l_max as usize + 1;

        // pmf[a] = p_λ(a) for a in 0..=l_max + 1, the largest arrival count
        // that can stay within the ceiling (from an empty queue).
        let mut pmf = Vec::with_capacity(size + 1);
        let mut probability = (-utilization).exp();
        pmf.push(probability);
        for arrivals in 1..=size {
            probability *= utilization / arrivals as f64;
            pmf.push(probability);
        }

        let mut kernel = vec![0.0; size * size];
        let mut escape = Vec::with_capacity(size);
        for from in 0..size {
            let row = &mut kernel[from * size..(from + 1) * size];
            // The reflection at zero: Σ_{a=0}^{1-j} p(a), an empty sum for j > 1.
            row[0] = match from {
                0 => poisson_lower_sum(1, utilization),
                1 => poisson_lower_sum(0, utilization),
                _ => 0.0,
            };
            // l - j + 1 arrivals move the queue from j to l >= 1; the count
            // is non-negative from l = j - 1 on.
            for (to, entry) in row
                .iter_mut()
                .enumerate()
                .skip(from.saturating_sub(1).max(1))
            {
                *entry = pmf[to + 1 - from];
            }
            let largest_surviving_arrivals = l_max - from as u32 + 1;
            escape.push(poisson_upper_tail(largest_surviving_arrivals, utilization));
        }

        // The pmf decreases in the arrival count for λ < 1, so its non-zero
        // terms are a prefix.
        let band = pmf.iter().take_while(|&&term| term > 0.0).count();

        Ok(Self {
            utilization,
            l_max,
            size,
            kernel,
            escape,
            band,
        })
    }

    /// `P_SLA(N)`: the probability that a queue that starts empty never
    /// exceeds `l_max` through `ticks` ticks. Always in
    /// `[0, 1]`.
    pub fn p_sla(&self, ticks: u64) -> f64 {
        self.survival_and_violation(ticks).0
    }

    /// `(P_SLA(N), 1 − P_SLA(N))`: the probabilities of surviving `ticks`
    /// ticks and of violating the SLA within them.
    ///
    /// The violation probability is the violated mass of
    /// [`Self::distribution_after`]. The survival probability is one minus
    /// it while a violation is the less likely outcome, and the surviving
    /// mass `Σ_l π_N(l)` itself otherwise. Whichever of the two is small is
    /// therefore stored directly and keeps its relative accuracy; the other
    /// is within rounding of one minus it. The two sides sum to one (see
    /// [`conserve_mass`]), so both branches describe the same distribution.
    ///
    /// A single state (`l_max = 0`) has the closed form
    /// `P_SLA(N) = (1 − d)^N` with `d = d_0`, evaluated as
    /// `exp(N · ln_1p(−d))` and its violation as `−expm1(N · ln_1p(−d))`.
    /// The exponent never rises as `N` grows, so neither does the survival
    /// probability, and a longer window never meets a target a shorter one
    /// misses. Binary exponentiation would round differently for each bit
    /// pattern of `N` and could rank neighboring windows either way.
    ///
    /// For `l_max ≥ 1` the matrix power is used, and neighboring windows are
    /// ordered only to its accuracy: two windows whose probabilities differ
    /// by less than its error can get opposite verdicts. The tests bound
    /// that error only at the points they cover: within 1e-12 relatively of
    /// the plain tick-by-tick recursion for windows up to 4097 ticks
    /// (`binary_exponentiation_equals_the_plain_loop`) and of high-precision
    /// reference values for windows up to `3 × 10^16` ticks
    /// (`p_sla_matches_high_precision_reference_over_long_windows`), and
    /// within 1e-14 absolutely of exact enumeration over a few ticks
    /// (`p_sla_equals_brute_force_enumeration`).
    fn survival_and_violation(&self, ticks: u64) -> (f64, f64) {
        if self.size == 1 {
            let ln_survive = ticks as f64 * (-self.escape[0]).ln_1p();
            return (ln_survive.exp(), -ln_survive.exp_m1());
        }
        let distribution = self.distribution_after(ticks);
        let violated = distribution[self.size];
        let survived = if violated <= 0.5 {
            1.0 - violated
        } else {
            distribution[..self.size].iter().sum::<f64>().min(1.0)
        };
        (survived, violated)
    }

    /// The defective distribution `π_N = π_0 Q^N` with `π_0 = e_0`,
    /// followed by the mass it has lost.
    ///
    /// Entry `l ≤ l_max` is `π_N(l)`: the probability that the queue has
    /// length `l` after `ticks` ticks and has not exceeded `l_max` on the
    /// way. The last entry is the probability that it has.
    ///
    /// The chain is extended with an absorbing "violated" state that
    /// receives the escape probabilities `d_j`. Every term is non-negative,
    /// so no product cancels. The extended matrix is applied `N` times by
    /// whichever of [`Self::distribution_by_stepping`] and
    /// [`Self::distribution_by_squaring`] needs fewer multiplications.
    fn distribution_after(&self, ticks: u64) -> Vec<f64> {
        let states = self.size as f64 + 1.0;
        // One tick touches at most `band` entries of each row of `Q`.
        let stepping = ticks as f64 * self.size as f64 * self.band.min(self.size) as f64;
        let squarings = f64::from(ticks.max(1).ilog2());
        let squaring = squarings * states.powi(3) + f64::from(ticks.count_ones()) * states.powi(2);
        if stepping <= squaring {
            self.distribution_by_stepping(ticks)
        } else {
            self.distribution_by_squaring(ticks)
        }
    }

    /// `π_N` by the recursion `π_{t+1} = π_t Q`, one tick at a time, on the
    /// chain extended with the violated state.
    ///
    /// A tick reads only the non-zero entries of `Q`: from state `j` the
    /// queue reaches `j − 1` at the lowest, and the arrival counts with a
    /// non-zero probability are the first `band`. The entries skipped are
    /// exact zeros, so the result is the one a dense product with
    /// [`Self::transition_with_violated_state`] gives. Each new distribution
    /// is passed through [`conserve_mass`], as in
    /// [`Self::distribution_by_squaring`].
    fn distribution_by_stepping(&self, ticks: u64) -> Vec<f64> {
        let size = self.size;
        let transition = self.transition_with_violated_state();
        let stride = size + 1;
        let mut distribution = vec![0.0; stride];
        distribution[0] = 1.0;
        let mut next = vec![0.0; stride];
        for _ in 0..ticks {
            next.fill(0.0);
            for (from, &weight) in distribution[..size].iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                let row = &transition[from * stride..(from + 1) * stride];
                let first = from.saturating_sub(1);
                let end = (first + self.band).min(size);
                for (sum, &entry) in next[first..end].iter_mut().zip(&row[first..end]) {
                    *sum += weight * entry;
                }
                next[size] += weight * row[size];
            }
            // The violated state is absorbing.
            next[size] += distribution[size];
            conserve_mass(&mut next);
            std::mem::swap(&mut distribution, &mut next);
        }
        distribution
    }

    /// `π_N` by binary exponentiation of the chain extended with the
    /// violated state: `⌊log2 N⌋` matrix squarings and at most as many
    /// vector products, instead of `N` vector products.
    ///
    /// Each squared matrix row and each new distribution is passed through
    /// [`conserve_mass`], so its surviving and violated mass sum to exactly
    /// one. Rounding alone does not keep that: where the survival probability
    /// of a row rounds to one but its escape probability is stored
    /// accurately, the row sums to more than one, and every squaring would
    /// double the violated mass while the survivor stayed at one.
    fn distribution_by_squaring(&self, ticks: u64) -> Vec<f64> {
        let size = self.size + 1;
        let mut distribution = vec![0.0; size];
        distribution[0] = 1.0;
        let mut power = self.transition_with_violated_state();
        let mut remaining = ticks;
        while remaining > 0 {
            if remaining & 1 == 1 {
                distribution = row_times_matrix(&distribution, &power, size);
                conserve_mass(&mut distribution);
            }
            remaining >>= 1;
            if remaining > 0 {
                power = matrix_product(&power, &power, size);
                // The last row is the absorbing state, `[0, …, 0, 1]` exactly.
                power
                    .chunks_exact_mut(size)
                    .take(self.size)
                    .for_each(conserve_mass);
            }
        }
        distribution
    }

    /// `Q` extended to a stochastic matrix on `l_max + 2` states: each row
    /// gains its escape probability `d_j` as a transition to a final
    /// "violated" state, which is absorbing. Each row is passed through
    /// [`conserve_mass`].
    fn transition_with_violated_state(&self) -> Vec<f64> {
        let size = self.size + 1;
        let mut transition = Vec::with_capacity(size * size);
        for (row, &escape) in self.kernel.chunks_exact(self.size).zip(&self.escape) {
            let start = transition.len();
            transition.extend_from_slice(row);
            transition.push(escape);
            conserve_mass(&mut transition[start..]);
        }
        transition.resize(size * size - 1, 0.0);
        transition.push(1.0);
        transition
    }

    /// The escape rate per tick, `Σ_j v_j d_j = 1 − θ_1`: the probability
    /// that a long-surviving queue violates the SLA in the next tick.
    ///
    /// `v` is the left Perron vector of `Q` normalized to sum to one, the
    /// quasi-stationary distribution of the queue. It is never negative or
    /// NaN.
    ///
    /// The rate is accurate to about 1e-12 relatively down to about 1e-280,
    /// and in order of magnitude only below that, where the Perron
    /// iteration no longer tests the components that contribute it.
    /// A subnormal rate, below 2.2e-308, is a multiple of `2^-1074 ≈ 4.9e-324`
    /// and off by a few of those units, so its relative error grows to about
    /// `1e-323 / rate`: 1e-13 at 1e-310, 1e-3 at 1e-320. For a very lightly
    /// loaded worker it underflows to zero.
    pub fn escape_rate(&self) -> ReliabilityResult<f64> {
        let quasi_stationary = self.quasi_stationary()?;
        Ok(quasi_stationary
            .iter()
            .zip(&self.escape)
            .map(|(mass, escape)| mass * escape)
            .sum())
    }

    /// The mean time to the first SLA violation, `τ̄ = Δt / (1 − θ_1)`,
    /// for a tick `Δt` of `tick_s` seconds: in seconds,
    /// or in ticks for `tick_s = 1`. `tick_s` must be a finite, positive,
    /// normal number (at least `f64::MIN_POSITIVE ≈ 2.2e-308`); otherwise
    /// this is a [`ReliabilityError::InvalidQueue`].
    ///
    /// The mean assumes the queue starts in its quasi-stationary
    /// distribution, the left Perron vector of [`Self::escape_rate`]: from
    /// there the first violation comes after a geometric number of ticks with
    /// exactly this mean. [`Self::p_sla`] instead starts from an empty queue,
    /// from which the first violation takes at least as long on average,
    /// because the queue must first build up.
    ///
    /// The tick is divided by [`Self::escape_rate`] directly, so the mean in
    /// seconds is finite whenever it is representable, even where the mean
    /// in ticks is not. It carries the precision of the escape rate. A mean
    /// past the float range is `+∞`: a violation is effectively never
    /// expected.
    ///
    /// When the escape rate underflows to zero, each of the `l_max + 1`
    /// terms was below about `2^-1072`, so the mean is above
    /// `Δt / ((l_max + 1) · 2^-1072)`. That is `+∞` when the bound itself is
    /// past the float range, which is every tick above about `3.6e-15 ·
    /// (l_max + 1)` seconds. For a shorter tick the mean is finite but
    /// unknown, and this is a [`ReliabilityError::Numerical`].
    pub fn mean_time_to_violation_s(&self, tick_s: f64) -> ReliabilityResult<f64> {
        require_tick(tick_s)?;
        self.mean_time_from_escape_rate(tick_s, self.escape_rate()?)
    }

    /// [`Self::mean_time_to_violation_s`] from an escape rate already
    /// computed.
    fn mean_time_from_escape_rate(&self, tick_s: f64, escape_rate: f64) -> ReliabilityResult<f64> {
        if escape_rate > 0.0 {
            return Ok(tick_s / escape_rate);
        }
        let lower_bound = tick_s / (self.size as f64 * ESCAPE_UNDERFLOW_PER_STATE);
        if lower_bound == f64::INFINITY {
            Ok(f64::INFINITY)
        } else {
            Err(ReliabilityError::Numerical(format!(
                "the escape rate underflows to 0, so the mean time to violation is above \
                 {lower_bound} s but cannot be computed (utilization {}, l_max {}, tick_s {tick_s})",
                self.utilization, self.l_max
            )))
        }
    }

    /// Refuse a verdict `τ̄ ≥ τ_min` that the rounding of a subnormal escape
    /// rate could change.
    ///
    /// A subnormal rate is the sum of `l_max + 1` subnormal terms, each off by
    /// less than [`ESCAPE_UNDERFLOW_PER_STATE`], so the true rate is within
    /// `(l_max + 1) · 2^-1072` of it, a large relative error once the rate is
    /// a few hundred units of `2^-1074`. The true mean then lies between
    /// `Δt` divided by the rate plus and minus that error, widened by one
    /// ulp for the rounding of each division. If `τ_min` falls between the
    /// two bounds the verdict is unknown and this is a
    /// [`ReliabilityError::Numerical`]. A normal rate keeps its relative
    /// accuracy, and a mean past the float range is `+∞` as before.
    fn require_decided_mean(
        &self,
        tick_s: f64,
        escape_rate: f64,
        tau_min_s: f64,
    ) -> ReliabilityResult<()> {
        if !(escape_rate > 0.0 && escape_rate < f64::MIN_POSITIVE) {
            return Ok(());
        }
        let error = self.size as f64 * ESCAPE_UNDERFLOW_PER_STATE;
        let shortest = (tick_s / (escape_rate + error)).next_down();
        let longest = (tick_s / (escape_rate - error).max(0.0)).next_up();
        if (shortest >= tau_min_s) == (longest >= tau_min_s) {
            return Ok(());
        }
        Err(ReliabilityError::Numerical(format!(
            "the escape rate {escape_rate:e} is subnormal, so the mean time to violation is \
             only known to lie in [{shortest:e}, {longest:e}] s, which contains tau_min_s \
             {tau_min_s:e} (utilization {:e}, l_max {}, tick_s {tick_s:e})",
            self.utilization, self.l_max
        )))
    }

    /// The left Perron vector of `Q`, non-negative and summing to one: the
    /// quasi-stationary distribution of the queue.
    ///
    /// It is solved directly ([`Self::quasi_stationary_by_level_crossing`]).
    /// Power iteration ([`Self::quasi_stationary_by_power_iteration`]) takes
    /// over if the direct solve does not converge or its result is not a
    /// fixed point of one step of `Q`.
    fn quasi_stationary(&self) -> ReliabilityResult<Vec<f64>> {
        match self.quasi_stationary_by_level_crossing() {
            Some(vector) => Ok(vector),
            None => self.quasi_stationary_by_power_iteration(),
        }
    }

    /// The left Perron vector by balancing the probability that crosses each
    /// queue length, or `None` when the solve cannot be trusted.
    ///
    /// The queue drops by at most one per tick, so `Q` is upper Hessenberg.
    /// Summing the eigenvector equation `v Q = θ v` over the columns `0..=l`
    /// leaves, for each `l < l_max`,
    ///
    /// ```text
    /// v_{l+1} p_λ(0) = Σ_{j≤l} v_j Pr(a > l − j + 1) − (1 − θ) Σ_{j≤l} v_j
    /// ```
    ///
    /// The mass that steps down from `l + 1` to `l` balances the mass that
    /// jumps from `0..=l` to above `l`, less what the levels `0..=l` lose to
    /// the decay. With `v_0 = 1` this gives every component from the lower
    /// ones for a trial `ε = 1 − θ`. The equation for `l = l_max` is the one
    /// left over, `g(ε) = Σ_j v_j (d_j − ε) = 0`, and its smallest root is
    /// `1 − θ_1`.
    ///
    /// The root is found by Newton's method from `ε = 0`. `g` is the
    /// characteristic polynomial of `Q` in `ε`, and every other root has a
    /// larger real part than the Perron one, so from below the Newton step is
    /// positive and never passes the root: the iterates increase to it. For
    /// `ε` below the root the recursion's vector is a positive multiple of a
    /// row of the resolvent `(θ − Q)^{-1}`, which is positive, so no
    /// component changes sign on the way.
    ///
    /// The sums are of non-negative terms except for the decay term, which
    /// is small wherever the worker is far from saturation, so each
    /// component keeps its relative accuracy however small it is. That is
    /// what the escape rate needs: it is decided by the components at the
    /// top of the queue.
    fn quasi_stationary_by_level_crossing(&self) -> Option<Vec<f64>> {
        let mut escape_rate = 0.0;
        let mut solve = self.level_crossing(escape_rate)?;
        let mut converged = false;
        for _ in 0..MAX_NEWTON_STEPS {
            // g' = Σ_j v_j' (d_j − ε) − Σ_j v_j is negative below the root.
            if solve.residual_slope.is_nan() || solve.residual_slope >= 0.0 {
                return None;
            }
            let step = -solve.residual / solve.residual_slope;
            let next = escape_rate + step;
            if !next.is_finite() {
                return None;
            }
            // Rounding ends the monotone approach with a step that is
            // negligible or negative.
            if step <= NEWTON_TOLERANCE * next {
                converged = true;
                break;
            }
            escape_rate = next;
            solve = self.level_crossing(escape_rate)?;
        }
        if !converged {
            return None;
        }
        let mut vector = solve.vector;
        vector
            .iter_mut()
            .for_each(|component| *component /= solve.mass);
        self.is_fixed_by_one_step(&vector).then_some(vector)
    }

    /// The vector the level-crossing recursion gives for a trial escape rate
    /// `ε`, with `v_0 = 1`, and the residual of the last level's equation
    /// with its derivative in `ε`. `None` when a component is negative or
    /// not finite.
    fn level_crossing(&self, escape_rate: f64) -> Option<LevelCrossing> {
        let size = self.size;
        let no_arrivals = (-self.utilization).exp();
        // Pr(a > k) = escape[size − k] for k in 1..=size, and it is zero in
        // double precision beyond the first `reach` of them.
        let reach = self
            .escape
            .iter()
            .rev()
            .take_while(|&&tail| tail > 0.0)
            .count();
        let dot = |values: &[f64], tails: &[f64]| -> f64 {
            values
                .iter()
                .zip(tails)
                .map(|(value, tail)| value * tail)
                .sum()
        };

        let mut vector = Vec::with_capacity(size);
        // d v_j / d ε, by differentiating the recursion.
        let mut slope = Vec::with_capacity(size);
        vector.push(1.0);
        slope.push(0.0);
        let mut mass = 1.0;
        let mut mass_slope = 0.0;
        for level in 0..size - 1 {
            // Σ_{j≤level} v_j Pr(a > level − j + 1), smallest tails first.
            let first = (level + 1).saturating_sub(reach);
            let tails = &self.escape[first + size - level - 1..];
            let crossing = dot(&vector[first..], tails);
            let crossing_slope = dot(&slope[first..], tails);

            let mut next = (crossing - escape_rate * mass) / no_arrivals;
            let mut next_slope = (crossing_slope - mass - escape_rate * mass_slope) / no_arrivals;
            if next < 0.0 {
                // Below the root the component is positive. In the
                // subnormal range rounding can take it below zero, and it is
                // then zero to every figure that matters.
                if crossing >= PERRON_NEGLIGIBLE {
                    return None;
                }
                next = 0.0;
                next_slope = 0.0;
            }
            if !(next.is_finite() && next_slope.is_finite()) {
                return None;
            }
            vector.push(next);
            slope.push(next_slope);
            mass += next;
            mass_slope += next_slope;
        }

        let escaping = dot(&vector, &self.escape);
        let escaping_slope = dot(&slope, &self.escape);
        let residual = escaping - escape_rate * mass;
        let residual_slope = escaping_slope - escape_rate * mass_slope - mass;
        (residual.is_finite() && residual_slope.is_finite() && mass.is_finite()).then_some(
            LevelCrossing {
                vector,
                mass,
                residual,
                residual_slope,
            },
        )
    }

    /// Whether `vector`, summing to one, satisfies `v Q = θ v` componentwise
    /// to [`DIRECT_SOLVE_TOLERANCE`], with `θ` the mass one step keeps. This
    /// reads the kernel, not the level-crossing sums that produced the
    /// vector.
    fn is_fixed_by_one_step(&self, vector: &[f64]) -> bool {
        let stepped = row_times_matrix(vector, &self.kernel, self.size);
        let kept: f64 = stepped.iter().sum();
        kept > 0.0
            && kept.is_finite()
            && vector.iter().zip(&stepped).all(|(&before, &after)| {
                let expected = kept * before;
                after.max(expected) < PERRON_NEGLIGIBLE
                    || (after - expected).abs() <= DIRECT_SOLVE_TOLERANCE * expected
            })
    }

    /// The left Perron vector of `Q` by power iteration.
    ///
    /// `Q` is irreducible and aperiodic on `0..=l_max` for `0 < λ < 1` (every
    /// state reaches its neighbors and itself in one tick), so power
    /// iteration `v ← v Q / ‖v Q‖₁` converges to the unique positive left
    /// eigenvector. The iteration takes doubling strides: round `k` applies
    /// `Q^(2^k)`, obtained by squaring the previous round's matrix and
    /// rescaling it by a scalar to stay in range. This reaches `2^k − 1`
    /// plain steps in `k` rounds, which matters near `λ = 1` where the
    /// spectral gap is small and plain iteration needs millions of steps.
    ///
    /// Convergence is declared when a whole stride leaves every component
    /// unchanged to [`PERRON_TOLERANCE`], relatively. Testing a long stride
    /// rather than a single step rules out the false convergence of a slowly
    /// mixing chain. Every product is of non-negative numbers, so each
    /// component keeps its relative accuracy however small it is; the small
    /// components at the top of the queue are the ones that decide the
    /// escape rate.
    fn quasi_stationary_by_power_iteration(&self) -> ReliabilityResult<Vec<f64>> {
        let size = self.size;
        let mut vector = vec![1.0 / size as f64; size];
        let mut stride = self.kernel.clone();
        for _ in 0..MAX_PERRON_DOUBLINGS {
            let mut next = row_times_matrix(&vector, &stride, size);
            let mass: f64 = next.iter().sum();
            if !(mass > 0.0 && mass.is_finite()) {
                return Err(perron_failure(self, "the iterate lost all mass"));
            }
            next.iter_mut().for_each(|component| *component /= mass);

            let converged = vector.iter().zip(&next).all(|(&before, &after)| {
                after.max(before) < PERRON_NEGLIGIBLE
                    || (after - before).abs() <= PERRON_TOLERANCE * after
            });
            vector = next;
            if converged {
                return Ok(vector);
            }

            stride = matrix_product(&stride, &stride, size);
            let largest = stride.iter().copied().fold(0.0, f64::max);
            if !(largest > 0.0 && largest.is_finite()) {
                return Err(perron_failure(
                    self,
                    "the squared kernel left the float range",
                ));
            }
            stride.iter_mut().for_each(|entry| *entry /= largest);
        }
        Err(perron_failure(
            self,
            "the Perron vector did not converge within 2^64 steps",
        ))
    }
}

/// Require `0 < utilization < 1` and `l_max ≤` [`MAX_QUEUE_CEILING`], the
/// domain of [`SurvivalChain::new`].
fn require_chain_domain(utilization: f64, l_max: u32) -> ReliabilityResult<()> {
    if !(utilization > 0.0 && utilization < 1.0) {
        return Err(ReliabilityError::InvalidQueue(format!(
            "utilization must satisfy 0 < utilization < 1, found {utilization}"
        )));
    }
    if l_max > MAX_QUEUE_CEILING {
        return Err(ReliabilityError::InvalidQueue(format!(
            "queue ceiling l_max = {l_max} exceeds the supported maximum {MAX_QUEUE_CEILING}"
        )));
    }
    Ok(())
}

/// Require the tick `Δt`, in seconds, to be a finite, positive, normal
/// number.
///
/// A subnormal tick is refused because it has lost relative precision:
/// `Δt / (1 − θ_1)` with a subnormal `Δt` rounds to a multiple of
/// `2^-1074`, which can be off by a large fraction of itself and so decide
/// `τ̄ ≥ τ_min` the wrong way. With a normal tick, and an escape rate of at
/// most one, the mean is normal too and keeps its relative accuracy.
fn require_tick(tick_s: f64) -> ReliabilityResult<()> {
    if tick_s.is_finite() && tick_s >= f64::MIN_POSITIVE {
        Ok(())
    } else {
        Err(ReliabilityError::InvalidQueue(format!(
            "tick_s must be a finite normal number greater than 0, found {tick_s:e}"
        )))
    }
}

/// One pass of the level-crossing recursion at a trial escape rate.
struct LevelCrossing {
    /// The vector, with `v_0 = 1`.
    vector: Vec<f64>,
    /// `Σ_j v_j`.
    mass: f64,
    /// `g(ε) = Σ_j v_j (d_j − ε)`: zero at an eigenvalue `θ = 1 − ε`.
    residual: f64,
    /// `g'(ε)`.
    residual_slope: f64,
}

fn perron_failure(chain: &SurvivalChain, what: &str) -> ReliabilityError {
    ReliabilityError::Numerical(format!(
        "{what} (utilization {}, l_max {})",
        chain.utilization, chain.l_max
    ))
}

/// Make a row of the extended chain sum to exactly one: its surviving
/// entries, followed by its violated entry.
///
/// The smaller side is trusted and the larger one derived from it. While the
/// violated mass is at most one half, the surviving entries are rescaled by
/// a common factor to sum to one minus it (a row with no surviving mass is
/// left as it is); otherwise the violated mass is set to one minus the
/// surviving sum. The trusted side is never formed as a difference from one,
/// so a small probability on either side keeps its relative accuracy.
fn conserve_mass(row: &mut [f64]) {
    let Some((violated, surviving)) = row.split_last_mut() else {
        return;
    };
    let surviving_mass: f64 = surviving.iter().sum();
    if *violated <= 0.5 {
        if surviving_mass > 0.0 {
            let scale = (1.0 - *violated) / surviving_mass;
            surviving.iter_mut().for_each(|entry| *entry *= scale);
        }
    } else {
        *violated = 1.0 - surviving_mass;
    }
}

/// `row · matrix` for a row vector and a row-major square matrix.
fn row_times_matrix(row: &[f64], matrix: &[f64], size: usize) -> Vec<f64> {
    let mut product = vec![0.0; size];
    for (&weight, matrix_row) in row.iter().zip(matrix.chunks_exact(size)) {
        if weight == 0.0 {
            continue;
        }
        for (sum, &entry) in product.iter_mut().zip(matrix_row) {
            *sum += weight * entry;
        }
    }
    product
}

/// `left · right` for row-major square matrices.
fn matrix_product(left: &[f64], right: &[f64], size: usize) -> Vec<f64> {
    let mut product = vec![0.0; size * size];
    for (left_row, product_row) in left.chunks_exact(size).zip(product.chunks_exact_mut(size)) {
        for (&weight, right_row) in left_row.iter().zip(right.chunks_exact(size)) {
            if weight == 0.0 {
                continue;
            }
            for (sum, &entry) in product_row.iter_mut().zip(right_row) {
                *sum += weight * entry;
            }
        }
    }
    product
}

/// The reliability measure that was evaluated for a queueing worker.
///
/// Deserializing refuses a measure outside its domain, read on its own or
/// inside a [`ReliabilityEvaluation`]: probabilities outside `[0, 1]` or
/// not summing to one, a mean time to violation that is not positive, a
/// target that [`ReliabilityTarget::validate`] refuses, and a field that
/// does not belong to its `criterion`. Serializing refuses the same
/// measure, so a written measure can always be read back.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "ReliabilityMeasureFields")]
pub enum ReliabilityMeasure {
    /// A windowed target: `P_SLA(N) ≥ P_tol`, decided as
    /// `1 − P_SLA(N) ≤ 1 − P_tol` when `P_tol ≥ 1/2`.
    Window {
        /// `P_SLA(N)`, the probability of meeting the SLA through the window.
        p_sla: f64,
        /// `1 − P_SLA(N)`, the probability of violating the SLA within the
        /// window. Stored on its own rather than derived from `p_sla`, so a
        /// violation probability far below 1e-16 is not rounded away.
        p_violation: f64,
        /// The required probability `P_tol`.
        p_tol: f64,
        /// The window `N` in ticks: as given, or `⌈window_s / Δt⌉`.
        window_ticks: u64,
    },
    /// A horizon-free target: `τ̄ ≥ τ_min`.
    MeanTimeToViolation {
        /// `τ̄ = Δt / (1 − θ_1)`, in seconds. `+∞` (JSON `null`) when a
        /// violation is effectively never expected. It is the mean from the
        /// quasi-stationary distribution of the queue, not from an empty
        /// queue as `p_sla` is; see
        /// [`SurvivalChain::mean_time_to_violation_s`].
        mean_time_to_violation_s: f64,
        /// The required mean time to first violation `τ_min`, in seconds.
        tau_min_s: f64,
    },
}

impl Serialize for ReliabilityMeasure {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate().map_err(S::Error::custom)?;
        ReliabilityMeasureFields::from(*self).serialize(serializer)
    }
}

impl ReliabilityMeasure {
    /// The inequality this measure is tested by; see
    /// [`ReliabilityEvaluation::check`].
    fn check(&self) -> Check {
        match *self {
            Self::Window {
                p_sla,
                p_violation,
                p_tol,
                ..
            } => {
                if p_tol >= 0.5 {
                    Check::new(
                        "sla_violation_probability",
                        p_violation,
                        Comparison::AtMost,
                        1.0 - p_tol,
                    )
                } else {
                    Check::new(
                        "sla_survival_probability",
                        p_sla,
                        Comparison::AtLeast,
                        p_tol,
                    )
                }
            }
            Self::MeanTimeToViolation {
                mean_time_to_violation_s,
                tau_min_s,
            } => Check::new(
                "mean_time_to_violation_s",
                mean_time_to_violation_s,
                Comparison::AtLeast,
                tau_min_s,
            ),
        }
    }
}

impl ReliabilityMeasure {
    /// Require the probabilities in `[0, 1]` and summing to one within
    /// [`PROBABILITY_PAIR_TOLERANCE`], a positive mean time to violation,
    /// and the target the measure was evaluated against to pass
    /// [`ReliabilityTarget::validate`].
    fn validate(&self) -> ReliabilityResult<()> {
        let target = match *self {
            Self::Window {
                p_sla,
                p_violation,
                p_tol,
                window_ticks,
            } => {
                require_probability("reliability", "p_sla", p_sla)?;
                require_probability("reliability", "p_violation", p_violation)?;
                if (p_sla + p_violation - 1.0).abs() > PROBABILITY_PAIR_TOLERANCE {
                    return Err(ReliabilityError::InvalidInput(format!(
                        "reliability.p_sla {p_sla} and reliability.p_violation {p_violation} \
                         must sum to 1"
                    )));
                }
                ReliabilityTarget::WindowTicks {
                    p_tol,
                    window_ticks,
                }
            }
            Self::MeanTimeToViolation {
                mean_time_to_violation_s,
                tau_min_s,
            } => {
                if mean_time_to_violation_s.is_nan() || mean_time_to_violation_s <= 0.0 {
                    return Err(ReliabilityError::InvalidInput(format!(
                        "reliability.mean_time_to_violation_s must be greater than 0, found \
                         {mean_time_to_violation_s}"
                    )));
                }
                ReliabilityTarget::MeanTimeToViolation { tau_min_s }
            }
        };
        target.validate()
    }
}

/// The serialized form of a [`ReliabilityMeasure`]: read before the measure
/// is accepted, and written once it is validated. Each criterion takes only
/// its own fields.
#[derive(Serialize, Deserialize)]
#[serde(tag = "criterion", rename_all = "snake_case", deny_unknown_fields)]
enum ReliabilityMeasureFields {
    Window {
        p_sla: f64,
        p_violation: f64,
        p_tol: f64,
        window_ticks: u64,
    },
    MeanTimeToViolation {
        #[serde(with = "unbounded_f64")]
        mean_time_to_violation_s: f64,
        tau_min_s: f64,
    },
}

impl From<ReliabilityMeasure> for ReliabilityMeasureFields {
    fn from(measure: ReliabilityMeasure) -> Self {
        match measure {
            ReliabilityMeasure::Window {
                p_sla,
                p_violation,
                p_tol,
                window_ticks,
            } => Self::Window {
                p_sla,
                p_violation,
                p_tol,
                window_ticks,
            },
            ReliabilityMeasure::MeanTimeToViolation {
                mean_time_to_violation_s,
                tau_min_s,
            } => Self::MeanTimeToViolation {
                mean_time_to_violation_s,
                tau_min_s,
            },
        }
    }
}

impl TryFrom<ReliabilityMeasureFields> for ReliabilityMeasure {
    type Error = ReliabilityError;

    fn try_from(fields: ReliabilityMeasureFields) -> ReliabilityResult<Self> {
        let measure = match fields {
            ReliabilityMeasureFields::Window {
                p_sla,
                p_violation,
                p_tol,
                window_ticks,
            } => Self::Window {
                p_sla,
                p_violation,
                p_tol,
                window_ticks,
            },
            ReliabilityMeasureFields::MeanTimeToViolation {
                mean_time_to_violation_s,
                tau_min_s,
            } => Self::MeanTimeToViolation {
                mean_time_to_violation_s,
                tau_min_s,
            },
        };
        measure.validate()?;
        Ok(measure)
    }
}

/// A [`ReliabilityTarget`] evaluated for one queueing worker.
///
/// Deserializing refuses inputs that [`evaluate_reliability`] refuses (see
/// [`SurvivalChain::new`] and its `tick_s`), a measure outside its domain
/// (see [`ReliabilityMeasure`] and [`ReliabilityTarget::validate`]), a mean
/// time to violation shorter than one tick, a `passed` flag that
/// contradicts the measure, and an unknown field. Serializing refuses the
/// same evaluation, so a written evaluation can always be read back.
///
/// The fields are read through accessors, so an evaluation cannot be
/// changed after it is made or read, and its `passed` always agrees with
/// its measure.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "ReliabilityEvaluationFields")]
pub struct ReliabilityEvaluation {
    utilization: f64,
    l_max: u32,
    tick_s: f64,
    measure: ReliabilityMeasure,
    passed: bool,
}

impl ReliabilityEvaluation {
    /// The utilization `λ = ρ` the chain was built for.
    pub fn utilization(&self) -> f64 {
        self.utilization
    }

    /// The queue ceiling `l_max` the chain was built for.
    pub fn l_max(&self) -> u32 {
        self.l_max
    }

    /// The tick `Δt`, in seconds: the worker's service time.
    pub fn tick_s(&self) -> f64 {
        self.tick_s
    }

    /// The measure that matches the target, and its value.
    pub fn measure(&self) -> ReliabilityMeasure {
        self.measure
    }

    /// Whether the target is met: whether the inequality of
    /// [`Self::check`] holds.
    pub fn passed(&self) -> bool {
        self.passed
    }

    /// This evaluation as a row of an admission [`Check`] list. Its
    /// `passed` is the evaluation's.
    ///
    /// A windowed target with `P_tol ≥ 1/2` compares the violation
    /// probability with the failure budget, `1 − P_SLA(N) ≤ 1 − P_tol`
    /// (`sla_violation_probability`). Neither side loses a small value to
    /// rounding: `1 − P_tol` is exact in floats for `P_tol` in `[1/2, 1)`
    /// (Sterbenz), and the violation probability keeps its relative accuracy
    /// however small it is, whereas `P_SLA(N)` rounds to one once a
    /// violation is less likely than 1e-16.
    ///
    /// The violation probability can underflow to zero, but that cannot
    /// change the verdict. For a single state it is
    /// `−expm1(N · ln_1p(−d))`, which is zero only where that product rounds
    /// to zero, below `2^-1074`. Otherwise every term of it is a sum of
    /// products of non-negative numbers, and rounding into or below the
    /// subnormal range costs each one at most a few units of `2^-1074`;
    /// summed over at most 64 squarings of matrices with at most 1025
    /// states, the absolute error stays below `2^-1000`. Since [`ReliabilityTarget::validate`] requires
    /// `P_tol < 1`, the budget `1 − P_tol` is at least `2^-53 ≈ 1.1e-16`, so
    /// the comparison could only flip where the violation probability equals
    /// the budget to within `2^-1000`, far inside its relative accuracy.
    ///
    /// For `P_tol < 1/2` the target is compared as
    /// written, `P_SLA(N) ≥ P_tol` (`sla_survival_probability`), where
    /// `P_tol` is exact and the survival probability is the side that keeps
    /// its accuracy when it is small.
    ///
    /// A horizon-free target is `τ̄ ≥ τ_min` (`mean_time_to_violation_s`).
    pub fn check(&self) -> Check {
        self.measure.check()
    }
}

impl ReliabilityEvaluation {
    /// Require what [`evaluate_reliability`] guarantees: inputs in the chain
    /// domain, a valid measure, a mean time to violation of at least one
    /// tick, and a `passed` flag that agrees with the measure.
    fn validate(&self) -> ReliabilityResult<()> {
        require_chain_domain(self.utilization, self.l_max)?;
        require_tick(self.tick_s)?;
        self.measure.validate()?;
        // At least one tick passes before the first violation.
        if let ReliabilityMeasure::MeanTimeToViolation {
            mean_time_to_violation_s,
            ..
        } = self.measure
            && mean_time_to_violation_s < self.tick_s
        {
            return Err(ReliabilityError::InvalidInput(format!(
                "reliability.mean_time_to_violation_s {mean_time_to_violation_s} is shorter \
                 than one tick of {} s",
                self.tick_s
            )));
        }
        require_consistent(self.passed, &self.measure.check())
    }
}

impl Serialize for ReliabilityEvaluation {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate().map_err(S::Error::custom)?;
        ReliabilityEvaluationFields {
            utilization: self.utilization,
            l_max: self.l_max,
            tick_s: self.tick_s,
            measure: self.measure,
            passed: self.passed,
        }
        .serialize(serializer)
    }
}

/// The serialized fields of a [`ReliabilityEvaluation`]: read before the
/// evaluation is accepted, and written once it is validated.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReliabilityEvaluationFields {
    utilization: f64,
    l_max: u32,
    tick_s: f64,
    measure: ReliabilityMeasure,
    passed: bool,
}

impl TryFrom<ReliabilityEvaluationFields> for ReliabilityEvaluation {
    type Error = ReliabilityError;

    fn try_from(fields: ReliabilityEvaluationFields) -> ReliabilityResult<Self> {
        let evaluation = Self {
            utilization: fields.utilization,
            l_max: fields.l_max,
            tick_s: fields.tick_s,
            measure: fields.measure,
            passed: fields.passed,
        };
        evaluation.validate()?;
        Ok(evaluation)
    }
}

/// Test a reliability target for one queueing worker.
///
/// `utilization` is `λ = ρ` (`ρ_agg` for an aggregated engine, `R T_p` for a
/// prefill worker), `l_max` the queue ceiling from the TTFT ceiling (for an
/// aggregated engine, the largest `l` with `l · T_eff + T_p,max ≤ TTFT_max`),
/// and `tick_s` the tick `Δt` (`T_eff` or `T_p`).
///
/// - A wall-clock window is converted to the fewest ticks that cover it,
///   `N = ⌈window_s / Δt⌉`, and a tick window is used as given; the target is
///   met when `P_SLA(N) ≥ P_tol`, compared as described at
///   [`ReliabilityEvaluation::check`].
/// - A horizon-free target is met when `τ̄ = Δt / (1 − θ_1) ≥ τ_min`, the
///   mean from a quasi-stationary start (see
///   [`SurvivalChain::mean_time_to_violation_s`]). Where the escape rate is
///   subnormal and its rounding could change the verdict, this is a
///   [`ReliabilityError::Numerical`].
///
/// The caller must have established stability (`utilization < 1`) and a
/// non-negative ceiling first; see [`SurvivalChain::new`] for the domain.
pub fn evaluate_reliability(
    utilization: f64,
    l_max: u32,
    tick_s: f64,
    target: &ReliabilityTarget,
) -> ReliabilityResult<ReliabilityEvaluation> {
    target.validate()?;
    require_tick(tick_s)?;
    let chain = SurvivalChain::new(utilization, l_max)?;

    let windowed = |p_tol: f64, window_ticks: u64| {
        let (p_sla, p_violation) = chain.survival_and_violation(window_ticks);
        ReliabilityMeasure::Window {
            p_sla,
            p_violation,
            p_tol,
            window_ticks,
        }
    };
    let measure = match *target {
        ReliabilityTarget::WindowSeconds { p_tol, window_s } => {
            windowed(p_tol, window_ticks(window_s, tick_s)?)
        }
        ReliabilityTarget::WindowTicks {
            p_tol,
            window_ticks,
        } => windowed(p_tol, window_ticks),
        ReliabilityTarget::MeanTimeToViolation { tau_min_s } => {
            let escape_rate = chain.escape_rate()?;
            let mean_time_to_violation_s = chain.mean_time_from_escape_rate(tick_s, escape_rate)?;
            chain.require_decided_mean(tick_s, escape_rate, tau_min_s)?;
            ReliabilityMeasure::MeanTimeToViolation {
                mean_time_to_violation_s,
                tau_min_s,
            }
        }
    };

    Ok(ReliabilityEvaluation {
        utilization,
        l_max,
        tick_s,
        measure,
        passed: measure.check().passed,
    })
}

/// `N = ⌈window_s / Δt⌉`: the fewest whole ticks that cover the window,
/// `N · Δt ≥ window_s` for the represented values, and at least one: a
/// quotient that underflows to zero is corrected to one tick.
///
/// The rounded quotient can land on either side of the true one, so it is
/// only an estimate, corrected by one tick if needed. While `N < 2^53`,
/// `N` and `N − 1` are exact doubles and `mul_add` rounds `N · Δt − window_s`
/// once, which keeps its sign. The quotient is within one tick of the
/// answer there, so one correction suffices. A window of `2^53` ticks or
/// more is refused, because there the correction cannot be represented and
/// the count might not cover the window; a tick window given directly as
/// [`ReliabilityTarget::WindowTicks`] has no such limit.
fn window_ticks(window_s: f64, tick_s: f64) -> ReliabilityResult<u64> {
    let mut ticks = (window_s / tick_s).ceil();
    if ticks.mul_add(tick_s, -window_s) < 0.0 {
        ticks += 1.0;
    } else if ticks > 1.0 && (ticks - 1.0).mul_add(tick_s, -window_s) >= 0.0 {
        ticks -= 1.0;
    }
    if ticks >= MAX_WINDOW_TICKS_FROM_SECONDS {
        return Err(ReliabilityError::InvalidQueue(format!(
            "a window of {window_s} s is about {ticks} ticks of {tick_s} s, outside the \
             supported range of fewer than 2^53 ticks"
        )));
    }
    Ok(ticks as u64)
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::super::test_support::assert_close;
    use super::*;

    fn chain(utilization: f64, l_max: u32) -> SurvivalChain {
        SurvivalChain::new(utilization, l_max).expect("valid chain")
    }

    /// Assert that `naive`, a difference from one, carries no information
    /// about the small quantity `truth` it was meant to compute: it is zero
    /// or rounding noise, off by at least the whole of `truth`.
    fn assert_cancelled(naive: f64, truth: f64) {
        assert!(
            (naive - truth).abs() >= 0.99 * truth,
            "expected {naive} to have lost {truth} to cancellation"
        );
    }

    /// The definition `λ^k e^{−λ} / k!` with an explicit factorial,
    /// independent of the recurrence the production code uses.
    fn pmf_by_definition(k: u32, lambda: f64) -> f64 {
        let factorial: f64 = (1..=k).map(f64::from).product();
        lambda.powi(k as i32) * (-lambda).exp() / factorial
    }

    /// Lindley's recursion `L ← max(0, L + a − 1)`, written out for the test
    /// oracles.
    fn lindley_step(queue: u32, arrivals: u32) -> u32 {
        (queue + arrivals).saturating_sub(1)
    }

    /// A worked example at λ = 0.7: `p(2) = 0.7² e^{−0.7} / 2 ≈ 0.12` and
    /// `Pr(a ≤ 2) ≈ 0.966`. The finer digits are the hand evaluation of the
    /// same expressions:
    /// `e^{−0.7} = 0.4965853`, so `p(2) = 0.245 × 0.4965853 = 0.1216634` and
    /// `Pr(a ≤ 2) = (1 + 0.7 + 0.245) × 0.4965853 = 0.9658584`.
    #[test]
    fn poisson_matches_a_hand_evaluation_at_lambda_0_7() {
        assert!((poisson_pmf(2, 0.7) - 0.12).abs() < 0.005);
        assert!((poisson_lower_sum(2, 0.7) - 0.966).abs() < 0.0005);
        assert_close(poisson_pmf(2, 0.7), 0.121_663_4, 1e-6);
        assert_close(poisson_lower_sum(2, 0.7), 0.965_858_4, 1e-7);
        assert_close(poisson_upper_tail(2, 0.7), 1.0 - 0.965_858_4, 1e-5);
    }

    /// Normalization and the pmf definition, over a range of λ and k.
    #[test]
    fn poisson_helpers_agree_with_the_definition() {
        for lambda in [0.001, 0.05, 0.3, 0.7, 0.99, 3.5] {
            for k in 0..=25 {
                assert_close(poisson_pmf(k, lambda), pmf_by_definition(k, lambda), 1e-12);
                let by_definition: f64 = (0..=k).map(|a| pmf_by_definition(a, lambda)).sum();
                assert_close(poisson_lower_sum(k, lambda), by_definition, 1e-13);
                // Lower sum and upper tail partition the outcomes.
                let total = poisson_lower_sum(k, lambda) + poisson_upper_tail(k, lambda);
                assert!((total - 1.0).abs() < 1e-14, "λ={lambda} k={k}: {total}");
            }
        }
    }

    /// Hand calculation: for small λ the tail is dominated by its first
    /// term, `Pr(a > k) = p(k+1) (1 + λ/(k+2) + λ²/((k+2)(k+3)) + …)`.
    /// At λ = 0.01 and k = 9, `p(10) = 0.01^10 e^{−0.01} / 10! =
    /// 2.728 311 9e-27` and the bracket is `1 + 0.01/11 + 0.0001/132 =
    /// 1.000 909 85`, so the tail is 2.730 794 3e-27. The complement
    /// `1 − Pr(a ≤ 9)` is zero or one ulp of 1 in floats: no digit of the
    /// tail survives.
    #[test]
    fn poisson_upper_tail_keeps_precision_where_the_complement_cancels() {
        let tail = poisson_upper_tail(9, 0.01);
        assert_close(tail, 2.730_794_3e-27, 1e-7);
        assert_cancelled(1.0 - poisson_lower_sum(9, 0.01), tail);
    }

    /// The kernel `Q` entry by entry at λ = 0.7, l_max = 6, against the
    /// definition of the pmf, plus conservation: each row and its escape
    /// probability account for all arrivals.
    #[test]
    fn kernel_matches_its_definition_entry_by_entry() {
        let lambda = 0.7;
        let chain = chain(lambda, 6);
        let p = |k| pmf_by_definition(k, lambda);
        let q = |from: usize, to: usize| chain.kernel[from * chain.size + to];

        assert_close(q(0, 0), p(0) + p(1), 1e-14);
        assert_close(q(1, 0), p(0), 1e-14);
        for from in 2..=6 {
            assert_eq!(q(from, 0), 0.0, "Q({from} → 0) is an empty sum");
        }
        assert_close(q(0, 1), p(2), 1e-14);
        assert_close(q(0, 6), p(7), 1e-14);
        assert_close(q(1, 1), p(1), 1e-14);
        assert_close(q(3, 2), p(0), 1e-14);
        assert_close(q(3, 6), p(4), 1e-14);
        assert_close(q(6, 5), p(0), 1e-14);
        assert_close(q(6, 6), p(1), 1e-14);
        assert_eq!(q(4, 2), 0.0, "the queue drains by at most one per tick");
        assert_eq!(q(6, 4), 0.0);

        for from in 0..=6 {
            let row: f64 = (0..=6).map(|to| q(from, to)).sum();
            assert!((row + chain.escape[from] - 1.0).abs() < 1e-15, "row {from}");
        }
        // From the ceiling, any tick with two or more arrivals escapes.
        assert_close(chain.escape[6], 1.0 - p(0) - p(1), 1e-13);
    }

    /// Reference values of `P_SLA(N)` at λ = 0.7, l_max = 6, to five digits,
    /// from the plain recursion and from a Monte Carlo of 3 × 10⁵ trials. The
    /// Monte Carlo values are within their sampling error of the same values.
    #[test]
    fn p_sla_matches_reference_values_at_lambda_0_7() {
        let chain = chain(0.7, 6);
        for (ticks, recursion, monte_carlo) in [
            (6, 0.99915, 0.99911),
            (11, 0.99598, 0.99586),
            (21, 0.98646, 0.98643),
            (40, 0.96652, 0.96584),
        ] {
            let p_sla = chain.p_sla(ticks);
            assert!(
                (p_sla - recursion).abs() < 5.0e-6,
                "N={ticks}: {p_sla} against the reference {recursion}"
            );
            // Three standard errors of 3e5 trials at p ≈ 0.97 is about 1e-3.
            assert!((p_sla - monte_carlo).abs() < 1.0e-3, "N={ticks}");
        }
        // The same value rounded to four digits.
        assert!((chain.p_sla(40) - 0.9665).abs() < 5.0e-5);
        assert_eq!(chain.p_sla(0), 1.0);
    }

    /// At λ = 0.7, l_max = 6, the Perron root is θ_1 = 0.998915, the
    /// observed ratio `P_SLA(40) / P_SLA(39)` is 0.998916, and the mean time
    /// to first violation is 921.4 ticks, which the 80-digit evaluation in
    /// `mean_time_to_violation_matches_high_precision_reference` also gives.
    #[test]
    fn perron_root_and_mean_time_to_violation_at_lambda_0_7() {
        let chain = chain(0.7, 6);
        let mean_ticks = chain.mean_time_to_violation_s(1.0).unwrap();
        assert!((mean_ticks - 921.4).abs() < 0.05, "{mean_ticks}");

        let theta_1 = 1.0 - chain.escape_rate().unwrap();
        assert!((theta_1 - 0.998_915).abs() < 5.0e-7, "{theta_1}");

        let ratio = chain.p_sla(40) / chain.p_sla(39);
        assert!((ratio - 0.998_916).abs() < 5.0e-7, "{ratio}");
        // Survival decays geometrically at the Perron root: far
        // into the window the per-tick ratio is θ_1 itself.
        let late_ratio = chain.p_sla(4001) / chain.p_sla(4000);
        assert_close(late_ratio, theta_1, 1e-12);
    }

    /// A worked example: R = 0.7 requests/s, T_eff = 1 s, T_p,max = 0.5 s,
    /// TTFT_max = 7 s. By hand, ρ_agg = 0.7 and l_max = ⌊(7 − 0.5) / 1⌋ = 6;
    /// the mean time to first violation is 921.4 ticks of 1 s, 15.4 minutes.
    /// A prefill worker with T_p = 1 s at the same load gives the same
    /// figure.
    #[test]
    fn horizon_free_target_reproduces_the_15_4_minute_example() {
        let fifteen_minutes = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 900.0 };
        let evaluation = evaluate_reliability(0.7, 6, 1.0, &fifteen_minutes).unwrap();
        let ReliabilityMeasure::MeanTimeToViolation {
            mean_time_to_violation_s,
            tau_min_s,
        } = evaluation.measure
        else {
            panic!("a horizon-free target reports the mean time to violation");
        };
        assert!(
            (mean_time_to_violation_s / 60.0 - 15.4).abs() < 0.05,
            "{mean_time_to_violation_s} s"
        );
        assert_eq!(tau_min_s, 900.0);
        assert!(evaluation.passed);
        assert_eq!((evaluation.utilization, evaluation.l_max), (0.7, 6));
        assert_eq!(evaluation.tick_s, 1.0);

        let check = evaluation.check();
        assert_eq!(check.name, "mean_time_to_violation_s");
        assert_eq!(check.comparison, Comparison::AtLeast);
        assert_eq!(
            (check.value, check.limit),
            (mean_time_to_violation_s, 900.0)
        );
        assert!(check.passed);

        let one_hour = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 3600.0 };
        let evaluation = evaluate_reliability(0.7, 6, 1.0, &one_hour).unwrap();
        assert!(!evaluation.passed);
        assert!(!evaluation.check().passed);
    }

    /// The window in seconds becomes `⌈window_s / Δt⌉` ticks, and the test is
    /// `P_SLA(N) ≥ P_tol`. With Δt = 0.5 s a 20 s window is 40 ticks, so
    /// `P_SLA = 0.96652` (the reference value above): it meets 0.96 and
    /// misses 0.97.
    /// 19.6 s is 39.2 ticks and rounds up to the same 40.
    #[test]
    fn windowed_target_converts_seconds_to_ticks_and_tests_p_sla() {
        for window_s in [20.0, 19.6] {
            let target = ReliabilityTarget::WindowSeconds {
                p_tol: 0.96,
                window_s,
            };
            let evaluation = evaluate_reliability(0.7, 6, 0.5, &target).unwrap();
            let ReliabilityMeasure::Window {
                p_sla,
                p_violation,
                p_tol,
                window_ticks,
            } = evaluation.measure
            else {
                panic!("a windowed target reports the survival probability");
            };
            assert_eq!(window_ticks, 40, "window {window_s} s");
            assert!((p_sla - 0.96652).abs() < 5.0e-6);
            assert!((p_violation - 0.03348).abs() < 5.0e-6);
            assert_eq!(p_tol, 0.96);
            assert!(evaluation.passed);
            let check = evaluation.check();
            assert_eq!(check.name, "sla_violation_probability");
            assert_eq!(check.comparison, Comparison::AtMost);
            assert_eq!((check.value, check.limit), (p_violation, 1.0 - 0.96));
            assert!(check.passed);
        }

        let strict = ReliabilityTarget::WindowTicks {
            p_tol: 0.97,
            window_ticks: 40,
        };
        let evaluation = evaluate_reliability(0.7, 6, 0.5, &strict).unwrap();
        assert!(!evaluation.passed);
        assert!(!evaluation.check().passed);

        // A window shorter than one tick still tests one whole tick.
        let short = ReliabilityTarget::WindowSeconds {
            p_tol: 0.5,
            window_s: 0.01,
        };
        let evaluation = evaluate_reliability(0.7, 6, 0.5, &short).unwrap();
        assert!(matches!(
            evaluation.measure,
            ReliabilityMeasure::Window {
                window_ticks: 1,
                ..
            }
        ));
    }

    /// Binary exponentiation against the plain recursion `π ← π Q` repeated `N`
    /// times, for windows that exercise every bit pattern branch. The
    /// public path, which may step a short window instead, is checked the
    /// same way.
    #[test]
    fn binary_exponentiation_equals_the_plain_loop() {
        for (lambda, l_max) in [(0.7, 6), (0.3, 0), (0.95, 17), (0.05, 30)] {
            let chain = chain(lambda, l_max);
            // The plain recursion: the surviving mass under Q alone.
            let mut plain = vec![0.0; chain.size];
            plain[0] = 1.0;
            // The same loop on the chain extended with the violated state.
            let transition = chain.transition_with_violated_state();
            let mut plain_extended = vec![0.0; chain.size + 1];
            plain_extended[0] = 1.0;
            let mut done = 0u64;
            for ticks in [0, 1, 2, 3, 4, 5, 7, 8, 40, 255, 256, 1000, 4097] {
                while done < ticks {
                    plain = row_times_matrix(&plain, &chain.kernel, chain.size);
                    plain_extended = row_times_matrix(&plain_extended, &transition, chain.size + 1);
                    done += 1;
                }
                let fast = chain.distribution_by_squaring(ticks);
                assert_eq!(fast.len(), chain.size + 1);
                for (state, (&chosen, &plain)) in chain
                    .distribution_after(ticks)
                    .iter()
                    .zip(&plain_extended)
                    .enumerate()
                {
                    assert!(
                        (chosen - plain).abs() <= 1e-12 * plain,
                        "λ={lambda} l_max={l_max} N={ticks} state {state}: {chosen} vs {plain}"
                    );
                }
                for (state, (&fast, &plain)) in fast.iter().zip(&plain_extended).enumerate() {
                    assert!(
                        (fast - plain).abs() <= 1e-12 * plain,
                        "λ={lambda} l_max={l_max} N={ticks} state {state}: {fast} vs {plain}"
                    );
                }
                // Extending the chain does not change the surviving mass.
                for (&fast, &plain) in fast.iter().zip(&plain) {
                    assert!((fast - plain).abs() <= 1e-12 * plain);
                }
                let surviving: f64 = plain.iter().sum();
                assert!((chain.p_sla(ticks) - surviving).abs() < 1e-12);
                let violated = plain_extended[chain.size];
                assert!((fast[chain.size] - violated).abs() <= 1e-12 * violated);
            }
        }
    }

    /// Exact enumeration of every arrival sequence. A tick with more than
    /// `l_max + 1` arrivals violates from any state, so sequences over
    /// `0..=l_max + 1` arrivals per tick are all that can survive; each one
    /// is walked through Lindley's recursion and its probability is the
    /// product of the pmf definition.
    #[test]
    fn p_sla_equals_brute_force_enumeration() {
        fn surviving_mass(lambda: f64, l_max: u32, ticks: u32) -> Vec<f64> {
            let choices = l_max + 2;
            let mut by_final_state = vec![0.0; l_max as usize + 1];
            for mut code in 0..choices.pow(ticks) {
                let mut queue = 0;
                let mut probability = 1.0;
                let mut survived = true;
                for _ in 0..ticks {
                    let arrivals = code % choices;
                    code /= choices;
                    queue = lindley_step(queue, arrivals);
                    probability *= pmf_by_definition(arrivals, lambda);
                    if queue > l_max {
                        survived = false;
                        break;
                    }
                }
                if survived {
                    by_final_state[queue as usize] += probability;
                }
            }
            by_final_state
        }

        for (lambda, l_max, ticks) in [
            (0.7, 0, 8),
            (0.7, 1, 7),
            (0.9, 2, 6),
            (0.4, 3, 5),
            (0.99, 2, 1),
        ] {
            let enumerated = surviving_mass(lambda, l_max, ticks);
            let chain = chain(lambda, l_max);
            let distribution = chain.distribution_after(u64::from(ticks));
            for (state, (&chain_mass, &enumerated_mass)) in
                distribution.iter().zip(&enumerated).enumerate()
            {
                assert!(
                    (chain_mass - enumerated_mass).abs() < 1e-14,
                    "λ={lambda} l_max={l_max} N={ticks} state {state}"
                );
            }
            assert_eq!(distribution.len(), enumerated.len() + 1);
            let total: f64 = enumerated.iter().sum();
            let ticks = u64::from(ticks);
            assert!((chain.p_sla(ticks) - total).abs() < 1e-14);
            assert!((distribution[chain.size] - (1.0 - total)).abs() < 1e-14);
        }
    }

    /// The orderings (0, 2) and (2, 0) of one
    /// arrival multiset end at different queue lengths, 1 and 0, because of
    /// the reflection at zero. A formulation that counted orderings of a
    /// multiset would put both in the same state. The two-tick distribution
    /// is checked against the sequences enumerated by hand:
    ///
    /// - ending at 0: (0,0), (0,1), (1,0), (1,1), (2,0);
    /// - ending at 1: (0,2), (1,2), (2,1), (3,0).
    #[test]
    fn orderings_of_one_multiset_end_in_different_states() {
        assert_eq!(lindley_step(lindley_step(0, 0), 2), 1, "(0, 2): 0 → 0 → 1");
        assert_eq!(lindley_step(lindley_step(0, 2), 0), 0, "(2, 0): 0 → 1 → 0");

        let lambda = 0.7;
        let p = |k| pmf_by_definition(k, lambda);
        let distribution = chain(lambda, 6).distribution_after(2);
        let ending_at_0 = p(0) * p(0) + p(0) * p(1) + p(1) * p(0) + p(1) * p(1) + p(2) * p(0);
        let ending_at_1 = p(0) * p(2) + p(1) * p(2) + p(2) * p(1) + p(3) * p(0);
        assert_close(distribution[0], ending_at_0, 1e-14);
        assert_close(distribution[1], ending_at_1, 1e-14);

        // The ceiling breaks permutation invariance again: with l_max = 1,
        // (2, 0) survives (0 → 1 → 0) but (0, 3) and (3, 0) do not, and
        // from the ceiling the order of a +1 and a −1 decides survival.
        let tight = chain(lambda, 1).distribution_after(2);
        let tight_at_0 = ending_at_0;
        let tight_at_1 = p(0) * p(2) + p(1) * p(2) + p(2) * p(1);
        assert_close(tight[0], tight_at_0, 1e-14);
        assert_close(tight[1], tight_at_1, 1e-14);
    }

    /// Seeded Monte Carlo of Lindley's recursion at points other than the
    /// reference values above. Arrivals are drawn by Knuth's multiplication
    /// method, which shares no code with the kernel. The tolerance is four
    /// binomial standard errors of the estimate.
    #[test]
    fn p_sla_agrees_with_seeded_monte_carlo() {
        fn sample_poisson(rng: &mut StdRng, lambda: f64) -> u32 {
            let limit = (-lambda).exp();
            let mut arrivals = 0;
            let mut product: f64 = rng.random();
            while product > limit {
                arrivals += 1;
                product *= rng.random::<f64>();
            }
            arrivals
        }

        const TRIALS: u32 = 60_000;
        let mut rng = StdRng::seed_from_u64(0xC010_CA7E);
        for (lambda, l_max, ticks) in [(0.5, 3, 100), (0.9, 4, 40), (0.3, 1, 60), (0.8, 0, 3)] {
            let mut survived = 0u32;
            for _ in 0..TRIALS {
                let mut queue = 0;
                let mut within_ceiling = true;
                for _ in 0..ticks {
                    queue = lindley_step(queue, sample_poisson(&mut rng, lambda));
                    if queue > l_max {
                        within_ceiling = false;
                        break;
                    }
                }
                survived += u32::from(within_ceiling);
            }
            let estimate = f64::from(survived) / f64::from(TRIALS);
            let p_sla = chain(lambda, l_max).p_sla(ticks);
            let standard_error = (p_sla * (1.0 - p_sla) / f64::from(TRIALS)).sqrt();
            assert!(
                (estimate - p_sla).abs() <= 4.0 * standard_error,
                "λ={lambda} l_max={l_max} N={ticks}: chain {p_sla}, Monte Carlo {estimate}, \
                 standard error {standard_error}"
            );
            assert!(
                p_sla > 0.02 && p_sla < 0.98,
                "the point must discriminate: {p_sla}"
            );
        }
    }

    /// Closed form for a single state. With l_max = 0 the chain is the
    /// scalar `Q = p(0) + p(1)`, so `θ_1 = e^{−λ}(1 + λ)` and the escape
    /// rate is `1 − e^{−λ}(1 + λ) = λ²/2 − λ³/3 + λ⁴/8 − …` (Taylor series,
    /// by hand). At λ = 1e-9 the rate is 5e-19 (1 − 6.67e-10): far below
    /// one ulp of θ_1, so `1 − θ_1` evaluates to zero or to one ulp in
    /// floats, while the escape-rate form keeps full precision.
    #[test]
    fn escape_rate_is_exact_for_a_single_state_where_one_minus_theta_cancels() {
        for lambda in [1e-9_f64, 1e-6, 1e-3] {
            let series = lambda.powi(2) / 2.0 - lambda.powi(3) / 3.0 + lambda.powi(4) / 8.0
                - lambda.powi(5) / 30.0;
            let chain = chain(lambda, 0);
            assert_close(chain.escape_rate().unwrap(), series, 1e-12);
            assert_close(
                chain.mean_time_to_violation_s(1.0).unwrap(),
                1.0 / series,
                1e-12,
            );
        }

        let lambda = 1e-9_f64;
        let theta_1 = (-lambda).exp() * (1.0 + lambda);
        assert_cancelled(1.0 - theta_1, 5.0e-19);
        let mean_ticks = chain(lambda, 0).mean_time_to_violation_s(1.0).unwrap();
        assert_close(mean_ticks, 2.0e18, 1e-8);
    }

    /// A single-state chain over windows long enough for a violation to be
    /// likely. With `l_max = 0` the kernel is the scalar
    /// `Q(0 → 0) = p(0) + p(1) = 1 − d`, where `d = Pr(a > 1)` is the escape
    /// probability, so `P_SLA(N) = (1 − d)^N = exp(N · ln_1p(−d))` exactly.
    /// At λ = 2^-30, `d ≈ λ²/2 = 2^-61` (4.34e-19), so `N = 2^60` and
    /// `N = 2^61` give about `e^-0.5` and `e^-1`. [`SurvivalChain::p_sla`]
    /// evaluates that closed form. The matrix power must agree with it: in
    /// doubles `1 − d` rounds to one beside the accurately stored `d`, so the
    /// extended rows must still sum to one or the violated mass grows as
    /// `N d` instead.
    ///
    /// The tolerance 1e-12 covers about 60 squarings with a few roundings
    /// each (about 1e-14) and the closed form's own rounding, and is nine
    /// orders of magnitude below the 0.1 and 0.6 a row sum above one costs.
    #[test]
    fn p_sla_matches_the_single_state_closed_form_over_long_windows() {
        let lambda = 2.0_f64.powi(-30);
        let chain = chain(lambda, 0);
        let escape = poisson_upper_tail(1, lambda);
        for (ticks, about) in [(1u64 << 60, (-0.5_f64).exp()), (1 << 61, (-1.0_f64).exp())] {
            let closed_form = (ticks as f64 * (-escape).ln_1p()).exp();
            assert_close(closed_form, about, 1e-9);
            assert_close(chain.p_sla(ticks), closed_form, 1e-12);
            assert_close(chain.distribution_after(ticks)[0], closed_form, 1e-12);
        }

        // A window in which a violation is more likely than not fails a 0.9
        // survival requirement.
        let target = ReliabilityTarget::WindowTicks {
            p_tol: 0.9,
            window_ticks: 1 << 61,
        };
        let evaluation = evaluate_reliability(lambda, 0, 1.0, &target).unwrap();
        assert!(!evaluation.passed);
        let check = evaluation.check();
        assert!(!check.passed);
        assert_close(check.value, 1.0 - (-1.0_f64).exp(), 1e-9);
    }

    /// Surviving a longer window is never more likely than surviving a
    /// shorter one, so `P_SLA` cannot rise as the window doubles, from one
    /// tick to `2^63`, and it stays within `[0, 1]`.
    #[test]
    fn p_sla_never_rises_as_the_window_doubles() {
        for (lambda, l_max) in [(2.0_f64.powi(-30), 0), (1e-4, 2), (0.02, 6), (0.7, 6)] {
            let chain = chain(lambda, l_max);
            let mut previous = 1.0;
            for doublings in 0..=63 {
                let ticks = 1u64 << doublings;
                let p_sla = chain.p_sla(ticks);
                assert!(
                    (0.0..=previous).contains(&p_sla),
                    "λ={lambda} l_max={l_max} N=2^{doublings}: {p_sla} after {previous}"
                );
                previous = p_sla;
            }
        }
    }

    /// A longer window is never easier to meet. At λ = 2^-30, l_max = 0, the
    /// windows `2^60 + 128` and `2^60 + 129` ticks differ by about `d ≈ 2^-61`
    /// in survival, far below one ulp, and `P_tol = 0.6065306599009253` is
    /// `e^-0.5` rounded, the survival of `2^60` ticks. Both windows convert to
    /// neighboring doubles of `N`, `2^60` and `2^60 + 256`, so the closed form
    /// separates them, and the shorter window meets every target the longer
    /// one meets. An 80-digit evaluation of `(1 − d)^N` gives violation
    /// probabilities 0.39346934009907471164 and 0.39346934009907471190, both
    /// within the budget 0.39346934009907474916, so both windows pass.
    #[test]
    fn adjacent_single_state_windows_never_favor_the_longer_one() {
        let lambda = 2.0_f64.powi(-30);
        let shorter = 1_152_921_504_606_847_104u64;
        let measure = |window_ticks| {
            let target = ReliabilityTarget::WindowTicks {
                p_tol: 0.606_530_659_900_925_3,
                window_ticks,
            };
            let evaluation = evaluate_reliability(lambda, 0, 1.0, &target).unwrap();
            let ReliabilityMeasure::Window { p_violation, .. } = evaluation.measure else {
                panic!("a windowed target reports the violation probability");
            };
            (evaluation.passed, p_violation)
        };
        let (shorter_passed, shorter_violation) = measure(shorter);
        let (longer_passed, longer_violation) = measure(shorter + 1);
        assert!(
            shorter_passed && longer_passed,
            "violation probabilities {shorter_violation} then {longer_violation}"
        );
        assert!(longer_violation >= shorter_violation);
    }

    /// Multi-state chains over windows of order `1 / (1 − θ_1)`, where the
    /// surviving mass of a row rounds near one while its escape probability
    /// is tiny. The expected values are `Σ_l (e_0 Q^N)(l)` for a kernel
    /// built by accumulating arrival counts up to a fixed maximum, at the
    /// same double-precision utilization, evaluated
    /// in 80-digit arithmetic (mpmath). Without the per-row mass balance the
    /// same doubles give 0.96801, 0.93912 and 0.99257: off by 2e-3 to 6e-2.
    ///
    /// The tolerance 1e-12 bounds about 55 squarings of `(l_max + 2)`-term
    /// sums, each rounding at 1e-16, with a factor of ten to spare.
    #[test]
    fn p_sla_matches_high_precision_reference_over_long_windows() {
        for (lambda, l_max, ticks, expected) in [
            (1e-4, 2, 10_000_000_000_000_000u64, 0.959_176_667_735_336_7),
            (1e-4, 2, 30_000_000_000_000_000, 0.882_461_602_679_473_7),
            (0.02, 6, 7_000_000_000_000_000, 0.990_032_359_008_728_1),
        ] {
            assert_close(chain(lambda, l_max).p_sla(ticks), expected, 1e-12);
        }
    }

    /// Lightly loaded workers with a long queue allowance, where `θ_1` is
    /// within 1e-16 of one. The expected values come from a kernel built by
    /// accumulating arrival counts up to a fixed maximum, evaluated in 80-digit
    /// arithmetic (mpmath), with `1 − θ_1` taken from the converged left
    /// eigenvector; the same construction in double precision returns −2.5e14
    /// and 1.8e15 ticks for the first two points, which is the cancellation
    /// this form avoids. The remaining points are progressively better
    /// conditioned and tie the same oracle to the plain regime; the last is the
    /// 921.4 ticks of `perron_root_and_mean_time_to_violation_at_lambda_0_7`.
    #[test]
    fn mean_time_to_violation_matches_high_precision_reference() {
        for (lambda, l_max, mean_ticks) in [
            (0.05, 30, 2.358_579_864_216e61),
            (0.2, 40, 7.347_977_855_733e47),
            (0.001, 4, 7.092_294_493_678e20),
            (0.5, 20, 1.216_762_499_609e12),
            (0.9, 12, 626.707_810_080_6),
            (0.3, 3, 12_271.548_071_10),
            (0.7, 6, 921.368_378_711_2),
        ] {
            let chain = chain(lambda, l_max);
            let computed = chain.mean_time_to_violation_s(1.0).unwrap();
            assert_close(computed, mean_ticks, 1e-10);

            // Where the root is this close to one, the eigenvalue itself
            // (the mass one step of Q keeps) cannot give the escape rate back.
            let escape_rate = chain.escape_rate().unwrap();
            if escape_rate < 1e-17 {
                let vector = chain.quasi_stationary().unwrap();
                let theta_1: f64 = row_times_matrix(&vector, &chain.kernel, chain.size)
                    .iter()
                    .sum();
                assert_cancelled(1.0 - theta_1, escape_rate);
            }
        }
    }

    /// A worker so lightly loaded that every escape term underflows: the
    /// answer is an explicit `+∞` ("effectively never"), not NaN, it meets
    /// any finite `τ_min`, and it is written as JSON `null`.
    #[test]
    fn underflowing_escape_rate_reports_infinity_not_nan() {
        let chain = chain(0.01, 120);
        assert_eq!(chain.escape_rate().unwrap(), 0.0);
        assert_eq!(chain.mean_time_to_violation_s(1.0).unwrap(), f64::INFINITY);
        assert_eq!(chain.distribution_after(1_000_000_000)[chain.size], 0.0);
        assert_eq!(chain.p_sla(1_000_000_000), 1.0);

        let century = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 3.2e9 };
        let evaluation = evaluate_reliability(0.01, 120, 0.02, &century).unwrap();
        assert!(evaluation.passed);
        let check = evaluation.check();
        assert!(check.passed && check.value == f64::INFINITY);

        let json = serde_json::to_string(&evaluation).unwrap();
        assert!(
            json.contains(r#""criterion":"mean_time_to_violation""#)
                && json.contains(r#""mean_time_to_violation_s":null"#),
            "{json}"
        );
        assert_eq!(
            serde_json::from_str::<ReliabilityEvaluation>(&json).unwrap(),
            evaluation
        );
    }

    /// The Perron iteration must converge where the spectral gap is small.
    /// At λ = 0.99 plain power iteration needs on the order of a million
    /// steps. Monotonicity is the independent check: a longer queue
    /// allowance can only delay the first violation, and a higher load can
    /// only hasten it.
    #[test]
    fn perron_iteration_converges_near_saturation() {
        let mut previous = 0.0;
        for l_max in [0, 1, 5, 20, 60] {
            let mean_ticks = chain(0.99, l_max).mean_time_to_violation_s(1.0).unwrap();
            assert!(
                mean_ticks.is_finite() && mean_ticks > previous,
                "l_max={l_max}"
            );
            previous = mean_ticks;
        }
        let mut previous = f64::INFINITY;
        for lambda in [0.5, 0.7, 0.9, 0.99, 0.999] {
            let mean_ticks = chain(lambda, 10).mean_time_to_violation_s(1.0).unwrap();
            assert!(mean_ticks < previous, "λ={lambda}");
            previous = mean_ticks;
        }

        // The quasi-stationary vector is a fixed point of one step of Q.
        let chain = chain(0.99, 60);
        let vector = chain.quasi_stationary().unwrap();
        assert!((vector.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        let stepped = row_times_matrix(&vector, &chain.kernel, chain.size);
        let theta_1: f64 = stepped.iter().sum();
        for (&before, &after) in vector.iter().zip(&stepped) {
            assert_close(after, theta_1 * before, 1e-10);
        }
    }

    /// Targets at the edge of certainty, over one tick from an empty queue,
    /// where the violation probability is the escape probability
    /// `d_0 = Pr(a > l_max + 1)`. Each tail is summed by hand from the pmf
    /// definition:
    ///
    /// - λ = 0.04, l_max = 6: `d_0 = 1.568 633e-16`, above the budget
    ///   `1 − 0.9999999999999999 = 2^-53 = 1.110 223e-16`, so that target
    ///   fails, although `1 − d_0` rounds to `0.9999999999999999` itself.
    /// - λ = 0.01, l_max = 8: `d_0 = 2.730 794e-27`, below the same budget,
    ///   so that target passes.
    /// - λ = 1e-9, l_max = 0: `d_0 ≈ λ²/2 = 5e-19`, so a target of 0.99
    ///   passes.
    ///
    /// A target of exactly one is refused before any chain is built: every
    /// positive load violates with positive probability, so it can never be
    /// met. At λ = 1e-162, l_max = 0, `d_0 ≈ λ²/2` underflows to zero, and a
    /// target of one would otherwise pass.
    ///
    /// Below `P_tol = 1/2` the budget `1 − P_tol` would round, so the
    /// survival probability is compared with `P_tol` instead. Over `2^62`
    /// ticks at λ = 2^-30, l_max = 0, the closed form of the single-state
    /// chain gives `P_SLA = (1 − d)^N ≈ e^-2 = 0.135`: it meets 0.1 and
    /// misses 0.2.
    ///
    /// The evaluation and its check row give the same verdict.
    #[test]
    fn near_certain_targets_compare_the_violation_probability_with_the_budget() {
        for (lambda, l_max, p_tol, violation, passes) in [
            (0.04, 6, 0.999_999_999_999_999_9, 1.568_633e-16, false),
            (0.01, 8, 0.999_999_999_999_999_9, 2.730_794e-27, true),
            (1e-9, 0, 0.99, 5.0e-19, true),
        ] {
            let target = ReliabilityTarget::WindowTicks {
                p_tol,
                window_ticks: 1,
            };
            let evaluation = evaluate_reliability(lambda, l_max, 1.0, &target).unwrap();
            let ReliabilityMeasure::Window { p_violation, .. } = evaluation.measure else {
                panic!("a windowed target reports the violation probability");
            };
            assert_close(p_violation, violation, 1e-6);
            let check = evaluation.check();
            assert_eq!(check.name, "sla_violation_probability");
            assert_eq!(check.limit, 1.0 - p_tol);
            assert_eq!(
                (evaluation.passed, check.passed),
                (passes, passes),
                "λ={lambda} l_max={l_max} P_tol={p_tol}"
            );
        }

        for (lambda, l_max) in [(0.01, 8), (1e-9, 0), (1e-162, 0)] {
            let certain = ReliabilityTarget::WindowTicks {
                p_tol: 1.0,
                window_ticks: 1,
            };
            let error = evaluate_reliability(lambda, l_max, 1.0, &certain).unwrap_err();
            assert!(
                matches!(&error, ReliabilityError::InvalidInput(message)
                    if message.contains("no Poisson load meets a target of 1")),
                "λ={lambda}: {error}"
            );
        }

        let lambda = 2.0_f64.powi(-30);
        for (p_tol, passes) in [(0.1, true), (0.2, false)] {
            let target = ReliabilityTarget::WindowTicks {
                p_tol,
                window_ticks: 1 << 62,
            };
            let evaluation = evaluate_reliability(lambda, 0, 1.0, &target).unwrap();
            let check = evaluation.check();
            assert_eq!(check.name, "sla_survival_probability");
            assert_eq!(check.comparison, Comparison::AtLeast);
            let closed_form =
                ((1u64 << 62) as f64 * (-poisson_upper_tail(1, lambda)).ln_1p()).exp();
            assert_close(closed_form, (-2.0_f64).exp(), 1e-8);
            assert_close(check.value, closed_form, 1e-12);
            assert_eq!((evaluation.passed, check.passed), (passes, passes));
        }
    }

    /// The tick count covers the window for the doubles given. 1.0 /
    /// 0.19999999999999998 rounds to exactly 5, but five such ticks are
    /// 0.99999999999999989 s, so six are needed. At λ = 0.5, l_max = 0,
    /// `P_SLA(N) = (e^-0.5 · 1.5)^N`: 0.62333 at N = 5, 0.56711 at N = 6, so
    /// `P_tol = 0.60` fails. 1e-200 / 1e200 underflows to zero; the window
    /// still needs one tick. Exact multiples keep their count.
    #[test]
    fn a_window_in_seconds_is_covered_by_whole_ticks() {
        let tick_s = 0.199_999_999_999_999_98;
        assert_eq!(1.0 / tick_s, 5.0);
        assert_eq!(window_ticks(1.0, tick_s).unwrap(), 6);
        let target = ReliabilityTarget::WindowSeconds {
            p_tol: 0.60,
            window_s: 1.0,
        };
        let evaluation = evaluate_reliability(0.5, 0, tick_s, &target).unwrap();
        let ReliabilityMeasure::Window {
            p_sla,
            window_ticks: ticks,
            ..
        } = evaluation.measure
        else {
            panic!("a windowed target reports the survival probability");
        };
        assert_eq!(ticks, 6);
        assert_close(p_sla, 0.567_105_825_627_700_2, 1e-12);
        assert!(!evaluation.passed && !evaluation.check().passed);

        assert_eq!(window_ticks(1e-200, 1e200).unwrap(), 1);
        let largest = 9_007_199_254_740_991.0;
        assert_eq!(window_ticks(largest, 1.0).unwrap(), 9_007_199_254_740_991);
        for (window_s, tick_s, ticks) in
            [(20.0, 0.5, 40), (1.0, 0.2, 5), (0.3, 0.1, 3), (3.0, 3.0, 1)]
        {
            assert_eq!(
                window_ticks(window_s, tick_s).unwrap(),
                ticks,
                "{window_s} / {tick_s}"
            );
        }
    }

    /// From `2^53` ticks on, neighboring doubles are more than one tick
    /// apart, so a count that covers the window cannot be guaranteed and
    /// the window is refused. 27021597764222984 s / 3 s is
    /// 9007199254740994.67 by hand, so 9007199254740995 ticks are needed,
    /// but the quotient rounds to 9007199254740994 and three times that is
    /// 2 s short. A tick window given directly is not limited.
    #[test]
    fn a_window_in_seconds_of_2_pow_53_ticks_or_more_is_refused() {
        let window_s = 27_021_597_764_222_984.0;
        assert_eq!(window_s / 3.0, 9_007_199_254_740_994.0);
        for (window_s, tick_s) in [(window_s, 3.0), (9_007_199_254_740_992.0, 1.0)] {
            let error = window_ticks(window_s, tick_s).unwrap_err();
            assert!(
                matches!(&error, ReliabilityError::InvalidQueue(message)
                    if message.contains("outside the supported range of fewer than 2^53 ticks")),
                "{window_s} / {tick_s}: {error}"
            );
        }
        let ticks = ReliabilityTarget::WindowTicks {
            p_tol: 0.5,
            window_ticks: 1 << 60,
        };
        assert!(evaluate_reliability(0.5, 0, 1.0, &ticks).is_ok());
    }

    /// Closed form at λ = 1e-155, l_max = 0: the escape rate is
    /// `λ²/2 = 5e-311` (subnormal; the next Taylor term is λ³/3, smaller by
    /// a factor 1e-155), so the mean in ticks, 2e310, is past the float
    /// range, but the mean in seconds at Δt = 1 ms is `2e307`. It meets
    /// `τ_min = 1e307` and misses 1e308. The tolerance 1e-10 covers the
    /// subnormal rounding of `λ²`, about `2.5e-324 / 1e-310 = 2.5e-14`.
    #[test]
    fn mean_time_to_violation_is_finite_where_the_mean_in_ticks_is_not() {
        let light = chain(1e-155, 0);
        assert_eq!(light.mean_time_to_violation_s(1.0).unwrap(), f64::INFINITY);
        assert_close(light.mean_time_to_violation_s(1e-3).unwrap(), 2e307, 1e-10);
        for (tau_min_s, passes) in [(1e307, true), (1e308, false)] {
            let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s };
            let evaluation = evaluate_reliability(1e-155, 0, 1e-3, &target).unwrap();
            assert_eq!(
                (evaluation.passed, evaluation.check().passed),
                (passes, passes)
            );
        }

        // At λ = 1e-170 the rate `λ²/2 = 5e-341` underflows to zero. With
        // Δt = 1 ms the mean is above 1e-3 · 2^1072 ≈ 5e319: past the range.
        // With Δt = 1e-20 s the bound is 5e302, below the range, and the
        // mean itself is unknown.
        let lighter = chain(1e-170, 0);
        assert_eq!(lighter.escape_rate().unwrap(), 0.0);
        assert_eq!(
            lighter.mean_time_to_violation_s(1e-3).unwrap(),
            f64::INFINITY
        );
        let error = lighter.mean_time_to_violation_s(1e-20).unwrap_err();
        assert!(
            matches!(&error, ReliabilityError::Numerical(message) if message.contains("underflows")),
            "{error}"
        );
    }

    /// A stored `passed` that contradicts the measure is refused when read.
    #[test]
    fn a_stored_verdict_that_contradicts_the_measure_is_refused() {
        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 3600.0 };
        let evaluation = evaluate_reliability(0.7, 6, 1.0, &target).unwrap();
        assert!(!evaluation.passed);
        let json = serde_json::to_string(&evaluation).unwrap();
        let forged = json.replace(r#""passed":false"#, r#""passed":true"#);
        assert_ne!(forged, json);
        let error = serde_json::from_str::<ReliabilityEvaluation>(&forged)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("mean_time_to_violation_s: passed is true, but")
                && error.contains(">= 3600 does not hold"),
            "{error}"
        );
    }

    /// A stored measure outside its domain is refused when read, before
    /// its `passed` flag is compared: a negative violation probability
    /// would otherwise pass any budget.
    #[test]
    fn a_stored_measure_outside_its_domain_is_refused() {
        let target = ReliabilityTarget::WindowTicks {
            p_tol: 0.95,
            window_ticks: 40,
        };
        let evaluation = evaluate_reliability(0.7, 6, 1.0, &target).unwrap();
        let json = serde_json::to_value(evaluation).unwrap();
        for (field, value, expected) in [
            (
                "p_violation",
                -0.1,
                "reliability.p_violation must be in [0, 1]",
            ),
            ("p_sla", 1.5, "reliability.p_sla must be in [0, 1]"),
            ("p_tol", 1.0, "reliability.p_tol must be below 1"),
            ("p_tol", -0.5, "reliability.p_tol must be in [0, 1]"),
        ] {
            let mut forged = json.clone();
            forged["measure"][field] = value.into();
            forged["passed"] = true.into();
            let error = serde_json::from_value::<ReliabilityEvaluation>(forged)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{field} = {value}: {error}");
        }

        let mut forged = json.clone();
        forged["measure"]["window_ticks"] = 0.into();
        assert!(serde_json::from_value::<ReliabilityEvaluation>(forged).is_err());

        let horizon_free = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 60.0 };
        let horizon_free =
            serde_json::to_value(evaluate_reliability(0.7, 6, 1.0, &horizon_free).unwrap())
                .unwrap();
        let not_positive = "reliability.mean_time_to_violation_s must be greater than 0";
        for (field, value, expected) in [
            ("tau_min_s", -1.0, "reliability.tau_min_s"),
            ("mean_time_to_violation_s", 0.0, not_positive),
            ("mean_time_to_violation_s", -921.0, not_positive),
        ] {
            let mut forged = horizon_free.clone();
            forged["measure"][field] = value.into();
            forged["passed"] = false.into();
            let error = serde_json::from_value::<ReliabilityEvaluation>(forged)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{field} = {value}: {error}");
        }

        // The worker inputs are held to the domain the evaluator accepts.
        let tick = "tick_s must be a finite normal number greater than 0";
        let utilization = "0 < utilization < 1";
        for (field, value, expected) in [
            ("tick_s", serde_json::json!(0.0), tick),
            ("tick_s", serde_json::json!(-1.0), tick),
            ("tick_s", serde_json::json!(f64::from_bits(1)), tick),
            ("utilization", serde_json::json!(1.0), utilization),
            ("utilization", serde_json::json!(0.0), utilization),
            (
                "l_max",
                serde_json::json!(1024),
                "l_max = 1024 exceeds the supported maximum 1023",
            ),
        ] {
            let mut forged = json.clone();
            forged[field] = value.clone();
            let error = serde_json::from_value::<ReliabilityEvaluation>(forged)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{field} = {value}: {error}");
        }

        // The trait is the only decoder: `ReliabilityEvaluation::deserialize`
        // checks too.
        let forged = serde_json::to_string(&evaluation)
            .unwrap()
            .replace(r#""passed":true"#, r#""passed":false"#);
        let mut deserializer = serde_json::Deserializer::from_str(&forged);
        assert!(ReliabilityEvaluation::deserialize(&mut deserializer).is_err());
    }

    /// A stored survival and violation probability must describe one
    /// distribution. `(0.1, 0.01)` with `P_tol = 0.9` would pass on its
    /// violation probability while its survival probability misses the
    /// target. `(0.99, 0.01)` is consistent, and so is a violation
    /// probability far below `ε` beside a survival probability of one.
    #[test]
    fn a_stored_probability_pair_that_does_not_sum_to_one_is_refused() {
        let stored = |p_sla: f64, p_violation: f64| {
            serde_json::from_value::<ReliabilityEvaluation>(serde_json::json!({
                "utilization": 0.7,
                "l_max": 6,
                "tick_s": 1.0,
                "measure": {
                    "criterion": "window",
                    "p_sla": p_sla,
                    "p_violation": p_violation,
                    "p_tol": 0.9,
                    "window_ticks": 1,
                },
                "passed": true,
            }))
        };
        let error = stored(0.1, 0.01).unwrap_err().to_string();
        assert!(
            error.contains("reliability.p_sla 0.1 and reliability.p_violation 0.01 must sum to 1"),
            "{error}"
        );
        assert!(stored(0.99, 0.01).is_ok());
        assert!(stored(1.0, 1e-20).is_ok());
    }

    #[test]
    fn serialized_window_evaluation_round_trips() {
        let target = ReliabilityTarget::WindowTicks {
            p_tol: 0.95,
            window_ticks: 40,
        };
        let evaluation = evaluate_reliability(0.7, 6, 1.0, &target).unwrap();
        let json = serde_json::to_string(&evaluation).unwrap();
        assert!(
            json.contains(r#""criterion":"window""#)
                && json.contains(r#""window_ticks":40"#)
                && json.contains(r#""p_violation":"#),
            "{json}"
        );
        assert_eq!(
            serde_json::from_str::<ReliabilityEvaluation>(&json).unwrap(),
            evaluation
        );
    }

    #[test]
    fn rejects_inputs_outside_the_chain_domain() {
        for utilization in [0.0, -0.1, 1.0, 1.3, f64::NAN, f64::INFINITY] {
            let error = SurvivalChain::new(utilization, 6).unwrap_err();
            assert!(
                matches!(&error, ReliabilityError::InvalidQueue(message)
                    if message.contains("0 < utilization < 1")),
                "{utilization}: {error}"
            );
        }
        let error = SurvivalChain::new(0.5, MAX_QUEUE_CEILING + 1).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("l_max = 1024 exceeds the supported maximum 1023"),
            "{error}"
        );

        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 60.0 };
        let window = ReliabilityTarget::WindowTicks {
            p_tol: 0.9,
            window_ticks: 4,
        };
        let single_state = chain(0.5, 0);
        let subnormal = [f64::from_bits(1), f64::MIN_POSITIVE / 2.0];
        for tick_s in [0.0, -1.0, f64::NAN, f64::INFINITY]
            .into_iter()
            .chain(subnormal)
        {
            for error in [
                evaluate_reliability(0.5, 6, tick_s, &target).unwrap_err(),
                evaluate_reliability(0.5, 6, tick_s, &window).unwrap_err(),
                single_state.mean_time_to_violation_s(tick_s).unwrap_err(),
            ] {
                assert!(
                    matches!(&error, ReliabilityError::InvalidQueue(message)
                        if message.contains("tick_s must be a finite normal number greater than 0")),
                    "{tick_s}: {error}"
                );
            }
        }
        let invalid_target = ReliabilityTarget::WindowSeconds {
            p_tol: 1.2,
            window_s: 60.0,
        };
        assert!(matches!(
            evaluate_reliability(0.5, 6, 1.0, &invalid_target),
            Err(ReliabilityError::InvalidInput(_))
        ));
        let endless = ReliabilityTarget::WindowSeconds {
            p_tol: 0.9,
            window_s: 1.0e300,
        };
        let error = evaluate_reliability(0.5, 6, 1.0e-3, &endless).unwrap_err();
        assert!(
            error.to_string().contains("outside the supported range"),
            "{error}"
        );
    }

    /// A measure read on its own is held to the same domain as one read
    /// inside an evaluation, and a valid one round-trips in the same wire
    /// format.
    #[test]
    fn a_standalone_measure_is_validated_when_read() {
        let window = ReliabilityMeasure::Window {
            p_sla: 0.99,
            p_violation: 0.01,
            p_tol: 0.9,
            window_ticks: 40,
        };
        let json = serde_json::to_string(&window).unwrap();
        assert_eq!(
            json,
            r#"{"criterion":"window","p_sla":0.99,"p_violation":0.01,"p_tol":0.9,"window_ticks":40}"#
        );
        assert_eq!(
            serde_json::from_str::<ReliabilityMeasure>(&json).unwrap(),
            window
        );
        let unbounded = ReliabilityMeasure::MeanTimeToViolation {
            mean_time_to_violation_s: f64::INFINITY,
            tau_min_s: 60.0,
        };
        let json = serde_json::to_string(&unbounded).unwrap();
        assert!(
            json.contains(r#""mean_time_to_violation_s":null"#),
            "{json}"
        );
        assert_eq!(
            serde_json::from_str::<ReliabilityMeasure>(&json).unwrap(),
            unbounded
        );

        for (json, expected) in [
            (
                r#"{"criterion":"window","p_sla":1.5,"p_violation":0.0,"p_tol":0.9,"window_ticks":1}"#,
                "reliability.p_sla must be in [0, 1]",
            ),
            (
                r#"{"criterion":"window","p_sla":0.1,"p_violation":0.01,"p_tol":0.9,"window_ticks":1}"#,
                "must sum to 1",
            ),
            (
                r#"{"criterion":"window","p_sla":0.99,"p_violation":0.01,"p_tol":1.0,"window_ticks":1}"#,
                "reliability.p_tol must be below 1",
            ),
            (
                r#"{"criterion":"mean_time_to_violation","mean_time_to_violation_s":-1.0,"tau_min_s":60.0}"#,
                "reliability.mean_time_to_violation_s must be greater than 0",
            ),
            (
                r#"{"criterion":"mean_time_to_violation","mean_time_to_violation_s":100.0,"tau_min_s":0.0}"#,
                "reliability.tau_min_s",
            ),
        ] {
            let error = serde_json::from_str::<ReliabilityMeasure>(json)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{json}: {error}");
        }
    }

    /// The fields of an evaluation are read through accessors, so its
    /// `passed` cannot be left behind by a changed measure, and it still
    /// round-trips.
    #[test]
    fn an_evaluation_reports_its_verdict_through_accessors() {
        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 900.0 };
        let evaluation = evaluate_reliability(0.7, 6, 1.0, &target).unwrap();
        assert_eq!(
            (
                evaluation.utilization(),
                evaluation.l_max(),
                evaluation.tick_s()
            ),
            (0.7, 6, 1.0)
        );
        assert_eq!(evaluation.measure(), evaluation.measure);
        assert!(evaluation.passed() && evaluation.check().passed);
        let json = serde_json::to_string(&evaluation).unwrap();
        assert!(json.contains(r#""passed":true"#), "{json}");
        assert_eq!(
            serde_json::from_str::<ReliabilityEvaluation>(&json).unwrap(),
            evaluation
        );
    }

    /// A mean time to violation shorter than one tick is impossible: at
    /// least one tick passes before a violation. A stored one is refused;
    /// one tick exactly and `+∞` are read back.
    #[test]
    fn a_stored_mean_time_shorter_than_one_tick_is_refused() {
        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 0.5 };
        let evaluation = evaluate_reliability(0.7, 6, 1.0, &target).unwrap();
        let json = serde_json::to_value(evaluation).unwrap();
        for (mean, accepted) in [
            (serde_json::json!(0.9), false),
            (serde_json::json!(1e-300), false),
            (serde_json::json!(1.0), true),
            (serde_json::Value::Null, true),
        ] {
            let mut stored = json.clone();
            stored["measure"]["mean_time_to_violation_s"] = mean.clone();
            stored["passed"] = serde_json::json!(true);
            let decoded = serde_json::from_value::<ReliabilityEvaluation>(stored);
            if accepted {
                assert!(decoded.is_ok(), "{mean}: {decoded:?}");
            } else {
                let error = decoded.unwrap_err().to_string();
                assert!(
                    error.contains("is shorter than one tick of 1 s"),
                    "{mean}: {error}"
                );
            }
        }
    }

    /// A subnormal escape rate is off by a few units of `2^-1074`. At
    /// λ = 1.4142e-160, l_max = 0, the rate is `λ²/2 ≈ 1e-320`, about 2000
    /// units, so it is known only to about 2e-3 relatively. With the tick
    /// chosen to make the mean `1.0001 × 1.7e308` s, the computed mean
    /// meets a 1.7e308 s target, but the true one may not: that verdict is
    /// a numerical failure, not a pass. Targets far enough from the mean on
    /// either side are still decided.
    ///
    /// A normal rate keeps its relative accuracy. At λ = 1e-150 the rate is
    /// `5e-301`, and with a tick of 1e10 s the mean `2e310` s is past the
    /// float range: `+∞`, which meets any finite target.
    #[test]
    fn a_subnormal_escape_rate_does_not_decide_a_verdict_within_its_rounding() {
        let lambda = 1.4142e-160;
        let light = chain(lambda, 0);
        let rate = light.escape_rate().unwrap();
        assert!(rate > 0.0 && rate < f64::MIN_POSITIVE, "{rate}");
        assert_close(rate, 1e-320, 1e-3);
        let tick_s = 1.7e308 * 1.0001 * rate;
        assert!(light.mean_time_to_violation_s(tick_s).unwrap() >= 1.7e308);

        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 1.7e308 };
        let error = evaluate_reliability(lambda, 0, tick_s, &target).unwrap_err();
        assert!(
            matches!(&error, ReliabilityError::Numerical(message)
                if message.contains("is subnormal") && message.contains("1.7e308")),
            "{error}"
        );
        for (tau_min_s, passes) in [(1e300, true), (f64::MAX, false)] {
            let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s };
            let evaluation = evaluate_reliability(lambda, 0, tick_s, &target).unwrap();
            assert_eq!(
                (evaluation.passed(), evaluation.check().passed),
                (passes, passes),
                "{tau_min_s}"
            );
        }

        let lambda = 1e-150;
        let normal = chain(lambda, 0);
        assert!(normal.escape_rate().unwrap() >= f64::MIN_POSITIVE);
        assert_eq!(
            normal.mean_time_to_violation_s(1e10).unwrap(),
            f64::INFINITY
        );
        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 1.7e308 };
        let evaluation = evaluate_reliability(lambda, 0, 1e10, &target).unwrap();
        assert!(evaluation.passed());
        assert!(matches!(
            evaluation.measure(),
            ReliabilityMeasure::MeanTimeToViolation {
                mean_time_to_violation_s: f64::INFINITY,
                ..
            }
        ));
    }

    /// A subnormal tick has lost relative precision. At utilization 0.51
    /// and l_max 0 the mean time to violation is about 10.72 ticks, so with
    /// a tick of `2^-1074` it rounds to 11 units of `2^-1074` and would meet
    /// a target of 11 units that the exact mean misses. The tick is refused
    /// instead. The same ratio with the smallest normal tick keeps its
    /// relative accuracy and fails the target, as the exact mean does.
    #[test]
    fn a_subnormal_tick_is_refused_before_it_can_round_a_verdict() {
        let tick_s = f64::from_bits(1);
        let target = ReliabilityTarget::MeanTimeToViolation {
            tau_min_s: f64::from_bits(11),
        };
        let mean_in_ticks = chain(0.51, 0).mean_time_to_violation_s(1.0).unwrap();
        assert!(
            mean_in_ticks > 10.5 && mean_in_ticks < 11.0,
            "{mean_in_ticks}"
        );

        for error in [
            evaluate_reliability(0.51, 0, tick_s, &target).unwrap_err(),
            chain(0.51, 0).mean_time_to_violation_s(tick_s).unwrap_err(),
        ] {
            assert!(
                matches!(&error, ReliabilityError::InvalidQueue(message)
                if message.contains(
                    "tick_s must be a finite normal number greater than 0, found 5e-324"
                )),
                "{error}"
            );
        }

        let tick_s = f64::MIN_POSITIVE;
        let target = ReliabilityTarget::MeanTimeToViolation {
            tau_min_s: 11.0 * f64::MIN_POSITIVE,
        };
        let evaluation = evaluate_reliability(0.51, 0, tick_s, &target).unwrap();
        let ReliabilityMeasure::MeanTimeToViolation {
            mean_time_to_violation_s,
            ..
        } = evaluation.measure()
        else {
            panic!("{evaluation:?}");
        };
        assert_close(
            mean_time_to_violation_s / f64::MIN_POSITIVE,
            mean_in_ticks,
            1e-15,
        );
        assert!(!evaluation.passed() && !evaluation.check().passed);
    }

    /// A measure that its reader would refuse fails serialization rather
    /// than writing a record that cannot be read back. A valid one keeps
    /// its wire format.
    #[test]
    fn an_invalid_measure_fails_to_serialize() {
        let mismatched = ReliabilityMeasure::Window {
            p_sla: 0.1,
            p_violation: 0.01,
            p_tol: 0.9,
            window_ticks: 1,
        };
        let error = serde_json::to_string(&mismatched).unwrap_err().to_string();
        assert!(
            error.contains("reliability.p_sla 0.1 and reliability.p_violation 0.01 must sum to 1"),
            "{error}"
        );
        let not_positive = ReliabilityMeasure::MeanTimeToViolation {
            mean_time_to_violation_s: 0.0,
            tau_min_s: 60.0,
        };
        assert!(serde_json::to_string(&not_positive).is_err());
        let bad_target = ReliabilityMeasure::MeanTimeToViolation {
            mean_time_to_violation_s: 60.0,
            tau_min_s: -1.0,
        };
        assert!(serde_json::to_string(&bad_target).is_err());

        let valid = ReliabilityMeasure::Window {
            p_sla: 0.99,
            p_violation: 0.01,
            p_tol: 0.9,
            window_ticks: 1,
        };
        let json = serde_json::to_string(&valid).unwrap();
        assert_eq!(
            json,
            r#"{"criterion":"window","p_sla":0.99,"p_violation":0.01,"p_tol":0.9,"window_ticks":1}"#
        );
        assert_eq!(
            serde_json::from_str::<ReliabilityMeasure>(&json).unwrap(),
            valid
        );
    }

    /// A field that belongs to the other criterion, or to neither, is
    /// refused rather than ignored, on its own and inside an evaluation.
    #[test]
    fn a_stored_measure_with_a_foreign_field_is_refused() {
        let window = serde_json::json!({
            "criterion": "window",
            "p_sla": 0.99,
            "p_violation": 0.01,
            "p_tol": 0.9,
            "window_ticks": 1,
        });
        let mean_time = serde_json::json!({
            "criterion": "mean_time_to_violation",
            "mean_time_to_violation_s": 120.0,
            "tau_min_s": 60.0,
        });
        for (measure, field, value) in [
            (&window, "tau_min_s", serde_json::json!(60.0)),
            (&window, "horizon", serde_json::json!(1)),
            (&mean_time, "window_ticks", serde_json::json!(1)),
            (&mean_time, "p_sla", serde_json::json!(0.99)),
        ] {
            assert!(
                serde_json::from_value::<ReliabilityMeasure>(measure.clone()).is_ok(),
                "{measure}"
            );
            let mut mixed = measure.clone();
            mixed[field] = value;
            let error = serde_json::from_value::<ReliabilityMeasure>(mixed.clone())
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&format!("unknown field `{field}`")),
                "{field}: {error}"
            );
            let evaluation = serde_json::json!({
                "utilization": 0.7,
                "l_max": 6,
                "tick_s": 1.0,
                "measure": mixed,
                "passed": true,
            });
            assert!(serde_json::from_value::<ReliabilityEvaluation>(evaluation).is_err());
        }
    }

    /// An evaluation refuses an unknown field, and refuses to write a
    /// record its reader would refuse.
    #[test]
    fn an_evaluation_refuses_unknown_fields_and_invalid_records() {
        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 60.0 };
        let evaluation = evaluate_reliability(0.7, 6, 1.0, &target).unwrap();
        let json = serde_json::to_value(evaluation).unwrap();
        assert_eq!(
            serde_json::from_value::<ReliabilityEvaluation>(json.clone()).unwrap(),
            evaluation
        );
        let mut extra = json.clone();
        extra["verdict"] = serde_json::json!("pass");
        let error = serde_json::from_value::<ReliabilityEvaluation>(extra)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field `verdict`"), "{error}");

        let contradicted = ReliabilityEvaluation {
            passed: !evaluation.passed,
            ..evaluation
        };
        let error = serde_json::to_string(&contradicted)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("mean_time_to_violation_s: passed is"),
            "{error}"
        );
        let subnormal_tick = ReliabilityEvaluation {
            tick_s: f64::from_bits(1),
            ..evaluation
        };
        assert!(serde_json::to_string(&subnormal_tick).is_err());
        let invalid_measure = ReliabilityEvaluation {
            measure: ReliabilityMeasure::Window {
                p_sla: 0.1,
                p_violation: 0.01,
                p_tol: 0.9,
                window_ticks: 1,
            },
            passed: true,
            ..evaluation
        };
        assert!(serde_json::to_string(&invalid_measure).is_err());
    }

    /// The direct Perron solve near saturation and with long queue
    /// allowances, where the decay term of the recursion is largest. The
    /// expected escape rates come from the kernel in 60-digit arithmetic
    /// (mpmath): power iteration with matrix squaring on the left
    /// eigenvector until it is stationary to 1e-40, then `Σ_j v_j d_j` with
    /// the tails summed term by term. That is a different algorithm in a
    /// different arithmetic from the level-crossing recursion.
    #[test]
    fn level_crossing_solve_matches_high_precision_reference() {
        for (lambda, l_max, escape_rate) in [
            (0.97, 100, 3.878_407_709_899_733_9e-6),
            (0.99, 60, 1.871_340_001_740_045e-4),
            (0.999, 40, 6.756_815_382_071_152e-4),
            (0.9, 100, 1.431_771_203_138_981_8e-11),
            (0.6, 80, 8.415_371_307_082_235e-35),
            (0.95, 30, 2.506_289_699_034_594_6e-4),
        ] {
            let chain = chain(lambda, l_max);
            let vector = chain
                .quasi_stationary_by_level_crossing()
                .expect("the direct solve converges");
            let computed: f64 = vector
                .iter()
                .zip(&chain.escape)
                .map(|(mass, escape)| mass * escape)
                .sum();
            assert_close(computed, escape_rate, 1e-12);
            // The public path takes the direct solve, not the fallback.
            assert_eq!(chain.escape_rate().unwrap(), computed);
        }
    }

    /// The two Perron solves are independent algorithms: one balances the
    /// probability crossing each level, the other iterates `Q`. They must
    /// agree on the vector and on the escape rate across load and queue
    /// allowance, including one state and a nearly critical queue.
    #[test]
    fn level_crossing_solve_agrees_with_power_iteration() {
        for (lambda, l_max) in [
            (0.3, 0),
            (0.99, 0),
            (0.5, 1),
            (0.9, 2),
            (0.7, 6),
            (0.999_999, 3),
            (0.2, 40),
            (0.9, 12),
            (0.99, 20),
            (0.999, 10),
            (0.95, 50),
            (0.6, 80),
        ] {
            let chain = chain(lambda, l_max);
            let direct = chain
                .quasi_stationary_by_level_crossing()
                .unwrap_or_else(|| panic!("λ={lambda} l_max={l_max}: no direct solve"));
            let iterated = chain.quasi_stationary_by_power_iteration().unwrap();
            assert_close(direct.iter().sum::<f64>(), 1.0, 1e-14);
            for (state, (&direct, &iterated)) in direct.iter().zip(&iterated).enumerate() {
                assert!(
                    (direct - iterated).abs() <= 1e-9 * iterated,
                    "λ={lambda} l_max={l_max} state {state}: {direct} vs {iterated}"
                );
            }
            let escape_rate = |vector: &[f64]| -> f64 {
                vector
                    .iter()
                    .zip(&chain.escape)
                    .map(|(mass, escape)| mass * escape)
                    .sum()
            };
            assert_close(escape_rate(&direct), escape_rate(&iterated), 1e-9);
        }
    }

    /// Stepping tick by tick and binary exponentiation are the same
    /// `π_0 Q^N`. Stepping is also checked against a dense product with the
    /// extended matrix, conserving mass after each tick as stepping does,
    /// which it must equal exactly because the entries it skips are zeros.
    #[test]
    fn stepping_and_squaring_give_the_same_distribution() {
        for (lambda, l_max) in [(0.7, 6), (0.3, 0), (0.95, 17), (0.05, 30), (0.9, 200)] {
            let chain = chain(lambda, l_max);
            let transition = chain.transition_with_violated_state();
            let mut dense = vec![0.0; chain.size + 1];
            dense[0] = 1.0;
            let mut done = 0u64;
            for ticks in [0, 1, 2, 3, 7, 8, 40, 255, 300] {
                while done < ticks {
                    dense = row_times_matrix(&dense, &transition, chain.size + 1);
                    conserve_mass(&mut dense);
                    done += 1;
                }
                let stepped = chain.distribution_by_stepping(ticks);
                assert_eq!(stepped, dense, "λ={lambda} l_max={l_max} N={ticks}");
                let squared = chain.distribution_by_squaring(ticks);
                for (state, (&squared, &stepped)) in squared.iter().zip(&stepped).enumerate() {
                    assert!(
                        (squared - stepped).abs() <= 1e-12 * stepped,
                        "λ={lambda} l_max={l_max} N={ticks} state {state}: \
                         {squared} vs {stepped}"
                    );
                }
            }
        }
        // A long queue allowance and a short window: the regime stepping is
        // for. The arrival counts with a non-zero probability are far fewer
        // than the states.
        let long = chain(0.5, 400);
        assert!(long.band < 200, "{}", long.band);
        let stepped = long.distribution_by_stepping(50);
        let squared = long.distribution_by_squaring(50);
        assert_close(stepped[..long.size].iter().sum(), 1.0, 1e-13);
        for (state, (&squared, &stepped)) in squared.iter().zip(&stepped).enumerate() {
            // Entries near the subnormal range carry rounding noise in both.
            assert!(
                squared.max(stepped) < PERRON_NEGLIGIBLE
                    || (squared - stepped).abs() <= 1e-12 * stepped,
                "state {state}: {squared} vs {stepped}"
            );
        }
    }

    /// A horizon-free target at the largest supported queue ceiling is a few
    /// passes over the kernel, also where the worker is nearly saturated.
    /// Monotonicity is the independent check: a longer allowance can only
    /// delay the first violation.
    #[test]
    fn horizon_free_target_is_solved_directly_at_the_largest_ceiling() {
        let mut previous = 0.0;
        for l_max in [255, 511, MAX_QUEUE_CEILING] {
            let chain = chain(0.999, l_max);
            assert!(chain.quasi_stationary_by_level_crossing().is_some());
            let mean_ticks = chain.mean_time_to_violation_s(1.0).unwrap();
            assert!(
                mean_ticks.is_finite() && mean_ticks > previous,
                "l_max={l_max}"
            );
            previous = mean_ticks;
        }
    }
}
