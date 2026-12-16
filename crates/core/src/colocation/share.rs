// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact SM shares in parts per thousand.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::error::{ColocationError, ColocationResult};

/// Largest distance, in units of ϕ, between an input float and the multiple
/// of 0.001 it is read as.
const FRACTION_TOLERANCE: f64 = 1e-9;

/// The compute slice ϕ of one worker: the fraction of a GPU's SMs allocated
/// to it, held exactly as parts per thousand in `1..=1000`.
///
/// The paper's compute test is `Σ ϕ_m ≤ 1` per GPU (Eq. 7, fraction form).
/// Shares such as 0.1 have no exact binary representation, so ten of them do
/// not sum to exactly 1.0 as floats. Holding the share as an integer makes
/// the test exact: sum [`Share::per_mille`] values against
/// [`Share::PER_MILLE_PER_GPU`], and never sum [`Share::as_fraction`]
/// values.
///
/// # Serialized form
///
/// A `Share` serializes as the float ϕ (`0.37`), which is how curve files and
/// requests write it. It deserializes from a number under the rule of
/// [`Share::from_fraction`]. The round trip is exact for every share:
/// `per_mille / 1000` is the float nearest to that decimal, and reading it
/// back recovers the same integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Share(u16);

impl Share {
    /// Parts per thousand in one whole GPU.
    pub const PER_MILLE_PER_GPU: u16 = 1000;

    /// Read a float ϕ as an exact share.
    ///
    /// ϕ must be finite, in `(0, 1]`, and within 1e-9 of a multiple of 0.001.
    /// The tolerance absorbs float noise in the input (`0.1 + 0.2`); it does
    /// not round a share to the grid. `0.2005` is rejected, not read as 0.2
    /// or 0.201, and a value that would round to zero is rejected.
    pub fn from_fraction(phi: f64) -> ColocationResult<Self> {
        if !phi.is_finite() {
            return Err(ColocationError::InvalidShare(format!(
                "{phi} is not a finite number"
            )));
        }
        if phi <= 0.0 || phi > 1.0 + FRACTION_TOLERANCE {
            return Err(ColocationError::InvalidShare(format!(
                "{phi} is outside (0, 1]"
            )));
        }
        let scale = f64::from(Self::PER_MILLE_PER_GPU);
        let nearest = (phi * scale).round();
        if (phi - nearest / scale).abs() > FRACTION_TOLERANCE {
            return Err(ColocationError::InvalidShare(format!(
                "{phi} is not within 1e-9 of a multiple of 0.001"
            )));
        }
        if nearest < 1.0 {
            return Err(ColocationError::InvalidShare(format!(
                "{phi} is smaller than the smallest share 0.001"
            )));
        }
        // `nearest` is an integer in 1..=1000 here: phi <= 1 + 1e-9.
        Ok(Self(nearest as u16))
    }

    /// The share in parts per thousand, in `1..=1000`.
    pub const fn per_mille(self) -> u16 {
        self.0
    }

    /// The share as the float ϕ, for display and for multiplying a measured
    /// quantity. Do not add these: add [`Share::per_mille`] values.
    pub fn as_fraction(self) -> f64 {
        f64::from(self.0) / f64::from(Self::PER_MILLE_PER_GPU)
    }

    /// The SM count this share corresponds to on a GPU with `total_sms` SMs,
    /// `⌈ϕ Φ⌉` (paper Table 4), computed in integers.
    ///
    /// This is for reporting only. The per-GPU compute test is the fraction
    /// form, a sum of per-mille shares, not a sum of these ceilings.
    pub fn sm_count(self, total_sms: u32) -> u32 {
        let scale = u64::from(Self::PER_MILLE_PER_GPU);
        let sms = (u64::from(self.0) * u64::from(total_sms)).div_ceil(scale);
        // sms <= total_sms because the share is at most 1000 per mille.
        sms as u32
    }
}

/// Three decimals, `0.370`, so every share prints exactly.
impl fmt::Display for Share {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let scale = Self::PER_MILLE_PER_GPU;
        write!(formatter, "{}.{:03}", self.0 / scale, self.0 % scale)
    }
}

impl Serialize for Share {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_f64(self.as_fraction())
    }
}

impl<'de> Deserialize<'de> for Share {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let phi = f64::deserialize(deserializer)?;
        Self::from_fraction(phi).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::share;
    use super::*;

    /// Hand calculation: 0.1 is 100 per mille, so ten of them are 1000. The
    /// float sum of ten 0.1 values is 0.9999999999999999, which is why the
    /// test must be done in integers.
    #[test]
    fn ten_tenths_sum_to_exactly_one_gpu() {
        let tenths = [share(0.1); 10];
        let per_mille: u16 = tenths.iter().map(|share| share.per_mille()).sum();
        assert_eq!(per_mille, Share::PER_MILLE_PER_GPU);

        let float_sum: f64 = tenths.iter().map(|share| share.as_fraction()).sum();
        assert_ne!(
            float_sum, 1.0,
            "the float sum is inexact; this is the hazard"
        );
    }

    #[test]
    fn reads_measured_shares_exactly() {
        assert_eq!(share(0.37).per_mille(), 370);
        assert_eq!(share(0.12).per_mille(), 120);
        assert_eq!(share(1.0).per_mille(), 1000);
        assert_eq!(share(1.0), Share(1000));
        assert_eq!(share(0.001).per_mille(), 1);
        // Float noise from arithmetic on the input is absorbed.
        assert_eq!(share(0.1 + 0.2).per_mille(), 300);
        assert_eq!(share(0.7 + 0.3 - 1e-12).per_mille(), 1000);
        assert_eq!(share(1.0 + 2e-16).per_mille(), 1000);
    }

    #[test]
    fn rejects_values_off_the_grid_or_out_of_range() {
        for phi in [
            0.0,
            -0.0,
            -0.1,
            1.001,
            1.5,
            0.2005,
            0.1234,
            1e-10,
            0.0004,
            0.3 + 2e-9,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let error = Share::from_fraction(phi).expect_err("must be rejected");
            assert!(
                matches!(error, ColocationError::InvalidShare(_)),
                "{phi}: {error}"
            );
        }
        assert!(
            Share::from_fraction(0.2005)
                .unwrap_err()
                .to_string()
                .contains("0.2005 is not within 1e-9 of a multiple of 0.001")
        );
        assert!(
            Share::from_fraction(1.001)
                .unwrap_err()
                .to_string()
                .contains("1.001 is outside (0, 1]")
        );
    }

    /// Every share survives fraction and JSON round trips unchanged.
    #[test]
    fn every_share_round_trips_exactly() {
        for per_mille in 1..=1000u16 {
            let original = Share(per_mille);
            assert_eq!(
                Share::from_fraction(original.as_fraction()).unwrap(),
                original
            );
            let json = serde_json::to_string(&original).unwrap();
            let restored: Share = serde_json::from_str(&json).unwrap();
            assert_eq!(restored, original, "{json}");
        }
        assert_eq!(serde_json::to_string(&share(0.37)).unwrap(), "0.37");
        assert_eq!(serde_json::from_str::<Share>("1").unwrap(), share(1.0));
        assert_eq!(serde_yaml::from_str::<Share>("0.20").unwrap(), share(0.2));
    }

    #[test]
    fn deserialization_reports_the_rejected_value() {
        let error = serde_json::from_str::<Share>("0.2005").unwrap_err();
        assert!(
            error.to_string().contains("invalid share: 0.2005"),
            "{error}"
        );
        assert!(serde_json::from_str::<Share>("\"0.2\"").is_err());
    }

    /// Hand calculation on the paper's reference platform (188 SMs, §3.3):
    /// 0.37 × 188 = 69.56 → 70; 0.25 × 188 = 47 exactly; 0.12 × 188 = 22.56
    /// → 23; 0.001 × 188 = 0.188 → 1.
    #[test]
    fn sm_count_is_the_integer_ceiling() {
        assert_eq!(share(0.37).sm_count(188), 70);
        assert_eq!(share(0.25).sm_count(188), 47);
        assert_eq!(share(0.12).sm_count(188), 23);
        assert_eq!(share(0.001).sm_count(188), 1);
        assert_eq!(share(1.0).sm_count(188), 188);
        assert_eq!(share(1.0).sm_count(u32::MAX), u32::MAX);
    }

    #[test]
    fn orders_and_prints_by_exact_value() {
        let mut shares = [share(0.5), share(0.12), share(1.0), share(0.37)];
        shares.sort();
        let printed: Vec<String> = shares.iter().map(Share::to_string).collect();
        assert_eq!(printed, ["0.120", "0.370", "0.500", "1.000"]);
    }
}
