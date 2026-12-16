// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measured forward-pass curves as a function of SM share.
//!
//! AISim has no SM-share axis in its performance data, so the curves are
//! user-supplied measurements: one file per model, GPU, engine and workload
//! (schema [`SHARE_CURVES_SCHEMA`]). Nothing here models how forward-pass
//! time depends on the share. The paper's Remark 8.1 shows the dependence is
//! neither proportional nor smooth, so:
//!
//! - **Share axis: measured points only.** [`ShareCurves::get`] answers for
//!   an exact measured share and nothing else. There is no interpolation and
//!   no extrapolation.
//! - **Batch axis: step up.** [`ShareCurve::series_at`] answers a batch with
//!   the smallest measured batch at or above it, on the running maximum of
//!   the measured values, and refuses a batch beyond the measured range.

use std::num::NonZeroU32;

use serde::{Deserialize, Deserializer, Serialize};

use super::error::{ColocationError, ColocationResult, CurveLookupError};
use super::share::Share;

/// The `schema` string of a share-curve file.
pub const SHARE_CURVES_SCHEMA: &str = "aisim-share-curves/v1";

const PREFILL_CHUNK_FIELD: &str = "prefill_chunk_s";

/// Where a curve file's measurements come from. Provenance only: no
/// calculation reads these fields.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurveIdentity {
    /// Model the curves were measured for, such as a Hugging Face ID.
    pub model: String,
    /// GPU platform the curves were measured on.
    pub hardware: String,
    /// Serving engine, such as `vllm`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// How the SM share was enforced, such as `mps_static`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partitioning: Option<String>,
    /// Power cap the curves were measured under, in watts. The paper's curves
    /// are iso-power (Table 8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_cap_w: Option<f64>,
}

/// The request shape the curves were measured for (paper Assumption A3:
/// every request uses the full ISL and generates the full OSL).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    /// Input sequence length `ISL`, in tokens.
    pub isl: u32,
    /// Output sequence length `OSL`, in tokens.
    pub osl: u32,
    /// Prefill chunk size `c_p`, in tokens.
    #[serde(deserialize_with = "nonzero_chunk_tokens")]
    pub chunk_tokens: NonZeroU32,
}

impl Workload {
    /// Forward passes needed to prefill one prompt, `n_F = ⌈ISL / c_p⌉`
    /// (paper Table 4). The last chunk may be partial; it still costs a pass.
    pub fn prefill_passes(&self) -> u32 {
        self.isl.div_ceil(self.chunk_tokens.get())
    }
}

/// Read `chunk_tokens`, refusing 0 with a message that names the field: a
/// JSON error carries no path of its own.
fn nonzero_chunk_tokens<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<NonZeroU32, D::Error> {
    NonZeroU32::new(u32::deserialize(deserializer)?)
        .ok_or_else(|| serde::de::Error::custom("workload.chunk_tokens must be at least 1"))
}

/// A share-curve file as written (`schema: aisim-share-curves/v1`).
///
/// This is the unvalidated serialized form. Convert it with
/// [`ShareCurves::try_from`], or deserialize [`ShareCurves`] directly, to
/// obtain curves that calculations may read.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShareCurvesFile {
    /// Must be [`SHARE_CURVES_SCHEMA`].
    pub schema: String,
    pub identity: CurveIdentity,
    pub workload: Workload,
    /// KV-cache footprint `γ` of one token of one request, in bytes (paper
    /// Table 3). Required here; a front end may fill an analytic default
    /// before the request reaches this type.
    pub kv_bytes_per_token: f64,
    /// One entry per measured share, in any order.
    pub shares: Vec<ShareCurveEntry>,
}

/// The measurements at one share, as written.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShareCurveEntry {
    /// The SM share ϕ, a multiple of 0.001 in `(0, 1]`.
    pub phi: f64,
    /// Fixed memory overhead `K_oh` at this share, in bytes: weights, engine
    /// and CUDA context, measured with the deployed KV pool (Remark 6.2).
    pub fixed_overhead_bytes: f64,
    /// `F_p`: one prefill chunk alone, in seconds. Read by a disaggregated
    /// prefill worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_chunk_s: Option<f64>,
    /// Decode batch sizes the series below were measured at: positive and
    /// strictly increasing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub batch: Vec<u32>,
    /// `F_mixed(ϕ, b)`: one pass carrying a prefill chunk and one decode step
    /// for `b` in-flight requests, in seconds. Read by an aggregated engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixed_s: Option<Vec<f64>>,
    /// `F_d^GPU(ϕ, b)`: device time of one decode step, in seconds. Engine
    /// occupancy; read by an aggregated engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_gpu_s: Option<Vec<f64>>,
    /// `F_d^real(ϕ, b)`: client-observed time per emitted token, in seconds.
    /// Request residency; read by an aggregated engine and by a decode worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_real_s: Option<Vec<f64>>,
}

/// A forward-pass time measured as a function of decode batch size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchSeries {
    /// `F_mixed(ϕ, b)`, field `mixed_s`.
    Mixed,
    /// `F_d^GPU(ϕ, b)`, field `decode_gpu_s`.
    DecodeGpu,
    /// `F_d^real(ϕ, b)`, field `decode_real_s`.
    DecodeReal,
}

impl BatchSeries {
    const ALL: [Self; 3] = [Self::Mixed, Self::DecodeGpu, Self::DecodeReal];

    /// The curve-file field that holds this series.
    pub const fn field(self) -> &'static str {
        match self {
            Self::Mixed => "mixed_s",
            Self::DecodeGpu => "decode_gpu_s",
            Self::DecodeReal => "decode_real_s",
        }
    }
}

/// The answer to a batch lookup, with the measurements it came from.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchLookup {
    /// The looked-up time, in seconds. Non-decreasing in the requested batch.
    pub value_s: f64,
    /// The smallest measured batch at or above the requested batch.
    pub measured_batch: u32,
    /// The measured batch whose value is returned: the earliest measured
    /// batch, up to `measured_batch`, that attains the running maximum. A
    /// tie goes to the earlier batch, so with batches `[1, 8]` measuring
    /// equal times, a lookup at batch 8 has `envelope_batch` 1.
    pub envelope_batch: u32,
}

/// Validated curves for one model, GPU, engine and workload, with shares in
/// ascending order.
///
/// # Serialized form
///
/// The same as [`ShareCurvesFile`]. Deserializing validates; an invalid file
/// is an error that names the share and the field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ShareCurvesFile", into = "ShareCurvesFile")]
pub struct ShareCurves {
    identity: CurveIdentity,
    workload: Workload,
    kv_bytes_per_token: f64,
    shares: Vec<ShareCurve>,
}

/// Validated measurements at one share: the entry as written, with `phi`
/// replaced by the exact share it was read as.
#[derive(Clone, Debug, PartialEq)]
pub struct ShareCurve {
    share: Share,
    entry: ShareCurveEntry,
}

impl ShareCurves {
    /// Where the measurements come from.
    pub fn identity(&self) -> &CurveIdentity {
        &self.identity
    }

    /// The request shape the curves were measured for.
    pub fn workload(&self) -> Workload {
        self.workload
    }

    /// KV-cache footprint `γ` of one token of one request, in bytes.
    pub fn kv_bytes_per_token(&self) -> f64 {
        self.kv_bytes_per_token
    }

    /// Every measured share, in ascending order of ϕ.
    pub fn shares(&self) -> &[ShareCurve] {
        &self.shares
    }

    /// The curve at exactly `share`, or `None` when that share was not
    /// measured. A share between two measured points is not interpolated and
    /// a share outside them is not extrapolated (paper Remark 8.1).
    pub fn get(&self, share: Share) -> Option<&ShareCurve> {
        self.shares
            .binary_search_by_key(&share, ShareCurve::share)
            .ok()
            .map(|index| &self.shares[index])
    }

    /// Measurements that are valid but physically surprising, for a caller
    /// to surface. They never fail validation.
    ///
    /// Currently: a batch where `decode_real_s` is shorter than
    /// `decode_gpu_s`, although the client-observed time per token is the
    /// device time plus egress cost (paper Table 3).
    pub fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        for curve in &self.shares {
            let entry = &curve.entry;
            let (Some(real), Some(gpu)) = (&entry.decode_real_s, &entry.decode_gpu_s) else {
                continue;
            };
            for ((batch, real_s), gpu_s) in entry.batch.iter().zip(real).zip(gpu) {
                if real_s < gpu_s {
                    warnings.push(format!(
                        "share {} batch {batch}: decode_real_s {real_s} is shorter than \
                         decode_gpu_s {gpu_s}",
                        curve.share
                    ));
                }
            }
        }
        warnings
    }
}

impl ShareCurve {
    /// The SM share ϕ these measurements were taken at.
    pub fn share(&self) -> Share {
        self.share
    }

    /// Fixed memory overhead `K_oh` at this share, in bytes.
    pub fn fixed_overhead_bytes(&self) -> f64 {
        self.entry.fixed_overhead_bytes
    }

    /// `F_p`: the measured time of one prefill chunk alone, in seconds.
    pub fn prefill_chunk_s(&self) -> Result<f64, CurveLookupError> {
        self.entry
            .prefill_chunk_s
            .ok_or(CurveLookupError::MissingSeries {
                field: PREFILL_CHUNK_FIELD,
            })
    }

    /// The time of `series` at `batch`, in seconds.
    ///
    /// The lookup steps up to the smallest measured batch at or above `batch`
    /// and returns the running maximum of the measured values up to that
    /// batch. The result is therefore non-decreasing in `batch` even when the
    /// measurements are not, which keeps the batch fixed points of the
    /// admission procedures monotone, and it never understates a measured
    /// time at any smaller batch.
    ///
    /// A batch above the largest measured batch is refused
    /// ([`CurveLookupError::BatchBeyondMeasured`]): the curve is never
    /// extrapolated. A series that was not measured at this share is
    /// [`CurveLookupError::MissingSeries`].
    pub fn series_at(
        &self,
        series: BatchSeries,
        batch: u32,
    ) -> Result<BatchLookup, CurveLookupError> {
        let field = series.field();
        let values = self
            .series(series)
            .ok_or(CurveLookupError::MissingSeries { field })?;
        if batch == 0 {
            return Err(CurveLookupError::ZeroBatch { field });
        }
        // Validation guarantees `batch` is strictly increasing and as long as
        // every present series, and that a present series is not empty.
        let measured = &self.entry.batch;
        let index = measured.partition_point(|&measured| measured < batch);
        if index == measured.len() {
            return Err(CurveLookupError::BatchBeyondMeasured {
                field,
                batch,
                max_measured_batch: measured[measured.len() - 1],
            });
        }
        // The running maximum up to `index`; the earliest batch wins a tie.
        let (envelope, value_s) =
            values[..=index]
                .iter()
                .copied()
                .enumerate()
                .fold((0, values[0]), |best, candidate| {
                    if candidate.1 > best.1 {
                        candidate
                    } else {
                        best
                    }
                });
        Ok(BatchLookup {
            value_s,
            measured_batch: measured[index],
            envelope_batch: measured[envelope],
        })
    }

    fn series(&self, series: BatchSeries) -> Option<&[f64]> {
        match series {
            BatchSeries::Mixed => self.entry.mixed_s.as_deref(),
            BatchSeries::DecodeGpu => self.entry.decode_gpu_s.as_deref(),
            BatchSeries::DecodeReal => self.entry.decode_real_s.as_deref(),
        }
    }
}

impl TryFrom<ShareCurvesFile> for ShareCurves {
    type Error = ColocationError;

    fn try_from(file: ShareCurvesFile) -> ColocationResult<Self> {
        if file.schema != SHARE_CURVES_SCHEMA {
            return Err(invalid(format!(
                "schema must be \"{SHARE_CURVES_SCHEMA}\", found \"{}\"",
                file.schema
            )));
        }
        for (field, value) in [
            ("model", &file.identity.model),
            ("hardware", &file.identity.hardware),
        ] {
            if value.trim().is_empty() {
                return Err(invalid(format!("identity.{field} must not be empty")));
            }
        }
        if let Some(power_cap_w) = file.identity.power_cap_w {
            require_positive("identity.power_cap_w", power_cap_w)?;
        }
        for (field, value) in [("isl", file.workload.isl), ("osl", file.workload.osl)] {
            if value == 0 {
                return Err(invalid(format!("workload.{field} must be at least 1")));
            }
        }
        require_positive("kv_bytes_per_token", file.kv_bytes_per_token)?;
        if file.shares.is_empty() {
            return Err(invalid("shares must list at least one measured share"));
        }

        let mut shares = Vec::with_capacity(file.shares.len());
        for (index, entry) in file.shares.into_iter().enumerate() {
            shares.push(ShareCurve::from_entry(index, entry)?);
        }
        shares.sort_by_key(ShareCurve::share);
        if let Some(pair) = shares
            .windows(2)
            .find(|pair| pair[0].share == pair[1].share)
        {
            return Err(invalid(format!(
                "share {} is listed more than once",
                pair[0].share
            )));
        }

        Ok(Self {
            identity: file.identity,
            workload: file.workload,
            kv_bytes_per_token: file.kv_bytes_per_token,
            shares,
        })
    }
}

impl ShareCurve {
    fn from_entry(index: usize, mut entry: ShareCurveEntry) -> ColocationResult<Self> {
        let share = Share::from_fraction(entry.phi)
            .map_err(|error| invalid(format!("shares[{index}].phi: {error}")))?;
        let scope = format!("share {share} (shares[{index}])");

        require_positive(
            &format!("{scope}: fixed_overhead_bytes"),
            entry.fixed_overhead_bytes,
        )?;
        if let Some(prefill_chunk_s) = entry.prefill_chunk_s {
            require_positive(&format!("{scope}: {PREFILL_CHUNK_FIELD}"), prefill_chunk_s)?;
        }

        for (position, &batch) in entry.batch.iter().enumerate() {
            if batch == 0 {
                return Err(invalid(format!(
                    "{scope}: batch[{position}] must be at least 1"
                )));
            }
            if position > 0 && batch <= entry.batch[position - 1] {
                return Err(invalid(format!(
                    "{scope}: batch must be strictly increasing, but batch[{position}] = {batch} \
                     follows {}",
                    entry.batch[position - 1]
                )));
            }
        }

        // Written back as the exact share, so the entry serializes as read.
        entry.phi = share.as_fraction();
        let curve = Self { share, entry };
        for series in BatchSeries::ALL {
            let Some(values) = curve.series(series) else {
                continue;
            };
            let field = series.field();
            if values.is_empty() {
                return Err(invalid(format!(
                    "{scope}: {field} is present but empty; omit a series that was not measured"
                )));
            }
            let batch = &curve.entry.batch;
            if values.len() != batch.len() {
                return Err(invalid(format!(
                    "{scope}: {field} has {} entries but batch has {}",
                    values.len(),
                    batch.len()
                )));
            }
            for (position, &value) in values.iter().enumerate() {
                require_positive(
                    &format!("{scope}: {field}[{position}] (batch {})", batch[position]),
                    value,
                )?;
            }
        }
        Ok(curve)
    }
}

impl From<ShareCurves> for ShareCurvesFile {
    fn from(curves: ShareCurves) -> Self {
        Self {
            schema: SHARE_CURVES_SCHEMA.to_owned(),
            identity: curves.identity,
            workload: curves.workload,
            kv_bytes_per_token: curves.kv_bytes_per_token,
            shares: curves.shares.into_iter().map(|curve| curve.entry).collect(),
        }
    }
}

fn invalid(message: impl Into<String>) -> ColocationError {
    ColocationError::InvalidCurves(message.into())
}

fn require_positive(what: &str, value: f64) -> ColocationResult<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{what} must be finite and greater than 0, found {value}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{curves, share, workload};
    use super::*;

    /// The example of the design brief: an aggregated curve at two shares.
    const EXAMPLE_YAML: &str = r#"
schema: aisim-share-curves/v1
identity: {model: Qwen/Qwen3-4B, hardware: rtx_pro_6000_server, backend: vllm,
           partitioning: mps_static, power_cap_w: 600}
workload: {isl: 2048, osl: 256, chunk_tokens: 2048}
kv_bytes_per_token: 147456
shares:
  - phi: 0.20
    fixed_overhead_bytes: 8.0e9
    prefill_chunk_s: 0.269
    batch: [1, 8, 32]
    mixed_s: [0.269, 0.281, 0.320]
    decode_gpu_s: [0.0060, 0.0071, 0.0105]
    decode_real_s: [0.0150, 0.0162, 0.0210]
  - phi: 0.15
    fixed_overhead_bytes: 8.0e9
    batch: [1, 8]
    mixed_s: [0.415, 0.440]
    decode_real_s: [0.0198, 0.0215]
"#;

    fn example() -> ShareCurves {
        serde_yaml::from_str(EXAMPLE_YAML).expect("valid curves")
    }

    fn example_file() -> ShareCurvesFile {
        serde_yaml::from_str(EXAMPLE_YAML).expect("well-formed file")
    }

    fn rejection(edit: impl FnOnce(&mut ShareCurvesFile)) -> String {
        let mut file = example_file();
        edit(&mut file);
        let error = ShareCurves::try_from(file).expect_err("must be rejected");
        assert!(
            matches!(error, ColocationError::InvalidCurves(_)),
            "{error}"
        );
        error.to_string()
    }

    #[test]
    fn reads_the_documented_file_and_orders_shares_ascending() {
        let curves = example();
        assert_eq!(curves.identity().model, "Qwen/Qwen3-4B");
        assert_eq!(curves.identity().power_cap_w, Some(600.0));
        assert_eq!(curves.workload(), workload(2048, 256, 2048));
        assert_eq!(curves.kv_bytes_per_token(), 147_456.0);

        // The file lists 0.20 before 0.15; shares are iterated ascending.
        let order: Vec<Share> = curves.shares().iter().map(ShareCurve::share).collect();
        assert_eq!(order, [share(0.15), share(0.20)]);

        let low = curves.get(share(0.15)).unwrap();
        assert_eq!(low.fixed_overhead_bytes(), 8.0e9);
        assert_eq!(low.entry.batch, [1, 8]);
        assert_eq!(
            curves.get(share(0.20)).unwrap().prefill_chunk_s(),
            Ok(0.269)
        );
    }

    /// Hand calculation of `n_F = ⌈ISL / c_p⌉` (paper Table 4): 2048 tokens
    /// in one 2048-token chunk is 1 pass; 2049 needs a second, partial one;
    /// 16384 in 2048-token chunks is 8.
    #[test]
    fn prefill_passes_round_a_partial_chunk_up() {
        let passes = |isl, chunk_tokens| workload(isl, 64, chunk_tokens).prefill_passes();
        assert_eq!(passes(2048, 2048), 1);
        assert_eq!(passes(2049, 2048), 2);
        assert_eq!(passes(16384, 2048), 8);
        assert_eq!(passes(1, 2048), 1);
    }

    /// A chunk size of 0 is refused when a workload is read, on its own or
    /// inside a curve file, from YAML or JSON, so `prefill_passes` never
    /// divides by zero. The message names the field.
    #[test]
    fn a_zero_chunk_size_is_refused_when_read() {
        let workload = r#"{"isl": 64, "osl": 1, "chunk_tokens": 0}"#;
        let mut errors = vec![
            serde_json::from_str::<Workload>(workload)
                .unwrap_err()
                .to_string(),
        ];
        let zero = EXAMPLE_YAML.replace("chunk_tokens: 2048", "chunk_tokens: 0");
        errors.push(
            serde_yaml::from_str::<ShareCurves>(&zero)
                .unwrap_err()
                .to_string(),
        );
        let mut file = serde_json::to_value(example_file()).unwrap();
        file["workload"]["chunk_tokens"] = 0.into();
        errors.push(
            serde_json::from_value::<ShareCurves>(file)
                .unwrap_err()
                .to_string(),
        );
        for error in errors {
            assert!(
                error.contains("workload.chunk_tokens must be at least 1"),
                "{error}"
            );
        }
    }

    /// Paper Table 8 (Qwen3-8B prefill, iso-power): the measured shares are
    /// the only shares that answer. 0.30 lies between 0.25 and 0.37 and is
    /// not interpolated; 0.10 lies below 0.12 and is not extrapolated.
    #[test]
    fn share_lookup_answers_measured_points_only() {
        let table_8 = [
            (1.00, 1.0079),
            (0.75, 1.8550),
            (0.50, 2.3471),
            (0.37, 3.4148),
            (0.25, 4.1821),
            (0.12, 10.4354),
        ];
        let curves = curves(
            workload(16_384, 16, 16_384),
            147_456.0,
            table_8
                .iter()
                .map(|&(phi, prefill_chunk_s)| ShareCurveEntry {
                    phi,
                    fixed_overhead_bytes: 2.0e10,
                    prefill_chunk_s: Some(prefill_chunk_s),
                    batch: Vec::new(),
                    mixed_s: None,
                    decode_gpu_s: None,
                    decode_real_s: None,
                })
                .collect(),
        );

        let order: Vec<u16> = curves
            .shares()
            .iter()
            .map(|curve| curve.share().per_mille())
            .collect();
        assert_eq!(order, [120, 250, 370, 500, 750, 1000]);
        for (phi, prefill_chunk_s) in table_8 {
            assert_eq!(
                curves.get(share(phi)).unwrap().prefill_chunk_s(),
                Ok(prefill_chunk_s)
            );
        }
        assert!(curves.get(share(0.30)).is_none());
        assert!(curves.get(share(0.10)).is_none());
        assert!(curves.get(share(0.371)).is_none());

        // A prefill-only file has no batch series; that is a property of the
        // share, reported when an evaluator asks for one.
        let full = curves.get(share(1.0)).unwrap();
        assert_eq!(
            full.series_at(BatchSeries::DecodeReal, 1),
            Err(CurveLookupError::MissingSeries {
                field: "decode_real_s"
            })
        );
    }

    /// Hand-worked step-up on a monotone series measured at batches 1, 8, 32.
    #[test]
    fn batch_lookup_steps_up_to_the_next_measured_batch() {
        let curves = example();
        let curve = curves.get(share(0.20)).unwrap();
        for (batch, expected_s, measured_batch) in [
            (1, 0.269, 1),
            (2, 0.281, 8),
            (8, 0.281, 8),
            (9, 0.320, 32),
            (32, 0.320, 32),
        ] {
            assert_eq!(
                curve.series_at(BatchSeries::Mixed, batch),
                Ok(BatchLookup {
                    value_s: expected_s,
                    measured_batch,
                    envelope_batch: measured_batch,
                }),
                "batch {batch}"
            );
        }
        assert_eq!(
            curve.series_at(BatchSeries::DecodeGpu, 5).unwrap().value_s,
            0.0071
        );
    }

    /// Hand-worked running maximum. Measured `[0.020, 0.018, 0.025, 0.024]`
    /// at batches `[1, 4, 16, 64]` has the envelope
    /// `[0.020, 0.020, 0.025, 0.025]`: the dip at batch 4 keeps the batch-1
    /// time and the dip at batch 64 keeps the batch-16 time.
    #[test]
    fn batch_lookup_uses_the_running_maximum_of_a_non_monotone_series() {
        let mut file = example_file();
        file.shares[0].batch = vec![1, 4, 16, 64];
        file.shares[0].mixed_s = None;
        file.shares[0].decode_gpu_s = None;
        file.shares[0].decode_real_s = Some(vec![0.020, 0.018, 0.025, 0.024]);
        let curves = ShareCurves::try_from(file).unwrap();
        let curve = curves.get(share(0.20)).unwrap();

        let expected = [
            (1, 0.020, 1, 1),
            (2, 0.020, 4, 1),
            (4, 0.020, 4, 1),
            (5, 0.025, 16, 16),
            (16, 0.025, 16, 16),
            (17, 0.025, 64, 16),
            (64, 0.025, 64, 16),
        ];
        for (batch, value_s, measured_batch, envelope_batch) in expected {
            assert_eq!(
                curve.series_at(BatchSeries::DecodeReal, batch),
                Ok(BatchLookup {
                    value_s,
                    measured_batch,
                    envelope_batch,
                }),
                "batch {batch}"
            );
        }

        // The looked-up time never decreases as the batch grows.
        let mut previous = 0.0;
        for batch in 1..=64 {
            let value_s = curve
                .series_at(BatchSeries::DecodeReal, batch)
                .unwrap()
                .value_s;
            assert!(value_s >= previous, "batch {batch}");
            previous = value_s;
        }
    }

    #[test]
    fn batch_lookup_gives_an_exact_tie_to_the_earliest_batch() {
        let mut file = example_file();
        file.shares[0].batch = vec![1, 4, 16];
        file.shares[0].mixed_s = None;
        file.shares[0].decode_gpu_s = None;
        file.shares[0].decode_real_s = Some(vec![0.020, 0.020, 0.020]);
        let curves = ShareCurves::try_from(file).unwrap();
        let curve = curves.get(share(0.20)).unwrap();

        for (batch, measured_batch) in [(1, 1), (4, 4), (5, 16), (16, 16)] {
            assert_eq!(
                curve.series_at(BatchSeries::DecodeReal, batch),
                Ok(BatchLookup {
                    value_s: 0.020,
                    measured_batch,
                    envelope_batch: 1,
                }),
                "batch {batch}"
            );
        }
    }

    #[test]
    fn batch_lookup_refuses_to_extrapolate_or_guess() {
        let curves = example();
        let curve = curves.get(share(0.20)).unwrap();
        let beyond = curve.series_at(BatchSeries::DecodeReal, 33).unwrap_err();
        assert_eq!(
            beyond,
            CurveLookupError::BatchBeyondMeasured {
                field: "decode_real_s",
                batch: 33,
                max_measured_batch: 32,
            }
        );
        assert_eq!(
            beyond.to_string(),
            "batch 33 is beyond the largest measured batch 32 of decode_real_s; \
             the curve is not extrapolated"
        );
        assert!(curve.series_at(BatchSeries::DecodeReal, u32::MAX).is_err());
        assert_eq!(
            curve.series_at(BatchSeries::Mixed, 0),
            Err(CurveLookupError::ZeroBatch { field: "mixed_s" })
        );

        // 0.15 was measured without decode_gpu_s and without a prefill chunk.
        let partial = curves.get(share(0.15)).unwrap();
        let missing = partial.series_at(BatchSeries::DecodeGpu, 1).unwrap_err();
        assert_eq!(missing.to_string(), "missing decode_gpu_s");
        assert_eq!(
            partial.prefill_chunk_s().unwrap_err().to_string(),
            "missing prefill_chunk_s"
        );
        // Its other series still answer, up to its own largest batch.
        assert_eq!(
            partial.series_at(BatchSeries::Mixed, 8).unwrap().value_s,
            0.440
        );
        assert!(partial.series_at(BatchSeries::Mixed, 9).is_err());
    }

    #[test]
    fn validation_names_the_share_and_the_field() {
        type Edit = Box<dyn FnOnce(&mut ShareCurvesFile)>;
        let cases: Vec<(Edit, &str)> = vec![
            (
                Box::new(|file| file.schema = "aisim-share-curve/v1".to_owned()),
                "schema must be \"aisim-share-curves/v1\", found \"aisim-share-curve/v1\"",
            ),
            (
                Box::new(|file| file.identity.model = "  ".to_owned()),
                "identity.model must not be empty",
            ),
            (
                Box::new(|file| file.identity.hardware.clear()),
                "identity.hardware must not be empty",
            ),
            (
                Box::new(|file| file.identity.power_cap_w = Some(0.0)),
                "identity.power_cap_w must be finite and greater than 0",
            ),
            (
                Box::new(|file| file.workload.isl = 0),
                "workload.isl must be at least 1",
            ),
            (
                Box::new(|file| file.workload.osl = 0),
                "workload.osl must be at least 1",
            ),
            (
                Box::new(|file| file.kv_bytes_per_token = 0.0),
                "kv_bytes_per_token must be finite and greater than 0, found 0",
            ),
            (
                Box::new(|file| file.kv_bytes_per_token = f64::NAN),
                "kv_bytes_per_token must be finite and greater than 0, found NaN",
            ),
            (
                Box::new(|file| file.shares.clear()),
                "shares must list at least one measured share",
            ),
            (
                Box::new(|file| file.shares[1].phi = 0.1505),
                "shares[1].phi: invalid share: 0.1505 is not within 1e-9 of a multiple of 0.001",
            ),
            (
                Box::new(|file| file.shares[0].phi = 1.2),
                "shares[0].phi: invalid share: 1.2 is outside (0, 1]",
            ),
            (
                Box::new(|file| file.shares[1].phi = 0.2),
                "share 0.200 is listed more than once",
            ),
            (
                Box::new(|file| file.shares[0].fixed_overhead_bytes = -1.0),
                "share 0.200 (shares[0]): fixed_overhead_bytes must be finite and greater than 0",
            ),
            (
                Box::new(|file| file.shares[0].prefill_chunk_s = Some(f64::INFINITY)),
                "share 0.200 (shares[0]): prefill_chunk_s must be finite and greater than 0",
            ),
            (
                Box::new(|file| file.shares[0].batch = vec![0, 8, 32]),
                "share 0.200 (shares[0]): batch[0] must be at least 1",
            ),
            (
                Box::new(|file| file.shares[0].batch = vec![1, 8, 8]),
                "share 0.200 (shares[0]): batch must be strictly increasing, but batch[2] = 8 \
                 follows 8",
            ),
            (
                Box::new(|file| file.shares[0].batch = vec![1, 32, 8]),
                "share 0.200 (shares[0]): batch must be strictly increasing, but batch[2] = 8 \
                 follows 32",
            ),
            (
                Box::new(|file| file.shares[1].mixed_s = Some(vec![0.415])),
                "share 0.150 (shares[1]): mixed_s has 1 entries but batch has 2",
            ),
            (
                Box::new(|file| file.shares[0].batch.clear()),
                "share 0.200 (shares[0]): mixed_s has 3 entries but batch has 0",
            ),
            (
                Box::new(|file| {
                    file.shares[1].batch.clear();
                    file.shares[1].mixed_s = None;
                    file.shares[1].decode_real_s = Some(Vec::new());
                }),
                "share 0.150 (shares[1]): decode_real_s is present but empty",
            ),
            (
                Box::new(|file| file.shares[0].decode_gpu_s = Some(vec![0.006, 0.0, 0.0105])),
                "share 0.200 (shares[0]): decode_gpu_s[1] (batch 8) must be finite and greater \
                 than 0, found 0",
            ),
            (
                Box::new(|file| file.shares[0].decode_real_s = Some(vec![0.015, 0.0162, f64::NAN])),
                "share 0.200 (shares[0]): decode_real_s[2] (batch 32) must be finite and greater \
                 than 0, found NaN",
            ),
        ];
        for (edit, expected) in cases {
            let message = rejection(edit);
            assert!(
                message.contains(expected),
                "{message}\nexpected: {expected}"
            );
        }
    }

    #[test]
    fn deserialization_validates_and_rejects_unknown_fields() {
        let duplicate = EXAMPLE_YAML.replace("phi: 0.15", "phi: 0.2");
        let error = serde_yaml::from_str::<ShareCurves>(&duplicate)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("invalid share curves: share 0.200 is listed more than once"),
            "{error}"
        );

        let typo = EXAMPLE_YAML.replace("decode_gpu_s", "decode_gpus_s");
        let error = serde_yaml::from_str::<ShareCurves>(&typo)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field `decode_gpus_s`"), "{error}");

        let missing_gamma = EXAMPLE_YAML.replace("kv_bytes_per_token: 147456\n", "");
        let error = serde_yaml::from_str::<ShareCurves>(&missing_gamma)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("missing field `kv_bytes_per_token`"),
            "{error}"
        );
    }

    #[test]
    fn serialized_curves_round_trip_exactly() {
        let curves = example();
        let json = serde_json::to_string(&curves).unwrap();
        assert_eq!(serde_json::from_str::<ShareCurves>(&json).unwrap(), curves);
        let yaml = serde_yaml::to_string(&curves).unwrap();
        assert_eq!(serde_yaml::from_str::<ShareCurves>(&yaml).unwrap(), curves);

        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["schema"], SHARE_CURVES_SCHEMA);
        assert_eq!(value["shares"][0]["phi"], 0.15);
        assert_eq!(value["shares"][1]["phi"], 0.2);
        // An unmeasured series is omitted, not written as null.
        assert!(value["shares"][0].get("decode_gpu_s").is_none());
        assert!(value["shares"][0].get("prefill_chunk_s").is_none());
    }

    #[test]
    fn warns_when_client_time_is_shorter_than_device_time() {
        assert!(example().warnings().is_empty());

        let mut file = example_file();
        file.shares[0].decode_real_s = Some(vec![0.0150, 0.0050, 0.0210]);
        let curves = ShareCurves::try_from(file).expect("a warning is not a validation error");
        assert_eq!(
            curves.warnings(),
            ["share 0.200 batch 8: decode_real_s 0.005 is shorter than decode_gpu_s 0.0071"]
        );
    }
}
