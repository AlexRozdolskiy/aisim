// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};

use crate::common::enums::{DatabaseMode, FmhaQuantMode, GemmQuantMode, KvCacheQuantMode};
use crate::common::error::AicError;
use crate::common::system_spec::{SystemSpec, quant_tc_flops};
use crate::operators::{PerformanceResult, Source};
use crate::perf_database::PerfDatabase;

fn default_verify_width() -> u32 {
    1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NvsaModuleOp {
    pub name: String,
    pub scale_factor: f64,
    pub architecture: String,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub index_n_heads: u32,
    pub index_kv_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub kv_cache_dtype: KvCacheQuantMode,
    pub fmha_quant_mode: FmhaQuantMode,
    #[serde(default = "default_verify_width")]
    pub verify_width: u32,
    #[serde(default)]
    pub sparse_kv_offload: bool,
    #[serde(default)]
    pub sparse_kv_miss_rate: f64,
    #[serde(default)]
    pub sparse_kv_fetch_overlap: f64,
}

impl NvsaModuleOp {
    pub fn weights_bytes(&self) -> f64 {
        0.0
    }

    pub(crate) fn validate_offload_controls(&self) -> Result<(), AicError> {
        if !self.sparse_kv_offload {
            return Ok(());
        }
        if !self.sparse_kv_miss_rate.is_finite() || !(0.0..=1.0).contains(&self.sparse_kv_miss_rate)
        {
            return Err(AicError::InvalidEngineConfig(
                "NVSA sparse_kv_miss_rate must be finite and within [0.0, 1.0]".into(),
            ));
        }
        if !self.sparse_kv_fetch_overlap.is_finite()
            || !(0.0..=1.0).contains(&self.sparse_kv_fetch_overlap)
        {
            return Err(AicError::InvalidEngineConfig(
                "NVSA sparse_kv_fetch_overlap must be finite and within [0.0, 1.0]".into(),
            ));
        }
        Ok(())
    }

    fn kv_bytes(&self) -> f64 {
        2.0 * self.num_kv_heads as f64 * self.head_dim as f64 * self.kv_cache_dtype.mapping().memory
    }

    fn core_sol_ms(
        &self,
        spec: &SystemSpec,
        context: bool,
        batch: f64,
        seq: f64,
        prefix: f64,
    ) -> Result<f64, AicError> {
        let width = self.verify_width.max(1) as f64;
        let (requests, q, total) = if context {
            (batch, seq, prefix + seq)
        } else {
            (if width > 1.0 { batch / width } else { batch }, width, seq)
        };
        let kv = self.kv_bytes();
        let idx = self.index_kv_heads as f64 * self.index_head_dim as f64 * 2.0;
        let heads = self.num_heads as f64 * self.head_dim as f64;
        let idx_heads = self.index_n_heads as f64 * self.index_head_dim as f64;
        let topk = self.index_topk as f64;
        let eff = total.min(topk);
        let bw = spec.gpu.mem_bw.max(1.0);
        let fmha_flops = quant_tc_flops(spec, self.fmha_quant_mode.mapping())?;
        let store = requests * q * (kv + idx);
        let attention_bytes = store + requests * eff * kv + requests * q * heads * 4.0;
        // Context query position u in [prefix, prefix + seq] attends to
        // min(u, index_topk) causal keys; integrating piecewise avoids a step
        // discontinuity at prefix + seq == index_topk.
        let query_key_pairs = if context {
            let p = prefix.max(0.0);
            let s = seq.max(0.0);
            let hi = (p + s).min(topk);
            let uncapped = (hi - p).max(0.0);
            let capped = s - uncapped;
            uncapped * (p + hi) * 0.5 + capped * topk
        } else {
            q * eff
        };
        let attention_math = 4.0 * requests * query_key_pairs * heads;
        let mut ms = (attention_bytes / bw).max(attention_math / fmha_flops) * 1000.0;
        if total > topk {
            let score_bytes = requests * total * idx + requests * q * idx_heads * 2.0;
            let score_math =
                2.0 * requests * q * if context { prefix + seq * 0.5 } else { total } * idx_heads;
            let bf16_flops = quant_tc_flops(spec, GemmQuantMode::Bfloat16.mapping())?;
            ms += (score_bytes / bw).max(score_math / bf16_flops) * 1000.0;
        }
        Ok(ms)
    }

    fn offload_ms(
        &self,
        spec: &SystemSpec,
        context: bool,
        batch: f64,
        seq: f64,
        prefix: f64,
    ) -> Result<f64, AicError> {
        if !self.sparse_kv_offload {
            return Ok(0.0);
        }
        self.validate_offload_controls()?;
        let bw = spec
            .node
            .pcie_bw
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| {
                AicError::InvalidEngineConfig(
                    "NVSA sparse KV offload requires positive finite node.pcie_bw".into(),
                )
            })?;
        if context && prefix <= 0.0 {
            return Ok(0.0);
        }
        let width = self.verify_width.max(1) as f64;
        let (requests, q, total) = if context {
            (batch, seq, prefix + seq)
        } else {
            (if width > 1.0 { batch / width } else { batch }, width, seq)
        };
        let h2d = requests
            * total.min(self.index_topk as f64)
            * self.sparse_kv_miss_rate
            * self.kv_bytes();
        let d2h = requests * q * self.kv_bytes();
        Ok((h2d + d2h) / bw * 1000.0 * (1.0 - self.sparse_kv_fetch_overlap))
    }

    pub fn sol_latency_ms(
        &self,
        db: &PerfDatabase,
        context: bool,
        batch: f64,
        seq: f64,
        prefix: f64,
    ) -> Result<f64, AicError> {
        Ok(
            (self.core_sol_ms(&db.system_spec, context, batch, seq, prefix)?
                + self.offload_ms(&db.system_spec, context, batch, seq, prefix)?)
                * self.scale_factor,
        )
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        context: bool,
        batch: u32,
        seq: u32,
        prefix: u32,
    ) -> Result<PerformanceResult, AicError> {
        let spec = &db.system_spec;
        let offload = self.offload_ms(spec, context, batch as f64, seq as f64, prefix as f64)?;
        match db.database_mode {
            DatabaseMode::Sol | DatabaseMode::SolFull => Ok(PerformanceResult::new(
                self.core_sol_ms(spec, context, batch as f64, seq as f64, prefix as f64)? + offload,
                Source::Sol,
            )
            .scaled(self.scale_factor)),
            DatabaseMode::Empirical => Err(AicError::EmpiricalNotImplemented("NVSA".into())),
            DatabaseMode::Silicon | DatabaseMode::Hybrid => {
                let width = self.verify_width.max(1);
                let requests = if !context && width > 1 {
                    (batch as f64 / width as f64).round_ties_even().max(1.0) as u32
                } else {
                    batch
                };
                // Validate the FLOPS inputs before handing the infallible closure to interpolation.
                self.core_sol_ms(spec, context, batch as f64, seq as f64, prefix as f64)?;
                let sol = |c: &[f64]| {
                    if context {
                        self.core_sol_ms(spec, true, c[2], c[1], c[0])
                    } else {
                        self.core_sol_ms(spec, false, c[0] * width as f64, c[1], 0.0)
                    }
                    .expect("validated NVSA SOL inputs")
                };
                let value = db.nvsa.query(self, context, requests, seq, prefix, &sol)?;
                let source = if offload > 0.0 {
                    Source::Estimated
                } else {
                    Source::Silicon
                };
                Ok(
                    PerformanceResult::with_energy(value.latency + offload, value.energy, source)
                        .scaled(self.scale_factor),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf_database::energy_test_fixtures::energy_test_spec;

    fn op() -> NvsaModuleOp {
        NvsaModuleOp {
            name: "nvsa".into(),
            scale_factor: 1.0,
            architecture: "test".into(),
            num_heads: 32,
            num_kv_heads: 1,
            head_dim: 256,
            index_n_heads: 4,
            index_kv_heads: 1,
            index_head_dim: 128,
            index_topk: 2048,
            kv_cache_dtype: KvCacheQuantMode::Nvfp4,
            fmha_quant_mode: FmhaQuantMode::Bfloat16,
            verify_width: 1,
            sparse_kv_offload: false,
            sparse_kv_miss_rate: 0.0,
            sparse_kv_fetch_overlap: 0.0,
        }
    }

    #[test]
    fn nvfp4_kv_bytes_and_sparse_cliff() {
        let op = op();
        let spec = energy_test_spec();
        // Two 256-element vectors, 9/16 bytes per element including scales.
        assert_eq!(op.kv_bytes(), 288.0);
        let dense = op.core_sol_ms(&spec, false, 1.0, 2048.0, 0.0).unwrap();
        let sparse = op.core_sol_ms(&spec, false, 1.0, 2049.0, 0.0).unwrap();
        assert!(sparse > dense);
    }

    #[test]
    fn offload_prices_misses_and_requires_pcie() {
        let mut op = op();
        op.sparse_kv_offload = true;
        op.sparse_kv_miss_rate = 0.25;
        op.sparse_kv_fetch_overlap = 0.5;
        let mut spec = energy_test_spec();
        spec.node.pcie_bw = Some(1e9);
        // One request: 512 fetched KV tokens and one stored token, 288 B each.
        let expected = 513.0 * 288.0 / 1e9 * 1000.0 * 0.5;
        assert!((op.offload_ms(&spec, false, 1.0, 2049.0, 0.0).unwrap() - expected).abs() < 1e-15);
        spec.node.pcie_bw = None;
        assert!(matches!(
            op.offload_ms(&spec, false, 1.0, 2049.0, 0.0),
            Err(AicError::InvalidEngineConfig(_))
        ));
    }

    #[test]
    fn context_sol_is_continuous_at_topk_boundary() {
        let op = op();
        let spec = energy_test_spec();
        let at_topk = op.core_sol_ms(&spec, true, 1.0, 2048.0, 0.0).unwrap();
        let past_topk = op.core_sol_ms(&spec, true, 1.0, 2049.0, 0.0).unwrap();
        // Crossing seq = index_topk + 1 adds one capped query and index scoring
        // rather than doubling all 2048 prior causal queries' attention FLOPs.
        assert!(past_topk > at_topk);
        assert!(
            past_topk < at_topk * 1.15,
            "at_topk={at_topk}, past_topk={past_topk}"
        );
    }

    #[test]
    fn offload_rejects_out_of_range_or_nonfinite_rates() {
        let mut spec = energy_test_spec();
        spec.node.pcie_bw = Some(1e9);
        for (miss, overlap) in [
            (-0.1, 0.0),
            (1.1, 0.0),
            (f64::NAN, 0.0),
            (0.5, f64::INFINITY),
        ] {
            let mut op = op();
            op.sparse_kv_offload = true;
            op.sparse_kv_miss_rate = miss;
            op.sparse_kv_fetch_overlap = overlap;
            assert!(matches!(
                op.offload_ms(&spec, false, 1.0, 2049.0, 0.0),
                Err(AicError::InvalidEngineConfig(_))
            ));
        }
    }
}
