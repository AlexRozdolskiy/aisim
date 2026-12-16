// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Token embedding operator.
//!
//! Mirrors `aisim_core.sdk.operations.embedding`. Embedding latency is
//! a memory-bound per-token lookup: latency = `num_tokens * hidden *
//! dtype_memory / mem_bw` (only the rows that get touched are read, not
//! the whole table). The weight footprint is `vocab * hidden *
//! memory_factor`.

use crate::common::enums::GemmQuantMode;
use crate::common::error::AicError;
use crate::common::system_spec::SystemSpec;
use crate::operators::attention::query_mem_op;
use crate::operators::base::{PerformanceResult, SolComponents};
use crate::perf_database::PerfDatabase;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingOp {
    pub name: String,
    pub scale_factor: f64,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub quant_mode: GemmQuantMode,
    /// CP sequence-shard factor (Python's `_seq_split`, = `cp_size`): the
    /// per-rank token count is `ceil(num_tokens / seq_split)`. Defaults to 1.
    #[serde(default = "crate::operators::gemm::default_seq_split")]
    pub seq_split: u32,
}

impl EmbeddingOp {
    pub fn new(
        name: impl Into<String>,
        vocab_size: u32,
        hidden_size: u32,
        quant_mode: GemmQuantMode,
    ) -> Self {
        Self {
            name: name.into(),
            scale_factor: 1.0,
            vocab_size,
            hidden_size,
            quant_mode,
            seq_split: 1,
        }
    }

    /// Per-token embedding lookup: each token loads one row of size
    /// `hidden_size * dtype_memory` bytes.
    pub fn query(&self, db: &PerfDatabase, num_tokens: u32) -> Result<PerformanceResult, AicError> {
        let num_tokens = num_tokens.div_ceil(self.seq_split.max(1)); // CP: busiest rank
        let bytes =
            (num_tokens as f64) * (self.hidden_size as f64) * self.quant_mode.mapping().memory;
        Ok(query_mem_op(db, bytes).scaled(self.scale_factor))
    }

    pub fn weights_bytes(&self) -> f64 {
        (self.vocab_size as f64)
            * (self.hidden_size as f64)
            * self.quant_mode.mapping().memory
            * self.scale_factor
    }
}

/// Pinned-host embedding gather (e.g. host-offloaded PLE / n-gram tables).
///
/// The table resides in pinned host memory rather than GPU HBM, so it
/// contributes zero GPU resident weight bytes. Each token transfers
/// `hidden_size * dtype_memory` bytes across the host-to-device interconnect
/// (`node.pcie_bw`; missing or non-positive `pcie_bw` fails closed).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostEmbeddingOp {
    pub name: String,
    pub scale_factor: f64,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub quant_mode: GemmQuantMode,
    /// CP sequence-shard factor; defaults to 1.
    #[serde(default = "crate::operators::gemm::default_seq_split")]
    pub seq_split: u32,
}

impl HostEmbeddingOp {
    pub fn new(
        name: impl Into<String>,
        vocab_size: u32,
        hidden_size: u32,
        quant_mode: GemmQuantMode,
    ) -> Self {
        Self {
            name: name.into(),
            scale_factor: 1.0,
            vocab_size,
            hidden_size,
            quant_mode,
            seq_split: 1,
        }
    }

    pub(crate) fn host_bw(spec: &SystemSpec) -> Result<f64, AicError> {
        spec.node
            .pcie_bw
            .filter(|bw| bw.is_finite() && *bw > 0.0)
            .ok_or_else(|| {
                AicError::InvalidEngineConfig(
                    "HostEmbeddingOp requires positive finite node.pcie_bw in system spec".into(),
                )
            })
    }

    pub(crate) fn sol_ms(&self, spec: &SystemSpec, tokens: f64) -> Result<f64, AicError> {
        let bytes = tokens * (self.hidden_size as f64) * self.quant_mode.mapping().memory;
        Ok(bytes / Self::host_bw(spec)? * 1000.0 * self.scale_factor)
    }

    pub fn query(&self, db: &PerfDatabase, num_tokens: u32) -> Result<PerformanceResult, AicError> {
        let num_tokens = num_tokens.div_ceil(self.seq_split.max(1));
        let bytes =
            (num_tokens as f64) * (self.hidden_size as f64) * self.quant_mode.mapping().memory;
        let bw = Self::host_bw(&db.system_spec)?;
        // Priced as SOL across modes until calibrated host-link data exists.
        let result = PerformanceResult::sol(SolComponents::new(0.0, bytes / bw * 1000.0));
        Ok(result.scaled(self.scale_factor))
    }

    /// Host-resident table occupies zero GPU HBM weight bytes.
    pub fn weights_bytes(&self) -> f64 {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operators::base::Source;
    use crate::perf_database::PerfDatabase;

    #[test]
    fn host_embedding_has_zero_gpu_weights_and_prices_over_host_bw() {
        let db = PerfDatabase::load_resolved(
            &crate::test_systems::path(""),
            "gb300",
            "trtllm",
            "estimate",
            false,
            false,
            true,
        )
        .expect("load gb300 estimate db");
        let op = HostEmbeddingOp::new("ple_host_embed", 20_000_000, 2560, GemmQuantMode::Fp8Static);
        assert_eq!(op.weights_bytes(), 0.0);

        // Hand-derived oracle for GB300 (pcie_bw = 64e9 B/s, FP8 = 1 B/elem):
        // 1024 tokens * 2560 hidden * 1 B / 64e9 B/s * 1000 ms/s = 0.04096 ms.
        let sol_db = db.sol_full_view();
        let sol = op.query(&sol_db, 1024).unwrap();
        assert_eq!(sol.source, Source::Sol);
        assert!((sol.latency_ms - 0.04096).abs() < 1e-12);

        // Non-SOL modes also report Source::Sol (no HBM-coefficient proxy).
        let non_sol = op.query(&db, 1024).unwrap();
        assert_eq!(non_sol.source, Source::Sol);
        assert!((non_sol.latency_ms - 0.04096).abs() < 1e-12);
    }

    #[test]
    fn host_embedding_rejects_missing_or_invalid_pcie_bw() {
        let db = PerfDatabase::load_resolved(
            &crate::test_systems::path(""),
            "gb300",
            "trtllm",
            "estimate",
            false,
            false,
            true,
        )
        .expect("load gb300 estimate db");
        let op = HostEmbeddingOp::new("ple_host_embed", 20_000_000, 2560, GemmQuantMode::Fp8Static);
        let mut spec = db.system_spec.clone();
        for bad in [None, Some(0.0), Some(-1.0), Some(f64::NAN)] {
            spec.node.pcie_bw = bad;
            assert!(matches!(
                HostEmbeddingOp::host_bw(&spec),
                Err(AicError::InvalidEngineConfig(_))
            ));
            assert!(matches!(
                op.sol_ms(&spec, 1024.0),
                Err(AicError::InvalidEngineConfig(_))
            ));
        }
    }
}
