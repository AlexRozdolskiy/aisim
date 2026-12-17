// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Qwen3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`) module operators.
//!
//! Paths written `aisim-data-internal:evidence/...` are in the internal dataset
//! `ai-dynamo/aisim-data-internal` at revision `e3c3f8a68a02c4ff1ff64057063645151faad1d9`;
//! they hold the derivations and scripts behind this file's measured constants.
//!
//! Three model-specific boundaries, priced from measured SGLang tables:
//!
//! - [`Qwen38QsaOp`]: one full-attention layer's `self_attention` call —
//!   fused QKV(+gate) projection, Q/K norm and partial RoPE, the QSA indexer
//!   (replicated Q/K projection, compressed-key update, block top-k), sparse
//!   GQA attention over the selected tokens, sigmoid output gate and `o_proj`.
//!   The TP all-reduce is excluded (`o_proj` uses `reduce_results=False`; the
//!   layer boundary reduces). Rows: `qwen38_module_perf` component `qsa`,
//!   plus the optional `qsa_indexer` rows of the decode score kernel, which
//!   price a batch's longest request past the kernel's CTA switch at the
//!   verify width they were measured at (MTP `nextn` 3).
//! - [`Qwen38PleOp`]: the PLE layer's forward on already gathered n-gram rows
//!   (key/value projections, grouped norms, gate, dilated short convolution).
//!   The host-to-device gather of offloaded rows is prefetched on a side
//!   stream during the previous layer and is not priced here. Rows:
//!   `qwen38_module_perf` component `ple`.
//! - [`Qwen38HcOp`]: one `GatedResidual` hyper-connection read (`mix`) or
//!   write (`combine`), fused with the next norm when serving fuses it. Rows:
//!   `mhc_module_perf` tagged with this architecture.
//! - [`Qwen38PrefillHostOp`]: the host time of one prefill forward's eager
//!   launches, a floor the engine combines with the forward's GPU time
//!   (measured constants per prefill CUDA-graph backend, see the op).
//! - [`Qwen38MtpIterationOp`]: the GPU work an MTP decode iteration runs
//!   between its forwards' timers (sampling, the GDN state commit, other eager
//!   kernels) and its host idle, once per iteration and in no forward pass
//!   (measured constants per `nextn`, system and TP/EP size, see the op).
//!
//! Execution boundaries follow sgl-project/sglang v0.5.23
//! (297e54fd105e974cdf401e5b4d20253a22c16f90, Apache-2.0):
//! `python/sglang/srt/models/qwen4_exp.py`, `srt/layers/hyperconnection.py`,
//! `srt/layers/attention/qsa/`. The analytical formulas below are payload and
//! roofline bounds used as SOL and as interpolation anchors; they are not
//! kernel predictions.

use serde::{Deserialize, Serialize};

use crate::common::enums::{
    DatabaseMode, GemmQuantMode, KvCacheQuantMode, PrefillCudaGraphBackend,
};
use crate::common::error::AicError;
use crate::common::system_spec::{SystemSpec, quant_tc_flops};
use crate::operators::attention::query_mem_op;
use crate::operators::base::{PerformanceResult, SolComponents, Source};
use crate::operators::gemm::GemmOp;
use crate::operators::op::RuntimeContext;
use crate::perf_database::PerfDatabase;
use crate::perf_database::state_space::GdnVerifyLane;

/// `architecture` value of Qwen3.8-Flash-Next rows in shared tables.
pub const ARCHITECTURE: &str = "Qwen4ExpForConditionalGeneration";

/// Valid QSA indexer score precisions (`--qsa-indexer-dtype`).
const INDEXER_DTYPES: [&str; 2] = ["bfloat16", "fp8_e4m3"];
/// Valid HC call sites.
pub const HC_ROLES: [&str; 4] = ["mix", "combine", "mix_prenormed", "combine_and_normalize"];
/// Valid PLE n-gram table placements (`--ple-offload-embedding`,
/// `--ple-offload-backend`).
pub const PLE_PLACEMENTS: [&str; 3] = ["resident", "pinned", "file"];
/// Valid PLE n-gram table dtypes.
const PLE_TABLE_DTYPES: [&str; 2] = ["bfloat16", "float8_e4m3fn"];

fn leaf(spec: &SystemSpec, flops: f64, bytes: f64, rate: f64) -> PerformanceResult {
    PerformanceResult::sol(SolComponents::new(
        flops / rate * 1e3,
        bytes / spec.gpu.mem_bw * 1e3,
    ))
}

fn bf16_rate(spec: &SystemSpec) -> Result<f64, AicError> {
    quant_tc_flops(spec, GemmQuantMode::Bfloat16.mapping())
}

fn config_error(message: impl Into<String>) -> AicError {
    AicError::ModelConfig(format!("Qwen3.8-Flash-Next: {}", message.into()))
}

/// SILICON reports a missing measurement; HYBRID answers with the analytical
/// result (tagged SOL); EMPIRICAL has no qualified anchor for these modules.
fn miss(
    db: &PerfDatabase,
    component: &str,
    analytical: PerformanceResult,
) -> Result<PerformanceResult, AicError> {
    match db.database_mode {
        DatabaseMode::Hybrid => Ok(analytical),
        DatabaseMode::Empirical => Err(AicError::EmpiricalNotImplemented(format!(
            "Qwen3.8-Flash-Next {component} has no empirical transfer; collect its measured rows"
        ))),
        _ => Err(AicError::PerfDatabase(format!(
            "Qwen3.8-Flash-Next {component} has no measured rows for this geometry at {}",
            db.data_root.display()
        ))),
    }
}

/// A term measured over ordered, disjoint ranges of running requests `r`, each
/// `(lo, hi, base, per)`: `base + per * r` inside `lo..=hi`; between two ranges, the
/// straight line between their values at the nearer ends (interpolated); below the
/// first or above the last range, that range's line (`extrapolate`) or its value at
/// its nearer end (held). `None` without a range.
fn ranged(
    ranges: impl Iterator<Item = (u32, u32, f64, f64)> + Clone,
    r: f64,
    extrapolate: bool,
) -> Option<f64> {
    let line = |(_, _, base, per): (u32, u32, f64, f64), r: f64| base + per * r;
    let below = ranges.clone().filter(|&(lo, ..)| f64::from(lo) <= r).last();
    let above = ranges.clone().find(|&(_, hi, ..)| f64::from(hi) >= r);
    Some(match (below, above) {
        (Some(lower), Some(upper)) if (lower.0, lower.1) == (upper.0, upper.1) => line(lower, r),
        (Some(lower), Some(upper)) => {
            let (x0, x1) = (f64::from(lower.1), f64::from(upper.0));
            let (y0, y1) = (line(lower, x0), line(upper, x1));
            y0 + (y1 - y0) * (r - x0) / (x1 - x0)
        }
        (Some(last), None) => line(last, if extrapolate { r } else { f64::from(last.1) }),
        (None, Some(first)) => line(first, if extrapolate { r } else { f64::from(first.0) }),
        (None, None) => return None,
    })
}

/// One MTP iteration part at `requests` running requests over its ranges `(lo, hi,
/// base, per)` ([`ranged`], extrapolated outside them); a kernel part is held at 0
/// or more.
fn iteration_part_us(
    ranges: impl Iterator<Item = (u32, u32, f64, f64)> + Clone,
    requests: f64,
    kernel: bool,
) -> Option<f64> {
    let us = ranged(ranges, requests, true)?;
    Some(if kernel { us.max(0.0) } else { us })
}

/// One QSA (sparse attention with an indexer) full-attention layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen38QsaOp {
    pub name: String,
    /// Number of identical QSA layers this op stands for.
    pub scale_factor: f64,
    pub is_context: bool,
    /// `target` (a model layer) or `mtp_draft` (the MTP head's decode, which
    /// reuses the target's top-k and skips the indexer).
    pub role: String,
    pub tp_size: u32,
    pub hidden_size: u32,
    /// Global attention heads; local heads are `num_heads / tp_size`.
    pub num_heads: u32,
    /// Global KV heads; replicated when `tp_size` exceeds them.
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub indexer_n_heads: u32,
    pub indexer_head_dim: u32,
    /// Selected tokens per query (`indexer_budget`).
    pub indexer_budget: u32,
    /// Tokens pooled into one compressed indexer key.
    pub indexer_compress_ratio: u32,
    pub kv_cache_dtype: KvCacheQuantMode,
    pub indexer_dtype: String,
    pub projection_quant_mode: GemmQuantMode,
    /// The MTP `nextn` of an `mtp_draft` decode, whose draft graph runs `nextn - 1`
    /// decodes: it selects the measured draft QSA cell of that depth
    /// ([`DRAFT_QSA_ATTENTION_NEXTN2_US`]). Tail-appended in the unreleased schema
    /// 32; `None` (the target role, or an op serialized without it) reads the
    /// `nextn` 3 cells, as every depth did before.
    #[serde(default)]
    pub draft_nextn: Option<u32>,
}

impl Qwen38QsaOp {
    pub fn validate(&self) -> Result<(), AicError> {
        if !matches!(self.role.as_str(), "target" | "mtp_draft")
            || (self.role == "mtp_draft" && self.is_context)
        {
            return Err(config_error(format!(
                "QSA role {:?} is not a valid phase/role pair",
                self.role
            )));
        }
        if self.tp_size == 0
            || self.hidden_size == 0
            || self.head_dim == 0
            || self.num_kv_heads == 0
            || self.num_heads == 0
            || !self.num_heads.is_multiple_of(self.tp_size)
            || self.indexer_n_heads == 0
            || self.indexer_head_dim == 0
            || self.indexer_compress_ratio == 0
            || self.indexer_budget == 0
            || !self
                .indexer_budget
                .is_multiple_of(self.indexer_compress_ratio)
        {
            return Err(config_error("invalid QSA geometry or tensor-parallel size"));
        }
        if !INDEXER_DTYPES.contains(&self.indexer_dtype.as_str()) {
            return Err(config_error(format!(
                "QSA indexer dtype {:?} is not one of {INDEXER_DTYPES:?}",
                self.indexer_dtype
            )));
        }
        if !matches!(
            self.kv_cache_dtype,
            KvCacheQuantMode::Bfloat16 | KvCacheQuantMode::Fp8
        ) {
            return Err(config_error("QSA KV cache must be BF16 or FP8"));
        }
        if self.projection_quant_mode != GemmQuantMode::Bfloat16 {
            return Err(config_error(
                "QSA projections are BF16 in every supported checkpoint",
            ));
        }
        Ok(())
    }

    fn local_heads(&self) -> (f64, f64) {
        let tp = f64::from(self.tp_size);
        let q = f64::from(self.num_heads) / tp;
        let kv = (f64::from(self.num_kv_heads) / tp).ceil().max(1.0);
        (q, kv)
    }

    /// Projection widths per token: fused QKV with the output gate
    /// (`2*q + 2*kv` head slices), `o_proj` and the replicated indexer Q/K.
    fn projection_values(&self) -> (f64, f64, f64) {
        let (q, kv) = self.local_heads();
        let hd = f64::from(self.head_dim);
        let qkv = (2.0 * q + 2.0 * kv) * hd;
        let out = q * hd;
        // indexer_kv_heads is 1 in every QSA profile (qsa/config.py).
        let index = (f64::from(self.indexer_n_heads) + 1.0) * f64::from(self.indexer_head_dim);
        (qkv, out, index)
    }

    /// Resident per-rank weights of one layer times `scale_factor`.
    pub fn weight_bytes(&self) -> f64 {
        let h = f64::from(self.hidden_size);
        let (qkv, out, index) = self.projection_values();
        let index_weights = if self.role == "mtp_draft" { 0.0 } else { index };
        h * (qkv + out + index_weights)
            * self.projection_quant_mode.mapping().memory
            * self.scale_factor
    }

    /// Per-request cached bytes per token in one layer: full K/V plus the
    /// compressed BF16 (or FP8) indexer key every `indexer_compress_ratio`.
    pub fn kv_bytes_per_token(&self) -> f64 {
        let (_, kv) = self.local_heads();
        let full = 2.0 * kv * f64::from(self.head_dim) * self.kv_cache_dtype.mapping().memory;
        let index_bytes = if self.indexer_dtype == "fp8_e4m3" {
            1.0
        } else {
            2.0
        };
        full + f64::from(self.indexer_head_dim) * index_bytes
            / f64::from(self.indexer_compress_ratio)
    }

    /// Roofline of one layer: `batch` requests, each with `prefix` cached
    /// tokens and `x` new tokens (context) or an absolute KV length `x`
    /// with one new token (decode).
    pub fn sol(
        &self,
        spec: &SystemSpec,
        batch: f64,
        prefix: f64,
        x: f64,
    ) -> Result<PerformanceResult, AicError> {
        self.validate()?;
        if batch <= 0.0 || x <= 0.0 {
            return Ok(PerformanceResult::sol(SolComponents::new(0.0, 0.0)));
        }
        let (q, kv) = self.local_heads();
        let h = f64::from(self.hidden_size);
        let hd = f64::from(self.head_dim);
        let ratio = f64::from(self.indexer_compress_ratio);
        let budget = f64::from(self.indexer_budget);
        let index_heads = f64::from(self.indexer_n_heads);
        let index_dim = f64::from(self.indexer_head_dim);
        let draft = self.role == "mtp_draft";
        // (new tokens per request, key positions summed over its queries,
        // selected positions summed over its queries, keys read once)
        let (new_tokens, positions, selected, keys) = if self.is_context {
            // Query i (1-based) sees prefix + i positions.
            let positions = x * prefix + x * (x + 1.0) / 2.0;
            let selected = if prefix + x <= budget {
                positions
            } else if prefix >= budget {
                x * budget
            } else {
                let under = budget - prefix;
                under * prefix + under * (under + 1.0) / 2.0 + (x - under) * budget
            };
            (x, positions, selected, prefix + x)
        } else {
            (1.0, x, x.min(budget), x)
        };
        let tokens = batch * new_tokens;
        let (qkv, out, index) = self.projection_values();
        let index_proj = if draft { 0.0 } else { index };
        let projection_flops = 2.0 * tokens * h * (qkv + out + index_proj);
        let attention_flops = 4.0 * batch * selected * q * hd;
        let indexer_flops = if draft {
            0.0
        } else {
            2.0 * batch * positions / ratio * index_heads * index_dim
        };
        let rate = bf16_rate(spec)?;
        let kv_bytes = self.kv_cache_dtype.mapping().memory;
        let index_bytes = if self.indexer_dtype == "fp8_e4m3" {
            1.0
        } else {
            2.0
        };
        let weights = self.weight_bytes() / self.scale_factor.max(f64::EPSILON);
        let selected_keys = if self.is_context {
            keys.min(budget.max(x))
        } else {
            keys.min(budget)
        };
        let traffic = weights
            + tokens * (h + qkv + out) * 2.0
            + batch * selected_keys * 2.0 * kv * hd * kv_bytes
            + if draft {
                0.0
            } else {
                batch * keys / ratio * index_dim * index_bytes
            };
        Ok(leaf(
            spec,
            projection_flops + attention_flops + indexer_flops,
            traffic,
            rate,
        ))
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        ctx: &RuntimeContext,
    ) -> Result<PerformanceResult, AicError> {
        // Context: per-request new tokens over a cached prefix. Decode: the
        // absolute per-request KV length with prefix 0.
        let prefix = if self.is_context { ctx.prefix } else { 0 };
        let (batch, x) = (ctx.batch_size, ctx.s);
        let spec = &db.system_spec;
        let analytical = self
            .sol(spec, f64::from(batch), f64::from(prefix), f64::from(x))?
            .scaled(self.scale_factor);
        if matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull) {
            return Ok(analytical);
        }
        if batch == 0 || x == 0 {
            return Ok(PerformanceResult::zero());
        }
        if let Some(attention_ms) = self.draft_attention_ms(db, batch) {
            // The MTP draft decode's QSA: the projection GEMMs from the GEMM table
            // plus a measured per-SKU op constant for the rest of the call.
            let (qkv, out, _) = self.projection_values();
            let gemm = |label: &str, n: f64, k: f64| {
                GemmOp::new(
                    format!("{}.{label}", self.name),
                    n as u32,
                    k as u32,
                    self.projection_quant_mode,
                )
                .query(db, batch, None)
                .map(|r| r.latency_ms)
            };
            let h = f64::from(self.hidden_size);
            let latency = gemm("qkv_proj", qkv, h)? + gemm("o_proj", h, out)? + attention_ms;
            return Ok(PerformanceResult::new(
                latency * self.scale_factor,
                Source::Estimated,
            ));
        }
        // Only the target decode runs the indexer's score kernel, whose CTAs
        // per query row change at the switch. That includes the MTP draft
        // extend (role `target`): in SGLang v0.5.23 only draft decode steps
        // reuse a captured selection (`qwen4_exp.py`
        // `should_reuse_mtp_sparse_indices`); the draft extend runs the indexer
        // on its decode path (`qsa_indexer.py` `select_decode_tokens`).
        let switch = if self.is_context || self.role != "target" {
            None
        } else {
            indexer_cta_switch_rows(&db.system)
        };
        let rows_at = |rows: u32, kv: u32| {
            db.qwen38
                .query_qsa(self, rows, prefix, kv, switch, &|b, p, w| {
                    Ok(self.sol(spec, b, p, w)?.latency_ms)
                })
        };
        let measured = rows_at(batch, x)?;
        // Past the switch on a deployment of [`LONGEST_REQUEST_FROM_QSA_ROWS`]
        // the longest request adds what the rows at the switch grow by from
        // the batch's mean KV length to its longest: a derivation, reported as
        // estimated.
        let derived = match switch {
            Some(switch)
                if batch >= switch
                    && ctx.max_decode_kv > x
                    && self.derives_longest_request_from_qsa_rows(db) =>
            {
                match (rows_at(switch, ctx.max_decode_kv)?, rows_at(switch, x)?) {
                    (Some(longest), Some(mean)) => Some((longest - mean).max(0.0)),
                    _ => None,
                }
            }
            _ => None,
        };
        // Without a measured draft cell the MTP draft decode borrows the target
        // decode rows, read at the indexer budget: report it as estimated. Those
        // rows still hold the indexer stage the draft skips, so they price it high.
        let borrowed = db.qwen38.borrows_target_rows(self)?;
        let source = if borrowed || derived.is_some() {
            Source::Estimated
        } else {
            Source::Silicon
        };
        match measured {
            Some(latency) => {
                let longest = match derived {
                    Some(derived) => derived,
                    None => {
                        self.longest_request_indexer_ms(db, batch, x, ctx.max_decode_kv, switch)?
                    }
                };
                Ok(PerformanceResult::new(
                    (latency + longest) * self.scale_factor,
                    source,
                ))
            }
            None => miss(db, "QSA attention", analytical),
        }
    }

    /// What one request longer than the rest of a target decode batch adds
    /// to the indexer's score kernel past its CTA switch, per layer, in ms:
    ///
    /// `max(0, idx(R, L_rest, L_max) - idx(R, L_mean, L_mean))`,
    /// `L_rest = max(0, (n * L_mean - L_max) / (n - 1))`
    ///
    /// with `idx` the measured `qsa_indexer` rows, `R = rows` the query rows
    /// the QSA rows are read at (MTP verify: requests times `nextn + 1`),
    /// `L_mean = mean_kv` the batch's mean KV length (the `x` the QSA rows
    /// are read at), `L_max = longest_kv` its longest request's and `n` its
    /// requests. Past the switch the kernel's time follows the batch's
    /// longest request, not its mean (B300 serving traces). 0 below the
    /// switch (where the mean explains it), on a system without a known
    /// switch, without `qsa_indexer` rows for this key, and without
    /// per-request lengths (`longest_kv` 0). `switch` is the system's switch
    /// for a target decode op and `None` otherwise: MTP draft decodes skip
    /// the indexer.
    ///
    /// `L_rest` keeps the rows' layout at the batch's mean: the `qsa` rows at
    /// `L_mean` already price the batch's KV, and the long request's excess
    /// over the mean is taken from the other requests. Placing them at
    /// `L_mean` instead would price that excess twice. `idx` reads the
    /// triangular grid without holding a grid `L_short` above the query's
    /// `L_long` (`Qwen38ModuleTable::query_qsa_indexer`).
    ///
    /// Still approximate: the rows time one request's 4 rows at `L_long`
    /// with every other row at one `L_short`, so a spread of the other
    /// lengths, or several long requests, is priced as that layout; `n` is
    /// `R / 4`, the rows' 4 rows per request (MTP verify at `nextn` 3, the
    /// measured deployment), since the op sees only query rows. The engine
    /// passes `longest_kv` only at that verify width
    /// ([`indexer_term_measured_at`]); at another one, plain decode
    /// included, the term is 0. `idx` is
    /// piecewise linear between the grid points and holds outside them
    /// (37-39 rows read 40, more than 512 rows read 512, where the kernel
    /// switches to one CTA per row from `4 * SMs` rows).
    fn longest_request_indexer_ms(
        &self,
        db: &PerfDatabase,
        rows: u32,
        mean_kv: u32,
        longest_kv: u32,
        switch: Option<u32>,
    ) -> Result<f64, AicError> {
        let Some(switch) = switch.filter(|&switch| rows >= switch) else {
            return Ok(0.0);
        };
        if longest_kv <= mean_kv {
            return Ok(0.0);
        }
        // Past a switch of at least 33 rows: more than 8 requests.
        let requests = f64::from(rows) / f64::from(INDEXER_ROWS_PER_REQUEST);
        let (mean, longest) = (f64::from(mean_kv), f64::from(longest_kv));
        let rest = ((requests * mean - longest) / (requests - 1.0)).max(0.0);
        let idx = |short, long| {
            db.qwen38
                .query_qsa_indexer(self, rows, short, long, Some(switch))
        };
        let (Some(long), Some(uniform)) = (idx(rest, longest)?, idx(mean, mean)?) else {
            return Ok(0.0);
        };
        Ok((long - uniform).max(0.0))
    }

    /// Whether [`Self::query`] reads the longest request's KV length
    /// ([`RuntimeContext::max_decode_kv`]) on `db`: a target decode op on a
    /// system with a known indexer CTA switch whose key has `qsa_indexer`
    /// rows, or which derives the longest request's cost from its QSA rows
    /// ([`LONGEST_REQUEST_FROM_QSA_ROWS`]). A table that fails to load reads
    /// nothing here; its QSA query reports the failure. For the `qsa_indexer`
    /// rows the engine also requires the measured verify width
    /// ([`Self::reads_longest_decode_kv_at`]).
    pub fn reads_longest_decode_kv(&self, db: &PerfDatabase) -> bool {
        !self.is_context
            && self.role == "target"
            && indexer_cta_switch_rows(&db.system).is_some()
            && (db.qwen38.covers_qsa_indexer(self).unwrap_or(false)
                || self.derives_longest_request_from_qsa_rows(db))
    }

    /// [`Self::reads_longest_decode_kv`] at a decode's verify width (query
    /// rows per request): the `qsa_indexer` rows answer only the width they
    /// were measured at ([`indexer_term_measured_at`]); the derivation from
    /// the QSA rows ([`LONGEST_REQUEST_FROM_QSA_ROWS`]) is keyed by query rows
    /// and answers every width.
    pub(crate) fn reads_longest_decode_kv_at(&self, db: &PerfDatabase, verify_width: u32) -> bool {
        self.derives_longest_request_from_qsa_rows(db)
            || (indexer_term_measured_at(verify_width) && self.reads_longest_decode_kv(db))
    }

    /// Whether this op derives the longest request's cost past the indexer's
    /// CTA switch from its QSA rows: a target decode op on a system of
    /// [`LONGEST_REQUEST_FROM_QSA_ROWS`] whose key has no `qsa_indexer` rows
    /// (with them the measured longest-request term applies instead).
    fn derives_longest_request_from_qsa_rows(&self, db: &PerfDatabase) -> bool {
        !self.is_context
            && self.role == "target"
            && LONGEST_REQUEST_FROM_QSA_ROWS.contains(&db.system.as_str())
            && !db.qwen38.covers_qsa_indexer(self).unwrap_or(false)
    }
}

/// Systems that have no `qsa_indexer` rows and whose target decode QSA op,
/// from the indexer's CTA switch ([`indexer_cta_switch_rows`]), adds for the
/// batch's longest request, per layer, in ms:
///
/// `max(0, qsa(R_switch, L_max) - qsa(R_switch, L_mean))`
///
/// with `qsa` the op's QSA rows (`query_qsa`), `R_switch` the switch's query
/// rows, `L_mean` the batch's mean KV length (the `x` the rows are read at)
/// and `L_max` its longest request's. A derivation, not a measurement,
/// reported as estimated. Past the switch the score kernel's time follows the
/// longest request (B300 serving traces, see
/// [`Qwen38QsaOp::longest_request_indexer_ms`]), and the measured B300
/// `qsa_indexer` rows show the shape: one request at `L_long` adds the same
/// time from 40 to 512 query rows (`L_short` 131072, `L_long` 262144: 0.138,
/// 0.151, 0.147, 0.140 and 0.144 ms at 40, 48, 64, 96 and 128 rows). The QSA
/// rows time every request at one length, so their growth with the KV length
/// at the switch stands in for that request, and it is not scaled with the
/// batch's rows. B300 has the SM count of B200 (the same switch and CTA
/// layout), and the two systems' QSA rows agree within a few percent where
/// both are measured.
///
/// Approximations: the rows at `R_switch` are read past the switch at the
/// boundary utilization of the first measured row there (`query_qsa`), and
/// beyond the rows' longest measured KV length they follow the analytical
/// scaling; the growth also holds the sparse attention and projections, which
/// do not depend on the KV length above the indexer budget; the excess is
/// taken over `L_mean`, not over the other requests' mean as the measured
/// term does (`L_rest`), which prices it slightly low; several long requests
/// are priced as one.
///
/// - `b200_sxm`: decode-only stretches of one-hour AgentX runs of the
///   published SGLang image on single B200 GPUs (TP1, FP8 KV cache, HiCache)
///   and a hold ladder with short contexts on the same image. With long
///   contexts the step rises by 3.5 ms between 36 and 42 query rows (12 and
///   14 requests at `nextn` 2); with contexts under 12k tokens by 0.6 ms.
///   `aisim-data:audit/qwen38-sglang-b200/qwen38-sglang-decode-step-b200/` holds the steps
///   and the check of this term against them.
const LONGEST_REQUEST_FROM_QSA_ROWS: [&str; 1] = ["b200_sxm"];

/// Query rows per request in the `qsa_indexer` rows' layout: the long
/// request's rows at `L_long` (MTP verify at `nextn` 3).
const INDEXER_ROWS_PER_REQUEST: u32 = 4;

/// Whether the longest-request indexer term is measured at a decode's verify
/// width (query rows per request: `nextn + 1` under MTP, 1 for plain
/// decode). The `qsa_indexer` rows time one layout, 4 rows per request (MTP
/// verify at `nextn` 3); reading them at another width would extrapolate
/// that layout, so every other width, plain decode included, prices the
/// batch's mean KV length alone.
pub(crate) fn indexer_term_measured_at(verify_width: u32) -> bool {
    verify_width == INDEXER_ROWS_PER_REQUEST
}

/// SMs per GPU of the systems whose QSA indexer CTA switch is known. The
/// system specs carry no SM count, so it is listed here (H200 132, B200 and
/// B300 148, GB300 152 SMs).
const INDEXER_SWITCH_SMS: [(&str, u32); 4] = [
    ("h200_sxm", 132),
    ("b200_sxm", 148),
    ("b300_sxm", 148),
    ("gb300", 152),
];

/// Query rows from which the QSA indexer's decode score kernel runs 16
/// rather than 256 CTAs per row: `ceil(SMs / 4)`, 33 on H200, 37 on B200
/// and B300, 38 on GB300. SGLang v0.5.23 `qsa/mqa.py` `_decode_ctas_per_row`
/// takes the smallest of 1, 16 and 256 CTAs per row that reaches
/// `4 * SMs / rows`; the 16 -> 1 step (from `4 * SMs` rows) lies beyond the
/// measured grids. `None` on a system without a listed SM count.
pub(crate) fn indexer_cta_switch_rows(system: &str) -> Option<u32> {
    INDEXER_SWITCH_SMS
        .iter()
        .find(|(name, _)| *name == system)
        .map(|&(_, sms)| sms.div_ceil(4))
}

impl Qwen38QsaOp {
    /// The MTP draft decode's QSA call apart from its projection GEMMs, per
    /// layer, in ms: the sparse attention over the selection its draft extend
    /// captured, the K/V preparation and write, the Q/K norm with RoPE, the
    /// output gate and the draft graph's QSA metadata. `None` outside SGLang
    /// 0.5.23, for the target role, or without a measured cell. A decode at
    /// `draft_nextn` 2 reads its own ranges where they were measured
    /// ([`DRAFT_QSA_ATTENTION_NEXTN2_US`]: linear inside each, interpolated between
    /// two, held outside); every other decode reads the `nextn` 3 ranges of
    /// [`DRAFT_QSA_ATTENTION_US`] the same way (two draft decodes per graph, which
    /// share the graph's QSA metadata), at another `nextn` unmeasured.
    fn draft_attention_ms(&self, db: &PerfDatabase, batch: u32) -> Option<f64> {
        if self.role != "mtp_draft" || db.backend != "sglang" || db.version != "0.5.23" {
            return None;
        }
        let deployment =
            |&(system, tp, ..): &DraftQsaCell| system == db.system && tp == self.tp_size;
        if self.draft_nextn == Some(2) {
            let ranges = DRAFT_QSA_ATTENTION_NEXTN2_US
                .iter()
                .filter(move |cell| deployment(cell))
                .map(|&(_, _, lo, hi, base, per_row)| (lo, hi, base, per_row));
            if let Some(us) = ranged(ranges, f64::from(batch), false) {
                return Some(us / 1000.0);
            }
        }
        let ranges = DRAFT_QSA_ATTENTION_US
            .iter()
            .chain(DRAFT_QSA_ATTENTION_UNMEASURED.iter().map(|(cell, _)| cell))
            .filter(move |cell| deployment(cell))
            .map(|&(_, _, lo, hi, base, per_row)| (lo, hi, base, per_row));
        ranged(ranges, f64::from(batch), false).map(|us| us / 1000.0)
    }
}

/// Measured per-SKU op constant (nsys; the GB300 TP4/EP4 cell CUPTI), not a table
/// row: the MTP draft decode's QSA
/// call apart from its projection GEMMs, in us per decode and layer, as
/// `base + per_row * rows` (rows = requests in the draft decode). Measured as the
/// exclusive kernel time of the non-GEMM QSA kernels in the draft CUDA graph
/// (seed-42 AgentX nsys of SGLang v0.5.23 serving; two decodes per graph), fitted
/// linear in rows only inside each measured batch range: per system and TP, ordered
/// ranges, linear inside each, interpolated between two and held at the nearest end
/// outside them. GB300 TP1, GB300 TP4 and B300 TP4 cover a single batch
/// region. `(system, tp_size, rows_lo, rows_hi, base_us, per_row_us)`; jobs: B200 TP1
/// 3100201 + 3102470 (rows 3-9), GB300 TP1 2484192 (rows 2), B300 TP1 1744000 +
/// 1746959 (rows 9-12; rows 1-8 below), B300 TP4/EP4 1744469 (rows 1), H200 TP2/EP2 6671089 +
/// 6676519 (rows 7-14), H200 TP4/EP4 6727601 (rows 7-10), B200 TP2/EP1 3119225
/// (rows 2-4), GB300 TP4/EP4 2514194 (rows 1; an nsys-free CUPTI capture, see
/// [`MTP_GRAPH_US`]). The collector cannot
/// time this call on its own: it runs only inside the draft worker, on the
/// selection the draft extend captured. A system and TP without a cell reads the
/// target decode rows at the indexer budget instead. These cells are measured at
/// `nextn` 3; the `nextn` 2 cells are [`DRAFT_QSA_ATTENTION_NEXTN2_US`].
///
/// B300 TP1 at 1 row is nsys job 1807862 (point 447135, BF16 KV cache); at rows 2-8 a
/// CUPTI capture
/// through SGLang's torch-profiler window (job 1789062, point 447136, FP8 KV cache): the
/// least-squares line through its per-batch medians weighted by kept passes
/// (39.2-49.2 us per graph at 2-8 rows); it matches the nsys cell at 9 and 12 rows
/// (50.7 against 48.3, 59.6 against 59.4 us per graph).
/// `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph-by-batch/` holds the per-batch values and the
/// script that derives this row.
/// `(system, tp_size, rows_lo, rows_hi, base_us, per_row_us)`.
type DraftQsaCell = (&'static str, u32, u32, u32, f64, f64);

const DRAFT_QSA_ATTENTION_US: [DraftQsaCell; 10] = [
    ("b200_sxm", 1, 3, 9, 14.02, 1.268),
    ("b200_sxm", 2, 2, 4, 15.73, 0.192),
    // nsys job 1807862, 1 row; CUPTI capture (job 1789062), rows 2-8.
    ("b300_sxm", 1, 1, 1, 15.52, 0.0),
    ("b300_sxm", 1, 2, 8, 17.97, 0.827),
    ("b300_sxm", 1, 9, 12, 8.14, 1.809),
    ("b300_sxm", 4, 1, 1, 12.86, 0.0),
    ("gb300", 1, 2, 2, 16.47, 0.0),
    // nsys-free CUPTI capture (job 2514194), batch-1 passes.
    ("gb300", 4, 1, 1, 13.12, 0.0),
    ("h200_sxm", 2, 7, 14, 47.23, 1.035),
    ("h200_sxm", 4, 7, 10, 45.66, 1.194),
];

/// Draft QSA cells without a capture, each with its derivation label. None at
/// present: GB300 TP4/EP4 is measured (nsys-free CUPTI capture).
const DRAFT_QSA_ATTENTION_UNMEASURED: [(DraftQsaCell, &str); 0] = [];

/// The draft QSA ranges measured at `nextn` 2, read by a draft decode whose
/// `draft_nextn` is 2 (any other system or TP keeps its `nextn` 3 cell there): per
/// system and TP, ordered rows `(system, tp_size, rows_lo, rows_hi, base_us,
/// per_row_us)`, linear inside each range, interpolated between two ranges and held
/// at the nearest end outside them. At `nextn` 2 the draft graph runs one decode,
/// which carries the graph's QSA metadata alone. The non-GEMM QSA kernels of the
/// draft graph per decode, as for [`DRAFT_QSA_ATTENTION_US`], on CUPTI captures
/// through SGLang's torch-profiler window (the method of the GB300 TP4/EP4 cells, see
/// [`MTP_GRAPH_US`]) of the seed-42 AgentX workload:
///
/// - B200 TP1: job 3142950, point 447673, the least-squares line through the
///   per-batch medians weighted by kept passes, rows 1-22; the same line from an
///   nsys capture of the point (job 3144237, rows 14-22) lies within -5.1..+1.4 % of
///   it there;
/// - GB300 TP1 below: job 2545227, point 447619, the pass-weighted median over rows
///   10-12 (29.86 us), held below;
/// - GB300 TP1 above: job 2544362, point 447621, rows 36-72. 36 rows reads its
///   measured median (50.78 us), 37-72 rows the weighted line through the batches
///   above 36 (40-72 rows), which leaves out the 36-row point it overrides.
///
/// Every traced draft graph window lies within 5 % of the profiler-free FPM
/// DeviceTimer median at every batch with 10 or more steps in both.
/// `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-iteration-nextn2/` holds the per-batch medians and
/// the script that derives these rows.
const DRAFT_QSA_ATTENTION_NEXTN2_US: [DraftQsaCell; 4] = [
    ("b200_sxm", 1, 1, 22, 17.38, 1.003),
    ("gb300", 1, 10, 12, 29.86, 0.0),
    ("gb300", 1, 36, 36, 50.78, 0.0),
    ("gb300", 1, 37, 72, 39.61, 0.686),
];

/// The framework kernels and idle time of one replay of an MTP CUDA graph that no
/// module op covers: the draft extend's (capture of its QSA top-k rows for the
/// draft decodes, logits row gathers and softcap, copies), one replay of the draft
/// decode graph, which runs all `nextn - 1` draft decodes (their selection lookup
/// on the side stream, top-1 sampling, copies), or one replay of the target-verify
/// graph (graph `verify`). A measured per-SKU op constant (nsys; the GB300 TP4/EP4
/// MTP cells and the `nextn` 2 cells CUPTI): for SGLang 0.5.23 at `nextn` 3, and at
/// `nextn` 2 where [`MTP_GRAPH_NEXTN2_US`] has a cell, it prices the graph's
/// framework time and its idle gaps per replay; otherwise it falls back to
/// `fallback_kernels` at the system's memory-op constant. The model prices one
/// replay of each graph per decode iteration at every `nextn`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen38MtpGraphOp {
    pub name: String,
    /// `draft_extend`, `draft_decode` or `verify`.
    pub graph: String,
    pub tp_size: u32,
    pub nextn: u32,
    pub fallback_kernels: u32,
}

/// `(system, tp_size, draft_extend_us, draft_decode_us)`: per graph replay, the
/// exclusive time of the framework kernels (nsys family `other`) plus the idle
/// time inside the graph window, minus the model's own ops of that family (the
/// embedding, two pre-fusion norms and the shared merge at 3 us each, per
/// forward), as medians over the seed-42 nsys passes of SGLang v0.5.23 serving.
/// Exclusive time gives each instant to one kernel (critical stream first) and
/// idle is the rest of the window, so the parts are disjoint. Kernels inside a
/// MoE block (between its first and last MoE kernel: the TopK-path elementwise
/// kernels and sort on H200, the trtllm-gen activation on Blackwell) belong to the
/// MoE op, whose collector row times them, and are not counted here. TP>1 cells
/// use batch-1 passes where they exist (B300 TP4/EP4, rank skew under nsys
/// inflates the rest); B200 TP2/EP1 (rows 2-4), H200 TP2/EP2 and TP4/EP4 have
/// none and use all passes. Passes whose window
/// exceeds 1.5x the median of their batch are left out. Jobs as for
/// [`DRAFT_QSA_ATTENTION_US`]. Only the measured system and TP read a cell; a
/// cell in [`MTP_GRAPH_UNMEASURED`] is derived and labelled, and any other TP
/// counts its kernels (unmeasured).
///
/// GB300 TP4/EP4 is an nsys-free CUPTI capture (job 2514194): SGLang under nsys
/// hangs at the capture-range start on GB300, so SGLang's torch-profiler window
/// traced the graphs through CUPTI (Kineto) instead, with the same derivation on
/// its batch-1 passes (120 draft extends, 116 draft decode graphs; 80.43 and 123.33
/// us, draft QSA 13.12 us per decode). On GB300 TP1 (job 2513385 against the nsys
/// capture 2484192) the method reproduces the draft extend term at 1.011x, the
/// draft decode term at 1.064x and the draft QSA cell at 1.010x; it misses the
/// verify term (0.719x, the two tracers split kernel and idle time differently), so
/// the GB300 TP4 verify cell stays derived. The draft decode agreement comes from
/// offsetting errors (framework kernels +15.3 us, idle -10.6 us under CUPTI), and a
/// TP1 calibration cannot test waits that only occur at TP>1. The GB300 TP4 draft
/// decode term (123.3 us, against 69.3 derived) is framework-kernel time whose
/// mechanism is not isolated: its framework kernels take 132.7 us per pass against
/// 101.0 on B300 TP4/EP4 (nsys), although its FlashInfer RMSNorm kernel is shorter
/// (92.9 against 151.1 us). On the seed-7 pairs the measured cells move the draft
/// extend MAPE from 7.26 to 4.26 % and the draft phase from 5.52 to 5.86 % (bias
/// +5.65 %; `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph/cupti/whatif_seed7.txt`, and
/// `seed7/` there for the rescored build): the derived cells scored better on the
/// draft phase, and the measured cells are kept for the draft extend.
///
/// These cells are measured at `nextn` 3 (two decodes per draft decode graph); the
/// `nextn` 2 cells are [`MTP_GRAPH_NEXTN2_US`]. A deployment whose draft decode term
/// was measured by batch reads [`DRAFT_DECODE_GRAPH_BY_BATCH_US`] for it.
/// `(system, tp_size, draft_extend_us, draft_decode_us)`.
type MtpGraphCell = (&'static str, u32, f64, f64);

const MTP_GRAPH_US: [MtpGraphCell; 8] = [
    ("b200_sxm", 1, 67.7, 94.9),
    ("b200_sxm", 2, 64.1, 86.2),
    ("b300_sxm", 1, 78.2, 105.1),
    ("b300_sxm", 4, 85.5, 101.5),
    ("gb300", 1, 63.8, 72.9),
    // nsys-free CUPTI capture (job 2514194), batch-1 passes.
    ("gb300", 4, 80.4, 123.3),
    ("h200_sxm", 2, 92.7, 128.0),
    ("h200_sxm", 4, 99.8, 138.3),
];

/// Graph cells without a capture, `((system, tp_size, draft_extend_us,
/// draft_decode_us), label)`, derived from measured cells. None at present: GB300
/// TP4/EP4 is measured (nsys-free CUPTI capture).
const MTP_GRAPH_UNMEASURED: [(MtpGraphCell, &str); 0] = [];

/// `(system, tp_size, us)`: per replay of the MTP target-verify CUDA graph, the
/// exclusive time of the framework kernels no module op covers (nsys family
/// `other`) plus the idle time inside the graph window, minus the model's own ops of
/// that family in the verify forward (embedding, norms, about 150 us), as the
/// pass-weighted median over the seed-42 AgentX nsys passes of SGLang v0.5.23
/// serving; a measured per-SKU op constant (nsys), same method as [`MTP_GRAPH_US`]
/// (MoE-block kernels belong to the MoE op and are left out). Nearly flat in batch
/// within each cell: B200 TP1 277-291 us at rows 3-6 but 407-430 at rows 7-9 (those
/// passes all come from a quiesced capture; open), B200 TP2/EP1 283-297 (rows 2-4),
/// GB300 TP1 rows 2, B300 TP1 454-467 (rows 9-12), B300 TP4/EP4 rows 1, H200 TP2/EP2
/// 922-936 (rows 7-14), H200 TP4/EP4 985-1010 (rows 7-10). Jobs as for
/// [`DRAFT_QSA_ATTENTION_US`]. A deployment measured by batch reads
/// [`VERIFY_GRAPH_BY_BATCH_US`] instead of its cell.
const VERIFY_GRAPH_US: [(&str, u32, f64); 7] = [
    ("b200_sxm", 1, 291.3),
    ("b200_sxm", 2, 290.3),
    ("b300_sxm", 1, 453.8),
    ("b300_sxm", 4, 258.9),
    ("gb300", 1, 267.1),
    ("h200_sxm", 2, 926.9),
    ("h200_sxm", 4, 1008.2),
];

/// Verify-graph cells without a capture. GB300 TP4/EP4 takes the GB300 TP1 cell: the
/// B300 TP1-to-TP4 difference cannot be used, because its two cells were measured at
/// different batch sizes (rows 9-12 against rows 1), and its CUPTI capture (see
/// [`MTP_GRAPH_US`]) cannot price the verify term, which failed that method's GB300
/// TP1 calibration.
const VERIFY_GRAPH_UNMEASURED: [((&str, u32, f64), &str); 1] =
    [(("gb300", 4, 267.1), "unmeasured: GB300 TP1")];

/// One measured range of a `nextn` 3 graph term by batch, per replay: `(system,
/// tp_size, lo, hi, base_us, per_request_us)` over `lo..=hi` running requests.
type GraphBatchRange = (&'static str, u32, u32, u32, f64, f64);

/// The verify graph term at `nextn` 3 by batch, for the deployments whose term was
/// measured by batch: per system and TP, ordered ranges, flat inside each,
/// interpolated between two and held at the nearest end outside them. Such a
/// deployment reads these ranges instead of its [`VERIFY_GRAPH_US`] cell; the
/// derivation is the cell's, per batch with 10 or more kept passes.
///
/// - H200 TP4/EP4: nsys job 6814299 (point 447795, 1 request, 199 passes) and nsys job
///   6811043 (point 447796, 4 requests, 24 passes); at 5-10 requests the cell (6811043
///   measures 985-1001 us at 5-8 requests, 6727601 985-1010 at 7-10). The term steps up
///   by about 240 us of idle between 4 and 5 requests; no capture holds 2-3 requests,
///   which are interpolated.
/// - B200 TP1: the cell's nsys captures per batch (3, 4 and 6 requests) and the
///   pass-weighted median over 7-9 requests (430.2 us; those passes come from the
///   quiesced capture 3102470, 9 requests has 8 passes). Held below 3 requests: a CUPTI
///   capture (job 3122874) puts 1-2 requests within 1.2 us of 3.
/// - B300 TP1: at 1 request nsys job 1807862 (point 447135, 398 passes, BF16 KV cache); at
///   2-6 requests the cell's nsys level (9-12 requests) plus the step of a CUPTI capture
///   through SGLang's torch-profiler window (job 1789062, point 447136), CUPTI(requests)
///   minus its pass-weighted median over 9-12 requests (501.5 us): -76..-91 us; both FP8
///   KV cache. Only the step is used, because the two tracers split the verify graph's
///   kernel and idle time differently (see [`MTP_GRAPH_US`]). At 7-12 requests the cell
///   (CUPTI puts 7-8 requests at or above the 9-12 level). The lookup does not key on the
///   KV-cache dtype, so the 100 us between 1 and 2 requests mixes three causes it does
///   not separate: a real step, the CUPTI step's error, and the FP8 KV cache's
///   framework kernels (24 per verify at 9-12 requests, about 60 us: FP8 conversion and
///   elementwise kernels that the BF16 capture does not run).
///
/// `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph-by-batch/` holds the per-batch terms and the
/// script that derives these rows.
const VERIFY_GRAPH_BY_BATCH_US: [GraphBatchRange; 14] = [
    ("b200_sxm", 1, 3, 3, 277.4, 0.0),
    ("b200_sxm", 1, 4, 4, 290.8, 0.0),
    ("b200_sxm", 1, 6, 6, 291.3, 0.0),
    ("b200_sxm", 1, 7, 9, 430.2, 0.0),
    ("b300_sxm", 1, 1, 1, 263.3, 0.0),
    ("b300_sxm", 1, 2, 2, 362.9, 0.0),
    ("b300_sxm", 1, 3, 3, 367.2, 0.0),
    ("b300_sxm", 1, 4, 4, 375.9, 0.0),
    ("b300_sxm", 1, 5, 5, 365.2, 0.0),
    ("b300_sxm", 1, 6, 6, 377.4, 0.0),
    ("b300_sxm", 1, 7, 12, 453.8, 0.0),
    ("h200_sxm", 4, 1, 1, 708.9, 0.0),
    ("h200_sxm", 4, 4, 4, 766.8, 0.0),
    ("h200_sxm", 4, 5, 10, 1008.2, 0.0),
];

/// The draft decode graph term at `nextn` 3 by batch, read like
/// [`VERIFY_GRAPH_BY_BATCH_US`] instead of the deployment's [`MTP_GRAPH_US`] draft
/// decode cell. B300 TP1: at 1 request nsys job 1807862 (point 447135, BF16 KV cache);
/// at 2-8 requests the least-squares line through the per-batch terms of the CUPTI
/// capture 1789062 (point 447136, FP8 KV cache) weighted by kept passes, on the cell's
/// nsys level (FP8 KV cache): the cell plus CUPTI(requests) minus CUPTI's pass-weighted
/// median over 9-12 requests (114.8 us; residuals -1.7..+3.2 us), 83.1 us at 2 requests;
/// at 9-12 requests the cell (nsys). Its draft extend keeps the cell at every batch.
const DRAFT_DECODE_GRAPH_BY_BATCH_US: [GraphBatchRange; 3] = [
    ("b300_sxm", 1, 1, 1, 81.8, 0.0),
    ("b300_sxm", 1, 2, 8, 76.39, 3.339),
    ("b300_sxm", 1, 9, 12, 105.1, 0.0),
];

/// `(system, tp_size, note)`: the KV-cache dtypes of a deployment whose `nextn` 3
/// batch ranges ([`VERIFY_GRAPH_BY_BATCH_US`], [`DRAFT_DECODE_GRAPH_BY_BATCH_US`])
/// come from captures of different dtypes, which the lookup does not key on.
/// [`Qwen38MtpGraphOp::range_label`] appends the note to their ranges.
const NEXTN3_BATCH_RANGE_KV_NOTES: [(&str, u32, &str); 1] = [(
    "b300_sxm",
    1,
    "1 request from a BF16 KV cache, the others FP8",
)];

/// One measured range of the `nextn` 2 draft graph terms, per replay:
/// `(system, tp_size, lo, hi, draft_extend (base_us, per_request_us), draft_decode
/// (base_us, per_request_us))` over `lo..=hi` running requests.
type MtpGraphRange = (&'static str, u32, u32, u32, (f64, f64), (f64, f64));

/// The draft graph terms measured at `nextn` 2, where the draft decode graph runs one
/// decode: per system and TP, ordered ranges, linear inside each, interpolated
/// between two and held at the nearest end outside them. Per replay, the derivation
/// of [`MTP_GRAPH_US`] with the model's own ops of one draft decode (12 us) left out
/// of the draft decode graph, on CUPTI captures through SGLang's torch-profiler
/// window (the GB300 TP4/EP4 method) of SGLang v0.5.23 serving the AgentX workload at
/// seed 42 with `nextn` 2 (3 draft tokens), FP8 KV cache and HiCache. A flat term is
/// the pass-weighted median over the batches with 5 or more kept passes; a sloped one
/// the least-squares line through them weighted by kept passes.
///
/// - B200 TP1: job 3142950, point 447673 (concurrency 24, 932 draft passes at 1-22
///   requests), both flat (the nsys capture 3144237 gives 82.6 and 57.2 us at 14-22
///   requests);
/// - GB300 TP1 below: job 2545227, point 447619 (concurrency 36, 473 draft passes at
///   10-12 requests), both flat;
/// - GB300 TP1 above: job 2544362, point 447621 (concurrency 80, 424 draft passes at
///   36-72 requests): the draft extend flat (92.8-106.0 us per batch), the draft
///   decode graph a line (70.2-99.8 us per batch).
///
/// Each graph's traced window lies within 5 % of the profiler-free FPM DeviceTimer
/// median at every batch with 10 or more steps in both, except one B200 draft-extend
/// batch (2 requests, +5.6 %). Every other system and TP counts its framework kernels
/// at `nextn` 2, as before. `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-iteration-nextn2/` holds
/// the per-batch terms and the script that derives these rows.
const MTP_GRAPH_NEXTN2_US: [MtpGraphRange; 3] = [
    ("b200_sxm", 1, 1, 22, (85.3, 0.0), (54.7, 0.0)),
    ("gb300", 1, 10, 12, (86.7, 0.0), (52.6, 0.0)),
    ("gb300", 1, 36, 72, (104.9, 0.0), (38.99, 0.865)),
];

/// One measured range of the `nextn` 2 verify graph term, per replay: `(system,
/// tp_size, lo, hi, us, from_nextn3)` over `lo..=hi` running requests; `from_nextn3`
/// marks a range that reads the deployment's `nextn` 3 cell of [`VERIFY_GRAPH_US`]
/// (measured at 4 verify tokens per request).
type VerifyGraphRange = (&'static str, u32, u32, u32, f64, bool);

/// The verify graph term at `nextn` 2: per system and TP, ordered ranges, flat inside
/// each, interpolated between two and held at the nearest end outside them.
///
/// - B200 TP1: at 3-6 requests the `nextn` 3 nsys cell's value of [`VERIFY_GRAPH_US`]
///   (291.3 us, the pass-weighted median over 3-9 requests), measured at `nextn` 3 over
///   3-6 requests at 277-291 us per batch, which `nextn` 3 itself now prices by batch
///   ([`VERIFY_GRAPH_BY_BATCH_US`]: 277.4-291.3 us); at 14-22 requests nsys job 3144237 of point 447673, the pass-weighted
///   median over its 192 verify replays (491.0-498.5 us per batch), whose traced
///   window lies within -0.2..+3.0 % of the profiler-free FPM DeviceTimer median at
///   every batch with 10 or more steps in both. In between the term is interpolated:
///   its idle grows with the batch (the `nextn` 3 capture shows 407-430 us at 7-9
///   requests). The CUPTI capture of the point (job 3142950, 271.3 us) is not used:
///   CUPTI splits the verify graph's kernel and idle time differently from nsys.
/// - GB300 TP1: the `nextn` 3 cell (267.1 us, measured at 2 requests) at every batch,
///   likely under-priced. Its only `nextn` 2 evidence is CUPTI, 342.4 us at 10-12
///   requests (job 2545227) and 408.5 us at 36-72 (job 2544362), against 192.0 us at
///   `nextn` 3 and 2 requests under the same tracer, which reproduces the nsys verify
///   term at 0.719x (see [`MTP_GRAPH_US`]); no nsys capture prices it at `nextn` 2.
///
/// Every other deployment has no verify term at `nextn` 2, as before.
/// `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-iteration-nextn2/` holds the per-batch terms and
/// the script that derives these rows.
const VERIFY_GRAPH_NEXTN2_US: [VerifyGraphRange; 3] = [
    ("b200_sxm", 1, 3, 6, 291.3, true),
    ("b200_sxm", 1, 14, 22, 495.8, false),
    ("gb300", 1, 2, 2, 267.1, true),
];

/// Start of the note of a graph term at a `nextn` the deployment has no cell for,
/// followed by the source `nextn` ([`Qwen38MtpGraphOp::other_nextn_us`]).
pub const MTP_GRAPH_OTHER_NEXTN_LABEL: &str =
    "not measured at this nextn; derived from the deployment's term at nextn";

impl Qwen38MtpGraphOp {
    pub fn validate(&self) -> Result<(), AicError> {
        if !matches!(
            self.graph.as_str(),
            "draft_extend" | "draft_decode" | "verify"
        ) {
            return Err(config_error(format!(
                "MTP graph {:?} is not draft_extend, draft_decode or verify",
                self.graph
            )));
        }
        Ok(())
    }

    /// The measured time of one graph replay in us at `requests` running requests,
    /// when a cell of this `nextn` applies: the `nextn` 3 cells or batch ranges
    /// ([`VERIFY_GRAPH_BY_BATCH_US`], [`DRAFT_DECODE_GRAPH_BY_BATCH_US`]), or at
    /// `nextn` 2 the [`MTP_GRAPH_NEXTN2_US`] and [`VERIFY_GRAPH_NEXTN2_US`] ranges.
    fn measured_us(&self, db: &PerfDatabase, requests: f64) -> Option<f64> {
        if db.backend != "sglang" || db.version != "0.5.23" {
            return None;
        }
        self.own_us(db, requests)
            .or_else(|| self.other_nextn_us(db, requests).map(|(us, _)| us))
    }

    /// The term of one replay measured at this op's own `nextn`, if it has one.
    fn own_us(&self, db: &PerfDatabase, requests: f64) -> Option<f64> {
        match self.nextn {
            3 => self.nextn3_us(db, requests),
            2 => self.nextn2_us(db, requests),
            _ => None,
        }
    }

    /// The term of one replay at a `nextn` the deployment has no cell for, priced
    /// from its nearest measured `nextn` (`nextn` 2 below 3 where the deployment has
    /// `nextn` 2 ranges, else `nextn` 3), with that source `nextn`. Every depth
    /// replays each graph once per decode iteration, so the draft extend and the
    /// verify graph read the source term as it is; the draft decode graph runs
    /// `nextn - 1` draft decodes, so its term is scaled by `(nextn - 1) / (source -
    /// 1)`. A derivation, not a measurement ([`MTP_GRAPH_OTHER_NEXTN_LABEL`]): on
    /// B200 TP1, the one deployment measured at both depths, the rule prices the
    /// `nextn` 2 draft decode graph at 47.5 us from its `nextn` 3 cell against 54.7
    /// measured, and the `nextn` 3 graph at 109.4 us from `nextn` 2 against 94.9.
    fn other_nextn_us(&self, db: &PerfDatabase, requests: f64) -> Option<(f64, u32)> {
        if db.backend != "sglang" || db.version != "0.5.23" || self.nextn == 0 {
            return None;
        }
        let sources: [u32; 2] = if self.nextn < 3 { [2, 3] } else { [3, 2] };
        sources
            .into_iter()
            .filter(|&source| source != self.nextn)
            .find_map(|source| {
                let us = if source == 2 {
                    self.nextn2_us(db, requests)
                } else {
                    self.nextn3_us(db, requests)
                }?;
                let scale = if self.graph == "draft_decode" {
                    f64::from(self.nextn - 1) / f64::from(source - 1)
                } else {
                    1.0
                };
                Some((us * scale, source))
            })
    }

    /// The `nextn` whose cell prices this term when the deployment has none at its
    /// own `nextn` ([`Self::other_nextn_us`]); `None` with a cell of its own or
    /// without any.
    fn other_nextn_source(&self, db: &PerfDatabase) -> Option<u32> {
        if db.backend != "sglang" || db.version != "0.5.23" {
            return None;
        }
        // A deployment's ranges are held outside the measured requests, so whether a
        // term has a cell does not depend on the batch.
        if self.own_us(db, 1.0).is_some() {
            return None;
        }
        self.other_nextn_us(db, 1.0).map(|(_, source)| source)
    }

    /// The `nextn` 3 batch ranges of this graph on `db`, `(lo, hi, base, per)`,
    /// ordered; empty where the term is one cell.
    fn nextn3_ranges(&self, db: &PerfDatabase) -> Vec<(u32, u32, f64, f64)> {
        let table: &[GraphBatchRange] = match self.graph.as_str() {
            "verify" => &VERIFY_GRAPH_BY_BATCH_US,
            "draft_decode" => &DRAFT_DECODE_GRAPH_BY_BATCH_US,
            _ => &[],
        };
        table
            .iter()
            .filter(|cell| (cell.0, cell.1) == (db.system.as_str(), self.tp_size))
            .map(|&(_, _, lo, hi, base, per)| (lo, hi, base, per))
            .collect()
    }

    /// The `nextn` 3 term of one replay at `requests` running requests: its batch
    /// ranges where measured by batch, else its cell, flat in batch.
    fn nextn3_us(&self, db: &PerfDatabase, requests: f64) -> Option<f64> {
        let ranges = self.nextn3_ranges(db);
        if let Some(us) = ranged(ranges.iter().copied(), requests, false) {
            return Some(us);
        }
        if self.graph == "verify" {
            return VERIFY_GRAPH_US
                .iter()
                .chain(VERIFY_GRAPH_UNMEASURED.iter().map(|(cell, _)| cell))
                .find(|(system, tp, _)| *system == db.system && *tp == self.tp_size)
                .map(|&(_, _, us)| us);
        }
        MTP_GRAPH_US
            .iter()
            .chain(MTP_GRAPH_UNMEASURED.iter().map(|(cell, _)| cell))
            .find(|(system, tp, ..)| *system == db.system && *tp == self.tp_size)
            .map(|&(_, _, extend, decode)| {
                if self.graph == "draft_extend" {
                    extend
                } else {
                    decode
                }
            })
    }

    /// The `nextn` 2 ranges of this graph on `db`, `(lo, hi, base, per, from_nextn3)`,
    /// ordered; empty without a cell.
    fn nextn2_ranges(&self, db: &PerfDatabase) -> Vec<(u32, u32, f64, f64, bool)> {
        let deployment = (db.system.as_str(), self.tp_size);
        if self.graph == "verify" {
            return VERIFY_GRAPH_NEXTN2_US
                .iter()
                .filter(|cell| (cell.0, cell.1) == deployment)
                .map(|&(_, _, lo, hi, us, from_nextn3)| (lo, hi, us, 0.0, from_nextn3))
                .collect();
        }
        let extend = self.graph == "draft_extend";
        MTP_GRAPH_NEXTN2_US
            .iter()
            .filter(|cell| (cell.0, cell.1) == deployment)
            .map(|&(_, _, lo, hi, extend_line, decode_line)| {
                let (base, per) = if extend { extend_line } else { decode_line };
                (lo, hi, base, per, false)
            })
            .collect()
    }

    /// The `nextn` 2 ranges of one replay at `requests` running requests.
    fn nextn2_us(&self, db: &PerfDatabase, requests: f64) -> Option<f64> {
        let ranges = self.nextn2_ranges(db);
        ranged(
            ranges
                .iter()
                .map(|&(lo, hi, base, per, _)| (lo, hi, base, per)),
            requests,
            false,
        )
    }

    /// `measured at <a-b> requests; held elsewhere` (or, with several ranges,
    /// `measured at <a-b> and <c-d> requests; interpolated between them; held
    /// elsewhere`, more than two separated by commas) for a graph term that reads
    /// `nextn` 2 ranges, or `nextn` 3 batch ranges, on `db`, a `nextn` 2 range read
    /// from the `nextn` 3 cell marked `at nextn 3`, and `nextn` 3 ranges followed by
    /// the deployment's [`NEXTN3_BATCH_RANGE_KV_NOTES`] note; none otherwise and under
    /// SOL.
    pub fn range_label(&self, db: &PerfDatabase) -> Option<String> {
        if matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull)
            || db.backend != "sglang"
            || db.version != "0.5.23"
            || self.validate().is_err()
        {
            return None;
        }
        if let Some(source) = self.other_nextn_source(db) {
            let scaled = if self.graph == "draft_decode" {
                ", scaled by its draft decodes"
            } else {
                ""
            };
            return Some(format!("{MTP_GRAPH_OTHER_NEXTN_LABEL} {source}{scaled}"));
        }
        let ranges = match self.nextn {
            2 => self.nextn2_ranges(db),
            3 => self
                .nextn3_ranges(db)
                .into_iter()
                .map(|(lo, hi, base, per)| (lo, hi, base, per, false))
                .collect(),
            _ => return None,
        };
        if ranges.is_empty() {
            return None;
        }
        // `lo-hi` per range, the unit after the last range and after each range read
        // from nextn 3: `3-6 requests at nextn 3 and 14-22 requests`.
        let unit = |lo: u32, hi: u32| {
            if (lo, hi) == (1, 1) {
                "request"
            } else {
                "requests"
            }
        };
        let last = ranges.len() - 1;
        let spans = ranges
            .iter()
            .enumerate()
            .map(|(index, &(lo, hi, _, _, from_nextn3))| {
                let span = if lo == hi {
                    format!("{lo}")
                } else {
                    format!("{lo}-{hi}")
                };
                if from_nextn3 {
                    format!("{span} {} at nextn 3", unit(lo, hi))
                } else if index == last {
                    format!("{span} {}", unit(lo, hi))
                } else {
                    span
                }
            })
            .collect::<Vec<_>>();
        let between = if spans.len() > 1 {
            "; interpolated between them"
        } else {
            ""
        };
        let joined = match spans.split_last() {
            Some((last, rest)) if rest.len() > 1 => format!("{} and {last}", rest.join(", ")),
            _ => spans.join(" and "),
        };
        let kv_note = NEXTN3_BATCH_RANGE_KV_NOTES
            .iter()
            .find(|&&(system, tp, _)| {
                self.nextn == 3 && (system, tp) == (db.system.as_str(), self.tp_size)
            })
            .map(|&(_, _, note)| format!("; {note}"))
            .unwrap_or_default();
        Some(format!(
            "measured at {joined}{between}; held elsewhere{kv_note}"
        ))
    }

    /// One replay at a generation batch of `batch_size` verify tokens (the running
    /// requests times `nextn + 1`).
    pub fn query(&self, db: &PerfDatabase, batch_size: u32) -> Result<PerformanceResult, AicError> {
        self.validate()?;
        if matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull) {
            return Ok(PerformanceResult::new(0.0, Source::Empirical));
        }
        let requests = f64::from(batch_size) / (f64::from(self.nextn) + 1.0);
        if let Some(us) = self.measured_us(db, requests) {
            return Ok(PerformanceResult::new(us / 1000.0, Source::Estimated));
        }
        Ok(query_mem_op(db, 0.0).scaled(f64::from(self.fallback_kernels)))
    }
}

/// The part of a Qwen3.8 MTP decode iteration that lies inside its FPM wall but
/// outside every forward's DeviceTimer window: GPU work between the phase timers
/// and the GPU idle while the host launches it.
///
/// SGLang v0.5.23 times the three forwards of a speculative decode iteration
/// (draft decode graph, target verify, draft-extend graph) with DeviceTimer; the
/// iteration's FPM `wall_time` spans the first window's start to the last
/// window's end (`observability/forward_pass_metrics.py` `FpmTiming`), so it also
/// holds the eager work between the windows. `part` selects one kind of it, each
/// once per decode iteration (`iteration_*` operations, which belong to no forward
/// pass):
///
/// - `sampling`: the verify's speculative sampling (FlashInfer top-k/top-p
///   renorm, the tree speculative sampling of `speculative/eagle_utils.py`,
///   softmax, argmax);
/// - `state_commit`: the GDN state commit of the accepted tokens
///   (`layers/attention/hybrid_linear_attn_backend.py`: the ReplaySSM compact
///   commit, or the masked state and conv-window scatters of the FlashInfer and
///   Triton lanes);
/// - `other`: every other eager kernel there (index and copy kernels, the
///   accept-length bookkeeping, the TP broadcast, eager rows between the stages);
/// - `host_idle`: the GPU idle inside the wall, flat in batch.
///
/// The kernel parts are `fixed + per_request * requests`, a measured fixed part
/// and a measured per-request mean times the running requests (the generation
/// batch over `nextn + 1`), see `MTP_ITERATION_US`, each held at 0 or more (only a
/// negative fixed part, GB300 TP1 at `nextn` 2, reaches the bound). Batches outside a
/// cell's measured range are extrapolated linearly. A cell is keyed by `nextn`
/// (`MTP_ITERATION_TABLES`), system, TP/EP size, the GDN verify lane the deployment
/// resolves to and the GDN state dtype (`MTP_ITERATION_LANE`): the state commit is a
/// different kernel per lane, and the rest of the work outside the timers moves with
/// the lane too. SGLang 0.5.23 at `nextn` 3, and at `nextn` 2 for the cells measured
/// there, only; any other version, `nextn`, system, TP/EP size, verify lane or state
/// dtype has no term (0 ms, labelled not measured in the engine's pricing notes).
/// Under SOL the term is 0.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen38MtpIterationOp {
    pub name: String,
    /// `sampling`, `state_commit`, `other` or `host_idle`.
    pub part: String,
    pub tp_size: u32,
    pub moe_ep_size: u32,
    pub nextn: u32,
    /// The inputs of the deployment's GDN verify lane, as its GDN verify ops
    /// carry them. Tail-appended in the unreleased schema 34; an op serialized
    /// without them in JSON reads `None` and matches no cell (bincode is
    /// positional, so older schema-34 payloads must be rebuilt).
    #[serde(default)]
    pub gdn_verify_lane: Option<GdnVerifyLaneInputs>,
}

/// What the GDN verify lane of a deployment resolves from
/// (`StateSpaceTable::gdn_verify_lane`), copied from its GDN verify ops.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GdnVerifyLaneInputs {
    /// GDN state dtype (`mamba_ssm_dtype`).
    pub mamba_ssm_dtype: String,
    /// `linear_attention_decode_backend` (a verify op's `linear_attention_backend`).
    pub linear_attention_decode_backend: Option<String>,
    pub linear_attention_verify_backend: Option<String>,
    pub linear_attention_replayssm_spec: bool,
    pub linear_attention_prefill_backend: Option<String>,
    pub head_k_dim: u32,
    pub head_v_dim: u32,
}

/// The kinds of [`Qwen38MtpIterationOp::part`], kernel parts in the order of the
/// `(fixed_us, per_request_us)` pairs of `MTP_ITERATION_US`.
pub const MTP_ITERATION_PARTS: [&str; 4] = ["sampling", "state_commit", "other", "host_idle"];

/// One measured cell: `(system, tp_size, moe_ep_size, [sampling, state_commit,
/// other] as (fixed_us, per_request_us), host_idle_us, (lowest, highest) running
/// requests measured)`.
type MtpIterationCell = (&'static str, u32, u32, [(f64, f64); 3], f64, (u32, u32));

/// The served configuration of one cell: `((system, tp_size, moe_ep_size), GDN
/// verify lane, GDN state dtype)`.
type MtpIterationLane = ((&'static str, u32, u32), GdnVerifyLane, &'static str);

/// Per decode iteration of SGLang v0.5.23 serving at `nextn` 3 (AgentX workload,
/// seed 42), rank 0, from the kernels inside the FPM wall analogue (draft graph
/// start to draft-extend graph end) and outside the three DeviceTimer windows,
/// per running-request bucket with at least 5 iterations:
///
/// - each kernel part: the bucket MEANS of its summed kernel time (means, not
///   medians: the H200 TP2/EP2 ReplaySSM commit is bimodal, 20-25 % of its
///   iterations at 250-490 us). The per-request part is the median over the
///   buckets above the smallest of the slope from the smallest bucket's mean; the
///   fixed part is that mean minus its batch times the per-request part. A
///   negative slope (B300 TP4/EP4 `other`, -1.45 us over two buckets) is priced
///   flat at the median bucket mean. The parts do not overlap (summed kernel time
///   exceeds the kernel union by at most 0.2 us);
/// - `host_idle`: the median over buckets of the bucket median GPU idle. A bucket
///   is left out when its traced wall minus windows lies more than 5 % from the
///   profiler-free FPM `wall_time` minus device time at the same batch; a bucket
///   without an FPM batch of 50 or more steps to check against is kept (H200
///   TP2/EP2 at 14, H200 TP4/EP4 at 10, B200 TP1 at 8-9 requests). Keeping only
///   the checked buckets would give 145.6 us instead of 126.8 (H200 TP2/EP2),
///   119.9 instead of 111.0 (H200 TP4/EP4) and 127.6 instead of 128.4 (B200 TP1).
///   Medians: a few traced iterations hold multi-ms host stalls the FPM does not
///   show at that rate.
///
/// Against the profiler-free FPM (wall minus device time, median per batch, every
/// batch with 50 steps or more of the cells' AgentX captures served on the cell's
/// GDN verify lane and state dtype) the cells price -2.5..+5.0 % inside their
/// measured ranges except H200 TP2/EP2 (-1.2..+10.9 %, +10.9 % at batch 13), and
/// -6.0..+9.7 % outside them except H200 TP2/EP2 (+0.1..+18.8 %). H200 TP2/EP2's
/// FPM steps up by about 100 us between batches 6 and 7, so in its c8, c12 and
/// c16 captures the cell prices +10.4..+18.8 % (+50..+108 us per iteration) above
/// it at batches 1-6, where about 80 % of the c12 decode steps run, and +11.3 /
/// +10.5 % (+139 / +140 us) at batches 18 / 20. Its c1 capture (447793) serves on
/// the FlashInfer lane, another deployment, and is left out.
///
/// Captures (nsys unless noted): B200 TP1 jobs 3100201 / 3102470, B200 TP2/EP1
/// 3119225, B300 TP1 1744000 / 1746959, B300 TP4/EP4 1744001 / 1744469, GB300 TP1
/// 2513385 (CUPTI through the torch profiler), GB300 TP4/EP4 2514194 (CUPTI),
/// H200 TP2/EP2 6671089 / 6676519, H200 TP4/EP4 6727601. GB300 has one batch per
/// cell, so each GB300 row takes its per-request parts from the B300 row of the
/// same TP/EP size, labelled "per-request part from B300 (same SM103 kernels)"
/// (the same ReplaySSM commit and sampling kernels), and measures its fixed parts
/// at its batch; GB300 TP1 then prices +0.5..+9.7 % against its FPM at batches
/// 1-6. The GB300 TP4/EP4 CUPTI capture stalls the host (+940 us of idle per
/// iteration against its FPM), so its idle is the FPM median minus the traced
/// kernels.
///
/// B300 TP1 is measured at batches 9-12 only (nsys) and extrapolated elsewhere;
/// over batches 1-24 it prices -6.0..+3.7 % against its FPM. A CUPTI capture over
/// batches 2-29 (job 1789062) is not used: at batches 3-7 its kernels plus idle
/// lie +5..+9 % above the FPM (kernel time; the idle matches), outside the 5 %
/// closure rule fixed before the run. It also shows the sampling kernels step up
/// between batches 14 and 15 and between 16 and 17 (about +95 us each), a known
/// non-linearity the per-request part averages over.
///
/// `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-iteration/` holds the per-bucket tables, the
/// FPM comparison and `recompute.py`, which prints these rows (a unit test keeps
/// the two equal).
const MTP_ITERATION_US: [MtpIterationCell; 8] = [
    (
        "b200_sxm",
        1,
        1,
        [(278.0, 25.90), (17.3, 34.76), (53.9, 2.16)],
        128.4,
        (3, 9),
    ),
    (
        "b200_sxm",
        2,
        1,
        [(293.4, 23.91), (14.6, 18.28), (76.0, 1.21)],
        133.9,
        (2, 4),
    ),
    // Measured at 9-12 requests only (nsys); extrapolated elsewhere (within
    // -6.0..+3.7 % of its FPM wall minus device time at 1-24 requests).
    (
        "b300_sxm",
        1,
        1,
        [(178.3, 30.22), (18.2, 49.01), (45.8, 1.43)],
        107.0,
        (9, 12),
    ),
    (
        "b300_sxm",
        4,
        4,
        [(213.0, 28.89), (9.8, 12.99), (74.2, 0.00)],
        118.3,
        (1, 2),
    ),
    (
        "gb300",
        1,
        1,
        [(216.6, 30.22), (12.6, 49.01), (60.0, 1.43)],
        114.0,
        (2, 2),
    ),
    (
        "gb300",
        4,
        4,
        [(214.8, 28.89), (9.9, 12.99), (78.5, 0.00)],
        124.6,
        (1, 1),
    ),
    (
        "h200_sxm",
        2,
        2,
        [(283.1, 37.96), (9.7, 10.14), (58.1, 1.32)],
        126.8,
        (7, 14),
    ),
    (
        "h200_sxm",
        4,
        4,
        [(247.2, 41.74), (15.1, 18.73), (65.6, 1.09)],
        111.0,
        (7, 10),
    ),
];

/// The serving configuration of each row of [`MTP_ITERATION_US`]: the GDN verify
/// lane and the GDN state dtype its captures ran with (each job's effective
/// server arguments: `--enable-linear-replayssm-spec`,
/// `--linear-attn-decode-backend`, `--linear-attn-verify-backend`,
/// `--mamba-ssm-dtype`; evidence README, source jobs). A deployment matches a row
/// only when its GDN verify ops resolve to the same lane and carry the same
/// dtype. The state commit is lane-specific (ReplaySSM compact commit against
/// the masked state scatters), and the other parts are not shown to be
/// lane-independent: on H200 TP2/EP2 the FPM wall minus device time at one
/// request is 540 us on the FlashInfer lane (c1 capture, kept tagged in the
/// evidence's `fpm_bybs.csv`) against 475-477 us on ReplaySSM (c8, c12, c16),
/// so the whole row is keyed.
const MTP_ITERATION_LANE: [MtpIterationLane; 8] = [
    (("b200_sxm", 1, 1), GdnVerifyLane::FlashInfer, "bfloat16"),
    (("b200_sxm", 2, 1), GdnVerifyLane::FlashInfer, "bfloat16"),
    (("b300_sxm", 1, 1), GdnVerifyLane::ReplaySsm, "bfloat16"),
    (("b300_sxm", 4, 4), GdnVerifyLane::ReplaySsm, "bfloat16"),
    (("gb300", 1, 1), GdnVerifyLane::ReplaySsm, "bfloat16"),
    (("gb300", 4, 4), GdnVerifyLane::ReplaySsm, "bfloat16"),
    (("h200_sxm", 2, 2), GdnVerifyLane::ReplaySsm, "float32"),
    (("h200_sxm", 4, 4), GdnVerifyLane::FlashInfer, "float32"),
];

/// Rows of [`MTP_ITERATION_US`] whose kernel parts take their per-request parts
/// from the B300 row of the same TP/EP size; their fixed parts are their own.
const MTP_ITERATION_PER_REQUEST_FROM_B300: [(&str, u32, u32); 2] =
    [("gb300", 1, 1), ("gb300", 4, 4)];

/// Label of a kernel part in [`MTP_ITERATION_PER_REQUEST_FROM_B300`].
pub const MTP_ITERATION_PER_REQUEST_FROM_B300_LABEL: &str =
    "per-request part from B300 (same SM103 kernels)";

/// Rows of [`MTP_ITERATION_US`] whose host idle is the FPM median minus the
/// traced kernels (their trace's idle fails the FPM closure).
const MTP_ITERATION_IDLE_FROM_FPM: [(&str, u32, u32); 1] = [("gb300", 4, 4)];

/// Label of the host idle in [`MTP_ITERATION_IDLE_FROM_FPM`] and
/// [`MTP_ITERATION_NEXTN2_IDLE_FROM_FPM`].
pub const MTP_ITERATION_IDLE_FROM_FPM_LABEL: &str =
    "host idle from the FPM wall minus the traced kernels";

/// Label of an iteration term whose system, TP/EP size, SGLang version or
/// `nextn` has no measured cell.
pub const MTP_ITERATION_NOT_MEASURED: &str =
    "not measured for this system, TP/EP size, SGLang version or nextn; no term";

/// Label of an iteration term priced from the deployment's cell at another `nextn`
/// (the nearest measured one, the lower on a tie; same system, TP/EP size, GDN
/// verify lane and state dtype). A derivation, not a measurement: the work between
/// the phase timers (verify sampling, state commit, bookkeeping, host idle) runs once
/// per iteration at every depth. On B200 TP1, the one deployment measured at both
/// depths, the `nextn` 3 cell prices the four parts of a `nextn` 2 iteration at
/// +3.7..+3.9 % of the `nextn` 2 cell over 1-22 requests (their sum).
pub const MTP_ITERATION_OTHER_NEXTN: &str =
    "not measured at this nextn; priced from the deployment's cell at the nearest measured nextn";

/// Label of an iteration term whose deployment has a measured cell on another
/// GDN verify lane or state dtype.
pub const MTP_ITERATION_LANE_NOT_MEASURED: &str =
    "not measured on this GDN verify lane / state dtype; no term";

/// Per decode iteration of SGLang v0.5.23 serving at `nextn` 2 (3 draft tokens;
/// AgentX workload, seed 42, FP8 KV cache, HiCache), rank 0, on CUPTI captures
/// through SGLang's torch-profiler window, one row per measured range of running
/// requests (ordered by range; a deployment may hold several). Between two ranges
/// each part is interpolated linearly between their values at the nearer ends;
/// outside every range each part follows the nearest range's line (extrapolated);
/// each kernel part is held at 0 or more. The host idle of every row is the
/// profiler-free FPM wall minus device time minus the traced kernel union, a median
/// over the traced buckets with 10 or more FPM steps.
///
/// - `b200_sxm` TP1/EP1 at 1-22 requests: job 3142950, point 447673 (concurrency
///   24), FlashInfer verify lane, BF16 state, by the method of [`MTP_ITERATION_US`]
///   (bucket means of 5 or more iterations; the per-request part the median slope
///   from the smallest bucket). Its traced span minus windows fails the FPM closure
///   (5 of 13 buckets beyond 5 %, at 1-3, 6 and 7 requests) through its host idle,
///   so the trace's idle (148.5 us) is replaced by the FPM-implied 108.8 us (buckets
///   of 10 or more traced iterations at 2-22 requests; at 1 request the profiler
///   stalls the windows). An nsys capture of the same point (job 3144237, 14-22
///   requests) validates the kernels: at the batches with 10 or more iterations in
///   both captures each kernel type and the kernel union lie within -4.1..+0.5 % of
///   the CUPTI bucket means. It covers 14-22 requests only, so at 1-13 requests the
///   row rests on the CUPTI per-request parts. Against the profiler-free FPM (every
///   batch with 10 or more steps) the row prices -3.0..+5.0 % at 1-22 requests and
///   -2.8..+0.1 % at 23-26.
/// - `gb300` TP1/EP1 at 2-12 requests: point 447619 (concurrency 36, job 2545227),
///   ReplaySSM verify lane, BF16 state. Its trace holds 10-12 requests only, so the
///   iteration total is the profiler-free FPM wall minus device time of the point's
///   first 300 s (no profiler; median per batch, 203-4016 steps per batch), a
///   least-squares line over 2-12 requests (403.9 + 65.05 us per request, within
///   -1.9..+1.9 % of every batch). Less the host idle (96.7 us, over 10-12 requests),
///   it is split among the kernel parts by their shares of the traced kernel time at
///   11-12 requests (467 iterations: sampling 40.5 %, state commit 53.1 %, other
///   6.3 %), fixed and per-request parts alike.
/// - `gb300` TP1/EP1 at 36-72 requests: job 2544362, point 447621 (concurrency 80),
///   by the method of [`MTP_ITERATION_US`] (bucket means of 5 or more iterations; the
///   per-request part the median slope from the smallest bucket). The traced span
///   minus windows closes against the FPM (14 of 14 buckets within 5 %, +2.0..+2.3
///   %), but the profiler adds 74-108 us per iteration to the FPM wall minus device
///   time inside its windows, most of the traced idle (127.6 us), so the host idle is
///   the FPM-implied 19.8 us, the method of the GB300 TP4/EP4 cell. The state commit's
///   fixed part is negative (-60.3 us, a line through 36-72 requests); held at 0, it
///   would reach the bound below 1.2 requests.
///
/// The two GB300 rows are interpolated at 13-35 requests and extrapolated below 2 and
/// above 72. Against the profiler-free FPM (every batch with 10 or more steps) GB300
/// TP1 prices -2.0..+1.9 % at the measured requests (both points), -5.3..-0.5 %
/// interpolated (13-31 requests of point 447621) and +1.8 % at 1 request.
/// `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-iteration-nextn2/` holds the per-bucket tables,
/// the FPM tables and `recompute.py`, which prints these rows (a unit test keeps the
/// two equal).
const MTP_ITERATION_NEXTN2_US: [MtpIterationCell; 3] = [
    (
        "b200_sxm",
        1,
        1,
        [(271.0, 24.20), (13.9, 35.66), (65.7, 0.78)],
        108.8,
        (1, 22),
    ),
    (
        "gb300",
        1,
        1,
        [(124.5, 26.36), (163.3, 34.57), (19.4, 4.11)],
        96.7,
        (2, 12),
    ),
    (
        "gb300",
        1,
        1,
        [(495.4, 16.95), (-60.3, 51.36), (60.2, 0.71)],
        19.8,
        (36, 72),
    ),
];

/// The served GDN verify lane and state dtype of each [`MTP_ITERATION_NEXTN2_US`]
/// row, from each point's effective server arguments: B200 TP1 a FlashInfer decode
/// lane without `--enable-linear-replayssm-spec` (FlashInfer), GB300 TP1
/// `--enable-linear-replayssm-spec` (ReplaySSM).
const MTP_ITERATION_NEXTN2_LANE: [MtpIterationLane; 2] = [
    (("b200_sxm", 1, 1), GdnVerifyLane::FlashInfer, "bfloat16"),
    (("gb300", 1, 1), GdnVerifyLane::ReplaySsm, "bfloat16"),
];

/// Deployments of [`MTP_ITERATION_NEXTN2_US`] whose host idle is the FPM median minus
/// the traced kernels: both.
const MTP_ITERATION_NEXTN2_IDLE_FROM_FPM: [(&str, u32, u32); 2] =
    [("b200_sxm", 1, 1), ("gb300", 1, 1)];

/// Deployments of [`MTP_ITERATION_NEXTN2_US`] whose kernel parts at 2-12 requests are
/// the FPM total less the idle, apportioned by the traced kernel shares: GB300 TP1.
const MTP_ITERATION_NEXTN2_APPORTIONED: [(&str, u32, u32); 1] = [("gb300", 1, 1)];

/// Label of a kernel part in [`MTP_ITERATION_NEXTN2_APPORTIONED`].
pub const MTP_ITERATION_APPORTIONED_LABEL: &str =
    "kernel part at 2-12 requests apportioned from the FPM wall by the traced kernel shares";

/// The measured iteration cells of one `nextn` (one or more ordered ranges per
/// deployment), with the served lane of each deployment and the deployments whose
/// parts are derived (each noted with its label).
struct MtpIterationTable {
    nextn: u32,
    cells: &'static [MtpIterationCell],
    lanes: &'static [MtpIterationLane],
    /// [`MTP_ITERATION_PER_REQUEST_FROM_B300_LABEL`].
    per_request_from_b300: &'static [(&'static str, u32, u32)],
    /// [`MTP_ITERATION_IDLE_FROM_FPM_LABEL`].
    idle_from_fpm: &'static [(&'static str, u32, u32)],
    /// [`MTP_ITERATION_APPORTIONED_LABEL`].
    apportioned: &'static [(&'static str, u32, u32)],
}

/// The iteration cells by `nextn`; any other `nextn` reads the deployment's cell at
/// the nearest measured one ([`MTP_ITERATION_OTHER_NEXTN`]).
const MTP_ITERATION_TABLES: [MtpIterationTable; 2] = [
    MtpIterationTable {
        nextn: 3,
        cells: &MTP_ITERATION_US,
        lanes: &MTP_ITERATION_LANE,
        per_request_from_b300: &MTP_ITERATION_PER_REQUEST_FROM_B300,
        idle_from_fpm: &MTP_ITERATION_IDLE_FROM_FPM,
        apportioned: &[],
    },
    MtpIterationTable {
        nextn: 2,
        cells: &MTP_ITERATION_NEXTN2_US,
        lanes: &MTP_ITERATION_NEXTN2_LANE,
        per_request_from_b300: &[],
        idle_from_fpm: &MTP_ITERATION_NEXTN2_IDLE_FROM_FPM,
        apportioned: &MTP_ITERATION_NEXTN2_APPORTIONED,
    },
];

impl Qwen38MtpIterationOp {
    pub fn validate(&self) -> Result<(), AicError> {
        if !MTP_ITERATION_PARTS.contains(&self.part.as_str()) {
            return Err(config_error(format!(
                "MTP iteration part {:?} is not one of {}",
                self.part,
                MTP_ITERATION_PARTS.join(", ")
            )));
        }
        if self.nextn == 0 {
            return Err(config_error("an MTP iteration term needs nextn > 0"));
        }
        Ok(())
    }

    /// The measured iteration tables on `db`: SGLang 0.5.23 only.
    fn tables(&self, db: &PerfDatabase) -> &'static [MtpIterationTable] {
        if db.backend != "sglang" || db.version != "0.5.23" {
            return &[];
        }
        &MTP_ITERATION_TABLES
    }

    /// The deployment whose measured cells this op reads on `db`, if any: same
    /// system, TP/EP size, resolved GDN verify lane and state dtype, at this op's
    /// `nextn` or, without a cell there, at the nearest measured `nextn` (the lower
    /// on a tie; [`MTP_ITERATION_OTHER_NEXTN`]).
    fn deployment(
        &self,
        db: &PerfDatabase,
    ) -> Option<(&'static MtpIterationTable, (&'static str, u32, u32))> {
        let lane = self.verify_lane(db)?;
        let dtype = self.gdn_verify_lane.as_ref()?.mamba_ssm_dtype.as_str();
        self.tables(db)
            .iter()
            .filter_map(|table| {
                table
                    .lanes
                    .iter()
                    .find(|(cell, cell_lane, cell_dtype)| {
                        *cell == (db.system.as_str(), self.tp_size, self.moe_ep_size)
                            && *cell_lane == lane
                            && *cell_dtype == dtype
                    })
                    .map(|(key, ..)| (table, *key))
            })
            .min_by_key(|(table, _)| (table.nextn.abs_diff(self.nextn), table.nextn))
    }

    /// The measured cells (ranges) this op reads on `db`, ordered by range; empty
    /// without a measured deployment.
    fn cells(&self, db: &PerfDatabase) -> impl Iterator<Item = &'static MtpIterationCell> + Clone {
        let deployment = self.deployment(db);
        deployment.into_iter().flat_map(|(table, key)| {
            table
                .cells
                .iter()
                .filter(move |(system, tp, ep, ..)| (*system, *tp, *ep) == key)
        })
    }

    /// The GDN verify lane the deployment resolves to on `db`; `None` without
    /// lane inputs or when they do not resolve (the GDN verify ops report an
    /// invalid lane configuration themselves).
    fn verify_lane(&self, db: &PerfDatabase) -> Option<GdnVerifyLane> {
        let inputs = self.gdn_verify_lane.as_ref()?;
        db.state_space
            .gdn_verify_lane(
                inputs.linear_attention_verify_backend.as_deref(),
                inputs.linear_attention_replayssm_spec,
                inputs.linear_attention_decode_backend.as_deref(),
                inputs.linear_attention_prefill_backend.as_deref(),
                &inputs.mamba_ssm_dtype,
                inputs.head_k_dim,
                inputs.head_v_dim,
            )
            .ok()
            .flatten()
    }

    /// The running requests of a generation batch of `batch_size` verify tokens.
    fn requests(&self, batch_size: u32) -> f64 {
        f64::from(batch_size) / f64::from(self.nextn + 1)
    }

    /// The measured us of this part at `requests` running requests, if a cell
    /// applies: inside a measured range its line, between two ranges interpolated,
    /// outside them the nearest range's line (see [`MTP_ITERATION_NEXTN2_US`]). A
    /// kernel part is held at 0 or more: a negative fixed part (GB300 TP1 at `nextn`
    /// 2) would price a negative time below its measured requests.
    fn measured_us(&self, db: &PerfDatabase, requests: f64) -> Option<f64> {
        let index = MTP_ITERATION_PARTS
            .iter()
            .position(|part| *part == self.part)?;
        let ranges = self
            .cells(db)
            .map(move |(_, _, _, kernels, idle, (lo, hi))| {
                let (base, per) = kernels.get(index).copied().unwrap_or((*idle, 0.0));
                (*lo, *hi, base, per)
            });
        iteration_part_us(ranges, requests, index < 3)
    }

    /// The ranges of running requests the cells read on `db` were measured at,
    /// ordered; empty without a cell.
    fn measured_requests(&self, db: &PerfDatabase) -> Vec<(u32, u32)> {
        self.cells(db).map(|(.., range)| *range).collect()
    }

    /// `measured at <a-b> requests; extrapolated elsewhere` (or, with several
    /// ranges, `measured at <a-b> and <c-d> requests; interpolated between them;
    /// extrapolated elsewhere`) for the cells this op prices on `db`; none without a
    /// cell and under SOL. Every iteration term of one deployment reads the same
    /// cells, so the engine notes it once.
    pub fn range_label(&self, db: &PerfDatabase) -> Option<String> {
        if matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull) {
            return None;
        }
        let ranges = self.measured_requests(db);
        let requests = match ranges.as_slice() {
            [] => return None,
            [(1, 1)] => "1 request".to_string(),
            ranges => {
                let spans = ranges
                    .iter()
                    .map(|&(lo, hi)| {
                        if lo == hi {
                            format!("{lo}")
                        } else {
                            format!("{lo}-{hi}")
                        }
                    })
                    .collect::<Vec<_>>();
                format!("{} requests", spans.join(" and "))
            }
        };
        let between = if ranges.len() > 1 {
            "; interpolated between them"
        } else {
            ""
        };
        Some(format!(
            "measured at {requests}{between}; extrapolated elsewhere"
        ))
    }

    /// Why there is no term without a cell (another resolved lane or dtype of a
    /// measured deployment, or no measured deployment, which also covers an op
    /// without lane inputs or whose lane does not resolve); for a derived part of a
    /// cell, its derivation (a kernel part's per-request part borrowed from
    /// B300 or apportioned from the FPM, a host idle from the FPM); else none. SOL prices no term and has
    /// no label.
    pub fn pricing_label(&self, db: &PerfDatabase) -> Option<&'static str> {
        if matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull) {
            return None;
        }
        let Some((table, key)) = self.deployment(db) else {
            let deployment = (db.system.as_str(), self.tp_size, self.moe_ep_size);
            // Blame the lane only when the deployment resolves to one: a
            // measured system and TP/EP size on SGLang 0.5.23 whose lane or
            // dtype differs from its cells'.
            let measured_elsewhere = self
                .tables(db)
                .iter()
                .any(|table| table.lanes.iter().any(|(cell, ..)| *cell == deployment))
                && self.verify_lane(db).is_some();
            return Some(if measured_elsewhere {
                MTP_ITERATION_LANE_NOT_MEASURED
            } else {
                MTP_ITERATION_NOT_MEASURED
            });
        };
        if table.nextn != self.nextn {
            return Some(MTP_ITERATION_OTHER_NEXTN);
        }
        if self.part == "host_idle" {
            table
                .idle_from_fpm
                .contains(&key)
                .then_some(MTP_ITERATION_IDLE_FROM_FPM_LABEL)
        } else if table.per_request_from_b300.contains(&key) {
            Some(MTP_ITERATION_PER_REQUEST_FROM_B300_LABEL)
        } else {
            table
                .apportioned
                .contains(&key)
                .then_some(MTP_ITERATION_APPORTIONED_LABEL)
        }
    }

    /// This part at a generation batch of `batch_size` verify tokens (the
    /// running requests times `nextn + 1`).
    pub fn query(&self, db: &PerfDatabase, batch_size: u32) -> Result<PerformanceResult, AicError> {
        self.validate()?;
        if matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull) {
            return Ok(PerformanceResult::new(0.0, Source::Empirical));
        }
        let us = self
            .measured_us(db, self.requests(batch_size))
            .unwrap_or(0.0);
        Ok(PerformanceResult::new(us / 1000.0, Source::Estimated))
    }
}

/// The PLE (per-layer n-gram embedding) forward on gathered rows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen38PleOp {
    pub name: String,
    /// Number of PLE layers this op stands for.
    pub scale_factor: f64,
    pub is_context: bool,
    pub tp_size: u32,
    pub hidden_size: u32,
    pub embed_dim: u32,
    pub hc_count: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub conv_kernel: u32,
    /// Padded rows of one layer's n-gram table (sum of per-head prime vocab
    /// sizes, rounded up to the configured multiple).
    pub table_rows: u64,
    pub table_dtype: String,
    pub placement: String,
}

impl Qwen38PleOp {
    pub fn validate(&self) -> Result<(), AicError> {
        if self.tp_size == 0
            || self.hidden_size == 0
            || self.embed_dim == 0
            || self.hc_count == 0
            || self.ngram_size < 2
            || self.heads_per_ngram == 0
            || self.conv_kernel == 0
            || self.table_rows == 0
            || !self
                .embed_dim
                .is_multiple_of((self.ngram_size - 1) * self.heads_per_ngram)
        {
            return Err(config_error("invalid PLE geometry"));
        }
        if !PLE_TABLE_DTYPES.contains(&self.table_dtype.as_str()) {
            return Err(config_error(format!(
                "PLE table dtype {:?} is not one of {PLE_TABLE_DTYPES:?}",
                self.table_dtype
            )));
        }
        if !PLE_PLACEMENTS.contains(&self.placement.as_str()) {
            return Err(config_error(format!(
                "PLE placement {:?} is not one of {PLE_PLACEMENTS:?}",
                self.placement
            )));
        }
        Ok(())
    }

    fn table_element_bytes(&self) -> f64 {
        if self.table_dtype == "float8_e4m3fn" {
            1.0
        } else {
            2.0
        }
    }

    /// Width of one table row: each n-gram head owns its own rows of
    /// `embed_dim / ((ngram_size - 1) * heads_per_ngram)` values.
    fn row_width(&self) -> f64 {
        f64::from(self.embed_dim) / f64::from((self.ngram_size - 1) * self.heads_per_ngram)
    }

    /// Per-rank bytes of one layer's n-gram table. The table is sharded
    /// over vocabulary rows by tensor parallelism (`VocabParallelEmbedding`).
    pub fn table_bytes(&self) -> f64 {
        (self.table_rows as f64 / f64::from(self.tp_size)).ceil()
            * self.row_width()
            * self.table_element_bytes()
    }

    /// Projection, conv and norm weights (BF16), plus the table when it is
    /// resident in device memory, times `scale_factor`.
    pub fn weight_bytes(&self) -> f64 {
        let width = f64::from(self.hc_count) * f64::from(self.hidden_size);
        let e = f64::from(self.embed_dim);
        let dense = e * (width + f64::from(self.hidden_size))
            + width * f64::from(self.conv_kernel)
            + 3.0 * width;
        let table = if self.placement == "resident" {
            self.table_bytes()
        } else {
            0.0
        };
        (dense * 2.0 + table) * self.scale_factor
    }

    /// Per-rank bytes kept outside device memory (pinned host or file).
    pub fn host_table_bytes(&self) -> f64 {
        if self.placement == "resident" {
            0.0
        } else {
            self.table_bytes() * self.scale_factor
        }
    }

    pub fn sol(&self, spec: &SystemSpec, tokens: f64) -> Result<PerformanceResult, AicError> {
        self.validate()?;
        if tokens <= 0.0 {
            return Ok(PerformanceResult::sol(SolComponents::new(0.0, 0.0)));
        }
        let width = f64::from(self.hc_count) * f64::from(self.hidden_size);
        let e = f64::from(self.embed_dim);
        let flops = 2.0 * tokens * e * (width + f64::from(self.hidden_size))
            + 2.0 * tokens * width * f64::from(self.conv_kernel);
        let weights = self.weight_bytes() / self.scale_factor.max(f64::EPSILON)
            - if self.placement == "resident" {
                self.table_bytes()
            } else {
                0.0
            };
        // Gathered rows in, key/value/conv activations and the stream update.
        let traffic = weights
            + tokens * e * self.table_element_bytes()
            + tokens * (4.0 * width + f64::from(self.hidden_size)) * 2.0;
        Ok(leaf(spec, flops, traffic, bf16_rate(spec)?))
    }

    pub fn query(&self, db: &PerfDatabase, tokens: u32) -> Result<PerformanceResult, AicError> {
        let spec = &db.system_spec;
        let analytical = self.sol(spec, f64::from(tokens))?.scaled(self.scale_factor);
        if matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull) {
            return Ok(analytical);
        }
        if tokens == 0 {
            return Ok(PerformanceResult::zero());
        }
        let measured = db
            .qwen38
            .query_ple(self, tokens, &|t| Ok(self.sol(spec, t)?.latency_ms))?;
        match measured {
            Some(latency) => Ok(PerformanceResult::new(
                latency * self.scale_factor,
                Source::Silicon,
            )),
            None => miss(db, "PLE", analytical),
        }
    }
}

/// One Qwen gated hyper-connection call site.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen38HcOp {
    pub name: String,
    /// Number of identical call sites this op stands for.
    pub scale_factor: f64,
    /// `mix`, `combine`, `mix_prenormed` or `combine_and_normalize`.
    pub role: String,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub hc_lowrank: u32,
}

impl Qwen38HcOp {
    pub fn validate(&self) -> Result<(), AicError> {
        if !HC_ROLES.contains(&self.role.as_str())
            || self.hidden_size == 0
            || self.hc_count < 2
            || self.hc_lowrank == 0
        {
            return Err(config_error(format!(
                "invalid hyper-connection site {:?}",
                self.role
            )));
        }
        Ok(())
    }

    fn is_mix(&self) -> bool {
        self.role.starts_with("mix")
    }

    /// Replicated BF16 weights of one call site times `scale_factor`:
    /// mix = norm gain + down (width x lowrank) + up (lowrank x width);
    /// combine = gate (width x hc_count) plus the next norm gain when fused.
    pub fn weight_bytes(&self) -> f64 {
        let width = f64::from(self.hc_count) * f64::from(self.hidden_size);
        let r = f64::from(self.hc_lowrank);
        let values = if self.is_mix() {
            width + 2.0 * width * r
        } else {
            width * f64::from(self.hc_count)
        };
        values * 2.0 * self.scale_factor
    }

    /// The call SGLang actually makes at this shape. The norm-fused pair
    /// (`mix_prenormed` after `combine_and_normalize`) exists only when the
    /// read produced gate partials on the side stream: exactly one BF16 row
    /// on a capability-major-10 GPU, for the 4-stream, 2560-wide geometry the
    /// gate kernels are built for (`hyperconnection.py` gate stream, `mix`
    /// and `combine_and_normalize`). Every other shape runs a plain
    /// `combine` and a `mix` that computes its own norm.
    pub fn effective_role(&self, spec: &SystemSpec, tokens: u32) -> &str {
        let gate_partials = tokens == 1
            && self.hc_count == 4
            && self.hidden_size == 2560
            && spec.gpu.sm_version.is_some_and(|sm| sm / 10 == 10);
        match self.role.as_str() {
            "mix_prenormed" if !gate_partials => "mix",
            "combine_and_normalize" if !gate_partials => "combine",
            role => role,
        }
    }

    /// Roofline of one `role` call over `tokens` rows.
    pub fn sol_for(
        &self,
        spec: &SystemSpec,
        role: &str,
        tokens: f64,
    ) -> Result<PerformanceResult, AicError> {
        self.validate()?;
        if tokens <= 0.0 {
            return Ok(PerformanceResult::sol(SolComponents::new(0.0, 0.0)));
        }
        let width = f64::from(self.hc_count) * f64::from(self.hidden_size);
        let h = f64::from(self.hidden_size);
        let r = f64::from(self.hc_lowrank);
        let (flops, activations) = match role {
            // Norm, down, up, sigmoid gate and the stream average.
            "mix" => (
                4.0 * tokens * width * r + 6.0 * tokens * width,
                2.0 * width + h,
            ),
            "mix_prenormed" => (
                4.0 * tokens * width * r + 3.0 * tokens * width,
                2.0 * width + h,
            ),
            // Gate GEMM and the gated injection into each stream.
            "combine" => (
                2.0 * tokens * width * f64::from(self.hc_count) + 2.0 * tokens * width,
                2.0 * width + h,
            ),
            _ => (
                2.0 * tokens * width * f64::from(self.hc_count) + 5.0 * tokens * width,
                3.0 * width + h,
            ),
        };
        let bytes =
            self.weight_bytes() / self.scale_factor.max(f64::EPSILON) + tokens * activations * 2.0;
        Ok(leaf(spec, flops, bytes, bf16_rate(spec)?))
    }

    /// Roofline of this site's effective call at `tokens` rows.
    pub fn sol(&self, spec: &SystemSpec, tokens: f64) -> Result<PerformanceResult, AicError> {
        self.sol_for(spec, self.effective_role(spec, tokens as u32), tokens)
    }

    pub fn query(&self, db: &PerfDatabase, tokens: u32) -> Result<PerformanceResult, AicError> {
        let spec = &db.system_spec;
        let role = self.effective_role(spec, tokens);
        let analytical = self
            .sol_for(spec, role, f64::from(tokens))?
            .scaled(self.scale_factor);
        if matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull) {
            return Ok(analytical);
        }
        if tokens == 0 {
            return Ok(PerformanceResult::zero());
        }
        // Only rows tagged with this architecture answer: other models'
        // mHC rows of a matching shape time different call sites.
        let anchor = |_: &str, t: f64| {
            self.sol_for(spec, role, t)
                .map_or(f64::NAN, |result| result.latency_ms)
        };
        match db.mhc.query_architecture_module(
            ARCHITECTURE,
            role,
            tokens,
            self.hc_count,
            self.hidden_size,
            &anchor,
        ) {
            Ok(Some(row)) => Ok(PerformanceResult::with_energy(
                row.latency * self.scale_factor,
                row.energy * self.scale_factor,
                Source::Silicon,
            )),
            Ok(None) => miss(db, "hyper-connection", analytical),
            Err(err) if db.database_mode == DatabaseMode::Hybrid && err.is_missing_perf_data() => {
                Ok(analytical)
            }
            Err(err) => Err(err),
        }
    }
}

/// Host time of the eager launches of one SGLang v0.5.23 prefill forward of
/// Qwen3.8-Flash-Next (target extend plus draft prefill): kernel launches per
/// forward times the host time of one launch. With the breakable prefill CUDA
/// graph (SGLang's CUDA default) the forward makes about 1,500-1,850 eager
/// launches between graph segments, so a short prefill is bound by the host,
/// not the GPU. The deployment's `cuda_graph_backend_prefill` selects the
/// launch table (see [`Self::pricing_label`]). The context walker combines this
/// floor `H` with the GPU time `G` of the other prefill ops as
/// [`floored_prefill_ms`]; this op must be the last context op. The agg
/// estimator's composed steps pay the floor of their prefill (computed on the
/// prefill-only GPU time) with or without decode requests; a forward-pass
/// mixed rank prices none (SGLang MTP never schedules one).
///
/// No row for the system and TP size, another backend or another version: no
/// floor (`H = 0`, the step stays `G`). Under SOL the floor is 0. The launch
/// count switches at [`PREFILL_LONG_TOKENS`] new tokens per request; the
/// calibration ran single-request, prefix-free forwards, so that unit is not
/// separated from the step's total tokens.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen38PrefillHostOp {
    pub name: String,
    /// Tensor- and expert-parallel sizes of the deployment (the launch count
    /// and the host time per launch both depend on them; attention DP is 1
    /// for this model).
    pub tp_size: u32,
    pub moe_ep_size: u32,
    /// SGLang `--cuda-graph-backend-prefill` of the deployment; `None` when
    /// unknown. Ops serialized before the field existed read `None`.
    #[serde(default)]
    pub cuda_graph_backend_prefill: Option<PrefillCudaGraphBackend>,
}

/// Share of the host floor that stays exposed when the GPU work is longer:
/// `step = max(G + PREFILL_HOST_EXPOSED * H, H)`. Measured on the launch-cost
/// benchmark (idle server, FPM wall `W`, nsys kernel union `G` on rank 0, `H`
/// = the shape's launches x the host us per launch below) as `(W - G) / H` on
/// 12 GPU-bound TP1 shapes, 2048 and 4096 new tokens x 1 and 2 requests
/// (aisim-data-internal f50d7ab1): per-system medians 0.174 on B200 (job
/// 3117534), 0.185 on B300 (job 1772104) and 0.177 on GB300 (job 2505988), so
/// one value fits all systems; 0.182 is the mean of the 12 shapes, recomputed
/// with the launch table below by
/// `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-prefill-host-floor/recompute.py`. TP>1 cells are
/// left out: rank 0's GPU spins in collectives while it waits for the other
/// ranks, so `G` is not its compute (GB300 TP4/EP4: `G` 87.8 ms against `W`
/// 69.3 ms). H200 has no TP1 serving cell and uses the same value. Host-bound
/// shapes hide the GPU work entirely (`W = H` within 1 % RMS on GB300 TP1 and
/// TP4/EP4, jobs 2501126 and 2501128, partly by construction since `H` comes
/// from the same shapes), hence no GPU term below `H`.
pub const PREFILL_HOST_EXPOSED: f64 = 0.182;

/// Per-request new tokens from which a forward runs the long launch count.
const PREFILL_LONG_TOKENS: u32 = 128;

/// One launch-cost row: `(system, tp_size, moe_ep_size, launches below
/// PREFILL_LONG_TOKENS, launches at or above it, host us per launch)`.
type LaunchCost = (&'static str, u32, u32, u32, u32, f64);

/// Launch costs with the breakable prefill CUDA graph. The captures ran
/// without `--cuda-graph-backend-prefill`, which SGLang v0.5.23 resolves to
/// `breakable` on CUDA (`cuda_graph_config.py` `default_prefill_backend`);
/// nsys shows graph launches in every prefill forward. Rows as printed by
/// `aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-prefill-host-floor/recompute.py` from the
/// per-shape table there (a unit test keeps the two equal). Launches: CUDA
/// launch API calls per single-request prefill forward in nsys (exactly
/// constant within a shape). Host us per launch: the FPM wall (the `extend`
/// device timer over the target extend and the draft prefill, SGLang v0.5.23
/// release image, AgentX-free idle server) divided by the launch count, median
/// over the cell's single-request host-bound shapes (32, 128 and 512 tokens;
/// host-bound: GPU busy under half the forward in at least half of its nsys
/// forwards). Single-request because serving prefills are 92 % single-request
/// (AgentX seed 7, 18 points: 91.9 % of 12,308 prefill forwards,
/// `count_request_mix.py` there). B300 TP4/EP4 has no such shape (rank 0 waits
/// in collectives, so its GPU is busy on every shape) and takes the median over
/// all nine shapes instead. A two-request B200 TP2 forward makes about 105
/// fewer launches; the single-request count is kept. H200 rests on one shape
/// per cell (128 tokens) whose GPU is busy for 0.49 of the wall, so both values
/// are upper bounds; its launch count covers the target extend only, so its
/// value is the wall per target-extend launch (neutral for `H`, which equals
/// the wall at the measured shape). Jobs: B200 TP1 3113698, TP2 3117086; B300
/// TP1 1766473, TP4/EP4 1766474; GB300 TP1 2501126, TP4/EP4 2501128; H200
/// TP2/EP2 6712269, TP4/EP4 6712278.
const PREFILL_LAUNCH_COST: [LaunchCost; 8] = [
    ("b200_sxm", 1, 1, 1511, 1695, 20.4),
    // B200 TP2 rests on its 32- and 128-token single-request shapes (25.7 and
    // 24.3 us; walls 42.0 ms, bimodal, and 44.2 ms against floors of 40.8 and
    // 45.4 ms). Its 512-token shape is not host-bound and measures 38.9 ms on
    // the idle server; its 45.4 ms floor is 16.6 % above that. Seed-7 serving
    // prefill bias at 22.7 / 25.0 / 24.3 us: < 128 tokens -22.6 / -14.7 /
    // -17.1 %, 128-1k -9.4 / -2.0 / -4.2 %, >= 1k -3.4 / -1.7 / -2.0 %
    // (n 9 / 176 / 505).
    // Kept: admitting that shape would change the host-bound flag of every
    // TP>1 cell to fix one shape.
    ("b200_sxm", 2, 1, 1632, 1816, 25.0),
    ("b300_sxm", 1, 1, 1575, 1759, 23.8),
    ("b300_sxm", 4, 4, 1660, 1844, 26.7),
    ("gb300", 1, 1, 1539, 1723, 34.5),
    ("gb300", 4, 4, 1663, 1847, 37.3),
    ("h200_sxm", 2, 2, 1469, 1469, 25.9),
    ("h200_sxm", 4, 4, 1469, 1469, 28.5),
];

/// Launch costs of an eager prefill, the same row shape as
/// [`PREFILL_LAUNCH_COST`]. Rows come from captures with
/// `--cuda-graph-backend-prefill disabled` on the launch-cost harness: CUDA
/// launch API calls per single-request prefill forward in nsys, and host us
/// per launch as the median over the cell's single-request host-bound shapes,
/// as for the breakable table. A disabled deployment without a row is priced
/// from the breakable row and labelled. An eager row keeps
/// [`PREFILL_HOST_EXPOSED`], which was measured with the breakable graph.
///
/// B200 TP1 (job 3126834, SGLang v0.5.23 release image, the 3113698 harness and
/// point args plus `--cuda-graph-backend-prefill disabled`, single request,
/// idle server): no cudaGraphLaunch in any extend forward; 2971 launches at 32
/// tokens and 3008 at 128 and 512 (constant within each shape; the breakable
/// forward's 1511 / 1695 launches with each graph launch counted as its 1,450
/// replayed GPU rows would be 3040 / 3077). FPM walls 151.2 / 120.4 / 108.3 ms,
/// all host-bound (GPU busy 4-11 % of the forward), so 50.9 / 40.0 / 36.0 us
/// per launch and the median 40.0. The first rounds of the first two shapes
/// ran slower (the second-half medians give 38.3 us); the rule fixed before
/// the run takes all 40 timed forwards. Evidence: aisim-data-internal ae5802b4,
/// `evidence/data/host/Qwen3.8-Flash-Next/b200_sxm/sglang/0.5.23/tp1/eager-prefill/`.
const PREFILL_EAGER_LAUNCH_COST: [LaunchCost; 1] = [("b200_sxm", 1, 1, 2971, 3008, 40.0)];

/// Label of a floor priced from the breakable row of a disabled deployment.
pub const EAGER_PREFILL_NOT_MEASURED: &str = "eager prefill not measured for this deployment";
/// Label of a floor priced from the breakable row of a full-graph deployment.
pub const FULL_PREFILL_GRAPH_NOT_MEASURED: &str =
    "full prefill graph not measured; priced as breakable";
/// Label of a floor priced from the breakable row of an unknown backend.
pub const PREFILL_GRAPH_BACKEND_UNKNOWN: &str =
    "prefill graph backend unknown; priced as breakable";

impl Qwen38PrefillHostOp {
    /// Host ms of one prefill forward whose requests extend `tokens` each.
    pub fn host_ms(&self, db: &PerfDatabase, tokens: u32) -> f64 {
        self.launch_cost(db)
            .map_or(0.0, |(row, _)| row_ms(row, tokens))
    }

    /// The launch row that prices this deployment's floor on `db`, and the
    /// label of a row measured with another prefill graph backend. `None`:
    /// no floor (another backend or version, or no row for the system and
    /// TP/EP size).
    fn launch_cost(
        &self,
        db: &PerfDatabase,
    ) -> Option<(&'static LaunchCost, Option<&'static str>)> {
        if db.backend != "sglang" || db.version != "0.5.23" {
            return None;
        }
        self.select_row(&db.system, &PREFILL_LAUNCH_COST, &PREFILL_EAGER_LAUNCH_COST)
    }

    /// The label of the floor this op prices on `db`, if it reads a row
    /// measured with another prefill graph backend. No floor (including SOL)
    /// has no label.
    pub fn pricing_label(&self, db: &PerfDatabase) -> Option<&'static str> {
        if matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull) {
            return None;
        }
        self.launch_cost(db).and_then(|(_, label)| label)
    }

    /// Selection over a breakable and an eager table:
    ///
    /// - `disabled` reads its eager row, else the breakable row, labelled;
    /// - `breakable` reads the breakable row;
    /// - `full` and an unknown backend read the breakable row, labelled.
    fn select_row<'a>(
        &self,
        system: &str,
        breakable: &'a [LaunchCost],
        eager: &'a [LaunchCost],
    ) -> Option<(&'a LaunchCost, Option<&'static str>)> {
        let find = |table: &'a [LaunchCost]| {
            table.iter().find(|(row_system, tp, ep, ..)| {
                *row_system == system && *tp == self.tp_size && *ep == self.moe_ep_size
            })
        };
        let label = match self.cuda_graph_backend_prefill {
            Some(PrefillCudaGraphBackend::Disabled) => {
                if let Some(row) = find(eager) {
                    return Some((row, None));
                }
                Some(EAGER_PREFILL_NOT_MEASURED)
            }
            Some(PrefillCudaGraphBackend::Breakable) => None,
            Some(PrefillCudaGraphBackend::Full) => Some(FULL_PREFILL_GRAPH_NOT_MEASURED),
            None => Some(PREFILL_GRAPH_BACKEND_UNKNOWN),
        };
        find(breakable).map(|row| (row, label))
    }

    /// The source of this op's floor on `db`: `Estimated` when it reads a
    /// row of another prefill graph backend ([`Self::pricing_label`]).
    pub fn source(&self, db: &PerfDatabase) -> Source {
        if self.pricing_label(db).is_some() {
            Source::Estimated
        } else {
            Source::Empirical
        }
    }

    /// The raw floor `H`; the context walker turns it into this op's share.
    pub fn query(&self, db: &PerfDatabase, tokens: u32) -> Result<PerformanceResult, AicError> {
        let host = match db.database_mode {
            DatabaseMode::Sol | DatabaseMode::SolFull => 0.0,
            _ => self.host_ms(db, tokens),
        };
        Ok(PerformanceResult::new(host, self.source(db)))
    }
}

/// Host ms of a forward whose requests extend `tokens` each, from one row.
fn row_ms(&(_, _, _, short, long, us): &LaunchCost, tokens: u32) -> f64 {
    let launches = if tokens < PREFILL_LONG_TOKENS {
        short
    } else {
        long
    };
    f64::from(launches) * us / 1000.0
}

/// A prefill forward's time from its GPU time `gpu_ms` and host floor `host_ms`.
pub fn floored_prefill_ms(gpu_ms: f64, host_ms: f64) -> f64 {
    (gpu_ms + PREFILL_HOST_EXPOSED * host_ms).max(host_ms)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn qsa(is_context: bool) -> Qwen38QsaOp {
        Qwen38QsaOp {
            name: "qsa".into(),
            scale_factor: 12.0,
            is_context,
            role: "target".into(),
            tp_size: 2,
            hidden_size: 2560,
            num_heads: 24,
            num_kv_heads: 2,
            head_dim: 256,
            indexer_n_heads: 4,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            kv_cache_dtype: KvCacheQuantMode::Bfloat16,
            indexer_dtype: "bfloat16".into(),
            projection_quant_mode: GemmQuantMode::Bfloat16,
            draft_nextn: None,
        }
    }

    pub(crate) fn ple(placement: &str) -> Qwen38PleOp {
        Qwen38PleOp {
            name: "ple".into(),
            scale_factor: 1.0,
            is_context: true,
            tp_size: 2,
            hidden_size: 2560,
            embed_dim: 2560,
            hc_count: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            table_rows: 320_001_536,
            table_dtype: "float8_e4m3fn".into(),
            placement: placement.into(),
        }
    }

    pub(crate) fn hc(role: &str) -> Qwen38HcOp {
        Qwen38HcOp {
            name: format!("hc_{role}"),
            scale_factor: 1.0,
            role: role.into(),
            hidden_size: 2560,
            hc_count: 4,
            hc_lowrank: 320,
        }
    }

    #[test]
    fn qsa_weights_follow_tp_sharding_and_replicated_indexer() {
        // TP2: 12 q heads, 1 kv head, head 256. qkv=(24+2)*256=6656,
        // o=12*256=3072, indexer=(4+1)*128=640 -> 2560*10368*2 bytes.
        let op = qsa(true);
        assert_eq!(op.weight_bytes(), 12.0 * 2560.0 * 10368.0 * 2.0);
        // TP4: kv head replicated (ceil(2/4)=1).
        let mut tp4 = qsa(true);
        tp4.tp_size = 4;
        assert_eq!(tp4.local_heads(), (6.0, 1.0));
        // The MTP draft decode skips the indexer projection.
        let mut draft = qsa(false);
        draft.role = "mtp_draft".into();
        assert_eq!(
            draft.weight_bytes(),
            12.0 * 2560.0 * (6656.0 + 3072.0) * 2.0
        );
    }

    #[test]
    fn qsa_kv_bytes_count_full_kv_and_compressed_index_key() {
        // TP2 BF16: 2 * 1 * 256 * 2 + 128 * 2 / 4.
        assert_eq!(qsa(false).kv_bytes_per_token(), 1024.0 + 64.0);
        let mut fp8 = qsa(false);
        fp8.kv_cache_dtype = KvCacheQuantMode::Fp8;
        fp8.indexer_dtype = "fp8_e4m3".into();
        assert_eq!(fp8.kv_bytes_per_token(), 512.0 + 32.0);
    }

    #[test]
    fn mtp_draft_decode_reads_budget_rows_without_a_measured_cell() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        use crate::perf_database::qwen38::tests::write_rows;

        // A systems root with the b300_sxm spec, QSA decode rows and the q/k/v
        // projection GEMM of the TP2 test geometry ((2*12 + 2*1) * 256 wide).
        let root = tempfile::tempdir().unwrap();
        std::fs::copy(
            crate::test_systems::path("b300_sxm.yaml"),
            root.path().join("b300_sxm.yaml"),
        )
        .unwrap();
        let data = root.path().join("data/b300_sxm");
        let qwen38 = data.join("qwen38/sglang/0.5.23");
        std::fs::create_dir_all(&qwen38).unwrap();
        write_rows(
            &qwen38.join(crate::perf_database::qwen38::BASENAME),
            &[
                ("qsa", "generation", "target", 1, 0, 2048, 0.040),
                ("qsa", "generation", "target", 1, 0, 65536, 0.090),
                ("qsa", "generation", "target", 8, 0, 2048, 0.050),
                ("qsa", "generation", "target", 8, 0, 65536, 0.150),
            ],
        );
        let gemm = data.join("gemm/sglang/0.5.23");
        std::fs::create_dir_all(&gemm).unwrap();
        write_parquet(
            &gemm.join("gemm_perf.parquet"),
            &[
                Col::Str("gemm_dtype", vec!["bfloat16", "bfloat16"]),
                Col::I64("m", vec![1, 8]),
                Col::I64("n", vec![6656, 6656]),
                Col::I64("k", vec![2560, 2560]),
                Col::F64("latency", vec![0.010, 0.040]),
            ],
        );
        let db = PerfDatabase::load(root.path(), "b300_sxm", "sglang", "0.5.23").unwrap();
        let mut draft = qsa(false);
        draft.role = "mtp_draft".into();
        draft.scale_factor = 2.0;
        let at = |batch, s| {
            let ctx = RuntimeContext {
                batch_size: batch,
                s,
                ..RuntimeContext::default()
            };
            draft.query(&db, &ctx).unwrap()
        };
        // B300 TP2 has no measured draft cell: the target rows at the budget.
        let one = at(1, 65536);
        assert_eq!(one.source, Source::Estimated);
        assert!((one.latency_ms - 2.0 * 0.040).abs() < 1e-9);
        // The context does not matter past the budget.
        assert!((at(1, 4096).latency_ms - one.latency_ms).abs() < 1e-9);
        // The batch reads its own budget row.
        assert!((at(8, 65536).latency_ms - 2.0 * 0.050).abs() < 1e-9);
        // The target decode reads its own rows at the full context, no lookup.
        let target = qsa(false);
        let ctx = RuntimeContext {
            batch_size: 1,
            s: 65536,
            ..RuntimeContext::default()
        };
        assert!(
            (target.query(&db, &ctx).unwrap().latency_ms - 0.090 * target.scale_factor).abs()
                < 1e-9
        );
    }

    #[test]
    fn mtp_draft_decode_adds_the_measured_attention_to_its_projection_gemms() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let (root, _) = b200_db("0.5.23");
        let gemm = root.path().join("data/b200_sxm/gemm/sglang/0.5.23");
        std::fs::create_dir_all(&gemm).unwrap();
        // TP1 geometry: q/k/v with the gate (2*24 + 2*2) * 256 wide, o_proj 24 * 256 deep.
        write_parquet(
            &gemm.join("gemm_perf.parquet"),
            &[
                Col::Str("gemm_dtype", vec!["bfloat16"; 4]),
                Col::I64("m", vec![1, 8, 1, 8]),
                Col::I64("n", vec![13312, 13312, 2560, 2560]),
                Col::I64("k", vec![2560, 2560, 6144, 6144]),
                Col::F64("latency", vec![0.012, 0.030, 0.008, 0.020]),
            ],
        );
        let db = PerfDatabase::load(root.path(), "b200_sxm", "sglang", "0.5.23").unwrap();
        let mut draft = qsa(false);
        draft.role = "mtp_draft".into();
        draft.tp_size = 1;
        draft.scale_factor = 2.0;
        let at = |batch| {
            let ctx = RuntimeContext {
                batch_size: batch,
                s: 65536,
                ..RuntimeContext::default()
            };
            draft.query(&db, &ctx).unwrap()
        };
        // B200 TP1 measured 14.02 + 1.268 us per row for rows 3-9; one row holds at 3.
        let one = at(1);
        assert_eq!(one.source, Source::Estimated);
        let attention = (14.02 + 1.268 * 3.0) / 1000.0;
        assert!((one.latency_ms - 2.0 * (0.012 + 0.008 + attention)).abs() < 1e-9);
        let eight = (14.02 + 1.268 * 8.0) / 1000.0;
        assert!((at(8).latency_ms - 2.0 * (0.030 + 0.020 + eight)).abs() < 1e-9);
    }

    fn mtp_graph(graph: &str, tp_size: u32, nextn: u32) -> Qwen38MtpGraphOp {
        Qwen38MtpGraphOp {
            name: format!("{graph}_glue"),
            graph: graph.into(),
            tp_size,
            nextn,
            fallback_kernels: 26,
        }
    }

    #[test]
    fn mtp_graph_prices_the_measured_replay_or_falls_back_to_its_kernels() {
        let (_root, db) = b200_db("0.5.23");
        let us = |op: Qwen38MtpGraphOp| op.query(&db, 8).unwrap().latency_ms * 1000.0;
        assert!((us(mtp_graph("draft_extend", 1, 3)) - 67.7).abs() < 1e-9);
        assert!((us(mtp_graph("draft_decode", 1, 3)) - 94.9).abs() < 1e-9);
        // B200 TP2 has its own measured cell; TP4 has none and counts its kernels.
        assert!((us(mtp_graph("draft_extend", 2, 3)) - 64.1).abs() < 1e-9);
        assert!((us(mtp_graph("draft_decode", 2, 3)) - 86.2).abs() < 1e-9);
        assert!((us(mtp_graph("draft_extend", 4, 3)) - 26.0 * 3.0).abs() < 1e-9);
        // A depth without a cell reads the deployment's nearest measured one: nextn 1
        // the nextn 2 ranges (B200 TP1 has them), nextn 4 the nextn 3 cells; the
        // draft decode graph scales with its draft decodes (none at nextn 1, three
        // against two at nextn 4).
        assert!((us(mtp_graph("draft_extend", 1, 1)) - 85.3).abs() < 1e-9);
        assert_eq!(us(mtp_graph("draft_decode", 1, 1)), 0.0);
        assert!((us(mtp_graph("draft_extend", 1, 4)) - 67.7).abs() < 1e-9);
        assert!((us(mtp_graph("draft_decode", 1, 4)) - 94.9 * 1.5).abs() < 1e-9);
        assert_eq!(
            mtp_graph("draft_decode", 1, 4).range_label(&db).as_deref(),
            Some(
                "not measured at this nextn; derived from the deployment's term at nextn 3, scaled by its draft decodes"
            )
        );
        // B200 TP2 has no nextn 2 ranges: nextn 2 reads its nextn 3 cells.
        assert!((us(mtp_graph("draft_extend", 2, 2)) - 64.1).abs() < 1e-9);
        assert!((us(mtp_graph("draft_decode", 2, 2)) - 86.2 / 2.0).abs() < 1e-9);
        assert_eq!(
            mtp_graph("draft_extend", 2, 2).range_label(&db).as_deref(),
            Some("not measured at this nextn; derived from the deployment's term at nextn 3")
        );
        // TP4 has no cell at any depth and still counts its kernels.
        assert!((us(mtp_graph("draft_extend", 4, 2)) - 26.0 * 3.0).abs() < 1e-9);
        assert_eq!(mtp_graph("draft_extend", 4, 2).range_label(&db), None);
        let (_other, v24) = b200_db("0.5.24");
        assert!(
            (mtp_graph("draft_extend", 1, 3)
                .query(&v24, 8)
                .unwrap()
                .latency_ms
                - 0.078)
                .abs()
                < 1e-12
        );
        let sol = b200_db("0.5.23")
            .1
            .with_mode(DatabaseMode::Sol, crate::common::enums::TransferPolicy::ALL);
        assert_eq!(
            mtp_graph("draft_extend", 1, 3)
                .query(&sol, 8)
                .unwrap()
                .latency_ms,
            0.0
        );
        // The target-verify graph: measured by batch (B200 TP1 holds its 3-request
        // value at 2 requests), a cell, or nothing where unmeasured.
        assert!((us(mtp_graph("verify", 1, 3)) - 277.4).abs() < 1e-9);
        assert!((us(mtp_graph("verify", 2, 3)) - 290.3).abs() < 1e-9);
        let mut verify_tp4 = mtp_graph("verify", 4, 3);
        verify_tp4.fallback_kernels = 0;
        assert_eq!(verify_tp4.query(&db, 8).unwrap().latency_ms, 0.0);
        assert!(mtp_graph("prefill", 1, 3).query(&db, 8).is_err());
    }

    #[test]
    fn gb300_tp4_mtp_cells_are_measured_and_its_verify_cell_derived() {
        // GB300 TP4/EP4's draft cells are measured (nsys-free CUPTI capture), so no
        // draft graph or draft QSA cell is derived any more.
        assert!(MTP_GRAPH_UNMEASURED.is_empty());
        assert!(DRAFT_QSA_ATTENTION_UNMEASURED.is_empty());
        let graph = MTP_GRAPH_US
            .iter()
            .find(|(s, t, ..)| *s == "gb300" && *t == 4)
            .unwrap();
        assert_eq!((graph.2, graph.3), (80.4, 123.3));
        let qsa = DRAFT_QSA_ATTENTION_US
            .iter()
            .find(|c| c.0 == "gb300" && c.1 == 4)
            .unwrap();
        assert_eq!((qsa.2, qsa.3, qsa.4, qsa.5), (1, 1, 13.12, 0.0));
        // The GB300 TP4/EP4 verify term stays derived: the CUPTI method failed its
        // verify calibration, so the cell keeps the GB300 TP1 value.
        let verify = |tp: u32| {
            VERIFY_GRAPH_US
                .iter()
                .chain(VERIFY_GRAPH_UNMEASURED.iter().map(|(c, _)| c))
                .find(|c| c.0 == "gb300" && c.1 == tp)
                .unwrap()
                .2
        };
        assert_eq!(verify(4), verify(1));
        assert_eq!(VERIFY_GRAPH_UNMEASURED[0].1, "unmeasured: GB300 TP1");
    }

    fn b200_db(version: &str) -> (tempfile::TempDir, PerfDatabase) {
        system_db("b200_sxm", version)
    }

    fn system_db(system: &str, version: &str) -> (tempfile::TempDir, PerfDatabase) {
        let root = tempfile::tempdir().unwrap();
        let spec = format!("{system}.yaml");
        std::fs::copy(crate::test_systems::path(&spec), root.path().join(&spec)).unwrap();
        let data = root.path().join("data").join(system).join("sglang");
        std::fs::create_dir_all(data.join(version)).unwrap();
        let db = PerfDatabase::load(root.path(), system, "sglang", version).unwrap();
        (root, db)
    }

    /// The GB300 TP4/EP4 lookup reads the CUPTI-measured draft graph terms (80.4 and
    /// 123.3 us per replay, the table cell), the derived verify term (the GB300 TP1
    /// value, 267.1 us), and, at another depth, its `nextn` 3 cell.
    #[test]
    fn gb300_tp4_mtp_graph_lookup_reads_its_measured_cells() {
        let (_root, db) = system_db("gb300", "0.5.23");
        let us = |op: Qwen38MtpGraphOp| op.query(&db, 8).unwrap().latency_ms * 1000.0;
        assert!((us(mtp_graph("draft_extend", 4, 3)) - 80.4).abs() < 1e-9);
        assert!((us(mtp_graph("draft_decode", 4, 3)) - 123.3).abs() < 1e-9);
        assert!((us(mtp_graph("verify", 4, 3)) - 267.1).abs() < 1e-9);
        assert!((us(mtp_graph("draft_extend", 1, 3)) - 63.8).abs() < 1e-9);
        // GB300 TP4 has no nextn 2 ranges: nextn 2 reads its nextn 3 cell.
        assert!((us(mtp_graph("draft_extend", 4, 2)) - 80.4).abs() < 1e-9);
        let draft = |batch| {
            Qwen38QsaOp {
                role: "mtp_draft".into(),
                tp_size: 4,
                ..qsa(false)
            }
            .draft_attention_ms(&db, batch)
            .unwrap()
        };
        // One measured row (rows 1-1, no per-row slope): every batch reads 13.12 us.
        assert!((draft(1) - 13.12e-3).abs() < 1e-12);
        assert!((draft(6) - 13.12e-3).abs() < 1e-12);
    }

    /// GDN verify-lane inputs as SGLang serving passes them for `lane` (a
    /// FlashInfer decode lane, plus `--enable-linear-replayssm-spec` for
    /// ReplaySSM) with state dtype `dtype`.
    pub(crate) fn lane_inputs(lane: GdnVerifyLane, dtype: &str) -> GdnVerifyLaneInputs {
        GdnVerifyLaneInputs {
            mamba_ssm_dtype: dtype.into(),
            linear_attention_decode_backend: Some("flashinfer".into()),
            linear_attention_verify_backend: None,
            linear_attention_replayssm_spec: lane == GdnVerifyLane::ReplaySsm,
            linear_attention_prefill_backend: Some("flashinfer".into()),
            head_k_dim: 128,
            head_v_dim: 128,
        }
    }

    /// An iteration op of `system`'s serving deployment at `tp_size` /
    /// `moe_ep_size`: the lane and dtype of its table row at `nextn`, else of its
    /// `nextn` 3 row, else FlashInfer BF16.
    pub(crate) fn iteration_on(
        system: &str,
        part: &str,
        tp_size: u32,
        moe_ep_size: u32,
        nextn: u32,
    ) -> Qwen38MtpIterationOp {
        let (lane, dtype) = MTP_ITERATION_TABLES
            .iter()
            .filter(|table| table.nextn == nextn)
            .flat_map(|table| table.lanes)
            .chain(&MTP_ITERATION_LANE)
            .find(|(cell, ..)| *cell == (system, tp_size, moe_ep_size))
            .map_or(
                (GdnVerifyLane::FlashInfer, "bfloat16"),
                |&(_, lane, dtype)| (lane, dtype),
            );
        Qwen38MtpIterationOp {
            name: format!("iteration_{part}"),
            part: part.into(),
            tp_size,
            moe_ep_size,
            nextn,
            gdn_verify_lane: Some(lane_inputs(lane, dtype)),
        }
    }

    /// An iteration op of the B200 serving deployment (FlashInfer, BF16 state).
    pub(crate) fn iteration(
        part: &str,
        tp_size: u32,
        moe_ep_size: u32,
        nextn: u32,
    ) -> Qwen38MtpIterationOp {
        iteration_on("b200_sxm", part, tp_size, moe_ep_size, nextn)
    }

    /// us of one part at `requests` running requests: the generation batch the
    /// engine passes is `requests * (nextn + 1)` verify tokens.
    fn iteration_us(op: &Qwen38MtpIterationOp, db: &PerfDatabase, requests: u32) -> f64 {
        let result = op.query(db, requests * (op.nextn + 1)).unwrap();
        result.latency_ms * 1000.0
    }

    #[test]
    fn mtp_iteration_scales_each_kernel_part_with_the_running_requests() {
        let (_root, db) = b200_db("0.5.23");
        let us = |part: &str, requests| iteration_us(&iteration(part, 1, 1, 3), &db, requests);
        // B200 TP1: fixed + per-request x requests, the generation batch over nextn + 1.
        for requests in [1_u32, 3, 9, 40] {
            let r = f64::from(requests);
            assert!((us("sampling", requests) - (278.0 + 25.90 * r)).abs() < 1e-9);
            assert!((us("state_commit", requests) - (17.3 + 34.76 * r)).abs() < 1e-9);
            assert!((us("other", requests) - (53.9 + 2.16 * r)).abs() < 1e-9);
            // Host idle is flat in batch.
            assert!((us("host_idle", requests) - 128.4).abs() < 1e-9);
        }
        let op = iteration("sampling", 1, 1, 3);
        assert_eq!(op.measured_requests(&db), [(3, 9)]);
        assert_eq!(
            op.range_label(&db).as_deref(),
            Some("measured at 3-9 requests; extrapolated elsewhere")
        );
        assert_eq!(op.query(&db, 8).unwrap().source, Source::Estimated);
        // B200 TP2/EP1 is its own cell.
        let tp2 = iteration("state_commit", 2, 1, 3);
        assert!((iteration_us(&tp2, &db, 4) - (14.6 + 18.28 * 4.0)).abs() < 1e-9);
        assert_eq!(tp2.pricing_label(&db), None);
        assert!(iteration("prefill", 1, 1, 3).query(&db, 4).is_err());
        assert!(iteration("sampling", 1, 1, 0).query(&db, 4).is_err());
    }

    #[test]
    fn mtp_iteration_cells_are_keyed_by_system_tp_and_ep() {
        let (_h200, h200) = system_db("h200_sxm", "0.5.23");
        let total = |tp, ep, requests| {
            MTP_ITERATION_PARTS
                .iter()
                .map(|part| {
                    iteration_us(&iteration_on("h200_sxm", part, tp, ep, 3), &h200, requests)
                })
                .sum::<f64>()
        };
        // H200 TP2/EP2 at 8 requests: kernels 350.9 + 49.42 x 8, idle 126.8.
        let expected = 283.1 + 9.7 + 58.1 + (37.96 + 10.14 + 1.32) * 8.0 + 126.8;
        assert!((total(2, 2, 8) - expected).abs() < 1e-9);
        assert!(
            (total(4, 4, 8) - (247.2 + 15.1 + 65.6 + (41.74 + 18.73 + 1.09) * 8.0 + 111.0)).abs()
                < 1e-9
        );
        // H200 TP2 with EP1 was not measured: no term, labelled.
        assert_eq!(total(2, 1, 8), 0.0);
        let unmeasured = iteration("host_idle", 2, 1, 3);
        assert_eq!(
            unmeasured.pricing_label(&h200),
            Some(MTP_ITERATION_NOT_MEASURED)
        );
        assert!(unmeasured.measured_requests(&h200).is_empty());
        // GB300's kernel parts borrow B300's per-request parts and say so; the
        // TP4/EP4 host idle comes from the FPM and says so.
        let (_gb300, gb300) = system_db("gb300", "0.5.23");
        let label =
            |part: &str, tp: u32| iteration_on("gb300", part, tp, tp, 3).pricing_label(&gb300);
        for tp in [1, 4] {
            for part in &MTP_ITERATION_PARTS[..3] {
                assert_eq!(
                    label(part, tp),
                    Some("per-request part from B300 (same SM103 kernels)"),
                    "{part} TP{tp}"
                );
            }
        }
        assert_eq!(label("host_idle", 1), None);
        // A cell measured at one batch says so.
        assert_eq!(
            iteration_on("gb300", "other", 4, 4, 3)
                .range_label(&gb300)
                .as_deref(),
            Some("measured at 1 request; extrapolated elsewhere")
        );
        assert_eq!(
            label("host_idle", 4),
            Some("host idle from the FPM wall minus the traced kernels")
        );
        // GB300 follows the B300 row of the same TP/EP size: equal per-request parts.
        let (_b300, b300) = system_db("b300_sxm", "0.5.23");
        for (tp, ep) in MTP_ITERATION_PER_REQUEST_FROM_B300
            .iter()
            .map(|&(_, tp, ep)| (tp, ep))
        {
            for part in &MTP_ITERATION_PARTS[..3] {
                let slope = |db: &PerfDatabase| {
                    let op = iteration_on(&db.system, part, tp, ep, 3);
                    op.measured_us(db, 2.0).unwrap() - op.measured_us(db, 1.0).unwrap()
                };
                assert!(
                    (slope(&gb300) - slope(&b300)).abs() < 1e-9,
                    "{part} TP{tp}/EP{ep}"
                );
            }
        }
        for part in MTP_ITERATION_PARTS {
            assert_eq!(
                iteration_on("b300_sxm", part, 1, 1, 3).pricing_label(&b300),
                None
            );
        }
    }

    #[test]
    fn mtp_iteration_cells_are_keyed_by_the_gdn_verify_lane_and_state_dtype() {
        let (_b300, b300) = system_db("b300_sxm", "0.5.23");
        let (_h200, h200) = system_db("h200_sxm", "0.5.23");
        let with = |system: &str, inputs: Option<GdnVerifyLaneInputs>, part: &str| {
            let mut op = iteration_on(system, part, 1, 1, 3);
            op.gdn_verify_lane = inputs;
            op
        };
        // B300 TP1 serves on ReplaySSM with a BF16 state: that deployment reads its row.
        let replayssm = lane_inputs(GdnVerifyLane::ReplaySsm, "bfloat16");
        let served = with("b300_sxm", Some(replayssm.clone()), "state_commit");
        assert!((iteration_us(&served, &b300, 8) - (18.2 + 49.01 * 8.0)).abs() < 1e-9);
        // Another lane, another state dtype or no lane inputs: no row, labelled.
        let flashinfer = lane_inputs(GdnVerifyLane::FlashInfer, "bfloat16");
        // An FP32 state on ReplaySSM (a FlashInfer decode lane needs BF16 on SM100+,
        // so this deployment leaves the decode lane to SGLang).
        let fp32 = GdnVerifyLaneInputs {
            mamba_ssm_dtype: "float32".into(),
            linear_attention_decode_backend: None,
            ..replayssm.clone()
        };
        for inputs in [Some(flashinfer), Some(fp32)] {
            for part in MTP_ITERATION_PARTS {
                let op = with("b300_sxm", inputs.clone(), part);
                assert_eq!(op.query(&b300, 32).unwrap().latency_ms, 0.0, "{inputs:?}");
                assert_eq!(
                    op.pricing_label(&b300),
                    Some("not measured on this GDN verify lane / state dtype; no term")
                );
                assert_eq!(op.range_label(&b300), None);
            }
        }
        // Without lane inputs, or with inputs whose lane does not resolve, the op has
        // no lane to blame: no term and the generic note.
        let unresolvable = GdnVerifyLaneInputs {
            linear_attention_decode_backend: Some("not-a-lane".into()),
            ..replayssm.clone()
        };
        let unresolvable = GdnVerifyLaneInputs {
            linear_attention_replayssm_spec: false,
            ..unresolvable
        };
        for inputs in [None, Some(unresolvable)] {
            let op = with("b300_sxm", inputs.clone(), "sampling");
            assert_eq!(op.verify_lane(&b300), None, "{inputs:?}");
            assert_eq!(op.query(&b300, 32).unwrap().latency_ms, 0.0, "{inputs:?}");
            assert_eq!(
                op.pricing_label(&b300),
                Some("not measured for this system, TP/EP size, SGLang version or nextn; no term"),
                "{inputs:?}"
            );
        }
        // The lane is resolved as the GDN verify ops resolve it: H200 TP4/EP4 with a
        // FlashInfer decode lane and no ReplaySSM verifies on FlashInfer (its row);
        // with ReplaySSM it is a lane H200 TP4/EP4 was not measured on.
        let tp4 = |replayssm: bool| {
            let mut op = iteration_on("h200_sxm", "state_commit", 4, 4, 3);
            op.gdn_verify_lane = Some(GdnVerifyLaneInputs {
                linear_attention_replayssm_spec: replayssm,
                ..lane_inputs(GdnVerifyLane::FlashInfer, "float32")
            });
            op
        };
        assert!((iteration_us(&tp4(false), &h200, 8) - (15.1 + 18.73 * 8.0)).abs() < 1e-9);
        assert_eq!(iteration_us(&tp4(true), &h200, 8), 0.0);
        // Every row's lane and dtype resolve from its serving flags on its system.
        for ((system, tp, ep), lane, _) in MTP_ITERATION_LANE {
            let (_root, db) = system_db(system, "0.5.23");
            let op = iteration_on(system, "host_idle", tp, ep, 3);
            assert_eq!(op.verify_lane(&db), Some(lane), "{system} TP{tp}/EP{ep}");
            assert!(
                !op.measured_requests(&db).is_empty(),
                "{system} TP{tp}/EP{ep}"
            );
        }
    }

    #[test]
    fn mtp_iteration_off_the_measured_deployments_has_no_term_or_reads_another_nextn() {
        let (_root, db) = b200_db("0.5.23");
        for part in MTP_ITERATION_PARTS {
            // Another TP size: no cell at any nextn, no term, labelled not measured.
            for op in [iteration(part, 4, 1, 3), iteration(part, 4, 1, 1)] {
                assert_eq!(op.query(&db, 32).unwrap().latency_ms, 0.0);
                assert_eq!(
                    op.pricing_label(&db),
                    Some(
                        "not measured for this system, TP/EP size, SGLang version or nextn; no term"
                    )
                );
            }
            // Another nextn of a measured deployment reads its nearest measured cell
            // at the same running requests, labelled: nextn 1 the nextn 2 cell, nextn
            // 4 and 5 the nextn 3 cell.
            for (nextn, source) in [(1, 2), (4, 3), (5, 3)] {
                let op = iteration(part, 1, 1, nextn);
                for requests in [1, 8, 30] {
                    assert_eq!(
                        iteration_us(&op, &db, requests),
                        iteration_us(&iteration(part, 1, 1, source), &db, requests),
                        "{part} nextn {nextn} at {requests} requests"
                    );
                }
                assert!(iteration_us(&op, &db, 8) > 0.0, "{part} nextn {nextn}");
                assert_eq!(op.pricing_label(&db), Some(MTP_ITERATION_OTHER_NEXTN));
                assert_eq!(
                    op.range_label(&db),
                    iteration(part, 1, 1, source).range_label(&db)
                );
            }
        }
        // The rule against the one deployment measured at both depths (B200 TP1): the
        // nextn 3 cell prices a nextn 2 iteration at +3.7..+3.9 % of the nextn 2 cell.
        for requests in [1, 8, 22] {
            let total = |nextn| -> f64 {
                MTP_ITERATION_PARTS
                    .iter()
                    .map(|part| iteration_us(&iteration(part, 1, 1, nextn), &db, requests))
                    .sum()
            };
            let ratio = total(3) / total(2);
            assert!((1.036..1.040).contains(&ratio), "{requests}: {ratio}");
        }
        // Another SGLang version.
        let (_other, v24) = b200_db("0.5.24");
        let op = iteration("sampling", 1, 1, 3);
        assert_eq!(op.query(&v24, 8).unwrap().latency_ms, 0.0);
        assert_eq!(op.pricing_label(&v24), Some(MTP_ITERATION_NOT_MEASURED));
        // An unmeasured system.
        let (_h100, h100) = system_db("h100_sxm", "0.5.23");
        assert_eq!(op.query(&h100, 8).unwrap().latency_ms, 0.0);
        // SOL prices nothing and notes nothing; an unmeasured cell has no range.
        assert_eq!(op.range_label(&v24), None);
        let sol = db.with_mode(DatabaseMode::Sol, crate::common::enums::TransferPolicy::ALL);
        assert_eq!(op.query(&sol, 8).unwrap().latency_ms, 0.0);
        assert_eq!(op.pricing_label(&sol), None);
        assert_eq!(op.range_label(&sol), None);
    }

    /// What a deployment that declares no GDN lane flag resolves to: only B200
    /// with a BF16 state lands on a measured cell. B300 and GB300 need
    /// `linear_attention_replayssm_spec`, H200 TP2/EP2 too, and H200 TP4/EP4
    /// `linear_attention_decode_backend: flashinfer` (SGLang v0.5.23 defaults).
    #[test]
    fn undeclared_gdn_lane_configs_resolve_to_the_sglang_defaults() {
        let undeclared = |dtype: &str| GdnVerifyLaneInputs {
            mamba_ssm_dtype: dtype.into(),
            linear_attention_decode_backend: None,
            linear_attention_verify_backend: None,
            linear_attention_replayssm_spec: false,
            linear_attention_prefill_backend: None,
            head_k_dim: 128,
            head_v_dim: 128,
        };
        for (system, tp, ep, dtype, lane, priced) in [
            (
                "b200_sxm",
                1,
                1,
                "bfloat16",
                GdnVerifyLane::FlashInfer,
                true,
            ),
            ("b200_sxm", 1, 1, "float32", GdnVerifyLane::Triton, false),
            (
                "b300_sxm",
                1,
                1,
                "bfloat16",
                GdnVerifyLane::FlashInfer,
                false,
            ),
            ("gb300", 1, 1, "bfloat16", GdnVerifyLane::FlashInfer, false),
            ("h200_sxm", 2, 2, "float32", GdnVerifyLane::Triton, false),
            ("h200_sxm", 4, 4, "float32", GdnVerifyLane::Triton, false),
        ] {
            let (_root, db) = system_db(system, "0.5.23");
            let mut op = iteration_on(system, "sampling", tp, ep, 3);
            op.gdn_verify_lane = Some(undeclared(dtype));
            assert_eq!(op.verify_lane(&db), Some(lane), "{system} TP{tp} {dtype}");
            assert_eq!(
                op.deployment(&db).is_some(),
                priced,
                "{system} TP{tp} {dtype}"
            );
            if !priced {
                assert_eq!(op.pricing_label(&db), Some(MTP_ITERATION_LANE_NOT_MEASURED));
            }
        }
    }

    #[test]
    fn mtp_iteration_table_rows_are_consistent() {
        let mut depths = MTP_ITERATION_TABLES.map(|table| table.nextn);
        depths.sort_unstable();
        assert_eq!(depths, [2, 3], "one table per nextn");
        for table in &MTP_ITERATION_TABLES {
            let nextn = table.nextn;
            let mut keys = table
                .cells
                .iter()
                .map(|(system, tp, ep, ..)| (*system, *tp, *ep))
                .collect::<Vec<_>>();
            keys.dedup();
            let mut unique = keys.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(
                keys.len(),
                unique.len(),
                "nextn {nextn}: one run of rows per deployment"
            );
            let mut lanes = table.lanes.iter().map(|(key, ..)| *key).collect::<Vec<_>>();
            lanes.sort_unstable();
            assert_eq!(
                lanes, unique,
                "nextn {nextn}: one served lane per deployment"
            );
            // The rows of one deployment hold ordered, disjoint ranges.
            for pair in table.cells.windows(2) {
                if (pair[0].0, pair[0].1, pair[0].2) == (pair[1].0, pair[1].1, pair[1].2) {
                    assert!(pair[0].5.1 < pair[1].5.0, "nextn {nextn}: {pair:?}");
                }
            }
            if nextn == 3 {
                assert_eq!(
                    keys.len(),
                    table.cells.len(),
                    "nextn 3: one range per deployment"
                );
            }
            for &(system, tp, ep, kernels, idle, (lo, hi)) in table.cells {
                for (part, &(fixed, per_request)) in MTP_ITERATION_PARTS.iter().zip(&kernels) {
                    // The one negative fixed part, held at 0 by the lookup.
                    let clamped = (nextn, system, tp, ep, *part, lo)
                        == (2, "gb300", 1, 1, "state_commit", 36);
                    assert!(
                        (fixed > 0.0 || clamped) && per_request >= 0.0,
                        "nextn {nextn} {system} TP{tp}/EP{ep} {part}"
                    );
                }
                assert!(
                    idle > 0.0 && lo >= 1 && lo <= hi,
                    "nextn {nextn} {system} TP{tp}/EP{ep}"
                );
            }
            for cell in table
                .per_request_from_b300
                .iter()
                .chain(table.idle_from_fpm)
            {
                assert!(
                    unique.contains(cell),
                    "nextn {nextn}: {cell:?} is a table row"
                );
            }
        }
        // The ranged nextn-2 graph and draft QSA rows are ordered and disjoint too,
        // and a verify range read from nextn 3 holds the nextn-3 cell.
        for pair in VERIFY_GRAPH_NEXTN2_US.windows(2) {
            if (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1) {
                assert!(pair[0].3 < pair[1].2, "{pair:?}");
            }
        }
        for &(system, tp, _, _, us, from_nextn3) in &VERIFY_GRAPH_NEXTN2_US {
            if from_nextn3 {
                assert!(
                    VERIFY_GRAPH_US.contains(&(system, tp, us)),
                    "{system} TP{tp}"
                );
            }
        }
        for pair in MTP_GRAPH_NEXTN2_US.windows(2) {
            if (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1) {
                assert!(pair[0].3 < pair[1].2, "{pair:?}");
            }
        }
        for pair in DRAFT_QSA_ATTENTION_NEXTN2_US.windows(2) {
            if (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1) {
                assert!(pair[0].3 < pair[1].2, "{pair:?}");
            }
        }
    }

    /// A draft decode QSA op of the test geometry at `tp_size` and `draft_nextn`.
    fn draft_qsa(tp_size: u32, draft_nextn: Option<u32>) -> Qwen38QsaOp {
        Qwen38QsaOp {
            role: "mtp_draft".into(),
            tp_size,
            draft_nextn,
            ..qsa(false)
        }
    }

    /// us of the draft decode QSA call apart from its GEMMs at `rows` requests.
    fn draft_qsa_us(db: &PerfDatabase, tp_size: u32, draft_nextn: Option<u32>, rows: u32) -> f64 {
        draft_qsa(tp_size, draft_nextn)
            .draft_attention_ms(db, rows)
            .unwrap()
            * 1000.0
    }

    /// us of one graph replay at nextn 2 and `requests` running requests (three
    /// verify tokens each).
    fn graph2_us(db: &PerfDatabase, graph: &str, requests: u32) -> f64 {
        mtp_graph(graph, 1, 2)
            .query(db, requests * 3)
            .unwrap()
            .latency_ms
            * 1000.0
    }

    /// `y0` at `x0` to `y1` at `x1`, read at `x`.
    fn between(x0: f64, y0: f64, x1: f64, y1: f64, x: f64) -> f64 {
        y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    }

    /// B200 TP1 at nextn 2 reads its one range of each term: the iteration row
    /// (extrapolated outside 1-22 requests), the draft graph terms per replay (one
    /// draft decode per draft decode graph), the nextn-3 verify graph term and the
    /// draft QSA line, held outside its rows.
    #[test]
    fn b200_tp1_nextn2_reads_its_cells() {
        let (_root, b200) = b200_db("0.5.23");
        let us = |part: &str, requests| iteration_us(&iteration(part, 1, 1, 2), &b200, requests);
        for requests in [1_u32, 5, 22, 30] {
            let r = f64::from(requests);
            assert!((us("sampling", requests) - (271.0 + 24.20 * r)).abs() < 1e-9);
            assert!((us("state_commit", requests) - (13.9 + 35.66 * r)).abs() < 1e-9);
            assert!((us("other", requests) - (65.7 + 0.78 * r)).abs() < 1e-9);
            assert!((us("host_idle", requests) - 108.8).abs() < 1e-9);
            assert!((graph2_us(&b200, "draft_extend", requests) - 85.3).abs() < 1e-9);
            assert!((graph2_us(&b200, "draft_decode", requests) - 54.7).abs() < 1e-9);
        }
        // The verify graph: the nextn-3 cell at 3-6 requests (held below), the nsys
        // term at 14-22 (held above), interpolated between 6 and 14.
        for (requests, expected) in [
            (1, 291.3),
            (6, 291.3),
            (7, between(6.0, 291.3, 14.0, 495.8, 7.0)),
            (10, between(6.0, 291.3, 14.0, 495.8, 10.0)),
            (14, 495.8),
            (22, 495.8),
            (30, 495.8),
        ] {
            assert!(
                (graph2_us(&b200, "verify", requests) - expected).abs() < 1e-9,
                "{requests}"
            );
        }
        let graph = |graph: &str| mtp_graph(graph, 1, 2).range_label(&b200);
        assert_eq!(
            graph("verify").as_deref(),
            Some(
                "measured at 3-6 requests at nextn 3 and 14-22 requests; interpolated between them; held elsewhere"
            )
        );
        for name in ["draft_extend", "draft_decode"] {
            assert_eq!(
                graph(name).as_deref(),
                Some("measured at 1-22 requests; held elsewhere")
            );
        }
        // nextn 3 notes its batch ranges where measured by batch; another version
        // has no range note.
        assert_eq!(
            mtp_graph("verify", 1, 3).range_label(&b200).as_deref(),
            Some("measured at 3, 4, 6 and 7-9 requests; interpolated between them; held elsewhere")
        );
        assert_eq!(mtp_graph("draft_decode", 1, 3).range_label(&b200), None);
        let (_other, v24) = b200_db("0.5.24");
        assert_eq!(mtp_graph("verify", 1, 2).range_label(&v24), None);
        let op = |part: &str| iteration(part, 1, 1, 2);
        assert_eq!(
            op("sampling").range_label(&b200).as_deref(),
            Some("measured at 1-22 requests; extrapolated elsewhere")
        );
        for part in &MTP_ITERATION_PARTS[..3] {
            assert_eq!(op(part).pricing_label(&b200), None, "{part}");
        }
        assert_eq!(
            op("host_idle").pricing_label(&b200),
            Some(MTP_ITERATION_IDLE_FROM_FPM_LABEL)
        );
        // One replay of the draft decode graph runs nextn - 1 = 1 decode: the term
        // is per replay, whatever the fallback's kernel count (8 per decode).
        let one_decode = Qwen38MtpGraphOp {
            fallback_kernels: 8,
            ..mtp_graph("draft_decode", 1, 2)
        };
        assert!((one_decode.query(&b200, 24).unwrap().latency_ms - 54.7e-3).abs() < 1e-12);
        for (rows, held) in [(1, 1.0), (8, 8.0), (22, 22.0), (40, 22.0)] {
            let expected = 17.38 + 1.003 * held;
            assert!((draft_qsa_us(&b200, 1, Some(2), rows) - expected).abs() < 1e-9);
        }
    }

    /// GB300 TP1 at nextn 2 holds two measured ranges, 2-12 requests (point
    /// 447619; its graph and draft QSA terms at 10-12) and 36-72 (point 447621):
    /// each term reads its range's line inside, interpolates between the two, and
    /// outside them extrapolates (iteration) or holds (graph, draft QSA).
    #[test]
    fn gb300_tp1_nextn2_interpolates_between_its_two_ranges() {
        let (_root, gb300) = system_db("gb300", "0.5.23");
        let low = [(124.5, 26.36), (163.3, 34.57), (19.4, 4.11), (96.7, 0.0)];
        let high = [(495.4, 16.95), (-60.3, 51.36), (60.2, 0.71), (19.8, 0.0)];
        let line = |(base, per): (f64, f64), r: f64| base + per * r;
        for (index, part) in MTP_ITERATION_PARTS.iter().enumerate() {
            let us =
                |requests| iteration_us(&iteration_on("gb300", part, 1, 1, 2), &gb300, requests);
            for requests in [1_u32, 2, 7, 12] {
                let r = f64::from(requests);
                assert!(
                    (us(requests) - line(low[index], r)).abs() < 1e-9,
                    "{part} {requests}"
                );
            }
            for requests in [36_u32, 50, 72, 80] {
                let r = f64::from(requests);
                assert!(
                    (us(requests) - line(high[index], r)).abs() < 1e-9,
                    "{part} {requests}"
                );
            }
            for requests in [13_u32, 24, 35] {
                let expected = between(
                    12.0,
                    line(low[index], 12.0),
                    36.0,
                    line(high[index], 36.0),
                    f64::from(requests),
                );
                assert!((us(requests) - expected).abs() < 1e-9, "{part} {requests}");
            }
        }
        let op = |part: &str| iteration_on("gb300", part, 1, 1, 2);
        assert_eq!(op("other").measured_requests(&gb300), [(2, 12), (36, 72)]);
        assert_eq!(
            op("other").range_label(&gb300).as_deref(),
            Some(
                "measured at 2-12 and 36-72 requests; interpolated between them; extrapolated elsewhere"
            )
        );
        // The 2-12 kernel parts are apportioned from the FPM total, the idle derived
        // from the FPM: both noted.
        for part in &MTP_ITERATION_PARTS[..3] {
            assert_eq!(
                op(part).pricing_label(&gb300),
                Some(MTP_ITERATION_APPORTIONED_LABEL),
                "{part}"
            );
        }
        assert_eq!(
            op("host_idle").pricing_label(&gb300),
            Some(MTP_ITERATION_IDLE_FROM_FPM_LABEL)
        );
        let low_range = MTP_ITERATION_NEXTN2_US
            .iter()
            .find(|cell| cell.0 == "gb300")
            .unwrap()
            .5;
        assert_eq!(
            low_range,
            (2, 12),
            "the apportioned label names 2-12 requests"
        );
        let graph = |graph: &str| mtp_graph(graph, 1, 2).range_label(&gb300);
        for name in ["draft_extend", "draft_decode"] {
            assert_eq!(
                graph(name).as_deref(),
                Some(
                    "measured at 10-12 and 36-72 requests; interpolated between them; held elsewhere"
                )
            );
        }
        assert_eq!(
            graph("verify").as_deref(),
            Some("measured at 2 requests at nextn 3; held elsewhere")
        );
        // Graph terms: flat at 10-12 (held below), the draft decode a line at 36-72
        // (held above), interpolated between; the verify graph keeps its nextn-3 cell.
        let decode_high = |r: f64| 38.99 + 0.865 * r;
        for (requests, extend, decode) in [
            (1, 86.7, 52.6),
            (12, 86.7, 52.6),
            (36, 104.9, decode_high(36.0)),
            (60, 104.9, decode_high(60.0)),
            (90, 104.9, decode_high(72.0)),
            (
                24,
                between(12.0, 86.7, 36.0, 104.9, 24.0),
                between(12.0, 52.6, 36.0, decode_high(36.0), 24.0),
            ),
        ] {
            assert!((graph2_us(&gb300, "draft_extend", requests) - extend).abs() < 1e-9);
            assert!((graph2_us(&gb300, "draft_decode", requests) - decode).abs() < 1e-9);
            assert!((graph2_us(&gb300, "verify", requests) - 267.1).abs() < 1e-9);
        }
        // Draft QSA: 29.86 at 10-12 (held below), 50.78 at 36 rows, the line at
        // 37-72 (held above), interpolated from 12 to 36.
        for (rows, expected) in [
            (2, 29.86),
            (12, 29.86),
            (24, between(12.0, 29.86, 36.0, 50.78, 24.0)),
            (36, 50.78),
            (37, 39.61 + 0.686 * 37.0),
            (72, 39.61 + 0.686 * 72.0),
            (90, 39.61 + 0.686 * 72.0),
        ] {
            assert!(
                (draft_qsa_us(&gb300, 1, Some(2), rows) - expected).abs() < 1e-9,
                "{rows}"
            );
        }
    }

    /// nextn 3 keeps its cells on the systems that gained nextn-2 cells, and a
    /// draft QSA op serialized without `draft_nextn` reads the nextn-3 cell.
    #[test]
    fn nextn3_keeps_its_cells_beside_the_nextn2_cells() {
        let (_b200, b200) = b200_db("0.5.23");
        let (_gb300, gb300) = system_db("gb300", "0.5.23");
        let graph = |db: &PerfDatabase, graph: &str, batch: u32| {
            mtp_graph(graph, 1, 3).query(db, batch).unwrap().latency_ms * 1000.0
        };
        // B200 TP1 reads its verify term by batch (1, 12 and 72 requests), GB300
        // TP1 its cell.
        for (db, extend, decode, verify) in [
            (&b200, 67.7, 94.9, [277.4, 430.2, 430.2]),
            (&gb300, 63.8, 72.9, [267.1; 3]),
        ] {
            for (batch, verify) in [4, 48, 288].into_iter().zip(verify) {
                assert!((graph(db, "draft_extend", batch) - extend).abs() < 1e-9);
                assert!((graph(db, "draft_decode", batch) - decode).abs() < 1e-9);
                assert!((graph(db, "verify", batch) - verify).abs() < 1e-9);
            }
        }
        for draft_nextn in [Some(3), None] {
            for (rows, held) in [(1, 3.0), (6, 6.0), (20, 9.0)] {
                let expected = 14.02 + 1.268 * held;
                assert!((draft_qsa_us(&b200, 1, draft_nextn, rows) - expected).abs() < 1e-9);
            }
            assert!((draft_qsa_us(&gb300, 1, draft_nextn, 50) - 16.47).abs() < 1e-9);
        }
        let gb300_us = |part: &str, requests| {
            iteration_us(&iteration_on("gb300", part, 1, 1, 3), &gb300, requests)
        };
        assert!((gb300_us("sampling", 4) - (216.6 + 30.22 * 4.0)).abs() < 1e-9);
        assert!((gb300_us("state_commit", 4) - (12.6 + 49.01 * 4.0)).abs() < 1e-9);
        assert!((gb300_us("other", 4) - (60.0 + 1.43 * 4.0)).abs() < 1e-9);
        assert!((gb300_us("host_idle", 4) - 114.0).abs() < 1e-9);
        let op = iteration_on("gb300", "host_idle", 1, 1, 3);
        assert_eq!(op.pricing_label(&gb300), None);
        assert_eq!(
            op.range_label(&gb300).as_deref(),
            Some("measured at 2 requests; extrapolated elsewhere")
        );
        // An op serialized before `draft_nextn` existed reads None.
        let mut json = serde_json::to_value(draft_qsa(1, Some(2))).unwrap();
        json.as_object_mut().unwrap().remove("draft_nextn");
        let legacy: Qwen38QsaOp = serde_json::from_value(json).unwrap();
        assert_eq!(legacy.draft_nextn, None);
        assert_eq!(
            legacy.draft_attention_ms(&b200, 6),
            draft_qsa(1, Some(3)).draft_attention_ms(&b200, 6)
        );
    }

    /// Every nextn-3 price is bit-identical to the single-range formulas the
    /// lookups used before the nextn-2 ranges: per iteration part `fixed +
    /// per_request * requests` (idle flat), per graph its flat cell, per draft QSA
    /// cell `base + per_row * clamp(rows)`, at every cell and over a dense grid of
    /// batches, including fractional requests.
    #[test]
    fn nextn3_prices_are_bit_identical_to_the_single_range_formulas() {
        for &((system, tp, ep), ..) in &MTP_ITERATION_LANE {
            let (_root, db) = system_db(system, "0.5.23");
            let cell = MTP_ITERATION_US
                .iter()
                .find(|c| (c.0, c.1, c.2) == (system, tp, ep))
                .unwrap();
            for (index, part) in MTP_ITERATION_PARTS.iter().enumerate() {
                let op = iteration_on(system, part, tp, ep, 3);
                for batch in 0..=400 {
                    let requests = f64::from(batch) / 4.0;
                    let expected = match cell.3.get(index) {
                        Some((fixed, per_request)) => fixed + per_request * requests,
                        None => cell.4,
                    };
                    let got = op.query(&db, batch).unwrap().latency_ms;
                    assert_eq!(
                        got.to_bits(),
                        (expected / 1000.0).to_bits(),
                        "{system} {part} {batch}"
                    );
                }
            }
        }
        let by_batch = |table: &[GraphBatchRange], system: &str, tp: u32| {
            table.iter().any(|cell| (cell.0, cell.1) == (system, tp))
        };
        for &(system, tp, extend, decode) in &MTP_GRAPH_US {
            let (_root, db) = system_db(system, "0.5.23");
            for batch in [0, 1, 4, 37, 400] {
                for (graph, us) in [("draft_extend", extend), ("draft_decode", decode)] {
                    if graph == "draft_decode"
                        && by_batch(&DRAFT_DECODE_GRAPH_BY_BATCH_US, system, tp)
                    {
                        continue;
                    }
                    let got = mtp_graph(graph, tp, 3)
                        .query(&db, batch)
                        .unwrap()
                        .latency_ms;
                    assert_eq!(
                        got.to_bits(),
                        (us / 1000.0).to_bits(),
                        "{system} TP{tp} {graph}"
                    );
                }
            }
        }
        for &(system, tp, us) in VERIFY_GRAPH_US
            .iter()
            .chain(VERIFY_GRAPH_UNMEASURED.iter().map(|(c, _)| c))
        {
            if by_batch(&VERIFY_GRAPH_BY_BATCH_US, system, tp) {
                continue;
            }
            let (_root, db) = system_db(system, "0.5.23");
            let got = mtp_graph("verify", tp, 3)
                .query(&db, 12)
                .unwrap()
                .latency_ms;
            assert_eq!(
                got.to_bits(),
                (us / 1000.0).to_bits(),
                "{system} TP{tp} verify"
            );
        }
        for &(system, tp, lo, hi, base, per_row) in &DRAFT_QSA_ATTENTION_US {
            // B300 TP1 has two ranges (tested with the batch ranges).
            if DRAFT_QSA_ATTENTION_US
                .iter()
                .filter(|cell| (cell.0, cell.1) == (system, tp))
                .count()
                > 1
            {
                continue;
            }
            let (_root, db) = system_db(system, "0.5.23");
            for rows in 0..=100 {
                let expected = (base + per_row * f64::from(rows.clamp(lo, hi))) / 1000.0;
                for draft_nextn in [None, Some(3), Some(4)] {
                    let got = draft_qsa(tp, draft_nextn)
                        .draft_attention_ms(&db, rows)
                        .unwrap();
                    assert_eq!(got.to_bits(), expected.to_bits(), "{system} TP{tp} {rows}");
                }
            }
        }
    }

    /// The nextn-3 batch ranges: the verify term of H200 TP4/EP4, B200 TP1 and B300
    /// TP1 and the B300 TP1 draft decode graph term and draft QSA, flat or linear
    /// inside a range, interpolated between two and held outside; the ranges are
    /// ordered and disjoint, and the provenance names them.
    #[test]
    fn nextn3_batch_ranges_price_their_measured_batches() {
        for table in [
            &VERIFY_GRAPH_BY_BATCH_US[..],
            &DRAFT_DECODE_GRAPH_BY_BATCH_US[..],
        ] {
            for pair in table.windows(2) {
                if (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1) {
                    assert!(pair[0].3 < pair[1].2, "{pair:?}");
                }
            }
        }
        for pair in DRAFT_QSA_ATTENTION_US.windows(2) {
            if (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1) {
                assert!(pair[0].3 < pair[1].2, "{pair:?}");
            }
        }
        let graph = |db: &PerfDatabase, graph: &str, tp: u32, requests: u32| {
            mtp_graph(graph, tp, 3)
                .query(db, requests * 4)
                .unwrap()
                .latency_ms
                * 1000.0
        };
        let between =
            |x0: f64, y0: f64, x1: f64, y1: f64, x: f64| y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        let (_h200, h200) = system_db("h200_sxm", "0.5.23");
        for (requests, expected) in [
            (1, 708.9),
            (2, between(1.0, 708.9, 4.0, 766.8, 2.0)),
            (3, between(1.0, 708.9, 4.0, 766.8, 3.0)),
            (4, 766.8),
            (5, 1008.2),
            (12, 1008.2),
        ] {
            assert!(
                (graph(&h200, "verify", 4, requests) - expected).abs() < 1e-9,
                "{requests}"
            );
        }
        // Batch 1 is a quarter request: held at the 1-request value.
        let quarter = mtp_graph("verify", 4, 3)
            .query(&h200, 1)
            .unwrap()
            .latency_ms
            * 1000.0;
        assert!((quarter - 708.9).abs() < 1e-9);
        // H200 TP2/EP2 keeps its cell.
        assert!((graph(&h200, "verify", 2, 3) - 926.9).abs() < 1e-9);
        let (_b200, b200) = b200_db("0.5.23");
        for (requests, expected) in [
            (1, 277.4),
            (3, 277.4),
            (4, 290.8),
            (5, (290.8 + 291.3) / 2.0),
            (6, 291.3),
            (7, 430.2),
            (20, 430.2),
        ] {
            assert!(
                (graph(&b200, "verify", 1, requests) - expected).abs() < 1e-9,
                "{requests}"
            );
        }
        let (_b300, b300) = system_db("b300_sxm", "0.5.23");
        for (requests, expected) in [
            (1, 263.3),
            (2, 362.9),
            (5, 365.2),
            (6, 377.4),
            (7, 453.8),
            (80, 453.8),
        ] {
            assert!(
                (graph(&b300, "verify", 1, requests) - expected).abs() < 1e-9,
                "{requests}"
            );
        }
        let line = |requests: f64| 76.39 + 3.339 * requests;
        for (requests, expected) in [
            (1, 81.8),
            (2, line(2.0)),
            (8, line(8.0)),
            (9, 105.1),
            (40, 105.1),
        ] {
            assert!(
                (graph(&b300, "draft_decode", 1, requests) - expected).abs() < 1e-9,
                "{requests}"
            );
        }
        // Between 8 and 9 requests (34 verify tokens) the two ranges are interpolated.
        let half = mtp_graph("draft_decode", 1, 3)
            .query(&b300, 34)
            .unwrap()
            .latency_ms
            * 1000.0;
        assert!((half - between(8.0, line(8.0), 9.0, 105.1, 8.5)).abs() < 1e-9);
        // The draft extend and B300 TP4/EP4 keep their cells.
        assert!((graph(&b300, "draft_extend", 1, 4) - 78.2).abs() < 1e-9);
        assert!((graph(&b300, "verify", 4, 1) - 258.9).abs() < 1e-9);
        assert!((graph(&b300, "draft_decode", 4, 1) - 101.5).abs() < 1e-9);
        let qsa = |rows: f64| 17.97 + 0.827 * rows;
        for draft_nextn in [None, Some(3)] {
            for (rows, expected) in [
                (0, 15.52),
                (1, 15.52),
                (2, qsa(2.0)),
                (8, qsa(8.0)),
                (9, 8.14 + 1.809 * 9.0),
                (20, 8.14 + 1.809 * 12.0),
            ] {
                assert!(
                    (draft_qsa_us(&b300, 1, draft_nextn, rows) - expected).abs() < 1e-9,
                    "{rows}"
                );
            }
        }
        assert_eq!(
            mtp_graph("verify", 4, 3).range_label(&h200).as_deref(),
            Some("measured at 1, 4 and 5-10 requests; interpolated between them; held elsewhere")
        );
        assert_eq!(
            mtp_graph("verify", 1, 3).range_label(&b300).as_deref(),
            Some(
                "measured at 1, 2, 3, 4, 5, 6 and 7-12 requests; interpolated between them; held elsewhere; 1 request from a BF16 KV cache, the others FP8"
            )
        );
        assert_eq!(
            mtp_graph("draft_decode", 1, 3)
                .range_label(&b300)
                .as_deref(),
            Some(
                "measured at 1, 2-8 and 9-12 requests; interpolated between them; held elsewhere; 1 request from a BF16 KV cache, the others FP8"
            )
        );
        for (db, tp) in [(&b300, 4), (&h200, 2)] {
            assert_eq!(mtp_graph("verify", tp, 3).range_label(db), None);
        }
        assert_eq!(mtp_graph("draft_extend", 1, 3).range_label(&b300), None);
        let (_gb300, gb300) = system_db("gb300", "0.5.23");
        assert_eq!(mtp_graph("verify", 1, 3).range_label(&gb300), None);
    }

    /// At nextn 2 every system and TP without a nextn-2 cell reads its nextn-3 cells:
    /// the draft extend, the verify graph and the iteration as measured there at the
    /// same running requests, the draft decode graph at half (one draft decode
    /// against two), and the draft QSA its nextn-3 cell. Other depths on the nextn-2
    /// systems read their nearest measured depth the same way; another SGLang
    /// version keeps the kernel count and has no iteration term.
    #[test]
    fn nextn_without_a_cell_reads_the_nearest_measured_nextn() {
        // A graph term at `nextn` equals the `source` term at the same running
        // requests times `scale`.
        let derived =
            |db: &PerfDatabase, graph: &str, tp: u32, nextn: u32, source: u32, scale: f64| {
                for requests in [1, 6, 20] {
                    let us = |nextn: u32| {
                        mtp_graph(graph, tp, nextn)
                            .query(db, requests * (nextn + 1))
                            .unwrap()
                            .latency_ms
                    };
                    assert!(
                        (us(nextn) - us(source) * scale).abs() < 1e-12,
                        "{} TP{tp} nextn {nextn} {graph} at {requests} requests",
                        db.system
                    );
                }
                assert!(
                    mtp_graph(graph, tp, nextn)
                        .range_label(db)
                        .is_some_and(|label| label.starts_with(MTP_GRAPH_OTHER_NEXTN_LABEL)),
                    "{} TP{tp} nextn {nextn} {graph}",
                    db.system
                );
            };
        let fallback = |db: &PerfDatabase, graph: &str, tp: u32, nextn: u32, kernels: u32| {
            let op = Qwen38MtpGraphOp {
                fallback_kernels: kernels,
                ..mtp_graph(graph, tp, nextn)
            };
            assert_eq!(
                op.query(db, 24).unwrap().latency_ms,
                query_mem_op(db, 0.0).scaled(f64::from(kernels)).latency_ms,
                "{} TP{tp} nextn {nextn} {graph}",
                db.system
            );
        };
        let has_nextn2 = |system: &str, tp: u32| {
            MTP_GRAPH_NEXTN2_US
                .iter()
                .any(|cell| (cell.0, cell.1) == (system, tp))
        };
        for &(system, tp, ..) in &MTP_GRAPH_US {
            if has_nextn2(system, tp) {
                continue;
            }
            let (_root, db) = system_db(system, "0.5.23");
            for (graph, scale) in [
                ("draft_extend", 1.0),
                ("draft_decode", 0.5),
                ("verify", 1.0),
            ] {
                derived(&db, graph, tp, 2, 3, scale);
            }
        }
        for &(system, tp, ..) in &DRAFT_QSA_ATTENTION_US {
            if DRAFT_QSA_ATTENTION_NEXTN2_US
                .iter()
                .any(|cell| (cell.0, cell.1) == (system, tp))
            {
                continue;
            }
            let (_root, db) = system_db(system, "0.5.23");
            for rows in [1, 4, 16, 64] {
                let nextn3 = draft_qsa(tp, None).draft_attention_ms(&db, rows);
                assert!(nextn3.is_some(), "{system} TP{tp}");
                assert_eq!(draft_qsa(tp, Some(2)).draft_attention_ms(&db, rows), nextn3);
            }
        }
        for &((system, tp, ep), ..) in &MTP_ITERATION_LANE {
            if MTP_ITERATION_NEXTN2_LANE
                .iter()
                .any(|(key, ..)| *key == (system, tp, ep))
            {
                continue;
            }
            let (_root, db) = system_db(system, "0.5.23");
            for part in MTP_ITERATION_PARTS {
                let op = iteration_on(system, part, tp, ep, 2);
                let nextn3 = iteration_on(system, part, tp, ep, 3);
                assert_eq!(iteration_us(&op, &db, 8), iteration_us(&nextn3, &db, 8));
                assert_eq!(op.pricing_label(&db), Some(MTP_ITERATION_OTHER_NEXTN));
                assert_eq!(op.range_label(&db), nextn3.range_label(&db));
            }
        }
        // B200 TP1 and GB300 TP1 at another depth: nextn 1 reads the nextn-2 cells
        // (no draft decode), nextn 4 the nextn-3 cells (three draft decodes against
        // two); the draft QSA reads the nextn-3 cell.
        for system in ["b200_sxm", "gb300"] {
            let (_root, db) = system_db(system, "0.5.23");
            for (nextn, source) in [(1, 2), (4, 3)] {
                derived(&db, "draft_extend", 1, nextn, source, 1.0);
                derived(
                    &db,
                    "draft_decode",
                    1,
                    nextn,
                    source,
                    f64::from(nextn - 1) / f64::from(source - 1),
                );
                derived(&db, "verify", 1, nextn, source, 1.0);
                for part in MTP_ITERATION_PARTS {
                    let op = iteration_on(system, part, 1, 1, nextn);
                    let measured = iteration_on(system, part, 1, 1, source);
                    assert_eq!(iteration_us(&op, &db, 8), iteration_us(&measured, &db, 8));
                    assert_eq!(op.pricing_label(&db), Some(MTP_ITERATION_OTHER_NEXTN));
                }
                assert_eq!(
                    draft_qsa(1, Some(nextn)).draft_attention_ms(&db, 6),
                    draft_qsa(1, None).draft_attention_ms(&db, 6)
                );
            }
            // Another SGLang version at nextn 2: no cell of any kind.
            let (_other, v24) = system_db(system, "0.5.24");
            fallback(&v24, "draft_extend", 1, 2, 26);
            fallback(&v24, "verify", 1, 2, 0);
            assert_eq!(draft_qsa(1, Some(2)).draft_attention_ms(&v24, 6), None);
            let op = iteration_on(system, "sampling", 1, 1, 2);
            assert_eq!(op.query(&v24, 24).unwrap().latency_ms, 0.0);
            assert_eq!(op.pricing_label(&v24), Some(MTP_ITERATION_NOT_MEASURED));
        }
        // A nextn-2 deployment on another lane (B200 with an FP32 state and no lane
        // flag verifies on Triton): no term, and the lane is blamed.
        let (_b200, b200) = b200_db("0.5.23");
        let mut triton = iteration_on("b200_sxm", "sampling", 1, 1, 2);
        triton.gdn_verify_lane = Some(GdnVerifyLaneInputs {
            mamba_ssm_dtype: "float32".into(),
            linear_attention_decode_backend: None,
            linear_attention_verify_backend: None,
            linear_attention_replayssm_spec: false,
            linear_attention_prefill_backend: None,
            head_k_dim: 128,
            head_v_dim: 128,
        });
        assert_eq!(triton.verify_lane(&b200), Some(GdnVerifyLane::Triton));
        assert_eq!(triton.query(&b200, 24).unwrap().latency_ms, 0.0);
        assert_eq!(
            triton.pricing_label(&b200),
            Some(MTP_ITERATION_LANE_NOT_MEASURED)
        );
    }

    /// Each kernel part is held at 0 or more. The GB300 TP1 nextn-2 state commit
    /// line of 36-72 requests (-60.3 + 51.36 us per request) is negative below 1.2
    /// requests; the 2-12 row below it keeps every batch positive, and the bound
    /// holds a line extrapolated below its range at 0.
    #[test]
    fn mtp_iteration_kernel_parts_are_held_at_zero() {
        let (_root, gb300) = system_db("gb300", "0.5.23");
        for part in MTP_ITERATION_PARTS {
            let op = iteration_on("gb300", part, 1, 1, 2);
            for batch in 0..=300 {
                assert!(
                    op.query(&gb300, batch).unwrap().latency_ms >= 0.0,
                    "{part} {batch}"
                );
            }
        }
        let high = MTP_ITERATION_NEXTN2_US
            .iter()
            .find(|cell| cell.0 == "gb300" && cell.5 == (36, 72))
            .unwrap();
        let commit = [(36, 72, high.3[1].0, high.3[1].1)];
        let at =
            |requests: f64, kernel| iteration_part_us(commit.iter().copied(), requests, kernel);
        assert!(at(1.0, false).unwrap() < 0.0);
        assert_eq!(at(1.0, true), Some(0.0));
        assert_eq!(at(0.0, true), Some(0.0));
        assert!((at(2.0, true).unwrap() - (-60.3 + 51.36 * 2.0)).abs() < 1e-9);
        // The host idle is not a kernel part and is never held.
        assert_eq!(
            iteration_part_us([(1, 1, -1.0, 0.0)].into_iter(), 1.0, false),
            Some(-1.0)
        );
    }

    fn host(tp_size: u32) -> Qwen38PrefillHostOp {
        Qwen38PrefillHostOp {
            name: "context_host_launch".into(),
            tp_size,
            moe_ep_size: 1,
            cuda_graph_backend_prefill: Some(PrefillCudaGraphBackend::Breakable),
        }
    }

    fn with_backend(backend: Option<PrefillCudaGraphBackend>) -> Qwen38PrefillHostOp {
        Qwen38PrefillHostOp {
            cuda_graph_backend_prefill: backend,
            ..host(1)
        }
    }

    #[test]
    fn prefill_host_floor_reads_the_launch_table() {
        let (_root, db) = b200_db("0.5.23");
        // B200 TP1: 1511 launches below 128 new tokens, 1695 from 128, 20.4 us each.
        assert!((host(1).host_ms(&db, 32) - 1511.0 * 0.0204).abs() < 1e-9);
        assert!((host(1).host_ms(&db, 128) - 1695.0 * 0.0204).abs() < 1e-9);
        assert_eq!(host(1).query(&db, 4096).unwrap().source, Source::Empirical);
        assert_eq!(host(1).pricing_label(&db), None);
        // B200 TP2 has its own row; TP4 and other expert-parallel sizes have none.
        assert!((host(2).host_ms(&db, 4096) - 1816.0 * 0.025).abs() < 1e-9);
        assert_eq!(host(4).host_ms(&db, 4096), 0.0);
        let mut ep2 = host(1);
        ep2.moe_ep_size = 2;
        assert_eq!(ep2.host_ms(&db, 4096), 0.0);
        // Under SOL the floor is 0.
        let sol = b200_db("0.5.23")
            .1
            .with_mode(DatabaseMode::Sol, crate::common::enums::TransferPolicy::ALL);
        assert_eq!(host(1).query(&sol, 4096).unwrap().latency_ms, 0.0);
        // Measured on SGLang 0.5.23 only.
        let (_other, db) = b200_db("0.5.24");
        assert_eq!(host(1).host_ms(&db, 4096), 0.0);
    }

    /// A stand-in eager row for B200 TP1 (not a measurement): 100 launches
    /// below 128 tokens, 200 from 128, 10 us each.
    const TEST_EAGER: [LaunchCost; 1] = [("b200_sxm", 1, 1, 100, 200, 10.0)];

    #[test]
    fn prefill_graph_backend_selects_the_launch_row() {
        use PrefillCudaGraphBackend::{Breakable, Disabled, Full};
        let breakable = &PREFILL_LAUNCH_COST[0];
        assert_eq!(breakable.0, "b200_sxm");
        let select = |backend, eager: &'static [LaunchCost]| {
            with_backend(backend)
                .select_row("b200_sxm", &PREFILL_LAUNCH_COST, eager)
                .map(|(row, label)| (*row, label))
        };
        // Disabled with an eager row reads it, unlabelled.
        assert_eq!(
            select(Some(Disabled), &TEST_EAGER),
            Some((TEST_EAGER[0], None))
        );
        // Disabled without one reads the breakable row, labelled.
        assert_eq!(
            select(Some(Disabled), &[]),
            Some((*breakable, Some(EAGER_PREFILL_NOT_MEASURED)))
        );
        // Breakable reads the breakable row, never the eager one.
        assert_eq!(
            select(Some(Breakable), &TEST_EAGER),
            Some((*breakable, None))
        );
        // Full and an unknown backend read the breakable row, labelled.
        assert_eq!(
            select(Some(Full), &TEST_EAGER),
            Some((*breakable, Some(FULL_PREFILL_GRAPH_NOT_MEASURED)))
        );
        assert_eq!(
            select(None, &TEST_EAGER),
            Some((*breakable, Some(PREFILL_GRAPH_BACKEND_UNKNOWN)))
        );
        // No row for the system: no floor and no label, whatever the backend.
        for backend in [None, Some(Breakable), Some(Full), Some(Disabled)] {
            assert_eq!(
                with_backend(backend).select_row("gb200", &PREFILL_LAUNCH_COST, &TEST_EAGER),
                None
            );
        }
        // The eager row prices with the same token switch.
        assert!((row_ms(&TEST_EAGER[0], 32) - 1.0).abs() < 1e-12);
        assert!((row_ms(&TEST_EAGER[0], 128) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn unmeasured_prefill_graph_backends_price_breakable_and_say_so() {
        use PrefillCudaGraphBackend::{Breakable, Disabled, Full};
        // B200 TP2 has a breakable row and no eager row.
        assert!(
            PREFILL_EAGER_LAUNCH_COST
                .iter()
                .all(|row| !(row.0 == "b200_sxm" && row.1 == 2))
        );
        let (_root, db) = b200_db("0.5.23");
        let breakable = host(2).host_ms(&db, 4096);
        assert!(breakable > 0.0);
        for (backend, label) in [
            (Some(Breakable), None),
            (Some(Disabled), Some(EAGER_PREFILL_NOT_MEASURED)),
            (Some(Full), Some(FULL_PREFILL_GRAPH_NOT_MEASURED)),
            (None, Some(PREFILL_GRAPH_BACKEND_UNKNOWN)),
        ] {
            let mut op = with_backend(backend);
            op.tp_size = 2;
            assert_eq!(op.host_ms(&db, 4096), breakable, "{backend:?}");
            assert_eq!(op.pricing_label(&db), label, "{backend:?}");
            let result = op.query(&db, 4096).unwrap();
            assert_eq!(result.latency_ms, breakable);
            let source = if label.is_some() {
                Source::Estimated
            } else {
                Source::Empirical
            };
            assert_eq!(result.source, source, "{backend:?}");
        }
        // No floor carries no label: SOL, another version, another TP size.
        let sol = b200_db("0.5.23")
            .1
            .with_mode(DatabaseMode::Sol, crate::common::enums::TransferPolicy::ALL);
        assert_eq!(with_backend(None).pricing_label(&sol), None);
        assert_eq!(
            with_backend(None).query(&sol, 4096).unwrap().source,
            Source::Empirical
        );
        let (_other, newer) = b200_db("0.5.24");
        assert_eq!(with_backend(None).pricing_label(&newer), None);
        let mut tp4 = with_backend(None);
        tp4.tp_size = 4;
        assert_eq!(tp4.pricing_label(&db), None);
    }

    #[test]
    fn b200_tp1_disabled_reads_the_measured_eager_row() {
        let (_root, db) = b200_db("0.5.23");
        let op = with_backend(Some(PrefillCudaGraphBackend::Disabled));
        assert!((op.host_ms(&db, 32) - 2971.0 * 40.0 / 1000.0).abs() < 1e-9);
        assert!((op.host_ms(&db, 4096) - 3008.0 * 40.0 / 1000.0).abs() < 1e-9);
        assert_eq!(op.pricing_label(&db), None);
        assert_eq!(op.query(&db, 4096).unwrap().source, Source::Empirical);
        // The breakable row of the same deployment is unchanged.
        assert!((host(1).host_ms(&db, 4096) - 1695.0 * 20.4 / 1000.0).abs() < 1e-9);
    }

    #[test]
    fn prefill_host_op_serde_keeps_the_backend_and_reads_ops_without_it() {
        let op = with_backend(Some(PrefillCudaGraphBackend::Disabled));
        let json = serde_json::to_value(&op).unwrap();
        assert_eq!(json["cuda_graph_backend_prefill"], "disabled");
        assert_eq!(
            serde_json::from_value::<Qwen38PrefillHostOp>(json).unwrap(),
            op
        );
        // An unknown backend round-trips as null.
        let unknown = with_backend(None);
        let json = serde_json::to_value(&unknown).unwrap();
        assert!(json["cuda_graph_backend_prefill"].is_null());
        assert_eq!(
            serde_json::from_value::<Qwen38PrefillHostOp>(json).unwrap(),
            unknown
        );
        // An op serialized before the field existed loads as unknown.
        let legacy: Qwen38PrefillHostOp = serde_json::from_value(serde_json::json!({
            "name": "context_host_launch",
            "tp_size": 1,
            "moe_ep_size": 1,
        }))
        .unwrap();
        assert_eq!(legacy, unknown);
        // Only SGLang's three values parse.
        let err = serde_json::from_value::<Qwen38PrefillHostOp>(serde_json::json!({
            "name": "context_host_launch",
            "tp_size": 1,
            "moe_ep_size": 1,
            "cuda_graph_backend_prefill": "tc_piecewise",
        }))
        .unwrap_err();
        assert!(err.to_string().contains("unknown variant"), "{err}");
    }

    #[test]
    fn floored_prefill_exposes_part_of_the_host_time_only_when_gpu_bound() {
        // Host-bound: the GPU work hides behind the launches.
        assert_eq!(floored_prefill_ms(10.0, 35.0), 35.0);
        // GPU-bound: a measured share of the host time stays exposed.
        assert!(
            (floored_prefill_ms(50.0, 35.0) - (50.0 + PREFILL_HOST_EXPOSED * 35.0)).abs() < 1e-12
        );
        // The crossover is continuous.
        assert!(
            (floored_prefill_ms(35.0 * (1.0 - PREFILL_HOST_EXPOSED), 35.0) - 35.0).abs() < 1e-12
        );
        // No floor leaves the GPU time unchanged.
        assert_eq!(floored_prefill_ms(50.0, 0.0), 50.0);
    }

    #[test]
    fn context_walk_combines_the_floor_with_the_other_ops() {
        use crate::operators::Op;
        use crate::operators::elementwise::ElementwiseOp;
        use crate::perfmodel::session::{ContextOpFilter, run_context_ops_with};
        let (_root, db) = b200_db("0.5.23");
        // 10,000 zero-payload memory ops at the 3 us constant: G = 30 ms.
        let mut gpu = ElementwiseOp::new("context_glue", 0.0);
        gpu.scale_factor = 10_000.0;
        let gpu = Op::Elementwise(gpu);
        let floor = Op::Qwen38PrefillHost(host(1));
        let g = gpu
            .query(
                &db,
                &crate::perfmodel::session::context_op_runtime(&gpu, 1, 4096, 0, 1.0, None),
            )
            .unwrap()
            .latency_ms;
        let h = 1695.0 * 0.0204;
        let ops = vec![gpu.clone(), floor.clone()];
        let mut seen = Vec::new();
        let total =
            run_context_ops_with(&ops, &db, 1, 4096, 0, 1.0, ContextOpFilter::All, |op, r| {
                seen.push((op.name().to_owned(), r.latency_ms))
            })
            .unwrap();
        assert!((total - floored_prefill_ms(g, h)).abs() < 1e-9);
        // The floor reports its share, so the per-op values sum to the step.
        assert_eq!(seen[1].0, "context_host_launch");
        assert!((seen[0].1 + seen[1].1 - total).abs() < 1e-9);
        // A partial walk has no floor.
        let partial = run_context_ops_with(
            &ops,
            &db,
            1,
            4096,
            0,
            1.0,
            ContextOpFilter::SkipContextAttention,
            |_, _| {},
        )
        .unwrap();
        assert!((partial - g).abs() < 1e-9);
        // The floor must be the last context op.
        let err = run_context_ops_with(
            &[floor, gpu],
            &db,
            1,
            4096,
            0,
            1.0,
            ContextOpFilter::All,
            |_, _| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("must be the last context op"));
    }

    type ModuleRow = (&'static str, &'static str, &'static str, i64, i64, i64, f64);

    /// A database for `system` (its packaged spec, SGLang 0.5.23) holding
    /// these Qwen3.8 module rows of the TP2 test geometry.
    pub(crate) fn module_db(system: &str, rows: &[ModuleRow]) -> (tempfile::TempDir, PerfDatabase) {
        let root = tempfile::tempdir().unwrap();
        let spec = format!("{system}.yaml");
        std::fs::copy(crate::test_systems::path(&spec), root.path().join(&spec)).unwrap();
        let dir = root
            .path()
            .join("data")
            .join(system)
            .join("qwen38/sglang/0.5.23");
        std::fs::create_dir_all(&dir).unwrap();
        crate::perf_database::qwen38::tests::write_rows(
            &dir.join(crate::perf_database::qwen38::BASENAME),
            rows,
        );
        let db = PerfDatabase::load(root.path(), system, "sglang", "0.5.23").unwrap();
        (root, db)
    }

    /// Target decode rows at 32 and 40 query rows, KV lengths 2048 and 65536.
    pub(crate) const DECODE_ROWS: [ModuleRow; 4] = [
        ("qsa", "generation", "target", 32, 0, 2048, 0.060),
        ("qsa", "generation", "target", 32, 0, 65536, 0.200),
        ("qsa", "generation", "target", 40, 0, 2048, 0.070),
        ("qsa", "generation", "target", 40, 0, 65536, 0.240),
    ];

    /// Indexer score-kernel rows `(R, L_short, L_long)` at 32 (control) and
    /// 40 query rows.
    pub(crate) const INDEXER_ROWS: [ModuleRow; 6] = [
        ("qsa_indexer", "generation", "target", 32, 2048, 8192, 0.008),
        (
            "qsa_indexer",
            "generation",
            "target",
            32,
            2048,
            65536,
            0.012,
        ),
        ("qsa_indexer", "generation", "target", 40, 2048, 8192, 0.010),
        (
            "qsa_indexer",
            "generation",
            "target",
            40,
            2048,
            65536,
            0.050,
        ),
        (
            "qsa_indexer",
            "generation",
            "target",
            40,
            32768,
            32768,
            0.030,
        ),
        (
            "qsa_indexer",
            "generation",
            "target",
            40,
            32768,
            65536,
            0.045,
        ),
    ];

    fn decode_ctx(rows: u32, mean_kv: u32, max_decode_kv: u32) -> RuntimeContext {
        RuntimeContext {
            batch_size: rows,
            num_tokens: rows,
            s: mean_kv,
            max_decode_kv,
            ..RuntimeContext::default()
        }
    }

    #[test]
    fn indexer_cta_switch_rows_follow_the_sm_count() {
        // ceil(SMs / 4) for 132, 148 and 152 SMs.
        assert_eq!(indexer_cta_switch_rows("h200_sxm"), Some(33));
        assert_eq!(indexer_cta_switch_rows("b200_sxm"), Some(37));
        assert_eq!(indexer_cta_switch_rows("b300_sxm"), Some(37));
        assert_eq!(indexer_cta_switch_rows("gb300"), Some(38));
        assert_eq!(indexer_cta_switch_rows("h100_sxm"), None);
    }

    #[test]
    fn b300_target_decode_reads_grid_rows_on_its_side_of_the_cta_switch() {
        let (_root, db) = module_db("b300_sxm", &DECODE_ROWS);
        // The oracle: the reader's boundary hold on a grid holding only one
        // side's rows.
        let (_below, below) = module_db("b300_sxm", &DECODE_ROWS[..2]);
        let (_above, above) = module_db("b300_sxm", &DECODE_ROWS[2..]);
        let op = qsa(false);
        let at = |db: &PerfDatabase, rows, kv| {
            op.query(db, &decode_ctx(rows, kv, 0)).unwrap().latency_ms
        };
        for kv in [2048, 4096, 65536] {
            // 36 rows run 256 CTAs per row, like 32 rows: priced from <= 32 only.
            assert_eq!(at(&db, 36, kv), at(&below, 36, kv));
            assert_ne!(at(&db, 36, kv), at(&above, 36, kv));
            // 37 and 38 rows run 16 CTAs per row: priced from >= 40 only.
            for rows in [37, 38] {
                assert_eq!(at(&db, rows, kv), at(&above, rows, kv));
                assert_ne!(at(&db, rows, kv), at(&below, rows, kv));
            }
        }
        // The MTP draft decode runs no indexer and keeps reading across it:
        // between the holds of either side.
        let mut draft = qsa(false);
        draft.role = "mtp_draft".into();
        let draft_at = |db: &PerfDatabase| {
            draft
                .query(db, &decode_ctx(36, 2048, 0))
                .unwrap()
                .latency_ms
        };
        let (lo, hi) = (
            draft_at(&above).min(draft_at(&below)),
            draft_at(&above).max(draft_at(&below)),
        );
        assert!(
            lo < draft_at(&db) && draft_at(&db) < hi,
            "{lo} {} {hi}",
            draft_at(&db)
        );
        // A system without a known switch interpolates across it.
        let (_root, h100_all) = module_db("h100_sxm", &DECODE_ROWS);
        let (_root, h100_below) = module_db("h100_sxm", &DECODE_ROWS[..2]);
        assert_ne!(at(&h100_all, 36, 2048), at(&h100_below, 36, 2048));
    }

    #[test]
    fn target_decode_adds_the_longest_request_indexer_term_past_the_switch() {
        let rows: Vec<_> = DECODE_ROWS.iter().chain(&INDEXER_ROWS).copied().collect();
        let (_root, db) = module_db("b300_sxm", &rows);
        let (_plain_root, plain) = module_db("b300_sxm", &DECODE_ROWS);
        let op = qsa(false);
        let at = |db: &PerfDatabase, rows, mean, longest| {
            op.query(db, &decode_ctx(rows, mean, longest)).unwrap()
        };
        // The term per layer, over the op's 12 layers.
        let term = |rows, mean, longest| {
            (at(&db, rows, mean, longest).latency_ms - at(&db, rows, mean, 0).latency_ms) / 12.0
        };
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        // 40 query rows, ten MTP verify requests of 4 rows: nine at 2048
        // and one at 65536, mean 8396. The other nine keep the mean:
        // L_rest = (10 * 8396 - 65536) / 9 = 2047.1 reads the 2048 curve
        // (held below it), idx(40, 2047.1, 65536) = 0.050. The uniform 8396
        // lies 6348 / 30720 along the diagonal from (2048, 2048) (held at
        // L_long 8192, 0.010) to (32768, 32768) (0.030).
        let base = at(&db, 40, 8396, 0);
        let longest = at(&db, 40, 8396, 65536);
        assert_eq!(longest.source, Source::Silicon);
        assert!(
            close(
                term(40, 8396, 65536),
                0.050 - (0.010 + 6348.0 / 30720.0 * 0.020)
            ),
            "{} vs {}",
            longest.latency_ms,
            base.latency_ms
        );
        // The term is 0, and the latency bit-identical, below the switch
        // (36 rows), without per-request lengths, when every request has
        // the mean length, and without indexer rows.
        assert_eq!(at(&db, 36, 8396, 65536), at(&db, 36, 8396, 0));
        assert_eq!(at(&db, 40, 8396, 8396), base);
        assert_eq!(at(&plain, 40, 8396, 65536), at(&plain, 40, 8396, 0));
        assert_eq!(at(&plain, 40, 8396, 0), base);
        // Past the measured rows the 40-row values hold: 128 rows, 32
        // requests, 31 at 2048 and one at 65536 (mean 4032, L_rest 2048).
        assert!(close(
            term(128, 4032, 65536),
            0.050 - (0.010 + 1984.0 / 30720.0 * 0.020)
        ));
        // 64 rows, 16 requests, 15 at 32768 and one at 65536 (mean 34816,
        // L_rest 32768): idx(40, 32768, 65536) = 0.045 less the uniform
        // 34816, past the last grid L_short on its curve: 0.030 + 2048 /
        // 32768 * 0.015.
        assert!(close(
            term(64, 34816, 65536),
            0.045 - (0.030 + 2048.0 / 32768.0 * 0.015)
        ));
        // A mean too short for the longest request clamps L_rest at 0, which
        // reads the 2048 curve: 0.050 less the uniform 2048 (0.010).
        assert!(close(term(40, 2048, 65536), 0.040));
        // The MTP draft decode skips the indexer: no term.
        let mut draft = qsa(false);
        draft.role = "mtp_draft".into();
        let draft_at = |longest| draft.query(&db, &decode_ctx(40, 2048, longest)).unwrap();
        assert_eq!(draft_at(65536), draft_at(0));
        // A system without a known switch gets no term.
        let (_h100_root, h100) = module_db("h100_sxm", &rows);
        assert_eq!(at(&h100, 40, 2048, 65536), at(&h100, 40, 2048, 0));
        // Only the target decode op on a system with a switch and indexer
        // rows reads the longest request.
        assert!(op.reads_longest_decode_kv(&db));
        assert!(!op.reads_longest_decode_kv(&plain));
        assert!(!op.reads_longest_decode_kv(&h100));
        assert!(!draft.reads_longest_decode_kv(&db));
        assert!(!qsa(true).reads_longest_decode_kv(&db));
    }

    /// Without `qsa_indexer` rows the target decode QSA op prices
    /// bit-identically whatever the longest request, on every system with a
    /// listed switch and one without, and does not read it. B200 is left
    /// out: it derives the longest request's cost from its QSA rows
    /// ([`LONGEST_REQUEST_FROM_QSA_ROWS`]).
    #[test]
    fn qsa_prices_ignore_the_longest_request_without_indexer_rows() {
        let op = qsa(false);
        for system in ["h200_sxm", "b300_sxm", "gb300", "h100_sxm"] {
            let (_root, db) = module_db(system, &DECODE_ROWS);
            assert!(!op.reads_longest_decode_kv(&db));
            for rows in [1, 8, 32, 33, 36, 37, 38, 40, 48, 96, 128, 512] {
                for mean in [512, 2048, 8396, 65536, 131072] {
                    let at = |longest| op.query(&db, &decode_ctx(rows, mean, longest)).unwrap();
                    for longest in [mean + 1, 2 * mean, 262144] {
                        assert_eq!(at(longest), at(0), "{system} {rows} {mean} {longest}");
                    }
                }
            }
        }
    }

    /// On B200, without `qsa_indexer` rows, the target decode QSA op adds
    /// from the CTA switch (37 query rows) what its rows at the switch grow
    /// by from the batch's mean KV length to its longest, the same at every
    /// row count and verify width, and reports the price as estimated; below
    /// the switch, without a longer request, for the MTP draft decode and
    /// with `qsa_indexer` rows it prices the mean as before.
    #[test]
    fn b200_adds_the_longest_request_from_the_qsa_rows_at_the_switch() {
        let op = qsa(false);
        let (_root, db) = module_db("b200_sxm", &DECODE_ROWS);
        let at = |rows, mean, longest| op.query(&db, &decode_ctx(rows, mean, longest)).unwrap();
        assert!(op.reads_longest_decode_kv(&db));
        for width in [1, 2, 3, 4, 5] {
            assert!(op.reads_longest_decode_kv_at(&db, width), "width {width}");
        }
        // The rows at the switch from the mean to the longest KV length.
        let excess = at(37, 65536, 0).latency_ms - at(37, 8396, 0).latency_ms;
        assert!(excess > 0.0);
        for rows in [37, 40, 42, 96] {
            let longest = at(rows, 8396, 65536);
            let mean = at(rows, 8396, 0);
            let gap = longest.latency_ms - (mean.latency_ms + excess);
            assert!(gap.abs() < 1e-12, "{rows}: {gap}");
            assert_eq!(longest.source, Source::Estimated, "{rows}");
            // A longest request at or under the mean changes nothing.
            assert_eq!(at(rows, 8396, 8396), mean, "{rows}");
            assert_eq!(at(rows, 8396, 2048), mean, "{rows}");
            assert_eq!(mean.source, Source::Silicon, "{rows}");
        }
        // At the switch itself that is the QSA rows read at the longest KV length.
        let at_switch = at(37, 8396, 65536).latency_ms - at(37, 65536, 0).latency_ms;
        assert!(at_switch.abs() < 1e-12, "{at_switch}");
        // Below the switch the 256 CTAs per row follow the mean.
        for rows in [1, 8, 32, 36] {
            assert_eq!(at(rows, 8396, 65536), at(rows, 8396, 0), "{rows}");
        }
        // The MTP draft decode skips the indexer and the context op has no
        // decode batch: neither reads the longest request.
        let mut draft = qsa(false);
        draft.role = "mtp_draft".into();
        assert!(!draft.reads_longest_decode_kv(&db));
        assert!(!draft.reads_longest_decode_kv_at(&db, 3));
        assert!(!qsa(true).reads_longest_decode_kv(&db));
        // With `qsa_indexer` rows the measured term applies instead, at the
        // width it was measured at.
        let rows: Vec<_> = DECODE_ROWS.iter().chain(&INDEXER_ROWS).copied().collect();
        let (_indexer_root, indexer) = module_db("b200_sxm", &rows);
        assert!(op.reads_longest_decode_kv(&indexer));
        assert!(op.reads_longest_decode_kv_at(&indexer, 4));
        assert!(!op.reads_longest_decode_kv_at(&indexer, 3));
        let with_rows = |longest| op.query(&indexer, &decode_ctx(40, 8396, longest)).unwrap();
        assert_eq!(with_rows(65536).source, Source::Silicon);
        assert_ne!(with_rows(65536).latency_ms, at(40, 8396, 65536).latency_ms);
        // Another system without `qsa_indexer` rows keeps the mean.
        let (_b300_root, b300) = module_db("b300_sxm", &DECODE_ROWS);
        assert!(!op.reads_longest_decode_kv_at(&b300, 3));
        assert_eq!(
            op.query(&b300, &decode_ctx(40, 8396, 65536)).unwrap(),
            op.query(&b300, &decode_ctx(40, 8396, 0)).unwrap()
        );
    }

    /// The published B300 `qsa_indexer` rows (aisim-data 58c88c64) key the
    /// score kernel without the attention heads, which they record as 0; they
    /// answer the B300 TP1 FP8-KV target decode op and price a recorded AgentX
    /// c24 verify step (seed 7): 24 requests, 96 query rows, past KV lengths
    /// averaging 81087 with the longest at 253313. Skipped when the composed
    /// systems root holds no such rows.
    #[test]
    fn published_b300_indexer_rows_price_a_recorded_verify_step() {
        let root = crate::test_systems::path("");
        let dir = root.join("data/b300_sxm/qwen38/sglang/0.5.23");
        if !crate::perf_database::qwen38::tests::holds_indexer_rows(&dir) {
            eprintln!(
                "SKIP: no published B300 qsa_indexer rows under {}",
                root.display()
            );
            return;
        }
        let db = PerfDatabase::load(&root, "b300_sxm", "sglang", "0.5.23").unwrap();
        let mut op = qsa(false);
        op.tp_size = 1;
        op.kv_cache_dtype = KvCacheQuantMode::Fp8;
        assert!(op.reads_longest_decode_kv(&db));
        let idx = |short: f64, long: f64| {
            db.qwen38
                .query_qsa_indexer(&op, 96, short, long, Some(37))
                .unwrap()
                .unwrap()
        };
        // The published rows at 96 query rows, ms per call, (L_short, L_long).
        let rows = [
            ((32768.0, 32768.0), 0.048),
            ((32768.0, 196608.0), 0.138),
            ((32768.0, 262144.0), 0.1758),
            ((131072.0, 131072.0), 0.3094),
            ((131072.0, 196608.0), 0.3768),
            ((131072.0, 262144.0), 0.4491),
        ];
        for ((short, long), ms) in rows {
            assert_eq!(idx(short, long), ms, "({short}, {long})");
        }
        // Hand calculation. The other 23 requests keep the mean: L_rest =
        // (24 * 81087 - 253313) / 23 = 1692775 / 23, which lies
        // (L_rest - 32768) / 98304 of the way from L_short 32768 to 131072;
        // L_long 253313 lies 56705/65536 from 196608 to 262144. The uniform
        // 81087 lies 48319/98304 along the diagonal from (32768, 32768) to
        // (131072, 131072).
        let lerp = |a: f64, b: f64, t: f64| (1.0 - t) * a + t * b;
        let rest = 1692775.0 / 23.0;
        let (t_rest, t_long, t_mean) = (
            (rest - 32768.0) / 98304.0,
            56705.0 / 65536.0,
            48319.0 / 98304.0,
        );
        let long = lerp(
            lerp(0.138, 0.1758, t_long),
            lerp(0.3768, 0.4491, t_long),
            t_rest,
        );
        let uniform = lerp(0.048, 0.3094, t_mean);
        let delta = long - uniform;
        assert!((idx(rest, 253313.0) - idx(81087.0, 81087.0) - delta).abs() < 1e-12);
        assert!((delta - 0.10580).abs() < 1e-5, "{delta}");
        // The op adds it per layer when the longest request reaches it.
        let at = |longest| {
            op.query(&db, &decode_ctx(96, 81087, longest))
                .unwrap()
                .latency_ms
        };
        assert!((at(253313) - at(0) - op.scale_factor * delta).abs() < 1e-9);
    }

    #[test]
    fn qsa_decode_attention_saturates_at_the_budget() {
        let spec = crate::perf_database::energy_test_fixtures::energy_test_spec();
        let op = qsa(false);
        let at = |kv: f64| op.sol(&spec, 8.0, 0.0, kv).unwrap().latency_ms;
        assert!(at(1024.0) < at(2048.0));
        // Beyond the budget only the indexer scan grows.
        let growth_after = at(65536.0) - at(32768.0);
        let growth_before = at(2048.0) - at(1024.0);
        assert!(growth_after > 0.0 && growth_after < 16.0 * growth_before);
    }

    #[test]
    fn qsa_rejects_invalid_identity() {
        let mut op = qsa(true);
        op.role = "mtp_draft".into();
        assert!(op.validate().is_err());
        let mut op = qsa(false);
        op.indexer_dtype = "fp4".into();
        assert!(op.validate().is_err());
        let mut op = qsa(false);
        op.tp_size = 5;
        assert!(op.validate().is_err());
    }

    #[test]
    fn ple_table_bytes_depend_on_placement() {
        let resident = ple("resident");
        let pinned = ple("pinned");
        // 16 heads of 160 values, FP8, half the rows per TP2 rank.
        let table = (320_001_536.0_f64 / 2.0).ceil() * 160.0;
        assert_eq!(resident.table_bytes(), table);
        assert_eq!(resident.weight_bytes() - pinned.weight_bytes(), table);
        assert_eq!(pinned.host_table_bytes(), table);
        assert_eq!(resident.host_table_bytes(), 0.0);
        let mut bad = ple("dram");
        assert!(bad.validate().is_err());
        bad.placement = "pinned".into();
        bad.table_dtype = "int8".into();
        assert!(bad.validate().is_err());
    }

    #[test]
    fn hc_norm_fusion_applies_only_to_one_row_on_sm10x() {
        let mut spec = crate::perf_database::energy_test_fixtures::energy_test_spec();
        let fused = hc("mix_prenormed");
        let write = hc("combine_and_normalize");
        spec.gpu.sm_version = Some(103);
        assert_eq!(fused.effective_role(&spec, 1), "mix_prenormed");
        assert_eq!(write.effective_role(&spec, 1), "combine_and_normalize");
        assert_eq!(fused.effective_role(&spec, 2), "mix");
        assert_eq!(write.effective_role(&spec, 8), "combine");
        spec.gpu.sm_version = Some(90);
        assert_eq!(fused.effective_role(&spec, 1), "mix");
        assert_eq!(hc("mix").effective_role(&spec, 1), "mix");
    }

    #[test]
    fn hc_combine_roofline_is_hand_derived() {
        // combine over 4 rows: width 10240, BF16 gate weights 10240 x 4.
        // flops = 2*4*10240*4 + 2*4*10240 = 409_600
        // bytes = 10240*4*2 + 4*(2*10240 + 2560)*2 = 81_920 + 184_320 = 266_240
        let spec = crate::perf_database::energy_test_fixtures::energy_test_spec();
        let sol = hc("combine").sol(&spec, 4.0).unwrap();
        let math: f64 = 409_600.0 / 2.25e15 * 1e3;
        let mem = 266_240.0 / 7.7e12 * 1e3;
        assert!((sol.latency_ms - math.max(mem)).abs() < 1e-15);
    }

    #[test]
    fn hc_weights_and_roles() {
        // mix: width 10240, lowrank 320 -> (10240 + 2*10240*320) * 2 bytes.
        assert_eq!(hc("mix").weight_bytes(), (10240.0 + 6_553_600.0) * 2.0);
        assert_eq!(hc("combine").weight_bytes(), 10240.0 * 4.0 * 2.0);
        assert!(hc("pre").validate().is_err());
        let spec = crate::perf_database::energy_test_fixtures::energy_test_spec();
        for role in HC_ROLES {
            let small = hc(role).sol(&spec, 1.0).unwrap().latency_ms;
            let large = hc(role).sol(&spec, 4096.0).unwrap().latency_ms;
            assert!(small > 0.0 && large > small);
        }
    }
}
