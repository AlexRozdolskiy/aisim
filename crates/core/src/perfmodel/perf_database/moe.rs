// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Basic MoE perf table.
//!
//! Mirrors the raw SILICON-path layout of
//! `aisim.sdk.operations.moe.MoE._query_moe_table`:
//!
//! `moe_data[quant][distribution][topk][num_experts][hidden][inter][moe_tp][moe_expert_compute]`
//! returns a `{num_tokens -> latency_ms}` dict.
//!
//! Resolution mirrors Python v2's `_resolve_tokens`: the token curve rides
//! the shared `perf_interp` engine (1-axis Grid, RAW lerp in range; beyond
//! the collected range the boundary util is held with `k_tail=1` and the
//! caller-supplied MoE roofline SOL carries the growth — unclamped util,
//! exactly like Python which deleted the hand-rolled overflow estimator).
//! The SOL closure comes from the operator layer (`operators/moe.rs`),
//! which owns the roofline math.
//!
//! Singleton-underflow contract (Python `_require_moe_token_points`): a
//! curve with a single token point queried BELOW that point is a structured
//! miss — one large-token row cannot define the low-token launch floor.
//!
//! `workload_distribution` falls back to `"uniform"` when the requested
//! variant is absent for the given quant, matching Python's behavior.
//!
//! WideEP MLA lives in `perf_database::wideep_mla`; the TRT-LLM all-to-all
//! table in `perf_database::trtllm_alltoall`; large-EP expert compute in
//! `perf_database::moe_expert_compute`.

use std::collections::{BTreeMap, btree_map::Entry};
use std::path::PathBuf;
use std::sync::OnceLock;

use super::axis_curve::LeafAxisCurve;
use super::moe_index::{MoeIndex, MoeShapeKey};
use super::perf_interp::LeafValue;
use super::{SourceResolver, kernel_source_ok};
use crate::common::enums::MoeQuantMode;
use crate::common::error::AicError;
use crate::config::{PerfDbSources, PerfSource};
use crate::perf_database::parquet_loader::{PerfReader, PerfRow};

pub struct MoeTable {
    data_root: PathBuf,
    /// Ordered, priority-sorted sources for the MoE perf file (shared-layer
    /// aware; see [`PerfSource`]). Single-primary, no-filter by default
    /// (`MoeTable::new`).
    moe_sources: Vec<PerfSource>,
    exact_sources: BTreeMap<String, Vec<VersionedMoeSource>>,
    moe: OnceLock<Result<LoadedMoeGrids, AicError>>,
}

/// A same-system, same-backend table admitted by the resolver. Loading on demand
/// keeps exact model calibration reads isolated from the priority-merged grid.
struct VersionedMoeSource {
    source: PerfSource,
    rows: OnceLock<Result<LoadedMoeGrids, AicError>>,
}

/// Which kernel grid a MoE accessor addresses: the default table or the
/// TRT-LLM `moe_torch_flow_min_latency` low-latency split (Python's
/// `_moe_data` vs `_moe_low_latency_data`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeKernel {
    Standard,
    LowLatency,
}

/// One collected sibling slice of the MoE table for a fixed
/// `(quant, distribution, moe_tp, moe_expert_compute)`: the categorical shape features
/// plus its `num_tokens -> latency_ms` curve. Consumed by the operator
/// layer's cross-shape/cross-quant transfer ladder (the algorithm lives in
/// `operators/moe.rs`; this is a data accessor payload only).
#[derive(Clone, Debug)]
pub struct MoeSiblingSlice {
    pub topk: u32,
    pub num_experts: u32,
    pub hidden_size: u32,
    pub inter_size: u32,
    /// `(num_tokens, latency_ms)` in ascending token order.
    pub points: Vec<(u32, f64)>,
}

/// Parallel grids split by `kernel_source`. `default` and `low_latency`
/// contain rows accepted by `moe_default_eligible`. `by_kernel_source` retains
/// every named lane for an exact user-selected lookup.
struct LoadedMoeGrids {
    default: MoeGrids,
    low_latency: MoeGrids,
    by_kernel_source: BTreeMap<String, MoeGrids>,
    /// A second latency for an otherwise identical exact-version measurement.
    exact_conflicts: BTreeMap<String, BTreeMap<(MoeKey, u32), f64>>,
}

struct MoeGrids {
    index: MoeIndex<MoeShapeKey, LeafAxisCurve>,
    /// Distinct quant names in first-seen (file row) order. Python's
    /// transfer ladder iterates the table dict in INSERTION order
    /// (`for q in moe_table`), which breaks profile-distance ties by file
    /// order — live on shards whose file order differs from sorted order
    /// (e.g. b200/vllm/0.24.0 lists `fp8_block` before `fp8`).
    quants_in_load_order: Vec<String>,
}

fn moe_row_entry<'a>(
    index: &'a mut MoeIndex<MoeShapeKey, BTreeMap<u32, LeafValue>>,
    quants_in_load_order: &mut Vec<String>,
    quant: &str,
    distribution: &str,
    shape: MoeShapeKey,
    num_tokens: u32,
) -> Entry<'a, u32, LeafValue> {
    if !quants_in_load_order
        .iter()
        .any(|existing| existing == quant)
    {
        quants_in_load_order.push(quant.to_owned());
    }
    index
        .entry(quant.to_owned(), distribution.to_owned(), shape)
        .entry(num_tokens)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct MoeKey {
    quant: String,
    distribution: String,
    topk: u32,
    num_experts: u32,
    hidden_size: u32,
    inter_size: u32,
    moe_tp_size: u32,
    moe_ep_size: u32,
}

impl MoeKey {
    fn from_shape(quant: &str, distribution: &str, shape: MoeShapeKey) -> Self {
        Self {
            quant: quant.to_string(),
            distribution: distribution.to_string(),
            topk: shape.topk,
            num_experts: shape.num_experts,
            hidden_size: shape.hidden_size,
            inter_size: shape.inter_size,
            moe_tp_size: shape.moe_tp_size,
            moe_ep_size: shape.moe_ep_size,
        }
    }
}

impl MoeTable {
    /// Construct an empty table for the given data directory. No I/O. The MoE
    /// perf file is sourced solely from `data_root/moe_perf.parquet` with no
    /// `kernel_source` filter (pre-shared-layer behaviour).
    pub fn new(data_root: PathBuf) -> Self {
        Self::with_sources(data_root, &SourceResolver::fixed(PerfDbSources::default()))
            .expect("fixed-map resolution is infallible")
    }

    /// Construct with shared-layer (sibling/cross-version) sources supplied by the
    /// engine's `SourceResolver` (live resolution owns the shared-layer walk;
    /// a fixed source map is the test-only path). The MoE file falls back to its
    /// primary `data_root/moe_perf.parquet` when the resolver names no override. No I/O.
    pub fn with_sources(data_root: PathBuf, resolver: &SourceResolver) -> Result<Self, AicError> {
        let sources = resolver.prioritized_sources_for("moe_perf.parquet", &data_root)?;
        let mut exact_sources: BTreeMap<_, Vec<_>> = BTreeMap::new();
        if let Some(backend_dir) = data_root.parent() {
            for resolved in &sources {
                let path = resolved.source.path();
                let version_file = backend_dir.join(&resolved.version).join("moe_perf.parquet");
                let in_moe_family = backend_dir
                    .parent()
                    .zip(backend_dir.file_name())
                    .is_some_and(|(system, backend)| {
                        path == system
                            .join("moe")
                            .join(backend)
                            .join(&resolved.version)
                            .join("moe_perf.parquet")
                    });
                if path == version_file || in_moe_family {
                    exact_sources
                        .entry(resolved.version.clone())
                        .or_default()
                        .push(VersionedMoeSource {
                            source: resolved.source.clone(),
                            rows: OnceLock::new(),
                        });
                }
            }
        }
        let moe_sources = sources.into_iter().map(|s| s.source).collect();
        Ok(Self {
            data_root,
            moe_sources,
            exact_sources,
            moe: OnceLock::new(),
        })
    }

    /// One concrete standalone reference point used by a model-specific graph calibration.
    /// Require the admitted artifact for the exact version and the same version in its row.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exact_versioned_latency(
        &self,
        version: &str,
        source: &str,
        quant: &str,
        distribution: &str,
        topk: u32,
        num_experts: u32,
        hidden_size: u32,
        inter_size: u32,
        moe_tp_size: u32,
        moe_ep_size: u32,
        tokens: u32,
    ) -> Result<f64, AicError> {
        let missing = || {
            AicError::InvalidPerfData(format!(
                "the calibrated MoE graph requires its exact {version} {source} {distribution} row at {tokens} tokens"
            ))
        };
        let shape = MoeShapeKey {
            topk,
            num_experts,
            hidden_size,
            inter_size,
            moe_tp_size,
            moe_ep_size,
        };
        for lane in self.exact_sources.get(version).ok_or_else(missing)? {
            if lane
                .source
                .kernel_sources()
                .is_some_and(|allowed| !allowed.iter().any(|k| k == source))
            {
                continue;
            }
            let grids = lane
                .rows
                .get_or_init(|| load_moe_parquet(std::slice::from_ref(&lane.source), Some(version)))
                .as_ref()
                .map_err(|e| {
                    AicError::InvalidPerfData(format!("cannot load exact {version} MoE table: {e}"))
                })?;
            let Some(kernel) = grids.by_kernel_source.get(source) else {
                continue;
            };
            let (resolved, curve) = kernel.index.resolve_uniform(quant, distribution, &shape);
            if let Some(value) = curve
                .filter(|_| resolved == distribution)
                .and_then(|c| c.get(tokens))
            {
                if let Some(conflicts) = grids.exact_conflicts.get(source)
                    && let Some(other) =
                        conflicts.get(&(MoeKey::from_shape(quant, distribution, shape), tokens))
                {
                    return Err(AicError::InvalidPerfData(format!(
                        "conflicting MoE latencies in {} for {version} {source} {quant} {distribution} \
                         {shape:?} at {tokens} tokens: {} and {other} ms",
                        lane.source.path().display(),
                        value.latency
                    )));
                }
                return (value.latency.is_finite() && value.latency > 0.0)
                    .then_some(value.latency)
                    .ok_or_else(missing);
            }
        }
        Err(missing())
    }

    /// Raw MoE value (latency ms + power/energy) via the perf_interp v2
    /// engine contract (1-axis token curve): exact hit / RAW lerp in range;
    /// beyond the collected range the boundary util is held (`k_tail=1`,
    /// unclamped) and `sol` — the operator layer's MoE roofline — carries
    /// the growth. Mirrors Python `MoE._query_moe_table._resolve_tokens`.
    ///
    /// `kernel_source: None` reads the default grid; `Some` reads that exact
    /// collected lane, which is never merged with or substituted by another:
    /// an unavailable lane is a typed missing-data error.
    ///
    /// Falls back to the `"uniform"` distribution if the requested
    /// distribution is absent for the given quant mode. A slice absent from
    /// the grid is `Ok(None)`, with nothing formatted;
    /// [`Self::missing_slice`] is its typed error. A singleton curve
    /// queried below its only point is a structured miss (Python
    /// `_require_moe_token_points`).
    #[allow(clippy::too_many_arguments)]
    pub fn query(
        &self,
        kernel_source: Option<&str>,
        num_tokens: u32,
        hidden_size: u32,
        inter_size: u32,
        topk: u32,
        num_experts: u32,
        moe_tp_size: u32,
        moe_ep_size: u32,
        quant: MoeQuantMode,
        workload_distribution: &str,
        sol: &dyn Fn(f64) -> f64,
    ) -> Result<Option<LeafValue>, AicError> {
        let grids = self.grids_for_kernel_source(kernel_source)?;
        let quant_name = quant.name();

        let shape = MoeShapeKey {
            topk,
            num_experts,
            hidden_size,
            inter_size,
            moe_tp_size,
            moe_ep_size,
        };
        let (dist, by_tokens) =
            grids
                .index
                .resolve_uniform(quant_name, workload_distribution, &shape);
        let Some(by_tokens) = by_tokens else {
            return Ok(None);
        };
        if by_tokens.is_empty() {
            let key = MoeKey::from_shape(quant_name, dist, shape);
            return Err(AicError::PerfDatabase(format!(
                "MoE data has no token points for {key:?} at {}",
                self.data_root.display()
            )));
        }
        if let Some(only) = by_tokens.singleton_underflow(num_tokens) {
            let key = MoeKey::from_shape(quant_name, dist, shape);
            return Err(AicError::PerfDatabase(format!(
                "MoE silicon token underflow has only one measured point; cannot infer \
                 low-token latency from a singleton. num_tokens={num_tokens}, \
                 measured_token={only}, key={key:?}"
            )));
        }
        by_tokens.query(num_tokens as f64, sol).map(Some)
    }

    /// The typed miss for a slice absent from the grid [`Self::query`]
    /// looked in, keyed by the distribution that lookup resolved.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn missing_slice(
        &self,
        kernel_source: Option<&str>,
        hidden_size: u32,
        inter_size: u32,
        topk: u32,
        num_experts: u32,
        moe_tp_size: u32,
        moe_ep_size: u32,
        quant: MoeQuantMode,
        workload_distribution: &str,
    ) -> AicError {
        let grids = match self.grids_for_kernel_source(kernel_source) {
            Ok(grids) => grids,
            Err(err) => return err,
        };
        let quant_name = quant.name();
        let shape = MoeShapeKey {
            topk,
            num_experts,
            hidden_size,
            inter_size,
            moe_tp_size,
            moe_ep_size,
        };
        let (dist, _) = grids
            .index
            .resolve_uniform(quant_name, workload_distribution, &shape);
        let key = MoeKey::from_shape(quant_name, dist, shape);
        AicError::PerfDatabase(format!(
            "MoE data missing for {key:?} at {}",
            self.data_root.display()
        ))
    }

    /// Probe the TRT-LLM low-latency NVFP4 MoE kernel table.
    ///
    /// Returns `Ok(Some(value))` when the loaded `low_latency` grid
    /// contains a matching `(quant, distribution-after-uniform-fallback,
    /// topk, num_experts, hidden, inter, moe_tp, moe_expert_compute)` entry, and
    /// `Ok(None)` when the shape is absent — the caller should then fall
    /// through to `query()` (the default grid).
    ///
    /// Mirrors Python's small-token nvfp4 gated-MoE branch in
    /// `MoE._query_moe_table`: the low-latency table is consulted with a
    /// try/except that falls back to `_moe_data` when the SHAPE is absent
    /// (`Ok(None)` here). A singleton-underflow on a present shape is an
    /// `Err` (structured miss), not a fallback — in Python the guard fires
    /// inside `_resolve_tokens`, after the ll table has been selected.
    #[allow(clippy::too_many_arguments)]
    pub fn query_low_latency(
        &self,
        num_tokens: u32,
        hidden_size: u32,
        inter_size: u32,
        topk: u32,
        num_experts: u32,
        moe_tp_size: u32,
        moe_ep_size: u32,
        quant: MoeQuantMode,
        workload_distribution: &str,
        sol: &dyn Fn(f64) -> f64,
    ) -> Result<Option<LeafValue>, AicError> {
        let loaded = self.load()?;
        let grids = &loaded.low_latency;
        if grids.index.is_empty() {
            return Ok(None);
        }
        let quant_name = quant.name();
        let shape = MoeShapeKey {
            topk,
            num_experts,
            hidden_size,
            inter_size,
            moe_tp_size,
            moe_ep_size,
        };
        let (dist, by_tokens) =
            grids
                .index
                .resolve_uniform(quant_name, workload_distribution, &shape);
        let Some(by_tokens) = by_tokens else {
            return Ok(None);
        };
        if by_tokens.is_empty() {
            return Ok(None);
        }
        if let Some(only) = by_tokens.singleton_underflow(num_tokens) {
            let key = MoeKey::from_shape(quant_name, dist, shape);
            return Err(AicError::PerfDatabase(format!(
                "MoE low-latency token underflow has only one measured point; cannot infer \
                 low-token latency from a singleton. num_tokens={num_tokens}, \
                 measured_token={only}, key={key:?}"
            )));
        }
        by_tokens.query(num_tokens as f64, sol).map(Some)
    }

    /// `true` iff the loaded low-latency grid has any rows.
    ///
    /// Older perf-DB versions predate the `kernel_source` column, so the
    /// low-latency accumulator stays empty and the small-token nvfp4 gate
    /// is short-circuited at the operator layer.
    pub fn low_latency_available(&self) -> Result<bool, AicError> {
        let loaded = self.load()?;
        Ok(!loaded.low_latency.index.is_empty())
    }

    /// Own-slice `num_tokens -> latency_ms` curve for a full MoE key, after
    /// the per-quant `"uniform"` distribution fallback. A typed miss
    /// (`AicError::PerfDatabase`) means the slice is absent or empty —
    /// mirroring Python `util_empirical.require_data_slice` as used by the
    /// empirical own-shape grid (`_slice`) and the low-latency table probe
    /// (`_moe_table`) in `MoE._query_moe_table`.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_points(
        &self,
        kernel: MoeKernel,
        quant_name: &str,
        workload_distribution: &str,
        topk: u32,
        num_experts: u32,
        hidden_size: u32,
        inter_size: u32,
        moe_tp_size: u32,
        moe_ep_size: u32,
    ) -> Result<Vec<(u32, f64)>, AicError> {
        let grids = self.grids_for(kernel)?;
        self.slice_points_in_grids(
            grids,
            format!("{kernel:?}"),
            quant_name,
            workload_distribution,
            topk,
            num_experts,
            hidden_size,
            inter_size,
            moe_tp_size,
            moe_ep_size,
        )
    }

    /// Own-slice token curve from an exact collected kernel-source lane.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_points_for_kernel_source(
        &self,
        kernel_source: &str,
        quant_name: &str,
        workload_distribution: &str,
        topk: u32,
        num_experts: u32,
        hidden_size: u32,
        inter_size: u32,
        moe_tp_size: u32,
        moe_ep_size: u32,
    ) -> Result<Vec<(u32, f64)>, AicError> {
        let grids = self.grids_for_kernel_source(Some(kernel_source))?;
        self.slice_points_in_grids(
            grids,
            format!("kernel_source={kernel_source:?}"),
            quant_name,
            workload_distribution,
            topk,
            num_experts,
            hidden_size,
            inter_size,
            moe_tp_size,
            moe_ep_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn slice_points_in_grids(
        &self,
        grids: &MoeGrids,
        grid_label: String,
        quant_name: &str,
        workload_distribution: &str,
        topk: u32,
        num_experts: u32,
        hidden_size: u32,
        inter_size: u32,
        moe_tp_size: u32,
        moe_ep_size: u32,
    ) -> Result<Vec<(u32, f64)>, AicError> {
        let shape = MoeShapeKey {
            topk,
            num_experts,
            hidden_size,
            inter_size,
            moe_tp_size,
            moe_ep_size,
        };
        let (dist, by_tokens) =
            grids
                .index
                .resolve_uniform(quant_name, workload_distribution, &shape);
        let by_tokens = by_tokens.filter(|curve| !curve.is_empty()).ok_or_else(|| {
            let key = MoeKey::from_shape(quant_name, dist, shape);
            AicError::PerfDatabase(format!(
                "MoE data missing for {key:?} ({grid_label}) at {}",
                self.data_root.display()
            ))
        })?;
        Ok(by_tokens
            .iter()
            .map(|(t, leaf)| (t, leaf.latency))
            .collect())
    }

    /// All collected sibling slices for `(quant, distribution-after-uniform-
    /// fallback, moe_tp, moe_expert_compute)`; empty curves skipped, an empty result is
    /// data (not an error). Mirrors the enumeration in Python `_collect`
    /// (`MoE._query_moe_table`), which walks the nested
    /// `topk -> num_experts -> hidden -> inter` dicts. NOTE: Python yields
    /// dict insertion (file row) order; the `BTreeMap` yields sorted
    /// `(topk, num_experts, hidden, inter)` order instead — observable only
    /// through exact ties in nearest-candidate selection.
    pub fn sibling_slices(
        &self,
        kernel: MoeKernel,
        quant_name: &str,
        workload_distribution: &str,
        moe_tp_size: u32,
        moe_ep_size: u32,
    ) -> Result<Vec<MoeSiblingSlice>, AicError> {
        let grids = self.grids_for(kernel)?;
        Ok(Self::sibling_slices_in_grids(
            grids,
            quant_name,
            workload_distribution,
            moe_tp_size,
            moe_ep_size,
        ))
    }

    /// Collected sibling slices from an exact kernel-source lane.
    pub fn sibling_slices_for_kernel_source(
        &self,
        kernel_source: &str,
        quant_name: &str,
        workload_distribution: &str,
        moe_tp_size: u32,
        moe_ep_size: u32,
    ) -> Result<Vec<MoeSiblingSlice>, AicError> {
        let grids = self.grids_for_kernel_source(Some(kernel_source))?;
        Ok(Self::sibling_slices_in_grids(
            grids,
            quant_name,
            workload_distribution,
            moe_tp_size,
            moe_ep_size,
        ))
    }

    fn sibling_slices_in_grids(
        grids: &MoeGrids,
        quant_name: &str,
        workload_distribution: &str,
        moe_tp_size: u32,
        moe_ep_size: u32,
    ) -> Vec<MoeSiblingSlice> {
        let (_, by_shape) = grids
            .index
            .resolve_uniform_shapes(quant_name, workload_distribution);
        let mut slices = Vec::new();
        let Some(by_shape) = by_shape else {
            return slices;
        };
        for (shape, curve) in by_shape {
            if shape.moe_tp_size != moe_tp_size
                || shape.moe_ep_size != moe_ep_size
                || curve.is_empty()
            {
                continue;
            }
            slices.push(MoeSiblingSlice {
                topk: shape.topk,
                num_experts: shape.num_experts,
                hidden_size: shape.hidden_size,
                inter_size: shape.inter_size,
                points: curve.iter().map(|(t, leaf)| (t, leaf.latency)).collect(),
            });
        }
        slices
    }

    /// Distinct quant names present in the kernel grid, in first-seen
    /// (file row) order — Python iterates the table dict in insertion
    /// order (`for q in moe_table`), and the transfer ladder's stable
    /// profile-distance sort breaks ties by that order.
    pub fn available_quants(&self, kernel: MoeKernel) -> Result<Vec<String>, AicError> {
        Ok(self.grids_for(kernel)?.quants_in_load_order.clone())
    }

    /// Distinct quant names in an exact collected kernel-source lane.
    pub fn available_quants_for_kernel_source(
        &self,
        kernel_source: &str,
    ) -> Result<Vec<String>, AicError> {
        Ok(self
            .grids_for_kernel_source(Some(kernel_source))?
            .quants_in_load_order
            .clone())
    }

    fn grids_for(&self, kernel: MoeKernel) -> Result<&MoeGrids, AicError> {
        let loaded = self.load()?;
        Ok(match kernel {
            MoeKernel::Standard => &loaded.default,
            MoeKernel::LowLatency => &loaded.low_latency,
        })
    }

    fn grids_for_kernel_source(&self, kernel_source: Option<&str>) -> Result<&MoeGrids, AicError> {
        let loaded = self.load()?;
        match kernel_source {
            None => Ok(&loaded.default),
            Some(kernel_source) => loaded.by_kernel_source.get(kernel_source).ok_or_else(|| {
                AicError::PerfDatabase(format!(
                    "MoE kernel_source {kernel_source:?} is unavailable at {}",
                    self.data_root.display()
                ))
            }),
        }
    }

    fn load(&self) -> Result<&LoadedMoeGrids, AicError> {
        let cell = self
            .moe
            .get_or_init(|| load_moe_parquet(&self.moe_sources, None));
        cell.as_ref().map_err(clone_err)
    }
}

/// Load the MoE table from an ordered, priority-sorted source list. Sources are
/// read in order; the first source containing a `(shape, num_tokens)` tuple wins
/// (`or_insert`), mirroring Python's `_read_filtered_rows` concatenation +
/// `load_moe_data` skip-on-key-conflict. Missing files are skipped (a sibling
/// declared in the manifest need not exist for every system); an error is
/// returned only when no source yields rows.
/// Kernel-routed quant remaps (Python `load_moe_data`'s two rules) — the
/// single home shared by the query loader and the table view, so the next
/// per-GPU-generation mxfp4-style remap lands once:
/// - Blackwell trtllm-gen MXFP4xMXFP8 rows get their dedicated quant mode;
/// - Hopper flashinfer-cutlass SM90 mixed-GEMM rows likewise;
/// - vLLM rows, labelled `vllm_<method>_<backend>_<experts class>` (lowercased):
///   Humming MXFP4 with BF16 activations, Humming MXFP4 with block-FP8
///   activations, and the TRT-LLM MXFP4xMXFP8 kernel each get their own mode.
pub(crate) fn moe_kernel_quant_rewrite(raw_quant: String, kernel_source: &str) -> String {
    // vLLM rows: the kernel decides the activation precision, not the raw dtype.
    // Humming on Hopper runs MXFP4 weights with block-FP8 activations when the
    // checkpoint declares MXFP8 MoE activations; the TRT-LLM MXFP4xMXFP8 kernel
    // is the Blackwell lane.
    if kernel_source.starts_with("vllm_") {
        match (raw_quant.as_str(), kernel_source) {
            ("w4a16_mxfp4", s) if s.contains("humming") => {
                return "w4a16_mxfp4_humming".to_string();
            }
            ("w4a8_mxfp4_mxfp8", s) if s.contains("humming") => {
                return "w4a8_mxfp4_fp8_humming".to_string();
            }
            ("w4a8_mxfp4_mxfp8", s) if s.contains("trtllm") => {
                return "w4a8_mxfp4_mxfp8_trtllm".to_string();
            }
            _ => {}
        }
    }
    match (raw_quant.as_str(), kernel_source) {
        (
            "w4a8_mxfp4_mxfp8",
            "sglang_mxfp4_flashinfer_trtllm_moe" | crate::operators::kimi_fused_moe::KERNEL,
        ) => "w4a8_mxfp4_mxfp8_trtllm".to_string(),
        ("w4a16_mxfp4", "sglang_flashinfer_cutlass_moe") => "w4a16_mxfp4_cutlass".to_string(),
        ("w4a16_mxfp4", "sglang_mxfp4_humming_moe") => "w4a16_mxfp4_humming".to_string(),
        _ => raw_quant,
    }
}

/// Optional selection metadata shared by the query loader and coverage view.
/// Without a flag, only the model-specific Kimi SiTU lanes require an exact source.
pub(crate) fn moe_default_eligible(
    reader: &PerfReader,
    row: &PerfRow,
    column: Option<usize>,
    kernel_source_column: Option<usize>,
) -> Result<bool, AicError> {
    let Some(column) = column else {
        return Ok(!matches!(
            row.str_optional(kernel_source_column)?,
            Some(
                crate::operators::kimi_fused_moe::KERNEL
                    | "sglang_fused_moe_triton_kimi_k31_situ_cuda_graph"
            )
        ));
    };
    let eligible = row.bool_strict(column).map_err(|_| {
        AicError::InvalidPerfData(format!(
            "default_eligible must be a non-null Boolean at {}",
            reader.path().display()
        ))
    })?;
    if !eligible
        && row
            .str_optional(kernel_source_column)?
            .is_none_or(|source| source.trim().is_empty())
    {
        return Err(AicError::InvalidPerfData(format!(
            "default_eligible=false requires a nonblank string kernel_source at {}",
            reader.path().display()
        )));
    }
    Ok(eligible)
}

fn load_moe_parquet(
    sources: &[PerfSource],
    required_version: Option<&str>,
) -> Result<LoadedMoeGrids, AicError> {
    let mut default_index: MoeIndex<MoeShapeKey, BTreeMap<u32, LeafValue>> = MoeIndex::default();
    let mut low_latency_index: MoeIndex<MoeShapeKey, BTreeMap<u32, LeafValue>> =
        MoeIndex::default();
    let mut default_quants: Vec<String> = Vec::new();
    let mut low_latency_quants: Vec<String> = Vec::new();
    let mut kernel_source_indices: BTreeMap<
        String,
        MoeIndex<MoeShapeKey, BTreeMap<u32, LeafValue>>,
    > = BTreeMap::new();
    let mut kernel_source_quants: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut exact_conflicts = BTreeMap::<_, BTreeMap<_, _>>::new();
    for source in sources {
        let path = source.path();
        if !path.exists() {
            continue;
        }
        let reader = PerfReader::open(path)?;
        let moe_dtype_col = reader.col("moe_dtype")?;
        let num_tokens_col = reader.col("num_tokens")?;
        let hidden_size_col = reader.col("hidden_size")?;
        let inter_size_col = reader.col("inter_size")?;
        let topk_col = reader.col("topk")?;
        let num_experts_col = reader.col("num_experts")?;
        let moe_tp_size_col = reader.col("moe_tp_size")?;
        let moe_ep_size_col = reader.col("moe_ep_size")?;
        let distribution_col = reader.col("distribution")?;
        let latency_col = reader.col("latency")?;
        let power_col = reader.col_optional("power");
        // Optional in older perf-DB versions; when absent every row falls into
        // the `default` grid (matching the pre-split behavior). The same column
        // gates the per-source shared-layer `kernel_source` allowlist.
        let kernel_source_col = reader.col_optional("kernel_source");
        let default_eligible_col = reader.col_optional("default_eligible");
        let version_col = reader.col_optional("version");
        for row in reader.rows()? {
            let row = row?;
            if required_version.is_some() && row.str_optional(version_col)? != required_version {
                continue;
            }
            if !kernel_source_ok(source.kernel_sources(), kernel_source_col, &row)? {
                continue;
            }
            let default_eligible =
                moe_default_eligible(&reader, &row, default_eligible_col, kernel_source_col)?;
            let kernel_source = row.str_optional(kernel_source_col)?.unwrap_or("");
            // Kernel-specific mxfp4 remaps (mirror Python `load_moe_data`):
            // the collector logs two distinct kernels under one `moe_dtype`;
            // route them to dedicated quant modes so DeepSeek-V4 modeling can
            // select the right one per GPU generation.
            //  - Blackwell trtllm-gen MXFP4xMXFP8:
            //    w4a8_mxfp4_mxfp8 + sglang_mxfp4_flashinfer_trtllm_moe
            //      -> w4a8_mxfp4_mxfp8_trtllm
            //  - Hopper flashinfer cutlass SM90 mixed-GEMM:
            //    w4a16_mxfp4 + sglang_flashinfer_cutlass_moe
            //      -> w4a16_mxfp4_cutlass
            let quant = moe_kernel_quant_rewrite(row.str_owned(moe_dtype_col)?, kernel_source);
            let distribution = row.str_owned(distribution_col)?;
            let shape = MoeShapeKey {
                topk: row.u32(topk_col)?,
                num_experts: row.u32(num_experts_col)?,
                hidden_size: row.u32(hidden_size_col)?,
                inter_size: row.u32(inter_size_col)?,
                moe_tp_size: row.u32(moe_tp_size_col)?,
                moe_ep_size: row.u32(moe_ep_size_col)?,
            };
            let (target, target_quants) = if kernel_source == "moe_torch_flow_min_latency" {
                (&mut low_latency_index, &mut low_latency_quants)
            } else {
                (&mut default_index, &mut default_quants)
            };
            let latency = row.f64(latency_col)?;
            let power = row.f64_optional(power_col)?.unwrap_or(0.0);
            let value = LeafValue::with_power(latency, power);
            let num_tokens = row.u32(num_tokens_col)?;
            if default_eligible {
                moe_row_entry(
                    target,
                    target_quants,
                    &quant,
                    &distribution,
                    shape,
                    num_tokens,
                )
                .or_insert(value);
            }
            if !kernel_source.is_empty() {
                let source_index = kernel_source_indices
                    .entry(kernel_source.to_owned())
                    .or_default();
                let source_quants = kernel_source_quants
                    .entry(kernel_source.to_owned())
                    .or_default();
                let entry = moe_row_entry(
                    source_index,
                    source_quants,
                    &quant,
                    &distribution,
                    shape,
                    num_tokens,
                );
                if required_version.is_some()
                    && let Entry::Occupied(existing) = &entry
                    && existing.get().latency != latency
                {
                    exact_conflicts
                        .entry(kernel_source.to_owned())
                        .or_default()
                        .entry((MoeKey::from_shape(&quant, &distribution, shape), num_tokens))
                        .or_insert(latency);
                }
                entry.or_insert(value);
            }
        }
    }
    // An exact-version source may have no admitted rows. The next source in
    // priority order can still supply the requested coordinate.
    if required_version.is_none()
        && default_index.is_empty()
        && low_latency_index.is_empty()
        && kernel_source_indices.is_empty()
    {
        return Err(AicError::PerfDatabase(format!(
            "no rows loaded from {} source(s) (first: {})",
            sources.len(),
            sources
                .first()
                .map(|s| s.path().display().to_string())
                .unwrap_or_default()
        )));
    }
    let by_kernel_source = kernel_source_indices
        .into_iter()
        .map(|(kernel_source, index)| {
            let quants_in_load_order = kernel_source_quants
                .remove(&kernel_source)
                .expect("kernel-source quant order is inserted with its index");
            (
                kernel_source,
                MoeGrids {
                    index: index.map_values(|curve| LeafAxisCurve::from_map("num_tokens", curve)),
                    quants_in_load_order,
                },
            )
        })
        .collect();
    Ok(LoadedMoeGrids {
        exact_conflicts,
        default: MoeGrids {
            index: default_index.map_values(|curve| LeafAxisCurve::from_map("num_tokens", curve)),
            quants_in_load_order: default_quants,
        },
        low_latency: MoeGrids {
            index: low_latency_index
                .map_values(|curve| LeafAxisCurve::from_map("num_tokens", curve)),
            quants_in_load_order: low_latency_quants,
        },
        by_kernel_source,
    })
}

fn clone_err(err: &AicError) -> AicError {
    match err {
        AicError::InvalidPerfData(message) => AicError::InvalidPerfData(message.clone()),
        _ => AicError::PerfDatabase(err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPO_ROOT_HINT: &str = env!("CARGO_MANIFEST_DIR");

    fn b200_vllm_data_root() -> PathBuf {
        crate::test_systems::path("data/b200_sxm/vllm/0.19.0")
    }

    #[test]
    fn vllm_moe_sources_remap_by_kernel_and_activation() {
        let humming = "vllm_mxfp4_humming_hummingindexedexperts";
        let trtllm = "vllm_mxfp4_flashinfer_trtllm_mxfp4_mxfp8_trtllmmxfp4expertsmodular";
        let rewrite = |raw: &str, source: &str| moe_kernel_quant_rewrite(raw.to_string(), source);
        // Hopper Humming: BF16 activations stay w4a16, MXFP8 checkpoints run block FP8.
        assert_eq!(rewrite("w4a16_mxfp4", humming), "w4a16_mxfp4_humming");
        assert_eq!(
            rewrite("w4a8_mxfp4_mxfp8", humming),
            "w4a8_mxfp4_fp8_humming"
        );
        // Blackwell TRT-LLM MXFP4xMXFP8 gets the dedicated lane.
        assert_eq!(
            rewrite("w4a8_mxfp4_mxfp8", trtllm),
            "w4a8_mxfp4_mxfp8_trtllm"
        );
        // Existing SGLang rules are unchanged.
        assert_eq!(
            rewrite("w4a16_mxfp4", "sglang_mxfp4_humming_moe"),
            "w4a16_mxfp4_humming"
        );
        // Other vLLM kernels and other dtypes keep their raw mode.
        assert_eq!(
            rewrite("w4a16_mxfp4", "vllm_mxfp4_marlin_marlinexperts"),
            "w4a16_mxfp4"
        );
        assert_eq!(
            rewrite("w4a8_mxfp4_mxfp8", "vllm_mxfp4_cutlass_cutlassexperts"),
            "w4a8_mxfp4_mxfp8"
        );
        assert_eq!(rewrite("fp8_block", humming), "fp8_block");
    }

    #[test]
    fn humming_rows_remain_distinct_from_triton_and_cutlass() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let tmp = tempfile::tempdir().unwrap();
        // Distinct fixture values are row-selection witnesses, not performance
        // predictions: all three implementations share the physical shape.
        write_parquet(
            &tmp.path().join("moe_perf.parquet"),
            &[
                Col::Str("moe_dtype", vec!["w4a16_mxfp4"; 3]),
                Col::I64("num_tokens", vec![1; 3]),
                Col::I64("hidden_size", vec![5120; 3]),
                Col::I64("inter_size", vec![2304; 3]),
                Col::I64("topk", vec![6; 3]),
                Col::I64("num_experts", vec![384; 3]),
                Col::I64("moe_tp_size", vec![4; 3]),
                Col::I64("moe_ep_size", vec![1; 3]),
                Col::Str("distribution", vec!["uniform"; 3]),
                Col::Str(
                    "kernel_source",
                    vec![
                        "sglang_triton_kernels_moe",
                        "sglang_flashinfer_cutlass_moe",
                        "sglang_mxfp4_humming_moe",
                    ],
                ),
                Col::F64("latency", vec![1.0, 2.0, 3.0]),
            ],
        );
        let table = MoeTable::new(tmp.path().to_path_buf());
        for (mode, expected) in [
            (MoeQuantMode::W4a16Mxfp4, 1.0),
            (MoeQuantMode::W4a16Mxfp4Cutlass, 2.0),
            (MoeQuantMode::W4a16Mxfp4Humming, 3.0),
        ] {
            let value = table
                .query(
                    None, 1, 5120, 2304, 6, 384, 4, 1, mode, "uniform", &proxy_sol,
                )
                .unwrap();
            assert_eq!(value.map(|leaf| leaf.latency), Some(expected));
        }
    }

    #[test]
    fn moe_table_loads_b200_vllm() {
        let table = MoeTable::new(b200_vllm_data_root());
        let _ = table.load().expect("moe_perf.parquet must load");
    }

    /// Linear token proxy — fine for key-selection tests where only the
    /// resolution path (not the extrapolated value) matters.
    fn proxy_sol(t: f64) -> f64 {
        t
    }

    #[test]
    fn moe_index_resolves_requested_and_uniform_distributions() {
        let shape = MoeShapeKey {
            topk: 2,
            num_experts: 8,
            hidden_size: 4096,
            inter_size: 2048,
            moe_tp_size: 1,
            moe_ep_size: 4,
        };
        let mut index = MoeIndex::default();
        *index.entry("fp8".into(), "power_law".into(), shape) = LeafAxisCurve::from_map(
            "num_tokens",
            BTreeMap::from([(1, LeafValue::latency_only(1.0))]),
        );
        *index.entry("fp8".into(), "uniform".into(), shape) = LeafAxisCurve::from_map(
            "num_tokens",
            BTreeMap::from([(1, LeafValue::latency_only(2.0))]),
        );
        let grids = MoeGrids {
            index,
            quants_in_load_order: vec!["fp8".to_string()],
        };

        let (dist, curve) = grids.index.resolve_uniform("fp8", "power_law", &shape);
        assert_eq!(dist, "power_law");
        assert_eq!(curve.unwrap().get(1).map(|leaf| leaf.latency), Some(1.0));

        let (dist, curve) = grids.index.resolve_uniform("fp8", "missing", &shape);
        assert_eq!(dist, "uniform");
        assert_eq!(curve.unwrap().get(1).map(|leaf| leaf.latency), Some(2.0));
    }

    #[test]
    fn moe_distribution_falls_back_to_uniform() {
        // Pick any common smoke shape; non-existent distribution should
        // fall back without erroring.
        let table = MoeTable::new(b200_vllm_data_root());
        // Use a shape that's likely covered by vLLM b200 data; if not,
        // the error should be about the topology key, not about
        // missing distribution.
        let result = table.query(
            None,
            1024,
            4096,
            2048,
            2,
            128,
            1,
            8,
            MoeQuantMode::Bfloat16,
            "nonexistent_distribution",
            &proxy_sol,
        );
        // Either succeeds (uniform fallback found a match) or misses
        // with a topology mismatch — but not a distribution-specific
        // error.
        match result {
            Ok(Some(value)) => assert!(value.latency > 0.0),
            Ok(None) => {
                let msg = table
                    .missing_slice(
                        None,
                        4096,
                        2048,
                        2,
                        128,
                        1,
                        8,
                        MoeQuantMode::Bfloat16,
                        "nonexistent_distribution",
                    )
                    .to_string();
                assert!(
                    !msg.contains("nonexistent_distribution"),
                    "expected uniform fallback, not literal distribution name in error: {msg}"
                );
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn moe_lazy_loads_once() {
        let table = MoeTable::new(b200_vllm_data_root());
        // Load twice; cached path should produce same outcome.
        let r1 = table.load();
        let r2 = table.load();
        assert_eq!(r1.is_ok(), r2.is_ok());
    }

    #[test]
    fn moe_low_latency_grid_split_routes_by_kernel_source() {
        // Synthetic vehicle (no data-version anchoring): rows labelled
        // `moe_torch_flow_min_latency` must land in the low_latency grid; a
        // table without such rows reports low_latency unavailable.
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let with_min = tempfile::tempdir().expect("tmpdir");
        write_parquet(
            &with_min.path().join("moe_perf.parquet"),
            &[
                Col::Str("moe_dtype", vec!["bfloat16", "bfloat16"]),
                Col::I64("num_tokens", vec![1024, 1024]),
                Col::I64("hidden_size", vec![4096, 4096]),
                Col::I64("inter_size", vec![2048, 2048]),
                Col::I64("topk", vec![2, 2]),
                Col::I64("num_experts", vec![8, 8]),
                Col::I64("moe_tp_size", vec![1, 1]),
                Col::I64("moe_ep_size", vec![1, 1]),
                Col::Str("distribution", vec!["uniform", "uniform"]),
                Col::Str(
                    "kernel_source",
                    vec!["moe_torch_flow", "moe_torch_flow_min_latency"],
                ),
                Col::F64("latency", vec![1.0, 0.5]),
            ],
        );
        let table = MoeTable::new(with_min.path().to_path_buf());
        assert!(
            table
                .low_latency_available()
                .expect("moe_perf.parquet must load")
        );

        let without = tempfile::tempdir().expect("tmpdir");
        write_parquet(
            &without.path().join("moe_perf.parquet"),
            &[
                Col::Str("moe_dtype", vec!["bfloat16"]),
                Col::I64("num_tokens", vec![1024]),
                Col::I64("hidden_size", vec![4096]),
                Col::I64("inter_size", vec![2048]),
                Col::I64("topk", vec![2]),
                Col::I64("num_experts", vec![8]),
                Col::I64("moe_tp_size", vec![1]),
                Col::I64("moe_ep_size", vec![1]),
                Col::Str("distribution", vec!["uniform"]),
                Col::Str("kernel_source", vec!["moe_torch_flow"]),
                Col::F64("latency", vec![1.0]),
            ],
        );
        let plain = MoeTable::new(without.path().to_path_buf());
        assert!(
            !plain
                .low_latency_available()
                .expect("moe_perf.parquet must load")
        );
    }

    #[test]
    fn exact_versioned_moe_rejects_conflicting_latencies_in_either_order() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("sglang/1.0");
        let primary = root.join("moe_perf.parquet");
        let fallback = tmp.path().join("moe/sglang/1.0/moe_perf.parquet");
        let write = |path: &std::path::Path, tokens: Vec<i64>, prices: Vec<f64>| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let n = prices.len();
            let mut columns = vec![
                Col::Str("version", vec!["1.0"; n]),
                Col::Str("kernel_source", vec!["kernel"; n]),
                Col::Str("moe_dtype", vec!["fp8"; n]),
                Col::Str("distribution", vec!["uniform"; n]),
                Col::I64("num_tokens", tokens),
                Col::F64("latency", prices),
            ];
            for field in [
                "hidden_size",
                "inter_size",
                "topk",
                "num_experts",
                "moe_tp_size",
                "moe_ep_size",
            ] {
                columns.push(Col::I64(field, vec![1; n]));
            }
            write_parquet(path, &columns);
        };
        let table = |primary_filter| {
            let sources = PerfDbSources::from([(
                "moe_perf.parquet".into(),
                vec![
                    PerfSource(primary.clone(), primary_filter),
                    PerfSource(fallback.clone(), None),
                ],
            )]);
            MoeTable::with_sources(root.clone(), &SourceResolver::fixed(sources)).unwrap()
        };
        let exact = |table: &MoeTable, kernel, tokens| {
            table.exact_versioned_latency("1.0", kernel, "fp8", "uniform", 1, 1, 1, 1, 1, 1, tokens)
        };
        write(&fallback, vec![1, 2, 2, 3], vec![6.0, 7.0, 9.0, 8.0]);
        for (first, second) in [(1.0, 1.0), (1.0, 9.0), (9.0, 1.0)] {
            write(&primary, vec![1, 1, 2], vec![first, second, 2.0]);
            let table = table(None);
            let merged = table
                .slice_points_for_kernel_source("kernel", "fp8", "uniform", 1, 1, 1, 1, 1, 1)
                .unwrap();
            assert_eq!(merged, [(1, first), (2, 2.0), (3, 8.0)]);
            assert_eq!(exact(&table, "kernel", 2).unwrap(), 2.0);
            assert_eq!(exact(&table, "kernel", 3).unwrap(), 8.0);
            let reference = exact(&table, "kernel", 1);
            if first == second {
                assert_eq!(reference.unwrap(), first);
            } else {
                assert!(
                    matches!(reference, Err(AicError::InvalidPerfData(s)) if s.contains("conflicting MoE latencies"))
                );
            }
        }
        std::fs::write(&primary, b"invalid parquet").unwrap();
        let filtered = table(Some(vec!["other".into()]));
        assert_eq!(exact(&filtered, "kernel", 3).unwrap(), 8.0);
        assert!(
            matches!(exact(&filtered, "other", 1), Err(AicError::InvalidPerfData(s)) if s.contains("cannot load exact"))
        );
    }

    #[test]
    fn kimi_fused_moe_exact_interpolated_and_component_fallback() {
        use crate::operators::kimi_fused_moe::{KERNEL, KimiK31FusedMoeOp, MoeCell, MoeReference};
        use crate::operators::{FallbackOp, MoeOp, Op, RuntimeContext, Source};
        use crate::perf_database::PerfDatabase;
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};

        let version = "0.0.0.dev1+ge79de62d2.d20261104";
        let standalone = "sglang_mxfp4_flashinfer_trtllm_moe";
        let distribution = "power_law_1.01";
        let quant = MoeQuantMode::W4a8Mxfp4Mxfp8Trtllm;
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::copy(
            crate::test_systems::path("gb300.yaml"),
            root.join("gb300.yaml"),
        )
        .unwrap();
        std::fs::create_dir_all(root.join("data/gb300/sglang/0.5.21")).unwrap();
        let parquet =
            |gpu: &str| root.join(format!("data/{gpu}/moe/sglang/{version}/moe_perf.parquet"));
        let source = parquet("gb300");
        std::fs::create_dir_all(source.parent().unwrap()).unwrap();
        write_parquet(
            &source,
            &[
                Col::Str("version", vec!["0.5.14", version, version]),
                Col::Str("kernel_source", vec![KERNEL, standalone, KERNEL]),
                Col::Str("moe_dtype", vec!["w4a8_mxfp4_mxfp8"; 3]),
                Col::I64("num_tokens", vec![1; 3]),
                Col::I64("hidden_size", vec![3584; 3]),
                Col::I64("inter_size", vec![3072; 3]),
                Col::I64("topk", vec![16; 3]),
                Col::I64("num_experts", vec![896; 3]),
                Col::I64("moe_tp_size", vec![8; 3]),
                Col::I64("moe_ep_size", vec![1; 3]),
                Col::Str("distribution", vec![distribution; 3]),
                Col::F64("latency", vec![9.0, 8.0, 1.0]),
            ],
        );
        // The injected foreign path cannot supply the calibrated reference, even at higher priority.
        let sources = PerfDbSources::from([(
            "moe_perf.parquet".into(),
            vec![
                PerfSource(parquet("b300_sxm"), None),
                PerfSource(source.clone(), Some(vec!["uncollected".into()])),
                PerfSource(source.clone(), Some(vec![standalone.into()])),
                PerfSource(source, Some(vec![KERNEL.into()])),
            ],
        )]);
        let db =
            PerfDatabase::load_with_sources(root, "gb300", "sglang", "0.5.21", &sources).unwrap();
        let table = &db.moe;
        let dtype = quant.name();
        let lookup = |version, source, dist, b| {
            table
                .exact_versioned_latency(version, source, dtype, dist, 16, 896, 3584, 3072, 8, 1, b)
        };
        assert_eq!(lookup(version, standalone, distribution, 1).unwrap(), 8.0);
        assert_eq!(lookup(version, KERNEL, distribution, 1).unwrap(), 1.0);
        for missing in [
            lookup("0.5.14", KERNEL, distribution, 1),
            lookup(version, "missing", distribution, 1),
            lookup(version, KERNEL, "uniform", 1),
            lookup(version, KERNEL, distribution, 2),
        ] {
            assert!(matches!(missing, Err(AicError::InvalidPerfData(_))));
        }

        let expert = MoeOp {
            moe_kernel_source: Some(KERNEL.into()),
            scale_factor: 92.0,
            ..MoeOp::new("expert", 3584, 3072, 16, 896, 8, 1, quant, distribution)
        };
        let component = Op::Moe(MoeOp {
            moe_kernel_source: Some(standalone.into()),
            ..expert.clone()
        });
        let cell = |past, exposed_front_ms, routed_scale, shared_exposed_ms| MoeCell {
            reference: MoeReference::StandaloneLaneMs(92.0),
            batch: 1,
            past,
            exposed_front_ms,
            routed_scale,
            shared_exposed_ms,
        };
        let fused = KimiK31FusedMoeOp {
            name: "generation_kimi_fused_moe".into(),
            scale_factor: 1.0,
            expert,
            cells: vec![cell(512, 1.0, 0.5, 3.0), cell(2048, 2.0, 1.5, 4.0)],
        };
        let reject_cells = |change: fn(&mut Vec<MoeCell>)| {
            let mut op = fused.clone();
            change(&mut op.cells);
            let err = op.validate_database(&db).unwrap_err();
            assert!(matches!(err, AicError::InvalidPerfData(_)), "{err}");
        };
        reject_cells(Vec::clear);
        reject_cells(|rows| rows.reverse());
        reject_cells(|rows| rows[1].past = rows[0].past);
        reject_cells(|rows| rows[0].batch = 0);
        reject_cells(|rows| rows[0].past = 0);
        reject_cells(|rows| rows[0].exposed_front_ms = f64::NAN);
        reject_cells(|rows| rows[0].exposed_front_ms = -1.0);
        reject_cells(|rows| rows[0].shared_exposed_ms = f64::INFINITY);
        reject_cells(|rows| rows[0].shared_exposed_ms = -1.0);
        reject_cells(|rows| rows[0].routed_scale = f64::NAN);
        reject_cells(|rows| rows[0].routed_scale = 0.0);
        reject_cells(|rows| rows[0].routed_scale = -1.0);

        let reject_expert = |change: fn(&mut MoeOp)| {
            let mut op = fused.clone();
            change(&mut op.expert);
            let err = op.validate_database(&db).unwrap_err();
            assert!(matches!(err, AicError::InvalidEngineConfig(_)), "{err}");
        };
        reject_expert(|expert| expert.quant_mode = MoeQuantMode::Fp8Block);
        reject_expert(|expert| expert.moe_kernel_source = None);
        reject_expert(|expert| expert.workload_distribution = "uniform".into());
        reject_expert(|expert| expert.hidden_size = 4096);
        reject_expert(|expert| expert.scale_factor = 91.0);
        reject_expert(|expert| expert.attention_dp_size = 2);
        reject_expert(|expert| expert.is_context = true);
        reject_expert(|expert| expert.is_gated = false);
        reject_cells(|rows| rows[0].reference = MoeReference::StandaloneLaneMs(10.0));
        fused.validate_readiness(&db).unwrap();
        let mut stale = fused.clone();
        for cell in &mut stale.cells {
            cell.reference = MoeReference::StandaloneLaneMs(93.0);
        }
        assert!(
            matches!(stale.validate_readiness(&db), Err(AicError::InvalidPerfData(s)) if s.contains("expected 93 ms"))
        );
        let mut missing_batch = fused.clone();
        missing_batch.cells.push(MoeCell {
            batch: 4,
            ..fused.cells[0].clone()
        });
        assert!(
            matches!(missing_batch.validate_readiness(&db), Err(AicError::InvalidPerfData(s)) if s.contains("at 4 tokens"))
        );
        let roofline =
            |op: &Op| crate::operators::fpm_sol::op_sol_latency_ms(op, &db, 1.0, 1.0, 512.0, 0.0);
        let component_roofline = roofline(&component).unwrap();
        let diagnostic = db.sol_full_view();
        let ctx = RuntimeContext {
            s: 513,
            ..Default::default()
        };
        let expected_sol = component.query(&diagnostic, &ctx).unwrap().sol.unwrap();
        assert!(expected_sol.math_ms > 0.0 && expected_sol.mem_ms > 0.0);
        let ar = Op::KimiK31FusedAllReduce(serde_json::from_str(
            r#"{"name":"ar","scale_factor":1,"cells":[{"batch":1,"past":512,"exposed_ms":0.75},{"batch":1,"past":2048,"exposed_ms":1.25}]}"#,
        ).unwrap());
        let moe = Op::KimiK31FusedMoe(fused);
        for curve in [&ar, &moe] {
            assert!(
                matches!(roofline(curve), Err(AicError::PerfDatabase(s)) if s.contains("component SOL"))
            );
        }
        let primary = Op::Overlap(crate::operators::OverlapOp::new(
            "wrapped",
            vec![],
            vec![moe],
        ));
        let op = Op::Fallback(FallbackOp::new("moe", primary, vec![component.clone()]));
        assert_eq!(op.query(&diagnostic, &ctx).unwrap().sol, Some(expected_sol));
        // The FPM roofline also prices the retained expert for a silicon-only primary.
        assert_eq!(roofline(&op).unwrap(), component_roofline);
        // Restore the pair in its own native slot. Only batch 1 has a graph cell.
        let decode_engine = |ops| {
            let identity = serde_json::from_value(serde_json::json!({
                "schema_version": 1, "model_name": "moonshotai/Kimi-K3.1-Pro",
                "system_name": "gb300", "backend": "sglang", "backend_version": version,
                "tp_size": 8, "pp_size": 1, "moe_tp_size": 8, "enable_shared_layer": false,
                "weight_dtype": "bfloat16", "activation_dtype": "bfloat16", "kv_cache_dtype": "fp8",
                "moe_dtype": "w4a8_mxfp4_mxfp8", "extra": {"attention_backend":"flashmla","comm_quant_mode":"half"}
            })).unwrap();
            let spec = crate::perfmodel::engine::spec::EngineSpec::new(identity, vec![], ops);
            let engine = crate::perfmodel::engine::Engine::from_spec_bytes(
                &spec.to_bincode().unwrap(),
                root,
            )
            .unwrap();
            engine
                .validate_forward_pass_readiness(crate::ForwardPassWorkerType::Decode)
                .unwrap();
            engine
        };
        let norm = Op::Elementwise(crate::operators::ElementwiseOp::new("norm", 8192.0));
        let finalize = Op::Fallback(FallbackOp::new("finalize", ar.clone(), vec![norm.clone()]));
        let native = decode_engine(vec![op.clone(), finalize]);
        let components = decode_engine(vec![component, norm]);
        assert_eq!(native.predict_decode_latency_total(1, 512).unwrap(), 50.75);
        let fallback_ms = components.predict_decode_latency_total(2, 2 * 512).unwrap();
        assert!(fallback_ms.is_finite() && fallback_ms > 0.0);
        assert_eq!(
            native.predict_decode_latency_total(2, 2 * 512).unwrap(),
            fallback_ms
        );

        // The 50 ms MoE and 0.75 ms finalize add only in the serial arm.
        for (a, b, expected) in [
            (vec![op.clone(), ar.clone()], vec![], 50.75),
            (vec![op.clone()], vec![ar], 50.0),
        ] {
            let layout = Op::Overlap(crate::operators::OverlapOp::new("layout", a, b));
            assert_eq!(layout.query(&db, &ctx).unwrap().latency_ms, expected);
        }
        // At the endpoints, 92 layers at 1 ms give 1 + 46 + 3 and 2 + 138 + 4.
        // The midpoint is 97 ms. Outside the bracket the standalone component costs 92 × 8 ms.
        // Static decode's 2049-token attention length has 2048 cached tokens.
        let upper = op
            .query_with_decode_history(&db, &RuntimeContext { s: 2049, ..ctx }, 2048)
            .unwrap();
        assert_eq!((upper.latency_ms, upper.source), (144.0, Source::Estimated));
        for (past, ms, source) in [
            (512, 50.0, Source::Estimated),
            (1280, 97.0, Source::Estimated),
            (2049, 736.0, Source::Silicon),
        ] {
            let ctx = RuntimeContext {
                s: past + 1,
                ..Default::default()
            };
            let result = op.query(&db, &ctx).unwrap();
            assert_eq!(
                (result.latency_ms, result.source),
                (ms, source),
                "past={past}"
            );
        }
    }

    #[test]
    fn moe_exact_kernel_source_selects_the_requested_sglang_lane() {
        // Both lanes cover the same FP8 MoE shape. Unset retains the legacy
        // first-row/default result; an exact selector must use only its lane.
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};

        let tmp = tempfile::tempdir().expect("tmpdir");
        write_parquet(
            &tmp.path().join("moe_perf.parquet"),
            &[
                Col::Str("moe_dtype", vec!["fp8_block", "fp8_block"]),
                Col::I64("num_tokens", vec![1024, 1024]),
                Col::I64("hidden_size", vec![8192, 8192]),
                Col::I64("inter_size", vec![2048, 2048]),
                Col::I64("topk", vec![10, 10]),
                Col::I64("num_experts", vec![512, 512]),
                Col::I64("moe_tp_size", vec![1, 1]),
                Col::I64("moe_ep_size", vec![8, 8]),
                Col::Str("distribution", vec!["power_law_1.2", "power_law_1.2"]),
                Col::Str(
                    "kernel_source",
                    vec!["sglang_fused_moe_triton", "sglang_flashinfer_trtllm_moe"],
                ),
                Col::F64("latency", vec![1.0, 0.25]),
            ],
        );
        let table = MoeTable::new(tmp.path().to_path_buf());

        let legacy = table
            .query(
                None,
                1024,
                8192,
                2048,
                10,
                512,
                1,
                8,
                MoeQuantMode::Fp8Block,
                "power_law_1.2",
                &proxy_sol,
            )
            .expect("default lane resolves");
        let flashinfer = table
            .query(
                Some("sglang_flashinfer_trtllm_moe"),
                1024,
                8192,
                2048,
                10,
                512,
                1,
                8,
                MoeQuantMode::Fp8Block,
                "power_law_1.2",
                &proxy_sol,
            )
            .expect("requested FlashInfer lane resolves");

        assert_eq!(legacy.map(|leaf| leaf.latency), Some(1.0));
        assert_eq!(flashinfer.map(|leaf| leaf.latency), Some(0.25));

        let error = table
            .query(
                Some("sglang_missing_moe"),
                1024,
                8192,
                2048,
                10,
                512,
                1,
                8,
                MoeQuantMode::Fp8Block,
                "power_law_1.2",
                &proxy_sol,
            )
            .expect_err("an unavailable exact lane must not fall back to the default");
        assert!(error.to_string().contains("sglang_missing_moe"));
    }

    /// ENERGY oracle on a synthetic power-carrying fixture. Python twin
    /// (pandas fixture, `energy_test_fixtures` spec):
    ///
    /// ```text
    /// db.query_moe(num_tokens=1536, hidden_size=4096, inter_size=2048,
    ///              topk=2, num_experts=8, moe_tp_size=1, moe_ep_size=1,
    ///              quant_mode=MoEQuantMode.bfloat16,
    ///              workload_distribution="uniform", database_mode=SILICON)
    /// # -> latency=2.0, energy=300.0
    /// ```
    #[test]
    fn moe_energy_matches_python_oracle() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let tmp = tempfile::tempdir().expect("tmpdir");
        write_parquet(
            &tmp.path().join("moe_perf.parquet"),
            &[
                Col::Str("moe_dtype", vec!["bfloat16", "bfloat16"]),
                Col::I64("num_tokens", vec![1024, 2048]),
                Col::I64("hidden_size", vec![4096, 4096]),
                Col::I64("inter_size", vec![2048, 2048]),
                Col::I64("topk", vec![2, 2]),
                Col::I64("num_experts", vec![8, 8]),
                Col::I64("moe_tp_size", vec![1, 1]),
                Col::I64("moe_ep_size", vec![1, 1]),
                Col::Str("distribution", vec!["uniform", "uniform"]),
                Col::Str("kernel_source", vec!["moe_torch_flow", "moe_torch_flow"]),
                Col::F64("latency", vec![1.0, 3.0]),
                Col::F64("power", vec![100.0, 200.0]),
            ],
        );
        let table = MoeTable::new(tmp.path().to_path_buf());
        let v = table
            .query(
                None,
                1536,
                4096,
                2048,
                2,
                8,
                1,
                1,
                MoeQuantMode::Bfloat16,
                "uniform",
                &proxy_sol,
            )
            .unwrap()
            .unwrap();
        assert!((v.latency - 2.0).abs() < 1e-9, "latency {}", v.latency);
        assert!(
            (v.energy - 300.0).abs() < 1e-9 * 300.0,
            "energy {}",
            v.energy
        );
    }
}
