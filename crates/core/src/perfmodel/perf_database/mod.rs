// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Modular perf database with one table owner per op family.
//!
//! Each per-family submodule (`gemm`, etc.) owns its parquet loaders, query API,
//! and runtime cache. Loading is lazy: `PerfDatabase::load` only resolves
//! paths and parses the system YAML; each table's parquet data is read on first
//! query via `OnceLock`. Submodules cover the full op-family set: gemm,
//! attention, mla, dsa, dsv4, mhc, moe, communication, state-space, and
//! the TRT-LLM all-to-all table.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::common::enums::{DatabaseMode, TransferPolicy};
use crate::common::error::AicError;
use crate::common::system_spec::SystemSpec;
use crate::config::{PerfDbSources, PerfSource};
use crate::operators::moe::MoeReferenceMemo;
use crate::operators::util_empirical::{DeltaLookupCache, ProvenanceTier, UtilGridCache};

/// The five known framework and framework-agnostic backend directory names. Mirrors the
/// SDK loader's `KNOWN_BACKEND_DIRS`
/// (`python/aisim/src/aisim_core/sdk/perf_database.py`): any other
/// first-level directory under a system's data dir is a family dir containing
/// `<backend>/<version>` subtrees.
/// Keep textually identical to the CANONICAL `_KNOWN_BACKEND_DIRS` in
/// `python/aisim/src/aisim_core/sdk/operations/base.py`, which lists
/// every copy that must stay in sync (Rust cannot import the Python set).
const KNOWN_BACKEND_DIRS: [&str; 5] = ["trtllm", "sglang", "vllm", "nccl", "oneccl"];

/// Test-only compatibility shim over [`SourceResolver::fixed`]'s map
/// semantics (present-but-empty = veto, absent = default-primary with the
/// family walk). Production code threads a [`SourceResolver`] instead.
#[cfg(test)]
pub(crate) fn resolve_op_sources(
    perf_db_sources: &PerfDbSources,
    basename: &str,
    data_root: &Path,
) -> Vec<PerfSource> {
    SourceResolver::fixed(perf_db_sources.clone())
        .sources_for(basename, data_root)
        .expect("fixed-map resolution is infallible")
}

/// Reloads allowed when a staged-library marker changes during a shared load.
const SHARED_LOAD_GENERATION_ATTEMPTS: usize = 3;

/// Stable identity string for one load input set, used as the shared-tables
/// memo key. The resolver renders its own identity: live resolution is a pure
/// function of the load identity + policy; a fixed map renders its full
/// contents. `\x1f` (unit separator) keeps boundaries unambiguous; non-UTF-8
/// paths degrade lossily instead of failing.
/// Process-global (or test-private) memo behind [`PerfDatabase::load_resolved_shared`],
/// keeping the systems root each entry was loaded from.
type SharedTablesMemo = Mutex<HashMap<String, (PathBuf, Weak<PerfTables>)>>;

/// Digest of the staged-library marker, empty for a root without one. A managed
/// staging can atomically replace a library at the same paths. Its verified
/// marker identifies the generation (pair digests, system YAML and overlay
/// targets). Hash only this small preparation record, never the potentially
/// large parquet on every engine construction. Ordinary roots without a marker
/// retain their existing immutable-root cache behavior. Only an absent marker
/// means "ordinary root"; any other read error fails the load rather than
/// silently disabling generation tracking.
pub(crate) fn staged_generation(systems_root: &Path) -> Result<String, AicError> {
    let path = systems_root.join(".staged.json");
    match std::fs::read(&path) {
        Ok(bytes) => Ok(blake3::hash(&bytes).to_hex().to_string()),
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(source) => Err(AicError::Io { path, source }),
    }
}

fn shared_tables_key(
    systems_root: &Path,
    system: &str,
    backend: &str,
    version: &str,
    resolver: &SourceResolver,
    fpm_parquet_path: Option<&Path>,
    generation: &str,
) -> String {
    format!(
        "{}\x1f{system}\x1f{backend}\x1f{version}\x1f{}\x1f{}\x1f{generation}",
        systems_root.display(),
        resolver.identity_key(),
        fpm_parquet_path.map_or_else(String::new, |path| path.display().to_string())
    )
}

fn global_shared_tables() -> &'static SharedTablesMemo {
    static SHARED_TABLES: OnceLock<SharedTablesMemo> = OnceLock::new();
    SHARED_TABLES.get_or_init(Default::default)
}

/// Stop sharing the tables loaded for `system` from `systems_root`, under any
/// spelling of that directory, except `keep`. Databases that hold them keep
/// them; the next shared load parses the files again. A state snapshot
/// fingerprints the data before its estimator loads it, so the estimator must
/// not adopt tables that another engine parsed before that fingerprint.
pub(crate) fn unshare_tables(systems_root: &Path, system: &str, keep: &[Arc<PerfTables>]) {
    unshare_tables_in(global_shared_tables(), systems_root, system, keep);
}

fn unshare_tables_in(
    memo: &SharedTablesMemo,
    systems_root: &Path,
    system: &str,
    keep: &[Arc<PerfTables>],
) {
    let identity = |path: &Path| std::fs::canonicalize(path).or_else(|_| std::path::absolute(path));
    let Ok(target) = identity(systems_root) else {
        return;
    };
    memo.lock().unwrap().retain(|_, (root, tables)| {
        tables.upgrade().is_some_and(|tables| {
            tables.system != system
                || identity(root).map_or(true, |root| root != target)
                || keep.iter().any(|kept| Arc::ptr_eq(kept, &tables))
        })
    });
}

/// Scan family-first sibling dirs for `<family>/<backend>/<version>/<basename>`,
/// where `<data_dir>` (the family dirs' parent) and `<backend>/<version>` are
/// derived from `data_root` (`<data_dir>/<backend>/<version>`). Mirrors
/// `operations/base.py::resolve_op_data_path`'s family walk: dot-dirs are
/// skipped.
pub(crate) fn find_in_family_dirs(data_root: &Path, basename: &str) -> Option<PathBuf> {
    let version = data_root.file_name()?.to_str()?;
    let backend = data_root.parent()?.file_name()?.to_str()?;
    let data_dir = data_root.parent()?.parent()?;
    for entry in std::fs::read_dir(data_dir).ok()?.flatten() {
        let name = entry.file_name();
        let name = match name.to_str() {
            Some(name) => name,
            None => continue,
        };
        if name.starts_with('.') || KNOWN_BACKEND_DIRS.contains(&name) {
            continue;
        }
        let candidate = entry.path().join(backend).join(version).join(basename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// True when at least one family-first dir directly under `system_data_root`
/// (any first-level entry whose name is not in `KNOWN_BACKEND_DIRS`) contains
/// a `<backend>/<version>` subdirectory. Lets [`PerfDatabase::load_with_sources`]
/// accept a tuple whose operation tables live in family dirs — no
/// `<backend>/<version>` dir needs to exist as long as some family dir holds
/// the tuple. The actual per-file resolution then happens inside each table's
/// `resolver.sources_for` call via `find_in_family_dirs`.
fn has_family_backend_version(system_data_root: &Path, backend: &str, version: &str) -> bool {
    let entries = match std::fs::read_dir(system_data_root) {
        Ok(entries) => entries,
        Err(_) => return false,
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = match name.to_str() {
            Some(name) => name,
            None => continue,
        };
        if KNOWN_BACKEND_DIRS.contains(&name) || !entry.path().is_dir() {
            continue;
        }
        if entry.path().join(backend).join(version).is_dir() {
            return true;
        }
    }
    false
}

/// NCCL/OneCCL system-wide perf data lives under
/// `<system_data_root>/comm/{nccl,oneccl}/<version>` (the collector always
/// writes NCCL/OneCCL under the single `comm` family, unlike the per-backend
/// families gemm/attention/etc. use — there is only ever one comm family).
/// Python's loader (`operations/base.py::resolve_op_data_path`) discovers the
/// family dir structurally by scanning every first-level entry under
/// `system_data_root`; Rust hardcodes the one `comm` candidate instead, since
/// NCCL/OneCCL only ever land under that name in practice — a plain path
/// check is simpler than a directory scan and behaves identically here.
///
/// Tables in `<system_data_root>/{nccl,oneccl}/<version>` and a retired
/// marker file in the family dir are errors: both used to change which
/// directory is read, so neither is skipped silently.
fn comm_root(
    system_data_root: &Path,
    backend_dir: &str,
    version: &str,
) -> Result<PathBuf, AicError> {
    reject_backend_first_op_data(system_data_root, backend_dir)?;
    let family_root = system_data_root
        .join("comm")
        .join(backend_dir)
        .join(version);
    reject_retired_markers(&family_root)?;
    Ok(family_root)
}

/// Whether a row's `kernel_source` passes a source's filter, mirroring Python
/// `_read_filtered_rows`: `None` admits every row; a `Some` allowlist keeps only
/// rows whose `kernel_source` value is in the set (a row missing the column is
/// dropped, since Python's `row.get("kernel_source") in ks_filter` is `False`
/// for `None`). Shared by every op table's multi-source loader.
pub(crate) fn kernel_source_ok(
    filter: Option<&[String]>,
    ks_col: Option<usize>,
    row: &parquet_loader::PerfRow,
) -> Result<bool, AicError> {
    match filter {
        None => Ok(true),
        Some(allow) => match row.str_optional(ks_col)? {
            Some(ks) => Ok(allow.iter().any(|a| a == ks)),
            None => Ok(false),
        },
    }
}

pub mod attention;
mod axis_curve;
pub mod communication;
pub mod dsa;
pub mod dsv4;
pub mod dsv41;
pub mod dsv4_megamoe;
pub mod fpm_forward;
pub mod gemm;
pub mod glm53flash;
mod interpolation;
pub mod mhc;
pub mod mla;
pub mod moe;
pub mod moe_a2a;
pub mod moe_expert_compute;
mod moe_index;
pub mod msa;
pub mod nvsa;
pub mod parquet_loader;
pub mod perf_interp;
pub mod source_resolution;
pub mod state_space;
pub mod table_view;
pub mod trtllm_alltoall;
pub mod wideep_mla;

pub use attention::AttentionTable;
pub use communication::CommunicationTable;
pub use dsa::DsaTable;
#[allow(unused_imports)]
pub use dsv4::{AttnKind, Dsv4Table};
pub use dsv4_megamoe::Dsv4MegaMoeTable;
pub use dsv41::Dsv41Table;
pub use fpm_forward::FpmForwardTable;
pub use gemm::GemmTable;
pub use glm53flash::Glm53AttentionTable;
pub use mhc::MhcTable;
pub use mla::MlaTable;
pub use moe::MoeTable;
pub use moe_a2a::MoeA2aTable;
pub use moe_expert_compute::MoeExpertComputeTable;
pub use msa::MsaTable;
pub use nvsa::NvsaTable;
#[allow(unused_imports)]
pub use source_resolution::{ResolveCtx, SourceResolver, resolve_one};
use source_resolution::{reject_backend_first_op_data, reject_retired_markers};
pub use state_space::StateSpaceTable;
pub use trtllm_alltoall::TrtllmAlltoallTable;
pub use wideep_mla::WideEpMlaTable;

/// The loaded per-family perf tables for one caller-facing
/// `<system>/<backend>/<version>` tuple — the mode-independent,
/// immutable-after-load data half of
/// [`PerfDatabase`]. Shared (via `Arc`) between mode views.
pub struct PerfTables {
    pub system: String,
    pub backend: String,
    pub version: String,
    pub system_spec: SystemSpec,
    pub data_root: PathBuf,
    pub gemm: GemmTable,
    pub attention: AttentionTable,
    pub mla: MlaTable,
    pub moe: MoeTable,
    pub moe_a2a: MoeA2aTable,
    pub moe_expert_compute: MoeExpertComputeTable,
    pub communication: CommunicationTable,
    pub dsa: DsaTable,
    pub msa: MsaTable,
    pub nvsa: NvsaTable,
    pub dsv4: Dsv4Table,
    pub dsv41: Dsv41Table,
    /// GLM-5.3-Flash sparse-MLA attention module (exact runtime only).
    pub glm53_attention: Glm53AttentionTable,
    pub dsv4_megamoe: Dsv4MegaMoeTable,
    pub mhc: MhcTable,
    pub trtllm_alltoall: TrtllmAlltoallTable,
    pub wideep_mla: WideEpMlaTable,
    pub state_space: StateSpaceTable,
    pub fpm_forward: FpmForwardTable,
    /// The load's source resolver, retained so the table views
    /// (`table_view.rs`) can resolve any basename on demand through the same
    /// channel logic the query tables used.
    pub source_resolver: Arc<SourceResolver>,
}

/// Modular performance database for a specific
/// `<system>/<backend>/<version>` tuple.
///
/// `load` does the cheap work: resolves the data directory from the system
/// YAML and constructs empty per-family tables. The first query on each
/// family triggers the CSV read.
///
/// Structurally this is a mode-configured VIEW over shared [`PerfTables`]
/// (mirroring Python's configured query views): the tables deref through, so
/// `db.gemm` / `db.system_spec` read as before, while `database_mode` /
/// `transfer_policy` are per-view. [`PerfDatabase::silicon_view`] derives the
/// SILICON view `FallbackOp` (and MSA's cross-op DSA probe) evaluate against
/// under HYBRID.
pub struct PerfDatabase {
    tables: Arc<PerfTables>,
    /// Query mode (Python's `database._default_database_mode`). SILICON
    /// queries collected tables only; HYBRID falls back to the util-space
    /// empirical layer on a typed silicon miss; EMPIRICAL always answers
    /// `SOL/util`. Defaults to SILICON; `Engine::from_spec_bytes` overwrites
    /// it from the spec.
    pub database_mode: DatabaseMode,
    /// Enabled empirical transfer kinds (Python's `database.transfer_policy`).
    pub transfer_policy: TransferPolicy,
    /// Memo of built util-calibration grids, keyed by op/slice identity
    /// (see `operators::util_empirical`). Tables are immutable after load and
    /// grid keys name their slice, so the memo is shared across mode views
    /// and never needs invalidation.
    pub util_grids: Arc<UtilGridCache>,
    /// Memo of zero-aware delta lookups (the `compute_scale` empirical
    /// mechanism); same keying/lifetime rationale as `util_grids`.
    pub delta_lookups: Arc<DeltaLookupCache>,
    /// Memo of the references the MoE empirical path resolved (see
    /// `operators::moe::MoeReferenceKey`); shared across mode views like
    /// `util_grids`.
    pub(crate) moe_references: Arc<MoeReferenceMemo>,
    /// Max-rank empirical provenance tier fired since the last
    /// [`PerfDatabase::reset_provenance`] (Rust mirror of Python's
    /// `capture_provenance` contextvar in `sdk/operations/util_empirical.py`).
    /// Shared across mode views (`silicon_view` clones) like `util_grids`, so
    /// notes made through a derived view land on the run's accumulator. The
    /// engine FFI resets it per `run_static`/step call and reads the worst
    /// tier back for the Python bridge / support-matrix HYBRID labelling.
    /// Memo entries attribute tiers on the noting thread instead
    /// ([`crate::memo`]), so they never read or clear this cell.
    provenance: Arc<AtomicU8>,
}

impl std::ops::Deref for PerfDatabase {
    type Target = PerfTables;

    fn deref(&self) -> &PerfTables {
        &self.tables
    }
}

impl PerfDatabase {
    /// Test-only: swap the fpm_forward table so fixtures can point it at a
    /// temp collector pair while every other table stays on the checked-in
    /// fixture DB. The fixture db must be uniquely owned (no clones yet).
    #[cfg(test)]
    pub(crate) fn set_fpm_forward_for_test(&mut self, table: FpmForwardTable) {
        Arc::get_mut(&mut self.tables)
            .expect("test fixture db must be uniquely owned")
            .fpm_forward = table;
    }

    /// Resolve and parse the system YAML, locate the per-version data
    /// directory, and construct lazy table owners.
    ///
    /// `systems_root` points at `python/aisim/src/aisim_core/systems`. `system` is a
    /// basename like `b200_sxm`. `backend` is `vllm` / `sglang` / `trtllm`.
    /// `version` is the backend version directory name (e.g. `0.24.0`).
    pub fn load(
        systems_root: &Path,
        system: &str,
        backend: &str,
        version: &str,
    ) -> Result<Self, AicError> {
        Self::load_with_sources(
            systems_root,
            system,
            backend,
            version,
            &PerfDbSources::default(),
        )
    }

    /// Like [`PerfDatabase::load`], but honours an explicit pre-materialized
    /// shared-layer source map (tests / synthetic injections). For op files
    /// present in the map, the ordered source list (with per-source
    /// `kernel_source` filters) is used instead of the single primary file.
    /// Op files absent from the map fall back to the primary `data_root`
    /// (identical to [`PerfDatabase::load`]). Production engine loads use
    /// [`PerfDatabase::load_resolved`] instead — the engine owns source
    /// resolution (`source_resolution.rs`) since the deprecation-cleanup PR.
    pub fn load_with_sources(
        systems_root: &Path,
        system: &str,
        backend: &str,
        version: &str,
        perf_db_sources: &PerfDbSources,
    ) -> Result<Self, AicError> {
        Self::load_with_sources_opts(
            systems_root,
            system,
            backend,
            version,
            perf_db_sources,
            false,
        )
    }

    /// [`PerfDatabase::load_with_sources`] with an estimate-only escape hatch:
    /// `tolerate_missing_data` skips the perf-data-directory existence gate so
    /// a system that ships only a spec yaml (Python's `allow_missing_data`
    /// "estimate" databases) can still back a formula-only SOL or EMPIRICAL
    /// view, and any table-backed lookup raises its own per-family miss lazily.
    /// SILICON/HYBRID callers must keep the loud gate:
    /// a typo'd version string should fail at load, not as per-op misses.
    pub fn load_with_sources_opts(
        systems_root: &Path,
        system: &str,
        backend: &str,
        version: &str,
        perf_db_sources: &PerfDbSources,
        tolerate_missing_data: bool,
    ) -> Result<Self, AicError> {
        Self::load_with_resolver(
            systems_root,
            system,
            backend,
            version,
            Arc::new(SourceResolver::fixed(perf_db_sources.clone())),
            tolerate_missing_data,
            None,
        )
    }

    /// The live-resolution context for a load identity. Reads the system
    /// yaml to locate the data dir; policy flags mirror the Python view's
    /// `enable_shared_layer` / `strict_provenance` attributes.
    pub fn resolve_ctx(
        systems_root: &Path,
        system: &str,
        backend: &str,
        version: &str,
        enable_shared_layer: bool,
        strict_provenance: bool,
    ) -> Result<ResolveCtx, AicError> {
        let system_yaml = systems_root.join(format!("{system}.yaml"));
        let spec = SystemSpec::load(&system_yaml)?;
        Ok(ResolveCtx {
            systems_root: systems_root.to_path_buf(),
            system_data_root: systems_root.join(&spec.data_dir),
            backend: backend.to_string(),
            version: version.to_string(),
            enable_shared_layer,
            strict: strict_provenance,
        })
    }

    /// Load with ENGINE-OWNED shared-layer source resolution (Collector V3
    /// design §6): every table's source list is resolved live from the
    /// perf-data tree (`source_resolution.rs`) — primary, declared reuse,
    /// nearest-earlier fallback, and manifest-gated cross-backend fill —
    /// exactly as the retired Python `_build_op_sources` did. This is the
    /// production path behind `Engine::from_spec_bytes`.
    pub fn load_resolved(
        systems_root: &Path,
        system: &str,
        backend: &str,
        version: &str,
        enable_shared_layer: bool,
        strict_provenance: bool,
        tolerate_missing_data: bool,
    ) -> Result<Self, AicError> {
        let ctx = Self::resolve_ctx(
            systems_root,
            system,
            backend,
            version,
            enable_shared_layer,
            strict_provenance,
        )?;
        Self::load_with_resolver(
            systems_root,
            system,
            backend,
            version,
            Arc::new(SourceResolver::live(ctx)),
            tolerate_missing_data,
            None,
        )
    }

    fn load_with_resolver(
        systems_root: &Path,
        system: &str,
        backend: &str,
        version: &str,
        resolver: Arc<SourceResolver>,
        tolerate_missing_data: bool,
        fpm_parquet_path: Option<&Path>,
    ) -> Result<Self, AicError> {
        let system_yaml = systems_root.join(format!("{system}.yaml"));
        let spec = SystemSpec::load(&system_yaml)?;
        let system_data_root = systems_root.join(&spec.data_dir);
        let data_root = system_data_root.join(backend).join(version);
        // Operation tables live in `<family>/<backend>/<version>` dirs (family
        // = any first-level dir under `system_data_root` other than the known
        // backend names). The backend-first `<backend>/<version>` dir holds
        // only the FPM table; operation data there is an error, not a
        // fallback. `data_root` stays the backend-first path — each table's
        // `resolver.sources_for` call resolves the actual per-file location.
        if resolver.is_live() {
            reject_backend_first_op_data(&system_data_root, backend)?;
            // A marker applies to the directory even when none of this
            // load's tables exist there. Validate all requested family dirs
            // once, before per-table resolution can turn them into misses
            // or borrow from siblings. Fixed, explicit test sources retain
            // their direct-directory semantics.
            if let Ok(entries) = std::fs::read_dir(&system_data_root) {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    if name.starts_with('.') || KNOWN_BACKEND_DIRS.contains(&name.as_ref()) {
                        continue;
                    }
                    let version_dir = entry.path().join(backend).join(version);
                    if version_dir.is_dir() {
                        reject_retired_markers(&version_dir)?;
                    }
                }
            }
        }
        // External FPM cells do not need op data. This allowance is separate
        // from estimate-only tolerance, so external tables remain memoized.
        if !tolerate_missing_data
            && fpm_parquet_path.is_none()
            && !data_root.is_dir()
            && !has_family_backend_version(&system_data_root, backend, version)
        {
            return Err(AicError::PerfDatabase(format!(
                "perf data directory not found: no <family>/{backend}/{version} directory under {} \
                 and no FPM directory {} (system={system}, backend={backend}, version={version})",
                system_data_root.display(),
                data_root.display()
            )));
        }
        // NCCL/OneCCL parquet files live under `<system_data_root>/comm/
        // {nccl, oneccl}/<version>/`, NOT under the
        // backend/version data dir — see `comm_root`. The version comes from
        // `SystemSpec.misc.{nccl,oneccl}_version` and is optional — XPU
        // systems decl ``oneccl_version`` only, GPU systems typically decl
        // `nccl_version` only. Mirrors Python
        // `sdk/operations/communication.py:294, 301-303`.
        let nccl_root = spec
            .misc
            .nccl_version
            .as_ref()
            .map(|v| comm_root(&system_data_root, "nccl", v))
            .transpose()?;
        let oneccl_root = spec
            .misc
            .oneccl_version
            .as_ref()
            .map(|v| comm_root(&system_data_root, "oneccl", v))
            .transpose()?;
        let tables = PerfTables {
            system: system.to_string(),
            backend: backend.to_string(),
            version: version.to_string(),
            // Every op table resolves its own file basenames through the
            // resolver via `with_sources` (shared-layer aware). NCCL/OneCCL
            // are framework-agnostic and never inherit siblings, so their
            // roots stay as the direct system-wide dirs.
            gemm: GemmTable::with_sources(data_root.clone(), spec.clone(), &resolver)?,
            attention: AttentionTable::with_sources(data_root.clone(), spec.clone(), &resolver)?,
            mla: MlaTable::with_sources(data_root.clone(), spec.clone(), &resolver)?,
            moe: MoeTable::with_sources(data_root.clone(), &resolver)?,
            moe_a2a: MoeA2aTable::with_sources_and_node_width(
                data_root.clone(),
                &resolver,
                spec.node.num_gpus_per_node,
            )?,
            moe_expert_compute: MoeExpertComputeTable::with_sources(
                data_root.clone(),
                spec.clone(),
                &resolver,
            )?,
            communication: CommunicationTable::with_sources(
                data_root.clone(),
                nccl_root,
                oneccl_root,
                &resolver,
            )?,
            dsa: DsaTable::with_sources(data_root.clone(), &resolver)?.with_backend(backend),
            dsv4: Dsv4Table::with_sources(data_root.clone(), &resolver)?,
            // Exact backend/version only: V41 module provenance must not be
            // inherited from legacy or sibling runtime measurements.
            dsv41: Dsv41Table::with_sources(&data_root, &resolver)?,
            // Exact backend/version only, like V41: GLM attention is never
            // borrowed from sibling runtimes.
            glm53_attention: Glm53AttentionTable::with_sources(&data_root, &resolver)?,
            // Single-primary by design: the MegaMoE loader reads one unified
            // path and never the shared-layer source list (see
            // `dsv4_megamoe.rs`) — but that one path IS family-first
            // resolved, so take the head of the standard source resolution.
            dsv4_megamoe: Dsv4MegaMoeTable::with_primary(
                resolver
                    .sources_for("dsv4_megamoe_module_perf.parquet", &data_root)?
                    .into_iter()
                    .next()
                    .map(|PerfSource(path, _)| path)
                    .unwrap_or_else(|| data_root.join("dsv4_megamoe_module_perf.parquet")),
            ),
            msa: MsaTable::with_sources(data_root.clone(), &resolver)?,
            nvsa: NvsaTable::with_sources(data_root.clone(), &resolver)?,
            mhc: MhcTable::with_sources(data_root.clone(), &resolver)?,
            trtllm_alltoall: TrtllmAlltoallTable::with_sources(data_root.clone(), &resolver)?,
            wideep_mla: WideEpMlaTable::with_sources(data_root.clone(), spec.clone(), &resolver)?,
            state_space: StateSpaceTable::with_sources(
                data_root.clone(),
                backend,
                version,
                spec.gpu.sm_version,
                &resolver,
            )?,
            // Deliberately NOT shared-layer aware: FPM whole-model data is
            // valid only for its exact backend/version (fpm_forward.rs).
            fpm_forward: match fpm_parquet_path {
                Some(path) => FpmForwardTable::from_parquet_path(
                    path.to_path_buf(),
                    system,
                    backend,
                    version,
                )?,
                None => FpmForwardTable::new(data_root.clone(), system, backend, version),
            },
            system_spec: spec,
            // Kept for the table-view folds (`table_view.rs`), which resolve
            // every basename themselves — including the wideep/deepep files
            // no query table loads.
            source_resolver: resolver,
            data_root,
        };
        Ok(Self::from_tables(Arc::new(tables)))
    }

    /// Like [`PerfDatabase::load_with_sources`], but shares the loaded
    /// [`PerfTables`] across databases with the same load identity
    /// (systems root, system, backend, version, shared-layer source map).
    ///
    /// The tables are the expensive half of a database: each family parses
    /// its parquet files behind a `OnceLock` on first query, so every
    /// separately-loaded instance re-parses the same files. Sharing them
    /// amortizes that parse across the many single-use engines a sweep
    /// compiles (one per model x parallelism x quant identity — the
    /// prediction-regression gate builds hundreds per combo). Only the
    /// immutable-after-load half is shared: every returned view gets fresh
    /// mode/policy fields, memo caches, and a fresh provenance accumulator,
    /// so two engines over the same tables never couple their runtime state.
    ///
    /// The memo holds `Weak` references and is swept on insert, so tables
    /// live exactly as long as some database still uses them. Concurrent
    /// first loads of the same identity may both build (benign: last insert
    /// wins and both instances work; the memo is an amortization, not a
    /// uniqueness guarantee).
    pub fn load_resolved_shared(
        systems_root: &Path,
        system: &str,
        backend: &str,
        version: &str,
        enable_shared_layer: bool,
        strict_provenance: bool,
        tolerate_missing_data: bool,
    ) -> Result<Self, AicError> {
        Self::load_resolved_shared_with_fpm(
            systems_root,
            system,
            backend,
            version,
            enable_shared_layer,
            strict_provenance,
            tolerate_missing_data,
            None,
        )
    }

    /// [`Self::load_resolved_shared`] with an optional external FPM parquet.
    /// The path is part of the shared-table cache identity, so two engines
    /// using different FPM artifacts cannot share the wrong loaded table.
    #[allow(clippy::too_many_arguments)]
    pub fn load_resolved_shared_with_fpm(
        systems_root: &Path,
        system: &str,
        backend: &str,
        version: &str,
        enable_shared_layer: bool,
        strict_provenance: bool,
        tolerate_missing_data: bool,
        fpm_parquet_path: Option<&Path>,
    ) -> Result<Self, AicError> {
        Self::load_resolved_shared_in(
            global_shared_tables(),
            systems_root,
            system,
            backend,
            version,
            enable_shared_layer,
            strict_provenance,
            tolerate_missing_data,
            fpm_parquet_path,
        )
    }

    /// [`Self::load_resolved_shared`] against an explicit memo. The public
    /// entry point passes the process-global memo; tests pass a private one
    /// so the same-identity sharing assertion is DETERMINISTIC — against the
    /// global memo it is only an amortization (parallel tests loading the
    /// same identity may overwrite or expire each other's entries, the
    /// documented concurrent-first-load behavior).
    #[allow(clippy::too_many_arguments)]
    fn load_resolved_shared_in(
        memo: &SharedTablesMemo,
        systems_root: &Path,
        system: &str,
        backend: &str,
        version: &str,
        enable_shared_layer: bool,
        strict_provenance: bool,
        tolerate_missing_data: bool,
        fpm_parquet_path: Option<&Path>,
    ) -> Result<Self, AicError> {
        // Pin external data before memo lookup and lazy loading. The same
        // relative spelling can name different pairs after a cwd change.
        let fpm_parquet_path = fpm_parquet_path
            .map(|path| {
                std::path::absolute(path).map_err(|source| AicError::Io {
                    path: path.to_path_buf(),
                    source,
                })
            })
            .transpose()?;
        let fpm_parquet_path = fpm_parquet_path.as_deref();
        if tolerate_missing_data {
            // Estimate-only loads bypass the memo entirely: caching a set of
            // empty tables under the plain identity key would let a later
            // STRICT load of the same identity silently succeed with empty
            // tables instead of raising the loud missing-directory error.
            let ctx = Self::resolve_ctx(
                systems_root,
                system,
                backend,
                version,
                enable_shared_layer,
                strict_provenance,
            );
            return Self::load_with_resolver(
                systems_root,
                system,
                backend,
                version,
                Arc::new(SourceResolver::live(ctx?)),
                true,
                fpm_parquet_path,
            );
        }
        // A staging replacement can land between the marker read and the data
        // reads, and can change the data directory the system yaml names. Each
        // attempt therefore reads the marker first, builds its resolution
        // context from the yaml current at that point, and is accepted only if
        // the marker is unchanged after the load; otherwise reload, so one load
        // never memoizes mixed generations.
        for _ in 0..SHARED_LOAD_GENERATION_ATTEMPTS {
            let generation = staged_generation(systems_root)?;
            let ctx = Self::resolve_ctx(
                systems_root,
                system,
                backend,
                version,
                enable_shared_layer,
                strict_provenance,
            )?;
            let resolver = Arc::new(SourceResolver::live(ctx));
            let key = shared_tables_key(
                systems_root,
                system,
                backend,
                version,
                &resolver,
                fpm_parquet_path,
                &generation,
            );
            if let Some(tables) = memo
                .lock()
                .unwrap()
                .get(&key)
                .and_then(|(_, tables)| tables.upgrade())
            {
                return Ok(Self::from_tables(tables));
            }
            let db = Self::load_with_resolver(
                systems_root,
                system,
                backend,
                version,
                resolver.clone(),
                false,
                fpm_parquet_path,
            )?;
            #[cfg(test)]
            tests::after_shared_load_hook();
            if staged_generation(systems_root)? != generation {
                continue;
            }
            let mut map = memo.lock().unwrap();
            map.retain(|_, (_, tables)| tables.strong_count() > 0);
            map.insert(
                key,
                (systems_root.to_path_buf(), Arc::downgrade(&db.tables)),
            );
            return Ok(db);
        }
        Err(AicError::PerfDatabase(format!(
            "staged FPM library under {} changed during every load attempt; retry after staging completes",
            systems_root.display()
        )))
    }

    /// Fresh default-mode view over `tables`. Per-view state (query mode,
    /// transfer policy, memo caches, provenance accumulator) always starts
    /// fresh here — the invariant [`PerfDatabase::load_with_sources_shared`]
    /// relies on to share tables without coupling views.
    fn from_tables(tables: Arc<PerfTables>) -> Self {
        Self {
            tables,
            database_mode: DatabaseMode::default(),
            transfer_policy: TransferPolicy::ALL,
            util_grids: Arc::new(UtilGridCache::new()),
            delta_lookups: Arc::new(DeltaLookupCache::new()),
            moe_references: Arc::new(crate::operators::moe::reference_memo()),
            provenance: Arc::new(AtomicU8::new(ProvenanceTier::Silicon as u8)),
        }
    }

    /// The shared tables `Arc` (the load identity of the underlying data),
    /// for state snapshots that track which tables they verified.
    pub(crate) fn tables_arc(&self) -> &Arc<PerfTables> {
        &self.tables
    }

    /// Record that an empirical path of tier `tier` produced a value.
    /// Max-rank accumulation, so the cell always holds the run's
    /// least-confident (worst) tier — Python's `worst_provenance` semantics.
    ///
    /// Call sites mirror Python `note_provenance` exactly: after each
    /// successful `util_empirical::estimate` with the tier the site knows
    /// (own-data "empirical", attention head_size ref grid "xshape", the MoE
    /// ladder's `reference_provenance`, communication rank-overflow "xshape",
    /// MSA cross-op "xop", ...). The tier also counts toward the memo miss
    /// open on this thread ([`crate::memo`]).
    pub fn note_provenance(&self, tier: ProvenanceTier) {
        self.provenance.fetch_max(tier as u8, Ordering::Relaxed);
        crate::memo::note_on_thread(tier);
    }

    /// Clear the accumulator back to `Silicon` (start of a run).
    pub fn reset_provenance(&self) {
        self.provenance
            .store(ProvenanceTier::Silicon as u8, Ordering::Relaxed);
    }

    /// The least-confident tier fired since the last reset; `Silicon` when no
    /// empirical path fired (Python `worst_provenance` of an empty capture).
    pub fn worst_provenance(&self) -> ProvenanceTier {
        ProvenanceTier::from_rank(self.provenance.load(Ordering::Relaxed))
    }

    /// Configure the query mode + transfer policy (both immutable per
    /// database instance afterwards, mirroring Python's configured query
    /// views). Called by `Engine::from_spec_bytes` with the spec's values.
    pub fn with_mode(
        mut self,
        database_mode: DatabaseMode,
        transfer_policy: TransferPolicy,
    ) -> Self {
        self.database_mode = database_mode;
        self.transfer_policy = transfer_policy;
        self
    }

    /// Test-only mutable access to the shared tables (panics if the view has
    /// been cloned — synthetic-table injection must happen before any
    /// `silicon_view`). Production code never mutates loaded tables.
    #[cfg(test)]
    pub(crate) fn tables_mut(&mut self) -> &mut PerfTables {
        Arc::get_mut(&mut self.tables).expect("tables Arc must be unique for test mutation")
    }

    /// The SILICON view over the same loaded tables (cheap: `Arc` clones).
    ///
    /// Mirrors Python `FallbackOp.query`'s
    /// `_get_configured_database_view(database, SILICON, transfer_policy)`:
    /// under HYBRID the primary op is evaluated silicon-only so the module
    /// table's absence falls to the granular fallback chain instead of being
    /// hybrid-estimated at module level. Also used by MSA's cross-op DSA
    /// utilisation probe.
    pub fn silicon_view(&self) -> PerfDatabase {
        PerfDatabase {
            tables: Arc::clone(&self.tables),
            database_mode: DatabaseMode::Silicon,
            transfer_policy: self.transfer_policy,
            util_grids: Arc::clone(&self.util_grids),
            delta_lookups: Arc::clone(&self.delta_lookups),
            moe_references: Arc::clone(&self.moe_references),
            provenance: Arc::clone(&self.provenance),
        }
    }

    /// The SOL_FULL view over the same loaded tables (cheap: `Arc` clones).
    ///
    /// Mirrors passing `database_mode=DatabaseMode.SOL_FULL` per call on the
    /// Python `query_*` facade: every operator query takes its analytic SOL
    /// branch (and attaches `PerformanceResult::sol` components) regardless
    /// of the engine's configured mode. Used by the per-op SOL-decomposition
    /// FFI (`evaluate_ops_sol_json`).
    pub fn sol_full_view(&self) -> PerfDatabase {
        PerfDatabase {
            tables: Arc::clone(&self.tables),
            database_mode: DatabaseMode::SolFull,
            transfer_policy: self.transfer_policy,
            util_grids: Arc::clone(&self.util_grids),
            delta_lookups: Arc::clone(&self.delta_lookups),
            moe_references: Arc::clone(&self.moe_references),
            provenance: Arc::clone(&self.provenance),
        }
    }
}

/// Shared fixtures for the per-family ENERGY oracle tests.
///
/// The shipped perf databases carry no `power` column (their energies are
/// all 0.0), so the energy oracles run on synthetic power-carrying parquet
/// fixtures. Each test documents its fixture rows and query; the pinned
/// values were minted by rebuilding the identical fixture with pandas and
/// querying the frozen Python SDK, e.g.:
///
/// ```text
/// cd <repo> && uv run python - <<'PY'
/// import pandas as pd, yaml, tempfile, os
/// from aisim_core.sdk.perf_database import PerfDatabase
/// from aisim_core.sdk import common
/// root = tempfile.mkdtemp(); data = os.path.join(root, "data", "vllm", "1.0")
/// os.makedirs(data)
/// yaml.safe_dump({...the testsys spec below...},
///                open(os.path.join(root, "testsys.yaml"), "w"))
/// pd.DataFrame([...the test's rows...]).to_parquet(
///     os.path.join(data, "<family>_perf.parquet"))
/// db = PerfDatabase("testsys", "vllm", "1.0", root)
/// r = db.query_<family>(..., database_mode=common.DatabaseMode.SILICON)
/// print(float(r), r.energy)
/// PY
/// ```
///
/// The system spec here mirrors that script's `testsys.yaml` byte for byte
/// so SOL-dependent paths (the GEMM load clamp, the fp8_static latency
/// floor) agree across both engines.
#[cfg(test)]
pub(crate) mod energy_test_fixtures {
    use std::fs::File;
    use std::path::Path;
    use std::sync::Arc;

    use parquet::data_type::{BoolType, ByteArray, ByteArrayType, DataType, DoubleType, Int64Type};
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::{SerializedFileWriter, SerializedRowGroupWriter};
    use parquet::schema::parser::parse_message_type;

    use crate::common::system_spec::{GpuSpec, MiscSpec, NodeSpec, SystemSpec};

    /// One parquet column of the fixture: name + values (row-aligned).
    pub(crate) enum Col {
        Str(&'static str, Vec<&'static str>),
        I64(&'static str, Vec<i64>),
        F64(&'static str, Vec<f64>),
        Bool(&'static str, Vec<bool>),
    }

    fn write_typed<T: DataType>(rg: &mut SerializedRowGroupWriter<'_, File>, values: &[T::T]) {
        let mut col = rg.next_column().unwrap().expect("column");
        col.typed::<T>().write_batch(values, None, None).unwrap();
        col.close().unwrap();
    }

    /// Write one single-row-group parquet with the given columns.
    pub(crate) fn write_parquet(path: &Path, cols: &[Col]) {
        let fields: Vec<String> = cols
            .iter()
            .map(|c| match c {
                Col::Str(name, _) => format!("REQUIRED BYTE_ARRAY {name} (UTF8);"),
                Col::I64(name, _) => format!("REQUIRED INT64 {name};"),
                Col::F64(name, _) => format!("REQUIRED DOUBLE {name};"),
                Col::Bool(name, _) => format!("REQUIRED BOOLEAN {name};"),
            })
            .collect();
        let schema = format!("message energy_fixture {{ {} }}", fields.join(" "));
        let schema = Arc::new(parse_message_type(&schema).expect("schema must parse"));
        let file = File::create(path).expect("create parquet");
        let mut writer =
            SerializedFileWriter::new(file, schema, Arc::new(WriterProperties::builder().build()))
                .expect("writer");
        let mut rg = writer.next_row_group().expect("row group");
        for col in cols {
            match col {
                Col::Str(_, v) => {
                    let bytes: Vec<ByteArray> = v.iter().map(|s| ByteArray::from(*s)).collect();
                    write_typed::<ByteArrayType>(&mut rg, &bytes);
                }
                Col::I64(_, v) => write_typed::<Int64Type>(&mut rg, v),
                Col::F64(_, v) => write_typed::<DoubleType>(&mut rg, v),
                Col::Bool(_, v) => write_typed::<BoolType>(&mut rg, v),
            }
        }
        rg.close().unwrap();
        writer.close().unwrap();
    }

    /// The oracle script's `testsys.yaml` gpu/node numbers, as an in-code
    /// spec for family tables constructed directly from a data dir.
    pub(crate) fn energy_test_spec() -> SystemSpec {
        SystemSpec {
            data_dir: "data".into(),
            gpu: GpuSpec {
                fp32_flops: None,
                mem_bw: 7.7e12,
                mem_bw_empirical_scaling_factor: 0.92,
                mem_empirical_constant_latency: 2e-6,
                mem_capacity: None,
                bfloat16_tc_flops: Some(2.25e15),
                int8_tc_flops: Some(4.5e15),
                fp8_tc_flops: Some(4.5e15),
                fp4_tc_flops: Some(9e15),
                power: None,
                sm_version: Some(100),
            },
            node: NodeSpec {
                num_gpus_per_node: 8,
                intra_node_bw: 900e9,
                inter_node_bw: 50e9,
                pcie_bw: None,
                p2p_latency: 2e-6,
                num_gpus_per_rack: None,
                inter_rack_bw: None,
                inter_rack_latency: None,
            },
            misc: MiscSpec::default(),
        }
    }

    /// Write `testsys.yaml` (the YAML twin of [`energy_test_spec`]) into a
    /// synthetic systems root and return the fixture data dir
    /// `<root>/data/vllm/1.0` — the layout `PerfDatabase::load(root,
    /// "testsys", "vllm", "1.0")` resolves.
    pub(crate) fn write_energy_systems_root(root: &Path) -> std::path::PathBuf {
        let yaml = r#"
data_dir: data
gpu:
  mem_bw: 7.7e12
  mem_bw_empirical_scaling_factor: 0.92
  mem_empirical_constant_latency: 2.0e-6
  bfloat16_tc_flops: 2.25e15
  int8_tc_flops: 4.5e15
  fp8_tc_flops: 4.5e15
  fp4_tc_flops: 9.0e15
  sm_version: 100
node:
  num_gpus_per_node: 8
  intra_node_bw: 900.0e9
  inter_node_bw: 50.0e9
  p2p_latency: 2.0e-6
misc:
  nccl_version: test
"#;
        std::fs::write(root.join("testsys.yaml"), yaml).expect("write yaml");
        let data = root.join("data").join("vllm").join("1.0");
        std::fs::create_dir_all(&data).expect("mkdir data");
        data
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::enums::{FmhaQuantMode, GemmQuantMode, KvCacheQuantMode};

    const REPO_ROOT_HINT: &str = env!("CARGO_MANIFEST_DIR");

    fn systems_root() -> PathBuf {
        crate::test_systems::path("")
    }

    #[test]
    fn load_b200_sxm_vllm_database() {
        let db = PerfDatabase::load(&systems_root(), "b200_sxm", "vllm", "0.24.0")
            .expect("b200_sxm/vllm/0.24.0 must load");
        assert_eq!(db.system, "b200_sxm");
        assert_eq!(db.backend, "vllm");
        assert_eq!(db.version, "0.24.0");
        let gemm_sources = resolve_op_sources(
            &PerfDbSources::default(),
            "gemm_perf.parquet",
            &db.data_root,
        );
        assert_eq!(gemm_sources.len(), 1);
        assert!(
            gemm_sources[0].0.is_file(),
            "resolved GEMM parquet must exist: {}",
            gemm_sources[0].0.display()
        );
    }

    #[test]
    fn b200_trtllm_rc20_power_reaches_gemm_query() {
        let db = PerfDatabase::load(&systems_root(), "b200_sxm", "trtllm", "1.3.0rc20")
            .expect("b200_sxm/trtllm/1.3.0rc20 must load");
        let value = db
            .gemm
            .query(GemmQuantMode::Bfloat16, 16_384, 65_536, 51_200)
            .expect("the shipped measured GEMM identity must be queryable");

        assert!(value.latency > 0.0);
        assert!(value.power > 0.0);
        assert_eq!(
            value.energy.to_bits(),
            (value.power * value.latency).to_bits()
        );
    }

    #[test]
    fn b200_trtllm_rc20_attention_power_sentinels_reach_queries() {
        let db = PerfDatabase::load(&systems_root(), "b200_sxm", "trtllm", "1.3.0rc20")
            .expect("b200_sxm/trtllm/1.3.0rc20 must load");
        let lanes = vec!["torch_flow".to_string()];

        let measured_context = db
            .attention
            .query_context(
                &lanes,
                4,
                16_384,
                96,
                96,
                64,
                0,
                KvCacheQuantMode::Bfloat16,
                FmhaQuantMode::Bfloat16,
            )
            .expect("the shipped measured context-attention identity must be queryable");
        let sentinel_context = db
            .attention
            .query_context(
                &lanes,
                64,
                2_048,
                64,
                1,
                256,
                0,
                KvCacheQuantMode::Fp8,
                FmhaQuantMode::Fp8,
            )
            .expect("the shipped sentinel context-attention identity must be queryable");
        assert!(measured_context.power > 0.0);
        assert!(measured_context.energy > 0.0);
        assert_eq!(sentinel_context.power.to_bits(), 0.0_f64.to_bits());
        assert_eq!(sentinel_context.energy.to_bits(), 0.0_f64.to_bits());

        let measured_generation = db
            .attention
            .query_generation(&lanes, 32, 2, 64, 64, 64, 0, KvCacheQuantMode::Bfloat16)
            .expect("the shipped measured generation-attention identity must be queryable");
        let sentinel_generation = db
            .attention
            .query_generation(&lanes, 32, 3, 32, 2, 128, 2_048, KvCacheQuantMode::Bfloat16)
            .expect("the shipped sentinel generation-attention identity must be queryable");
        assert!(measured_generation.energy > 0.0);
        assert_eq!(sentinel_generation.energy.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn external_fpm_load_does_not_require_a_backend_version_directory() {
        use super::fpm_forward::tests::{default_identity, default_rows, write_pair};

        let tmp = tempfile::tempdir().expect("tmpdir");
        std::fs::copy(
            systems_root().join("b200_sxm.yaml"),
            tmp.path().join("b200_sxm.yaml"),
        )
        .expect("copy system yaml");
        let external_dir = tmp.path().join("downloaded");
        std::fs::create_dir_all(&external_dir).expect("create external dir");
        let parquet = write_pair(&external_dir, &default_rows());

        let db = PerfDatabase::load_resolved_shared_with_fpm(
            tmp.path(),
            "b200_sxm",
            "vllm",
            "0.25.1",
            false,
            false,
            false,
            Some(&parquet),
        )
        .expect("external FPM should load without in-repository perf data");

        assert!(
            db.fpm_forward
                .select_cell(&default_identity(4), "org/model-a", None)
                .is_ok()
        );
    }

    #[test]
    fn shared_load_reuses_tables_and_isolates_view_state() {
        // A PRIVATE memo: against the process-global one this assertion is
        // flaky under parallel `cargo test` — other tests loading the same
        // identity overwrite/expire the entry (the documented
        // concurrent-first-load amortization), which is exactly what the
        // uniqueness assertion below must not race with.
        let memo = SharedTablesMemo::default();
        let db1 = PerfDatabase::load_resolved_shared_in(
            &memo,
            &systems_root(),
            "b200_sxm",
            "vllm",
            "0.24.0",
            false,
            false,
            false,
            None,
        )
        .expect("shared load must succeed");
        let db2 = PerfDatabase::load_resolved_shared_in(
            &memo,
            &systems_root(),
            "b200_sxm",
            "vllm",
            "0.24.0",
            false,
            false,
            false,
            None,
        )
        .expect("shared load must succeed");
        assert!(
            Arc::ptr_eq(&db1.tables, &db2.tables),
            "same load identity must share the parsed tables"
        );
        // Per-view state must stay isolated: a provenance note (and memo
        // caches) on one view never leaks into another view over the same
        // shared tables.
        db1.note_provenance(ProvenanceTier::Empirical);
        assert_eq!(db2.worst_provenance(), ProvenanceTier::Silicon);
        assert!(!Arc::ptr_eq(&db1.util_grids, &db2.util_grids));
        assert!(!Arc::ptr_eq(&db1.delta_lookups, &db2.delta_lookups));
        assert!(!Arc::ptr_eq(&db1.moe_references, &db2.moe_references));
    }

    thread_local! {
        static AFTER_SHARED_LOAD: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Runs the test's staging replacement right after a shared load's table
    /// reads, the window the generation check exists for.
    pub(super) fn after_shared_load_hook() {
        // Take the hook out while it runs so it can never re-enter itself.
        let hook = AFTER_SHARED_LOAD.with(|cell| cell.borrow_mut().take());
        if let Some(mut hook) = hook {
            hook();
            AFTER_SHARED_LOAD.with(|cell| *cell.borrow_mut() = Some(hook));
        }
    }

    #[test]
    fn shared_load_retry_rebuilds_sources_from_the_current_generation() {
        // A staging replacement changes the data dir named by the system yaml
        // while the first attempt reads tables. The retry must resolve its
        // sources from the new generation, not the first attempt's context.
        let tmp = tempfile::tempdir().unwrap();
        energy_test_fixtures::write_energy_systems_root(tmp.path());
        let second = tmp.path().join("data_two/vllm/1.0");
        std::fs::create_dir_all(&second).unwrap();
        let root = tmp.path().to_path_buf();
        std::fs::write(root.join(".staged.json"), b"first").unwrap();
        let replaced = std::cell::Cell::new(false);
        AFTER_SHARED_LOAD.with(|cell| {
            let root = root.clone();
            *cell.borrow_mut() = Some(Box::new(move || {
                if replaced.replace(true) {
                    return;
                }
                let yaml = std::fs::read_to_string(root.join("testsys.yaml")).unwrap();
                std::fs::write(
                    root.join("testsys.yaml"),
                    yaml.replace("data_dir: data\n", "data_dir: data_two\n"),
                )
                .unwrap();
                std::fs::write(root.join(".staged.json"), b"second").unwrap();
            }));
        });
        let memo = SharedTablesMemo::default();
        let db = PerfDatabase::load_resolved_shared_in(
            &memo, &root, "testsys", "vllm", "1.0", false, false, false, None,
        );
        AFTER_SHARED_LOAD.with(|cell| *cell.borrow_mut() = None);
        let db = db.expect("the retry must settle on the replaced generation");
        assert_eq!(db.tables.data_root, root.join("data_two/vllm/1.0"));
        assert!(
            db.tables
                .source_resolver
                .identity_key()
                .contains(&root.join("data_two").display().to_string()),
            "sources must come from the generation the tables were read from"
        );
    }

    #[test]
    fn staged_generation_is_empty_only_for_an_absent_marker() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(staged_generation(tmp.path()).unwrap(), "");
        std::fs::write(tmp.path().join(".staged.json"), b"first").unwrap();
        let first = staged_generation(tmp.path()).unwrap();
        assert_eq!(first.len(), 64);
        std::fs::write(tmp.path().join(".staged.json"), b"second").unwrap();
        assert_ne!(staged_generation(tmp.path()).unwrap(), first);
        // A marker that exists but cannot be read must not look like an ordinary root.
        let unreadable = tempfile::tempdir().unwrap();
        std::fs::create_dir(unreadable.path().join(".staged.json")).unwrap();
        assert!(matches!(
            staged_generation(unreadable.path()),
            Err(AicError::Io { .. })
        ));
    }

    #[test]
    fn shared_load_fails_when_the_staged_marker_cannot_be_read() {
        let tmp = tempfile::tempdir().unwrap();
        energy_test_fixtures::write_energy_systems_root(tmp.path());
        std::fs::create_dir(tmp.path().join(".staged.json")).unwrap();
        let memo = SharedTablesMemo::default();
        let result = PerfDatabase::load_resolved_shared_in(
            &memo,
            tmp.path(),
            "testsys",
            "vllm",
            "1.0",
            false,
            false,
            false,
            None,
        );
        assert!(matches!(result, Err(AicError::Io { .. })));
        assert!(memo.lock().unwrap().is_empty());
    }

    #[test]
    fn unsharing_a_root_under_another_spelling_reloads_only_that_system() {
        let memo = SharedTablesMemo::default();
        let load = |system: &str| {
            PerfDatabase::load_resolved_shared_in(
                &memo,
                &systems_root(),
                system,
                "vllm",
                "0.24.0",
                false,
                false,
                false,
                None,
            )
            .expect("shared load must succeed")
        };
        let (b200, h200) = (load("b200_sxm"), load("h200_sxm"));
        // `systems_root()` is spelled with `..`; the canonical path is the same root.
        let canonical = std::fs::canonicalize(systems_root()).unwrap();
        unshare_tables_in(&memo, &canonical, "b200_sxm", &[]);
        let reloaded = load("b200_sxm");
        assert!(!Arc::ptr_eq(&reloaded.tables, &b200.tables));
        assert!(Arc::ptr_eq(&load("h200_sxm").tables, &h200.tables));
        // Kept tables stay shared.
        unshare_tables_in(
            &memo,
            &canonical,
            "b200_sxm",
            &[Arc::clone(&reloaded.tables)],
        );
        assert!(Arc::ptr_eq(&load("b200_sxm").tables, &reloaded.tables));
    }

    #[test]
    fn missing_data_dir_is_tolerated_only_when_requested() {
        // Estimate-only escape hatch (#1552 review finding 8): a system with a
        // spec yaml but NO perf-data directory must load under the tolerant
        // flag (formula-only SOL/EMPIRICAL answers do not require tables) and
        // must keep failing loudly under the strict default.
        let strict = PerfDatabase::load_with_sources_opts(
            &systems_root(),
            "h100_pcie",
            "trtllm",
            "estimate",
            &PerfDbSources::default(),
            false,
        );
        assert!(
            strict
                .err()
                .map(|e| e.to_string().contains("perf data directory not found"))
                .unwrap_or(false),
            "strict load of a data-less tuple must raise the missing-directory error"
        );
        let tolerant = PerfDatabase::load_with_sources_opts(
            &systems_root(),
            "h100_pcie",
            "trtllm",
            "estimate",
            &PerfDbSources::default(),
            true,
        )
        .expect("tolerant load must succeed from the spec yaml alone");
        // Table-backed lookups still miss lazily per family.
        assert!(
            tolerant
                .gemm
                .query(
                    crate::common::enums::GemmQuantMode::Bfloat16,
                    64,
                    4096,
                    4096
                )
                .is_err()
        );
    }

    #[test]
    fn shared_load_distinct_policies_load_fresh_tables() {
        let db_no_shared = PerfDatabase::load_resolved_shared(
            &systems_root(),
            "b200_sxm",
            "vllm",
            "0.24.0",
            false,
            false,
            false,
        )
        .expect("shared load must succeed");
        let db_shared = PerfDatabase::load_resolved_shared(
            &systems_root(),
            "b200_sxm",
            "vllm",
            "0.24.0",
            true,
            false,
            false,
        )
        .expect("shared load must succeed");
        assert!(
            !Arc::ptr_eq(&db_no_shared.tables, &db_shared.tables),
            "a different shared-layer policy is a different load identity"
        );
        // Map-based loads are never memoized: each is a fresh identity.
        let db_map_a = PerfDatabase::load_with_sources(
            &systems_root(),
            "b200_sxm",
            "vllm",
            "0.24.0",
            &PerfDbSources::default(),
        )
        .expect("map load must succeed");
        let db_map_b = PerfDatabase::load_with_sources(
            &systems_root(),
            "b200_sxm",
            "vllm",
            "0.24.0",
            &PerfDbSources::default(),
        )
        .expect("map load must succeed");
        assert!(
            !Arc::ptr_eq(&db_map_a.tables, &db_map_b.tables),
            "explicit-map loads bypass the shared-tables memo"
        );
    }

    #[test]
    fn shared_tables_are_dropped_with_their_last_view() {
        // A unique tempdir root gives this test its own memo identity, so
        // parallel tests holding the real-fixture tables can't keep this
        // entry alive.
        let tmp = tempfile::tempdir().unwrap();
        energy_test_fixtures::write_energy_systems_root(tmp.path());
        let db = PerfDatabase::load_resolved_shared(
            tmp.path(),
            "testsys",
            "vllm",
            "1.0",
            false,
            false,
            false,
        )
        .expect("fixture load must succeed");
        let weak = Arc::downgrade(&db.tables);
        drop(db);
        assert!(
            weak.upgrade().is_none(),
            "the memo must hold Weak refs only — tables die with their last view"
        );
    }

    #[test]
    fn provenance_cell_accumulates_worst_tier_and_is_shared_with_views() {
        let db = PerfDatabase::load(&systems_root(), "b200_sxm", "vllm", "0.24.0")
            .expect("b200_sxm/vllm/0.24.0 must load");
        assert_eq!(db.worst_provenance(), ProvenanceTier::Silicon);

        // Max-rank accumulation: a lower tier never overwrites a higher one.
        db.note_provenance(ProvenanceTier::XShape);
        db.note_provenance(ProvenanceTier::Empirical);
        assert_eq!(db.worst_provenance(), ProvenanceTier::XShape);

        // Notes through a derived silicon view land on the same accumulator
        // (the MSA xop probe evaluates against `silicon_view`).
        let view = db.silicon_view();
        view.note_provenance(ProvenanceTier::XOp);
        assert_eq!(db.worst_provenance(), ProvenanceTier::XOp);

        db.reset_provenance();
        assert_eq!(db.worst_provenance(), ProvenanceTier::Silicon);
        assert_eq!(view.worst_provenance(), ProvenanceTier::Silicon);
    }

    #[test]
    fn load_unknown_version_errors() {
        match PerfDatabase::load(&systems_root(), "b200_sxm", "vllm", "99.99.99") {
            Err(AicError::PerfDatabase(_)) => {}
            Ok(_) => panic!("expected load to fail for missing version"),
            Err(other) => panic!("expected PerfDatabase error, got {other:?}"),
        }
    }

    #[test]
    fn resolve_op_sources_finds_the_table_in_a_family_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = "sglang";
        let version = "0.5.14";

        // The <data_dir>/<backend>/<version> dir exists but doesn't hold the file.
        let data_root = tmp.path().join(backend).join(version);
        std::fs::create_dir_all(&data_root).unwrap();

        // Family dir <data_dir>/gemm/<backend>/<version>/gemm_perf.parquet does.
        let family_data_root = tmp.path().join("gemm").join(backend).join(version);
        std::fs::create_dir_all(&family_data_root).unwrap();
        std::fs::write(family_data_root.join("gemm_perf.parquet"), b"stub").unwrap();

        let sources =
            resolve_op_sources(&PerfDbSources::default(), "gemm_perf.parquet", &data_root);
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0].0, family_data_root.join("gemm_perf.parquet"));
        assert!(sources[0].1.is_none());
    }

    #[test]
    fn resolve_op_sources_skips_known_backend_dirs_when_scanning_families() {
        let tmp = tempfile::tempdir().unwrap();
        let backend = "nccl";
        let version = "2.19";
        let data_root = tmp.path().join(backend).join(version);
        std::fs::create_dir_all(&data_root).unwrap();

        // A sibling top-level dir named like a known backend must not be
        // treated as a family dir, even though it holds a matching path.
        let decoy = tmp.path().join("vllm").join(backend).join(version);
        std::fs::create_dir_all(&decoy).unwrap();
        std::fs::write(decoy.join("nccl_perf.parquet"), b"stub").unwrap();

        let sources =
            resolve_op_sources(&PerfDbSources::default(), "nccl_perf.parquet", &data_root);
        // Resolves to the (nonexistent) path in `data_root` since "vllm" is a
        // known backend dir, not a family dir, and must be skipped during the scan.
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0].0, data_root.join("nccl_perf.parquet"));
    }

    /// Minimal `SystemSpec` YAML with `data_dir: data` (relative to
    /// `systems_root`) — just enough for `SystemSpec::load` to succeed so
    /// `PerfDatabase::load`'s existence-gate behavior can be exercised on a
    /// synthetic tree without a real systems fixture.
    fn write_synthetic_system_yaml(systems_root: &Path, system: &str) {
        let yaml = "\
data_dir: data
gpu:
  mem_bw: 1000000000000
node:
  num_gpus_per_node: 8
  inter_node_bw: 100000000000
  intra_node_bw: 900000000000
";
        std::fs::write(systems_root.join(format!("{system}.yaml")), yaml).unwrap();
    }

    #[test]
    fn load_succeeds_on_family_layout() {
        let tmp = tempfile::tempdir().unwrap();
        let systems_root = tmp.path();
        let (system, backend, version) = ("synth_family", "vllm", "1.2.3");
        write_synthetic_system_yaml(systems_root, system);

        // Family layout: <data>/gemm/<backend>/<version>/gemm_perf.parquet.
        // No <data>/<backend>/<version> dir exists at all.
        let family_dir = systems_root
            .join("data")
            .join("gemm")
            .join(backend)
            .join(version);
        std::fs::create_dir_all(&family_dir).unwrap();
        std::fs::write(family_dir.join("gemm_perf.parquet"), b"stub").unwrap();

        let data_root = systems_root.join("data").join(backend).join(version);
        assert!(
            !data_root.is_dir(),
            "fixture must not have a backend-first dir"
        );

        let db = PerfDatabase::load(systems_root, system, backend, version)
            .expect("family layout must load");
        assert_eq!(db.system, system);
        // `data_root` stays the backend-first path by contract; per-file
        // resolution (tested separately above) is what finds the family file.
        assert_eq!(db.data_root, data_root);
        let db =
            PerfDatabase::load_resolved(systems_root, system, backend, version, true, false, false)
                .expect("family layout must load with live resolution");
        assert_eq!(db.data_root, data_root);
    }

    fn load_live(
        systems_root: &Path,
        system: &str,
        version: &str,
    ) -> Result<PerfDatabase, AicError> {
        PerfDatabase::load_resolved(systems_root, system, "vllm", version, false, false, false)
    }

    #[test]
    fn load_rejects_operation_tables_in_a_backend_first_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let systems_root = tmp.path();
        let system = "synth_backend_first";
        write_synthetic_system_yaml(systems_root, system);
        let data = systems_root.join("data");

        // The FPM table is the one table that lives in <data>/<backend>/<version>.
        let fpm_dir = data.join("vllm").join("1.2.3");
        std::fs::create_dir_all(&fpm_dir).unwrap();
        std::fs::write(fpm_dir.join("fpm_forward_perf.parquet"), b"stub").unwrap();
        std::fs::write(fpm_dir.join("fpm_forward_perf.metadata.json"), b"{}").unwrap();
        let db = load_live(systems_root, system, "1.2.3").expect("an FPM-only directory must load");
        assert_eq!(db.data_root, fpm_dir);

        // An operation table there fails the load, for this version and for
        // any other version of the backend, also when a family dir has data.
        let family_dir = data.join("gemm").join("vllm").join("1.2.3");
        std::fs::create_dir_all(&family_dir).unwrap();
        std::fs::write(family_dir.join("gemm_perf.parquet"), b"stub").unwrap();
        load_live(systems_root, system, "1.2.3").expect("family and FPM directories must load");
        for op_version in ["1.2.3", "1.0.0"] {
            let op_dir = data.join("vllm").join(op_version);
            std::fs::create_dir_all(&op_dir).unwrap();
            std::fs::write(op_dir.join("gemm_perf.parquet"), b"stub").unwrap();
            let message = match load_live(systems_root, system, "1.2.3") {
                // Invalid data, not a miss: the estimator search must stop here.
                Err(AicError::InvalidPerfData(message)) => message,
                Ok(_) => panic!(
                    "operation tables in {} must fail the load",
                    op_dir.display()
                ),
                Err(other) => panic!("expected InvalidPerfData error, got {other:?}"),
            };
            assert!(
                message.contains(&format!("{}:", op_dir.display())),
                "{message}"
            );
            assert!(
                message.contains(&format!("{}/<family>/vllm/<version>/", data.display())),
                "{message}"
            );
            std::fs::remove_file(op_dir.join("gemm_perf.parquet")).unwrap();
            load_live(systems_root, system, "1.2.3").expect("loads again once the table is gone");
        }
    }

    #[test]
    fn load_rejects_retired_markers_without_requested_tables() {
        use energy_test_fixtures::{Col, write_energy_systems_root, write_parquet};

        let tmp = tempfile::tempdir().unwrap();
        write_energy_systems_root(tmp.path());
        let data = tmp.path().join("data");
        let sibling = data.join("gemm/vllm/0.9");
        std::fs::create_dir_all(&sibling).unwrap();
        // A real, queryable older sibling: removing the marker must restore
        // legitimate shared-layer fill, including its fixture latency.
        write_parquet(
            &sibling.join("gemm_perf.parquet"),
            &[
                Col::Str("gemm_dtype", vec!["bfloat16"]),
                Col::I64("m", vec![128]),
                Col::I64("n", vec![1024]),
                Col::I64("k", vec![1024]),
                Col::F64("latency", vec![1.0]),
            ],
        );
        let load = |shared, tolerant| {
            PerfDatabase::load_resolved(
                tmp.path(),
                "testsys",
                "vllm",
                "1.0",
                shared,
                false,
                tolerant,
            )
        };
        // Hidden families and other backends are outside this request.
        for ignored in [".staging/vllm/1.0", "unused/sglang/1.0"] {
            let dir = data.join(ignored);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("INCOMPLETE.txt"), b"").unwrap();
        }
        for family in ["gemm", "unloaded_family"] {
            let requested = data.join(family).join("vllm/1.0");
            std::fs::create_dir_all(&requested).unwrap();
            for (marker, replacement) in [
                ("INCOMPLETE.txt", "collection_meta.yaml"),
                ("SHARED_LAYER_REUSE.txt", "reuse.yaml"),
            ] {
                std::fs::write(requested.join(marker), b"").unwrap();
                for shared in [false, true] {
                    for tolerant in [false, true] {
                        let message = match load(shared, tolerant) {
                            Err(AicError::InvalidPerfData(message)) => message,
                            Err(other) => panic!("expected InvalidPerfData, got {other:?}"),
                            Ok(_) => {
                                panic!("marker-only {} must fail the load", requested.display())
                            }
                        };
                        assert!(
                            message.starts_with(&format!(
                                "{}: {marker} is a retired marker file",
                                requested.display()
                            )),
                            "{message}"
                        );
                        assert!(message.contains(replacement), "{message}");
                    }
                }
                std::fs::remove_file(requested.join(marker)).unwrap();
                let db = load(true, false).expect("removing the marker must restore sibling fill");
                assert_eq!(
                    db.gemm
                        .query(GemmQuantMode::Bfloat16, 128, 1024, 1024)
                        .unwrap()
                        .latency,
                    1.0, // exact row from the synthetic sibling above, in milliseconds
                );
            }
        }
    }

    #[test]
    fn load_error_names_the_family_layout_on_total_miss() {
        let tmp = tempfile::tempdir().unwrap();
        let systems_root = tmp.path();
        let (system, backend, version) = ("synth_missing", "vllm", "9.9.9");
        write_synthetic_system_yaml(systems_root, system);
        let data = systems_root.join("data");
        std::fs::create_dir_all(&data).unwrap();

        match PerfDatabase::load(systems_root, system, backend, version) {
            Err(AicError::PerfDatabase(msg)) => {
                assert!(
                    msg.contains(&format!(
                        "no <family>/vllm/9.9.9 directory under {}",
                        data.display()
                    )),
                    "error should name the family layout: {msg}"
                );
                assert!(
                    msg.contains(&data.join("vllm/9.9.9").display().to_string()),
                    "error should name the FPM directory: {msg}"
                );
                assert!(!msg.contains("legacy"), "{msg}");
            }
            Ok(_) => panic!("expected load to fail for a totally missing tuple"),
            Err(other) => panic!("expected PerfDatabase error, got {other:?}"),
        }
    }

    #[test]
    fn comm_root_is_the_family_comm_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let system_data_root = tmp.path();
        let version = "2.27.3";
        let family = system_data_root.join("comm").join("nccl").join(version);

        // The family dir is the answer whether or not it exists, and an empty
        // <system_data_root>/nccl/<version> dir is never a substitute.
        let backend_first = system_data_root.join("nccl").join(version);
        std::fs::create_dir_all(&backend_first).unwrap();
        assert_eq!(
            comm_root(system_data_root, "nccl", version).unwrap(),
            family
        );
        std::fs::create_dir_all(&family).unwrap();
        assert_eq!(
            comm_root(system_data_root, "nccl", version).unwrap(),
            family
        );

        // A table in <system_data_root>/nccl/<version> is an error that names
        // the directory and the family layout.
        std::fs::write(backend_first.join("nccl_perf.parquet"), b"stub").unwrap();
        let message = comm_root(system_data_root, "nccl", version)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains(&format!("{}:", backend_first.display())),
            "{message}"
        );
        assert!(message.contains("<family>/nccl/<version>/"), "{message}");
        // Another backend dir is not affected.
        assert_eq!(
            comm_root(system_data_root, "oneccl", version).unwrap(),
            system_data_root.join("comm").join("oneccl").join(version)
        );
        std::fs::remove_file(backend_first.join("nccl_perf.parquet")).unwrap();

        // A retired marker file in the family dir is an error too.
        for marker in ["INCOMPLETE.txt", "SHARED_LAYER_REUSE.txt"] {
            std::fs::write(family.join(marker), b"").unwrap();
            let message = comm_root(system_data_root, "nccl", version)
                .unwrap_err()
                .to_string();
            assert!(message.contains(&family.display().to_string()), "{message}");
            assert!(message.contains(marker), "{message}");
            std::fs::remove_file(family.join(marker)).unwrap();
        }
        assert_eq!(
            comm_root(system_data_root, "nccl", version).unwrap(),
            family
        );
    }
}
