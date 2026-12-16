# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the design-§6 reuse-ordering contract in ``_build_op_sources``
(Collector V3 PR 4, AIC-1503).

New source order per op file: (1) primary, (2) declared donors from the
REQUESTED version dir's ``reuse.yaml`` (any direction, channel
``declared_reuse``), (3) same-backend siblings STRICTLY EARLIER than
requested, nearest first (channel ``fallback`` — never admits a version newer
than requested implicitly), (4) cross-backend kernel-source-gated fill
(channel ``cross_backend``, mechanism unchanged from before this PR). The
``comm`` tables under the validated framework-versioned storage backends
(``sglang``, ``trtllm``, ``vllm``) use only primary plus the nearest-earlier
same-storage-backend chain. Declared and cross-backend comm reuse stay
disabled; NCCL, oneCCL, and unknown comm backends remain primary-only. Every
admitted source is recorded into ``PerfDatabase.data_provenance``.

These tests call ``PerfDatabase._build_op_sources`` directly against
synthetic on-disk trees — no CSV/parquet content is ever read by that
function, only path existence, so stub file contents are fine (mirrors
``tests/unit/sdk/database/test_layout_discovery.py``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from aisim_core import resolve_op_sources_report_json
from aisim_core.data.default_systems import default_systems_path
from aisim_core.sdk import common
from aisim_core.sdk.engine_table_view import fetch_table_view
from aisim_core.sdk.operations.base import resolve_op_data_path
from aisim_core.sdk.perf_database import (
    PerfDatabase,
    RetiredPerfDataLayoutError,
    clear_database_runtime_caches,
    get_database,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("system", ["b200_sxm", "b300_sxm"])
def test_sglang_mla_module_manifest_and_native_sources(system):
    systems = Path(default_systems_path())
    basename = "mla_context_module_perf.parquet"
    data = systems / "data" / system
    primary = data / "mla/sglang/0.5.14" / basename
    sources = set(pq.read_table(primary, columns=["kernel_source"])["kernel_source"].to_pylist())
    manifest = yaml.safe_load((systems / "perf_data_reuse_manifest.yaml").read_text())
    declared = {
        group["kernel_source"]
        for group in manifest["groups"]
        if group["op_file"] == basename and system in group["systems"] and "sglang" in group["frameworks"]
    }
    assert sources and sources <= declared
    report = json.loads(
        resolve_op_sources_report_json(
            str(systems), str(data), "sglang", "0.5.14", basename, str(primary), enable_shared_layer=True, strict=True
        )
    )
    assert report["records"][0]["path"] == str(primary)
    assert report["records"][0]["channel"] == "primary"
    assert report["records"][0]["exists"]
    assert report["records"][0]["ks_filter"] is None


PARQUET_STUB = b"PAR1stub"  # _build_op_sources only checks existence, never parses


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write(root: Path, rel: str, data: bytes = PARQUET_STUB) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def _write_yaml(root: Path, rel: str, doc: dict) -> None:
    _write(root, rel, yaml.safe_dump(doc).encode("utf-8"))


def _reuse_entry(table: str, from_version: str, reason: str = "test donor") -> dict:
    return {"table": table, "from_version": from_version, "reason": reason, "approved_by": "yimingl"}


def _write_manifest(systems_root: Path, entries: list[tuple[str, str, str, list[str]]]) -> None:
    """Write perf_data_reuse_manifest.yaml. Each entry is (op_file, kernel_source, tier, frameworks)."""
    lines = ["groups:"]
    for op_file, ks, tier, frameworks in entries:
        lines.extend(
            [
                f"  - op_file: {op_file}",
                f"    kernel_source: '{ks}'",
                f"    tier: {tier}",
                f"    frameworks: [{', '.join(frameworks)}]",
            ]
        )
    (systems_root / "perf_data_reuse_manifest.yaml").write_text("\n".join(lines) + "\n")


@pytest.fixture
def systems_root(tmp_path: Path) -> Path:
    """A ``h100_sxm`` systems tree with just a system YAML. Each test adds
    whatever data/reuse.yaml/manifest it needs under ``data/h100_sxm/``."""
    root = tmp_path / "systems"
    root.mkdir()
    (root / "h100_sxm.yaml").write_text("data_dir: data/h100_sxm\n", encoding="utf-8")
    # (manifest parsing moved into the engine resolver — no Python cache to clear)
    return root


def _build_db(systems_root: Path, *, backend: str, version: str, database_mode: str | None = "HYBRID") -> PerfDatabase:
    # Synthetic source-ordering trees intentionally omit Collector V3 sidecars.
    return PerfDatabase(
        system="h100_sxm",
        backend=backend,
        version=version,
        systems_root=str(systems_root),
        database_mode=database_mode,
        strict_provenance=False,
    )


def _sources_for(db: PerfDatabase, systems_root: Path, op: common.PerfDataFilename):
    system_data_root = str(systems_root / "data" / "h100_sxm")
    primary_path = resolve_op_data_path(system_data_root, db.backend, db.version, op.value)
    return db._build_op_sources(op, primary_path, system_data_root)


def _channels(db: PerfDatabase, op_file_basename: str) -> list[str]:
    return [entry["channel"] for entry in db.data_provenance[op_file_basename]]


def _versions(db: PerfDatabase, op_file_basename: str) -> list[str]:
    return [entry["version"] for entry in db.data_provenance[op_file_basename]]


# ---------------------------------------------------------------------------
# Channel 1 (primary) sanity
# ---------------------------------------------------------------------------


def test_primary_only_when_no_siblings(systems_root: Path) -> None:
    _write(systems_root, "data/h100_sxm/gemm/trtllm/1.0.0/gemm_perf.parquet")

    db = _build_db(systems_root, backend="trtllm", version="1.0.0")
    sources = _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    assert len(sources) == 1
    assert sources[0][1] is None
    assert _channels(db, "gemm_perf.parquet") == ["primary"]
    assert db.data_provenance["gemm_perf.parquet"][0]["exists"] is True


@pytest.mark.parametrize("family_op", [False, True], ids=["fpm-only", "family-op"])
def test_fpm_source_report_preserves_paths(systems_root: Path, caplog, family_op) -> None:
    caplog.set_level(logging.WARNING)
    fpm_path = "data/h100_sxm/vllm/0.29.0/fpm_forward_perf.parquet"
    _write(systems_root, fpm_path)
    _write(systems_root, "data/h100_sxm/vllm/0.29.0/fpm_forward_perf.metadata.json", b"{}")
    if family_op:
        _write(systems_root, "data/h100_sxm/gemm/vllm/0.29.0/gemm_perf.parquet")

    db = _build_db(systems_root, backend="vllm", version="0.29.0")
    for _ in range(2):
        # Calls the real Rust resolver and Python warning consumer over FFI;
        # stub contents suffice because source reports do not parse parquet.
        assert _sources_for(db, systems_root, common.PerfDataFilename.fpm_forward) == [
            (str(systems_root / fpm_path), None)
        ]
    assert db.data_provenance["fpm_forward_perf.parquet"] == [
        {"version": "0.29.0", "path": str(systems_root / fpm_path), "channel": "primary", "exists": True}
    ]
    # The backend-first directory is where the FPM table belongs: nothing to report.
    assert not caplog.records


def _retired_layout_message(systems_root: Path, backend: str, version: str) -> str:
    data_dir = systems_root / "data/h100_sxm"
    return (
        f"{data_dir / backend / version}: operation tables in a <backend>/<version> directory are no longer read "
        f"(AISim 0.15.0 is the last release that reads them). Move them to {data_dir}/<family>/{backend}/<version>/"
    )


@pytest.mark.parametrize("shared_layer", [True, False], ids=["shared-layer", "own-rows-only"])
def test_operation_table_next_to_fpm_table_is_an_error(systems_root: Path, shared_layer: bool) -> None:
    """An operation table in the FPM directory used to be read as the
    primary. Both the Python path lookup and the engine resolver refuse it."""
    _write(systems_root, "data/h100_sxm/vllm/0.29.0/fpm_forward_perf.parquet")
    _write(systems_root, "data/h100_sxm/vllm/0.29.0/fpm_forward_perf.metadata.json", b"{}")
    _write(systems_root, "data/h100_sxm/vllm/0.29.0/gemm_perf.parquet")
    expected = _retired_layout_message(systems_root, "vllm", "0.29.0")

    db = _build_db(systems_root, backend="vllm", version="0.29.0", database_mode="HYBRID" if shared_layer else "SOL")
    assert db.enable_shared_layer is shared_layer
    with pytest.raises(RetiredPerfDataLayoutError) as excinfo:
        _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    assert str(excinfo.value).startswith(expected)

    # The engine resolver on its own, handed the path directly.
    system_data_root = str(systems_root / "data" / "h100_sxm")
    primary = str(systems_root / "data/h100_sxm/vllm/0.29.0/gemm_perf.parquet")
    with pytest.raises(ValueError) as excinfo:
        db._build_op_sources(common.PerfDataFilename.gemm, primary, system_data_root)
    assert expected in str(excinfo.value)
    assert "gemm_perf.parquet" not in db.data_provenance


@pytest.mark.parametrize(
    ("channel", "donor_backend", "donor_version"),
    [
        ("declared_reuse", "trtllm", "0.9.0"),
        ("declared_reuse", "trtllm", "_snapshot"),
        ("declared_reuse", "trtllm", ".snapshot"),
        ("fallback", "trtllm", "0.9.0"),
        ("cross_backend", "sglang", "0.5.14"),
    ],
)
def test_backend_first_donor_table_is_an_error(
    systems_root: Path, channel: str, donor_backend: str, donor_version: str
) -> None:
    """A table in ``<backend>/<version>`` used to fill gaps through every
    reuse channel. It is an error wherever it would have been a source."""
    backend, requested = "trtllm", "1.0.0"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{requested}/gemm_perf.parquet")
    if channel == "declared_reuse":
        _write_yaml(
            systems_root,
            f"data/h100_sxm/gemm/{backend}/{requested}/reuse.yaml",
            {"reuse": [_reuse_entry("gemm_perf", donor_version)]},
        )
    if channel == "cross_backend":
        _write_manifest(systems_root, [("gemm_perf.parquet", "shared_kernel", "shared", [backend, donor_backend])])

    db = _build_db(systems_root, backend=backend, version=requested)
    _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    assert _channels(db, "gemm_perf.parquet") == ["primary"]

    _write(systems_root, f"data/h100_sxm/{donor_backend}/{donor_version}/gemm_perf.parquet")
    db = _build_db(systems_root, backend=backend, version=requested)
    with pytest.raises(ValueError) as excinfo:
        _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    assert _retired_layout_message(systems_root, donor_backend, donor_version) in str(excinfo.value)

    # The same donor in the family layout is admitted.
    (systems_root / f"data/h100_sxm/{donor_backend}/{donor_version}/gemm_perf.parquet").unlink()
    _write(systems_root, f"data/h100_sxm/gemm/{donor_backend}/{donor_version}/gemm_perf.parquet")
    db = _build_db(systems_root, backend=backend, version=requested)
    _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    assert _channels(db, "gemm_perf.parquet") == ["primary", channel]


@pytest.mark.parametrize("marker", ["INCOMPLETE.txt", "SHARED_LAYER_REUSE.txt"])
@pytest.mark.parametrize("channel", ["declared_reuse", "fallback", "cross_backend"])
def test_retired_marker_in_a_donor_directory_is_an_error(systems_root: Path, channel: str, marker: str) -> None:
    """``INCOMPLETE.txt`` used to take a donor directory out of every reuse
    channel without a word. A donor directory that carries a retired marker
    file is an error that names the directory and the file."""
    backend, requested = "trtllm", "1.0.0"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{requested}/gemm_perf.parquet")
    donor_backend, donor_version = ("sglang", "0.5.14") if channel == "cross_backend" else (backend, "0.9.0")
    donor_dir = f"data/h100_sxm/gemm/{donor_backend}/{donor_version}"
    _write(systems_root, f"{donor_dir}/gemm_perf.parquet")
    if channel == "declared_reuse":
        _write_yaml(
            systems_root,
            f"data/h100_sxm/gemm/{backend}/{requested}/reuse.yaml",
            {"reuse": [_reuse_entry("gemm_perf", donor_version)]},
        )
    if channel == "cross_backend":
        _write_manifest(systems_root, [("gemm_perf.parquet", "shared_kernel", "shared", [backend, donor_backend])])

    db = _build_db(systems_root, backend=backend, version=requested)
    _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    assert _channels(db, "gemm_perf.parquet") == ["primary", channel]

    _write(systems_root, f"{donor_dir}/{marker}", b"left over from an older collector\n")
    db = _build_db(systems_root, backend=backend, version=requested)
    with pytest.raises(ValueError) as excinfo:
        _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    assert f"{systems_root / donor_dir}: {marker} is a retired marker file" in str(excinfo.value)

    # With the shared layer off the donor is never read, so its marker is not either.
    db = _build_db(systems_root, backend=backend, version=requested, database_mode="SOL")
    _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    assert _channels(db, "gemm_perf.parquet") == ["primary"]


# ---------------------------------------------------------------------------
# Channel 2 — declared reuse (reuse.yaml, same backend, any direction)
# ---------------------------------------------------------------------------


def test_declared_reuse_channel_admits_newer_donor_in_isolation(systems_root: Path) -> None:
    """Declared reuse is the only channel that may borrow FORWARD (a version
    newer than requested) — proven here with no older siblings at all."""
    backend, requested, donor = "sglang", "0.5.12", "0.5.14"
    _write(systems_root, f"data/h100_sxm/moe/{backend}/{requested}/moe_perf.parquet")
    _write(systems_root, f"data/h100_sxm/moe/{backend}/{donor}/moe_perf.parquet")
    _write_yaml(
        systems_root,
        f"data/h100_sxm/moe/{backend}/{requested}/reuse.yaml",
        {"reuse": [_reuse_entry("moe_perf", donor)]},
    )

    db = _build_db(systems_root, backend=backend, version=requested)
    sources = _sources_for(db, systems_root, common.PerfDataFilename.moe)

    assert len(sources) == 2
    assert sources[1][0].endswith(f"moe/{backend}/{donor}/moe_perf.parquet")
    assert sources[1][1] is None  # declared donors are unfiltered, same as primary
    assert _channels(db, "moe_perf.parquet") == ["primary", "declared_reuse"]


def test_declared_reuse_works_with_no_primary_data_at_all(systems_root: Path) -> None:
    """Mirrors the real l40s/quantize/vllm/0.22.0 case: the requested version
    dir holds ONLY a reuse.yaml, no parquet of its own."""
    backend, requested, donor = "vllm", "0.22.0", "0.24.0"
    _write(systems_root, f"data/h100_sxm/quantize/{backend}/{donor}/computescale_perf.parquet")
    _write_yaml(
        systems_root,
        f"data/h100_sxm/quantize/{backend}/{requested}/reuse.yaml",
        {"reuse": [_reuse_entry("computescale_perf", donor)]},
    )

    db = _build_db(systems_root, backend=backend, version=requested)
    sources = _sources_for(db, systems_root, common.PerfDataFilename.compute_scale)

    assert len(sources) == 2
    assert sources[1][0].endswith(f"quantize/{backend}/{donor}/computescale_perf.parquet")
    provenance = db.data_provenance["computescale_perf.parquet"]
    assert provenance[0]["channel"] == "primary"
    assert provenance[0]["exists"] is False  # no parquet at the requested dir
    assert provenance[1]["channel"] == "declared_reuse"
    assert provenance[1]["exists"] is True


# ---------------------------------------------------------------------------
# Channel 3 — nearest-earlier same-backend fallback
# ---------------------------------------------------------------------------


def test_fallback_nearest_earlier_descending_no_manifest_needed(systems_root: Path) -> None:
    """Free/always-on channel: no perf_data_reuse_manifest.yaml entry needed
    at all, unlike today's behavior."""
    backend = "trtllm"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/1.0.0/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/0.9.0/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/0.8.0/gemm_perf.parquet")

    db = _build_db(systems_root, backend=backend, version="1.0.0")
    _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    assert _versions(db, "gemm_perf.parquet") == ["1.0.0", "0.9.0", "0.8.0"]
    assert _channels(db, "gemm_perf.parquet") == ["primary", "fallback", "fallback"]


def test_fallback_excludes_newer_than_requested(systems_root: Path) -> None:
    backend = "trtllm"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/1.0.0/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/1.1.0/gemm_perf.parquet")  # newer, must be excluded
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/0.9.0/gemm_perf.parquet")  # older, admitted

    db = _build_db(systems_root, backend=backend, version="1.0.0")
    _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    versions = _versions(db, "gemm_perf.parquet")
    assert versions == ["1.0.0", "0.9.0"]
    assert "1.1.0" not in versions


def test_unparseable_sibling_version_excluded_and_warns_once(
    systems_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    backend = "trtllm"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/1.0.0/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/nightly-build/gemm_perf.parquet")  # not PEP 440

    db = _build_db(systems_root, backend=backend, version="1.0.0")
    with caplog.at_level(logging.WARNING):
        _sources_for(db, systems_root, common.PerfDataFilename.gemm)
        _sources_for(db, systems_root, common.PerfDataFilename.gemm)  # second call: still only 1 warning

    assert _versions(db, "gemm_perf.parquet") == ["1.0.0"]
    warnings = [r for r in caplog.records if "not PEP 440-parseable" in r.getMessage()]
    assert len(warnings) == 1


# ---------------------------------------------------------------------------
# Declared donor dedup against fallback (AIC-1503 PR4 task 1, FIX 1)
# ---------------------------------------------------------------------------


def test_declared_donor_not_duplicated_in_fallback(systems_root: Path) -> None:
    """The dominant real pattern (180 of 479 committed reuse.yaml entries):
    reuse.yaml declares a donor that points BACKWARD at an earlier sibling
    version which also physically exists on disk. That donor must be
    admitted exactly once, via ``declared_reuse`` — not a second time via
    the fallback nearest-earlier scan, which would list the same physical
    source under two channels (doubling I/O and corrupting
    data_provenance)."""
    backend, requested, donor = "trtllm", "1.0.0", "0.9.0"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{requested}/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{donor}/gemm_perf.parquet")
    _write_yaml(
        systems_root,
        f"data/h100_sxm/gemm/{backend}/{requested}/reuse.yaml",
        {"reuse": [_reuse_entry("gemm_perf", donor)]},
    )

    db = _build_db(systems_root, backend=backend, version=requested)
    sources = _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    provenance = db.data_provenance["gemm_perf.parquet"]
    paths = [e["path"] for e in provenance]
    assert len(paths) == len(set(paths)), f"donor path listed more than once: {paths}"
    donor_entries = [e for e in provenance if e["version"] == donor]
    assert len(donor_entries) == 1
    assert donor_entries[0]["channel"] == "declared_reuse"
    assert [path for path, _ in sources] == paths


# ---------------------------------------------------------------------------
# Duplicate declared-reuse entries within one reuse.yaml (AIC-1503 PR4 task
# 5, FIX 2)
# ---------------------------------------------------------------------------


def test_duplicate_declared_reuse_entry_admitted_once(systems_root: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Two identical (table, from_version) entries in one reuse.yaml (author
    copy-paste) must not admit the same donor twice -- first occurrence wins,
    logged at debug level."""
    backend, requested, donor = "trtllm", "1.0.0", "0.9.0"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{requested}/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{donor}/gemm_perf.parquet")
    _write_yaml(
        systems_root,
        f"data/h100_sxm/gemm/{backend}/{requested}/reuse.yaml",
        {"reuse": [_reuse_entry("gemm_perf", donor), _reuse_entry("gemm_perf", donor)]},
    )

    db = _build_db(systems_root, backend=backend, version=requested)
    with caplog.at_level(logging.DEBUG):
        sources = _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    provenance = db.data_provenance["gemm_perf.parquet"]
    donor_entries = [e for e in provenance if e["version"] == donor]
    assert len(donor_entries) == 1
    assert donor_entries[0]["channel"] == "declared_reuse"
    assert [path for path, _ in sources] == [e["path"] for e in provenance]
    assert any("Duplicate declared-reuse entry" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# Newer-only-via-declaration + full channel order
# ---------------------------------------------------------------------------


def test_newer_sibling_only_admitted_when_declared(systems_root: Path) -> None:
    backend, requested = "sglang", "0.5.12"
    declared_newer, undeclared_newer = "0.5.14", "0.5.15"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{requested}/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{declared_newer}/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{undeclared_newer}/gemm_perf.parquet")
    _write_yaml(
        systems_root,
        f"data/h100_sxm/gemm/{backend}/{requested}/reuse.yaml",
        {"reuse": [_reuse_entry("gemm_perf", declared_newer)]},
    )

    db = _build_db(systems_root, backend=backend, version=requested)
    _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    versions = _versions(db, "gemm_perf.parquet")
    assert versions == [requested, declared_newer]
    assert undeclared_newer not in versions


def test_full_channel_order_declared_then_fallback_nearest_then_cross_backend(systems_root: Path) -> None:
    backend = "trtllm"
    requested = "1.0.0"
    declared_donor = "1.2.0"  # newer, only admitted because declared
    nearest_earlier = "0.9.0"
    further_earlier = "0.5.0"
    newer_undeclared = "1.1.0"  # must never appear
    cross_backend_version = "0.5.0"  # sibling framework (sglang)

    for v in (requested, declared_donor, nearest_earlier, further_earlier, newer_undeclared):
        _write(systems_root, f"data/h100_sxm/gemm/{backend}/{v}/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/sglang/{cross_backend_version}/gemm_perf.parquet")

    _write_yaml(
        systems_root,
        f"data/h100_sxm/gemm/{backend}/{requested}/reuse.yaml",
        {"reuse": [_reuse_entry("gemm_perf", declared_donor)]},
    )
    _write_manifest(systems_root, [("gemm_perf.parquet", "shared_kernel", "shared", [backend, "sglang"])])

    db = _build_db(systems_root, backend=backend, version=requested)
    _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    provenance = db.data_provenance["gemm_perf.parquet"]
    assert [(e["version"], e["channel"]) for e in provenance] == [
        (requested, "primary"),
        (declared_donor, "declared_reuse"),
        (nearest_earlier, "fallback"),
        (further_earlier, "fallback"),
        (cross_backend_version, "cross_backend"),
    ]
    assert newer_undeclared not in [e["version"] for e in provenance]
    # cross_backend rows keep the kernel_source filter; same-backend channels don't.
    sources = _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    assert sources[-1][1] == {"shared_kernel"}
    assert all(ks is None for _, ks in sources[:-1])


# ---------------------------------------------------------------------------
# Self-overlap (the l40s case): primary already owns the table
# ---------------------------------------------------------------------------


def test_loaded_rows_keep_primary_and_fill_only_missing_shapes(systems_root: Path) -> None:
    """Exercise the LOADED table (the engine view): overlap is first-wins;
    fallback fills only gaps."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.sdk.engine_table_view import fetch_table_view

    def _write_gemm_parquet(rel: str, rows: list[tuple[str, str, int, int, int, float]]) -> None:
        path = systems_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "framework": [r[0] for r in rows],
                    "version": [r[1] for r in rows],
                    "device": ["h100"] * len(rows),
                    "op_name": ["gemm"] * len(rows),
                    "gemm_dtype": ["bfloat16"] * len(rows),
                    "m": [r[2] for r in rows],
                    "n": [r[3] for r in rows],
                    "k": [r[4] for r in rows],
                    "latency": [r[5] for r in rows],
                }
            ),
            path,
        )

    # The engine view resolves through the probe handle; unlike the
    # sources-only tests sharing this fixture, it needs the full gpu/node
    # spec shape.
    (systems_root / "h100_sxm.yaml").write_text(
        yaml.safe_dump(
            {
                "data_dir": "data/h100_sxm",
                "gpu": {
                    "sm_version": 90,
                    "mem_bw": 4_800_000_000_000.0,
                    "mem_bw_empirical_scaling_factor": 0.8,
                    "mem_empirical_constant_latency": 0.000003,
                    "bfloat16_tc_flops": 989_000_000_000_000.0,
                    "fp8_tc_flops": 1_978_000_000_000_000.0,
                },
                "node": {
                    "num_gpus_per_node": 8,
                    "inter_node_bw": 50_000_000_000.0,
                    "intra_node_bw": 450_000_000_000.0,
                    "p2p_latency": 0.00001,
                },
                "misc": {"nccl_version": "2.26.2"},
            }
        ),
        encoding="utf-8",
    )

    backend, requested, donor = "trtllm", "1.0.0", "0.9.0"
    _write_gemm_parquet(
        f"data/h100_sxm/gemm/{backend}/{requested}/gemm_perf.parquet",
        [("trtllm", "1.0.0", 128, 256, 512, 1.25)],
    )
    _write_yaml(
        systems_root,
        f"data/h100_sxm/gemm/{backend}/{requested}/collection_meta.yaml",
        {"tables": {"gemm_perf": {"status": "partial"}}},
    )
    _write_gemm_parquet(
        f"data/h100_sxm/gemm/{backend}/{donor}/gemm_perf.parquet",
        [("trtllm", "0.9.0", 128, 256, 512, 9.50), ("trtllm", "0.9.0", 256, 256, 512, 2.50)],
    )

    db = _build_db(systems_root, backend=backend, version=requested)
    loaded = fetch_table_view(db, "_gemm_data")

    quant = common.GEMMQuantMode.bfloat16
    assert loaded[quant][128][256][512]["latency"] == pytest.approx(1.25)
    assert loaded[quant][256][256][512]["latency"] == pytest.approx(2.50)


def test_self_overlap_declared_donor_admitted_after_primary(systems_root: Path) -> None:
    """Requested dir owns SOME shapes of gemm_perf AND declares a donor for
    the SAME table (matches data/l40s/gemm/sglang/0.5.12/reuse.yaml in the
    real tree). Declared donor must land right after primary — first-wins
    merge then keeps the requested dir's own shapes authoritative."""
    backend, requested, donor = "sglang", "0.5.12", "0.5.14"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{requested}/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{donor}/gemm_perf.parquet")
    _write_yaml(
        systems_root,
        f"data/h100_sxm/gemm/{backend}/{requested}/reuse.yaml",
        {"reuse": [_reuse_entry("gemm_perf", donor, reason="self-overlap; mechanically derived")]},
    )

    db = _build_db(systems_root, backend=backend, version=requested)
    sources = _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    assert len(sources) == 2
    assert sources[0][0].endswith(f"gemm/{backend}/{requested}/gemm_perf.parquet")
    assert sources[1][0].endswith(f"gemm/{backend}/{donor}/gemm_perf.parquet")
    assert _channels(db, "gemm_perf.parquet") == ["primary", "declared_reuse"]


# ---------------------------------------------------------------------------
# comm family: implicit framework reuse or primary-only (design §6.5 rule 5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["sglang", "trtllm", "vllm"])
def test_framework_comm_uses_only_earlier_same_backend(systems_root: Path, backend: str) -> None:
    """Folder policy admits the earlier same-backend table while ignoring a
    declared newer donor and a cross-framework manifest decoy."""
    requested, older, declared = "2.0.0", "1.0.0", "3.0.0"
    cross_backend = "vllm" if backend != "vllm" else "sglang"
    _write(systems_root, f"data/h100_sxm/comm/{backend}/{requested}/custom_allreduce_perf.parquet")
    _write(systems_root, f"data/h100_sxm/comm/{backend}/{older}/custom_allreduce_perf.parquet")
    _write(systems_root, f"data/h100_sxm/comm/{backend}/{declared}/custom_allreduce_perf.parquet")
    _write(systems_root, f"data/h100_sxm/comm/{cross_backend}/0.5.14/custom_allreduce_perf.parquet")
    _write_yaml(
        systems_root,
        f"data/h100_sxm/comm/{backend}/{requested}/reuse.yaml",
        {"reuse": [_reuse_entry("custom_allreduce_perf", declared)]},
    )
    _write_manifest(
        systems_root,
        [("custom_allreduce_perf.parquet", "shared_comm", "shared", [backend, cross_backend])],
    )

    db = _build_db(systems_root, backend=backend, version=requested)
    sources = _sources_for(db, systems_root, common.PerfDataFilename.custom_allreduce)

    assert len(sources) == 2
    assert sources[0][0].endswith(f"comm/{backend}/{requested}/custom_allreduce_perf.parquet")
    assert sources[1][0].endswith(f"comm/{backend}/{older}/custom_allreduce_perf.parquet")
    assert _channels(db, "custom_allreduce_perf.parquet") == ["primary", "fallback"]
    assert _versions(db, "custom_allreduce_perf.parquet") == [requested, older]


def test_missing_framework_comm_primary_reuses_earlier_table(systems_root: Path) -> None:
    """A missing requested table inherits its family from existing copies,
    preserving the TRT-LLM rc20 -> rc10 use case."""
    backend, requested, older = "trtllm", "1.3.0rc20", "1.3.0rc10"
    _write(systems_root, f"data/h100_sxm/comm/{backend}/{older}/trtllm_alltoall_perf.parquet")

    db = _build_db(systems_root, backend=backend, version=requested)
    sources = _sources_for(db, systems_root, common.PerfDataFilename.trtllm_alltoall)

    assert len(sources) == 2
    assert not Path(sources[0][0]).exists()
    assert sources[1][0].endswith(f"comm/{backend}/{older}/trtllm_alltoall_perf.parquet")
    assert _channels(db, "trtllm_alltoall_perf.parquet") == ["primary", "fallback"]


def test_missing_comm_primary_infers_namespace_and_blocks_forbidden_channels(systems_root: Path) -> None:
    """A missing primary still gets the comm policy when family copies of
    the table identify its namespace: a declared donor and a cross-backend
    donor are both refused."""
    backend, requested, older, declared = "trtllm", "2.0.0", "1.0.0", "3.0.0"
    _write(systems_root, f"data/h100_sxm/comm/{backend}/{older}/custom_allreduce_perf.parquet")
    _write(systems_root, f"data/h100_sxm/comm/{backend}/{declared}/custom_allreduce_perf.parquet")
    _write(systems_root, "data/h100_sxm/comm/sglang/0.5.14/custom_allreduce_perf.parquet")
    _write_yaml(
        systems_root,
        f"data/h100_sxm/comm/{backend}/{requested}/reuse.yaml",
        {"reuse": [_reuse_entry("custom_allreduce_perf", declared)]},
    )
    _write_manifest(
        systems_root,
        [("custom_allreduce_perf.parquet", "shared_comm", "shared", [backend, "sglang"])],
    )

    db = _build_db(systems_root, backend=backend, version=requested)
    sources = _sources_for(db, systems_root, common.PerfDataFilename.custom_allreduce)

    assert len(sources) == 2
    assert _channels(db, "custom_allreduce_perf.parquet") == ["primary", "fallback"]
    assert _versions(db, "custom_allreduce_perf.parquet") == [requested, older]
    assert db.data_provenance["custom_allreduce_perf.parquet"][0]["exists"] is False


def test_unknown_comm_storage_backend_fails_closed(systems_root: Path) -> None:
    """The physical storage backend wins over the database backend, so a
    future comm namespace cannot inherit from TRT-LLM by accident."""
    requested, older = "2.0.0", "1.0.0"
    _write(systems_root, f"data/h100_sxm/comm/futurelib/{requested}/custom_allreduce_perf.parquet")
    _write(systems_root, f"data/h100_sxm/comm/futurelib/{older}/custom_allreduce_perf.parquet")
    _write(systems_root, f"data/h100_sxm/comm/trtllm/{older}/custom_allreduce_perf.parquet")

    db = _build_db(systems_root, backend="trtllm", version=requested)
    system_data_root = str(systems_root / "data" / "h100_sxm")
    primary_path = resolve_op_data_path(
        system_data_root,
        "futurelib",
        requested,
        common.PerfDataFilename.custom_allreduce.value,
    )
    sources = db._build_op_sources(common.PerfDataFilename.custom_allreduce, primary_path, system_data_root)

    assert len(sources) == 1
    assert _channels(db, "custom_allreduce_perf.parquet") == ["primary"]


@pytest.mark.parametrize("storage_backend", ["vllm", "futurelib"])
def test_comm_override_preserves_physical_backend(systems_root: Path, storage_backend: str) -> None:
    """Family inference must not replace a backend-first path's physical backend.

    Both a validated-but-mismatched framework and an unknown backend are
    primary-only for a TRT-LLM request.
    """
    requested, older = "2.0.0", "1.0.0"
    primary = systems_root / f"data/h100_sxm/{storage_backend}/{requested}/custom_allreduce_perf.parquet"
    _write(systems_root, f"data/h100_sxm/comm/trtllm/{older}/custom_allreduce_perf.parquet")

    db = _build_db(systems_root, backend="trtllm", version=requested)
    system_data_root = str(systems_root / "data" / "h100_sxm")
    sources = db._build_op_sources(
        common.PerfDataFilename.custom_allreduce,
        str(primary),
        system_data_root,
    )

    assert sources == [(str(primary), None)]
    assert _channels(db, "custom_allreduce_perf.parquet") == ["primary"]


@pytest.mark.parametrize(
    ("storage_backend", "op"),
    [
        ("nccl", common.PerfDataFilename.nccl),
        ("oneccl", common.PerfDataFilename.oneccl),
    ],
)
def test_library_communication_stays_primary_only(
    systems_root: Path,
    storage_backend: str,
    op: common.PerfDataFilename,
) -> None:
    requested, older = "2.26.2", "2.20.0"
    _write(systems_root, f"data/h100_sxm/comm/{storage_backend}/{requested}/{op.value}")
    _write(systems_root, f"data/h100_sxm/comm/{storage_backend}/{older}/{op.value}")

    db = _build_db(systems_root, backend="trtllm", version=requested)
    system_data_root = str(systems_root / "data" / "h100_sxm")
    primary_path = resolve_op_data_path(system_data_root, storage_backend, requested, op.value)
    sources = db._build_op_sources(op, primary_path, system_data_root)

    assert len(sources) == 1
    assert _channels(db, op.value) == ["primary"]


# ---------------------------------------------------------------------------
# Partial collection semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("marker", ["INCOMPLETE.txt", "SHARED_LAYER_REUSE.txt"])
def test_retired_marker_in_the_primary_directory_is_an_error(systems_root: Path, marker: str) -> None:
    """``INCOMPLETE.txt`` used to veto the primary and let earlier versions
    answer in its place. The primary is neither read nor replaced: the
    request fails and names the directory."""
    backend, requested, earlier = "trtllm", "1.0.0", "0.9.0"
    primary_dir = systems_root / f"data/h100_sxm/gemm/{backend}/{requested}"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{requested}/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{requested}/{marker}", b"partial collection\n")
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{earlier}/gemm_perf.parquet")
    expected = f"{primary_dir}: {marker} is a retired marker file"

    db = _build_db(systems_root, backend=backend, version=requested)
    with pytest.raises(RetiredPerfDataLayoutError) as excinfo:
        _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    assert str(excinfo.value).startswith(expected)

    # The engine resolver on its own, with and without the shared layer.
    system_data_root = str(systems_root / "data" / "h100_sxm")
    for database_mode in ("HYBRID", "SOL"):
        db = _build_db(systems_root, backend=backend, version=requested, database_mode=database_mode)
        with pytest.raises(ValueError) as excinfo:
            db._build_op_sources(common.PerfDataFilename.gemm, str(primary_dir / "gemm_perf.parquet"), system_data_root)
        assert expected in str(excinfo.value)
        assert "gemm_perf.parquet" not in db.data_provenance


def test_structured_partial_family_primary_is_resolved_and_admitted(systems_root: Path) -> None:
    """Family-layout partial data stays primary; older rows fill gaps only."""
    backend, requested, earlier = "trtllm", "1.0.0", "0.9.0"
    primary_rel = f"data/h100_sxm/gemm/{backend}/{requested}/gemm_perf.parquet"
    _write(systems_root, primary_rel)
    _write_yaml(
        systems_root,
        f"data/h100_sxm/gemm/{backend}/{requested}/collection_meta.yaml",
        {"tables": {"gemm_perf": {"status": "partial"}}},
    )
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{earlier}/gemm_perf.parquet")

    db = _build_db(systems_root, backend=backend, version=requested)
    sources = _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    provenance = db.data_provenance["gemm_perf.parquet"]
    assert [e["channel"] for e in provenance] == ["primary", "fallback"]
    assert provenance[0]["path"] == str(systems_root / primary_rel)
    assert provenance[0]["exists"] is True
    assert [path for path, _ in sources] == [e["path"] for e in provenance]


# ---------------------------------------------------------------------------
# data_provenance shape + content
# ---------------------------------------------------------------------------


def test_data_provenance_shape_and_content(systems_root: Path) -> None:
    backend = "trtllm"
    requested, older = "1.0.0", "0.9.0"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/{older}/gemm_perf.parquet")

    db = _build_db(systems_root, backend=backend, version=requested)
    sources = _sources_for(db, systems_root, common.PerfDataFilename.gemm)

    provenance = db.data_provenance["gemm_perf.parquet"]
    assert isinstance(provenance, list)
    for entry in provenance:
        assert set(entry.keys()) == {"version", "path", "channel", "exists"}
        assert isinstance(entry["exists"], bool)

    assert provenance[0]["channel"] == "primary"
    assert provenance[0]["version"] == requested
    assert provenance[0]["exists"] is False  # requested dir never populated

    assert provenance[1]["channel"] == "fallback"
    assert provenance[1]["version"] == older
    assert provenance[1]["exists"] is True
    assert provenance[1]["path"].endswith(f"gemm/{backend}/{older}/gemm_perf.parquet")

    # data_provenance mirrors the returned sources list exactly (paths + order).
    assert [path for path, _ in sources] == [entry["path"] for entry in provenance]


def test_data_provenance_populated_per_op_file(systems_root: Path) -> None:
    """Two different op files get independent data_provenance entries."""
    backend = "trtllm"
    _write(systems_root, f"data/h100_sxm/gemm/{backend}/1.0.0/gemm_perf.parquet")
    _write(systems_root, f"data/h100_sxm/moe/{backend}/1.0.0/moe_perf.parquet")

    db = _build_db(systems_root, backend=backend, version="1.0.0")
    _sources_for(db, systems_root, common.PerfDataFilename.gemm)
    _sources_for(db, systems_root, common.PerfDataFilename.moe)

    assert set(db.data_provenance.keys()) == {"gemm_perf.parquet", "moe_perf.parquet"}


@pytest.mark.parametrize("retired", ["marker", "declared-donor"])
def test_retired_source_fails_the_engine_view(systems_root: Path, retired: str) -> None:
    """A retired primary marker or explicitly selected backend-first donor
    fails the live table fetch instead of loading or silently omitting rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.sdk.engine_table_view import fetch_table_view

    (systems_root / "h100_sxm.yaml").write_text(
        yaml.safe_dump(
            {
                "data_dir": "data/h100_sxm",
                "gpu": {
                    "sm_version": 90,
                    "mem_bw": 4_800_000_000_000.0,
                    "mem_bw_empirical_scaling_factor": 0.8,
                    "mem_empirical_constant_latency": 0.000003,
                    "bfloat16_tc_flops": 989_000_000_000_000.0,
                    "fp8_tc_flops": 1_978_000_000_000_000.0,
                },
                "node": {
                    "num_gpus_per_node": 8,
                    "inter_node_bw": 50_000_000_000.0,
                    "intra_node_bw": 450_000_000_000.0,
                    "p2p_latency": 0.00001,
                },
                "misc": {"nccl_version": "2.26.2"},
            }
        ),
        encoding="utf-8",
    )
    version_dir = systems_root / "data" / "h100_sxm" / "gemm" / "trtllm" / "1.0.0"
    version_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "framework": ["trtllm"],
                "version": ["1.0.0"],
                "device": ["h100"],
                "op_name": ["gemm"],
                "gemm_dtype": ["bfloat16"],
                "m": [128],
                "n": [256],
                "k": [512],
                "latency": [7.25],
            }
        ),
        version_dir / "gemm_perf.parquet",
    )
    db = _build_db(systems_root, backend="trtllm", version="1.0.0")
    view = fetch_table_view(db, "_gemm_data")
    assert view[common.GEMMQuantMode.bfloat16][128][256][512]["latency"] == 7.25

    if retired == "marker":
        (version_dir / "INCOMPLETE.txt").write_text("partial collection\n")
        expected = f"{version_dir}: INCOMPLETE.txt is a retired marker file"
    else:
        donor_dir = systems_root / "data/h100_sxm/trtllm/_snapshot"
        donor_dir.mkdir(parents=True)
        # The synthetic donor supplies a coordinate absent from the primary.
        donor_table = pq.read_table(version_dir / "gemm_perf.parquet")
        donor_table = donor_table.set_column(donor_table.schema.get_field_index("m"), "m", pa.array([256]))
        pq.write_table(donor_table, donor_dir / "gemm_perf.parquet")
        (version_dir / "reuse.yaml").write_text(yaml.safe_dump({"reuse": [_reuse_entry("gemm_perf", "_snapshot")]}))
        expected = _retired_layout_message(systems_root, "trtllm", "_snapshot")
    db = _build_db(systems_root, backend="trtllm", version="1.0.0")
    with pytest.raises(ValueError) as excinfo:
        fetch_table_view(db, "_gemm_data")
    assert expected in str(excinfo.value)

    if retired == "declared-donor":
        family_donor_dir = version_dir.parent / "_snapshot"
        donor_dir.rename(family_donor_dir)
        # The initial successful fetch cached the primary-only table. Reload
        # after changing the data tree, using the supported cache-clear boundary.
        clear_database_runtime_caches("h100_sxm", "trtllm", "1.0.0")
        db = _build_db(systems_root, backend="trtllm", version="1.0.0")
        view = fetch_table_view(db, "_gemm_data")[common.GEMMQuantMode.bfloat16]
        # These are the stored fixture rows, with no interpolation or timing math.
        assert view[128][256][512]["latency"] == 7.25
        assert view[256][256][512]["latency"] == 7.25


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize("system", ["b200_sxm", "b300_sxm", "gb200", "gb300", "h100_sxm", "h200_sxm"])
def test_corrected_024_gemm_uses_declared_025_measurements(system):
    """Every unshadowed donor row loads; retained 0.24 primary latencies win."""
    data = Path(default_systems_path()) / "data" / system
    old = pq.read_table(data / "gemm/vllm/0.24.0/gemm_perf.parquet").to_pylist()
    fresh = pq.read_table(data / "gemm/vllm/0.25.0/gemm_perf.parquet").to_pylist()
    assert all(row["gemm_dtype"] != "fp8_block" for row in old)
    db = get_database(system, "vllm", "0.24.0", shared_layer=True, strict_provenance=True)
    loaded = fetch_table_view(db, "_gemm_data")
    sources = db.data_provenance["gemm_perf.parquet"]
    assert [(s["version"], s["channel"]) for s in sources[:2]] == [("0.24.0", "primary"), ("0.25.0", "declared_reuse")]
    expected = {}
    for row in old + fresh:
        key = (common.GEMMQuantMode[row["gemm_dtype"]], row["m"], row["n"], row["k"])
        expected.setdefault(key, row["latency"])
    actual = {
        (mode, m, n, k): value["latency"]
        for mode, ms in loaded.items()
        for m, ns in ms.items()
        for n, ks in ns.items()
        for k, value in ks.items()
    }
    assert actual == expected


@pytest.mark.parametrize("slot,high_k_source", [("previous", "0.20.0"), ("current", "0.28.0")])
@pytest.mark.parametrize("dtype", ["bfloat16", "fp8"])
def test_b60_queryable_gemm_preserves_high_k_coverage(slot, high_k_source, dtype):
    """Llama 8B TP1 down_proj (k=14336) needs a measured upper neighbor."""
    db = get_database("b60", "vllm", slot, shared_layer=True, strict_provenance=True)
    loaded = fetch_table_view(db, "_gemm_data")[common.GEMMQuantMode[dtype]]
    for m in (1, 128):
        assert {4096, 12288, 16384, 32768} <= loaded[m][4096].keys()

    data = Path(default_systems_path()) / "data/b60/gemm/vllm"
    # The existing measured rows are the oracle: primary rows win overlaps,
    # while previous fills high-k gaps from 0.20 rather than borrowing 0.28.
    for version, ks in ((db.version, {4096}), (high_k_source, {16384, 32768})):
        rows = pq.read_table(data / version / "gemm_perf.parquet").to_pylist()
        expected = {
            (row["m"], row["k"]): row["latency"]
            for row in rows
            if row["gemm_dtype"] == dtype and row["m"] in (1, 128) and row["n"] == 4096 and row["k"] in ks
        }
        assert len(expected) == 2 * len(ks)
        for (m, k), latency in expected.items():
            assert loaded[m][4096][k]["latency"] == latency
