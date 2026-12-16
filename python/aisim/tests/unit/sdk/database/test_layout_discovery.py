# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layout discovery tests: operation tables under ``<family>/<backend>/<version>``,
FPM tables under ``<backend>/<version>``, and the retired shapes that are rejected."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from aisim_core.sdk import perf_database
from aisim_core.sdk.operations.base import resolve_op_data_path
from aisim_core.sdk.perf_database import (
    RetiredPerfDataLayoutError,
    _declared_versions,
    _iter_database_refs_for_system,
    get_latest_database_version,
    get_supported_databases,
    get_version_slots,
    is_shared_layer_marker_only_version,
)

pytestmark = pytest.mark.unit

PARQUET_STUB = b"PAR1stub"  # discovery only checks existence, never parses


def _write(root: Path, rel: str, data: bytes = PARQUET_STUB) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


@pytest.fixture
def systems_root(tmp_path):
    (tmp_path / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\n", encoding="utf-8")
    return tmp_path


def test_family_layout_versions_are_discovered_and_merged(systems_root):
    # one (backend, version) split across two family dirs = ONE version
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _write(systems_root, "data/h200_sxm/attention/sglang/0.5.14/context_attention_perf.parquet")
    _write(systems_root, "data/h200_sxm/attention/sglang/0.5.12/context_attention_perf.parquet")
    supported = get_supported_databases(str(systems_root))
    assert supported["h200_sxm"]["sglang"] == ["0.5.12", "0.5.14"]


def _assert_names_backend_first_dir(error, systems_root, backend, version, system="h200_sxm"):
    """The error names the offending directory and where its tables belong."""
    message = str(error)
    data_dir = systems_root / "data" / system
    assert message.startswith(f"{data_dir / backend / version}: ")
    assert f"{data_dir}/<family>/{backend}/<version>/" in message
    assert "AISim 0.15.0 is the last release" in message


@pytest.mark.parametrize("family_data", [False, True], ids=["alone", "next-to-family-data"])
def test_backend_first_operation_tables_are_rejected(systems_root, family_data):
    """A ``<backend>/<version>`` directory with operation tables used to be
    read. It is an error on every lookup that would have used it, also when a
    family directory holds data for the same backend."""
    _write(systems_root, "data/h200_sxm/sglang/0.5.12/gemm_perf.parquet")
    if family_data:
        _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    data_dir = str(systems_root / "data/h200_sxm")

    lookups = [
        lambda: get_supported_databases(str(systems_root)),
        lambda: get_latest_database_version("h200_sxm", "sglang", systems_paths=str(systems_root)),
        lambda: _declared_versions(data_dir, "sglang"),
        lambda: list(_iter_database_refs_for_system(str(systems_root), "h200_sxm", {"data_dir": "data/h200_sxm"})),
        lambda: is_shared_layer_marker_only_version("h200_sxm", "sglang", "0.5.12", systems_paths=str(systems_root)),
    ]
    for lookup in lookups:
        with pytest.raises(RetiredPerfDataLayoutError) as excinfo:
            lookup()
        _assert_names_backend_first_dir(excinfo.value, systems_root, "sglang", "0.5.12")

    # Another backend of the same system is not affected.
    assert _declared_versions(data_dir, "vllm") == set()


def test_retired_shapes_fail_the_slot_lookup(systems_root):
    """The version-slot lookups skip a system they cannot read. A retired
    shape is not skipped: it used to count toward the derived next version."""
    (systems_root / "other.yaml").write_text("data_dir: data/other\n", encoding="utf-8")
    (systems_root / "query_versions.yaml").write_text(
        yaml.safe_dump({"defaults": {"sglang": {"current": "0.5.12"}}}), encoding="utf-8"
    )
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.12/gemm_perf.parquet")

    def slots():
        perf_database._derive_fleet_next.cache_clear()
        return get_version_slots("h200_sxm", "sglang", systems_paths=str(systems_root))

    assert slots() == {"current": "0.5.12", "next": "0.5.12"}

    # On another system of the fleet: read while deriving the next version.
    straggler = systems_root / "data/other/sglang/0.5.14/gemm_perf.parquet"
    _write(systems_root, str(straggler.relative_to(systems_root)))
    with pytest.raises(RetiredPerfDataLayoutError) as excinfo:
        slots()
    _assert_names_backend_first_dir(excinfo.value, systems_root, "sglang", "0.5.14", system="other")
    straggler.unlink()
    assert slots() == {"current": "0.5.12", "next": "0.5.12"}

    # A newer directory that holds only the retired reuse marker used to be
    # ignored as "no measurements"; it must not become the next version.
    marker = systems_root / "data/other/gemm/sglang/0.5.16/SHARED_LAYER_REUSE.txt"
    _write(systems_root, str(marker.relative_to(systems_root)), b"")
    with pytest.raises(RetiredPerfDataLayoutError, match=r"0\.5\.16: SHARED_LAYER_REUSE\.txt is a retired marker file"):
        slots()
    marker.unlink()

    # On the queried system itself.
    _write(systems_root, "data/h200_sxm/sglang/0.5.14/gemm_perf.parquet")
    with pytest.raises(RetiredPerfDataLayoutError) as excinfo:
        slots()
    _assert_names_backend_first_dir(excinfo.value, systems_root, "sglang", "0.5.14")


@pytest.mark.parametrize("family_op", [False, True])
def test_fpm_backend_first_layout_is_discovered(systems_root, family_op):
    _write(systems_root, "data/h200_sxm/vllm/0.29.0/fpm_forward_perf.parquet")
    _write(systems_root, "data/h200_sxm/vllm/0.29.0/fpm_forward_perf.metadata.json", b"{}")
    if family_op:
        _write(systems_root, "data/h200_sxm/gemm/vllm/0.29.0/gemm_perf.parquet")

    supported = get_supported_databases(str(systems_root))

    assert supported["h200_sxm"]["vllm"] == ["0.29.0"]
    root = str(systems_root / "data/h200_sxm")
    assert resolve_op_data_path(root, "vllm", "0.29.0", "fpm_forward_perf.parquet") == str(
        systems_root / "data/h200_sxm/vllm/0.29.0/fpm_forward_perf.parquet"
    )


@pytest.mark.parametrize("other_file", ["notes.txt", "summary.parquet", "fpm_forward_perf.metadata.json"])
def test_files_the_retired_layout_never_read_are_not_operation_data(systems_root, other_file):
    """Only an operation table, a sidecar or a marker file makes a
    ``<backend>/<version>`` directory an error: no other file was read there."""
    _write(systems_root, "data/h200_sxm/vllm/0.29.0/fpm_forward_perf.parquet")
    _write(systems_root, f"data/h200_sxm/vllm/0.29.0/{other_file}", b"not a table")
    _write(systems_root, "data/h200_sxm/gemm/vllm/0.29.0/gemm_perf.parquet")

    assert get_supported_databases(str(systems_root))["h200_sxm"]["vllm"] == ["0.29.0"]
    assert _declared_versions(str(systems_root / "data/h200_sxm"), "vllm") == {"0.29.0"}


@pytest.mark.parametrize(
    "op_file",
    [
        "gemm_perf.parquet",
        "gemm_perf.txt",
        "reuse.yaml",
        "collection_meta.yaml",
        "SHARED_LAYER_REUSE.txt",
        "INCOMPLETE.txt",
    ],
)
@pytest.mark.parametrize("op_version", ["0.29.0", "0.28.0"])
def test_fpm_layout_does_not_hide_operation_data(systems_root, op_file, op_version):
    _write(systems_root, "data/h200_sxm/vllm/0.29.0/fpm_forward_perf.parquet")
    _write(systems_root, "data/h200_sxm/vllm/0.29.0/fpm_forward_perf.metadata.json", b"{}")
    assert get_supported_databases(str(systems_root))["h200_sxm"]["vllm"] == ["0.29.0"]

    op_path = f"data/h200_sxm/vllm/{op_version}/{op_file}"
    if op_file == "reuse.yaml":
        _write_yaml(systems_root, op_path, {"reuse": [_REUSE_ENTRY]})
    elif op_file == "collection_meta.yaml":
        _write_yaml(systems_root, op_path, {"tables": {"gemm_perf": {"status": "complete"}}})
    else:
        _write(systems_root, op_path)
    # Not a one-time notice: every lookup fails until the directory is fixed.
    for _ in range(2):
        with pytest.raises(RetiredPerfDataLayoutError) as excinfo:
            get_supported_databases(str(systems_root))
        _assert_names_backend_first_dir(excinfo.value, systems_root, "vllm", op_version)


@pytest.mark.parametrize(
    ("marker", "replacement"),
    [("INCOMPLETE.txt", "collection_meta.yaml"), ("SHARED_LAYER_REUSE.txt", "reuse.yaml")],
)
@pytest.mark.parametrize("with_replacement", [False, True], ids=["marker-only", "next-to-its-yaml"])
@pytest.mark.parametrize("with_table", [False, True], ids=["table-absent", "table-present"])
def test_retired_marker_files_are_rejected(systems_root, marker, replacement, with_replacement, with_table):
    """``INCOMPLETE.txt`` used to hide a directory and ``SHARED_LAYER_REUSE.txt``
    used to declare a version. A directory that still carries one is an error
    that names the directory, the file and the YAML file that replaces it."""
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    if with_table:
        _write(systems_root, "data/h200_sxm/attention/sglang/0.5.14/context_attention_perf.parquet")
    assert get_supported_databases(str(systems_root))["h200_sxm"]["sglang"] == ["0.5.14"]

    marker_dir = systems_root / "data/h200_sxm/attention/sglang/0.5.14"
    _write(systems_root, f"data/h200_sxm/attention/sglang/0.5.14/{marker}", b"")
    if with_replacement:
        _write_yaml(systems_root, "data/h200_sxm/attention/sglang/0.5.14/reuse.yaml", {"reuse": [_REUSE_ENTRY]})
        _write_yaml(
            systems_root,
            "data/h200_sxm/attention/sglang/0.5.14/collection_meta.yaml",
            {"tables": {"context_attention_perf": {"status": "partial"}}},
        )
    lookups = [
        lambda: get_supported_databases(str(systems_root)),
        lambda: get_latest_database_version("h200_sxm", "sglang", systems_paths=str(systems_root)),
        lambda: list(_iter_database_refs_for_system(str(systems_root), "h200_sxm", {"data_dir": "data/h200_sxm"})),
        lambda: is_shared_layer_marker_only_version("h200_sxm", "sglang", "0.5.14", systems_paths=str(systems_root)),
        lambda: resolve_op_data_path(
            str(systems_root / "data/h200_sxm"), "sglang", "0.5.14", "context_attention_perf.parquet"
        ),
        lambda: resolve_op_data_path(str(systems_root / "data/h200_sxm"), "sglang", "0.5.14", "gemm_perf.parquet"),
    ]
    for lookup in lookups:
        with pytest.raises(RetiredPerfDataLayoutError) as excinfo:
            lookup()
        message = str(excinfo.value)
        assert message.startswith(f"{marker_dir}: {marker} is a retired marker file")
        assert f"record the same state in {replacement} and delete {marker}" in message

    # Other backends/versions remain ordinary misses. Removing the marker
    # restores resolution, including a table in another family directory.
    root = str(systems_root / "data/h200_sxm")
    assert resolve_op_data_path(root, "vllm", "0.5.14", "gemm_perf.parquet") == str(
        systems_root / "data/h200_sxm/vllm/0.5.14/gemm_perf.parquet"
    )
    assert resolve_op_data_path(root, "sglang", "0.5.12", "gemm_perf.parquet") == str(
        systems_root / "data/h200_sxm/sglang/0.5.12/gemm_perf.parquet"
    )
    (marker_dir / marker).unlink()
    assert resolve_op_data_path(str(systems_root / "data/h200_sxm"), "sglang", "0.5.14", "gemm_perf.parquet") == str(
        systems_root / "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet"
    )


_RETIRED_ROOT_FILES = {
    "operation-table": "data/h200_sxm/vllm/1.0.0/gemm_perf.parquet",
    "INCOMPLETE.txt": "data/h200_sxm/gemm/vllm/1.0.0/INCOMPLETE.txt",
    "SHARED_LAYER_REUSE.txt": "data/h200_sxm/gemm/vllm/1.0.0/SHARED_LAYER_REUSE.txt",
}


def _clear_slot_caches():
    perf_database._load_query_slots_doc.cache_clear()
    perf_database._derive_fleet_next.cache_clear()


@pytest.fixture
def real_system_root(tmp_path):
    """A root with the real ``h200_sxm`` hardware spec, vLLM 1.0.0 as the
    queryable version, and no tables."""
    from aisim_core.data.default_systems import default_systems_path

    root = tmp_path / "systems"
    root.mkdir()
    spec = yaml.safe_load((Path(default_systems_path()) / "h200_sxm.yaml").read_text(encoding="utf-8"))
    spec["data_dir"] = "data/h200_sxm"
    (root / "h200_sxm.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    (root / "query_versions.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "defaults": {"vllm": {"current": "1.0.0", "previous": None}}}),
        encoding="utf-8",
    )
    (root / "data/h200_sxm").mkdir(parents=True)
    _clear_slot_caches()
    yield root
    _clear_slot_caches()


@pytest.mark.parametrize("retired", sorted(_RETIRED_ROOT_FILES))
def test_estimator_search_stops_at_a_root_in_a_retired_shape(real_system_root, retired):
    """``best_available`` tries each systems root and then each estimation
    mode, and moves on when one has no data. A root in a retired shape is not
    such a miss: its tables used to be read (or hidden), so the search must
    fail with the directory instead of answering from the next root or from
    an estimator that reads no tables."""
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    config = ForwardPassPerfModelConfig(
        model="Qwen/Qwen3-0.6B",
        system="h200_sxm",
        backend="vllm",
        backend_version="1.0.0",
        worker_type="aggregated",
        tp=1,
        systems_paths=(str(real_system_root),),
    )
    # A root without tables is an ordinary miss: the search moves on.
    model = RustForwardPassPerfModel.best_available(config)
    try:
        provenance = model.diagnostics()["provenance"]
        assert provenance["selected_estimation_mode"] == "fpm_regression"
        assert provenance["selection_failures"]
    finally:
        model.close()

    retired_file = real_system_root / _RETIRED_ROOT_FILES[retired]
    _write(real_system_root, _RETIRED_ROOT_FILES[retired])
    _clear_slot_caches()
    with pytest.raises(ValueError) as excinfo:
        RustForwardPassPerfModel.best_available(config)
    message = str(excinfo.value)
    assert f"{retired_file.parent}: " in message
    assert "AISim 0.15.0 is the last release" in message


@pytest.mark.parametrize("retired", sorted(_RETIRED_ROOT_FILES))
def test_kv_cache_estimate_stops_at_a_root_in_a_retired_shape(real_system_root, retired):
    """The KV-cache estimate falls back to a config-only estimator when the
    model cannot be built from the data root. A root in a retired shape is
    not that case: the estimate must fail with the directory."""
    from aisim_core.sdk import memory

    def estimate():
        return memory.estimate_kv_cache(
            "Qwen/Qwen3-0.6B",
            "h200_sxm",
            "vllm",
            backend_version="1.0.0",
            max_num_tokens=8192,
            max_batch_size=64,
            memory_fraction_kind="of_total",
            memory_fraction_value=0.9,
            systems_path=str(real_system_root),
            allow_naive_fallback=True,
        )

    assert estimate()["source"] == "native"  # a root without tables still estimates

    retired_file = real_system_root / _RETIRED_ROOT_FILES[retired]
    _write(real_system_root, _RETIRED_ROOT_FILES[retired])
    _clear_slot_caches()
    with pytest.raises(RetiredPerfDataLayoutError) as excinfo:
        estimate()
    assert str(excinfo.value).startswith(f"{retired_file.parent}: ")


def test_marker_only_version_across_family_dirs(systems_root):
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _write_yaml(systems_root, "data/h200_sxm/gemm/sglang/0.5.12/reuse.yaml", {"reuse": [_REUSE_ENTRY]})
    _write_yaml(
        systems_root,
        "data/h200_sxm/attention/sglang/0.5.12/reuse.yaml",
        {"reuse": [{**_REUSE_ENTRY, "table": "context_attention_perf"}]},
    )
    assert is_shared_layer_marker_only_version("h200_sxm", "sglang", "0.5.12", systems_paths=str(systems_root))
    assert not is_shared_layer_marker_only_version("h200_sxm", "sglang", "0.5.14", systems_paths=str(systems_root))
    supported = get_supported_databases(str(systems_root))
    assert supported["h200_sxm"]["sglang"] == ["0.5.12", "0.5.14"]


def test_comm_family_pseudo_backends_do_not_pollute_backends(systems_root):
    # nccl lives under the comm family; it must not appear as a backend.
    _write(systems_root, "data/h200_sxm/comm/nccl/2.19/nccl_perf.parquet")
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    supported = get_supported_databases(str(systems_root))
    assert set(supported["h200_sxm"].keys()) == {"sglang"}


def test_latest_version_spans_family_dirs(systems_root):
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.12/gemm_perf.parquet")
    _write(systems_root, "data/h200_sxm/attention/sglang/0.5.14/context_attention_perf.parquet")
    assert get_latest_database_version("h200_sxm", "sglang", systems_paths=str(systems_root)) == "0.5.14"


def test_resolve_op_path_reads_family_dirs_only(systems_root):
    root = str(systems_root / "data/h200_sxm")
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    assert resolve_op_data_path(root, "sglang", "0.5.14", "gemm_perf.parquet").endswith(
        "gemm/sglang/0.5.14/gemm_perf.parquet"
    )
    # absent file: the backend-first path is returned, existence not required
    missing = resolve_op_data_path(root, "sglang", "0.5.14", "mla_bmm_perf.parquet")
    assert missing == str(systems_root / "data/h200_sxm/sglang/0.5.14/mla_bmm_perf.parquet")

    # A table that does exist at the backend-first path is an error, as a
    # parquet file and as its .txt twin; a family copy of the same table wins.
    for straggler in ("moe_perf.parquet", "moe_perf.txt"):
        _write(systems_root, f"data/h200_sxm/sglang/0.5.14/{straggler}")
        with pytest.raises(RetiredPerfDataLayoutError) as excinfo:
            resolve_op_data_path(root, "sglang", "0.5.14", "moe_perf.parquet")
        _assert_names_backend_first_dir(excinfo.value, systems_root, "sglang", "0.5.14")
        (systems_root / f"data/h200_sxm/sglang/0.5.14/{straggler}").unlink()
    assert resolve_op_data_path(root, "sglang", "0.5.14", "moe_perf.parquet").endswith("sglang/0.5.14/moe_perf.parquet")


def test_resolve_op_path_txt_fallback_in_family_dir(systems_root):
    root = str(systems_root / "data/h200_sxm")
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.txt", b"csv")
    assert resolve_op_data_path(root, "sglang", "0.5.14", "gemm_perf.parquet").endswith(
        "gemm/sglang/0.5.14/gemm_perf.txt"
    )


def test_database_refs_found_from_family_layout_only(systems_root):
    # A database whose data lives ONLY under the family layout must still be
    # discovered by ref-discovery (not just get_supported_databases).
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    refs = list(_iter_database_refs_for_system(str(systems_root), "h200_sxm", {"data_dir": "data/h200_sxm"}))
    assert ("h200_sxm", "sglang", "0.5.14", str(systems_root)) in refs


def test_underscore_prefixed_version_dirs_are_skipped(systems_root):
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _write(systems_root, "data/h200_sxm/gemm/sglang/_staging/gemm_perf.parquet")
    supported = get_supported_databases(str(systems_root))
    assert supported["h200_sxm"]["sglang"] == ["0.5.14"]


# --- Structured provenance markers (reuse.yaml / collection_meta.yaml) -------
#
# Collector V3 PR 3 (AIC-1502): the loader reads these YAML files. The
# SHARED_LAYER_REUSE.txt / INCOMPLETE.txt marker files they replaced are
# rejected (design §5/§6.3).

_REUSE_ENTRY = {
    "table": "gemm_perf",
    "from_version": "0.5.14",
    "reason": "GEMM kernels unchanged 0.5.12->0.5.14",
    "approved_by": "yimingl",
}


def _write_yaml(root: Path, rel: str, doc: dict) -> None:
    _write(root, rel, yaml.safe_dump(doc).encode("utf-8"))


def test_reuse_yaml_declared_version_discovered_and_marker_only(systems_root):
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _write_yaml(systems_root, "data/h200_sxm/gemm/sglang/0.5.12/reuse.yaml", {"reuse": [_REUSE_ENTRY]})

    supported = get_supported_databases(str(systems_root))
    assert supported["h200_sxm"]["sglang"] == ["0.5.12", "0.5.14"]
    assert is_shared_layer_marker_only_version("h200_sxm", "sglang", "0.5.12", systems_paths=str(systems_root))
    assert not is_shared_layer_marker_only_version("h200_sxm", "sglang", "0.5.14", systems_paths=str(systems_root))


def test_reuse_yaml_with_zero_entries_is_not_declared(systems_root):
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _write_yaml(systems_root, "data/h200_sxm/gemm/sglang/0.5.12/reuse.yaml", {"reuse": []})

    supported = get_supported_databases(str(systems_root))
    assert supported["h200_sxm"]["sglang"] == ["0.5.14"]


def test_collection_meta_partial_table_keeps_family_path_declared(systems_root):
    # Structured partial coverage keeps successful rows usable. The version
    # remains declared and older sibling versions may fill missing shapes.
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _write(systems_root, "data/h200_sxm/attention/sglang/0.5.14/context_attention_perf.parquet")
    _write_yaml(
        systems_root,
        "data/h200_sxm/attention/sglang/0.5.14/collection_meta.yaml",
        {"tables": {"context_attention_perf": {"status": "partial"}}},
    )
    supported = get_supported_databases(str(systems_root))
    assert supported["h200_sxm"]["sglang"] == ["0.5.14"]


def test_collection_meta_partial_in_all_paths_remains_declared(systems_root):
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _write_yaml(
        systems_root,
        "data/h200_sxm/gemm/sglang/0.5.14/collection_meta.yaml",
        {"tables": {"gemm_perf": {"status": "partial"}}},
    )
    supported = get_supported_databases(str(systems_root))
    assert supported["h200_sxm"]["sglang"] == ["0.5.14"]


def test_malformed_reuse_yaml_raises(systems_root):
    data_dir = str(systems_root / "data" / "h200_sxm")
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.12/reuse.yaml", b"reuse: [{table: gemm_perf}]\n")

    with pytest.raises(ValueError, match="missing required key"):
        _declared_versions(data_dir, "sglang")


def test_reuse_yaml_missing_top_level_key_raises(systems_root):
    # 'reuses' (typo) instead of 'reuse': the file's declarations would
    # otherwise be silently dropped (raw.get("reuse") treated as empty and
    # the version undeclared) instead of failing loudly on the schema error.
    data_dir = str(systems_root / "data" / "h200_sxm")
    _write_yaml(systems_root, "data/h200_sxm/gemm/sglang/0.5.12/reuse.yaml", {"reuses": [_REUSE_ENTRY]})

    with pytest.raises(ValueError, match="missing required top-level 'reuse' key"):
        _declared_versions(data_dir, "sglang")


def test_reuse_yaml_non_list_reuse_key_raises(systems_root):
    data_dir = str(systems_root / "data" / "h200_sxm")
    _write_yaml(systems_root, "data/h200_sxm/gemm/sglang/0.5.12/reuse.yaml", {"reuse": "not-a-list"})

    with pytest.raises(ValueError, match="'reuse' must be a list"):
        _declared_versions(data_dir, "sglang")


def test_resolve_op_path_uses_partial_collection_meta_family_dir(systems_root):
    root = str(systems_root / "data/h200_sxm")
    _write(systems_root, "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _write_yaml(
        systems_root,
        "data/h200_sxm/gemm/sglang/0.5.14/collection_meta.yaml",
        {"tables": {"gemm_perf": {"status": "partial"}}},
    )

    assert resolve_op_data_path(root, "sglang", "0.5.14", "gemm_perf.parquet") == str(
        systems_root / "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet"
    )
