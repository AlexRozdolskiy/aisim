# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whole-tree op-latency loading."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aisim_core.data.loaders import LoaderError
from aisim_core.data.op_tree import load_op_latency_tree, op_latency_entries, verify_op_latency_support

from .test_op_publish import _build, tree  # noqa: F401  (fixture reuse)

pytestmark = pytest.mark.unit


@pytest.fixture
def published(tree, tmp_path):  # noqa: F811
    out = tmp_path / "published"
    _build(tree, out)
    return tree, out


def test_load_reproduces_packaged_rows_and_lookup_files(published, tmp_path):
    systems, out = published
    loaded = load_op_latency_tree(out, tmp_path / "root", packaged_systems=None)
    assert loaded.entries == 2 and set(loaded.lookup_files) == {
        "perf_data_reuse_manifest.yaml",
        "query_versions.yaml",
    }
    for name in loaded.lookup_files:
        assert (loaded.root / name).read_bytes() == (systems / name).read_bytes()


def test_load_copies_packaged_specs_but_never_packaged_tables(published, tmp_path):
    systems, out = published
    (systems / "h200_sxm.yaml").write_text("gpu: {}\nnode: {}\n")
    loaded = load_op_latency_tree(out, tmp_path / "root", packaged_systems=systems)
    assert (loaded.root / "h200_sxm.yaml").is_file()
    assert (loaded.root / "perf_data_reuse_manifest.yaml").read_bytes() == (
        systems / "perf_data_reuse_manifest.yaml"
    ).read_bytes()


def test_selection_filters(published):
    _, out = published
    assert len(op_latency_entries(out)) == 2
    assert op_latency_entries(out, hardware=["l4"]) == []
    assert len(op_latency_entries(out, framework=["vllm"], hardware=["h200_sxm"])) == 2


def test_tampered_tree_is_rejected_and_leaves_no_root(published, tmp_path):
    _, out = published
    table = next((out / "data/op-latency/h200_sxm/gemm/vllm/1.0").glob("*.parquet"))
    pq.write_table(pa.table({"b": [1]}), table)
    with pytest.raises(ValueError, match="mismatch"):
        load_op_latency_tree(out, tmp_path / "root", packaged_systems=None)
    assert not (tmp_path / "root").exists()


def test_existing_destination_and_empty_selection_are_refused(published, tmp_path):
    _, out = published
    (tmp_path / "root").mkdir()
    with pytest.raises(FileExistsError):
        load_op_latency_tree(out, tmp_path / "root")
    with pytest.raises(LoaderError, match="no op-latency entries"):
        load_op_latency_tree(out, tmp_path / "other", hardware=["l4"])
    assert not (tmp_path / "other").exists()


@pytest.mark.parametrize("missing", ["query_versions", "perf_data_reuse_manifest", "both"])
def test_indexed_policy_must_pin_both_lookups_before_loading(published, tmp_path, missing):
    from .test_ensure_op_latency import _write_op_index

    _, out = published
    index = json.loads((out / "catalog/op-latency.json").read_bytes())
    index["support"] = [a for a in index["support"] if missing != "both" and missing not in a["path"]]
    _write_op_index(out, index)
    with pytest.raises(LoaderError, match="required lookup support"):
        verify_op_latency_support(out)
    with pytest.raises(LoaderError, match="required lookup support"):
        load_op_latency_tree(out, tmp_path / "root", packaged_systems=None)
    assert not (tmp_path / "root").exists()


def test_legacy_local_layout_explicitly_omits_the_support_field(published, tmp_path):
    from .test_ensure_op_latency import _write_op_index

    _, out = published
    index = json.loads((out / "catalog/op-latency.json").read_bytes())
    del index["support"]
    _write_op_index(out, index)
    loaded = load_op_latency_tree(out, tmp_path / "root", packaged_systems=None)
    assert set(loaded.lookup_files) == {"query_versions.yaml", "perf_data_reuse_manifest.yaml"}


def _support_declaration(root, change):
    dataset_path = root / "catalog/dataset.json"
    dataset = json.loads(dataset_path.read_bytes())
    reference = dataset["categories"]["op-latency"]["index"]
    path = root / reference["path"]
    index = json.loads(path.read_bytes())
    change(index)
    path.write_text(json.dumps(index))
    reference.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
    dataset_path.write_text(json.dumps(dataset))


@pytest.mark.parametrize("complete", [None, False, True])
@pytest.mark.parametrize("dimension,degree", [("moe_tp", 1), ("tp", 1), ("tp", 2)])
def test_profile_rejects_explicit_tp_conflicts_before_normalization(published, complete, dimension, degree):
    from aisim_core.data import Identity

    _, out = published
    identity = op_latency_entries(out)[0].identity.model_dump()
    dims = {"tp": 4, "moe_tp": 4}
    dims[dimension] = degree
    identity.update(
        effective_settings={"operator_profile": "dsv41", "tp_size": 4},
        parallelism={"aggregated": dims},
        parallelism_complete=complete,
    )
    with pytest.raises(ValueError, match="profile identity"):
        Identity.model_validate(identity)
    # Other categories keep their versioned identity hash and normal degree-one normalization.
    identity["effective_settings"] = {}
    normalized = Identity.model_validate(identity)
    assert normalized.parallelism["aggregated"] == {name: value for name, value in dims.items() if value != 1}


@pytest.mark.parametrize(
    "change",
    [
        "valid",
        "swap_profiles",
        "wrong_tp",
        "wrong_system",
        "wrong_sidecar",
        "missing_identity",
        "unknown_profile",
        "unsupported_tp",
        "missing_version",
        "non_string_version",
        "complete_missing_degree",
    ],
)
def test_profile_destinations_must_match_identity_even_with_valid_digests(published, tmp_path, change):
    from copy import deepcopy

    from aisim_core.data import Identity, configuration_id

    _, out = published

    def publish_profiles(index):
        template = next(e for e in index["entries"] if e["identity"]["operation_family"] == "gemm")
        index["entries"] = []
        for profile, other in (("full", "decoder_bounded"), ("decoder_bounded", "full")):
            entry = deepcopy(template)
            ref = entry["manifest"]
            manifest = json.loads((out / ref["path"]).read_bytes())
            identity = manifest["identity"]
            identity["framework_version"] = f"1.0-dsv41-tp4-{profile.replace('_', '-')}"
            identity["effective_settings"] = {
                "operator_profile": "dsv41",
                "execution_profile": profile,
                "tp_size": 4,
                "runtime_version": "1.0",
            }
            if change == "missing_identity":
                del identity["effective_settings"]["operator_profile"]
            if change == "unknown_profile":
                identity["effective_settings"]["execution_profile"] = "unknown"
            if change == "unsupported_tp":
                identity["effective_settings"]["tp_size"] = 8
            if change == "missing_version":
                del identity["effective_settings"]["runtime_version"]
            if change == "non_string_version":
                identity["effective_settings"]["runtime_version"] = 123
            if change == "complete_missing_degree":
                identity["parallelism_complete"] = True
                identity["parallelism"] = {"aggregated": {"tp": 4}}
            entry["identity"] = identity
            entry["configuration_id"] = manifest["configuration_id"] = configuration_id(
                "op-latency", entry["purpose"], Identity.model_validate(identity)
            )
            for artifact in manifest["artifacts"]:
                if not (relative := artifact.get("runtime_path")):
                    continue
                target = profile
                if change == "swap_profiles" or (change == "wrong_sidecar" and relative.endswith(".yaml")):
                    target = other
                if change == "wrong_tp":
                    target = f"tp2/{profile}"
                if change == "wrong_system":
                    relative = relative.replace("h200_sxm", "b300_sxm")
                artifact["runtime_path"] = f"op-profiles/dsv41/{target}/{relative}"
            ref["path"] = f"{profile}.json"
            path = out / ref["path"]
            path.write_text(json.dumps(manifest))
            ref.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
            index["entries"].append(entry)

    _support_declaration(out, publish_profiles)
    if change == "valid":
        result = load_op_latency_tree(out, tmp_path / "root", packaged_systems=None)
        assert len(result.profile_sha256) == 4
        return
    with pytest.raises(LoaderError, match="profile identity"):
        load_op_latency_tree(out, tmp_path / "root", packaged_systems=None)
    assert not (tmp_path / "root").exists()


def _isolate_profile(published, *, conflicting_spec=False):
    systems, out = published
    profile = "example/tp2/full"
    spec = systems / "profiles" / profile / "h200_sxm.yaml"
    spec.parent.mkdir(parents=True)
    spec.write_text("data_dir: data/h200_sxm\n")
    (systems / spec.name).write_text("data_dir: different\n")

    def isolate(index):
        for entry in index["entries"]:
            ref = entry["manifest"]
            path = out / ref["path"]
            manifest = json.loads(path.read_bytes())
            for artifact in manifest["artifacts"]:
                if runtime_path := artifact.get("runtime_path"):
                    if conflicting_spec and runtime_path.endswith("/collection_meta.yaml"):
                        runtime_path = spec.name
                    artifact["runtime_path"] = f"op-profiles/{profile}/{runtime_path}"
            path.write_text(json.dumps(manifest))
            ref.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)

    _support_declaration(out, isolate)
    return profile, spec


def test_default_cache_records_manifest_paths_and_hashes_for_isolated_profiles(published, tmp_path, monkeypatch):
    from pathlib import Path

    from aisim_core.data import default_systems
    from aisim_core.data.op_tree import read_entry_manifest

    _, out = published
    _isolate_profile(published)
    monkeypatch.setenv(default_systems.LOCAL_ENV, str(out))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    root = Path(default_systems.default_systems_path())
    hashes = json.loads((root / default_systems.MARKER).read_bytes())["profile_sha256"]
    expected = {
        artifact.runtime_path: artifact.sha256
        for entry in op_latency_entries(out)
        for artifact in read_entry_manifest(out, entry).artifacts
        if artifact.runtime_path
    }
    assert hashes == expected
    prefix = "op-profiles/example/tp2/full/data/h200_sxm/gemm/vllm/1.0/"
    for name in ("gemm_perf.parquet", "collection_meta.yaml"):
        assert hashes[prefix + name] == hashlib.sha256((root / prefix / name).read_bytes()).hexdigest()


def test_dataset_cannot_overwrite_packaged_profile_spec(published, tmp_path):
    systems, out = published
    _isolate_profile(published, conflicting_spec=True)
    with pytest.raises(LoaderError, match="conflicts with packaged profile spec"):
        load_op_latency_tree(out, tmp_path / "root", packaged_systems=systems)
    assert not (tmp_path / "root").exists()


def test_isolated_profile_gets_its_own_hardware_spec_and_rechecks_it(published, tmp_path):
    from aisim_core.data.op_tree import composed_root_matches, read_entry_manifest

    systems, out = published
    profile, spec = _isolate_profile(published)
    result = load_op_latency_tree(out, tmp_path / "root", packaged_systems=systems)
    isolated = result.root / "op-profiles" / profile
    assert (isolated / spec.name).read_bytes() == spec.read_bytes()
    assert (result.root / spec.name).read_bytes() == (systems / spec.name).read_bytes()
    assert not (result.root / "data").exists()
    manifests = [read_entry_manifest(out, e) for e in op_latency_entries(out)]
    assert composed_root_matches(result.root, out, manifests, systems)
    (isolated / spec.name).write_text("changed")
    assert not composed_root_matches(result.root, out, manifests, systems)


@pytest.mark.parametrize("name", ["perf_data_reuse_manifest", "query_versions"])
@pytest.mark.parametrize("declaration", ["empty", "partial"])
def test_declared_support_rejects_unpinned_lookups_in_validation_and_materialization(
    published, tmp_path, name, declaration
):
    from aisim_core.data.ensure import MissingDataError, _load_op_latency
    from aisim_core.data.fetch import Cache, Selection

    _, root = published
    relative = f"data/op-latency/{name}.parquet"

    def unpin(index):
        index["support"] = [] if declaration == "empty" else [a for a in index["support"] if a["path"] != relative]

    _support_declaration(root, unpin)
    with pytest.raises(LoaderError, match="required lookup support"):
        verify_op_latency_support(root)
    with pytest.raises(LoaderError, match="required lookup support"):
        load_op_latency_tree(root, tmp_path / "untrusted", packaged_systems=None)
    assert not (tmp_path / "untrusted").exists()
    with pytest.raises(MissingDataError, match="required lookup support"):
        _load_op_latency(
            root,
            op_latency_entries(root),
            {},
            Cache(tmp_path / "cache"),
            "local",
            Selection(category="op-latency"),
            str(root),
        )


def test_legacy_index_without_support_keeps_local_lookup_compatibility(published, tmp_path):
    systems, root = published
    _support_declaration(root, lambda index: index.pop("support"))
    verify_op_latency_support(root)
    loaded = load_op_latency_tree(root, tmp_path / "legacy", packaged_systems=None)
    for name in loaded.lookup_files:
        assert (loaded.root / name).read_bytes() == (systems / name).read_bytes()


@pytest.mark.parametrize("name", ["perf_data_reuse_manifest", "query_versions"])
def test_pinned_lookup_digest_is_still_required(published, tmp_path, name):
    _, root = published
    path = root / f"data/op-latency/{name}.parquet"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify_op_latency_support(root)
    with pytest.raises(ValueError, match="integrity mismatch"):
        load_op_latency_tree(root, tmp_path / "tampered", packaged_systems=None)
    assert not (tmp_path / "tampered").exists()
