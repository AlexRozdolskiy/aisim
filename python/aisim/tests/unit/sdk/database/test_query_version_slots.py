# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Queryable-version slots (systems/query_versions.yaml).

Each (system, framework) exposes at most three queryable versions:
authored current/previous plus a fleet-derived next (highest data-backed
version newer than current, or current itself when nothing newer has data;
override systems are frozen baselines with no next). The literal aliases
current/previous/next resolve anywhere a version is requested; anything else
fails loudly unless the caller (a test fixture pinning data coordinates)
passes allow_unlisted_version=True. Absent slots file = gate off
(synthetic/external trees unchanged).
"""

import os

import pytest
import yaml

from aisim_core.sdk import perf_database as pdb

pytestmark = pytest.mark.unit

_DOC = {
    "schema_version": 1,
    "defaults": {
        "trtllm": {"current": "1.3.0rc20", "previous": "1.2.0rc5"},
        "sglang": {"current": "0.5.14"},
    },
    "overrides": {
        "a100_sxm": {"trtllm": {"current": "1.0.0"}},
    },
}


def _touch_data(root, system, family, backend, version, table="gemm_perf.parquet"):
    d = root / "data" / system / family / backend / version
    os.makedirs(d, exist_ok=True)
    (d / table).write_bytes(b"")


@pytest.fixture
def systems_root(tmp_path):
    root = tmp_path / "systems"
    root.mkdir()
    for system in ("h200_sxm", "a100_sxm"):
        (root / f"{system}.yaml").write_text(f"data_dir: data/{system}\n")
    (root / "query_versions.yaml").write_text(yaml.dump(_DOC))
    # current + previous data on h200; a development drop at a newer version
    _touch_data(root, "h200_sxm", "gemm", "trtllm", "1.3.0rc20")
    _touch_data(root, "h200_sxm", "gemm", "trtllm", "1.2.0rc5")
    _touch_data(root, "h200_sxm", "moe", "trtllm", "1.3.0rc23", table="moe_perf.parquet")
    # a marker-only newer dir must NOT count as next
    d = root / "data" / "h200_sxm" / "mla" / "trtllm" / "1.4.0rc1"
    os.makedirs(d, exist_ok=True)
    (d / "reuse.yaml").write_text("schema_version: 1\nreuse: []\n")
    # a100 is an override baseline
    _touch_data(root, "a100_sxm", "gemm", "trtllm", "1.0.0")
    pdb._load_query_slots_doc.cache_clear()
    pdb._derive_fleet_next.cache_clear()
    yield str(root)
    pdb._load_query_slots_doc.cache_clear()
    pdb._derive_fleet_next.cache_clear()


def test_slots_resolution_and_fleet_dev(systems_root):
    slots = pdb.get_version_slots("h200_sxm", "trtllm", systems_root)
    assert slots == {"current": "1.3.0rc20", "previous": "1.2.0rc5", "next": "1.3.0rc23"}


def test_marker_only_dirs_do_not_qualify_as_dev(systems_root):
    slots = pdb.get_version_slots("h200_sxm", "trtllm", systems_root)
    assert slots["next"] != "1.4.0rc1"


def test_override_baseline_has_no_dev(systems_root):
    assert pdb.get_version_slots("a100_sxm", "trtllm", systems_root) == {"current": "1.0.0"}


def test_aliases_resolve(systems_root):
    r = pdb.resolve_query_version
    assert r("h200_sxm", "trtllm", "current", systems_root) == "1.3.0rc20"
    assert r("h200_sxm", "trtllm", "previous", systems_root) == "1.2.0rc5"
    assert r("h200_sxm", "trtllm", "next", systems_root) == "1.3.0rc23"


def test_slot_values_pass_and_unlisted_raise(systems_root):
    assert pdb.resolve_query_version("h200_sxm", "trtllm", "1.3.0rc20", systems_root) == "1.3.0rc20"
    with pytest.raises(ValueError, match="is not a queryable version"):
        pdb.resolve_query_version("h200_sxm", "trtllm", "1.3.0rc10", systems_root)
    assert (
        pdb.resolve_query_version("h200_sxm", "trtllm", "1.3.0rc10", systems_root, allow_unlisted=True) == "1.3.0rc10"
    )


def test_unlisted_version_error_names_accepted_versions_and_fixes(systems_root, monkeypatch):
    # A user copying a version from a support-matrix row must learn which
    # versions are accepted and how to switch or opt in.
    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    with pytest.raises(pdb.UnlistedQueryVersionError) as excinfo:
        pdb.resolve_query_version("h200_sxm", "trtllm", "1.3.0rc10", systems_root)
    message = str(excinfo.value)
    assert isinstance(excinfo.value, ValueError)
    assert "trtllm version '1.3.0rc10' is not a queryable version on h200_sxm" in message
    accepted = "Accepted versions for h200_sxm/trtllm: current = 1.3.0rc20, previous = 1.2.0rc5, next = 1.3.0rc23"
    assert accepted in message
    assert "`backend_version: current`" in message
    assert "`--backend-version current`" in message
    assert "Support-matrix rows at other versions" in message
    assert "AIC_ALLOW_UNLISTED_VERSIONS=1" in message
    assert "old-style" not in message


def test_unlisted_version_error_lists_only_populated_slots(systems_root, monkeypatch):
    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    with pytest.raises(pdb.UnlistedQueryVersionError, match=r"a100_sxm/trtllm: current = 1\.0\.0\. Fix:"):
        pdb.resolve_query_version("a100_sxm", "trtllm", "1.3.0rc15", systems_root)


def test_missing_alias_raises_with_slots_listed(systems_root):
    with pytest.raises(ValueError, match="has no 'next'"):
        pdb.resolve_query_version("a100_sxm", "trtllm", "next", systems_root)


def test_system_without_data_keeps_gate_off(systems_root):
    # sglang defaults exist but neither system holds sglang data -> gate off,
    # estimate-only style requests pass through.
    assert pdb.get_version_slots("h200_sxm", "sglang", systems_root) is None
    assert pdb.resolve_query_version("h200_sxm", "sglang", "anything", systems_root) == "anything"


def test_absent_slots_file_disables_gate(tmp_path):
    root = tmp_path / "bare"
    root.mkdir()
    (root / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\n")
    pdb._load_query_slots_doc.cache_clear()
    try:
        assert pdb.get_version_slots("h200_sxm", "trtllm", str(root)) is None
        assert pdb.resolve_query_version("h200_sxm", "trtllm", "9.9.9", str(root)) == "9.9.9"
    finally:
        pdb._load_query_slots_doc.cache_clear()


@pytest.mark.parametrize("slot", ["current", "previous"])
@pytest.mark.parametrize("override", [False, True])
def test_snapshot_policy_rejects_unknown_slots(tmp_path, slot, override):
    (tmp_path / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\n")
    entry = {"current": "1.0", slot: "unknown"}
    policy = {"overrides": {"h200_sxm": {"vllm": entry}}} if override else {"defaults": {"vllm": entry}}
    (tmp_path / "query_versions.yaml").write_text(yaml.safe_dump(policy))
    with pytest.raises(ValueError, match=rf"{slot!r}.*reserved identity 'unknown'"):
        pdb.get_version_slots("h200_sxm", "vllm", str(tmp_path), snapshot_backed=True)


def test_snapshot_policy_needs_no_timing_tables(tmp_path):
    (tmp_path / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\n")
    (tmp_path / "query_versions.yaml").write_text("defaults: {vllm: {current: '1.0'}}\n")
    assert pdb.get_version_slots("h200_sxm", "vllm", str(tmp_path), snapshot_backed=True) == {
        "current": "1.0",
        "next": "1.0",
    }
    assert pdb.get_version_slots("h200_sxm", "vllm", str(tmp_path)) is None


@pytest.mark.parametrize("policy", [None, "defaults: {}\n", "defaults: {sglang: {current: '1.0'}}\n"])
def test_alias_without_policy_has_typed_absence(tmp_path, policy):
    if policy is not None:
        (tmp_path / "query_versions.yaml").write_text(policy)
    with pytest.raises(pdb.NoQueryableVersionsError, match="cannot resolve alias 'current'"):
        pdb.resolve_query_version("h200_sxm", "vllm", "current", str(tmp_path))
    assert pdb.resolve_query_version("h200_sxm", "vllm", "1.0", str(tmp_path)) == "1.0"


@pytest.mark.parametrize("policy", ["defaults: [", "[]", "null", "defaults: []", "defaults: {vllm: []}"])
def test_malformed_policy_is_not_absence(tmp_path, policy):
    (tmp_path / "query_versions.yaml").write_text(policy)
    with pytest.raises(ValueError, match="invalid version policy") as excinfo:
        pdb.resolve_query_version("h200_sxm", "vllm", "current", str(tmp_path))
    assert not isinstance(excinfo.value, pdb.NoQueryableVersionsError)


@pytest.mark.parametrize("mode", ["fpm_learned", "fpm_regression"])
@pytest.mark.parametrize("alias", ["current", "previous", "next"])
@pytest.mark.parametrize("policy", [None, "defaults: {}\n", "defaults: {sglang: {current: '1.0'}}\n"])
def test_fitted_missing_alias_has_typed_absence(tmp_path, mode, alias, policy):
    from aisim_core.sdk.version_policy import resolve_estimator_policy_alias

    if policy is not None:
        (tmp_path / "query_versions.yaml").write_text(policy)
    config = {
        "system": "h200_sxm",
        "backend": "vllm",
        "backend_version": alias,
        "estimation_mode": mode,
        "systems_paths": [str(tmp_path)],
    }
    with pytest.raises(pdb.NoQueryableVersionsError, match="cannot resolve engine.backend_version"):
        resolve_estimator_policy_alias(config, "decode")


@pytest.mark.parametrize("mode", ["fpm_learned", "fpm_regression"])
@pytest.mark.parametrize("policy", ["defaults: [", "[]", "null", "defaults: []", "defaults: {vllm: []}"])
def test_fitted_malformed_policy_is_not_absence(tmp_path, mode, policy):
    from aisim_core.sdk.version_policy import resolve_estimator_policy_alias

    (tmp_path / "query_versions.yaml").write_text(policy)
    config = {
        "system": "h200_sxm",
        "backend": "vllm",
        "backend_version": "current",
        "estimation_mode": mode,
        "systems_paths": [str(tmp_path)],
    }
    with pytest.raises(ValueError, match="invalid version policy") as excinfo:
        resolve_estimator_policy_alias(config, "decode")
    assert not isinstance(excinfo.value, pdb.NoQueryableVersionsError)


def test_supported_databases_enumerate_slots(systems_root):
    sup = pdb.get_supported_databases(systems_paths=systems_root)
    assert sup["h200_sxm"]["trtllm"] == ["1.2.0rc5", "1.3.0rc20", "1.3.0rc23"]
    assert sup["a100_sxm"]["trtllm"] == ["1.0.0"]


def test_latest_is_current_not_dev(systems_root):
    assert pdb.get_latest_database_version("h200_sxm", "trtllm", systems_paths=systems_root) == "1.3.0rc20"


def test_next_resolves_to_current_when_nothing_newer_has_data(systems_root):
    """next is the in-development version; with no data newer than current
    anywhere on the fleet there is nothing in development, so the alias
    resolves to current instead of raising (query_versions.yaml rule)."""
    root = systems_root
    _touch_data(__import__("pathlib").Path(root), "h200_sxm", "gemm", "sglang", "0.5.14")
    pdb._load_query_slots_doc.cache_clear()
    pdb._derive_fleet_next.cache_clear()
    assert pdb.get_version_slots("h200_sxm", "sglang", root) == {"current": "0.5.14", "next": "0.5.14"}
    assert pdb.resolve_query_version("h200_sxm", "sglang", "next", root) == "0.5.14"
    # Override baselines still expose no next.
    assert "next" not in pdb.get_version_slots("a100_sxm", "trtllm", root)


def test_policy_and_fleet_cache_lifetime_is_one_request(systems_root):
    from pathlib import Path

    from aisim_core.data.ensure import data_download_budget

    with data_download_budget():
        first = pdb.get_version_slots("h200_sxm", "trtllm", systems_root)
        policy = Path(systems_root) / "query_versions.yaml"
        changed = yaml.safe_load(policy.read_text())
        changed["defaults"]["trtllm"]["current"] = "1.3.0rc22"
        policy.write_text(yaml.safe_dump(changed))
        _touch_data(Path(systems_root), "h200_sxm", "gemm", "trtllm", "1.4.0")
        assert pdb.get_version_slots("h200_sxm", "trtllm", systems_root) == first
    with data_download_budget():
        refreshed = pdb.get_version_slots("h200_sxm", "trtllm", systems_root)
        assert refreshed["current"] == "1.3.0rc22"
        assert refreshed["next"] == "1.4.0"


@pytest.mark.parametrize(
    "policy",
    [
        "defaults: {vllm: {current: '1.0', current: '2.0'}}\n",
        "defaults: {vllm: {current: '1.0'}}\ndefaults: {vllm: {current: '2.0'}}\n",
        "overrides: {h200_sxm: {vllm: {current: '1.0', current: '2.0'}}}\n",
    ],
)
def test_snapshot_policy_rejects_duplicate_keys_without_operation_data(tmp_path, policy):
    (tmp_path / "h200_sxm.yaml").write_text("gpu: {}\nnode: {}\n")
    (tmp_path / "query_versions.yaml").write_text(policy)
    with pytest.raises(ValueError, match="invalid version policy.*duplicate YAML key"):
        pdb.get_version_slots("h200_sxm", "vllm", [str(tmp_path)], snapshot_backed=True)
    (tmp_path / "query_versions.yaml").write_text("defaults: {vllm: {current: '1.0'}}\n")
    assert pdb.get_version_slots("h200_sxm", "vllm", [str(tmp_path)], snapshot_backed=True)["current"] == "1.0"


def test_snapshot_hardware_does_not_supply_policy_or_fleet_measurements(tmp_path):
    policy, hardware = tmp_path / "policy", tmp_path / "hardware"
    policy.mkdir()
    hardware.mkdir()
    (policy / "query_versions.yaml").write_text("defaults: {vllm: {current: '1.0'}}\n")
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: '9.0'}}\n")
    (hardware / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\n")
    _touch_data(hardware, "h200_sxm", "gemm", "vllm", "10.0")
    assert pdb.get_version_slots("h200_sxm", "vllm", [str(policy)], snapshot_backed=True) is None
    assert pdb.get_version_slots(
        "h200_sxm", "vllm", [str(policy)], snapshot_backed=True, hardware_paths=[str(hardware)]
    ) == {"current": "1.0", "next": "1.0"}
    # Ordinary operation timing still needs data in its actual systems roots.
    assert pdb.get_version_slots("h200_sxm", "vllm", [str(policy)], hardware_paths=[str(hardware)]) is None


def test_standalone_discovery_shares_fleet_scan(systems_root, monkeypatch):
    from collections import Counter
    from pathlib import Path

    root = Path(systems_root)
    (root / "h100_sxm.yaml").write_text("data_dir: data/h100_sxm\n")
    _touch_data(root, "h100_sxm", "gemm", "trtllm", "1.3.0rc20")
    scans = Counter()
    scan = pdb._iter_backend_version_dirs

    def count(data_dir, backend):
        scans[data_dir, backend] += 1
        return scan(data_dir, backend)

    monkeypatch.setattr(pdb, "_iter_backend_version_dirs", count)
    supported = pdb.get_supported_databases(systems_paths=systems_root)
    assert supported["h100_sxm"]["trtllm"] == supported["h200_sxm"]["trtllm"]
    assert supported["h200_sxm"]["trtllm"] == ["1.2.0rc5", "1.3.0rc20", "1.3.0rc23"]
    # One enumeration, one presence check, one fleet scan for this system.
    # Additional defaults-governed systems must reuse that fleet result.
    assert scans[str(root / "data/h200_sxm"), "trtllm"] == 3


def test_standalone_database_hits_reuse_fleet_scan(systems_root, monkeypatch):
    scans = []
    scan = pdb._iter_backend_version_dirs
    database = object()
    monkeypatch.setattr(pdb, "PerfDatabase", lambda *args, **kwargs: database)

    def count(data_dir, backend):
        scans.append((data_dir, backend))
        return scan(data_dir, backend)

    monkeypatch.setattr(pdb, "_iter_backend_version_dirs", count)
    assert pdb.get_database("h200_sxm", "trtllm", "current", systems_root) is database
    scans.clear()
    for _ in range(30):
        assert pdb.get_database("h200_sxm", "trtllm", "current", systems_root) is database
    # Normal presence and selected-version checks remain; the fleet is warm.
    assert len(scans) == 60


def test_standalone_version_cache_refreshes_when_sdk_roots_reset(systems_root, monkeypatch):
    from pathlib import Path

    from aisim_core.data.ensure import data_download_budget

    assert pdb.resolve_query_version("h200_sxm", "trtllm", "next", systems_root) == "1.3.0rc23"
    _touch_data(Path(systems_root), "h200_sxm", "gemm", "trtllm", "1.5.0")
    # A fresh prediction bypasses standalone SDK entries without clearing them.
    with data_download_budget():
        assert pdb.resolve_query_version("h200_sxm", "trtllm", "next", systems_root) == "1.5.0"
    assert pdb.resolve_query_version("h200_sxm", "trtllm", "next", systems_root) == "1.3.0rc23"
    monkeypatch.setattr(pdb, "_SYSTEMS_PATHS", pdb._SYSTEMS_PATHS)
    pdb.set_systems_paths(systems_root)
    assert pdb.resolve_query_version("h200_sxm", "trtllm", "next") == "1.5.0"


@pytest.mark.parametrize("plural", [False, True])
@pytest.mark.parametrize("singular_list", [False, True])
def test_estimator_alias_uses_singular_root_without_overriding_plural(
    systems_root, tmp_path, monkeypatch, plural, singular_list
):
    from copy import deepcopy

    from aisim_core.sdk.version_policy import resolve_estimator_policy_alias

    ambient = tmp_path / "ambient"
    ambient.mkdir()
    (ambient / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\n")
    (ambient / "query_versions.yaml").write_text("defaults: {trtllm: {current: '9.0'}}")
    _touch_data(ambient, "h200_sxm", "gemm", "trtllm", "9.0")
    monkeypatch.setattr(pdb, "_SYSTEMS_PATHS", [str(ambient)])
    config = {
        "system": "h200_sxm",
        "backend": "trtllm",
        "backend_version": "current",
        "systems_path": [systems_root] if singular_list else systems_root,
        **({"systems_paths": [str(ambient)]} if plural else {}),
    }
    original = deepcopy(config)
    resolve_estimator_policy_alias(config, "decode")
    assert config == {**original, "backend_version": "9.0" if plural else "1.3.0rc20"}
