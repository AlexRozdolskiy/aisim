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


def test_schema_only_policy_keeps_literal_lookup(systems_root):
    from pathlib import Path

    (Path(systems_root) / "query_versions.yaml").write_text("schema_version: 1\n")
    assert pdb.resolve_query_version("h200_sxm", "trtllm", "1.3.0rc20", systems_root) == "1.3.0rc20"
    with pytest.raises(ValueError, match="no queryable versions"):
        pdb.resolve_query_version("h200_sxm", "trtllm", "current", systems_root)


def test_authored_slots_skip_fleet_discovery(systems_root, monkeypatch):
    def unexpected_scan(*args, **kwargs):
        pytest.fail("authored slot lookup scanned the fleet")

    with monkeypatch.context() as patch:
        patch.setattr(pdb, "_derive_fleet_next", unexpected_scan)
        slots = pdb.get_version_slots("h200_sxm", "trtllm", systems_root, include_next=False)
        assert slots == {"current": "1.3.0rc20", "previous": "1.2.0rc5"}
        # This fixture has an SGLang policy but no SGLang operation data.
        assert pdb.get_version_slots("h200_sxm", "sglang", systems_root, include_next=False) is None
        snapshot = pdb.get_version_slots("h200_sxm", "sglang", systems_root, snapshot_backed=True, include_next=False)
        assert snapshot == {"current": "0.5.14"}

    assert pdb.get_version_slots("h200_sxm", "trtllm", systems_root) == {**slots, "next": "1.3.0rc23"}


def test_policy_cache_detects_same_tick_rewrite(tmp_path, systems_root, monkeypatch):
    policy = tmp_path / "systems/query_versions.yaml"
    policy.write_text("defaults: {trtllm: {current: 1.3.0rc20}}\n")
    # A filesystem clock tick can span two same-length in-place writes.
    revision = pdb._stat_revision(policy.stat())
    monkeypatch.setattr(pdb, "_stat_revision", lambda info: revision)

    def current():
        return pdb.get_version_slots("h200_sxm", "trtllm", systems_root, include_next=False)["current"]

    assert current() == "1.3.0rc20"
    before = pdb._version_policy_revision([systems_root])
    policy.write_text("defaults: {trtllm: {current: 1.3.0rc21}}\n")
    assert current() == "1.3.0rc21"
    assert pdb._version_policy_revision([systems_root]) != before


def test_policy_cache_tracks_opened_symlink_target(tmp_path, systems_root, monkeypatch):
    link = tmp_path / "systems/query_versions.yaml"
    original = link.rename(tmp_path / "original.yaml")
    alternate = tmp_path / "alternate.yaml"
    alternate.write_text("defaults: {trtllm: {current: 1.2.0rc5}}\n")
    link.symlink_to(original)
    discover = pdb._version_policy_revision

    def retarget(roots):
        revision = discover(roots)
        monkeypatch.setattr(pdb, "_version_policy_revision", discover)
        link.unlink()
        link.symlink_to(alternate)
        return revision

    def current():
        return pdb.get_version_slots("h200_sxm", "trtllm", systems_root, snapshot_backed=True, include_next=False)[
            "current"
        ]

    monkeypatch.setattr(pdb, "_version_policy_revision", retarget)
    assert current() == "1.2.0rc5"
    link.unlink()
    link.symlink_to(original)
    assert current() == "1.3.0rc20"


@pytest.mark.parametrize("replace", [False, True])
def test_policy_disappears_after_discovery(tmp_path, systems_root, monkeypatch, replace):
    link = tmp_path / "systems/query_versions.yaml"
    target = link.rename(tmp_path / "target.yaml")
    link.symlink_to(target)

    def publish(path, mode):
        monkeypatch.delattr(pdb, "open")
        target.unlink()
        try:
            return open(path, mode)
        finally:
            if replace:
                target.write_text("defaults: {trtllm: {current: 1.2.0rc5}}\n")

    monkeypatch.setattr(pdb, "open", publish, raising=False)
    if replace:
        assert pdb.resolve_query_version("h200_sxm", "trtllm", "current", systems_root) == "1.2.0rc5"
    else:
        with pytest.raises(pdb.VersionPolicyError, match="cannot resolve version policy"):
            pdb.get_version_slots("h200_sxm", "trtllm", systems_root)


@pytest.mark.parametrize("entry", ["dangling", "directory"])
def test_broken_policy_cannot_select_lower_priority_slots(tmp_path, systems_root, entry):
    first = tmp_path / "first"
    first.mkdir()
    policy = first / "query_versions.yaml"
    roots = [str(first), systems_root]

    def current():
        return pdb.get_version_slots("h200_sxm", "trtllm", roots, snapshot_backed=True)["current"]

    assert current() == "1.3.0rc20"
    if entry == "dangling":
        policy.symlink_to(first / "missing")
    else:
        policy.mkdir()
    with pytest.raises(ValueError, match="query_versions.yaml"):
        current()
    if entry == "dangling":
        (first / "missing").write_text("defaults:\n  trtllm: {current: 1.2.0rc5}\n")
        assert current() == "1.2.0rc5"


@pytest.mark.parametrize(
    "broken",
    [
        "defaults: [",
        "[]",
        "",
        "defaults: []",
        "overrides: {h200_sxm: []}",
        "defaults: {trtllm: {current: []}}",
        "defaults: {trtllm: {current: !!int ''}}",
        "defaults: {trtllm: {current: !!timestamp 0.32.0}}",
    ],
)
def test_invalid_policy_reload_cannot_disable_version_admission(systems_root, monkeypatch, broken):
    from pathlib import Path

    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)

    def unlisted():
        return pdb.resolve_query_version("h200_sxm", "trtllm", "9.9.9", systems_root)

    with pytest.raises(pdb.UnlistedQueryVersionError):
        unlisted()
    policy = Path(systems_root) / "query_versions.yaml"
    valid = policy.read_text()
    policy.write_text(broken)
    with pytest.raises(ValueError, match="invalid version policy .*query_versions.yaml"):
        unlisted()
    policy.write_text(valid)
    with pytest.raises(pdb.UnlistedQueryVersionError):
        unlisted()
    policy.unlink()
    assert unlisted() == "9.9.9"


@pytest.mark.parametrize("override", [False, True])
def test_null_current_cannot_disable_version_admission(systems_root, monkeypatch, override):
    from pathlib import Path

    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    policy = Path(systems_root) / "query_versions.yaml"
    slots = {"current": "1.3.0rc20", "previous": None}
    doc = {"defaults": {"trtllm": slots}}
    policy.write_text(yaml.safe_dump(doc))
    assert pdb.resolve_query_version("h200_sxm", "trtllm", "current", systems_root) == "1.3.0rc20"
    assert "previous" not in pdb.get_version_slots("h200_sxm", "trtllm", systems_root)
    assert pdb.get_version_slots("h200_sxm", "vllm", systems_root) is None

    if override:
        doc["overrides"] = {"h200_sxm": {"trtllm": {"current": None}}}
    else:
        slots["current"] = None
    policy.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="query_versions.yaml.*current.*trtllm"):
        pdb.resolve_query_version("h200_sxm", "trtllm", "9.9.9", systems_root)
    with pytest.raises(ValueError, match="query_versions.yaml.*current.*trtllm"):
        pdb.get_version_slots("h200_sxm", "trtllm", systems_root, snapshot_backed=True)


@pytest.mark.parametrize("section", ["defaults", "overrides"])
def test_policy_reload_rejects_misspelled_section_with_valid_sibling(systems_root, monkeypatch, section):
    from pathlib import Path

    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    policy = Path(systems_root) / "query_versions.yaml"
    assert pdb.resolve_query_version("a100_sxm", "trtllm", "current", systems_root) == "1.0.0"
    with pytest.raises(pdb.UnlistedQueryVersionError):
        pdb.resolve_query_version("h200_sxm", "trtllm", "9.9.9", systems_root)
    doc = yaml.safe_load(policy.read_text())
    doc[section[:-1]] = doc.pop(section)
    policy.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="query_versions.yaml.*unknown version policy fields"):
        pdb.get_version_slots("a100_sxm", "trtllm", systems_root, snapshot_backed=True)
    with pytest.raises(ValueError, match="query_versions.yaml.*unknown version policy fields"):
        pdb.resolve_query_version("h200_sxm", "trtllm", "9.9.9", systems_root)


@pytest.mark.parametrize("requested", ["current", "previous", "1.3.0rc20", "1.2.0rc5"])
def test_authored_release_queries_do_not_cache_fleet_next(systems_root, requested):
    from pathlib import Path

    expected = "1.2.0rc5" if requested in {"previous", "1.2.0rc5"} else "1.3.0rc20"
    assert pdb.resolve_query_version("h200_sxm", "trtllm", requested, systems_root) == expected
    _touch_data(Path(systems_root), "h200_sxm", "gemm", "trtllm", "1.3.0rc24")
    assert pdb.resolve_query_version("h200_sxm", "trtllm", "next", systems_root) == "1.3.0rc24"


def test_policy_reload_refreshes_fleet_next(systems_root):
    from pathlib import Path

    root = Path(systems_root)
    assert pdb.get_version_slots("h200_sxm", "trtllm", systems_root)["next"] == "1.3.0rc23"
    _touch_data(root, "h200_sxm", "gemm", "trtllm", "1.3.0rc24")
    # The updated policy still has the same current version and overrides.
    policy = yaml.safe_load((root / "query_versions.yaml").read_text())
    del policy["defaults"]["trtllm"]["previous"]
    (root / "query_versions.yaml").write_text(yaml.safe_dump(policy))
    assert pdb.get_version_slots("h200_sxm", "trtllm", systems_root)["next"] == "1.3.0rc24"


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


@pytest.mark.parametrize("override", [False, True])
def test_unrelated_null_current_does_not_disable_other_backends(systems_root, override):
    from pathlib import Path

    from aisim_core.data.ensure import _validate_version_policy

    doc = {"defaults": {"trtllm": {"current": "1.3.0rc20"}}}
    entries = doc.setdefault("overrides", {}).setdefault("h200_sxm", {}) if override else doc["defaults"]
    entries["sglang"] = {"current": None}
    _validate_version_policy(doc)
    (Path(systems_root) / "query_versions.yaml").write_text(yaml.safe_dump(doc))
    assert pdb.resolve_query_version("h200_sxm", "trtllm", "current", systems_root) == "1.3.0rc20"
    with pytest.raises(pdb.InvalidVersionPolicyError, match="expected a current slot for sglang"):
        pdb.get_version_slots("h200_sxm", "sglang", systems_root, snapshot_backed=True)
