# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Directory-less `next` load (design §14; review follow-up 2026-08).

`next` is derived fleet-wide across default-governed systems: a development
drop on one system advertises the version on every sibling, whose ops are
served by channel-1 backward fill. A sibling WITHOUT its own directory for
that version must still load — the missing-directory gate applies to raw
versions and the authored current/previous, never to the advertised next.

Two-system regression per the review scenario: alpha carries the dev drop,
beta does not; beta's advertised next must resolve AND load.
"""

import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
from aisim_core.sdk import perf_database as pdb
from tests.unit.data.test_ensure_op_latency import native_dataset  # noqa: F401

pytestmark = pytest.mark.unit

_ALPHA = "h200_sxm"  # real system specs so PerfDatabase can construct
_BETA = "b200_sxm"
_REAL_SYSTEMS = PACKAGED_SYSTEMS_DIR


def _write_gemm(root: Path, system: str, version: str, *, family: str = "gemm") -> None:
    d = root / "data" / system / family / "vllm" / version
    d.mkdir(parents=True, exist_ok=True)
    rows = {
        "framework": ["vllm"] * 2,
        "version": [version] * 2,
        "device": [system] * 2,
        "op_name": ["gemm"] * 2,
        "kernel_source": ["synthetic"] * 2,
        "gemm_dtype": ["bfloat16"] * 2,
        "m": [16, 32],
        "n": [16, 32],
        "k": [16, 32],
        "latency": [0.1, 0.2],
    }
    pq.write_table(pa.table({k: pa.array(v) for k, v in rows.items()}), d / "gemm_perf.parquet")
    # Collector V3 sidecar (§5/§7.4): strict-provenance CI rejects tables
    # without one.
    (d / "collection_meta.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "tables": {"gemm_perf": {"status": "complete"}}})
    )


@pytest.fixture
def systems_root(tmp_path):
    root = tmp_path / "systems"
    root.mkdir()
    for system in (_ALPHA, _BETA):
        shutil.copy(_REAL_SYSTEMS / f"{system}.yaml", root / f"{system}.yaml")
        spec = yaml.safe_load((root / f"{system}.yaml").read_text())
        spec["data_dir"] = f"data/{system}"
        (root / f"{system}.yaml").write_text(yaml.safe_dump(spec))
    (root / "query_versions.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "defaults": {"vllm": {"current": "1.0.0", "previous": None}}})
    )
    # both systems hold current data; only alpha has the 1.1.0 dev drop
    _write_gemm(root, _ALPHA, "1.0.0")
    _write_gemm(root, _ALPHA, "1.1.0")
    _write_gemm(root, _BETA, "1.0.0")
    pdb._load_query_slots_doc.cache_clear()
    pdb._derive_fleet_next.cache_clear()
    yield str(root)
    pdb._load_query_slots_doc.cache_clear()
    pdb._derive_fleet_next.cache_clear()


def test_beta_advertises_the_fleet_next(systems_root):
    assert pdb.get_version_slots(_BETA, "vllm", systems_root) == {"current": "1.0.0", "next": "1.1.0"}


def test_beta_dirless_next_loads_via_backward_fill(systems_root):
    for requested in ("next", "1.1.0"):
        db = pdb.get_database(_BETA, "vllm", requested, systems_paths=systems_root)
        assert db is not None, f"advertised next must load directory-less (requested {requested!r})"
        assert db.version == "1.1.0"


def test_unreadable_observation_does_not_hide_readable_next(systems_root, monkeypatch):
    # Simulate mode-000 access even when the test runs with a privileged uid.
    # The unrelated family must precede the readable measured drop.
    data = Path(systems_root) / "data" / _ALPHA
    private = data / "private"
    (private / "vllm").mkdir(parents=True)
    original = pdb.os.listdir

    def listdir(path):
        if Path(path) == private / "vllm":
            raise PermissionError(str(path))
        entries = original(path)
        return sorted(entries, key=lambda entry: entry != "private") if Path(path) == data else entries

    monkeypatch.setattr(pdb.os, "listdir", listdir)
    for requested in ("next", "1.1.0"):
        database = pdb.get_database(_BETA, "vllm", requested, systems_paths=systems_root)
        assert database is not None and database.version == "1.1.0"


@pytest.mark.parametrize(("literal", "deny_after_observation"), [(False, False), (True, False), (False, True)])
def test_incomplete_fleet_scan_does_not_pin_next(systems_root, monkeypatch, literal, deny_after_observation):
    root = Path(systems_root)
    if literal:
        _write_gemm(root, _ALPHA, "1.2.0")
    else:
        # A hardware-only snapshot can ask for next without any local data.
        shutil.rmtree(root / "data" / _BETA)
    latest = "1.2.0" if literal else "1.1.0"
    hidden = root / f"data/{_ALPHA}/gemm/vllm/{latest}"
    listdir = pdb.os.listdir

    def unavailable(path):
        nonlocal deny_after_observation
        if Path(path) == hidden:
            # Even when observation succeeded, the measurement scan can fail.
            if not deny_after_observation:
                raise PermissionError(str(path))
            deny_after_observation = False
        return listdir(path)

    def next_slot():
        return pdb.get_version_slots(_BETA, "vllm", systems_root, snapshot_backed=True)["next"]

    with monkeypatch.context() as patch:
        patch.setattr(pdb.os, "listdir", unavailable)
        if literal:
            assert pdb.resolve_query_version(_BETA, "vllm", "1.1.0", systems_root) == "1.1.0"
        else:
            assert next_slot() == "1.0.0"

    # Recovery under the same policy revision requires neither a cache reset
    # nor a write to the fleet. A provisional literal was never admitted.
    assert next_slot() == latest
    if literal:
        monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
        with pytest.raises(pdb.UnlistedQueryVersionError):
            pdb.resolve_query_version(_BETA, "vllm", "1.1.0", systems_root)


def test_hardware_refresh_keeps_warm_compiled_timing_consistent(native_dataset):  # noqa: F811
    from aisim_core.sdk import engine, rust_engine_step
    from aisim_core.sdk.backends.factory import get_backend
    from aisim_core.sdk.config import ModelConfig, RuntimeConfig
    from aisim_core.sdk.models import get_model

    _, root, config = native_dataset
    model = get_model(config.model, ModelConfig(tp_size=1, pp_size=1), "vllm")
    runtime = RuntimeConfig(batch_size=1, beam_width=1, isl=128, osl=2, engine_step_backend="rust")

    def load():
        return pdb.get_database_view(
            _ALPHA, "vllm", "1.0", systems_paths=str(root), database_mode="SOL", allow_missing_data=True
        )

    def latency(database):
        result = get_backend("vllm").run_static(model, database, runtime, mode="static", stride=1)
        return sum(result.get_context_latency_dict().values())

    original = load()
    before = latency(original)
    probe = engine._probe_handle_for(original, "SOL")
    path = root / f"{_ALPHA}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["gpu"]["mem_bw"] /= 4
    spec["misc"]["other_mem"] += 1 << 30
    path.write_text(yaml.safe_dump(spec))

    refreshed = load()
    assert refreshed is not original
    assert refreshed.system_spec["misc"]["other_mem"] == original.system_spec["misc"]["other_mem"] + (1 << 30)
    warm = latency(refreshed)
    refreshed_probe = engine._probe_handle_for(refreshed, "SOL")
    rust_engine_step._engine_handle_cache_clear()
    engine._clear_probe_handle_cache()
    cold = latency(refreshed)
    assert warm == cold
    assert warm > before
    assert refreshed_probe is not probe
    assert load() is refreshed
    with pytest.raises(ValueError, match="hardware definition changed"):
        latency(original)


def test_alpha_next_still_loads_from_its_own_directory(systems_root):
    db = pdb.get_database(_ALPHA, "vllm", "next", systems_paths=systems_root)
    assert db is not None and db.version == "1.1.0"


def test_dirless_relaxation_does_not_weaken_the_raw_version_gate(systems_root, monkeypatch):
    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    with pytest.raises(ValueError, match="is not a queryable version"):
        pdb.get_database(_BETA, "vllm", "0.9.0", systems_paths=systems_root)


def test_dirless_relaxation_does_not_cover_authored_slots(systems_root):
    # previous is authored, not derived: absent directory stays a loud miss
    # (here previous is simply unpopulated — the alias-level error).
    with pytest.raises(ValueError, match="has no 'previous'"):
        pdb.get_database(_BETA, "vllm", "previous", systems_paths=systems_root)


@pytest.fixture
def two_roots(tmp_path):
    """Review blocker (2026-08-28): an exact next directory in a LATER root
    must win over a directory-less fallback from an earlier root."""
    base = tmp_path / "base"
    extra = tmp_path / "extra"
    for root in (base, extra):
        root.mkdir()
        shutil.copy(_REAL_SYSTEMS / f"{_BETA}.yaml", root / f"{_BETA}.yaml")
        spec = yaml.safe_load((root / f"{_BETA}.yaml").read_text())
        spec["data_dir"] = f"data/{_BETA}"
        (root / f"{_BETA}.yaml").write_text(yaml.safe_dump(spec))
    (base / "query_versions.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "defaults": {"vllm": {"current": "1.0.0", "previous": None}}})
    )
    _write_gemm(base, _BETA, "1.0.0")
    _write_gemm(extra, _BETA, "1.1.0")  # the exact next collection
    pdb._load_query_slots_doc.cache_clear()
    pdb._derive_fleet_next.cache_clear()
    yield [str(base), str(extra)]
    pdb._load_query_slots_doc.cache_clear()
    pdb._derive_fleet_next.cache_clear()


def test_exact_next_in_later_root_wins_over_dirless(two_roots):
    assert pdb.get_version_slots(_BETA, "vllm", two_roots) == {"current": "1.0.0", "next": "1.1.0"}
    db = pdb.get_database(_BETA, "vllm", "next", systems_paths=two_roots)
    assert db is not None and db.version == "1.1.0"
    assert not getattr(db, "dirless_next_load", False), (
        "exact next data in a later root must not be shadowed by the directory-less fallback"
    )


def test_probe_handle_serves_a_dirless_next_database(systems_root):
    # get_database returned the object as valid; the public model-less handle
    # (table views, ad-hoc op-list evaluation) must accept it too — the probe
    # spec carries the same dir-less tolerance as the model spec builder.
    from aisim_core.sdk.engine import EngineHandle

    db = pdb.get_database(_BETA, "vllm", "next", systems_paths=systems_root)
    assert db is not None and getattr(db, "dirless_next_load", False)
    handle = EngineHandle.for_database(db, systems_path=systems_root)
    assert handle is not None


@pytest.mark.parametrize("eligible_first", [False, True])
def test_dirless_eligibility_does_not_mutate_another_lookup(systems_root, tmp_path, eligible_first):
    from aisim_core.sdk.engine import EngineHandle
    from aisim_core.sdk.errors import PerfDataNotAvailableError

    policy = tmp_path / "policy"
    policy.mkdir()
    (policy / "query_versions.yaml").write_text(yaml.safe_dump({"overrides": {_BETA: {"vllm": {"current": "1.1.0"}}}}))

    def lookup(eligible):
        return pdb.get_database(
            _BETA,
            "vllm",
            "next" if eligible else "current",
            systems_paths=[systems_root] if eligible else [str(policy), systems_root],
            allow_missing_data=True,
            database_mode="HYBRID",
        )

    first = lookup(eligible_first)
    second = lookup(not eligible_first)
    eligible, ineligible = (first, second) if eligible_first else (second, first)
    assert eligible is not ineligible
    assert eligible.dirless_next_load
    assert not getattr(ineligible, "dirless_next_load", False)
    assert EngineHandle.for_database(eligible, systems_path=systems_root) is not None
    with pytest.raises(PerfDataNotAvailableError):
        EngineHandle.for_database(ineligible, systems_path=systems_root)
    assert lookup(True) is eligible
    assert lookup(False) is ineligible


@pytest.mark.parametrize("eligible_first", [False, True])
def test_get_database_keeps_mutable_templates_when_eligibility_changes(systems_root, eligible_first):
    from aisim_core.sdk.common import DatabaseMode

    def lookup():
        return pdb.get_database(
            _BETA,
            "vllm",
            "1.2.0",
            systems_paths=systems_root,
            allow_unlisted_version=True,
            allow_missing_data=True,
        )

    if eligible_first:
        _write_gemm(Path(systems_root), _ALPHA, "1.2.0")
    first = lookup()
    assert bool(getattr(first, "dirless_next_load", False)) is eligible_first
    if eligible_first:
        shutil.rmtree(Path(systems_root) / "data" / _ALPHA / "gemm" / "vllm" / "1.2.0")
    else:
        _write_gemm(Path(systems_root), _ALPHA, "1.2.0")
    pdb._derive_fleet_next.cache_clear()
    second = lookup()
    assert first is not second
    assert bool(getattr(first, "dirless_next_load", False)) is eligible_first
    assert bool(getattr(second, "dirless_next_load", False)) is not eligible_first
    second.set_default_database_mode(DatabaseMode.HYBRID)
    second.set_transfer_policy("off")
    assert lookup() is second
    assert first.get_default_database_mode() == DatabaseMode.SILICON
    assert first.transfer_policy != second.transfer_policy
    view = pdb.get_database_view(
        _BETA,
        "vllm",
        "1.2.0",
        systems_paths=systems_root,
        allow_unlisted_version=True,
        allow_missing_data=True,
    )
    with pytest.raises(RuntimeError, match="immutable"):
        view.set_transfer_policy("off")


def test_hybrid_probe_handle_serves_a_dirless_next_database(systems_root):
    """HYBRID's generic missing-data allowance must not hide the more
    specific advertised-next identity required by the Rust load gate."""
    from aisim_core.sdk.engine import EngineHandle

    db = pdb.get_database_view(
        _BETA,
        "vllm",
        "next",
        systems_paths=systems_root,
        allow_missing_data=True,
        database_mode="HYBRID",
    )
    assert db is not None and getattr(db, "dirless_next_load", False)
    handle = EngineHandle.for_database(db, systems_path=systems_root)
    assert handle is not None


@pytest.mark.parametrize("eligible_first", [False, True])
def test_static_handle_cache_isolates_dirless_eligibility(native_dataset, tmp_path, eligible_first):  # noqa: F811
    from aisim_core.sdk import rust_engine_step
    from aisim_core.sdk.backends.factory import get_backend
    from aisim_core.sdk.config import ModelConfig, RuntimeConfig
    from aisim_core.sdk.errors import PerfDataNotAvailableError
    from aisim_core.sdk.models import get_model

    _, systems, config = native_dataset
    (systems / "query_versions.yaml").write_text("defaults: {vllm: {current: '0.9'}}\n")
    shutil.copy(_REAL_SYSTEMS / f"{_BETA}.yaml", systems)
    _write_gemm(systems, _BETA, "1.1.0")  # Advertise a fleet next absent on H200.
    policy = tmp_path / "frozen"
    policy.mkdir()
    (policy / "query_versions.yaml").write_text(yaml.safe_dump({"overrides": {_ALPHA: {"vllm": {"current": "1.1.0"}}}}))
    eligible = pdb.get_database_view(
        _ALPHA, "vllm", "next", systems_paths=[str(systems)], allow_missing_data=True, database_mode="HYBRID"
    )
    frozen = pdb.get_database_view(
        _ALPHA,
        "vllm",
        "current",
        systems_paths=[str(policy), str(systems)],
        allow_missing_data=True,
        database_mode="HYBRID",
    )
    assert eligible.dirless_next_load and not frozen.dirless_next_load
    model = get_model(config.model, ModelConfig(tp_size=1), "vllm", "1.1.0")
    backend = get_backend("vllm")
    runtime = RuntimeConfig(batch_size=1, isl=4, osl=1)
    rust_engine_step._engine_handle_cache_clear()
    try:
        for allowed in (eligible_first, not eligible_first, eligible_first):
            if allowed:
                summary = backend.run_static(model, eligible, runtime, mode="static_ctx")
                # The local attention row is 7 ms; all other terms are nonnegative.
                assert sum(summary.get_context_latency_dict().values()) >= 7.0
            else:
                with pytest.raises(PerfDataNotAvailableError):
                    backend.run_static(model, frozen, runtime, mode="static_ctx")
    finally:
        rust_engine_step._engine_handle_cache_clear()


def test_advertised_next_marks_a_cached_missing_data_candidate(systems_root):
    """A long-lived process may cache an unlisted missing-data identity before
    a development drop promotes that literal to the advertised next slot."""
    from aisim_core.sdk.engine import EngineHandle

    cached = pdb.get_database(
        _BETA,
        "vllm",
        "1.2.0",
        systems_paths=systems_root,
        allow_missing_data=True,
        database_mode="HYBRID",
        allow_unlisted_version=True,
    )
    assert cached is not None and not getattr(cached, "dirless_next_load", False)

    _write_gemm(Path(systems_root), _ALPHA, "1.2.0")
    pdb._load_query_slots_doc.cache_clear()
    pdb._derive_fleet_next.cache_clear()

    db = pdb.get_database_view(
        _BETA,
        "vllm",
        "next",
        systems_paths=systems_root,
        allow_missing_data=True,
        database_mode="HYBRID",
    )
    assert db is not None and db.version == "1.2.0"
    assert getattr(db, "dirless_next_load", False)
    assert EngineHandle.for_database(db, systems_path=systems_root) is not None


def test_policy_reload_promotes_an_already_configured_view(systems_root):
    from aisim_core.sdk.engine import EngineHandle
    from aisim_core.sdk.errors import PerfDataNotAvailableError

    root = Path(systems_root)
    shutil.rmtree(root / "data" / _BETA / "gemm/vllm/1.0.0")
    _write_gemm(root, _BETA, "0.9.0")
    cached = pdb.get_database_view(
        _BETA,
        "vllm",
        "current",
        systems_paths=systems_root,
        allow_missing_data=True,
        database_mode="HYBRID",
    )
    assert cached is not None and not getattr(cached, "dirless_next_load", False)
    original_policy = (root / "query_versions.yaml").read_text()
    policy = yaml.safe_load(original_policy)
    policy["overrides"] = {_ALPHA: {"vllm": {"current": "1.0.0"}}}
    (root / "query_versions.yaml").write_text(yaml.safe_dump(policy))
    assert pdb.get_version_slots(_BETA, "vllm", systems_root)["next"] == "1.0.0"
    promoted = pdb.get_database_view(
        _BETA,
        "vllm",
        "next",
        systems_paths=systems_root,
        allow_missing_data=True,
        database_mode="HYBRID",
    )
    assert promoted is not None and promoted.dirless_next_load
    assert EngineHandle.for_database(promoted, systems_path=systems_root) is not None
    assert (
        pdb.get_database_view(
            _BETA,
            "vllm",
            "next",
            systems_paths=systems_root,
            allow_missing_data=True,
            database_mode="HYBRID",
        )
        is promoted
    )

    (root / "query_versions.yaml").write_text(original_policy)
    assert pdb.get_version_slots(_BETA, "vllm", systems_root)["next"] == "1.1.0"
    for cold in (False, True):
        if cold:
            pdb.databases_cache.clear()
        restored = pdb.get_database_view(
            _BETA,
            "vllm",
            "current",
            systems_paths=systems_root,
            allow_missing_data=True,
            database_mode="HYBRID",
        )
        assert restored is not None and not getattr(restored, "dirless_next_load", False)
        with pytest.raises(PerfDataNotAvailableError):
            EngineHandle.for_database(restored, systems_path=systems_root)


@pytest.mark.parametrize("admitted", ["0.34.0", "0.32.0"])
@pytest.mark.parametrize("request_alias", [True, False])
def test_dirless_load_keeps_admitted_next(tmp_path, admitted, request_alias):
    root = tmp_path / "systems"
    root.mkdir()
    for system in ("gb300", "h200_sxm"):
        shutil.copy(_REAL_SYSTEMS / f"{system}.yaml", root)
    (root / "query_versions.yaml").write_text("defaults:\n  vllm: {current: 0.32.0}\n")
    # GB300 carries only older data. A fleet without any development drop
    # advertises current as next, which must survive the cache lookup too.
    _write_gemm(root, "gb300", "0.30.0")
    _write_gemm(root, "h200_sxm", admitted)
    paths = [str(root)]
    assert pdb.resolve_query_version("gb300", "vllm", "next", systems_paths=paths) == admitted
    _write_gemm(root, "h200_sxm", "0.36.0")

    db = pdb.get_database("gb300", "vllm", "next" if request_alias else admitted, systems_paths=paths)
    assert db is not None and db.version == admitted and db.dirless_next_load
    pdb._derive_fleet_next.cache_clear()
    assert pdb.resolve_query_version("gb300", "vllm", "next", systems_paths=paths) == "0.36.0"


def test_dirless_probe_does_not_admit_next(systems_root):
    assert pdb.get_database(_BETA, "vllm", "1.1.0", systems_paths=systems_root, allow_unlisted_version=True)
    _write_gemm(Path(systems_root), _ALPHA, "1.2.0")
    assert pdb.get_database(_BETA, "vllm", "next", systems_paths=systems_root).version == "1.2.0"


def test_dirless_warm_next_reuses_admission(systems_root, monkeypatch):
    db = pdb.get_database(_BETA, "vllm", "next", systems_paths=systems_root)
    assert db is not None and db.version == "1.1.0" and db.dirless_next_load
    scan = pdb._scan_fleet_next
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return scan(*args, **kwargs)

    monkeypatch.setattr(pdb, "_scan_fleet_next", counted)
    for _ in range(10):
        assert pdb.get_database(_BETA, "vllm", "next", systems_paths=systems_root) is db
    assert calls == 0


@pytest.mark.parametrize("requested", ["current", "1.0.0"])
def test_exact_later_root_does_not_probe_fleet_next(systems_root, tmp_path, monkeypatch, requested):
    first = tmp_path / "hardware-only"
    first.mkdir()
    shutil.copy(Path(systems_root) / f"{_ALPHA}.yaml", first)
    shutil.copy(Path(systems_root) / "query_versions.yaml", first)
    roots = [str(first), systems_root]

    def unexpected_scan(*args, **kwargs):
        pytest.fail("exact data in a later root must not scan or admit fleet next")

    with monkeypatch.context() as patch:
        patch.setattr(pdb, "_scan_fleet_next", unexpected_scan)
        database = pdb.get_database(_ALPHA, "vllm", requested, systems_paths=roots)
        assert database is not None and database.version == "1.0.0"
        for _ in range(15):
            assert pdb.get_database(_ALPHA, "vllm", requested, systems_paths=roots) is database
    # Discovery remains unpinned too: a later explicit next sees a new drop.
    _write_gemm(Path(systems_root), _ALPHA, "1.2.0")
    assert pdb.resolve_query_version(_ALPHA, "vllm", "next", systems_paths=roots) == "1.2.0"


def test_missing_previous_estimate_does_not_scan_fleet(systems_root, monkeypatch):
    policy = Path(systems_root) / "query_versions.yaml"
    policy.write_text("defaults: {vllm: {current: 1.0.0, previous: 0.9.0}}\n")

    def unexpected_scan(*args, **kwargs):
        pytest.fail("a release older than current cannot be NEXT")

    monkeypatch.setattr(pdb, "_scan_fleet_next", unexpected_scan)
    for _ in range(30):
        db = pdb.get_database(_BETA, "vllm", "previous", systems_paths=systems_root, allow_missing_data=True)
        assert db.version == "0.9.0"
        assert not getattr(db, "dirless_next_load", False)


@pytest.mark.parametrize("spelling", ["current", "1.0.0"])
def test_missing_current_estimate_reuses_only_live_newer_data(systems_root, monkeypatch, spelling):
    root = Path(systems_root)
    shutil.rmtree(root / "data" / _BETA / "gemm/vllm/1.0.0")
    _write_gemm(root, _BETA, "0.9.0")
    scan = pdb._scan_fleet_next
    scans = 0

    def counted(*args, **kwargs):
        nonlocal scans
        scans += 1
        return scan(*args, **kwargs)

    def lookup():
        return pdb.get_database(_BETA, "vllm", spelling, systems_paths=systems_root, allow_missing_data=True)

    monkeypatch.setattr(pdb, "_scan_fleet_next", counted)
    estimate = lookup()
    assert not getattr(estimate, "dirless_next_load", False)
    for _ in range(30):
        assert lookup() is estimate
    assert scans == 1

    pdb.restore_systems_paths(pdb.explicit_systems_paths())
    assert lookup() is estimate
    assert scans == 2

    # A metadata-only version cannot keep current from becoming next.
    (root / "data" / _ALPHA / "gemm/vllm/1.1.0/gemm_perf.parquet").unlink()
    assert lookup().dirless_next_load
    _write_gemm(root, _ALPHA, "1.1.0")
    assert lookup() is estimate
    assert scans == 3
    # The estimate-only lookup did not pin 1.1.0 on the caller's behalf.
    _write_gemm(root, _ALPHA, "1.2.0")
    assert pdb.get_database(_BETA, "vllm", "next", systems_paths=systems_root).version == "1.2.0"


@pytest.mark.parametrize("change", ["system", "policy"])
def test_missing_current_estimate_rechecks_source(systems_root, change):
    root = Path(systems_root)
    shutil.rmtree(root / "data" / _BETA / "gemm/vllm/1.0.0")
    _write_gemm(root, _BETA, "0.9.0")

    def lookup():
        return pdb.get_database(_BETA, "vllm", "current", systems_paths=systems_root, allow_missing_data=True)

    assert not getattr(lookup(), "dirless_next_load", False)
    # Keep the measured file in place but remove its contribution to the fleet.
    if change == "system":
        (root / f"{_ALPHA}.yaml").write_text("data_dir: elsewhere\n")
    else:
        policy = root / "query_versions.yaml"
        doc = yaml.safe_load(policy.read_text())
        doc["overrides"] = {_ALPHA: {"vllm": {"current": "1.0.0"}}}
        policy.write_text(yaml.safe_dump(doc))
    assert lookup().dirless_next_load


@pytest.mark.parametrize("first_request", ["next", "1.1.0"])
def test_literal_next_admission_survives_discovery_eviction(systems_root, first_request):
    db = pdb.get_database(_BETA, "vllm", first_request, systems_paths=systems_root)
    _write_gemm(Path(systems_root), _ALPHA, "1.2.0")
    policy = pdb._version_policy_revision([systems_root])
    # Fill the discovery working set with independent policy identities.
    for index in range(256):
        pdb._derive_fleet_next((), f"backend-{index}", "1.0.0", policy=policy)
    assert pdb.get_database(_BETA, "vllm", "1.1.0", systems_paths=systems_root) is db
    expected_next = "1.1.0" if first_request == "next" else "1.2.0"
    assert pdb.get_database(_BETA, "vllm", "next", systems_paths=systems_root).version == expected_next
    assert pdb.get_database(_BETA, "vllm", "1.1.0", systems_paths=systems_root) is db


@pytest.mark.parametrize(
    "addition",
    ["version", "family", "system", "measurement", "symlink", "family_symlink", "backend_symlink", "version_symlink"],
)
def test_current_as_next_negative_probe_is_fresh(systems_root, monkeypatch, addition):
    root = Path(systems_root)
    shutil.rmtree(root / f"data/{_ALPHA}/gemm/vllm/1.1.0")
    shutil.rmtree(root / f"data/{_BETA}/gemm/vllm/1.0.0")
    _write_gemm(root, _BETA, "0.9.0")
    if addition == "measurement":
        marker = root / f"data/{_ALPHA}/gemm/vllm/1.1.0"
        marker.mkdir()
        (marker / "collection_meta.yaml").write_text("schema_version: 1\n")
    target = root.parent / "external/gemm_perf.parquet"
    if addition == "symlink":
        target.parent.mkdir()
        marker = root / f"data/{_ALPHA}/gemm/vllm/1.1.0"
        marker.mkdir()
        (marker / "gemm_perf.parquet").symlink_to(target)
    elif addition.endswith("_symlink"):
        # The target's publication does not change any directory in the root.
        link = root / f"data/{_ALPHA}/gemm"
        if addition == "backend_symlink":
            link /= "vllm"
        elif addition == "version_symlink":
            link /= "vllm/1.1.0"
        if link.exists():
            shutil.rmtree(link)
        target = root.parent / "external-directory"
        link.symlink_to(target, target_is_directory=True)
    actual = pdb._scan_fleet_next
    scans = []

    def scan(*args, **kwargs):
        scans.append(1)
        return actual(*args, **kwargs)

    monkeypatch.setattr(pdb, "_scan_fleet_next", scan)
    db = pdb.get_database(_BETA, "vllm", "current", systems_paths=systems_root)
    assert db.dirless_next_load
    _settle_directory_timestamps(monkeypatch)
    # Complete the last directory check for the tick in which we created the fixture.
    pdb.get_database(_BETA, "vllm", "current", systems_paths=systems_root)
    listdir = pdb.os.listdir
    fleet_reads = []
    data_dir = root / "data"

    def count_directory_reads(path):
        if Path(path).is_relative_to(data_dir / _ALPHA):
            fleet_reads.append(path)
        return listdir(path)

    monkeypatch.setattr(pdb.os, "listdir", count_directory_reads)
    for _ in range(50):
        assert pdb.get_database(_BETA, "vllm", "current", systems_paths=systems_root) is db
    assert len(scans) == 1
    assert not fleet_reads  # Warm misses must not enumerate unrelated fleet directories.
    if addition == "symlink":
        # Publish the external target without modifying its link or directory.
        target.write_bytes((root / f"data/{_ALPHA}/gemm/vllm/1.0.0/gemm_perf.parquet").read_bytes())
    elif addition.endswith("_symlink"):
        target.mkdir()
        _write_gemm(root, _ALPHA, "1.1.0")
    elif addition == "system":
        shutil.copy(root / f"{_ALPHA}.yaml", root / "new-system.yaml")
        spec = yaml.safe_load((root / "new-system.yaml").read_text())
        spec["data_dir"] = "data/new-system"
        (root / "new-system.yaml").write_text(yaml.safe_dump(spec))
        _write_gemm(root, "new-system", "1.1.0")
    else:
        # A new sibling does not modify the existing family's directories.
        _write_gemm(root, _ALPHA, "1.1.0", family="new-family" if addition == "family" else "gemm")
    # The newly added measurement invalidates the negative probe immediately.
    estimate = pdb.get_database(_BETA, "vllm", "current", systems_paths=systems_root, allow_missing_data=True)
    assert not estimate.dirless_next_load
    assert len(scans) == 2
    # The negative probe never admitted current on behalf of explicit next.
    newer = pdb.get_database(_BETA, "vllm", "next", systems_paths=systems_root)
    assert newer.version == "1.1.0"
    assert len(scans) == 3


@pytest.mark.parametrize("slot", ["current", "previous"])
@pytest.mark.parametrize("alias", ["current", "previous", "next", "0.32.0"])
def test_authored_slots_require_literal_versions(systems_root, alias, slot):
    slots = {"current": "1.0.0", "previous": None, slot: alias}
    (Path(systems_root) / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": {"vllm": slots}}))
    if alias == "0.32.0":
        assert pdb.get_version_slots(_BETA, "vllm", systems_root)[slot] == alias
    else:
        with pytest.raises(pdb.InvalidVersionPolicyError):
            pdb.get_version_slots(_BETA, "vllm", systems_root)


@pytest.mark.parametrize("measured_first", [False, True])
@pytest.mark.parametrize("coarse", [False, True])
def test_fleet_probe_detects_hardware_data_root_change(systems_root, monkeypatch, measured_first, coarse):
    import os

    root = Path(systems_root)
    alpha, beta = root / f"{_ALPHA}.yaml", root / f"{_BETA}.yaml"

    def point(path, suffix):
        spec = yaml.safe_load(path.read_text())
        spec["data_dir"] = f"data/{suffix}"
        path.write_text(yaml.safe_dump(spec))

    _write_gemm(root, "a", "1.0.0")
    _write_gemm(root, "b", "1.1.0")
    _write_gemm(root, "c", "0.9.0")
    point(beta, "c")
    point(alpha, "b" if measured_first else "a")
    if coarse:
        # Emulate a filesystem whose timestamps cannot distinguish one
        # same-inode, same-size hardware YAML rewrite within a clock tick.
        ident = alpha.stat()

        def coarse_lookup(original):
            def lookup(*args, **kwargs):
                info = original(*args, **kwargs)
                if (info.st_dev, info.st_ino, info.st_size) == (ident.st_dev, ident.st_ino, ident.st_size):
                    return ident
                return info

            return lookup

        monkeypatch.setattr(os, "stat", coarse_lookup(os.stat))
        monkeypatch.setattr(os, "fstat", coarse_lookup(os.fstat))

    def eligible(paths=systems_root):
        db = pdb.get_database(_BETA, "vllm", "current", systems_paths=paths, allow_missing_data=True)
        return bool(getattr(db, "dirless_next_load", False))

    before = eligible()
    point(alpha, "a" if measured_first else "b")
    if not coarse:
        stat = alpha.stat()
        os.utime(alpha, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    warm = eligible()
    cold = eligible(str(shutil.copytree(root, root.parent / "cold")))
    assert before is not measured_first and cold is measured_first
    assert warm == cold, (before, warm, cold)


def test_hardware_data_directory_refreshes_operation_support(systems_root):
    from aisim_core.sdk import engine
    from aisim_core.sdk.common import GEMMQuantMode
    from aisim_core.sdk.engine_table_view import fetch_table_view

    root = Path(systems_root)
    path = root / f"{_BETA}.yaml"
    original = pdb.get_database_view(_BETA, "vllm", "current", systems_paths=systems_root)
    assert original.supported_quant_mode["gemm"] == ["bfloat16"]
    spec = yaml.safe_load(path.read_text())
    alternate = root / "fp8-data/gemm/vllm/1.0.0"
    alternate.mkdir(parents=True)
    source = root / f"data/{_BETA}/gemm/vllm/1.0.0"
    table = pq.read_table(source / "gemm_perf.parquet").to_pydict()
    table["gemm_dtype"] = ["fp8"] * len(table["gemm_dtype"])
    pq.write_table(pa.table(table), alternate / "gemm_perf.parquet")
    shutil.copy(source / "collection_meta.yaml", alternate)
    spec["data_dir"] = "fp8-data"
    path.write_text(yaml.safe_dump(spec))
    refreshed = pdb.get_database_view(_BETA, "vllm", "current", systems_paths=systems_root)
    assert refreshed is not original
    assert set(fetch_table_view(refreshed, "_gemm_data")) == {GEMMQuantMode.fp8}
    assert refreshed.supported_quant_mode["gemm"] == ["fp8"]
    # The retained view still owns its original hardware and BF16 table.
    assert original.supported_quant_mode["gemm"] == ["bfloat16"]
    assert pdb.get_database_view(_BETA, "vllm", "current", systems_paths=systems_root) is refreshed
    assert set(fetch_table_view(original, "_gemm_data")) == {GEMMQuantMode.bfloat16}
    engine._clear_probe_handle_cache()
    with pytest.raises(ValueError, match="hardware definition changed"):
        fetch_table_view(original, "_gemm_data")
    with pytest.raises(ValueError, match="hardware definition changed"):
        engine.EngineHandle.for_database(original, systems_path=systems_root)
    assert set(fetch_table_view(refreshed, "_gemm_data")) == {GEMMQuantMode.fp8}

    # An equivalent YAML rewrite must still allow the caller to obtain a fresh view.
    path.write_text("# rewritten hardware file\n" + path.read_text())
    fresh = pdb.get_database_view(_BETA, "vllm", "current", systems_paths=systems_root)
    engine._clear_probe_handle_cache()
    assert set(fetch_table_view(fresh, "_gemm_data")) == {GEMMQuantMode.fp8}


def test_warm_negative_probe_directory_reads_do_not_scale_with_fleet(systems_root, monkeypatch):
    root = Path(systems_root)
    shutil.rmtree(root / f"data/{_ALPHA}/gemm/vllm/1.1.0")
    shutil.rmtree(root / f"data/{_BETA}/gemm/vllm/1.0.0")
    _write_gemm(root, _BETA, "0.9.0")
    spec = yaml.safe_load((root / f"{_ALPHA}.yaml").read_text())
    for system in range(25):
        spec["data_dir"] = f"data/fleet-{system}"
        (root / f"fleet-{system}.yaml").write_text(yaml.safe_dump(spec))
        for family in range(25):
            (root / spec["data_dir"] / f"family-{family}/vllm/1.0.0").mkdir(parents=True)
    database = pdb.get_database(_BETA, "vllm", "current", systems_paths=systems_root)
    assert database.dirless_next_load
    _settle_directory_timestamps(monkeypatch)
    # Complete the last directory check for the tick in which we created the fixture.
    pdb.get_database(_BETA, "vllm", "current", systems_paths=systems_root)
    listdir = pdb.os.listdir
    fleet_reads = []

    def counted(path):
        if any(part.startswith("fleet-") for part in Path(path).parts):
            fleet_reads.append(path)
        return listdir(path)

    monkeypatch.setattr(pdb.os, "listdir", counted)
    for _ in range(50):
        assert pdb.get_database(_BETA, "vllm", "current", systems_paths=systems_root) is database
    assert not fleet_reads


@pytest.mark.parametrize("delayed", [False, True])
def test_negative_probe_detects_directory_edits_within_one_timestamp_tick(tmp_path, monkeypatch, delayed):
    observation = pdb._FleetObservation()
    observation.observe(str(tmp_path))
    revision = observation[str(tmp_path)][0]
    (tmp_path / "new-data.parquet").write_bytes(b"synthetic")
    # Simulate a filesystem whose two mutations round to the same timestamp.
    monkeypatch.setattr(pdb, "_stat_revision", lambda _: revision)
    if delayed:
        # No cache read took place between the edit and the next clock tick.
        _settle_directory_timestamps(monkeypatch)
    assert not observation.unchanged()


def _settle_directory_timestamps(monkeypatch):
    """Exercise steady-state lookups without sleeping through a filesystem tick."""
    import time
    from types import SimpleNamespace

    settled = time.time_ns() + 10_000_000_000
    monkeypatch.setattr(pdb, "time", SimpleNamespace(time_ns=lambda: settled), raising=False)


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize(
    ("initial", "warm_operation"),
    [("next", False), ("next", True), ("estimate", True), ("override", True), ("sol", True)],
)
def test_exact_publication_rebuilds_lookup_state(systems_root, configured, initial, warm_operation):
    from aisim_core.sdk.common import DatabaseMode, GEMMQuantMode
    from aisim_core.sdk.engine_table_view import fetch_attention_lane_density, fetch_table_view
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op
    from aisim_core.sdk.operations.gemm import GEMM

    lookup = pdb.get_database_view if configured else pdb.get_database
    if initial in {"estimate", "sol"}:
        # The requested release is neither measured locally nor the fleet's next.
        _write_gemm(Path(systems_root), _ALPHA, "1.2.0")
    elif initial == "override":
        # Changing next to an authored slot creates a copy with different
        # eligibility, still using the same pre-publication measurements.
        assert lookup(_BETA, "vllm", "next", systems_paths=systems_root).dirless_next_load
        policy = {"overrides": {_BETA: {"vllm": {"current": "1.1.0"}}}}
        (Path(systems_root) / "query_versions.yaml").write_text(yaml.safe_dump(policy))
    eligible = initial == "next"
    kwargs = dict(
        systems_paths=systems_root,
        allow_missing_data=not eligible,
        allow_unlisted_version=initial in {"estimate", "sol"},
    )
    if initial == "sol":
        kwargs.update(shared_layer=False)
        if configured:
            kwargs["database_mode"] = DatabaseMode.SOL
    old = lookup(_BETA, "vllm", "1.1.0", **kwargs)
    if initial == "sol" and not configured:
        old.set_default_database_mode(DatabaseMode.SOL)
    assert getattr(old, "dirless_next_load", False) is eligible
    if warm_operation:
        assert GEMM.supported_quant_modes(old) == (set() if initial == "sol" else {GEMMQuantMode.bfloat16})
    before = fetch_table_view(old, "_gemm_data")
    memo = old._table_view_probe_spec
    attention = "_context_attention_data"
    assert fetch_attention_lane_density(old, attention) == {}

    _write_gemm(Path(systems_root), _BETA, "1.1.0")
    table = Path(systems_root) / f"data/{_BETA}/gemm/vllm/1.1.0/gemm_perf.parquet"
    rows = pq.read_table(table).to_pylist()
    for row in rows:
        row["latency"] *= 3
    rows.append({**rows[0], "gemm_dtype": "fp8", "latency": 0.7})
    pq.write_table(pa.Table.from_pylist(rows), table)
    # Only the newly published version supports an explicit Triton lane.
    exact = Path(systems_root) / f"data/{_BETA}/attention/vllm/1.1.0"
    exact.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "batch_size": [1],
                "isl": [128],
                "num_heads": [8],
                "num_key_value_heads": [8],
                "head_dim": [128],
                "attn_dtype": ["bfloat16"],
                "kv_cache_dtype": ["bfloat16"],
                "kernel_source": ["vllm_triton_attn"],
                "latency": [1.0],
            }
        ),
        exact / "context_attention_perf.parquet",
    )
    (exact / "collection_meta.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "tables": {"context_attention_perf": {"status": "complete"}}})
    )
    new = lookup(_BETA, "vllm", "1.1.0", **kwargs)
    if initial == "sol" and not configured:
        new.set_default_database_mode(DatabaseMode.SOL)
    assert not getattr(new, "dirless_next_load", False)
    assert lookup(_BETA, "vllm", "1.1.0", **kwargs) is new
    after = fetch_table_view(new, "_gemm_data")
    assert after[GEMMQuantMode.bfloat16][16][16][16]["latency"] == pytest.approx(0.3)
    if initial == "sol":
        assert before is None
        silicon = pdb.get_database_view(
            _BETA, "vllm", "1.1.0", systems_paths=systems_root, shared_layer=False, allow_unlisted_version=True
        )
        assert GEMM.supported_quant_modes(silicon) == {GEMMQuantMode.bfloat16, GEMMQuantMode.fp8}
    else:
        assert before[GEMMQuantMode.bfloat16][16][16][16]["latency"] == 0.1
    assert GEMM.supported_quant_modes(new) == {GEMMQuantMode.bfloat16, GEMMQuantMode.fp8}
    assert set(new.supported_quant_mode["gemm"]) == {"bfloat16", "fp8"}
    assert resolved_lane_order_for_op(new, attention, override="triton")[0] == "vllm_triton_attn"
    assert fetch_attention_lane_density(old, attention) == {}
    assert old._table_view_probe_spec == memo
    assert fetch_table_view(old, "_gemm_data") == before
    if warm_operation:
        assert GEMM.supported_quant_modes(old) == (set() if initial == "sol" else {GEMMQuantMode.bfloat16})


def test_hardware_refresh_releases_retired_views(systems_root):
    import gc
    import weakref

    root = Path(systems_root)
    other = pdb.get_database_view(_ALPHA, "vllm", "current", systems_paths=systems_root)
    initial = pdb.get_database_view(
        _BETA, "vllm", "1.2.0", systems_paths=systems_root, allow_missing_data=True, allow_unlisted_version=True
    )
    # Promotion creates a second mutable template and a configured view.
    _write_gemm(root, _ALPHA, "1.2.0")
    promoted = pdb.get_database_view(_BETA, "vllm", "next", systems_paths=systems_root)
    assert promoted.dirless_next_load
    retired = [
        weakref.ref(view)
        for view in (initial, promoted, initial._root_database_template, promoted._root_database_template)
    ]
    path = root / f"{_BETA}.yaml"
    path.write_text(path.read_text() + "\n# revised hardware\n")
    replacement = pdb.get_database_view(_BETA, "vllm", "next", systems_paths=systems_root)
    assert replacement is not promoted
    assert replacement.dirless_next_load
    assert pdb.get_database_view(_ALPHA, "vllm", "current", systems_paths=systems_root) is other
    del initial, promoted
    gc.collect()
    assert all(ref() is None for ref in retired)


def test_concurrent_hardware_refresh_keeps_replacement(systems_root):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    old = pdb.get_database_view(_ALPHA, "vllm", "1.0.0", systems_paths=systems_root)

    class SlowSpec(type(old.system_spec)):
        def __ne__(self, other):
            # Yield after observing the old template. Without atomic eviction,
            # both readers can retain it while one installs its replacement.
            time.sleep(0.02)
            return super().__ne__(other)

    old._root_database_template.system_spec = SlowSpec(old.system_spec)
    path = Path(systems_root) / f"{_ALPHA}.yaml"
    path.write_text(path.read_text() + "\n# finished hardware refresh\n")
    barrier = Barrier(2)

    def load(_):
        barrier.wait(timeout=10)
        return pdb.get_database_view(_ALPHA, "vllm", "1.0.0", systems_paths=systems_root)

    with ThreadPoolExecutor(max_workers=2) as pool:
        views = list(pool.map(load, range(2)))
    assert all(view is not old for view in views)
    assert all(view._hardware_identity != old._hardware_identity for view in views)
    replacement = pdb.get_database_view(_ALPHA, "vllm", "1.0.0", systems_paths=systems_root)
    assert replacement in views


@pytest.mark.parametrize("level", ["data", "family", "backend", "version", "file"])
def test_fleet_metadata_access_failure_is_provisional(systems_root, monkeypatch, level):
    root = Path(systems_root)
    version = root / f"data/{_ALPHA}/gemm/vllm/1.1.0"
    denied = {
        "data": root / f"data/{_ALPHA}",
        "family": version.parents[1],
        "backend": version.parent,
        "version": version,
        "file": version / "gemm_perf.parquet",
    }[level]
    stat = pdb.os.stat

    def inaccessible(path, *args, **kwargs):
        if Path(path) == denied:
            raise PermissionError(str(path))
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pdb.os, "stat", inaccessible)
        assert pdb.get_version_slots(_BETA, "vllm", systems_root, snapshot_backed=True)["next"] == "1.0.0"
    assert pdb.get_version_slots(_BETA, "vllm", systems_root, snapshot_backed=True)["next"] == "1.1.0"


def test_explicit_next_pin_survives_discovery_eviction(systems_root):
    root = Path(systems_root)
    assert pdb.resolve_query_version(_BETA, "vllm", "next", systems_root) == "1.1.0"
    _write_gemm(root, _ALPHA, "1.2.0")
    policy = pdb._version_policy_revision([systems_root])
    for index in range(300):
        pdb._derive_fleet_next((), f"backend-{index}", "1.0.0", policy=policy)
    assert pdb.resolve_query_version(_BETA, "vllm", "next", systems_root) == "1.1.0"
    pdb._derive_fleet_next.cache_clear()
    assert pdb.resolve_query_version(_BETA, "vllm", "next", systems_root) == "1.2.0"


def test_operation_revisions_live_only_as_long_as_their_views(systems_root):
    import gc

    from aisim_core.sdk.common import GEMMQuantMode
    from aisim_core.sdk.operations.gemm import GEMM

    caches = (GEMM._data_cache, GEMM._compute_scale_cache, GEMM._scale_matrix_cache)
    held = pdb.get_database_view(_ALPHA, "vllm", "current", systems_paths=systems_root)
    assert GEMM.supported_quant_modes(held) == {GEMMQuantMode.bfloat16}
    held_key = GEMM._cache_key(held)
    path = Path(systems_root) / f"{_ALPHA}.yaml"
    for index in range(21):
        path.write_text(path.read_text() + f"\n# hardware revision {index}\n")
        view = pdb.get_database_view(_ALPHA, "vllm", "current", systems_paths=systems_root)
        assert GEMM.supported_quant_modes(view) == {GEMMQuantMode.bfloat16}
    current_key = GEMM._cache_key(view)
    gc.collect()
    for cache in caches:
        assert {key for key in cache if key[0] == systems_root} == {held_key, current_key}
    assert GEMM.supported_quant_modes(held) == {GEMMQuantMode.bfloat16}
    del held
    gc.collect()
    for cache in caches:
        assert {key for key in cache if key[0] == systems_root} == {current_key}


@pytest.mark.parametrize("configured", [False, True])
def test_withdrawn_previous_data_retires_exact_lookup_state(systems_root, configured):
    from aisim_core.sdk.common import DatabaseMode, GEMMQuantMode
    from aisim_core.sdk.engine_table_view import fetch_table_view
    from aisim_core.sdk.operations.gemm import GEMM

    root = Path(systems_root)
    (root / "query_versions.yaml").write_text("defaults: {vllm: {current: 1.0.0, previous: 0.9.0}}\n")
    _write_gemm(root, _BETA, "0.9.0")

    def lookup():
        if configured:
            return pdb.get_database_view(
                _BETA,
                "vllm",
                "previous",
                systems_paths=systems_root,
                database_mode=DatabaseMode.SOL,
                allow_missing_data=True,
            )
        view = pdb.get_database(
            _BETA, "vllm", "previous", systems_paths=systems_root, shared_layer=False, allow_missing_data=True
        )
        view.set_default_database_mode(DatabaseMode.SOL)
        return view

    first = lookup()
    assert GEMM.supported_quant_modes(first) == {GEMMQuantMode.bfloat16}
    assert set(fetch_table_view(first, "_gemm_data")) == {GEMMQuantMode.bfloat16}
    path = root / f"data/{_BETA}/gemm/vllm/0.9.0"
    shutil.rmtree(path)

    missing = lookup()
    assert missing is not first
    assert lookup() is missing
    assert not GEMM.supported_quant_modes(missing)
    assert fetch_table_view(missing, "_gemm_data") is None

    _write_gemm(root, _BETA, "0.9.0")
    table = path / "gemm_perf.parquet"
    rows = pq.read_table(table).to_pylist()
    for row in rows:
        row["gemm_dtype"] = "fp8"
    pq.write_table(pa.Table.from_pylist(rows), table)
    restored = lookup()
    assert restored is not missing
    assert GEMM.supported_quant_modes(restored) == {GEMMQuantMode.fp8}
    assert set(fetch_table_view(restored, "_gemm_data")) == {GEMMQuantMode.fp8}
    assert GEMM.supported_quant_modes(first) == {GEMMQuantMode.bfloat16}
    assert first.supported_quant_mode["gemm"] == ["bfloat16"]
    assert not GEMM.supported_quant_modes(missing)


def test_operation_cache_ignores_retired_lease_after_reacquisition(systems_root):
    from concurrent.futures import ThreadPoolExecutor
    from copy import copy
    from threading import Barrier

    from aisim_core.sdk.operations import base
    from aisim_core.sdk.operations.gemm import GEMM

    database = pdb.get_database_view(_ALPHA, "vllm", "current", systems_paths=systems_root)
    views = [copy(database) for _ in range(4)]
    ready = Barrier(len(views))

    def acquire(view):
        ready.wait(timeout=5)
        return GEMM._cache_key(view), view._operation_cache_lease

    with ThreadPoolExecutor(max_workers=len(views)) as pool:
        leases = list(pool.map(acquire, views))
    key, owner = leases[0]
    assert all(lease is owner for _, lease in leases)
    GEMM.supported_quant_modes(views[0])
    table = GEMM._data_cache[key]
    # A finalizer queued for an earlier owner must leave the new lease intact.
    base._release_operation_cache_key(key)
    assert GEMM._data_cache[key] is table


def test_exact_release_refreshes_after_family_publication(systems_root):
    from aisim_core.sdk.operations.gemm import GEMM

    def lookup():
        return pdb.get_database_view(_ALPHA, "vllm", "current", systems_paths=systems_root)

    old = lookup()
    old_key = GEMM._cache_key(old)
    assert lookup() is old
    _write_gemm(Path(systems_root), _ALPHA, "1.0.0", family="attention")
    updated = lookup()
    assert updated is not old
    assert lookup() is updated
    assert updated._data_revision != old._data_revision
    assert GEMM._cache_key(updated) != old_key
    assert GEMM._cache_key(old) == old_key
