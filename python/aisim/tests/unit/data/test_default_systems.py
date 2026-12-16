# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The default systems root is composed from the pinned dataset, never from packaged tables."""

import importlib.util
import json
import re
import shutil
import tomllib
from pathlib import Path

import pytest

from aisim_core.data import default_systems as ds
from aisim_core.data.ensure import (
    DataTooLargeError,
    MissingDataError,
    data_download_budget,
    shared_data_download_budget,
)

pytestmark = pytest.mark.unit

_spec = importlib.util.spec_from_file_location("op_publish_fixtures", Path(__file__).with_name("test_op_publish.py"))
_fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixtures)
tree, _build = _fixtures.tree, _fixtures._build

SHA = "b" * 40


class DirTransport:
    """Serves a local publish tree as if it were the Hub repository at ``SHA``."""

    def __init__(self, root: Path):
        self.root, self.opened = root, []

    def resolve_revision(self, repo, revision):
        return SHA

    def open_file(self, repo, sha, path):
        self.opened.append(path)
        yield (self.root / path).read_bytes()


@pytest.fixture
def published(tree, tmp_path):
    out = tmp_path / "published"
    _build(tree, out)
    return out


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for name in (ds.DATASET_ENV, ds.LOCAL_ENV, "AISIM_DATA_OFFLINE", "AISIM_DATA_MAX_BYTES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(ds, "op_latency_pin", lambda: ("o/n", SHA))
    ds.clear_default_systems_cache()
    yield
    ds.clear_default_systems_cache()


def test_pin_file_names_a_full_commit_sha():
    import json

    pin = json.loads(ds.PIN_FILE.read_text())
    assert pin["repo_id"] == "ai-dynamo/aisim-data"
    assert re.fullmatch(r"[0-9a-f]{40}", pin["revision"])


def test_composes_root_from_the_pinned_revision_and_reuses_it(published, monkeypatch):
    transport = DirTransport(published)
    first = Path(ds.default_systems_path(transport=transport))
    assert (first / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
    assert (first / "query_versions.yaml").is_file() and (first / "perf_data_reuse_manifest.yaml").is_file()
    assert (first / "h200_sxm.yaml").is_file()  # packaged specs travel with the data
    assert transport.opened

    shutil.rmtree(first)  # only the root is gone: the downloaded dataset rebuilds it
    ds.clear_default_systems_cache()
    again = DirTransport(published)
    assert Path(ds.default_systems_path(transport=again)) == first
    assert again.opened == []  # warm cache: no network

    ds.clear_default_systems_cache()  # as in a new process
    monkeypatch.setattr(ds, "_ensure_tree", lambda *args: pytest.fail("planned and re-hashed the cached dataset"))
    assert ds.default_systems_path() == str(first)


def test_data_clear_removes_the_composed_root(published, monkeypatch, capsys):
    """After ``aisim data clear`` nothing in the cache can serve a prediction, offline or in this process."""
    import json

    from aisim.main import main

    first = Path(ds.default_systems_path(transport=DirTransport(published)))
    capsys.readouterr()

    assert main(["data", "clear", "--yes"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["removed_revisions"] == 1 and not first.exists() and not first.parent.exists()

    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with pytest.raises(MissingDataError, match="not fully cached"):
        ds.default_systems_path()  # no ``clear_default_systems_cache()``: the command forgot the root itself

    monkeypatch.delenv("AISIM_DATA_OFFLINE")
    again = DirTransport(published)
    assert Path(ds.default_systems_path(transport=again)) == first and again.opened  # downloaded and built again


def test_a_branch_revision_is_resolved_through_the_dataset(published, monkeypatch):
    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    root = Path(ds.default_systems_path(transport=DirTransport(published)))
    assert root.name.startswith(f"o__n-{SHA}-")  # named by the commit, not by the branch


@pytest.mark.parametrize("repo", ["nvidia/aisimulate-fpm-dataset", "ai-dynamo/aisim-data"])
@pytest.mark.parametrize("counter", [False, True])
def test_default_fleet_selects_operation_transport_before_counting(published, monkeypatch, repo, counter):
    class Buffered(DirTransport):
        received_bytes = 0

        def open_file(self, repo, sha, path):
            for chunk in super().open_file(repo, sha, path):
                self.received_bytes += len(chunk)
                yield chunk

    transport = Buffered(published) if counter else DirTransport(published)
    monkeypatch.setenv(ds.DATASET_ENV, f"{repo}@main")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    with data_download_budget():
        assert ds.default_backend_version("h200_sxm", "vllm", "current") == "2.0"
        root = Path(ds.default_systems_path())
        assert (root / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
        ledger = json.loads(Path(shared_data_download_budget()).read_text())
        assert sum(ledger.values()) == sum((published / p).stat().st_size for p in transport.opened)
    assert all(not p.startswith("data/fpm/") for p in transport.opened)


def test_parallel_fleet_transfers_share_one_reservation():
    import time
    from concurrent.futures import ThreadPoolExecutor

    reservations = []

    def reserve():
        # Release the GIL as the real ledger's SQLite/file operations do.
        time.sleep(0.01)
        reservations.append(True)

    class Transport:
        def open_file(self, *args):
            assert len(reservations) == 1
            yield b"x" * 64

    counted = ds._FleetCountingTransport(Transport(), reserve)
    with ThreadPoolExecutor(max_workers=16) as pool:
        assert list(pool.map(lambda i: b"".join(counted.open_file("o/n", SHA, str(i))), range(16))) == [b"x" * 64] * 16
    assert counted.downloaded_bytes == 16 * 64
    assert len(reservations) == 1


def test_killed_fleet_replay_worker_keeps_shared_reservation(tmp_path, monkeypatch):
    import pickle
    import subprocess
    import sys

    from aisim.compiler import prediction_to_replay_spec
    from tests.unit.test_recommend_state_snapshot import _alias_prediction, _planner_request, _synthetic_alias_model

    raw = _planner_request(None, mode="aggregated")
    raw["engine"].update(model=_synthetic_alias_model(tmp_path), backend_version="1.0")
    raw["engine"]["workers"]["aggregated"].update(
        timing={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        kv_cache={"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}},
    )
    payload = tmp_path / "spec.pkl"
    payload.write_bytes(pickle.dumps(prediction_to_replay_spec(_alias_prediction(raw))))
    received = tmp_path / "received"
    monkeypatch.setenv("AISIM_DATA_MAX_BYTES", "100")
    script = """
import json, os, pickle, sys
from pathlib import Path
from aisim.runner import EngineReplayRunnerFactory
from aisim.sweeper.search import _init_worker, _worker_eval
from aisim_core.data import default_systems as ds
from aisim_core.data import fetch

class KilledTransport:
    def resolve_revision(self, *args): return 'b' * 40
    def open_file(self, *args):
        with open(sys.argv[3], 'ab') as received: received.write(b'x' * 64)
        os._exit(17)  # a timeout can kill a worker before any finally block
        yield
fetch.HfTransport = KilledTransport
ds.op_latency_pin = lambda: ('o/n', 'b' * 40)
ds.clear_default_systems_cache()
class Runtime:
    def run_replay_json(self, payload):
        ds.default_systems_path()
        raise AssertionError('transfer did not terminate the worker')
spec = pickle.loads(Path(sys.argv[2]).read_bytes())
_init_worker(EngineReplayRunnerFactory(runtime=Runtime()), data_budget=sys.argv[1])
result = _worker_eval(spec)
print(json.dumps({'reason': result.reason}))
"""
    with data_download_budget():
        ledger = shared_data_download_budget()
        for attempt in range(2):
            worker = subprocess.run(
                [sys.executable, "-c", script, ledger, str(payload), str(received)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if attempt == 0:
                assert worker.returncode == 17, worker.stderr
            else:
                assert worker.returncode == 0, worker.stderr
                assert "AISIM_DATA_MAX_BYTES" in json.loads(worker.stdout)["reason"]
            assert sum(json.loads(Path(ledger).read_text()).values()) == 100
            assert received.stat().st_size == 64


@pytest.mark.parametrize("hit", [False, True])
def test_default_cache_returns_the_root_of_its_own_request(published, monkeypatch, hit):
    from contextvars import Context

    def request():
        with data_download_budget():
            return ds.default_systems_path(transport=transport)

    class Moving(DirTransport):
        revision = SHA

        def resolve_revision(self, repo, revision):
            return self.revision

    transport = Moving(published)
    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    if hit:
        request()

    class Interleaved(dict):
        armed = True

        def replace_from_another_request(self):
            if self.armed:
                self.armed = False
                transport.revision = "c" * 40
                Context().run(request)

        def get(self, key):
            captured = super().get(key)
            if hit:
                self.replace_from_another_request()
            return captured

        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if not hit:
                self.replace_from_another_request()

    # Deterministically interleave another complete request after A captures
    # its hit, or publishes its newly composed root, but before A returns.
    monkeypatch.setattr(ds, "_resolved", Interleaved(ds._resolved))
    root = Path(request())
    assert json.loads((root / ds.MARKER).read_text())["revision"] == SHA
    assert next(iter(ds._resolved.values()))[0] == "c" * 40


def test_named_historical_default_survives_saved_source_while_unset_roots_use_it(published, tmp_path, monkeypatch):
    from aisim_core.data import ensure as ensure_mod
    from aisim_core.sdk import ForwardPassPerfModelConfig, perf_database
    from aisim_core.sdk.rust_engine_step import _ensure_dataset

    class Moving(DirTransport):
        revision = SHA

        def resolve_revision(self, repo, revision):
            return self.revision

    transport = Moving(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    config = ForwardPassPerfModelConfig(model="m", system="h200_sxm", backend="vllm", worker_type="decode")
    mapping = config.to_dict()
    [first] = mapping["systems_paths"]
    transport.revision = "c" * 40
    with data_download_budget():
        assert ds.default_systems_path() != first
    saved = ensure_mod.DataPin(repo="o/saved", revision=SHA, saved_source=True)
    selected = []
    monkeypatch.setattr(ensure_mod, "ensure_data", lambda payload, pin: selected.append(pin) or "saved source")
    # Concrete paths remain explicit after a request is serialized. Staging
    # keeps an unset request unresolved until source selection instead.
    assert _ensure_dataset(mapping, saved) is None
    assert _ensure_dataset(config, saved) == "saved source"
    assert _ensure_dataset(config.to_dict(resolve_systems_paths=False), saved) == "saved source"
    assert selected == [saved, saved]
    custom = tmp_path / "named"
    custom.mkdir()
    assert _ensure_dataset({**mapping, "systems_paths": [str(custom)]}, saved) is None
    assert selected == [saved, saved]


@pytest.mark.parametrize("overhead", [0, 1])
def test_fleet_enforces_observed_transfer_total(published, tmp_path, monkeypatch, overhead):
    from aisim_core.data.fetch import Cache

    measured = DirTransport(published)
    ds._fetch_all("o/n", SHA, Cache(tmp_path / "measure"), offline=False, max_bytes=10**9, transport=measured)
    cap = sum((published / path).stat().st_size for path in measured.opened)

    class Buffered(DirTransport):
        received_bytes = 0
        table_transfers = 0

        def open_file(self, repo, sha, path):
            if path.endswith("_perf.parquet"):
                self.table_transfers += 1
            for content in super().open_file(repo, sha, path):
                self.received_bytes += len(content) + (cap if self.table_transfers > 1 else 0) * overhead
                yield content

    transport = Buffered(published)
    cache = Cache(tmp_path / "limited")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(cache.root))
    monkeypatch.setenv("AISIM_DATA_MAX_BYTES", str(cap))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    if overhead:
        with pytest.raises(DataTooLargeError) as error:
            ds.default_systems_path()
        assert error.value.uncached_bytes == transport.received_bytes > cap
    else:
        ds.default_systems_path()
    # A table completed before the retry overage remains verified and usable.
    assert list(cache.commit_root("o/n", SHA).rglob("*_perf.parquet"))


@pytest.mark.parametrize("interrupted", [False, True])
def test_buffered_fleet_metadata_is_charged_before_the_next_admission(published, tmp_path, interrupted):
    from aisim_core.data.fetch import BudgetExceededError, Cache

    catalog = "catalog/dataset.json"
    index = json.loads((published / catalog).read_bytes())["categories"]["op-latency"]["index"]
    cap = (published / catalog).stat().st_size + index["bytes"]

    class Buffered(DirTransport):
        received_bytes = 0

        def file_size(self, repo, sha, path):
            return (self.root / path).stat().st_size

        def open_file(self, repo, sha, path):
            self.opened.append(path)
            self.received_bytes += (self.root / path).stat().st_size + (index["bytes"] - 1 if path == catalog else 0)
            if interrupted:
                raise ConnectionError("interrupted fleet metadata")
            yield (self.root / path).read_bytes()

    transport = Buffered(published)
    counted = ds._FleetCountingTransport(transport)
    with pytest.raises(ConnectionError if interrupted else BudgetExceededError):
        ds._fetch_all("o/n", SHA, Cache(tmp_path / "fleet"), offline=False, max_bytes=cap, transport=counted)
    assert transport.opened == [catalog]
    assert counted.downloaded_bytes == cap - 1


def test_default_policy_and_tables_share_the_requests_resolved_revision(tree, published, tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    from aisim_core.sdk import perf_database
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)

    other_sha = "c" * 40
    table_path = "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet"
    pq.write_table(_fixtures._table(rows=5), tree / table_path)
    (tree / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "3.0", previous: null}}\noverrides: {}\n'
    )
    moved = tmp_path / "moved"
    _build(tree, moved)

    class MovingTransport(DirTransport):
        resolutions = 0

        def resolve_revision(self, repo, revision):
            self.resolutions += 1
            return SHA if self.resolutions == 1 else other_sha

        def open_file(self, repo, sha, path):
            self.opened.append((sha, path))
            yield ((published if sha == SHA else moved) / path).read_bytes()

    transport = MovingTransport(published)
    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    with data_download_budget():
        assert ds.default_backend_version("h200_sxm", "vllm", "current") == "2.0"
        root = Path(ds.default_systems_path())
        assert json.loads((root / ds.MARKER).read_text())["revision"] == SHA
        assert pq.read_table(root / table_path).num_rows == 3
        assert transport.resolutions == 1
        assert {sha for sha, _ in transport.opened} == {SHA}
        assert ds.resolved_default_systems_path() == str(root)
        assert perf_database.get_systems_paths() == [str(root)]
        assert _resolve_forward_pass_systems_paths(()) == [str(root)]

    # A later request may resolve the branch again; the process cache must not
    # substitute the earlier composed revision for its new policy.
    with data_download_budget():
        from aisim.sweeper.forward_pass_estimator import resolve_estimator_policy_alias
        from aisim_core.data.ensure import resolved_data_revisions

        assert ds.resolved_default_systems_path() is None
        learned = {
            "system": "h200_sxm",
            "backend": "vllm",
            "backend_version": "current",
            "estimation_mode": "fpm_learned",
        }
        resolve_estimator_policy_alias(learned, "decode")
        assert learned["backend_version"] == "3.0"
        assert resolved_data_revisions() == (("o/n", "main", other_sha),)
        new_root = Path(ds.default_systems_path())
        assert json.loads((new_root / ds.MARKER).read_text())["revision"] == other_sha
        assert pq.read_table(new_root / table_path).num_rows == 5
        assert transport.resolutions == 2
        assert new_root != root
        assert _resolve_forward_pass_systems_paths(()) == [str(new_root)]
        assert perf_database.get_systems_paths() == [str(new_root)]


@pytest.mark.parametrize("sdk_roots", ["unset", "default", "restored_default"])
def test_replay_default_cannot_reuse_an_earlier_root_when_its_pin_is_missing(published, monkeypatch, sdk_roots):
    from aisim_core.sdk import perf_database
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: DirTransport(published))
    with data_download_budget(revisions=(("o/n", "main", SHA),)):
        root = _resolve_forward_pass_systems_paths(())
        assert Path(root[0], ds.MARKER).is_file()
        if sdk_roots != "unset":
            perf_database.set_systems_paths("default")
    if sdk_roots == "restored_default":
        previous = perf_database.explicit_systems_paths()
        perf_database.set_systems_paths(None)
        perf_database.restore_systems_paths(previous)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with (
        data_download_budget(revisions=(("o/n", "main", "c" * 40),)),
        pytest.raises(MissingDataError, match="offline.*no fallback"),
    ):
        _resolve_forward_pass_systems_paths(())


def test_retained_sdk_default_does_not_fetch_during_schema_validation(published, monkeypatch):
    from aisim_core.sdk import perf_database
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: DirTransport(published))
    with data_download_budget(revisions=(("o/n", "main", SHA),)):
        perf_database.set_systems_paths("default")
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with data_download_budget(revisions=(("o/n", "main", "c" * 40),)):
        assert _resolve_forward_pass_systems_paths((), resolve_default=False) == []
        with pytest.raises(MissingDataError, match="offline.*no fallback"):
            perf_database.get_systems_paths()


@pytest.mark.parametrize("revision", [SHA, "main"])
@pytest.mark.parametrize("shared", [False, True])
def test_default_policy_and_tables_share_the_requests_allowance(published, tmp_path, monkeypatch, revision, shared):
    transport = DirTransport(published)
    monkeypatch.setenv(ds.DATASET_ENV, f"o/n@{revision}")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    with data_download_budget():
        assert ds.default_backend_version("h200_sxm", "vllm", "current") == "2.0"
        policy_bytes = sum((published / path).stat().st_size for path in transport.opened)
        ds.default_systems_path()
        total = sum((published / path).stat().st_size for path in transport.opened)
        ledger = json.loads(Path(shared_data_download_budget()).read_text())
        assert sum(ledger.values()) == total
    assert 0 < policy_bytes < total

    # Either stage fits on its own. Together they exceed the request's cap.
    cap = total - 1
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "limited"))
    monkeypatch.setenv("AISIM_DATA_MAX_BYTES", str(cap))
    ds.clear_default_systems_cache()
    transport.opened.clear()
    with data_download_budget():
        if shared:
            shared_data_download_budget()
        assert ds.default_backend_version("h200_sxm", "vllm", "current") == "2.0"
        for _ in range(2):  # retries must retain the bytes already received
            with pytest.raises(DataTooLargeError):
                ds.default_systems_path()
        assert not any(path.endswith("_perf.parquet") for path in transport.opened)
        assert sum((published / path).stat().st_size for path in transport.opened) <= cap

    # A fresh allowance may finish using the metadata cached by the failed
    # request; the fully warm request then needs no transfer at all.
    with data_download_budget():
        ds.default_systems_path()
    transport.opened.clear()
    with data_download_budget():
        assert ds.default_backend_version("h200_sxm", "vllm", "current") == "2.0"
        ds.default_systems_path()
    assert transport.opened == []


@pytest.mark.parametrize("buffered", [False, True])
def test_failed_default_table_transfers_keep_the_request_charge(published, tmp_path, monkeypatch, buffered):
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    with data_download_budget():
        ds.default_systems_path()
    total = sum((published / path).stat().st_size for path in transport.opened)

    class Interrupted(DirTransport):
        failed = False

        def __init__(self, root):
            super().__init__(root)
            if buffered:
                self.received_bytes = 0

        def open_file(self, repo, sha, path):
            self.opened.append(path)
            data = (self.root / path).read_bytes()
            if buffered:
                self.received_bytes += len(data)
            if path.endswith("gemm_perf.parquet") and not self.failed:
                self.failed = True
                if not buffered:
                    yield data
                raise OSError("interrupted table transfer")
            yield data

    transport = Interrupted(published)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "interrupted"))
    monkeypatch.setenv("AISIM_DATA_MAX_BYTES", str(total))
    with data_download_budget():
        shared_data_download_budget()
        assert ds.default_backend_version("h200_sxm", "vllm", "current") == "2.0"
        with pytest.raises(MissingDataError, match="interrupted table transfer"):
            ds.default_systems_path()
        opened = list(transport.opened)
        with pytest.raises(DataTooLargeError):
            ds.default_systems_path()
        assert transport.opened == opened


def test_offline_with_cold_cache_fails_instead_of_falling_back(monkeypatch):
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with pytest.raises(MissingDataError, match="no fallback"):
        ds.default_systems_path()


def test_local_override_needs_no_network(published, monkeypatch):
    monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    root = Path(ds.default_systems_path())
    assert (root / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()


@pytest.mark.parametrize("in_request", [False, True])
def test_local_catalog_replacement_refreshes_policy_and_composed_root(tree, tmp_path, monkeypatch, in_request):
    from contextlib import nullcontext

    from aisim_core.sdk import perf_database

    (tree / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: '1.0', previous: null}}\noverrides: {}\n"
    )
    published = tmp_path / "published"
    _build(tree, published)
    monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    with data_download_budget() if in_request else nullcontext():
        first = ds.default_systems_path()
        assert ds.default_backend_version("h200_sxm", "vllm", "current") == "1.0"
    (tree / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: '2.0', previous: '1.0'}}\noverrides: {}\n"
    )
    replacement = tmp_path / "replacement"
    _build(tree, replacement)
    shutil.rmtree(published)
    shutil.copytree(replacement, published)
    with data_download_budget() if in_request else nullcontext():
        assert ds.resolved_default_systems_path() is None
        assert ds.default_backend_version("h200_sxm", "vllm", "current") == "2.0"
        second = ds.default_systems_path()
        assert second != first
        assert ds.resolved_default_systems_path() == second
        assert perf_database.get_version_slots("h200_sxm", "vllm", [second])["current"] == "2.0"


@pytest.mark.parametrize("replace_at", ["composition", "loading"])
@pytest.mark.parametrize("warm_replacement", [False, True])
def test_local_catalog_change_during_composition_does_not_publish_the_wrong_revision(
    tree, tmp_path, monkeypatch, replace_at, warm_replacement
):
    from aisim_core.sdk import perf_database

    versions = []
    for version in ("1.0", "2.0"):
        (tree / "query_versions.yaml").write_text(
            f"schema_version: 1\ndefaults: {{vllm: {{current: '{version}', previous: null}}}}\noverrides: {{}}\n"
        )
        directory = tmp_path / version
        _build(tree, directory)
        versions.append(directory)
    original, replacement = versions
    published = tmp_path / "published"

    def publish(source):
        shutil.rmtree(published, ignore_errors=True)
        shutil.copytree(source, published)

    monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    if warm_replacement:
        publish(replacement)
        ds.default_systems_path()
    publish(original)
    cached = ds._resolved.copy()
    hook = "_compose" if replace_at == "composition" else "load_op_latency_tree"
    compose_or_load = getattr(ds, hook)

    def replace_then_load(*args, **kwargs):
        publish(replacement)
        return compose_or_load(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ds, hook, replace_then_load)
        with pytest.raises(MissingDataError, match="catalog.*changed"):
            ds.default_systems_path()
    assert ds._resolved == cached
    # Returning to A must not reuse a root built from B, including a B root
    # that was already on disk before this request started.
    publish(original)
    root = ds.default_systems_path()
    assert ds.resolved_default_systems_path() == root
    assert perf_database.get_version_slots("h200_sxm", "vllm", [root])["current"] == "1.0"


@pytest.mark.parametrize("offline", [False, True])
def test_next_repairs_corrupt_cached_manifest_only_online(tree, tmp_path, monkeypatch, offline):
    from aisim_core.data.fetch import Cache, IntegrityError

    (tree / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: '1.0', previous: null}}\noverrides: {}\n"
    )
    published = tmp_path / "published"
    _build(tree, published)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert ds.default_backend_version("h200_sxm", "vllm", "next") == "2.0"
    entry = next(
        entry
        for entry in json.loads((published / "catalog/op-latency.json").read_bytes())["entries"]
        if entry["identity"]["framework_version"] == "2.0"
    )
    cached = Cache().path_for("o/n", SHA, entry["manifest"]["path"])
    cached.write_bytes(b"corrupt manifest")
    transport.opened.clear()
    if offline:
        monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
        with pytest.raises((IntegrityError, MissingDataError), match="verification|integrity"):
            ds.default_backend_version("h200_sxm", "vllm", "next")
        assert transport.opened == []
    else:
        assert ds.default_backend_version("h200_sxm", "vllm", "next") == "2.0"
        assert transport.opened == [entry["manifest"]["path"]]
        assert cached.read_bytes() == (published / entry["manifest"]["path"]).read_bytes()


@pytest.mark.parametrize("discovered", [False, True])
@pytest.mark.parametrize("explicit_default", [False, True])
@pytest.mark.parametrize("source", ["local", "legacy", "remote"])
@pytest.mark.parametrize("alias,version", [("current", "1.0"), ("previous", "0.9"), ("next", "2.0")])
def test_snapshot_alias_uses_default_fleet_policy_without_composing_tables(
    tree, tmp_path, monkeypatch, discovered, explicit_default, source, alias, version
):
    from aisim_core.sdk import perf_database
    from tests.unit.test_recommend_state_snapshot import (
        _request,
        _space,
        _synthetic_alias_model,
        _synthetic_alias_snapshot,
    )

    for name in ("AICONFIGURATOR_SYSTEMS_PATH", "AISIM_DATASET", "AISIM_DATA_LOCAL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    (tree / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "1.0", previous: "0.9"}}\noverrides: {}\n'
    )
    reuse_only = tree / "data/h200_sxm/gemm/vllm/3.0"
    reuse_only.mkdir()
    shutil.copy(reuse_only.parent / "2.0/reuse.yaml", reuse_only)
    published = tmp_path / "published"
    _build(tree, published)
    if source == "legacy":
        import hashlib

        category_path = published / "catalog/op-latency.json"
        category = json.loads(category_path.read_bytes())
        category.pop("support")
        category_path.write_text(json.dumps(category))
        dataset_path = published / "catalog/dataset.json"
        dataset = json.loads(dataset_path.read_bytes())
        artifact = dataset["categories"]["op-latency"]["index"]
        artifact.update(
            bytes=category_path.stat().st_size, sha256=hashlib.sha256(category_path.read_bytes()).hexdigest()
        )
        dataset_path.write_text(json.dumps(dataset))
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    if source in {"local", "legacy"}:
        monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    if discovered:
        assert perf_database.get_systems_paths() == [ds.default_systems_path()]

    def no_composition(*args, **kwargs):
        pytest.fail("snapshot alias validation must read policy/catalog without composing operation tables")

    monkeypatch.setattr(ds, "_compose", no_composition)
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", version, backend="vllm")
    raw = _request(snapshot)
    raw["engine"].update(model=model, backend_version=alias)
    if explicit_default:
        raw["engine"]["systems_paths"] = ["default"]
    assert _space(raw).backend_version == version
    # A mismatched request must still be rejected against the same fleet policy.
    raw["engine"]["backend_version"] = "previous" if alias != "previous" else "current"
    with pytest.raises(ValueError, match="snapshot records"):
        _space(raw)
    if not discovered:
        assert perf_database.explicit_systems_paths() is None
        assert not list((tmp_path / "cache").glob("systems/*"))
        assert not any(path.endswith("_perf.parquet") for path in transport.opened)


@pytest.mark.parametrize("override", ["role", "sdk", "environment", "pin"])
def test_snapshot_alias_policy_overrides_precede_default_dataset(published, tmp_path, monkeypatch, override):
    from aisim.sweeper.state_snapshot import resolve_snapshot_version
    from aisim_core.sdk import perf_database
    from tests.unit.test_recommend_state_snapshot import _policy_root

    for name in ("AICONFIGURATOR_SYSTEMS_PATH", "AISIM_DATASET", "AISIM_DATA_LOCAL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.setenv(ds.LOCAL_ENV, str(tmp_path / "unusable-default"))
    policy = str(_policy_root(tmp_path / "policy", current="9.0"))
    roots, version = None, "9.0"
    if override == "role":
        roots = [policy]
        # Explicit role roots also outrank an otherwise applicable pin.
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    elif override == "sdk":
        monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [policy])
    elif override == "environment":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", policy)
    else:
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
        monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [policy])
        version = "2.0"  # The published fixture's H200 override, ahead of the SDK root.
    assert (
        resolve_snapshot_version("current", version, system="h200_sxm", backend="vllm", roots=roots, role="agg")
        == version
    )


def test_local_override_that_is_not_a_dataset_fails(tmp_path, monkeypatch):
    monkeypatch.setenv(ds.LOCAL_ENV, str(tmp_path))
    with pytest.raises(MissingDataError, match="dataset-layout"):
        ds.default_systems_path()


def test_explicit_systems_paths_skip_the_dataset(tmp_path):
    from aisim_core.sdk import perf_database as pdb

    explicit = tmp_path / "mine"
    explicit.mkdir()
    assert pdb._normalize_systems_paths([str(explicit)]) == [str(explicit)]  # nothing fetched, no pin read


def test_default_download_transport_is_a_base_dependency():
    """The first default prediction downloads through HfTransport, so a plain `pip install aisim` must ship it."""
    project = tomllib.loads(Path(__file__).parents[3].joinpath("pyproject.toml").read_text())["project"]
    base = {
        re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower().replace("-", "_")
        for requirement in project["dependencies"]
    }
    assert "huggingface_hub" in base


def test_a_first_use_download_is_announced_and_marked_for_the_supervisor(published, tmp_path, monkeypatch, capsys):
    marker = tmp_path / "downloading"
    monkeypatch.setenv(ds.DOWNLOAD_MARKER_ENV, str(marker))
    marked = []

    class Watched(DirTransport):
        def open_file(self, repo, sha, path):
            marked.append(marker.exists())
            return super().open_file(repo, sha, path)

    with pytest.raises(MissingDataError):
        ds.default_systems_path(transport=Watched(tmp_path / "absent"))
    assert marked and not marker.exists()  # released when the fetch fails
    ds.default_systems_path(transport=Watched(published))
    assert all(marked) and not marker.exists()  # in place for the whole transfer
    assert f"fetching op-latency data o/n@{SHA}" in capsys.readouterr().err

    ds.clear_default_systems_cache()
    ds.default_systems_path(transport=Watched(published))
    assert capsys.readouterr().err == ""  # warm cache: nothing to announce


@pytest.fixture
def cold_offline(monkeypatch):
    """No default data anywhere: composing the default root would raise, so success proves it was not touched."""
    from aisim_core.sdk import perf_database as pdb

    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr(pdb, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    with pytest.raises(MissingDataError):
        ds.default_systems_path()
    return pdb


def test_environment_root_is_used_before_the_default_is_composed(cold_offline, tmp_path, monkeypatch):
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    custom = tmp_path / "custom"
    custom.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(custom))
    assert _resolve_forward_pass_systems_paths(()) == [str(custom)]


def test_explicit_historical_default_roots_survive_environment_override(published, tmp_path, monkeypatch):
    from aisim_core.sdk import perf_database
    from aisim_core.sdk.rust_engine_step import ForwardPassPerfModelConfig, _forward_pass_config_json

    class Moving(DirTransport):
        revision = SHA

        def resolve_revision(self, repo, revision):
            return self.revision

    transport = Moving(published)
    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    first = ds.default_systems_path()
    transport.revision = "c" * 40
    with data_download_budget():
        second = ds.default_systems_path()
    assert first != second and ds.is_resolved_default_systems_path(first)
    environment = tmp_path / "environment"
    environment.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(environment))
    for root in (first, second, None):
        config = ForwardPassPerfModelConfig(
            model="m", system="h200_sxm", backend="vllm", worker_type="decode", systems_paths=(root,) if root else ()
        )
        expected = [root or str(environment)]
        assert json.loads(_forward_pass_config_json(config))["systems_paths"] == expected
        assert json.loads(_forward_pass_config_json(config.to_dict()))["systems_paths"] == expected
    # An SDK override is explicit even when it names an old default root.
    for root in (first, second):
        perf_database.set_systems_paths([root])
        config = ForwardPassPerfModelConfig(model="m", system="h200_sxm", backend="vllm", worker_type="decode")
        assert json.loads(_forward_pass_config_json(config))["systems_paths"] == [root]


def test_a_process_override_is_used_without_composing_the_default(cold_offline, tmp_path, monkeypatch):
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    custom, other = tmp_path / "custom", tmp_path / "other"
    custom.mkdir()
    other.mkdir()
    cold_offline.set_systems_paths(str(custom))
    assert _resolve_forward_pass_systems_paths(()) == [str(custom)]
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(other))  # an explicit override still outranks the variable
    assert _resolve_forward_pass_systems_paths(()) == [str(custom)]


def test_without_an_override_the_default_is_still_composed(cold_offline):
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    with pytest.raises(MissingDataError, match="no fallback"):
        _resolve_forward_pass_systems_paths(())


def test_a_dataset_pin_selects_its_root_before_the_default_dataset_resolves(cold_offline, tmp_path, monkeypatch):
    import aisim_core.data.ensure as ensure_module
    from aisim_core.data.ensure import DataPin
    from aisim_core.sdk import ForwardPassPerfModelConfig
    from aisim_core.sdk.rust_engine_step import _ensure_dataset

    seen = []
    monkeypatch.setattr(ensure_module, "ensure_data", lambda payload, pin: seen.append(payload) or "selected")
    identity = {"model": "m", "system": "s", "backend": "vllm", "worker_type": "decode"}
    pin = DataPin(local_root=tmp_path, categories=("op-latency",))
    typed = ForwardPassPerfModelConfig(**identity)
    assert _ensure_dataset(typed, pin) == _ensure_dataset(identity, pin) == "selected"
    assert len(seen) == 2 and not any(payload.get("systems_paths") for payload in seen)  # left for the pin to fill
    with pytest.raises(MissingDataError):  # the remaining default still resolves when no pin wired a root
        typed.to_dict()


def test_custom_roots_never_compose_the_default_even_when_the_environment_names_one(
    cold_offline, tmp_path, monkeypatch
):
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    custom, environment = tmp_path / "custom", tmp_path / "environment"
    custom.mkdir()
    environment.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(environment))
    # Only the default root alone is an expansion of unset roots, and it is not composed in this process.
    assert _resolve_forward_pass_systems_paths((str(custom),)) == [str(custom)]


def test_naming_roots_is_decided_without_composing_the_default(cold_offline, tmp_path, monkeypatch):
    from aisim_core.sdk.rust_engine_step import _names_systems_paths

    custom = tmp_path / "custom"
    custom.mkdir()
    assert _names_systems_paths({"systems_paths": [str(custom)]}) is True
    assert _names_systems_paths({"systems_paths": ["Default"]}) is True  # the literal token is an explicit request
    assert _names_systems_paths({}) is False  # unset: the default root, which a saved source may answer instead
    cold_offline.set_systems_paths(str(custom))
    assert _names_systems_paths({}) is True
    monkeypatch.setattr(cold_offline, "_SYSTEMS_PATHS", None)  # drop the override; only the variable names roots
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(custom))
    assert _names_systems_paths({}) is True


def test_restoring_an_unresolved_state_never_composes_the_default(cold_offline, tmp_path):
    custom, other = tmp_path / "custom", tmp_path / "other"
    custom.mkdir()
    other.mkdir()
    previous = cold_offline.explicit_systems_paths()
    assert previous is None  # nothing resolved yet, and reading that state did not compose the default
    cold_offline.set_systems_paths(str(custom))
    cold_offline.restore_systems_paths(previous)
    assert cold_offline.explicit_systems_paths() is None
    cold_offline.set_systems_paths(str(custom))
    cold_offline.restore_systems_paths([str(other)])
    assert cold_offline.explicit_systems_paths() == [str(other)]


def test_cached_default_policy_sizes_alias_snapshot_without_operation_artifacts(published, tmp_path, monkeypatch):
    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from aisim_core.sdk import perf_database
    from tests.unit.test_recommend_state_snapshot import (
        _alias_prediction,
        _planner_request,
        _synthetic_alias_model,
        _synthetic_alias_snapshot,
    )

    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    assert ds.default_backend_version("h200_sxm", "vllm", "current") == "2.0"
    policy_files = {"query_versions.parquet", "perf_data_reuse_manifest.parquet"}
    assert all(not name.endswith(".parquet") or Path(name).name in policy_files for name in transport.opened)
    before = list(transport.opened)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "current", backend="vllm", deployment_limits={})
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="current", systems_paths=["default"])
    raw["engine"]["workers"]["aggregated"].update(
        parallelism={"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1},
        kv_cache={"block_size": 16, "capacity": {"type": "default"}},
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == "2.0"
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
    assert transport.opened == before
    assert not list((tmp_path / "cache").rglob(ds.MARKER))


@pytest.mark.parametrize("default_first", [False, True])
def test_mixed_root_next_uses_cached_default_catalog_and_custom_fleet(tree, tmp_path, monkeypatch, default_first):
    from aisim.sweeper.forward_pass_estimator import resolve_estimator_policy_alias
    from aisim_core.sdk import perf_database
    from tests.unit.test_recommend_state_snapshot import _policy_root

    (tree / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "1.0", previous: null}}\noverrides: {}\n'
    )
    reuse_only = tree / "data/h200_sxm/gemm/vllm/3.0"
    reuse_only.mkdir()
    shutil.copy(reuse_only.parent / "2.0/reuse.yaml", reuse_only)
    published = tmp_path / "next-published"
    _build(tree, published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: DirTransport(published))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    assert ds.default_backend_version("h200_sxm", "vllm", "next") == "2.0"
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    custom = _policy_root(tmp_path / "custom", current="0.5")
    newer = custom / "data/h200_sxm/gemm/vllm/9.0"
    newer.mkdir(parents=True)
    (newer / "gemm_perf.parquet").touch()  # presence evidence only; never priced
    roots = ["default", str(custom)] if default_first else [str(custom), "default"]
    config = {"system": "h200_sxm", "backend": "vllm", "backend_version": "next", "systems_paths": roots}
    resolve_estimator_policy_alias(config, "decode")
    assert config["backend_version"] == "9.0"
    assert not list((tmp_path / "cache").rglob(ds.MARKER))


@pytest.mark.parametrize("default_first", [False, True])
@pytest.mark.parametrize("explicit_version", ["1.5", "2.0", "2.0.0", "9.0"])
def test_mixed_root_next_skips_default_manifests_below_explicit_measurements(
    tree, tmp_path, monkeypatch, default_first, explicit_version
):
    from aisim_core.sdk.version_policy import resolve_estimator_policy_alias
    from tests.unit.test_recommend_state_snapshot import _policy_root

    (tree / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "1.0", previous: null}}\noverrides: {}\n'
    )
    published = tmp_path / "published"
    _build(tree, published)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    # Cache the verified index and policy, leaving every default manifest cold.
    assert ds.default_backend_version("h200_sxm", "vllm", "current") == "1.0"
    before = list(transport.opened)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    custom = _policy_root(tmp_path / "custom", current="1.0")
    measured = custom / "data/h200_sxm/gemm/vllm" / explicit_version
    measured.mkdir(parents=True)
    (measured / "gemm_perf.parquet").touch()  # SDK presence evidence; no timing query
    roots = ["default", str(custom)] if default_first else [str(custom), "default"]
    config = {"system": "h200_sxm", "backend": "vllm", "backend_version": "next", "systems_paths": roots}
    if explicit_version in {"1.5", "2.0.0"}:
        # A higher default release, or a different literal with an equal sort
        # key, can still change the answer and needs its manifest.
        with pytest.raises(MissingDataError, match="offline"):
            resolve_estimator_policy_alias(config, "aggregated")
        monkeypatch.setenv("AISIM_DATA_OFFLINE", "0")
        resolve_estimator_policy_alias(config, "aggregated")
        assert config["backend_version"] == "2.0"
        return
    resolve_estimator_policy_alias(config, "aggregated")
    assert config["backend_version"] == explicit_version
    assert transport.opened == before
    from aisim.compiler import prediction_to_replay_spec
    from tests.unit.test_recommend_state_snapshot import (
        _alias_prediction,
        _compile_alias_request,
        _planner_request,
        _replay,
        _synthetic_alias_model,
        _synthetic_alias_snapshot,
    )

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", explicit_version, backend="vllm")
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="next", systems_paths=roots)
    for command in ("predict", "recommend"):
        _compile_alias_request(raw, command)
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == explicit_version
    assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8


@pytest.mark.parametrize("source", ["local", "remote"])
@pytest.mark.parametrize("damage", ["digest", "identity"])
def test_next_requires_verified_measurement_manifests(tree, tmp_path, monkeypatch, source, damage):
    import hashlib

    from aisim_core.data.fetch import IntegrityError

    (tree / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "1.0", previous: null}}\noverrides: {}\n'
    )
    published = tmp_path / "published"
    _build(tree, published)
    category_path = published / "catalog/op-latency.json"
    category = json.loads(category_path.read_bytes())
    entry = next(entry for entry in category["entries"] if entry["identity"]["framework_version"] == "2.0")
    path = published / entry["manifest"]["path"]
    manifest = json.loads(path.read_bytes())
    manifest["identity"]["framework_version"] = "99.0"
    path.write_text(json.dumps(manifest))
    if damage == "identity":
        # A valid digest must not authorize a manifest for another identity.
        entry["manifest"].update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        category_path.write_text(json.dumps(category))
        dataset_path = published / "catalog/dataset.json"
        dataset = json.loads(dataset_path.read_bytes())
        dataset["categories"]["op-latency"]["index"].update(
            bytes=category_path.stat().st_size, sha256=hashlib.sha256(category_path.read_bytes()).hexdigest()
        )
        dataset_path.write_text(json.dumps(dataset))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: DirTransport(published))
    if source == "local":
        monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    with pytest.raises((MissingDataError, IntegrityError), match="integrity|identity|checksum|size"):
        ds.default_backend_version("h200_sxm", "vllm", "next")


def test_next_manifest_reads_share_the_download_budget_and_work_offline(tree, tmp_path, monkeypatch):
    (tree / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "1.0", previous: null}}\noverrides: {}\n'
    )
    reuse_only = tree / "data/h200_sxm/gemm/vllm/3.0"
    reuse_only.mkdir()
    shutil.copy(reuse_only.parent / "2.0/reuse.yaml", reuse_only)
    published = tmp_path / "published"
    _build(tree, published)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    # Warm only the policy: manifest bytes must still fit the next request's allowance.
    assert ds.default_backend_version("h200_sxm", "vllm", "current") == "1.0"
    before = list(transport.opened)
    monkeypatch.setenv("AISIM_DATA_MAX_BYTES", "1")
    with pytest.raises(DataTooLargeError):
        ds.default_backend_version("h200_sxm", "vllm", "next")
    assert transport.opened == before
    category = json.loads((published / "catalog/op-latency.json").read_bytes())
    manifests = {
        entry["identity"]["framework_version"]: entry["manifest"]
        for entry in category["entries"]
        if entry["identity"]["framework_version"] in {"2.0", "3.0"}
    }
    cap = sum(manifest["bytes"] for manifest in manifests.values()) - 1
    monkeypatch.setenv("AISIM_DATA_MAX_BYTES", str(cap))
    with pytest.raises(DataTooLargeError):
        ds.default_backend_version("h200_sxm", "vllm", "next")
    assert manifests["3.0"]["path"] in transport.opened
    assert manifests["2.0"]["path"] not in transport.opened
    monkeypatch.delenv("AISIM_DATA_MAX_BYTES")
    assert ds.default_backend_version("h200_sxm", "vllm", "next") == "2.0"
    assert any(path.endswith("manifest.json") for path in transport.opened)
    assert not any(path.endswith("_perf.parquet") for path in transport.opened)
    before = list(transport.opened)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    assert ds.default_backend_version("h200_sxm", "vllm", "next") == "2.0"
    assert transport.opened == before


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("roots", [None, ["default"], ["default", "custom"]])
def test_reuse_only_next_reaches_snapshot_replay(tree, tmp_path, monkeypatch, command, roots):
    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database
    from tests.unit.test_recommend_state_snapshot import (
        _alias_prediction,
        _planner_request,
        _planner_run,
        _synthetic_alias_model,
        _synthetic_alias_snapshot,
    )

    (tree / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "1.0", previous: null}}\noverrides: {}\n'
    )
    reuse_only = tree / "data/h200_sxm/gemm/vllm/3.0"
    reuse_only.mkdir()
    shutil.copy(reuse_only.parent / "2.0/reuse.yaml", reuse_only)
    shutil.copy(PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml", tree)
    # Ordinary SDK discovery independently sees measured 2.0, not reuse-only 3.0.
    assert perf_database.get_version_slots("h200_sxm", "vllm", [str(tree)])["next"] == "2.0"
    published = tmp_path / "published"
    _build(tree, published)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    # Recommend revalidates the request in a fresh worker. A local published
    # source survives that handoff without relying on the parent's test transport.
    monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "2.0", backend="vllm")
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="next")
    if roots is not None:
        custom = tmp_path / "custom"
        custom.mkdir()
        raw["engine"]["systems_paths"] = [str(custom) if root == "custom" else root for root in roots]
    if command == "recommend":
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        metrics = candidate.metrics
    else:
        spec = prediction_to_replay_spec(_alias_prediction(raw))
        assert spec.backend_deployment.backend_version == "2.0"
        runner = EngineReplayRunnerFactory().create(0)
        try:
            metrics = runner.run(spec).metrics
        finally:
            runner.close()
    assert metrics["completed_requests"] == 8
    # The independent one-leaf fitted forest costs 5 ms per pass.
    assert metrics["mean_tpot_ms"] == pytest.approx(5.0)


@pytest.mark.parametrize("concrete", [False, True])
def test_restored_sdk_roots_keep_default_discovery_precedence(published, tmp_path, monkeypatch, concrete):
    from aisim_core.sdk import perf_database
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    root = ds.default_systems_path()
    perf_database.set_systems_paths([root] if concrete else "default")
    previous = perf_database.explicit_systems_paths()
    perf_database.set_systems_paths(None)
    perf_database.restore_systems_paths(previous)
    environment = tmp_path / "environment"
    environment.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(environment))
    expected = root if concrete else str(environment)
    assert _resolve_forward_pass_systems_paths(()) == [expected]
    assert perf_database.hardware_systems_paths()[0] == expected


@pytest.mark.parametrize("legacy", [False, True])
def test_fleet_sums_each_transfers_larger_charge(legacy):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from aisim_core.data.fetch import _ReceivedStream

    barrier = Barrier(2)

    class Transport:
        received_bytes = 0

        def open_file(self, repo, sha, path):
            stream = _ReceivedStream()

            def chunks():
                if not legacy:
                    barrier.wait(timeout=10)
                stream.progress.received_bytes = 80 if path == "first" else 130
                self.received_bytes += stream.received_bytes
                yield b"x" * 100

            stream.iterator = chunks()
            return stream.iterator if legacy else stream

    counted = ds._FleetCountingTransport(Transport())
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(lambda path: len(b"".join(counted.open_file("o/n", SHA, path))), ["first", "second"])) == [
            100,
            100,
        ]
    # Independent per-file lower bounds: 100 + 130; 80 must not cancel retry traffic.
    assert counted.downloaded_bytes == 230


@pytest.mark.parametrize("interrupted", [False, True])
def test_eager_fleet_transfers_keep_their_local_charge(interrupted):
    class Transport:
        received_bytes = 0

        def open_file(self, repo, sha, path):
            self.received_bytes += 80 if path == "first" else 130
            if interrupted and path == "second":
                raise OSError("failed before returning an iterator")
            return iter([b"x" * 100])

    counted = ds._FleetCountingTransport(Transport())
    assert len(b"".join(counted.open_file("o/n", SHA, "first"))) == 100
    if interrupted:
        with pytest.raises(OSError, match="before returning"):
            list(counted.open_file("o/n", SHA, "second"))
    else:
        assert len(b"".join(counted.open_file("o/n", SHA, "second"))) == 100
    assert counted.downloaded_bytes == 230


@pytest.mark.parametrize("workers", [1, 2])
def test_fleet_stops_queued_files_after_retry_overage(published, tmp_path, monkeypatch, workers):
    from aisim_core.data.fetch import Cache, Selection, plan

    cache = Cache(tmp_path / "limited")
    fleet = plan(
        Selection(category="op-latency", select_all=True),
        repo="o/n",
        revision=SHA,
        transport=DirTransport(published),
        cache=cache,
    )
    cap = fleet.uncached_bytes
    opened = []

    class Retried(DirTransport):
        received_bytes = 0

        def open_file(self, repo, sha, path):
            opened.append(path)
            data = (self.root / path).read_bytes()
            self.received_bytes += len(data) + cap
            yield data

    monkeypatch.setattr(ds, "_WORKERS", workers)
    transport = Retried(published)
    with pytest.raises(DataTooLargeError) as error:
        ds._fetch_all("o/n", SHA, cache, offline=False, max_bytes=cap, transport=transport)
    assert len(opened) == 1
    assert opened[0] in {f.path for f in fleet.uncached}
    assert error.value.uncached_bytes == transport.received_bytes > cap


def test_fleet_closes_legacy_iterator_when_cache_rejects_chunk(tmp_path):
    import subprocess
    import sys

    # A child process bounds the regression even if executor cleanup deadlocks.
    script = r"""
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from aisim_core.data import default_systems as ds
from aisim_core.data.fetch import Cache, IntegrityError, PlannedFile

started = Event()

class Legacy:
    received_bytes = 0
    def open_file(self, repo, sha, path):
        data = b"oversized"
        self.received_bytes += len(data)
        started.set()
        yield data

cache = Cache(sys.argv[1])
transport = ds._FleetCountingTransport(Legacy())
try:
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(ds._download, transport, cache, "o/n", "b" * 40,
                            PlannedFile("first", bytes=1, sha256=None, role="artifact", cached=False))
        assert started.wait(timeout=5)
        second = pool.submit(ds._download, transport, cache, "o/n", "b" * 40,
                             PlannedFile("second", bytes=1, sha256=None, role="artifact", cached=False))
        first.result()
except IntegrityError as error:
    assert "declared size" in str(error), error
else:
    raise AssertionError("oversized table was accepted")
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path / "cache")], check=True, timeout=20)


def test_buffered_fleet_overage_blocks_admission_while_consumer_is_still_reading():
    from aisim_core.data.fetch import PlannedFile, _ReceivedStream

    opened = []

    class Buffered:
        def open_file(self, repo, sha, path):
            opened.append(path)
            stream = _ReceivedStream()

            def chunks():
                stream.progress.received_bytes = 250  # includes a retry, before the first disk chunk
                yield b"x" * 100

            stream.iterator = chunks()
            return stream

    counted = ds._FleetCountingTransport(Buffered())
    counted.limit(200, [PlannedFile(path, 100, None, "artifact", False) for path in ("first", "second")])
    stream = counted.open_file("o/n", SHA, "first")
    try:
        assert len(next(stream)) == 100
        with pytest.raises(DataTooLargeError):
            list(counted.open_file("o/n", SHA, "second"))
    finally:
        stream.close()
    assert opened == ["first"]
    assert counted.downloaded_bytes == 250


def test_fleet_stops_already_admitted_streams_after_shared_overage():
    from aisim_core.data.fetch import PlannedFile, _ReceivedStream

    reads, closed = [], []

    class Buffered:
        def open_file(self, repo, sha, path):
            stream = _ReceivedStream()

            def chunks():
                try:
                    reads.append(path)
                    stream.progress.received_bytes = 101 if path == "retry" else 10
                    yield b"x" * 10
                    reads.append(path)
                    yield b"y" * 40
                finally:
                    closed.append(path)

            stream.iterator = chunks()
            return stream

    counted = ds._FleetCountingTransport(Buffered())
    counted.limit(100, [PlannedFile(path, 50, None, "artifact", False) for path in ("peer", "retry")])
    peer, retry = [counted.open_file("o/n", SHA, path) for path in ("peer", "retry")]
    try:
        # Interleave two in-flight transfers: both have passed admission and
        # yielded a chunk before either consumer asks for the remainder.
        assert next(peer) == b"x" * 10
        assert next(retry) == b"x" * 10
        for stream in (peer, retry):
            with pytest.raises(DataTooLargeError):
                next(stream)
    finally:
        peer.close()
        retry.close()
    assert reads == ["peer", "retry"]
    assert sorted(closed) == ["peer", "retry"]
    assert counted.downloaded_bytes == 111
    assert counted._reserved == 0


def test_rejected_queued_download_preserves_a_concurrently_cached_copy(tmp_path):
    import hashlib

    from aisim_core.data.fetch import Cache, PlannedFile

    payload = b"verified concurrent download"
    planned = PlannedFile("table", len(payload), hashlib.sha256(payload).hexdigest(), "artifact", False)
    cache = Cache(tmp_path / "cache")
    # The plan saw a miss, then another request installed the verified object.
    target, _ = cache.store("o/n", SHA, planned.path, [payload], planned)

    class Unopened:
        def open_file(self, *args):
            pytest.fail("over-budget admission must precede the transport")

    transport = ds._FleetCountingTransport(Unopened())
    transport.limit(0, [planned])
    with pytest.raises(DataTooLargeError):
        ds._download(transport, cache, "o/n", SHA, planned)
    assert target.read_bytes() == payload
    assert cache.valid("o/n", SHA, planned.path, planned)
    assert not list(target.parent.glob("*.part"))


def test_composed_policy_cache_matches_request_revision(monkeypatch):
    import os

    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    settings = (*ds._settings(os.environ), None)
    monkeypatch.setattr(ds, "_resolved", {settings: ("a" * 40, "/stale-root")})
    with data_download_budget(revisions=(("o/n", "main", SHA),)):
        assert ds.resolved_default_systems_path() is None
        ds._resolved[settings] = (SHA, "/matching-root")
        assert ds.resolved_default_systems_path() == "/matching-root"


def test_composed_policy_probe_does_not_resolve_a_symbolic_ref(published, monkeypatch):
    from aisim_core.data import fetch

    transport = DirTransport(published)
    monkeypatch.setenv(ds.DATASET_ENV, "o/n@branch")
    monkeypatch.setattr(fetch, "HfTransport", lambda: transport)
    with data_download_budget():
        root = ds.default_systems_path()

    def unavailable(*args, **kwargs):
        pytest.fail("cache probe attempted live ref resolution")

    monkeypatch.setattr(transport, "resolve_revision", unavailable)
    monkeypatch.setattr(ds, "_resolved_pin", unavailable)
    assert ds.resolved_default_systems_path() == root
    # A request that already pinned a newer revision must not reuse this root.
    with data_download_budget():
        assert ds.resolved_default_systems_path() is None
    with data_download_budget(revisions=(("o/n", "branch", "a" * 40),)):
        assert ds.resolved_default_systems_path() is None
    assert ds.resolved_default_systems_path() == root


@pytest.mark.parametrize("damage", ["embedded", "declared", "empty_support", "unindexed_remote"])
def test_snapshot_policy_preserves_integrity_guards(published, tmp_path, monkeypatch, damage):
    import hashlib

    import pyarrow.parquet as pq

    category_path = published / "catalog/op-latency.json"
    category = json.loads(category_path.read_bytes())
    if damage != "declared":
        category.pop("support")
    if damage == "empty_support":
        category["support"] = []
    if damage in {"embedded", "declared"}:
        path = published / "data/op-latency/query_versions.parquet"
        table = pq.read_table(path)
        metadata = dict(table.schema.metadata)
        if damage == "embedded":
            metadata[b"aisim.source_sha256"] = b"0" * 64
        else:
            # Keep the embedded YAML/checksum valid: the category's declared
            # digest must independently reject this edited Parquet file.
            metadata[b"edited"] = b"unindexed change"
        pq.write_table(table.replace_schema_metadata(metadata), path)
    category_path.write_text(json.dumps(category))
    dataset_path = published / "catalog/dataset.json"
    dataset = json.loads(dataset_path.read_bytes())
    dataset["categories"]["op-latency"]["index"].update(
        bytes=category_path.stat().st_size, sha256=hashlib.sha256(category_path.read_bytes()).hexdigest()
    )
    dataset_path.write_text(json.dumps(dataset))
    if damage == "unindexed_remote":
        monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: DirTransport(published))
    else:
        monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    with pytest.raises(MissingDataError):
        ds.default_backend_version("h200_sxm", "vllm", "current")


def test_embedded_and_composed_policy_reject_duplicate_keys(tree, tmp_path, monkeypatch):
    from aisim_core.sdk.perf_database import get_version_slots

    policy_path = tree / "query_versions.yaml"
    policy_path.write_text(policy_path.read_text().replace('current: "2.0"', 'current: "1.0", current: "2.0"'))
    published = tmp_path / "duplicate-policy"
    _build(tree, published)
    monkeypatch.setenv(ds.LOCAL_ENV, str(published))

    # Publication checksums are valid. Both the embedded snapshot policy and
    # the same YAML reconstructed beside the operation tables must reject it.
    with pytest.raises(MissingDataError, match="duplicate YAML key"):
        ds.default_backend_version("h200_sxm", "vllm", "current")
    root = ds.default_systems_path()
    with pytest.raises(ValueError, match="duplicate YAML key"):
        get_version_slots("h200_sxm", "vllm", [root], snapshot_backed=True)


@pytest.mark.parametrize("probe", [False, True, "understated"])
def test_legacy_lookup_files_obey_fleet_cap(published, tmp_path, probe):
    from aisim_core.data.fetch import Cache, Selection, plan

    # Legacy catalogs omit support; the complete lookup tables are downloaded
    # separately after the operation fleet. Warm metadata to isolate their cost.
    catalog_path = published / "catalog/dataset.json"
    catalog = json.loads(catalog_path.read_bytes())
    index_ref = catalog["categories"]["op-latency"]["index"]
    index_path = published / index_ref["path"]
    index = json.loads(index_path.read_bytes())
    index.pop("support", None)
    index_path.write_text(json.dumps(index))
    import hashlib

    index_ref.update(bytes=index_path.stat().st_size, sha256=hashlib.sha256(index_path.read_bytes()).hexdigest())
    catalog_path.write_text(json.dumps(catalog))
    cache = Cache(tmp_path / "legacy-cache")
    fleet = plan(
        Selection(category="op-latency", select_all=True),
        repo="o/n",
        revision=SHA,
        cache=cache,
        transport=DirTransport(published),
    )
    for path in ds._LOOKUP_FILES:
        cached = cache.path_for("o/n", SHA, path)
        cached.unlink(missing_ok=True)
    cap = fleet.uncached_bytes

    class Legacy(DirTransport):
        def file_size(self, repo, sha, path):
            if probe == "understated":
                return 0
            return (self.root / path).stat().st_size if probe else None

    source = Legacy(published)
    counted = ds._FleetCountingTransport(source)
    with pytest.raises(DataTooLargeError):
        ds._fetch_all("o/n", SHA, cache, offline=False, max_bytes=cap, transport=counted)
    lookups_opened = [path for path in source.opened if path in ds._LOOKUP_FILES]
    reject_before_open = probe is True
    assert lookups_opened == ([] if reject_before_open else [ds._LOOKUP_FILES[0]])
    assert counted.downloaded_bytes == cap + (
        0 if reject_before_open else (published / ds._LOOKUP_FILES[0]).stat().st_size
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_hardware_marker_follows_environment_after_cache_change(tmp_path, monkeypatch, explicit):
    from aisim_core.sdk import perf_database as db

    old, current = tmp_path / "old", tmp_path / "current"
    old.mkdir()
    current.mkdir()
    monkeypatch.setattr(db, "_SYSTEMS_PATHS", None)
    monkeypatch.setattr(db, "_default_systems_path", lambda: str(old))
    db.set_systems_paths([str(old)] if explicit else "default")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "new-cache"))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(current))
    ds.clear_default_systems_cache()
    assert db.hardware_systems_paths()[0] == str(old if explicit else current)


def test_warm_symbolic_default_survives_revision_endpoint_outage(published, monkeypatch):
    class OutageTransport(DirTransport):
        unavailable = False

        def resolve_revision(self, *args):
            if self.unavailable:
                raise ConnectionError("revision endpoint unavailable")
            return SHA

    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    transport = OutageTransport(published)
    first = ds.default_systems_path(transport=transport)
    transport.unavailable = True
    assert ds.default_systems_path(transport=transport) == first
    assert Path(first, "h200_sxm.yaml").is_file()
    # New requests still resolve symbolic refs rather than freezing a process cache.
    with data_download_budget(), pytest.raises(ConnectionError, match="endpoint unavailable"):
        ds.default_systems_path(transport=transport)


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("source", ["local", "remote"])
def test_next_reuses_cached_measurement_without_unrelated_fleet_manifests(tree, tmp_path, monkeypatch, offline, source):
    from aisim_core.data.fetch import Cache, Selection, fetch

    (tree / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: '1.0', previous: null}}\noverrides: {}\n"
    )
    other = tree / "data/b200_sxm/gemm/vllm/2.0"
    other.mkdir(parents=True)
    shutil.copyfile(tree / "data/h200_sxm/gemm/vllm/2.0/other_perf.parquet", other / "other_perf.parquet")
    published = tmp_path / "published-next"
    _build(tree, published)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert ds.default_backend_version("h200_sxm", "vllm", "current") == "1.0"
    # Fetch only H200's newest measurements, leaving B200's manifest absent.
    fetch(
        Selection(category="op-latency", hardware="h200_sxm", framework_version="2.0"),
        repo="o/n",
        revision=SHA,
        transport=transport,
        cache=Cache(tmp_path / "cache"),
    )
    if source == "local":
        local = Cache(tmp_path / "cache").commit_root("o/n", SHA)
        monkeypatch.setenv(ds.LOCAL_ENV, str(local))
    before = list(transport.opened)
    if offline:
        monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    assert ds.default_backend_version("h200_sxm", "vllm", "next") == "2.0"
    if source == "local":
        from aisim_core.data.ensure import pinned_backend_version

        monkeypatch.setenv("AISIM_DATA_LOCAL", str(local))
        monkeypatch.setenv("AISIM_DATA_CATEGORIES", "op-latency")
        assert pinned_backend_version("h200_sxm", "vllm", "next") == "2.0"
    assert transport.opened == before
    assert not any("b200_sxm" in path for path in transport.opened)


@pytest.mark.parametrize("source", ["local", "remote"])
@pytest.mark.parametrize("damage", ["missing-newer", "corrupt-same-release", "directory-same-release"])
def test_selective_local_next_requires_complete_newer_evidence(tree, tmp_path, monkeypatch, damage, source):
    from aisim_core.data.fetch import Cache, IntegrityError, Selection, fetch

    (tree / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: '1.0', previous: null}}\noverrides: {}\n"
    )
    version = "3.0" if damage == "missing-newer" else "2.0"
    other = tree / f"data/b200_sxm/gemm/vllm/{version}"
    other.mkdir(parents=True)
    shutil.copyfile(tree / "data/h200_sxm/gemm/vllm/2.0/other_perf.parquet", other / "other_perf.parquet")
    published = tmp_path / "published-incomplete"
    _build(tree, published)
    cache = Cache(tmp_path / "cache")
    fetch(
        Selection(category="op-latency", hardware="h200_sxm", framework_version="2.0"),
        repo="o/n",
        revision=SHA,
        transport=DirTransport(published),
        cache=cache,
    )
    local = cache.commit_root("o/n", SHA)
    if damage != "missing-newer":
        index = json.loads((published / "catalog/op-latency.json").read_text())
        entry = next(entry for entry in index["entries"] if entry["identity"]["hardware"] == "b200_sxm")
        manifest = local / entry["manifest"]["path"]
        manifest.parent.mkdir(parents=True, exist_ok=True)
        if damage == "directory-same-release":
            manifest.mkdir()
        else:
            manifest.write_text("corrupt")
    if source == "local":
        monkeypatch.setenv(ds.LOCAL_ENV, str(local))
    else:
        monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    error = IntegrityError if source == "remote" and damage != "missing-newer" else MissingDataError
    with pytest.raises(
        error, match="not fully cached|integrity mismatch|missing dataset artifact|cached manifest failed"
    ):
        ds.default_backend_version("h200_sxm", "vllm", "next")


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("replace_catalog", [False, True])
def test_default_policy_read_is_bound_to_captured_local_catalog(
    published, tmp_path, monkeypatch, mixed, replace_catalog
):
    monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    original = ds._default_pin

    def captured(settings):
        pin = original(settings)
        if replace_catalog:
            path = published / "catalog/dataset.json"
            # A valid replacement with different bytes must not be served
            # under the revision captured just before this publication.
            path.write_text(json.dumps(json.loads(path.read_bytes()), indent=2))
        return pin

    monkeypatch.setattr(ds, "_default_pin", captured)
    kwargs = {"extra_roots": (str(tmp_path),)} if mixed else {}
    if replace_catalog:
        with pytest.raises(MissingDataError, match="catalog changed.*retry"):
            ds.default_backend_version("h200_sxm", "vllm", "current", **kwargs)
    else:
        assert ds.default_backend_version("h200_sxm", "vllm", "current", **kwargs) == "2.0"


@pytest.mark.parametrize("default_first", [False, True])
def test_mixed_default_next_refreshes_custom_fleet_per_request(tree, tmp_path, monkeypatch, default_first):
    from aisim_core.sdk import perf_database
    from aisim_core.sdk.version_policy import resolve_estimator_policy_alias

    (tree / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: '1.0', previous: null}}\noverrides: {}\n"
    )
    published = tmp_path / "published"
    _build(tree, published)
    monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    custom = tmp_path / "custom"
    custom.mkdir()
    (custom / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\n")
    roots = ["default", str(custom)] if default_first else [str(custom), "default"]
    perf_database._derive_fleet_next.cache_clear()

    def resolve():
        config = {"system": "h200_sxm", "backend": "vllm", "backend_version": "next", "systems_paths": roots}
        resolve_estimator_policy_alias(config, "decode")
        return config["backend_version"]

    def measure(version):
        path = custom / "data/h200_sxm/gemm/vllm" / version / "gemm_perf.parquet"
        path.parent.mkdir(parents=True)
        path.touch()  # Fleet presence only; these synthetic tables are never priced.

    measure("9.0")
    assert resolve() == "9.0"
    with data_download_budget():
        assert resolve() == "9.0"
        measure("10.0")
        # Nested resolution must retain the enclosing request's evidence.
        assert resolve() == "9.0"
    assert resolve() == "10.0"


@pytest.mark.parametrize("same_source", [False, True])
@pytest.mark.parametrize("clear_memory_cache", [False, True])
def test_legacy_local_policy_cannot_reuse_a_different_composed_lookup(
    tree, published, tmp_path, monkeypatch, same_source, clear_memory_cache
):
    import hashlib

    # Model a supported legacy publication: manifests remain pinned, lookups
    # carry their embedded checksums but are absent from the category index.
    catalog_path = published / "catalog/dataset.json"
    catalog = json.loads(catalog_path.read_bytes())
    reference = catalog["categories"]["op-latency"]["index"]
    index_path = published / reference["path"]
    index = json.loads(index_path.read_bytes())
    index.pop("support")
    index_path.write_text(json.dumps(index))
    reference.update(sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(), bytes=index_path.stat().st_size)
    catalog_path.write_text(json.dumps(catalog))
    monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    first = Path(ds.default_systems_path())
    original_lookup = (first / "query_versions.yaml").read_bytes()
    assert ds.default_backend_version("h200_sxm", "vllm", "current") == "2.0"

    second = published if same_source else tmp_path / "second"
    if not same_source:
        shutil.copytree(published, second)
    policy = tree / "query_versions.yaml"
    policy.write_text(policy.read_text().replace("2.0", "1.0"))
    replacement = tmp_path / "replacement"
    _build(tree, replacement)
    shutil.copyfile(
        replacement / "data/op-latency/query_versions.parquet",
        second / "data/op-latency/query_versions.parquet",
    )
    assert (second / "catalog/dataset.json").read_bytes() == catalog_path.read_bytes()
    monkeypatch.setenv(ds.LOCAL_ENV, str(second))
    if clear_memory_cache:
        ds.clear_default_systems_cache()
    assert ds.default_backend_version("h200_sxm", "vllm", "current") == "1.0"
    with pytest.raises(MissingDataError, match="legacy local query_versions differs"):
        ds.default_systems_path()
    assert (first / "query_versions.yaml").read_bytes() == original_lookup


def test_mixed_default_frozen_next_rejects_before_reading_catalog(tmp_path, monkeypatch):
    from aisim_core.sdk.perf_database import NoQueryableVersionsError
    from aisim_core.sdk.version_policy import resolve_estimator_policy_alias

    custom = tmp_path / "custom"
    custom.mkdir()
    (custom / "query_versions.yaml").write_text(
        "defaults: {vllm: {current: '2.0'}}\noverrides: {a100_sxm: {vllm: {current: '1.0'}}}\n"
    )
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    config = {
        "system": "a100_sxm",
        "backend": "vllm",
        "backend_version": "next",
        "systems_paths": [str(custom), "default"],
    }
    with pytest.raises(NoQueryableVersionsError, match="next"):
        resolve_estimator_policy_alias(config, "decode")
