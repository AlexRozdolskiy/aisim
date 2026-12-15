# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ensure_data with fake transports: cold cache, warm offline, threshold, precise errors."""

import hashlib
import json
import shutil
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import create_autospec

import pytest

from aisim_core.data import Identity, configuration_id
from aisim_core.data import ensure as ensure_mod
from aisim_core.data.ensure import (
    DataConflictError,
    DataPin,
    DataTooLargeError,
    MissingDataError,
    ensure_data,
    pin_from_environment,
)
from aisim_core.data.fetch import Cache, Selection
from aisim_core.data.loaders import FpmData, FpmLoader
from tests.unit.data.test_fetch import REPO, SHA, FakeTransport, _artifact_json, build_repo

pytestmark = pytest.mark.unit

CONFIG = {"system": "h200", "backend": "vllm", "backend_version": "0.1", "model": "m1"}
PROFILE_BYTES = b'{"retained_files": []}'
PROFILE_SHA = hashlib.sha256(PROFILE_BYTES).hexdigest()


@pytest.fixture(autouse=True)
def stub_prepare(monkeypatch):
    """Skip the Rust readiness check; the loader's verification still runs."""
    calls = []

    def load(self, root, manifest_path, *, output_dir=None, config=None):
        calls.append(output_dir)
        manifest = self.read_manifest(root, manifest_path, config)
        output_dir.mkdir(parents=True)
        profile = next((a for a in manifest.artifacts if a.role == "execution-profile"), None)
        if profile is not None:
            shutil.copyfile(root / profile.path, output_dir / "profile.json")
        for artifact in manifest.artifacts:
            if artifact.runtime_path is not None:
                target = output_dir / "systems" / artifact.runtime_path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / artifact.path, target)
        prepared = {
            "systems_paths": [str(output_dir / "systems")],
            "estimation_mode": "op_level",
            "enable_shared_layer": False,
            "estimator_config": {
                "op_level": {
                    "execution_profile": {
                        "path": str(output_dir / "profile.json"),
                        "sha256": profile.sha256 if profile is not None else "f" * 64,
                    }
                },
                "correction": {"enabled": False},
            },
        }
        (output_dir / "config.json").write_text(json.dumps(prepared))
        return FpmData(manifest, config=prepared)

    monkeypatch.setattr(FpmLoader, "load", load)
    return calls


@pytest.fixture
def files(tmp_path):
    files = build_repo(tmp_path)
    index = json.loads(files["catalog/fpm.json"])
    for entry in index["entries"]:
        path = entry["manifest"]["path"]
        manifest = json.loads(files[path])
        manifest["artifacts"][0]["runtime_path"] = "data/h200/vllm/0.1/data.parquet"
        profile_path = str(Path(path).with_name("profile.json"))
        files[profile_path] = PROFILE_BYTES
        profile = _artifact_json("profile", profile_path, PROFILE_BYTES, format="json", schema="unversioned")
        profile["role"] = "execution-profile"
        manifest["artifacts"].append(profile)
        files[path] = json.dumps(manifest).encode()
        entry["manifest"] = _artifact_json("m", path, files[path], format="json", schema="aisim-artifact-manifest/v1")
    files["catalog/fpm.json"] = json.dumps(index).encode()
    dataset = json.loads(files["catalog/dataset.json"])
    dataset["categories"]["fpm"]["index"] = _artifact_json(
        "i", "catalog/fpm.json", files["catalog/fpm.json"], format="json", schema="aisim-category-index/v1"
    )
    files["catalog/dataset.json"] = json.dumps(dataset).encode()
    return files


def pin(tmp_path, **kw):
    kw.setdefault("categories", ("fpm",))  # these tests exercise FPM data; the default pin names op-latency
    return DataPin(repo=REPO, revision=SHA, cache_dir=tmp_path / "cache", **kw)


def test_no_pin_is_a_noop():
    out = ensure_data(CONFIG, None)
    assert out.config == CONFIG and out.datasets == {}


@pytest.mark.parametrize("scope", ["fresh", "nested", "shared"])
@pytest.mark.parametrize("revision,sha", [(SHA, "b" * 40), ("main", "main"), ("main", "a" * 39), ("main", None)])
def test_replay_revision_metadata_rejects_invalid_immutable_pins(scope, revision, sha):
    from aisim_core.data.ensure import data_download_budget, resolved_data_revisions, shared_data_download_budget

    with nullcontext() if scope == "fresh" else data_download_budget():
        ledger = shared_data_download_budget() if scope == "shared" else None
        with (
            pytest.raises(DataConflictError, match="full commit SHA|remap an explicit SHA"),
            data_download_budget(revisions=((REPO, "valid", SHA), (REPO, revision, sha)), shared_path=ledger),
        ):
            pytest.fail("invalid replay metadata reached dataset preparation")
        assert resolved_data_revisions() is None
        with data_download_budget(revisions=((REPO, "main", SHA), (REPO, SHA, SHA)), shared_path=ledger):
            assert resolved_data_revisions() == ((REPO, SHA, SHA), (REPO, "main", SHA))


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("cache_form", ["relative", "default", "distinct"])
def test_request_allowance_uses_the_effective_cache_root(tmp_path, files, monkeypatch, shared, cache_form):
    from dataclasses import replace

    from aisim_core.data.ensure import data_download_budget, shared_data_download_budget

    cap = ensure_data(CONFIG, pin(tmp_path / "measure"), transport=FakeTransport(files)).downloaded_bytes
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    first = pin(tmp_path, max_bytes=cap)
    second = replace(
        first, cache_dir={"relative": Path("cache"), "default": None, "distinct": tmp_path / "other"}[cache_form]
    )
    transport = FakeTransport(files)
    with data_download_budget():
        if shared:
            shared_data_download_budget()
        assert ensure_data(CONFIG, first, transport=transport).downloaded_bytes == cap
        if cache_form == "distinct":
            assert ensure_data(CONFIG, second, transport=transport).downloaded_bytes == cap
        else:
            assert ensure_data(CONFIG, second, transport=transport).downloaded_bytes == 0
            with pytest.raises(DataTooLargeError):
                ensure_data({**CONFIG, "model": "m2"}, second, transport=transport)
            assert sum(len(files[path]) for path in transport.opened) == cap


def test_cold_revision_lookup_does_not_block_cached_pins_and_uses_first_publisher(tmp_path, files):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    from threading import Event

    from aisim_core.data.ensure import (
        _fetch_pinned,
        _resolved_pin,
        data_download_budget,
        shared_data_download_budget,
    )
    from aisim_core.data.fetch import fetch

    cached = pin(tmp_path)
    selection = Selection(category="fpm", hardware="h200", model="m1")
    fetch(selection, repo=REPO, revision=SHA, transport=FakeTransport(files), cache=Cache(cached.cache_dir))
    symbolic = replace(cached, revision="main")
    entered, release = Event(), Event()

    class Slow(FakeTransport):
        def resolve_revision(self, repo, revision):
            entered.set()
            assert release.wait(30)
            return "b" * 40

    with data_download_budget():
        ledger = shared_data_download_budget()

        def resolve(source, transport, *, read_cache=False):
            with data_download_budget(shared_path=ledger):
                resolved, transport = _resolved_pin(source, transport)
                if read_cache:
                    assert _fetch_pinned(selection, resolved, transport).downloaded_bytes == 0
                    assert transport.opened == []
                return resolved.revision

        with ThreadPoolExecutor(max_workers=2) as workers:
            slow = workers.submit(resolve, symbolic, Slow(files))
            try:
                assert entered.wait(10)
                # This fully cached, different pin finishes while Hub is blocked.
                assert workers.submit(resolve, cached, FakeTransport(files), read_cache=True).result(10) == SHA
                # A competing lookup publishes first, so even the slow lookup
                # must use its result rather than its own newer resolution.
                assert workers.submit(resolve, symbolic, FakeTransport(files)).result(10) == SHA
            finally:
                release.set()
            assert slow.result(10) == SHA
        assert resolve(symbolic, Slow(files)) == SHA


@pytest.mark.parametrize("scope", ["fresh", "nested", "shared"])
@pytest.mark.parametrize("commits", [(SHA, SHA), (SHA, "b" * 40), ("b" * 40, SHA)])
def test_request_rejects_conflicting_duplicate_revisions_before_admission(scope, commits):
    from aisim_core.data.ensure import data_download_budget, resolved_data_revisions, shared_data_download_budget

    first, second = commits
    revisions = ((REPO, "main", first), (REPO, "other", SHA), (REPO, "main", second))
    with nullcontext() if scope == "fresh" else data_download_budget():
        ledger = shared_data_download_budget() if scope == "shared" else None
        if first == second:
            with data_download_budget(revisions=revisions, shared_path=ledger):
                assert resolved_data_revisions() == ((REPO, "main", first), (REPO, "other", SHA))
        else:
            with (
                pytest.raises(DataConflictError, match=f"conflicting resolved dataset revisions for {REPO}@main"),
                data_download_budget(revisions=revisions, shared_path=ledger),
            ):
                pytest.fail("conflicting revisions reached request preparation")
            assert resolved_data_revisions() is None
            # A rejected input must not publish even its non-conflicting pins
            # to the enclosing request or the process-shared ledger.
            with data_download_budget(revisions=((REPO, "other", "c" * 40),), shared_path=ledger):
                assert resolved_data_revisions() == ((REPO, "other", "c" * 40),)
    assert resolved_data_revisions() is None


@pytest.mark.parametrize("failure", ["selection", "metadata", "artifact"])
def test_failed_fetches_keep_the_request_download_allowance(tmp_path, files, failure):
    from aisim_core.data.ensure import data_download_budget
    from aisim_core.data.fetch import TransferError

    total = ensure_data(CONFIG, pin(tmp_path / "measure"), transport=FakeTransport(files)).downloaded_bytes
    target = "catalog/fpm.json" if failure == "metadata" else "fpm/m1/data.parquet"
    partial = len(files[target]) // 2
    cap = total + partial // 2 if failure == "artifact" else total - 1

    class Interrupted(FakeTransport):
        received = 0
        interrupted = False

        def open_file(self, repo, sha, path):
            if failure != "selection" and path == target and not self.interrupted:
                self.interrupted = True
                self.received += partial
                yield files[path][:partial]
                raise TransferError("synthetic interrupted transfer")
            for chunk in super().open_file(repo, sha, path):
                self.received += len(chunk)
                yield chunk

    transport = Interrupted(files)
    limited = pin(tmp_path / "limited", max_bytes=cap)
    first = {**CONFIG, "model": "absent"} if failure == "selection" else CONFIG
    with data_download_budget():
        with pytest.raises(MissingDataError if failure == "selection" else TransferError):
            ensure_data(first, limited, transport=transport)
        consumed = transport.received
        assert consumed > 0
        with pytest.raises(DataTooLargeError) as error:
            ensure_data(CONFIG, limited, transport=transport)
        assert f"{transport.received} bytes of this pin were already charged" in str(error.value)
        assert "downloaded and cached" not in str(error.value)
        assert "selection is the rest" not in str(error.value)
        assert transport.received <= cap
    # A new independent request gets its own allowance and reuses valid files.
    ensure_data(CONFIG, limited, transport=transport)


@pytest.mark.parametrize("target", ["catalog/fpm.json", "fpm/m1/data.parquet"])
@pytest.mark.parametrize("reports_progress", [False, True])
def test_hub_failure_before_yield_keeps_the_request_download_allowance(
    tmp_path, files, monkeypatch, target, reports_progress
):
    from huggingface_hub import hf_hub_download

    from aisim_core.data.ensure import data_download_budget
    from aisim_core.data.fetch import HfTransport, TransferError

    total = ensure_data(CONFIG, pin(tmp_path / "measure"), transport=FakeTransport(files)).downloaded_bytes
    partial = len(files[target]) // 2 if reports_progress else len(files[target])
    cap = total + partial // 2
    received = 0
    interrupted = False

    def download(*, filename, local_dir, tqdm_class=None, **_):
        nonlocal received, interrupted
        # Hub reports received bytes before open_file can yield anything,
        # including transfers that fail inside hf_hub_download.
        with tqdm_class(total=len(files[filename]), disable=True) if tqdm_class else nullcontext() as progress:
            if filename == target and not interrupted:
                interrupted = True
                received += partial
                if progress is not None and reports_progress:
                    progress.update(partial)
                raise OSError("synthetic Hub connection failure before yielding")
            received += len(files[filename])
            if progress is not None:
                progress.update(len(files[filename]))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[filename])
        return str(path)

    # Bind against the installed Hub API so a permissive fake cannot hide an
    # unsupported keyword, including at the declared minimum dependency.
    monkeypatch.setattr("huggingface_hub.hf_hub_download", create_autospec(hf_hub_download, side_effect=download))
    monkeypatch.setattr(HfTransport, "file_size", lambda self, repo, sha, path: len(files[path]))
    transport = HfTransport(token=False)
    limited = pin(tmp_path / "limited", max_bytes=cap)
    with data_download_budget():
        with pytest.raises(TransferError if target.endswith(".parquet") else OSError, match="before yielding"):
            ensure_data(CONFIG, limited, transport=transport)
        with pytest.raises(DataTooLargeError) as error:
            ensure_data(CONFIG, limited, transport=transport)
        assert transport.received_bytes >= received
        assert f"{transport.received_bytes} bytes of this pin were already charged" in str(error.value)
        assert received <= cap
    # A new request can finish using the files verified before the failure.
    ensure_data(CONFIG, limited, transport=transport)


def test_interrupted_hub_http_buffer_exhausts_the_request_allowance(tmp_path, files, monkeypatch):
    from huggingface_hub import file_download

    from aisim_core.data.ensure import data_download_budget
    from aisim_core.data.fetch import HfTransport, TransferError

    http_client = getattr(file_download, "httpx2", None)
    if http_client is None:
        import httpx as http_client

    total = ensure_data(CONFIG, pin(tmp_path / "measure"), transport=FakeTransport(files)).downloaded_bytes
    target = "fpm/m1/data.parquet"
    received = 0
    interrupted = False

    class Body(http_client.SyncByteStream):
        def __init__(self, content, fail):
            self.content, self.fail = content, fail

        def __iter__(self):
            nonlocal received
            content = self.content[:15] if self.fail else self.content
            received += len(content)
            yield content
            if self.fail:
                raise OSError("HTTP buffered tail lost after progress")

    @contextmanager
    def response(*, url, **_):
        nonlocal interrupted
        content = files[url]
        fail = url == target and not interrupted
        interrupted |= fail
        with closing(
            http_client.Response(
                200,
                request=http_client.Request("GET", "https://example.invalid/" + url),
                headers={"Content-Length": str(len(content))},
                stream=Body(content, fail),
            )
        ) as stream:
            yield stream

    def download(*, filename, local_dir, tqdm_class, **_):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            file_download.http_get(filename, stream, expected_size=len(files[filename]), tqdm_class=tqdm_class)
        return str(path)

    monkeypatch.setattr(file_download.constants, "DOWNLOAD_CHUNK_SIZE", 8)
    monkeypatch.setattr(file_download, "http_stream_backoff", response)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(HfTransport, "file_size", lambda self, repo, sha, path: len(files[path]))
    transport = HfTransport(token=False)
    # The first 8 bytes trigger progress; 7 more arrive but are discarded.
    # Charging only progress would wrongly admit the second preparation.
    limited = pin(tmp_path / "limited", max_bytes=total + 9)
    with data_download_budget():
        with pytest.raises(TransferError, match="buffered tail"):
            ensure_data(CONFIG, limited, transport=transport)
        assert transport.received_bytes >= received
        before = received
        with pytest.raises(DataTooLargeError):
            ensure_data(CONFIG, limited, transport=transport)
        assert received == before
    # The conservative charge belongs only to the failed request.
    ensure_data(CONFIG, limited, transport=transport)


@pytest.mark.parametrize("incoming", [None, SHA, "b" * 40])
def test_replay_worker_retains_revisions_discovered_during_creation(tmp_path, files, monkeypatch, incoming):
    from dataclasses import replace
    from types import SimpleNamespace

    from aisim.sweeper import search
    from aisim_core.data.ensure import (
        _resolved_pin,
        data_download_budget,
        resolved_data_revisions,
        shared_data_download_budget,
    )

    symbolic = replace(pin(tmp_path), revision="main")
    transport = FakeTransport(files)
    resolves = []
    transport.resolve_revision = lambda *args: resolves.append(True) or (SHA if len(resolves) == 1 else "b" * 40)

    class Runner:
        def close(self):
            pass

    class Factory:
        def create(self, worker_id):
            assert _resolved_pin(symbolic, transport)[0].revision == SHA
            return Runner()

    observed = []

    def replay(*args):
        observed.append(_resolved_pin(symbolic, transport)[0].revision)
        return "replayed"

    monkeypatch.setattr(search, "_WORKER_CTX", {})
    monkeypatch.setattr(search, "_run_replay_detailed", replay)
    # The coordinator has not touched this repository; create() discovers it.
    with data_download_budget():
        ledger = shared_data_download_budget()
        assert resolved_data_revisions() is None
        search._init_worker(Factory(), data_budget=ledger)
        pins = None if incoming is None else ((REPO, "main", incoming),)
        if incoming not in (None, SHA):
            with pytest.raises(DataConflictError, match="conflicting resolved dataset revisions"):
                search._worker_eval(SimpleNamespace(data_revisions=pins))
            assert not observed
        else:
            assert search._worker_eval(SimpleNamespace(data_revisions=pins)) == "replayed"
            assert observed == [SHA]
    assert len(resolves) == 1
    assert search._WORKER_CTX["data_revisions"] == ((REPO, "main", SHA),)


@pytest.mark.parametrize("stage", ["init", "replay"])
def test_cold_replay_workers_share_first_revision_before_using_data(tmp_path, files, stage):
    import pickle
    import subprocess
    import sys
    from dataclasses import replace

    from aisim_core.data.ensure import (
        _resolved_pin,
        data_download_budget,
        resolved_data_revisions,
        shared_data_download_budget,
    )

    symbolic = replace(pin(tmp_path), revision="main")
    payload = tmp_path / "worker.pkl"
    script = """
import json, pickle, sys
from types import SimpleNamespace
from aisim.sweeper import search
from aisim_core.data.ensure import DataConflictError, _resolved_pin
from tests.unit.data.test_fetch import SHA, FakeTransport

pin, files, ledger = pickle.loads(open(sys.argv[1], 'rb').read())
transport = FakeTransport(files)
def resolve(*args):
    transport.resolves += 1
    return sys.argv[3]
transport.resolve_revision = resolve
observed = []
class Runner:
    def close(self): pass
    def prepare(self):
        observed.append(_resolved_pin(pin, transport)[0].revision)
class Factory:
    def create(self, worker_id):
        runner = Runner()
        if sys.argv[2] == 'init': runner.prepare()
        return runner
def replay(spec, runner, requirements):
    runner.prepare()
    return 'replayed'
search._run_replay_detailed = replay
pins = ((pin.repo, 'main', sys.argv[3]),) if sys.argv[4] == 'conflict' else None
try:
    search._init_worker(Factory(), data_budget=ledger, data_revisions=pins)
    assert search._worker_eval(SimpleNamespace(data_revisions=None)) == 'replayed'
    assert set(observed) == {SHA}, observed
    # A conflicting candidate must be rejected before any replay.
    before = list(observed)
    try:
        search._worker_eval(SimpleNamespace(data_revisions=((pin.repo, 'main', 'b' * 40),)))
    except DataConflictError:
        assert observed == before
    else:
        raise AssertionError('conflicting candidate replayed')
    outcome = 'replayed'
except DataConflictError:
    assert not observed  # initializer rejects a conflicting prepared identity
    outcome = 'conflict'
print(json.dumps({'outcome': outcome, 'revisions': observed, 'resolves': transport.resolves}))
"""
    with data_download_budget():
        ledger = shared_data_download_budget()
        assert resolved_data_revisions() is None
        payload.write_bytes(pickle.dumps((symbolic, files, ledger)))
        # No coordinator/spec pins. The upstream ref advances before a later
        # worker (or replacement pool) starts, but every runner must use SHA.
        for advertised, incoming, expected in (
            (SHA, "none", "replayed"),
            ("b" * 40, "none", "replayed"),
            ("b" * 40, "conflict", "conflict"),
        ):
            child = subprocess.run(
                [sys.executable, "-c", script, str(payload), stage, advertised, incoming],
                cwd=Path(__file__).resolve().parents[3],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert child.returncode == 0, child.stderr
            result = json.loads(child.stdout)
            assert result["outcome"] == expected
            assert result["resolves"] == int(advertised == SHA)
            assert result["revisions"] == ([SHA] * (2 if stage == "init" else 1) if expected == "replayed" else [])
        # Preparation after the pool also reuses the worker's first resolution.
        transport = FakeTransport(files)
        transport.resolve_revision = lambda *args: pytest.fail("coordinator resolved the ref again")
        assert _resolved_pin(symbolic, transport)[0].revision == SHA
        assert resolved_data_revisions() == ((REPO, "main", SHA),)
    assert not Path(ledger).exists()


def test_cold_cache_downloads_wires_config_and_reports_revision(tmp_path, files):
    transport = FakeTransport(files)
    out = ensure_data(CONFIG, pin(tmp_path), transport=transport)
    assert out.revisions == {"fpm": SHA}
    assert out.datasets["fpm"]["source"] == "hf-download"
    assert out.datasets["fpm"]["downloaded_bytes"] > 0
    assert out.config["estimator_config"]["op_level"]["execution_profile"] == {
        "path": str(_materialized_dir(tmp_path) / "profile.json"),
        "sha256": PROFILE_SHA,
    }
    assert out.config["systems_paths"][0].endswith("/systems")
    assert "fpm/m1/data.parquet" in transport.opened
    assert "fpm/m2/data.parquet" not in transport.opened  # selection excludes other models


def test_warm_cache_works_offline_with_zero_network(tmp_path, files, stub_prepare):
    ensure_data(CONFIG, pin(tmp_path), transport=FakeTransport(files))
    cold = FakeTransport(files)
    out = ensure_data(CONFIG, pin(tmp_path, offline=True), transport=cold)
    assert cold.opened == [] and cold.resolves == 0
    assert out.datasets["fpm"]["source"] == "hf-cache"
    assert out.revisions == {"fpm": SHA}
    # Online but warm: still no transfer.
    warm = FakeTransport(files)
    ensure_data(CONFIG, pin(tmp_path), transport=warm)
    assert warm.opened == []
    assert len(stub_prepare) == 1  # both intact warm calls bypass materialization


def test_offline_cold_cache_is_a_precise_error(tmp_path, files):
    with pytest.raises(MissingDataError, match=r"offline: .*not fully cached.*catalog/dataset.json") as e:
        ensure_data(CONFIG, pin(tmp_path, offline=True), transport=FakeTransport(files))
    assert e.value.to_dict()["error"] == "missing-data"


def test_over_threshold_refuses_with_size_and_command(tmp_path, files):
    transport = FakeTransport(files)
    with pytest.raises(DataTooLargeError) as e:
        ensure_data(CONFIG, pin(tmp_path, max_bytes=1), transport=transport)
    msg = str(e.value)
    assert str(e.value.uncached_bytes) in msg and "aisim data fetch --category fpm" in msg
    assert "--model m1" in msg and f"--revision {SHA}" in msg
    assert "fpm/m1/data.parquet" not in transport.opened  # nothing downloaded


def test_recovery_command_quotes_cache_path(tmp_path, files):
    with pytest.raises(DataTooLargeError) as e:
        ensure_data(
            CONFIG, pin(tmp_path / "my cache", max_bytes=1, categories=("fpm",)), transport=FakeTransport(files)
        )
    assert f"--cache-dir '{tmp_path / 'my cache' / 'cache'}'" in str(e.value)


def test_missing_data_is_precise_and_never_falls_back(tmp_path, files):
    with pytest.raises(MissingDataError, match=r"model=other.*system=h200|system=h200.*model=other"):
        ensure_data({**CONFIG, "model": "other"}, pin(tmp_path), transport=FakeTransport(files))


def test_omitted_topology_keeps_ambiguous_catalog_entries_explicit(tmp_path, files):
    index = json.loads(files["catalog/fpm.json"])
    ids = []
    for entry, tp in zip(index["entries"], (1, 4), strict=True):
        path = entry["manifest"]["path"]
        manifest = json.loads(files[path])
        identity = Identity.model_validate(
            {**manifest["identity"], "model": "m1", "parallelism": {"aggregated": {} if tp == 1 else {"tp": tp}}}
        )
        cfg_id = configuration_id("fpm", "execution-profile", identity)
        ids.append(cfg_id)
        manifest.update(configuration_id=cfg_id, identity=identity.model_dump())
        files[path] = json.dumps(manifest).encode()
        entry.update(
            configuration_id=cfg_id,
            identity=identity.model_dump(),
            manifest=_artifact_json("m", path, files[path], format="json", schema="aisim-artifact-manifest/v1"),
        )
    files["catalog/fpm.json"] = json.dumps(index).encode()
    dataset = json.loads(files["catalog/dataset.json"])
    dataset["categories"]["fpm"]["index"] = _artifact_json(
        "i", "catalog/fpm.json", files["catalog/fpm.json"], format="json", schema="aisim-category-index/v1"
    )
    files["catalog/dataset.json"] = json.dumps(dataset).encode()

    with pytest.raises(DataConflictError, match="2 fpm entries.*AISIM_DATA_CONFIGURATION"):
        ensure_data(CONFIG, pin(tmp_path), transport=FakeTransport(files))
    explicit = ensure_data({**CONFIG, "tp": 1}, pin(tmp_path), transport=FakeTransport(files))
    assert explicit.datasets["fpm"]["configuration_id"] == ids[0]
    pinned = ensure_data(CONFIG, pin(tmp_path, configuration_id=ids[1]), transport=FakeTransport(files))
    assert pinned.datasets["fpm"]["configuration_id"] == ids[1]


def test_local_override_needs_no_network_or_cache(tmp_path, files):
    root = tmp_path / "local"
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    out = ensure_data(CONFIG, DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "cache"))
    assert out.datasets["fpm"]["source"] == "local" and out.revisions["fpm"] == f"local:{root}"
    with pytest.raises(MissingDataError, match="no fpm data"):
        ensure_data(
            {**CONFIG, "model": "nope"}, DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "cache")
        )


def test_corrupt_local_file_is_an_error(tmp_path, files):
    root = tmp_path / "local"
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data if "m1/data" not in path else b"corrupt")
    with pytest.raises(MissingDataError, match="failed verification|unusable"):
        ensure_data(CONFIG, DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "cache"))


def test_user_pinned_profile_conflict(tmp_path, files):
    config = {**CONFIG, "estimator_config": {"op_level": {"execution_profile": {"sha256": "0" * 64}}}}
    with pytest.raises(DataConflictError, match="pins execution profile"):
        ensure_data(config, pin(tmp_path), transport=FakeTransport(files))


def test_pin_from_environment():
    assert pin_from_environment({}) is None
    p = pin_from_environment({"AISIM_DATASET": f"{REPO}@{SHA}", "AISIM_DATA_MAX_BYTES": "5", "AISIM_DATA_OFFLINE": "1"})
    assert (p.repo, p.revision, p.max_bytes, p.offline) == (REPO, SHA, 5, True)
    with pytest.raises(ValueError):
        pin_from_environment({"AISIM_DATASET": "no-revision"})


def test_environment_successor_alias_keeps_mapping_through_ensure(tmp_path, files):
    from aisim_core.data.repos import PUBLIC_REPO, RETIRED_FPM_REPO
    from tests.unit.data.test_fetch_regressions import _successor_files

    transport = FakeTransport(_successor_files(files))
    p = pin_from_environment(
        {
            "AISIM_DATASET": f"{RETIRED_FPM_REPO}@main",
            "AISIM_DATA_CATEGORIES": "fpm",
            "AISIM_DATA_CACHE": str(tmp_path / "cache"),
        }
    )
    result = ensure_data(CONFIG, p, transport=transport)
    assert result.datasets["fpm"]["repo"] == PUBLIC_REPO
    assert any(path.startswith("data/fpm/") for path in transport.opened)
    assert Path(result.config["estimator_config"]["op_level"]["execution_profile"]["path"]).is_file()


def test_symbolic_revision_is_pinned_across_nested_request_stages(tmp_path, files):
    from aisim_core.data.ensure import data_download_budget

    cap = ensure_data(CONFIG, pin(tmp_path / "measure"), transport=FakeTransport(files)).downloaded_bytes
    later = "b" * 40

    class Moving(FakeTransport):
        def __init__(self):
            super().__init__(files)
            self.commits = []

        def resolve_revision(self, repo, revision):
            self.resolves += 1
            return SHA if self.resolves == 1 else later

        def open_file(self, repo, sha, path):
            self.commits.append(sha)
            yield from super().open_file(repo, sha, path)

    transport = Moving()
    symbolic = DataPin(repo=REPO, revision="main", categories=("fpm",), cache_dir=tmp_path / "cache", max_bytes=cap)
    with data_download_budget():
        first = ensure_data(CONFIG, symbolic, transport=transport)
        with data_download_budget():
            warm = ensure_data(CONFIG, symbolic, transport=transport)
            assert warm.revisions == first.revisions == {"fpm": SHA}
            assert warm.downloaded_bytes == 0
            # Another model needs additional bytes. A moving ref must not
            # refresh the request's allowance or change its catalog.
            with pytest.raises(DataTooLargeError):
                ensure_data({**CONFIG, "model": "m2"}, symbolic, transport=transport)
    assert transport.resolves == 1
    assert set(transport.commits) == {SHA}
    assert sum(len(files[path]) for path in transport.opened) == cap
    with data_download_budget():
        assert ensure_data(CONFIG, symbolic, transport=transport).revisions == {"fpm": later}
    assert transport.resolves == 2


@pytest.mark.parametrize("enough", [False, True])
@pytest.mark.parametrize("stage", ["init", "replay"])
def test_replay_processes_share_preparation_download_allowance(tmp_path, files, enough, stage):
    import pickle
    import subprocess
    import sys
    from dataclasses import replace

    from aisim_core.data.ensure import data_download_budget, resolved_data_revisions, shared_data_download_budget

    measured = pin(tmp_path / "measure")
    first = ensure_data(CONFIG, measured, transport=FakeTransport(files)).downloaded_bytes
    extra = ensure_data({**CONFIG, "model": "m2"}, measured, transport=FakeTransport(files)).downloaded_bytes
    assert first > 0 and extra > 0
    limited = replace(pin(tmp_path / "limited", max_bytes=first + extra - int(not enough)), revision="main")
    payload = tmp_path / "worker.pkl"
    # The child exercises the actual Sweeper worker entry point. Its runner
    # deliberately discovers another model's artifact after preparation.
    script = """
import json, pickle, sys
from types import SimpleNamespace
from aisim.sweeper.search import _init_worker, _worker_eval
from aisim_core.data.ensure import EnsuredData, _fetch_pinned, _pin_download_budget, _resolved_pin
from aisim_core.data.fetch import Selection
from tests.unit.data.test_fetch import FakeTransport

pin, files, ledger, revisions = pickle.loads(open(sys.argv[1], 'rb').read())
transport = FakeTransport(files)
# The symbolic ref has advanced since the coordinator prepared the request.
transport.resolve_revision = lambda *args: 'b' * 40
observed = []
class Runner:
    def close(self): pass
    def prepare(self):
        out = EnsuredData(config={})
        resolved, _ = _resolved_pin(pin, transport)
        observed.append(resolved.revision)
        with _pin_download_budget(out, resolved):
            selection = Selection(category='fpm', model='m2', hardware='h200',
                                  framework='vllm', framework_version='0.1')
            _fetch_pinned(selection, resolved, transport, out)
    def run(self, spec):
        self.prepare()
        raise RuntimeError('artifact prepared')
class Factory:
    def create(self, worker_id):
        runner = Runner()
        if sys.argv[2] == 'init': runner.prepare()
        return runner
try:
    _init_worker(Factory(), data_budget=ledger, data_revisions=revisions)
    reason = _worker_eval(SimpleNamespace(data_revisions=revisions)).reason
except Exception as exc:
    reason = str(exc)
print(json.dumps({'reason': reason, 'revisions': observed, 'bytes': sum(len(files[p]) for p in transport.opened),
                  'artifacts': [p for p in transport.opened if p.endswith('data.parquet')]}))
"""
    with data_download_budget():
        ensure_data(CONFIG, limited, transport=FakeTransport(files))
        ledger = shared_data_download_budget()
        revisions = resolved_data_revisions()
        assert revisions == ((REPO, "main", SHA),)
        payload.write_bytes(pickle.dumps((limited, files, ledger, revisions)))
        workers = [
            subprocess.Popen(
                [sys.executable, "-c", script, str(payload), stage],
                cwd=Path(__file__).resolve().parents[3],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(2)
        ]
        results = []
        for worker in workers:
            stdout, stderr = worker.communicate(timeout=60)
            assert worker.returncode == 0, stderr
            results.append(json.loads(stdout))
        assert first + sum(result["bytes"] for result in results) <= limited.max_bytes
        if enough:
            assert all(result["revisions"] == [SHA] * (2 if stage == "init" else 1) for result in results)
            assert all(result["reason"].endswith("RuntimeError: artifact prepared") for result in results), results
            assert sum(result["bytes"] for result in results) == extra
        else:
            assert all("AISIM_DATA_MAX_BYTES" in result["reason"] for result in results), results
            assert all(result["artifacts"] == [] for result in results)
    assert not Path(ledger).exists()


@pytest.mark.parametrize("nested_cap", [None, 100, 200])
def test_killed_download_worker_keeps_its_reservation_and_releases_lock(tmp_path, files, nested_cap):
    import subprocess
    import sys

    from aisim_core.data.ensure import data_download_budget, shared_data_download_budget

    with data_download_budget():
        ledger = shared_data_download_budget()
        limited = pin(tmp_path, max_bytes=100)
        # Abrupt exit skips Python finally blocks, as a replay timeout does.
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import os, sys
from dataclasses import replace
from pathlib import Path
from aisim_core.data.ensure import DataPin, EnsuredData, _CountingTransport, _pin_download_budget, data_download_budget
class KilledTransfer:
    def open_file(self, *args):
        os._exit(17)
        yield
def transfer(out):
    list(_CountingTransport(KilledTransfer(), out._reserve_download).open_file('', '', ''))
with data_download_budget(shared_path=sys.argv[1]):
    pin = DataPin(repo=sys.argv[2], revision=sys.argv[3], cache_dir=Path(sys.argv[4]),
                  categories=('fpm',), max_bytes=100)
    with _pin_download_budget(out := EnsuredData(config={}), pin):
        if sys.argv[5] != 'None':
            with _pin_download_budget(nested := EnsuredData(config={}), replace(pin, max_bytes=int(sys.argv[5]))):
                transfer(nested)
        transfer(out)
""",
                ledger,
                limited.repo,
                limited.revision,
                str(limited.cache_dir),
                str(nested_cap),
            ],
            timeout=60,
        )
        assert child.returncode == 17
        reserved = max(100, nested_cap or 0)
        with pytest.raises(DataTooLargeError, match=f"{reserved} bytes of this pin were already charged"):
            ensure_data(CONFIG, limited, transport=FakeTransport(files))


def test_worker_killed_during_cache_verification_leaves_allowance_available(tmp_path, files):
    import pickle
    import subprocess
    import sys

    from aisim_core.data.ensure import data_download_budget, shared_data_download_budget

    source = pin(tmp_path)
    ensure_data(CONFIG, source, transport=FakeTransport(files))
    payload = tmp_path / "worker.pkl"
    payload.write_bytes(pickle.dumps((source, CONFIG)))
    with data_download_budget():
        ledger = shared_data_download_budget()
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import os, pickle, sys
from aisim_core.data.ensure import data_download_budget, ensure_data
from aisim_core.data.fetch import Cache
source, config = pickle.loads(open(sys.argv[2], 'rb').read())
def killed_verification(*args, **kwargs):
    os._exit(17)
Cache.valid = killed_verification
with data_download_budget(shared_path=sys.argv[1]):
    ensure_data(config, source)
""",
                ledger,
                str(payload),
            ],
            timeout=60,
        )
        assert child.returncode == 17
        assert not any(json.loads(Path(ledger).read_text()).values())
        # The next worker may fetch a previously uncached model on this pin.
        assert ensure_data({**CONFIG, "model": "m2"}, source, transport=FakeTransport(files)).downloaded_bytes > 0


def test_cached_unrelated_pin_does_not_wait_for_a_cold_pin_transfer(tmp_path, files):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from aisim_core.data.ensure import data_download_budget, shared_data_download_budget

    cold = pin(tmp_path / "cold")
    cached = pin(tmp_path / "cached")
    ensure_data(CONFIG, cached, transport=FakeTransport(files))
    started, release = Event(), Event()

    class BlockingTransport(FakeTransport):
        def open_file(self, repo, sha, path):
            started.set()
            assert release.wait(timeout=30)
            yield from super().open_file(repo, sha, path)

    def run(source, transport, ledger):
        with data_download_budget(shared_path=ledger):
            return ensure_data(CONFIG, source, transport=transport)

    with data_download_budget():
        ledger = shared_data_download_budget()
        with ThreadPoolExecutor(max_workers=2) as workers:
            transferring = workers.submit(run, cold, BlockingTransport(files), ledger)
            try:
                assert started.wait(timeout=10)
                warm = workers.submit(run, cached, FakeTransport(files), ledger).result(timeout=10)
                assert warm.downloaded_bytes == 0
            finally:
                release.set()
            downloaded = transferring.result(timeout=30).downloaded_bytes
        spent = json.loads(Path(ledger).read_text())
        assert sorted(spent.values()) == [0, downloaded]


def test_ensure_guard_blocks_recursion(tmp_path, files):
    seen = []
    real = FpmLoader.load

    def spy(self, *a, **k):
        from aisim_core.sdk.rust_engine_step import _ensure_dataset

        seen.append(ensure_mod.ensuring())
        # A consumer built while the dataset pin is active must not ensure the dataset again.
        assert _ensure_dataset(CONFIG, pin(tmp_path)) is None
        return real(self, *a, **k)

    FpmLoader.load = spy
    try:
        ensure_data(CONFIG, pin(tmp_path), transport=FakeTransport(files))
    finally:
        FpmLoader.load = real
    assert seen == [True] and not ensure_mod.ensuring()
    assert Cache(tmp_path / "cache").root.exists()


def test_check_manifest_accepts_fpm_execution_profile_only(tmp_path, files):
    from aisim_core.data import Manifest, check_manifest

    root = tmp_path / "r"
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    assert check_manifest(root, "fpm/m1/manifest.json").category == "fpm"
    doc = json.loads(files["fpm/m1/manifest.json"])
    assert Manifest.model_validate(doc).category == "fpm"


def test_the_over_budget_command_keeps_the_pinned_configuration_id(tmp_path, files):
    index = json.loads(files["catalog/fpm.json"])
    ids = [e["configuration_id"] for e in index["entries"]]
    assert len(ids) == 2  # both models match the hardware, so a command without the ID would fetch both
    with pytest.raises(DataTooLargeError) as e:
        ensure_data(CONFIG, pin(tmp_path, max_bytes=1, configuration_id=ids[0]), transport=FakeTransport(files))
    assert f"--configuration {ids[0]}" in str(e.value) and ids[1] not in str(e.value)


def test_an_fpm_dataset_republished_in_place_is_not_served_from_the_old_preparation(tmp_path):
    import pyarrow as pa

    from aisim_core.data.parquet import write_parquet
    from tests.unit.data.test_fetch import _repin

    files = build_repo(tmp_path)
    root = tmp_path / "local"

    def publish(files):
        for path, data in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(data)

    publish(files)
    local = DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "cache")
    first = ensure_data(CONFIG, local).config["systems_paths"][0]
    assert ensure_data(CONFIG, local).config["systems_paths"][0] == first  # unchanged content is reused
    # Corrected measurements: same identity and configuration ID, different table bytes and manifest digests.
    table = write_parquet(pa.table({"x": [7, 8, 9, 10]}), tmp_path / "new.parquet", "aisim.test/v1").read_bytes()
    files["fpm/m1/data.parquet"] = table
    manifest = json.loads(files["fpm/m1/manifest.json"])
    manifest["artifacts"][0].update(sha256=hashlib.sha256(table).hexdigest(), bytes=len(table), rows=4)
    files["fpm/m1/manifest.json"] = json.dumps(manifest).encode()
    _repin(files, "fpm/m1/manifest.json")
    publish(files)
    assert ensure_data(CONFIG, local).config["systems_paths"][0] != first


def _roots(tmp_path, fpm_bytes, op_bytes):
    fpm, op = tmp_path / "fpm-root", tmp_path / "op-root"
    for root, data in ((fpm, fpm_bytes), (op, op_bytes)):
        table = root / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet"
        table.parent.mkdir(parents=True)
        table.write_bytes(data)
    return fpm, op


@pytest.mark.parametrize("categories", [("fpm", "op-latency"), ("op-latency", "fpm")])
def test_overlapping_fpm_and_op_tables_conflict_whatever_the_category_order(tmp_path, monkeypatch, categories):
    fpm, op = _roots(tmp_path, b"fpm copy", b"op copy")

    def fake_ensure_category(out, category, pin, transport):
        roots = {"fpm": [str(fpm)], "op-latency": [str(op)]}
        out.config["systems_paths"] = roots[category] if category == "op-latency" else [*roots[category], "user"]
        out.roots[category] = roots[category]
        out.datasets[category] = {"configuration_id": "cfg-fpm", "configuration_ids": ["cfg-op-1", "cfg-op-2"]}

    monkeypatch.setattr(ensure_mod, "_ensure_category", fake_ensure_category)
    with pytest.raises(DataConflictError, match=r"cfg-fpm.*cfg-op-1, cfg-op-2.*gemm_perf"):
        ensure_data(CONFIG, DataPin(local_root=tmp_path, categories=categories))


@pytest.mark.parametrize("categories", [("fpm", "op-latency"), ("op-latency", "fpm")])
def test_identical_overlap_gives_the_same_roots_in_either_order(tmp_path, monkeypatch, categories):
    fpm, op = _roots(tmp_path, b"same", b"same")

    def fake_ensure_category(out, category, pin, transport):
        roots = {"fpm": [str(fpm)], "op-latency": [str(op)]}
        out.config["systems_paths"] = roots[category] if category == "op-latency" else [*roots[category], "user"]
        out.roots[category] = roots[category]
        out.datasets[category] = {"configuration_id": "cfg-fpm", "configuration_ids": ["cfg-op"]}

    monkeypatch.setattr(ensure_mod, "_ensure_category", fake_ensure_category)
    out = ensure_data(CONFIG, DataPin(local_root=tmp_path, categories=categories))
    assert out.config["systems_paths"] == [str(fpm), str(op)]


# ---------------------------------------------------------------- review regressions: pin validation and fetch budget


@pytest.mark.parametrize("value", [" , ", ",", " "])
def test_a_pin_without_categories_is_refused(monkeypatch, value):
    env = {"AISIM_DATASET": f"{REPO}@{SHA}", "AISIM_DATA_CATEGORIES": value}
    with pytest.raises(ValueError, match="at least one category"):
        pin_from_environment(env)
    with pytest.raises(ValueError, match="at least one category"):
        DataPin(repo=REPO, revision=SHA, categories=())


def test_the_revision_is_resolved_once_and_every_fetch_uses_that_commit(tmp_path, files):
    moved = "b" * 40

    class Moving(FakeTransport):
        def __init__(self, files):
            super().__init__(files, refs={"main": SHA})
            self.shas = set()

        def resolve_revision(self, repo, revision):
            self.resolves += 1
            return SHA if self.resolves == 1 else moved  # the branch moves after the first resolution

        def open_file(self, repo, sha, path):
            self.shas.add(sha)
            return super().open_file(repo, sha, path)

    transport = Moving(files)
    moving = DataPin(repo=REPO, revision="main", categories=("fpm",), cache_dir=tmp_path / "cache")
    ensure_data(CONFIG, moving, transport=transport)
    assert transport.resolves == 1 and transport.shas == {SHA}


def test_the_size_allowance_covers_the_whole_pin(tmp_path, files, monkeypatch):
    """A second fetch of one pin gets only what the first left, and the error says what was already cached."""
    first = {}
    real_fetch = ensure_mod.fetch

    def recording_fetch(selection, **kwargs):
        first.setdefault("limits", []).append(kwargs.get("max_bytes"))
        return real_fetch(selection, **kwargs)

    monkeypatch.setattr(ensure_mod, "fetch", recording_fetch)
    out = ensure_mod.EnsuredData(config=dict(CONFIG))
    p = pin(tmp_path, max_bytes=1_000_000)
    transport = FakeTransport(files)
    ensure_mod._fetch_pinned(Selection(category="fpm", model="m1", hardware="h200"), p, transport, out)
    assert out.downloaded_bytes > 0
    spent = out.downloaded_bytes
    with pytest.raises(DataTooLargeError, match=f"{spent} bytes of this pin were already charged") as err:
        ensure_mod._fetch_pinned(
            Selection(category="fpm", model="m2", hardware="h200"), pin(tmp_path, max_bytes=spent + 1), transport, out
        )
    assert err.value.uncached_bytes > spent + 1


def test_configuration_ownership_indexes_are_budgeted_and_charged(tmp_path, files):
    p = pin(tmp_path, categories=("fpm", "op-latency"), configuration_id="cfg-" + "a" * 64, max_bytes=0)
    transport = FakeTransport(files)
    with pytest.raises(DataTooLargeError):
        ensure_data(CONFIG, p, transport=transport)
    assert transport.opened == []
    out = ensure_mod.EnsuredData(config=dict(CONFIG))
    p = pin(tmp_path, max_bytes=1_000_000)
    ids = ensure_mod._category_configuration_ids(p, transport, "fpm", out)
    assert ids and out.downloaded_bytes == sum(len(files[path]) for path in transport.opened)
    before = out.downloaded_bytes
    transport.opened.clear()
    assert ensure_mod._category_configuration_ids(p, transport, "fpm", out) == ids
    assert out.downloaded_bytes == before and transport.opened == []


def test_the_fpm_preparation_key_covers_the_runtime_destination(tmp_path):
    from tests.unit.data.test_fetch import _repin

    files = build_repo(tmp_path)
    root = tmp_path / "local"

    def publish():
        for path, data in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(data)

    publish()
    local = DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "cache")
    first = ensure_data(CONFIG, local).config["systems_paths"][0]
    # Same source path, size and digest; only where the artifact lands in the runtime tree changes.
    manifest = json.loads(files["fpm/m1/manifest.json"])
    manifest["artifacts"][0]["runtime_path"] = "data/h200/other/vllm/0.1/table.parquet"
    files["fpm/m1/manifest.json"] = json.dumps(manifest).encode()
    _repin(files, "fpm/m1/manifest.json")
    publish()
    assert ensure_data(CONFIG, local).config["systems_paths"][0] != first


def test_the_prepared_profile_settings_fill_unspecified_caller_fields(tmp_path, files):
    # The defaults a typed configuration carries: estimation_mode "auto", shared layer unspecified, no correction.
    config = {**CONFIG, "estimation_mode": "auto", "enable_shared_layer": None, "estimator_config": {}}
    out = ensure_data(config, pin(tmp_path), transport=FakeTransport(files)).config
    assert out["estimation_mode"] == "op_level" and out["enable_shared_layer"] is False
    assert out["estimator_config"]["correction"] == {"enabled": False}
    assert out["estimator_config"]["op_level"]["execution_profile"] == {
        "path": str(_materialized_dir(tmp_path) / "profile.json"),
        "sha256": PROFILE_SHA,
    }


@pytest.mark.parametrize(
    "change,message",
    [
        ({"estimation_mode": "fpm_regression"}, "estimation_mode='fpm_regression'.*requires 'op_level'"),
        ({"enable_shared_layer": True}, "enable_shared_layer=True.*requires False"),
        ({"estimator_config": {"correction": {"enabled": True}}}, "enables output correction"),
    ],
)
def test_an_explicit_choice_that_conflicts_with_the_prepared_profile_is_reported(tmp_path, files, change, message):
    with pytest.raises(DataConflictError, match=message):
        ensure_data({**CONFIG, **change}, pin(tmp_path), transport=FakeTransport(files))


def test_an_online_pin_repairs_a_corrupt_cached_catalog_and_an_offline_pin_reports_it(tmp_path, files):
    cache = Cache(tmp_path / "cache")
    ensure_data(CONFIG, pin(tmp_path), transport=FakeTransport(files))
    catalog = cache.path_for(REPO, SHA, "catalog/dataset.json")
    catalog.write_bytes(b"corrupt")
    with pytest.raises(MissingDataError, match="cached catalog .* is corrupt"):
        ensure_data(CONFIG, pin(tmp_path, offline=True))
    transport = FakeTransport(files)
    ensure_data(CONFIG, pin(tmp_path), transport=transport)  # the online path replaces the bad copy
    assert "catalog/dataset.json" in transport.opened and catalog.read_bytes() == files["catalog/dataset.json"]


def test_a_partly_refreshed_local_dataset_is_refused_against_the_catalog_pin(tmp_path):
    import pyarrow as pa

    from aisim_core.data.parquet import write_parquet

    files = build_repo(tmp_path)
    root = tmp_path / "local"

    def publish():
        for path, data in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(data)

    publish()
    local = DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "cache")
    first = ensure_data(CONFIG, local).config["systems_paths"][0]
    # Refresh only the profile and its manifest; the catalog still pins the old manifest digest.
    table = write_parquet(pa.table({"x": [7, 8, 9, 10]}), tmp_path / "new.parquet", "aisim.test/v1").read_bytes()
    files["fpm/m1/data.parquet"] = table
    manifest = json.loads(files["fpm/m1/manifest.json"])
    manifest["artifacts"][0].update(sha256=hashlib.sha256(table).hexdigest(), bytes=len(table), rows=4)
    files["fpm/m1/manifest.json"] = json.dumps(manifest).encode()  # self-consistent, catalog left stale
    publish()
    with pytest.raises(MissingDataError, match="integrity mismatch"):
        ensure_data(CONFIG, local)
    assert first  # the consistent dataset was served before the partial refresh


def test_an_entry_whose_manifest_belongs_to_another_model_is_refused(tmp_path):
    files = build_repo(tmp_path)
    root = tmp_path / "local"
    other = json.loads(files["fpm/m2/manifest.json"])
    files["fpm/m1/manifest.json"] = json.dumps(other).encode()  # m1's entry now points at m2's manifest content
    index = json.loads(files["catalog/fpm.json"])
    entry = next(e for e in index["entries"] if e["manifest"]["path"] == "fpm/m1/manifest.json")
    entry["manifest"].update(
        sha256=hashlib.sha256(files["fpm/m1/manifest.json"]).hexdigest(), bytes=len(files["fpm/m1/manifest.json"])
    )
    files["catalog/fpm.json"] = json.dumps(index).encode()
    dataset = json.loads(files["catalog/dataset.json"])
    dataset["categories"]["fpm"]["index"].update(
        sha256=hashlib.sha256(files["catalog/fpm.json"]).hexdigest(), bytes=len(files["catalog/fpm.json"])
    )
    files["catalog/dataset.json"] = json.dumps(dataset).encode()
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    with pytest.raises(MissingDataError, match="failed verification"):
        ensure_data(CONFIG, DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "cache"))


@pytest.mark.parametrize("categories", [("fpm", "op-latency"), ("op-latency", "fpm")])
@pytest.mark.parametrize("op_latency_only", [False, True])
def test_a_configuration_id_constrains_only_the_category_that_lists_it(
    tmp_path, monkeypatch, categories, op_latency_only
):
    seen = {}

    def fake_ids(pin_, transport, category, out=None):
        assert not op_latency_only or category == "op-latency"
        return {"cfg-fpm": {"cfg-a", "cfg-b"}, "cfg-op": {"cfg-x"}}.get(
            {"fpm": "cfg-fpm", "op-latency": "cfg-op"}[category], set()
        )

    def fake_ensure_category(out, category, pin_, transport):
        seen[category] = pin_.configuration_id

    monkeypatch.setattr(ensure_mod, "_category_configuration_ids", fake_ids)
    monkeypatch.setattr(ensure_mod, "_ensure_category", fake_ensure_category)
    ensure_data(
        CONFIG,
        DataPin(local_root=tmp_path, categories=categories, configuration_id="cfg-b"),
        op_latency_only=op_latency_only,
    )
    assert seen == ({"op-latency": None} if op_latency_only else {"fpm": "cfg-b", "op-latency": None})
    seen.clear()
    ensure_data(
        CONFIG,
        DataPin(local_root=tmp_path, categories=categories, configuration_id="cfg-x"),
        op_latency_only=op_latency_only,
    )
    assert seen == ({"op-latency": "cfg-x"} if op_latency_only else {"fpm": None, "op-latency": "cfg-x"})
    if op_latency_only:
        seen.clear()
        ensure_data(
            CONFIG,
            DataPin(local_root=tmp_path, categories=categories, configuration_id="cfg-nope"),
            op_latency_only=op_latency_only,
        )
        assert seen == {"op-latency": None}  # ownership validation waits for full construction
    else:
        with pytest.raises(MissingDataError, match=r"cfg-nope is not in any category of the pin"):
            ensure_data(
                CONFIG,
                DataPin(local_root=tmp_path, categories=categories, configuration_id="cfg-nope"),
            )


def test_a_single_category_pin_keeps_its_plain_configuration_id_behavior(tmp_path, monkeypatch):
    seen = []

    def fail_lookup(*args):
        raise AssertionError("a single-category pin needs no ownership lookup")

    monkeypatch.setattr(ensure_mod, "_category_configuration_ids", fail_lookup)
    monkeypatch.setattr(
        ensure_mod, "_ensure_category", lambda out, category, pin_, transport: seen.append(pin_.configuration_id)
    )
    ensure_data(CONFIG, DataPin(local_root=tmp_path, categories=("fpm",), configuration_id="cfg-whatever"))
    assert seen == ["cfg-whatever"]


def test_the_ownership_lookup_reads_each_category_index(tmp_path, files):
    ids = [e["configuration_id"] for e in json.loads(files["catalog/fpm.json"])["entries"]]
    root = tmp_path / "local"
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    local = DataPin(local_root=root, categories=("fpm", "op-latency"))
    assert ensure_mod._category_configuration_ids(local, None, "fpm") == set(ids)
    assert (
        ensure_mod._category_configuration_ids(local, None, "op-latency") == set()
    )  # this dataset has no such category
    remote = pin(tmp_path, categories=("fpm", "op-latency"))
    assert ensure_mod._category_configuration_ids(remote, FakeTransport(files), "fpm") == set(ids)


def _materialized_dir(tmp_path):
    (config,) = (tmp_path / "cache").rglob("config.json")
    return config.parent


def test_interrupted_legacy_materialization_is_rebuilt(tmp_path, files):
    ensure_data(CONFIG, pin(tmp_path), transport=FakeTransport(files))
    directory = _materialized_dir(tmp_path)
    (directory / "config.json").unlink()  # a killed load left the directory without its last file
    out = ensure_data(CONFIG, pin(tmp_path, offline=True), transport=FakeTransport(files))
    assert out.config["estimator_config"]["op_level"]["execution_profile"]["sha256"] == PROFILE_SHA
    assert (directory / "config.json").is_file()


def test_cached_materialization_is_verified_before_reuse(tmp_path, files, stub_prepare):
    ensure_data(CONFIG, pin(tmp_path), transport=FakeTransport(files))
    directory = _materialized_dir(tmp_path)
    marker = directory / "stale.txt"
    marker.write_text("x")
    assert len(stub_prepare) == 1
    ensure_data(CONFIG, pin(tmp_path, offline=True))
    assert len(stub_prepare) == 1
    (directory / "systems/data/h200/vllm/0.1/data.parquet").unlink()
    ensure_data(CONFIG, pin(tmp_path, offline=True), transport=FakeTransport(files))
    assert len(stub_prepare) == 2
    assert not marker.exists()  # the failed verification discarded the cache and rebuilt it


@pytest.mark.parametrize("paths", [[], ["/unverified/root"]])
def test_cached_systems_paths_are_reconstructed_from_the_verified_root(tmp_path, files, stub_prepare, paths):
    original = ensure_data(CONFIG, pin(tmp_path), transport=FakeTransport(files))
    cached = _materialized_dir(tmp_path) / "config.json"
    document = json.loads(cached.read_text())
    document["systems_paths"] = paths
    cached.write_text(json.dumps(document))
    warm = ensure_data(CONFIG, pin(tmp_path, offline=True))
    assert warm.config == original.config
    assert len(stub_prepare) == 1


def test_cached_pin_must_match_the_manifest_and_materialized_profile(tmp_path):
    import hashlib
    from types import SimpleNamespace

    profile_bytes = b'{"retained_files": []}'
    (tmp_path / "profile.json").write_bytes(profile_bytes)
    sha = hashlib.sha256(profile_bytes).hexdigest()
    profile = SimpleNamespace(
        role="execution-profile",
        sha256=sha,
        bytes=len(profile_bytes),
        format="json",
        path="x",
        artifact_schema="s",
        rows=None,
        model_copy=lambda update: SimpleNamespace(**{**profile.__dict__, **update}),
    )
    manifest = SimpleNamespace(artifacts=[profile])

    def cached(**pin):
        return {
            "estimator_config": {
                "op_level": {"execution_profile": {**{"path": str(tmp_path / "profile.json"), "sha256": sha}, **pin}}
            }
        }

    assert ensure_mod._cached_pin_is_valid(tmp_path, manifest, cached())
    assert not ensure_mod._cached_pin_is_valid(tmp_path, manifest, cached(sha256="0" * 64))
    assert not ensure_mod._cached_pin_is_valid(tmp_path, manifest, cached(path="/elsewhere/profile.json"))
    assert not ensure_mod._cached_pin_is_valid(tmp_path, manifest, {})
    (tmp_path / "profile.json").write_bytes(b"edited")
    assert not ensure_mod._cached_pin_is_valid(tmp_path, manifest, cached())


def test_a_local_manifest_must_match_the_digest_the_catalog_records(tmp_path, files):
    root = tmp_path / "local"
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    local = DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "cache")
    ensure_data(CONFIG, local)  # the published pair loads
    manifest = json.loads(files["fpm/m1/manifest.json"])
    manifest["provenance"] = {"edited": "after indexing"}
    (root / "fpm/m1/manifest.json").write_text(json.dumps(manifest))  # the catalog still records the old digest
    with pytest.raises(MissingDataError, match="integrity"):
        ensure_data(CONFIG, local)


def test_generated_library_path_is_dropped_but_a_user_override_stays(tmp_path):
    def staged_library(cache):
        root = cache / "materialized" / "repo-aaa" / ("cfg-1-" + "a" * 64)
        library = root / "data/h200_sxm/vllm/0.1/fpm_forward_perf.parquet"
        library.parent.mkdir(parents=True)
        (root / ".staged.json").write_text("{}")  # the marker records that AISim staged this root
        return library

    def config_for(path):
        return {"estimator_config": {"fpm_interpolation": {"fpm_parquet_path": str(path), "other": 1}}}

    # Staged by an earlier call, in this cache or another one: generated, so a repin must not keep it.
    for generated in (staged_library(tmp_path / "cache"), staged_library(tmp_path / "other-cache")):
        config = config_for(generated)
        cleaned = ensure_mod._drop_generated_library_path(config)
        assert cleaned["estimator_config"]["fpm_interpolation"] == {"other": 1}
        assert config["estimator_config"]["fpm_interpolation"]["fpm_parquet_path"] == str(generated)  # untouched
    # A user's own file stays, including one that only sits inside a cache's materialized directory, or one under
    # a staged-looking name that AISim did not write (no marker).
    manual = tmp_path / "cache" / "materialized" / "manual" / "custom.parquet"
    manual.parent.mkdir(parents=True)
    manual.write_bytes(b"mine")
    lookalike = tmp_path / "cache" / "materialized" / "repo-aaa" / ("cfg-2-" + "b" * 64) / "lib.parquet"
    lookalike.parent.mkdir(parents=True)
    lookalike.write_bytes(b"mine")
    for path in (manual, lookalike, "/user/lib.parquet"):
        mine = config_for(path)
        assert ensure_mod._drop_generated_library_path(mine) == mine
    assert ensure_mod._drop_generated_library_path({}) == {}


@pytest.mark.unit
def test_pin_from_environment_uses_saved_init_source(tmp_path):
    from aisim_core.data.config import InitConfig, save_config

    env = {"AISIM_DATA_CACHE": str(tmp_path)}
    assert pin_from_environment(env) is None
    save_config(InitConfig(mode="on-demand", repo=REPO, revision=SHA), tmp_path / "config.json")
    p = pin_from_environment(env)
    assert (p.repo, p.revision) == (REPO, SHA)
    other = pin_from_environment({**env, "AISIM_DATASET": f"{REPO}@{'b' * 40}"})
    assert other.revision == "b" * 40


@pytest.mark.unit
def test_pin_from_environment_resolves_saved_source_like_fetch(tmp_path, monkeypatch):
    from aisim_core.data.config import ConfigError, InitConfig, resolve_source, save_config, shipped_pin

    monkeypatch.setenv("AISIM_DATASET", f"other/dataset@{'c' * 40}")  # the process environment must not leak in
    env = {"AISIM_DATA_CACHE": str(tmp_path)}
    cfg = tmp_path / "config.json"
    save_config(InitConfig(mode="on-demand", revision=SHA), cfg)  # revision only
    p = pin_from_environment(env)
    assert (p.repo, p.revision) == (shipped_pin()[0], SHA)
    save_config(InitConfig(mode="on-demand", repo=shipped_pin()[0]), cfg)  # shipped repository, no revision
    p = pin_from_environment(env)
    saved = InitConfig(mode="on-demand", repo=shipped_pin()[0])
    assert (p.repo, p.revision) == resolve_source(env=env, config=saved)
    cfg.write_text("{truncated")  # corrupt saved config is reported, not ignored
    with pytest.raises(ConfigError):
        pin_from_environment(env)


def test_default_pin_names_only_the_op_database():
    assert DataPin(local_root=Path("x")).categories == ("op-latency",)


def test_fpm_only_pin_without_categories_fails_naming_the_variable(tmp_path, files):
    env = {"AISIM_DATASET": f"{REPO}@{SHA}", "AISIM_DATA_CACHE": str(tmp_path)}
    with pytest.raises(MissingDataError, match=r"no 'op-latency' category.*AISIM_DATA_CATEGORIES") as e:
        ensure_data(CONFIG, pin_from_environment(env), transport=FakeTransport(files))  # an FPM-only dataset
    assert "op-latency" in str(e.value) and e.value.source == f"{REPO}@{SHA}"
    named = pin_from_environment({**env, "AISIM_DATA_CATEGORIES": "fpm"})
    assert ensure_data(CONFIG, named, transport=FakeTransport(files)).revisions == {"fpm": SHA}


def test_a_unique_fpm_entry_fixes_an_omitted_backend_version(tmp_path, files):
    omitted = {k: v for k, v in CONFIG.items() if k != "backend_version"}
    out = ensure_data(omitted, pin(tmp_path), transport=FakeTransport(files))
    assert out.config["backend_version"] == CONFIG["backend_version"]
    assert out.config["estimator_config"]["op_level"]["execution_profile"]["sha256"] == PROFILE_SHA
    assert "backend_version" not in omitted  # the caller's mapping is not changed
    # An explicit version that the dataset does not hold still finds nothing: there is no fallback.
    with pytest.raises(MissingDataError, match="matched no catalog entries"):
        ensure_data({**CONFIG, "backend_version": "9.9"}, pin(tmp_path), transport=FakeTransport(files))


def test_configuration_discovery_obeys_a_zero_byte_allowance(tmp_path, files):
    index = json.loads(files["catalog/fpm.json"])
    transport = FakeTransport(files)
    p = pin(
        tmp_path,
        max_bytes=0,
        categories=("op-latency", "fpm"),
        configuration_id=index["entries"][0]["configuration_id"],
    )
    with pytest.raises(DataTooLargeError):
        ensure_data(CONFIG, p, transport=transport)
    assert transport.opened == []


def test_retired_pin_guidance_preserves_the_available_commit():
    from aisim_core.data.repos import PUBLIC_REPO, RETIRED_FPM_REPO, resolve_ref, retired_repo_hint

    historical = resolve_ref(RETIRED_FPM_REPO, "d" * 40)
    assert (historical.repo, historical.revision, historical.via) == (RETIRED_FPM_REPO, "d" * 40, "verbatim")
    assert resolve_ref(RETIRED_FPM_REPO, "main").repo == PUBLIC_REPO
    hint = retired_repo_hint(RETIRED_FPM_REPO)
    assert "unsupported by ensure_data" in hint and "commit and artifacts remain available" in hint


def test_xet_reconstruction_does_not_exhaust_a_shared_exact_download_allowance(
    tmp_path, files, monkeypatch, report_xet_progress
):
    from aisim_core.data.ensure import data_download_budget
    from aisim_core.data.fetch import HfTransport

    cap = sum(len(content) for content in files.values())

    def download(*, filename, local_dir, tqdm_class, **_):
        content = files[filename]
        report_xet_progress(tqdm_class, reconstructed_bytes=len(content), network_bytes=4 * len(content) // 5)
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(HfTransport, "file_size", lambda self, repo, sha, path: len(files[path]))
    transport = HfTransport(token=False)
    with data_download_budget():
        first = ensure_data(CONFIG, pin(tmp_path, max_bytes=cap), transport=transport)
        second = ensure_data({**CONFIG, "model": "m2"}, pin(tmp_path, max_bytes=cap), transport=transport)
    assert first.downloaded_bytes + second.downloaded_bytes == cap


@pytest.mark.parametrize("scope", ["fresh", "nested", "shared"])
def test_replay_revision_metadata_normalizes_symbolic_repository_aliases(tmp_path, scope):
    from aisim_core.data.ensure import (
        _resolved_pin,
        data_download_budget,
        resolved_data_revisions,
        shared_data_download_budget,
    )
    from aisim_core.data.repos import PUBLIC_REPO, RETIRED_FPM_REPO

    pins = ((RETIRED_FPM_REPO, "main", SHA), (PUBLIC_REPO, "main", SHA))
    with nullcontext() if scope == "fresh" else data_download_budget():
        ledger = shared_data_download_budget() if scope == "shared" else None
        with data_download_budget(revisions=pins, shared_path=ledger):
            # Offline resolution must consume the replay's SHA without asking
            # a transport (or a cached branch ref) what main means now.
            resolved, _ = _resolved_pin(DataPin(repo=RETIRED_FPM_REPO, revision="main", offline=True), None)
            assert (resolved.repo, resolved.revision) == (PUBLIC_REPO, SHA)
            assert resolved_data_revisions() == ((PUBLIC_REPO, "main", SHA),)
            with (
                pytest.raises(DataConflictError, match="conflicting resolved dataset revisions"),
                data_download_budget(revisions=((PUBLIC_REPO, "main", "e" * 40),), shared_path=ledger),
            ):
                pytest.fail("two spellings cannot bind different commits")
        with (
            pytest.raises(DataConflictError, match="conflicting resolved dataset revisions"),
            data_download_budget(revisions=(pins[0], (PUBLIC_REPO, "main", "e" * 40))),
        ):
            pytest.fail("duplicate aliases must be checked after normalization")
    with data_download_budget(revisions=((RETIRED_FPM_REPO, SHA, SHA),)):
        assert resolved_data_revisions() == ((RETIRED_FPM_REPO, SHA, SHA),)
