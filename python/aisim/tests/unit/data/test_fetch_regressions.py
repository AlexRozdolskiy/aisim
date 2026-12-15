# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport, concurrent cache replacement and pre-selection download accounting."""

import json
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from aisim_core.data import fetch as fetch_module
from aisim_core.data.fetch import (
    BudgetExceededError,
    Cache,
    HfTransport,
    IntegrityError,
    Selection,
    TransferError,
    fetch,
    fetch_support,
    load_category_index,
    plan,
)
from aisim_core.data.fpm_layout import physical_path
from aisim_core.data.repos import PUBLIC_REPO, RETIRED_FPM_REPO
from tests.unit.data.test_fetch import REPO, SEL, SHA, FakeTransport, _artifact_json, _repin, _sha, build_repo

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("kind", ["artifact", "metadata", "support"])
def test_a_failed_concurrent_replacement_keeps_the_verified_winner(tmp_path, monkeypatch, kind):
    files = build_repo(tmp_path)
    cache = Cache(tmp_path / "cache")
    if kind == "metadata":
        victim = "catalog/dataset.json"
    elif kind == "artifact":
        victim = next(p for p in files if p.endswith(".parquet"))
    else:
        victim = "policy.json"
        files[victim] = b'{"policy": "pinned"}'
        index = json.loads(files["catalog/fpm.json"])
        index["support"] = [_artifact_json("policy", victim, files[victim], format="json", schema="s/v1")]
        files["catalog/fpm.json"] = json.dumps(index).encode()
        _repin(files, "catalog/fpm.json")
    real_valid = cache.valid
    raced = False

    def another_caller_wins(repo, sha, path, expected):
        nonlocal raced
        if path == victim and not raced:
            raced = True
            winner = cache.path_for(repo, sha, path)
            winner.parent.mkdir(parents=True, exist_ok=True)
            winner.write_bytes(files[path])
            return False  # this caller had already planned a miss
        return real_valid(repo, sha, path, expected)

    monkeypatch.setattr(cache, "valid", another_caller_wins)
    transport = FakeTransport(files, fail_after={victim: 2})
    with pytest.raises((TransferError, ConnectionError)):
        if kind == "support":
            fetch_support("fpm", repo=REPO, revision=SHA, transport=transport, cache=cache)
        else:
            fetch(SEL, repo=REPO, revision=SHA, transport=transport, cache=cache)
    assert raced and cache.path_for(REPO, SHA, victim).read_bytes() == files[victim]


def _successor_files(files):
    index = json.loads(files["catalog/fpm.json"])
    moved = {}
    for entry in index["entries"]:
        old_manifest = entry["manifest"]["path"]
        manifest = json.loads(files.pop(old_manifest))
        for artifact in manifest["artifacts"]:
            old = artifact["path"]
            logical = "data/" + old.removeprefix("fpm/")
            artifact["path"] = logical
            moved[physical_path(logical)] = files.pop(old)
        logical_manifest = "data/" + old_manifest.removeprefix("fpm/")
        content = json.dumps(manifest).encode()
        moved[physical_path(logical_manifest)] = content
        entry["manifest"].update(path=logical_manifest, sha256=_sha(content), bytes=len(content))
    files.update(moved)
    files["catalog/fpm.json"] = json.dumps(index).encode()
    _repin(files, "catalog/fpm.json")
    return files


def test_successor_alias_maps_only_transport_paths_and_preserves_logical_keys(tmp_path):
    files = _successor_files(build_repo(tmp_path))
    cache = Cache(tmp_path / "cache")
    transport = FakeTransport(files)
    planned = plan(SEL, repo=RETIRED_FPM_REPO, revision="main", transport=transport, cache=cache)
    assert planned.repo == PUBLIC_REPO
    assert not any(f.path.startswith("data/fpm/") for f in planned.files)
    result = fetch(SEL, repo=RETIRED_FPM_REPO, revision="main", transport=transport, cache=cache)
    assert all(path in files for path in transport.opened)
    assert any(path.startswith("data/fpm/") for path in transport.opened)
    assert set(result.paths) == {f.path for f in result.plan.files}
    assert all(path.is_file() for path in result.paths.values())
    # A full historical SHA stays in its original repository and keeps its original transport paths.
    historical = {p.replace("data/fpm/", "data/"): data for p, data in files.items()}
    direct = FakeTransport(historical)
    old = fetch(SEL, repo=RETIRED_FPM_REPO, revision=SHA, transport=direct, cache=Cache(tmp_path / "historical"))
    assert old.plan.repo == RETIRED_FPM_REPO
    assert all(not path.startswith("data/fpm/") for path in direct.opened)


@pytest.mark.parametrize("already_resolved", [False, True])
def test_successor_mapping_leaves_other_category_paths_alone(tmp_path, already_resolved):
    from aisim_core.data.fetch import _resolve_source

    path = "data/op-latency/policy.json"
    files = {path: b'{"policy": "pinned"}'}
    index = {
        "schema_version": "aisim-category-index/v1",
        "category": "op-latency",
        "entries": [],
        "support": [_artifact_json("policy", path, files[path], format="json", schema="s/v1")],
    }
    files["catalog/op.json"] = json.dumps(index).encode()
    dataset = {
        "schema_version": "aisim-dataset-index/v1",
        "dataset_id": PUBLIC_REPO,
        "categories": {
            "op-latency": {
                "root": "data/op-latency",
                "layout": "category",
                "index": _artifact_json(
                    "index", "catalog/op.json", files["catalog/op.json"], format="json", schema="s/v1"
                ),
            }
        },
    }
    files["catalog/dataset.json"] = json.dumps(dataset).encode()
    transport = FakeTransport(files)
    if already_resolved:  # ensure_data shares this adapter across FPM and op-latency fetches
        repo, revision, adapted = _resolve_source(RETIRED_FPM_REPO, "main", transport)
        fetch_support("op-latency", repo=repo, revision=revision, transport=adapted, cache=Cache(tmp_path / "cache"))
    else:
        fetch_support(
            "op-latency", repo=RETIRED_FPM_REPO, revision="main", transport=transport, cache=Cache(tmp_path / "cache")
        )
    assert path in transport.opened


def test_support_fetch_applies_one_budget_before_indexes_and_support(tmp_path):
    files = build_repo(tmp_path)
    files["policy.json"] = b'{"policy": "pinned"}'
    index = json.loads(files["catalog/fpm.json"])
    index["support"] = [_artifact_json("policy", "policy.json", files["policy.json"], format="json", schema="s/v1")]
    files["catalog/fpm.json"] = json.dumps(index).encode()
    _repin(files, "catalog/fpm.json")
    cache = Cache(tmp_path / "cache")
    transport = FakeTransport(files)
    with pytest.raises(BudgetExceededError):
        fetch_support("fpm", repo=REPO, revision=SHA, transport=transport, cache=cache, max_bytes=0)
    assert transport.opened == []
    indexes_size = sum(len(files[p]) for p in ("catalog/dataset.json", "catalog/fpm.json"))
    with pytest.raises(BudgetExceededError):
        fetch_support("fpm", repo=REPO, revision=SHA, transport=transport, cache=cache, max_bytes=indexes_size)
    assert "policy.json" not in transport.opened
    fetch_support("fpm", repo=REPO, revision=SHA, transport=transport, cache=cache, max_bytes=len(files["policy.json"]))
    transport.opened.clear()
    fetch_support("fpm", repo=REPO, revision=SHA, transport=transport, cache=cache, max_bytes=0)
    assert transport.opened == []


class SizedTransport(FakeTransport):
    """A transport that, like Hugging Face, can report a file's size but cannot stop a transfer once it starts."""

    def file_size(self, repo, sha, path):
        return len(self.files[path])


@pytest.mark.parametrize("reader", ["fetch", "ensure"])
@pytest.mark.parametrize("extra", [40, 140])
@pytest.mark.parametrize("overhead_at", [0, 1])
def test_artifact_admission_uses_observed_bytes_and_retains_overage(tmp_path, reader, extra, overhead_at):
    from aisim_core.data.ensure import DataPin, DataTooLargeError, EnsuredData, _fetch_pinned
    from tests.unit.data.test_fetch import _republish

    files = build_repo(tmp_path)
    manifest_path = "fpm/m1/manifest.json"
    manifest = json.loads(files[manifest_path])
    artifacts = ["fpm/m1/a.json", "fpm/m1/b.json"]
    for path in artifacts:
        files[path] = b" " * 98 + b"{}"
    manifest["artifacts"] = [
        _artifact_json(str(i), path, files[path], format="json", schema="unversioned")
        for i, path in enumerate(artifacts)
    ]
    _republish(files, manifest_path, manifest)
    cache = Cache(tmp_path / "cache")
    plan(SEL, repo=REPO, revision=SHA, transport=FakeTransport(files), cache=cache)

    class Buffered(SizedTransport):
        received_bytes = 0

        def open_file(self, repo, sha, path):
            self.received_bytes += len(files[path]) + (extra if path == artifacts[overhead_at] else 0)
            yield from super().open_file(repo, sha, path)

    transport = Buffered(files)
    out = EnsuredData(config={})
    error = DataTooLargeError if reader == "ensure" else BudgetExceededError
    with pytest.raises(error) as raised:
        if reader == "ensure":
            _fetch_pinned(SEL, DataPin(repo=REPO, revision=SHA, cache_dir=cache.root, max_bytes=200), transport, out)
        else:
            fetch(SEL, repo=REPO, revision=SHA, transport=transport, cache=cache, max_bytes=200)
    charged = 100 * (overhead_at + 1) + extra
    assert transport.opened == artifacts[: overhead_at + 1]
    assert transport.received_bytes == charged
    assert raised.value.to_dict()["uncached_bytes"] == 200 + extra
    if reader == "ensure":
        assert out.downloaded_bytes == charged
        assert f"{charged} bytes of this pin were already charged" in str(raised.value)
    # Verified artifacts stay cached. A later request pays only for the
    # remaining artifact, and the completely warm request pays nothing.
    quiet = SizedTransport(files)
    assert fetch(SEL, repo=REPO, revision=SHA, transport=quiet, cache=cache, max_bytes=100).downloaded_bytes == (
        100 if overhead_at == 0 else 0
    )
    quiet.opened.clear()
    assert fetch(SEL, repo=REPO, revision=SHA, transport=quiet, cache=cache, max_bytes=0).downloaded_bytes == 0
    assert quiet.opened == []


@pytest.mark.parametrize("reader", ["plan", "support", "preselection"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_buffered_metadata_is_charged_before_the_next_admission(tmp_path, reader, interrupted):
    from aisim_core.data.ensure import DataPin, DataTooLargeError, EnsuredData, _fetch_preselection

    files = build_repo(tmp_path)
    category = "fpm"
    catalog = "catalog/dataset.json"
    index_bytes = len(files["catalog/fpm.json"])
    cap = len(files[catalog]) + index_bytes

    class Buffered(SizedTransport):
        received_bytes = 0

        def open_file(self, repo, sha, path):
            self.opened.append(path)
            # Reconstruction yields the catalog's bytes; the network has
            # already received another index-sized block minus one byte.
            self.received_bytes += len(files[path]) + index_bytes - 1
            if interrupted:
                raise ConnectionError("interrupted buffered metadata")
            yield files[path]

    transport = Buffered(files)
    cache = Cache(tmp_path / "cache")
    out = EnsuredData(config={})
    error = ConnectionError if interrupted else (DataTooLargeError if reader == "preselection" else BudgetExceededError)
    with pytest.raises(error) as raised:
        if reader == "preselection":
            _fetch_preselection(
                fetch_support,
                category,
                DataPin(repo=REPO, revision=SHA, cache_dir=cache.root, max_bytes=cap),
                transport,
                out,
            )
        elif reader == "support":
            fetch_support(category, repo=REPO, revision=SHA, transport=transport, cache=cache, max_bytes=cap)
        else:
            plan(SEL, repo=REPO, revision=SHA, transport=transport, cache=cache, max_bytes=cap)
    assert transport.opened == [catalog]
    if reader == "preselection":
        assert out.downloaded_bytes == transport.received_bytes == cap - 1
    elif not interrupted:
        assert raised.value.plan.metadata_bytes == cap - 1


def test_a_file_without_a_declared_size_is_budgeted_before_the_transfer_starts(tmp_path):
    files = build_repo(tmp_path)
    catalog = "catalog/dataset.json"  # the root catalog declares no size
    transport = SizedTransport(files)
    with pytest.raises(BudgetExceededError):
        load_category_index(
            "fpm",
            repo=REPO,
            revision=SHA,
            transport=transport,
            cache=Cache(tmp_path / "cache"),
            max_bytes=len(files[catalog]) - 1,
        )
    assert transport.opened == []  # nothing was requested, so nothing was downloaded
    # A warm cache needs no probe and no transfer.
    cache = Cache(tmp_path / "warm")
    load_category_index("fpm", repo=REPO, revision=SHA, transport=SizedTransport(files), cache=cache)
    quiet = SizedTransport(files)
    quiet.file_size = lambda *a: pytest.fail("a cache hit must not probe the transport")
    load_category_index("fpm", repo=REPO, revision=SHA, transport=quiet, cache=cache)
    assert quiet.opened == []


def test_a_file_reported_over_the_metadata_cap_is_refused_before_the_transfer_starts(tmp_path, monkeypatch):
    transport = SizedTransport(build_repo(tmp_path))
    monkeypatch.setattr(fetch_module, "_METADATA_CAP_BYTES", 10)
    with pytest.raises(IntegrityError, match="over the 10-byte cap"):
        load_category_index("fpm", repo=REPO, revision=SHA, transport=transport, cache=Cache(tmp_path / "cache"))
    assert transport.opened == []


def test_the_hub_transport_reports_file_sizes_from_repository_metadata(monkeypatch):
    calls = []

    class FakeApi:
        def __init__(self, token=None):
            calls.append(("token", token))

        def get_paths_info(self, repo, paths, *, repo_type, revision):
            calls.append((repo, tuple(paths), repo_type, revision))
            if paths == ["broken"]:
                raise ConnectionError("hub unavailable")
            return [SimpleNamespace(size=None if paths == ["folder"] else 1234)]

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeApi))
    transport = HfTransport(token=False)
    assert transport.file_size(REPO, SHA, "catalog/dataset.json") == 1234
    assert (REPO, ("catalog/dataset.json",), "dataset", SHA) in calls and ("token", False) in calls
    assert transport.file_size(REPO, SHA, "folder") is None  # no size reported
    assert transport.file_size(REPO, SHA, "broken") is None  # a failed probe loses only the early check


def test_the_successor_alias_probes_the_physical_path(tmp_path):
    from aisim_core.data.fetch import _AliasTransport
    from aisim_core.data.repos import resolve_ref

    probed = []

    class Probe(FakeTransport):
        def file_size(self, repo, sha, path):
            probed.append(path)
            return 1

    reference = resolve_ref(RETIRED_FPM_REPO, "main")
    assert _AliasTransport(Probe({}), reference).file_size(PUBLIC_REPO, SHA, "data/m1/manifest.json") == 1
    assert probed == [physical_path("data/m1/manifest.json")]
    assert _AliasTransport(FakeTransport({}), reference).file_size(PUBLIC_REPO, SHA, "data/m1/manifest.json") is None


def test_an_oversized_cached_catalog_is_repaired_online_and_refused_offline(tmp_path, monkeypatch):
    files = build_repo(tmp_path)
    catalog = "catalog/dataset.json"  # the root catalog declares no digest, so only its size can condemn the copy
    monkeypatch.setattr(fetch_module, "_METADATA_CAP_BYTES", max(map(len, files.values())) + 8)
    cache = Cache(tmp_path / "cache")
    cached = cache.path_for(REPO, SHA, catalog)
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"x" * (fetch_module._METADATA_CAP_BYTES + 1))  # corrupt and over the cap
    with pytest.raises(IntegrityError, match="metadata exceeds"):
        load_category_index("fpm", repo=REPO, revision=SHA, cache=cache, offline=True)
    assert cached.read_bytes().startswith(b"x")  # offline cannot repair, and does not touch the copy
    transport = FakeTransport(files)
    load_category_index("fpm", repo=REPO, revision=SHA, transport=transport, cache=cache)
    assert catalog in transport.opened  # the remote copy was fetched instead of failing before any request
    assert cached.read_bytes() == files[catalog]
    # The read stays bounded: a valid copy within the cap is read as before, with no transfer.
    quiet = FakeTransport(files)
    load_category_index("fpm", repo=REPO, revision=SHA, transport=quiet, cache=cache)
    assert catalog not in quiet.opened


@pytest.mark.parametrize("network_bytes", [80, 140])
@pytest.mark.parametrize("interrupted", [False, True])
def test_hub_xet_counts_network_progress_without_reconstruction(
    monkeypatch, network_bytes, interrupted, report_xet_progress
):
    from pathlib import Path

    def download(*, local_dir, tqdm_class, **_):
        report_xet_progress(tqdm_class, reconstructed_bytes=100, network_bytes=network_bytes)
        if interrupted:
            raise OSError("Xet interrupted before yield")
        local = Path(local_dir) / "file"
        local.write_bytes(b"x" * 100)
        return str(local)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    transport = HfTransport(token=False)
    if interrupted:
        with pytest.raises(OSError, match="before yield"):
            list(transport.open_file(REPO, SHA, "file"))
    else:
        assert b"".join(transport.open_file(REPO, SHA, "file")) == b"x" * 100
    assert transport.received_bytes == network_bytes


def test_hub_transfers_leave_no_progress_thread_per_file(monkeypatch):
    import io
    import threading
    from pathlib import Path

    def download(*, filename, local_dir, tqdm_class, **_):
        # The Hub client shows enabled bars; an enabled tqdm class starts its monitor thread.
        with tqdm_class(total=1, disable=False, file=io.StringIO()) as progress:
            progress.update(1)
        local = Path(local_dir) / filename
        local.write_bytes(b"x")
        return str(local)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    transport = HfTransport(token=False)
    before = threading.active_count()
    for index in range(8):
        assert b"".join(transport.open_file(REPO, SHA, f"file-{index}")) == b"x"
    # A fleet download opens thousands of files in one process.
    assert threading.active_count() <= before


@pytest.mark.parametrize("progress_bytes", [0, 40])
def test_hub_http_failure_before_yield_is_charged(monkeypatch, progress_bytes):
    def download(*, tqdm_class, **_):
        with tqdm_class(total=100, disable=True) as progress:
            if progress_bytes:
                progress.update(progress_bytes)
            raise OSError("HTTP buffered tail lost")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    transport = HfTransport(token=False)
    with pytest.raises(OSError, match="buffered tail"):
        list(transport.open_file(REPO, SHA, "file"))
    # Progress omits any buffered tails lost across retries; file size cannot
    # bound those bytes either. Conservatively exhaust the current request.
    assert transport.received_bytes == sys.maxsize + progress_bytes


@pytest.fixture
def hub_http(monkeypatch):
    """Run the installed Hub downloader against synthetic HTTP bodies, including real resume buffering."""
    from huggingface_hub import file_download
    from huggingface_hub.utils import _http

    http = getattr(file_download, "httpx2", None)
    if http is None:
        import httpx as http

    clients = []

    def setup(
        files,
        *,
        interrupted=None,
        on_body=lambda: None,
        replace_client=False,
        prehook_replacement=False,
        initial_connect_error=False,
        missing_metadata=None,
        failed_transfer=None,
        xet_transfer=None,
        failed_xet_token=False,
        redirect_artifacts=False,
    ):
        received = []
        requests = []
        responses = []
        failed = set()

        class Body(http.SyncByteStream):
            def __init__(self, path, start):
                self.path, self.start = path, start

            def __iter__(self):
                on_body()
                content = files[self.path][self.start :]
                fail = self.path == interrupted and self.path not in failed
                if fail:
                    failed.add(self.path)
                    content = content[:15]
                received.append(len(content))
                yield content
                if fail:
                    if replace_client:
                        # Match Hub's client recreation after a connection error.
                        _http.close_session()
                    raise http.ReadTimeout("discard seven buffered bytes, then resume")

        def respond(request):
            if "/xet-read-token/" in request.url.path:
                if failed_xet_token:
                    return http.Response(403)
                return http.Response(
                    200,
                    headers={
                        "X-Xet-Cas-Url": "https://cas.test",
                        "X-Xet-Access-Token": "test-token",
                        "X-Xet-Token-Expiration": "9999999999",
                    },
                )
            path = request.url.path.split(f"/resolve/{SHA}/", 1)[1]
            if request.method == "HEAD" and path == missing_metadata:
                return http.Response(404)
            content = files[path]
            headers = {"X-Repo-Commit": SHA, "ETag": _sha(content), "Content-Length": str(len(content))}
            if request.method == "HEAD":
                if redirect_artifacts:
                    headers["Location"] = f"https://cdn.test/resolve/{SHA}/{path}"
                if path == xet_transfer:
                    headers.update(
                        {
                            "X-Xet-Hash": _sha(content),
                            "X-Xet-Refresh-Route": f"https://huggingface.co/api/datasets/{REPO}/xet-read-token/{SHA}",
                        }
                    )
                return http.Response(200, headers=headers)
            if path == failed_transfer:
                return http.Response(503, content=b"download failed")
            if initial_connect_error and "connect" not in failed:
                failed.add("connect")
                # Hub itself replaces the shared client before any GET body.
                raise http.ConnectError("retry with a fresh client", request=request)
            start = int(request.headers.get("Range", "bytes=0-").split("=")[1].rstrip("-"))
            requests.append((path, start))
            if start:
                headers.update(
                    {
                        "Content-Range": f"bytes {start}-{len(content) - 1}/{len(content)}",
                        "Content-Length": str(len(content) - start),
                    }
                )
            return http.Response(206 if start else 200, headers=headers, stream=Body(path, start))

        def factory():
            hooks = [fetch_module._count_http_body] if prehook_replacement else []
            client = http.Client(transport=http.MockTransport(respond), event_hooks={"response": hooks})
            clients.append(client)
            return client

        client = http.Client(transport=http.MockTransport(respond), event_hooks={"response": [responses.append]})
        clients.append(client)
        monkeypatch.setattr(_http, "_GLOBAL_CLIENT", client)
        monkeypatch.setattr(_http, "_GLOBAL_CLIENT_FACTORY", factory)
        monkeypatch.setattr(file_download.time, "sleep", lambda _: None)
        monkeypatch.setattr(file_download.constants, "DOWNLOAD_CHUNK_SIZE", 8)
        return SimpleNamespace(client=client, received=received, requests=requests, responses=responses)

    yield setup
    for client in clients:
        client.close()


@pytest.mark.parametrize("failed_token", [False, True])
def test_hub_xet_credential_get_preserves_measured_failure_allowance(tmp_path, monkeypatch, hub_http, failed_token):
    from huggingface_hub import file_download
    from huggingface_hub.utils import _xet

    from aisim_core.data.ensure import (
        DataPin,
        EnsuredData,
        _fetch_pinned,
        _pin_download_budget,
        data_download_budget,
    )

    @contextmanager
    def download_group(*, progress_callback, **_):
        def download(*_):
            progress_callback(
                SimpleNamespace(
                    total_bytes_completed=100,
                    total_transfer_bytes_completed=80,
                    total_bytes_completion_rate=100,
                    total_transfer_bytes_completion_rate=80,
                    total_bytes=100,
                )
            )
            raise OSError("interrupted measured Xet transfer")

        yield SimpleNamespace(start_download_file=download)

    monkeypatch.setattr(_xet, "get_xet_session", lambda: SimpleNamespace(new_file_download_group=download_group))
    monkeypatch.setattr(_xet, "XET_CONNECTION_INFO_CACHE", {})
    monkeypatch.setattr(file_download, "is_xet_available", lambda: True)
    files = build_repo(tmp_path)
    cache = Cache(tmp_path / "cache")
    other = Selection(category="fpm", model="m2", hardware="h200")
    for selection in (SEL, other):
        plan(selection, repo=REPO, revision=SHA, transport=FakeTransport(files), cache=cache)
    wire = hub_http(files, xet_transfer="fpm/m1/data.parquet", failed_xet_token=failed_token)
    transport = HfTransport(token=False)
    pin = DataPin(repo=REPO, revision=SHA, cache_dir=cache.root, max_bytes=4096)
    first, second = EnsuredData(config={}), EnsuredData(config={})
    with data_download_budget():
        with _pin_download_budget(first, pin), pytest.raises(TransferError):
            _fetch_pinned(SEL, pin, transport, first)
        assert first.downloaded_bytes == transport.received_bytes == (0 if failed_token else 80)
        with _pin_download_budget(second, pin):
            result = _fetch_pinned(other, pin, transport, second)
        assert second.downloaded_bytes == result.downloaded_bytes > 0
    assert any(r.request.method == "GET" and "/xet-read-token/" in r.request.url.path for r in wire.responses)


def test_hub_metadata_failure_preserves_shared_download_allowance(tmp_path, hub_http):
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    from aisim_core.data.ensure import (
        DataPin,
        EnsuredData,
        _fetch_pinned,
        _pin_download_budget,
        data_download_budget,
    )

    files = build_repo(tmp_path)
    target = "fpm/m1/data.parquet"
    cache = Cache(tmp_path / "cache")
    plan(SEL, repo=REPO, revision=SHA, transport=FakeTransport(files), cache=cache)
    # Metadata is cached for both selections, so only each Parquet transfer
    # costs bytes. The first file's HEAD fails before any artifact GET.
    other = Selection(category="fpm", model="m2", hardware="h200")
    other_plan = plan(other, repo=REPO, revision=SHA, transport=FakeTransport(files), cache=cache)
    [other_target] = [f.path for f in other_plan.files if not f.cached]
    wire = hub_http(files, missing_metadata=target)
    transport = HfTransport(token=False)
    pin = DataPin(repo=REPO, revision=SHA, cache_dir=cache.root, max_bytes=len(files[other_target]))
    first, second = EnsuredData(config={}), EnsuredData(config={})
    with data_download_budget():
        with _pin_download_budget(first, pin), pytest.raises(TransferError) as failure:
            _fetch_pinned(SEL, pin, transport, first)
        metadata_error = failure.value.__cause__
        assert isinstance(metadata_error, LocalEntryNotFoundError)
        assert isinstance(metadata_error.__cause__, HfHubHTTPError)
        assert metadata_error.__cause__.response.status_code == 404
        assert first.downloaded_bytes == transport.received_bytes == 0
        with _pin_download_budget(second, pin):
            result = _fetch_pinned(other, pin, transport, second)
        assert second.downloaded_bytes == result.downloaded_bytes == len(files[other_target])
    assert wire.requests == [(other_target, 0)]
    assert cache.path_for(REPO, SHA, other_target).read_bytes() == files[other_target]


@pytest.mark.parametrize("redirect", [False, True])
def test_hub_http_status_failure_before_progress_is_charged(hub_http, redirect):
    from huggingface_hub.errors import HfHubHTTPError

    hub_http({"file": b"data"}, failed_transfer="file", redirect_artifacts=redirect)
    transport = HfTransport(token=False)
    with pytest.raises(HfHubHTTPError, match="503"):
        list(transport.open_file(REPO, SHA, "file"))
    assert transport.received_bytes >= sys.maxsize


@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("cap", [21, 26, 27])
def test_hub_successful_http_resume_charges_discarded_bytes_to_request(tmp_path, hub_http, interrupted, cap):
    from aisim_core.data.ensure import (
        DataPin,
        DataTooLargeError,
        EnsuredData,
        _fetch_pinned,
        _pin_download_budget,
        data_download_budget,
    )

    files = build_repo(tmp_path)
    target = "fpm/m1/a.json"
    files[target] = b" " * 18 + b"{}"
    manifest = json.loads(files["fpm/m1/manifest.json"])
    manifest["artifacts"] = [_artifact_json("a", target, files[target], format="json", schema="unversioned")]
    files["fpm/m1/manifest.json"] = json.dumps(manifest).encode()
    _repin(files, "fpm/m1/manifest.json")
    cache = Cache(tmp_path / "cache")
    plan(SEL, repo=REPO, revision=SHA, transport=FakeTransport(files), cache=cache)
    wire = hub_http(files, interrupted=target if interrupted else None)
    transport = HfTransport(token=False)
    pin = DataPin(repo=REPO, revision=SHA, cache_dir=cache.root, max_bytes=cap)
    expected = 27 if interrupted else 20
    out = EnsuredData(config={})
    with data_download_budget():
        with _pin_download_budget(out, pin), pytest.raises(DataTooLargeError) if cap < expected else nullcontext():
            _fetch_pinned(SEL, pin, transport, out)
        assert out.downloaded_bytes == transport.received_bytes == sum(wire.received) == expected
        # A later preparation sees all bytes spent, including the discarded
        # tail, while the verified file remains free to read from the cache.
        later = EnsuredData(config={})
        with _pin_download_budget(later, pin):
            assert later.downloaded_bytes == expected
            assert _fetch_pinned(SEL, pin, transport, later).downloaded_bytes == 0
        assert later.downloaded_bytes == 0
    assert wire.requests == ([(target, 0), (target, 8)] if interrupted else [(target, 0)])
    assert cache.path_for(REPO, SHA, target).read_bytes() == files[target]
    # Existing client hooks survive; unscoped requests cannot keep charging a
    # finished download through the shared client's accounting hook.
    before = transport.received_bytes
    wire.client.get(f"https://huggingface.co/datasets/{REPO}/resolve/{SHA}/{target}")
    assert wire.responses and transport.received_bytes == before


def test_hub_http_accounting_isolates_parallel_downloads(hub_http):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from aisim_core.data.fetch import _count_http_body

    rendezvous = threading.Barrier(2)
    files = {"first.json": b"a" * 20, "second.json": b"b" * 31}
    wire = hub_http(files, on_body=lambda: rendezvous.wait(timeout=10))
    first, second = HfTransport(token=False), HfTransport(token=False)

    def download(transport, path):
        return b"".join(transport.open_file(REPO, SHA, path))

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(download, first, "first.json")
        b = pool.submit(download, second, "second.json")
        assert a.result() == files["first.json"]
        assert b.result() == files["second.json"]
        assert (first.received_bytes, second.received_bytes) == (20, 31)
        # Reusing one transport across fleet worker threads sums each body's
        # bytes once, without retaining either earlier request's context.
        a = pool.submit(download, first, "first.json")
        b = pool.submit(download, first, "second.json")
        assert a.result() == files["first.json"]
        assert b.result() == files["second.json"]
    assert first.received_bytes == 71 and second.received_bytes == 31
    assert sum(wire.received) == 102
    assert wire.client.event_hooks["response"].count(_count_http_body) == 1


@pytest.mark.parametrize("prehook_replacement", [False, True])
@pytest.mark.parametrize("initial_connect_error", [False, True])
def test_hub_successful_client_replacement_has_a_bounded_charge(hub_http, prehook_replacement, initial_connect_error):
    wire = hub_http(
        {"value.json": b"a" * 20},
        interrupted="value.json",
        replace_client=True,
        prehook_replacement=prehook_replacement,
        initial_connect_error=initial_connect_error,
    )
    transport = HfTransport(token=False)
    assert b"".join(transport.open_file(REPO, SHA, "value.json")) == b"a" * 20
    assert sum(wire.received) == 27
    # The first attempt receives 15 bytes but commits only one eight-byte
    # chunk; the resumed response receives 12. Charge the discarded seven too.
    assert transport.received_bytes == 27
    before = transport.received_bytes
    assert b"".join(transport.open_file(REPO, SHA, "value.json")) == b"a" * 20
    assert transport.received_bytes - before == 20


def test_successful_concurrent_transfers_follow_a_replaced_shared_client(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    old = SimpleNamespace(event_hooks={"response": []})
    replacement = SimpleNamespace(event_hooks={"response": []})
    active = [old]
    rendezvous = threading.Barrier(2)
    monkeypatch.setattr("huggingface_hub.utils.get_session", lambda: active[0])
    files = {"first": b"a" * 20, "second": b"b" * 31}

    def download(*, filename, local_dir, tqdm_class, **_):
        rendezvous.wait(timeout=10)
        if filename == "first":
            active[0] = replacement
        rendezvous.wait(timeout=10)
        # Both old-client responses remain in flight when the Hub reconnects.
        for hook in old.event_hooks["response"]:
            hook(SimpleNamespace(num_bytes_downloaded=7))
        with tqdm_class(total=len(files[filename]), name="huggingface_hub.http_get", disable=True) as progress:
            for hook in replacement.event_hooks["response"]:
                hook(SimpleNamespace(num_bytes_downloaded=len(files[filename])))
            progress.update(len(files[filename]))
        local = Path(local_dir) / filename
        local.write_bytes(files[filename])
        return str(local)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    transport = HfTransport(token=False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {path: pool.submit(lambda p: b"".join(transport.open_file(REPO, SHA, p)), path) for path in files}
        assert {path: future.result() for path, future in futures.items()} == files
    # Each response is attributed once to its own transfer, including the two
    # discarded seven-byte tails. A subsequent request can still spend budget.
    assert transport.received_bytes == 20 + 31 + 2 * 7
    assert replacement.event_hooks["response"].count(fetch_module._count_http_body) == 1
