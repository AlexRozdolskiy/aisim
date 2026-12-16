# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The KV-connector worker: protocol, fake engine, virtual pool and the real LMCache engine."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import mmap
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from aisim.kv_connector import numa, object_header, server, virtual_pool
from aisim.kv_connector.__main__ import main
from aisim.kv_connector.fake import FakeEngine
from aisim.kv_connector.rank import _Rank, claim_store
from aisim.kv_connector.supervisor import LMCacheEngine
from aisim.kv_connector.virtual_pool import HUGE_PAGE, SMALL_PAGE, map_hugepages, map_virtual

pytestmark = pytest.mark.unit

HELLO = {"v": 1, "dp_rank": 0, "block_size": 16}


def new(request_id, local, external, scheduled):
    return {"id": request_id, "local": local, "external": external, "scheduled": scheduled}


def step(new=(), resumed=(), running=(), finished=()):
    return {"new": list(new), "resumed": list(resumed), "running": list(running), "finished": list(finished)}


class Worker:
    """A worker with the fake engine and its one client."""

    def __init__(self, tmp_path: Path):
        # Unix socket paths are short; pytest's tmp_path is not.
        self._socket_dir = tempfile.TemporaryDirectory(prefix="kvc")
        self.socket_path = os.path.relpath(os.path.join(self._socket_dir.name, "s"))
        self._streams = []
        with socket.socket(socket.AF_UNIX) as stale:  # the socket file of a killed worker
            stale.bind(self.socket_path)
        self.out_dir = tmp_path
        self.exit_code = None
        # A daemon, so a failed assertion that leaves it reading does not keep pytest from exiting.
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        self.stream = self.connect()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for stream in self._streams:
            with contextlib.suppress(OSError):
                stream.close()
        self._thread.join(timeout=30)
        assert not self._thread.is_alive(), "the worker did not stop after disconnect"
        self._socket_dir.cleanup()

    def _serve(self):
        self.exit_code = main(
            ["--engine", "fake", "--socket", self.socket_path, "--out-dir", str(self.out_dir), "--block-size", "16"]
        )

    def connect(self):
        deadline = time.monotonic() + 30
        while True:
            assert self._thread.is_alive() and time.monotonic() < deadline, "the worker did not listen"
            try:
                client = socket.socket(socket.AF_UNIX)
                client.connect(self.socket_path)
                stream = client.makefile("rwb")
                client.close()
                self._streams.append(stream)
                return stream
            except OSError:  # the worker has not bound yet
                client.close()
                time.sleep(0.01)

    def send(self, op, **fields):
        self.stream.write(json.dumps({"op": op, **fields}).encode() + b"\n")
        self.stream.flush()

    def call(self, op, **fields):
        self.send(op, **fields)
        return json.loads(self.stream.readline())

    def finish(self):
        self._thread.join(timeout=30)
        assert not self._thread.is_alive(), "the worker did not stop"
        os.unlink(self.socket_path + ".lock")
        rows = [json.loads(line) for line in (self.out_dir / "requests.jsonl").read_text().splitlines()]
        return self.exit_code, json.loads((self.out_dir / "stats.json").read_text()), {row["id"]: row for row in rows}


@pytest.fixture
def worker_factory(tmp_path):
    with contextlib.ExitStack() as workers:
        yield lambda: workers.enter_context(Worker(tmp_path))


@pytest.mark.parametrize("flag", ["--sock", "--s", "--out-d", "--out"])
@pytest.mark.parametrize("equals", [False, True])
def test_worker_rejects_abbreviated_options_before_creating_files(tmp_path, capsys, flag, equals):
    out_dir = tmp_path / "results"
    socket_path = str(tmp_path / "worker.sock")
    args = ["--engine", "fake", "--socket", socket_path, "--out-dir", str(out_dir), "--block-size", "16"]
    extra = [f"{flag}=shared"] if equals else [flag, "shared"]
    with pytest.raises(SystemExit) as error:
        main(args + extra)
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    assert not out_dir.exists()
    assert not Path(socket_path).exists()


def test_worker_cleanup_after_an_assertion_failure(tmp_path):
    with pytest.raises(AssertionError, match="intentional failure"), Worker(tmp_path) as worker:
        assert worker.call("hello", **HELLO) == {"ok": True, "v": 1}
        raise AssertionError("intentional failure before close")
    assert not worker._thread.is_alive()
    assert not os.path.exists(worker._socket_dir.name)


@pytest.mark.parametrize("length", [8, 12])
def test_resumed_fake_hits_do_not_include_unknown_generated_tokens(length):
    engine = FakeEngine(4)
    engine.request("stored", [1] * 4 + [0] * 8)
    engine.start_load(step(new=[new("stored", 0, 0, 12)]))
    assert engine.wait_for_save()[1] == {"stored": 12}
    engine.request("resumed", [1] * 4)
    assert engine.lookup("resumed", local=0, length=length) == (4, 4)
    # The full-hit last-token rule still uses the actual sequence length.
    engine.request("full", [1] * 4)
    assert engine.lookup("full", local=0, length=4) == (3, 4)


@pytest.mark.parametrize("existing", [False, True])
def test_result_files_are_private_even_when_reopened(tmp_path, existing):
    names = ("requests.jsonl", "steps.jsonl", "stats.json")
    if existing:
        for name in names:
            path = tmp_path / name
            path.write_text("previous report")
            path.chmod(0o644)
    previous = os.umask(0o022)
    try:
        session = server.Session(FakeEngine(4), tmp_path, 16)
        session.handle({"op": "hello", **HELLO})
        session.handle({"op": "request", "id": "private", "tokens": [1, 2, 3, 4]})
        session.handle({"op": "close", "finished": ["private"]})
    finally:
        os.umask(previous)
    assert all((tmp_path / name).stat().st_mode & 0o777 == 0o600 for name in names)
    assert json.loads((tmp_path / "requests.jsonl").read_text())["id"] == "private"


def test_failed_engine_startup_clears_reports_only_after_claim(tmp_path, monkeypatch):
    from aisim.kv_connector import supervisor

    names = ("stats.json", "requests.jsonl", "steps.jsonl", "ops.jsonl")
    for name in names:
        (tmp_path / name).write_text("previous successful attempt")

    def fail(options):
        raise RuntimeError("LMCache version check failed")

    monkeypatch.setattr(supervisor, "LMCacheEngine", fail)
    with tempfile.TemporaryDirectory(prefix="kvc") as directory:
        path = str(Path(directory) / "s")
        args = [
            "--socket",
            path,
            "--out-dir",
            str(tmp_path),
            "--block-size",
            "16",
            "--model",
            "test/model",
            "--lmcache-config",
            "unused.yaml",
            "--numa-node",
            "off",
        ]
        claim = server.claim_socket(path)
        try:
            with pytest.raises(RuntimeError, match="another worker is serving"):
                main(args)
            assert all((tmp_path / name).read_text() == "previous successful attempt" for name in names)
        finally:
            os.close(claim)
        with pytest.raises(RuntimeError, match="LMCache version check failed"):
            main(args)
    assert not any((tmp_path / name).exists() for name in names)


def test_socket_claim_does_not_remove_another_workers_starting_endpoint():
    with tempfile.TemporaryDirectory(prefix="kvc") as directory:
        path = str(Path(directory) / "s")
        other = path + ".starting"
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(other)
            listener.listen()
            claim = server.claim_socket(path)
            try:
                with socket.socket(socket.AF_UNIX) as client:
                    client.connect(other)
                    connection, _ = listener.accept()
                    connection.close()
            finally:
                os.close(claim)


@pytest.mark.parametrize("long_name", [False, True])
def test_socket_readiness_staging_fits_the_public_path_and_preserves_occupied_names(monkeypatch, long_name):
    with tempfile.TemporaryDirectory(prefix="kvc") as directory:
        name = "s" * (103 - len(directory.encode()) - 1) if long_name else "s"
        path = str(Path(directory) / name)
        occupied = Path(directory) / ("a" * min(12, len(name)))
        candidates = iter(["a" * 32, "b" * 32])
        monkeypatch.setattr(server.uuid, "uuid4", lambda: SimpleNamespace(hex=next(candidates)))
        with (
            socket.socket(socket.AF_UNIX) as other,
            socket.socket(socket.AF_UNIX) as listener,
            socket.socket(socket.AF_UNIX) as reused,
        ):
            other.bind(str(occupied))
            other.listen()
            rename = os.rename
            published = []

            def publish(staging, endpoint):
                rename(staging, endpoint)
                # Another listener can use the staging name immediately after publication.
                reused.bind(str(staging))
                reused.listen()
                published.append(str(staging))

            monkeypatch.setattr(os, "rename", publish)

            class ReadyListener:
                def bind(self, staging):
                    assert len(staging.encode()) <= len(path.encode())
                    listener.bind(staging)

                def listen(self):
                    assert not Path(path).exists()
                    listener.listen()

            server._listen(ReadyListener(), path)
            for endpoint, accepting in ((path, listener), (str(occupied), other), (published[0], reused)):
                with socket.socket(socket.AF_UNIX) as client:
                    client.connect(endpoint)
                    connection, _ = accepting.accept()
                    connection.close()


@pytest.mark.parametrize(
    "first",
    [
        {"op": "hello", **HELLO, "v": 2},
        {"op": "hello", **HELLO, "block_size": 32},
        {"op": "lookup", "id": "a", "local": 0, "len": 1},
    ],
)
def test_bad_first_message_stops_the_worker(worker_factory, first):
    worker = worker_factory()
    assert "error" in worker.call(**first)
    exit_code, stats, _ = worker.finish()
    assert exit_code == 1 and "error" in stats


def test_reused_request_id_and_a_path_that_is_not_a_socket_are_rejected(tmp_path, worker_factory):
    worker = worker_factory()
    assert worker.call("hello", **HELLO) == {"ok": True, "v": 1}
    worker.send("request", id="a", tokens=[1, 2])
    assert "already in use" in worker.call("request", id="a", tokens=[3])["error"]
    assert worker.finish()[0] == 1
    other = tmp_path / "notes"
    other.write_text("keep")
    with pytest.raises(RuntimeError, match="not a socket"):
        main(["--engine", "fake", "--socket", str(other), "--out-dir", str(tmp_path), "--block-size", "16"])
    assert other.read_text() == "keep"


def test_second_client_is_refused(tmp_path, worker_factory):
    worker = worker_factory()
    assert worker.call("hello", **HELLO) == {"ok": True, "v": 1}
    assert "error" in json.loads(worker.connect().readline())
    # A second worker must not take the socket away from the one that serves it.
    with pytest.raises(RuntimeError, match="another worker is serving"):
        main(["--engine", "fake", "--socket", worker.socket_path, "--out-dir", str(tmp_path), "--block-size", "16"])
    assert worker.call("close", finished=[]) == {"ok": True}
    assert worker.finish()[0] == 0


@pytest.mark.parametrize("existing", [False, True])
def test_claimed_socket_lock_is_private(tmp_path, existing):
    path = str(tmp_path / "worker.sock")
    lock_path = Path(path + ".lock")
    if existing:
        lock_path.touch()
        lock_path.chmod(0o644)
    claim = server.claim_socket(path)
    try:
        assert lock_path.stat().st_mode & 0o777 == 0o600
    finally:
        os.close(claim)


@pytest.mark.parametrize("existing", [False, True])
def test_supervisor_creates_a_private_operation_log_before_starting_ranks(tmp_path, monkeypatch, existing):
    from aisim.kv_connector import supervisor

    ops_path = tmp_path / "ops.jsonl"
    if existing:
        ops_path.write_text("previous run\n")
        ops_path.chmod(0o644)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("VLLM_RPC_BASE_PATH", "unused")
    monkeypatch.setattr(supervisor, "_versions", lambda any_version: {})

    def process(**kwargs):
        # The supervisor must create it privately before any rank can append to it.
        assert ops_path.stat().st_mode & 0o777 == 0o600
        assert ops_path.read_text() == ""
        return SimpleNamespace(start=lambda: None)

    context = SimpleNamespace(
        Pipe=lambda: (None, SimpleNamespace(close=lambda: None)),
        Process=process,
    )
    monkeypatch.setattr(supervisor.multiprocessing, "get_context", lambda method: context)
    monkeypatch.setattr(LMCacheEngine, "_all", lambda self: [{"pid": 123, "logical_g2_bytes": 0, "pool": {}}])
    engine = LMCacheEngine(SimpleNamespace(ops_path=str(ops_path), tp=1, any_version=False, rank_timeout=1))
    engine._rpc_dir.cleanup()


@pytest.mark.parametrize("transfer_fails", [False, True])
def test_nixl_save_result_reaches_the_client_after_the_cpu_copy(tmp_path, monkeypatch, worker_factory, transfer_fails):
    from aisim.kv_connector import fake

    copied, stored, operations = [], [], []
    rank = _Rank.__new__(_Rank)
    rank._counts, rank._gpu, rank._bad_object = Counter(), SimpleNamespace(tokens={}), None
    rank._log = lambda op, **fields: operations.append((op, fields))

    async def mem_to_storage(keys):
        assert copied == ["a"]  # the GPU-to-CPU copy has already completed
        if transfer_fails:
            raise OSError("NIXL write failed after CPU copy")
        stored.extend(keys)

    nixl = SimpleNamespace(
        mem_to_storage=mem_to_storage,
        storage_to_mem=lambda keys: [],
        _format_object_key=str,
        memory_allocator=SimpleNamespace(align_bytes=8192),
    )
    rank._engine = SimpleNamespace(
        storage_manager=SimpleNamespace(storage_backends={"NixlStorageBackend": nixl}),
        lookup=lambda *args, **kwargs: 0,
        lookup_pins={},
    )
    rank._trace_engine()

    def save():
        copied.append("a")
        rank._gpu.tokens["a"] = 256
        try:
            asyncio.run(nixl.mem_to_storage(["object"]))
        except OSError:
            pass  # LMCache logs transfer errors and returns from wait_for_save anyway

    rank._worker = SimpleNamespace(
        wait_for_save=save, get_block_ids_with_load_errors=lambda: set(), clear_connector_metadata=lambda: None
    )

    class RankPipe:
        """In-process transport retaining the rank's success/error envelope."""

        def send(self, message):
            assert message == ("save",)
            try:
                self.reply = (True, rank.save())
            except Exception as error:
                self.reply = (False, str(error))

        def poll(self, timeout):
            return True

        def recv(self):
            return self.reply

    supervisor = LMCacheEngine.__new__(LMCacheEngine)
    supervisor._pipes, supervisor._rank_timeout = [RankPipe()], 1
    engine = FakeEngine(256)
    engine.wait_for_save = supervisor.wait_for_save
    monkeypatch.setattr(fake, "FakeEngine", lambda chunk_size: engine)
    worker = worker_factory()
    worker.call("hello", **HELLO)
    worker.send("request", id="a", tokens=[0] * 256)
    worker.call("start_load", step=step(new=[new("a", 0, 0, 256)]))
    reply = worker.call("wait_for_save")
    if transfer_fails:
        assert "NIXL write failed after CPU copy" in reply["error"]
        exit_code, stats, _ = worker.finish()
        assert exit_code == 1 and "NIXL write failed after CPU copy" in stats["error"]
        assert not stored and not operations
    else:
        assert reply["ok"] is True
        assert worker.call("close", finished=["a"]) == {"ok": True}
        exit_code, stats, rows = worker.finish()
        assert exit_code == 0 and "error" not in stats
        assert rows["a"]["saved"] == 256 and stored == ["object"]
        assert rank._counts == {"put_ops": 1, "put_objects": 1, "put_bytes": 8192}
        assert operations[0][0] == "put" and operations[0][1]["bytes"] == 8192


def test_round_trip_writes_per_request_and_step_outputs(tmp_path, worker_factory):
    worker = worker_factory()
    worker.call("hello", **HELLO)
    prompt = [token // 256 for token in range(800)]
    worker.send("request", id="a", tokens=prompt[:600])
    assert worker.call("lookup", id="a", local=0, len=600) == {"external": 0}
    assert worker.call("start_load", step=step(new=[new("a", 0, 0, 300)])) == {
        "ok": True, "load_ms": 0.0, "transfers": True
    }  # fmt: skip
    assert worker.call("wait_for_save") == {"ok": True, "save_ms": 0.0}
    # A prefill continued short of the next chunk loads and saves nothing.
    reply = worker.call("start_load", step=step(running=[{"id": "a", "computed": 300, "scheduled": 100}]))
    assert reply["transfers"] is False
    worker.call("wait_for_save")
    worker.call("start_load", step=step(running=[{"id": "a", "computed": 400, "scheduled": 200}]))
    worker.call("wait_for_save")

    worker.send("request", id="b", tokens=prompt)
    assert worker.call("lookup", id="b", local=0, len=800) == {"external": 512}
    # Not admitted: the next pass asks again with its current local hit.
    assert worker.call("lookup", id="b", local=272, len=800) == {"external": 240}
    worker.call("start_load", step=step(new=[new("b", 272, 240, 288)], finished=["a"]))
    worker.call("wait_for_save")
    assert worker.call("close", finished=["b"]) == {"ok": True}

    exit_code, stats, rows = worker.finish()
    assert exit_code == 0
    assert rows["a"] | {"prompt_sha": ""} == {
        "id": "a", "prompt_sha": "", "prompt_len": 600, "local": 0, "hit": 0, "external": 0, "loaded": 0, "saved": 512
    }  # fmt: skip
    # The load is chunk-aligned: it re-reads the chunk that straddles the local hit.
    assert (rows["b"]["hit"], rows["b"]["external"], rows["b"]["loaded"], rows["b"]["saved"]) == (512, 240, 256, 256)
    little_endian = b"".join(token.to_bytes(4, "little") for token in prompt)
    assert rows["b"]["prompt_sha"] == hashlib.sha256(little_endian).hexdigest()[:16]
    steps = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert [(row["id"], row["new"], row["finished"], row["loaded_tokens"], row["saved_tokens"]) for row in steps] == [
        (0, 1, 0, 0, 256),
        (1, 0, 0, 0, 0),
        (2, 0, 0, 0, 256),
        (3, 1, 1, 256, 256),
    ]
    assert stats["client"] == {"dp_rank": 0}
    assert stats["totals"] | {"load_ms": 0, "save_ms": 0} == {
        "requests": 2, "lookups": 3, "steps": 4, "external_tokens": 240, "loaded_tokens": 256, "saved_tokens": 768,
        "load_ms": 0, "save_ms": 0,
    }  # fmt: skip


@pytest.mark.parametrize("failure", [{"error": "kv_connector: no reply"}, {}])
def test_close_of_a_failed_or_unfinished_run_is_reported_as_a_failure(worker_factory, failure):
    worker = worker_factory()
    worker.call("hello", **HELLO)
    worker.send("request", id="a", tokens=[0] * 600)
    worker.call("lookup", id="a", local=0, len=600)
    # The client names its failure; without one, the step it never saved is the failure.
    worker.call("start_load", step=step(new=[new("a", 0, 0, 600)]))
    assert worker.call("close", finished=[], **failure) == {"ok": True}
    exit_code, stats, _ = worker.finish()
    expected = failure.get("error", "close before the step's wait_for_save")
    assert exit_code == 1 and stats["error"] == f"the run failed: {expected}" and "engine" in stats


@pytest.mark.parametrize("interruption", ["disconnect", "sigterm"])
@pytest.mark.parametrize("completion", ["success", "client_error", "unfinished"])
def test_interruption_after_close_preserves_the_completed_results(
    monkeypatch, worker_factory, interruption, completion
):
    from aisim.kv_connector import fake

    engine = FakeEngine(256)
    close_started, allow_close = threading.Event(), threading.Event()
    original_close = engine.close

    def close(finished):
        close_started.set()
        assert allow_close.wait(timeout=30), "the test did not release close"
        return original_close(finished)

    engine.close = close
    monkeypatch.setattr(fake, "FakeEngine", lambda chunk_size: engine)
    if interruption == "sigterm":
        original_handle = server.Session.handle

        def handle(session, message):
            reply = original_handle(session, message)
            if message["op"] == "close":
                # The signal handler raises this same exception between close and its reply.
                server._terminate(signal.SIGTERM, None)
            return reply

        monkeypatch.setattr(server.Session, "handle", handle)

    worker = worker_factory()
    worker.call("hello", **HELLO)
    worker.send("request", id="a", tokens=[0] * 600)
    worker.call("start_load", step=step(new=[new("a", 0, 0, 600)]))
    if completion != "unfinished":
        worker.call("wait_for_save")
    failure = {"error": "the client failed"} if completion == "client_error" else {}
    try:
        worker.send("close", finished=["a"], **failure)
        assert close_started.wait(timeout=30), "the worker did not start close"
        if interruption == "disconnect":
            worker.stream.close()  # the close reply must fail after the engine has drained
    finally:
        allow_close.set()

    exit_code, stats, rows = worker.finish()
    assert stats["engine"] == {"stored_chunks": 0 if completion == "unfinished" else 2}
    assert stats["totals"]["requests"] == 1 and rows["a"]["prompt_len"] == 600
    if completion == "success":
        assert exit_code == 0 and "error" not in stats
    else:
        expected = failure.get("error", "close before the step's wait_for_save")
        assert exit_code == 1 and stats["error"] == f"the run failed: {expected}"


@pytest.mark.parametrize(
    ("error", "unreadable"),
    [
        (PermissionError("smaps access denied"), [123]),
        (OSError("smaps read failed"), [123]),
        (ValueError("smaps has no Pss line"), [123]),
        (FileNotFoundError("process exited"), []),
        (ProcessLookupError("process exited"), []),
    ],
)
def test_stats_identify_unreadable_memory_samples(monkeypatch, worker_factory, error, unreadable):
    from aisim.kv_connector import fake

    engine = FakeEngine(256)
    engine.pids = (123,)
    monkeypatch.setattr(fake, "FakeEngine", lambda chunk_size: engine)
    monkeypatch.setattr(server._MemorySampler, "_run", lambda self: None)
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: str(path) == "/proc/self/smaps_rollup" or exists(path))

    def read_proc(path, field):
        if path.startswith("/proc/123/"):
            if field == "Pss:":
                raise error
            return 8192  # do not include half of an unreadable process's sample
        return {"VmRSS:": 4096, "Pss:": 2048}[field]

    monkeypatch.setattr(server, "_proc_kb", read_proc)
    worker = worker_factory()
    worker.call("hello", **HELLO)
    worker.call("close", finished=[])
    exit_code, stats, _ = worker.finish()
    assert exit_code == 0 and "error" not in stats
    assert stats["memory"] == {
        "rss_bytes": 4096,
        "pss_bytes": 2048,
        "peak_rss_bytes": 4096,
        "peak_pss_bytes": 2048,
        "logical_g2_bytes": 0,
        "unreadable_pids": unreadable,
    }


def test_memory_sampler_keeps_past_gaps_visible_after_recovery(monkeypatch):
    monkeypatch.setattr(server._MemorySampler, "_run", lambda self: None)
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: str(path) == "/proc/self/smaps_rollup" or exists(path))

    def unreadable(path, field):
        if "/123/" in path:
            raise PermissionError("smaps access denied")
        return 1024

    monkeypatch.setattr(server, "_proc_kb", unreadable)
    sampler = server._MemorySampler((123,))
    assert sampler.report()["unreadable_pids"] == [123]
    monkeypatch.setattr(server, "_proc_kb", lambda path, field: 1024)
    report = sampler.report()
    assert report["rss_bytes"] == report["pss_bytes"] == 2048
    assert report["unreadable_pids"] == [123]  # an earlier peak may still have missed the rank


def test_engine_error_is_reported_and_stops_the_worker(worker_factory):
    worker = worker_factory()
    worker.call("hello", **HELLO)
    worker.send("request", id="a", tokens=[0] * 600)
    worker.call("lookup", id="a", local=0, len=600)
    # LMCache asserts that the admitted external tokens are the ones it reported.
    reply = worker.call("start_load", step=step(new=[new("a", 0, 256, 344)]))
    assert "does not match the lookup" in reply["error"]
    exit_code, stats, rows = worker.finish()
    assert exit_code == 1 and "ValueError" in stats["error"] and stats["totals"]["lookups"] == 1
    assert rows["a"]["hit"] == 0  # what was measured before the error is kept


def _prefix_script(engine):
    """A prefill over two passes, a second request that reuses it, and a preemption."""
    prompt = list(range(1300))
    engine.request("a", prompt[:1100])
    assert engine.lookup("a", 0, 1100) == (0, 0)
    assert engine.start_load(step(new=[new("a", 0, 0, 600)]))[1] == {}
    assert engine.step_transfers
    assert engine.wait_for_save()[1] == {"a": 512}
    # The prefill continues in the next pass and completes two more chunks.
    assert engine.start_load(step(running=[{"id": "a", "computed": 600, "scheduled": 500}]))[1] == {}
    assert engine.wait_for_save()[1] == {"a": 512}

    engine.request("b", prompt)
    assert engine.lookup("b", 512, 1300) == (512, 1024)
    assert engine.start_load(step(new=[new("b", 512, 512, 276)], finished=["a"]))[1] == {"b": 512}
    assert engine.wait_for_save()[1] == {"b": 256}

    # Preempted after 240 output tokens: vLLM looks the request up again and resumes it. "c"
    # is resumed without ever having been admitted: its first admission was undone.
    assert engine.lookup("b", 0, 1540) == (1280, 1280)
    engine.request("c", prompt[:300])
    assert engine.lookup("c", 0, 300) == engine.lookup("c", 0, 300) == (256, 256)
    resumed = [new("b", 0, 1280, 260), new("c", 0, 256, 44)]
    assert engine.start_load(step(resumed=resumed))[1] == {"b": 1280, "c": 256}
    assert engine.step_transfers
    # The prompt of "b" ends below the chunk boundary at 1536, so no chunk of output tokens is saved.
    assert engine.wait_for_save()[1] == {}

    # A cold prompt shorter than a chunk is neither loaded nor saved: the step moves no KV data.
    engine.request("d", list(range(5000, 5100)))
    assert engine.lookup("d", 0, 100) == (0, 0)
    assert engine.start_load(step(new=[new("d", 0, 0, 100)]))[1] == {}
    assert not engine.step_transfers
    assert engine.wait_for_save()[1] == {}


def test_fake_engine_answers_the_script_as_lmcache_does():
    _prefix_script(FakeEngine(chunk_size=256))


def test_sigterm_stops_the_worker_and_keeps_its_stats(tmp_path):
    # A short directory keeps the socket path within the length a Unix socket allows.
    socket_dir = tempfile.mkdtemp(prefix="kvc")
    socket_path = os.path.relpath(os.path.join(socket_dir, "s"))
    command = [sys.executable, "-m", "aisim.kv_connector", "--engine", "fake", "--block-size", "16"]
    worker = subprocess.Popen([*command, "--socket", socket_path, "--out-dir", str(tmp_path)])
    try:
        deadline = time.monotonic() + 60
        while not os.path.exists(socket_path):  # the path appears once the worker listens
            assert worker.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(socket_path)
            client.sendall(json.dumps({"op": "hello", **HELLO}).encode() + b"\n")
            assert json.loads(client.makefile().readline()) == {"ok": True, "v": 1}
            worker.send_signal(signal.SIGTERM)
            assert worker.wait(timeout=30) == 1
    finally:
        worker.kill()
        worker.wait()
        shutil.rmtree(socket_dir, ignore_errors=True)
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert "SIGTERM" in stats["error"] and stats["client"] == {"dp_rank": 0}


def test_object_header_tells_a_swapped_stale_or_corrupted_object():
    size = 2 * 4096
    pool = ctypes.create_string_buffer(2 * size)
    first, second = ctypes.addressof(pool), ctypes.addressof(pool) + size
    headers = object_header.Headers(rank=0, verify=True)
    headers.saved(first, size, "m@1@0@a@bf16")
    headers.saved(second, size, "m@1@0@b@bf16")
    headers.loaded(first, size, "m@1@0@a@bf16", in_pool=True)
    # The first 4 KiB of each object are its own and leave no run of zeros.
    assert pool.raw[:4096] != pool.raw[size : size + 4096] and bytes(64) not in pool.raw[:4096]
    assert pool.raw[4096:size] == bytes(size - 4096)
    with pytest.raises(ValueError, match="holds another object .*generation 2"):
        headers.loaded(second, size, "m@1@0@a@bf16", in_pool=True)

    # An intact copy of the same object that is not the one last saved at this place.
    object_header.write(first, size, "m@1@0@a@bf16", 0, 7)
    with pytest.raises(ValueError, match="not the one last saved there"):
        headers.loaded(first, size, "m@1@0@a@bf16", in_pool=True)
    headers.loaded(first, size, "m@1@0@a@bf16", in_pool=False)  # a store may hold an older copy

    for offset, reason in ((2000, "corrupted in its first 4096 bytes"), (9, "no intact header")):
        pool[offset] = bytes([pool[offset][0] ^ 1])
        with pytest.raises(ValueError, match=reason):
            headers.loaded(first, size, "m@1@0@a@bf16", in_pool=False)


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="the pools use Linux memfd and mmap flags")


@linux_only
@pytest.mark.skipif(mmap.PAGESIZE != SMALL_PAGE, reason="the non-hugepage virtual pool requires 4 KiB host pages")
def test_virtual_pool_gives_each_object_a_private_header_page_over_one_shared_body():
    def pss():
        line = next(
            line for line in Path("/proc/self/smaps_rollup").read_text().splitlines() if line.startswith("Pss:")
        )
        return int(line.split()[1]) * 1024

    object_bytes, objects = 8 << 20, 64
    before = pss()
    address = map_virtual(objects * object_bytes, object_bytes)
    pool = (ctypes.c_uint8 * (objects * object_bytes)).from_address(address)
    body = bytes(pool[SMALL_PAGE:object_bytes])
    assert len(set(body)) > 200  # random, not zeros
    assert bytes(pool[-len(body) :]) == body  # every object shares it
    for index in range(objects):
        pool[index * object_bytes] = index + 1
        pool[index * object_bytes + SMALL_PAGE - 1] = index + 1
    assert [pool[index * object_bytes] for index in range(objects)] == list(range(1, objects + 1))
    assert bytes(pool[SMALL_PAGE:object_bytes]) == body
    assert pss() - before < objects * object_bytes // 8  # one body, the header pages, and this test's copies
    with pytest.raises(ValueError, match="needs --real-pool"):
        map_virtual(objects * object_bytes + SMALL_PAGE, object_bytes)


@linux_only
@pytest.mark.parametrize("host_page", [16384, 65536])
def test_virtual_pool_rejects_larger_host_pages_before_mapping(monkeypatch, host_page):
    monkeypatch.setattr(mmap, "PAGESIZE", host_page)
    monkeypatch.setattr(virtual_pool, "_mmap", lambda *args: pytest.fail("unsupported host reached mmap"))
    with pytest.raises(ValueError, match=f"host uses {host_page}-byte pages:.*--real-pool"):
        map_virtual(4 * 262144, 262144)


@linux_only
@pytest.mark.parametrize("host_page", [16384, 65536])
def test_virtual_pool_hugepages_accepts_larger_base_pages(monkeypatch, host_page):
    monkeypatch.setattr(mmap, "PAGESIZE", host_page)

    def unavailable(count, numa_node):
        assert count == 5  # Four private header hugepages and one shared body hugepage.
        assert numa_node is None
        raise OSError("test hugepage pool is unavailable")

    monkeypatch.setattr(virtual_pool, "_need_hugepages", unavailable)
    with pytest.raises(OSError, match="test hugepage pool is unavailable"):
        map_virtual(8 * HUGE_PAGE, 2 * HUGE_PAGE, hugepages=True)


TWO_NODES = {0: ({0, 1}, 100), 1: ({4, 5}, 300)}
REFUSED = OSError(1, "Operation not permitted")


@pytest.mark.parametrize(
    ("choice", "nodes", "refused", "bound", "outcome"),
    [
        ("auto", TWO_NODES, None, (1, {4, 5}), {"node": 1, "cpus": 2}),  # the node with the most free memory
        ("auto", {0: ({0, 1}, 100)}, None, None, {"node": None, "reason": "1 usable NUMA nodes"}),
        ("auto", {}, None, None, {"node": None, "reason": "0 usable NUMA nodes"}),  # not Linux
        ("auto", TWO_NODES, REFUSED, None, "binding to node 1 was refused"),
        ("off", TWO_NODES, None, None, {"node": None, "reason": "--numa-node off"}),
        (0, TWO_NODES, None, (0, {0, 1}), {"node": 0, "cpus": 2}),
        (0, {0: ({0, 1}, 100)}, None, (0, {0, 1}), {"node": 0, "cpus": 2}),
        (2, TWO_NODES, None, None, RuntimeError),  # not a usable node
        (0, TWO_NODES, REFUSED, None, OSError),
    ],
)
def test_numa_binding_decision(choice, nodes, refused, bound, outcome):
    calls = []

    def apply(node, cpus):
        if refused:
            raise refused
        calls.append((node, cpus))

    if isinstance(outcome, type):
        with pytest.raises(outcome):
            numa.bind(choice, nodes, apply)
    elif isinstance(outcome, str):  # auto never fails the worker: one warning, and the reason in the stats
        with pytest.warns(UserWarning, match="not bound to NUMA node 1"):
            assert outcome in numa.bind(choice, nodes, apply)["reason"]
    else:
        assert numa.bind(choice, nodes, apply) == outcome
    assert calls == ([bound] if bound else [])


@pytest.mark.parametrize("choice", ["auto", 1])
@pytest.mark.parametrize(("previous_mode", "previous_mask"), [(0, 0), (3, 3)])
def test_numa_affinity_failure_restores_the_previous_memory_policy(monkeypatch, choice, previous_mode, previous_mask):
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(machine="x86_64"), raising=False)
    policy = [previous_mode, previous_mask]

    def syscall(number, *args):
        if number.value == numa._GET_MEMPOLICY[os.uname().machine]:
            ctypes.cast(args[0], ctypes.POINTER(ctypes.c_int))[0] = policy[0]
            args[1][0] = policy[1]
        else:
            policy[:] = [args[0].value, args[1][0]]
        return 0

    def refuse_affinity(pid, cpus):
        assert policy == [numa._MPOL_BIND, 2]  # memory binding succeeded before the CPU race
        raise OSError(22, "CPUs became unavailable")

    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(syscall=syscall))
    monkeypatch.setattr(os, "sched_setaffinity", refuse_affinity, raising=False)
    if choice == "auto":
        with pytest.warns(UserWarning, match="CPUs became unavailable"):
            assert numa.bind(choice, TWO_NODES, numa._apply)["node"] is None
    else:
        with pytest.raises(OSError, match="CPUs became unavailable"):
            numa.bind(choice, TWO_NODES, numa._apply)
    assert policy == [previous_mode, previous_mask]


def test_numa_failed_memory_policy_restore_cannot_report_an_unbound_worker(monkeypatch):
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(machine="x86_64"), raising=False)
    calls = []

    def syscall(number, *args):
        calls.append(number.value)
        return -1 if len(calls) == 3 else 0

    def refuse_affinity(pid, cpus):
        raise OSError(22, "CPUs became unavailable")

    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(syscall=syscall))
    monkeypatch.setattr(os, "sched_setaffinity", refuse_affinity, raising=False)
    with pytest.raises(RuntimeError, match="cannot restore NUMA memory policy"):
        numa.bind("auto", TWO_NODES, numa._apply)
    assert len(calls) == 3


def test_numa_nodes_are_limited_to_the_allowed_memory_nodes_and_cpus(tmp_path, monkeypatch):
    # Node 2 has memory only, node 3 is outside the cpuset's memory nodes, CPUs 2, 3, 6 and 7 outside the affinity.
    for node, cpus in enumerate(["0-3", "4-7", "", "8-11"]):
        (tmp_path / f"node{node}").mkdir()
        (tmp_path / f"node{node}/cpulist").write_text(cpus + "\n")
        (tmp_path / f"node{node}/meminfo").write_text(f"Node {node} MemTotal: 9 kB\nNode {node} MemFree: {node + 5} kB")
    (tmp_path / "status").write_text("Cpus_allowed_list:\t0-11\nMems_allowed_list:\t0-2\n")
    monkeypatch.setattr(numa, "_NODES", tmp_path)
    monkeypatch.setattr(numa, "_STATUS", tmp_path / "status")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 4, 5, 8}, raising=False)
    assert numa.usable_nodes() == {0: ({0, 1}, 5), 1: ({4, 5}, 6)}
    assert numa.node_option("off") == "off" and numa.node_option("1") == 1
    # A real pool that fits no node leaves the worker unbound instead of failing its allocation.
    assert numa.bind("auto", TWO_NODES, None, need_kb=301) == {
        "node": None,
        "reason": "no NUMA node has 301 kB free for the pool",
    }


@linux_only
def test_hugepage_pools_fail_loudly_when_the_host_cannot_back_them():
    with pytest.raises(ValueError, match="multiple of 2 MiB"):
        map_hugepages(HUGE_PAGE + SMALL_PAGE)
    with pytest.raises(ValueError, match="needs --real-pool"):
        map_virtual(4 * (HUGE_PAGE + SMALL_PAGE), HUGE_PAGE + SMALL_PAGE, hugepages=True)
    free = Path("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages")
    free_pages = int(free.read_text()) - int(free.with_name("resv_hugepages").read_text()) if free.exists() else 0
    if free_pages >= 5:
        # Two objects of two hugepages: a private header hugepage each, and one shared body.
        pool = (ctypes.c_uint8 * (4 * HUGE_PAGE)).from_address(map_virtual(4 * HUGE_PAGE, 2 * HUGE_PAGE, True))
        pool[0], pool[2 * HUGE_PAGE] = 1, 2
        assert (pool[0], pool[2 * HUGE_PAGE]) == (1, 2) and pool[HUGE_PAGE + 7] == pool[3 * HUGE_PAGE + 7]
        # Past its first 4 KiB a header hugepage holds random bytes, the same in every object.
        rest = bytes(pool[SMALL_PAGE:HUGE_PAGE])
        assert len(set(rest)) > 200 and rest == bytes(pool[2 * HUGE_PAGE + SMALL_PAGE : 3 * HUGE_PAGE])
        ctypes.memset(map_hugepages(2 * HUGE_PAGE), 1, 2 * HUGE_PAGE)
    elif free_pages < 2:  # with 2 to 4 free pages one of the two mappings can succeed
        with pytest.raises(OSError, match="use_hugepages is set but"):
            map_virtual(4 * HUGE_PAGE, 2 * HUGE_PAGE, hugepages=True)
        with pytest.raises(OSError, match="use_hugepages is set but"):
            map_hugepages(2 * HUGE_PAGE)


@pytest.mark.parametrize(("node_free", "reserved", "allowed"), [(0, 0, False), (5, 1, True), (5, 4, False)])
def test_hugepage_preflight_uses_the_bound_nodes_capacity(tmp_path, monkeypatch, node_free, reserved, allowed):
    host = tmp_path / "host"
    node = tmp_path / "node1/hugepages/hugepages-2048kB"
    host.mkdir()
    node.mkdir(parents=True)
    (host / "free_hugepages").write_text("100")
    (host / "resv_hugepages").write_text(str(reserved))
    (node / "free_hugepages").write_text(str(node_free))
    monkeypatch.setattr(virtual_pool, "_HUGE_POOL", host)
    monkeypatch.setattr(virtual_pool, "_NODES", tmp_path)
    virtual_pool._need_hugepages(3)  # the host-wide count alone would admit every case
    if allowed:
        virtual_pool._need_hugepages(3, numa_node=1)
    else:
        with pytest.raises(OSError, match="bound NUMA node 1"):
            virtual_pool._need_hugepages(3, numa_node=1)


def test_saves_need_a_store_of_the_workers_own_or_an_explicit_flag(tmp_path):
    def nixl(path, backend="POSIX"):
        extra = {"enable_nixl_storage": True, "nixl_backend": backend, "nixl_path": path and str(path)}
        return SimpleNamespace(extra_config=extra)

    claim_store(SimpleNamespace(extra_config=None), False)  # the CPU pool alone keeps nothing
    own, served = tmp_path / "own", tmp_path / "served"
    claim_store(nixl(own), False)
    (own / "object").write_text("synthetic")
    claim_store(nixl(own), False)  # a later run, or another rank, of a store that started empty
    served.mkdir()
    (served / "object").write_text("KV of a serving deployment")
    own.rename(tmp_path / "old")
    served.rename(own)  # a serving store that replaces the worker's own is not the worker's
    # An object backend does not keep its objects under nixl_path, whatever that directory holds.
    for foreign in (nixl(own), nixl(None), nixl(tmp_path / "old", "OBJ")):
        with pytest.raises(RuntimeError, match="Pass --existing-store"):
            claim_store(foreign, False)
        claim_store(foreign, True)
    assert sorted(path.name for path in own.iterdir()) == ["object"]


@pytest.mark.parametrize("existing_store", [False, True])
def test_static_nixl_pool_is_rejected_before_any_store_is_touched(tmp_path, existing_store):
    served, empty = tmp_path / "served", tmp_path / "empty"
    served.mkdir()
    empty.mkdir()
    (served / "object").write_text("real KV data")
    config = SimpleNamespace(
        extra_config={
            "enable_nixl_storage": True,
            "nixl_backend": "POSIX",
            "nixl_path": f"{served},{empty}",
            "nixl_pool_size": 1,
        }
    )
    with pytest.raises(RuntimeError, match="dynamic NIXL backend only"):
        claim_store(config, existing_store)
    assert [path.name for path in served.iterdir()] == ["object"]
    assert (served / "object").read_text() == "real KV data"
    assert not list(empty.iterdir())
    assert not (tmp_path / "served,empty").exists()


G3 = """save_unfull_chunk: false
nixl_buffer_device: cpu
extra_config:
  enable_nixl_storage: true
  nixl_backend: POSIX
  nixl_path: {}
  nixl_pool_size: 0
  nixl_async_put: false
  use_direct_io: false
"""


def options(tmp_path, tp, extra="", pool_gib=0.01, **overrides):
    config = tmp_path / "lmcache.yaml"
    config.write_text(f"chunk_size: 256\nlocal_cpu: true\nmax_local_cpu_size: {pool_gib}\n" + extra)
    values = dict(
        lmcache_config=str(config), model=None, model_name="test/model", num_layers=2, num_kv_heads=2, head_dim=64,
        kv_dtype="bfloat16", tp=tp, block_size=16, d2h_gbps=0, h2d_gbps=0, real_pool=True, verify=True,
        any_version=False, existing_store=False, rank_timeout=120, ops_path=str(tmp_path / "ops.jsonl"),
    )  # fmt: skip
    return SimpleNamespace(**(values | overrides))


def test_lmcache_engine_requires_the_versions_it_was_written_for(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(importlib.metadata, "version", {"lmcache": "0.5.7", "vllm": "0.31.0", "nixl": "1.5.0"}.get)
    with pytest.raises(RuntimeError, match=r"found lmcache 0\.5\.7 and vllm 0\.31\.0; --any-version"):
        LMCacheEngine(options(tmp_path, tp=1))


def test_lmcache_engine_requires_a_fixed_hash_seed(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    with pytest.raises(RuntimeError, match="PYTHONHASHSEED"):
        LMCacheEngine(options(tmp_path, tp=1))


@pytest.mark.parametrize(
    ("setting", "overrides", "reason"),
    [
        ("save_decode_cache: true\n", {}, "save_decode_cache is not supported"),
        ("extra_config:\n  nixl_async_put: true\n", {}, "nixl_async_put is not supported"),
        # Without NIXL's paged pool the objects have no fixed size to lay the headers out for.
        ("", {"real_pool": False}, "needs --real-pool"),
        # Their writes are queued, and the store guard covers NIXL only.
        ("local_disk: file://{tmp}/disk\nmax_local_disk_size: 1\n", {}, "CPU pool and NIXL storage only"),
        ("remote_url: fs://host:0/{tmp}/remote\n", {}, "CPU pool and NIXL storage only"),
    ],
)
def test_lmcache_engine_rejects_settings_it_does_not_model(tmp_path, monkeypatch, setting, overrides, reason):
    pytest.importorskip("lmcache")
    pytest.importorskip("vllm")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    with pytest.raises(RuntimeError, match=reason):
        LMCacheEngine(options(tmp_path, tp=1, extra=setting.replace("{tmp}", str(tmp_path)), **overrides))


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.timeout(300)
def test_lmcache_engine_runs_the_real_connector(tmp_path, monkeypatch, tp):
    pytest.importorskip("lmcache")
    pytest.importorskip("vllm")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    engine = LMCacheEngine(options(tmp_path, tp))
    assert engine.logical_g2_bytes == tp * int(0.01 * 2**30)

    _prefix_script(engine)

    ranks = engine.close(["b", "c"])["ranks"]
    assert ranks == [
        {"saved_tokens": 1280, "loaded_tokens": 2048, "g2_inserted": 5, "hit_chunks_LocalCPUBackend": 10,
         "verified_objects": 8}
    ] * tp  # fmt: skip
    assert engine.setup["versions"]["lmcache"] == "0.5.6"
    ops = [json.loads(line) for line in (tmp_path / "ops.jsonl").read_text().splitlines()]
    assert sorted({(op["op"], op["rank"]) for op in ops}) == [
        (name, r) for name in ("g2_insert", "lookup") for r in range(tp)
    ]


@linux_only
@pytest.mark.parametrize("damage", ["swapped", "corrupted", None])
@pytest.mark.timeout(300)
def test_a_swapped_or_corrupted_stored_object_fails_the_load(tmp_path, monkeypatch, damage):
    pytest.importorskip("lmcache")
    pytest.importorskip("vllm")
    pytest.importorskip("nixl")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    # The geometry comes from the model's config, and the virtual pool holds four objects of it.
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            dict(model_type="llama", num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                 hidden_size=256, torch_dtype="bfloat16")
        )
    )  # fmt: skip
    geometry = dict(model=str(model), num_layers=None, num_kv_heads=None, head_dim=None, kv_dtype=None)
    store = tmp_path / "g3"
    store.mkdir()
    engine = LMCacheEngine(options(tmp_path, 1, G3.format(store), pool_gib=2**-10, real_pool=False, **geometry))
    assert engine.setup["pools"] == [
        {"virtual": True, "hugepages": False, "object_bytes": 262144, "objects": 4, "header_page_bytes": 4096}
    ]

    def prefill(request_id, prompt, external, finished=()):
        engine.request(request_id, prompt)
        assert engine.lookup(request_id, 0, 1100)[0] == external
        engine.start_load(step(new=[new(request_id, 0, external, 1100 - external)], finished=finished))
        return engine.wait_for_save()[1]

    assert prefill("a", list(range(1100)), 0) == {"a": 1024}
    # Four more objects push those of "a" out of the pool: its prefix is in the store only.
    assert prefill("b", list(range(2000, 3100)), 0, finished=["a"]) == {"b": 1024}
    puts = [op for op in map(json.loads, (tmp_path / "ops.jsonl").read_text().splitlines()) if op["op"] == "put"]
    first, second = (store / name for name in puts[0]["names"][:2])
    if damage == "swapped":
        first.rename(store / "tmp"), second.rename(first), (store / "tmp").rename(second)
        with pytest.raises(RuntimeError, match="holds another object"):
            prefill("c", list(range(1100)), 1024, finished=["b"])
    elif damage == "corrupted":
        with first.open("r+b") as stored:
            stored.seek(2000)  # past the header, inside the object's own first 4 KiB
            byte = stored.read(1)[0]
            stored.seek(2000)
            stored.write(bytes([byte ^ 1]))
        with pytest.raises(RuntimeError, match="corrupted in its first 4096 bytes"):
            prefill("c", list(range(1100)), 1024, finished=["b"])
    else:
        # The objects differ in their first 4 KiB, which hold no run of zeros, and nowhere else.
        assert first.read_bytes()[32:64] != second.read_bytes()[32:64] and bytes(64) not in first.read_bytes()[:4096]
        assert first.read_bytes()[4096:] == second.read_bytes()[4096:] != bytes(262144 - 4096)
        prefill("c", list(range(1100)), 1024, finished=["b"])
        assert engine.close(["c"])["ranks"][0]["verified_objects"] == 4
