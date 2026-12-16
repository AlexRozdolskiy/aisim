# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KV-connector protocol version 1: newline-delimited JSON over one Unix stream connection."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import os
import signal
import socket
import stat
import struct
import threading
import time
import traceback
import uuid
from collections import Counter
from pathlib import Path

PROTOCOL_VERSION = 1
_SAMPLE_SECONDS = 1.0


def clear_reports(out_dir: Path) -> None:
    """Invalidate previous results before any part of a new attempt can fail."""
    for name in ("stats.json", "requests.jsonl", "steps.jsonl", "ops.jsonl"):
        (out_dir / name).unlink(missing_ok=True)


def _private_report(path: Path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.ftruncate(fd, 0)
        return os.fdopen(fd, "w")
    except BaseException:
        os.close(fd)
        raise


class Session:
    """Protocol state of the one client, and the files under ``out_dir``."""

    def __init__(self, engine, out_dir: Path, block_size: int):
        self._engine = engine
        self._out_dir = out_dir
        self._block_size = block_size
        self._client: dict | None = None
        self._rows: dict[str, dict] = {}
        self._step: dict | None = None
        self._totals: Counter = Counter()
        self._memory = _MemorySampler(engine.pids)
        (out_dir / "stats.json").unlink(missing_ok=True)  # a killed run must not leave an older run's stats
        self._requests_file = _private_report(out_dir / "requests.jsonl")
        self._steps_file = _private_report(out_dir / "steps.jsonl")
        self.exit_code: int | None = None  # set by close

    def handle(self, message: dict) -> dict | None:
        op = message["op"]
        if (op == "hello") != (self._client is None):
            raise ValueError(f"{op!r} is out of order: hello must come first, once")
        return getattr(self, f"_op_{op}")(message)

    def _op_hello(self, message: dict) -> dict:
        for name, value in (("v", PROTOCOL_VERSION), ("block_size", self._block_size)):
            if message[name] != value:
                raise ValueError(f"hello {name} is {message[name]}, this worker has {value}")
        self._client = {"dp_rank": message["dp_rank"]}
        return {"ok": True, "v": PROTOCOL_VERSION}  # the client rejects another version

    def _op_request(self, message: dict) -> None:
        tokens = message["tokens"]
        if message["id"] in self._rows:  # its finish has not been reported: two requests would share one row
            raise ValueError(f"request id {message['id']} is already in use")
        self._rows[message["id"]] = {
            "id": message["id"],
            "prompt_sha": hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()[:16],
            "prompt_len": len(tokens),
            "local": None,
            "hit": None,
            "external": None,
            "loaded": 0,
            "saved": 0,
        }
        self._engine.request(message["id"], tokens)
        self._totals["requests"] += 1

    def _op_lookup(self, message: dict) -> dict:
        external, hit = self._engine.lookup(message["id"], message["local"], message["len"])
        self._rows[message["id"]]["hit"] = hit
        self._totals["lookups"] += 1
        return {"external": external}

    def _op_start_load(self, message: dict) -> dict:
        if self._step is not None:
            raise ValueError("start_load before the previous step's wait_for_save")
        step = message["step"]
        for entry in step["new"] + step["resumed"]:
            self._rows[entry["id"]].update(local=entry["local"], external=entry["external"])
            self._totals["external_tokens"] += entry["external"]
        load_ms, loaded = self._engine.start_load(step)
        self._write_rows(step["finished"])
        self._step = {
            "id": self._totals["steps"],  # steps are numbered in arrival order
            "load_ms": load_ms,
            **{name: len(step[name]) for name in ("new", "resumed", "running", "finished")},
            "loaded_tokens": self._account("loaded", loaded),
        }
        # An engine that does not say whether the step moves KV data is taken to move some.
        return {"ok": True, "load_ms": load_ms, "transfers": getattr(self._engine, "step_transfers", True)}

    def _op_wait_for_save(self, message: dict) -> dict:
        if self._step is None:
            raise ValueError("wait_for_save without a started step")
        save_ms, saved = self._engine.wait_for_save()
        step, self._step = self._step, None
        step.update(save_ms=save_ms, saved_tokens=self._account("saved", saved))
        self._steps_file.write(json.dumps(step) + "\n")
        self._totals["steps"] += 1
        self._totals["load_ms"] += step["load_ms"]
        self._totals["save_ms"] += save_ms
        return {"ok": True, "save_ms": save_ms}

    def _op_close(self, message: dict) -> dict:
        # A run that the client failed, or that it leaves inside a step, is not a complete run.
        error = message.get("error") or ("close before the step's wait_for_save" if self._step else None)
        memory = self._memory.report()  # while the engine's processes still exist
        failed = {"error": f"the run failed: {error}"} if error else {}
        self.write_stats(memory, engine=self._engine.close(message["finished"]), **failed)
        self.exit_code = 1 if error else 0
        return {"ok": True}

    def _account(self, column: str, tokens: dict[str, int]) -> int:
        for request_id, count in tokens.items():
            self._rows[request_id][column] += count
        total = sum(tokens.values())
        self._totals[f"{column}_tokens"] += total
        return total

    def _write_rows(self, request_ids: list[str]) -> None:
        for request_id in request_ids:
            self._requests_file.write(json.dumps(self._rows.pop(request_id)) + "\n")

    def write_stats(self, memory: dict | None = None, **extra) -> None:
        self._write_rows(list(self._rows))
        self._requests_file.close()
        self._steps_file.close()
        memory = memory or self._memory.report()
        if memory is not None:
            memory["logical_g2_bytes"] = self._engine.logical_g2_bytes
        stats = {"client": self._client, **self._engine.setup, "totals": dict(self._totals), "memory": memory, **extra}
        with _private_report(self._out_dir / "stats.json") as report:
            report.write(json.dumps(stats, indent=2) + "\n")


class _MemorySampler:
    """Current and peak RSS and PSS, summed over this process and the engine's.

    A virtual pool inflates RSS (every mapped page counts) but not PSS, so PSS is the
    number that shows what the worker really holds.
    """

    def __init__(self, pids: tuple[int, ...]):
        self._pids = ("self", *pids)
        self._peak = dict.fromkeys(("rss_bytes", "pss_bytes"), 0)
        self._unreadable: set[str | int] = set()
        self._lock = threading.Lock()
        if Path("/proc/self/smaps_rollup").exists():
            threading.Thread(target=self._run, daemon=True).start()
        else:
            self._pids = ()

    def _run(self) -> None:
        while True:
            time.sleep(_SAMPLE_SECONDS)
            self._sample()

    def _sample(self) -> dict[str, int]:
        now = dict.fromkeys(self._peak, 0)
        unreadable = set()
        for pid in self._pids:
            try:
                rss = _proc_kb(f"/proc/{pid}/status", "VmRSS:")
                pss = _proc_kb(f"/proc/{pid}/smaps_rollup", "Pss:")
            except (FileNotFoundError, ProcessLookupError):
                continue  # an engine process that exited
            except (OSError, ValueError):
                unreadable.add(pid)
                continue
            now["rss_bytes"] += rss
            now["pss_bytes"] += pss
        with self._lock:
            self._unreadable.update(unreadable)
            for name, value in now.items():
                self._peak[name] = max(self._peak[name], value)
        return now

    def report(self) -> dict | None:
        """None where the kernel does not expose PSS (not Linux)."""
        if not self._pids:
            return None
        now = self._sample()
        with self._lock:
            return {
                **now,
                **{f"peak_{name}": value for name, value in self._peak.items()},
                "unreadable_pids": sorted(self._unreadable, key=str),
            }


def _proc_kb(path: str, field: str) -> int:
    for line in Path(path).read_text().splitlines():
        if line.startswith(field):
            return int(line.split()[1]) * 1024
    raise ValueError(f"{path} has no {field} line")


def claim_socket(socket_path: str) -> int:
    """Take the path for this worker and remove a socket file that a dead worker left there.

    The claim is a lock on ``<socket>.lock``, held until the process exits. Asking a live
    worker by connecting would take its one client slot.
    """
    lock = os.open(socket_path + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.fchmod(lock, 0o600)  # a lock left by an older worker may have broader permissions
    except OSError as error:
        os.close(lock)
        if isinstance(error, BlockingIOError):
            raise RuntimeError(f"another worker is serving {socket_path}") from None
        raise
    if os.path.lexists(socket_path) and not stat.S_ISSOCK(os.lstat(socket_path).st_mode):
        os.close(lock)
        raise RuntimeError(f"{socket_path} exists and is not a socket")
    Path(socket_path).unlink(missing_ok=True)
    return lock


def _listen(listener: socket.socket, socket_path: str) -> None:
    # A unique sibling stays within the advertised endpoint's pathname length. bind() refuses
    # occupied names; neither claiming an endpoint nor cleanup removes another worker's staging.
    endpoint = Path(socket_path)
    for _ in range(128):
        staging = endpoint.with_name(uuid.uuid4().hex[: min(12, len(endpoint.name.encode()))])
        if staging == endpoint:
            continue
        try:
            listener.bind(str(staging))
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                continue
            raise
        break
    else:
        raise RuntimeError(f"cannot find an unused staging socket beside {socket_path}")
    try:
        listener.listen()
        os.rename(staging, endpoint)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise


class _Terminated(Exception):
    pass


def _terminate(signum, frame):
    raise _Terminated(signal.Signals(signum).name)


def serve(engine, socket_path: str, out_dir: Path, block_size: int) -> int:
    """Serve one client until ``close``; return the process exit code."""
    session = Session(engine, out_dir, block_size)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _terminate)  # leaves through the error path below
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            # The path is the readiness signal, so it appears only once a connect can succeed.
            _listen(listener, socket_path)
            connection, _ = listener.accept()
            threading.Thread(target=_refuse_more_clients, args=(listener,), daemon=True).start()
            with connection, connection.makefile("rwb") as stream:
                try:
                    for line in stream:
                        reply = session.handle(json.loads(line))
                        if reply is not None:
                            stream.write(json.dumps(reply).encode() + b"\n")
                            stream.flush()
                        if session.exit_code is not None:
                            return session.exit_code
                    raise ConnectionError("client disconnected before close")
                except Exception as error:
                    with contextlib.suppress(OSError):  # the client may be gone
                        stream.write(json.dumps({"error": f"{type(error).__name__}: {error}"}).encode() + b"\n")
                        stream.flush()
                    raise
    except Exception:
        if session.exit_code is not None:
            # close already drained the engine and wrote the final results.
            return session.exit_code
        # No fallback to "miss": report, keep what was measured, and stop.
        session.write_stats(error=traceback.format_exc())
        return 1
    finally:
        Path(socket_path).unlink(missing_ok=True)


def _refuse_more_clients(listener: socket.socket) -> None:
    # One worker serves one (worker, DP rank); a second client would interleave steps.
    while True:
        try:
            extra, _ = listener.accept()
        except OSError:  # the worker is leaving
            return
        # A client that has already left must not end the refusals.
        with extra, contextlib.suppress(OSError):
            extra.sendall(b'{"error": "worker already has a client"}\n')
