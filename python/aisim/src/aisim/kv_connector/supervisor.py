# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``lmcache`` engine: one process per TP rank, driven from the socket owner."""

from __future__ import annotations

import importlib.metadata
import multiprocessing
import os
import tempfile

from .rank import rank_main


class LMCacheEngine:
    """Rank 0 also hosts the scheduler-role connector, as vLLM's engine core does at TP 1.

    ``options`` is the parsed command line plus ``ops_path``.
    """

    def __init__(self, options):
        # LMCache names objects with Python's hash; without a fixed seed every process
        # names them differently and no rank or later run finds another's objects.
        if os.environ.get("PYTHONHASHSEED", "random") in ("", "random"):  # Python reads an empty value as unset
            raise RuntimeError("the lmcache engine needs PYTHONHASHSEED set to the deployment's value")
        self.setup = {"versions": _versions(options.any_version)}
        # LMCache keeps one engine per process, so each rank needs its own.
        context = multiprocessing.get_context("spawn")
        engine_id = f"aisim-{os.getpid()}"
        # LMCache's lookup sockets live here instead of piling up in the shared temp directory.
        self._rpc_dir = tempfile.TemporaryDirectory(prefix="aisim-kv-")
        os.environ["VLLM_RPC_BASE_PATH"] = self._rpc_dir.name
        ops = os.open(options.ops_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.fchmod(ops, 0o600)  # also secure a log left by an earlier run; ranks append to it
        finally:
            os.close(ops)
        self._rank_timeout = options.rank_timeout
        self._pipes = []
        for rank in range(options.tp):
            pipe, child = context.Pipe()
            context.Process(target=rank_main, args=(child, rank, engine_id, options), daemon=True).start()
            child.close()
            self._pipes.append(pipe)
        ready = self._all()
        self.pids = tuple(rank["pid"] for rank in ready)
        self.logical_g2_bytes = sum(rank["logical_g2_bytes"] for rank in ready)
        self.setup["pools"] = [rank["pool"] for rank in ready]

    def _receive(self, rank: int):
        try:
            # A rank stuck in a storage call would otherwise keep the worker alive for ever.
            if not self._pipes[rank].poll(self._rank_timeout):
                raise RuntimeError(f"TP rank {rank} did not answer in {self._rank_timeout} s")
            ok, payload = self._pipes[rank].recv()
        except EOFError:
            raise RuntimeError(f"TP rank {rank} exited") from None
        if not ok:
            raise RuntimeError(f"TP rank {rank} failed:\n{payload}")
        return payload

    def _all(self, *message) -> list:
        """Run one call on every rank concurrently."""
        if message:
            for rank in range(len(self._pipes)):
                self._send(rank, message)
        return [self._receive(rank) for rank in range(len(self._pipes))]

    def _send(self, rank: int, message: tuple) -> None:
        try:
            self._pipes[rank].send(message)
        except (BrokenPipeError, ConnectionResetError):
            self._receive(rank)  # the rank has left: raise what it reported
            raise

    def _rank0(self, *message):
        self._send(0, message)
        return self._receive(0)

    def request(self, request_id: str, tokens: list[int]) -> None:
        self._send(0, ("request", request_id, tokens))

    def lookup(self, request_id: str, local: int, length: int) -> tuple[int, int]:
        return self._rank0("lookup", request_id, local, length)

    def start_load(self, step: dict) -> tuple[float, dict[str, int]]:
        # LMCache loads and saves only for the requests its metadata names.
        metadata, self.step_transfers = self._rank0("schedule", step)
        return self._slowest(self._all("load", metadata))

    def wait_for_save(self) -> tuple[float, dict[str, int]]:
        return self._slowest(self._all("save"))

    @staticmethod
    def _slowest(replies: list) -> tuple[float, dict[str, int]]:
        # The step waits for every rank; all ranks move the same token ranges, so rank 0's
        # per-request counts stand for the step (per-rank totals are in the stats).
        return max(ms for ms, _ in replies), replies[0][1]

    def close(self, finished: list[str]) -> dict:
        return {"ranks": self._all("close")}


def _versions(any_version: bool) -> dict[str, str | None]:
    """Installed versions; the injections were written against LMCache 0.5.6 and vLLM 0.31."""
    found = {}
    for name in ("lmcache", "vllm", "nixl"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    lmcache, vllm = str(found["lmcache"]), str(found["vllm"])
    if not any_version and not (lmcache.split("+")[0] == "0.5.6" and vllm.startswith("0.31.")):
        raise RuntimeError(
            f"the lmcache engine needs lmcache 0.5.6 and vllm 0.31.x, found lmcache {lmcache} and vllm {vllm}; "
            "--any-version runs anyway"
        )
    return found
