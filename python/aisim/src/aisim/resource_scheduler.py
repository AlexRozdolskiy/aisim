# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admit and supervise bounded waves while retaining completed evaluations."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from .resources import (
    GuardedRunnerFactory,
    ResourceLimitError,
    _cache_weka_corpora,
    _SerialAdmissionRequired,
    profile_worker_pressure,
)
from .supervision import checkpoint, close_pool, mark_execution_ready, terminate_pool

try:
    import resource
except ImportError:  # Windows has no getrusage; observed peaks are then unavailable.
    resource = None


@dataclass(frozen=True)
class InterruptedEvaluation:
    reason: str
    resource_limited: bool
    metadata: dict[str, Any]


def _initialize(factory, initializer, ready_directory, weka_corpora):
    if weka_corpora:
        _cache_weka_corpora(weka_corpora)
    initializer(factory)
    Path(ready_directory, str(os.getpid())).touch()


def _peak_rss_bytes() -> int:
    """Return this process's high-water RSS plus its largest waited-for child's."""
    if resource is None:
        return 0
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return usage if sys.platform == "darwin" else 1024 * usage


@dataclass(frozen=True)
class _Measured:
    result: Any
    peak_bytes: int


def _measured(evaluate, spec) -> _Measured:
    # A retained worker's lifetime peak is a conservative bound for the same trace.
    return _Measured(evaluate(spec), _peak_rss_bytes())


class WavePool:
    """Own one admitted pool and its initialization markers for one sweep."""

    def __init__(self):
        self.executor = None
        self.ready = None
        self.key = None
        self.width = 0

    def start(self, key, candidates, factory, initializer):
        if self.executor is None:
            weka_corpora = factory._worker_weka_corpora(candidates) if isinstance(factory, GuardedRunnerFactory) else {}
            self.ready = tempfile.TemporaryDirectory(prefix="aisim-wave-")
            self.executor = ProcessPoolExecutor(
                max_workers=len(candidates),
                mp_context=mp.get_context("spawn"),
                initializer=_initialize,
                initargs=(factory, initializer, self.ready.name, weka_corpora),
            )
            self.key = key
            self.width = len(candidates)
        return self.executor

    def close(self, *, interrupted=False):
        try:
            if self.executor is not None:
                (terminate_pool if interrupted else close_pool)(self.executor)
        finally:
            self.executor = None
            self.key = None
            self.width = 0
            if self.ready is not None:
                self.ready.cleanup()
                self.ready = None


def evaluate_waves(specs, *, factory, initializer, evaluate, workers: int, timeout: float | None, pool_state=None):
    """Admit each wave, drain completed results, and retry resource interruptions at fewer workers."""
    state = pool_state if pool_state is not None else WavePool()
    reuse_key = getattr(factory, "wave_reuse_key", None) if pool_state is not None else None
    pending = list(range(len(specs)))
    attempts = dict.fromkeys(pending, 0)
    capacity = max(1, workers)
    record_peak = getattr(factory, "record_peak", None)
    observed_peak = getattr(factory, "observed_peak", None)
    awaiting_observation = False
    while pending:
        wave = pending[:capacity]
        while True:
            candidates = [specs[index] for index in wave]
            try:
                plan = factory.admit_wave(candidates)
                break
            except ResourceLimitError as exc:
                if isinstance(exc, _SerialAdmissionRequired):
                    capacity = 1
                    wave = wave[:1]
                    awaiting_observation = True
                    continue
                # Keep a matching smaller pool while probing narrower waves.
                # If its own width cannot fit, retry the full request cold.
                if state.executor is not None and (
                    len(wave) <= state.width or reuse_key is None or reuse_key(candidates[: state.width]) != state.key
                ):
                    state.close()
                    wave = pending[:capacity]
                    continue
                if len(wave) > 1:
                    wave = wave[: max(state.width, len(wave) // 2)]
                    continue
                index = wave[0]
                pending.remove(index)
                yield index, InterruptedEvaluation(str(exc), True, exc.plan)
                wave = []
                break
        if not wave:
            continue
        share = plan.get("profile_worker_rss_limit_bytes")
        key = reuse_key(candidates) if reuse_key is not None else None
        if state.executor is not None and (state.width != len(wave) or state.key != key):
            state.close()
        checkpoint("wave_admitted", plan)
        pending = pending[len(wave) :]
        for index in wave:
            attempts[index] += 1
        active = {}
        interrupted = None
        healthy = False
        retained = state.executor is not None
        retry_cold = []
        try:
            pool = state.start(key, candidates, factory, initializer)
            measured = partial(_measured, evaluate)
            for offset, index in enumerate(wave):
                try:
                    active[pool.submit(measured, specs[index])] = index
                except BrokenProcessPool:
                    if not retained:
                        raise
                    retry_cold.extend(wave[offset:])
                    break
            started = time.monotonic()
            initialized = False
            initialization_timeout = getattr(getattr(factory, "policy", None), "initialization_timeout_seconds", 60.0)
            deadline = started + timeout if timeout else None

            def _drain(done_futures):
                nonlocal interrupted
                for future in done_futures:
                    index = active[future]
                    try:
                        result = future.result()
                    except BrokenProcessPool:
                        if not retained:
                            raise
                        retry_cold.append(active.pop(future))
                        continue
                    except ResourceLimitError as exc:
                        interrupted = InterruptedEvaluation(str(exc), True, exc.plan)
                        continue
                    del active[future]
                    if isinstance(result, _Measured):
                        # Only a completed replay measures the trace's footprint.
                        if record_peak is not None and getattr(result.result, "outcome", "replayed") == "replayed":
                            record_peak(specs[index], result.peak_bytes)
                        result = result.result
                    yield index, result

            while active:
                if not initialized:
                    worker_pids = {str(pid) for pid in (getattr(pool, "_processes", None) or {})}
                    ready_pids = {path.name for path in Path(state.ready.name).iterdir()}
                    initialized = bool(worker_pids) and worker_pids <= ready_pids
                    if initialized:
                        mark_execution_ready()
                    elif time.monotonic() - started >= initialization_timeout:
                        interrupted = InterruptedEvaluation("worker initialization timed out", False, {})
                        break
                done, _ = wait(active, timeout=0.05, return_when=FIRST_COMPLETED)
                yield from _drain(done)
                if interrupted:
                    break
                if not active:
                    break
                # Each yield above can suspend this generator for an arbitrary
                # duration -- the caller's on_candidate callback runs while
                # paused there. A sibling can finish during ANY such pause,
                # not just the one right after the first wait -- with three or
                # more active futures, a later sibling can complete while the
                # caller is still handling an earlier yield from this same
                # non-blocking drain. So keep polling and draining until a
                # poll comes back empty, rather than doing it once, before
                # judging pressure or the deadline below.
                while True:
                    still_done, _ = wait(active, timeout=0, return_when=FIRST_COMPLETED)
                    if not still_done:
                        break
                    yield from _drain(still_done)
                    if interrupted or not active:
                        break
                if interrupted:
                    break
                if not active:
                    break
                pressure = factory.live_pressure()
                if share is not None:
                    pressure = profile_worker_pressure(pool._processes, share) or pressure
                if pressure:
                    interrupted = InterruptedEvaluation("live memory pressure", True, pressure)
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    interrupted = InterruptedEvaluation(f"exceed runtime: replay > {timeout:g}s", False, {})
                    break
            if retry_cold:
                # The retained pool died. Re-admit uncompleted work on a fresh pool.
                for index in retry_cold:
                    attempts[index] -= 1
                pending = sorted(retry_cold) + pending
            if interrupted:
                unfinished = [active[future] for future in active]
                state.close(interrupted=True)
                capacity = max(1, len(wave) // 2)
                retry = []
                for index in unfinished:
                    if interrupted.resource_limited and attempts[index] < 3:
                        retry.append(index)
                    else:
                        yield index, interrupted
                if share is not None and interrupted.resource_limited:
                    capacity = 1
                checkpoint(
                    "wave_interrupted",
                    {"reason": interrupted.reason, "retry_candidates": retry, "next_parallelism": capacity},
                )
                pending = retry + pending
            elif not retry_cold:
                healthy = True
                if key is None:
                    state.close()
                # Unknown peaks run one at a time until a completed replay of
                # each upcoming candidate's trace has been measured.
                if (
                    awaiting_observation
                    and observed_peak is not None
                    and pending
                    and all(observed_peak(specs[index]) is not None for index in pending[:workers])
                ):
                    awaiting_observation = False
                    capacity = max(1, workers)
        finally:
            if not healthy:
                state.close(interrupted=True)
