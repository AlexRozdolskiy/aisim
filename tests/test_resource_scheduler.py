# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from aisim.config.common import ResourceConfig
from aisim.resource_scheduler import InterruptedEvaluation, evaluate_waves
from aisim.resources import (
    GB,
    GuardedRunnerFactory,
    HostResources,
    ResourceEstimate,
    ResourceLimitError,
)


@dataclass
class _BudgetFactory:
    capacity: int = 2
    admitted: list[list[int]] = field(default_factory=list)

    def admit_wave(self, specs):
        if sum(item["cost"] for item in specs) > self.capacity:
            raise ResourceLimitError("combined wave does not fit")
        self.admitted.append([item["id"] for item in specs])
        return {"status": "admitted"}

    def live_pressure(self):
        return None


def _init(factory):
    pass


def _evaluate(spec):
    if spec.get("refuse"):
        raise ResourceLimitError("worker guard refused allocation")
    return {"id": spec["id"]}


def test_admission_splits_waves_and_skips_only_oversized_candidates():
    factory = _BudgetFactory()
    specs = [{"id": i, "cost": cost} for i, cost in enumerate([1, 1, 3, 1])]
    results = dict(
        evaluate_waves(
            specs,
            factory=factory,
            initializer=_init,
            evaluate=_evaluate,
            workers=4,
            timeout=10,
        )
    )
    assert results[0] == {"id": 0}
    assert results[1] == {"id": 1}
    assert isinstance(results[2], InterruptedEvaluation)
    assert results[2].resource_limited
    assert results[3] == {"id": 3}
    assert factory.admitted == [[0, 1], [3]]


def test_checkpoint_failure_stops_before_workers_without_reclassifying_candidates(
    monkeypatch,
):
    from aisim import resource_scheduler as scheduler

    factory = _BudgetFactory()
    failure = ResourceLimitError("execution evidence exceeds the bounded checkpoint budget")

    def fail_checkpoint(event, plan):
        raise failure

    def unexpected_pool(**kwargs):
        pytest.fail("evidence refusal must precede worker creation")

    monkeypatch.setattr(scheduler, "checkpoint", fail_checkpoint)
    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", unexpected_pool)
    specs = [{"id": i, "cost": 1} for i in range(2)]
    with pytest.raises(ResourceLimitError) as caught:
        next(
            evaluate_waves(
                specs,
                factory=factory,
                initializer=_init,
                evaluate=_evaluate,
                workers=2,
                timeout=10,
            )
        )
    assert caught.value is failure
    assert factory.admitted == [[0, 1]]


@pytest.mark.parametrize(
    "host_pressure,child_rss", [(False, 21), (True, 20), (True, 21)], ids=["worker", "host", "both"]
)
def test_profile_pressure_retries_only_unfinished_work_serially(monkeypatch, host_pressure, child_rss):
    from concurrent.futures import Future
    from unittest.mock import Mock

    from aisim import resource_scheduler as scheduler
    from aisim import resources

    submitted = []
    terminated = []

    class Factory(_BudgetFactory):
        def admit_wave(self, specs):
            plan = super().admit_wave(specs)
            return plan | ({"profile_worker_rss_limit_bytes": 100} if len(specs) > 1 else {})

        def live_pressure(self):
            return {"host_available_bytes": 1} if host_pressure else None

    class Pool:
        def __init__(self, *, max_workers, **kwargs):
            self.width = max_workers
            self._processes = {123: object()}

        def submit(self, fn, spec):
            index = spec["id"]
            submitted.append((self.width, index))
            future = Future()
            if self.width == 1 or index == 0:
                future.set_result(index)
            return future

    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scheduler, "terminate_pool", terminated.append)
    monkeypatch.setattr(scheduler, "close_pool", lambda pool: None)
    monkeypatch.setattr(
        resources.psutil, "Process", lambda pid: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=80))
    )
    monkeypatch.setattr(resources, "_child_memory_bytes", lambda parent: child_rss)
    interrupt = Mock(wraps=InterruptedEvaluation)
    monkeypatch.setattr(scheduler, "InterruptedEvaluation", interrupt)
    factory = Factory(capacity=8)
    specs = [{"id": i, "cost": 1} for i in range(8)]
    results = dict(evaluate_waves(specs, factory=factory, initializer=_init, evaluate=_evaluate, workers=8, timeout=10))
    assert results == {i: i for i in range(8)}
    assert submitted == [(8, i) for i in range(8)] + [(1, i) for i in range(1, 8)]
    pressure = (
        {"worker_pid": 123, "worker_rss_bytes": 101, "worker_rss_limit_bytes": 100}
        if child_rss > 20
        else {"host_available_bytes": 1}
    )
    interrupt.assert_called_once_with("live memory pressure", True, pressure)
    assert len(terminated) == 1


def test_profile_worker_pressure_counts_a_live_child():
    import subprocess
    import sys

    import psutil

    from aisim.resources import profile_worker_pressure

    worker = psutil.Process()
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; print('ready', flush=True); sys.stdin.read()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:
        assert child.stdout.readline() == b"ready\n"
        child_rss = psutil.Process(child.pid).memory_info().rss
        limit = worker.memory_info().rss + child_rss // 2
        pressure = profile_worker_pressure([worker.pid], limit)
        assert pressure["worker_pid"] == worker.pid
        assert pressure["worker_rss_bytes"] > pressure["worker_rss_limit_bytes"] == limit


def test_resource_retries_are_bounded_and_preserve_completed_work():
    factory = _BudgetFactory()
    specs = [{"id": 0, "cost": 1}, {"id": 1, "cost": 1, "refuse": True}]
    results = list(
        evaluate_waves(
            specs,
            factory=factory,
            initializer=_init,
            evaluate=_evaluate,
            workers=2,
            timeout=10,
        )
    )
    assert dict(results)[0] == {"id": 0}
    assert dict(results)[1].resource_limited
    assert len(results) == 2
    assert sum(1 in batch for batch in factory.admitted) == 3
    assert all(len(batch) == 1 for batch in factory.admitted[1:])


class _EstimateFactory:
    def estimate_host_resources(self, workload, *, concurrency=None):
        return ResourceEstimate("test-v1", 1, 0, 0, 6 * GB)


def test_whole_wave_reserves_sum_against_one_live_snapshot(monkeypatch):
    from aisim import resources

    monkeypatch.setattr(resources, "discover_host", lambda: HostResources(16 * GB, 9 * GB, 8))
    factory = GuardedRunnerFactory(_EstimateFactory(), "custom", ResourceConfig())
    spec = SimpleNamespace(workload={}, concurrency=1)
    assert factory.admit_wave([spec])["status"] == "admitted"
    with pytest.raises(ResourceLimitError) as caught:
        factory.admit_wave([spec, spec])
    assert caught.value.plan["required_bytes"] == 12 * GB
    assert caught.value.plan["available_bytes"] < 8 * GB
    monkeypatch.setattr(resources, "discover_host", lambda: HostResources(16 * GB, 6 * GB, 8))
    with pytest.raises(ResourceLimitError):
        factory.admit_wave([spec])


@pytest.fixture(autouse=True)
def _cold_trace_scan_cache():
    from aisim import resources

    resources._clear_trace_scan_cache()
    yield
    resources._clear_trace_scan_cache()


@pytest.mark.parametrize(
    "outcome,peak_mib",
    [
        ("replayed", 300),
        # 1.5x this peak exceeds the headroom of two candidates, and even of one.
        ("replayed", 6 * 1024),
        ("failed", 300),
    ],
)
def test_unknown_peak_runs_serially_until_a_replay_is_observed(tmp_path, monkeypatch, outcome, peak_mib):
    from concurrent.futures import Future
    from pathlib import Path

    from aisim import resource_scheduler as scheduler
    from aisim import resources

    trace = tmp_path / "requests.jsonl"
    trace.write_text('{"input_length":4,"output_length":1,"hash_ids":[1]}\n')
    specs = [
        SimpleNamespace(
            workload={"trace_path": str(trace), "trace_format": "agentic_mooncake", "index": i}, concurrency=None
        )
        for i in range(8)
    ]
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", "{}")
    monkeypatch.setattr(resources, "discover_host", lambda: HostResources(32 * GB, 16 * GB, 8))
    monkeypatch.setattr(
        resources,
        "resolve_budget",
        lambda *args: {
            "memory_limit_bytes": 8 * GB,
            "coordinator_memory_bytes": 320 * resources.MIB,
            "reserved_host_memory_bytes": GB,
            "cpu_limit": 8,
        },
    )
    monkeypatch.setattr(resources, "_child_memory_bytes", lambda: 0)
    phase = "coordinator"
    scans = {"coordinator": 0, "worker": 0}
    original_estimate = resources.estimate_workload
    original_admit = GuardedRunnerFactory.admit_wave
    attempts, pools = [], []

    def estimate(*args, **kwargs):
        scans[phase] += 1
        return original_estimate(*args, **kwargs)

    def admit(factory, wave):
        attempts.append(len(wave))
        return original_admit(factory, wave)

    def run(spec):
        index = spec.workload["index"]
        # Only a completed replay measures the trace; a failed one keeps waves serial.
        return index if outcome == "replayed" else SimpleNamespace(outcome=outcome, index=index)

    factory = GuardedRunnerFactory(
        SimpleNamespace(create=lambda worker: SimpleNamespace(run=run, close=lambda: None)),
        "engine",
        ResourceConfig(),
    )

    def evaluate(spec):
        nonlocal phase
        phase = "worker"
        try:
            return factory.create(0).run(spec)
        finally:
            phase = "coordinator"

    class Pool:
        def __init__(self, **kwargs):
            pools.append(kwargs["max_workers"])
            self._processes = {123: object()}
            Path(kwargs["initargs"][2], "123").touch()

        def submit(self, evaluate, spec):
            future = Future()
            future.set_result(evaluate(spec))
            return future

    parses = []
    original_parse = resources.ijson.parse

    def parse(*args, **kwargs):
        parses.append(None)
        return original_parse(*args, **kwargs)

    monkeypatch.setattr(resources, "estimate_workload", estimate)
    monkeypatch.setattr(resources.ijson, "parse", parse)
    monkeypatch.setattr(GuardedRunnerFactory, "admit_wave", admit)
    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scheduler, "_peak_rss_bytes", lambda: peak_mib * resources.MIB)
    monkeypatch.setattr(scheduler, "checkpoint", lambda *args: None)
    monkeypatch.setattr(scheduler, "mark_execution_ready", lambda: None)
    monkeypatch.setattr(scheduler, "close_pool", lambda pool: None)
    monkeypatch.setattr(scheduler, "terminate_pool", lambda pool: pytest.fail("no runtime interruption expected"))
    results = dict(evaluate_waves(specs, factory=factory, initializer=_init, evaluate=evaluate, workers=8, timeout=10))
    assert {index: getattr(result, "index", result) for index, result in results.items()} == {i: i for i in range(8)}
    if outcome == "failed":
        assert attempts == [8] + [1] * 8  # No 4- or 2-candidate attempts, and later waves stay serial.
        assert pools == [1] * 8
        assert scans == {"coordinator": 9, "worker": 8}
    elif peak_mib == 300:
        # One serial probe measures the trace; the remaining candidates share one wave.
        assert attempts == [8, 1, 7]
        assert pools == [1, 7]
        assert scans == {"coordinator": 9, "worker": 8}
    else:
        # The observed margin only narrows parallel waves; each candidate still
        # runs alone on the baseline plus the lower bound, like the first probe.
        assert pools == [1] * 8
    assert len(parses) == 1  # Every coordinator and worker estimate reuses one trace scan.


def test_unknown_peak_over_budget_retries_serially_without_workers(tmp_path, monkeypatch):
    from aisim import resource_scheduler as scheduler
    from aisim import resources

    trace = tmp_path / "requests.jsonl"
    trace.write_text('{"input_length":4,"output_length":1000000000000,"hash_ids":[1]}\n')
    specs = [
        SimpleNamespace(workload={"trace_path": str(trace), "trace_format": "agentic_mooncake"}, concurrency=None)
        for _ in range(8)
    ]
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", "{}")
    monkeypatch.setattr(resources, "discover_host", lambda: HostResources(32 * GB, 16 * GB, 8))
    monkeypatch.setattr(
        resources,
        "resolve_budget",
        lambda *args: {
            "memory_limit_bytes": 8 * GB,
            "coordinator_memory_bytes": 320 * resources.MIB,
            "reserved_host_memory_bytes": GB,
            "cpu_limit": 8,
        },
    )
    scans = 0
    attempts = []
    original_estimate = resources.estimate_workload
    original_admit = GuardedRunnerFactory.admit_wave

    def estimate(*args, **kwargs):
        nonlocal scans
        scans += 1
        return original_estimate(*args, **kwargs)

    def admit(factory, wave):
        attempts.append(len(wave))
        return original_admit(factory, wave)

    def unexpected_pool(**kwargs):
        pytest.fail("over-budget candidates must not create workers")

    monkeypatch.setattr(resources, "estimate_workload", estimate)
    monkeypatch.setattr(GuardedRunnerFactory, "admit_wave", admit)
    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", unexpected_pool)
    factory = GuardedRunnerFactory(object(), "engine", ResourceConfig())
    results = list(evaluate_waves(specs, factory=factory, initializer=_init, evaluate=_evaluate, workers=8, timeout=10))
    assert [index for index, _ in results] == list(range(8))
    for _, result in results:
        assert isinstance(result, InterruptedEvaluation)
        assert result.resource_limited
        assert "candidate lower bound plus worker baseline exceeds available host memory" in result.reason
        assert result.metadata["status"] == "resource_limited"
        assert result.metadata["estimate"]["estimated_peak_bytes"] is None
        assert result.metadata["estimate"]["lower_bound_bytes"] == 4 * (10**12 + 1)  # Outputs plus one hash.
    assert attempts == [8] + [1] * 8
    assert scans == 9


def test_live_pressure_retries_only_unfinished_work_after_cleanup(monkeypatch):
    from concurrent.futures import Future

    from aisim import resource_scheduler as scheduler

    alive = []
    waves = []

    class Factory(_BudgetFactory):
        def admit_wave(self, specs):
            assert not alive, "old workers must be reaped before admission"
            return super().admit_wave(specs)

        def live_pressure(self):
            return {"reason": "pressure"} if len(waves) == 1 else None

    class Pool:
        def __init__(self, **kwargs):
            alive.append(self)
            waves.append([])

        def submit(self, evaluate, spec):
            waves[-1].append(spec["id"])
            future = Future()
            if len(waves) > 1 or spec["id"] == 0:
                future.set_result({"id": spec["id"]})
            return future

    def stop(pool):
        alive.remove(pool)

    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scheduler, "terminate_pool", stop)
    monkeypatch.setattr(scheduler, "close_pool", stop)
    specs = [{"id": i, "cost": 1} for i in range(2)]
    results = list(
        evaluate_waves(
            specs,
            factory=Factory(),
            initializer=_init,
            evaluate=_evaluate,
            workers=2,
            timeout=2,
        )
    )
    assert results == [(0, {"id": 0}), (1, {"id": 1})]
    assert waves == [[0, 1], [1]]
    assert not alive


def _hung_initializer(factory):
    import time

    time.sleep(30)


def test_worker_initialization_is_bounded_without_a_replay_timeout():
    factory = _BudgetFactory()
    factory.policy = ResourceConfig(initialization_timeout_seconds=0.2)
    results = dict(
        evaluate_waves(
            [{"id": 0, "cost": 1}],
            factory=factory,
            initializer=_hung_initializer,
            evaluate=_evaluate,
            workers=1,
            timeout=None,
        )
    )
    assert isinstance(results[0], InterruptedEvaluation)
    assert results[0].reason == "worker initialization timed out"


def test_readiness_counts_actual_workers_when_the_pool_reuses_one(monkeypatch):
    from concurrent.futures import Future
    from pathlib import Path

    from aisim import resource_scheduler as scheduler

    elapsed = [0.0]
    finished = Future()
    finished.set_result({"id": 0})
    remaining = Future()

    class Pool:
        def __init__(self, **kwargs):
            self._processes = {123: object()}
            Path(kwargs["initargs"][2], "123").touch()

        def submit(self, evaluate, spec):
            return finished if spec["id"] == 0 else remaining

    def advance(futures, **kwargs):
        # Both jobs use one ready worker. The second runs longer than the
        # initialization deadline but remains inside its replay timeout.
        elapsed[0] += 0.2
        if elapsed[0] > 0.6 and not remaining.done():
            remaining.set_result({"id": 1})
        return {future for future in futures if future.done()}, set()

    factory = _BudgetFactory()
    factory.policy = ResourceConfig(initialization_timeout_seconds=0.1)
    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scheduler, "close_pool", lambda pool: None)
    monkeypatch.setattr(scheduler, "terminate_pool", lambda pool: None)
    monkeypatch.setattr(scheduler, "wait", advance)
    monkeypatch.setattr(scheduler.time, "monotonic", lambda: elapsed[0])
    specs = [{"id": i, "cost": 1} for i in range(2)]
    results = dict(
        evaluate_waves(
            specs,
            factory=factory,
            initializer=_init,
            evaluate=_evaluate,
            workers=2,
            timeout=2,
        )
    )
    assert results == {0: {"id": 0}, 1: {"id": 1}}


def test_sibling_finished_during_a_yield_pause_is_not_reported_timed_out(monkeypatch):
    """Regression test: evaluate_waves() suspends at each ``yield index, result``
    while the caller (Sweeper._record's on_candidate callback) runs. If a
    sibling future completes during that pause, it must still be reported as
    its real outcome, not misclassified as timed out just because the
    deadline was crossed while the callback for an earlier candidate was
    running. ``fake_wait`` mirrors real ``wait()`` semantics by checking
    ``Future.done()`` directly rather than hardcoding which call returns
    what, so the fakes can't quietly assert a timeline a real ``Future``
    couldn't produce.
    """
    from concurrent.futures import Future
    from pathlib import Path

    from aisim import resource_scheduler as scheduler

    future0 = Future()
    future1 = Future()

    class Pool:
        def __init__(self, **kwargs):
            self._processes = {123: object()}
            Path(kwargs["initargs"][2], "123").touch()

        def submit(self, evaluate, spec):
            return future0 if spec["id"] == 0 else future1

    def fake_wait(futures, *, timeout, return_when):
        done = {future for future in futures if future.done()}
        return done, set(futures) - done

    elapsed = [0.0]
    factory = _BudgetFactory()
    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scheduler, "close_pool", lambda pool: None)
    monkeypatch.setattr(scheduler, "terminate_pool", lambda pool: None)
    monkeypatch.setattr(scheduler, "wait", fake_wait)
    monkeypatch.setattr(scheduler.time, "monotonic", lambda: elapsed[0])
    specs = [{"id": 0, "cost": 1}, {"id": 1, "cost": 1}]
    gen = evaluate_waves(
        specs,
        factory=factory,
        initializer=_init,
        evaluate=_evaluate,
        workers=2,
        timeout=1.0,
    )

    future0.set_result({"id": 0})
    assert next(gen) == (0, {"id": 0})

    # Simulate candidate 1 finishing, and the deadline being crossed, while
    # the (simulated) on_candidate callback for candidate 0 is running --
    # i.e. during the pause at the yield above.
    future1.set_result({"id": 1})
    elapsed[0] = 1.5

    assert next(gen) == (1, {"id": 1}), (
        "candidate 1 finished before the callback for candidate 0 returned and "
        "must be reported as feasible, not swept into the deadline-exceeded "
        "InterruptedEvaluation just because the clock advanced while that "
        "callback was running"
    )

    with pytest.raises(StopIteration):
        next(gen)


def test_multiple_siblings_finishing_across_successive_yield_pauses_are_drained(
    monkeypatch,
):
    """Follow-up regression: a single extra non-blocking drain after the first
    wait only catches one sibling completing during one pause. With three or
    more active futures, a second sibling can finish while the caller is
    still handling the *first* extra-drained yield, so the drain has to
    repeat until a poll comes back empty rather than run once and move on to
    checking pressure/the deadline. Candidate 1's completion here is
    discovered during the pause after candidate 0's yield, and candidate 2's
    is discovered during the pause after candidate 1's yield -- both before
    evaluate_waves ever reaches the deadline check, even though the clock has
    already crossed it by the time candidate 2 is drained.
    """
    from concurrent.futures import Future
    from pathlib import Path

    from aisim import resource_scheduler as scheduler

    future0, future1, future2 = Future(), Future(), Future()

    class Pool:
        def __init__(self, **kwargs):
            self._processes = {123: object()}
            Path(kwargs["initargs"][2], "123").touch()

        def submit(self, evaluate, spec):
            return {0: future0, 1: future1, 2: future2}[spec["id"]]

    def fake_wait(futures, *, timeout, return_when):
        done = {future for future in futures if future.done()}
        return done, set(futures) - done

    elapsed = [0.0]
    factory = _BudgetFactory(capacity=3)
    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scheduler, "close_pool", lambda pool: None)
    monkeypatch.setattr(scheduler, "terminate_pool", lambda pool: None)
    monkeypatch.setattr(scheduler, "wait", fake_wait)
    monkeypatch.setattr(scheduler.time, "monotonic", lambda: elapsed[0])
    specs = [{"id": i, "cost": 1} for i in range(3)]
    gen = evaluate_waves(
        specs,
        factory=factory,
        initializer=_init,
        evaluate=_evaluate,
        workers=3,
        timeout=1.0,
    )

    future0.set_result({"id": 0})
    assert next(gen) == (0, {"id": 0})

    # Candidate 1 finishes during the pause for candidate 0's yield.
    future1.set_result({"id": 1})
    assert next(gen) == (1, {"id": 1})

    # Candidate 2 finishes during the pause for candidate 1's yield -- the
    # *second* extra pause -- with the deadline already crossed by the time
    # evaluate_waves resumes. Draining it here, without the test making an
    # extra explicit call, is exactly what the repeat-until-empty loop is for.
    future2.set_result({"id": 2})
    elapsed[0] = 1.5

    assert next(gen) == (2, {"id": 2}), (
        "candidate 2 finished during the pause for candidate 1's yield and "
        "must be drained in the same non-blocking pass, not reported as "
        "timed out because the deadline was already crossed by the time "
        "evaluate_waves got back to checking it"
    )

    with pytest.raises(StopIteration):
        next(gen)


def test_reuse_requires_same_native_weka_workload_and_width(monkeypatch, tmp_path):
    from concurrent.futures import Future

    from aisim import resource_scheduler as scheduler
    from aisim.runner import EngineReplayRunnerFactory

    factory = GuardedRunnerFactory(EngineReplayRunnerFactory(trace_graph_cache=True), "engine", ResourceConfig())
    state = scheduler.WavePool()
    made = []
    admissions = []
    refuse_warm = False
    width_limit = 2
    for path in ("a", "b"):
        (tmp_path / f"{path}.jsonl").touch()

    class Pool:
        def __init__(self, **kwargs):
            made.append(self)

        def submit(self, fn, spec):
            future = Future()
            future.set_result(made.index(self))
            return future

    def admit(self, specs):
        admissions.append((len(specs), state.executor is not None))
        if len(specs) > width_limit:
            raise ResourceLimitError("insufficient headroom for requested width")
        if refuse_warm and state.executor is not None:
            raise ResourceLimitError("insufficient headroom with idle workers")
        return {}

    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scheduler, "close_pool", lambda pool: None)
    monkeypatch.setattr(GuardedRunnerFactory, "admit_wave", admit)

    def run(*paths, workers=None):
        specs = [
            SimpleNamespace(
                workload={
                    "trace_format": "weka",
                    "trace_paths": [str(tmp_path / f"{path}.jsonl")],
                    "agentic_profile": {"duration_seconds": 120},
                }
            )
            for path in paths
        ]
        return [
            value
            for _, value in evaluate_waves(
                specs,
                factory=factory,
                initializer=_init,
                evaluate=_evaluate,
                workers=workers or len(specs),
                timeout=10,
                pool_state=state,
            )
        ]

    try:
        assert run("a") == run("a") == [0]
        refuse_warm = True
        assert run("a") == [1]
        assert admissions[-2:] == [(1, True), (1, False)]
        refuse_warm = False
        assert run("b") == [2]
        assert run("b", "b") == run("b", "b") == [3, 3]
        (tmp_path / "b.jsonl").write_text("{}")
        assert run("b", "b") == [4, 4]
        assert run("a", "b") == [5, 5]
        assert state.executor is None
        width_limit = 1
        assert run(*("a",) * 6, workers=2) == [6] * 6
        width_limit = 2
        refuse_warm = True
        assert run("a", "a") == [7, 7]
        assert admissions[-3:] == [(2, True), (1, True), (2, False)]
    finally:
        state.close()


@pytest.mark.parametrize(
    "case", ["external", "runtime", "cache-off", "non-weka", "no-path", "symlink", "directory-symlink", "stat-error"]
)
def test_ineligible_weka_workloads_have_no_pool_reuse_key(tmp_path, monkeypatch, case):
    from aisim import resources
    from aisim.runner import EngineReplayRunnerFactory

    trace = tmp_path / "trace.jsonl"
    trace.touch()
    runner = EngineReplayRunnerFactory(
        trace_graph_cache=case != "cache-off", runtime=object() if case == "runtime" else None
    )
    factory = GuardedRunnerFactory(object() if case == "external" else runner, "engine", ResourceConfig())
    workload = {"trace_format": "mooncake" if case == "non-weka" else "weka"}
    if case in {"symlink", "directory-symlink"}:
        link = tmp_path / "link"
        target = trace
        if case == "directory-symlink":
            target = tmp_path / "source"
            target.mkdir()
            trace.rename(target / trace.name)
        link.symlink_to(target)
        trace = link
    if case != "no-path":
        workload["trace_paths"] = [str(trace)]
    if case == "stat-error":

        def disappeared(files):
            raise FileNotFoundError(trace)

        monkeypatch.setattr(resources, "_trace_scan_identity", disappeared)

    assert factory.wave_reuse_key([SimpleNamespace(workload=workload)]) is None


def test_external_engine_subclass_must_opt_in_to_worker_reuse(tmp_path):
    from aisim.runner import EngineReplayRunnerFactory

    class Plugin(EngineReplayRunnerFactory):
        pass

    class ReusablePlugin(Plugin):
        def wave_reuse_key(self, specs):
            return specs[0].workload["trace_path"]

    trace = tmp_path / "trace.jsonl"
    trace.touch()
    specs = [SimpleNamespace(workload={"trace_format": "weka", "trace_path": str(trace)})]
    for plugin, expected in [(Plugin, None), (ReusablePlugin, str(trace))]:
        factory = GuardedRunnerFactory(plugin(trace_graph_cache=True), "external", ResourceConfig())
        assert factory.wave_reuse_key(specs) == expected


@pytest.mark.parametrize("pressure", [True, False], ids=["memory", "timeout"])
def test_interrupted_reused_pool_keeps_completed_sibling(monkeypatch, pressure):
    from concurrent.futures import Future

    from aisim import resource_scheduler as scheduler

    state = scheduler.WavePool()
    pools = []
    killed = []
    submitted = []

    class Factory(_BudgetFactory):
        def wave_reuse_key(self, specs):
            return len(specs), "a"

        def live_pressure(self):
            return {"reason": "pressure"} if pressure else None

    class Pool:
        def __init__(self, **kwargs):
            pools.append(self)

        def submit(self, fn, spec):
            i = spec["id"]
            submitted.append(i)
            future = Future()
            if i != 3 or len(pools) > 1:
                future.set_result(i)
            return future

    factory = Factory()
    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scheduler, "close_pool", lambda pool: None)
    monkeypatch.setattr(scheduler, "terminate_pool", killed.append)

    def run(ids, timeout):
        specs = [{"id": i, "cost": 1} for i in ids]
        return dict(
            evaluate_waves(
                specs,
                factory=factory,
                initializer=_init,
                evaluate=_evaluate,
                workers=2,
                timeout=timeout,
                pool_state=state,
            )
        )

    try:
        assert run((0, 1), 10) == {0: 0, 1: 1}
        result = run((2, 3), 0.01)
        assert result[0] == 2
        assert killed == [pools[0]]
        if pressure:
            assert result[1] == 3
            assert submitted == [0, 1, 2, 3, 3]
        else:
            assert isinstance(result[1], InterruptedEvaluation)
            assert not result[1].resource_limited
            assert submitted == [0, 1, 2, 3]
    finally:
        state.close()


@pytest.mark.parametrize("failure", ["submit", "result", "also-cold"])
def test_broken_retained_pool_retries_unfinished_work_once(monkeypatch, failure):
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    from aisim import resource_scheduler as scheduler

    submitted = []
    pools = []

    class Factory(_BudgetFactory):
        def wave_reuse_key(self, specs):
            return len(specs)

    class Pool:
        def __init__(self, **kwargs):
            pools.append(self)

        def submit(self, fn, spec):
            index = spec["id"]
            submitted.append(index)
            future = Future()
            if index == 3 and (self is pools[0] or failure == "also-cold"):
                if failure == "submit":
                    raise BrokenProcessPool("lost worker on submit")
                future.set_exception(BrokenProcessPool("lost worker during evaluation"))
            else:
                future.set_result(index)
            return future

    monkeypatch.setattr(scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(scheduler, "close_pool", lambda pool: None)
    monkeypatch.setattr(scheduler, "terminate_pool", lambda pool: None)
    state = scheduler.WavePool()
    factory = Factory()
    specs = [{"id": i, "cost": 1} for i in range(4)]
    results = evaluate_waves(
        specs, factory=factory, initializer=_init, evaluate=_evaluate, workers=2, timeout=10, pool_state=state
    )
    try:
        if failure == "also-cold":
            with pytest.raises(BrokenProcessPool, match="lost worker"):
                list(results)
        else:
            assert dict(results) == {i: i for i in range(4)}
        assert submitted == [0, 1, 2, 3, 3]
        assert factory.admitted == [[0, 1], [2, 3], [3]]
    finally:
        state.close()
