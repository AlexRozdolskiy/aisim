# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from collector.fpm_forward.database import aggregate_cell
from collector.fpm_forward.native_artifact import _decode_latency_gate, validate_native_collection
from collector.fpm_forward.runtime.trtllm import observer, sitecustomize
from collector.fpm_forward.runtime_instrumentation import load_instrumentation
from collector.fpm_forward.runtime_observations import _validate_import_binding

from .test_fpm_power import _trtllm_fixture

pytestmark = pytest.mark.unit

# The anchor completes at 1.44 and the closing read follows the completion at
# 3.75: 11 repeats over 2.31 s for 620 J per GPU from the fake counters.
POWER_W = 620 / 2.31


def context(phase="decode"):
    return {
        "phase": phase,
        "decode_total_kv_read_tokens": 32768,
        "bundle_sha256": "a" * 64,
        "run_id": "run",
        "grid_digest": "grid",
        "plan_sha256": "plan-sha",
        "collector_attempt_id": "attempt",
        "cell_id": f"fpm-power-{phase}",
        "container_sha256": "c" * 64,
    }


class FakeExecutor:
    is_warmup = False
    enable_attention_dp = False
    dist = SimpleNamespace(tp_size=2, pp_size=1)

    def __init__(self, rank):
        self.global_rank = rank
        self.hooks = []
        self.model_engine = SimpleNamespace(_warmup_timer=SimpleNamespace(purpose="final_executor"))

    def _prepare_and_schedule_batch(self):
        self.hooks.append("schedule")
        return "batch", None

    def _collect_scheduled_batch_stats(self, stats):
        self.hooks.append("snapshot")
        return stats

    def _handle_responses(self):
        self.hooks.append("complete")
        return ["response"]

    def shutdown(self):
        self.hooks.append("shutdown")
        return "shutdown complete"


def test_profiling_executor_is_not_observed(tmp_path, monkeypatch):
    class Executor(FakeExecutor):
        pass

    observer.install_hooks(Executor, context(), tmp_path)
    executor = Executor(0)
    executor.model_engine._warmup_timer.purpose = "memory_profiling"
    monkeypatch.setattr(observer, "device_uuid", lambda _: pytest.fail("profiling used the observer"))
    assert executor._prepare_and_schedule_batch() == ("batch", None)
    assert not hasattr(executor, "_aisim_trtllm_observer")


def run(
    tmp_path,
    monkeypatch,
    *,
    bad_rank=None,
    shape_change=False,
    energy_failure=None,
    setup_failure=None,
    count=16,
    omit_peer=False,
    phase="decode",
    setup_cost=0.0,
    read_cost=0.0,
    setups=None,
    closes=None,
    shutdown=True,
    extra=None,
    stamps=None,
    order="leader_first",
    executors=None,
    lag_s=0.0,
    advance=False,
    read_result=True,
):
    """Drive both ranks in their own threads, as the two TP processes run.

    A barrier before each pass stands in for the TP collectives that keep the
    ranks in lockstep. Each thread keeps its own copy of the shared monotonic
    clock, set from the iteration's nominal stamps. ``order`` names the rank
    that reaches each completion first; the other one lags in real time and,
    by ``lag_s``, on the clock. ``stamps`` maps (rank, iteration, hook) to an
    absolute clock value.
    """
    stamps = stamps or {}
    local = threading.local()
    latest, lock = [0.0], threading.Lock()

    def now():
        return getattr(local, "now", 0.0)

    readings = iter((1000, 621_000))
    settings = {**observer.SETTINGS, "max_batch_size": 4}

    def energy(uuids):
        # Model NVML init and handle lookup as wall time on the observer's clock.
        local.now = now() + setup_cost
        if setups is not None:
            setups.append(("setup", observer_steps()))
        if setup_failure:
            raise observer.EnergyError(setup_failure)

        def read():
            # The counter read takes read_cost on the reading rank's clock.
            local.now = now() + read_cost
            if setups is not None:
                setups.append(("read", observer_steps()))
            if energy_failure in {"nvml_permission", "nvml_error"}:
                raise observer.EnergyError(energy_failure)
            value = next(readings)
            if energy_failure == "counter_wrap":
                value = -value
            elif energy_failure == "counter_not_advancing":
                value = 1000
            return dict.fromkeys(uuids, value)

        if closes is not None:
            read.close = lambda: closes.append(observer_steps())
        return read

    class Executor(FakeExecutor):
        pass

    pending = []

    def sleep(seconds):
        if threading.current_thread() is threading.main_thread():
            # Shutdown waits: a rank still pending runs its shutdown meanwhile.
            local.now = now() + seconds
            while pending:
                assert pending.pop(0).shutdown() == "shutdown complete"
            return
        # A boundary wait yields to the peer thread. Time on the shared clock
        # passes at least to the latest stamp either rank has taken, so the
        # window stays deterministic; ``advance`` also lets a deadline expire.
        local.spins = getattr(local, "spins", 0) + 1
        assert local.spins < 100_000, "boundary wait did not end"
        local.slept = True
        local.now = now() + (seconds if advance else 0.0)
        time.sleep(0.0001)

    def clock():
        # After a wait, this rank's next reading is no earlier than the stamps
        # it waited for.
        if getattr(local, "slept", False):
            with lock:
                local.now = max(now(), latest[0])
        return now()

    real_observer = observer.Observer
    monkeypatch.setattr(
        observer,
        "Observer",
        lambda *args: real_observer(*args, clock=clock, energy=energy, sleep=sleep),
    )
    monkeypatch.setattr(observer, "time", SimpleNamespace(monotonic=now))
    monkeypatch.setattr(observer, "device_uuid", lambda executor: f"GPU-{executor.global_rank}")
    monkeypatch.setattr(observer, "effective_settings", lambda _: settings)
    observer.install_hooks(Executor, {**context(phase), **(extra or {})}, tmp_path)
    ranks = [Executor(rank) for rank in range(2)]
    barrier = threading.Barrier(2, timeout=30)
    lagging = {"leader_first": 1, "peer_first": 0}[order]

    def observer_steps():
        leader = ranks[0]._aisim_trtllm_observer
        return ("anchor" if leader.anchor else "sample" if leader.sample else "none", len(leader.steps))

    def drive(executor):
        for i in range(count):
            barrier.wait()
            executor.iter_counter = i
            # Rank-local jitter leaves ordering and shape intact while failing the 10% gate.
            jitter = max(0, i - 8) * 0.025 if executor.global_rank == bad_rank else 0.0
            local.now = stamps.get((executor.global_rank, i, "schedule"), 1 + i * 0.21 + jitter)
            local.slept = False
            assert executor._prepare_and_schedule_batch() == ("batch", None)
            if omit_peer and i == 5 and executor.global_rank == 1:
                continue
            stats = SimpleNamespace(
                num_ctx_requests=4 if phase == "prefill" else 0,
                num_ctx_tokens=8192 if phase == "prefill" else 0,
                num_ctx_kv_tokens=0,
                num_gen_requests=0 if phase == "prefill" else (3 if shape_change and i == 5 else 4),
                num_gen_kv_tokens=0 if phase == "prefill" else 32764 + 4 * i,
            )
            assert executor._collect_scheduled_batch_stats(stats) is stats
            lag = executor.global_rank == lagging
            if lag:
                time.sleep(0.002)
            local.now = stamps.get((executor.global_rank, i, "complete"), now() + 0.02 + lag * lag_s)
            with lock:
                if math.isfinite(now()):
                    latest[0] = max(latest[0], now())
            assert executor._handle_responses() == ["response"]

    errors = []

    def guarded(executor):
        try:
            drive(executor)
        except BaseException as error:  # re-raised in the test thread
            errors.append(error)
            barrier.abort()

    threads = [threading.Thread(target=guarded, args=(executor,)) for executor in ranks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
        assert not thread.is_alive(), "rank thread hung"
    if errors:
        raise errors[0]
    if shutdown:
        # Ranks shut down concurrently: a rank still pending runs its shutdown
        # while an earlier one sleeps waiting for it.
        pending.extend({True: ranks, "reversed": ranks[::-1], "leader_only": ranks[:1]}[shutdown])
        while pending:
            executor = pending.pop(0)
            assert executor.shutdown() == "shutdown complete"
            if not omit_peer:
                assert executor.hooks == ["schedule", "snapshot", "complete"] * count + ["shutdown"]
    if executors is not None:
        executors.extend(ranks)
    if read_result:
        return json.loads((tmp_path / "benchmark.json").read_text())["results"][0]["fpms"][0]


def collect(plan, cell, cell_dir):
    """Validate the observer's output with the collector's TRT-LLM attempt pins."""
    return validate_native_collection(
        cell,
        cell_dir / "raw",
        expected_backend="trtllm",
        expected_bundle_sha256="a" * 64,
        expected_container_sha256=plan.container_sha256,
        expected_grid_digest=plan.options.benchmark_points_sha256,
        expected_plan_sha256=plan.sha256,
        expected_attempt_id="attempt",
    )


@pytest.mark.parametrize("bad_rank", [None, 0, 1])
def test_rank_gate_and_collector_contract(tmp_path, monkeypatch, bad_rank):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod = cell_dir / "raw" / "pod-0"
    result = run(pod, monkeypatch, bad_rank=bad_rank)
    (point,) = collect(plan, cell, cell_dir).points
    assert point.rank_wall_times[0][1] == pytest.approx(0.21)
    provenance = json.loads((pod / "collector-provenance.json").read_text())
    benchmark = (pod / "benchmark.json").read_bytes()
    assert provenance == {
        "schema_name": "aic_fpm_collector_provenance",
        "schema_version": 1,
        "cell_id": "fpm-power-decode",
        "plan_sha256": "plan-sha",
        "attempt_id": "attempt",
        "run_id": "run",
        "grid_digest": "grid",
        "runtime": {"backend": "trtllm", "backend_version": "1.3.0rc29", "image_digest": "sha256:" + "c" * 64},
        "rank_artifacts": {"benchmark.json": hashlib.sha256(benchmark).hexdigest()},
    }
    assert (json.loads(benchmark)["run_id"], json.loads(benchmark)["grid_digest"]) == ("run", "grid")
    for rank in (0, 1):
        (device,) = pod.glob(f"trtllm-*/device-{rank}.json")
        assert json.loads(device.read_text()) == {
            "gpu_uuid": f"GPU-{rank}",
            "serving_config": {**observer.SETTINGS, "max_batch_size": 4},
        }
    if bad_rank is None:
        assert result["power"]["window_iterations"] == 11
        assert point.power_w == pytest.approx(POWER_W)
    else:
        assert result["power"] == observer.unavailable("latency_drift")
        assert point.power_w is None


def test_observer_artifact_aggregates_under_the_plan_pins(tmp_path, monkeypatch):
    # The observer's context carries the plan's own bundle, so aggregation binds
    # it through bind_backend_instrumentation, the container pin and the grid.
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    extra = {"bundle_sha256": plan.runtime_instrumentation.sha256, "plan_sha256": plan.sha256}
    run(cell_dir / "raw" / "pod-0", monkeypatch, extra=extra)
    (row,) = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    assert row["power_w"] == pytest.approx(POWER_W)


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (
            lambda pod: (pod / "benchmark.json").write_bytes((pod / "benchmark.json").read_bytes() + b" "),
            "not the file",
        ),
        (lambda pod: (pod / "benchmark.json").rename(pod / "benchmark.json.old"), "no benchmark results"),
    ],
)
def test_collector_rejects_a_rank_file_its_provenance_did_not_record(tmp_path, monkeypatch, tamper, message):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    run(cell_dir / "raw" / "pod-0", monkeypatch)
    tamper(cell_dir / "raw" / "pod-0")
    with pytest.raises(ValueError, match=message):
        collect(plan, cell, cell_dir)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"grid_digest": "old-grid"}, "does not record this attempt's run and grid"),
        ({"container_sha256": "d" * 64}, "image digest differs from the plan's container pin"),
    ],
)
def test_collector_rejects_an_observer_from_another_attempt(tmp_path, monkeypatch, extra, message):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    run(cell_dir / "raw" / "pod-0", monkeypatch, extra=extra)
    with pytest.raises(ValueError, match=message):
        collect(plan, cell, cell_dir)


def test_prefill_observer_reports_zero_cached_kv(tmp_path, monkeypatch):
    result = run(tmp_path, monkeypatch, phase="prefill")
    assert result["scheduled_requests"] == {
        "num_prefill_requests": 4,
        "sum_prefill_tokens": 8192,
        "sum_prefill_kv_tokens": 0,
        "num_decode_requests": 0,
        "sum_decode_kv_tokens": 0,
    }
    assert result["power"]["status"] == "measured"
    assert result["power"]["kv_drift_tokens"] == 0


def test_nvml_setup_stays_outside_the_energy_window(tmp_path, monkeypatch):
    setups = []
    result = run(tmp_path, monkeypatch, setup_cost=0.5, setups=setups)
    (leader,) = (json.loads(path.read_text()) for path in tmp_path.glob("trtllm-*/rank-0.json"))
    # NVML opens once, in the sample pass; the anchor and closing passes only read counters.
    assert setups == [("setup", ("sample", 0)), ("read", ("anchor", 0)), ("read", ("anchor", 11))]
    for reading in (leader["energy_start"], leader["energy_end"]):
        assert reading["after_s"] == reading["before_s"]
    assert result["power"]["status"] == "measured"
    assert result["power"]["window_iterations"] == 11


def test_nvml_reader_initializes_once(monkeypatch):
    calls = []

    class NVMLError(Exception):
        pass

    fake = SimpleNamespace(
        NVMLError=NVMLError,
        NVMLError_NoPermission=type("NVMLError_NoPermission", (NVMLError,), {}),
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetHandleByUUID=lambda uuid: calls.append("handle") or uuid,
        nvmlDeviceGetTotalEnergyConsumption=lambda handle: calls.append("read") or len(handle),
    )
    monkeypatch.setitem(__import__("sys").modules, "pynvml", fake)
    read = observer.nvml_reader(["GPU-a", "GPU-bb"])
    assert read() == read() == {"GPU-a": 5, "GPU-bb": 6}
    read.close()
    assert calls == ["init", "handle", "handle", "read", "read", "read", "read", "shutdown"]


@pytest.mark.parametrize("reason", ["nvml_permission", "nvml_error", "counter_wrap", "counter_not_advancing"])
def test_unavailable_energy_keeps_latency(tmp_path, monkeypatch, reason):
    result = run(tmp_path, monkeypatch, energy_failure=reason)
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"] == observer.unavailable(reason)


@pytest.mark.parametrize(
    "options",
    [
        {"count": 6, "energy_failure": "nvml_permission"},
        {"count": 6, "energy_failure": "nvml_permission", "shutdown": False},
        {"shape_change": True, "energy_failure": "nvml_permission"},
        {"setup_failure": "nvml_permission"},
        # The latency checkpoint alone, written in the sample pass.
        {"count": 2, "setup_failure": "nvml_permission", "shutdown": False},
    ],
)
def test_first_energy_reason_wins(tmp_path, monkeypatch, options):
    result = run(tmp_path, monkeypatch, **options)
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"] == observer.unavailable("nvml_permission")


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize(
    ("hook", "stamp"),
    [
        # Iteration 4 completes at 1.86 and iteration 5 is scheduled at 2.05.
        ("complete", 1 + 4 * 0.21 + 0.02),
        ("complete", 1.80),
        ("complete", float("nan")),
        ("complete", float("inf")),
        ("schedule", float("nan")),
    ],
)
def test_invalid_step_timing_is_a_named_reason(tmp_path, monkeypatch, phase, rank, hook, stamp):
    # Iteration 5 is a window step: the sample is iteration 1 and the anchor iteration 2.
    result = run(tmp_path, monkeypatch, phase=phase, stamps={(rank, 5, hook): stamp})
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"] == observer.unavailable("latency_evidence_invalid")
    for path in tmp_path.glob("trtllm-*/*.json"):
        json.loads(path.read_text(), parse_constant=lambda name: pytest.fail(f"{path.name} has {name}"))


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("rank", ["leader", "peer"])
@pytest.mark.parametrize(("field", "value"), [("wall_s", 0.0), ("wall_s", -0.1), ("outside_s", float("nan"))])
def test_qualify_requires_finite_positive_steps_on_both_ranks(tmp_path, monkeypatch, phase, rank, field, value):
    assert run(tmp_path, monkeypatch, phase=phase)["power"]["status"] == "measured"
    records = {
        name: json.loads(next(tmp_path.glob(f"trtllm-*/rank-{index}.json")).read_text())
        for index, name in enumerate(("leader", "peer"))
    }
    records[rank]["steps"][3][field] = value
    assert observer.qualify(phase, records["leader"], records["peer"]) == observer.unavailable(
        "latency_evidence_invalid"
    )


def test_shape_change_keeps_latency(tmp_path, monkeypatch):
    result = run(tmp_path, monkeypatch, shape_change=True)
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"] == observer.unavailable("window_shape_mismatch")


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"count": 6}, "window_below_minimum"),
        ({"count": 6, "shutdown": False}, "window_below_minimum"),
        ({"omit_peer": True}, "rank_boundary_mismatch"),
    ],
)
def test_incomplete_window_keeps_latency(tmp_path, monkeypatch, options, reason):
    result = run(tmp_path, monkeypatch, **options)
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"] == observer.unavailable(reason)


@pytest.mark.parametrize("count", [14, 16])
def test_valid_window_publishes_power_without_shutdown(tmp_path, monkeypatch, count):
    # The window crosses two seconds on iteration 12 and closes at the next
    # completion. With 14 passes that is the last one; the rank finishing
    # second publishes with no shutdown callback.
    result = run(tmp_path, monkeypatch, count=count, shutdown=False)
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"]["status"] == "measured"
    assert result["power"]["window_iterations"] == 11


@pytest.mark.parametrize("shutdown", [True, "reversed", False])
@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
def test_either_rank_order_publishes_power(tmp_path, monkeypatch, shutdown, order):
    result = run(tmp_path, monkeypatch, count=14, order=order, shutdown=shutdown)
    assert result["power"]["status"] == "measured"
    assert result["power"]["window_iterations"] == 11
    (published,) = tmp_path.glob("trtllm-*/published.json")
    assert json.loads(published.read_text())["power"] == result["power"]


@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
def test_reads_follow_both_ranks_boundary_completions(tmp_path, monkeypatch, order):
    """The rank arriving second completes 1 ms later; each read still follows both ranks."""
    result = run(tmp_path, monkeypatch, count=14, order=order, lag_s=0.001)
    assert result["power"]["status"] == "measured"
    leader, peer = (json.loads(next(tmp_path.glob(f"trtllm-*/rank-{rank}.json")).read_text()) for rank in (0, 1))
    start, end = leader["energy_start"], leader["energy_end"]
    repeats = len(leader["steps"])
    assert repeats == len(peer["steps"]) == 11
    opening = (leader["anchor"]["completed_s"], peer["anchor"]["completed_s"])
    closing = (leader["steps"][-1]["completed_s"], peer["steps"][-1]["completed_s"])
    first_schedule = min(opening[0] + leader["steps"][0]["outside_s"], opening[1] + peer["steps"][0]["outside_s"])
    # The same ordering that the campaign's clock validation requires.
    assert max(opening) <= start["before_s"] <= start["after_s"] <= first_schedule
    assert max(closing) <= end["before_s"] <= end["after_s"]
    assert max(opening) - min(opening) == pytest.approx(0.001)
    # The bracket holds only the counter reads, never the wait for the peer.
    assert start["after_s"] == start["before_s"] and end["after_s"] == end["before_s"]
    for iteration in (leader["anchor"]["iteration"], leader["steps"][-1]["iteration"]):
        read = next(tmp_path.glob(f"trtllm-*/boundary-{iteration}-read.json"))
        assert json.loads(read.read_text()) == {"status": "read"}


@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
@pytest.mark.parametrize("dropped", ["rank1", "read"])
def test_missing_boundary_peer_times_out_and_keeps_latency(tmp_path, monkeypatch, order, dropped):
    # A rank whose handshake file never appears: the waiting rank gives up at
    # the bound instead of hanging, and the window reports the timeout.
    write_json = observer.write_json

    def drop(path, value):
        if path.name.startswith("boundary-") and path.name.endswith(f"-{dropped}.json"):
            return None
        return write_json(path, value)

    monkeypatch.setattr(observer, "write_json", drop)
    monkeypatch.setattr(observer, "BOUNDARY_WAIT_S", 0.05)
    result = run(tmp_path, monkeypatch, order=order, advance=True)
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"] == observer.unavailable("rank_boundary_timeout")


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
@pytest.mark.parametrize("operation", ["write", "replace"])
def test_device_record_io_failure_keeps_both_ranks_serving(tmp_path, monkeypatch, rank, order, operation, caplog):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, failures, setups, executors = cell_dir / "raw" / "pod-0", [], [], []
    fault = f"device-{rank}.json"
    write_bytes = Path.write_bytes

    def fail(path):
        if Path(path).name == fault:
            failures.append(path)
            raise OSError(errno.ENOSPC, "injected device record failure")

    def write(path, data):
        if path.name == Path(fault).with_suffix(f".{os.getpid()}.tmp").name:
            fail(path.with_name(fault))
        return write_bytes(path, data)

    def replace(source, target):
        fail(target)
        return os.replace(source, target)

    if operation == "write":
        monkeypatch.setattr(Path, "write_bytes", write)
    else:
        proxy = OsProxy()
        proxy.replace = replace
        monkeypatch.setattr(observer, "os", proxy)
    result = run(pod, monkeypatch, order=order, setups=setups, executors=executors)
    assert len(failures) == 1
    assert "injected device record failure" in caplog.text
    assert executors[rank]._aisim_trtllm_observer.reason == "observation_io_error"
    assert setups == []
    for executor in executors:
        assert executor.hooks == ["schedule", "snapshot", "complete"] * 16 + ["shutdown"]
        assert executor._aisim_trtllm_observer.reader is None
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"]["status"] == "unavailable"
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w is None
    assert point.rank_wall_times[0][1] == pytest.approx(0.21)


@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
@pytest.mark.parametrize("operation", ["write", "replace"])
@pytest.mark.parametrize(
    "fault",
    [
        "boundary-2-rank1.json",
        "boundary-2-read.json",
        "closing.json",
        "boundary-13-rank1.json",
        "boundary-13-read.json",
    ],
)
def test_coordination_io_failure_keeps_serving_and_latency(tmp_path, monkeypatch, order, operation, fault, caplog):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, failures, setups, closes, executors = cell_dir / "raw" / "pod-0", [], [], [], []
    write_bytes = Path.write_bytes

    def fail(path):
        if Path(path).name == fault:
            failures.append(path)
            raise OSError(errno.ENOSPC, "injected coordination failure")

    def write(path, data):
        if path.name == Path(fault).with_suffix(f".{os.getpid()}.tmp").name:
            fail(path.with_name(fault))
        return write_bytes(path, data)

    def replace(source, target):
        fail(target)
        return os.replace(source, target)

    if operation == "write":
        monkeypatch.setattr(Path, "write_bytes", write)
    else:
        proxy = OsProxy()
        proxy.replace = replace
        monkeypatch.setattr(observer, "os", proxy)
    result = run(pod, monkeypatch, count=18, order=order, setups=setups, closes=closes, executors=executors)
    assert len(failures) == 1
    assert "injected coordination failure" in caplog.text
    assert result["power"] == observer.unavailable("observation_io_error")
    assert len(closes) == 1
    assert [event for event, _ in setups].count("setup") == 1
    assert [event for event, _ in setups].count("read") <= 2
    for executor in executors:
        state = executor._aisim_trtllm_observer
        assert state.finished and state.published
        assert state.reader is None
        assert state.record_failures == state.publication_failures == 0
        assert executor.hooks == ["schedule", "snapshot", "complete"] * 18 + ["shutdown"]
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w is None
    assert point.rank_wall_times[0][1] == pytest.approx(0.21)


def test_pending_close_at_shutdown_keeps_latency(tmp_path, monkeypatch):
    # The leader announced the close but the drive ended first: no closing read.
    result = run(tmp_path, monkeypatch, count=13)
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"] == observer.unavailable("window_below_minimum")


def test_leader_publishes_without_a_peer_after_the_deadline(tmp_path, monkeypatch):
    # The peer process dies before writing its record.
    finish = observer.Observer.finish
    monkeypatch.setattr(observer.Observer, "finish", lambda self, reason: None if self.rank else finish(self, reason))
    result = run(tmp_path, monkeypatch, count=14, shutdown="leader_only")
    assert result["wall_time"] == pytest.approx(0.21)
    assert result["power"] == observer.unavailable("rank_boundary_mismatch")


def test_publication_happens_once(tmp_path, monkeypatch):
    executors = []
    assert run(tmp_path, monkeypatch, count=14, shutdown=False, executors=executors)["power"]["status"] == "measured"
    (published,) = tmp_path.glob("trtllm-*/published.json")
    assert json.loads(published.read_text())["publisher_rank"] in (0, 1)
    generation = (tmp_path / observer.PUBLISHED / "current").readlink()
    benchmark = (tmp_path / "benchmark.json").read_bytes()
    (tmp_path / "benchmark.json").unlink()
    for executor in executors:
        executor._aisim_trtllm_observer.published = False
        executor._aisim_trtllm_observer.publish(force=True)
        assert executor._aisim_trtllm_observer.published
    assert (tmp_path / "benchmark.json").read_bytes() == benchmark
    assert (tmp_path / observer.PUBLISHED / "current").readlink() == generation


class Interrupted(BaseException):
    pass


class OsProxy:
    def __getattr__(self, name):
        return getattr(os, name)


def assert_publication_unlocked(pod):
    (path,) = pod.glob("trtllm-*/publish.lock")
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize(
    "fault", ["rank.json", "provenance.json", "current", "collector-provenance.json", "benchmark.json"]
)
def test_hook_retries_initial_latency_checkpoint(tmp_path, monkeypatch, fault, caplog):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, failures, setups, closes, executors = cell_dir / "raw" / "pod-0", [], [], [], []

    def replace(source, target):
        if Path(target).name == fault and len(failures) < 2:
            assert setups == [("setup", ("sample", 0))]
            assert not list(pod.glob("trtllm-*/publish.lock"))
            failures.append(target)
            raise OSError(errno.ENOSPC, "injected initial checkpoint failure")
        return os.replace(source, target)

    proxy = OsProxy()
    proxy.replace = replace
    monkeypatch.setattr(observer, "os", proxy)
    result = run(pod, monkeypatch, count=2, shutdown=False, setups=setups, closes=closes, executors=executors)
    assert len(failures) == 2
    assert "injected initial checkpoint failure" in caplog.text
    assert result["power"] == observer.unavailable("window_below_minimum")
    assert setups == [("setup", ("sample", 0))]
    assert not closes
    assert all(executor.hooks == ["schedule", "snapshot", "complete"] * 2 for executor in executors)
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w is None
    assert point.rank_wall_times[0][1] == pytest.approx(0.21)


@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
def test_hook_bounds_checkpoint_failures_and_still_publishes_power(tmp_path, monkeypatch, order, caplog):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, failures, setups, closes, executors = cell_dir / "raw" / "pod-0", [], [], [], []

    def write_bytes(path, data):
        if path.name == f"rank.{os.getpid()}.tmp" and not list(pod.glob("trtllm-*/publish.lock")):
            assert setups == [("setup", ("sample", 0))]
            failures.append(data)
            raise OSError(errno.ENOSPC, "injected persistent checkpoint failure")
        return real_write_bytes(path, data)

    real_write_bytes = Path.write_bytes
    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    result = run(pod, monkeypatch, count=18, order=order, setups=setups, closes=closes, executors=executors)
    assert len(failures) == observer.PUBLICATION_ATTEMPTS
    assert len(set(failures)) == 1
    assert "injected persistent checkpoint failure" in caplog.text
    assert [event for event, _ in setups] == ["setup", "read", "read"]
    assert len(closes) == 1
    assert result["power"]["status"] == "measured"
    for executor in executors:
        state = executor._aisim_trtllm_observer
        assert state.published
        assert state.publication_failures == 0
        assert state.record_failures == 0
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w == pytest.approx(POWER_W)
    assert point.rank_wall_times[0][1] == pytest.approx(0.21)


@pytest.mark.parametrize("fault", ["collector-provenance.json", "benchmark.json"])
@pytest.mark.parametrize("failures_before_recovery", [1, observer.PUBLICATION_ATTEMPTS])
@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
def test_committed_generation_repairs_missing_public_links(
    tmp_path, monkeypatch, fault, failures_before_recovery, order, caplog
):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, checkpoints, failures, switches, setups, closes, executors = cell_dir / "raw" / "pod-0", [], [], [], [], [], []
    # Keep the collector's attempt pins, but start the observer with an empty
    # output directory rather than the fixture's pre-seeded artifact pair.
    shutil.rmtree(pod)

    def replace(source, target):
        target = Path(target)
        if target.name == "rank.json" and not list(pod.glob("trtllm-*/publish.lock")):
            checkpoints.append(target)
            raise OSError(errno.ENOSPC, "injected missing checkpoint")
        if target.name == fault and len(failures) < failures_before_recovery:
            assert (pod / observer.PUBLISHED / "current" / "publication.json").exists()
            assert not (pod / fault).exists()
            failures.append(target)
            raise OSError(errno.ENOSPC, "injected public link failure")
        if target.name == "current":
            switches.append(Path(source).readlink())
        return os.replace(source, target)

    proxy = OsProxy()
    proxy.replace = replace
    monkeypatch.setattr(observer, "os", proxy)
    # Start with no collector-visible checkpoint and both final rank records.
    with monkeypatch.context() as deferred:
        deferred.setattr(observer.Observer, "try_publish", lambda self, **kwargs: None)
        run(
            pod,
            monkeypatch,
            count=14,
            shutdown=False,
            order=order,
            setups=setups,
            closes=closes,
            executors=executors,
            read_result=False,
        )
    assert len(checkpoints) == observer.PUBLICATION_ATTEMPTS
    assert not (pod / "benchmark.json").exists()
    assert not (pod / "collector-provenance.json").exists()
    leader, peer = executors
    assert leader._handle_responses() == ["response"]
    assert len(failures) == failures_before_recovery
    assert len(switches) == 1
    committed = (pod / observer.PUBLISHED / "current").resolve()
    artifact_bytes = {name: (committed / name).read_bytes() for name in (*observer.PAIR.values(), "publication.json")}
    if failures_before_recovery == observer.PUBLICATION_ATTEMPTS:
        assert not leader._aisim_trtllm_observer.published
        assert not (pod / fault).exists()
    # A later peer completion can repair a committed generation even if the
    # publisher exhausted its I/O budget. No generation or energy read repeats.
    assert peer._handle_responses() == ["response"]
    assert peer._aisim_trtllm_observer.published
    assert "injected public link failure" in caplog.text
    assert len(switches) == 1
    assert (pod / observer.PUBLISHED / "current").resolve() == committed
    assert all((committed / name).read_bytes() == data for name, data in artifact_bytes.items())
    assert [event for event, _ in setups] == ["setup", "read", "read"]
    assert len(closes) == 1
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w == pytest.approx(POWER_W)
    assert point.rank_wall_times[0][1] == pytest.approx(0.21)
    assert_publication_unlocked(pod)


@pytest.mark.parametrize("rank", [0, 1])
def test_hook_retries_the_same_final_rank_record(tmp_path, monkeypatch, rank, caplog):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, executors, payloads, setups, closes = cell_dir / "raw" / "pod-0", [], [], [], []

    def replace(source, target):
        if Path(target).name == f"rank-{rank}.json":
            payloads.append(Path(source).read_bytes())
            if len(payloads) < 3:
                assert not Path(target).exists()
                (point,) = collect(plan, cell, cell_dir).points
                assert point.power_w is None
                raise OSError(errno.ENOSPC, "injected final record failure")
        return os.replace(source, target)

    proxy = OsProxy()
    proxy.replace = replace
    monkeypatch.setattr(observer, "os", proxy)
    result = run(pod, monkeypatch, count=14, shutdown=False, executors=executors, setups=setups, closes=closes)
    assert len(payloads) == 3
    assert len(set(payloads)) == 1
    assert len(closes) == 1
    assert [event for event, _ in setups] == ["setup", "read", "read"]
    assert "injected final record failure" in caplog.text
    assert result["power"]["status"] == "measured"
    state = executors[rank]._aisim_trtllm_observer
    assert (state.scope / f"rank-{rank}.json").read_bytes() == payloads[0]
    for executor in executors:
        assert executor.shutdown() == "shutdown complete"
    assert len(closes) == 1
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w == pytest.approx(POWER_W)


@pytest.mark.parametrize("rank", [0, 1])
def test_hook_bounds_persistent_final_record_failures(tmp_path, monkeypatch, rank, caplog):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, executors, failures, setups, closes = cell_dir / "raw" / "pod-0", [], [], [], []

    def replace(source, target):
        if Path(target).name == f"rank-{rank}.json":
            failures.append(Path(source).read_bytes())
            raise OSError(errno.ENOSPC, "injected persistent final record failure")
        return os.replace(source, target)

    proxy = OsProxy()
    proxy.replace = replace
    monkeypatch.setattr(observer, "os", proxy)
    result = run(pod, monkeypatch, count=18, executors=executors, setups=setups, closes=closes)
    assert len(failures) == observer.PUBLICATION_ATTEMPTS
    assert len(set(failures)) == 1
    assert [event for event, _ in setups] == ["setup", "read", "read"]
    assert len(closes) == 1
    assert "injected persistent final record failure" in caplog.text
    state = executors[rank]._aisim_trtllm_observer
    assert state.finished
    assert not state.published
    assert not (state.scope / f"rank-{rank}.json").exists()
    reason = "rank_boundary_mismatch" if rank else "window_below_minimum"
    assert result["power"] == observer.unavailable(reason)
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w is None
    assert point.rank_wall_times[0][1] == pytest.approx(0.21)


@pytest.mark.parametrize("fault", ["rank.json", "provenance.json", "publication.json", "current"])
@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
def test_hook_retries_publication_before_the_generation_switch(tmp_path, monkeypatch, fault, order, caplog):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod = cell_dir / "raw" / "pod-0"
    failures = []

    def replace(source, target):
        if Path(target).name == fault and not failures and list(pod.glob("trtllm-*/publish.lock")):
            # Before the switch the collector still sees the intact checkpoint.
            (point,) = collect(plan, cell, cell_dir).points
            assert point.power_w is None
            failures.append(target)
            raise OSError(errno.ENOSPC, "injected publication failure")
        return os.replace(source, target)

    proxy = OsProxy()
    proxy.replace = replace
    monkeypatch.setattr(observer, "os", proxy)
    # The last completion hook must recover even with no later pass or shutdown.
    result = run(pod, monkeypatch, count=14, shutdown=False, order=order)
    assert len(failures) == 1
    assert "injected publication failure" in caplog.text
    assert result["power"]["status"] == "measured"
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w == pytest.approx(POWER_W)
    assert_publication_unlocked(pod)


@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
def test_hook_bounds_persistent_publication_failures(tmp_path, monkeypatch, order, caplog):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, executors, failures = cell_dir / "raw" / "pod-0", [], []

    def replace(source, target):
        if Path(target).name == "rank.json" and list(pod.glob("trtllm-*/publish.lock")):
            failures.append(target)
            raise OSError(errno.ENOSPC, "injected persistent publication failure")
        return os.replace(source, target)

    proxy = OsProxy()
    proxy.replace = replace
    monkeypatch.setattr(observer, "os", proxy)
    result = run(pod, monkeypatch, count=18, order=order, executors=executors)
    assert result["power"] == observer.unavailable("window_below_minimum")
    assert len(failures) == 2 * observer.PUBLICATION_ATTEMPTS
    assert "injected persistent publication failure" in caplog.text
    for executor in executors:
        state = executor._aisim_trtllm_observer
        assert not state.published
        assert state.publication_failures == observer.PUBLICATION_ATTEMPTS
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w is None
    assert point.rank_wall_times[0][1] == pytest.approx(0.21)
    assert_publication_unlocked(pod)


@pytest.mark.parametrize("fault", ["diagnostic", "cleanup"])
@pytest.mark.parametrize("order", ["leader_first", "peer_first"])
def test_hook_keeps_a_committed_generation_after_io_failure(tmp_path, monkeypatch, fault, order, caplog):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, executors, switches, failures = cell_dir / "raw" / "pod-0", [], [], []

    def replace(source, target):
        if Path(target).name == "published.json" and fault == "diagnostic":
            failures.append(target)
            raise OSError(errno.ENOSPC, "injected diagnostic failure")
        if Path(target).name == "current" and list(pod.glob("trtllm-*/publish.lock")):
            switches.append(target)
        return os.replace(source, target)

    def rmtree(path, **kwargs):
        if fault == "cleanup" and list(pod.glob("trtllm-*/publish.lock")):
            failures.append(path)
            raise OSError(errno.ENOSPC, "injected cleanup failure")
        return shutil.rmtree(path, **kwargs)

    proxy = OsProxy()
    proxy.replace = replace
    monkeypatch.setattr(observer, "os", proxy)
    # Use a proxy so pytest's own temporary-directory cleanup stays intact.
    monkeypatch.setattr(observer, "shutil", SimpleNamespace(rmtree=rmtree))
    result = run(pod, monkeypatch, count=16, order=order, executors=executors)
    assert result["power"]["status"] == "measured"
    assert len(switches) == 1
    assert len(failures) == (observer.PUBLICATION_ATTEMPTS if fault == "diagnostic" else 1)
    assert f"injected {fault} failure" in caplog.text
    assert all(executor._aisim_trtllm_observer.published for executor in executors)
    assert bool(list(pod.glob("trtllm-*/published.json"))) == (fault != "diagnostic")
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w == pytest.approx(POWER_W)
    assert_publication_unlocked(pod)


@pytest.mark.parametrize("cleanup_failure", [False, True])
def test_peer_does_not_treat_publication_ownership_as_completion(tmp_path, monkeypatch, cleanup_failure):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, executors = cell_dir / "raw" / "pod-0", []
    # Finish both windows while retaining only the Pass-1 checkpoint.
    with monkeypatch.context() as deferred:
        deferred.setattr(observer.Observer, "try_publish", lambda self, **kwargs: None)
        run(pod, monkeypatch, count=14, shutdown=False, executors=executors)
    leader, peer = executors
    failures = []

    def replace(source, target):
        if Path(target).name == "rank.json":
            failures.append(target)
            # Re-enter the peer's completion hook while the leader owns the
            # lock. A failed owner must leave the peer free to publish later.
            assert peer._handle_responses() == ["response"]
            assert not peer._aisim_trtllm_observer.published
            raise OSError(errno.ENOSPC, "injected owner failure")
        return os.replace(source, target)

    unlink = Path.unlink

    def fail_lock_cleanup(path, *args, **kwargs):
        if path.name == "publish.lock":
            raise OSError(errno.ENOSPC, "injected lock cleanup failure")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as cleanup:
        if cleanup_failure:
            cleanup.setattr(Path, "unlink", fail_lock_cleanup)
        with monkeypatch.context() as fault:
            proxy = OsProxy()
            proxy.replace = replace
            fault.setattr(observer, "os", proxy)
            assert leader._handle_responses() == ["response"]
        assert len(failures) == observer.PUBLICATION_ATTEMPTS
        assert not leader._aisim_trtllm_observer.published
        if cleanup_failure:
            # A failed deletion after staging errors leaves the file behind.
            # Ownership must already have been released by closing its descriptor.
            (lock,) = pod.glob("trtllm-*/publish.lock")
            with pytest.raises(OSError, match="injected lock cleanup failure"):
                lock.unlink()
        assert_publication_unlocked(pod)
        assert peer._handle_responses() == ["response"]
        assert peer._aisim_trtllm_observer.published
    assert_publication_unlocked(pod)
    (point,) = collect(plan, cell, cell_dir).points
    assert point.power_w == pytest.approx(POWER_W)


@pytest.mark.parametrize("fault", range(6))
def test_interrupted_publication_keeps_a_valid_pair(tmp_path, monkeypatch, fault):
    """Kill the final publication at each filesystem step; a valid pair always remains."""
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    pod, executors = cell_dir / "raw" / "pod-0", []
    checkpoint = run(pod, monkeypatch, count=12, shutdown=False, executors=executors)
    assert checkpoint["power"] == observer.unavailable("window_below_minimum")
    leader = executors[0]._aisim_trtllm_observer
    steps = []

    def step(name, function):
        def call(*args, **kwargs):
            steps.append((name, Path(args[-1]).name))
            if len(steps) == fault + 1:
                raise Interrupted(name)
            return function(*args, **kwargs)

        return call

    proxy = OsProxy()
    proxy.replace, proxy.symlink = step("replace", os.replace), step("symlink", os.symlink)
    monkeypatch.setattr(observer, "os", proxy)
    monkeypatch.setattr(observer.shutil, "rmtree", step("rmtree", shutil.rmtree))
    final = observer.unavailable("rank_boundary_mismatch")
    try:
        leader.write_artifact({"sample": asdict(leader.sample), "steps": []}, final, leader.settings)
    except Interrupted:
        pass
    # Renaming the current link is the commit point; a fault past the last step never fires.
    commit = steps.index(("replace", "current")) if ("replace", "current") in steps else len(steps)
    committed = fault > commit or len(steps) <= fault
    (point,) = collect(plan, cell, cell_dir).points
    assert point.rank_wall_times[0][1] == pytest.approx(0.21)
    power = json.loads((pod / "benchmark.json").read_text())["results"][0]["fpms"][0]["power"]
    assert power == (final if committed else checkpoint["power"])
    if fault == 5:
        # Write rank file, write provenance, stage and rename the link, then clean up.
        assert [name for name, _ in steps] == ["replace", "replace", "symlink", "replace", "rmtree"]


@pytest.mark.parametrize(("window", "iterations"), [(None, 11), (2.5, 13)])
def test_power_window_sets_and_records_the_window(tmp_path, monkeypatch, window, iterations):
    extra = {} if window is None else {"power_window_s": window}
    result = run(tmp_path, monkeypatch, extra=extra)
    assert result["power"]["status"] == "measured"
    assert result["power"]["window_iterations"] == iterations
    config = json.loads((tmp_path / "benchmark.json").read_text())["config"]
    assert config == {"mode": "decode", "power_window_s": 2.0 if window is None else window}


def first_batch(tmp_path, monkeypatch, *, extra=None, settings=None, dist=(2, 1), attention_dp=False):
    class Executor(FakeExecutor):
        enable_attention_dp = attention_dp

    Executor.dist = SimpleNamespace(tp_size=dist[0], pp_size=dist[1])
    monkeypatch.setattr(observer, "device_uuid", lambda _: "GPU-0")
    monkeypatch.setattr(
        observer, "effective_settings", lambda _: {**observer.SETTINGS, "max_batch_size": 4, **(settings or {})}
    )
    session = {key: value for key, value in {**context(), **(extra or {})}.items() if value is not None}
    observer.install_hooks(Executor, session, tmp_path)
    executor = Executor(0)
    executor.iter_counter = 0
    return executor._prepare_and_schedule_batch()


@pytest.mark.parametrize("window", [float("nan"), float("inf"), 1.99])
def test_invalid_power_window_raises_at_the_first_batch(tmp_path, monkeypatch, window):
    with pytest.raises(ValueError, match="rank or window"):
        first_batch(tmp_path, monkeypatch, extra={"power_window_s": window})


@pytest.mark.parametrize(
    "digest", [None, "", "c" * 63, "c" * 65, "C" * 64, "sha256:" + "c" * 64, "sha512:" + "c" * 64, 7]
)
def test_container_digest_must_be_bare_lowercase_hex(tmp_path, monkeypatch, digest):
    # None removes the field from the context.
    with pytest.raises(ValueError, match="container_sha256"):
        first_batch(tmp_path, monkeypatch, extra={"container_sha256": digest})


@pytest.mark.parametrize("key", ["run_id", "grid_digest"])
@pytest.mark.parametrize("value", [None, "", 7])
def test_attempt_identity_is_required_at_the_first_batch(tmp_path, monkeypatch, key, value):
    with pytest.raises(ValueError, match=key):
        first_batch(tmp_path, monkeypatch, extra={key: value})


@pytest.mark.parametrize("tolerance", [0, 128])
def test_decode_kv_tolerance_accepts_its_bounds(tmp_path, monkeypatch, tolerance):
    assert first_batch(tmp_path, monkeypatch, extra={"decode_kv_tolerance": tolerance}) == ("batch", None)


@pytest.mark.parametrize("tolerance", [129, -1, 2.0, True])
def test_decode_kv_tolerance_rejects_other_values(tmp_path, monkeypatch, tolerance):
    with pytest.raises(ValueError, match="decode KV tolerance"):
        first_batch(tmp_path, monkeypatch, extra={"decode_kv_tolerance": tolerance})


def test_off_target_decode_coordinate_is_recorded(tmp_path, monkeypatch):
    plan, cell, cell_dir = _trtllm_fixture(tmp_path)
    # The first contiguous decode step reads 32,768 KV tokens, 32 below the target.
    extra = {"decode_total_kv_read_tokens": 32800, "decode_kv_tolerance": 128}
    run(cell_dir / "raw" / "pod-0", monkeypatch, extra=extra)
    (point,) = collect(plan, cell, cell_dir).points
    assert point.point["total_kv_read_tokens"] == 32768
    assert point.power_w == pytest.approx(POWER_W)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"dist": (4, 1)}, "TP2/DP1"),
        ({"dist": (2, 2)}, "TP2/DP1"),
        ({"attention_dp": True}, "TP2/DP1"),
        ({"settings": {"max_batch_size": 3}}, "max_batch_size"),
        ({"settings": {"max_batch_size": "4"}}, "max_batch_size"),
        ({"settings": {"enable_block_reuse": True}}, "pinned serving setting enable_block_reuse"),
    ],
)
def test_serving_topology_and_batch_gates(tmp_path, monkeypatch, options, message):
    with pytest.raises(ValueError, match=message):
        first_batch(tmp_path, monkeypatch, **options)


@pytest.mark.parametrize(
    ("walls", "repeats"),
    [
        ([1.0] * 10, 10),
        ([1.0] * 5 + [1.1] * 5, 10),
        ([1.0] * 5 + [0.89] * 5, 10),
        ([1.0] * 9, 9),
        ([1.0] * 9, 10),
        ([1.0] * 9 + [float("nan")], 10),
    ],
)
def test_observer_matches_collector_latency_gate(walls, repeats):
    assert observer.latency_gate(walls, repeats) == _decode_latency_gate(walls, repeats)


def test_collector_loader_accepts_the_pinned_manifest():
    root = Path(sitecustomize.__file__).parent
    bundle = load_instrumentation(root / "manifest.json", "1.3.0rc29", framework="trtllm")
    assert bundle.files == {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("sitecustomize.py", "observer.py", "runtime-source-sha256.json")
    }
    assert (
        bundle.sha256
        == hashlib.sha256(observer.canonical({"manifest": bundle.manifest, "files": bundle.files}).encode()).hexdigest()
    )


@pytest.mark.parametrize(
    ("change", "version"),
    [
        ({"runtime": {"framework": "trtllm", "version": "1.3.0rc30", "source_revision": "v1.3.0rc30"}}, None),
        ({"runtime": {"framework": "vllm", "version": "1.3.0rc29", "source_revision": "v1.3.0rc29"}}, None),
        ({"files": ["sitecustomize.py", "observer.py"]}, None),
        ({"worker_class": "x"}, None),
        ({}, "1.3.0rc30"),
    ],
)
def test_collector_loader_rejects_an_invalid_pinned_manifest(tmp_path, change, version):
    root = Path(sitecustomize.__file__).parent
    for name in ("sitecustomize.py", "observer.py", "runtime-source-sha256.json"):
        (tmp_path / name).write_bytes((root / name).read_bytes())
    manifest = {**json.loads((root / "manifest.json").read_text()), **change}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    # A manifest declaring another framework fails the loader's framework check first.
    with pytest.raises(ValueError, match="invalid pinned TRT-LLM FPM observer manifest|declares framework 'vllm'"):
        load_instrumentation(tmp_path / "manifest.json", version, framework="trtllm")


def test_source_hash_mismatch_fails_before_executor_runs(tmp_path, monkeypatch):
    manifest_path = Path(sitecustomize.__file__).parent / "manifest.json"
    bound = load_instrumentation(manifest_path, "1.3.0rc29", framework="trtllm").sha256
    source = tmp_path / "py_executor.py"
    source.write_text("raise AssertionError('executor ran before verification')")
    monkeypatch.setattr(sitecustomize.importlib.metadata, "version", lambda _: "1.3.0rc29")
    with pytest.raises(RuntimeError, match="pinned executor source mismatch"):
        sitecustomize._verify({"bundle_sha256": bound}, manifest_path, source)


def load_executor(tmp_path, monkeypatch, verify):
    """Run the bundle's import loader on a stub executor; return the import receipt."""
    root = Path(sitecustomize.__file__).parent
    source = tmp_path / "py_executor.py"
    source.write_text(
        "class PyExecutor:\n"
        "    def _prepare_and_schedule_batch(self): pass\n"
        "    def _collect_scheduled_batch_stats(self, stats): return stats\n"
        "    def _handle_responses(self): pass\n"
        "    def shutdown(self): pass\n"
    )
    monkeypatch.setattr(sitecustomize, "_verify", verify)
    session = {**context(), "attempt_id": "attempt", "configuration": "tp2"}
    (tmp_path / "context.json").write_text(json.dumps(session))
    monkeypatch.setenv("AISIMULATE_RUNTIME_CONTEXT", str(tmp_path / "context.json"))
    monkeypatch.setenv("AISIMULATE_RUNTIME_INSTRUMENTATION", str(root / "manifest.json"))
    monkeypatch.setenv("AISIMULATE_RUNTIME_OBSERVATION_DIR", str(tmp_path / "out"))
    monkeypatch.delitem(sys.modules, "_aisim_trtllm_fpm_observer", raising=False)
    module = ModuleType(sitecustomize._TARGET)
    module.__spec__ = SimpleNamespace(origin=str(source))
    try:
        sitecustomize._ExecutorLoader().exec_module(module)
    finally:
        receipts = list((tmp_path / "out").glob("runtime-instrumentation-imports-*.json"))
        assert len(receipts) == 1
    return json.loads(receipts[0].read_text()), module


def test_import_receipt_is_not_the_collector_binding(tmp_path, monkeypatch):
    files = load_instrumentation(Path(sitecustomize.__file__).parent / "manifest.json", framework="trtllm").files
    receipt, module = load_executor(
        tmp_path, monkeypatch, lambda context, manifest, path: (path.read_bytes(), files, "e" * 64)
    )
    assert receipt["status"] == "verified"
    assert module.PyExecutor._prepare_and_schedule_batch.__name__ == "schedule_hook"
    assert receipt["schema_version"] == sitecustomize.RECEIPT_SCHEMA
    assert receipt["imports"][sitecustomize._TARGET]["sha256"] == "e" * 64
    collector_binding = {
        "schema_version": "aisimulate-runtime-instrumentation-imports/v1",
        "loader_sha256": receipt["loader_sha256"],
    }
    with pytest.raises(ValueError, match="instrumentation import schema_version mismatch"):
        _validate_import_binding({"instrumentation_binding": receipt}, collector_binding, None)


def test_failed_verification_writes_a_failed_receipt_and_raises(tmp_path, monkeypatch):
    def verify(context, manifest, path):
        raise RuntimeError("TRT-LLM pinned executor source mismatch: expected a, got b")

    with pytest.raises(RuntimeError, match="pinned executor source mismatch"):
        load_executor(tmp_path, monkeypatch, verify)
    (path,) = (tmp_path / "out").glob("runtime-instrumentation-imports-*.json")
    receipt = json.loads(path.read_text())
    assert receipt["status"] == "failed"
    assert receipt["error"] == "RuntimeError: TRT-LLM pinned executor source mismatch: expected a, got b"
    assert receipt["schema_version"] == sitecustomize.RECEIPT_SCHEMA
    assert receipt["imports"] == {}
    assert "_aisim_trtllm_fpm_observer" not in sys.modules


def test_missing_executor_source_raises_import_error(monkeypatch):
    monkeypatch.setattr(sitecustomize.importlib.machinery.PathFinder, "find_spec", lambda *args: None)
    finder = sitecustomize._ExecutorFinder()
    assert finder.find_spec("json") is None
    with pytest.raises(ImportError, match="executor source is missing"):
        finder.find_spec(sitecustomize._TARGET)
