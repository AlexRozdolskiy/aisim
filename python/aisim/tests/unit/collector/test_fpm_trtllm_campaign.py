# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from collector.fpm_forward.cli import _parser
from collector.fpm_forward.config import FPMCollectionOptions
from collector.fpm_forward.runtime_instrumentation import canonical_json, freeze_instrumentation, load_instrumentation
from collector.fpm_forward.trtllm_plan import BUNDLED_MANIFEST, IMAGE_SHA256, MODEL, POINTS, SYSTEM, build_plan
from collector.fpm_forward.trtllm_runner import (
    _cell_context,
    _validate_clock,
    publish_campaign,
    query_published_profile,
)

from . import test_fpm_trtllm_observer as simulated

pytestmark = pytest.mark.unit


def _plan():
    options = replace(
        FPMCollectionOptions.from_args(_parser().parse_args(["--fpm-max-gpus", "2"])),
        measure_power=True,
        benchmark_points_json=canonical_json({"schema_version": 1, **{key: [point] for key, point in POINTS.items()}}),
        benchmark_points_sha256="grid",
    )
    return build_plan(
        MODEL, SYSTEM, options, load_instrumentation(BUNDLED_MANIFEST, framework="trtllm"), "revision", IMAGE_SHA256
    )


def test_frozen_trtllm_plan_binds_observer_and_points(tmp_path):
    plan = _plan()
    frozen = freeze_instrumentation(plan.runtime_instrumentation, tmp_path / "bundle")
    assert frozen.sha256 == plan.to_dict()["bundle_sha256"]
    assert [cell.workload_kind for cell in plan.cells] == ["prefill", "decode"]
    with pytest.raises(ValueError, match="explicit points"):
        build_plan(MODEL, SYSTEM, replace(plan.options, benchmark_points_json=None), frozen, "revision", IMAGE_SHA256)


@pytest.mark.parametrize(
    ("baseline_power", "mode", "shifted_reads"),
    [
        (200.5, "shutdown", ()),
        (None, "shutdown", ()),
        (200.5, "short", ()),
        (200.5, "timeout", ()),
        (200.5, "closing_wait", ()),
        (200.5, "shutdown", ("energy_start", "energy_end")),
        (200.5, "shutdown", ("energy_end",)),
    ],
)
def test_observed_campaign_publishes_both_points(tmp_path, monkeypatch, baseline_power, mode, shifted_reads):
    """Drive both observer ranks through the boundary handshake, then publish from their pods."""
    from collector.fpm_forward.runtime.trtllm import observer

    plan = _plan()
    arms = []
    receipt = {
        "gpu_uuids": ["GPU-0", "GPU-1"],
        "mean_w_per_gpu": 200.5,
        "serving_frames_s": 100,
        "drive_finished_s": 5.0,
    }
    for cell in plan.cells:
        with monkeypatch.context() as patch:
            out = tmp_path / cell.workload_kind
            raw = out / "raw" / "node-0"
            ctx = _cell_context(plan, cell, cell.cell_id, "1")
            patch.setattr(simulated, "context", lambda _: ctx)
            options = {"count": 16}
            if mode == "short":
                options = {"count": 6, "shutdown": False}
            elif mode == "closing_wait":
                # Rank 0 reaches the final boundary 60 ms before rank 1.
                options["stamps"] = {(1, 13, "complete"): 3.81}
            elif mode == "timeout":
                # Rank 1 never reports the closing completion; rank 0 gives up at the bound.
                write_json = observer.write_json

                def drop(path, value, write_json=write_json):
                    if path.name.startswith("boundary-") and path.name.endswith("-rank1.json"):
                        return None
                    return write_json(path, value)

                patch.setattr(observer, "write_json", drop)
                patch.setattr(observer, "BOUNDARY_WAIT_S", 0.05)
                options["advance"] = True
            fpm = simulated.run(raw, patch, phase=cell.workload_kind, read_cost=0.005, **options)
            if mode == "closing_wait":
                assert fpm["power"]["status"] == "measured"
            arms.append((cell, cell.cell_id, out, receipt | {"mean_w_per_gpu": baseline_power}, receipt))
            # The pod's pair is a pair of fixed relative links through the committed generation.
            for name in ("benchmark.json", "collector-provenance.json"):
                assert (raw / name).is_symlink()
                assert not Path(os.readlink(raw / name)).is_absolute()
            if mode == "short":
                assert not any(raw.glob("trtllm-*/published.json"))
                continue
            if mode == "timeout":
                continue
            (leader_path,) = raw.glob("trtllm-*/rank-0.json")
            leader = json.loads(leader_path.read_text())
            for read in shifted_reads:
                for bound in ("before_s", "after_s"):
                    leader[read][bound] += 30
            if shifted_reads:
                leader_path.write_text(json.dumps(leader))
            reason, clock = _validate_clock(raw, {"GPU-0", "GPU-1"}, drive_finished_s=receipt["drive_finished_s"])
            if shifted_reads:
                assert reason == "ambiguous_energy_boundaries"
                assert clock["boundary_displacement_s"] == pytest.approx(30.005)
            elif mode == "closing_wait":
                assert reason == "ambiguous_energy_boundaries"
                assert clock["closing_wait_s"] == pytest.approx(0.06)
                assert clock["idle_budget_used"] == pytest.approx(0.07 / 0.04730)
            else:
                assert reason is None
                assert clock["boundary_displacement_s"] == pytest.approx(0.005)
                assert clock["common_energy_window_s"] == pytest.approx(2.305)
                assert clock["nvml_read_s"] == pytest.approx(0.01)
                # Both ranks reach the closing completion together, so only the reads use the budget.
                assert clock["closing_wait_s"] == 0
                assert clock["idle_budget_used"] == pytest.approx(0.01 / 0.04610)

    parquet, rows, summary = publish_campaign(plan, arms, tmp_path / "systems")
    assert parquet.is_file()
    assert {row["workload_kind"] for row in rows} == {"prefill", "decode"}
    assert all(row["latency_ms"] == pytest.approx(210) for row in rows)
    measured = mode == "shutdown" and baseline_power is not None and not shifted_reads
    expected = pytest.approx(simulated.POWER_W) if measured else None
    reasons = {entry["power_unavailable_reason"] for entry in summary.values()}
    if shifted_reads or mode == "closing_wait":
        assert reasons == {"ambiguous_energy_boundaries"}
    elif mode == "short":
        # The observer's own reason reaches acceptance.json when the collector reports no power.
        assert reasons == {"window_below_minimum"}
    elif mode == "timeout":
        assert reasons == {"rank_boundary_timeout"}
    elif baseline_power is None:
        assert reasons == {"matched_power_unavailable"}
    else:
        assert reasons == {None}
    assert all(row["power_w"] == expected for row in rows)
    # Publication read each pod through its links and left them intact.
    for cell in plan.cells:
        raw = tmp_path / cell.workload_kind / "raw" / "node-0"
        assert all(
            (raw / name).is_symlink() and (raw / name).is_file()
            for name in ("benchmark.json", "collector-provenance.json")
        )
    assert all(entry["serving_rate_change_pct"] == 0 for entry in summary.values())
    # Use the compiled profile query on the same schema-8 file just published.
    query = query_published_profile(plan, parquet, rows)
    assert all(point["power_w"] == expected for point in query.values())


ANCHOR = 5


def _rank(rank, anchor, completions, outside=0.0, **extra):
    """A rank record anchored at iteration ANCHOR with one window step per completion."""
    steps = [
        {"iteration": ANCHOR + index, "completed_s": stamp, "outside_s": outside}
        for index, stamp in enumerate(completions, 1)
    ]
    return {"rank": rank, "anchor": {"iteration": ANCHOR, "completed_s": anchor}, "steps": steps, **extra}


def _clock_files(tmp_path, *, leader=None, peer=None, start=(1.0, 1.001), end=(3.21, 3.211), handshake=None):
    """Write the observer's session for a 10-step 0.22 s window with a 1 ms NVML read at each end.

    Besides both rank records, this writes the handshake files the observer
    leaves: closing.json and, per boundary, rank 1's completion and rank 0's
    read status. ``handshake`` replaces (or, with None, removes) any of them.
    """
    scope = tmp_path / "trtllm-scope"
    scope.mkdir()
    energy = {"GPU-0": 1, "GPU-1": 2}
    reads = [{"before_s": before, "after_s": after, "energy_mj": energy} for before, after in (start, end)]
    records = (
        _rank(0, 1.0, [1.0 + 0.22 * i for i in range(1, 11)], outside=0.002)
        | {"energy_start": reads[0], "energy_end": reads[1]}
        | (leader or {}),
        _rank(1, 1.0, [1.0 + 0.22 * i for i in range(1, 11)], outside=0.002) | (peer or {}),
    )
    for index, record in enumerate(records):
        (scope / f"rank-{index}.json").write_text(json.dumps(record))
    closing = records[0]["steps"][-1]["iteration"]
    files = {"closing.json": {"iteration": closing}}
    for iteration, completion in ((ANCHOR, records[1]["anchor"]), (closing, records[1]["steps"][-1])):
        files[f"boundary-{iteration}-rank1.json"] = {"completed_s": completion["completed_s"]}
        files[f"boundary-{iteration}-read.json"] = {"status": "read"}
    for name, content in (files | (handshake or {})).items():
        if content is not None:
            (scope / name).write_text(json.dumps(content))
    return tmp_path


def test_direct_rank_records_pass_the_clock_check(tmp_path):
    reason, details = _validate_clock(_clock_files(tmp_path), {"GPU-0", "GPU-1"}, drive_finished_s=10.0)
    assert reason is None
    assert details["nvml_read_s"] == pytest.approx(0.002)
    assert details["closing_wait_s"] == pytest.approx(0.01)
    assert details["common_energy_window_s"] == pytest.approx(2.209)
    assert details["idle_budget_used"] == pytest.approx(0.012 / 0.04418)


def _window(outside=0.01):
    """Both ranks anchored at 1.0 with 10 steps of 0.22 s; the last completes at 3.2."""
    return {
        "leader": _rank(0, 1.0, [1.0 + 0.22 * i for i in range(1, 11)], outside=outside),
        "peer": _rank(1, 1.0, [1.0 + 0.22 * i for i in range(1, 11)], outside=outside),
    }


def test_closing_wait_shares_the_read_budget(tmp_path):
    # 32 ms of reads and a 30 ms closing wait each fit in the 44 ms budget, but not together.
    root = _clock_files(tmp_path, **_window(outside=0.02), start=(1.0, 1.016), end=(3.23, 3.246))
    reason, details = _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=10.0)
    budget = 0.02 * details["common_energy_window_s"]
    assert details["nvml_read_s"] == pytest.approx(0.032) and details["nvml_read_s"] < budget
    assert details["closing_wait_s"] == pytest.approx(0.030) and details["closing_wait_s"] < budget
    assert details["idle_budget_used"] > 1
    assert reason == "ambiguous_energy_boundaries"


@pytest.mark.parametrize(
    ("leader_completion", "peer_completion", "expected_wait", "expected_reason"),
    [
        (3.18, 3.20, 0.03, None),
        (3.14, 3.20, 0.07, "ambiguous_energy_boundaries"),
        (3.20, 3.14, 0.01, None),
    ],
    ids=["leader_first_within_budget", "leader_first_over_budget", "peer_first"],
)
def test_asymmetric_closing_wait_uses_rank_zero_completion(
    tmp_path, leader_completion, peer_completion, expected_wait, expected_reason
):
    # The closing read starts at 3.210 s; rank 0 is idle from its own completion,
    # including any time spent waiting for rank 1's completion file.
    completions = [1.0 + 0.22 * i for i in range(1, 10)]
    root = _clock_files(
        tmp_path,
        leader=_rank(0, 1.0, [*completions, leader_completion], outside=0.002),
        peer=_rank(1, 1.0, [*completions, peer_completion], outside=0.002),
    )
    reason, details = _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=10.0)
    # Two 1 ms reads share the 44.18 ms budget with rank 0's full closing wait.
    assert details["nvml_read_s"] == pytest.approx(0.002)
    assert details["closing_wait_s"] == pytest.approx(expected_wait)
    assert details["common_energy_window_s"] == pytest.approx(2.209)
    assert details["idle_budget_used"] == pytest.approx((0.002 + expected_wait) / 0.04418)
    assert reason == expected_reason


@pytest.mark.parametrize(
    ("read_s", "expected_reason"),
    [(0.0125, None), (0.02, "ambiguous_energy_boundaries")],
)
def test_power_read_overhead_uses_two_percent_tolerance(tmp_path, read_s, expected_reason):
    # Accept overhead between 1% and 2%; reject overhead between 2% and 3%.
    root = _clock_files(tmp_path, **_window(outside=0.03), start=(1.0, 1.0 + read_s), end=(3.21, 3.21 + read_s))
    reason, details = _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=10.0)
    fraction = (details["nvml_read_s"] + details["closing_wait_s"]) / details["common_energy_window_s"]
    assert 0.01 < fraction < 0.03
    assert (fraction <= 0.02) == (expected_reason is None)
    assert reason == expected_reason
    assert details["idle_budget_used"] == pytest.approx(fraction / 0.02)


def test_long_closing_wait_is_ambiguous(tmp_path):
    root = _clock_files(tmp_path, **_window(), start=(1.0, 1.001), end=(3.3, 3.301))
    reason, details = _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=10.0)
    assert details["nvml_read_s"] == pytest.approx(0.002)
    assert details["closing_wait_s"] == pytest.approx(0.1)
    assert reason == "ambiguous_energy_boundaries"


@pytest.mark.parametrize(
    "peer",
    [
        # Rank 1 completes its anchor 0.5 s after the opening read returns.
        _rank(1, 1.5, [1.0 + 0.22 * i for i in range(1, 11)], outside=0.002),
        # Rank 1 completes the final window step 0.8 s after the closing read returns.
        _rank(1, 1.0, [*(1.0 + 0.22 * i for i in range(1, 10)), 4.0], outside=0.002),
        # Rank 1 schedules the first window step before the opening read returns.
        _rank(1, 1.0, [1.0 + 0.22 * i for i in range(1, 11)], outside=0.0005),
    ],
    ids=["late_anchor", "late_closing", "early_schedule"],
)
def test_peer_boundary_violations_are_ambiguous(tmp_path, peer):
    reason, details = _validate_clock(_clock_files(tmp_path, peer=peer), {"GPU-0", "GPU-1"}, drive_finished_s=10.0)
    assert reason == "ambiguous_energy_boundaries"
    assert details is not None


def test_rank_records_must_be_ranks_zero_and_one(tmp_path):
    root = _clock_files(tmp_path, peer={"rank": 0})
    assert _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=10.0) == ("rank_boundary_mismatch", None)


def test_peer_steps_past_the_closing_boundary_are_a_mismatch(tmp_path):
    # Rank 1 finishes at the announced closing boundary, so it never records an extra step.
    peer = _rank(1, 1.0, [1.0 + 0.22 * i for i in range(1, 12)], outside=0.002)
    root = _clock_files(tmp_path, peer=peer)
    assert _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=10.0) == ("rank_boundary_mismatch", None)


@pytest.mark.parametrize(
    ("handshake", "reason"),
    [
        ({f"boundary-{ANCHOR}-read.json": {"status": "abandoned"}}, "rank_boundary_timeout"),
        ({f"boundary-{ANCHOR + 10}-read.json": {"status": "abandoned"}}, "rank_boundary_timeout"),
        ({f"boundary-{ANCHOR}-read.json": None}, "rank_boundary_mismatch"),
        ({f"boundary-{ANCHOR + 10}-rank1.json": None}, "rank_boundary_mismatch"),
        ({f"boundary-{ANCHOR}-rank1.json": {"completed_s": 0.9}}, "rank_boundary_mismatch"),
        ({"closing.json": {"iteration": ANCHOR + 11}}, "rank_boundary_mismatch"),
        ({"closing.json": None}, "rank_boundary_mismatch"),
    ],
    ids=[
        "abandoned_opening",
        "abandoned_closing",
        "missing_opening_read",
        "missing_closing_peer",
        "peer_completion_differs",
        "other_closing",
        "missing_closing",
    ],
)
def test_power_requires_both_boundaries_read_after_the_handshake(tmp_path, handshake, reason):
    root = _clock_files(tmp_path, handshake=handshake)
    assert _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=10.0) == (reason, None)


def test_rank_zero_nvml_stall_is_bounded(tmp_path):
    # A 1 s opening read still precedes rank 0's next schedule, so only its duration exposes the stall.
    leader = _rank(0, 1.0, [2.0 + 0.22 * i for i in range(1, 11)], outside=1.002)
    peer = _rank(1, 1.0, [2.0 + 0.22 * i for i in range(1, 11)], outside=1.002)
    root = _clock_files(tmp_path, leader=leader, peer=peer, start=(1.0, 2.0), end=(4.21, 4.211))
    reason, details = _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=10.0)
    assert reason == "ambiguous_energy_boundaries"
    assert details["nvml_read_s"] == pytest.approx(1.001)


def test_closing_read_is_bounded_by_the_drive(tmp_path):
    root = _clock_files(tmp_path)
    assert _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=10.0)[0] is None
    assert _validate_clock(root, {"GPU-0", "GPU-1"}, drive_finished_s=3.2)[0] == "ambiguous_energy_boundaries"
    assert _validate_clock(root, {"GPU-0", "GPU-1"})[0] == "ambiguous_energy_boundaries"


class _FakeProcess:
    def __init__(self, command, pid):
        self.command, self.pid, self.code = command, pid, None

    def poll(self):
        return self.code


def _fake_arm(tmp_path, monkeypatch, *, publishes, diagnostic):
    """Run _run_arm with stub processes; return the receipt and the ordered events."""
    from contextlib import contextmanager

    from collector.fpm_forward import trtllm_runner

    events = []
    processes = []
    executors = []
    raw = tmp_path / "arm" / "raw" / "node-0"
    publication = raw / ".aisim-published" / "current" / "publication.json"

    @contextmanager
    def process(command, log, environment):
        handle = _FakeProcess(command, 100 + len(processes))
        processes.append(handle)
        if command[0] == "srun":
            gpus = command[command.index("--gpus") + 1]
            with open(gpus, "w") as sink:
                json.dump({"uuids": ["GPU-0", "GPU-1"]}, sink)
            request = Path(command[command.index("--shutdown-request") + 1])

            def poll():
                if handle.code is None and request.is_file():
                    events.append(("shutdown", trtllm_runner.time.monotonic()))
                    if publishes:
                        # Run the actual observer hooks after traffic has ended.
                        for executor in reversed(executors):
                            executor.shutdown()
                    handle.code = 0
                return handle.code

            handle.poll = poll
        try:
            yield handle
        finally:
            events.append(("teardown", command[0]))

    @contextmanager
    def counter(uuids):
        yield lambda: {}

    def drive(url, model, phase):
        simulated.run(raw, monkeypatch, count=6, shutdown=False, phase=phase, executors=executors)
        assert (raw / "benchmark.json").is_file()
        assert not publication.exists()
        events.append(("drive", trtllm_runner.time.monotonic()))
        return [{"submitted_s": 0.0, "last_s": 1.0, "frames": 10}]

    from collector.fpm_forward.runtime.trtllm import observer

    write_json = observer.write_json

    def write(path, payload):
        if path.name != "published.json" or diagnostic:
            return write_json(path, payload)
        raise OSError("diagnostic marker unavailable")

    monkeypatch.setattr(observer, "write_json", write)
    monkeypatch.setenv("SLURM_JOB_ID", "646")
    monkeypatch.setattr(trtllm_runner, "_process", process)
    monkeypatch.setattr(trtllm_runner, "_wait", lambda *args, **kwargs: "model")
    monkeypatch.setattr(trtllm_runner, "_completion", lambda *args: None)
    monkeypatch.setattr(trtllm_runner, "_energy_counter", counter)
    monkeypatch.setattr(trtllm_runner, "_drive", drive)
    monkeypatch.setattr(trtllm_runner.os, "killpg", lambda *args: pytest.fail("signalled srun before engine exit"))
    plan = _plan()
    (tmp_path / "arm").mkdir()
    receipt = trtllm_runner._run_arm(
        plan,
        plan.cells[1],
        "attempt",
        tmp_path / "arm",
        bundle=tmp_path,
        snapshot=tmp_path,
        image="image",
        bindings=tmp_path,
        sidecar_python=tmp_path / "python",
        enabled=True,
    )
    assert publication.is_file() is publishes
    for executor in executors:
        assert ("shutdown" in executor.hooks) is publishes
    power = json.loads((raw / "benchmark.json").read_text())["results"][0]["fpms"][0]["power"]
    assert power["status"] == "unavailable"
    assert power["unavailable_reason"] == "window_below_minimum"
    return receipt, events


@pytest.mark.parametrize(("publishes", "diagnostic"), [(True, True), (True, False), (False, False)])
def test_arm_stops_the_engine_before_waiting_for_publication(tmp_path, monkeypatch, publishes, diagnostic):
    receipt, events = _fake_arm(tmp_path, monkeypatch, publishes=publishes, diagnostic=diagnostic)
    names = [name for name, _ in events]
    # Request engine shutdown before the ExitStack tears down any Slurm process.
    assert names == ["drive", "shutdown", "teardown", "teardown", "teardown"]
    drive_s, shutdown_s = events[0][1], events[1][1]
    assert drive_s <= receipt["drive_finished_s"] <= shutdown_s
    assert receipt["observer_published"] is publishes
    saved = json.loads((tmp_path / "arm" / "raw" / "node-0" / "throughput-energy.json").read_text())
    assert saved["drive_finished_s"] == receipt["drive_finished_s"]
    assert "arm_finished_s" not in saved


def test_container_launcher_delivers_graceful_shutdown_to_server_only(tmp_path):
    """Exercise real process signals, with an engine and worker standing in for TRT-LLM/MPI."""
    import sys

    from collector.fpm_forward import trtllm_runner

    server = tmp_path / "server.py"
    server.write_text(
        """import json, signal, subprocess, sys, time
from pathlib import Path
root = Path(sys.argv[1])
worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
def shutdown(signum, frame):
    # A group signal would also terminate the worker before executor shutdown.
    time.sleep(0.1)
    worker_alive = worker.poll() is None
    worker.terminate()
    worker.wait(timeout=5)
    publication = root / '.aisim-published/current/publication.json'
    publication.parent.mkdir(parents=True)
    publication.write_text(json.dumps({'worker_alive_at_shutdown': worker_alive}))
    time.sleep(0.75)  # Publication can precede completion of engine teardown.
    (root / 'shutdown-hook-ran').touch()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, shutdown)
(root / 'latency-checkpoint').touch()
while True:
    signal.pause()
"""
    )
    wrapper = """import sys
from pathlib import Path
from collector.fpm_forward.trtllm_serve import _serve
root = Path(sys.argv[2])
raise SystemExit(_serve([sys.executable, sys.argv[1], str(root)], root / 'shutdown-request'))
"""
    publication = tmp_path / ".aisim-published/current/publication.json"
    with trtllm_runner._process(
        [sys.executable, "-c", wrapper, str(server), str(tmp_path)], tmp_path / "engine.log", os.environ
    ) as engine:
        trtllm_runner._wait(lambda: (tmp_path / "latency-checkpoint").is_file(), (engine,), "test server", timeout=10)
        assert not publication.exists()
        assert trtllm_runner._stop_engine(engine, tmp_path / "shutdown-request", publication.is_file, timeout=10)
        assert engine.poll() == 0
    assert (tmp_path / "shutdown-hook-ran").is_file()
    assert json.loads(publication.read_text()) == {"worker_alive_at_shutdown": True}


def test_shutdown_timeout_retains_forced_slurm_cleanup(tmp_path, monkeypatch):
    import signal
    import subprocess
    from types import SimpleNamespace

    from collector.fpm_forward import trtllm_runner

    events = []

    class StuckEngine(_FakeProcess):
        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired(self.command, timeout)
            self.code = -signal.SIGKILL
            return self.code

    engine = StuckEngine(["srun"], 123)
    monkeypatch.setattr(trtllm_runner.subprocess, "Popen", lambda *args, **kwargs: engine)
    monkeypatch.setattr(trtllm_runner.os, "killpg", lambda pid, sig: events.append((pid, sig)))
    stamps = iter((0, 1))
    monkeypatch.setattr(trtllm_runner, "time", SimpleNamespace(monotonic=lambda: next(stamps)))
    request = tmp_path / "shutdown-request"
    with trtllm_runner._process(["srun"], tmp_path / "engine.log", os.environ) as process:
        assert not trtllm_runner._stop_engine(process, request, lambda: False, timeout=1)
        assert request.is_file()
        assert not events  # No Slurm signal until the graceful wait expires.
    assert events == [(123, signal.SIGTERM), (123, signal.SIGKILL)]


def test_container_launcher_preserves_server_exit_status(tmp_path):
    import sys

    from collector.fpm_forward.trtllm_serve import _serve

    assert _serve([sys.executable, "-c", "raise SystemExit(7)"], tmp_path / "shutdown-request") == 7
    assert not (tmp_path / "shutdown-request").exists()


def _points_file(tmp_path, *, decode=None):
    payload = {"schema_version": 1, "prefill": [POINTS["prefill"]], "decode": [decode or POINTS["decode"]]}
    path = tmp_path / "points.json"
    path.write_text(json.dumps(payload))
    return path


def _plan_args(tmp_path, *extra, decode=None):
    points = _points_file(tmp_path, decode=decode)
    return [
        "--backend",
        "trtllm",
        "--gpu",
        SYSTEM,
        "--model-path",
        MODEL,
        "--fpm-max-gpus",
        "2",
        "--fpm-benchmark-points-file",
        str(points),
        "--plan-only",
        *extra,
    ]


def _build(tmp_path, *extra, decode=None):
    args = _parser().parse_args(_plan_args(tmp_path, *extra, decode=decode))
    options = FPMCollectionOptions.from_args(args)
    return build_plan(
        MODEL, SYSTEM, options, load_instrumentation(BUNDLED_MANIFEST, framework="trtllm"), "revision", IMAGE_SHA256
    )


def test_decode_point_may_omit_zero_prefill_tokens(tmp_path):
    decode = {key: value for key, value in POINTS["decode"].items() if key != "total_prefill_tokens"}
    plan = _build(tmp_path, decode=decode)
    assert [cell.workload_kind for cell in plan.cells] == ["prefill", "decode"]
    # The launch identity uses the normalized point, so both spellings plan the same cells.
    assert plan.sha256 == _build(tmp_path).sha256


@pytest.mark.parametrize(
    ("extra", "flags"),
    [
        (["--fpm-tp-sizes", "1"], ["--fpm-tp-sizes"]),
        (["--fpm-dp-sizes", "2"], ["--fpm-dp-sizes"]),
        (["--fpm-gpu-counts", "1"], ["--fpm-gpu-counts"]),
        (["--fpm-weight-quantizations", "fp16"], ["--fpm-weight-quantizations"]),
        (["--fpm-kv-cache-dtypes", "fp8"], ["--fpm-kv-cache-dtypes"]),
        (["--fpm-worker-type", "aggregated", "--fpm-cudagraph-mode", "FULL"], ["--fpm-cudagraph-mode"]),
        (["--fpm-warmup-iterations", "3"], ["--fpm-warmup-iterations"]),
        (["--fpm-decoder-replay"], ["--fpm-decoder-replay"]),
        (["--fpm-max-model-len", "4096"], ["--fpm-max-model-len"]),
        (
            ["--fpm-tp-sizes", "1", "--fpm-dp-sizes", "2", "--fpm-kv-cache-dtypes", "fp8"],
            ["--fpm-dp-sizes", "--fpm-kv-cache-dtypes", "--fpm-tp-sizes"],
        ),
    ],
)
def test_pinned_fpm_options_reject_overrides(tmp_path, extra, flags):
    with pytest.raises(ValueError, match="TRT-LLM FPM pins these options") as raised:
        _build(tmp_path, *extra)
    named = str(raised.value).split("remove ", 1)[1].split(", ")
    assert sorted(named) == sorted(flags)


@pytest.mark.parametrize("worker", ["prefill", "decode"])
def test_disaggregated_worker_type_is_rejected(tmp_path, worker):
    with pytest.raises(ValueError, match="--fpm-worker-type aggregated"):
        _build(tmp_path, "--fpm-worker-type", worker)


def test_aggregated_worker_type_is_accepted(tmp_path):
    assert len(_build(tmp_path, "--fpm-worker-type", "aggregated").cells) == 2


def test_cli_plan_only_prints_the_pinned_plan(tmp_path, capsys):
    from collector.fpm_forward import cli

    assert cli.main(_plan_args(tmp_path)) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["schema_name"] == "aisim_trtllm_fpm_plan"
    assert plan["container_sha256"] == IMAGE_SHA256
    assert [cell["workload_kind"] for cell in plan["cells"]] == ["prefill", "decode"]
    assert {cell["topology"]["tp"] for cell in plan["cells"]} == {2}


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            ["--fpm-tp-sizes", "1", "--fpm-weight-quantizations", "fp16"],
            "does not use --fpm-tp-sizes, --fpm-weight-quantizations",
        ),
        (["--sm", "90"], "does not use --sm"),
        (["--fpm-orchestrator", "grove"], "does not use --fpm-orchestrator"),
        (["--fpm-backend-version", "1.2.0"], "supports only v1.3.0rc29"),
        # Each value equals the normalized default, but the pilot fixes Slurm, one warmup and TP2.
        (["--fpm-executor", "kubernetes"], "does not use --fpm-executor"),
        (["--fpm-warmup-iterations", "5"], "does not use --fpm-warmup-iterations"),
        (["--fpm-gpu-counts", "1", "2"], "does not use --fpm-gpu-counts"),
        (["--checkpoint-dir", ".collector_checkpoint"], "does not use --checkpoint-dir"),
    ],
)
def test_cli_rejects_unsupported_trtllm_options(tmp_path, capsys, extra, message):
    from collector.fpm_forward import cli

    with pytest.raises(SystemExit) as raised:
        cli.main(_plan_args(tmp_path, *extra))
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


# Explicit flags the pilot honors; every other supplied --fpm-* flag is an error.
_HONORED_FPM_FLAGS = {
    "--fpm-max-gpus": ["2"],
    "--fpm-benchmark-points-file": None,
    "--fpm-measure-power": [],
    "--fpm-worker-type": ["aggregated"],
    "--fpm-backend-version": ["1.3.0rc29"],
    "--fpm-runtime-backend-version": ["1.3.0rc29"],
    "--fpm-trtllm-model-snapshot": None,
    "--fpm-trtllm-bindings": None,
    "--fpm-trtllm-sidecar-python": None,
    "--fpm-artifact-root": None,
    "--fpm-database-root": None,
}


def _fpm_actions():
    for action in _parser()._actions:
        flag = action.option_strings[0] if action.option_strings else ""
        if flag.startswith("--fpm-") and flag not in _HONORED_FPM_FLAGS:
            yield pytest.param(action, id=flag)


@pytest.mark.parametrize("action", list(_fpm_actions()))
def test_cli_rejects_every_other_supplied_fpm_flag(tmp_path, capsys, action):
    from collector.fpm_forward import cli

    flag = action.option_strings[0]
    if action.nargs == 0:
        values = []
    elif action.choices:
        values = [list(action.choices)[-1]]
    elif action.type is None:
        values = ["value"]
    else:
        values = ["0.5" if "fraction" in action.type.__name__ else "2"]
    with pytest.raises(SystemExit) as raised:
        cli.main(_plan_args(tmp_path, flag, *values))
    assert raised.value.code == 2
    assert f"does not use {flag}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--fpm-max-gpus", "2"],
        ["--fpm-measure-power"],
        ["--fpm-worker-type", "aggregated"],
        ["--fpm-backend-version", "1.3.0rc29", "--fpm-runtime-backend-version", "1.3.0rc29"],
    ],
)
def test_cli_accepts_flags_the_pilot_honors(tmp_path, capsys, extra):
    from collector.fpm_forward import cli

    assert cli.main(_plan_args(tmp_path, *extra)) == 0
    assert json.loads(capsys.readouterr().out)["schema_name"] == "aisim_trtllm_fpm_plan"


def test_scontrol_failure_is_an_input_error(monkeypatch):
    from collector.fpm_forward import trtllm_runner

    def fail(*args, **kwargs):
        raise trtllm_runner.subprocess.CalledProcessError(1, args[0])

    monkeypatch.setenv("SLURM_JOB_ID", "646")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "pilot-[1")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setattr(trtllm_runner.subprocess, "check_output", fail)
    with pytest.raises(ValueError, match="scontrol could not expand SLURM_JOB_NODELIST"):
        trtllm_runner._require_allocation()


def test_bundled_observer_manifest_is_pinned(tmp_path):
    import shutil

    bundle = tmp_path / "bundle"
    shutil.copytree(BUNDLED_MANIFEST.parent, bundle, ignore=shutil.ignore_patterns("__pycache__"))
    pinned = load_instrumentation(BUNDLED_MANIFEST, framework="trtllm").sha256
    # The loader's default framework is vLLM; the TRT-LLM bundle must be asked for by name.
    with pytest.raises(ValueError, match="declares framework 'trtllm'; expected 'vllm'"):
        load_instrumentation(BUNDLED_MANIFEST)
    assert load_instrumentation(bundle / "manifest.json", "1.3.0rc29", framework="trtllm").sha256 == pinned
    with pytest.raises(ValueError, match="invalid pinned TRT-LLM FPM observer manifest"):
        load_instrumentation(bundle / "manifest.json", "1.3.0rc28", framework="trtllm")
    manifest = json.loads((bundle / "manifest.json").read_text())
    for changed in (
        {**manifest, "files": [*manifest["files"], "extra.py"]},
        {**manifest, "runtime": {**manifest["runtime"], "version": "1.3.0rc28"}},
        {**manifest, "worker_class": "PyExecutor"},
    ):
        (bundle / "manifest.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="invalid pinned TRT-LLM FPM observer manifest"):
            load_instrumentation(bundle / "manifest.json", framework="trtllm")


def test_serve_launcher_parses_the_engine_command():
    from collector.fpm_forward import trtllm_serve

    argv = [
        "--engine",
        "--snapshot",
        "/snap",
        "--port",
        "9000",
        "--gpus",
        "/g.json",
        "--options",
        "/o.json",
        "--shutdown-request",
        "/stop",
    ]
    args = trtllm_serve._parser().parse_args(argv)
    assert (args.engine, args.snapshot, args.port, args.gpus, args.options) == (
        True,
        "/snap",
        9000,
        "/g.json",
        "/o.json",
    )
    assert args.shutdown_request == Path("/stop")
    for missing in ("--engine", "--snapshot", "--port", "--gpus", "--options", "--shutdown-request"):
        index = argv.index(missing)
        reduced = argv[:index] + argv[index + (1 if missing == "--engine" else 2) :]
        with pytest.raises(SystemExit):
            trtllm_serve._parser().parse_args(reduced)
    with pytest.raises(SystemExit):
        trtllm_serve._parser().parse_args([*argv[:5], "nine", *argv[6:]])


def test_serve_supervisor_starts_safe_path_child_without_loading_cuda(monkeypatch):
    from collector.fpm_forward import trtllm_serve

    def serve(command, request):
        assert command[1:4] == ["-P", trtllm_serve.__file__, "--engine"]
        child = trtllm_serve._parser().parse_args(command[3:])
        assert (child.snapshot, child.port, child.gpus, child.options) == ("/snap", 9000, "/g.json", "/o.json")
        assert child.shutdown_request == request == Path("/stop")
        return 7

    monkeypatch.setattr(trtllm_serve, "_serve", serve)
    monkeypatch.setattr(trtllm_serve, "_engine", lambda *args: pytest.fail("supervisor loaded the CUDA engine"))
    assert (
        trtllm_serve._main(
            [
                "--supervise",
                "--snapshot",
                "/snap",
                "--port",
                "9000",
                "--gpus",
                "/g.json",
                "--options",
                "/o.json",
                "--shutdown-request",
                "/stop",
            ]
        )
        == 7
    )


def _serve(tmp_path, monkeypatch, devices, version="1.3.0rc29"):
    import importlib.metadata
    from types import SimpleNamespace

    from collector.fpm_forward import trtllm_serve

    cuda = SimpleNamespace(device_count=lambda: len(devices), get_device_properties=lambda index: devices[index])
    monkeypatch.setitem(__import__("sys").modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: version)
    executed = []

    monkeypatch.setattr(trtllm_serve.os, "execv", lambda path, argv: executed.append(argv))
    args = trtllm_serve._parser().parse_args(
        [
            "--engine",
            "--snapshot",
            "/snap",
            "--port",
            "9000",
            "--gpus",
            str(tmp_path / "gpus.json"),
            "--options",
            "/o.json",
            "--shutdown-request",
            str(tmp_path / "stop"),
        ]
    )
    trtllm_serve._engine(args)
    return executed


def test_serve_launcher_execs_tp2_serve(tmp_path, monkeypatch):
    from types import SimpleNamespace

    devices = [SimpleNamespace(name="NVIDIA H200", uuid=uuid) for uuid in ("a", "GPU-b")]
    (argv,) = _serve(tmp_path, monkeypatch, devices)
    assert json.loads((tmp_path / "gpus.json").read_text())["uuids"] == ["GPU-a", "GPU-b"]
    assert argv[1:5] == ["-m", "tensorrt_llm.commands.serve", "/snap", "--grpc"]
    assert argv[argv.index("--tp_size") + 1] == "2"
    assert argv[argv.index("--port") + 1] == "9000"
    assert argv[-2:] == ["--extra_llm_api_options", "/o.json"]


@pytest.mark.parametrize(
    ("names", "version", "message"),
    [
        (["NVIDIA H200"], "1.3.0rc29", "exactly two visible H200"),
        (["NVIDIA H100", "NVIDIA H200"], "1.3.0rc29", "exactly two visible H200"),
        (["NVIDIA H200"] * 2, "1.3.0rc28", "requires TensorRT-LLM 1.3.0rc29"),
    ],
)
def test_serve_launcher_rejects_other_runtimes(tmp_path, monkeypatch, names, version, message):
    from types import SimpleNamespace

    devices = [SimpleNamespace(name=name, uuid=str(index)) for index, name in enumerate(names)]
    with pytest.raises(RuntimeError, match=message):
        _serve(tmp_path, monkeypatch, devices, version)


_QWEN3_8B_FP8_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 4096,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "torch_dtype": "bfloat16",
    "quantization_config": {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
    },
}


def _launch(tmp_path, monkeypatch, capsys, snapshot):
    """Run the full CLI up to the first arm; return the CLI error or "launched"."""
    from collector.fpm_forward import cli, trtllm_runner

    class Launched(Exception):
        pass

    def launched(*args, **kwargs):
        raise Launched

    monkeypatch.setattr(trtllm_runner, "_require_allocation", lambda: {"job_id": "646"})
    monkeypatch.setattr(trtllm_runner, "_run_arm", launched)
    bindings = tmp_path / "bindings"
    bindings.mkdir()
    (tmp_path / "python").write_text("")
    argv = [arg for arg in _plan_args(tmp_path) if arg != "--plan-only"]
    argv += [
        "--fpm-trtllm-model-snapshot",
        str(snapshot),
        "--fpm-trtllm-bindings",
        str(bindings),
        "--fpm-trtllm-sidecar-python",
        str(tmp_path / "python"),
        "--fpm-artifact-root",
        str(tmp_path / "artifacts"),
        "--fpm-database-root",
        str(tmp_path / "database"),
    ]
    try:
        cli.main(argv)
    except Launched:
        return "launched"
    except SystemExit:
        return capsys.readouterr().err
    raise AssertionError("the pilot neither launched nor failed")


def test_preflight_rejects_another_fp8_qwen3_checkpoint(tmp_path, monkeypatch, capsys):
    from collector.fpm_forward.trtllm_plan import MODEL_REVISION

    # A Qwen3-8B-FP8 checkpoint staged under the pinned 32B revision name.
    snapshot = tmp_path / f"Qwen3-32B-FP8@{MODEL_REVISION}"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps(_QWEN3_8B_FP8_CONFIG))
    (snapshot / "model.safetensors").write_bytes(b"\0" * 64)
    error = _launch(tmp_path, monkeypatch, capsys, snapshot)
    assert error != "launched"
    assert "config.json" in error


def _tiny_checkpoint(tmp_path):
    """Stage a two-file checkpoint and a manifest for it under the pinned identity."""
    import hashlib

    from collector.fpm_forward.trtllm_plan import MODEL_REVISION

    snapshot = tmp_path / f"Qwen3-32B-FP8@{MODEL_REVISION}"
    snapshot.mkdir()
    contents = {"config.json": b'{"model_type": "qwen3"}', "model-00001-of-00001.safetensors": b"weights" * 100}
    for name, data in contents.items():
        (snapshot / name).write_bytes(data)
    manifest = {
        "schema_version": 1,
        "model": MODEL,
        "revision": MODEL_REVISION,
        "documentation": ["README.md"],
        "files": {
            name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in contents.items()
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return snapshot, path


def test_verified_checkpoint_reaches_the_launch(tmp_path, monkeypatch, capsys):
    from collector.fpm_forward import trtllm_runner

    snapshot, manifest = _tiny_checkpoint(tmp_path)
    # Documentation and hidden download metadata are not part of the checkpoint.
    (snapshot / "README.md").write_text("notes")
    (snapshot / ".cache").mkdir()
    receipt = trtllm_runner.verify_snapshot(snapshot, manifest)
    assert receipt["model_files_verified"] == 2
    monkeypatch.setattr(trtllm_runner, "MODEL_MANIFEST", manifest)
    assert _launch(tmp_path, monkeypatch, capsys, snapshot) == "launched"
    allocation = json.loads((tmp_path / "artifacts" / "allocation.json").read_text())
    assert allocation["model_files_verified"] == 2


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda s: (s / "model-00001-of-00001.safetensors").write_bytes(b"WEIGHTS" * 100), "wrong sha256"),
        (lambda s: (s / "config.json").write_bytes(b'{"model_type": "qwen3", "x": 1}'), "wrong size"),
        (lambda s: (s / "model-00001-of-00001.safetensors").unlink(), "missing"),
        (lambda s: (s / "model-extra.safetensors").write_bytes(b""), "unexpected"),
        (lambda s: (s / "hf_quant_config.json").write_text("{}"), "unexpected"),
    ],
    ids=["weight_hash", "config_size", "missing_weight", "extra_weight", "extra_config"],
)
def test_staged_checkpoint_must_match_the_manifest(tmp_path, change, problem):
    from collector.fpm_forward.trtllm_runner import verify_snapshot

    snapshot, manifest = _tiny_checkpoint(tmp_path)
    change(snapshot)
    with pytest.raises(ValueError, match=f"is not {MODEL}@.*{problem}"):
        verify_snapshot(snapshot, manifest)


def test_checkpoint_manifest_must_name_the_pinned_revision(tmp_path):
    from collector.fpm_forward.trtllm_runner import verify_snapshot

    snapshot, manifest = _tiny_checkpoint(tmp_path)
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "revision": "0" * 40}))
    with pytest.raises(ValueError, match="manifest does not describe"):
        verify_snapshot(snapshot, manifest)


def test_checked_in_manifest_pins_the_32b_checkpoint():
    import re

    from collector.fpm_forward.trtllm_plan import MODEL_REVISION
    from collector.fpm_forward.trtllm_runner import MODEL_MANIFEST

    manifest = json.loads(MODEL_MANIFEST.read_text())
    assert (manifest["model"], manifest["revision"]) == (MODEL, MODEL_REVISION)
    assert MODEL_REVISION in manifest["source"]["tree_url"]
    files = manifest["files"]
    shards = [name for name in files if name.endswith(".safetensors")]
    assert shards == [f"model-{index:05d}-of-00007.safetensors" for index in range(1, 8)]
    # Qwen3-32B in FP8 is about 34 GB; Qwen3-8B-FP8 is under 10 GB.
    assert 34_000_000_000 < sum(files[name]["size"] for name in shards) < 35_000_000_000
    assert {"config.json", "model.safetensors.index.json", "tokenizer.json"} <= set(files)
    assert all(re.fullmatch("[0-9a-f]{64}", entry["sha256"]) for entry in files.values())


def test_shared_node_allocation_is_allowed(monkeypatch):
    from types import SimpleNamespace

    from collector.fpm_forward import trtllm_runner

    monkeypatch.setenv("SLURM_JOB_ID", "646")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "pilot-node")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setattr(trtllm_runner.socket, "gethostname", lambda: "pilot-node")
    monkeypatch.setattr(trtllm_runner.subprocess, "check_output", lambda *a, **kw: "pilot-node\n")
    monkeypatch.setattr(
        trtllm_runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="646\n647\n")
    )
    assert trtllm_runner._require_allocation() == {"job_id": "646", "node": "pilot-node", "other_jobs_at_start": 1}
