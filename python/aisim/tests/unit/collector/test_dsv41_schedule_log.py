# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The per-step scheduler log of the vLLM V4.1 native runner.

The log is observation only: it must not change an engine argument, the runner environment, the recorded
events or the timed intervals, and it explains the requests the aggregation excludes for their step count.
"""

import ast
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from collector.vllm import collect_dsv41_module as collector
from collector.vllm import dsv41_aggregate as aggregate
from collector.vllm import dsv41_native_runner as runner

pytestmark = pytest.mark.unit

RUNNER = Path(runner.__file__)


def _scheduled(*requests, new=()):
    """A scheduler output: requests = (id, tokens)."""
    return SimpleNamespace(
        num_scheduled_tokens=dict(requests),
        scheduled_new_reqs=[SimpleNamespace(req_id=rid) for rid in new],
        total_num_scheduled_tokens=sum(n for _, n in requests),
    )


class _Event:
    def __init__(self, counter):
        counter.append(1)

    def record(self):
        pass

    def elapsed_time(self, other):
        return 1.0


def _recorder(created):
    recorder = object.__new__(runner.ComponentRecorder)
    recorder.torch = SimpleNamespace(cuda=SimpleNamespace(Event=lambda enable_timing=True: _Event(created)))
    recorder.active, recorder.forward, recorder.events, recorder.schedule = True, -1, [], []
    recorder.manifest = {
        "phases": {
            p: [{"component": "linear", "geometry": "g", "layer": 1, "name": "n"}] for p in ("context", "generation")
        }
    }
    recorder.selected = {p: {("linear", "g"): 1} for p in ("context", "generation")}
    return recorder


def _install(monkeypatch, recorder, worker):
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tensor_model_parallel_rank = lambda: 0
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setattr(runner, "ComponentRecorder", lambda model, manifest: recorder)
    runner.install_recorder(worker, "{}")


def test_a_step_is_logged_with_the_token_count_of_each_request():
    recorder = _recorder([])
    recorder.note_schedule(_scheduled(("a", 512), ("b", 512), new=("a", "b")))
    recorder.note_schedule(_scheduled(("a", 1), ("b", 1)))
    recorder.note_schedule(_scheduled(("a", 64)))
    recorder.note_schedule(_scheduled())  # a step with nothing scheduled is not an engine step
    steps = recorder.drain_schedule()
    assert [s["tokens"] for s in steps] == [1024, 2, 64]
    assert [[kind for _, _, kind in s["requests"]] for s in steps] == [["prefill"] * 2, ["decode"] * 2, ["continue"]]
    assert recorder.drain_schedule() == []


def test_logging_changes_no_engine_argument(monkeypatch):
    seen = []
    fake = types.ModuleType("vllm")
    fake.LLM = lambda **kwargs: seen.append(kwargs)
    monkeypatch.setitem(sys.modules, "vllm", fake)

    def options(no_schedule_log):
        return SimpleNamespace(
            model_path="m", tp_size=4, lengths=[3, 1024], prefixes=[0, 1024], batches=[1, 2], decode_steps=2,
            no_schedule_log=no_schedule_log,
        )  # fmt: skip

    flags = {"kv_cache_dtype": "fp8", "block_size": 256, "attention_config": {}, "engram_config": {}}
    runner.build_engine(options(False), flags, True)
    runner.build_engine(options(True), flags, True)
    assert seen[0] == seen[1] and seen[0]
    # no engine argument is derived from the logging switch anywhere in the runner
    tree = ast.parse(RUNNER.read_text())
    build = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "build_engine")
    assert "no_schedule_log" not in ast.unparse(build)


def test_logging_changes_neither_the_runner_environment_nor_its_command():
    for profile in ("full", "decoder_bounded"):
        env = collector.runner_environment(profile)
        added = set(env) - set(os.environ)
        assert added <= {"VLLM_ALLOW_INSECURE_SERIALIZATION", "PYTHONPATH", "VLLM_USE_V2_MODEL_RUNNER"}
        assert ("VLLM_USE_V2_MODEL_RUNNER" in added) == (
            profile == "decoder_bounded" and "VLLM_USE_V2_MODEL_RUNNER" not in os.environ
        )
    command = collector.runner_command(
        Path("m.json"),
        Path("o"),
        4,
        {"query_lengths": [3], "prefix_lengths": [0], "batch_sizes": [1], "decode_steps": 2},
        checkpoint="c",
        runtime_digest="d",
        prompt_file="p",
        sm_version=90,
    )
    assert "--no-schedule-log" not in command  # the log is on in every collection


def test_the_wrapper_is_outside_the_measured_region(monkeypatch):
    created = []
    recorder = _recorder(created)
    calls = []
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(get_model=lambda: object()),
        execute_model=lambda scheduler_output: calls.append(scheduler_output) or "output",
    )
    _install(monkeypatch, recorder, worker)
    # events and the forward counter with the log off (inactive recorder) and on, around the same timed calls
    outputs = []
    for active in (False, True):
        recorder.active, recorder.forward, recorder.events = active, -1, []
        scheduler_output = _scheduled(("a", 8), new=("a",))
        outputs.append(worker.execute_model(scheduler_output))
        assert calls[-1] is scheduler_output  # the engine's own call receives the same object
        before = len(created)
        recorder.forward += 1
        recorder.timed(1, "linear", "w", lambda: None, (), {})
        assert len(created) - before == (2 if active else 0)  # the timed interval is exactly start/end events
    assert outputs == ["output", "output"]
    assert [s["tokens"] for s in recorder.drain_schedule()] == [8]  # only the active call was logged
    # the logging path creates no CUDA event, synchronizes nothing and touches no timing state
    function = next(n for n in ast.walk(ast.parse(RUNNER.read_text())) if getattr(n, "name", "") == "note_schedule")
    names = {n.id for n in ast.walk(function) if isinstance(n, ast.Name)} | {
        n.attr for n in ast.walk(function) if isinstance(n, ast.Attribute)
    }
    assert not names & {"torch", "cuda", "synchronize", "events", "forward", "Event", "record", "elapsed_time"}
    created.clear()
    recorder.note_schedule(_scheduled(("a", 1)))
    assert created == []


def _write_schedule(directory: Path, requests: dict) -> list[Path]:
    path = directory / "schedule-rank-0.jsonl"
    path.write_text(
        "".join(
            json.dumps({"sample": s, "invocation": i, "tp_rank": 0, "forwards": f}) + "\n"
            for (s, i), f in requests.items()
        )
    )
    return [path]


def _step(*requests):
    return {
        "tokens": sum(n for _, n, _ in requests),
        "requests": [[rid, n, kind] for rid, n, kind in requests],
    }


CLEAN = [
    _step(("a", 512, "prefill"), ("b", 512, "prefill")),
    _step(("a", 1, "decode"), ("b", 1, "decode")),
    _step(("a", 1, "decode"), ("b", 1, "decode")),
]
STAGGER = [
    _step(("a", 512, "prefill")),
    _step(("a", 1, "decode"), ("b", 512, "prefill")),
    _step(("a", 1, "decode"), ("b", 1, "decode")),
    _step(("b", 1, "decode")),
]


def test_a_late_arriving_request_is_diagnosed_as_an_arrival_stagger(tmp_path):
    paths = _write_schedule(tmp_path, {(1, 3): STAGGER, (1, 4): CLEAN})
    (item,) = aggregate.diagnose_excluded_requests(paths, {(1, 3)}, 2)
    assert item["diagnosis"] == aggregate.DIAGNOSIS_STAGGER
    assert item["steps"] == 4 and item["first_step_of_each_request"] == [0, 1]
    assert item["tokens_per_step"] == [512, 513, 2, 1] and item["requests_per_step"] == [1, 2, 2, 1]


def test_other_causes_are_told_apart_from_a_stagger(tmp_path):
    again = [*CLEAN, _step(("a", 512, "prefill"))]
    chunked = [
        _step(("a", 256, "prefill"), ("b", 256, "prefill")),
        _step(("a", 256, "continue"), ("b", 256, "continue")),
        *CLEAN[1:],
    ]
    extra = [*CLEAN, _step(("a", 1, "decode"), ("b", 1, "decode"))]
    paths = _write_schedule(tmp_path, {(1, 1): again, (1, 2): chunked, (1, 3): extra})
    found = {
        i["invocation"]: i["diagnosis"]
        for i in aggregate.diagnose_excluded_requests(paths, {(1, 1), (1, 2), (1, 3), (1, 9)}, 2)
    }
    assert found == {
        1: aggregate.DIAGNOSIS_REPREFILL,
        2: aggregate.DIAGNOSIS_CHUNKED,
        3: aggregate.DIAGNOSIS_OTHER,
        9: aggregate.DIAGNOSIS_NO_LOG,
    }


def test_a_stagger_the_attention_records_did_not_flag_is_reported(tmp_path):
    paths = _write_schedule(tmp_path, {(1, 3): STAGGER})
    out = aggregate.diagnose_excluded_requests(paths, set(), 2)
    assert out == [{"schedule_only": [{"sample": 1, "invocation": 3}]}]


def test_aggregation_json_carries_the_diagnosis(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "aggregate_helpers", Path(__file__).with_name("test_dsv41_vllm_aggregate.py")
    )
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    _attention_rows, _write = helpers._attention_rows, helpers._write
    rows = _attention_rows(1, 2) + _attention_rows(2, 2) + _attention_rows(3, 4)
    paths = _write(tmp_path, rows)
    schedule = _write_schedule(tmp_path, {(1, 1): CLEAN, (1, 2): CLEAN, (1, 3): STAGGER})
    accounting: dict = {}
    aggregate.aggregate_rank_records(paths, 4, accounting, 2, schedule)
    assert accounting["schedule_log"] == "present"
    assert [i["diagnosis"] for i in accounting["stagger"]] == [aggregate.DIAGNOSIS_STAGGER]
    json.dumps(accounting)  # aggregation.json is written from this dict
    legacy: dict = {}
    aggregate.aggregate_rank_records(paths, 4, legacy, 2)  # records from before the log existed
    assert legacy["schedule_log"] == "absent"
    assert [i["diagnosis"] for i in legacy["stagger"]] == [aggregate.DIAGNOSIS_NO_LOG]
