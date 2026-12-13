# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runner's worker-side calls keep their state in spawned worker processes.

vLLM runs ``collective_rpc`` callables in spawned workers. The runner is started with ``-m``, so its functions
are pickled by value, each with its own copy of the module globals: a recorder kept in a module global by one
call does not exist in the next one. The test ships every call the way the engine does (cloudpickle, by value,
one blob per call) to a process started with the spawn method, in the order ``run`` issues them.
"""

import multiprocessing
import types
from pathlib import Path

import pytest

cloudpickle = pytest.importorskip("cloudpickle")

pytestmark = pytest.mark.unit

RUNNER = Path(__file__).resolve().parents[3] / "collector" / "vllm" / "dsv41_native_runner.py"

CHILD = """
import sys, types, cloudpickle
from types import SimpleNamespace
distributed = types.ModuleType("vllm.distributed")
distributed.get_tensor_model_parallel_rank = lambda: 3
sys.modules["vllm"] = types.ModuleType("vllm")
sys.modules["vllm.distributed"] = distributed
worker = SimpleNamespace(
    model_runner=SimpleNamespace(get_model=lambda: object()), execute_model=lambda scheduler_output: "ran"
)
while True:
    message = conn.recv()
    if message is None:
        break
    blob, args = message
    try:
        conn.send(("ok", cloudpickle.loads(blob)(worker, *args)))
    except BaseException as error:
        conn.send(("error", type(error).__name__ + ": " + str(error)))
"""


class _FakeRecorder:
    """Stands in for ComponentRecorder, which needs the real model; only its worker-side lifetime matters."""

    def __init__(self, model, manifest):
        self.history = []
        self._active = False
        self.forward = -1
        self.schedule = []

    @property
    def active(self):
        return self._active

    @active.setter
    def active(self, value):
        self._active = value
        self.history.append(value)

    def drain(self, batch, query, prefix):
        return list(self.history)

    def drain_schedule(self):
        schedule, self.schedule = self.schedule, []
        return schedule


def _runner_module(runner: Path = RUNNER):
    module = types.ModuleType("dsv41_runner_by_value")  # not importable by name: cloudpickle ships it by value
    module.__file__ = str(runner)
    exec(compile(runner.read_text(), str(runner), "exec"), module.__dict__)
    module.ComponentRecorder = _FakeRecorder
    return module


def _call(connection, function, *args):
    connection.send((cloudpickle.dumps(function), args))
    status, value = connection.recv()
    return status, value


# Every collective_rpc target the runner ships, with the argument sets `run` uses, in the order it issues
# them: install once, then per sample set_recording(True), set_recording(False), drain_rows.
SEQUENCE = [
    ("install_recorder", ("{}",)),
    ("set_recording", (True,)),
    ("set_recording", (False,)),
    ("drain_rows", (1, 8, 0)),
]
CASES = ["install_recorder", "set_recording_on", "set_recording_off", "drain_rows"]


def run_case(runner: Path, case: int) -> tuple[str, object]:
    """Run SEQUENCE up to and including step ``case`` in a fresh spawned worker; return that step's own answer
    (an earlier failing step does not stop the later ones, so each RPC is judged on its own)."""
    module = _runner_module(runner)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=exec, args=(CHILD, {"conn": child}))
    process.start()
    try:
        answer = ("error", "no step ran")
        for name, args in SEQUENCE[: case + 1]:
            answer = _call(parent, getattr(module, name), *args)
        return answer
    finally:
        parent.send(None)
        process.join(timeout=30)
        if process.is_alive():
            process.kill()


@pytest.mark.parametrize("case", range(len(CASES)), ids=CASES)
def test_each_worker_rpc_works_in_a_spawned_worker(case):
    status, value = run_case(RUNNER, case)
    assert status == "ok", value
    if CASES[case] == "install_recorder":
        assert value == 3
    if CASES[case] == "drain_rows":
        assert value["tp_rank"] == 3 and value["rows"] == [True, False]


def test_a_second_sample_sees_the_same_recorder():
    module = _runner_module(RUNNER)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=exec, args=(CHILD, {"conn": child}))
    process.start()
    try:
        for name, args in SEQUENCE + SEQUENCE[1:]:
            status, value = _call(parent, getattr(module, name), *args)
            assert status == "ok", value
        assert value["rows"] == [True, False, True, False]
    finally:
        parent.send(None)
        process.join(timeout=30)
        if process.is_alive():
            process.kill()


def test_the_sequence_covers_every_collective_rpc_the_runner_issues():
    import ast

    tree = ast.parse(RUNNER.read_text())
    shipped = {
        node.args[0].id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "collective_rpc"
        and isinstance(node.args[0], ast.Name)
    }
    assert shipped == {name for name, _ in SEQUENCE}
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "collective_rpc"
        and not isinstance(node.args[0], ast.Name)
        for node in ast.walk(tree)
    ), "a collective_rpc call ships something other than a named function; add it to SEQUENCE"
