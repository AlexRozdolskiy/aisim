# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A run that starts from a saved autotune cache fails fast, with a clear error, if the engine tunes anyway."""

import os
import subprocess
import sys
import time

import pytest

from collector.vllm import collect_dsv41_module as collector
from collector.vllm import dsv41_native_runner as runner

pytestmark = pytest.mark.unit


def _command(script: str) -> list[str]:
    return [sys.executable, "-u", "-c", script]


def test_the_ready_line_is_the_one_the_runner_prints():
    assert collector.ENGINE_READY_LOG == runner.ENGINE_READY_LOG


def test_tuning_that_never_finishes_is_stopped_with_an_autotune_miss_error(tmp_path):
    pidfile = tmp_path / "pid"
    script = (
        f"import os,time;open({str(pidfile)!r},'w').write(str(os.getpid()));"
        "print('[AutoTuner]: Tuning flashinfer::mxfp8_gemm: 0/21',flush=True);time.sleep(120)"
    )
    began = time.monotonic()
    with pytest.raises(collector.AutotuneMiss, match="autotune miss"):
        collector.run_native_runner(_command(script), dict(os.environ), tmp_path / "native.log", 1.0, poll=0.05)
    assert time.monotonic() - began < 30
    pid = int(pidfile.read_text())
    with pytest.raises(OSError):  # the runner is gone: signal 0 finds no such process
        os.kill(pid, 0)
    assert "Tuning flashinfer::mxfp8_gemm" in (tmp_path / "native.log").read_text()


def test_tuning_that_ends_in_time_is_not_a_miss(tmp_path):
    script = (
        "import time;print('Running FlashInfer autotune with 4096 tokens',flush=True);time.sleep(0.3);"
        "print('dsv41: engine ready',flush=True);time.sleep(1.5)"
    )
    collector.run_native_runner(_command(script), dict(os.environ), tmp_path / "native.log", 1.0, poll=0.05)


def test_a_run_without_tuning_passes_and_a_failed_runner_still_raises(tmp_path):
    collector.run_native_runner(
        _command("print('dsv41: engine ready')"), dict(os.environ), tmp_path / "a.log", 1.0, poll=0.05
    )
    with pytest.raises(subprocess.CalledProcessError):
        collector.run_native_runner(
            _command("import sys;sys.exit(3)"), dict(os.environ), tmp_path / "b.log", 1.0, poll=0.05
        )


def test_without_a_limit_the_runner_is_waited_for_exactly_as_before(tmp_path, monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(collector.subprocess, "run", fake_run)
    collector.run_native_runner(["x"], {"A": "1"}, tmp_path / "native.log", None)
    assert seen["check"] is True and seen["stderr"] == subprocess.STDOUT and seen["env"] == {"A": "1"}


def test_the_limit_comes_from_the_environment_and_the_default_is_off():
    assert collector.AUTOTUNE_MISS_LIMIT_ENV == "AISIM_DSV41_AUTOTUNE_MISS_LIMIT_SEC"
    assert "AISIM_DSV41_AUTOTUNE_MISS_LIMIT_SEC" not in os.environ
