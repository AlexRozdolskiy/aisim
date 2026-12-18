# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shlex
import time

import psutil
import pytest

from scripts.readme import check_readme_commands as harness
from scripts.readme.check_readme_commands import ROOT, assert_outputs, read_blocks, run_shell


def test_every_readme_command_is_registered():
    manifest = json.loads((ROOT / "scripts/readme/readme_commands.json").read_text())
    readme = (ROOT / "README.md").read_text()
    assert len(read_blocks(readme, manifest)) == len(manifest)
    with pytest.raises(ValueError, match="needs a readme-check"):
        read_blocks(readme + "\n```bash\nunregistered\n```\n", manifest)
    with pytest.raises(ValueError, match="Manifest drift"):
        read_blocks(readme, {**manifest, "stale": {}})


@pytest.mark.parametrize(("explicit_systems_root", "prefetch_returncode"), [(False, 0), (False, 1), (True, 1)])
def test_dynamo_prefetch_runs_in_installed_environment(
    monkeypatch, tmp_path, explicit_systems_root, prefetch_returncode
):
    workspace = tmp_path / "workspace"
    output = tmp_path / "results"
    manifest = {
        "dynamo-install": {"profiles": ["dynamo"], "needs": [], "timeout": 1800},
        "dynamo-predict": {"profiles": ["dynamo"], "needs": ["dynamo-install"], "timeout": 180},
    }
    commands = {"dynamo-install": "install", "dynamo-predict": "predict"}
    calls = []
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    if explicit_systems_root:
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path / "systems"))

    def run(command, cwd, env, log, timeout):
        calls.append((command, log.name, timeout))
        assert cwd == workspace
        assert env["PATH"].split(os.pathsep)[0] == str(workspace / ".venv/bin")
        return (prefetch_returncode if log.name == "dynamo-prefetch.log" else 0), False

    monkeypatch.setattr(harness.venv, "create", lambda *args, **kwargs: None)
    monkeypatch.setattr(harness, "run_shell", run)
    report = harness.run_profile("dynamo", workspace, output, commands, manifest)

    assert calls[0] == ("install", "dynamo-install.log", 1800)
    statuses = [row["status"] for row in report["checks"]]
    if explicit_systems_root:
        assert calls[1:] == [("predict", "dynamo-predict.log", 180)]
        assert statuses == ["passed", "passed"]
        return

    assert calls[1][1:] == ("dynamo-prefetch.log", 1800)
    assert shlex.split(calls[1][0]) == ["python3", "-I", str(ROOT / "scripts/performance/prefetch_op_latency.py")]
    if prefetch_returncode:
        assert len(calls) == 2
        assert statuses == ["failed", "blocked"]
    else:
        assert calls[2:] == [("predict", "dynamo-predict.log", 180)]
        assert statuses == ["passed", "passed"]


def test_no_requests_is_failure_even_with_valid_json(tmp_path):
    (tmp_path / "prediction.json").write_text('{"completed_requests": 0}')
    with pytest.raises(ValueError, match="no requests"):
        assert_outputs({"prediction": "prediction.json"}, tmp_path, tmp_path / "log")


def test_unresolved_recommendation_is_failure(tmp_path):
    (tmp_path / "0001.yaml").write_text("engine:\n  backend:\n    choices: [vllm, sglang]\n")
    with pytest.raises(ValueError, match="Unresolved"):
        assert_outputs({"recommendations": "."}, tmp_path, tmp_path / "log")


def test_nonzero_and_timeout_are_distinct(tmp_path):
    assert run_shell("exit 7", tmp_path, dict(os.environ), tmp_path / "failed", 10) == (
        7,
        False,
    )
    code, timeout = run_shell("sleep 20", tmp_path, dict(os.environ), tmp_path / "timeout", 0.3)
    assert timeout and code != 0


def test_timeout_kills_workers_in_new_sessions(tmp_path):
    command = (
        "python3 -c 'import subprocess,time; "
        'p=subprocess.Popen(["sleep","60"], start_new_session=True); '
        'open("pid","w").write(str(p.pid)); time.sleep(60)' + "'"
    )
    _, timeout = run_shell(command, tmp_path, dict(os.environ), tmp_path / "log", 1)
    assert timeout
    pid = int((tmp_path / "pid").read_text())
    deadline = time.monotonic() + 3
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
            break
        time.sleep(0.1)
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def test_request_capture_must_match_override(tmp_path):
    (tmp_path / "requests.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="incomplete"):
        assert_outputs({"requests": "requests.jsonl", "completed_requests": 4}, tmp_path, tmp_path / "log")


@pytest.mark.parametrize("actual", [2, 1, None])
def test_prediction_tensor_override_metric(tmp_path, actual):
    # ReplayReport serializes this metric in crates/core/src/replay/report.rs.
    summary = {"completed_requests": 100}
    if actual is not None:
        summary["decode_gpus_per_worker"] = actual
    (tmp_path / "prediction.json").write_text(json.dumps({"summary": summary}))
    entry = {"prediction": "prediction.json", "metrics": {"decode_gpus_per_worker": 2}}
    if actual == 2:
        assert_outputs(entry, tmp_path, tmp_path / "log")
    else:
        with pytest.raises(ValueError, match="Unexpected decode_gpus_per_worker"):
            assert_outputs(entry, tmp_path, tmp_path / "log")
