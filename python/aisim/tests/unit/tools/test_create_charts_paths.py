# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for tools/sanity_check/create_charts.py's perf-file-path aggregation
across the legacy (<system>/<backend>/<version>) and family-first
(<system>/<family>/<backend>/<version>) tree layouts.

One (backend, version) can legitimately split its perf files across several
family dirs (e.g. gemm files under <system>/gemm/<backend>/<version>/ and
attention files under <system>/attention/<backend>/<version>/). `_perf_file_paths`
must return the union of all of them rather than picking one winning directory.

Also covers main()'s changed-file parser: a 5-part (legacy-shaped) changed path
must validate its INCOMPLETE.txt marker against the exact legacy dir, never a
family dir of the same (backend, version).
"""

from __future__ import annotations

import errno
import importlib.util
import os
import shlex
import signal
import subprocess
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.private_configs import require_model_config

pytestmark = pytest.mark.unit

CREATE_CHARTS_PATH = Path(__file__).resolve().parents[3] / "tools" / "sanity_check" / "create_charts.py"


@pytest.fixture
def create_charts_module(monkeypatch, tmp_path):
    """Import create_charts.py without pulling in its real validate_database.ipynb
    dependency, which unconditionally loads a live perf database at import time
    (see tests/e2e/tools/test_sanity_check.py, which runs that import in a
    subprocess with a 300s timeout). Stub the two heavy notebook imports so the
    rest of the (otherwise lightweight) module loads normally; nothing under test
    here touches `validate_database`.
    """
    monkeypatch.setitem(sys.modules, "import_ipynb", types.ModuleType("import_ipynb"))
    monkeypatch.setitem(sys.modules, "validate_database", types.ModuleType("validate_database"))

    spec = importlib.util.spec_from_file_location("create_charts_under_test", CREATE_CHARTS_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_systems_data_root", lambda: str(tmp_path / "data"))
    return module


def _touch(root: Path, rel: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"stub")


def test_perf_file_paths_aggregates_split_family_dirs(create_charts_module, tmp_path):
    """gemm and attention perf files live under sibling family dirs for the same
    (backend, version); _perf_file_paths must return all three, not just whichever
    family dir happens to have the most files."""
    _touch(tmp_path, "h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _touch(tmp_path, "h200_sxm/attention/sglang/0.5.14/context_attention_perf.parquet")
    _touch(tmp_path, "h200_sxm/attention/sglang/0.5.14/generation_attention_perf.parquet")

    paths = create_charts_module._perf_file_paths(str(tmp_path), "h200_sxm", "sglang", "0.5.14")

    assert set(paths) == {
        "gemm_perf.parquet",
        "context_attention_perf.parquet",
        "generation_attention_perf.parquet",
    }
    assert paths["gemm_perf.parquet"] == tmp_path / "h200_sxm" / "gemm" / "sglang" / "0.5.14" / "gemm_perf.parquet"
    assert (
        paths["context_attention_perf.parquet"]
        == tmp_path / "h200_sxm" / "attention" / "sglang" / "0.5.14" / "context_attention_perf.parquet"
    )
    assert (
        paths["generation_attention_perf.parquet"]
        == tmp_path / "h200_sxm" / "attention" / "sglang" / "0.5.14" / "generation_attention_perf.parquet"
    )


def test_perf_file_paths_legacy_only_tree(create_charts_module, tmp_path):
    """A tree with no family dirs at all (pure legacy layout) still resolves."""
    _touch(tmp_path, "h200_sxm/sglang/0.5.12/gemm_perf.parquet")

    paths = create_charts_module._perf_file_paths(str(tmp_path), "h200_sxm", "sglang", "0.5.12")

    assert set(paths) == {"gemm_perf.parquet"}
    assert paths["gemm_perf.parquet"] == tmp_path / "h200_sxm" / "sglang" / "0.5.12" / "gemm_perf.parquet"


def test_perf_file_paths_prefers_legacy_on_duplicate(create_charts_module, tmp_path):
    """During the migration window the same basename may exist in both the legacy
    dir and a family dir; the legacy copy must win deterministically."""
    _touch(tmp_path, "h200_sxm/sglang/0.5.12/gemm_perf.parquet")
    _touch(tmp_path, "h200_sxm/gemm/sglang/0.5.12/gemm_perf.parquet")

    paths = create_charts_module._perf_file_paths(str(tmp_path), "h200_sxm", "sglang", "0.5.12")

    assert set(paths) == {"gemm_perf.parquet"}
    assert paths["gemm_perf.parquet"] == tmp_path / "h200_sxm" / "sglang" / "0.5.12" / "gemm_perf.parquet"


def test_should_run_cli_smoke_test_passes_on_split_tree(create_charts_module, tmp_path, monkeypatch):
    """should_run_cli_smoke_test must not falsely report required files missing
    when they legitimately live in sibling family dirs."""
    _touch(tmp_path, "h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet")
    _touch(tmp_path, "h200_sxm/attention/sglang/0.5.14/context_attention_perf.parquet")
    _touch(tmp_path, "h200_sxm/attention/sglang/0.5.14/generation_attention_perf.parquet")

    monkeypatch.setattr(create_charts_module, "_systems_data_root", lambda: str(tmp_path))

    run_smoke, reason = create_charts_module.should_run_cli_smoke_test("h200_sxm", "sglang", "0.5.14")

    assert run_smoke, reason


def test_cli_smoke_test_is_an_aisim_recommend_search_on_the_data_version(create_charts_module, monkeypatch):
    """The smoke test needs no `aiconfigurator` executable: it runs `python -m aisim recommend` on a
    configuration the recommend command accepts, which searches the default model within 16 GPUs
    on the system, backend and data version under test. The command's exit status is the verdict."""
    import yaml

    from aisim.config.cli import CoreRecommendationConfig

    runs = []

    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
        runs.append((cmd, yaml.safe_load(Path(cmd[cmd.index("--config") + 1]).read_text())))
        return real_popen([sys.executable, "-c", f"print('ranked'); raise SystemExit({len(runs) - 1})"], **kwargs)

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", fake_popen)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    previous_sigint = signal.getsignal(signal.SIGINT)
    cmd, ok, stdout, _stderr = create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.14")
    assert ok and stdout == "ranked\n"
    assert cmd[:4] == [sys.executable, "-m", "aisim", "recommend"]
    config = CoreRecommendationConfig.model_validate(runs[0][1])
    engine = config.engine
    assert (engine.model, engine.hardware, engine.backend, engine.backend_version) == (
        "Qwen/Qwen3-32B",
        "h200_sxm",
        "sglang",
        "0.5.14",
    )
    assert config.optimization.constraints.max_candidate_gpus == 16
    assert engine.systems_paths == [str(Path(create_charts_module._systems_data_root()).parent)]
    assert engine.estimation_mode == "op_level"
    assert engine.fallback_policy == "deny"
    assert runs[0][1] == create_charts_module.cli_smoke_config("h200_sxm", "sglang", "0.5.14")
    # no configuration selected: recommend exits non-zero and the smoke test fails
    assert create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.14")[1] is False
    assert signal.getsignal(signal.SIGTERM) == previous_sigterm
    assert signal.getsignal(signal.SIGINT) == previous_sigint


@pytest.mark.parametrize("relative_root", [False, True])
def test_cli_smoke_preserves_explicit_systems_root_in_temporary_yaml(
    create_charts_module, monkeypatch, tmp_path, relative_root
):
    """The YAML loader and child environment must use the root checked by preflight."""
    root = tmp_path / "staged-systems"
    for name in create_charts_module.CLI_SMOKE_REQUIRED_PERF_FILES:
        _touch(root, f"data/h200_sxm/sglang/0.5.21/{name}")
    monkeypatch.chdir(tmp_path)
    systems_root = root.name if relative_root else str(root)
    run_smoke, reason = create_charts_module.should_run_cli_smoke_test(
        "h200_sxm", "sglang", "0.5.21", systems_root=systems_root
    )
    assert run_smoke, reason

    real_popen = subprocess.Popen

    def popen(cmd, **kwargs):
        # Exercise recommend's actual file loader from the temporary YAML,
        # without running a search against the preflight's placeholder tables.
        script = (
            "import os, sys; from pathlib import Path; "
            "from aisim.config.cli import CoreRecommendationConfig; "
            "config = CoreRecommendationConfig.from_yaml(sys.argv[1]); "
            "root = config.engine.systems_paths[0]; "
            "assert root == os.environ['AICONFIGURATOR_SYSTEMS_PATH']; "
            "assert (Path(root) / 'data/h200_sxm/sglang/0.5.21/gemm_perf.parquet').is_file(); "
            "print(root)"
        )
        return real_popen([sys.executable, "-c", script, cmd[cmd.index("--config") + 1]], **kwargs)

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    _cmd, ok, stdout, stderr = create_charts_module.run_cli_smoke_test(
        "h200_sxm", "sglang", "0.5.21", systems_root=systems_root
    )
    assert ok, stderr
    assert stdout.strip() == str(root)


@pytest.mark.skipif(os.name != "posix", reason="the child sends SIGTERM to its parent")
@pytest.mark.parametrize("disposition", ["custom", "ignored"])
@pytest.mark.parametrize("exit_code", [0, 1])
def test_cli_smoke_preserves_caller_sigterm_disposition(create_charts_module, monkeypatch, disposition, exit_code):
    """An imported helper must leave the caller in control of SIGTERM during the search."""
    received = []

    def handler(signum, _frame):
        received.append(signum)

    caller_handler = handler if disposition == "custom" else signal.SIG_IGN
    real_popen = subprocess.Popen

    def popen(cmd, **kwargs):
        script = (
            f"import os, signal; os.kill({os.getpid()}, signal.SIGTERM); print('ranked'); raise SystemExit({exit_code})"
        )
        return real_popen([sys.executable, "-c", script], **kwargs)

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    previous_sigterm = signal.signal(signal.SIGTERM, caller_handler)
    try:
        _cmd, ok, out, err = create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.21")
        assert ok == (exit_code == 0), err
        assert out == "ranked\n"
        assert received == ([signal.SIGTERM] if disposition == "custom" else [])
        assert signal.getsignal(signal.SIGTERM) == caller_handler
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)


@pytest.mark.parametrize("exit_code", [0, 1])
def test_cli_smoke_can_run_in_a_worker_thread(create_charts_module, monkeypatch, exit_code):
    """Threaded callers receive the subprocess result without changing the main thread's handlers."""
    real_popen = subprocess.Popen

    def popen(cmd, **kwargs):
        return real_popen([sys.executable, "-c", f"print('ranked'); raise SystemExit({exit_code})"], **kwargs)

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    previous_sigint = signal.getsignal(signal.SIGINT)
    with ThreadPoolExecutor(max_workers=1) as executor:
        _cmd, ok, out, err = executor.submit(
            create_charts_module.run_cli_smoke_test, "h200_sxm", "sglang", "0.5.21"
        ).result(timeout=10)
    assert ok == (exit_code == 0), err
    assert out == "ranked\n"
    assert signal.getsignal(signal.SIGTERM) == previous_sigterm
    assert signal.getsignal(signal.SIGINT) == previous_sigint


@pytest.mark.skipif(os.name != "posix", reason="cancellation targets the chart's POSIX process group")
@pytest.mark.parametrize("cancel_during_launch", [False, True])
def test_threaded_cli_smoke_sigint_stops_detached_workers(tmp_path, cancel_during_launch):
    """A caller can cancel before executor shutdown waits for its smoke search."""
    import psutil

    from aisim.supervision import terminate_processes

    ready = tmp_path / "worker-pids"
    supervisor_pid = tmp_path / "supervisor-pid"
    worker = (
        "import os, subprocess, sys, time; from pathlib import Path; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True); "
        f"pending = Path({str(ready.with_suffix('.tmp'))!r}); "
        "pending.write_text(str(os.getpid()) + ',' + str(child.pid)); "
        f"pending.replace({str(ready)!r}); time.sleep(120)"
    )
    supervisor = (
        "import sys; from aisim.supervision import run_process; "
        "from aisim.config.common import ResourceConfig; "
        f"run_process([sys.executable, '-c', {worker!r}], policy=ResourceConfig())"
    )
    chart = f"""
import importlib.util, signal, subprocess, sys, threading, time, types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.modules['import_ipynb'] = types.ModuleType('import_ipynb')
sys.modules['validate_database'] = types.ModuleType('validate_database')
spec = importlib.util.spec_from_file_location('create_charts', {str(CREATE_CHARTS_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._systems_data_root = lambda: {str(tmp_path / "data")!r}
cancel = threading.Event()
real_popen = subprocess.Popen
def popen(cmd, **kwargs):
    process = real_popen([sys.executable, '-c', {supervisor!r}], **kwargs)
    Path({str(supervisor_pid)!r}).write_text(str(process.pid))
    if {cancel_during_launch!r}:
        deadline = time.monotonic() + 15
        while not cancel.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert cancel.is_set(), 'caller did not cancel during launch'
    return process
module.subprocess.Popen = popen
previous_sigint = signal.getsignal(signal.SIGINT)
previous_sigterm = signal.getsignal(signal.SIGTERM)
try:
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            executor.submit(
                module.run_cli_smoke_test, 'h200_sxm', 'sglang', '0.5.21', cancel_event=cancel
            ).result()
        finally:
            cancel.set()
except KeyboardInterrupt:
    assert signal.getsignal(signal.SIGINT) == previous_sigint
    assert signal.getsignal(signal.SIGTERM) == previous_sigterm
    raise SystemExit(130)
raise AssertionError('SIGINT did not cancel the caller')
"""
    processes = []
    with (
        (tmp_path / "chart.log").open("w+") as diagnostics,
        subprocess.Popen(
            [sys.executable, "-c", chart], stdout=diagnostics, stderr=diagnostics, start_new_session=True
        ) as process,
    ):
        try:
            processes.append(psutil.Process(process.pid))
            deadline = time.monotonic() + 15
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            diagnostics.seek(0)
            assert ready.exists() and supervisor_pid.exists(), diagnostics.read()
            processes.extend(psutil.Process(int(pid)) for pid in ready.read_text().split(","))
            processes.append(psutil.Process(int(supervisor_pid.read_text())))
            os.killpg(process.pid, signal.SIGINT)
            result = process.wait(timeout=15)
            diagnostics.seek(0)
            assert result == 130, diagnostics.read()
            for owned in processes:
                try:
                    assert owned.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
                except psutil.NoSuchProcess:
                    pass
        finally:
            for path in (supervisor_pid, ready):
                if path.exists():
                    for pid in path.read_text().split(","):
                        try:
                            processes.append(psutil.Process(int(pid)))
                        except psutil.NoSuchProcess:
                            pass
            terminate_processes(processes)


@pytest.mark.parametrize("pin_variable", ["AISIM_DATA_LOCAL", "AISIM_DATASET"])
@pytest.mark.parametrize("symlink_data", [False, True])
def test_cli_smoke_uses_chart_tables_despite_another_data_source(
    create_charts_module, monkeypatch, tmp_path, pin_variable, symlink_data
):
    """The child must see both the chart's specs and tables, even with data on another mount."""
    require_model_config("Qwen/Qwen3-32B")  # a child process loads it
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    chart_root = tmp_path / "chart-systems"
    other_root = tmp_path / "other-systems"
    relative = "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet"
    if symlink_data:
        mounted = tmp_path / "mounted" / "tables"
        mounted.mkdir(parents=True)
        chart_root.mkdir()
        (chart_root / "data").symlink_to(mounted, target_is_directory=True)
    for root, rows in [(chart_root, "chart rows"), (other_root, "other rows")]:
        _touch(root, relative)
        (root / relative).write_text(rows)
    (chart_root / "h200_sxm.yaml").write_bytes((PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml").read_bytes())
    monkeypatch.setattr(create_charts_module, "_systems_data_root", lambda: str(chart_root / "data"))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(other_root))
    monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    monkeypatch.delenv("AISIM_DATASET", raising=False)
    monkeypatch.setenv(
        pin_variable, str(other_root) if pin_variable == "AISIM_DATA_LOCAL" else "other/data@" + "a" * 40
    )
    real_popen = subprocess.Popen

    def popen(cmd, **kwargs):
        script = (
            "import sys, yaml; from pathlib import Path; "
            "from aisim.config.cli import CoreRecommendationConfig; "
            "from aisim.recommend import recommendation_to_sweeper; "
            "from aisim.sweeper.forward_pass_estimator import resolve_systems_paths; "
            "from aisim_core.sdk.perf_database import load_system_spec; "
            "config = CoreRecommendationConfig.model_validate(yaml.safe_load(Path(sys.argv[1]).read_text())); "
            "space = recommendation_to_sweeper(config).search_space; "
            "roots = resolve_systems_paths(space.systems_paths_for('agg'), "
            "dataset_config={'system': 'h200_sxm', 'backend': 'sglang', 'backend_version': '0.5.14'}); "
            "assert load_system_spec('h200_sxm', systems_paths=roots)['gpu']['mem_capacity'] > 0; "
            f"print((Path(roots[0]) / {relative!r}).read_text())"
        )
        return real_popen([sys.executable, "-c", script, cmd[cmd.index("--config") + 1]], **kwargs)

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    _cmd, ok, out, err = create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.14")
    assert ok, err
    assert out == "chart rows\n"


@pytest.mark.skipif(os.name != "posix", reason="replays the report's shell environment instructions")
def test_failed_chart_smoke_report_replays_data_environment(create_charts_module, monkeypatch, tmp_path):
    """Restoring the diagnostics must use the chart's tables despite ambient dataset pins."""
    charts = create_charts_module
    chart_root = tmp_path / "chart's systems"
    chart_root.mkdir()
    (chart_root / "rows.txt").write_text("chart rows")
    monkeypatch.setattr(charts, "_systems_data_root", lambda: str(chart_root / "data"))
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(tmp_path / "empty-dataset"))
    monkeypatch.setenv("AISIM_DATASET", "other/data@" + "a" * 40)
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path / "other systems"))
    monkeypatch.setattr(charts, "get_database", lambda **kwargs: object())
    monkeypatch.setattr(charts, "should_run_cli_smoke_test", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(
        charts.validate_database, "__getattr__", lambda name: lambda *args, **kwargs: None, raising=False
    )
    # A lightweight child checks the real smoke environment and produces a
    # failing verdict so create_charts includes its replay diagnostics.
    probe = (
        "import os; from pathlib import Path; "
        "assert 'AISIM_DATA_LOCAL' not in os.environ; "
        "assert 'AISIM_DATASET' not in os.environ; "
        "print((Path(os.environ['AICONFIGURATOR_SYSTEMS_PATH']) / 'rows.txt').read_text()); "
        "raise SystemExit(1)"
    )
    real_popen = subprocess.Popen
    smoke_commands = []

    def popen(cmd, **kwargs):
        smoke_commands.append(cmd)
        return real_popen([sys.executable, "-c", probe], **kwargs)

    report = tmp_path / "report.md"
    with monkeypatch.context() as patch:
        patch.setattr(charts.subprocess, "Popen", popen)
        charts.create_charts("sglang", "0.5.14", "h200_sxm", [], str(tmp_path), str(report))

    text = report.read_text()
    assert "CLI smoke test ❌" in text
    assert "stdout:\nchart rows\n" in text
    command = text.split("command:\n", 1)[1].split("\n\n", 1)[0]
    assert shlex.split(command) == smoke_commands[0]
    environment = text.split("environment:\n", 1)[1].split("\n\n", 1)[0]
    replay = subprocess.run(
        ["sh", "-c", environment + "\n" + shlex.join([sys.executable, "-c", probe])],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert replay.returncode == 1, replay.stderr
    assert replay.stdout == "chart rows\n", replay.stderr


@pytest.mark.parametrize("symlink_data", [False, True])
@pytest.mark.parametrize("environment_root", [False, True])
def test_chart_report_uses_one_root_for_plots_and_smoke(
    create_charts_module, monkeypatch, tmp_path, symlink_data, environment_root
):
    """Different synthetic rows at the same coordinate expose mixed-root reports."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database
    from aisim_core.sdk.common import DatabaseMode, GEMMQuantMode

    spec = importlib.util.spec_from_file_location(
        "chart_engine_reference", CREATE_CHARTS_PATH.with_name("engine_reference.py")
    )
    reference_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference_module)

    charts = create_charts_module
    staged, default = tmp_path / "staged", tmp_path / "default"
    relative = "data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet"
    staged.mkdir()
    if symlink_data:
        mounted = tmp_path / "mounted-tables"
        mounted.mkdir()
        (staged / "data").symlink_to(mounted, target_is_directory=True)
    for root, latency in [(staged, 1.25), (default, 9.0)]:
        _touch(root, relative)
        gemm = {"gemm_dtype": "bfloat16", "m": 128, "n": 128, "k": 128, "latency": latency}
        pq.write_table(pa.Table.from_pylist([gemm]), root / relative)
        (root / "h200_sxm.yaml").write_bytes((PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml").read_bytes())
        attention = {
            "batch_size": 1,
            "isl": 128,
            "num_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "attn_dtype": "bfloat16",
            "kv_cache_dtype": "bfloat16",
            "step": 1,
            "latency": latency,
        }
        for name in charts.CLI_SMOKE_REQUIRED_PERF_FILES[1:]:
            _touch(root, f"data/h200_sxm/attention/sglang/0.5.14/{name}")
            pq.write_table(pa.Table.from_pylist([attention]), root / "data/h200_sxm/attention/sglang/0.5.14" / name)
    if environment_root:
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(staged))
    else:
        monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(default)])
    default_database = charts.get_database("h200_sxm", "sglang", "0.5.14", allow_unlisted_version=True)
    charts._load_chart_op_data(default_database, "gemm")
    assert default_database._gemm_data[GEMMQuantMode.bfloat16][128][128][128]["latency"] == 9.0
    root_reads = []

    def data_root():
        root_reads.append(True)
        return str(staged / "data")

    monkeypatch.setattr(charts, "_systems_data_root", data_root)
    plotted = []

    def visualize_gemm(database, reference):
        # At this exact coordinate the independent expected value is the
        # synthetic row's 1.25 ms, not the other root's 9.0 ms. Exercise the
        # compiled query the notebook plots as well as its raw enumeration.
        assert database._gemm_data[GEMMQuantMode.bfloat16][128][128][128]["latency"] == 1.25
        rows = [reference.query_gemm(128, 128, 128, GEMMQuantMode.bfloat16, database_mode=DatabaseMode.SILICON)]
        plotted.extend(rows)
        charts.plt.plot(rows)

    monkeypatch.setattr(
        charts.validate_database, "__getattr__", lambda name: lambda *args, **kwargs: None, raising=False
    )
    monkeypatch.setattr(charts.validate_database, "visualize_gemm", visualize_gemm)
    monkeypatch.setattr(charts.validate_database, "EngineReference", reference_module.EngineReference)
    real_popen = subprocess.Popen

    def popen(cmd, **kwargs):
        script = (
            "import sys, yaml; from pathlib import Path; "
            "from aisim.config.cli import CoreRecommendationConfig; "
            "from aisim.sweeper.forward_pass_estimator import resolve_systems_paths; "
            "from aisim_core.sdk.perf_database import get_database; "
            "from aisim_core.sdk.operations import GEMM; from aisim_core.sdk.common import GEMMQuantMode; "
            "config = CoreRecommendationConfig.model_validate(yaml.safe_load(Path(sys.argv[1]).read_text())); "
            "roots = resolve_systems_paths(config.engine.systems_paths); "
            "db = get_database('h200_sxm', 'sglang', '0.5.14', systems_paths=roots, allow_unlisted_version=True); "
            "GEMM.load_data(db); assert db._gemm_data[GEMMQuantMode.bfloat16][128][128][128]['latency'] == 1.25"
        )
        return real_popen([sys.executable, "-c", script, cmd[cmd.index("--config") + 1]], **kwargs)

    monkeypatch.setattr(charts.subprocess, "Popen", popen)
    report = tmp_path / "report.md"
    charts.create_charts("sglang", "0.5.14", "h200_sxm", ["gemm_perf.parquet"], str(tmp_path), str(report))

    assert plotted == [1.25]
    assert root_reads == [True], "resolve once so a later lookup cannot change the report's source"
    assert "CLI smoke test ✅" in report.read_text()
    assert (tmp_path / "gemm_h200_sxm_sglang_0.5.14.png").is_file()


@pytest.mark.skipif(os.name != "posix", reason="cancellation targets the chart's POSIX process group")
@pytest.mark.parametrize(
    ("interrupt_launch", "cancellation"),
    [
        ("popen", "sigint"),
        ("popen", "sigterm"),
        ("popen", "sigterm_error"),
        ("tree", "sigint"),
        ("tree", "sigterm"),
        ("tree_after_init", "sigterm"),
        ("tree", "error"),
    ],
)
def test_cli_smoke_cancellation_during_outer_launch_stops_detached_workers(tmp_path, interrupt_launch, cancellation):
    """Launch failures must stop and reap the real supervisor and detached worker."""
    import psutil

    from aisim.supervision import terminate_processes

    ready = tmp_path / "worker-pid"
    supervisor_pid = tmp_path / "supervisor-pid"
    worker = (
        "import os, time; from pathlib import Path; "
        f"pending = Path({str(ready.with_suffix('.tmp'))!r}); pending.write_text(str(os.getpid())); "
        f"pending.replace({str(ready)!r}); time.sleep(120)"
    )
    supervisor = (
        "import sys; from aisim.supervision import run_process; "
        "from aisim.config.common import ResourceConfig; "
        f"run_process([sys.executable, '-c', {worker!r}], policy=ResourceConfig())"
    )
    chart = f"""
import importlib.util, os, psutil, signal, subprocess, sys, time, types
from pathlib import Path
sys.modules['import_ipynb'] = types.ModuleType('import_ipynb')
sys.modules['validate_database'] = types.ModuleType('validate_database')
spec = importlib.util.spec_from_file_location('create_charts', {str(CREATE_CHARTS_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._systems_data_root = lambda: {str(tmp_path / "data")!r}
def caller_sigterm(signum, frame):
    if {cancellation == "sigterm_error"!r}:
        raise RuntimeError('caller cancelled recommendation')
    raise SystemExit(143)
if {cancellation.startswith("sigterm")!r}:
    signal.signal(signal.SIGTERM, caller_sigterm)
def interrupt():
    deadline = time.monotonic() + 15
    while not Path({str(ready)!r}).exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert Path({str(ready)!r}).exists(), 'worker did not start'
    if {cancellation == "error"!r}:
        raise RuntimeError('cannot construct process tree')
    os.killpg(os.getpgrp(), {signal.SIGTERM if cancellation.startswith("sigterm") else signal.SIGINT})
real_popen = subprocess.Popen
launched = []
def popen(cmd, **kwargs):
    process = real_popen([sys.executable, '-c', {supervisor!r}], **kwargs)
    launched.append(process)
    Path({str(supervisor_pid)!r}).write_text(str(process.pid))
    if {interrupt_launch == "popen"!r}:
        interrupt()
    return process
module.subprocess.Popen = popen
class InterruptedTree(module.OwnedTree):
    def __init__(self, process):
        if {interrupt_launch == "tree_after_init"!r}:
            super().__init__(process)
        interrupt()
        super().__init__(process)
if {interrupt_launch.startswith("tree")!r}:
    module.OwnedTree = InterruptedTree
try:
    result = module.run_cli_smoke_test('h200_sxm', 'sglang', '0.5.21')
except KeyboardInterrupt:
    assert {cancellation == "sigint"!r}
    raise SystemExit(130)
except SystemExit as exc:
    assert {cancellation == "sigterm"!r} and exc.code == 143
    assert signal.getsignal(signal.SIGTERM) is caller_sigterm
    assert launched[0].returncode is not None, 'supervisor was not reaped'
    # The caller catches cancellation and continues. Parent-death cleanup must
    # not be what eventually stops the recommendation.
else:
    assert {cancellation in {"error", "sigterm_error"}!r}, 'signal did not cancel the chart'
    expected_error = (
        'caller cancelled recommendation' if {cancellation == "sigterm_error"!r} else 'cannot construct process tree'
    )
    assert not result[1] and expected_error in result[3], result
if {cancellation.startswith("sigterm")!r}:
    assert signal.getsignal(signal.SIGTERM) is caller_sigterm
assert launched[0].returncode is not None, 'supervisor was not reaped'
for path in ({str(supervisor_pid)!r}, {str(ready)!r}):
    try:
        owned = psutil.Process(int(Path(path).read_text()))
        assert owned.status() in {{psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}}, 'recommendation outlived cancellation'
    except psutil.NoSuchProcess:
        pass
Path({str(tmp_path / "caller-continued")!r}).touch()
"""
    processes = []
    with (
        (tmp_path / "chart.log").open("w+") as diagnostics,
        subprocess.Popen(
            [sys.executable, "-c", chart], stdout=diagnostics, stderr=diagnostics, start_new_session=True
        ) as process,
    ):
        try:
            processes.append(psutil.Process(process.pid))
            result = process.wait(timeout=30)
            diagnostics.seek(0)
            expected_exit = 130 if cancellation == "sigint" else 0
            assert result == expected_exit, diagnostics.read()
            if cancellation != "sigint":
                assert (tmp_path / "caller-continued").exists()
            assert ready.exists() and supervisor_pid.exists()
            for path in (supervisor_pid, ready):
                try:
                    owned = psutil.Process(int(path.read_text()))
                except psutil.NoSuchProcess:
                    continue
                processes.append(owned)
                assert owned.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
        finally:
            # A regression may orphan either process before the chart owns it.
            for path in (supervisor_pid, ready):
                if path.exists():
                    try:
                        processes.append(psutil.Process(int(path.read_text())))
                    except psutil.NoSuchProcess:
                        pass
            terminate_processes(processes)


@pytest.mark.skipif(os.name != "posix", reason="separate POSIX sessions reproduce the recommendation worker tree")
@pytest.mark.parametrize("ignore_cancel", [False, True])
@pytest.mark.parametrize("worker_thread", [False, True])
def test_cli_smoke_timeout_waits_for_the_supervised_tree(
    create_charts_module, monkeypatch, tmp_path, ignore_cancel, worker_thread
):
    """Exercise real supervision and detached descendants, including forced cleanup."""
    import psutil

    from aisim.supervision import terminate_processes

    ready = tmp_path / "worker-pids"
    worker = (
        "import os, subprocess, sys, time; from pathlib import Path; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True); "
        f"pending = Path({str(ready.with_suffix('.tmp'))!r}); "
        "pending.write_text(str(os.getpid()) + ',' + str(child.pid)); "
        f"pending.replace({str(ready)!r}); "
        "print('worker started', flush=True); print('worker diagnostic', file=sys.stderr, flush=True); time.sleep(120)"
    )
    supervisor = (
        "import os, signal, sys; from aisim.supervision import CANCELLATION_FILE_ENVIRONMENT, run_process; "
        "from aisim.config.common import ResourceConfig; "
        # Refuse both cooperative channels to keep exercising forced cleanup.
        + (
            "signal.signal(signal.SIGINT, signal.SIG_IGN); os.environ.pop(CANCELLATION_FILE_ENVIRONMENT, None); "
            if ignore_cancel
            else ""
        )
        + f"run_process([sys.executable, '-c', {worker!r}], policy=ResourceConfig())"
    )
    processes = []
    signals = []
    real_monotonic = time.monotonic

    class SmokeProcess(subprocess.Popen):
        def wait(self, timeout=None):
            if timeout is not None and timeout <= 0.1 and len(processes) == 1:
                deadline = time.monotonic() + 15
                while not ready.exists() and self.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert ready.exists(), "supervised worker did not start"
                processes.extend(psutil.Process(int(pid)) for pid in ready.read_text().split(","))
                monkeypatch.setattr(create_charts_module, "monotonic", lambda: real_monotonic() + 240)
                timeout = 0.05
            elif timeout == 15:
                timeout = 0.1 if ignore_cancel else timeout
            return super().wait(timeout=timeout)

        def send_signal(self, sig):
            signals.append(sig)
            return super().send_signal(sig)

    def popen(cmd, **kwargs):
        process = SmokeProcess([sys.executable, "-c", supervisor], **kwargs)
        processes.append(psutil.Process(process.pid))
        return process

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        if worker_thread:
            with ThreadPoolExecutor(max_workers=1) as executor:
                cmd, ok, out, err = executor.submit(
                    create_charts_module.run_cli_smoke_test, "h200_sxm", "sglang", "0.5.21"
                ).result(timeout=30)
        else:
            cmd, ok, out, err = create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.21")
        assert not ok and "timed out after 240s" in err
        assert "worker started" in out and "worker diagnostic" in err
        assert signal.SIGINT in signals
        assert signal.getsignal(signal.SIGTERM) == previous_sigterm
        assert len(processes) == 3
        for process in processes:
            try:
                assert process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
            except psutil.NoSuchProcess:
                pass
        assert not Path(cmd[cmd.index("--config") + 1]).parent.exists()
    finally:
        terminate_processes(processes)


@pytest.mark.skipif(os.name != "posix", reason="exercise detached POSIX processes and signal escalation")
@pytest.mark.parametrize("inspection_error", ["emfile", "access_denied"])
@pytest.mark.parametrize("shutdown", ["timeout", "cancellation", "polling", "supervisor_exit"])
def test_cli_smoke_inspection_failure_cannot_prevent_cleanup(
    create_charts_module, monkeypatch, tmp_path, inspection_error, shutdown
):
    """A failed final sample must retain detached workers and still reap the supervisor."""
    import threading

    import psutil

    from aisim.supervision import OwnedTree, terminate_processes

    ready = tmp_path / "worker-pid"
    worker = (
        "import os, signal, time; from pathlib import Path; "
        "signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pending = Path({str(ready.with_suffix('.tmp'))!r}); pending.write_text(str(os.getpid())); "
        f"pending.replace({str(ready)!r}); time.sleep(120)"
    )
    supervisor = (
        "import signal, subprocess, sys, time; "
        "signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"subprocess.Popen([sys.executable, '-c', {worker!r}], start_new_session=True); "
        # A broken Popen.__exit__ returns after five seconds instead of hanging
        # the test indefinitely. Correct cleanup must kill and reap it first.
        "print('supervisor started', flush=True); time.sleep(5)"
    )
    processes = []
    trees = []
    samples_failed = []
    final_poll_sampled = []
    signals = []
    cleanup_started = []
    cancel = threading.Event()
    real_monotonic = time.monotonic

    class FailingTree(OwnedTree):
        def __init__(self, process):
            super().__init__(process)
            trees.append(self)

        def sample(self):
            if cleanup_started:
                if shutdown in {"timeout", "supervisor_exit"} and not final_poll_sampled:
                    # Let the loop observe its deadline/exit first; only the
                    # final cleanup inspection fails in these two cases.
                    final_poll_sampled.append(True)
                    return super().sample()
                samples_failed.append(True)
                if inspection_error == "emfile":
                    raise OSError(errno.EMFILE, "Too many open files")
                raise psutil.AccessDenied(self.process.pid)
            return super().sample()

    class SmokeProcess(subprocess.Popen):
        def wait(self, timeout=None):
            if timeout is not None and timeout <= 0.1 and not cleanup_started:
                deadline = real_monotonic() + 10
                while not ready.exists() and self.poll() is None and real_monotonic() < deadline:
                    time.sleep(0.01)
                assert ready.exists(), "detached worker did not start"
                processes.append(psutil.Process(int(ready.read_text())))
                trees[0].sample()
                assert processes[-1].pid in {pid for pid, _ in trees[0].known}
                if shutdown == "supervisor_exit":
                    self.kill()
                    super().wait(timeout=3)
                cleanup_started.append(real_monotonic())
                if shutdown == "timeout":
                    monkeypatch.setattr(create_charts_module, "monotonic", lambda: real_monotonic() + 240)
                elif shutdown == "cancellation":
                    cancel.set()
            elif timeout == 15:
                # Exercise escalation without spending the production grace
                # period on each deliberately uncooperative supervisor.
                timeout = 0.1
            return super().wait(timeout=timeout)

        def send_signal(self, sig):
            signals.append(sig)
            return super().send_signal(sig)

    real_processes = []

    def popen(cmd, **kwargs):
        process = SmokeProcess([sys.executable, "-c", supervisor], **kwargs)
        real_processes.append(process)
        processes.append(psutil.Process(process.pid))
        return process

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    monkeypatch.setattr(create_charts_module, "OwnedTree", FailingTree)
    monkeypatch.setattr(
        create_charts_module, "terminate_processes", lambda processes: terminate_processes(processes, grace=0.1)
    )
    try:
        if shutdown == "cancellation":
            with pytest.raises(KeyboardInterrupt):
                create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.21", cancel_event=cancel)
        else:
            _cmd, ok, out, err = create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.21")
            assert not ok
            if shutdown == "timeout":
                assert "timed out after 240s" in err
                assert "supervisor started" in out
            elif shutdown == "polling":
                expected = "Too many open files" if inspection_error == "emfile" else "pid="
                assert expected in err
        assert samples_failed, "the final process inspection must actually fail"
        assert real_monotonic() - cleanup_started[0] < 4
        assert real_processes[0].returncode == -signal.SIGKILL
        if shutdown != "supervisor_exit":
            assert signal.SIGINT in signals
        for process in processes:
            try:
                assert process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
            except psutil.NoSuchProcess:
                pass
    finally:
        terminate_processes(processes)


@pytest.mark.skipif(os.name != "posix", reason="exercise POSIX signal escalation")
def test_cli_smoke_failed_tree_construction_and_discovery_still_reap_supervisor(
    create_charts_module, monkeypatch, tmp_path
):
    """Resource exhaustion may prevent both ownership setup and fallback discovery."""
    import psutil

    ready = tmp_path / "supervisor-ready"
    supervisor = (
        "import signal, time; from pathlib import Path; "
        "signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(ready)!r}).touch(); time.sleep(5)"
    )
    processes = []

    class SmokeProcess(subprocess.Popen):
        def wait(self, timeout=None):
            return super().wait(timeout=0.1 if timeout == 15 else timeout)

    def popen(cmd, **kwargs):
        process = SmokeProcess([sys.executable, "-c", supervisor], **kwargs)
        processes.append(process)
        deadline = time.monotonic() + 10
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists(), "supervisor did not start"
        return process

    def fail_inspection(*args, **kwargs):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    monkeypatch.setattr(create_charts_module, "OwnedTree", fail_inspection)
    monkeypatch.setattr(psutil.Process, "children", fail_inspection)
    started = time.monotonic()
    try:
        _cmd, ok, _out, err = create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.21")
        assert not ok and "Too many open files" in err
        assert processes[0].returncode == -signal.SIGKILL
        assert time.monotonic() - started < 4
    finally:
        for process in processes:
            process.kill()
            process.wait(timeout=4)


@pytest.mark.skipif(sys.platform != "linux", reason="exhaust Linux /proc inspection descriptors in an isolated process")
@pytest.mark.parametrize("supervisor_exited", [False, True])
def test_cli_smoke_descriptor_exhaustion_stops_tracked_worker(tmp_path, supervisor_exited):
    """Real EMFILE must not prevent identity-checked termination of a detached worker."""
    import psutil

    from aisim.supervision import terminate_processes

    ready = tmp_path / "worker-pid"
    supervisor_pid = tmp_path / "supervisor-pid"
    worker = (
        "import os, time; from pathlib import Path; "
        f"pending = Path({str(ready.with_suffix('.tmp'))!r}); pending.write_text(str(os.getpid())); "
        f"pending.replace({str(ready)!r}); time.sleep(120)"
    )
    supervisor = (
        "import os, signal, sys; from aisim.supervision import CANCELLATION_FILE_ENVIRONMENT, run_process; "
        "from aisim.config.common import ResourceConfig; "
        # Preserve the forced-cleanup case when cooperative cancellation works.
        "os.environ.pop(CANCELLATION_FILE_ENVIRONMENT, None); "
        "signal.signal(signal.SIGINT, signal.SIG_IGN); "
        f"run_process([sys.executable, '-c', {worker!r}], policy=ResourceConfig())"
    )
    chart = f"""
import errno, importlib.util, os, resource, signal, subprocess, sys, types
from pathlib import Path
import psutil
sys.modules['import_ipynb'] = types.ModuleType('import_ipynb')
sys.modules['validate_database'] = types.ModuleType('validate_database')
spec = importlib.util.spec_from_file_location('create_charts', {str(CREATE_CHARTS_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
real_popen = subprocess.Popen
processes = []
descriptors = []
exhausted = False
class SmokeProcess(real_popen):
    def wait(self, timeout=None):
        # Keep the ignored-SIGINT escalation without its production grace period.
        return super().wait(timeout=0.1 if timeout == 15 else timeout)
def popen(cmd, **kwargs):
    process = SmokeProcess([sys.executable, '-c', {supervisor!r}], **kwargs)
    processes.append(process)
    Path({str(supervisor_pid)!r}).write_text(str(process.pid))
    return process
class ExhaustedTree(module.OwnedTree):
    def sample(self):
        global exhausted
        rss = super().sample()
        if not exhausted and Path({str(ready)!r}).exists():
            worker_pid = int(Path({str(ready)!r}).read_text())
            assert worker_pid in {{pid for pid, _ in self.known}}, 'worker must be tracked before exhaustion'
            assert os.getpgid(worker_pid) != self.process.pid, 'worker must escape the supervisor group'
            if {supervisor_exited!r}:
                self.process.terminate()
                self.process.wait(timeout=4)
            _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            resource.setrlimit(resource.RLIMIT_NOFILE, (32, hard))
            while True:
                try:
                    descriptors.append(os.open(os.devnull, os.O_RDONLY))
                except OSError as exc:
                    assert exc.errno == errno.EMFILE
                    break
            exhausted = True
            # Use real /proc inspection, rather than injecting EMFILE into sample.
            try:
                super().sample()
            except OSError as exc:
                assert exc.errno == errno.EMFILE
                raise
            raise AssertionError('process inspection did not exhaust descriptors')
        return rss
module.subprocess.Popen = popen
module.OwnedTree = ExhaustedTree
try:
    _, ok, _, err = module.run_cli_smoke_test('h200_sxm', 'sglang', '0.5.21', systems_root={str(tmp_path)!r})
finally:
    # Restore capacity only after the chart's cleanup has returned.
    for fd in descriptors:
        os.close(fd)
assert exhausted, 'the descriptor table must actually fill'
assert not ok and 'Too many open files' in err, err
assert processes[0].returncode in {{-signal.SIGTERM, -signal.SIGKILL}}
try:
    worker = psutil.Process(int(Path({str(ready)!r}).read_text()))
    assert worker.status() in {{psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}}, 'tracked worker survived cleanup'
except psutil.NoSuchProcess:
    pass
"""
    try:
        result = subprocess.run([sys.executable, "-c", chart], capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        # A failed cleanup must not leave the regression's real processes behind.
        processes = []
        for path in (supervisor_pid, ready):
            if path.exists():
                try:
                    processes.append(psutil.Process(int(path.read_text())))
                except psutil.NoSuchProcess:
                    pass
        terminate_processes(processes)


@pytest.mark.skipif(os.name != "posix", reason="cancellation targets the chart's POSIX process group")
@pytest.mark.parametrize(
    ("cancel_during_launch", "interrupt_launch", "ignore_sigint"),
    [(False, None, False), (True, None, False), (True, "popen", False), (True, "tree", False), (True, None, True)],
)
def test_cli_smoke_sigterm_stops_detached_workers(tmp_path, cancel_during_launch, interrupt_launch, ignore_sigint):
    """SIGTERM to the chart must clean both the supervisor and its detached descendants."""
    import psutil

    from aisim.supervision import terminate_processes

    ready = tmp_path / "worker-pids"
    sampled = tmp_path / "sampled"
    supervisor_ready = tmp_path / "supervisor-ready"
    launch_ready = tmp_path / "launch-ready"
    launch = tmp_path / "launch"
    worker = (
        "import os, signal, subprocess, sys, time; from pathlib import Path; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], start_new_session=True); "
        f"pending = Path({str(ready.with_suffix('.tmp'))!r}); "
        "pending.write_text(str(os.getpid()) + ',' + str(child.pid)); "
        f"pending.replace({str(ready)!r}); "
        # Model a stalled replay worker, which needs forced termination.
        + ("os.kill(os.getpid(), signal.SIGSTOP); " if ignore_sigint else "")
        + "time.sleep(120)"
    )
    supervisor = (
        "import signal, sys; import aisim.supervision as supervision; from aisim.supervision import run_process; "
        "from aisim.config.common import ResourceConfig; import time; from pathlib import Path\n"
    )
    if ignore_sigint:
        supervisor += "assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN\n"
    if interrupt_launch:
        # Interrupt after the detached worker exists, before Popen returns or
        # OwnedTree is assigned. The chart's last sample precedes this launch.
        supervisor += f"""
def interrupt():
    received = False
    previous = signal.getsignal(signal.SIGINT)
    def observed(signum, frame):
        nonlocal received
        received = True
        previous(signum, frame)
    signal.signal(signal.SIGINT, observed)
    try:
        Path({str(launch_ready)!r}).touch()
        deadline = time.monotonic() + 15
        while not received and time.monotonic() < deadline:
            time.sleep(0.01)
        assert received, 'chart did not forward cancellation'
    finally:
        signal.signal(signal.SIGINT, previous)
"""
        if interrupt_launch == "popen":
            supervisor += """
real_popen = supervision.subprocess.Popen
def popen(*args, **kwargs):
    process = real_popen(*args, **kwargs)
    interrupt()
    return process
supervision.subprocess.Popen = popen
"""
        else:
            supervisor += """
class InterruptedTree(supervision.OwnedTree):
    def __init__(self, process):
        interrupt()
        super().__init__(process)
supervision.OwnedTree = InterruptedTree
"""
    if cancel_during_launch:
        supervisor += (
            f"Path({str(supervisor_ready)!r}).touch()\nwhile not Path({str(launch)!r}).exists(): time.sleep(0.01)\n"
        )
    supervisor += f"run_process([sys.executable, '-c', {worker!r}], policy=ResourceConfig())"
    chart = f"""
import importlib.util
import os
import signal
import subprocess
import sys
import time
import types
from pathlib import Path
sys.modules['import_ipynb'] = types.ModuleType('import_ipynb')
sys.modules['validate_database'] = types.ModuleType('validate_database')
spec = importlib.util.spec_from_file_location('create_charts', {str(CREATE_CHARTS_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._systems_data_root = lambda: {str(tmp_path / "data")!r}
# Background shell jobs can pass this disposition through exec to the supervisor.
if {ignore_sigint!r}:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
real_popen = subprocess.Popen
module.subprocess.Popen = lambda cmd, **kwargs: real_popen([sys.executable, '-c', {supervisor!r}], **kwargs)
class ObservedTree(module.OwnedTree):
    def __init__(self, process):
        super().__init__(process)
        if {cancel_during_launch!r}:
            deadline = time.monotonic() + 15
            while not Path({str(supervisor_ready)!r}).exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert Path({str(supervisor_ready)!r}).exists(), 'supervisor did not start'
            os.killpg(os.getpgrp(), signal.SIGTERM)

    def sample(self):
        rss = super().sample()
        if {cancel_during_launch!r} and not Path({str(launch)!r}).exists():
            # Start the detached workers AFTER the cancellation sample. The
            # chart cannot discover them from this snapshot: their supervisor
            # must get an opportunity to close its own worker tree.
            Path({str(launch)!r}).touch()
            deadline = time.monotonic() + 15
            while not Path({str(ready)!r}).exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert Path({str(ready)!r}).exists(), 'worker did not start'
            worker_pids = set(map(int, Path({str(ready)!r}).read_text().split(',')))
            assert not worker_pids.intersection(pid for pid, _ in self.known), 'chart already tracked the late worker'
            if {bool(interrupt_launch)!r}:
                while not Path({str(launch_ready)!r}).exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert Path({str(launch_ready)!r}).exists(), 'supervisor did not reach the launch barrier'
            Path({str(sampled)!r}).touch()
        if len(self.known) >= 3 and Path({str(ready)!r}).exists():
            Path({str(sampled)!r}).touch()
        return rss
module.OwnedTree = ObservedTree
module.run_cli_smoke_test('h200_sxm', 'sglang', '0.5.21')
"""
    processes = []
    with (
        (tmp_path / "chart.log").open("w+") as diagnostics,
        subprocess.Popen(
            [sys.executable, "-c", chart], stdout=diagnostics, stderr=diagnostics, start_new_session=True
        ) as process,
    ):
        try:
            root = psutil.Process(process.pid)
            processes.append(root)
            deadline = time.monotonic() + 15
            while not sampled.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            try:
                processes.extend(root.children(recursive=True))
            except psutil.NoSuchProcess:
                pass
            diagnostics.seek(0)
            assert sampled.exists(), diagnostics.read()
            worker_pids = [int(pid) for pid in ready.read_text().split(",")]
            if cancel_during_launch:
                for pid in worker_pids:
                    try:
                        processes.append(psutil.Process(pid))
                    except psutil.NoSuchProcess:
                        pass
            else:
                assert set(worker_pids).issubset({p.pid for p in processes})
                os.killpg(process.pid, signal.SIGTERM)
            assert process.wait(timeout=15) == 128 + signal.SIGTERM
            for owned in processes:
                try:
                    assert owned.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
                except psutil.NoSuchProcess:
                    pass
        finally:
            # Retain cleanup ownership even if a regression orphans the workers
            # before the chart discovers them or a test assertion runs.
            if ready.exists():
                for pid in ready.read_text().split(","):
                    try:
                        processes.append(psutil.Process(int(pid)))
                    except psutil.NoSuchProcess:
                        pass
            terminate_processes(processes)


@pytest.mark.skipif(os.name != "posix", reason="cancellation targets the chart's POSIX process group")
@pytest.mark.parametrize("cancel_before_supervision", [False, True])
def test_threaded_cli_smoke_parent_exit_stops_detached_workers(tmp_path, cancel_before_supervision):
    """A detached supervisor must clean up even when the chart cannot forward SIGTERM."""
    import json

    import psutil

    from aisim.supervision import terminate_processes

    ready = tmp_path / "worker-pids"
    supervisor_ready = tmp_path / "supervisor-ready"
    supervisor_pid = tmp_path / "supervisor-pid"
    launch = tmp_path / "launch"
    report_path = tmp_path / "report.json"
    worker = (
        "import os, signal, subprocess, sys, time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'], "
        "start_new_session=True); "
        f"pending = Path({str(ready.with_suffix('.tmp'))!r}); "
        "pending.write_text(str(os.getpid()) + ',' + str(child.pid)); "
        f"pending.replace({str(ready)!r}); time.sleep(120)"
    )
    supervisor = f"""
import json, sys, time
from pathlib import Path
from aisim.supervision import run_process
from aisim.config.common import ResourceConfig
Path({str(supervisor_ready)!r}).touch()
while not Path({str(launch)!r}).exists():
    time.sleep(0.01)
report = run_process([sys.executable, '-c', {worker!r}], policy=ResourceConfig())
Path({str(report_path)!r}).write_text(json.dumps(report))
"""
    chart = f"""
import importlib.util, subprocess, sys, types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.modules['import_ipynb'] = types.ModuleType('import_ipynb')
sys.modules['validate_database'] = types.ModuleType('validate_database')
spec = importlib.util.spec_from_file_location('create_charts', {str(CREATE_CHARTS_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._systems_data_root = lambda: {str(tmp_path / "data")!r}
real_popen = subprocess.Popen
def popen(cmd, **kwargs):
    process = real_popen([sys.executable, '-c', {supervisor!r}], **kwargs)
    Path({str(supervisor_pid)!r}).write_text(str(process.pid))
    return process
module.subprocess.Popen = popen
with ThreadPoolExecutor(max_workers=1) as executor:
    executor.submit(module.run_cli_smoke_test, 'h200_sxm', 'sglang', '0.5.21').result()
"""
    if not cancel_before_supervision:
        launch.touch()
    processes = []
    with (
        (tmp_path / "chart.log").open("w+") as diagnostics,
        subprocess.Popen(
            [sys.executable, "-c", chart], stdout=diagnostics, stderr=diagnostics, start_new_session=True
        ) as process,
    ):
        try:
            root = psutil.Process(process.pid)
            processes.append(root)
            barrier = supervisor_ready if cancel_before_supervision else ready
            deadline = time.monotonic() + 15
            while not barrier.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            diagnostics.seek(0)
            assert barrier.exists() and supervisor_pid.exists(), diagnostics.read()
            supervisor_process = psutil.Process(int(supervisor_pid.read_text()))
            processes.extend([supervisor_process, *supervisor_process.children(recursive=True)])
            os.killpg(process.pid, signal.SIGTERM)
            assert process.wait(timeout=15) == -signal.SIGTERM
            # Exercise startup after the parent has already disappeared as well
            # as cancellation with live, separately sessioned descendants.
            launch.touch()
            deadline = time.monotonic() + 15
            while not report_path.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert report_path.exists(), "supervisor outlived the chart without cleaning up"
            while supervisor_process.is_running() and time.monotonic() < deadline:
                try:
                    if supervisor_process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}:
                        break
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.01)
            report = json.loads(report_path.read_text())
            assert report["status"] == "cancelled"
            assert report["termination_complete"] is True
            for owned in processes:
                try:
                    assert owned.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
                except psutil.NoSuchProcess:
                    pass
        finally:
            for owned in list(processes):
                try:
                    processes.extend(owned.children(recursive=True))
                except psutil.NoSuchProcess:
                    pass
            if ready.exists():
                for pid in ready.read_text().split(","):
                    try:
                        processes.append(psutil.Process(int(pid)))
                    except psutil.NoSuchProcess:
                        pass
            terminate_processes(processes)


@pytest.mark.skipif(os.name != "posix", reason="separate POSIX sessions reproduce the recommendation worker tree")
@pytest.mark.parametrize("exit_during_timeout", [False, True])
@pytest.mark.parametrize("sample_worker", [False, True])
def test_cli_smoke_output_does_not_wait_for_an_orphaned_worker(
    create_charts_module, monkeypatch, tmp_path, exit_during_timeout, sample_worker
):
    """Wait for registered workers even when their supervisor dies before the first sample."""
    import psutil

    from aisim.supervision import _GRACE_SECONDS, terminate_processes

    ready = tmp_path / "worker-pid"
    launch = tmp_path / "launch-worker"
    worker = (
        "import os, sys, time; from pathlib import Path; "
        "print('worker started', flush=True); print('worker diagnostic', file=sys.stderr, flush=True); "
        f"pending = Path({str(ready.with_suffix('.tmp'))!r}); "
        "pending.write_text(str(os.getpid())); "
        f"pending.replace({str(ready)!r}); time.sleep(120)"
    )
    supervisor = (
        "import sys, time; from pathlib import Path; from aisim.supervision import run_process; "
        "from aisim.config.common import ResourceConfig\n"
        f"while not Path({str(launch)!r}).exists(): time.sleep(0.01)\n"
        f"run_process([sys.executable, '-c', {worker!r}], policy=ResourceConfig())"
    )
    processes = []
    trees = []
    drain_started = []
    real_monotonic = time.monotonic

    class ObservedTree(create_charts_module.OwnedTree):
        def __init__(self, process):
            super().__init__(process)
            trees.append(self)

        def sample(self):
            rss = super().sample()
            launch.touch()
            return rss

    class SmokeProcess(subprocess.Popen):
        def wait(self, timeout=None):
            if timeout is not None and timeout <= 0.1 and not drain_started:
                deadline = time.monotonic() + 15
                while not ready.exists() and self.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert ready.exists(), "supervised worker did not start"
                if len(processes) == 1:
                    processes.append(psutil.Process(int(ready.read_text())))
                    # Allow the chart's next poll to observe the worker while
                    # it is still a descendant, before killing its supervisor.
                    if sample_worker:
                        return super().wait(timeout=0.05)
                expired = None
                if exit_during_timeout:
                    with pytest.raises(subprocess.TimeoutExpired) as caught:
                        super().wait(timeout=0.05)
                    expired = caught.value
                    monkeypatch.setattr(create_charts_module, "monotonic", lambda: real_monotonic() + 240)
                self.kill()  # bypass the real supervisor's cleanup
                super().wait(timeout=5)
                assert processes[-1].ppid() != self.pid
                assert (processes[-1].pid in {pid for pid, _ in trees[0].known}) == sample_worker
                drain_started.append(time.monotonic())
                if expired is not None:
                    raise expired
            return super().wait(timeout=timeout)

    def popen(cmd, **kwargs):
        process = SmokeProcess([sys.executable, "-c", supervisor], **kwargs)
        processes.append(psutil.Process(process.pid))
        return process

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    monkeypatch.setattr(create_charts_module, "OwnedTree", ObservedTree)
    try:
        cmd, ok, out, err = create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.21")
        assert not ok
        assert "worker started" in out and "worker diagnostic" in err
        assert ("timed out after 240s" in err) == exit_during_timeout
        # The killed supervisor's worker is reparented. Where its new parent
        # never reaps it (a container whose PID 1 is not an init), it stays a
        # zombie and cleanup spends both termination grace periods on it.
        assert time.monotonic() - drain_started[0] < 3 + 2 * _GRACE_SECONDS
        for process in processes:
            try:
                assert process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
            except psutil.NoSuchProcess:
                pass
        assert not Path(cmd[cmd.index("--config") + 1]).parent.exists()
    finally:
        terminate_processes(processes)


@pytest.mark.skipif(os.name != "posix", reason="launch registration uses inherited POSIX file descriptors")
@pytest.mark.parametrize("pause_after_record", [False, True])
def test_cli_smoke_waits_for_registration_after_supervisor_dies_inside_launch(
    create_charts_module, monkeypatch, tmp_path, pause_after_record
):
    """Retain orphan ownership even if the worker pauses before closing its writer."""
    import psutil

    from aisim.supervision import _REGISTER_WORKER, terminate_processes

    ready = tmp_path / "registering-worker"
    launch = tmp_path / "launch"
    release = tmp_path / "register"
    running = tmp_path / "running"
    barrier = (
        "import os, time; from pathlib import Path\n"
        f"Path({str(ready)!r}).write_text(str(os.getpid()))\n"
        f"while not Path({str(release)!r}).exists(): time.sleep(0.01)\n"
    )
    bootstrap = (
        _REGISTER_WORKER.replace("os.close(fd)", barrier + "os.close(fd)")
        if pause_after_record
        else barrier + _REGISTER_WORKER
    )
    workload = f"import time; from pathlib import Path; Path({str(running)!r}).touch(); time.sleep(120)"
    supervisor = f"""
import os
import sys
import time
from pathlib import Path
import aisim.supervision as supervision
from aisim.config.common import ResourceConfig
supervision._REGISTER_WORKER = {bootstrap!r}
real_popen = supervision.subprocess.Popen
def abandon(*args, **kwargs):
    real_popen(*args, **kwargs)
    os._exit(7)
supervision.subprocess.Popen = abandon
while not Path({str(launch)!r}).exists():
    time.sleep(0.01)
supervision.run_process([sys.executable, '-c', {workload!r}], policy=ResourceConfig())
"""
    processes = []
    real_popen = subprocess.Popen
    collect = create_charts_module._collect_smoke_workers

    class SmokeProcess(real_popen):
        def wait(self, timeout=None):
            if timeout is not None and timeout <= 0.1:
                launch.touch()
                # The chart's next sample runs after the supervisor exits.
                return super().wait(timeout=15)
            return super().wait(timeout=timeout)

    def popen(cmd, **kwargs):
        process = SmokeProcess([sys.executable, "-c", supervisor], **kwargs)
        processes.append(psutil.Process(process.pid))
        return process

    def collect_after_exit(registration, descendants, process_groups):
        deadline = time.monotonic() + 15
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists(), "worker did not reach its registration barrier"
        worker = psutil.Process(int(ready.read_text()))
        processes.append(worker)
        assert worker.ppid() != processes[0].pid
        assert worker.pid not in {p.pid for p in descendants}
        assert not running.exists()
        if not pause_after_record:
            release.touch()
        collect(registration, descendants, process_groups)
        assert worker.pid in process_groups
        while not running.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert running.exists(), "registered workload did not start"

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    monkeypatch.setattr(create_charts_module, "_collect_smoke_workers", collect_after_exit)
    try:
        cmd, ok, _, err = create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.23")
        assert not ok
        if pause_after_record:
            assert "smoke worker launch registration did not finish" in err
            assert not running.exists()
        else:
            assert running.exists()
        for process in processes:
            try:
                assert process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
            except psutil.NoSuchProcess:
                pass
        assert not Path(cmd[cmd.index("--config") + 1]).parent.exists()
    finally:
        release.touch()
        if ready.exists():
            try:
                processes.append(psutil.Process(int(ready.read_text())))
            except psutil.NoSuchProcess:
                pass
        terminate_processes(processes)


@pytest.mark.skipif(os.name != "posix", reason="supervisor death reparents detached POSIX workers")
@pytest.mark.parametrize("launch_after_discovery", [False, True])
@pytest.mark.parametrize("sample_worker", [False, True])
def test_cli_smoke_supervisor_exit_stops_late_pool_children(
    create_charts_module, monkeypatch, tmp_path, launch_after_discovery, sample_worker
):
    """Stop pool children launched after either the last sample or final discovery."""
    import psutil

    from aisim.supervision import terminate_processes

    ready = tmp_path / "resource-worker-pid"
    worker_launch = tmp_path / "launch-resource-worker"
    launch = tmp_path / "launch-pool"
    pool_ready = tmp_path / "pool-worker-pid"
    worker_script = tmp_path / "resource_worker.py"
    worker_script.write_text(
        f"""
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def record_pid(path):
    pending = path.with_suffix('.tmp')
    pending.write_text(str(os.getpid()))
    pending.replace(path)

def replay():
    record_pid(Path({str(pool_ready)!r}))
    time.sleep(120)

if __name__ == '__main__':
    record_pid(Path({str(ready)!r}))
    while not Path({str(launch)!r}).exists():
        time.sleep(0.01)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
        pool.submit(replay).result()
"""
    )
    supervisor = (
        "import sys, time; from pathlib import Path; from aisim.supervision import run_process; "
        "from aisim.config.common import ResourceConfig\n"
        f"while not Path({str(worker_launch)!r}).exists(): time.sleep(0.01)\n"
        f"run_process([sys.executable, {str(worker_script)!r}], policy=ResourceConfig())"
    )
    processes = []
    trees = []
    killed = []
    real_killpg = os.killpg

    def launch_pool():
        resource_worker = processes[1]
        launch.touch()
        deadline = time.monotonic() + 15
        while not pool_ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pool_ready.exists(), "pool worker did not start"
        children = resource_worker.children(recursive=True)
        processes.extend(children)
        assert int(pool_ready.read_text()) in {p.pid for p in children}
        assert any("multiprocessing.resource_tracker" in " ".join(p.cmdline()) for p in children)
        assert not {p.pid for p in children}.intersection(pid for pid, _ in trees[0].known)

    def killpg(pgid, sig):
        if launch_after_discovery and pgid == processes[1].pid and sig == signal.SIGSTOP and not launch.exists():
            # This is after cleanup's children.update(...) loop, with the
            # supervisor's group retired and the worker's own session still live.
            # The freeze must capture the pool before terminating its owner.
            assert killed and not launch.exists()
            launch_pool()
        return real_killpg(pgid, sig)

    class ObservedTree(create_charts_module.OwnedTree):
        def __init__(self, process):
            super().__init__(process)
            trees.append(self)

        def sample(self):
            rss = super().sample()
            worker_launch.touch()
            return rss

    class SmokeProcess(subprocess.Popen):
        def wait(self, timeout=None):
            if timeout is not None and timeout <= 0.1 and not killed:
                deadline = time.monotonic() + 15
                while not ready.exists() and self.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert ready.exists(), "resource worker did not start"
                resource_worker = psutil.Process(int(ready.read_text()))
                sampled = resource_worker.pid in {pid for pid, _ in trees[0].known}
                if sampled or not sample_worker:
                    assert sampled == sample_worker
                    assert not resource_worker.children(), "pool must start after the last chart sample"
                    assert os.getpgid(resource_worker.pid) != self.pid
                    processes.append(resource_worker)
                    if not launch_after_discovery:
                        launch_pool()
                    self.kill()  # Prevent the real supervisor from closing its worker tree.
                    super().wait(timeout=5)
                    assert resource_worker.ppid() != self.pid
                    killed.append(True)
            return super().wait(timeout=timeout)

    def popen(cmd, **kwargs):
        process = SmokeProcess([sys.executable, "-c", supervisor], **kwargs)
        processes.append(psutil.Process(process.pid))
        return process

    monkeypatch.setattr(create_charts_module.subprocess, "Popen", popen)
    monkeypatch.setattr(create_charts_module, "OwnedTree", ObservedTree)
    monkeypatch.setattr(create_charts_module.os, "killpg", killpg)
    try:
        _, ok, _, _ = create_charts_module.run_cli_smoke_test("h200_sxm", "sglang", "0.5.23")
        assert killed and launch.exists() and not ok
        for process in processes:
            try:
                assert process.status() in {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}, process.cmdline()
            except psutil.NoSuchProcess:
                pass
    finally:
        # Retain ownership of every late child even when the regression fails.
        for process in list(processes):
            try:
                processes.extend(process.children(recursive=True))
            except psutil.NoSuchProcess:
                pass
        terminate_processes(processes)


@pytest.mark.skipif(os.name != "posix", reason="process-group ownership is a POSIX contract")
@pytest.mark.parametrize("reuse_at", ["escalation", "scan"])
def test_cli_smoke_cleanup_retires_recycled_process_groups(create_charts_module, monkeypatch, reuse_at):
    """A replacement job must receive neither group signals nor per-PID cleanup."""
    charts = create_charts_module

    class Identity:
        def __init__(self, pid):
            self.pid = pid
            self.running = True
            self.stopped = False

        def is_running(self):
            return self.running

        def children(self, recursive=False):
            return []

        def kill(self):
            pass

        def status(self):
            return charts.psutil.STATUS_STOPPED if self.stopped else charts.psutil.STATUS_SLEEPING

    root, worker, other_worker = [Identity(pid) for pid in (100001, 100002, 100003)]
    replacement = Identity(worker.pid)
    root.running = False  # The supervisor has already exited and been reaped.
    process = types.SimpleNamespace(pid=root.pid, poll=lambda: 7, wait=lambda timeout: 7)
    tree = types.SimpleNamespace(
        root=root, known={(p.pid, 1.0): p for p in (root, worker, other_worker)}, sample=lambda: None
    )
    replacement_signals = []
    terminated = []
    scanned = []
    final_scan = []

    def killpg(pgid, sig):
        if pgid == worker.pid and not worker.running:
            replacement_signals.append(sig)
        if sig == signal.SIGSTOP:
            for owner in (worker, other_worker):
                if owner.pid == pgid:
                    owner.stopped = True
        if pgid == other_worker.pid and sig == signal.SIGKILL:
            final_scan.append(True)

    def terminate(processes):
        terminated.extend(processes)
        if reuse_at == "escalation":
            # Model reaping the old group after TERM, during the grace waits.
            worker.running = False

    def process_iter():
        if final_scan:
            scanned.append(True)
            worker.running = False
            return iter([replacement])
        return iter([worker, other_worker])

    monkeypatch.setattr(charts.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(charts.os, "killpg", killpg)
    monkeypatch.setattr(charts, "terminate_processes", terminate)
    monkeypatch.setattr(charts.psutil, "process_iter", process_iter)
    charts._close_smoke_process(process, tree)

    assert not replacement_signals, "escalation signalled a recycled group ID"
    assert scanned, "the final scan must still handle the other owned group"
    assert replacement not in terminated, "group-ID reuse is not process ownership"


# --- main()'s changed-file parser: family-first (6-part) paths --------------
#
# main() groups PR-changed files by (system, backend, version) before calling
# create_charts(). The legacy branch only recognizes 5-part
# data/<system>/<backend>/<version>/<file> paths; family-first layout paths
# are one segment longer (data/<system>/<family>/<backend>/<version>/<file>).
# These tests drive main() end-to-end (mocking out git plumbing and the real
# create_charts()) to confirm the 6-part branch is wired up.


def _run_main_with_changed_files(create_charts_module, tmp_path, monkeypatch, changed_files):
    monkeypatch.setattr(create_charts_module, "get_changed_files", lambda base, head: changed_files)
    monkeypatch.setattr(create_charts_module, "get_csv_to_parquet_conversion_files", lambda base, head: set())
    monkeypatch.setattr(create_charts_module, "_systems_data_root", lambda: str(tmp_path))

    calls = []

    def fake_create_charts(backend, backend_version, system, perf_files, output_dir, output_md_file):
        calls.append((system, backend, backend_version, sorted(perf_files)))

    monkeypatch.setattr(create_charts_module, "create_charts", fake_create_charts)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "create_charts.py",
            "--output-dir",
            str(tmp_path / "charts_output"),
            "--output-md-file",
            str(tmp_path / "comment.md"),
        ],
    )

    create_charts_module.main()
    return calls


def test_main_parses_family_layout_changed_file(create_charts_module, tmp_path, monkeypatch):
    """A 6-part data/<system>/<family>/<backend>/<version>/<file> changed path is
    parsed and grouped exactly like the 5-part legacy branch."""
    changed_file = f"{create_charts_module.SYSTEMS_PREFIX}data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet"

    calls = _run_main_with_changed_files(create_charts_module, tmp_path, monkeypatch, [changed_file])

    assert calls == [("h200_sxm", "sglang", "0.5.14", ["gemm_perf.parquet"])]


def test_main_skips_nccl_family_layout_changed_file(create_charts_module, tmp_path, monkeypatch):
    """The 6-part branch mirrors the legacy branch's nccl/oneccl pseudo-backend
    skip: nccl/oneccl perf files are ignored, matching how the 5-part branch
    treats data/<system>/nccl/<version>/nccl_perf.parquet."""
    changed_file = f"{create_charts_module.SYSTEMS_PREFIX}data/h200_sxm/comm/nccl/2.20/nccl_perf.parquet"

    calls = _run_main_with_changed_files(create_charts_module, tmp_path, monkeypatch, [changed_file])

    assert calls == []


def test_main_suppresses_family_layout_incomplete_dir(create_charts_module, tmp_path, monkeypatch):
    """An INCOMPLETE.txt marker in the FAMILY dir the changed file lives in
    (data_root/system/family/backend/version) suppresses that entry, same as
    the legacy branch's INCOMPLETE.txt check."""
    changed_file = f"{create_charts_module.SYSTEMS_PREFIX}data/h200_sxm/gemm/sglang/0.5.14/gemm_perf.parquet"
    incomplete_dir = tmp_path / "h200_sxm" / "gemm" / "sglang" / "0.5.14"
    incomplete_dir.mkdir(parents=True)
    (incomplete_dir / "INCOMPLETE.txt").write_bytes(b"")

    calls = _run_main_with_changed_files(create_charts_module, tmp_path, monkeypatch, [changed_file])

    assert calls == []


def test_main_legacy_changed_path_ignores_family_dir_incomplete_marker(create_charts_module, tmp_path, monkeypatch):
    """A 5-part (legacy-shaped) changed path validates INCOMPLETE.txt against
    the exact legacy dir. An INCOMPLETE.txt in a SIBLING family dir of the same
    (backend, version) — even one holding more perf files — must not suppress
    the legacy change."""
    changed_file = f"{create_charts_module.SYSTEMS_PREFIX}data/h200_sxm/sglang/0.5.14/gemm_perf.parquet"
    _touch(tmp_path, "h200_sxm/sglang/0.5.14/gemm_perf.parquet")  # clean legacy dir
    # Family dir with MORE perf files than the legacy dir, marked INCOMPLETE.
    _touch(tmp_path, "h200_sxm/attention/sglang/0.5.14/context_attention_perf.parquet")
    _touch(tmp_path, "h200_sxm/attention/sglang/0.5.14/generation_attention_perf.parquet")
    _touch(tmp_path, "h200_sxm/attention/sglang/0.5.14/INCOMPLETE.txt")

    calls = _run_main_with_changed_files(create_charts_module, tmp_path, monkeypatch, [changed_file])

    assert calls == [("h200_sxm", "sglang", "0.5.14", ["gemm_perf.parquet"])]


def test_main_legacy_changed_path_suppressed_by_legacy_incomplete_marker(create_charts_module, tmp_path, monkeypatch):
    """The converse: an INCOMPLETE.txt in the exact legacy dir suppresses the
    5-part changed path even when clean, larger family dirs exist for the same
    (backend, version)."""
    changed_file = f"{create_charts_module.SYSTEMS_PREFIX}data/h200_sxm/sglang/0.5.14/gemm_perf.parquet"
    _touch(tmp_path, "h200_sxm/sglang/0.5.14/gemm_perf.parquet")
    _touch(tmp_path, "h200_sxm/sglang/0.5.14/INCOMPLETE.txt")
    _touch(tmp_path, "h200_sxm/attention/sglang/0.5.14/context_attention_perf.parquet")
    _touch(tmp_path, "h200_sxm/attention/sglang/0.5.14/generation_attention_perf.parquet")

    calls = _run_main_with_changed_files(create_charts_module, tmp_path, monkeypatch, [changed_file])

    assert calls == []
