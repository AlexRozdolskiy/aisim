# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect AISim tests only where its standalone package is available."""

import json
import os
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

# Source-only tooling may inspect the repository before building the native
# extension. Ignore runtime suites until the standalone package is available.
try:
    _core_available = find_spec("aisim.runner") is not None
except ModuleNotFoundError:
    _core_available = False

try:
    _sweeper_available = find_spec("aisim.sweeper.config") is not None
except ModuleNotFoundError:
    _sweeper_available = False

# Tests that need a model configuration AISim does not distribute are skipped when it is not supplied. The hooks
# and the fixture live with the package tests; pytest registers them here by name.
_private_configs = Path(__file__).parents[1] / "python/aisim/tests/private_configs.py"
if _core_available and _private_configs.is_file():
    _spec = spec_from_file_location("aisim_private_test_configs", _private_configs)
    _module = module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    _private_configs_are_not_downloaded = _module._private_configs_are_not_downloaded
    needs_model_config = _module.needs_model_config
    pytest_make_collect_report = _module.pytest_make_collect_report
    pytest_runtest_call = _module.pytest_runtest_call
    pytest_runtest_setup = _module.pytest_runtest_setup

collect_ignore = []
if not _core_available:
    collect_ignore.extend(
        str(Path(__file__).parent / test_file)
        for test_file in (
            "test_aic.py",
            "test_host_offload_cli.py",
            "test_replay_cli.py",
            "test_runner.py",
            "test_traffic.py",
        )
    )
if not _sweeper_available:
    collect_ignore.append(str(Path(__file__).parent / "sweeper"))


@pytest.fixture
def raw_data_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admit perf-data versions outside the queryable slots.

    For tests that pin one collection as a raw data coordinate (a version that
    ``systems/query_versions.yaml`` no longer lists) through a surface without
    an ``allow_unlisted_version`` parameter: configs, the CLI, engine
    compilation. Request it with ``pytest.mark.usefixtures``.
    """
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")


@pytest.fixture
def supervised_child_budget(tmp_path: Path) -> str:
    """Return the ``_AISIM_SUPERVISED_BUDGET`` of an in-process CLI call.

    For tests that call the CLI as the supervisor's child, which is the only
    way it replays a workload with no known host memory peak. The test process
    stands in for both the child and its supervisor, so admission charges its
    memory twice. The limit therefore leaves the replay 4 GB beyond that
    charge: a fixed limit refuses the replay as ``resource_limited`` once the
    pytest worker itself has grown past about 1.6 GB. Set the value with
    ``monkeypatch.setenv``.
    """
    import psutil

    process_bytes = psutil.Process().memory_info().rss
    return json.dumps(
        {
            "supervisor_pid": os.getpid(),
            "memory_limit_bytes": 4_000_000_000 + 2 * process_bytes,
            "cpu_limit": 1,
            "reserved_host_memory_bytes": 1_000_000_000,
            "events_path": str(tmp_path / "events.jsonl"),
            "ready_path": str(tmp_path / "ready"),
        }
    )
