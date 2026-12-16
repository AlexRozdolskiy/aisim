# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Global pytest configuration and fixtures.

This file contains global fixtures and configurations shared across all test modules.
Module-specific fixtures are located in their respective conftest.py files:
- tests/unit/sdk/database/conftest.py - Database-related fixtures
"""

from __future__ import annotations

import logging
import os

import pytest

# pytest registers these hooks and this fixture by name: see tests/private_configs.py.
from tests.private_configs import (  # noqa: F401
    _private_configs_are_not_downloaded,
    needs_model_config,
    pytest_make_collect_report,
    pytest_runtest_call,
    pytest_runtest_setup,
)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--aic-engine-step-backend",
        choices=["rust"],
        default=None,
        help="Pin the engine-step backend env for the test run. 'rust' is the only "
        "value (the compiled engine is the only step executor).",
    )


def pytest_configure(config: pytest.Config) -> None:
    engine_step_backend = config.getoption("--aic-engine-step-backend")
    if engine_step_backend:
        os.environ["AICONFIGURATOR_ENGINE_STEP_BACKEND"] = engine_step_backend


@pytest.fixture(autouse=True)
def _restore_root_logger():
    """Undo root logger changes, such as those from an in-process CLI ``main()``.

    The CLI ``setup_logging`` replaces the root handlers with a handler bound to
    the current ``sys.stdout`` and lowers the root level. Under ``capsys`` that
    stream is closed after the test, so a handler left behind turns every later
    INFO record in the same process into "--- Logging error ---" on stderr.
    """
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture(autouse=True)
def _no_vllm_batch_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test without VLLM_BATCH_INVARIANT in the environment.

    Slurm passes the collector's setting into a vLLM probe. Tests that exercise its integer syntax and
    runtime effects set the value explicitly.
    """
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)


@pytest.fixture(autouse=True)
def _isolate_hf_model_cache(request, monkeypatch):
    """Keep unit tests off the user's Hugging Face model-metadata cache.

    Non-bundled model configs are cached under the AISim data cache. A unit test gets an empty cache of its own, so it
    neither reads nor pollutes the one on the machine running it.
    """
    if request.node.get_closest_marker("unit") is None:
        return
    from aisim_core.sdk import hf_model_files

    monkeypatch.setattr(
        hf_model_files, "default_cache_root", lambda: request.getfixturevalue("tmp_path") / "hf-model-configs"
    )


@pytest.fixture
def raw_data_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admit perf-data versions outside the queryable slots.

    For tests that pin one collection as a raw data coordinate (a version that
    ``systems/query_versions.yaml`` no longer lists) through a surface without
    an ``allow_unlisted_version`` parameter: model configs, the CLI, engine
    compilation. Request it with ``pytest.mark.usefixtures``.
    """
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")
