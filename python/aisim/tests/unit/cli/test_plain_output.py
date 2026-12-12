# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for plain (non-TTY) output without ANSI escapes."""

from __future__ import annotations

import logging
import sys
from unittest.mock import MagicMock

import pytest

from aisim.logging_utils import setup_logging, use_plain_cli_output

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def mock_stdout_isatty(monkeypatch):
    mock = MagicMock(return_value=True)
    monkeypatch.setattr(sys.stdout, "isatty", mock)
    return mock


@pytest.fixture(autouse=True)
def _reset_logging_after_test(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    setup_logging(no_color=False)
    yield
    monkeypatch.delenv("NO_COLOR", raising=False)
    setup_logging(no_color=False)


@pytest.mark.parametrize("isatty", [True, False])
def test_use_plain_when_stdout_not_a_tty(mock_stdout_isatty, isatty):
    mock_stdout_isatty.return_value = isatty
    assert use_plain_cli_output() is not isatty


@pytest.mark.parametrize("nocolor_env_set", [True, False])
def test_use_plain_when_no_color_env_set(monkeypatch, nocolor_env_set):
    if nocolor_env_set:
        monkeypatch.setenv("NO_COLOR", "1")
    assert use_plain_cli_output() is nocolor_env_set


def test_colored_formatter_force_no_color_disables_colors():
    setup_logging(no_color=True)
    handler = logging.getLogger().handlers[0]
    assert handler.formatter.use_colors is False
    assert handler.formatter.force_no_color is True
    assert use_plain_cli_output() is True
