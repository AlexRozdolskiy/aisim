# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where production operation data lives now that the wheel and source tree no longer package it.

The tools in this directory and the prediction-regression gate read ``<systems root>/data``. That root is the one
named by ``AISIM_SYSTEMS_PATH`` when set, otherwise the default systems root composed from the pinned
op-latency dataset (downloaded into the data cache on first use, ``AISIM_DATA_OFFLINE=1`` for a warm cache only).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path


@cache
def _environment_reader() -> Callable[[], str | None]:
    """Cache the reader and its warning state, never the environment value."""
    src = Path(__file__).resolve().parents[2] / "src"
    if find_spec("aisim_core") is None:
        # A standalone checkout also supplies default_systems_path when no root is set.
        sys.path.append(str(src))
    try:
        from aisim_core.sdk.systems_env import systems_path_from_env
    except ModuleNotFoundError as exc:
        if exc.name not in {"aisim_core.sdk", "aisim_core.sdk.systems_env"}:
            raise
        # An older installed package owns its import path. Load just the checkout's stdlib-only helper.
        return run_path(str(src / "aisim_core" / "sdk" / "systems_env.py"))["systems_path_from_env"]
    return systems_path_from_env


def systems_root() -> Path:
    """The systems root the SDK reads by default (never a path inside the source tree)."""
    systems_path_from_env = _environment_reader()
    configured = systems_path_from_env()
    if configured is not None:
        if not configured:
            raise ValueError("the configured systems path is empty; unset it to use the default root")
        return Path(configured)
    from aisim_core.data.default_systems import default_systems_path

    return Path(default_systems_path())


def op_data_root(explicit: Path | str | None = None) -> Path:
    """``explicit`` when given (a ``--data-root`` flag), otherwise ``<systems root>/data``."""
    return Path(explicit) if explicit is not None else systems_root() / "data"
