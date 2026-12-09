# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Python API of co-location planning: ``plan``, ``admit`` and ``evaluate``.

Each function takes a config (the path of a config file, or the same content
as a mapping), prepares the request and returns the parsed response of the
Rust core. The decisions are made in ``crates/core/src/colocation``.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from typing import Any

from .loader import PreparedRequest, load_config, prepare

REPORT_SCHEMA = "aisim-colocation-report/v1"

Config = str | os.PathLike[str] | Mapping[str, Any] | PreparedRequest


def plan(config: Config, *, base_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Size every model of a fleet and pack the workers onto GPUs.

    Returns the ``aisim-colocation-plan/v1`` response. A model that cannot be
    placed is part of the response, not an error.
    """
    return execute(prepared("plan", config, base_dir=base_dir))


def admit(config: Config, *, base_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Test one candidate worker against the residents of one GPU.

    Returns the ``aisim-colocation-admit/v1`` response. A candidate that is
    turned away is part of the response, not an error.
    """
    return execute(prepared("admit", config, base_dir=base_dir))


def evaluate(config: Config, *, base_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Size one worker at every measured share, with no GPU involved.

    Returns the ``aisim-colocation-evaluate/v1`` response. A worker with no
    admissible share is part of the response, not an error.
    """
    return execute(prepared("evaluate", config, base_dir=base_dir))


def prepared(command: str, config: Config, *, base_dir: str | os.PathLike[str] | None = None) -> PreparedRequest:
    """Prepare the request of one action from a config file path or a config mapping.

    ``base_dir`` is where a relative curve path of a mapping starts (the
    working directory when absent). A config file's curve paths start at the
    file's folder, so ``base_dir`` is refused with a path.
    """
    if isinstance(config, PreparedRequest):
        if config.command != command:
            raise ValueError(f"the request was prepared for colocate {config.command}, not {command}")
        return config
    if isinstance(config, Mapping):
        return prepare(command, config, base_dir=base_dir)
    if not isinstance(config, (str, os.PathLike)):
        raise ValueError(f"a config is a file path or a mapping, not {type(config).__name__}")
    if base_dir is not None:
        raise ValueError("base_dir applies to a config mapping; a config file's paths start at the file's folder")
    return load_config(command, config)


def execute(request: PreparedRequest) -> dict[str, Any]:
    """Send a prepared request to the Rust core and return the parsed response.

    A request the core rejects is a ``ValueError`` that names the path the
    config file wrote; a quantity it could not compute from a valid request
    is a ``RuntimeError``.
    """
    from .. import _runtime

    answer = getattr(_runtime, f"colocation_{request.command}_json")
    try:
        return json.loads(answer(json.dumps(request.request, allow_nan=False)))
    except ValueError as exc:
        # The line and column are in the JSON built here, and an evaluate file is the request's flat `candidate`.
        message = re.sub(r" at line \d+ column \d+", "", str(exc))
        flat = message.replace("evaluate request: candidate.", "evaluate request: ")
        raise ValueError(flat.replace("evaluate request: candidate:", "evaluate request: .:")) from None


def report(request: PreparedRequest, result: Mapping[str, Any]) -> dict[str, Any]:
    """The document ``aisim colocate`` writes and prints: the inputs, the request and the result."""
    return {
        "schema": REPORT_SCHEMA,
        "command": request.command,
        "inputs": request.inputs,
        "request": request.request,
        "result": dict(result),
    }
