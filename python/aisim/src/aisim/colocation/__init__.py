# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Size LLM engines on shares of a GPU, or on whole GPUs, and pack them onto GPUs.

This package is the Python front end of ``crates/core/src/colocation``.
Python reads the config and the curve files, fills the two defaults a file
may leave out, calls the Rust core and presents the result. Every decision
is made in Rust.

``plan``, ``admit`` and ``evaluate`` take the path of a config file or the
same content as a mapping and return the parsed response. See
``docs/perf-model/methods/gpu-colocation.md``.
"""

from .api import REPORT_SCHEMA, admit, evaluate, execute, plan, prepared, report
from .loader import PreparedRequest, load_config, prepare

__all__ = [
    "REPORT_SCHEMA",
    "PreparedRequest",
    "admit",
    "evaluate",
    "execute",
    "load_config",
    "plan",
    "prepare",
    "prepared",
    "report",
]
