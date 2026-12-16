# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared notice for the CLI and Python download paths."""

import sys
from threading import Lock

NOTICE = (
    "NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with "
    "external materials. Those retrieved materials are not distributed with this software and are "
    "governed solely by separate terms, conditions and licenses. You are solely responsible for "
    "finding, reviewing and complying with all applicable terms, conditions, and licenses, and for "
    "verifying the security, integrity and suitability of any retrieved materials for your specific "
    'use case. This software is provided "AS IS", without warranty of any kind. The author makes no '
    "representations or warranties regarding any retrieved materials, and assumes no liability for "
    "any losses, damages, liabilities or legal consequences from your use or inability to use this "
    "software or any retrieved materials. Use this software and the retrieved materials at your own "
    "risk."
)

_lock = Lock()
_shown = False


def show_external_materials_notice() -> None:
    """Finish displaying the notice before any concurrent downloader proceeds."""
    global _shown
    with _lock:
        if _shown or sys.stderr is None:
            return
        # The CLI root logger writes to stdout and library callers can filter logs.
        sys.stderr.write(NOTICE + "\n")
        sys.stderr.flush()
        _shown = True
