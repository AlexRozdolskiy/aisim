# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generator imports without the upper-layer modules of the legacy ``aisim.sdk`` package."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

# Runs in a fresh interpreter: another test of this session may already have
# loaded a legacy module. A name under ``aisim.sdk`` that is only an alias of a
# performance-model core module is that core module itself, so its ``__name__``
# differs from the name it was imported by. What remains are the legacy modules (and the
# packages that wrap core packages), none of which the generator may load.
_PROBE = """
import importlib
import json
import sys

for name in sys.argv[1:]:
    importlib.import_module(name)
legacy = [
    name
    for name, module in sys.modules.items()
    if name.startswith("aisim.sdk.") and name != "aisim.sdk._compat" and getattr(module, "__name__", name) == name
]
print(json.dumps({"loaded": sorted(sys.modules), "legacy": sorted(legacy)}))
"""


def _modules_loaded_by(*names: str) -> dict[str, list[str]]:
    result = subprocess.run([sys.executable, "-c", _PROBE, *names], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.splitlines()[-1])


@pytest.mark.parametrize(
    "module",
    [
        "aisim.generator.enumerate",
        "aisim.generator.module_bridge",
        "aisim.generator.api",
        "aisim.generator.naive",
    ],
)
def test_generator_module_imports_without_legacy_task(module: str) -> None:
    probe = _modules_loaded_by(module)

    assert module in probe["loaded"]
    assert probe["legacy"] == []
