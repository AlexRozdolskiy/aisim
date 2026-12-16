# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skip a parity case that needs a model configuration AISim does not distribute when it is not supplied.

The hooks and the fixture live with the package tests; pytest registers them here by name. Full CI restores the
configurations, so every case runs there.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_spec = spec_from_file_location(
    "aisim_private_test_configs", Path(__file__).resolve().parents[4] / "python/aisim/tests/private_configs.py"
)
_module = module_from_spec(_spec)
_spec.loader.exec_module(_module)
_private_configs_are_not_downloaded = _module._private_configs_are_not_downloaded
needs_model_config = _module.needs_model_config
pytest_make_collect_report = _module.pytest_make_collect_report
pytest_runtest_call = _module.pytest_runtest_call
pytest_runtest_setup = _module.pytest_runtest_setup
