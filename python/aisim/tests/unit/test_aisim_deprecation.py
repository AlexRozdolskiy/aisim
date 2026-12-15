# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration-warning contract for the legacy AIC sweep entry points."""

import warnings

import pytest

from aisim.sdk import sweep

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _fresh_warning_state():
    before = set(sweep._warned_entry_points)
    sweep._warned_entry_points.clear()
    try:
        yield
    finally:
        sweep._warned_entry_points.clear()
        sweep._warned_entry_points.update(before)


@pytest.mark.parametrize("entry_point", [sweep.sweep_agg, sweep.sweep_disagg])
def test_each_legacy_sweeper_entry_point_warns_once_at_caller(entry_point) -> None:
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        with pytest.raises(TypeError):
            entry_point()
        with pytest.raises(TypeError):
            entry_point()

    assert len(captured) == 1
    warning = captured[0]
    assert warning.category is DeprecationWarning
    assert entry_point.__name__ in str(warning.message)
    assert "aisim.sweeper.Sweeper" in str(warning.message)
    assert "in the same package" in str(warning.message)
    assert "aiconfigurator` import namespace" not in str(warning.message)
    assert warning.filename == __file__
