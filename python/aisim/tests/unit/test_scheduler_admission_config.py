# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vLLM admission cap and local prefill cadence controls of the scheduler config."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from aisim.config.engine import SchedulerPredictionConfig, _validate_prediction_scheduler_backend

pytestmark = pytest.mark.unit


def _engine(backend: str, **scheduler):
    worker = SimpleNamespace(
        scheduler=SchedulerPredictionConfig(**scheduler), type="engine", kv_cache=None, parallelism=None
    )
    return SimpleNamespace(backend=backend, workers=SimpleNamespace(aggregated=worker, prefill=None, decode=None))


def test_defaults_leave_the_controls_off():
    scheduler = SchedulerPredictionConfig()
    assert scheduler.max_active_sequences is None
    assert scheduler.local_prefill_cadence is False


def test_controls_parse_for_vllm():
    scheduler = SchedulerPredictionConfig(
        max_active_sequences=2, prefill_schedule_interval=96, local_prefill_cadence=True
    )
    assert scheduler.max_active_sequences == 2
    assert scheduler.local_prefill_cadence is True
    _validate_prediction_scheduler_backend(
        _engine("vllm", max_active_sequences=2, prefill_schedule_interval=96, local_prefill_cadence=True)
    )


@pytest.mark.parametrize("field,value", [("max_active_sequences", 2), ("local_prefill_cadence", True)])
def test_controls_are_refused_for_other_backends(field, value):
    with pytest.raises(ValueError, match=f"scheduler.{field} is supported only for backend=vllm"):
        _validate_prediction_scheduler_backend(_engine("sglang", **{field: value}))


def test_cap_must_be_positive():
    with pytest.raises(ValidationError):
        SchedulerPredictionConfig(max_active_sequences=0)
