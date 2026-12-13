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


def test_compiled_worker_payload_carries_the_controls_into_the_engine_config():
    from aisim.compiler import _worker_engine_args
    from aisim.config.engine import EnginePredictionConfig
    from aisim.runner import materialize_engine_launch_config

    engine = EnginePredictionConfig(
        model="Qwen/Qwen3-32B",
        hardware="h200_sxm",
        backend="vllm",
        workers={
            "aggregated": {
                "scheduler": {
                    "max_sequences": 8,
                    "max_active_sequences": 2,
                    "prefill_schedule_interval": 96,
                    "local_prefill_cadence": True,
                }
            }
        },
    )
    payload = _worker_engine_args(engine, engine.workers.aggregated, "agg", transfer_bytes_per_token=None)
    assert payload["max_num_active_seqs"] == 2
    assert payload["local_prefill_cadence"] is True
    assert payload["prefill_schedule_interval"] == 96

    # The native engine config accepts the compiled fields, so the pass-through is end to end.
    launch = materialize_engine_launch_config(
        "vllm",
        "",
        {},
        {
            **payload,
            "num_gpu_blocks": 64,
            "max_model_len": 128,
            "timing_model": {"type": "fixed", "prefill_ms": 2.0, "decode_ms": 1.0},
        },
        "aggregated",
    )
    assert launch["engine"]["max_num_active_seqs"] == 2
    assert launch["engine"]["local_prefill_cadence"] is True

    default = EnginePredictionConfig(
        model="Qwen/Qwen3-32B", hardware="h200_sxm", backend="vllm", workers={"aggregated": {}}
    )
    plain = _worker_engine_args(default, default.workers.aggregated, "agg", transfer_bytes_per_token=None)
    assert "max_num_active_seqs" not in plain
    assert "local_prefill_cadence" not in plain
