# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Power published by a backend's constrained aggregate search."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from aisim_core.sdk import common
from aisim_core.sdk.backends.factory import get_backend
from aisim_core.sdk.config import RuntimeConfig
from aisim_core.sdk.inference_summary import InferenceSummary

pytestmark = pytest.mark.unit


def _candidate_summary(runtime_config: RuntimeConfig, *, power_w: float | None) -> InferenceSummary:
    """One non-OOM single-GPU candidate that meets the SLA; a larger batch is faster."""
    bs = runtime_config.batch_size
    seq_s = bs * 10.0
    osl = runtime_config.osl
    row = {
        "model": "test-model",
        "isl": runtime_config.isl,
        "osl": osl,
        "prefix": 0,
        "concurrency": bs,
        "request_rate": seq_s,
        "bs": bs,
        "global_bs": bs,
        "ttft": 50.0,
        "tpot": 0.0,
        "seq/s": seq_s,
        "seq/s/gpu": seq_s,
        "tokens/s": seq_s * osl,
        "tokens/s/gpu": seq_s * osl,
        "tokens/s/user": osl / 1e-9,
        "request_latency": 50.0,
        "context_latency": 50.0,
        "generation_latency": 0.0,
        "num_total_gpus": 1,
        "tp": 1,
        "pp": 1,
        "dp": 1,
        "moe_tp": 1,
        "moe_ep": 1,
        "parallel": "tp1_pp1_dp1",
        "gemm": "bfloat16",
        "kvcache": "bfloat16",
        "fmha": "bfloat16",
        "moe": "none",
        "comm": "half",
        "memory": 10.0,
        "backend": "sglang",
        "version": "v1",
        "system": "test_system",
        "power_w": power_w,
    }
    summary = InferenceSummary(runtime_config=runtime_config)
    summary.set_oom(False)
    summary.set_summary_df(pd.DataFrame([row], columns=common.ColumnsStatic))
    return summary


@pytest.fixture
def runtime_config() -> RuntimeConfig:
    return RuntimeConfig(isl=4000, osl=500, ttft=2000.0, tpot=30.0)


@pytest.mark.parametrize("power_w", [None, float("nan"), 325.25])
def test_agg_optimization_e2e_power_matches_selected_row(monkeypatch, runtime_config, power_w):
    backend = get_backend("vllm")

    def candidate(model, database, runtime_config, **kwargs):
        # Enumeration visits the slower numeric candidate first. Selection
        # must take power from the faster row, including NaN in mixed tables.
        return _candidate_summary(runtime_config, power_w=power_w if runtime_config.batch_size == 2 else 100.0)

    monkeypatch.setattr(backend, "run_agg", candidate)

    summary = backend.find_best_agg_result_under_constraints(
        SimpleNamespace(encoder_config=None), MagicMock(), runtime_config, max_batch_size=2
    )

    assert summary.get_summary_df().iloc[0]["bs"] == 2
    if pd.isna(power_w):
        assert summary.get_e2e_power_avg() is None
    else:
        assert summary.get_e2e_power_avg() == power_w


def test_agg_optimization_empty_results_have_no_power(runtime_config):
    backend = get_backend("vllm")

    summary = backend.find_best_agg_result_under_constraints(
        SimpleNamespace(encoder_config=None), MagicMock(), runtime_config, max_batch_size=0
    )

    assert summary.get_summary_df().empty
    assert summary.get_e2e_power_avg() is None
