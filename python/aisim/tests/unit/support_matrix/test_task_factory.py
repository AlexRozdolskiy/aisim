# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from tools.support_matrix import support_matrix as support_matrix_module
from tools.support_matrix.support_matrix import SupportMatrix, TestConstraints

from aisim_core.sdk import common
from aisim_core.sdk.backends.factory import get_backend
from aisim_core.sdk.config import RuntimeConfig
from aisim_core.sdk.models import get_model
from aisim_core.sdk.perf_database import get_database_view, get_latest_database_version

pytestmark = pytest.mark.unit

V41_FLASH = "deepseek-ai/DeepSeek-V4.1-Flash"
# One four-GPU worker: attention TP4 with expert parallelism 4.
TP4_EP4_WORKER = (4, 1, 1, 1, 4, 1)


def test_task_uses_silicon_database_mode(monkeypatch):
    captured_kwargs = {}

    class FakeTask:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.setattr(support_matrix_module, "MatrixTask", FakeTask)

    SupportMatrix._create_task(
        mode="agg",
        model="Qwen/Qwen3-0.6B",
        system="b200_sxm",
        backend="sglang",
        version="0.5.12",
        constraints=TestConstraints(total_gpus=4, isl=256, osl=256, prefix=128, ttft=1500.0, tpot=50.0),
    )

    assert captured_kwargs["database_mode"] == common.DatabaseMode.SILICON.name
    # The engine backend is hardcoded inside _create_task (host-independence pin).
    assert captured_kwargs["engine_step_backend"] == "rust"


@pytest.mark.timeout(90)
@pytest.mark.parametrize("total_gpus", [4, 32])
def test_v41_agg_task_enumerates_and_prices_the_tp4_ep4_worker(total_gpus):
    """DeepSeek-V4.1 is a MoE family: its automatic MoE widths reach a priced TP4 x EP4 worker.

    Building the model alone does not show this; the worker has to be enumerated,
    pass the width rule and be priced.
    """
    version = get_latest_database_version(system="gb300", backend="sglang")
    task = SupportMatrix._create_task(
        mode="agg",
        model=V41_FLASH,
        system="gb300",
        backend="sglang",
        version=version,
        constraints=TestConstraints(total_gpus=total_gpus, isl=1024, osl=128, prefix=0, ttft=2000.0, tpot=30.0),
        database_mode="SOL",
    )

    assert TP4_EP4_WORKER in [tuple(topology) for topology in task.iter_parallel("agg")]
    # A width that the MoE sizes do not match raises "Parallelism width mismatch" here.
    model_config = task.build_model_config(role="agg", parallel=TP4_EP4_WORKER)

    database = get_database_view("gb300", "sglang", version, database_mode="SOL", allow_missing_data=True)
    summary = get_backend("sglang").find_best_agg_result_under_constraints(
        get_model(V41_FLASH, model_config, "sglang"),
        database,
        RuntimeConfig(isl=1024, osl=128, ttft=2000.0, tpot=30.0),
    )
    best = summary.get_summary_df().iloc[0]
    assert (best["tp"], best["pp"], best["dp"], best["moe_tp"], best["moe_ep"]) == TP4_EP4_WORKER[:5]
    assert best["num_total_gpus"] == 4
    assert 0 < best["ttft"] <= 2000.0
    assert 0 < best["tpot"] <= 30.0
