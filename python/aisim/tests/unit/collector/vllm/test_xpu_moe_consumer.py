# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aisim_core.data.default_systems import default_systems_path
from aisim_core.sdk import common
from aisim_core.sdk.operations.moe import MoE
from aisim_core.sdk.perf_database import PerfDatabase

pytestmark = pytest.mark.unit


def _xpu_row(distribution, num_tokens, latency):
    """A moe_perf row with the columns collect_moe_xpu.py logs on B60."""
    return dict(
        framework="VLLM",
        version="0.28.0",
        device="Intel(R) Arc(TM) Pro B60 Graphics",
        op_name="moe",
        kernel_source="vllm_xpu_moe",
        moe_dtype="bfloat16",
        num_tokens=num_tokens,
        hidden_size=2048,
        inter_size=768,
        topk=8,
        num_experts=128,
        moe_tp_size=1,
        moe_ep_size=1,
        distribution=distribution,
        latency=latency,
        used_cuda_graph=True,
    )


def test_balanced_xpu_moe_rows_reach_the_moe_consumer(tmp_path):
    # Synthetic latencies: each routing distribution must read its own B60 rows.
    shutil.copy(Path(default_systems_path()) / "b60.yaml", tmp_path / "b60.yaml")
    data = tmp_path / "data/b60/vllm/0.28.0"
    data.mkdir(parents=True)
    rows = [
        _xpu_row(distribution, num_tokens, latency)
        for distribution, latency in (("balanced", 1.0), ("power_law_1.2", 2.0))
        for num_tokens in (1, 64, 1024)
    ]
    pq.write_table(pa.Table.from_pylist(rows), data / "moe_perf.parquet")
    db = PerfDatabase(
        "b60", "vllm", "0.28.0", str(tmp_path), database_mode="SILICON", shared_layer=False, strict_provenance=False
    )
    for distribution, expected in (("balanced", 1.0), ("power_law_1.2", 2.0)):
        op = MoE("moe", 1.0, 2048, 768, 8, 128, 1, 1, common.MoEQuantMode.bfloat16, distribution, 1, is_context=False)
        result = op._engine_query(db, x=64)
        assert result.source == "silicon"
        assert float(result) == pytest.approx(expected)
