# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Field layout of the structured step estimate."""

from dataclasses import fields

import pytest

from aisim_core.sdk.performance_result import MoECommFallback
from aisim_core.sdk.step_estimate import StepEstimate

pytestmark = pytest.mark.unit


def test_step_estimate_preserves_existing_positional_field_order() -> None:
    original_fields = [
        "latency_ms",
        "energy_wms",
        "component_latency_ms",
        "component_energy_wms",
        "per_op_latency_ms",
        "per_op_source",
        "context_tokens",
        "num_decode_requests",
        "num_decode_query_tokens",
        "moe_comm_fallbacks",
    ]
    assert [field.name for field in fields(StepEstimate)][: len(original_fields)] == original_fields
    original_values = (
        12.5,
        50.0,
        {"context": 4.0},
        {"context": 16.0},
        {"gemm": 3.0},
        {"gemm": "silicon"},
        4096,
        7,
        14,
        (MoECommFallback("context", "deepep_ht", 32, 8, 8, 1),),
    )
    estimate = StepEstimate(*original_values)
    assert tuple(getattr(estimate, name) for name in original_fields) == original_values
    assert estimate.per_op_energy_wms == {}
    assert estimate.covered_latency_ms == 0.0
