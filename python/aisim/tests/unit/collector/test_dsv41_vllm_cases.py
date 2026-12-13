# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The V4.1 vLLM collector plan: which cases each cell's SM keeps."""

from __future__ import annotations

import pytest

from collector.op_plans import plan

pytestmark = pytest.mark.unit

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def _moe(backend, sm):
    return [case for case in plan("moe", backend, sm).cases if case.model_name == MODEL]


@pytest.mark.parametrize("sm", [90, 100, 103])
def test_vllm_plans_one_moe_label_for_the_routed_experts(sm):
    cases = _moe("vllm", sm)
    assert len(cases) == 39
    assert {case.moe_type for case in cases} == {"w4a8_mxfp4_mxfp8"}
    assert {(case.hidden_size, case.inter_size, case.topk, case.num_experts) for case in cases} == {
        (5120, 2304, 6, 384)
    }


def test_moe_label_is_not_planned_below_hopper_or_on_other_backends():
    assert _moe("vllm", 89) == []
    for backend in ("sglang", "trtllm"):
        for sm in (90, 100):
            assert _moe(backend, sm) == []


def test_other_models_keep_their_sm90_skip_of_the_mxfp8_label():
    cases = [c for c in plan("moe", "vllm", 90).cases if c.moe_type == "w4a8_mxfp4_mxfp8"]
    assert {case.model_name for case in cases} == {MODEL}
