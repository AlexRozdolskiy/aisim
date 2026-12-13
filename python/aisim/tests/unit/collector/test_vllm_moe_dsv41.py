# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 routing and expert-dtype resolution in the vLLM MoE collector (no GPU)."""

import importlib
import sys
from unittest import mock

import pytest

pytestmark = pytest.mark.unit

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


@pytest.fixture
def collect_moe(monkeypatch):
    """Import the collector module against stubbed torch and vLLM packages."""
    version = mock.MagicMock()
    version.__version__ = "0.33.0"
    monkeypatch.setitem(sys.modules, "torch", mock.MagicMock())
    monkeypatch.setitem(sys.modules, "vllm", mock.MagicMock())
    monkeypatch.setitem(sys.modules, "vllm.version", version)
    sys.modules.pop("collector.vllm.collect_moe", None)
    module = importlib.import_module("collector.vllm.collect_moe")
    yield module
    sys.modules.pop("collector.vllm.collect_moe", None)


def test_v41_routes_like_v4_with_the_swiglu_clamp(collect_moe):
    config = collect_moe._resolve_moe_runtime_config(MODEL, {})
    # Packaged text config: sqrtsoftplus scoring with the noaux_tc bias, float32 router logits.
    assert config["swiglu_limit"] == 10.0
    assert config["use_routing_bias"] is True
    assert config["router_logits_float32"] is True
    assert config["use_grouped_topk"] is False


def test_v41_expert_dtype_comes_from_the_checkpoint_quantization_config(collect_moe):
    # The V4.1 text config does not carry expert_dtype; the top-level quantization_config does.
    assert collect_moe._load_model_moe_config(MODEL).get("expert_dtype") is None
    assert collect_moe._checkpoint_expert_dtype(MODEL) == "fp4"
    assert collect_moe._checkpoint_quantization_block(MODEL) == [32, 32]


def test_v4_keeps_its_text_config_dtype_and_default_block(collect_moe):
    assert collect_moe._checkpoint_expert_dtype("deepseek-ai/DeepSeek-V4-Flash") == "fp4"
    assert collect_moe._checkpoint_quantization_block("deepseek-ai/DeepSeek-V4-Flash") == [128, 128]


def test_v41_model_types_are_in_the_v4_moe_family(collect_moe):
    assert set(collect_moe._DSV41_MODEL_TYPES) <= set(collect_moe._DSV4_MOE_MODEL_TYPES)
