# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Effective prefill input length of a model that nests its vision tower config."""

import pytest

from aisim_core.sdk import common
from aisim_core.sdk.backends.base_backend import BaseBackend
from aisim_core.sdk.config import RuntimeConfig

pytestmark = pytest.mark.unit


def test_effective_prefill_isl_counts_image_tokens_of_a_nested_vision_config(monkeypatch):
    vision_config = common.VisionEncoderConfig(
        depth=27,
        hidden_size=1152,
        num_heads=16,
        intermediate_size=4304,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=5120,
    )
    # Qwen3.5 keeps its language configuration in extra_params and nests the vision tower.
    qwen_config = common.Qwen35Config(
        layer_types=("full_attention",),
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        vision_config=vision_config,
    )
    monkeypatch.setattr(
        "aisim_core.sdk.utils.get_model_config_from_model_path",
        lambda _model_path: {"extra_params": qwen_config},
    )

    text_only = RuntimeConfig(isl=4000, osl=500)
    one_image = RuntimeConfig(isl=4000, osl=500, image_height=448, image_width=448, num_images_per_request=1)

    assert BaseBackend.effective_prefill_isl("Qwen/Qwen3.5-27B", text_only) == 4000
    # 448 / 16 / 2 = 14 merged patches a side: 196 image tokens beside the text.
    # An 8,000-token prefill budget therefore holds one such request, not two.
    assert BaseBackend.effective_prefill_isl("Qwen/Qwen3.5-27B", one_image) == 4196
