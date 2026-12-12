# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from aisim_core.sdk.backends.base_backend import BaseBackend
from aisim_core.sdk.config import RuntimeConfig
from aisim_core.sdk.utils import get_model_config_from_model_path

pytestmark = pytest.mark.unit

SCOUT = "meta-llama/Llama-4-Scout-17B-16E-Instruct"
MAVERICK = "meta-llama/Llama-4-Maverick-17B-128E-Instruct"


@pytest.mark.parametrize("model_id", [SCOUT, MAVERICK])
def test_llama4_one_1024px_image_is_nonzero_encoder_work(model_id):
    """One 1024x1024 image is 17 encoder sequences for Llama 4, not a text-only request."""
    enc = get_model_config_from_model_path(model_id)["extra_params"].vision_config
    runtime = RuntimeConfig(image_height=1024, image_width=1024, num_images_per_request=1)

    resolved = BaseBackend._encoder_workload_per_visual(runtime, enc)

    assert resolved.sequences_per_image == 17
    assert BaseBackend._visual_context_tokens_from_encoder_config(enc, runtime) == 17 * 144 + 16 + 3
