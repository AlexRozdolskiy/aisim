# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MLA kernel names are not dense attention overrides."""

import pytest

from aisim_core.sdk.attention_lanes import resolve_attention_override_lanes
from aisim_core.sdk.errors import UnsupportedAttentionBackendError

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("backend", ["flashmla", "trtllm_mla"])
def test_mla_kernel_names_stay_rejected_as_dense_attention_overrides(backend):
    """``flashmla`` and ``trtllm_mla`` select an MLA kernel; SGLang has no dense table under those names."""
    with pytest.raises(UnsupportedAttentionBackendError):
        resolve_attention_override_lanes("sglang", backend)
