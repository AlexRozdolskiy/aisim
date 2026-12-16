# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from tools.sanity_check.attention_chart_profiles import attention_head_pairs

pytestmark = pytest.mark.unit

_SGLANG = "0.5.22.post1097+g86f72e5.cu134.20261028"
_VLLM = "0.33.0rc1.dev806+ga2bcb5657.20261105"


@pytest.mark.parametrize("backend,version", [("sglang", _SGLANG), ("vllm", _VLLM)])
def test_rubin_128_wide_attention_probes(backend, version):
    gqa = ((4, 1), (8, 1), (16, 1), (32, 1), (32, 2))
    assert attention_head_pairs("vr_nvl72", backend, version, generation=True) == gqa
    context = gqa + ((32, 32),) if backend == "sglang" else gqa
    assert attention_head_pairs("vr_nvl72", backend, version) == context


@pytest.mark.parametrize(
    "system,backend,version",
    [("b300_sxm", "vllm", _VLLM), ("vr_nvl72", "vllm", "new"), ("vr_nvl72", "trtllm", _SGLANG)],
)
def test_other_systems_and_builds_keep_the_full_grid(system, backend, version):
    gqa = ((32, 1), (32, 2), (32, 4), (32, 8))
    assert attention_head_pairs(system, backend, version, generation=True) == gqa
    assert attention_head_pairs(system, backend, version) == (*gqa, (32, 32))
