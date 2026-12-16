# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Required (query heads, KV heads) probes for the 128-wide attention charts."""

_VR_BUILDS = {
    "sglang": "0.5.22.post1097+g86f72e5.cu134.20261028",
    "vllm": "0.33.0rc1.dev806+ga2bcb5657.20261105",
}


def attention_head_pairs(
    system: str, backend: str, version: str, *, generation: bool = False
) -> tuple[tuple[int, int], ...]:
    """Keep the required grid independent of the rows present at validation time."""
    if system == "vr_nvl72" and backend in _VR_BUILDS and version == _VR_BUILDS[backend]:
        # Both Rubin collections cover GQA with 1 and 2 KV heads at head_dim=128.
        # Keep the 32-head interpolation probes and also exercise the measured 4/8/16-head points.
        pairs = ((4, 1), (8, 1), (16, 1), (32, 1), (32, 2))
        include_mha = backend == "sglang"
    else:
        pairs = ((32, 1), (32, 2), (32, 4), (32, 8))
        include_mha = True
    # Generation charts use SILICON GQA only. Context uses the MHA key (n == n_kv) where collected.
    return pairs + ((32, 32),) if include_mha and not generation else pairs
