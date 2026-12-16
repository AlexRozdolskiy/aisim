# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron Shortcut experts from moe.py and nvfp4__sm_10x__default/ops.py.

TensorRT-LLM commit: 4b604a2ad76358492413c6e04c6cb436a5d03d79.
"""

__compat__ = "trtllm==1.4.0rc7.dev202612120007"

import torch
from collector.helper import balanced_logits, benchmark_with_power, get_sm_version, log_perf, power_law_logits_v3
from collector.op_plans import plan_cases


def get_nemotron_shortcut_moe_test_cases():
    return plan_cases("nemotron_shortcut_moe", "trtllm", get_sm_version())


def run_nemotron_shortcut_moe(
    moe_dtype,
    token_counts,
    hidden_size,
    inter_size,
    topk,
    num_experts,
    moe_tp_size,
    moe_ep_size,
    distribution,
    power_law_alpha,
    model_name,
    kernel_source,
    *,
    perf_filename,
    device="cuda:0",
):
    from collector.trtllm.module_series import run_points
    from tensorrt_llm import __version__
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import (
        grouped_experts,
        grouped_quantized_experts,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default.ops import (
        Nvfp4Projection,
    )

    device = torch.device(device)
    torch.cuda.set_device(device)
    experts, inter = num_experts // moe_ep_size, inter_size // moe_tp_size
    if moe_dtype == "nvfp4" and (hidden_size % 64 or inter % 64):
        raise ValueError("FIXME(kernel-limit): NVFP4 expert K dimensions must be multiples of 64")
    if moe_dtype == "bfloat16":
        weights = 4 * experts * hidden_size * inter
    else:
        padded_inter = (inter + 127) // 128 * 128
        padded_hidden = (hidden_size + 127) // 128 * 128
        weights = experts * (padded_inter * hidden_size + padded_hidden * inter) * (0.5 + 1 / 16)
    free, _ = torch.cuda.mem_get_info(device)
    if weights >= free:
        raise RuntimeError(f"FIXME(kernel-limit): does not fit: expert weights need {weights:g} bytes, {free} free")

    if moe_dtype == "bfloat16" and kernel_source == "torch_grouped_mm_bf16":
        up = torch.randn(experts, inter, hidden_size, device=device, dtype=torch.bfloat16)
        down = torch.randn(experts, hidden_size, inter, device=device, dtype=torch.bfloat16)
    elif moe_dtype == "nvfp4" and kernel_source in (
        # TODO(trtllm-tolist-fix): once TRT-LLM merges fused variable-M NVFP4 MoE (removing counts.tolist() +
        # masked tile loop), add a version-routed collector lane calling the fused op under a single kernel_source
        # instead of benchmarking grouped_quantized_experts in separate eager/graph lanes.
        "flashinfer_masked_nvfp4_eager",
        "flashinfer_masked_nvfp4_graph",
    ):

        def projection(rows, cols):
            padded_rows = (rows + 127) // 128 * 128
            weights = torch.full((experts, padded_rows, cols // 2), 0x11, device=device, dtype=torch.uint8)
            scales = torch.full((experts, padded_rows * (cols // 16)), 0x38, device=device, dtype=torch.uint8)
            calibration = torch.ones(experts, device=device, dtype=torch.float32)
            return Nvfp4Projection(weights, scales, calibration, calibration, rows)

        up, down = projection(inter, hidden_size), projection(hidden_size, inter)
    else:
        raise ValueError(f"unsupported Shortcut MoE pair {moe_dtype!r}, {kernel_source!r}")

    def run_point(num_tokens, _prefix, _dry_run):
        need = num_tokens * (hidden_size + topk * (hidden_size + inter)) * 2
        free, _ = torch.cuda.mem_get_info(device)
        if need >= free:
            raise RuntimeError(f"FIXME(kernel-limit): does not fit: activations need {need} bytes, {free} free")
        if distribution == "balanced":
            logits = balanced_logits(num_tokens, num_experts, topk)
        elif distribution == "power_law":
            logits = power_law_logits_v3(num_tokens, num_experts, topk, moe_ep_size, power_law_alpha)
        else:
            raise ValueError(f"unknown expert distribution {distribution!r}")
        ids = torch.topk(logits, topk, dim=-1, sorted=False).indices.to(device=device, dtype=torch.int32)
        scores = torch.full((num_tokens, topk), 1.0 / topk, device=device, dtype=torch.float32)
        x = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
        if moe_dtype == "bfloat16":
            kernel = lambda: grouped_experts(x, ids, scores, up, down, 0, 16.0)
        else:
            kernel = lambda: grouped_quantized_experts(x, ids, scores, up, down, 0, 16.0)
        with benchmark_with_power(
            device, kernel, use_cuda_graph=kernel_source != "flashinfer_masked_nvfp4_eager"
        ) as results:
            pass
        label = f"power_law_{power_law_alpha}" if distribution == "power_law" else distribution
        log_perf(
            item_list=[
                {
                    "moe_dtype": moe_dtype,
                    "num_tokens": num_tokens,
                    "hidden_size": hidden_size,
                    "inter_size": inter_size,
                    "topk": topk,
                    "num_experts": num_experts,
                    "moe_tp_size": moe_tp_size,
                    "moe_ep_size": moe_ep_size,
                    "distribution": label,
                    "default_eligible": False,
                    "latency": results["latency_ms"],
                }
            ],
            framework="TRTLLM",
            version=__version__,
            device_name=torch.cuda.get_device_name(device),
            op_name="moe",
            kernel_source=kernel_source,
            perf_filename=perf_filename,
            power_stats=results["power_stats"],
        )
        return results["latency_ms"]

    return run_points(((num_tokens, 0) for num_tokens in token_counts), run_point, label="Nemotron Shortcut MoE")
