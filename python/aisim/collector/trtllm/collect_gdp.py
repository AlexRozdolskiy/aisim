# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GDP kernels used by nemotron_shortcut/gdp.py at TRT-LLM 4b604a2ad76358492413c6e04c6cb436a5d03d79."""

__compat__ = "trtllm==1.4.0rc7.dev202612120007"

from types import SimpleNamespace

import torch
from collector.helper import benchmark_with_power, get_sm_version, log_perf
from collector.op_plans import plan_cases


def get_gdp_test_cases():
    return plan_cases("gdp", "trtllm", get_sm_version())


def run_gdp_torch(
    phase,
    batch_size,
    seq_len,
    verify_width,
    write_intermediate_state,
    d_model,
    d_conv,
    num_heads,
    num_groups,
    head_v_dim,
    head_k_dim,
    num_householder,
    model_name,
    kernel_source,
    *,
    perf_filename,
    device="cuda:0",
):
    from tensorrt_llm import __version__
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import _verify_conv
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.causal_conv import (
        causal_conv_prefill,
        causal_conv_update,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import gdp_decode, gdp_recurrent

    device = torch.device(device)
    torch.cuda.set_device(device)
    if phase not in ("context", "generation", "verify"):
        raise ValueError(f"unknown GDP phase {phase!r}")
    if write_intermediate_state != (phase == "verify"):
        raise ValueError("GDP verify writes intermediates; context and generation do not")
    tokens = batch_size * seq_len
    width = verify_width if phase == "verify" else 1
    channels = (1 + num_householder) * num_groups * head_k_dim + num_householder * num_heads * head_v_dim
    state_bytes = batch_size * num_heads * head_v_dim * head_k_dim * 4
    if kernel_source == "gdp_recurrent":
        steps = tokens * num_householder * num_heads
        minimum = steps * ((2 * head_k_dim + 2 * head_v_dim) * 2 + 8) + state_bytes
    elif kernel_source == "gdp_decode":
        minimum = state_bytes * (1 + (width if phase == "verify" else 0)) + tokens * num_heads * (
            (head_k_dim + num_householder * (head_k_dim + head_v_dim) + head_v_dim) * 2 + (1 + num_householder) * 4
        )
    elif kernel_source in ("causal_conv1d_fwd", "causal_conv1d_update"):
        minimum = (
            tokens * channels * (4 if phase != "generation" else 2)
            + batch_size * channels * (d_conv - 1) * 2 * (1 + (width if phase == "verify" else 0))
            + channels * d_conv * 2
        )
    else:
        raise ValueError(f"unknown GDP kernel {kernel_source!r}")
    free, _ = torch.cuda.mem_get_info(device)
    if minimum >= free:
        raise RuntimeError(f"FIXME(kernel-limit): does not fit: at least {minimum} bytes, {free} bytes free")

    slots = torch.arange(batch_size, device=device, dtype=torch.int32)
    if kernel_source in ("causal_conv1d_fwd", "causal_conv1d_update"):
        raw = torch.randn(tokens, channels, device=device, dtype=torch.bfloat16)
        weight = torch.randn(channels, d_conv, device=device, dtype=torch.bfloat16)
        state = torch.zeros(batch_size, channels, d_conv - 1, device=device, dtype=torch.bfloat16)
        if phase == "context":
            output = torch.empty_like(raw)
            bounds = torch.arange(batch_size + 1, device=device, dtype=torch.int32) * seq_len
            resumed = torch.zeros(batch_size, device=device, dtype=torch.bool)
            kernel = lambda: causal_conv_prefill(raw.T, weight, state, bounds, slots, resumed, output.T)
        elif phase == "verify":
            cache = SimpleNamespace(
                conv=state,
                intermediate_conv_window=torch.empty(
                    batch_size, width, channels, d_conv - 1, device=device, dtype=torch.bfloat16
                ),
            )
            kernel = lambda: _verify_conv(raw, weight, cache, slots, slots, width)
        else:
            kernel = lambda: causal_conv_update(raw.unsqueeze(-1), weight, state, slots)
    elif kernel_source == "gdp_recurrent":
        steps = tokens * num_householder
        q = torch.randn(1, steps, num_heads, head_k_dim, device=device, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn(1, steps, num_heads, head_v_dim, device=device, dtype=torch.bfloat16)
        gates = torch.zeros(1, steps, num_heads, device=device, dtype=torch.float32)
        beta = torch.full_like(gates, 0.5)
        state = torch.zeros(batch_size, num_heads, head_v_dim, head_k_dim, device=device, dtype=torch.float32)
        bounds = torch.arange(batch_size + 1, device=device, dtype=torch.int64) * seq_len * num_householder
        local_slots = slots.long()
        kernel = lambda: gdp_recurrent(q, k, v, gates, beta, head_k_dim**-0.5, state, local_slots, bounds)
    else:
        q = torch.randn(tokens, num_heads, head_k_dim, device=device, dtype=torch.bfloat16)
        k = torch.randn(tokens, num_householder, num_heads, head_k_dim, device=device, dtype=torch.bfloat16)
        v = torch.randn(tokens, num_householder, num_heads, head_v_dim, device=device, dtype=torch.bfloat16)
        decay = torch.full((tokens, num_heads), 0.9, device=device, dtype=torch.float32)
        beta = torch.full((tokens, num_householder, num_heads), 0.5, device=device, dtype=torch.float32)
        state = torch.zeros(batch_size, num_heads, head_v_dim, head_k_dim, device=device, dtype=torch.float32)
        out = torch.empty(tokens, num_heads, head_v_dim, device=device, dtype=torch.bfloat16)
        intermediate = (
            torch.empty(batch_size, width, num_heads, head_v_dim, head_k_dim, device=device, dtype=torch.float32)
            if phase == "verify"
            else None
        )
        rows = slots if phase == "verify" else None
        kernel = lambda: gdp_decode(q, k, v, decay, beta, state, slots, out, intermediate, rows, width)

    with benchmark_with_power(device, kernel) as results:
        pass
    log_perf(
        item_list=[
            {
                "phase": phase,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "verify_width": verify_width,
                "write_intermediate_state": write_intermediate_state,
                "d_model": d_model,
                "d_conv": d_conv,
                "num_heads": num_heads,
                "num_groups": num_groups,
                "head_v_dim": head_v_dim,
                "head_k_dim": head_k_dim,
                "num_householder": num_householder,
                "model_name": model_name,
                "latency": results["latency_ms"],
            }
        ],
        framework="TRTLLM",
        version=__version__,
        device_name=torch.cuda.get_device_name(device),
        op_name="gdp",
        kernel_source=kernel_source,
        perf_filename=perf_filename,
        power_stats=results["power_stats"],
    )
