# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron Shortcut indexer and attention at TRT-LLM 4b604a2ad76358492413c6e04c6cb436a5d03d79.

The timing boundary follows decoder.py:attention and indexer.py:IndexPlan.
Synthetic single-layer paged cache geometry follows the upstream attention tests.
"""

__compat__ = "trtllm==1.4.0rc7.dev202612120007"

from types import SimpleNamespace
from typing import ClassVar

import torch
from collector.helper import benchmark_with_power, get_sm_version, log_perf
from collector.op_plans import plan_cases


def get_nvsa_context_module_test_cases():
    return plan_cases("nvsa_context_module", "trtllm", get_sm_version())


def get_nvsa_generation_module_test_cases():
    return plan_cases("nvsa_generation_module", "trtllm", get_sm_version())


class _Pages:
    layer_offsets: ClassVar[dict[int, int]] = {0: 0}
    index_scales: ClassVar[list[int]] = [2]

    def __init__(self, index, data, scales, max_len):
        self.index = index
        self.data = data
        self.scales = scales
        self.mixed_precision_max_seq_len = max_len

    def get_index_k_buffer(self, layer, head_dim):
        return self.index

    def get_nvfp4_kv_buffers(self, layer):
        return self.data, self.scales


def run_nvsa_module_worker(
    phase,
    architecture,
    kv_cache_dtype,
    fmha_quant_mode,
    num_heads,
    num_kv_heads,
    head_dim,
    index_n_heads,
    index_kv_heads,
    index_head_dim,
    index_topk,
    verify_width,
    batch_size,
    seq_len,
    prefix,
    model_name,
    *,
    perf_filename,
    device="cuda:0",
):
    from tensorrt_llm import __version__
    from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import _CALL_CONSTANTS
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer import IndexState

    if phase not in ("context", "generation") or kv_cache_dtype not in ("nvfp4", "bfloat16"):
        raise ValueError(f"unsupported NVSA phase/dtype {phase!r}/{kv_cache_dtype!r}")
    if fmha_quant_mode != "bfloat16" or index_n_heads != 1 or index_kv_heads != 1:
        raise ValueError("unsupported NVSA attention or index geometry")
    device = torch.device(device)
    torch.cuda.set_device(device)
    page_size = 32
    total = seq_len + prefix if phase == "context" else seq_len
    new = seq_len if phase == "context" else verify_width
    if total < new:
        raise ValueError("NVSA generation length is shorter than verify width")
    blocks = (total + page_size - 1) // page_size
    pages = batch_size * blocks
    rows = batch_size * new
    nvfp4 = kv_cache_dtype == "nvfp4"
    cache_bytes = (
        pages * page_size * (2 * num_kv_heads * head_dim * (0.5 + 1 / 16 if nvfp4 else 2) + index_head_dim * 2)
    )
    row_bytes = rows * (2 * (num_heads + 2 * num_kv_heads) * head_dim + 4 * index_head_dim)
    selection_bytes = rows * index_topk * (4 if nvfp4 else 12)
    minimum = int(cache_bytes + row_bytes + selection_bytes)
    free, _ = torch.cuda.mem_get_info(device)
    if minimum >= free:
        raise RuntimeError(f"FIXME(kernel-limit): does not fit: at least {minimum} bytes, {free} free")

    index = torch.randn(pages, page_size, 1, index_head_dim, dtype=torch.bfloat16, device=device)
    if nvfp4:
        data = torch.full((pages, 2, num_kv_heads, page_size, head_dim // 2), 0x11, dtype=torch.uint8, device=device)
        scales = torch.full((pages, 2, num_kv_heads, page_size, head_dim // 16), 0x38, dtype=torch.uint8, device=device)
    else:
        data = torch.randn(pages, 2, num_kv_heads, page_size, head_dim, dtype=torch.bfloat16, device=device)
        scales = None
    # Deviation: decode score width uses this point's length, not a deployment max_seq_len
    # (indexer.py:IndexState.bind); short requests in a longer deployment may still score.
    manager = _Pages(index, data, scales, total)
    page_ids = torch.arange(pages, device=device, dtype=torch.int32).reshape(batch_size, blocks)
    offsets = torch.stack((page_ids * 2, page_ids * 2 + 1), dim=1).unsqueeze(0)
    seqs = torch.full((batch_size,), new, dtype=torch.int32)
    lengths = torch.full((batch_size,), total, dtype=torch.int32)
    ctx = phase == "context"
    metadata = SimpleNamespace(
        kv_cache_manager=manager,
        host_kv_cache_pool_mapping=torch.zeros(1, 2, dtype=torch.int32),
        kv_cache_block_offsets=offsets,
        seq_lens=seqs,
        seq_lens_cuda=seqs.to(device),
        kv_lens_runtime=lengths,
        kv_lens_cuda_runtime=lengths.to(device),
        num_seqs=batch_size,
        max_num_sequences=batch_size,
        max_seq_len=total,
        num_contexts=batch_size if ctx else 0,
        num_ctx_tokens=rows if ctx else 0,
        max_total_draft_tokens=verify_width - 1,
    )
    state = IndexState(
        index_topk,
        [0],
        torch.cuda.get_device_properties(device).multi_processor_count,
        index_dim=index_head_dim,
        nvfp4_kv=nvfp4,
    )
    state.bind(metadata, device)
    plan = state.plan(metadata, rows)
    qkv = torch.randn(rows, (num_heads + 2 * num_kv_heads) * head_dim, device=device, dtype=torch.bfloat16)
    iq = torch.randn(rows, index_head_dim, device=device, dtype=torch.bfloat16)
    ik = torch.randn_like(iq)
    output = torch.empty(rows, num_heads * head_dim, device=device, dtype=torch.bfloat16)
    calibration = torch.ones(3, device=device, dtype=torch.float32)

    if nvfp4:

        def kernel():
            plan.store(0, ik)
            plan.attend_nvfp4(0, qkv, iq, calibration, calibration)
    else:
        pointers = torch.zeros(1, 2, dtype=torch.int64)
        pointers[0, 0] = data.data_ptr()
        args = dict(
            _CALL_CONSTANTS,
            local_layer_idx=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_dim,
            attention_window_size=total,
            sequence_length=metadata.kv_lens_cuda_runtime,
            host_past_key_value_lengths=lengths,
            host_total_kv_lens=torch.tensor(
                [batch_size * total if ctx else 0, 0 if ctx else batch_size * total], dtype=torch.int32
            ),
            context_lengths=metadata.seq_lens_cuda if ctx else metadata.kv_lens_cuda_runtime,
            host_context_lengths=seqs if ctx else lengths,
            host_request_types=torch.full((batch_size,), 0 if ctx else 1, dtype=torch.int32),
            kv_cache_block_offsets=offsets,
            host_kv_cache_pool_pointers=pointers,
            host_kv_cache_pool_mapping=metadata.host_kv_cache_pool_mapping,
            workspace=torch.empty(0, dtype=torch.int8, device=device),
            tokens_per_block=page_size,
            max_num_requests=batch_size,
            max_context_length=total,
            max_seq_len=total,
            num_contexts=metadata.num_contexts,
            num_ctx_tokens=metadata.num_ctx_tokens,
            predicted_tokens_per_seq=verify_width,
            use_paged_context_fmha=True,
            beam_width=1,
            cache_indirection=None,
            block_ids_per_seq=None,
            max_context_q_len_override=None,
            is_spec_decoding_enabled=False,
            use_spec_decoding=False,
            is_spec_dec_tree=False,
            spec_decoding_generation_lengths=None,
            spec_decoding_position_offsets=None,
            spec_decoding_packed_mask=None,
            spec_decoding_bl_tree_mask_offset=None,
            spec_decoding_bl_tree_mask=None,
            spec_bl_tree_first_sparse_mask_offset_kv=None,
        )

        def kernel():
            plan.store(0, ik)
            if plan.sparse:
                plan.attend(qkv, output, plan.select(0, iq), args)
            else:
                thop_attention(q=qkv, output=output, **args)

    with benchmark_with_power(device, kernel, use_cuda_graph=not ctx) as results:
        pass
    log_perf(
        item_list=[
            {
                "architecture": architecture,
                "kv_cache_dtype": kv_cache_dtype,
                "fmha_quant_mode": fmha_quant_mode,
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "head_dim": head_dim,
                "index_n_heads": index_n_heads,
                "index_kv_heads": index_kv_heads,
                "index_head_dim": index_head_dim,
                "verify_width": verify_width,
                "index_topk": index_topk,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "prefix": prefix,
                "latency": results["latency_ms"],
            }
        ],
        framework="TRTLLM",
        version=__version__,
        device_name=torch.cuda.get_device_name(device),
        op_name=f"nvsa_{phase}_module",
        kernel_source="nemotron_shortcut_nvfp4" if nvfp4 else "nemotron_shortcut_bf16",
        perf_filename=perf_filename,
        power_stats=results["power_stats"],
    )
