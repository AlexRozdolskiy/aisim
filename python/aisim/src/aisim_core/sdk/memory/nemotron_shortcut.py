# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Decode buffer sizing is adapted from NVIDIA TensorRT-LLM:
# https://github.com/NVIDIA/TensorRT-LLM/blob/4b604a2ad76358492413c6e04c6cb436a5d03d79/tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/indexer.py

"""Per-rank TRT-LLM Nemotron Shortcut state and index-buffer geometry."""

from __future__ import annotations


def index_state_buffer_bytes(
    max_batch_size: int,
    max_seq_len: int,
    nextn: int,
    index_topk: int,
    nvfp4_kv: bool,
) -> int:
    rows = max(1, max_batch_size) * (1 + nextn)
    row_ids = rows * 4
    if max_seq_len <= index_topk:
        return row_ids
    score_rows = max(1, min(rows, (1 << 30) // (4 * max_seq_len)))
    aligned_width = ((max_seq_len + 3) // 4) * 4
    indices = rows * index_topk * 4
    pool_rows = 0 if nvfp4_kv else rows * 2 * index_topk * 4
    return row_ids + indices + pool_rows + score_rows * aligned_width * 4


def gdp_state_bytes_per_request(cfg, tp_size: int) -> int:
    heads = cfg.gdp_num_heads // tp_size
    channels = cfg.gdp_conv_dim // tp_size
    gdp_layers = cfg.layer_types.count("linear_attention") + cfg.layer_types.count("shortcut_moe_gdp")
    return gdp_layers * (heads * cfg.gdp_head_dim * cfg.gdp_key_head_dim * 4 + channels * (cfg.gdp_conv_kernel - 1) * 2)


TRTLLM_LAYER_KINDS = frozenset({"linear_attention", "mlp", "shortcut_moe_gdp", "shortcut_moe_attn"})


def validate_trtllm_nemotron_shortcut_config(cfg, *, nextn: int, tp_size: int, num_heads: int) -> None:
    if not set(cfg.layer_types) <= TRTLLM_LAYER_KINDS:
        raise ValueError("unsupported Nemotron Shortcut layer types for TRT-LLM")
    if not cfg.sparse_attention or cfg.index_topk is None:
        raise ValueError("Nemotron Shortcut TRT-LLM requires sparse attention with index_topk")
    if cfg.gdp_num_heads % tp_size or cfg.gdp_num_groups % tp_size or num_heads % tp_size:
        raise ValueError("Nemotron Shortcut GDP groups, GDP heads and attention heads must divide TP")
    if not cfg.residual_in_fp32:
        raise ValueError("Nemotron Shortcut requires FP32 residual streams")
    if nextn and (
        cfg.num_nextn_predict_layers < 1 or not cfg.mtp_use_repeated_layer or not cfg.moe_shortcut_disable_mtp
    ):
        raise ValueError("unsupported Nemotron Shortcut MTP configuration")


def nemotron_shortcut_state_cache(
    info: dict,
    *,
    tp_size: int,
    kvcache_quant_mode: str | None,
    nextn: int,
    max_batch_size: int,
    max_seq_len: int,
    spec_state_mode: str = "intermediate_promotion",
) -> dict:
    from .. import common
    from ..models.helpers import _infer_quant_modes_from_raw_config

    cfg = info["extra_params"]
    validate_trtllm_nemotron_shortcut_config(cfg, nextn=nextn, tp_size=tp_size, num_heads=info["n"])
    if kvcache_quant_mode is None:
        quant = _infer_quant_modes_from_raw_config(info["raw_config"], info["architecture"]).get(
            "kvcache_quant_mode", common.KVCacheQuantMode.bfloat16
        )
    else:
        try:
            quant = common.KVCacheQuantMode[kvcache_quant_mode]
        except KeyError as error:
            raise ValueError(f"unsupported kvcache_quant_mode: {kvcache_quant_mode!r}") from error
    attention_layers = cfg.layer_types.count("shortcut_moe_attn") + int(nextn > 0)
    kv_heads = max(1, (info["n_kv"] + tp_size - 1) // tp_size)
    kv = int(attention_layers * 2 * kv_heads * info["d"] * quant.value.memory)
    index = attention_layers * cfg.index_head_dim * 2
    state = gdp_state_bytes_per_request(cfg, tp_size)
    return {
        "source": "inferred",
        "backend": "trtllm",
        "kv_bytes_per_token": kv,
        "index_bytes_per_token": index,
        "total_bytes_per_token": kv + index,
        "state_bytes_per_request": state,
        "index_state_buffer_bytes": index_state_buffer_bytes(
            max_batch_size, max_seq_len, nextn, cfg.index_topk, quant == common.KVCacheQuantMode.nvfp4
        ),
        "mtp_intermediate_scratch_bytes_per_slot": (
            (nextn + 1) * state if nextn > 0 and spec_state_mode != "state_replay" else 0
        ),
    }
