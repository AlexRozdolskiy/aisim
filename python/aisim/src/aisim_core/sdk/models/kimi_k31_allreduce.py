# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional native Kimi graph all-reduce calibration for the op-level decoder."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from pathlib import Path

from aisim_core.data.hygiene import json_sidecar_value
from aisim_core.sdk.errors import InvalidEngineConfigurationError

logger = logging.getLogger(__name__)

_NATIVE_VERSION = "0.0.0.dev1+ge79de62d2.d20261104"
_PROFILE_NAME = "kimi_k31_fused_allreduce_graph.json"
_CONFIG_SHA256 = "d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202"
# The measured graph predates #436. The second inventory differs only in
# generation_moe_pre_dispatch.attn_ar_modeled, which controls component pricing.
_COMPATIBLE_INVENTORY_HASHES = (
    "b15f5c2fbdcd316e796f23bfa24576e3673de02b66835250d3530deecf305ff3",
    "fab8a5c8ee1c9a0f359bff094715aba96179d8e1f9ebb040edd09864682c6c84",
)
_KERNEL_COUNTS = {
    "all_reduce_1shot_push_kernel": 2,
    "all_reduce_pull_res_kernel": 92,
    "all_reduce_push_res_kernel": 93,
    "all_reduce_push_norm_cluster_kernel": 92,
}
_FUSED_OPS = {
    "generation_embedding_ar": ("CustomAllReduce", 1),
    "generation_dense_ffn_ar": ("CustomAllReduce", 1),
    "generation_kda_ar": ("CustomAllReduce", 69),
    "generation_dsa_ar": ("CustomAllReduce", 24),
    "generation_moe_pre_dispatch": ("MoeDispatch", 92),
    "generation_moe_post_dispatch": ("MoeDispatch", 92),
    # Native finalize_all_reduce_push_norm also applies the latent RMSNorm.
    "generation_latent_norm": ("Elementwise", 92),
}
_NAME = "generation_kimi_fused_allreduce"


def generation_inventory_digest(generation_ops: list) -> str:
    # The exposure depends on other streams. Include the entire op inventory
    # (DSA layout and projection precisions, MoE routing and layer masks).
    return hashlib.sha256(json.dumps(generation_ops, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _valid_row(row: object) -> bool:
    if not isinstance(row, dict):
        return False
    latency = row.get("exposed_ms")
    return (
        row.get("calls") == sum(_KERNEL_COUNTS.values())
        and all(type(row.get(key)) is int and 0 < row[key] < 2**32 for key in ("batch", "past"))
        and type(latency) in (int, float)
        and 0 <= latency <= sys.float_info.max
    )


def apply_kimi_fused_allreduce(generation_ops: list, engine: dict, systems_root: str | None) -> list:
    """Replace the priced scope only for the measured deployment and its native graph data.

    The released SGLang 0.5.21 view is the Kimi operator pilot's data slot.
    The selected slot must explicitly contain the native calibration, with its
    immutable serving revision. The shared layer never supplies this artifact.
    """
    expected = {
        "system_name": "gb300",
        "backend": "sglang",
        "tp_size": 8,
        "pp_size": 1,
        "moe_tp_size": 8,
        "database_mode": "SILICON",
        "moe_dtype": "w4a8_mxfp4_mxfp8",
        "weight_dtype": "bfloat16",
        "activation_dtype": "bfloat16",
        "kv_cache_dtype": "fp8",
    }
    if (
        not systems_root
        or any(engine.get(k) != v for k, v in expected.items())
        or any(engine.get(k) not in (None, 1) for k in ("moe_ep_size", "attention_dp_size", "cp_size", "dcp_size"))
        or engine.get("backend_version") not in ("0.5.21", _NATIVE_VERSION)
        or engine.get("forward_model") not in (None, "op_level")
        or engine.get("nextn")
        or engine.get("decoder_replay")
        or engine.get("moe_kernel_source")
        or engine.get("kv_block_size") is not None
        or engine["extra"].get("attention_backend") != "flashmla"
        or engine["extra"].get("comm_quant_mode") != "half"
        or engine["extra"].get("enable_eplb", "false") != "false"
        or engine["extra"].get("moe_backend")
        or engine["extra"].get("wideep_num_slots")
    ):
        return generation_ops
    if engine["model_name"] != "moonshotai/Kimi-K3.1-Pro":
        config = Path(engine["model_name"]) / "config.json"
        if not config.is_file() or hashlib.sha256(config.read_bytes()).hexdigest() != _CONFIG_SHA256:
            return generation_ops

    path = Path(systems_root) / "profiles/kimi_k31/gb300/sglang" / engine["backend_version"] / _PROFILE_NAME
    invalid_card = f"incompatible native Kimi all-reduce calibration in {path}"
    try:
        encoded = path.read_bytes()
        card = json_sidecar_value(encoded)
    except FileNotFoundError:
        logger.warning(
            "Using component all-reduce estimates for Kimi because the native calibration is missing at %s", path
        )
        return generation_ops
    except (OSError, ValueError) as exc:
        raise InvalidEngineConfigurationError(f"{invalid_card}: {exc}") from exc
    if (
        not isinstance(card, dict)
        or card.get("schema_version") != 1
        or card.get("native_version") != _NATIVE_VERSION
        or not isinstance(card.get("generation_inventory_sha256"), str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", card["generation_inventory_sha256"])
        or card.get("model") != "moonshotai/Kimi-K3.1-Pro"
        or card.get("config_sha256") != _CONFIG_SHA256
        or card.get("native_image_digest") != "sha256:3c2b577c398ea3557009b2001fac542473443e86997deb8360bf85a980cda240"
        or card.get("execution_mode") != "cuda_graph"
        or card.get("hardware") != "GB300 TP8 NVL72"
        or card.get("sglang_commit") != "afcd7d6b487a9cbe73e25941971b4cc107e6f9ae"
        or card.get("checkpoint") != "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e"
        or card.get("counts") != _KERNEL_COUNTS
        or not isinstance(card.get("rows"), list)
        or not card["rows"]
        or not all(_valid_row(row) for row in card["rows"])
        or len({(row["batch"], row["past"]) for row in card["rows"]}) != len(card["rows"])
    ):
        raise InvalidEngineConfigurationError(invalid_card)
    digest = generation_inventory_digest(generation_ops)
    calibrated_digest = card["generation_inventory_sha256"].lower()
    if digest != calibrated_digest and (calibrated_digest, digest) != _COMPATIBLE_INVENTORY_HASHES:
        logger.warning(
            "Using component all-reduce estimates for Kimi because the generation inventory SHA-256 is %s "
            "and the calibration in %s requires %s",
            digest,
            path,
            card["generation_inventory_sha256"],
        )
        return generation_ops

    scope = []
    others = []
    for op in generation_ops:
        kind, payload = next(iter(op.items()))
        name = payload.get("name")
        if name in _FUSED_OPS:
            if _FUSED_OPS[name] != (kind, payload["scale_factor"]):
                return generation_ops
            scope.append(op)
        else:
            others.append(op)
    if len(scope) != len(_FUSED_OPS) or {next(iter(op.values()))["name"] for op in scope} != _FUSED_OPS.keys():
        return generation_ops

    cells = [{key: row[key] for key in ("batch", "past", "exposed_ms")} for row in card["rows"]]
    cells.sort(key=lambda row: (row["batch"], row["past"]))
    primary = {"KimiK31FusedAllReduce": {"name": _NAME, "scale_factor": 1.0, "cells": cells}}
    if engine["backend_version"] == _NATIVE_VERSION or engine.get("enable_shared_layer") is not False:
        from aisim_core.sdk.models.kimi_k31_moe import apply_kimi_fused_moe

        others = apply_kimi_fused_moe(others, path, hashlib.sha256(encoded).hexdigest(), card)
    return [*others, {"Fallback": {"name": _NAME, "primary": primary, "fallback": scope}}]
