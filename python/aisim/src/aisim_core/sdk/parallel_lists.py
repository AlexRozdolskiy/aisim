# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Includes changes adapted from:
# https://github.com/ai-dynamo/aiconfigurator/blob/6290c161a354da5250c391bd43372b2e9c6f4a51/src/aiconfigurator/sdk/task_v2.py

"""Default parallel search lists for disaggregated prefill and decode workers.

:func:`build_disagg_parallel_lists` returns, for each role, the candidate GPU
counts and TP / PP / DP / MoE-TP / MoE-EP sizes that
:func:`aisim_core.sdk.utils.enumerate_parallel_config` expands into worker
shapes. The lists depend only on the backend, the system and the MoE settings.

Callers are the generator's profiling enumeration
(``aisim.generator.enumerate``) and the support-matrix task
(``tools/support_matrix/support_matrix.py``).
"""

from __future__ import annotations

import copy

from aisim_core.sdk.perf_database import load_system_spec


def _sglang_megamoe_parallel_lists(system_name: str, should_enable_pp: bool = False) -> dict[str, list[int]]:
    """SGLang MegaMoE parallel search lists; rack-NVL aware. Mirrors v1 (initial support)."""
    spec = load_system_spec(system_name)
    has_rack_nvl = int(spec.get("node", {}).get("num_gpus_per_rack", 0) or 0) >= 32
    ep_list = [4, 8, 16, 32] if has_rack_nvl else [8]
    return {
        "num_gpu_per_worker": ep_list,
        "tp_list": [1, 2, 4, 8],
        "pp_list": ep_list if should_enable_pp else [1],
        "dp_list": [1, 2, 4, 8, 16, 32] if has_rack_nvl else [1, 2, 4, 8],
        "moe_tp_list": [1],
        "moe_ep_list": ep_list,
    }


def build_disagg_parallel_lists(
    *,
    backend_name: str,
    is_moe: bool,
    prefill_system: str,
    decode_system: str,
    prefill_enable_wideep: bool,
    decode_enable_wideep: bool,
    moe_backend: str | None,
    should_enable_pp: bool = False,
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Return the default ``(prefill, decode)`` parallel search lists for disagg.

    Each dict holds ``num_gpu_per_worker``, ``tp_list``, ``pp_list``,
    ``dp_list``, ``moe_tp_list`` and ``moe_ep_list``. The algorithm is the one
    the legacy ``sdk.task`` builder used.

    Raises:
        ValueError: If the model is MoE and ``backend_name`` is not one of
            ``trtllm``, ``sglang`` or ``vllm``.
    """
    base = [1, 2, 4, 8, 16] if is_moe else [1, 2, 4, 8]
    prefill_cfg: dict[str, list[int]] = {
        "num_gpu_per_worker": base,
        "tp_list": base,
        "pp_list": [1, 2, 4, 8] if should_enable_pp else [1],
        "dp_list": [1],
        "moe_tp_list": [1],
        "moe_ep_list": base if is_moe else [1],
    }
    decode_cfg: dict[str, list[int]] = {
        "num_gpu_per_worker": base,
        "tp_list": base,
        "pp_list": [1, 2, 4, 8] if should_enable_pp else [1],
        "dp_list": base if is_moe else [1],
        "moe_tp_list": [1],
        "moe_ep_list": base if is_moe else [1],
    }
    if not is_moe:
        if prefill_system in ("gb200", "gb300"):
            prefill_cfg["num_gpu_per_worker"] = [1, 2, 4, 8, 16]
            prefill_cfg["tp_list"] = [1, 2, 4, 8, 16]
            prefill_cfg["pp_list"] = [1]
        if decode_system in ("gb200", "gb300"):
            decode_cfg["num_gpu_per_worker"] = [1, 2, 4, 8, 16]
            decode_cfg["tp_list"] = [1, 2, 4, 8, 16]
            decode_cfg["pp_list"] = [1]
        return prefill_cfg, decode_cfg

    if backend_name == "trtllm":
        if prefill_enable_wideep:
            prefill_cfg = {
                "num_gpu_per_worker": [4, 8, 16, 32],
                "tp_list": [1, 2, 4, 8],
                "pp_list": [1, 2, 4, 8, 16, 32] if should_enable_pp else [1],
                "dp_list": [4, 8, 16, 32],
                "moe_tp_list": [1],
                "moe_ep_list": [4, 8, 16, 32],
            }
        else:
            x = [1, 2, 4, 8, 16]
            prefill_cfg = {
                "num_gpu_per_worker": x,
                "tp_list": x,
                "pp_list": x if should_enable_pp else [1],
                "dp_list": x,
                "moe_tp_list": x,
                "moe_ep_list": x,
            }
        if decode_enable_wideep:
            decode_cfg = {
                "num_gpu_per_worker": [4, 8, 16, 32, 64],
                "tp_list": [1, 2, 4, 8],
                "pp_list": [1, 2, 4, 8, 16, 32, 64] if should_enable_pp else [1],
                "dp_list": [4, 8, 16, 32, 64],
                "moe_tp_list": [1],
                "moe_ep_list": [4, 8, 16, 32, 64],
            }
        else:
            x = [1, 2, 4, 8, 16]
            decode_cfg = {
                "num_gpu_per_worker": x,
                "tp_list": x,
                "pp_list": x if should_enable_pp else [1],
                "dp_list": x,
                "moe_tp_list": x,
                "moe_ep_list": x,
            }
    elif backend_name == "sglang":
        if prefill_enable_wideep or decode_enable_wideep:
            prefill_cfg = {
                "num_gpu_per_worker": [8, 16, 32],
                "tp_list": [1, 2, 4, 8],
                "pp_list": [1, 2, 4, 8, 16, 32] if should_enable_pp else [1],
                "dp_list": [1, 2, 4, 8, 16, 32],
                "moe_tp_list": [1],
                "moe_ep_list": [8, 16, 32],
            }
            decode_cfg = {
                "num_gpu_per_worker": [8, 16, 32, 64],
                "tp_list": [1, 2, 4, 8],
                "pp_list": [1, 2, 4, 8, 16, 32, 64] if should_enable_pp else [1],
                "dp_list": [1, 2, 4, 8, 16, 32, 64],
                "moe_tp_list": [1],
                "moe_ep_list": [8, 16, 32, 64],
            }
        elif moe_backend == "megamoe":
            prefill_cfg = _sglang_megamoe_parallel_lists(prefill_system, should_enable_pp)
            decode_cfg = _sglang_megamoe_parallel_lists(decode_system, should_enable_pp)
        elif moe_backend == "deepep_moe":
            x = [1, 2, 4, 8, 16]
            for cfg in (prefill_cfg, decode_cfg):
                cfg["num_gpu_per_worker"] = x
                cfg["tp_list"] = x
                cfg["pp_list"] = x if should_enable_pp else [1]
                cfg["dp_list"] = x
                cfg["moe_tp_list"] = [1]
                cfg["moe_ep_list"] = [1, 2, 4, 8, 16]
        else:
            x = [1, 2, 4, 8, 16]
            prefill_cfg = {
                "num_gpu_per_worker": x,
                "tp_list": x,
                "pp_list": x if should_enable_pp else [1],
                "dp_list": x,
                "moe_tp_list": x,
                "moe_ep_list": [1, 2, 4, 8, 16],
            }
            decode_cfg = {
                "num_gpu_per_worker": x,
                "tp_list": x,
                "pp_list": x if should_enable_pp else [1],
                "dp_list": x,
                "moe_tp_list": x,
                "moe_ep_list": [1, 2, 4, 8, 16],
            }
    elif backend_name == "vllm":
        x = [1, 2, 4, 8, 16]
        prefill_cfg = {
            "num_gpu_per_worker": x,
            "tp_list": x,
            "pp_list": x if should_enable_pp else [1],
            "dp_list": x,
            "moe_tp_list": x,
            "moe_ep_list": x,
        }
        decode_cfg = copy.deepcopy(prefill_cfg)
    else:
        raise ValueError(f"Invalid backend: {backend_name}")

    return prefill_cfg, decode_cfg
