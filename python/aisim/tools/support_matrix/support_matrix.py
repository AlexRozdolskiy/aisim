#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Support matrix inventory and task enumeration.

``SupportMatrix`` lists the model/system/backend/version combinations of the
curated roster, and ``MatrixTask`` resolves one combination into the worker
topologies and model configurations that the FPE support matrix probes.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Set
from dataclasses import dataclass
from typing import Any

from aisim.generator.naive import _estimate_model_weight_bytes
from aisim_core.sdk import common, perf_database
from aisim_core.sdk import config as sdk_config
from aisim_core.sdk.config import ModelConfig
from aisim_core.sdk.models import (
    _architecture_to_model_family,
    _get_model_info,
    _infer_quant_modes_from_raw_config,
    attention_op_keys,
    check_is_moe,
    get_model_family,
    resolve_dsv4_moe_arch_mode,
    resolve_kimi_k3_moe_arch_mode,
    resolve_sglang_mla_compute,
    resolve_vllm_moe_execution_mode,
)
from aisim_core.sdk.models.base import _MODEL_REGISTRY
from aisim_core.sdk.models.blocks.moe import LARGE_EP_READY_FAMILIES, MoEBlockShape
from aisim_core.sdk.models.helpers import (
    _apply_model_quant_defaults,
    attention_projection_exclusions,
    trtllm_mla_runs_fp8,
)
from aisim_core.sdk.operations.moe_comm import MOE_A2A_BACKENDS, nodes_for
from aisim_core.sdk.parallel_lists import build_disagg_parallel_lists
from aisim_core.sdk.perf_database import PerfDataNotAvailableError
from aisim_core.sdk.utils import enumerate_parallel_config, get_model_config_from_model_path

logger = logging.getLogger(__name__)

# Keep the inventory self-contained: released FPE qualification tooling copies
# only this module from the selected source, alongside its own probe modules.
# MoE resolution stays here so those harnesses need no additional source files.
_DEEPEP_NODE1_FALLBACK_BACKENDS = frozenset(("deepep_ht", "deepep_ll", "trtllm_deepep_ht", "trtllm_deepep_ll"))

LargeEpCoverage = Mapping[str, Mapping[str, Set[int]]]


def a2a_covers_parallel(
    pairs: set[tuple[int, int]],
    *,
    framework: str,
    comm_backend: str,
    moe_ep_size: int,
    expected_nodes: int,
    gpus_per_node: int,
) -> bool:
    """Whether A2A data can serve a target EP/node scale.

    Prefer an exact scale. DeepEP-LL Stage 1 may use any matching single-domain
    row because the Rust estimator applies topology-aware donor scaling.
    Other vLLM/TRT-LLM DeepEP backends may use the physical full-node
    ``(ep=gpus_per_node, node_num=1)`` row, while SGLang HT keeps its legacy
    normalized ``(ep=8, node_num=1)`` coordinate from PR #1314. The query
    engine marks every substitution as estimated.
    """
    if (moe_ep_size, expected_nodes) in pairs:
        return True
    if comm_backend == "deepep_ll":
        # LL Stage 1 calibrates any target topology from a same-H/K/N
        # single-domain curve. GB legacy rows are EP4 while HGX rows are EP8,
        # so the donor coordinate is intentionally not hardcoded.
        return any(node_num == 1 for _ep_size, node_num in pairs)
    if comm_backend not in _DEEPEP_NODE1_FALLBACK_BACKENDS or expected_nodes <= 1:
        return False
    if framework == "sglang":
        # Preserve PR #1314's legacy adapter coordinate. Those tables are
        # normalized to EP8/node1 independently of the queried system width.
        return (8, 1) in pairs
    return framework in {"vllm", "trtllm"} and (gpus_per_node, 1) in pairs


def moe_compute_coverage(
    database: Any,
    *,
    backend_name: str,
    hidden_size: int,
    inter_size: int,
    topk: int,
    num_experts: int,
    quant_mode: common.MoEQuantMode,
    phase: str,
) -> set[int]:
    """Return compute coverage for the large-EP graph without comm fallback.

    Prefer the unified WideEP compute table. vLLM/TRT-LLM may additionally
    use their regular expert-kernel table; communication remains exclusively
    modeled by ``MoEAllToAll``.
    """
    compute_probe = getattr(database, "moe_expert_compute_coverage", None)
    covered = (
        set(compute_probe(hidden_size, inter_size, topk, num_experts, quant_mode, phase))
        if compute_probe is not None
        else set()
    )
    if backend_name in {"vllm", "trtllm"}:
        legacy_probe = getattr(database, "legacy_moe_compute_coverage", None)
        if legacy_probe is not None:
            covered.update(legacy_probe(hidden_size, inter_size, topk, num_experts, quant_mode))
    return covered


def select_moe_comm_backend(
    coverage: LargeEpCoverage,
    *,
    backend_name: str,
    attention_dp_size: int,
    moe_ep_size: int,
) -> dict[str, str]:
    """Select one communication backend for every covered phase at one EP."""
    if backend_name == "trtllm" and attention_dp_size <= 1:
        return {}

    resolved: dict[str, str] = {}
    for phase, per_backend in coverage.items():
        for comm_backend, eps in per_backend.items():
            if moe_ep_size in eps:
                resolved[phase] = comm_backend
                break
    return resolved


def resolve_model_config_moe_comm(
    model_config: ModelConfig,
    *,
    model_path: str,
    backend_name: str,
    database: Any,
    required_phases: tuple[str, ...],
    fmha_quant_mode_explicit: bool = False,
    kvcache_quant_mode_explicit: bool = False,
    coverage_snapshot: LargeEpCoverage | None = None,
) -> dict[str, str] | None:
    """Resolve DeepEP data, requiring it when EP spans physical nodes."""
    if not check_is_moe(model_path):
        return None

    moe_tp_size = int(model_config.moe_tp_size or 1)
    moe_ep_size = int(model_config.moe_ep_size or 1)
    if moe_ep_size <= 1:
        return None

    gpus_per_node = 0
    if database is not None and hasattr(database, "system_spec"):
        gpus_per_node = int(database.system_spec.get("node", {}).get("num_gpus_per_node", 0) or 0)
    if not gpus_per_node:
        gpus_per_node = int(model_config.num_gpus_per_node or 0)
    if not gpus_per_node:
        raise ValueError("Cannot resolve MoE communication: num_gpus_per_node is missing from the system spec.")
    model_config.num_gpus_per_node = gpus_per_node

    cross_node = moe_ep_size > gpus_per_node
    if not cross_node and coverage_snapshot is None:
        # Without a coverage snapshot, intra-node EP stays on the fused path.
        # MatrixTask supplies its cached coverage snapshot and can still
        # resolve an explicitly covered intra-node tuple.
        return None
    if moe_tp_size != 1:
        if cross_node:
            raise ValueError(
                "Cross-node EP requires pure expert parallelism "
                f"(moe_tp_size=1); got moe_tp_size={moe_tp_size}, moe_ep_size={moe_ep_size}."
            )
        return None

    info = _get_model_info(model_path)
    _apply_model_quant_defaults(
        model_config,
        info.get("raw_config", {}),
        info["architecture"],
        backend_name,
        worker_name=model_path,
    )
    family = _architecture_to_model_family(info["architecture"])
    shape = MoEBlockShape.from_model_info(info)
    sm_version = (
        database.system_spec.get("gpu", {}).get("sm_version")
        if database is not None and hasattr(database, "system_spec")
        else None
    )
    sm_version = int(sm_version) if sm_version is not None else None
    expected_nodes = nodes_for(moe_ep_size, gpus_per_node)

    resolved: dict[str, str]
    if coverage_snapshot is not None:
        resolved = select_moe_comm_backend(
            coverage_snapshot,
            backend_name=backend_name,
            attention_dp_size=int(model_config.attention_dp_size or 1),
            moe_ep_size=moe_ep_size,
        )
    else:
        coverage: dict[str, dict[str, set[int]]] = {}
        resolved = {}
    if coverage_snapshot is None and family in LARGE_EP_READY_FAMILIES and database is not None:
        a2a_probe = getattr(database, "moe_a2a_coverage", None)
        for phase in dict.fromkeys(required_phases):
            a2a = (
                a2a_probe(
                    shape.hidden_size,
                    shape.topk,
                    shape.num_experts,
                    model_config.moe_quant_mode,
                    phase,
                )
                if a2a_probe is not None
                else {}
            )
            compute_eps = moe_compute_coverage(
                database,
                backend_name=backend_name,
                hidden_size=shape.hidden_size,
                inter_size=shape.moe_inter_size,
                topk=shape.topk,
                num_experts=shape.num_experts,
                quant_mode=model_config.moe_quant_mode,
                phase=phase,
            )
            for comm_backend, backend_spec in MOE_A2A_BACKENDS.items():
                if backend_name not in backend_spec.frameworks or phase not in backend_spec.inference_phases:
                    continue
                if comm_backend == "deepep_ll" and model_config.enable_eplb:
                    # DeepEP-LL + EPLB is intentionally unsupported in Stage
                    # 1. Prune it during coverage resolution instead of
                    # admitting a configuration that fails only at runtime.
                    continue
                if backend_name == "trtllm" and int(model_config.attention_dp_size or 1) <= 1:
                    # TRT-LLM large EP requires attention DP. Do not return early;
                    # cross-node EP must reach the missing-coverage error.
                    continue
                if (
                    a2a_covers_parallel(
                        a2a.get(comm_backend, set()),
                        framework=backend_name,
                        comm_backend=comm_backend,
                        moe_ep_size=moe_ep_size,
                        expected_nodes=expected_nodes,
                        gpus_per_node=gpus_per_node,
                    )
                    and moe_ep_size in compute_eps
                    and backend_spec.feasible(
                        topk=shape.topk,
                        num_experts=shape.num_experts,
                        moe_tp_size=moe_tp_size,
                        moe_ep_size=moe_ep_size,
                        sm_version=sm_version,
                    )
                ):
                    coverage.setdefault(phase, {}).setdefault(comm_backend, set()).add(moe_ep_size)
                    break
        resolved = select_moe_comm_backend(
            coverage,
            backend_name=backend_name,
            attention_dp_size=int(model_config.attention_dp_size or 1),
            moe_ep_size=moe_ep_size,
        )

    missing = set(required_phases) - set(resolved)
    if missing:
        if cross_node:
            system_name = getattr(database, "system", "") if database is not None else ""
            version = getattr(database, "version", "") if database is not None else ""
            raise PerfDataNotAvailableError(
                "Cross-node EP requires DeepEP A2A data, but no compatible exact or supported node-1 coverage "
                "was found for "
                f"model={model_path!r}, system={system_name!r}, backend={backend_name!r}, version={version!r}, "
                f"moe_ep={moe_ep_size}, gpus_per_node={gpus_per_node}, "
                f"phase(s)={','.join(sorted(missing))}."
            )
        return None

    model_config.moe_comm_backend = resolved
    if database is not None:
        model_config.system = getattr(database, "system", None)
    if backend_name == "sglang" and info["architecture"] == "DeepseekV3ForCausalLM":
        # The SGLang WideEP MLA collectors label their rows fp8_block/fp8.
        # Preserve explicit user modes, but restore the PR #1314 defaults for
        # inferred DeepSeek-V3/R1 configs once this tuple selects DeepEP.
        if not fmha_quant_mode_explicit:
            model_config.fmha_quant_mode = common.FMHAQuantMode.fp8_block
        # A declared nvfp4 cache is kept, so get_model refuses it instead of sizing FP8.
        if not kvcache_quant_mode_explicit and model_config.kvcache_quant_mode != common.KVCacheQuantMode.nvfp4:
            model_config.kvcache_quant_mode = common.KVCacheQuantMode.fp8
    return resolved


_BYTES_PER_PARAM = 2


class ModelMetadataError(RuntimeError):
    """Fatal failure while loading metadata needed to generate trustworthy rows."""


def _combination_sort_key(combo: tuple[str, str, str, str]) -> tuple[tuple[int, str], str, str, str]:
    model, system, backend, version = combo
    return common.get_support_matrix_system_sort_key(system), backend, version, model


@dataclass(frozen=True)
class TestConstraints:
    total_gpus: int
    isl: int
    osl: int
    prefix: int
    ttft: float
    tpot: float


# Tiered constraints by model size (parameter count)
_SMALL = TestConstraints(total_gpus=4, isl=256, osl=256, prefix=128, ttft=1500.0, tpot=50.0)
_MEDIUM = TestConstraints(total_gpus=32, isl=256, osl=256, prefix=128, ttft=2000.0, tpot=50.0)
_LARGE = TestConstraints(total_gpus=128, isl=256, osl=256, prefix=128, ttft=2000000.0, tpot=50000.0)

_SIZE_TIERS: list[tuple[float, TestConstraints]] = [
    (10e9, _SMALL),  # < 10B params
    (100e9, _MEDIUM),  # 10B - 100B params
]
_DEFAULT_TIER = _LARGE  # > 100B params


def _get_test_constraints(model_path: str) -> TestConstraints:
    """Return the appropriate test constraints based on estimated model size."""
    weight_bytes = _estimate_model_weight_bytes(model_path)
    num_params = weight_bytes / _BYTES_PER_PARAM
    for threshold, constraints in _SIZE_TIERS:
        if num_params < threshold:
            logger.info(
                "Model %s: ~%.1fB params → %s",
                model_path,
                num_params / 1e9,
                constraints,
            )
            return constraints
    logger.info(
        "Model %s: ~%.1fB params → %s",
        model_path,
        num_params / 1e9,
        _DEFAULT_TIER,
    )
    return _DEFAULT_TIER


# Models whose experts TRT-LLM runs as MXFP4 weights with MXFP8 activations on Blackwell.
_GPTOSS_BLACKWELL_MODELS = frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b"})
# Native FP4 routed-expert DeepSeek-V4 checkpoints, unsupported on Hopper, and their FP8 builds.
_DSV4_NATIVE_FP4_TO_FP8_MODEL = {
    "deepseek-ai/DeepSeek-V4-Flash": "sgl-project/DeepSeek-V4-Flash-FP8",
    "deepseek-ai/DeepSeek-V4-Pro": "sgl-project/DeepSeek-V4-Pro-FP8",
    "nvidia/DeepSeek-V4-Flash-NVFP4": "sgl-project/DeepSeek-V4-Flash-FP8",
    "nvidia/DeepSeek-V4-Pro-NVFP4": "sgl-project/DeepSeek-V4-Pro-FP8",
}
# MoE families that also get PP=2 / TP=8 / 16-GPU workers on Blackwell.
_LARGE_PIPELINE_PARALLEL_MODEL_FAMILIES = frozenset({"DEEPSEEKV32", "DEEPSEEKV4"})
_LARGE_PIPELINE_PARALLEL_LISTS = {
    "num_gpu_list": [16],
    "tp_list": [8],
    "pp_list": [2],
    "dp_list": [1],
    "moe_tp_list": [1, 2, 4, 8],
    "moe_ep_list": [1, 2, 4, 8],
}
# Multi-node EP ladder of an aggregated MoE worker: the GPU, attention-DP and EP sizes it also
# explores when the perf data covers large EP. vLLM has none: its ladder is the covered EP sizes.
_AGG_LARGE_EP_SIZES = {"trtllm": [2, 4, 8, 16, 32, 64], "sglang": [8, 16, 32, 64]}
# Phases whose large-EP data a role needs: the ones it runs, plus context, because a worker's
# weights are sized from its context ops.
_LARGE_EP_PHASES = {
    "agg": ("context", "generation"),
    "prefill": ("context",),
    "decode": ("generation", "context"),
}


class MatrixTask:
    """One (mode, model, system, backend, version) matrix cell, resolved for the FPE planner.

    The flat task fields stay readable as attributes: the role identity (``model_path`` for
    aggregated serving, ``prefill_*`` / ``decode_*`` for disaggregated serving, which share one
    model, system, backend and version) and the workload. Construction resolves the quant modes
    of the checkpoint and the parallel search lists of each role; ``iter_parallel`` and
    ``build_model_config`` then give the planner each worker topology and its model configuration.
    """

    def __init__(self, **fields: object) -> None:
        vars(self).update(fields)
        self.forward_model = "op_level"
        self._roles = ("agg",) if self.serving_mode == "agg" else ("prefill", "decode")
        prefix = "" if self.serving_mode == "agg" else "prefill_"
        self._model = fields[f"{prefix}model_path"]
        self._system = fields[f"{prefix}system_name"]
        self._backend = fields[f"{prefix}backend_name"]
        self._version = fields[f"{prefix}backend_version"]

        replacement = _DSV4_NATIVE_FP4_TO_FP8_MODEL.get(self._model)
        if replacement and perf_database.is_hopper_system(self._system):
            raise ValueError(
                f"{self._model} uses native FP4 routed-expert weights and is not supported on "
                f"Hopper systems. Use {replacement} instead."
            )
        info = get_model_config_from_model_path(self._model)
        self._raw_config = info.get("raw_config", {})
        self._architecture = info["architecture"]
        self._family = get_model_family(self._model)
        self._is_moe = check_is_moe(self._model)

        modes = self._checkpoint_quant_modes()
        self._quant = {role: dict(modes) for role in self._roles}
        # Large-EP coverage is keyed on the checkpoint MoE mode, before any hardware remap.
        self._coverage = self._large_ep_coverage(modes["moe_quant_mode"])
        self._lists = self._agg_lists() if self.serving_mode == "agg" else self._disagg_lists()
        large_pp = (
            self._is_moe
            and self._family in _LARGE_PIPELINE_PARALLEL_MODEL_FAMILIES
            and self.total_gpus >= 16
            and perf_database.is_blackwell_system(self._system)
        )
        cp_list = [1, 2, 4, 8] if self._supports_cp() else [1]
        # Disaggregated serving needs a GPU for each of its two workers.
        if self.serving_mode == "agg":
            if self.total_gpus < 0:
                raise ValueError(f"total_gpus of agg must be no smaller than 0, got {self.total_gpus}")
        elif self.total_gpus < 2:
            raise ValueError(f"total_gpus must be greater than 2 for disagg, got {self.total_gpus}")
        for role, lists in self._lists.items():
            if large_pp:
                for dim, extra in _LARGE_PIPELINE_PARALLEL_LISTS.items():
                    lists[dim] = sorted(set(lists[dim]) | set(extra))
            lists["num_gpu_list"] = [n for n in lists["num_gpu_list"] if n <= self.total_gpus]
            # Prefill CP never runs on a decode worker.
            lists["cp_list"] = [1] if role == "decode" else cp_list
        self._fmha_from_data: set[str] = set()
        for role in self._roles:
            self._resolve_runtime_quant_modes(role)

    def _checkpoint_quant_modes(self) -> dict[str, object]:
        """Quant modes of the checkpoint, with the MoE mode mapped to the lane the backend runs."""
        inferred = _infer_quant_modes_from_raw_config(self._raw_config)
        moe = resolve_dsv4_moe_arch_mode(self._model, self._system, self._backend, None)
        if moe is None:
            moe = resolve_kimi_k3_moe_arch_mode(self._model, self._system, self._backend)
        if moe is None:
            moe = inferred.get("moe_quant_mode")
        architectures = self._raw_config.get("architectures")
        moe = resolve_vllm_moe_execution_mode(
            moe,
            self._backend,
            architectures[0] if isinstance(architectures, list) else self._raw_config.get("architecture"),
        )
        if (
            self._backend == "trtllm"
            and self._model in _GPTOSS_BLACKWELL_MODELS
            and perf_database.is_blackwell_system(self._system)
        ):
            moe = common.MoEQuantMode.w4a8_mxfp4_mxfp8
        fallbacks = {
            "gemm_quant_mode": common.GEMMQuantMode.bfloat16,
            "moe_quant_mode": common.MoEQuantMode.bfloat16,
            "kvcache_quant_mode": common.KVCacheQuantMode.bfloat16,
            "fmha_quant_mode": common.FMHAQuantMode.bfloat16,
            "comm_quant_mode": common.CommQuantMode.half,
        }
        resolved = dict(inferred, moe_quant_mode=moe)
        return {key: fallback if resolved.get(key) is None else resolved[key] for key, fallback in fallbacks.items()}

    def _resolve_runtime_quant_modes(self, role: str) -> None:
        """Map the role's checkpoint quant modes to what the system, backend and perf data serve."""
        modes = self._quant[role]
        if not perf_database.is_blackwell_system(self._system):
            # No native FP4 tensor cores: the runtimes dequantize FP4 weights to BF16.
            if modes["gemm_quant_mode"] == common.GEMMQuantMode.nvfp4:
                modes["gemm_quant_mode"] = common.GEMMQuantMode.nvfp4_wo
            if modes["moe_quant_mode"] == common.MoEQuantMode.nvfp4:
                modes["moe_quant_mode"] = common.MoEQuantMode.nvfp4_wo
        if role == "decode":
            return  # No generation table is keyed on the FMHA mode.
        fp8, bf16 = common.FMHAQuantMode.fp8, common.FMHAQuantMode.bfloat16
        if modes["fmha_quant_mode"] == bf16:
            sm_version = perf_database.load_system_spec(self._system).get("gpu", {}).get("sm_version")
            if trtllm_mla_runs_fp8(self._backend, sm_version, self._model, modes["kvcache_quant_mode"]):
                modes["fmha_quant_mode"] = fp8  # TRT-LLM runs MLA attention in FP8 on an FP8 KV cache.
        if modes["fmha_quant_mode"] != fp8:
            return

        # An inferred fp8 falls back to bfloat16 when bfloat16 has data in more of the context
        # attention tables the role's topologies reach (fused and large-EP) than fp8 has.
        regimes = {self._is_large_ep(role, topology) for topology in self.iter_parallel(role)} or {False}
        ctx_ops = [
            attention_op_keys(self._family, self._backend, large_ep, architecture=self._architecture)[0]
            for large_ep in sorted(regimes)
        ]
        database = self._database()
        if database is None:
            return
        gemm = modes["gemm_quant_mode"]
        supported: dict[str, list[str]] = {}
        for ctx_op in ctx_ops:
            table = ctx_op
            if ctx_op == "context_mla" and gemm != common.GEMMQuantMode.bfloat16:
                # Mixed-precision attention projections bypass the profiled MLA module row.
                excluded = attention_projection_exclusions(self._raw_config) & {"q", "kv", "o"}
                if excluded and excluded != {"q", "kv", "o"}:
                    table = "context_mla_granular"
            supported[ctx_op] = perf_database.context_fmha_supported_modes(
                database, table, modes["kvcache_quant_mode"], architecture=self._architecture, gemm_quant_mode=gemm
            )
        informative = [names for names in supported.values() if names]
        if sum(bf16.name in names for names in informative) > sum(fp8.name in names for names in informative):
            modes["fmha_quant_mode"] = bf16
            self._fmha_from_data.add(role)

    def _database(self):
        """The cell's perf database view, or None when its data is not packaged."""
        try:
            return perf_database.get_database_view(
                self._system,
                self._backend,
                self._version,
                allow_missing_data=self.database_mode != common.DatabaseMode.SILICON.name,
                database_mode=self.database_mode,
                transfer_policy=self.transfer_policy,
            )
        except Exception as exc:
            if isinstance(exc, FileNotFoundError) or perf_database.has_perf_data_not_available_cause(exc):
                return None
            raise

    def _gpus_per_node(self) -> int:
        spec = perf_database.load_system_spec(self._system)
        return int(spec.get("node", {}).get("num_gpus_per_node", 0) or 0)

    def _supports_cp(self) -> bool:
        model_class = _MODEL_REGISTRY.get(self._family)
        return model_class is not None and model_class.supports_cp(self._backend)

    def _large_ep_coverage(self, moe_quant_mode: common.MoEQuantMode) -> dict[str, dict[str, set[int]]]:
        """``{phase: {comm_backend: {moe_ep, ...}}}`` the perf data can price as large EP.

        An EP size counts for a phase when a communication backend of this framework has
        all-to-all data for the model shape at that EP and node span, admits the configuration,
        and the expert-compute table covers the shape. Missing data gives ``{}``.
        """
        if not self._is_moe or self._family not in LARGE_EP_READY_FAMILIES:
            return {}
        try:
            shape = MoEBlockShape.from_model_info(_get_model_info(self._model))
        except Exception:  # not a MoE checkpoint, or an unparsable config
            return {}
        gpus_per_node = self._gpus_per_node()
        sm_version = perf_database.load_system_spec(self._system).get("gpu", {}).get("sm_version")
        sm_version = int(sm_version) if sm_version is not None else None
        database = self._database()
        a2a_probe = getattr(database, "moe_a2a_coverage", None)
        coverage: dict[str, dict[str, set[int]]] = {}
        if not gpus_per_node or a2a_probe is None:
            return coverage
        for phase in ("context", "generation"):
            a2a = a2a_probe(shape.hidden_size, shape.topk, shape.num_experts, moe_quant_mode, phase)
            compute = moe_compute_coverage(
                database,
                backend_name=self._backend,
                hidden_size=shape.hidden_size,
                inter_size=shape.moe_inter_size,
                topk=shape.topk,
                num_experts=shape.num_experts,
                quant_mode=moe_quant_mode,
                phase=phase,
            )
            per_backend: dict[str, set[int]] = {}
            for name, comm_backend in MOE_A2A_BACKENDS.items():
                if self._backend not in comm_backend.frameworks or phase not in comm_backend.inference_phases:
                    continue
                eps = {
                    ep
                    for ep in compute
                    if a2a_covers_parallel(
                        a2a.get(name, set()),
                        framework=self._backend,
                        comm_backend=name,
                        moe_ep_size=ep,
                        expected_nodes=nodes_for(ep, gpus_per_node),
                        gpus_per_node=gpus_per_node,
                    )
                    and comm_backend.feasible(
                        topk=shape.topk,
                        num_experts=shape.num_experts,
                        moe_tp_size=1,
                        moe_ep_size=ep,
                        sm_version=sm_version,
                    )
                }
                if eps:
                    per_backend[name] = eps
            if per_backend:
                coverage[phase] = per_backend
        return coverage

    def _large_ep_eps(self, role: str) -> set[int]:
        """Covered EP sizes, in every phase the role needs, that span more than one node."""
        gpus_per_node = self._gpus_per_node()
        per_phase = [set().union(*self._coverage.get(phase, {}).values()) for phase in _LARGE_EP_PHASES[role]]
        return {ep for ep in set.intersection(*per_phase) if ep > gpus_per_node}

    def _is_large_ep(self, role: str, topology) -> bool:
        """Whether the perf data prices this topology with a MoE communication backend."""
        _tp, _pp, dp, moe_tp, moe_ep, _cp = topology
        if moe_tp != 1 or moe_ep <= 1:
            return False
        resolved = select_moe_comm_backend(
            self._coverage, backend_name=self._backend, attention_dp_size=dp, moe_ep_size=moe_ep
        )
        return set(_LARGE_EP_PHASES[role]) <= set(resolved)

    def _agg_lists(self) -> dict[str, dict[str, list[int]]]:
        sizes = [1, 2, 4, 8, 16] if self._is_moe or self._system in ("gb200", "gb300") else [1, 2, 4, 8]
        moe_sizes = sizes if self._is_moe else [1]
        lists = {"num_gpu_list": sizes, "tp_list": sizes, "pp_list": [1], "dp_list": moe_sizes}
        lists.update(moe_tp_list=moe_sizes, moe_ep_list=moe_sizes)
        eps = sorted(self._large_ep_eps("agg"))
        if eps:
            # The worker explores both regimes: the fused defaults and the multi-node EP ladder.
            ladder = _AGG_LARGE_EP_SIZES.get(self._backend, eps)
            for dim in ("num_gpu_list", "dp_list", "moe_ep_list"):
                lists[dim] = sorted(set(lists[dim]) | set(ladder))
        return {"agg": lists}

    def _disagg_lists(self) -> dict[str, dict[str, list[int]]]:
        def defaults(large_ep: bool) -> dict[str, dict[str, list[int]]]:
            pair = build_disagg_parallel_lists(
                backend_name=self._backend,
                is_moe=self._is_moe,
                prefill_system=self._system,
                decode_system=self._system,
                prefill_enable_wideep=large_ep,
                decode_enable_wideep=large_ep,
                moe_backend=None,
            )
            return dict(zip(self._roles, pair, strict=True))

        fused, wide = defaults(False), defaults(True)
        resolved = {}
        for role in self._roles:
            lists = fused[role]
            eps = sorted(self._large_ep_eps(role))
            if eps:
                # A covered role explores both regimes; vLLM's ladder is the covered EP sizes.
                lists = {dim: sorted(set(values) | set(wide[role][dim])) for dim, values in lists.items()}
                if self._backend == "vllm":
                    for dim in ("num_gpu_per_worker", "dp_list", "moe_ep_list"):
                        lists[dim] = sorted(set(lists[dim]) | set(eps))
            lists = dict(lists)
            lists["num_gpu_list"] = lists.pop("num_gpu_per_worker")
            resolved[role] = lists
        return resolved

    def iter_parallel(self, role: str):
        """Yield the role's ``[tp, pp, dp, moe_tp, moe_ep, cp]`` worker topologies."""
        backend = common.BackendName[self._backend]
        parallel = enumerate_parallel_config(**self._lists[role], is_moe=self._is_moe, backend=backend)
        if self._family == "MUSEGLIMMER" and backend == common.BackendName.sglang:
            # SGLang rejects a mixed attention TP/CP topology for Muse.
            parallel = [cfg for cfg in parallel if cfg[5] == 1 or (cfg[0] == 1 and cfg[2] == 1)]
        return iter(parallel)

    def build_model_config(self, *, role: str, parallel) -> sdk_config.ModelConfig:
        """Model configuration of one worker topology of the role."""
        tp, pp, dp, moe_tp, moe_ep, cp = parallel
        model_config = sdk_config.ModelConfig(
            tp_size=tp,
            pp_size=pp,
            attention_dp_size=dp,
            moe_tp_size=moe_tp,
            moe_ep_size=moe_ep,
            cp_size=cp,
            **self._quant[role],
            forward_model=self.forward_model or "op_level",
            num_gpus_per_node=self._gpus_per_node() or None,
            system=self._system,
            _gemm_quant_mode_is_explicit=False,
            _fmha_quant_mode_from_data=role in self._fmha_from_data,
        )
        # Large EP is a property of the topology: the data decides its communication backend.
        resolve_model_config_moe_comm(
            model_config,
            model_path=self._model,
            backend_name=self._backend,
            database=self._database(),
            required_phases=_LARGE_EP_PHASES[role],
            coverage_snapshot=self._coverage,
        )
        if role != "decode":
            resolve_sglang_mla_compute(
                model_config,
                self._model,
                self._backend,
                self._version,
                perf_database.load_system_spec(self._system),
                fmha_quant_mode_explicit=False,
            )
        return model_config


class SupportMatrix:
    """
    Helper to generate and validate the model/system/backend/version support matrix.
    """

    def __init__(self):
        logger.info("Loading models...")
        self.models: set[str] = self.get_models()
        logger.info("Found %d models", len(self.models))
        # database structure: {system: {backend: [version]}}
        logger.info("Discovering perf databases...")
        self.databases: dict[str, dict[str, list[str]]] = self.load_databases()
        logger.info("Discovered perf databases for %d systems", len(self.databases))

    def get_models(self):
        """Get the curated model roster used by default matrix generation."""
        return set[str](common.SupportMatrixHFModels)

    def get_architecture(self, huggingface_id: str) -> str:
        """Get the HuggingFace architecture for a model."""
        try:
            return _get_model_info(huggingface_id)["architecture"]
        except Exception as exc:
            raise ModelMetadataError(f"Failed to load model metadata for {huggingface_id!r}: {exc}") from exc

    def get_systems(self):
        return set(common.SupportedSystems)

    def get_backends(self):
        return set(x.value for x in common.BackendName)

    def load_databases(self):
        return perf_database.get_supported_databases()

    def __get_hardware_and_backend_combinations(self) -> list[tuple[str, str, str]]:
        """
        Iterate over all combinations of hardware, and inference backend, version.
        """
        for hardware in common.sort_support_matrix_systems(self.get_systems()):
            hardware_databases = self.databases.get(hardware, {})
            for backend in sorted(self.get_backends()):
                for version in sorted(hardware_databases.get(backend, [])):
                    yield hardware, backend, version

    def __get_model_and_hardware_and_backend_combinations(self) -> list[tuple[str, str, str, str]]:
        """
        Iterate over all combinations of models, hardware, and inference backend, version.
        """
        for hardware, backend, version in self.__get_hardware_and_backend_combinations():
            for model in self.models:
                yield model, hardware, backend, version

    def generate_combinations(self):
        """
        Generate all combinations of models, hardware, and inference backend, version.
        """
        combinations = sorted(self.__get_model_and_hardware_and_backend_combinations(), key=_combination_sort_key)
        return combinations

    @staticmethod
    def _create_task(
        *,
        mode: str,
        model: str,
        system: str,
        backend: str,
        version: str,
        constraints: TestConstraints,
        database_mode: str | None = None,
    ) -> MatrixTask:
        # The FPE planner passes ``database_mode="SILICON"``; the env is only a
        # fallback default for any other direct caller.
        resolved_mode = database_mode or os.environ.get("AIC_SM_DATABASE_MODE", "SILICON")
        common_kwargs = {
            "total_gpus": constraints.total_gpus,
            "isl": constraints.isl,
            "osl": constraints.osl,
            "prefix": constraints.prefix,
            "ttft": constraints.ttft,
            "tpot": constraints.tpot,
            # Hardcoded (not a parameter): the config value outranks the ambient
            # AICONFIGURATOR_ENGINE_STEP_BACKEND env var, so PASS/FAIL cannot
            # become host-dependent (an unknown ambient value would raise in
            # should_use_rust_engine_step).
            "engine_step_backend": "rust",
            "database_mode": resolved_mode,
            # Optional fine-grained HYBRID transfer policy for coverage experiments
            # (e.g. AIC_SM_TRANSFERS="off" or "xshape,xquant"). None -> all kinds on.
            "transfer_policy": os.environ.get("AIC_SM_TRANSFERS") or None,
        }
        if mode == "disagg":
            # Disaggregated serving has no shared top-level worker fields; fan out to both roles.
            return MatrixTask(
                serving_mode="disagg",
                prefill_model_path=model,
                decode_model_path=model,
                prefill_system_name=system,
                decode_system_name=system,
                prefill_backend_name=backend,
                decode_backend_name=backend,
                prefill_backend_version=version,
                decode_backend_version=version,
                **common_kwargs,
            )
        return MatrixTask(
            serving_mode="agg",
            model_path=model,
            system_name=system,
            backend_name=backend,
            backend_version=version,
            **common_kwargs,
        )
