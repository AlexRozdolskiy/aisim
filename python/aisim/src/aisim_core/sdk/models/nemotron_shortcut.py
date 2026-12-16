# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# vLLM geometry adapted from https://github.com/vllm-project/vllm/tree/418af607309d819bf091229bcc3d8ca8e5ce007f
# vllm/models/nemotron_shortcut/nvidia/{model,gdp}.py, moe/layer.py and
# vllm/model_executor/layers/quantization/modelopt.py (Apache-2.0).
# Decoder, MTP and weight geometry adapted from NVIDIA TensorRT-LLM:
# https://github.com/NVIDIA/TensorRT-LLM/tree/4b604a2ad76358492413c6e04c6cb436a5d03d79/tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut

from __future__ import annotations

import math
import re
from fnmatch import fnmatch

import aisim_core.sdk.operations as ops
from aisim_core.sdk import common
from aisim_core.sdk.errors import InvalidEngineConfigurationError
from aisim_core.sdk.memory.nemotron_shortcut import (
    gdp_state_bytes_per_request,
    index_state_buffer_bytes,
    validate_trtllm_nemotron_shortcut_config,
)
from aisim_core.sdk.models.base import BaseModel, register_model
from aisim_core.sdk.models.blocks.vit import build_encoder_ops
from aisim_core.sdk.models.helpers import (
    MXFP8_BLOCK_SIZE,
    _mixed_precision_algo_gemm_mode,
    merged_mixed_precision_targets,
    quant_exclude_patterns,
)
from aisim_core.sdk.nemotron_shortcut import (
    ARCHITECTURE as NEMOTRON_SHORTCUT_NVSA_ARCH,
)
from aisim_core.sdk.nemotron_shortcut import (
    ATTENTION_LAYER_KINDS,
    GDP_LAYER_KINDS,
    MLP_LAYER_KINDS,
    MOE_LAYER_KINDS,
    REQUIRED_FLAGS,
)

_DRAFT_PREFIX = "draft_"
OP_LEVEL_REFUSAL = (
    "Nemotron shortcut has no op-level graph (no gated delta product or one-KV-head sparse-attention operator data); "
    "time it with a fitted estimator: estimation_mode fpm_regression or fpm_learned"
)
CAPACITY_REFUSAL = (
    "Nemotron shortcut token capacity requires runtime cache reservations: this model does not derive the GDP "
    "state per request or, with sparse attention, the indexer keys per token; supply an fpm_profile with measured "
    "resources, or for replay kv_cache.capacity.blocks, kv_cache.bytes_per_token and kv_cache.state_cache"
)
_LAYERS = "model.language_model.layers"
_BF16 = 2
_FP32 = 4
_GDP_LINEARS = ("mixer.in_proj", "mixer.out_proj")
_ATTENTION_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
_INDEXER_LINEARS = ("self_attn.indexer.q_proj", "self_attn.indexer.k_proj")
_MLP_LINEARS = ("mlp.up_proj", "mlp.down_proj")
_MOE_LINEARS = (
    "moe.fc1_latent_proj",
    "moe.fc2_latent_proj",
    "moe.shared_experts.up_proj",
    "moe.shared_experts.down_proj",
)


@register_model("NEMOTRONSHORTCUT")
class NemotronShortcutModel(BaseModel):
    @classmethod
    def create(cls, model_info: dict, model_config, backend_name: str) -> BaseModel:
        return cls(
            model_info["model_path"],
            model_info["model_family"],
            model_info["architecture"],
            model_info["layers"],
            model_info["n"],
            model_info["n_kv"],
            model_info["d"],
            model_info["hidden_size"],
            model_info["inter_size"],
            model_info["vocab"],
            model_info["context"],
            model_config,
            model_info["extra_params"],
            raw_config=model_info.get("raw_config") or {},
            allow_checkpoint_split=not model_info.get("gemm_quant_mode_is_explicit", False),
            allow_moe_checkpoint_split=not model_info.get("moe_quant_mode_is_explicit", False),
            backend_name=backend_name,
        )

    def __init__(
        self,
        *args,
        raw_config: dict,
        allow_checkpoint_split: bool,
        allow_moe_checkpoint_split: bool,
        backend_name: str,
    ) -> None:
        self._backend_name = backend_name
        super().__init__(*args)
        cfg = self.extra_params
        if not isinstance(cfg, common.NemotronShortcutConfig):
            raise InvalidEngineConfigurationError("Nemotron Shortcut requires its parsed configuration")
        if self.config.spec_state_mode not in (None, "intermediate_promotion", "state_replay"):
            raise InvalidEngineConfigurationError("invalid spec_state_mode")
        if self.config.sparse_kv_offload is not None:
            offload = self.config.sparse_kv_offload
            if (
                backend_name != "trtllm"
                or self._nextn
                or not isinstance(offload, dict)
                or set(offload) != {"miss_rate", "fetch_overlap"}
                or any(
                    type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                    for value in offload.values()
                )
            ):
                raise InvalidEngineConfigurationError("invalid sparse_kv_offload configuration")
        if self.config.spec_state_mode is not None and backend_name != "trtllm":
            raise InvalidEngineConfigurationError("spec_state_mode requires backend=trtllm")
        self._shortcut = cfg
        self._topk = cfg.topk
        self._num_experts = cfg.num_experts
        self._moe_inter_size = cfg.moe_inter_size
        if self._backend_name != "trtllm":
            self._init_vllm(raw_config)
            return
        tp = self.config.tp_size
        try:
            validate_trtllm_nemotron_shortcut_config(cfg, nextn=self._nextn, tp_size=tp, num_heads=self._num_heads)
        except ValueError as error:
            raise InvalidEngineConfigurationError(str(error)) from error
        if (
            self.config.pp_size != 1
            or self.config.cp_size != 1
            or tp * self.config.attention_dp_size != self.config.moe_tp_size * self.config.moe_ep_size
        ):
            raise InvalidEngineConfigurationError("unsupported Nemotron Shortcut parallelism")
        if cfg.num_experts % self.config.moe_ep_size or cfg.moe_inter_size % self.config.moe_tp_size:
            raise InvalidEngineConfigurationError("Nemotron Shortcut expert dimensions must divide MoE parallelism")
        self._allow_checkpoint_split = allow_checkpoint_split
        self._allow_moe_checkpoint_split = allow_moe_checkpoint_split
        self._targets, self._targets_only = merged_mixed_precision_targets(raw_config)
        self._targets_only |= any(".layers." in path for path in self._targets)
        self._quant_dynamic = raw_config.get("quant_dynamic")
        self.context_ops = self._trunk_ops(True)
        self.generation_ops = self._trunk_ops(False)
        if self._nextn:
            self.context_ops.extend(self._draft_ops(True, 1, False))
            self.generation_ops.extend(self._draft_ops(False, 1, False))
            if self._nextn > 1:
                self.generation_ops.extend(self._draft_ops(False, self._nextn - 1, True))
        if cfg.vision_config is not None:
            self.encoder_config = cfg.vision_config
            if not self.config.language_only:
                # TRT-LLM ShortcutVisionFrontend (nemotron_shortcut/vision.py:162-163) keeps the vision tower
                # whole/replicated on every rank; supports_mm_encoder_data_parallel stays False (no TP shard/DP gather).
                self.encoder_ops = build_encoder_ops(cfg.vision_config, 1, projector_activation_indices=(1,))

    def _init_vllm(self, raw_config: dict) -> None:
        for name in REQUIRED_FLAGS:
            if not isinstance(getattr(self._shortcut, name), bool):
                raise ValueError(f"Nemotron shortcut text_config must declare {name} as true or false")
        quant_algo = raw_config.get("quant_algo")
        if quant_algo not in (None, "mxfp8"):
            raise ValueError(f"Nemotron shortcut resident weights model BF16 or MXFP8 checkpoints, not {quant_algo!r}")
        self._mxfp8 = quant_algo == "mxfp8"
        self._excluded = tuple(dict.fromkeys(quant_exclude_patterns(raw_config)))
        self._excluded_names = frozenset(self._excluded)
        if self._mxfp8:
            for index, kind in enumerate(self._shortcut.layer_types):
                names = (
                    (_GDP_LINEARS if kind in GDP_LAYER_KINDS else ())
                    + (_ATTENTION_LINEARS if kind in ATTENTION_LAYER_KINDS else ())
                    + (_INDEXER_LINEARS if kind in ATTENTION_LAYER_KINDS and self._shortcut.sparse_attention else ())
                    + (_MLP_LINEARS if kind in MLP_LAYER_KINDS else ())
                    + (_MOE_LINEARS if kind in MOE_LAYER_KINDS else ())
                )
                for name in names:
                    if not self._is_excluded(f"{_LAYERS}.{index}.{name}"):
                        raise ValueError(
                            f"Nemotron shortcut resident weights model MXFP8 routed experts only; "
                            f"{_LAYERS}.{index}.{name} is quantized in this checkpoint"
                        )
            if not self._shortcut.tie_word_embeddings and not self._is_excluded("lm_head"):
                raise ValueError(
                    "Nemotron shortcut resident weights model MXFP8 routed experts only; "
                    "lm_head is quantized in this checkpoint"
                )

    @property
    def context_ops(self):
        if self._backend_name != "trtllm":
            raise NotImplementedError(OP_LEVEL_REFUSAL)
        return self._context_ops

    @context_ops.setter
    def context_ops(self, value):
        if self._backend_name != "trtllm":
            if value:
                raise NotImplementedError(OP_LEVEL_REFUSAL)
            return
        self._context_ops = value

    @property
    def generation_ops(self):
        if self._backend_name != "trtllm":
            raise NotImplementedError(OP_LEVEL_REFUSAL)
        return self._generation_ops

    @generation_ops.setter
    def generation_ops(self, value):
        if self._backend_name != "trtllm":
            if value:
                raise NotImplementedError(OP_LEVEL_REFUSAL)
            return
        self._generation_ops = value

    def _is_excluded(self, module: str) -> bool:
        return module in self._excluded_names or any(
            pattern in module or fnmatch(module, pattern) for pattern in self._excluded
        )

    def _gemm_mode(self, marker: str, *, draft: bool = False) -> common.GEMMQuantMode:
        if not self._allow_checkpoint_split:
            return self.config.gemm_quant_mode
        if draft:
            return common.GEMMQuantMode.bfloat16
        matches = {
            path: algo
            for path, algo in self._targets.items()
            if (path == marker or path.endswith("." + marker)) and ".mtp." not in path and not path.startswith("mtp.")
        }
        algos = set(matches.values())
        modes = {_mixed_precision_algo_gemm_mode(algo, self._quant_dynamic) for algo in algos}
        if self._targets_only and marker != "lm_head":
            if marker.startswith("mixer."):
                kinds = {"linear_attention", "shortcut_moe_gdp"}
            elif marker.startswith("self_attn."):
                kinds = {"shortcut_moe_attn"}
            elif marker.startswith("mlp."):
                kinds = {"mlp"}
            else:
                kinds = {"shortcut_moe_gdp", "shortcut_moe_attn"}
            expected = {i for i, kind in enumerate(self.extra_params.layer_types) if kind in kinds}
            present = {
                int(match.group(1)) for path in matches if (match := re.search(r"(?:^|\.)layers\.(\d+)\.", path))
            }
            if expected - present:
                modes.add(common.GEMMQuantMode.bfloat16)
        if len(modes) > 1 or None in modes:
            raise InvalidEngineConfigurationError(f"inconsistent checkpoint precision for {marker}")
        if modes:
            return next(iter(modes))
        return common.GEMMQuantMode.bfloat16 if self._targets_only else self.config.gemm_quant_mode

    def _moe_mode(self, draft: bool) -> common.MoEQuantMode:
        if draft and self._allow_moe_checkpoint_split:
            return common.MoEQuantMode.bfloat16
        if self._allow_moe_checkpoint_split and self._targets_only:
            matches = {
                path: algo
                for path, algo in self._targets.items()
                if ".moe.experts" in path and ".mtp." not in path and not path.startswith("mtp.")
            }
            modes = set()
            for algo in matches.values():
                token = {"mxfp8": "fp8_block"}.get(algo, algo)
                try:
                    modes.add(common.MoEQuantMode[token])
                except KeyError as error:
                    raise InvalidEngineConfigurationError(f"unsupported MoE precision {algo!r}") from error
            expected = {
                i
                for i, kind in enumerate(self.extra_params.layer_types)
                if kind in {"shortcut_moe_gdp", "shortcut_moe_attn"}
            }
            present = {
                int(match.group(1)) for path in matches if (match := re.search(r"(?:^|\.)layers\.(\d+)\.", path))
            }
            if expected - present:
                modes.add(common.MoEQuantMode.bfloat16)
            if len(modes) > 1:
                raise InvalidEngineConfigurationError("inconsistent checkpoint precision for routed experts")
            if modes:
                return next(iter(modes))
        return self.config.moe_quant_mode

    def _serial(self, op, context: bool, draft: bool):
        if (
            not context
            and not draft
            and self._nextn
            and self.config.kvcache_quant_mode == common.KVCacheQuantMode.nvfp4
        ):
            op._scale_factor *= self.verify_width
            op._draft_token_width = (1, self.verify_width)
        return op

    def _ar(self, name: str, count: int, hidden: int, context: bool, draft: bool):
        return self._serial(ops.CustomAllReduce(name, count, hidden, self.config.tp_size), context, draft)

    @staticmethod
    def _unfused_ew(name: str, count: int, dim_in: int, dim_out: int, kernels: int):
        return ops.ElementWise(
            name, count * kernels, max(1, round(dim_in / kernels)), max(1, round(dim_out / kernels)), 0.8
        )

    def _attention_ops(self, prefix: str, count: int, context: bool, draft: bool, width: int) -> list:
        h, tp, cfg = self._hidden_size, self.config.tp_size, self.extra_params
        q = self._num_heads // tp * self._head_size
        kv = self._num_kv_heads_per_gpu * self._head_size
        proj_specs = (
            ("q", "self_attn.q_proj", q),
            ("k", "self_attn.k_proj", kv),
            ("v", "self_attn.v_proj", kv),
            ("idx_q", "self_attn.indexer.q_proj", cfg.index_head_dim),
            ("idx_k", "self_attn.indexer.k_proj", cfg.index_head_dim),
        )
        proj_modes = [self._gemm_mode(marker, draft=draft) for _, marker, _ in proj_specs]
        if all(mode == common.GEMMQuantMode.bfloat16 for mode in proj_modes):
            layers = [
                ops.GEMM(f"{prefix}_qkv_proj", count, q + 2 * kv, h, common.GEMMQuantMode.bfloat16),
                ops.GEMM(f"{prefix}_idx_qk_proj", count, 2 * cfg.index_head_dim, h, common.GEMMQuantMode.bfloat16),
            ]
        else:
            layers = [
                ops.GEMM(f"{prefix}_{name}_proj", count, out, h, mode)
                for (name, _, out), mode in zip(proj_specs, proj_modes, strict=True)
            ]
        module = ops.ContextNVSAModule if context else ops.GenerationNVSAModule
        layers.append(
            module(
                f"{prefix}_nvsa",
                count,
                NEMOTRON_SHORTCUT_NVSA_ARCH,
                self._num_heads // tp,
                self._num_kv_heads_per_gpu,
                self._head_size,
                1,
                1,
                cfg.index_head_dim,
                cfg.index_topk,
                self.config.kvcache_quant_mode,
                self.config.fmha_quant_mode,
                verify_width=width,
                sparse_kv_offload=self.config.sparse_kv_offload is not None,
                sparse_kv_miss_rate=(self.config.sparse_kv_offload or {}).get("miss_rate", 0.0),
                sparse_kv_fetch_overlap=(self.config.sparse_kv_offload or {}).get("fetch_overlap", 0.0),
            )
        )
        layers.append(ops.GEMM(f"{prefix}_o_proj", count, h, q, self._gemm_mode("self_attn.o_proj", draft=draft)))
        if tp > 1:
            layers.append(self._ar(f"{prefix}_attn_ar", count, h, context, draft))
        return layers

    def _moe_ops(self, prefix: str, count: int, context: bool, draft: bool) -> list:
        cfg, h, tp = self.extra_params, self._hidden_size, self.config.tp_size
        latent, shared = cfg.moe_latent_size, cfg.moe_shared_expert_intermediate_size // tp
        mode = self._moe_mode(draft)
        if mode == common.MoEQuantMode.bfloat16 and (draft or self.config.moe_kernel_source is None):
            source = "torch_grouped_mm_bf16"
        else:
            source = self.config.moe_kernel_source
            if source is None and mode == common.MoEQuantMode.nvfp4:
                # TODO(trtllm-tolist-fix): once TRT-LLM replaces grouped_quantized_experts (counts.tolist() + masked
                # tiles) with fused variable-M NVFP4 MoE, switch/version-gate this default to the single fused
                # kernel_source instead of splitting eager (context) vs graph (generation).
                source = f"flashinfer_masked_nvfp4_{'eager' if context else 'graph'}"
        layers = [
            ops.GEMM(f"{prefix}_router", count, cfg.num_experts, h, common.GEMMQuantMode.bfloat16),
            self._unfused_ew(f"{prefix}_routing", count, cfg.num_experts, cfg.topk, 5),
            ops.GEMM(f"{prefix}_fc1_latent", count, latent, h, self._gemm_mode("moe.fc1_latent_proj", draft=draft)),
        ]
        if self.config.attention_dp_size > 1:
            layers.append(
                ops.NCCL(
                    f"{prefix}_latent_ag",
                    count,
                    "all_gather",
                    latent,
                    self.config.attention_dp_size,
                    self.config.comm_quant_mode,
                )
            )
            layers.append(
                ops.NCCL(
                    f"{prefix}_route_ag",
                    count * 2,
                    "all_gather",
                    2 * cfg.topk,
                    self.config.attention_dp_size,
                    self.config.comm_quant_mode,
                )
            )
        layers.append(
            ops.MoE(
                f"{prefix}_experts",
                count,
                latent,
                cfg.moe_inter_size,
                cfg.topk,
                cfg.num_experts,
                self.config.moe_tp_size,
                self.config.moe_ep_size,
                mode,
                "power_law_1.2"
                if self.config.workload_distribution == "power_law"
                else self.config.workload_distribution,
                self.config.attention_dp_size,
                is_context=context,
                is_gated=False,
                moe_kernel_source=source,
            )
        )
        if self.config.attention_dp_size > 1:
            layers.append(
                ops.NCCL(
                    f"{prefix}_latent_rs",
                    count,
                    "reduce_scatter",
                    2 * latent,
                    self.config.attention_dp_size,
                    self.config.comm_quant_mode,
                )
            )
        elif tp > 1:
            layers.append(self._ar(f"{prefix}_latent_ar", count, latent, context, draft))
        layers.extend(
            [
                self._unfused_ew(f"{prefix}_fc2_norm", count, 2 * latent, 2 * latent, 4),
                ops.GEMM(f"{prefix}_fc2_latent", count, h, latent, self._gemm_mode("moe.fc2_latent_proj", draft=draft)),
                ops.GEMM(
                    f"{prefix}_shared_up", count, shared, h, self._gemm_mode("moe.shared_experts.up_proj", draft=draft)
                ),
                self._unfused_ew(f"{prefix}_shared_relu2", count, shared, shared, 4),
                ops.GEMM(
                    f"{prefix}_shared_down",
                    count,
                    h,
                    shared,
                    self._gemm_mode("moe.shared_experts.down_proj", draft=draft),
                ),
            ]
        )
        if tp > 1:
            layers.append(self._ar(f"{prefix}_shared_ar", count, h, context, draft))
        return layers

    def _trunk_ops(self, context: bool) -> list:
        cfg, h, tp = self.extra_params, self._hidden_size, self.config.tp_size
        phase = "context" if context else "generation"
        gdp = cfg.layer_types.count("linear_attention") + cfg.layer_types.count("shortcut_moe_gdp")
        attn = cfg.layer_types.count("shortcut_moe_attn")
        moe = cfg.layer_types.count("shortcut_moe_gdp") + attn
        mlp = cfg.layer_types.count("mlp")
        heads, groups = cfg.gdp_num_heads // tp, cfg.gdp_num_groups // tp
        value = heads * cfg.gdp_head_dim
        projection = cfg.gdp_in_proj_rows // tp
        width = 1 if context else self.verify_width
        gdp_phase = "context" if context else ("verify" if self._nextn else "generation")
        layers = [
            ops.Embedding(f"{phase}_embedding", 1, self._vocab_size, h),
            self._unfused_ew(
                f"{phase}_wide_update",
                len(cfg.layer_types) + moe,
                2 * cfg.wide_residual_num_streams * h + h,
                2 * cfg.wide_residual_num_streams * h,
                3,
            ),
            self._serial(
                self._unfused_ew(
                    f"{phase}_wide_read",
                    len(cfg.layer_types) + 2 * moe + 1,
                    2 * cfg.wide_residual_num_streams * h,
                    h,
                    2,
                ),
                context,
                False,
            ),
            self._serial(
                self._unfused_ew(f"{phase}_rmsnorm", len(cfg.layer_types) + 2 * moe + 1, 2 * h, 2 * h, 4),
                context,
                False,
            ),
        ]
        if gdp:
            layers.extend(
                [
                    ops.GEMM(f"{phase}_gdp_in_proj", gdp, projection, h, self._gemm_mode("mixer.in_proj")),
                    ops.GDPKernel(
                        f"{phase}_gdp_conv",
                        gdp,
                        "causal_conv1d_fwd" if context else "causal_conv1d_update",
                        gdp_phase,
                        h,
                        cfg.gdp_conv_kernel,
                        heads,
                        groups,
                        cfg.gdp_head_dim,
                        cfg.gdp_key_head_dim,
                        cfg.gdp_num_householder,
                        0 if context else width,
                        not context and width > 1 and self.config.spec_state_mode != "state_replay",
                    ),
                    ops.GDPKernel(
                        f"{phase}_gdp_recurrent",
                        gdp,
                        "gdp_recurrent" if context else "gdp_decode",
                        gdp_phase,
                        h,
                        cfg.gdp_conv_kernel,
                        heads,
                        groups,
                        cfg.gdp_head_dim,
                        cfg.gdp_key_head_dim,
                        cfg.gdp_num_householder,
                        0 if context else width,
                        not context and width > 1 and self.config.spec_state_mode != "state_replay",
                    ),
                    self._unfused_ew(f"{phase}_gdp_gated_norm", gdp, 2 * value, 2 * value, 4),
                    ops.GEMM(f"{phase}_gdp_out_proj", gdp, h, value, self._gemm_mode("mixer.out_proj")),
                ]
            )
            if tp > 1:
                layers.append(self._ar(f"{phase}_gdp_ar", gdp, h, context, False))
        if attn:
            layers.extend(self._attention_ops(f"{phase}_attn", attn, context, False, width))
        if moe:
            layers.extend(self._moe_ops(f"{phase}_moe", moe, context, False))
        if mlp:
            inter = self._inter_size // tp
            layers.extend(
                [
                    ops.GEMM(f"{phase}_mlp_up", mlp, inter, h, self._gemm_mode("mlp.up_proj")),
                    self._unfused_ew(f"{phase}_mlp_relu2", mlp, inter, inter, 4),
                    ops.GEMM(f"{phase}_mlp_down", mlp, h, inter, self._gemm_mode("mlp.down_proj")),
                ]
            )
            if tp > 1:
                layers.append(self._ar(f"{phase}_mlp_ar", mlp, h, context, False))
        layers.append(ops.GEMM(f"{phase}_logits_gemm", 1, self._vocab_size // tp, h, self._gemm_mode("lm_head")))
        if tp > 1:
            layers.append(
                ops.NCCL(f"{phase}_logits_ag", 1, "all_gather", self._vocab_size, tp, self.config.comm_quant_mode)
            )
        return layers

    def _draft_ops(self, context: bool, count: int, narrowed: bool) -> list:
        phase = "context" if context else ("generation_next" if narrowed else "generation")
        prefix = f"{_DRAFT_PREFIX}{phase}"
        h = self._hidden_size
        width = 1 if context or narrowed else self.verify_width
        layers = [
            self._unfused_ew(f"{prefix}_input_norms", count, 4 * h, 4 * h, 8),
            ops.GEMM(f"{prefix}_eh_proj", count, h, 2 * h, self._gemm_mode("mtp.eh_proj", draft=True)),
            self._unfused_ew(f"{prefix}_attn_norm", count, 2 * h, 2 * h, 4),
            *self._attention_ops(prefix, count, context, True, width),
            self._unfused_ew(f"{prefix}_moe_norm", count, 2 * h, 2 * h, 4),
            *self._moe_ops(prefix, count, context, True),
            self._unfused_ew(f"{prefix}_final_norm", count, 2 * h, 2 * h, 4),
            ops.GEMM(
                f"{prefix}_logits_gemm", count, self._vocab_size // self.config.tp_size, h, self._gemm_mode("lm_head")
            ),
        ]
        if self.config.tp_size > 1:
            layers.append(
                ops.NCCL(
                    f"{prefix}_logits_ag",
                    count,
                    "all_gather",
                    self._vocab_size,
                    self.config.tp_size,
                    self.config.comm_quant_mode,
                )
            )
        if narrowed:
            for op in layers:
                op._draft_token_width = (1, self.verify_width)
        return layers

    def _gdp_state_bytes_per_request(self) -> int:
        return gdp_state_bytes_per_request(self.extra_params, self.config.tp_size)

    def get_kvcache_elements_per_token(self) -> int:
        if self._backend_name != "trtllm":
            kv_heads = max(1, self._num_kv_heads // self.config.tp_size)
            return self._shortcut.count(ATTENTION_LAYER_KINDS) * 2 * kv_heads * self._head_size
        layers = self.extra_params.layer_types.count("shortcut_moe_attn") + int(self._nextn > 0)
        return layers * 2 * self._num_kv_heads_per_gpu * self._head_size

    def _cache_bytes_per_token(self) -> float:
        layers = self.extra_params.layer_types.count("shortcut_moe_attn") + int(self._nextn > 0)
        index = layers * self.extra_params.index_head_dim * 2
        return index + (
            0
            if self.config.sparse_kv_offload is not None
            else self.get_kvcache_elements_per_token() * self.config.kvcache_quant_mode.value.memory
        )

    def get_kvcache_bytes_per_sequence(self, seq_len: int) -> float:
        if self._backend_name != "trtllm":
            return super().get_kvcache_bytes_per_sequence(seq_len)
        return max(0, seq_len) * self._cache_bytes_per_token() + self._gdp_state_bytes_per_request()

    def get_kvcache_max_tokens(self, kv_budget_bytes: float) -> int:
        if self._backend_name != "trtllm":
            raise ValueError(CAPACITY_REFUSAL)
        return max(0, int((kv_budget_bytes - self._gdp_state_bytes_per_request()) // self._cache_bytes_per_token()))

    def get_kvcache_batch_capacity(self, kv_budget_bytes: float, max_batch_size: int) -> int:
        if self._backend_name != "trtllm":
            return super().get_kvcache_batch_capacity(kv_budget_bytes, max_batch_size)
        return max(
            0,
            int(
                (kv_budget_bytes - max_batch_size * self._gdp_state_bytes_per_request())
                // self._cache_bytes_per_token()
            ),
        )

    def get_index_state_buffer_bytes(self, max_batch_size: int, max_seq_len: int) -> int:
        if self._backend_name != "trtllm":
            return 0
        return index_state_buffer_bytes(
            max_batch_size,
            max_seq_len,
            self._nextn,
            self.extra_params.index_topk,
            self.config.kvcache_quant_mode == common.KVCacheQuantMode.nvfp4,
        )

    def get_additional_activation_bytes(self, num_tokens: int) -> float:
        if self._backend_name != "trtllm":
            return super().get_additional_activation_bytes(num_tokens)
        return float(num_tokens * self.extra_params.wide_residual_num_streams * self._hidden_size * 4)

    def get_mtp_intermediate_scratch_bytes(self, max_batch_size: int) -> int:
        if self._backend_name != "trtllm":
            return 0
        return (
            max_batch_size * self.verify_width * self._gdp_state_bytes_per_request()
            if self._nextn and self.config.spec_state_mode != "state_replay"
            else 0
        )

    def get_resident_weights_bytes(self) -> float:
        if self._backend_name != "trtllm":
            return self._vllm_resident_weights_bytes()
        cfg = self.extra_params
        weights = sum(
            op.get_weights()
            for op in self.context_ops
            if not op._name.startswith(_DRAFT_PREFIX)
            and not (cfg.tie_word_embeddings and op._name == "context_logits_gemm")
        )
        weights += sum(
            op.get_weights()
            for op in self.context_ops
            if op._name.startswith(_DRAFT_PREFIX) and not op._name.endswith("_logits_gemm")
        )
        conv = cfg.gdp_conv_dim // self.config.tp_size
        gdp = cfg.layer_types.count("linear_attention") + cfg.layer_types.count("shortcut_moe_gdp")
        return float(weights + gdp * conv * cfg.gdp_conv_kernel * 2)

    def _vllm_resident_weights_bytes(self) -> float:
        """Language-model weights on one rank, as vLLM shards and stores them."""
        cfg = self._shortcut
        tp = self.config.tp_size
        moe_tp, moe_ep = self.config.moe_tp_size or 1, self.config.moe_ep_size or 1
        hidden = self._hidden_size
        streams = cfg.wide_residual_num_streams
        padded_vocab = -(-self._vocab_size // 64) * 64
        vocab_rows = -(-padded_vocab // tp)
        total = vocab_rows * hidden * _BF16 * (1 if cfg.tie_word_embeddings else 2)
        total += hidden * _BF16 + streams * _BF16
        value_dim = cfg.gdp_num_heads * cfg.gdp_head_dim
        gdp = (
            (cfg.gdp_in_proj_rows * hidden + hidden * value_dim + cfg.gdp_conv_dim * cfg.gdp_conv_kernel + value_dim)
            * _BF16
            + 2 * cfg.gdp_num_heads * _FP32
        ) // tp
        q_dim = self._num_heads * self._head_size
        indexer_rows = 2 * cfg.index_head_dim if cfg.sparse_attention else 0
        attention = (
            2 * q_dim * hidden * _BF16 // tp
            + (2 * max(1, self._num_kv_heads // tp) * self._head_size + indexer_rows) * hidden * _BF16
        )
        mlp = 2 * hidden * self._inter_size * _BF16 // tp
        local_experts = -(-self._num_experts // moe_ep)
        local_inter = -(-self._moe_inter_size // moe_tp)
        expert_weights = local_experts * 2 * cfg.moe_latent_size * local_inter
        moe_rest = (
            (2 * cfg.moe_latent_size * hidden + self._num_experts * hidden) * _BF16
            + self._num_experts * _FP32
            + 2 * hidden * cfg.moe_shared_expert_intermediate_size * _BF16 // tp
            + 2 * hidden * _BF16
            + (cfg.moe_latent_size if cfg.moe_use_norm_before_up_proj else 0) * _BF16
            + (hidden if cfg.moe_shortcut_post_norm else 0) * _BF16
        )
        connection = (2 + cfg.wide_residual_learned_retention) * streams * _BF16
        for index, kind in enumerate(cfg.layer_types):
            total += hidden * _BF16
            total += gdp if kind in GDP_LAYER_KINDS else 0
            total += attention if kind in ATTENTION_LAYER_KINDS else 0
            total += mlp if kind in MLP_LAYER_KINDS else 0
            if kind in MOE_LAYER_KINDS:
                if self._mxfp8 and not self._is_excluded(f"{_LAYERS}.{index}.moe.experts"):
                    total += expert_weights + expert_weights // MXFP8_BLOCK_SIZE
                else:
                    total += expert_weights * _BF16
                total += moe_rest + 2 * connection + streams * _BF16
            else:
                total += connection
        return float(total)
