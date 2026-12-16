# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lower a ranked AISim Sweeper candidate into ``GeneratorRequest``.

The Sweeper owns search and ranking. The generator owns deterministic lowering
and artifact rendering. This module is the deliberately small boundary between
those components: it consumes the public, JSON-shaped candidate contract and
does not import Sweeper or Dynamo implementation types.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass, replace
from typing import Any

from packaging.version import InvalidVersion, Version

from ..context_parallel import ContextParallelUnsupportedError, context_parallel_params
from .schema import (
    BackendSpec,
    EmitTargets,
    GeneratorRequest,
    ModelFacts,
    ModelSpec,
    Overrides,
    Platform,
    RoleSizing,
    SlaSpec,
    Topology,
)


class SweeperCandidateError(ValueError):
    """A candidate cannot be represented faithfully by the generator."""


_DEFAULT_GPU_MEMORY_UTILIZATION = {
    "sglang": 0.88,
    "trtllm": 0.9,
    "vllm": 0.9,
}


def _as_mapping(value: Any, *, label: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        if isinstance(dumped, Mapping):
            return copy.deepcopy(dict(dumped))
    if is_dataclass(value) and not isinstance(value, type):
        dumped = asdict(value)
        if isinstance(dumped, Mapping):
            return copy.deepcopy(dict(dumped))
    raise SweeperCandidateError(f"{label} must be a mapping or a serializable model")


def _required_text(config: Mapping[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SweeperCandidateError(f"candidate.config.{key} is required")
    return value.strip()


def _role_hardware_sku(config: Mapping[str, Any], role: str, *, fallback: str) -> str:
    key = f"{role}_hardware_sku"
    value = config.get(key)
    if value is None:
        return fallback
    if not isinstance(value, str) or not value.strip():
        raise SweeperCandidateError(f"candidate.config.{key} must be nonempty when provided")
    return value.strip()


def _positive_int(value: Any, *, path: str) -> int:
    if isinstance(value, bool):
        raise SweeperCandidateError(f"{path} must be a positive integer")
    try:
        normalized = int(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise SweeperCandidateError(f"{path} must be a positive integer") from exc
    if normalized <= 0 or normalized != value:
        raise SweeperCandidateError(f"{path} must be a positive integer")
    return normalized


def _positive_float(value: Any, *, path: str) -> float:
    if isinstance(value, bool):
        raise SweeperCandidateError(f"{path} must be a positive number")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise SweeperCandidateError(f"{path} must be a positive number") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise SweeperCandidateError(f"{path} must be a positive number")
    return normalized


def _flatten_overrides(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Accept CLI-shaped nested sections or the request's flat raw form."""

    raw: dict[str, Any] = {}
    for key, value in (overrides or {}).items():
        if isinstance(value, Mapping) and "." not in key:
            for child_key, child_value in value.items():
                raw[f"{key}.{child_key}"] = copy.deepcopy(child_value)
        else:
            raw[key] = copy.deepcopy(value)
    return raw


def _vllm_checkpoint_precision(model_path: str) -> tuple[str | None, bool, bool]:
    from aisim_core.sdk.utils import _load_model_config_documents

    # Inspect the checkpoint declaration, not the SDK's inferred quantization
    # fields: vLLM gives inline quantization_config precedence over the sidecar.
    try:
        _, checkpoint = _load_model_config_documents(model_path, include_processor=False)
    except Exception as exc:
        raise SweeperCandidateError("cannot verify vLLM checkpoint precision") from exc
    dtype_sources = [
        checkpoint,
        *(checkpoint.get(key) or {} for key in ("text_config", "vision_config", "encoder_config")),
    ]
    # vLLM checks the root dtype before falling back to component configs.
    model_dtype = next(
        (
            section.get("dtype") or section.get("torch_dtype")
            for section in dtype_sources
            if section.get("dtype") or section.get("torch_dtype")
        ),
        None,
    )
    quantization = checkpoint.get("quantization_config")
    if quantization is None:
        quantization = checkpoint.get("hf_quant_config")
    quantization = quantization or {}
    # Approve only the absence of a KV prescription. In particular, ModelOpt
    # can select FP8 from a nested quantization block even when the SDK leaves
    # its inferred root kv_cache_quant_algo unset.
    kv_keys = ("kv_cache_quant_algo", "kv_cache_scheme", "kv_cache_quant_method", "kv_cache_dtype")
    has_kv_prescription = any(
        section.get(key) is not None
        for section in (checkpoint, quantization, quantization.get("quantization") or {})
        for key in kv_keys
    )
    # vLLM selects its DeepSeek-V3.2 cache dtype hook by this architecture name.
    is_deepseek_v32 = "DeepseekV32ForCausalLM" in (checkpoint.get("architectures") or ())
    return model_dtype, has_kv_prescription, is_deepseek_v32


def _validate_vllm_nvfp4(config: Mapping[str, Any], role: str, resolved: Mapping[str, Any]) -> None:
    from aisim_core.sdk.utils import _load_model_config_from_model_path

    from ..facts.request_resolution import hardware_key_for_system

    prefix = "" if role == "agg" else f"{role}_"
    dcp = config.get(f"{prefix}dcp", 1)
    # FlashInfer's DCP prefill wrapper does not pass NVFP4 block scales.
    if dcp > 1:
        raise SweeperCandidateError(
            "NVFP4 KV cache deployment requires decode context-parallel size 1; "
            f"candidate.config.{prefix}dcp={dcp} is unsupported"
        )
    hardware = _role_hardware_sku(config, role, fallback=config["hardware_sku"])
    attention = resolved.get("attention_backend")
    if attention in (None, "unknown"):
        attention = config.get("attention_backend")
    if attention == "unknown":
        attention = None
    # vLLM 0.21 adds NVFP4 through FlashInfer's TRTLLM-gen kernels, which
    # require SM100-family GPUs. The CUDA selector filters out FlashAttention
    # for this dtype and selects FlashInfer when no backend is prescribed.
    if hardware_key_for_system(hardware) not in {"b200", "gb200"} or (
        attention is not None and str(attention).lower() != "flashinfer"
    ):
        raise SweeperCandidateError(
            "NVFP4 KV cache deployment requires an SM100-family GPU and FlashInfer attention; "
            f"got hardware={hardware!r}, attention_backend={attention!r}"
        )
    block_size = config.get(f"{role}_block_size")
    # vLLM can split cache blocks into FlashInfer's 16/32/64-token kernel
    # blocks, so larger multiples (including 128) are also supported.
    if block_size is not None and block_size % 16:
        raise SweeperCandidateError(
            "NVFP4 KV cache deployment requires a block size divisible by 16; "
            f"candidate.config.{role}_block_size={block_size} is unsupported"
        )
    try:
        model = _load_model_config_from_model_path(config["model_name"], include_processor=False)
    except Exception as exc:
        raise SweeperCandidateError("cannot verify FlashInfer MHA support for NVFP4 KV cache") from exc
    text = model.get("text_config") or model
    if text.get("kv_lora_rank") is not None:
        # FlashInfer's MLA backend is separate and does not support NVFP4.
        raise SweeperCandidateError("NVFP4 KV cache deployment requires FlashInfer MHA; MLA is unsupported")
    # FlashInfer also restricts MHA head sizes. Prefer the checkpoint's
    # explicit width over the standard hidden-size/attention-heads geometry.
    head_size = text.get("head_dim")
    if head_size is None:
        head_size = text.get("hidden_size_per_head")
    if head_size is None:
        hidden_size = _positive_int(text.get("hidden_size"), path="checkpoint.hidden_size")
        attention_heads = _positive_int(text.get("num_attention_heads"), path="checkpoint.num_attention_heads")
        head_size = hidden_size // attention_heads
    if head_size not in (64, 128, 256):
        raise SweeperCandidateError(
            "NVFP4 KV cache deployment requires a FlashInfer MHA head size of 64, 128, or 256; "
            f"checkpoint head size {head_size!r} is unsupported"
        )


def _vllm_cache_dtype(config: Mapping[str, Any], role: str, backend_version: str) -> str | None:
    dtype = config.get("kvcache_quant_mode")
    # Fitted estimators use "unknown" as an identity sentinel, not a serving
    # choice. Only a known resolved precision supersedes the user's selection.
    estimator = (config.get("forward_pass_estimators") or {}).get(role) or {}
    resolved = estimator.get("config") or {}
    resolved_dtype = resolved.get("kvcache_quant_mode")
    if resolved_dtype not in (None, "unknown"):
        dtype = resolved_dtype
    if dtype is None:
        return None
    dtype = "bfloat16" if dtype == "bf16" else dtype
    if dtype not in ("auto", "bfloat16", "fp8", "nvfp4"):
        raise SweeperCandidateError(f"vLLM cannot represent candidate.config.kvcache_quant_mode={dtype!r}")
    minimum = {"bfloat16": "0.15.0", "nvfp4": "0.21.0"}
    if dtype not in minimum:
        return dtype
    try:
        supported = backend_version == "current" or Version(backend_version) >= Version(minimum[dtype])
    except InvalidVersion as exc:
        raise SweeperCandidateError(f"cannot verify KV cache dtype for vLLM {backend_version!r}") from exc
    if supported:
        if dtype == "nvfp4":
            _validate_vllm_nvfp4(config, role, resolved)
        elif dtype == "bfloat16":
            model_dtype, _, _ = _vllm_checkpoint_precision(config["model_name"])
            # No --dtype is emitted: vLLM preserves FP16 checkpoints, while
            # FlashInfer requires the non-quantized KV dtype to match Q.
            if model_dtype in ("float16", "half"):
                raise SweeperCandidateError(
                    "BF16 KV cache deployment is incompatible with a float16 checkpoint; "
                    f"candidate.config.model_name={config['model_name']!r} declares {model_dtype!r}. "
                    "Re-evaluate the candidate with compatible model/cache precision."
                )
        return dtype
    # The older dense CUDA backends cannot execute literal BF16, even in
    # releases whose CLI accepts it. Auto is lossless only for a BF16
    # checkpoint without a quantized KV prescription.
    if dtype == "bfloat16":
        model_dtype, has_kv_prescription, is_deepseek_v32 = _vllm_checkpoint_precision(config["model_name"])
        if model_dtype == "bfloat16" and not has_kv_prescription:
            # vLLM 0.11.0 turns auto into the fp8_ds_mla cache for DeepSeek-V3.2.
            # From that release on, its config hook maps literal BF16 to the BF16
            # cache before attention backend selection, so the literal is safe
            # for this architecture. Earlier releases cannot serve the model.
            if is_deepseek_v32 and Version(backend_version).release >= (0, 11):
                return "bfloat16"
            return "auto"
    raise SweeperCandidateError(
        f"explicit {dtype} KV cache dtype requires vLLM >= {minimum[dtype]}; "
        "older BF16 deployments require a verified BF16 checkpoint without quantized KV metadata"
    )


def _role_sizing(
    config: Mapping[str, Any],
    role: str,
    *,
    backend: str,
    backend_version: str,
    architecture: str | None = None,
) -> tuple[RoleSizing, int]:
    prefix = "" if role == "agg" else f"{role}_"

    tp = _positive_int(config.get(f"{prefix}tp"), path=f"candidate.config.{prefix}tp")
    pp = _positive_int(config.get(f"{prefix}pp"), path=f"candidate.config.{prefix}pp")
    dp = _positive_int(
        config.get(f"{prefix}attention_dp"),
        path=f"candidate.config.{prefix}attention_dp",
    )
    moe_tp = _positive_int(
        config.get(f"{prefix}moe_tp"),
        path=f"candidate.config.{prefix}moe_tp",
    )
    moe_ep = _positive_int(
        config.get(f"{prefix}moe_ep"),
        path=f"candidate.config.{prefix}moe_ep",
    )
    # Context-parallel knobs are optional columns: prefill CP (``cp``) adds
    # attention ranks, decode CP (``dcp``) stripes KV inside the TP group.
    cp = _positive_int(config.get(f"{prefix}cp", 1), path=f"candidate.config.{prefix}cp")
    dcp = _positive_int(config.get(f"{prefix}dcp", 1), path=f"candidate.config.{prefix}dcp")
    workers_key = "replicas" if role == "agg" else f"{role}_replicas"
    workers = _positive_int(config.get(workers_key), path=f"candidate.config.{workers_key}")

    max_batch_size = _positive_int(
        config.get(f"{role}_max_num_seqs"),
        path=f"candidate.config.{role}_max_num_seqs",
    )
    max_num_tokens = _positive_int(
        config.get(f"{role}_max_num_batched_tokens"),
        path=f"candidate.config.{role}_max_num_batched_tokens",
    )
    tokens_per_block = config.get(f"{role}_block_size")
    if tokens_per_block is not None:
        tokens_per_block = _positive_int(tokens_per_block, path=f"candidate.config.{role}_block_size")
    memory_path = f"candidate.config.{role}_gpu_memory_utilization"
    blocks_path = f"candidate.config.{role}_num_gpu_blocks"
    memory_value = config.get(f"{role}_gpu_memory_utilization")
    blocks_value = config.get(f"{role}_num_gpu_blocks")
    if memory_value is not None and blocks_value is not None:
        raise SweeperCandidateError(f"{memory_path} and {blocks_path} are mutually exclusive")

    try:
        cp_params = context_parallel_params(
            backend=backend,
            backend_version=backend_version,
            context_parallel_size=cp,
            decode_context_parallel_size=dcp,
            architecture=architecture,
        )
    except ContextParallelUnsupportedError as exc:
        raise SweeperCandidateError(f"candidate.config.{prefix}cp/dcp: {exc}") from exc

    extra: dict[str, Any] = {
        # Prefill CP ranks are extra GPUs; decode CP reuses the TP ranks.
        "gpus_per_worker": tp * pp * dp * cp,
        "max_num_tokens": max_num_tokens,
        "disable_prefix_cache": not bool(config.get(f"{role}_enable_prefix_caching")),
        **cp_params,
    }
    if backend == "vllm":
        dtype = _vllm_cache_dtype(config, role, backend_version)
        if dtype is not None:
            extra["kv_cache_dtype"] = dtype
    # An unset block size delegates selection to the backend at startup.
    if tokens_per_block is not None:
        extra["tokens_per_block"] = tokens_per_block
    if blocks_value is not None:
        num_gpu_blocks = _positive_int(blocks_value, path=blocks_path)
        extra["num_gpu_blocks"] = num_gpu_blocks
        if backend in {"sglang", "trtllm"}:
            # These backends accept a token capacity, so converting a block
            # count requires known geometry rather than a simulation default.
            if tokens_per_block is None:
                raise SweeperCandidateError(
                    f"candidate.config.{role}_block_size is required to convert {blocks_path} "
                    f"to a token capacity for {backend}; the runtime block size is unknown"
                )
            extra["kv_cache_max_tokens"] = num_gpu_blocks * tokens_per_block
    else:
        if memory_value is None:
            memory_value = _DEFAULT_GPU_MEMORY_UTILIZATION.get(backend)
            if memory_value is None:
                raise SweeperCandidateError(
                    f"{memory_path} is required because backend {backend!r} has no default GPU memory utilization"
                )
        memory_fraction = _positive_float(memory_value, path=memory_path)
        if memory_fraction > 1:
            raise SweeperCandidateError(f"{memory_path} must be at most 1")
        extra["kv_cache_free_gpu_memory_fraction"] = memory_fraction
    context_key = "context_length" if role == "agg" else f"{role}_context_length"
    role_context_length = config.get(context_key)
    selected_context_key = context_key if role_context_length is not None else "context_length"
    context_length = role_context_length if role_context_length is not None else config.get("context_length")
    if context_length is not None:
        extra["max_seq_len"] = _positive_int(context_length, path=f"candidate.config.{selected_context_key}")

    return (
        RoleSizing(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            moe_tensor_parallel_size=moe_tp,
            moe_expert_parallel_size=moe_ep,
            max_batch_size=max_batch_size,
            extra=extra,
        ),
        workers,
    )


def _map_adapters(config: Mapping[str, Any], raw: dict[str, Any]) -> None:
    adapters = config.get("adapters") or {}
    if not isinstance(adapters, Mapping):
        raise SweeperCandidateError("candidate.config.adapters must be a mapping")

    seen: set[str] = set()
    for provider_name, provider_config in adapters.items():
        if not isinstance(provider_name, str) or not provider_name:
            raise SweeperCandidateError("candidate adapter names must be non-empty strings")
        if not isinstance(provider_config, Mapping):
            raise SweeperCandidateError(f"candidate adapter {provider_name!r} must contain a configuration mapping")
        payload = copy.deepcopy(dict(provider_config))
        feature = provider_name.rsplit(".", 1)[-1].replace("-", "_")
        target = {
            "router": "router_config",
            "planner": "planner_config",
            "kvbm": "kvbm_config",
        }.get(feature)
        if target is None:
            if payload:
                raise SweeperCandidateError(f"candidate adapter {provider_name!r} has no generator mapping")
            continue
        if target in seen:
            raise SweeperCandidateError(f"multiple candidate adapters map to DynConfig.{target}")
        seen.add(target)
        if feature == "planner":
            planner_enabled = bool(payload.get("enable_throughput_scaling") or payload.get("enable_load_scaling"))
            if not planner_enabled:
                continue
            # Dynamo's provider adds the selected preset name for result
            # reporting. The runtime hook intentionally excludes that field.
            payload.pop("scaling_policy", None)
        raw[f"DynConfig.{target}"] = payload
        if feature == "router":
            raw["DynConfig.enable_router"] = True
            if payload.get("mode") is not None:
                raw["DynConfig.router_mode"] = payload["mode"]


def _resolve_model_facts(model_path: str, config: Mapping[str, Any]) -> ModelFacts:
    try:
        from aisim_core.sdk.models import check_is_moe
        from aisim_core.sdk.utils import get_model_config_from_model_path

        model_info = get_model_config_from_model_path(model_path)
        is_moe = check_is_moe(model_path, model_info=model_info)
    except Exception as exc:
        raise SweeperCandidateError(
            f"could not resolve generator model facts for {model_path!r}; pass model_facts explicitly"
        ) from exc
    return ModelFacts(
        is_moe=bool(is_moe),
        nextn=config.get("aic_nextn"),
        architecture=model_info.get("architecture"),
    )


def _is_trace_workload(workload: Mapping[str, Any]) -> bool:
    return bool(workload.get("trace_path") or workload.get("trace_paths")) or workload.get("source_type") == "trace"


def _request_lengths(workload: Mapping[str, Any], raw: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Return the workload's fixed ISL/OSL, or ``(None, None)`` for a trace.

    A trace has no single request length. Any length supplied for one would be
    a placeholder that rules could size generated fields from, so it is
    rejected and the request's SLA stays absent.
    """
    if _is_trace_workload(workload):
        supplied = [
            name
            for name, value in (
                ("workload.isl", workload.get("isl")),
                ("workload.osl", workload.get("osl")),
                ("SlaConfig.isl", raw.get("SlaConfig.isl")),
                ("SlaConfig.osl", raw.get("SlaConfig.osl")),
            )
            if value is not None
        ]
        if supplied:
            raise SweeperCandidateError(f"a trace workload has no fixed request length; remove {', '.join(supplied)}")
        return None, None

    # A present None is a missing length, so it must not hide an override.
    isl = workload.get("isl")
    osl = workload.get("osl")
    if isl is None:
        isl = raw.get("SlaConfig.isl")
    if osl is None:
        osl = raw.get("SlaConfig.osl")
    if isl is None or osl is None:
        raise SweeperCandidateError(
            "a synthetic workload must provide isl and osl (or set SlaConfig.isl/osl overrides)"
        )
    return _positive_int(isl, path="workload.isl"), _positive_int(osl, path="workload.osl")


def from_sweeper_candidate(
    candidate: Any,
    *,
    workload: Any | None = None,
    deployment_target: str = "dynamo-j2",
    output_dir: str | None = None,
    environment_profile: str | None = None,
    generator_overrides: Mapping[str, Any] | None = None,
    model_facts: ModelFacts | None = None,
) -> GeneratorRequest:
    """Build a generator request from one ranked Sweeper candidate.

    ``candidate`` may be the public Pydantic ``Candidate`` or its JSON mapping.
    ``workload`` should be the matching Sweeper workload (or a mapping containing
    ``isl``/``osl``). A trace workload is lowered without request lengths.
    Cluster-specific values remain generator overrides or an environment
    profile; evaluated engine and adapter choices always win.
    """

    candidate_payload = _as_mapping(candidate, label="candidate")
    config_value = candidate_payload.get("config", candidate_payload)
    config = _as_mapping(config_value, label="candidate.config")

    if config.get("speculation") is not None:
        raise SweeperCandidateError("ngram deployment generation is unsupported; use the saved prediction YAML")

    if not config.get("afd_roles") and (
        config.get("encoder") is not None
        or ("encoder_candidate" in config and config.get("deployment_artifact_generation_supported") is False)
    ):
        raise SweeperCandidateError("EPD deployment generation is unsupported; cannot drop the encoder pool")
    mode = _required_text(config, "deployment_mode")
    if config.get("afd_roles"):
        raise SweeperCandidateError(
            "native deployment generation is not supported for analytical AFD candidates; "
            "pass the concrete recommendation to 'aisim predict' to produce "
            "afd-replay-spec.json and afd-qualification.json"
        )
    if config.get("deployment_artifact_generation_supported") is False:
        raise SweeperCandidateError("deployment generation is unsupported. Use the saved prediction YAML")
    if mode not in {"agg", "disagg"}:
        raise SweeperCandidateError(f"candidate.config.deployment_mode must be 'agg' or 'disagg', got {mode!r}")
    workload_payload = _as_mapping(workload, label="workload")
    model_path = _required_text(config, "model_name")
    backend = _required_text(config, "backend")
    backend_version = _required_text(config, "backend_version")
    hardware_sku = _required_text(config, "hardware_sku")

    # No generator backend maps these scheduler controls yet. Dropping a
    # searched value would deploy a different schedule from the scored one.
    for field, default in (("prefill_schedule_interval", 1), ("prefill_decode_interval", 0)):
        if config.get(field, default) != default:
            raise SweeperCandidateError(
                f"deployment generation cannot preserve candidate.config.{field}={config[field]!r}; "
                "use the saved prediction YAML to replay the evaluated schedule"
            )

    if mode == "disagg":
        role_hardware = {
            role: _role_hardware_sku(config, role, fallback=hardware_sku) for role in ("prefill", "decode")
        }
        if len(set(role_hardware.values())) != 1:
            raise SweeperCandidateError(
                "heterogeneous P/D deployment artifact generation is unsupported because the generator "
                f"has one global hardware profile; got {role_hardware}"
            )
        hardware_sku = role_hardware["prefill"]

    # Resolved before role sizing: SGLang's prefill-CP layout (--cp-strategy)
    # depends on the model architecture.
    resolved_model_facts = model_facts or _resolve_model_facts(model_path, config)

    active_roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    roles: dict[str, RoleSizing] = {}
    workers: dict[str, int] = {}
    expected_gpus = 0
    for role in active_roles:
        sizing, count = _role_sizing(
            config,
            role,
            backend=backend,
            backend_version=backend_version,
            architecture=resolved_model_facts.architecture,
        )
        roles[role] = sizing
        workers[role] = count
        expected_gpus += count * int(sizing.extra["gpus_per_worker"])

    if backend == "vllm" and mode == "disagg":
        # All vLLM P/D targets use NixlConnector, which hashes the configured
        # dtype string. Even auto and explicit BF16 can fail the handshake.
        cache_dtypes = {role: sizing.extra.get("kv_cache_dtype", "auto") for role, sizing in roles.items()}
        if cache_dtypes["prefill"] != cache_dtypes["decode"]:
            raise SweeperCandidateError(
                "NixlConnector requires matching prefill/decode KV cache dtype settings; "
                f"got {cache_dtypes}. Re-evaluate the candidate with matching cache dtypes."
            )

    if backend == "sglang":
        # Keep the prefill ceiling separate from an explicitly evaluated chunk.
        for role, sizing in roles.items():
            extra = {**sizing.extra, "max_prefill_tokens": sizing.extra["max_num_tokens"]}
            chunk = config.get(f"{role}_chunked_prefill_size")
            if chunk is not None:
                chunk = _positive_int(chunk, path=f"candidate.config.{role}_chunked_prefill_size")
                # Deployment budgets are rounded to 64 by the generator. Never
                # silently deploy a different chunk than the evaluated candidate.
                if chunk % 64:
                    raise SweeperCandidateError(
                        "deployment generation requires chunked_prefill_size to be a multiple of 64; "
                        "use the saved prediction YAML to replay other chunk sizes"
                    )
                extra["chunked_prefill_size"] = chunk
            roles[role] = replace(sizing, extra=extra)

    used_gpus = candidate_payload.get("used_gpus", config.get("used_gpus"))
    if used_gpus is not None:
        normalized_used_gpus = _positive_int(used_gpus, path="candidate.used_gpus")
        if normalized_used_gpus != expected_gpus:
            raise SweeperCandidateError(
                "candidate GPU count cannot be lowered losslessly: "
                f"used_gpus={normalized_used_gpus}, topology={expected_gpus}"
            )

    raw = _flatten_overrides(generator_overrides)
    isl, osl = _request_lengths(workload_payload, raw)
    if isl is None and deployment_target == "slurm":
        # The Slurm bundle's default operation replays one fixed ISL/OSL.
        raise SweeperCandidateError("a Slurm bundle needs a fixed request length; use a Dynamo target for a trace")

    # Evaluated facts take precedence over deployment-environment overrides.
    raw["backend"] = backend
    raw["rule"] = "benchmark"
    raw["preserve_engine_limits"] = True
    raw["NodeConfig.system_name"] = hardware_sku
    if isl is not None:
        raw["SlaConfig.isl"] = isl
        raw["SlaConfig.osl"] = osl
    concurrency = config.get("concurrency")
    if concurrency is not None:
        raw["BenchConfig.estimated_concurrency"] = _positive_int(concurrency, path="candidate.config.concurrency")
    _map_adapters(config, raw)

    candidate_nextn = config.get("aic_nextn")
    if candidate_nextn is not None and resolved_model_facts.nextn != candidate_nextn:
        resolved_model_facts = ModelFacts(
            is_moe=resolved_model_facts.is_moe,
            nextn=_positive_int(candidate_nextn, path="candidate.config.aic_nextn"),
            prefix=resolved_model_facts.prefix,
            architecture=resolved_model_facts.architecture,
            extra=copy.deepcopy(resolved_model_facts.extra),
        )
    for key, value in resolved_model_facts.extra.items():
        raw[f"ModelConfig.{key}"] = copy.deepcopy(value)
    for key in ("is_moe", "nextn", "prefix", "architecture"):
        value = getattr(resolved_model_facts, key)
        if value is not None:
            raw[f"ModelConfig.{key}"] = value
    if backend == "trtllm":
        # The benchmark rule renders the MiniMax-M3 sparse-attention keys from ModelConfig as the
        # naive path does: TRT-LLM >= 1.3.0rc29 needs `algorithm` to build the M3
        # KV-cache manager on every SM; `implementation` is the SM100-family prescription.
        from aisim.generator.utils import msa_sparse_algorithm, msa_sparse_implementation

        # Resolved scoring identity wins over sample roots; ambient hardware
        # must not change the implementation represented by the candidate.
        estimators = config.get("forward_pass_estimators") or {}
        implementations = set()
        for role in active_roles:
            estimator = estimators.get(role) or {}
            identity = estimator.get("config") or {}
            paths = identity.get("systems_paths") or config.get(f"{role}_systems_paths") or config.get("systems_paths")
            facts = estimator.get("hardware_facts")
            implementations.add(
                msa_sparse_implementation(
                    backend,
                    model_path,
                    hardware_sku,
                    system_spec={"gpu": facts} if facts is not None else None,
                    systems_paths=paths,
                    missing_hardware_implementation=raw.get("ModelConfig.msa_sparse_implementation"),
                )
            )
        if len(implementations) != 1:
            raise SweeperCandidateError(
                "candidate role hardware requires different sparse-attention implementations; "
                "the generator has one global model configuration"
            )
        for key, value in (
            ("msa_sparse_algorithm", msa_sparse_algorithm(backend, model_path)),
            ("msa_sparse_implementation", implementations.pop()),
        ):
            if value and f"ModelConfig.{key}" not in raw:
                raw[f"ModelConfig.{key}"] = value

    request = GeneratorRequest(
        model=ModelSpec(model_path=model_path),
        backend=BackendSpec(name=backend, generated_config_version=backend_version),
        topology=Topology(mode=mode, roles=roles, workers=workers),
        sla=SlaSpec(isl=isl, osl=osl),
        platform=Platform(
            hardware_profile=hardware_sku,
            environment_profile=environment_profile,
        ),
        emit=EmitTargets(
            output_dir=output_dir,
            deployment_target=deployment_target,
        ),
        model_facts=resolved_model_facts,
        overrides=Overrides(raw=raw),
    )
    errors = request.validate()
    if errors:
        raise SweeperCandidateError("invalid generator request: " + "; ".join(errors))
    return request


__all__ = ["SweeperCandidateError", "from_sweeper_candidate"]
