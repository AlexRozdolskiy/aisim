# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate an unrolled backend sample into a replay deployment specification."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from ..capacity import estimate_kv_bytes_per_token, materialize_aic_num_gpu_blocks
from ..config.common import ENGINE_MODEL_CONTROL_FIELDS, is_active_engine_model_control, omit_inactive_moe_controls
from ..config.engine import PREFILL_INTERVAL_FIELDS, SPECULATION_ADAPTER, TokenizationConfig, resolve_block_size
from .replay import BackendDeploymentSpec, EncoderPoolSpec, ForwardPassEstimatorSpec
from .sample import sample_capacity_version, sample_systems_paths
from .state_snapshot import is_frozen_forest, state_snapshot_reference

# `--chunked-prefill-size` when SGLang is launched without one.
SGLANG_DEFAULT_CHUNKED_PREFILL_SIZE = 8192


class InfeasibleEngineSetting(ValueError):
    """An engine setting of a candidate that its FPM profile cannot run."""


def _role_prefix(role: str) -> str:
    """Field prefix in the unrolled sample for a role (empty for agg shape fields)."""
    return "" if role == "agg" else f"{role}_"


def _role_hardware_sku(sample: dict[str, Any], role: str) -> str:
    """Resolve a P/D override while preserving the shared-SKU fallback."""
    if role in {"prefill", "decode"}:
        return str(sample.get(f"{role}_hardware_sku") or sample["hardware_sku"])
    return str(sample["hardware_sku"])


def _performance_model_metadata(sample: dict[str, Any], role: str, *, backend_version: str) -> dict[str, Any]:
    """Keep optional perf-model identity separate from runtime timing args."""
    prefix = _role_prefix(role)
    moe_tp = int(sample[f"{prefix}moe_tp"])
    moe_ep = int(sample[f"{prefix}moe_ep"])
    config: dict[str, Any] = {
        "backend": sample["backend"],
        "backend_version": backend_version,
        "system": _role_hardware_sku(sample, role),
        "model_path": sample["model_name"],
        "tp_size": int(sample[f"{prefix}tp"]),
        "attention_dp_size": int(sample[f"{prefix}attention_dp"]),
        "moe_tp_size": moe_tp if moe_tp * moe_ep > 1 else None,
        "moe_ep_size": moe_ep if moe_tp * moe_ep > 1 else None,
        "nextn": sample.get("aic_nextn"),
        "forward_model": (
            (sample.get(f"{role}_forward_model") or "op_level")
            if sample.get(f"{role}_timing_model") is None
            else "op_level"
        ),
    }
    if sample.get(f"{role}_fpm_parquet_path") is not None:
        config["fpm_parquet_path"] = sample[f"{role}_fpm_parquet_path"]
    if sample.get("speculation") is not None:
        config["speculation"] = SPECULATION_ADAPTER.validate_python(sample["speculation"]).cost_config()
    if (paths := sample_systems_paths(sample, role)) is not None:
        config["systems_paths"] = paths
    return {"provider": "aic", "config": config}


def _engine_args_payload(
    sample: dict[str, Any],
    role: str,
    *,
    backend_version: str,
    forward_pass_estimator: ForwardPassEstimatorSpec | None = None,
    prefill_estimator: ForwardPassEstimatorSpec | None = None,
    decode_estimator: ForwardPassEstimatorSpec | None = None,
    fpm_profile=None,
) -> dict[str, Any]:
    """Build the runner-neutral engine argument payload for one role."""
    fpm_profile = fpm_profile or _profile_loader(sample)
    if any(is_active_engine_model_control(name, sample.get(name)) for name in ENGINE_MODEL_CONTROL_FIELDS) and (
        forward_pass_estimator is None or sample.get(f"{role}_timing_model") is not None
    ):
        raise ValueError("engine model controls require a resolved canonical forward-pass estimator for every role")
    prefix = _role_prefix(role)
    tp = int(sample[f"{prefix}tp"])
    attention_dp = int(sample[f"{prefix}attention_dp"])
    moe_tp = int(sample[f"{prefix}moe_tp"])
    moe_ep = int(sample[f"{prefix}moe_ep"])
    backend = sample["backend"]
    block_size = resolve_block_size(backend, sample[f"{role}_block_size"])
    memory_fraction = sample[f"{role}_gpu_memory_utilization"]
    if memory_fraction is None:
        memory_fraction = 0.88 if backend == "sglang" else 0.9
    memory_fraction_field = {
        "vllm": "gpu_memory_utilization",
        "sglang": "mem_fraction_static",
        "trtllm": "free_gpu_memory_fraction",
    }[backend]
    payload: dict[str, Any] = {
        "worker_type": "aggregated" if role == "agg" else role,
        "engine_type": backend,
        "aic_backend": backend,
        "aic_backend_version": backend_version,
        "aic_system": _role_hardware_sku(sample, role),
        "aic_model_path": sample["model_name"],
        "aic_tp_size": tp,
        "aic_attention_dp_size": attention_dp,
        "max_num_batched_tokens": int(sample[f"{role}_max_num_batched_tokens"]),
        "max_num_seqs": int(sample[f"{role}_max_num_seqs"]),
        "block_size": int(block_size),
        memory_fraction_field: float(memory_fraction),
        "enable_prefix_caching": bool(sample[f"{role}_enable_prefix_caching"]),
    }
    interval = PREFILL_INTERVAL_FIELDS.get(backend)
    if role == "agg" and interval in sample:
        payload[interval] = sample[interval]
    if backend == "sglang" and role == "decode" and sample.get("decode_radix_cache"):
        if sample["deployment_mode"] != "disagg" or sample.get("afd_roles"):
            raise ValueError("decode_radix_cache requires native SGLang disaggregated decode")
        if not payload["enable_prefix_caching"]:
            raise ValueError("decode_radix_cache requires decode_enable_prefix_caching=true for SGLang decode")
        if sample.get("aic_nextn") or sample.get("speculation") is not None:
            raise ValueError("decode_radix_cache is incompatible with speculative decoding for SGLang decode")
        payload["sglang"] = {"disaggregation_decode_enable_radix_cache": True}
    if role in ("agg", "prefill") and backend == "sglang":
        # Ahead of the capacity materialization below, which deducts the tower and cache.
        payload.update(_native_vl_engine_args(sample, role))
        # As the compiler: SGLang chunks a prefill at the public token budget, in whole pages.
        # A budget that lands on the scheduler's own default stays unwritten.
        sglang = payload.get("sglang", {})
        chunk = int(sglang.get("chunked_prefill_size", payload["max_num_batched_tokens"]))
        chunk = max(int(block_size), chunk // int(block_size) * int(block_size))
        if "chunked_prefill_size" in sglang or chunk != SGLANG_DEFAULT_CHUNKED_PREFILL_SIZE:
            payload["sglang"] = {**sglang, "chunked_prefill_size": chunk}
    context_length = sample.get(f"{role}_context_length") or sample.get("context_length")
    if context_length is not None:
        payload["max_model_len"] = int(context_length)
    if sample.get("fpm_profile") is not None and (role != "agg" or payload["enable_prefix_caching"]):
        from .kv_load import validate_scheduler_envelope

        profile = fpm_profile()
        deployment = _profile_deployment(sample, role, backend_version=backend_version, profile=profile)
        if deployment.resources.cache_layout == "grouped":
            _add_grouped_prefix_caching(payload, sample, role, backend_version, profile, deployment)
        if role != "agg" or (
            deployment.resources.cache_layout == "grouped" and deployment.resources.runtime_memory is not None
        ):
            validate_scheduler_envelope(deployment.resources, sample, role)
    if moe_tp * moe_ep > 1:
        payload["aic_moe_tp_size"] = moe_tp
        payload["aic_moe_ep_size"] = moe_ep
    if sample.get("speculation") is not None:
        payload["speculation"] = dict(sample["speculation"])
    if sample.get("aic_nextn"):
        payload["aic_nextn"] = int(sample["aic_nextn"])
    forward_model = sample.get(f"{role}_forward_model")
    if forward_model is not None and forward_model != "op_level":
        payload["aic_forward_model"] = str(forward_model)
    if sample.get(f"{role}_fpm_parquet_path") is not None:
        payload["aic_fpm_parquet_path"] = sample[f"{role}_fpm_parquet_path"]
    startup = sample.get(f"{role}_startup_time")
    if startup is None:
        startup = sample.get("startup_time")
    if startup is not None:
        payload["startup_time"] = float(startup)
    if sample.get(f"{role}_num_gpu_blocks") is not None:
        payload["num_gpu_blocks"] = int(sample[f"{role}_num_gpu_blocks"])
        payload.pop(memory_fraction_field, None)
    if sample.get(f"{role}_timing_model") is not None:
        payload["timing_model"] = dict(sample[f"{role}_timing_model"])
        timing = payload["timing_model"]
        external_aic = timing.get("type") == "external" and timing.get("provider") == "aic"
        snapshot = external_aic and state_snapshot_reference(timing.get("config")) is not None
        if (
            external_aic
            and not snapshot
            and forward_pass_estimator is not None
            and forward_pass_estimator.performance_data_root
        ):
            # Capacity and replay share the selected root. Expanding the
            # authored default again could load an unrelated offline dataset.
            payload["systems_path"] = [str(forward_pass_estimator.performance_data_root)]
        elif (paths := sample_systems_paths(sample, role)) is not None:
            from .forward_pass_estimator import resolve_systems_paths

            payload["systems_path"] = list(resolve_systems_paths(paths))
        if external_aic:
            config = timing.get("config")
            if snapshot:
                # Keep the restoration identity separate from the deployment
                # release, including a saved unknown version beside an AFD pool.
                config = dict(config)
                if config.get("backend_version") is None and forward_pass_estimator is not None:
                    config["backend_version"] = forward_pass_estimator.backend_version
                if not config.get("systems_paths") and not config.get("systems_path") and payload.get("systems_path"):
                    config["systems_paths"] = payload["systems_path"]
                payload["timing_model"] = {**timing, "config": config}
            elif forward_pass_estimator is not None and forward_pass_estimator.performance_data_root:
                # Replay the same measurements as the resolved estimator. A
                # literal version alone can select an earlier root than its
                # alias. Preserve replay-only memory fields and legacy names.
                config = dict(config)
                config.pop("systems_path", None)
                config["systems_paths"] = payload["systems_path"]
                config["backend_version"] = forward_pass_estimator.backend_version
                payload["timing_model"] = {**timing, "config": config}
        if sample.get(f"{role}_num_gpu_blocks") is None:
            # Use the estimator selected for this deployment, even when the
            # serialized sample carries a different or absent estimator map.
            peer = decode_estimator if role == "prefill" else prefill_estimator
            payload["aic_backend_version"] = sample_capacity_version(
                sample, role, backend_version, peer.config if peer is not None else None
            )
            if external_aic and not snapshot and isinstance(config, dict):
                from .forward_pass_estimator import replay_memory_controls

                # Rebuilding a saved candidate need not supply the live estimator.
                # Use the same replay adapter for its legacy dtype spelling.
                resolved = (
                    forward_pass_estimator.config
                    if forward_pass_estimator is not None
                    else replay_memory_controls(config, payload["worker_type"])
                )
                quant_names = {
                    "gemm_quant_mode": "gemm_dtype",
                    "moe_quant_mode": "moe_dtype",
                    "fmha_quant_mode": "fmha_dtype",
                    "kvcache_quant_mode": "kv_cache_dtype",
                    "comm_quant_mode": "comm_dtype",
                }
                for name in ENGINE_MODEL_CONTROL_FIELDS:
                    target = quant_names.get(name, name)
                    if is_active_engine_model_control(name, resolved.get(name)):
                        payload[f"aic_{target}"] = resolved[name]
            payload = materialize_aic_num_gpu_blocks(payload)
            if external_aic and not snapshot and isinstance(config, dict):
                # These rank fields were only inputs to sizing. Timing keeps
                # the controls nested; duplicating them at replay is invalid.
                for name in ENGINE_MODEL_CONTROL_FIELDS:
                    payload.pop(f"aic_{quant_names.get(name, name)}", None)
        for name in (
            "systems_path",
            "aic_backend_version",
            "aic_system",
            "aic_model_path",
            "aic_moe_tp_size",
            "aic_moe_ep_size",
            "aic_nextn",
            "aic_forward_model",
            "aic_fpm_parquet_path",
            "aic_kv_cache_dtype",
        ):
            payload.pop(name, None)
    if forward_pass_estimator is not None and sample.get(f"{role}_timing_model") is None:
        config = omit_inactive_moe_controls(forward_pass_estimator.config)
        # A frozen forest may report an alias even after the deployment
        # has selected a concrete release for automatic capacity. Preserve
        # spelling only for snapshots that must restore their saved identity.
        if (
            config.get("backend_version") in {"current", "previous", "next"}
            and is_frozen_forest(config)
            and state_snapshot_reference(config) is None
            and backend_version not in (None, "unknown", "current", "previous", "next")
        ):
            config = {**config, "backend_version": backend_version}
        payload["timing_model"] = {
            "type": "external",
            "provider": "aic",
            "config": config,
        }
        if memory_fraction_field in payload:
            payload["timing_model"]["config"][memory_fraction_field] = payload[memory_fraction_field]
        payload["tensor_parallel_size"] = tp
        payload["dp_size"] = attention_dp
        if forward_pass_estimator.performance_data_root:
            payload["systems_path"] = forward_pass_estimator.performance_data_root
        for key in tuple(payload):
            if key.startswith("aic_") and key != "aic_nextn":
                payload.pop(key)
    timing = payload.get("timing_model") or {}
    if timing.get("type") == "external" and timing.get("provider") == "aic":
        config = timing.get("config")
        if (
            isinstance(config, dict)
            and config.get("system") == "unknown"
            and config.get("backend_version") in {"current", "previous", "next"}
        ):
            # Preserve deployed hardware separately from snapshot identity.
            payload["aic_system"] = _role_hardware_sku(sample, role)
    if sample.get("enable_chunked_prefill") is not None and role != "decode":
        payload["enable_chunked_prefill"] = sample["enable_chunked_prefill"]
    if sample.get("nextn_accepted") is not None:
        payload["aic_nextn_accepted"] = sample["nextn_accepted"]
    host_offload = sample.get(f"{role}_native_host_offload")
    if host_offload is not None:
        configured_bytes = sample[f"{role}_kv_bytes_per_token"]
        payload["kv_cache_bytes_per_token"] = (
            estimate_kv_bytes_per_token(
                forward_pass_estimator.model_path if forward_pass_estimator is not None else str(sample["model_name"]),
                **_kv_geometry_args(sample, role, backend_version, forward_pass_estimator),
            )
            if configured_bytes == "auto"
            else int(configured_bytes)
        )
    transfer_geometry = sample.get("kv_transfer_bytes_per_token")
    if (
        transfer_geometry == "auto"
        and role in {"prefill", "decode"}
        and sample.get("fpm_profile") is not None
        and _profile_deployment(
            sample, "prefill", backend_version=backend_version, profile=fpm_profile()
        ).resources.cache_layout
        == "grouped"
    ):
        # A grouped prefill rank derives its transfer payload from its cache groups, as in the compiler.
        transfer_geometry = None
    if role in {"prefill", "decode"} and transfer_geometry is not None:
        payload["kv_transfer_bytes_per_token"] = (
            estimate_kv_bytes_per_token(
                prefill_estimator.model_path if prefill_estimator is not None else str(sample["model_name"]),
                **_kv_geometry_args(sample, "prefill", backend_version, prefill_estimator),
            )
            if transfer_geometry == "auto"
            else int(transfer_geometry)
        )
    if host_offload is not None:
        payload["native_host_offload"] = dict(host_offload)
    if role in {"prefill", "decode"}:
        if sample.get("kv_transfer_bandwidth") is not None:
            payload["kv_transfer_bandwidth"] = float(sample["kv_transfer_bandwidth"])
        if sample.get("kv_transfer_timing_mode") is not None:
            payload["kv_transfer_timing_mode"] = sample["kv_transfer_timing_mode"]
    chunk = sample.get(f"{role}_chunked_prefill_size")
    if backend == "sglang" and chunk is not None:
        if int(chunk) // attention_dp < block_size:
            raise ValueError(
                f"{role}_chunked_prefill_size={chunk} must provide at least one "
                f"block ({block_size} tokens) per attention_data rank ({attention_dp})"
            )
        payload.setdefault("sglang", {})["chunked_prefill_size"] = int(chunk)
        payload["sglang"]["max_prefill_tokens"] = int(sample[f"{role}_max_num_batched_tokens"])
    return payload


def _kv_geometry_args(
    sample: dict[str, Any],
    role: str,
    backend_version: str,
    estimator: ForwardPassEstimatorSpec | None,
) -> dict[str, Any]:
    """Use the source role's resolved layout and topology for byte geometry."""
    prefix = _role_prefix(role)
    resolved = estimator.config if estimator is not None else {}
    result = {
        "tp_size": int(sample[f"{prefix}tp"]),
        "pp_size": int(sample[f"{prefix}pp"]),
        "moe_tp_size": int(sample[f"{prefix}moe_tp"]),
        "moe_ep_size": int(sample[f"{prefix}moe_ep"]),
        "attention_dp_size": int(sample[f"{prefix}attention_dp"]),
        "cp_size": resolved.get("cp_size", sample.get(f"{prefix}cp")) or 1,
        "dcp_size": resolved.get("dcp", sample.get(f"{prefix}dcp")) or 1,
        "worker_type": "aggregated" if role == "agg" else role,
        "system": resolved.get("system", _role_hardware_sku(sample, role)),
        "backend": resolved.get("backend", sample["backend"]),
        "backend_version": resolved.get("backend_version", backend_version),
        "attention_backend": resolved.get("attention_backend", sample.get("attention_backend")),
        "kvcache_quant_mode": resolved.get("kvcache_quant_mode", sample.get("kvcache_quant_mode")),
    }
    # Snapshot sentinels pin restoration identity, not physical cache geometry.
    if result["system"] == "unknown":
        result["system"] = _role_hardware_sku(sample, role)
    # Use the release already validated across roles. A saved alias is for
    # restoration and may have no operation tables on the snapshot worker.
    if result["backend_version"] in ("unknown", "current", "previous", "next"):
        result["backend_version"] = backend_version
    for name in ("attention_backend", "kvcache_quant_mode"):
        if result[name] == "unknown":
            result[name] = sample.get(name)
    profile = resolved.get("fpm_profile", sample.get("fpm_profile"))
    if profile is not None:
        result["fpm_profile"] = profile
    else:
        result["systems_paths"] = resolved.get("systems_paths", sample_systems_paths(sample, role))
    return result


def _profile_loader(sample: dict[str, Any]):
    """Load the sample's FPM profile when a rank first needs it, once for a candidate. Every caller only reads it."""
    from aisim_core.sdk.fpm_profile import load_fpm_profile

    loaded = []

    def profile():
        if not loaded:
            loaded.append(load_fpm_profile(sample["fpm_profile"]))
        return loaded[0]

    return profile


def _profile_deployment(sample: dict[str, Any], role: str, *, backend_version: str, profile):
    """Select the role's captured or declared deployment at the trial's parallel shape."""
    prefix = _role_prefix(role)
    return profile.select(
        model=str(sample["model_name"]),
        system=_role_hardware_sku(sample, role),
        backend=str(sample["backend"]),
        backend_version=backend_version,
        worker_type="aggregated" if role == "agg" else role,
        tp_size=int(sample[f"{prefix}tp"]),
        pp_size=int(sample[f"{prefix}pp"]),
        attention_dp_size=int(sample[f"{prefix}attention_dp"]),
        moe_tp_size=int(sample[f"{prefix}moe_tp"]),
        moe_ep_size=int(sample[f"{prefix}moe_ep"]),
    )


def _add_grouped_prefix_caching(payload, sample, role, backend_version, profile, deployment) -> None:
    """Give a grouped FPM rank the keys needed by the native prefix and transfer rules."""
    from ..config.engine import grouped_prefix_caching_requirements

    payload["vllm_version"] = deployment.backend_version
    # Cold ranks also size their pool with the profile context unless the search overrides it.
    payload.setdefault("max_model_len", profile.context_length)
    if payload["enable_prefix_caching"]:
        try:
            payload["prefix_match_unit"] = grouped_prefix_caching_requirements(
                deployment,
                backend_version=backend_version,
                architecture=profile.architecture,
                prefix_match_unit=None,
                max_batched_tokens=int(sample[f"{role}_max_num_batched_tokens"]),
                field=f"{role}_enable_prefix_caching",
                pd_rank=role != "agg",
            )
        except ValueError as exc:
            raise InfeasibleEngineSetting(str(exc)) from exc


def _frontend_row(sample: dict[str, Any], role: str) -> dict[str, Any] | None:
    """The measured table row a candidate's tensor-parallel width selects for `role`, if it uses one."""
    by_transport = sample.get(f"{role}_frontend_by_transport")
    if not by_transport:
        return None
    from ..config.engine import feature_transport

    tp = int(sample[f"{_role_prefix(role)}tp"])
    frontend_kind = next(iter(by_transport.values()))["frontend"]["measured_for"]["frontend"]
    transport = feature_transport(frontend_kind, tp)
    try:
        return by_transport[transport]
    except KeyError:
        raise ValueError(f"no frontend stages were resolved for feature transport {transport} (tp={tp})") from None


def sample_frontend(sample: dict[str, Any], role: str) -> dict[str, Any] | None:
    """The frontend stages a candidate's `role` runs with: its transport's measured row, or the explicit stages."""
    row = _frontend_row(sample, role)
    return row["frontend"] if row is not None else sample.get(f"{role}_frontend")


def _native_vl_engine_args(sample: dict[str, Any], role: str) -> dict[str, Any]:
    """The compiler's SGLang host-aware lowering for a sweeper candidate's `role`."""
    from ..compiler import sglang_host_engine_args
    from ..config.engine import FrontendPredictionConfig, VisionPredictionConfig

    frontend = sample_frontend(sample, role)
    vision = sample.get(f"{role}_vision")
    return sglang_host_engine_args(
        host_loop=bool(sample.get(f"{role}_host_loop")),
        vision=VisionPredictionConfig.model_validate(vision) if vision is not None else None,
        max_batched_tokens=int(sample[f"{role}_max_num_batched_tokens"]),
        frontend=FrontendPredictionConfig.model_validate(frontend) if frontend is not None else None,
    )


def build_backend_deployment(
    sample: dict[str, Any],
    *,
    backend_version: str,
    encoder: EncoderPoolSpec | None = None,
    forward_pass_estimators: Mapping[str, ForwardPassEstimatorSpec] | None = None,
) -> BackendDeploymentSpec:
    """Build the Dynamo-independent backend part of a :class:`ReplaySpec`."""
    forward_pass_estimators = dict(forward_pass_estimators or {})
    mode = sample["deployment_mode"]
    if encoder is not None and mode not in {"agg", "disagg"}:
        raise ValueError("encoder pools support only agg/disagg language deployments; AFD is unsupported")
    if sample.get("afd_roles"):
        return _build_afd_roles_deployment(sample, backend_version, forward_pass_estimators, encoder)

    common = {
        "forward_pass_estimators": forward_pass_estimators,
        "encoder": encoder,
        "deployment_mode": mode,
        "backend": sample["backend"],
        "backend_version": backend_version,
        "parallel_config": {
            key: value
            for key, value in sample.items()
            if key
            in {
                "tp",
                "pp",
                "attention_dp",
                "moe_tp",
                "moe_ep",
                "strategy",
                "replicas",
                "prefill_hardware_sku",
                "prefill_tp",
                "prefill_pp",
                "prefill_attention_dp",
                "prefill_moe_tp",
                "prefill_moe_ep",
                "prefill_strategy",
                "prefill_replicas",
                "decode_hardware_sku",
                "decode_tp",
                "decode_pp",
                "decode_attention_dp",
                "decode_moe_tp",
                "decode_moe_ep",
                "decode_strategy",
                "decode_replicas",
            }
        },
        "performance_model_metadata": {
            ("aggregated" if role == "agg" else role): _performance_model_metadata(
                sample, role, backend_version=backend_version
            )
            for role in (("agg",) if mode == "agg" else ("prefill", "decode"))
        },
    }
    if sample.get("tokenization") is not None:
        common["tokenization"] = TokenizationConfig.model_validate(sample["tokenization"]).replay_payload()
    for role, estimator in forward_pass_estimators.items():
        common["performance_model_metadata"]["aggregated" if role == "agg" else role] = {
            "provider": "aic",
            "config": deepcopy(estimator.config),
            "selection": deepcopy(estimator.diagnostics),
        }
    host_role = "agg" if mode == "agg" else "prefill"
    row = _frontend_row(sample, host_role)
    if row is not None:
        common["performance_model_metadata"]["aggregated" if mode == "agg" else "prefill"]["vl"] = {
            "host_profile_digest": row["digest"],
            "frontend": row["frontend"]["measured_for"]["frontend"],
        }
    if encoder is not None and encoder.native is not None:
        from ..config.epd import encoder_metadata

        common["performance_model_metadata"]["encoder"] = encoder_metadata(encoder)
    # The roles and the transfer size of a candidate share one load of its FPM profile.
    fpm_profile = _profile_loader(sample)
    if mode == "agg":
        return BackendDeploymentSpec(
            agg_engine_args=_engine_args_payload(
                sample,
                "agg",
                backend_version=backend_version,
                forward_pass_estimator=forward_pass_estimators.get("agg"),
                fpm_profile=fpm_profile,
            ),
            num_workers=int(sample["replicas"]),
            **common,
        )
    prefill_args = _engine_args_payload(
        sample,
        "prefill",
        backend_version=backend_version,
        forward_pass_estimator=forward_pass_estimators.get("prefill"),
        decode_estimator=forward_pass_estimators.get("decode"),
        prefill_estimator=forward_pass_estimators.get("prefill"),
        fpm_profile=fpm_profile,
    )
    decode_args = _engine_args_payload(
        sample,
        "decode",
        backend_version=backend_version,
        forward_pass_estimator=forward_pass_estimators.get("decode"),
        prefill_estimator=forward_pass_estimators.get("prefill"),
        fpm_profile=fpm_profile,
    )
    return BackendDeploymentSpec(
        prefill_engine_args=prefill_args,
        decode_engine_args=decode_args,
        num_prefill_workers=int(sample["prefill_replicas"]),
        num_decode_workers=int(sample["decode_replicas"]),
        **common,
    )


def _build_afd_roles_deployment(sample, backend_version, estimators, encoder):
    from ..afd_config import afd_worker_runtime, afd_worker_timing
    from .afd_parallel import AFDTopology

    if encoder is not None:
        raise ValueError("AFD roles reject encoder pools")
    mode = sample["deployment_mode"]
    roles = ("aggregated",) if mode == "agg" else ("prefill", "decode")
    parallel, metadata, kwargs = {}, {}, {}
    transfer = sample.get("kv_transfer_bytes_per_token")
    if transfer == "auto" and "prefill" in sample["afd_roles"]:
        topology = sample["afd_roles"]["prefill"]
        timing = sample.get("afd_worker_settings", {}).get("prefill", {}).get("timing") or {}
        transfer = estimate_kv_bytes_per_token(
            sample["model_name"],
            tp_size=topology["a_tp_size"],
            backend=sample["backend"],
            backend_version=backend_version,
            system=topology.get("a_system") or _role_hardware_sku(sample, "prefill"),
            systems_paths=sample.get("afd_prefill_attention_systems_paths") or sample_systems_paths(sample, "prefill"),
            pp_size=1,
            moe_tp_size=1,
            moe_ep_size=1,  # Per-request A-replica geometry, not the F-pool width.
            attention_backend=None if sample.get("attention_backend") == "unknown" else sample.get("attention_backend"),
            kvcache_quant_mode=timing.get("kvcache_quant_mode") or sample.get("kvcache_quant_mode"),
        )
    sample = {**sample, "kv_transfer_bytes_per_token": transfer}
    for role in roles:
        legacy = "agg" if role == "aggregated" else role
        prefix = _role_prefix(legacy)
        if role in sample["afd_roles"]:
            topology = dict(sample["afd_roles"][role])
            settings = sample.get("afd_worker_settings", {}).get(role, {})
            if roots := sample.get("afd_selected_systems_paths", {}).get(role):
                settings = {**settings, "timing": {**(settings.get("timing") or {}), "systems_paths": list(roots)}}
            identity = AFDTopology.from_mapping({k: v for k, v in topology.items() if k != "chunked_prefill_size"})
            parallel[role] = {"type": "afd", **identity.provenance()}
            parallel[f"{prefix}replicas"] = 1
            metadata[role] = {
                "provider": "afd",
                "measurement_required": False,
                "config": identity.provenance()["topology"],
                "provenance": identity.provenance(),
                "model": sample["model_name"],
                "hardware": sample["hardware_sku"],
                "context_length": settings.get("context_length") or sample.get("context_length"),
                "nextn": sample.get("aic_nextn") or 0,
                **{
                    k: sample[k]
                    for k in ("quant", "estimator", "nextn_accepted", "attention_backend", "moe_kernel_source")
                    if sample.get(k) is not None
                },
            }
            meta = metadata[role]
            meta.update(
                afd_worker_timing(
                    settings,
                    quant=meta.get("quant", {}),
                    estimator=meta.get("estimator", {}),
                    attention_backend=meta.get("attention_backend"),
                )
            )
            raw = {
                "afd": topology,
                "aic_model_path": sample["model_name"],
                "startup_time": settings.get("startup_seconds", 0),
                **afd_worker_runtime(settings),
            }
            if transfer is not None:
                if transfer == "auto":
                    # The source is ordinary; use its already resolved transfer geometry.
                    prefill_payload = kwargs["prefill_engine_args"]
                    if "kv_transfer_bytes_per_token" not in prefill_payload:
                        raise ValueError("grouped FPM cache has no scalar bytes per token for AFD decode")
                    transfer = prefill_payload["kv_transfer_bytes_per_token"]
                raw["kv_transfer_bytes_per_token"] = transfer
                raw["kv_transfer_timing_mode"] = sample.get("kv_transfer_timing_mode", "destination_missing")
                if sample.get("kv_transfer_bandwidth") is not None:
                    raw["kv_transfer_bandwidth"] = sample["kv_transfer_bandwidth"]
            count = 1
        else:
            parallel.update(
                {
                    f"{prefix}{k}": sample[f"{prefix}{k}"]
                    for k in ("tp", "pp", "attention_dp", "moe_tp", "moe_ep", "strategy", "replicas")
                }
            )
            estimator = estimators.get(legacy)
            metadata[role] = (
                {"provider": "aic", "config": deepcopy(estimator.config), "selection": deepcopy(estimator.diagnostics)}
                if estimator
                else _performance_model_metadata(sample, legacy, backend_version=backend_version)
            )
            raw = _engine_args_payload(
                sample,
                legacy,
                backend_version=backend_version,
                forward_pass_estimator=estimator,
                prefill_estimator=estimators.get("prefill"),
                decode_estimator=estimators.get("decode"),
            )
            count = int(sample[f"{prefix}replicas"])
        kwargs["agg_engine_args" if role == "aggregated" else f"{role}_engine_args"] = raw
        kwargs["num_workers" if role == "aggregated" else f"num_{role}_workers"] = count
    return BackendDeploymentSpec(
        deployment_mode=mode,
        backend=sample["backend"],
        backend_version=backend_version,
        parallel_config=parallel,
        performance_model_metadata=metadata,
        forward_pass_estimators=estimators,
        **kwargs,
    )
