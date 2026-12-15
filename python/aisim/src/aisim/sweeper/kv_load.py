# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve candidate-relative synthetic load from AIC KV-cache capacity."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

from aisim_core.sdk.perf_database import _request_cached

from .config import ENGINE_MODEL_CONTROL_FIELDS, Workload
from .deploy import _role_hardware_sku
from .forward_pass_estimator import resolve_systems_paths
from .kv_estimate import (
    DEFAULT_MEMORY_FRACTION,
    NoGroupedKVCapacity,
    QuantizedShardRejection,
    estimate_grouped_cache_budget,
    estimate_kv_tokens,
)
from .parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
from .sample import sample_has_snapshot, sample_systems_paths


class InfeasibleKVCapacity(ValueError):
    """A candidate's selected shape and batching leave no usable KV capacity."""


def validate_scheduler_envelope(resources, sample: dict[str, Any], role: str) -> None:
    """Reject an incompatible trial before materializing its deployment or pricing its KV load."""
    try:
        resources.validate_envelope(
            max_num_tokens=int(sample[f"{role}_max_num_batched_tokens"]),
            max_batch_size=int(sample[f"{role}_max_num_seqs"]),
        )
    except ValueError as error:
        raise InfeasibleKVCapacity(str(error)) from error


@dataclass(frozen=True)
class KVLoadResolution:
    """The requested normalized load and the concrete closed-loop concurrency."""

    ratio: float
    concurrency: int
    concurrency_capacity: int
    role_capacity_tokens: dict[str, int]
    role_capacity_bytes: dict[str, int] = field(default_factory=dict)
    role_request_cache_bytes: dict[str, int] = field(default_factory=dict)


@_request_cached
def _per_rank_capacity_tokens(
    shape: ParallelShape,
    *,
    model_name: str,
    hardware_sku: str,
    backend: str,
    backend_version: str,
    systems_paths: tuple[str, ...],
    max_num_tokens: int,
    max_batch_size: int,
    memory_fraction: float,
    nextn: int,
    fpm_profile_json: str | None = None,
    worker_type: str = "aggregated",
    context_length: int | None = None,
    model_controls: tuple[tuple[str, str | int | bool], ...] = (),
    snapshot_hardware: bool = False,
) -> int:
    from aisim_core.sdk.perf_database import _fresh_system_spec

    # Fitted timing policy has already agreed on backend_version. Keep the
    # hardware catalog out of that decision, including for KV-relative load.
    # The flag is part of the cache key so ordinary sizing keeps its gate.
    scope = _fresh_system_spec(hardware_sku, list(systems_paths)) if snapshot_hardware else nullcontext()
    try:
        with scope:
            tokens = estimate_kv_tokens(
                shape,
                model_name=model_name,
                hardware_sku=hardware_sku,
                backend=backend,
                backend_version=backend_version,
                systems_paths=list(systems_paths),
                max_num_tokens=max_num_tokens,
                max_batch_size=max_batch_size,
                memory_fraction=memory_fraction,
                nextn=nextn,
                **({"context_length": context_length} if context_length is not None else {}),
                **(
                    {"fpm_profile": json.loads(fpm_profile_json), "worker_type": worker_type}
                    if fpm_profile_json is not None
                    else {}
                ),
                **({"model_controls": dict(model_controls)} if model_controls else {}),
            )
    except QuantizedShardRejection as exc:
        # Enumeration must distinguish a rejected build from an estimated
        # capacity. A selected trial still has the historical KV outcome.
        raise InfeasibleKVCapacity(str(exc)) from exc
    if tokens is None:
        raise InfeasibleKVCapacity(
            f"no KV budget for backend={backend}, shape={shape}, "
            f"max_num_batched_tokens={max_num_tokens}, max_num_seqs={max_batch_size}"
        )
    return tokens


def _role_capacity_tokens(
    sample: dict[str, Any],
    *,
    role: str,
    config: ReplicaParallelConfig,
    backend_version: str,
) -> int:
    """Aggregate scheduler-visible KV tokens across attention-DP ranks and replicas."""
    from ..config.engine import resolve_block_size

    block_size = resolve_block_size(sample["backend"], sample[f"{role}_block_size"])
    if block_size <= 0:
        raise ValueError(f"{role}_block_size must be greater than zero, got {block_size}")
    fixed_blocks = sample.get(f"{role}_num_gpu_blocks")
    if fixed_blocks is not None:
        per_rank_tokens = int(fixed_blocks) * block_size
    else:
        resolved = sample.get("forward_pass_estimators", {}).get(role, {}).get("config")
        if resolved is None:
            timing = sample.get(f"{role}_timing_model")
            if isinstance(timing, dict) and timing.get("type") == "external" and timing.get("provider") == "aic":
                resolved = timing.get("config")
                if not isinstance(resolved, dict):
                    raise ValueError(f"{role} external AIC timing config must be a mapping")
            else:
                resolved = {}
        from ..capacity import _recorded_kv_blocks

        # Match deployment sizing before substituting an agreed release for
        # an immutable fitted identity. Unknown facts cannot price capacity.
        recorded = _recorded_kv_blocks(resolved, {"block_size": block_size})
        if recorded is not None:
            # Capacity is release-independent. Timing/deployment agreement is
            # checked by candidate construction and replay, including the
            # rootless learned shortcut for identical saved aliases.
            return recorded * block_size * config.shape.dp * config.replicas
        if resolved.get("system") == "unknown":
            # Recorded capacity permits unknown hardware; policy still uses
            # the deployed SKU without changing the saved timing identity.
            resolved = {**resolved, "system": _role_hardware_sku(sample, role)}
        roots = resolved.get("systems_paths")
        if not roots and resolved.get("systems_path"):
            roots = [resolved["systems_path"]]
        if not roots:
            roots = sample_systems_paths(sample, role)
        snapshot = (resolved.get("estimator_config") or {}).get("state_snapshot") is not None
        capacity_version = resolved.get("backend_version") or backend_version
        fitted_hardware = snapshot or resolved.get("estimation_mode") in {"fpm_learned", "fpm_regression"}
        if fitted_hardware:
            from .forward_pass_estimator import require_agreed_backend_versions, resolve_estimator_policy_alias

            # Self-contained timing roles already agreed on a release. External
            # timing configs also reach this path, so resolve and compare their
            # spellings under the authored policy before selecting hardware.
            saved_policy = {**resolved, "systems_paths": roots, "backend_version": capacity_version}
            deployment_policy = {**saved_policy, "backend_version": backend_version}
            resolve_estimator_policy_alias(saved_policy, role)
            resolve_estimator_policy_alias(deployment_policy, role)
            require_agreed_backend_versions(
                {"snapshot": saved_policy["backend_version"], "deployment": deployment_policy["backend_version"]}
            )
            capacity_version = deployment_policy["backend_version"]
        profile = resolved.get("fpm_profile", sample.get("fpm_profile"))
        model_controls = {
            name: resolved.get(name, sample.get(name))
            for name in ENGINE_MODEL_CONTROL_FIELDS
            if resolved.get(name, sample.get(name)) is not None
            and not (name == "enable_eplb" and resolved.get(name, sample.get(name)) is False)
        }
        vision = sample.get(f"{role}_vision")
        if vision is not None:
            # The runtime deducts the tower weights and the embedding cache from the
            # KV pool; load resolution must size against the same capacity.
            model_controls.update(
                colocated_encoder=True,
                reserved_bytes=int(vision["cache_mib"]) << 20,
                encoder_parallel=str(vision["encoder_parallel"]),
            )
        hardware_sku = str(resolved.get("system", sample.get(f"{role}_hardware_sku") or sample["hardware_sku"]))
        snapshot_companion = (
            (sample.get(f"{role}_timing_model") or {}).get("type") in {"fixed", "polynomial"}
            and capacity_version not in {None, "unknown", "current", "previous", "next"}
            and sample_has_snapshot(sample)
        )
        if fitted_hardware or snapshot_companion:
            from aisim_core.sdk.perf_database import hardware_systems_paths
            from aisim_core.sdk.rust_engine_step import _snapshot_hardware_systems_paths

            # Match replay's fitted sizing and custom companions: keep the
            # agreed release and freeze the first hardware definition. An
            # empty snapshot selection lets its packed hardware take priority.
            capacity_roots = tuple(
                _snapshot_hardware_systems_paths(
                    {
                        **resolved,
                        "system": hardware_sku,
                        "systems_paths": roots if snapshot else roots or hardware_systems_paths(),
                    }
                )
            )
        else:
            capacity_roots = resolve_systems_paths(roots)
        per_rank_tokens = _per_rank_capacity_tokens(
            config.shape,
            model_name=str(resolved.get("model", resolved.get("model_path", sample["model_name"]))),
            hardware_sku=hardware_sku,
            backend=str(resolved.get("backend", sample["backend"])),
            # Agreement has already resolved the deployment release under the
            # authored policy. Fitted timing keeps its saved alias, but its
            # hardware-only root must not reinterpret that alias for capacity.
            backend_version=capacity_version,
            systems_paths=capacity_roots,
            max_num_tokens=int(sample[f"{role}_max_num_batched_tokens"]),
            max_batch_size=int(sample[f"{role}_max_num_seqs"]),
            memory_fraction=float(
                sample[f"{role}_gpu_memory_utilization"]
                if sample.get(f"{role}_gpu_memory_utilization") is not None
                else 0.88
                if sample["backend"] == "sglang"
                else DEFAULT_MEMORY_FRACTION
            ),
            fpm_profile_json=json.dumps(profile, sort_keys=True) if profile is not None else None,
            worker_type="aggregated" if role == "agg" else role,
            # The role's own context first, then the global one, as its deployment resolves max_model_len.
            context_length=sample.get(f"{role}_context_length") or sample.get("context_length"),
            nextn=int(resolved.get("nextn", sample.get("aic_nextn")) or 0),
            model_controls=tuple(model_controls.items()),
            **({"snapshot_hardware": True} if fitted_hardware or snapshot_companion else {}),
        )
    # Dynamo's AIC estimator returns per-rank blocks. Offline replay models one
    # engine-wide KV pool, so attention-DP ranks contribute independent capacity;
    # tensor/expert parallel ranks shard the same sequences and are not multipliers.
    per_rank_usable_tokens = (per_rank_tokens // block_size) * block_size
    return per_rank_usable_tokens * config.shape.dp * config.replicas


def _role_grouped_budget(
    sample: dict[str, Any],
    *,
    role: str,
    config: ReplicaParallelConfig,
    backend_version: str,
    request_occupancy_tokens: int | None,
) -> dict | None:
    resolved = sample.get("forward_pass_estimators", {}).get(role, {}).get("config")
    if resolved is None:
        timing = sample.get(f"{role}_timing_model")
        if isinstance(timing, dict) and timing.get("type") == "external" and timing.get("provider") == "aic":
            resolved = timing.get("config")
            if not isinstance(resolved, dict):
                raise ValueError(f"{role} external AIC timing config must be a mapping")
        else:
            resolved = {}
    profile = resolved.get("fpm_profile", sample.get("fpm_profile"))
    if profile is None:
        return None
    from aisim_core.sdk.fpm_profile import load_fpm_profile

    shape = config.shape
    identity = {
        "model": str(resolved.get("model", resolved.get("model_path", sample["model_name"]))),
        "system": str(resolved.get("system", sample.get(f"{role}_hardware_sku") or sample["hardware_sku"])),
        "backend": str(resolved.get("backend", sample["backend"])),
        "backend_version": resolved.get("backend_version") or backend_version,
    }
    deployment = load_fpm_profile(profile).select(
        **identity,
        worker_type="aggregated" if role == "agg" else role,
        tp_size=shape.tp,
        pp_size=shape.pp,
        attention_dp_size=shape.dp,
        moe_tp_size=shape.moe_tp,
        moe_ep_size=shape.moe_ep,
    )
    if role != "agg" or deployment.resources.cache_layout == "grouped":
        validate_scheduler_envelope(deployment.resources, sample, role)
    if deployment.resources.cache_layout != "grouped":
        return None
    if request_occupancy_tokens is None and deployment.resources.runtime_memory is not None:
        return None
    if sample.get(f"{role}_num_gpu_blocks") is not None:
        raise ValueError("grouped FPM cache requires replay without fixed scalar blocks")
    roots = resolved.get("systems_paths")
    if not roots and resolved.get("systems_path"):
        roots = [resolved["systems_path"]]
    controls = {
        name: resolved.get(name, sample.get(name))
        for name in ENGINE_MODEL_CONTROL_FIELDS
        if resolved.get(name, sample.get(name)) is not None
        and not (name == "enable_eplb" and resolved.get(name, sample.get(name)) is False)
    }
    try:
        budget = estimate_grouped_cache_budget(
            shape,
            model_name=identity["model"],
            hardware_sku=identity["system"],
            backend=identity["backend"],
            backend_version=identity["backend_version"],
            fpm_profile=profile,
            worker_type="aggregated" if role == "agg" else role,
            # The role's own context first, then the global one, as its deployment resolves max_model_len.
            context_length=sample.get(f"{role}_context_length") or sample.get("context_length"),
            request_occupancy_tokens=request_occupancy_tokens,
            max_num_tokens=int(sample[f"{role}_max_num_batched_tokens"]),
            max_batch_size=int(sample[f"{role}_max_num_seqs"]),
            memory_fraction=float(
                sample[f"{role}_gpu_memory_utilization"]
                if sample.get(f"{role}_gpu_memory_utilization") is not None
                else DEFAULT_MEMORY_FRACTION
            ),
            systems_paths=list(resolve_systems_paths(roots or sample_systems_paths(sample, role))),
            model_controls=controls,
            nextn=int(resolved.get("nextn", sample.get("aic_nextn")) or 0),
        )
    except NoGroupedKVCapacity as exc:
        raise InfeasibleKVCapacity(str(exc)) from exc
    return budget


def check_grouped_window_startup(sample, space, parallel_config, backend_version):
    """Test the actual memory fraction against the startup footprint of a declared grouped cache."""
    if space.fpm_profile is None or sample["backend"] != "vllm":
        return
    if isinstance(parallel_config, ReplicaParallelConfig):
        roles = [("agg", parallel_config)]
    elif isinstance(parallel_config, DisaggParallelConfig):
        roles = [("prefill", parallel_config.prefill), ("decode", parallel_config.decode)]
    else:
        return
    for role, config in roles:
        name = f"{role}_gpu_memory_utilization"
        choices = getattr(space, name)
        if name not in space.engine_float_ranges and not (isinstance(choices, list) and len(choices) > 1):
            continue
        budget = _role_grouped_budget(
            sample, role=role, config=config, backend_version=backend_version, request_occupancy_tokens=None
        )
        if budget and budget["request_peak_cache_bytes"] > budget["total_kv_size_bytes"]:
            raise InfeasibleKVCapacity(
                f"{role} grouped cache cannot fit the selected prefill chunk at its memory fraction"
            )


def resolve_kv_load(
    sample: dict[str, Any],
    *,
    workload: Workload,
    parallel_config: ReplicaParallelConfig | DisaggParallelConfig,
    ratio: float,
    backend_version: str,
) -> KVLoadResolution:
    """Map a normalized KV load to candidate-specific closed-loop concurrency.

    ``ratio=1`` is the estimated steady-state KV occupancy where each in-flight
    decode or aggregated request holds ``isl + floor(osl / 2)`` tokens on average.
    A grouped prefill worker holds only the input tokens. ``ratio=0`` is the
    minimum useful replay load and therefore maps to one request.
    """
    if workload.isl is None or workload.osl is None:
        raise ValueError("kv_load_ratio requires a synthetic workload with isl and osl")

    if isinstance(parallel_config, DisaggParallelConfig):
        role_configs = {
            "prefill": parallel_config.prefill,
            "decode": parallel_config.decode,
        }
        load_role = "decode"
    elif isinstance(parallel_config, ReplicaParallelConfig):
        role_configs = {"agg": parallel_config}
        load_role = "agg"
    else:
        raise TypeError(f"unsupported parallel config for KV load: {type(parallel_config).__name__}")

    isl = int(workload.isl)
    images = getattr(workload, "images", None)
    if images is not None and sample.get("encoder") is not None:
        # An encoder pool: the runner prompts the language workers with the pool's visual tokens.
        isl += int(sample["encoder"]["visual_tokens"])
    elif images is not None:
        # Visual placeholders occupy KV like text on every language role; size the
        # load on the geometry the workload driver lays out, processor pixel budget included.
        from aisim_core.sdk.backends.base_backend import image_geometry

        geometry = image_geometry(
            str(sample["model_name"]),
            images.height,
            images.width,
            min_pixels=images.min_pixels,
            max_pixels=images.max_pixels,
        )
        isl += images.count * geometry.visual_tokens
    expected_tokens_per_request = isl + int(workload.osl) // 2
    if expected_tokens_per_request <= 0:
        raise InfeasibleKVCapacity(
            f"kv_load_ratio requires positive average tokens per request, got isl={workload.isl}, osl={workload.osl}"
        )
    capacities = {}
    capacity_bytes = {}
    request_bytes = {}
    request_capacities = {}
    for role, config in role_configs.items():
        grouped = _role_grouped_budget(
            sample,
            role=role,
            config=config,
            backend_version=backend_version,
            request_occupancy_tokens=isl if role == "prefill" else expected_tokens_per_request,
        )
        if grouped is not None:
            per_rank = grouped["total_kv_size_bytes"]
            ranks = config.shape.dp * config.replicas
            capacity_bytes[role] = per_rank * ranks
            request_bytes[role] = grouped["request_occupancy_cache_bytes"]
            request_capacities[role] = (per_rank // request_bytes[role]) * ranks
        else:
            capacities[role] = _role_capacity_tokens(
                sample,
                role=role,
                config=config,
                backend_version=backend_version,
            )
            request_capacities[role] = capacities[role] // expected_tokens_per_request
    concurrency_capacity = request_capacities[load_role]
    if concurrency_capacity < 1:
        raise InfeasibleKVCapacity(
            f"{load_role} KV capacity cannot hold one request at "
            f"{expected_tokens_per_request} average tokens per in-flight request"
        )
    concurrency = max(1, int(float(ratio) * concurrency_capacity))
    return KVLoadResolution(
        ratio=float(ratio),
        concurrency=concurrency,
        concurrency_capacity=concurrency_capacity,
        role_capacity_tokens=capacities,
        role_capacity_bytes=capacity_bytes,
        role_request_cache_bytes=request_bytes,
    )
