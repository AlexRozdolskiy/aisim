# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve a (model, hardware SKU) into the facts the parallel enumeration needs,
and bound the parallel configs to shapes that actually hold the model.

It directly reuses AIConfigurator:

- ``check_is_moe``                  -> is_moe
- ``_estimate_model_weight_bytes``  -> model weight size (-> wideEP heuristic)
- ``load_system_spec``              -> the SKU's VRAM / GPUs-per-node

Validity is **KV-cache based**: :func:`parallel_configs_for` enumerates shapes
from 1 GPU/worker and keeps a shape iff its estimated KV capacity exceeds the
workload's ``max_seq_len`` (:mod:`aisim.sweeper.kv_estimate`). That is per-shape (TEP /
DEP / TP differ at the same GPU count) and uses the real quantized weights — it
replaces the old BF16 min-GPU weight floor entirely.

With an explicit FPM profile, enumeration uses only its declared deployment
tuples and rank-local resource bounds. It does not resolve an analytical model
or infer another topology's resources from its GPU count.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from aisim.generator.naive import _estimate_model_weight_bytes
from aisim_core.sdk import perf_database
from aisim_core.sdk.models import check_is_moe
from aisim_core.sdk.utils import get_model_config_from_model_path

from .kv_estimate import (
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_MAX_NUM_TOKENS,
    DEFAULT_MEMORY_FRACTION,
    ShapeTokenEstimates,
    feasible_shape_tokens,
)
from .parallel_enum import (
    DisaggParallelConfig,
    ParallelShape,
    ReplicaParallelConfig,
    enumerate_disagg_configs,
    enumerate_parallel_configs,
    enumerate_worker_shapes,
)

# GQA+MoE architectures. Pure expert-TP is no longer gated on this list; it is
# scanned for every MoE model and then filtered by backend/KV feasibility.
_GQA_MOE_ARCHITECTURES = frozenset({"Qwen3MoeForCausalLM"})

# Backend, public worker role, topology -> rank-local token capacity upper bound.
# None uses the standard estimate; infinity defers pruning to candidate compilation.
FixedCapacityResolver = Callable[[str, str, ParallelShape], int | float | None]


class NoViableParallelConfig(ValueError):
    """No parallel config can hold the model+sequence within the GPU budget."""


class NoWarmParallelConfig(NoViableParallelConfig):
    """Every compatible deployment in the requested domain lacks the requested prefix policy."""


class NoTransferParallelConfig(NoViableParallelConfig):
    """Every compatible pair lacks required transfer evidence."""


@dataclass(frozen=True)
class ModelHardware:
    """Per-(model, hardware, backend) facts that bound the parallel search."""

    model_name: str
    hardware_sku: str
    backend: str
    is_moe: bool
    mla: bool  # non-GQA MoE marker retained for reporting/model facts
    enable_wideep: bool
    weight_bytes: int
    vram_per_gpu: int
    gpus_per_node: int
    max_context: int | None  # model's max context length (the default max_seq_len)
    num_experts: int = 0


def resolve_model_hardware(
    model_name: str,
    hardware_sku: str,
    *,
    backend: str,
    systems_paths: list[str] | None = None,
) -> ModelHardware:
    """Read the model weights + SKU spec (via AIC) to derive is_moe / mla / wideep
    and the model's max context length."""
    model_config = get_model_config_from_model_path(model_name)
    is_moe = check_is_moe(model_name)
    architecture = model_config.get("architecture", "")
    allow_pure_tp = is_moe and architecture in _GQA_MOE_ARCHITECTURES
    mla = is_moe and not allow_pure_tp
    max_context = model_config.get("context")
    num_experts = int(model_config.get("num_experts") or model_config.get("n_routed_experts") or 0)

    system_spec = perf_database.load_system_spec(
        hardware_sku, **({"systems_paths": systems_paths} if systems_paths is not None else {})
    )
    if not system_spec:
        raise ValueError(
            f"unknown hardware_sku {hardware_sku!r}: no system config found on AIConfigurator Core's systems path"
        )
    vram_per_gpu = int(system_spec["gpu"]["mem_capacity"])
    gpus_per_node = int(system_spec["node"]["num_gpus_per_node"])
    weight_bytes = _estimate_model_weight_bytes(model_name, backend=backend)

    # Large MoE (a node can't hold ~2x the weights) auto-enables multi-node wideEP.
    enable_wideep = is_moe and gpus_per_node * vram_per_gpu < 2 * weight_bytes

    return ModelHardware(
        model_name=model_name,
        hardware_sku=hardware_sku,
        backend=backend,
        is_moe=is_moe,
        mla=mla,
        enable_wideep=enable_wideep,
        weight_bytes=weight_bytes,
        vram_per_gpu=vram_per_gpu,
        gpus_per_node=gpus_per_node,
        max_context=int(max_context) if max_context else None,
        num_experts=num_experts,
    )


def _block_capacity(capacity: int, sizes: int | list[int] | tuple[int, int]) -> int:
    """Maximum usable tokens over choices or an inclusive integer page range."""
    if isinstance(sizes, int):
        return capacity // sizes * sizes
    if isinstance(sizes, list):
        return max(capacity // size * size for size in sizes)
    size, upper = sizes
    best = 0
    # floor(capacity / size) is constant up to capacity // pages. Only
    # the largest size in each such interval can maximize usable tokens.
    # Jump between intervals rather than expanding a large search domain.
    while size <= min(upper, capacity):
        pages = capacity // size
        last = min(upper, capacity // pages)
        best = max(best, pages * last)
        if best == capacity:
            break
        size = last + 1
    return best


def parallel_configs_for(
    model_name: str,
    hardware_sku: str,
    *,
    gpu_budget: int,
    deployment_mode: str,
    backend: str,
    backend_version: str | None = None,
    max_seq_len: int | None = None,
    min_gpu_budget: int | None = None,
    max_num_tokens: int = DEFAULT_MAX_NUM_TOKENS,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    memory_fraction: float = DEFAULT_MEMORY_FRACTION,
    role_runtime: dict[str, tuple[int, int, float] | tuple[int, int, float, int | None]] | None = None,
    role_max_seq_len: dict[str, int | None] | None = None,
    role_block_sizes: dict[str, int | list[int] | tuple[int, int]] | None = None,
    systems_paths: list[str] | None = None,
    fpm_profile: dict[str, Any] | None = None,
    worker_type: str = "aggregated",
    model_controls: dict[str, str | int | bool] | None = None,
    prefill_enable_prefix_caching: bool = True,
    decode_enable_prefix_caching: bool = False,
    nextn: int = 0,
    candidate_configs: list[ReplicaParallelConfig] | list[DisaggParallelConfig] | None = None,
    pinned_shapes_by_role: dict[str, Collection[ParallelShape]] | None = None,
    fixed_capacity_resolver: FixedCapacityResolver | None = None,
    config_filter: Callable[[ReplicaParallelConfig | DisaggParallelConfig], bool] | None = None,
    shape_estimates_by_role: dict[str, ShapeTokenEstimates] | None = None,
) -> list[ReplicaParallelConfig] | list[DisaggParallelConfig]:
    """Resolve the model/hardware, then enumerate the parallel configs that fit
    the GPU budget and can hold a ``max_seq_len``-token sequence.

    Validity is **KV-cache based**: shapes are enumerated from 1 GPU/worker and a
    shape is kept iff its estimated KV capacity exceeds ``max_seq_len`` (the
    accurate, per-shape check; see :mod:`aisim.sweeper.kv_estimate`). ``max_num_tokens`` /
    ``max_batch_size`` / ``memory_fraction`` are the runtime knobs the estimate
    reserves around the KV budget.

    ``max_seq_len`` defaults to the model's max context length (the engine's
    ``max_model_len`` -> the longest sequence any request can occupy); pass a
    smaller value only to tune for a workload known to be shorter.

    ``deployment_mode`` is ``"agg"`` (-> ``list[ReplicaParallelConfig]``) or
    ``"disagg"`` (-> ``list[DisaggParallelConfig]``). Raises
    :class:`NoViableParallelConfig` when no shape can hold the sequence within the
    budget. Grouped P/D defaults to prefix caching on prefill and cold decode. A role that requests
    prefix caching requires captured warm geometry.

    ``candidate_configs`` restricts the candidate pool and treats every shape as
    authored by default. ``pinned_shapes_by_role``, when supplied, overrides that
    default with the authored shapes in a mixed preset/automatic search, keyed by
    ``agg``, ``prefill`` or ``decode``. Builder refusals of authored shapes propagate
    even when other shapes can be estimated; generated budget probes retain only
    their authored role pins.

    ``config_filter`` restricts the caller's topology domain before KV sizing.
    ``role_block_sizes`` rounds automatic linear-pool capacity down to whole
    pages. Search preflight supplies each role's choices or inclusive integer
    range; a trial supplies its sampled page. Fixed resolvers and grouped pools
    own their sizing.
    ``shape_estimates_by_role`` shares raw KV results across budget probes with
    otherwise identical role settings; it never caches a group's refusal policy.
    """

    def runtime_for(role):
        values = (role_runtime or {}).get(role, (max_num_tokens, max_batch_size, memory_fraction))
        if len(values) == 3:
            return (*values, None)
        if len(values) == 4:
            return values
        raise ValueError("role_runtime values must be (tokens, batch, memory) or (tokens, batch, memory, fixed_tokens)")

    profile = None
    if fpm_profile is not None:
        from aisim_core.sdk.fpm_profile import load_fpm_profile

        profile = load_fpm_profile(fpm_profile)
        if profile.model != model_name:
            raise ValueError("FPM profile model identity does not match the requested model")
        seq_len = max_seq_len if max_seq_len is not None else profile.context_length
        configs = _profile_parallel_configs(
            profile,
            prefix_caching=(prefill_enable_prefix_caching, decode_enable_prefix_caching),
            max_batched_tokens_for=lambda role: runtime_for("agg" if deployment_mode == "agg" else role)[0],
            hardware_sku=hardware_sku,
            backend=backend,
            backend_version=backend_version,
            gpu_budget=gpu_budget,
            min_gpu_budget=min_gpu_budget,
            deployment_mode=deployment_mode,
            worker_type=worker_type,
            candidate_configs=candidate_configs,
        )
    else:
        mh = resolve_model_hardware(model_name, hardware_sku, backend=backend, systems_paths=systems_paths)
        seq_len = max_seq_len if max_seq_len is not None else mh.max_context
    # Enumerate from 1 GPU/worker; the KV estimate is the sole feasibility filter.
    # MoE tensor-parallel (moe_ep == 1) is enabled for every MoE model, MLA
    # included: real deployments (e.g. InferenceX GLM-5, reported as EP=1) run it,
    # so the search must be able to find it rather than have it filtered out here.
    if profile is None and candidate_configs is not None:
        # Explicit pins need not occur in the automatic pure-pattern menu.
        # Reuse its width/backend checks, then apply the usual KV feasibility.
        shape_support: dict[ParallelShape, bool] = {}
        configs = []
        for candidate in candidate_configs:
            if candidate.total_gpus > gpu_budget or (
                min_gpu_budget is not None and candidate.total_gpus < min_gpu_budget
            ):
                continue
            roles = (candidate,) if deployment_mode == "agg" else (candidate.prefill, candidate.decode)
            for role in roles:
                shape = role.shape
                if shape not in shape_support:
                    shape_support[shape] = shape in enumerate_worker_shapes(
                        is_moe=mh.is_moe,
                        backend=backend,
                        gpus_per_worker=shape.gpus_per_worker,
                        enable_wideep=mh.enable_wideep,
                        allow_hybrid=True,
                    )
            if all(shape_support[role.shape] for role in roles):
                configs.append(candidate)
    elif profile is None:
        common = dict(
            is_moe=mh.is_moe,
            backend=backend,
            gpu_budget=gpu_budget,
            min_gpu_budget=min_gpu_budget,
            enable_wideep=mh.enable_wideep,
            allow_moe_pure_tp=True,
        )
        if deployment_mode == "disagg":
            configs = enumerate_disagg_configs(**common)
        elif deployment_mode == "agg":
            configs = enumerate_parallel_configs(**common)
        else:
            raise ValueError(f"deployment_mode must be 'agg' or 'disagg', got {deployment_mode!r}")

    if config_filter is not None:
        configs = [config for config in configs if config_filter(config)]

    if profile is None and candidate_configs is not None:
        # Preserve authored pin order while preparing memory only for reachable shapes.
        # The enumeration remains the source of truth for backend/GPU legality.
        legal = set(configs)
        configs = [config for config in candidate_configs if config in legal]
        if not configs:
            raise NoViableParallelConfig("no pinned parallel configuration is legal within the GPU budget")

    # KV-cache validity: keep configs whose every role-shape holds a max_seq_len sequence.
    def resolved_role_seq_len(role: str) -> int:
        configured_role_seq_len = (role_max_seq_len or {}).get(role)
        resolved = seq_len if configured_role_seq_len is None else configured_role_seq_len
        if resolved is None:
            raise ValueError(f"max_seq_len is required: {model_name} config exposes no max context length")
        if profile is not None and resolved > profile.context_length:
            raise ValueError(f"{role} max_seq_len exceeds FPM profile context_length")
        return resolved

    def feasible_for(role: str, shapes):
        profile_role = worker_type if role == "agg" else role
        role_tokens, role_batch, role_memory, fixed_tokens = runtime_for(role)
        role_seq_len = resolved_role_seq_len(role)
        grouped_shapes = set()
        if profile is not None:
            for shape in dict.fromkeys(shapes):
                deployment = profile.select(
                    model=model_name,
                    worker_type=profile_role,
                    system=hardware_sku,
                    backend=backend,
                    backend_version=backend_version,
                    tp_size=shape.tp,
                    pp_size=shape.pp,
                    attention_dp_size=shape.dp,
                    moe_tp_size=shape.moe_tp,
                    moe_ep_size=shape.moe_ep,
                )
                deployment.resources.require_memory()
                deployment.resources.validate_envelope(max_num_tokens=role_tokens, max_batch_size=role_batch)
                if deployment.resources.runtime_memory is not None and fixed_tokens is not None:
                    raise ValueError("runtime FPM memory cannot use a fixed scalar token capacity")
                if deployment.resources.cache_layout == "grouped":
                    grouped_shapes.add(shape)
        grouped_feasible = set()
        if grouped_shapes:
            from .kv_estimate import grouped_request_fits

            if nextn:
                raise ValueError("grouped FPM cache requires replay without speculation")
            if fixed_tokens is not None:
                raise ValueError("grouped FPM cache cannot use a fixed scalar token capacity")
            for shape in grouped_shapes:
                if grouped_request_fits(
                    shape,
                    model_name=model_name,
                    hardware_sku=hardware_sku,
                    backend=backend,
                    backend_version=backend_version,
                    systems_paths=systems_paths,
                    fpm_profile=fpm_profile,
                    worker_type=profile_role,
                    context_length=role_seq_len,
                    max_num_tokens=role_tokens,
                    max_batch_size=role_batch,
                    memory_fraction=role_memory,
                    model_controls=model_controls,
                ):
                    grouped_feasible.add(shape)
            shapes = [shape for shape in shapes if shape not in grouped_shapes]
        block_sizes = (role_block_sizes or {}).get(role, 1)
        if fixed_capacity_resolver is not None:
            capacities = {
                shape: fixed_capacity_resolver(backend, profile_role, shape) for shape in dict.fromkeys(shapes)
            }
            if any(value is not None for value in capacities.values()):
                if any(value is None for value in capacities.values()):
                    raise ValueError("fixed capacity must resolve every topology of a worker role")
                # A supplied bound is in raw tokens. Only complete pages
                # are usable, and infinity defers pruning to compilation.
                return {
                    shape
                    for shape, value in capacities.items()
                    if value == math.inf or _block_capacity(value, block_sizes) > role_seq_len
                }
        if fixed_tokens is not None:
            return {shape: fixed_tokens for shape in dict.fromkeys(shapes) if fixed_tokens > role_seq_len}
        linear_feasible = feasible_shape_tokens(
            shapes,
            pinned_shapes=(
                pinned_shapes_by_role.get(role, ())
                if pinned_shapes_by_role is not None
                else set(shapes)
                if candidate_configs is not None
                else ()
            ),
            model_name=model_name,
            hardware_sku=hardware_sku,
            backend=backend,
            backend_version=backend_version,
            systems_paths=systems_paths,
            max_seq_len=role_seq_len,
            max_num_tokens=role_tokens,
            max_batch_size=role_batch,
            memory_fraction=role_memory,
            **({"fpm_profile": fpm_profile, "worker_type": profile_role} if fpm_profile is not None else {}),
            **({"model_controls": model_controls} if model_controls else {}),
            **({"nextn": nextn} if nextn else {}),
            **(
                {"shape_estimates": shape_estimates_by_role.setdefault(role, {})}
                if shape_estimates_by_role is not None
                else {}
            ),
        )
        return {
            shape
            for shape, capacity in linear_feasible.items()
            if _block_capacity(capacity, block_sizes) > role_seq_len
        } | grouped_feasible

    if deployment_mode == "agg":
        feasible = feasible_for("agg", [c.shape for c in configs])
        kept = [c for c in configs if c.shape in feasible]
    else:
        prefill_feasible = feasible_for("prefill", [c.prefill.shape for c in configs])
        decode_feasible = feasible_for("decode", [c.decode.shape for c in configs])
        kept = [c for c in configs if c.prefill.shape in prefill_feasible and c.decode.shape in decode_feasible]
    if not kept:
        if deployment_mode == "agg":
            effective_seq_len = str(resolved_role_seq_len("agg"))
        else:
            effective_seq_len = f"prefill={resolved_role_seq_len('prefill')}, decode={resolved_role_seq_len('decode')}"
        raise NoViableParallelConfig(
            f"{model_name} on {hardware_sku}: no parallel config holds a {effective_seq_len}-token "
            f"sequence within {gpu_budget} GPUs ({backend} KV-cache estimate)"
        )
    return kept


def _profile_parallel_configs(
    profile,
    *,
    prefix_caching: tuple[bool, bool] = (True, False),
    max_batched_tokens_for: Callable[[str], int] | None = None,
    hardware_sku: str,
    backend: str,
    backend_version: str | None,
    gpu_budget: int,
    min_gpu_budget: int | None,
    deployment_mode: str,
    decode_hardware_sku: str | None = None,
    worker_type: str = "aggregated",
    candidate_configs: list[ReplicaParallelConfig] | list[DisaggParallelConfig] | None = None,
    kv_transfer=None,
    validate_transfer: bool = True,
    require_pinned_pairs: bool = False,
    filter_warm_aggregate: bool = False,
    skip_transfer_errors: tuple[type[ValueError], ...] = (),
    validate_grouped_role=None,
    replica_counts: Callable[[str, ParallelShape, int, int | None], Sequence[int]] | None = None,
):
    """Enumerate only declared deployment shapes; replicas do not change a cell."""
    from aisim.config.engine import (
        GroupedPrefixEvidenceError,
        GroupedTransferUnsupported,
        grouped_pd_observation,
        grouped_pd_pair_requirement,
        grouped_pd_transfer_geometry,
        grouped_pd_transfer_requirements,
        grouped_prefix_caching_requirements,
        require_grouped_transfer_auto,
    )

    @cache
    def shapes_for(system, role):
        return {
            ParallelShape(
                tp=deployment.tp,
                pp=deployment.pp,
                dp=deployment.dp,
                moe_tp=deployment.moe_tp,
                moe_ep=deployment.moe_ep,
            ): deployment
            for deployment in profile.deployments
            if deployment.system == system
            and deployment.backend == backend
            and deployment.backend_version == backend_version
            and deployment.worker_type in (None, role)
        }

    observations = {}

    def observe(role, deployment):
        # Selected model objects live for this enumeration; replicas and peer choices share their identity.
        key = role, id(deployment)
        if key not in observations:
            observations[key] = grouped_pd_observation(role, deployment, profile.architecture, profile.model)
        return observations[key]

    first_prefix_error = None

    @cache
    def prefix_requirement(role, shape):
        if role != "agg" and not prefix_caching[0 if role == "prefill" else 1]:
            return None
        system = (decode_hardware_sku or hardware_sku) if role == "decode" else hardware_sku
        deployment = shapes_for(system, worker_type if role == "agg" else role)[shape]
        if deployment.resources.cache_layout != "grouped":
            return None
        try:
            grouped_prefix_caching_requirements(
                deployment,
                backend_version=backend_version,
                architecture=profile.architecture,
                prefix_match_unit=None,
                max_batched_tokens=(
                    deployment.resources.max_num_tokens
                    if deployment.resources.runtime_memory is not None
                    else max_batched_tokens_for(role)
                    if max_batched_tokens_for
                    else DEFAULT_MAX_NUM_TOKENS
                ),
                field=f"{role}_enable_prefix_caching",
                pd_rank=role != "agg",
            )
        except ValueError as error:
            return error
        return None

    def supports_prefix(error):
        nonlocal first_prefix_error
        if isinstance(error, GroupedPrefixEvidenceError):
            first_prefix_error = first_prefix_error or error
            return False
        if error is not None:
            raise error
        return True

    @cache
    def validate_role(role, shape):
        system = (decode_hardware_sku or hardware_sku) if role == "decode" else hardware_sku
        deployment = shapes_for(system, worker_type if role == "agg" else role)[shape]
        if deployment.resources.cache_layout == "grouped":
            validate_grouped_role(role, deployment)

    def replicas(shape, budget):
        return (
            ReplicaParallelConfig(shape=shape, replicas=count)
            for count in range(1, budget // shape.gpus_per_worker + 1)
        )

    @cache
    def allowed_counts(role, shape, pinned=None):
        maximum = gpu_budget // shape.gpus_per_worker
        return replica_counts(role, shape, maximum, pinned) if replica_counts is not None else range(1, maximum + 1)

    if candidate_configs is not None:
        candidate_configs = [
            config for config in candidate_configs if (min_gpu_budget or 0) <= config.total_gpus <= gpu_budget
        ]
        if replica_counts is not None:
            if deployment_mode == "agg":
                candidate_configs = [c for c in candidate_configs if allowed_counts("agg", c.shape, c.replicas)]
            else:
                candidate_configs = [
                    c
                    for c in candidate_configs
                    if allowed_counts("prefill", c.prefill.shape, c.prefill.replicas)
                    and allowed_counts("decode", c.decode.shape, c.decode.replicas)
                ]
    if deployment_mode == "agg":
        shapes = shapes_for(hardware_sku, worker_type)
        if candidate_configs is not None:
            configs = [config for config in candidate_configs if config.shape in shapes]
        else:
            configs = [
                ReplicaParallelConfig(shape, count)
                for shape in shapes
                for count in allowed_counts("agg", shape)
                if count * shape.gpus_per_worker >= (min_gpu_budget or 0)
            ]
        if filter_warm_aggregate:
            configs = [c for c in configs if supports_prefix(prefix_requirement("agg", c.shape))]
        if validate_grouped_role is not None:
            for shape in dict.fromkeys(config.shape for config in configs):
                validate_role("agg", shape)
        if worker_type in ("prefill", "decode"):

            @cache
            def viable(shape):
                deployment = shapes[shape]
                if deployment.resources.cache_layout != "grouped":
                    return True
                observation = observe(worker_type, deployment)
                grouped_pd_transfer_geometry(deployment, backend_version=backend_version)
                if not supports_prefix(prefix_requirement(worker_type, shape)):
                    return False
                if prefix_caching[0 if worker_type == "prefill" else 1]:
                    observation.require_warm_version()
                return True

            configs = [config for config in configs if viable(config.shape)]
    elif deployment_mode == "disagg":
        prefill_shapes = shapes_for(hardware_sku, "prefill")
        decode_shapes = shapes_for(decode_hardware_sku or hardware_sku, "decode")
        requirements = {}
        transfer_error = None

        def compatible(prefill_shape, decode_shape):
            nonlocal transfer_error
            prefill, decode = prefill_shapes[prefill_shape], decode_shapes[decode_shape]
            requirement = grouped_pd_pair_requirement(prefill, decode, observe=observe)
            if requirement:
                if require_pinned_pairs:
                    raise ValueError(
                        f"grouped FPM cache P/D requires prefill and decode deployments with {requirement}"
                    )
                requirements[requirement] = None
                return False
            if prefill.resources.cache_layout != "grouped":
                return True
            if validate_grouped_role is not None:
                validate_role("prefill", prefill_shape)
                validate_role("decode", decode_shape)
            require_grouped_transfer_auto(kv_transfer)
            errors = (prefix_requirement("prefill", prefill_shape), prefix_requirement("decode", decode_shape))
            # Check both roles even if missing warm evidence excludes the first.
            try:
                prefill_available, decode_available = map(supports_prefix, errors)
                if validate_transfer:
                    grouped_pd_transfer_requirements(
                        prefill, decode, backend_version=backend_version, kv_transfer=kv_transfer
                    )
                else:
                    # Enumeration must keep excluding unsupported geometry that
                    # SearchSpace already validated as a skippable P/D pair.
                    grouped_pd_transfer_geometry(prefill, backend_version=backend_version)
            except GroupedTransferUnsupported as error:
                if require_pinned_pairs or not isinstance(error, skip_transfer_errors):
                    raise
                transfer_error = transfer_error or error
                requirements[str(error)] = None
                return False
            if not prefill_available or not decode_available:
                return False
            for role, deployment, warm in zip(("prefill", "decode"), (prefill, decode), prefix_caching, strict=True):
                if warm:
                    observe(role, deployment).require_warm_version()
            return True

        if candidate_configs is not None:
            # Replica counts do not change a deployment's transfer geometry.
            pairs = dict.fromkeys((config.prefill.shape, config.decode.shape) for config in candidate_configs)
            allowed = {
                (prefill, decode)
                for prefill, decode in pairs
                if prefill in prefill_shapes and decode in decode_shapes and compatible(prefill, decode)
            }
            configs = [config for config in candidate_configs if (config.prefill.shape, config.decode.shape) in allowed]
        elif replica_counts is not None:
            # The admissible replica counts are sorted. Check a shape pair once, only when a
            # joint count survives the caller's domains and GPU budget.
            configs = []
            compatible = cache(compatible)
            decode_replica = cache(ReplicaParallelConfig)
            for shape in prefill_shapes:
                for count in allowed_counts("prefill", shape):
                    prefill = ReplicaParallelConfig(shape, count)
                    for dest in decode_shapes:
                        choices = allowed_counts("decode", dest)
                        width = dest.gpus_per_worker
                        minimum = ((min_gpu_budget or 0) - prefill.total_gpus + width - 1) // width
                        start = bisect_left(choices, minimum)
                        stop = bisect_right(choices, (gpu_budget - prefill.total_gpus) // width)
                        if start < stop and compatible(shape, dest):
                            configs.extend(
                                DisaggParallelConfig(prefill, decode_replica(dest, n)) for n in choices[start:stop]
                            )
        else:
            configs = []

            def fits_budget(prefill, decode):
                p, d = prefill.gpus_per_worker, decode.gpus_per_worker
                if min_gpu_budget is None:
                    return p + d <= gpu_budget
                # At a fixed prefill count, fill the remaining GPUs with decode ranks.
                # The unused remainder repeats after at most d prefill counts.
                counts = range(1, min(d, (gpu_budget - d) // p) + 1)
                return any(gpu_budget - (gpu_budget - count * p) % d >= min_gpu_budget for count in counts)

            # Replica configurations are immutable. Share each selected decode shape/count across prefill candidates.
            decode_replica = cache(ReplicaParallelConfig)
            for shape in prefill_shapes:
                destinations = [dest for dest in decode_shapes if fits_budget(shape, dest) and compatible(shape, dest)]
                if not destinations:
                    continue
                for replica in replicas(shape, gpu_budget - min(dest.gpus_per_worker for dest in destinations)):
                    available = gpu_budget - replica.total_gpus
                    for dest in destinations:
                        width = dest.gpus_per_worker
                        needed = max(0, (min_gpu_budget or 0) - replica.total_gpus)
                        minimum = max(1, (needed + width - 1) // width)
                        for count in range(minimum, available // width + 1):
                            configs.append(DisaggParallelConfig(prefill=replica, decode=decode_replica(dest, count)))
        if not configs and transfer_error is not None:
            raise NoTransferParallelConfig(str(transfer_error)) from transfer_error
        if requirements and not configs and first_prefix_error is None:
            raise NoViableParallelConfig(f"no prefill/decode deployment pair with {' and '.join(requirements)}")
    else:
        raise ValueError("FPM profiles support only agg or disagg deployment modes")
    if not configs and first_prefix_error is not None:
        raise NoWarmParallelConfig(str(first_prefix_error)) from first_prefix_error
    return configs
