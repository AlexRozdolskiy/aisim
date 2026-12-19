# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified native port; original paths and license: root THIRD_PARTY_NOTICES.md.
# Source: https://github.com/LPhgh/aisimulate/tree/af56328c4ba7ffa1b8c42c8375244568c2e7bb8c

"""Build the per-branch candidate space the sampler searches over.

A *branch* is one **deployment_mode** (agg / disagg) — one Vizier study
each, since the modes have structurally different parallel configs. ``backend`` is NOT a
branch: it is a searched categorical knob within the study. For each mode we take the
**union** of every configured backend's KV-feasible parallel configs
(:func:`aisim.sweeper.model_hw.parallel_configs_for`) as the valid projection pool, recording per
config which backends support it. The sampler projects structured latent features onto this
pool. Backends with no perf DB, no viable config, or no support from the injected replay
runner are dropped from the backend knob.
"""

from __future__ import annotations

import math
import warnings
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import cache
from heapq import merge
from pathlib import Path
from typing import Any

from aisim.config.engine import PREFILL_INTERVAL_FIELDS
from aisim_core._native import validate_afd_attention_tp, validate_afd_routing_location
from aisim_core.sdk.errors import ModelBuildRefusal

from .afd_parallel import (
    AFDInfeasible,
    AFDReasonCategory,
    AFDSearchConfig,
    AFDTopology,
    enumerate_afd_topologies,
    validate_afd_model,
)
from .config import ENGINE_MODEL_CONTROL_FIELDS, ExternalSnapshotVersionConflict, SmartSearchConfig
from .kv_estimate import NoPerfDatabase, ShapeTokenEstimates, resolve_backend_version
from .model_hw import (
    FixedCapacityResolver,
    NoViableParallelConfig,
    _block_capacity,
    _profile_parallel_configs,
    parallel_configs_for,
    resolve_model_hardware,
)
from .parallel_enum import (
    _DEFAULT_GPUS_PER_WORKER,
    DisaggParallelConfig,
    ParallelShape,
    ReplicaParallelConfig,
    enumerate_worker_shapes,
)
from .replay import RunnerCapabilities


class RunnerIncompatibleError(NoViableParallelConfig):
    """No configured backend/topology pair is supported by the Replay runner."""


_ParallelConfig = ReplicaParallelConfig | DisaggParallelConfig | AFDTopology

_AGG_ENGINE = ("agg_max_num_batched_tokens", "agg_max_num_seqs")
_PREFILL_ENGINE = (
    "prefill_max_num_batched_tokens",
    "prefill_max_num_seqs",
)
_DECODE_ENGINE = (
    "decode_max_num_batched_tokens",
    "decode_max_num_seqs",
)
_DISAGG_ENGINE = _PREFILL_ENGINE + _DECODE_ENGINE
_ROLE_OPTIONAL_ENGINE = ("block_size", "gpu_memory_utilization", "chunked_prefill_size")


@dataclass(frozen=True)
class IntegerRangeUnion:
    """Sorted disjoint intervals of feasible integer settings, stored without expanding them."""

    intervals: tuple[range, ...]

    def __len__(self) -> int:
        return sum(len(interval) for interval in self.intervals)

    def __getitem__(self, index: int) -> int:
        if index < 0:
            index += len(self)
        for interval in self.intervals:
            if 0 <= index < len(interval):
                return interval[index]
            index -= len(interval)
        raise IndexError(index)

    def index_at_fraction(self, fraction: float, logarithmic: bool) -> int:
        if not logarithmic:
            return min(int(fraction * len(self)), len(self) - 1)
        # Each integer n occupies [n, n + 1) on the log axis; gaps occupy no mass.
        weights = [math.log1p(len(interval) / interval.start) for interval in self.intervals]
        position = fraction * sum(weights)
        index = 0
        for interval, weight in zip(self.intervals, weights, strict=True):
            if position < weight:
                return index + min(len(interval) - 1, int(interval.start * math.expm1(position)))
            position -= weight
            index += len(interval)
        return index - 1


@dataclass(frozen=True)
class ConditionalDimensionSpace:
    """Namespaced selector and its conditionally active child dimensions."""

    selector: str
    values: tuple[Any, ...]
    knob_choices: dict[str, list[Any]] = field(default_factory=dict)
    float_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    log_float_ranges: frozenset[str] = frozenset()
    log_discrete_choices: frozenset[str] = frozenset()


@dataclass(frozen=True)
class BranchSpace:
    """One ``deployment_mode`` branch of the search (backend is a searched knob)."""

    deployment_mode: str
    # Union of every searched backend's KV-feasible parallel configs.
    parallel_configs: tuple[_ParallelConfig, ...]
    # parallel config -> the backends for which it is legal+KV-feasible. Projection
    # hard-filters on this map; the search loop keeps a defensive gate.
    supported_backends: dict[_ParallelConfig, frozenset[str]]
    # Searchable atomic knob -> its configured choice list (incl. "backend").
    knob_choices: dict[str, list[Any]]
    # Pinned branch budget; optional only for lightweight unit-test fixtures.
    gpu_budget: int | None = None
    # Continuous workload dimensions. Currently only Pareto ``kv_load_ratio`` uses
    # this; list-valued component knobs remain discrete choices above.
    float_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    integer_ranges: dict[str, tuple[int, int] | IntegerRangeUnion] = field(default_factory=dict)
    log_float_ranges: frozenset[str] = frozenset()
    log_integer_ranges: frozenset[str] = frozenset()
    log_discrete_choices: frozenset[str] = frozenset()
    flat_parallel_choices: bool = False
    parallel_independent_choices: dict[str, tuple[int, ...]] = field(default_factory=dict)
    parallel_independent_log_ranges: dict[str, tuple[int, int]] = field(default_factory=dict)
    parallel_custom_choices: dict[str, tuple[ReplicaParallelConfig, ...]] = field(default_factory=dict)
    conditional_dimensions: tuple[ConditionalDimensionSpace, ...] = ()
    # Each set of FPM topologies has one joint scheduler envelope.
    scheduler_domains: tuple[tuple[tuple[_ParallelConfig, ...], dict[str, range | tuple]], ...] = ()
    domain_provenance: dict[str, Any] = field(default_factory=dict)
    prefer_smallest: bool = False
    prefill_interval_choices: dict[str, list[int]] = field(default_factory=dict)

    @property
    def parallel_pinned(self) -> bool:
        return len(self.parallel_configs) == 1 and not (
            self.parallel_independent_choices or self.parallel_independent_log_ranges
        )


def _parallel_leaf_values(config: _ParallelConfig) -> dict[str, int]:
    def role_values(prefix: str, role: ReplicaParallelConfig) -> dict[str, int]:
        return {
            f"{prefix}replicas": role.replicas,
            f"{prefix}tp": role.shape.tp,
            f"{prefix}pp": role.shape.pp,
            f"{prefix}attention_dp": role.shape.dp,
            f"{prefix}moe_tp": role.shape.moe_tp,
            f"{prefix}moe_ep": role.shape.moe_ep,
        }

    if isinstance(config, ReplicaParallelConfig):
        return role_values("", config)
    if isinstance(config, AFDTopology):
        raise TypeError("AFD branches use one finite flat topology domain")
    return {
        **role_values("prefill_", config.prefill),
        **role_values("decode_", config.decode),
    }


def prefill_interval_arms(branch: BranchSpace) -> Iterator[tuple[tuple[str, int | None], BranchSpace]]:
    """Visit each requested interval on its eligible topologies and keep DP1 in its own study."""
    for backend in branch.knob_choices["backend"]:
        interval = PREFILL_INTERVAL_FIELDS.get(backend)
        groups = {}
        for config in branch.parallel_configs:
            if backend in branch.supported_backends[config]:
                active = interval if config.shape.dp > 1 and interval in branch.prefill_interval_choices else None
                groups.setdefault(active, []).append(config)
        for active, configs in groups.items():
            choices = {**branch.knob_choices, "backend": [backend]}
            # Independent parallelism samples these leaves before matching a topology.
            leaves = [_parallel_leaf_values(cfg) for cfg in configs] if branch.parallel_independent_choices else []
            domains = {
                name: tuple(sorted({leaf[name] for leaf in leaves})) for name in branch.parallel_independent_choices
            }
            bounds = {name: (min(domains[name]), max(domains[name])) for name in branch.parallel_independent_log_ranges}
            arm = replace(
                branch,
                parallel_configs=tuple(configs),
                supported_backends={config: frozenset({backend}) for config in configs},
                knob_choices=choices,
                parallel_independent_choices=domains,
                parallel_independent_log_ranges=bounds,
                prefill_interval_choices={},
            )
            if active is None:
                yield (backend, None), arm
            else:
                for value in branch.prefill_interval_choices[active]:
                    yield (backend, value), replace(arm, knob_choices={**choices, active: [value]})


def matches_parallel_domains(config: _ParallelConfig, choices, log_ranges) -> bool:
    """Filter the legal joint pool by user-owned independent leaf domains."""
    if not choices and not log_ranges:
        return True
    values = _parallel_leaf_values(config)
    return all(
        log_ranges[name][0] <= values[name] <= log_ranges[name][1]
        if name in log_ranges
        else choices.get(name) is None or values[name] in choices[name]
        for name in choices.keys() | log_ranges.keys()
    )


def _parallel_role(config: _ParallelConfig, role: str) -> ReplicaParallelConfig:
    if isinstance(config, ReplicaParallelConfig):
        if role != "agg":
            raise ValueError(f"aggregated parallel config has no {role!r} role")
        return config
    if isinstance(config, AFDTopology):
        raise ValueError("AFD topology has no ordinary parallel role")
    return config.prefill if role == "prefill" else config.decode


def _mixed_budget_candidates(search_space, backend: str, custom_by_role) -> list[DisaggParallelConfig]:
    """Probe the automatic shape menu without enumerating a larger replica budget.

    Replicas do not change per-worker KV feasibility. For an independent role,
    its smallest allowed replica count suffices to find an over-budget witness;
    explicit role presets retain their exact replica counts and shape membership.
    """
    choices = search_space.parallel_independent_by_mode.get("disagg", {})
    bounds = search_space.parallel_independent_log_ranges_by_mode.get("disagg", {})
    per_role = {}
    for role in ("prefill", "decode"):
        # Resolve every role, in order, so an unknown model or hardware keeps
        # its own error instead of the generic no-viable-configuration one.
        mh = resolve_model_hardware(
            search_space.model_name,
            search_space.hardware_sku_for(role),
            backend=backend,
            **_estimator_root_kwargs(search_space, role, backend),
        )
        if role in custom_by_role:
            # Authored shapes may lie outside the automatic menu. The sizing
            # probe applies the explicit topology rules before reporting a budget.
            per_role[role] = custom_by_role[role]
            continue
        shapes = [
            shape
            for width in _DEFAULT_GPUS_PER_WORKER
            for shape in enumerate_worker_shapes(
                is_moe=mh.is_moe,
                backend=backend,
                gpus_per_worker=width,
                enable_wideep=mh.enable_wideep,
            )
        ]
        replica_key = f"{role}_replicas"
        replicas = bounds[replica_key][0] if replica_key in bounds else min(choices.get(replica_key) or (1,))
        per_role[role] = [ReplicaParallelConfig(shape, replicas) for shape in shapes]
    candidates = [
        DisaggParallelConfig(prefill, decode) for prefill in per_role["prefill"] for decode in per_role["decode"]
    ]
    return [
        candidate
        for candidate in candidates
        if candidate.total_gpus > search_space.gpu_budget and matches_parallel_domains(candidate, choices, bounds)
    ]


def _engine_knobs(deployment_mode: str) -> tuple[str, ...]:
    if deployment_mode == "agg":
        return _AGG_ENGINE
    if deployment_mode == "disagg":
        return _DISAGG_ENGINE
    return ()


def _shape_from_dict(d: dict[str, Any]) -> ParallelShape:
    """A per-worker :class:`ParallelShape` from a pinned shape dict. Omitted dims
    default to 1 (so dense models can write just ``{tp: N}``); ``pp`` defaults to 1."""
    if "tp" not in d:
        raise ValueError(f"a parallel_configs shape needs a 'tp' field, got {d}")
    return ParallelShape(
        tp=int(d["tp"]),
        dp=int(d.get("attention_dp", 1)),
        moe_tp=int(d.get("moe_tp", 1)),
        moe_ep=int(d.get("moe_ep", 1)),
        pp=int(d.get("pp", 1)),
    )


def _replica_from_dict(d: dict[str, Any]) -> ReplicaParallelConfig:
    return ReplicaParallelConfig(shape=_shape_from_dict(d), replicas=int(d.get("replicas", 1)))


def _parse_parallel_entry(entry: dict[str, Any], deployment_mode: str):
    """Parse one pinned ``parallel_configs`` entry into the config object: a flat
    shape dict for agg, or a ``{prefill, decode}`` pair for disagg."""
    if deployment_mode == "agg":
        return _replica_from_dict(entry)
    return DisaggParallelConfig(
        prefill=_replica_from_dict(entry["prefill"]),
        decode=_replica_from_dict(entry["decode"]),
    )


def _fpm_parallel_configs(search_space, deployment_mode: str, *, validate_grouped_role=None):
    """Apply declared topology domains before grouped compatibility or resource checks."""
    from aisim.config.engine import GroupedTransferEvidenceError, GroupedTransferUnsupported, KvTransferConfig
    from aisim.fpm_profile import load_fpm_profile

    profile = load_fpm_profile(search_space.fpm_profile)
    raw_pinned = search_space.parallel_configs_by_mode.get(deployment_mode, search_space.parallel_configs)
    custom = search_space.parallel_custom_configs_by_mode.get(deployment_mode, {})
    domains = search_space.parallel_independent_by_mode.get(deployment_mode, {})
    bounds = search_space.parallel_independent_log_ranges_by_mode.get(deployment_mode, {})
    role_choices = {role: {_replica_from_dict(entry) for entry in entries} for role, entries in custom.items()}
    mixed_modes = len(set(search_space.deployment_mode)) > 1
    skip_transfer_errors = ()
    if not (raw_pinned or custom):
        if mixed_modes:
            skip_transfer_errors = (GroupedTransferUnsupported,)
        elif not (search_space.prefill_enable_prefix_caching or search_space.decode_enable_prefix_caching):
            skip_transfer_errors = (GroupedTransferEvidenceError,)

    def replica_counts(role, shape, maximum, pinned):
        prefix = "" if role == "agg" else f"{role}_"
        role_domains = {k.removeprefix(prefix): v for k, v in domains.items() if k.startswith(prefix)}
        role_bounds = {k.removeprefix(prefix): v for k, v in bounds.items() if k.startswith(prefix)}
        counts = role_domains.pop("replicas", None)
        if "replicas" in role_bounds:
            # The search compiler stores a placeholder choice alongside a log range.
            counts = None
        lower, upper = role_bounds.pop("replicas", (1, maximum))
        if not matches_parallel_domains(ReplicaParallelConfig(shape, 1), role_domains, role_bounds):
            return ()
        lower, upper = max(1, lower), min(maximum, upper)
        if pinned is not None:
            allowed = (
                lower <= pinned <= upper
                and (counts is None or pinned in counts)
                and (role not in role_choices or ReplicaParallelConfig(shape, pinned) in role_choices[role])
            )
            return (pinned,) if allowed else ()
        if role in role_choices:
            choices = {r.replicas for r in role_choices[role] if r.shape == shape}
            if counts is not None:
                choices.intersection_update(counts)
        elif counts is not None:
            choices = set(counts)
        else:
            return range(lower, upper + 1)
        return sorted(n for n in choices if lower <= n <= upper)

    configs = _profile_parallel_configs(
        profile,
        prefix_caching=(search_space.prefill_enable_prefix_caching, search_space.decode_enable_prefix_caching),
        max_batched_tokens_for=lambda role: _role_runtime(search_space, "vllm", role)[0],
        hardware_sku=search_space.hardware_sku_for("agg" if deployment_mode == "agg" else "prefill"),
        decode_hardware_sku=(search_space.hardware_sku_for("decode") if deployment_mode == "disagg" else None),
        backend="vllm",
        backend_version=search_space.requested_backend_version("vllm"),
        gpu_budget=search_space.gpu_budget,
        min_gpu_budget=search_space.min_gpu_budget,
        deployment_mode=deployment_mode,
        candidate_configs=[_parse_parallel_entry(entry, deployment_mode) for entry in raw_pinned]
        if raw_pinned
        else None,
        require_pinned_pairs=bool(raw_pinned),
        skip_transfer_errors=skip_transfer_errors,
        filter_warm_aggregate=(
            deployment_mode == "agg"
            and search_space.agg_enable_prefix_caching
            and mixed_modes
            and not (raw_pinned or custom)
        ),
        validate_grouped_role=validate_grouped_role,
        # SearchSpace validates every in-domain pair before warm filtering. Its later enumeration reuses that check.
        validate_transfer=validate_grouped_role is not None,
        kv_transfer=(
            KvTransferConfig.model_construct(bytes_per_token=search_space.kv_transfer_bytes_per_token)
            if search_space.kv_transfer_bytes_per_token is not None
            else None
        ),
        replica_counts=replica_counts if custom or domains or bounds else None,
    )
    return configs


def branch_knob_choices(search_space, deployment_mode: str) -> dict[str, list[Any]]:
    """Backend-owned atomic knobs for one deployment branch."""
    names = _engine_knobs(deployment_mode)
    names = tuple(
        name
        for name in names
        if ("aggregated" if name.startswith("agg_") else name.split("_", 1)[0]) not in search_space.afd_roles
    )
    choices = {name: list(getattr(search_space, name)) for name in names}
    if search_space.speculation is not None and search_space.speculation.kind == "mtp":
        choices["mtp_depth"] = list(search_space.speculation.depth.choices)
    if deployment_mode == "agg":
        roles = ("agg",)
    elif deployment_mode == "disagg":
        roles = ("prefill", "decode")
    else:
        roles = ()
    for role in roles:
        if ("aggregated" if role == "agg" else role) in search_space.afd_roles:
            continue
        for suffix in _ROLE_OPTIONAL_ENGINE:
            name = f"{role}_{suffix}"
            value = getattr(search_space, name)
            if isinstance(value, list):
                choices[name] = list(value)
    return choices


def _runner_supports_parallel_config(
    capabilities: RunnerCapabilities | None,
    deployment_mode: str,
    config: _ParallelConfig,
) -> bool:
    """Apply runner topology limits before a config enters the sampler domain."""

    if capabilities is None:
        return True
    if deployment_mode != "disagg":
        return True
    if not isinstance(config, DisaggParallelConfig):
        return False
    return capabilities.supports_attention_dp(
        deployment_mode,
        config.prefill.shape.dp if isinstance(config.prefill, ReplicaParallelConfig) else 1,
        config.decode.shape.dp if isinstance(config.decode, ReplicaParallelConfig) else 1,
    )


def _engine_memory_kwargs(search_space, role="agg"):
    model_controls = {
        name: getattr(search_space, name)
        for name in ENGINE_MODEL_CONTROL_FIELDS
        if getattr(search_space, name) not in (None, False)
    }
    external = getattr(search_space, f"{role}_timing_model") or {}
    timing = (
        external.get("config") if external.get("type") == "external" and external.get("provider") == "aic" else None
    )
    if isinstance(timing, dict) and timing:
        from .forward_pass_estimator import replay_memory_controls
        from .state_snapshot import saved_snapshot_config, state_snapshot_reference

        # Read the saved memory controls before choosing a deployment release.
        # Restoring a snapshot here would compare a still-unresolved alias.
        if state_snapshot_reference(timing) is not None:
            normalized = saved_snapshot_config(timing.get("estimator_config"))
        else:
            normalized = replay_memory_controls(timing, "aggregated" if role == "agg" else role)
        for name in ENGINE_MODEL_CONTROL_FIELDS:
            if normalized.get(name) not in (None, False):
                model_controls[name] = normalized[name]
    reservation = search_space.cuda_graph_reserved_bytes_for(role)
    if reservation:
        model_controls["cuda_graph_reserved_bytes"] = reservation
    return {
        **({"model_controls": model_controls} if model_controls else {}),
        **({"nextn": search_space.aic_nextn} if search_space.aic_nextn else {}),
    }


def _uses_worker_hardware(search_space, role):
    from .state_snapshot import state_snapshot_reference

    timing = getattr(search_space, f"{role}_timing_model") or {}
    return (
        search_space.state_snapshot_role(role) is not None
        or timing.get("type") in ("fixed", "polynomial")
        or (
            timing.get("type") == "external"
            and timing.get("provider") == "aic"
            and state_snapshot_reference(timing.get("config")) is not None
        )
    )


def _estimator_root_kwargs(search_space, role, backend):
    paths = search_space.hardware_paths_for(role)
    from .forward_pass_estimator import policy_systems_paths, resolve_systems_paths

    if _uses_worker_hardware(search_space, role):
        # Memory-only workers and restored snapshots use their own hardware.
        # Operation-data pins select timing sources, not these capacity roots.
        if paths is None and getattr(search_space, f"{role}_num_gpu_blocks") is not None:
            timing = getattr(search_space, f"{role}_timing_model") or {}
            # A versionless external companion can use offline topology.
            # Planner snapshots still need the selected dataset for transfer sizing.
            if timing.get("type") in ("fixed", "polynomial") or (
                timing.get("type") == "external" and (timing.get("config") or {}).get("backend_version") == "unknown"
            ):
                return {"systems_paths": list(policy_systems_paths(None, "current"))}
        return {"systems_paths": list(resolve_systems_paths(paths))}

    controls = search_space.role_estimator_controls.get(role, {})
    dataset_config = {
        "model": search_space.model_name,
        "system": search_space.hardware_sku_for(role),
        "backend": backend,
        "backend_version": search_space.requested_backend_version(backend),
        "estimation_mode": controls.get("estimation_mode", search_space.estimation_mode),
        "estimator_config": controls.get("estimator_config", search_space.estimator_config),
    }
    # Dataset selection must honor the shared-layer choice a saved snapshot pins for construction.
    snapshot = search_space.state_snapshot_role(role)
    pinned = snapshot.estimator_controls() if snapshot is not None else {}
    if "enable_shared_layer" in pinned:
        dataset_config["enable_shared_layer"] = pinned["enable_shared_layer"]
    return {"systems_paths": list(resolve_systems_paths(paths, dataset_config=dataset_config))}


def _capacity_root_kwargs(search_space, role, backend):
    return _capacity_hardware_roots(search_space, role, _estimator_root_kwargs(search_space, role, backend))


def _capacity_hardware_roots(search_space, role, roots):
    if _uses_worker_hardware(search_space, role) or _frozen_estimator(search_space, role):
        from aisim_core.sdk.perf_database import hardware_capacity_paths

        roots = {"systems_paths": hardware_capacity_paths(search_space.hardware_sku_for(role), roots["systems_paths"])}
    return roots


def _role_runtime(
    search_space, backend: str, role: str, *, for_capacity: bool = False
) -> tuple[int, int, float, int | None]:
    token_name = f"{role}_max_num_batched_tokens"
    sequence_name = f"{role}_max_num_seqs"
    tokens = getattr(search_space, token_name)
    sequences = getattr(search_space, sequence_name)
    memory = getattr(search_space, f"{role}_gpu_memory_utilization")
    blocks = getattr(search_space, f"{role}_num_gpu_blocks")
    memory_values = memory if isinstance(memory, list) else [memory]
    default_memory = 0.88 if backend == "sglang" else 0.9
    fixed_tokens = int(blocks) * _largest_block_size(search_space, role, backend) if blocks is not None else None
    timing = getattr(search_space, f"{role}_timing_model") or {}
    config = timing.get("config")
    if (
        fixed_tokens is None
        and timing.get("type") == "external"
        and timing.get("provider") == "aic"
        and isinstance(config, dict)
    ):
        from ..capacity import _recorded_kv_blocks
        from .model_hw import _block_capacity

        sizes = _capacity_block_sizes(search_space, role, backend)
        # Read and validate the recorded raw token bound independently of a
        # trial's page size. Enumeration is existential over the whole domain;
        # exact trials still reject a page larger than the recorded pool.
        recorded = _recorded_kv_blocks(config, {"block_size": 1})
        if recorded is not None:
            fixed_tokens = _block_capacity(recorded, sizes)

    # Keep a shape if any scheduler reservation can fit. The trial
    # pins both limits before repeating the whole-block capacity check.
    minimum = for_capacity and search_space.fpm_profile is None

    def limit(name, values):
        if bounds := search_space.engine_integer_log_ranges.get(name):
            return int(bounds[0 if minimum else 1])
        return int(min(values) if minimum else max(values))

    return (
        limit(token_name, tokens),
        limit(sequence_name, sequences),
        search_space.engine_float_ranges.get(
            f"{role}_gpu_memory_utilization",
            [0, max(default_memory if value is None else float(value) for value in memory_values)],
        )[1],
        fixed_tokens,
    )


def _runtime_by_role(search_space, backend: str, mode: str) -> dict[str, tuple[int, int, float, int | None]]:
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    return {role: _role_runtime(search_space, backend, role, for_capacity=True) for role in roles}


def _context_by_role(search_space, mode: str, max_seq_len: int | None) -> dict[str, int] | None:
    if mode == "agg":
        return None
    result = {}
    for role in ("prefill", "decode"):
        value = getattr(search_space, f"{role}_context_length")
        if value is not None:
            result[role] = value
        elif max_seq_len is not None:
            result[role] = max_seq_len
    return result or None


def _has_external_data_timing(search_space, roles) -> bool:
    """External timing selects its own release, including its root's default."""
    return any(
        search_space.external_data_config(role) is not None for role in roles if role not in search_space.afd_roles
    )


def _prune_snapshot_branch(search_space, roles) -> bool:
    # A forced split has no competing branch. Keep the candidate so the
    # resolver can report both disagreeing versions instead of a GPU error.
    if len(search_space.deployment_mode) == len(search_space.backend) == 1:
        return False
    return any(
        search_space.state_snapshot_role(role) is not None or role in search_space._external_snapshot_versions
        for role in roles
    )


def _frozen_estimator(space, role):
    from .state_snapshot import is_frozen_forest

    timing = getattr(space, f"{role}_timing_model") or {}
    return is_frozen_forest(space.role_estimator_controls.get(role, {})) or (
        timing.get("type") == "external"
        and timing.get("provider") == "aic"
        and isinstance(timing.get("config"), dict)
        and is_frozen_forest(timing["config"])
    )


def _defer_capacity_to_ordinary_peer(search_space, role: str, backend: str) -> bool:
    """Ordinary timing selects the roots/release before either pool is sized."""
    requested = search_space.requested_backend_version(backend)
    roles = ("agg",) if role == "agg" else ("prefill", "decode")
    if (
        search_space.afd_roles
        and role in ("prefill", "decode")
        and ("decode" if role == "prefill" else "prefill") in search_space.afd_roles
        and role not in search_space.afd_roles
        and getattr(search_space, f"{role}_num_gpu_blocks") is None
        and (getattr(search_space, f"{role}_timing_model") or {}).get("type") in ("fixed", "polynomial")
        and requested in (None, "current", "previous", "next")
    ):
        return True
    # An ordinary peer may select a pinned default even when the
    # memory-only worker has no local operation tables.
    if (
        requested is None
        and (peer := _capacity_peer(search_space, role)) is not None
        and search_space.state_snapshot_role(peer) is None
        and getattr(search_space, f"{peer}_timing_model") is None
    ):
        return getattr(search_space, f"{role}_num_gpu_blocks") is None
    if requested not in ("current", "previous", "next"):
        if not _has_external_data_timing(search_space, roles):
            return False
        # A literal still needs timing selection across roots. Once selection
        # pins one root and a literal, size it directly rather than deferring
        # the selected space recursively.
        if requested is not None and not any(
            search_space.external_data_config(other) is not None
            and len(_estimator_root_kwargs(search_space, other, backend)["systems_paths"]) > 1
            for other in roles
        ):
            return False
    if getattr(search_space, f"{role}_num_gpu_blocks") is not None:
        return False
    snapshot = search_space.state_snapshot_role(role)
    if snapshot is not None and snapshot.identity.get("backend_version") not in (None, "unknown"):
        return False
    custom = snapshot is not None or getattr(search_space, f"{role}_timing_model") is not None
    if role == "agg":
        if search_space.external_data_config(role) is not None:
            return True
        return not custom and len(_estimator_root_kwargs(search_space, role, backend)["systems_paths"]) > 1
    return any(
        other not in search_space.afd_roles
        and (
            getattr(search_space, f"{other}_timing_model") is None
            or (
                (getattr(search_space, f"{other}_timing_model") or {}).get("type") == "external"
                and (getattr(search_space, f"{other}_timing_model") or {}).get("provider") == "aic"
            )
        )
        and search_space.state_snapshot_role(other) is None
        and (custom or len(_estimator_root_kwargs(search_space, other, backend)["systems_paths"]) > 1)
        for other in ("prefill", "decode")
    )


def _saved_capacity_version(search_space, role: str, backend: str) -> str | None:
    snapshot = search_space.state_snapshot_role(role)
    saved = snapshot.identity.get("backend_version") if snapshot is not None else None
    controls = search_space.role_estimator_controls.get(role, {})
    roots = controls.get("systems_paths", search_space.systems_paths)
    if snapshot is None:
        external = search_space._external_snapshot_versions.get(role)
        timing_model = getattr(search_space, f"{role}_timing_model") or {}
        if (
            external is None
            or external[0] != backend
            or timing_model.get("type") != "external"
            or timing_model.get("provider") != "aic"
        ):
            return None
        saved = external[1]
        roots = search_space.systems_paths_for(role)
    if saved in ("current", "previous", "next"):
        from .state_snapshot import resolve_hardware_version_alias

        return resolve_hardware_version_alias(
            saved,
            system=search_space.hardware_sku_for(role),
            backend=backend,
            roots=roots,
            role=role,
        )
    return saved


def _capacity_version(search_space, role: str, requested: str | None, backend: str) -> str | None:
    # A validated snapshot supplies its release even when the referenced
    # root has no operation tables. A fixed or polynomial peer shares it.
    if requested is None:
        # A direct external forest may carry its own pin even when the search
        # leaves the deployment version unset. Use it before shape pruning.
        external = getattr(search_space, f"{role}_timing_model") or {}
        if external.get("type") == "external" and external.get("provider") == "aic":
            requested = external.get("config", {}).get("backend_version")
    if requested in ("current", "previous", "next"):
        # Explicit block counts need no release for shape filtering. Timing
        # and automatic transfer still resolve their own active roles later.
        if getattr(search_space, f"{role}_num_gpu_blocks") is not None:
            return requested
        source_role = role
        timing = getattr(search_space, f"{role}_timing_model")
        if role in ("prefill", "decode") and timing is not None:
            peer = "decode" if role == "prefill" else "prefill"
            if search_space.state_snapshot_role(peer) is not None:
                source_role = peer
        snapshot = search_space.state_snapshot_role(source_role)
        if snapshot is not None:
            saved = _saved_capacity_version(search_space, source_role, backend)
            if saved not in (None, "unknown"):
                return saved
            if source_role in ("prefill", "decode"):
                peer_saved = _saved_capacity_version(
                    search_space, "decode" if source_role == "prefill" else "prefill", backend
                )
                if peer_saved not in (None, "unknown"):
                    return peer_saved
        if (
            snapshot is not None
            or (timing or {}).get("type") in ("fixed", "polynomial")
            or _frozen_estimator(search_space, role)
        ):
            from .state_snapshot import resolve_hardware_version_alias

            # Use the version supplied by an ordinary estimator before
            # consulting a companion's hardware-only policy.
            if source_role in ("prefill", "decode"):
                other = "decode" if source_role == "prefill" else "prefill"
                if (
                    other not in search_space.afd_roles
                    and getattr(search_space, f"{other}_timing_model") is None
                    and search_space.state_snapshot_role(other) is None
                ):
                    from aisim_core.sdk.perf_database import resolve_query_version

                    return resolve_query_version(
                        search_space.hardware_sku_for(other),
                        backend,
                        requested,
                        **_estimator_root_kwargs(search_space, other, backend),
                    )

            # Match candidate materialization when only transfer needs
            # decode's release and the versionless snapshot lacks this slot.
            fallback = None
            if (
                role == "prefill"
                and source_role == "decode"
                and search_space.kv_transfer_bytes_per_token == "auto"
                and search_space.decode_num_gpu_blocks is not None
                and not (
                    search_space.decode_native_host_offload is not None
                    and search_space.decode_kv_bytes_per_token == "auto"
                )
            ):
                fallback = (search_space.hardware_sku_for(role), search_space.systems_paths_for(role))
            controls = search_space.role_estimator_controls.get(source_role, {})
            return resolve_hardware_version_alias(
                requested,
                system=search_space.hardware_sku_for(source_role),
                backend=backend,
                roots=(
                    controls.get("systems_paths", search_space.systems_paths)
                    if snapshot is not None
                    else search_space.systems_paths_for(source_role)
                ),
                role=source_role,
                prefill_fallback=fallback,
            )
    return requested


def _capacity_peer(space, role):
    """A fixed or polynomial companion sizes its own pool at the peer's release."""
    timing = getattr(space, f"{role}_timing_model")
    if role in ("prefill", "decode") and isinstance(timing, dict) and timing.get("type") in ("fixed", "polynomial"):
        peer = "decode" if role == "prefill" else "prefill"
        peer_timing = getattr(space, f"{peer}_timing_model") or {}
        if peer not in space.afd_roles and (
            not peer_timing or (peer_timing.get("type") == "external" and peer_timing.get("provider") == "aic")
        ):
            return peer
    return None


def _largest_block_size(space, role, backend):
    """Fixed blocks can hold the most tokens at the upper end of the search domain."""
    from ..config.engine import resolve_block_size

    name = f"{role}_block_size"
    if bounds := space.engine_integer_log_ranges.get(name):
        return bounds[1]
    sizes = getattr(space, name)
    values = sizes if isinstance(sizes, list) else [sizes]
    return max(resolve_block_size(backend, value) for value in values)


def _capacity_block_sizes(space, role, backend):
    """Retain every allowed page size for automatic-pool rounding."""
    from ..config.engine import resolve_block_size

    name = f"{role}_block_size"
    if bounds := space.engine_integer_log_ranges.get(name):
        return tuple(bounds)
    sizes = getattr(space, name)
    values = sizes if isinstance(sizes, list) else [sizes]
    return [resolve_block_size(backend, value) for value in values]


def _selected_capacity_space(space, resolved, version, *, sample=None, backend=None):
    """Pin each estimator's own roots without replacing its companion's hardware."""
    controls = {role: dict(value) for role, value in space.role_estimator_controls.items()}
    updates = {"backend_version": version, "role_estimator_controls": controls}
    for role, spec in resolved.items():
        if roots := spec.config.get("systems_paths"):
            controls.setdefault(role, {})["systems_paths"] = list(roots)
            timing = getattr(space, f"{role}_timing_model")
            if timing is not None:
                updates[f"{role}_timing_model"] = {
                    **timing,
                    "config": {**timing["config"], "systems_paths": list(roots)},
                }
    ranges = dict(space.engine_integer_log_ranges)
    float_ranges = dict(space.engine_float_ranges)
    backend = sample["backend"] if sample is not None else backend or space.backend[0]
    for role in ("agg", "prefill", "decode"):
        for knob in ("max_num_batched_tokens", "max_num_seqs", "gpu_memory_utilization", "block_size"):
            name = f"{role}_{knob}"
            values = getattr(space, name)
            if sample is not None:
                value = sample.get(name)
                if value is None and knob == "gpu_memory_utilization":
                    value = 0.88 if backend == "sglang" else 0.9
            else:
                choices = values if isinstance(values, list) else [values]
                concrete = [value for value in choices if value is not None]
                # Existential preflight: independent runtime domains can use
                # the least scheduler reservation and largest memory budget.
                if knob == "gpu_memory_utilization":
                    if name in space.engine_float_ranges:
                        value = space.engine_float_ranges[name][1]
                    else:
                        default = 0.88 if backend == "sglang" else 0.9
                        value = max(default if choice is None else choice for choice in choices)
                elif knob == "block_size":
                    if getattr(space, f"{role}_num_gpu_blocks") is None:
                        continue  # Round each raw capacity across the original page domain.
                    value = _largest_block_size(space, role, backend)
                else:
                    value = ranges.get(name, [min(concrete)])[0]
            if value is not None:
                updates[name] = [value] if isinstance(values, list) else value
                ranges.pop(name, None)
                float_ranges.pop(name, None)
    updates["engine_integer_log_ranges"] = ranges
    updates["engine_float_ranges"] = float_ranges
    return space.model_copy(update=updates)


def _companion_capacity_check(
    space, backend, max_seq_len, ordinary, fixed_capacity_resolver, *, mode, ordinary_role=None
):
    """Prepare bounds once per search when an ordinary estimator is unavailable.

    Unknown bounds preserve the timing diagnostic. Only reject a shape when
    every possible release proves its companion cannot serve the context.
    """
    from aisim_core.sdk.memory.kv_cache import _companion_capacity_version
    from aisim_core.sdk.perf_database import VersionPolicyError, get_version_slots
    from aisim_core.sdk.utils import get_model_config_from_model_path

    from .forward_pass_estimator import resolve_systems_paths
    from .kv_estimate import IllegalParallelShape, estimate_kv_tokens

    roles = (
        ("agg",)
        if mode == "agg"
        else tuple(
            role
            for role in ("prefill", "decode")
            if (
                role in ordinary
                or (getattr(space, f"{role}_timing_model") or {}).get("type") in ("fixed", "polynomial")
            )
        )
    )
    if not roles:
        return lambda config: True  # Explicit token bounds were already applied.

    def capacity_version(hardware, root, version):
        # A partial fleet may identify a default release even if it cannot
        # supply timing. Each root must answer using its own catalog.
        try:
            if version is None:
                return resolve_backend_version(hardware, backend, systems_paths=[root])
            if not isinstance(version, str) or version in ("", "unknown"):
                return None
            if version not in ("previous", "current", "next"):
                return version
            slots = get_version_slots(hardware, backend, [root], snapshot_backed=True, include_next=version == "next")
            return (slots or {}).get(version)
        except (NoPerfDatabase, VersionPolicyError):
            return None  # An indeterminate root cannot prove the shape infeasible.

    options_by_role = {}
    peer_options = set()
    requested = space.requested_backend_version(backend)
    for role in ordinary:
        options_by_role[role] = set()
        timing = space.external_data_config(role) or {}
        version = timing.get("backend_version") or requested
        hardware = space.hardware_sku_for(role)
        for root in _estimator_root_kwargs(space, role, backend)["systems_paths"]:
            # An unused root without this SKU cannot supply timing or capacity.
            if not (Path(root) / f"{hardware}.yaml").is_file():
                continue
            selected = capacity_version(hardware, root, version)
            options_by_role[role].add((selected, (root,)))
            # Only fixed/polynomial companions may size against the peer's
            # resolved release. A bare literal has not passed slot admission.
            admitted = selected if version in (None, "current", "previous", "next") else None
            peer_options.add((_companion_capacity_version(selected, admitted), (root,)))
    best = _selected_capacity_space(space, {}, requested, backend=backend)

    @cache
    def fits(role, shape):
        tokens, sequences, fraction, _ = _role_runtime(best, backend, role)
        minimum = None if role == "agg" else getattr(space, f"{role}_context_length")
        minimum = minimum or max_seq_len or space.context_length
        if minimum is None:
            minimum = get_model_config_from_model_path(space.model_name).get("context")
            if minimum is None:
                raise ValueError(f"max_seq_len is required: {space.model_name} config exposes no max context length")
        if fixed_capacity_resolver is not None:
            capacity = fixed_capacity_resolver(backend, "aggregated" if role == "agg" else role, shape)
            if capacity is not None:
                return (
                    capacity == math.inf
                    or _block_capacity(capacity, _capacity_block_sizes(best, role, backend)) > minimum
                )
        blocks = getattr(space, f"{role}_num_gpu_blocks")
        if blocks is not None:
            return blocks * _largest_block_size(space, role, backend) > minimum
        capacities = []
        for version, roots in options_by_role[role] if role in ordinary else peer_options:
            if version is None:
                capacities.append(math.inf)
                continue
            try:
                capacity = estimate_kv_tokens(
                    shape,
                    model_name=space.model_name,
                    hardware_sku=space.hardware_sku_for(role),
                    backend=backend,
                    backend_version=version,
                    systems_paths=list(
                        roots if role in ordinary else resolve_systems_paths(space.hardware_paths_for(role))
                    ),
                    max_num_tokens=tokens,
                    max_batch_size=sequences,
                    memory_fraction=fraction,
                    **_engine_memory_kwargs(space, role),
                )
            except VersionPolicyError:
                raise
            except IllegalParallelShape:
                capacity = None  # This release definitively rejects the shape.
            except ValueError:
                capacity = math.inf  # An unsupported bound leaves this release unknown.
            capacities.append(capacity)
        block_sizes = _capacity_block_sizes(best, role, backend)
        return not capacities or any(
            capacity is not None and (math.isinf(capacity) or _block_capacity(capacity, block_sizes) > minimum)
            for capacity in capacities
        )

    return lambda config: all(
        fits(role, config.shape if mode == "agg" or ordinary_role else getattr(config, role).shape)
        for role in roles
        if ordinary_role is None or role == ordinary_role
    )


def _filter_ordinary_peer_capacity(
    space,
    backend,
    max_seq_len,
    configs,
    fixed_capacity_resolver,
    *,
    mode="disagg",
    check_capacity=True,
    ordinary_role=None,
):
    """Resolve the ordinary peer before these pairs consume a branch or trial."""
    from aisim_core.sdk.perf_database import UnlistedQueryVersionError, VersionPolicyError

    from .forward_pass_estimator import ForwardPassEstimatorResolutionError, ForwardPassEstimatorResolver
    from .kv_estimate import _TP_DIVISIBILITY
    from .sample import unroll_sample

    resolver = ForwardPassEstimatorResolver(space)
    selection = {"deployment_mode": mode, "backend": backend}
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    for role in roles:
        tokens, sequences, _, _ = _role_runtime(space, backend, role, for_capacity=True)
        selection[f"{role}_max_num_batched_tokens"] = tokens
        selection[f"{role}_max_num_seqs"] = sequences
        blocks = getattr(space, f"{role}_block_size")
        if isinstance(blocks, list):
            selection[f"{role}_block_size"] = min(blocks)
    if space.speculation is not None and space.speculation.kind == "mtp":
        selection["mtp_depth"] = max(space.speculation.depth.choices)
    ordinary = tuple(
        role
        for role in roles
        if ordinary_role is None or role == ordinary_role
        if role not in space.afd_roles
        and (
            getattr(space, f"{role}_timing_model") is None
            or (
                (getattr(space, f"{role}_timing_model") or {}).get("type") == "external"
                and (getattr(space, f"{role}_timing_model") or {}).get("provider") == "aic"
            )
        )
        and space.state_snapshot_role(role) is None
    )

    groups = {}
    kept = set()
    selected_by_shapes = {}
    kept_shapes = set()
    companion_fits = None
    illegal_shapes = set()
    conflicts = set()
    for config in configs:
        shapes = (config.shape,) if mode == "agg" or ordinary_role else (config.prefill.shape, config.decode.shape)
        if shapes in illegal_shapes:
            continue
        if shapes in kept_shapes:
            kept.add(config)
            continue
        try:
            if shapes not in selected_by_shapes:
                # An AFD branch has not paired its pools yet. Only the ordinary
                # role is queried; its other sample shape is unused.
                sample_config = DisaggParallelConfig(config, config) if ordinary_role else config
                sample = unroll_sample(search_space=space, selection=selection, parallel_config=sample_config)
                resolved = {
                    role: resolver._resolve(resolver._candidate_request(sample, role), role) for role in ordinary
                }
                versions = {resolver.resolved_role_version(sample, role, spec) for role, spec in resolved.items()} - {
                    "unknown"
                }
                # Fitted timing does not need operation tables, but its known
                # release still constrains the ordinary worker in the pair.
                versions.update(
                    saved
                    for role in roles
                    if role not in ordinary
                    and (saved := _saved_capacity_version(space, role, backend)) not in (None, "unknown")
                )
                if len(versions) > 1:
                    # Both releases are known. This shape cannot form a
                    # deployment, even if each worker has enough memory.
                    conflict = tuple(sorted(versions))
                    if conflict not in conflicts:
                        warnings.warn(
                            f"smart-sweep: excluding {mode} shapes with conflicting {backend} releases {conflict}",
                            stacklevel=2,
                        )
                        conflicts.add(conflict)
                    illegal_shapes.add(shapes)
                    continue
                if not check_capacity:
                    kept_shapes.add(shapes)
                    kept.add(config)
                    continue
                version = (
                    next(iter(versions))
                    if versions
                    else resolver.resolve_deployment_alias(
                        sample, space.requested_backend_version(backend), roles=ordinary
                    )
                )
                key = (
                    version,
                    tuple((role, tuple(spec.config.get("systems_paths", ()))) for role, spec in resolved.items()),
                )
                selected_by_shapes[shapes] = (key, _selected_capacity_space(space, resolved, version, backend=backend))
            key, selected = selected_by_shapes[shapes]
            groups.setdefault(key, (selected, []))[1].append(config)
        except (ForwardPassEstimatorResolutionError, UnlistedQueryVersionError) as exc:
            # Inspect only the selection's actual failure. Opening unused roots
            # here can turn an unrelated fallback policy into a global failure.
            cause = exc.__cause__
            while cause is not None:
                if isinstance(cause, VersionPolicyError) and not isinstance(cause, UnlistedQueryVersionError):
                    raise cause from None
                cause = cause.__cause__
            # The builder's TP-divisibility refusal is structural, even when
            # release-dependent memory sizing has been deferred.
            if _TP_DIVISIBILITY.search(str(exc)):
                illegal_shapes.add(shapes)
                continue
            # An unavailable estimator or release says nothing about capacity.
            # Let the trial report its error without losing other viable branches.
            if not check_capacity:
                kept_shapes.add(shapes)
                kept.add(config)
                continue
            if companion_fits is None:
                companion_fits = _companion_capacity_check(
                    space,
                    backend,
                    max_seq_len,
                    ordinary,
                    fixed_capacity_resolver,
                    mode=mode,
                    ordinary_role=ordinary_role,
                )
            if companion_fits(config):
                kept_shapes.add(shapes)
                kept.add(config)
            else:
                illegal_shapes.add(shapes)
    for selected, group in groups.values():
        try:
            if ordinary_role:
                kept.update(
                    _ordinary_afd_configs(selected, ordinary_role, backend, max_seq_len, group, fixed_capacity_resolver)
                )
            else:
                kept.update(
                    _legal_parallel_configs(selected, mode, backend, max_seq_len, group, fixed_capacity_resolver)
                )
        except NoViableParallelConfig:
            pass
        except UnlistedQueryVersionError:
            kept.update(group)
    return [config for config in configs if config in kept]


def _heterogeneous_disagg_configs(
    search_space,
    *,
    backend: str,
    max_seq_len: int | None,
    candidate_configs: list[DisaggParallelConfig] | None = None,
    fixed_capacity_resolver: FixedCapacityResolver | None = None,
    automatic_refusals: list[ModelBuildRefusal] | None = None,
    shape_estimates_by_role: dict[str, ShapeTokenEstimates] | None = None,
) -> list[DisaggParallelConfig]:
    """Size each role's presets or automatic menu, then apply the shared budget.

    Budget probes keep empty automatic roles while validating authored presets
    and may collect automatic refusals to try another preset group. Authored
    refusals always propagate.
    """
    role_hardware = {role: search_space.hardware_sku_for(role) for role in ("prefill", "decode")}
    backend_version = search_space.requested_backend_version(backend)
    deferred_peer = any(_defer_capacity_to_ordinary_peer(search_space, role, backend) for role in ("prefill", "decode"))
    # A fixed peer has no timing release requirement. Compare the
    # estimator's actual release after resolving external timing.
    if (
        backend_version is None
        and not any(_capacity_peer(search_space, role) is not None for role in role_hardware)
        and not deferred_peer
        and not _has_external_data_timing(search_space, role_hardware)
        and (
            role_hardware["prefill"] != role_hardware["decode"]
            or search_space.hardware_paths_for("prefill") != search_space.hardware_paths_for("decode")
        )
    ):
        role_versions = {
            role: resolve_backend_version(hardware, backend, **_estimator_root_kwargs(search_space, role, backend))
            for role, hardware in role_hardware.items()
        }
        if len(set(role_versions.values())) != 1:
            raise NoPerfDatabase(
                "heterogeneous P/D hardware requires one common backend_version; "
                f"latest versions for backend={backend!r} are {role_versions}. "
                "Set search_space.backend_version to a version supported by both SKUs."
            )
        backend_version = role_versions["prefill"]

    pinned_roles = search_space.parallel_custom_configs_by_mode.get("disagg", {})
    complete_pins = search_space.parallel_configs_by_mode.get("disagg", search_space.parallel_configs)
    choices = search_space.parallel_independent_by_mode.get("disagg", {})
    bounds = search_space.parallel_independent_log_ranges_by_mode.get("disagg", {})
    per_role: dict[str, list[ReplicaParallelConfig]] = {}

    shared_roots = (
        role_hardware["prefill"] == role_hardware["decode"]
        and search_space.hardware_paths_for("prefill") == search_space.hardware_paths_for("decode")
        and _uses_worker_hardware(search_space, "prefill") == _uses_worker_hardware(search_space, "decode")
    )

    @cache
    def resolved_roots(role):
        return _estimator_root_kwargs(search_space, role, backend)

    @cache
    def role_roots(role):
        # Data roots resolve exactly as they do without role presets, whatever
        # the capacity or timing source: once, from the prefill role, when both
        # roles share hardware and roots (the single-call search), and per role
        # otherwise. Do not defer, skip or re-derive this per role: a selected
        # dataset, a saved source and the release default must keep one precedence.
        roots = resolved_roots("prefill" if shared_roots else role)
        # Only the worker's capacity lookup narrows those shared roots.
        return _capacity_hardware_roots(search_space, role, roots)

    @cache
    def role_allocation_domains(role):
        """Topology-legal GPU widths and allowed replicas, without sizing memory."""
        role_choices = {
            name.removeprefix(f"{role}_"): values for name, values in choices.items() if name.startswith(f"{role}_")
        }
        role_bounds = {
            name.removeprefix(f"{role}_"): values for name, values in bounds.items() if name.startswith(f"{role}_")
        }
        if not pinned_roles.get(role) and not role_choices and not role_bounds:
            # Every default menu includes a one-GPU worker with any replica count.
            return ((1, range(1, search_space.gpu_budget + 1)),)
        mh = resolve_model_hardware(search_space.model_name, role_hardware[role], backend=backend, **role_roots(role))
        if entries := pinned_roles.get(role):
            candidates = [_replica_from_dict(entry) for entry in entries]
            candidates = [
                config
                for config in candidates
                if config.shape
                in enumerate_worker_shapes(
                    is_moe=mh.is_moe,
                    backend=backend,
                    gpus_per_worker=config.shape.gpus_per_worker,
                    enable_wideep=mh.enable_wideep,
                    allow_hybrid=True,
                )
            ]
            return tuple(
                (config.shape.gpus_per_worker, (config.replicas,))
                for config in candidates
                if matches_parallel_domains(config, role_choices, role_bounds)
            )
        replica_choices = role_choices.pop("replicas", None)
        replica_bounds = role_bounds.pop("replicas", None)
        replicas = (
            range(replica_bounds[0], min(replica_bounds[1], search_space.gpu_budget) + 1)
            if replica_bounds is not None
            else tuple(sorted(replica_choices))
            if replica_choices
            else range(1, search_space.gpu_budget + 1)
        )
        candidates = [
            ReplicaParallelConfig(shape, 1)
            for width in _DEFAULT_GPUS_PER_WORKER
            for shape in enumerate_worker_shapes(
                is_moe=mh.is_moe, backend=backend, gpus_per_worker=width, enable_wideep=mh.enable_wideep
            )
        ]
        return tuple(
            (width, replicas)
            for width in sorted(
                {
                    config.total_gpus
                    for config in candidates
                    if matches_parallel_domains(config, role_choices, role_bounds)
                }
            )
        )

    def has_budget_peer(role, allocated_gpus):
        lower = max(1, (search_space.min_gpu_budget or 0) - allocated_gpus)
        upper = search_space.gpu_budget - allocated_gpus
        if lower > upper:
            return False
        for width, replicas in role_allocation_domains(role):
            index = bisect_left(replicas, (lower + width - 1) // width)
            if index < len(replicas) and replicas[index] <= upper // width:
                return True
        return False

    # Validate authored presets first so automatic sizing reserves a feasible
    # peer, rather than one that topology or capacity checks will discard.
    roles = (
        sorted(role_hardware, key=lambda role: not pinned_roles.get(role))
        if candidate_configs is None
        else role_hardware
    )
    for role in roles:
        hardware = role_hardware[role]
        pinned_entries = pinned_roles.get(role, ())
        role_candidates = (
            list(dict.fromkeys(getattr(config, role) for config in candidate_configs))
            if candidate_configs is not None
            else [_replica_from_dict(entry) for entry in pinned_entries]
            if pinned_entries
            else None
        )
        role_budget = search_space.gpu_budget
        peer_totals = None
        peer = "decode" if role == "prefill" else "prefill"
        role_choices = {
            name.removeprefix(f"{role}_"): values for name, values in choices.items() if name.startswith(f"{role}_")
        }
        role_bounds = {
            name.removeprefix(f"{role}_"): values for name, values in bounds.items() if name.startswith(f"{role}_")
        }
        if candidate_configs is None and role_candidates is not None:
            # Size only presets with a topology-legal peer inside both joint
            # GPU bounds. Replica domains can have gaps; their minimum is not
            # enough to establish that any complete pair is reachable.
            role_candidates = [config for config in role_candidates if has_budget_peer(peer, config.total_gpus)]
            if not role_candidates:
                per_role[role] = []
                continue
        if role_candidates is None:
            # Never build an automatic worker that cannot share the budget
            # with even the smallest peer preset (including its replicas).
            if pinned_roles.get(peer):
                if not per_role[peer]:
                    per_role[role] = []
                    continue
                peer_totals = sorted({config.total_gpus for config in per_role[peer]})
                role_budget -= peer_totals[0]
            if role_budget <= 0:
                per_role[role] = []
                continue

        def eligible_allocation(config):
            if not matches_parallel_domains(config, role_choices, role_bounds):
                return False
            if peer_totals is None:
                return candidate_configs is not None or has_budget_peer(peer, config.total_gpus)
            # Only a pair with an already sized preset can reach the search.
            # Exclude automatic allocations outside either bound before their
            # estimates can conceal a refusal of every reachable shape.
            lower = (search_space.min_gpu_budget or 0) - config.total_gpus
            index = bisect_left(peer_totals, lower)
            return index < len(peer_totals) and peer_totals[index] + config.total_gpus <= search_space.gpu_budget

        capacity_version = (
            backend_version if deferred_peer else _capacity_version(search_space, role, backend_version, backend)
        )
        if (capacity_peer := _capacity_peer(search_space, role)) is not None:
            from aisim_core.sdk.memory.kv_cache import _companion_capacity_version

            capacity_version = _companion_capacity_version(
                capacity_version,
                _saved_capacity_version(search_space, capacity_peer, backend) or capacity_version,
            )

        blocks = getattr(search_space, f"{role}_num_gpu_blocks")
        block_size = _largest_block_size(search_space, role, backend)
        fixed_tokens = blocks * block_size if blocks is not None and block_size is not None else None
        if fixed_tokens is None:
            fixed_tokens = _role_runtime(search_space, backend, role)[3]

        def deferred_capacity(backend, worker, shape):
            if fixed_capacity_resolver is not None:
                capacity = fixed_capacity_resolver(backend, worker, shape)
                if capacity is not None:
                    return capacity
            if fixed_tokens is not None:
                return fixed_tokens
            return math.inf

        try:
            configs = parallel_configs_for(
                search_space.model_name,
                hardware,
                gpu_budget=role_budget,
                deployment_mode="agg",
                worker_type=role,
                **(
                    {"shape_estimates_by_role": {"agg": shape_estimates_by_role.setdefault(role, {})}}
                    if shape_estimates_by_role is not None
                    else {}
                ),
                **(
                    {"fixed_capacity_resolver": deferred_capacity}
                    if deferred_peer
                    else {"fixed_capacity_resolver": fixed_capacity_resolver}
                    if fixed_capacity_resolver
                    else {}
                ),
                backend=backend,
                backend_version=capacity_version,
                min_gpu_budget=None,
                max_seq_len=max_seq_len,
                role_runtime={"agg": _role_runtime(search_space, backend, role, for_capacity=True)},
                role_block_sizes={"agg": _capacity_block_sizes(search_space, role, backend)},
                **(
                    {"pinned_shapes_by_role": {"agg": {_shape_from_dict(entry) for entry in pinned_entries}}}
                    if not complete_pins and (pinned_roles or candidate_configs is not None)
                    else {}
                ),
                role_max_seq_len=(
                    {"agg": getattr(search_space, f"{role}_context_length") or max_seq_len}
                    if getattr(search_space, f"{role}_context_length") is not None or max_seq_len is not None
                    else None
                ),
                **_engine_memory_kwargs(search_space, role),
                **role_roots(role),
                **(
                    {"config_filter": eligible_allocation}
                    if candidate_configs is None or role_choices or role_bounds or peer_totals is not None
                    else {}
                ),
                **(
                    {
                        "fpm_profile": search_space.fpm_profile,
                        "prefill_enable_prefix_caching": search_space.prefill_enable_prefix_caching,
                        "decode_enable_prefix_caching": search_space.decode_enable_prefix_caching,
                    }
                    if search_space.fpm_profile is not None
                    else {}
                ),
                **({"candidate_configs": role_candidates} if role_candidates is not None else {}),
            )
        except ModelBuildRefusal as exc:
            if automatic_refusals is None or pinned_entries or complete_pins:
                raise
            # A budget probe can try another preset's automatic menu. Keep
            # the original error if none yields a feasible budget witness,
            # while still validating the authored role in this group.
            if not automatic_refusals:
                automatic_refusals.append(exc)
            configs = []
        except NoViableParallelConfig as exc:
            if automatic_refusals is None or pinned_entries or complete_pins:
                raise type(exc)(f"{role} hardware_sku={hardware!r}: {exc}") from exc
            # No fitting automatic shape still leaves the authored peer to
            # validate. An empty role cannot supply an over-budget witness.
            configs = []
        except NoPerfDatabase as exc:
            raise type(exc)(f"{role} hardware_sku={hardware!r}: {exc}") from exc
        if candidate_configs is None and pinned_entries and search_space.fpm_profile is None:
            # Mixed presets used to filter the automatic menu. Retain its
            # width/shape/replica order so seeded trials stay stable, while
            # still admitting presets outside that menu. Sort after sizing
            # to preserve authored validation and budget-probe diagnostics.
            configs.sort(
                key=lambda config: (
                    config.shape.gpus_per_worker,
                    config.shape.tp,
                    config.shape.dp,
                    config.shape.moe_tp,
                    config.shape.moe_ep,
                    config.replicas,
                )
            )
        per_role[role] = configs

    minimum = search_space.min_gpu_budget or 0
    if candidate_configs is not None:
        prefill, decode = set(per_role["prefill"]), set(per_role["decode"])
        configs = [
            config
            for config in candidate_configs
            if config.prefill in prefill
            and config.decode in decode
            and minimum <= config.total_gpus <= search_space.gpu_budget
        ]
    else:
        configs = [
            DisaggParallelConfig(prefill=prefill, decode=decode)
            for prefill in per_role["prefill"]
            for decode in per_role["decode"]
            if minimum <= prefill.total_gpus + decode.total_gpus <= search_space.gpu_budget
        ]
    # Fixed KV pools can skip memory sizing, but not release agreement.
    if configs and (
        deferred_peer
        or _has_external_data_timing(search_space, role_hardware)
        or _prune_snapshot_branch(search_space, role_hardware)
    ):
        configs = _filter_ordinary_peer_capacity(
            search_space, backend, max_seq_len, configs, fixed_capacity_resolver, check_capacity=deferred_peer
        )
    if not configs:
        raise NoViableParallelConfig(
            f"heterogeneous P/D roles have no legal pair within gpu_budget={search_space.gpu_budget}"
        )
    return configs


MAX_DISCRETE_SCHEDULER_VALUES = 64


def _union_scheduler_ranges(ranges: list[range]) -> tuple[int, int] | IntegerRangeUnion:
    """Combine allowed ranges in physical value order, keeping large contiguous spans compact."""
    merged = []
    for interval in sorted(set(ranges), key=lambda item: (item.start, item.stop)):
        if merged and interval.start <= merged[-1].stop:
            merged[-1] = range(merged[-1].start, max(merged[-1].stop, interval.stop))
        else:
            merged.append(interval)
    if len(merged) == 1:
        return (merged[0].start, merged[0][-1])
    return IntegerRangeUnion(tuple(merged))


def _fpm_scheduler_domains(space, mode, candidates, max_seq_len):
    """Intersect each selected deployment's measured scheduler settings or declared limits with the search domain."""
    from aisim.fpm_profile import load_fpm_profile

    if space.fpm_profile is None or not candidates:
        return [(space, candidates, {})]
    profile = load_fpm_profile(space.fpm_profile)
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")

    @cache
    def limits(role, shape):
        deployment = profile.select(
            model=space.model_name,
            worker_type="aggregated" if role == "agg" else role,
            system=space.hardware_sku_for(role),
            backend="vllm",
            backend_version=space.requested_backend_version("vllm"),
            tp_size=shape.tp,
            pp_size=shape.pp,
            attention_dp_size=shape.dp,
            moe_tp_size=shape.moe_tp,
            moe_ep_size=shape.moe_ep,
        )
        resources = deployment.resources
        measured = resources.runtime_memory is not None
        context = (
            (None if role == "agg" else getattr(space, f"{role}_context_length"))
            or max_seq_len
            or profile.context_length
        )
        if measured and context > resources.runtime_memory.max_model_len:
            return (
                f"{role} context_length exceeds runtime memory max_model_len={resources.runtime_memory.max_model_len}"
            )
        token_limit = resources.max_num_tokens
        memory_name = f"{role}_gpu_memory_utilization"
        capacity_fraction = None
        if not measured and resources.cache_layout == "grouped":
            memory = getattr(space, memory_name)
            values = memory if isinstance(memory, list) else [memory]
            capacity_fraction = (
                space.engine_float_ranges[memory_name][1]
                if memory_name in space.engine_float_ranges
                else max(0.9 if value is None else value for value in values)
            )
        if capacity_fraction is not None and any(group.sliding_window is not None for group in resources.cache_groups):
            # The declared window startup footprint grows monotonically with the prefill chunk.
            # Limit this shape's scheduler domain before larger choices can discard a viable topology.
            from .kv_estimate import grouped_request_fits

            name = f"{role}_max_num_batched_tokens"
            if bounds := space.engine_integer_log_ranges.get(name):
                options = range(bounds[0], min(bounds[1], token_limit) + 1)
            else:
                options = tuple(sorted({n for n in getattr(space, name) if n <= token_limit}))
            if len(options) > 1:
                _, batch, _, _ = _role_runtime(space, "vllm", role)

                def exceeds(n):
                    return not grouped_request_fits(
                        shape,
                        model_name=profile.model,
                        hardware_sku=space.hardware_sku_for(role),
                        backend="vllm",
                        backend_version=deployment.backend_version,
                        fpm_profile=space.fpm_profile,
                        worker_type=deployment.worker_type or ("aggregated" if role == "agg" else role),
                        context_length=context,
                        max_num_tokens=n,
                        max_batch_size=min(batch, resources.max_batch_size),
                        memory_fraction=capacity_fraction,
                        **_estimator_root_kwargs(space, role, "vllm"),
                        **_engine_memory_kwargs(space, role),
                    )

                if exceeds(options[-1]):
                    count = bisect_left(options, True, key=exceeds)
                    token_limit = options[count - 1] if count else 0

        scheduler = tuple(
            (name, range(limit if measured else 1, limit + 1), measured)
            for name, limit in (
                (f"{role}_max_num_batched_tokens", token_limit),
                (f"{role}_max_num_seqs", resources.max_batch_size),
            )
        )

        if capacity_fraction is not None:
            return (*scheduler, (memory_name, capacity_fraction, False))
        if not measured:
            return scheduler
        return (*scheduler, (memory_name, resources.runtime_memory.gpu_memory_utilization, True))

    groups = {}
    mismatch = None
    pinned_pairs = space.parallel_configs_by_mode.get(mode, space.parallel_configs)
    pinned_roles = space.parallel_custom_configs_by_mode.get(mode, {})
    for candidate in candidates:
        role_limits = [limits(role, _parallel_role(candidate, role).shape) for role in roles]
        excluded = False
        for role, reason in zip(roles, role_limits, strict=True):
            if isinstance(reason, str):
                if pinned_pairs or role in pinned_roles:
                    raise NoViableParallelConfig(reason)
                mismatch = reason
                excluded = True
        if excluded:
            continue
        settings = tuple(item for items in role_limits for item in items)
        groups.setdefault(settings, []).append(candidate)
    result = []
    for settings, topologies in groups.items():
        updates = {}
        ranges = dict(space.engine_integer_log_ranges)
        float_ranges = dict(space.engine_float_ranges)
        allowed = {}
        for name, envelope, measured in settings:
            if name.endswith("_gpu_memory_utilization"):
                if not measured:
                    # Topology enumeration asks whether any allowed memory fraction can fit the chunk.
                    # Each concrete candidate later checks its own capacity.
                    updates[name] = envelope
                    continue
                choices = getattr(space, name)
                if bounds := space.engine_float_ranges.get(name):
                    present = bounds[0] <= envelope <= bounds[1]
                else:
                    values = choices if isinstance(choices, list) else [choices]
                    present = envelope in [0.9 if n is None else n for n in values]
                if not present:
                    mismatch = f"runtime memory requires the exact recorded {name}={envelope} in the search domain"
                    break
                # A measured fraction constrains this topology to a single
                # value. Do not let enumeration reuse the original upper bound.
                float_ranges.pop(name, None)
                updates[name] = envelope
                allowed[name] = (envelope,)
                continue
            if name in ranges:
                low, high = ranges[name]
                options = range(max(low, envelope.start), min(high + 1, envelope.stop))
                if options:
                    ranges[name] = [options.start, options[-1]]
                    updates[name] = [options.start]
            else:
                options = tuple(sorted({n for n in getattr(space, name) if n in envelope}))
                updates[name] = list(options)
            if not options:
                if envelope.stop == 1 and not measured:
                    mismatch = f"no {name} choice fits the grouped cache budget at the selected context"
                    break
                limit = envelope.stop - 1
                requirement = (
                    "runtime memory requires the exact recorded" if measured else "resource envelope permits at most"
                )
                mismatch = f"{requirement} {name}={limit} in the search domain"
                break
            allowed[name] = options
        else:
            result.append(
                (
                    space.model_copy(
                        update={**updates, "engine_integer_log_ranges": ranges, "engine_float_ranges": float_ranges}
                    ),
                    topologies,
                    allowed,
                )
            )
    if not result:
        raise NoViableParallelConfig(mismatch)
    return result


def _legal_parallel_configs(
    search_space,
    deployment_mode,
    backend,
    max_seq_len,
    candidate_configs,
    fixed_capacity_resolver=None,
    *,
    automatic_refusals: list[ModelBuildRefusal] | None = None,
    shape_estimates_by_role: dict[str, ShapeTokenEstimates] | None = None,
):
    pinned_roles = search_space.parallel_custom_configs_by_mode.get(deployment_mode, {})
    complete_pins = search_space.parallel_configs_by_mode.get(deployment_mode, search_space.parallel_configs)
    if deployment_mode == "disagg" and (
        search_space.hardware_sku_for("prefill") != search_space.hardware_sku_for("decode")
        or search_space.hardware_paths_for("prefill") != search_space.hardware_paths_for("decode")
        or _engine_memory_kwargs(search_space, "prefill") != _engine_memory_kwargs(search_space, "decode")
        # Even on a shared root, only the companion can skip timing admission.
        or any(_capacity_peer(search_space, worker) is not None for worker in ("prefill", "decode"))
        or any(_defer_capacity_to_ordinary_peer(search_space, worker, backend) for worker in ("prefill", "decode"))
        or (pinned_roles and not complete_pins and search_space.fpm_profile is None)
    ):
        return _heterogeneous_disagg_configs(
            search_space,
            backend=backend,
            max_seq_len=max_seq_len,
            candidate_configs=candidate_configs,
            fixed_capacity_resolver=fixed_capacity_resolver,
            automatic_refusals=automatic_refusals,
            shape_estimates_by_role=shape_estimates_by_role,
        )
    role = "agg" if deployment_mode == "agg" else "prefill"
    choices = search_space.parallel_independent_by_mode.get(deployment_mode, {})
    bounds = search_space.parallel_independent_log_ranges_by_mode.get(deployment_mode, {})
    version = search_space.requested_backend_version(backend)
    if deployment_mode == "agg":
        version = _capacity_version(search_space, role, version, backend)
    else:
        # Shared P/D roots size both workers in one call. Keep the alias for
        # an ordinary estimator, otherwise either snapshot can know the release.
        workers = ("prefill", "decode")
        if all(
            getattr(search_space, f"{worker}_timing_model") is not None
            or search_space.state_snapshot_role(worker) is not None
            or _frozen_estimator(search_space, worker)
            for worker in workers
        ):
            for worker in workers:
                version = _capacity_version(search_space, worker, version, backend)
    deferred_aggregate = deployment_mode == "agg" and _defer_capacity_to_ordinary_peer(search_space, role, backend)
    configs = parallel_configs_for(
        search_space.model_name,
        search_space.hardware_sku_for(role),
        gpu_budget=search_space.gpu_budget,
        deployment_mode=deployment_mode,
        backend=backend,
        backend_version=version,
        min_gpu_budget=search_space.min_gpu_budget,
        max_seq_len=max_seq_len,
        role_runtime=_runtime_by_role(search_space, backend, deployment_mode),
        role_block_sizes={
            worker: _capacity_block_sizes(search_space, worker, backend)
            for worker in (("agg",) if deployment_mode == "agg" else ("prefill", "decode"))
        },
        **(
            {
                "pinned_shapes_by_role": {
                    role: {_shape_from_dict(entry) for entry in entries} for role, entries in pinned_roles.items()
                }
            }
            if not complete_pins and (pinned_roles or candidate_configs is not None)
            else {}
        ),
        role_max_seq_len=_context_by_role(search_space, deployment_mode, max_seq_len),
        **(
            {"config_filter": lambda config: matches_parallel_domains(config, choices, bounds)}
            if choices or bounds
            else {}
        ),
        **(
            {"fixed_capacity_resolver": lambda *_: math.inf}
            if deferred_aggregate
            else {"fixed_capacity_resolver": fixed_capacity_resolver}
            if fixed_capacity_resolver
            else {}
        ),
        **_engine_memory_kwargs(search_space, role),
        **_capacity_root_kwargs(search_space, role, backend),
        **(
            {
                "fpm_profile": search_space.fpm_profile,
                "prefill_enable_prefix_caching": search_space.prefill_enable_prefix_caching,
                "decode_enable_prefix_caching": search_space.decode_enable_prefix_caching,
            }
            if search_space.fpm_profile is not None
            else {}
        ),
        **({"candidate_configs": candidate_configs} if candidate_configs is not None else {}),
    )
    if deferred_aggregate:
        configs = _filter_ordinary_peer_capacity(
            search_space, backend, max_seq_len, configs, fixed_capacity_resolver, mode="agg"
        )
        if not configs:
            raise NoViableParallelConfig("ordinary aggregate has no legal shape at its selected release")
    elif deployment_mode == "disagg" and (
        _has_external_data_timing(search_space, ("prefill", "decode"))
        or _prune_snapshot_branch(search_space, ("prefill", "decode"))
    ):
        # A shared hardware root does not imply shared literal timing pins.
        configs = _filter_ordinary_peer_capacity(
            search_space, backend, max_seq_len, configs, fixed_capacity_resolver, check_capacity=False
        )
        if not configs:
            raise NoViableParallelConfig("external P/D roles have no compatible release")
    return configs


def _ordinary_afd_configs(space, role, backend, max_seq_len, candidates, fixed_capacity_resolver=None):
    """Size only an ordinary companion; A/F pool topology belongs to native AFD."""
    runtime = _role_runtime(space, backend, role, for_capacity=True)
    capacity_resolver = fixed_capacity_resolver
    deferred = _defer_capacity_to_ordinary_peer(space, role, backend)
    version = space.requested_backend_version(backend)
    if (
        not deferred
        and role in ("prefill", "decode")
        and ("decode" if role == "prefill" else "prefill") in space.afd_roles
        and (getattr(space, f"{role}_timing_model") or {}).get("type") in ("fixed", "polynomial")
    ):
        from aisim_core.sdk.memory.kv_cache import _companion_capacity_version

        version = _companion_capacity_version(version, version)
    if deferred:
        # Enumeration has not selected this worker's timing root yet. Keep
        # topology and explicit capacity bounds, then size automatic memory
        # after selecting the estimator's release and directory below.
        def capacity_resolver(backend, worker, shape):
            capacity = fixed_capacity_resolver(backend, worker, shape) if fixed_capacity_resolver else None
            if capacity is not None:
                return capacity
            # A fitted worker's recorded limit applies even when its timing
            # source cannot be selected during preflight.
            return runtime[3] if runtime[3] is not None else math.inf

    configs = parallel_configs_for(
        space.model_name,
        space.hardware_sku_for(role),
        backend=backend,
        backend_version=(version if deferred else _capacity_version(space, role, version, backend)),
        deployment_mode="agg",
        worker_type=role,
        gpu_budget=space.gpu_budget,
        min_gpu_budget=None,
        max_seq_len=max_seq_len,
        role_runtime={"agg": runtime},
        role_block_sizes={"agg": _capacity_block_sizes(space, role, backend)},
        fixed_capacity_resolver=capacity_resolver,
        role_max_seq_len={"agg": getattr(space, f"{role}_context_length") or max_seq_len},
        **_engine_memory_kwargs(space, role),
        **_capacity_root_kwargs(space, role, backend),
        **({"candidate_configs": candidates} if candidates else {}),
    )
    if deferred and (getattr(space, f"{role}_timing_model") or {}).get("type") not in ("fixed", "polynomial"):
        configs = _filter_ordinary_peer_capacity(
            space, backend, max_seq_len, configs, fixed_capacity_resolver, ordinary_role=role
        )
        if not configs:
            raise NoViableParallelConfig(f"ordinary AFD {role} companion has no legal shape at its selected release")
    return configs


def _afd_pool_domain(space, role, systems, paths, config, requested_tp, tp_bounds, attention_heads):
    """Price nodes from each pool's timing source before combining role budgets."""
    from itertools import product

    from aisim_core.sdk.perf_database import _read_system_spec_from_paths

    from ..afd_config import afd_worker_timing
    from .forward_pass_estimator import UnreadyAFDPool, afd_pool_requests, resolve_afd_selection, resolve_systems_paths
    from .sample import afd_search_timing

    def bounded_tp(width):
        lo, hi = tp_bounds
        return tuple(tp for tp in range(max(1, lo), min(width, hi) + 1) if width % tp == 0)

    def supports_attention_tp(topology):
        # Discard incompatible shapes before pool probes and candidate counting.
        return attention_heads is None or attention_heads % topology.a_tp_size == 0

    def single_layout(layout):
        choices = requested_tp
        if tp_bounds is not None:
            choices = bounded_tp(layout.gpus_per_node)
            if not choices:
                raise NoViableParallelConfig(f"{role} AFD pool has no tensor parallel size within the requested bounds")
        return enumerate_afd_topologies(
            replace(layout, a_tp_size_candidates=choices), candidate_filter=supports_attention_tp
        )

    roots_by_system = {
        system: resolve_systems_paths(
            paths,
            dataset_config={
                "model": space.model_name,
                "system": system,
                "backend": "sglang",
                "backend_version": space.requested_backend_version("sglang"),
            },
        )
        for system in dict.fromkeys(systems)
    }

    @cache
    def system_spec(system, pool):
        # Reuse within this plan only. A later plan must see YAML edits.
        return _read_system_spec_from_paths(pool, system)

    def widths(system):
        sizes = set()
        for root in roots_by_system[system]:
            try:
                spec = system_spec(system, (root,))
                if not spec:
                    continue
                width = int(spec["node"]["num_gpus_per_node"])
            except (OSError, ValueError, TypeError, KeyError, OverflowError):
                # Discovery is speculative. Core still validates the source
                # selected for a concrete pool, including its node geometry.
                continue
            if width > 0:
                sizes.add(width)
        return sizes

    layouts = sorted(product(*(widths(system) for system in systems)))
    if len(layouts) == 1:
        a_width, f_width = layouts[0]
        config = replace(config, gpus_per_node=a_width, f_gpus_per_node=f_width)
    if len(layouts) <= 1:
        return single_layout(config)

    # Only a multi-root SKU with conflicting hardware descriptions needs
    # probes here. A different TP or EP can select different source tables.
    timing = afd_worker_timing(
        space.afd_roles[role],
        **afd_search_timing(space),
        attention_backend=space.attention_backend,
    )
    version = space.requested_backend_version("sglang")

    @cache
    def selected_layout(tp, width, ep):
        requests = afd_pool_requests(
            model=space.model_name,
            hardware=space.hardware_sku,
            backend="sglang",
            version=version,
            topology={
                "a_system": systems[0],
                "f_system": systems[1],
                "routing_location": config.routing_location,
                "a_tp_size": tp,
                "f_rank_count": width,
                "f_moe_ep_size": ep,
            },
            nextn=space.aic_nextn or 0,
            moe_kernel_source=space.moe_kernel_source,
            **timing,
        )
        try:
            _, _, selected = resolve_afd_selection("sglang", version, (), pool_requests=requests)
        except UnreadyAFDPool:
            # Reject only this topology. Malformed policies and source edits remain fatal.
            return None
        return tuple(
            int(system_spec(system, pool)["node"]["num_gpus_per_node"])
            for system, pool in zip(systems, selected, strict=True)
        )

    candidates = []
    accepted = []
    for a_width, f_width in layouts:
        tp_choices = (
            bounded_tp(a_width) if tp_bounds is not None else tuple(tp for tp in requested_tp if a_width % tp == 0)
        )
        if (tp_bounds is not None or requested_tp) and not tp_choices:
            continue
        try:
            domain = enumerate_afd_topologies(
                replace(config, gpus_per_node=a_width, f_gpus_per_node=f_width, a_tp_size_candidates=tp_choices),
                candidate_filter=lambda t: supports_attention_tp(t)
                and selected_layout(t.a_tp_size, t.f_rank_count, t.f_moe_ep_size) == (a_width, f_width),
            )
        except AFDInfeasible as exc:
            if exc.category not in (AFDReasonCategory.GPU_BUDGET, AFDReasonCategory.NO_FEASIBLE_TOPOLOGY):
                raise
            continue
        if domain.candidates:
            candidates.extend(domain.candidates)
            accepted.append(domain)
            if len(candidates) > config.max_candidates:
                raise AFDInfeasible(
                    AFDReasonCategory.CANDIDATE_LIMIT, "selected AFD layouts exceed max_topology_candidates"
                )
    if not candidates:
        raise NoViableParallelConfig(f"{role} AFD pools have no measured layout within the GPU budget")
    provenance = dict(accepted[0].provenance)
    if len(accepted) > 1:
        provenance["gpu_budget"] = {"layouts": [domain.provenance["gpu_budget"] for domain in accepted]}
    return replace(accepted[0], candidates=tuple(candidates), generated_count=len(candidates), provenance=provenance)


def _afd_roles_branch(config, mode, max_seq_len, runner_capabilities, fixed_capacity_resolver=None):
    """Compose independently enumerated roles without materializing a Cartesian product."""
    from ..afd_config import matches_integer_domain
    from ..recommend import _choices, _integer_domain

    ss = config.search_space
    backend = "sglang"
    if runner_capabilities is not None and not runner_capabilities.supports_backend_topology(backend, mode):
        raise RunnerIncompatibleError(f"runner does not support {backend}/{mode}")
    if runner_capabilities is not None and "afd" not in runner_capabilities.supported_worker_types:
        raise RunnerIncompatibleError("runner does not support AFD worker type")
    roles = ("aggregated",) if mode == "agg" else ("prefill", "decode")
    domains, provenance = {}, {}
    facts_cache = {}
    for role in roles:
        if role in ss.afd_roles:
            afd = ss.afd_roles[role]["afd"]
            validate_afd_routing_location(afd["routing_location"])
            for tp in _choices(afd.get("tp_a"), default=[1]):
                validate_afd_attention_tp(tp)
    attention_heads = validate_afd_model(ss.model_name).get("n")
    for role in roles:
        legacy_role = "agg" if role == "aggregated" else role
        if role in ss.afd_roles:
            afd = ss.afd_roles[role]["afd"]
            systems = (afd.get("a_system") or ss.hardware_sku, afd.get("f_system") or ss.hardware_sku)
            paths = (ss.afd_roles[role].get("timing") or {}).get("systems_paths") or ss.systems_paths
            for system in systems:
                key = (system, tuple(paths or ()))
                if key not in facts_cache:
                    facts_cache[key] = resolve_model_hardware(
                        ss.model_name, system, backend=backend, systems_paths=paths
                    )
            facts = facts_cache[(systems[0], tuple(paths or ()))]
            prefix = "" if mode == "agg" else f"{role}_"
            requested_tp = afd.get("tp_a")
            tp_bounds = None
            if requested_tp is None:
                requested_tp = ss.parallel_independent_by_mode.get(mode, {}).get(prefix + "tp")
                pins_for_role = ss.parallel_custom_configs_by_mode.get(mode, {}).get(legacy_role, [])
                if requested_tp is None and pins_for_role:
                    requested_tp = sorted({p["tp"] for p in pins_for_role})
                if requested_tp is None:
                    tp_bounds = ss.parallel_independent_log_ranges_by_mode.get(mode, {}).get(prefix + "tp")
            domain = _afd_pool_domain(
                ss,
                role,
                systems,
                paths,
                AFDSearchConfig(
                    total_gpus=ss.gpu_budget,
                    gpus_per_node=facts.gpus_per_node,
                    f_gpus_per_node=facts_cache[(systems[1], tuple(paths or ()))].gpus_per_node,
                    is_moe=facts.is_moe,
                    num_experts=facts.num_experts,
                    batch_size_per_a_replica_candidates=tuple(_choices(afd["a_batch_size"], default=[])),
                    f_moe_ep_size_candidates=tuple(_choices(afd.get("f_moe_ep_size"), default=[])),
                    microbatch_candidates=tuple(_choices(afd["num_microbatches"], default=[2, 3, 4])),
                    pipeline_layout=afd["pipeline_layout"],
                    comm_overhead_factor=afd["comm_overhead_factor"],
                    routing_location=afd["routing_location"],
                    max_af_ratio=afd["max_af_ratio"],
                    max_candidates=ss.max_topology_candidates,
                    min_gpu_budget=ss.min_gpu_budget if mode == "agg" else None,
                ),
                # AFDSearchConfig checks divisibility on construction. A
                # hardware-only first root need not match the measured node.
                requested_tp=tuple(
                    requested_tp if isinstance(requested_tp, list) else _choices(requested_tp, default=[])
                ),
                tp_bounds=tp_bounds,
                attention_heads=attention_heads,
            )
            choices = {
                name: frozenset(values) if values is not None else None
                for name, values in ss.parallel_independent_by_mode.get(mode, {}).items()
            }
            bounds = ss.parallel_independent_log_ranges_by_mode.get(mode, {})
            prefix = "" if mode == "agg" else f"{role}_"
            pins = ss.parallel_custom_configs_by_mode.get(mode, {}).get(legacy_role, [])
            public_parallel = ss.afd_roles[role].get("parallelism") or {}

            def leaves_for(topology):
                return {
                    "tp": topology.a_tp_size,
                    "pp": 1,
                    "attention_dp": topology.a_replica_count,
                    "moe_tp": topology.f_moe_tp_size,
                    "moe_ep": topology.f_moe_ep_size,
                    "replicas": 1,
                }

            public_names = {
                "attention_data": "attention_dp",
                "replicas": "replicas",
                "pipeline": "pp",
                "moe_tensor": "moe_tp",
            }
            public_choices = {
                leaf: public_parallel[name]
                if isinstance(public_parallel[name], dict) and "range" in public_parallel[name]
                else frozenset(_choices(public_parallel[name], default=[]))
                for name, leaf in public_names.items()
                if public_parallel.get(name) is not None
            }

            def matches(topology):
                leaves = leaves_for(topology)
                if any(not matches_integer_domain(leaves[k], allowed) for k, allowed in public_choices.items()):
                    return False
                return all(
                    bounds[prefix + k][0] <= v <= bounds[prefix + k][1]
                    if prefix + k in bounds
                    else choices.get(prefix + k) is None or v in choices[prefix + k]
                    for k, v in leaves.items()
                )

            constrained = public_choices or any(k.startswith(prefix) for k in choices.keys() | bounds.keys())
            selected = [t for t in domain.candidates if matches(t)] if constrained else domain.candidates
            if pins:
                names = ("tp", "pp", "attention_dp", "moe_tp", "moe_ep", "replicas")
                pinned_keys = {tuple(p.get(k, 1) for k in names) for p in pins}
                keyed = [(t, tuple(leaves_for(t).values())) for t in selected]
                if pinned_keys - {key for _, key in keyed}:
                    raise NoViableParallelConfig(f"{role} pinned AFD parallel shape is infeasible")
                selected = [t for t, key in keyed if key in pinned_keys]
            if not selected:
                raise NoViableParallelConfig(f"{role} AFD topology conflicts with the parallel constraints")
            domains[role] = tuple(replace(t, a_system=systems[0], f_system=systems[1]) for t in selected)
            provenance[role] = dict(domain.provenance)
        else:
            entries = ss.parallel_custom_configs_by_mode.get(mode, {}).get(legacy_role, [])
            pinned = [_replica_from_dict(entry) for entry in entries] if entries else None
            domain = _ordinary_afd_configs(ss, legacy_role, backend, max_seq_len, pinned, fixed_capacity_resolver)
            if pinned:
                pinned_set = set(pinned)
                domain = [c for c in domain if c in pinned_set]
            choices = ss.parallel_independent_by_mode.get(mode, {})
            bounds = ss.parallel_independent_log_ranges_by_mode.get(mode, {})
            prefix = "" if mode == "agg" else f"{role}_"
            domains[role] = tuple(
                c
                for c in domain
                if all(
                    bounds[name][0] <= value <= bounds[name][1]
                    if name in bounds
                    else choices.get(name) is None or value in choices[name]
                    for name, value in ((prefix + k, v) for k, v in _parallel_leaf_values(c).items())
                )
            )
            if pinned and set(pinned) - set(domains[role]):
                raise NoViableParallelConfig(f"{role} pinned shape is infeasible")
    support = {}

    def add(candidate):
        if _runner_supports_parallel_config(runner_capabilities, mode, candidate):
            support[candidate] = frozenset({backend})
            if len(support) > ss.max_topology_candidates:
                raise AFDInfeasible(
                    AFDReasonCategory.CANDIDATE_LIMIT,
                    f"combined topology domain exceeds max_topology_candidates={ss.max_topology_candidates}",
                )

    if mode == "agg":
        for candidate in domains["aggregated"]:
            add(candidate)
    else:
        buckets = {}
        for index, candidate in enumerate(domains["decode"]):
            buckets.setdefault(candidate.total_gpus, []).append(index)
        gpu_counts = sorted(buckets)
        for prefill in domains["prefill"]:
            start = bisect_left(gpu_counts, max(0, (ss.min_gpu_budget or 0) - prefill.total_gpus))
            stop = bisect_right(gpu_counts, ss.gpu_budget - prefill.total_gpus)
            # Merge original domain ordinals to preserve stable P-major / D-minor ordering.
            for index in merge(*(buckets[g] for g in gpu_counts[start:stop])):
                add(DisaggParallelConfig(prefill=prefill, decode=domains["decode"][index]))
    if mode == "disagg":
        # A memory-only companion borrows the selected A/F release. Resolve
        # the active pair before an impossible branch consumes the trial budget.
        deferred_roles = [
            role
            for role in ("prefill", "decode")
            if role not in ss.afd_roles
            and (getattr(ss, f"{role}_timing_model") or {}).get("type") in ("fixed", "polynomial")
            and _defer_capacity_to_ordinary_peer(ss, role, backend)
        ]
        if deferred_roles:
            from .forward_pass_estimator import ForwardPassEstimatorResolver, UnreadyAFDPool
            from .sample import unroll_sample

            resolver = ForwardPassEstimatorResolver(ss)
            selection = {name: values[0] for name, values in branch_knob_choices(ss, mode).items() if values}
            selection.update(deployment_mode=mode, backend=backend)
            fits = {}
            releases = {}
            selected_spaces = {}
            for candidate in tuple(support):
                pool = candidate.prefill if "prefill" in ss.afd_roles else candidate.decode
                if pool not in releases:
                    sample = unroll_sample(search_space=ss, selection=selection, parallel_config=candidate)
                    try:
                        releases[pool] = resolver.resolve_afd_version(sample, {})
                    except UnreadyAFDPool:
                        releases[pool] = None
                version = releases[pool]
                if version is None:
                    # Missing timing does not prove insufficient capacity.
                    continue
                if version not in selected_spaces:
                    selected_spaces[version] = _selected_capacity_space(ss, {}, version, backend=backend)
                selected = selected_spaces[version]
                for role in deferred_roles:
                    ordinary = getattr(candidate, role)
                    key = (role, ordinary, version)
                    if key not in fits:
                        try:
                            fits[key] = bool(
                                _ordinary_afd_configs(
                                    selected, role, backend, max_seq_len, [ordinary], fixed_capacity_resolver
                                )
                            )
                        except NoViableParallelConfig:
                            fits[key] = False
                    if not fits[key]:
                        del support[candidate]
                        break
    if not support:
        raise NoViableParallelConfig("no viable AFD role composition within GPU budget")
    knobs = branch_knob_choices(ss, mode)
    afd_integer_ranges = {}
    for role in roles:
        if role not in ss.afd_roles:
            continue
        legacy = "agg" if role == "aggregated" else role
        scheduler = ss.afd_roles[role].get("scheduler") or {}
        for setting, suffix in (("max_sequences", "max_num_seqs"), ("max_batched_tokens", "max_num_batched_tokens")):
            if scheduler.get(setting) is not None:
                name = f"{legacy}_{suffix}"
                values, bounds = _integer_domain(scheduler[setting], default=[])
                knobs[name] = values
                if bounds is not None:
                    afd_integer_ranges[name] = tuple(bounds)
    knobs["backend"] = [backend]
    if config.workload.load_choices is not None:
        knobs["traffic_load"] = list(config.workload.load_choices)
    ordinary_roles = {"agg" if role == "aggregated" else role for role in roles if role not in ss.afd_roles}
    # Continuous domains are stored separately from discrete knob choices.
    floats = {k: tuple(v) for k, v in ss.engine_float_ranges.items() if k.split("_", 1)[0] in ordinary_roles}
    integers = {k: tuple(v) for k, v in ss.engine_integer_log_ranges.items() if k in knobs} | afd_integer_ranges
    for name in integers:
        knobs.pop(name, None)
    if config.workload.load_range is not None:
        floats["traffic_load"] = tuple(config.workload.load_range)
    return BranchSpace(
        deployment_mode=mode,
        parallel_configs=tuple(support),
        supported_backends=support,
        knob_choices=knobs,
        gpu_budget=ss.gpu_budget,
        flat_parallel_choices=True,
        float_ranges=floats,
        integer_ranges=integers,
        log_float_ranges=frozenset(k for k in ss.engine_log_ranges if k in floats)
        | (frozenset({"traffic_load"}) if config.workload.load_log_scale and "traffic_load" in floats else frozenset()),
        log_integer_ranges=frozenset(integers),
        log_discrete_choices=frozenset(k for k in ss.engine_log_discrete if k in knobs),
        domain_provenance={"roles": provenance, "candidate_count": len(support), "complete": True},
    )


def enumerate_branches(
    config: SmartSearchConfig,
    *,
    max_seq_len: int | None = None,
    runner_capabilities: RunnerCapabilities | None = None,
    fixed_capacity_resolver: FixedCapacityResolver | None = None,
) -> list[BranchSpace]:
    """One :class:`BranchSpace` per ``deployment_mode``. Within each, ``backend`` is a
    searched knob: the parallel-config domain is the **union** of every configured
    backend's KV-feasible configs, tagged with which backends support each.

    A backend with no perf DB / no viable config for a mode is dropped (skipped). A mode
    for which *no* backend is viable is skipped with a warning (so a viable mode still
    runs); only if **no** mode is viable does it raise :class:`NoViableParallelConfig`. A
    *pinned* config that is legal for no backend is a hard error (fail fast — the pin is
    wrong). Each P/D role uses its role-specific context length, then ``max_seq_len``,
    then the shared search-space context length. If all three are absent, the selected
    profile or model supplies its maximum context length.
    """
    ss = config.search_space
    shared_context = max_seq_len if max_seq_len is not None else ss.context_length
    branches: list[BranchSpace] = []
    skipped: list[str] = []  # modes dropped because no backend was viable
    skip_warnings: list[str] = []
    deployment_modes = tuple(dict.fromkeys(ss.deployment_mode))
    unique_backends = tuple(dict.fromkeys(ss.backend))
    runner_incompatibilities = {
        mode: tuple(
            backend
            for backend in unique_backends
            if runner_capabilities is not None and not runner_capabilities.supports_backend_topology(backend, mode)
        )
        for mode in deployment_modes
    }
    all_runner_incompatible = runner_capabilities is not None and all(
        runner_incompatibilities[mode] == unique_backends for mode in deployment_modes
    )
    runner_incompatibility_details = "; ".join(
        f"deployment_mode={mode!r}: runner-incompatible backends={list(backends)}"
        for mode, backends in runner_incompatibilities.items()
        if backends
    )
    for deployment_mode in deployment_modes:
        try:
            ss = config.search_space.for_deployment_mode(deployment_mode)
        except ExternalSnapshotVersionConflict as exc:
            space = config.search_space
            if (
                len(deployment_modes) == 1
                or space.backend_version
                or space.parallel_configs_by_mode.get(deployment_mode, space.parallel_configs)
                or any(space.parallel_custom_configs_by_mode.get(deployment_mode, {}).values())
            ):
                raise
            skipped.append(deployment_mode)
            skip_warnings.append(f"smart-sweep: deployment_mode={deployment_mode!r} skipped — {exc}")
            continue
        active = ("aggregated",) if deployment_mode == "agg" else ("prefill", "decode")
        if any(role in ss.afd_roles for role in active):
            try:
                branch = _afd_roles_branch(
                    config, deployment_mode, max_seq_len, runner_capabilities, fixed_capacity_resolver
                )
            except (AFDInfeasible, NoPerfDatabase, NoViableParallelConfig) as exc:
                # Natural infeasibility may leave another mode viable. Keep
                # configuration/pin errors fatal and preserve the diagnostic
                # when there is no alternative mode to search.
                if (
                    len(deployment_modes) == 1
                    or isinstance(exc, RunnerIncompatibleError)
                    or any(ss.parallel_custom_configs_by_mode.get(deployment_mode, {}).values())
                    or (
                        isinstance(exc, AFDInfeasible)
                        and exc.category not in {AFDReasonCategory.GPU_BUDGET, AFDReasonCategory.NO_FEASIBLE_TOPOLOGY}
                    )
                ):
                    raise
                skipped.append(deployment_mode)
                skip_warnings.append(f"smart-sweep: deployment_mode={deployment_mode!r} skipped — {exc}")
                continue
            branches.append(branch)
            continue
        # Pinned configs (if any) are parsed once, then validated per backend; otherwise
        # each backend contributes its full enumerated menu.
        raw_pinned = ss.parallel_configs_by_mode.get(deployment_mode, ss.parallel_configs)
        pinned = [_parse_parallel_entry(e, deployment_mode) for e in raw_pinned] if raw_pinned else None
        if pinned is not None and deployment_mode == "disagg" and deployment_mode in ss.flat_parallel_modes:
            # Disaggregated recommend presets are authored per role and lowered as
            # their Cartesian product; filter out cross-role pairs outside the GPU
            # budget and fail only when no pair fits.
            in_max_budget = [c for c in pinned if c.total_gpus <= ss.gpu_budget]
            if not in_max_budget:
                candidate = min(pinned, key=lambda c: c.total_gpus)
                raise NoViableParallelConfig(
                    f"pinned parallel config {candidate}: used_gpus={candidate.total_gpus} exceeds "
                    f"gpu_budget={ss.gpu_budget} (optimization.constraints.max_candidate_gpus in recommend); "
                    "remove this preset or increase the GPU budget"
                )
            if ss.min_gpu_budget is not None:
                in_budget = [c for c in in_max_budget if c.total_gpus >= ss.min_gpu_budget]
                if not in_budget:
                    candidate = max(in_max_budget, key=lambda c: c.total_gpus)
                    raise NoViableParallelConfig(
                        f"pinned parallel config {candidate}: used_gpus={candidate.total_gpus} is below "
                        f"min_gpu_budget={ss.min_gpu_budget} "
                        "(optimization.constraints.min_candidate_gpus in recommend); "
                        "adjust this preset or lower min_candidate_gpus"
                    )
                pinned = in_budget
            else:
                pinned = in_max_budget
        else:
            for candidate in pinned or ():
                if candidate.total_gpus > ss.gpu_budget:
                    raise NoViableParallelConfig(
                        f"pinned parallel config {candidate}: used_gpus={candidate.total_gpus} exceeds "
                        f"gpu_budget={ss.gpu_budget} (optimization.constraints.max_candidate_gpus in recommend); "
                        "remove this preset or increase the GPU budget"
                    )
        raw_custom = ss.parallel_custom_configs_by_mode.get(deployment_mode, {})
        custom_by_role = {
            role: tuple(_replica_from_dict(entry) for entry in entries) for role, entries in raw_custom.items()
        }
        try:
            profile_configs = _fpm_parallel_configs(ss, deployment_mode) if ss.fpm_profile is not None else None
        except NoViableParallelConfig as exc:
            # No prefill deployment of the profile can hand off to a decode deployment.
            if len(deployment_modes) == 1 or pinned is not None or custom_by_role:
                raise NoViableParallelConfig(f"deployment_mode={deployment_mode!r}: {exc}") from exc
            skip_warnings.append(f"smart-sweep: deployment_mode={deployment_mode!r} skipped — {exc}")
            skipped.append(deployment_mode)
            continue
        candidate_configs = profile_configs if profile_configs is not None else pinned
        try:
            scheduler_domains = _fpm_scheduler_domains(ss, deployment_mode, candidate_configs, shared_context)
        except NoViableParallelConfig as error:
            if len(deployment_modes) == 1 or pinned is not None or custom_by_role:
                raise
            skip_warnings.append(f"smart-sweep: deployment_mode={deployment_mode!r} skipped — {error}")
            skipped.append(deployment_mode)
            continue

        def matches_custom(config: _ParallelConfig) -> bool:
            return all(_parallel_role(config, role) in choices for role, choices in custom_by_role.items())

        support: dict[_ParallelConfig, set[str]] = {}
        runner_incompatible = list(runner_incompatibilities[deployment_mode])
        for backend in unique_backends:
            if runner_capabilities is not None and not runner_capabilities.supports_backend_topology(
                backend, deployment_mode
            ):
                continue
            legal = []
            for domain, topologies, _ in scheduler_domains:
                try:
                    legal.extend(
                        _legal_parallel_configs(
                            domain, deployment_mode, backend, shared_context, topologies, fixed_capacity_resolver
                        )
                    )
                except (NoPerfDatabase, NoViableParallelConfig):
                    continue
            legal = [
                cfg for cfg in legal if _runner_supports_parallel_config(runner_capabilities, deployment_mode, cfg)
            ]
            if custom_by_role:
                legal = [cfg for cfg in legal if matches_custom(cfg)]
            legal = [
                cfg
                for cfg in legal
                if matches_parallel_domains(
                    cfg,
                    ss.parallel_independent_by_mode.get(deployment_mode, {}),
                    ss.parallel_independent_log_ranges_by_mode.get(deployment_mode, {}),
                )
            ]
            legal_set = set(legal)
            for cfg in candidate_configs if candidate_configs is not None else legal:
                if cfg in legal_set:
                    support.setdefault(cfg, set()).add(backend)

        if not support:
            if custom_by_role and pinned is None and deployment_mode == "disagg" and ss.fpm_profile is None:
                # Preserve each mixed role's authored or automatic domain. A declared
                # FPM profile has a separate topology domain and is not probed here.
                over_budget = []
                automatic_refusals = []
                for backend in unique_backends:
                    if backend in runner_incompatible:
                        continue
                    try:
                        candidates = _mixed_budget_candidates(ss, backend, custom_by_role)
                        if not candidates:
                            continue
                        # Keep each preset's automatic menu together, preserving
                        # shape-refusal diagnostics and sharing its KV sizing.
                        # Groups enter in minimum-GPU order so a wider preset
                        # cannot hide a smaller feasible budget witness.
                        by_preset = {}
                        for candidate in sorted(candidates, key=lambda c: c.total_gpus):
                            key = tuple(getattr(candidate, role) for role in custom_by_role)
                            by_preset.setdefault(key, []).append(candidate)
                        best = None
                        # Only the GPU budget/replica count changes between
                        # groups. Keep raw outcomes per role for this backend;
                        # every group still evaluates its own refusal policy.
                        shape_estimates_by_role = {}
                        for group in by_preset.values():
                            # Validate ties so authored refusals do not depend on preset order.
                            if best is not None and group[0].total_gpus > best.total_gpus:
                                break
                            probe_space = ss.model_copy(update={"gpu_budget": group[-1].total_gpus})
                            try:
                                legal = _legal_parallel_configs(
                                    probe_space,
                                    deployment_mode,
                                    backend,
                                    shared_context,
                                    group,
                                    fixed_capacity_resolver,
                                    automatic_refusals=automatic_refusals,
                                    shape_estimates_by_role=shape_estimates_by_role,
                                )
                            except NoViableParallelConfig:
                                continue
                            legal = [
                                cfg
                                for cfg in legal
                                if _runner_supports_parallel_config(runner_capabilities, deployment_mode, cfg)
                            ]
                            # On a tie the earlier witness stays, so the error names
                            # the pair it named before ties were validated.
                            best = min(
                                ([best] if best is not None else []) + legal, key=lambda c: c.total_gpus, default=None
                            )
                        legal = [best] if best is not None else []
                    except (NoPerfDatabase, NoViableParallelConfig):
                        continue
                    over_budget.extend(
                        cfg
                        for cfg in legal
                        if cfg.total_gpus > ss.gpu_budget
                        and matches_custom(cfg)
                        and matches_parallel_domains(
                            cfg,
                            ss.parallel_independent_by_mode.get(deployment_mode, {}),
                            ss.parallel_independent_log_ranges_by_mode.get(deployment_mode, {}),
                        )
                        and _runner_supports_parallel_config(runner_capabilities, deployment_mode, cfg)
                    )
                if over_budget:
                    candidate = min(over_budget, key=lambda cfg: cfg.total_gpus)
                    raise NoViableParallelConfig(
                        f"mixed preset/independent parallel config {candidate}: used_gpus={candidate.total_gpus} "
                        f"exceeds gpu_budget={ss.gpu_budget} "
                        "(optimization.constraints.max_candidate_gpus in recommend); "
                        "remove this preset or increase the GPU budget"
                    )
                if automatic_refusals:
                    raise automatic_refusals[0]
            if (pinned is not None or custom_by_role) and all_runner_incompatible:
                raise RunnerIncompatibleError(
                    "no configured backend/topology is supported by the Replay runner; "
                    f"{runner_incompatibility_details}"
                )
            if pinned is not None or custom_by_role:
                # an explicit pin that no backend can run is a user error -> fail fast
                raise NoViableParallelConfig(
                    f"deployment_mode={deployment_mode!r}: no configured backend can run the pinned "
                    f"parallel_configs (illegal shape, replay-incompatible backend, or no perf DB)"
                    + (f"; runner-incompatible backends={runner_incompatible}" if runner_incompatible else "")
                )
            # natural infeasibility for this mode -> skip it, keep any viable modes
            skip_warnings.append(
                f"smart-sweep: deployment_mode={deployment_mode!r} skipped — no configured backend "
                f"has a viable parallel config within gpu_budget={ss.gpu_budget}"
                + (f"; runner-incompatible backends={runner_incompatible}" if runner_incompatible else "")
            )
            skipped.append(deployment_mode)
            continue
        if pinned is not None:
            illegal = [c for c in pinned if c not in support]
            if illegal:
                raise NoViableParallelConfig(
                    f"pinned parallel_configs are legal/KV-feasible for no configured backend: {illegal}"
                    + (
                        f"; deployment_mode={deployment_mode!r}: runner-incompatible backends={runner_incompatible}"
                        if runner_incompatible
                        else ""
                    )
                )

        knob_choices = branch_knob_choices(ss, deployment_mode)
        viable_backends = set().union(*support.values())
        knob_choices["backend"] = [backend for backend in dict.fromkeys(ss.backend) if backend in viable_backends]
        float_ranges: dict[str, tuple[float, float]] = {}
        kv_load_range = config.workload.kv_load_ratio_range
        generic_kv_load = config.workload.load_search_field == "kv_load_ratio"
        if kv_load_range is not None and not generic_kv_load:
            float_ranges["kv_load_ratio"] = kv_load_range
        elif config.workload.kv_load_ratio is not None and not generic_kv_load:
            # A scalar KV load is pinned for both scalar and Pareto goals. Keep it in
            # the constant path so every decoded selection carries the requested ratio.
            knob_choices["kv_load_ratio"] = [float(config.workload.kv_load_ratio)]
        log_float_ranges: set[str] = set()
        integer_ranges: dict[str, tuple[int, int] | IntegerRangeUnion] = {}
        log_integer_ranges: set[str] = set()
        log_discrete_choices = {name for name in ss.engine_log_discrete if name in knob_choices}
        active_roles = {"agg"} if deployment_mode == "agg" else {"prefill", "decode"}
        for name, bounds in ss.engine_float_ranges.items():
            if name.split("_", 1)[0] not in active_roles:
                continue
            float_ranges[name] = (float(bounds[0]), float(bounds[1]))
            if name in ss.engine_log_ranges:
                log_float_ranges.add(name)
        by_topology = [
            (tuple(c for c in topologies if c in support), allowed)
            for _, topologies, allowed in scheduler_domains
            if topologies and any(c in support for c in topologies)
        ]
        supported_domains = [allowed for _, allowed in by_topology]
        for name, choices in knob_choices.items():
            if (
                supported_domains
                and all(name in domain for domain in supported_domains)
                and name not in ss.engine_integer_log_ranges
            ):
                knob_choices[name] = [n for n in choices if any(n in domain[name] for domain in supported_domains)]
        for name in tuple(float_ranges):
            if supported_domains and all(name in domain for domain in supported_domains):
                knob_choices[name] = sorted({value for domain in supported_domains for value in domain[name]})
                float_ranges.pop(name)
                log_float_ranges.discard(name)
        for name, bounds in ss.engine_integer_log_ranges.items():
            if name.split("_", 1)[0] not in active_roles:
                continue
            knob_choices.pop(name, None)
            sampled = [domain[name] for domain in supported_domains if name in domain]
            if sampled and all(len(values) == 1 for values in sampled):
                knob_choices[name] = sorted({values[0] for values in sampled})
                log_discrete_choices.add(name)
            else:
                integer_ranges[name] = _union_scheduler_ranges(sampled) if sampled else (int(bounds[0]), int(bounds[1]))
                log_integer_ranges.add(name)
        if config.workload.load_choices is not None:
            knob_choices["traffic_load"] = list(config.workload.load_choices)
        elif config.workload.load_range is not None:
            float_ranges["traffic_load"] = (
                float(config.workload.load_range[0]),
                float(config.workload.load_range[1]),
            )
            if config.workload.load_log_scale:
                log_float_ranges.add("traffic_load")
        interval_choices = {}
        if deployment_mode == "agg" and ss.agg_prefill_intervals is not None:
            for backend, field_name in PREFILL_INTERVAL_FIELDS.items():
                domain = getattr(ss.agg_prefill_intervals, field_name)
                if domain is not None and any(cfg.shape.dp > 1 and backend in bs for cfg, bs in support.items()):
                    interval_choices[field_name] = [domain] if isinstance(domain, int) else domain.choices
        branches.append(
            # Omitted ranges are derived from the legal pool; requested leaf
            # domains have already been intersected with joint feasibility.
            BranchSpace(
                deployment_mode=deployment_mode,
                parallel_configs=tuple(support),
                supported_backends={cfg: frozenset(bs) for cfg, bs in support.items()},
                knob_choices=knob_choices,
                gpu_budget=ss.gpu_budget,
                float_ranges=float_ranges,
                integer_ranges=integer_ranges,
                log_float_ranges=frozenset(log_float_ranges),
                log_integer_ranges=frozenset(log_integer_ranges),
                log_discrete_choices=frozenset(log_discrete_choices),
                scheduler_domains=tuple(by_topology) if len(by_topology) > 1 else (),
                flat_parallel_choices=deployment_mode in ss.flat_parallel_modes,
                parallel_independent_choices={
                    name: tuple(
                        sorted(
                            set(values)
                            if values is not None
                            else {_parallel_leaf_values(config)[name] for config in support}
                        )
                    )
                    for name, values in ss.parallel_independent_by_mode.get(deployment_mode, {}).items()
                },
                parallel_independent_log_ranges={
                    name: (int(bounds[0]), int(bounds[1]))
                    for name, bounds in ss.parallel_independent_log_ranges_by_mode.get(deployment_mode, {}).items()
                },
                parallel_custom_choices=custom_by_role,
                prefill_interval_choices=interval_choices,
            )
        )

    if not branches:
        if skipped and all_runner_incompatible:
            raise RunnerIncompatibleError(
                f"no configured backend/topology is supported by the Replay runner; {runner_incompatibility_details}"
            )
        raise NoViableParallelConfig(
            f"no deployment_mode has a viable parallel config (skipped {skipped}); check "
            f"backends / model / hardware / gpu_budget={ss.gpu_budget}"
            + (f"; {runner_incompatibility_details}" if runner_incompatibility_details else "")
            + "".join(f"\n{message}" for message in skip_warnings)
        )
    for message in skip_warnings:
        warnings.warn(message, stacklevel=2)
    return branches
