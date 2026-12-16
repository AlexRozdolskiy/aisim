# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create ordinary prediction/recommendation inputs without resolving a model."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from enum import IntEnum, auto
from importlib.resources import files
from importlib.util import find_spec, module_from_spec
from itertools import product
from pathlib import Path
from typing import Any

import yaml

from aisim.config import CorePredictionConfig, CoreRecommendationConfig
from aisim.config.engine import (
    GROUPED_PREFIX_CACHING_VERSIONS,
    GroupedPrefixGeometryError,
    grouped_prefix_caching_requirements,
)

from .config_profile import _cache_group_shapes, linear_block_size, linear_runtime_resources
from .fpm import fpm_cli_args
from .schema import EXTERNAL_SYSTEM_COLLECTION, SupportRequest

_LOCK_NAME = ".support.lock"
# The collection plan of this architecture freezes a point list that the planner generates. Planning must not import
# the collector, so the name repeats collector.fpm_forward.glm53flash_points.GLM_ARCHITECTURE, and a test compares them.
_GLM_ARCHITECTURE = "Glm5NextForConditionalGeneration"
# Mirror collector.fpm_forward.runtime.fpm_memory_observer.MEMORY_SUPPORTED_VERSIONS, the keys of SOURCE_MANIFESTS
# and audited_release; onboard init must not import the observer. A test keeps the copies equal.
MEMORY_OBSERVATION_VERSIONS = ("0.27.0", "0.32.0", "0.33.0")
SOURCE_MANIFEST_RELEASES = ("0.32.0", "0.33.0")


class _PlannerVersion(IntEnum):
    """The successive planner changes that altered a plan's files or a grouped plan's cache bound."""

    BEFORE_CLI_RENAME = auto()
    BEFORE_GROUPED_PREFIX_CACHING = auto()
    BEFORE_STATE_STARTUP_BOUND = auto()
    BEFORE_WINDOW_STARTUP_BOUND = auto()
    BEFORE_CONVOLUTION_PREFIX_CACHING = auto()
    BEFORE_COLD_REASON = auto()
    BEFORE_NATIVE_GEOMETRY_CHECK = auto()
    BEFORE_OFFLINE_HARDWARE = auto()
    BEFORE_CAMPAIGN_HARDWARE = auto()
    # The planners up to this one wrote the estimator under engine and timing, not under engine.ais_perf_model.
    BEFORE_AIS_PERF_MODEL = auto()
    # This planner with the grouped prefix caching releases of every planner before it (see _plan_documents). It
    # verifies a plan that this planner saved cold after a later release models one more vLLM release.
    BEFORE_NEWER_GROUPED_RELEASES = auto()
    CURRENT = auto()


class _PoolRefusal(ValueError):
    """The planner's refusal of a cache pool that cannot hold one full-context request."""


class _MissingLegacyHardware(ValueError):
    """The original SDK hardware source is unavailable for historical verification."""


def _pool_refusal(exc: ValueError) -> bool:
    # Native sizing may refuse the budget before the planner can compare its
    # token capacity, including an observed allocation exceeding that budget.
    # Other validation errors must not trigger compatibility retries.
    return (
        isinstance(exc, _PoolRefusal)
        or str(exc).startswith("no KV budget:")
        or str(exc) == "invalid engine config: no KV budget after non-KV resources and CUDA graphs"
        or str(exc)
        == "invalid engine config: GPU memory budget is smaller than the recorded runtime KV cache allocation"
    )


def _legacy_hardware_path(request: SupportRequest) -> Path:
    """Locate the hardware used by the pre-offline planner, without composing op data."""
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk.perf_database import explicit_systems_paths

    roots = explicit_systems_paths()
    roots = [str(PACKAGED_SYSTEMS_DIR)] if roots is None else roots
    for directory in roots:
        path = Path(directory) / f"{request.identity.gpu}.yaml"
        if path.is_file():
            return path.resolve()
    raise _MissingLegacyHardware(f"legacy plan hardware specification for {request.identity.gpu!r} is missing")


def audited_memory_release(version: str | None) -> str | None:
    """Return the audited release whose source a version stands for, or None."""
    if not isinstance(version, str):
        return None
    if version in MEMORY_OBSERVATION_VERSIONS:
        return version
    if not re.fullmatch(r"\d+(?:\.\d+){2,}", version, re.ASCII):
        return None
    line = version.split(".")[:2]
    candidates = [
        release
        for release in MEMORY_OBSERVATION_VERSIONS
        if release in SOURCE_MANIFEST_RELEASES and release.split(".")[:2] == line
    ]
    return max(candidates, key=lambda release: tuple(int(part) for part in release.split(".")), default=None)


def request_id(request: SupportRequest) -> str:
    """Identify reusable collection inputs, independent of evaluation traffic."""

    collection = request.model_dump(mode="json", exclude_none=True)
    collection.pop("workload")
    for key in ("objective", "seed"):
        collection["search"].pop(key)
    payload = json.dumps(collection, sort_keys=True, separators=(",", ":"))
    return "onboarding-" + hashlib.sha256(payload.encode()).hexdigest()


def validation_id(request: SupportRequest) -> str:
    """Bind generated validation examples to the complete saved request."""
    payload = json.dumps(request.model_dump(mode="json", exclude_none=True), sort_keys=True, separators=(",", ":"))
    return "validation-" + hashlib.sha256(payload.encode()).hexdigest()


def _profile_provenance(request: SupportRequest) -> dict[str, Any]:
    """The profile provenance as a JSON object; empty when it is not one, such as a free-text provenance."""
    try:
        provenance = json.loads(request.fpm_profile.provenance)
    except ValueError:
        return {}
    return provenance if isinstance(provenance, dict) else {}


def _probe_observed_resources(request: SupportRequest) -> dict[str, Any] | None:
    """The observed resources of the request's runtime probe evidence; None when the request has no such evidence.

    A finalized request keeps the evidence in its finalization manifest, and planning cannot verify it against the
    source collection. So the evidence must agree with the profile, as finalization wrote them: its cache groups are
    the measured_cache_groups of the profile provenance, and their linear layout has the profile's
    kv_bytes_per_token. Evidence without observed cache groups is invalid provenance. A hand-edited request that
    breaks either rule fails with a ValueError.

    Only a linear profile from the runtime probe records measured_cache_groups in its profile provenance, and its
    request keeps the probe evidence: in the runtime memory provenance of a draft, or in the finalization manifest.
    A request without probe evidence whose profile provenance records measured_cache_groups is therefore invalid
    provenance, and it also fails with a ValueError. Otherwise replay would use a default block size instead of the
    measured one.
    """
    from .finalization import finalization_manifest
    from .runtime import runtime_probe_manifest

    probe = runtime_probe_manifest(request)
    finalized = probe is None
    if finalized:
        manifest = finalization_manifest(request)
        if manifest is None or "runtime_probe" not in manifest:
            if "measured_cache_groups" in _profile_provenance(request):
                raise ValueError(
                    "the profile provenance records measured_cache_groups, but the request has no runtime probe "
                    "evidence"
                )
            return None
        probe = manifest["runtime_probe"]
    observed = probe.get("observed_resources") if isinstance(probe, dict) else None
    groups = observed.get("cache_groups") if isinstance(observed, dict) else None
    if not isinstance(groups, list) or not groups:
        raise ValueError(
            "invalid onboarding runtime probe provenance: "
            "the probe evidence has no observed_resources with cache_groups"
        )
    if finalized:
        differs = "finalized runtime probe provenance differs from the profile: its observed cache_groups "
        measured = _profile_provenance(request).get("measured_cache_groups")
        if not isinstance(measured, list) or _cache_group_shapes(groups) != _cache_group_shapes(measured):
            raise ValueError(differs + "differ from measured_cache_groups in the profile provenance")
        linear = linear_runtime_resources(observed)
        if linear is None:
            raise ValueError(differs + "have no linear layout, and the profile is linear")
        expected = request.profile_deployment().resources.kv_bytes_per_token
        if linear["kv_bytes_per_token"] != expected:
            raise ValueError(
                differs + f"give kv_bytes_per_token={linear['kv_bytes_per_token']}, and the profile has "
                f"kv_bytes_per_token={expected}"
            )
    return observed


def _configs(
    request: SupportRequest,
    root: Path,
    *,
    grouped_cold: bool = False,
    restore_unchecked_geometry: bool = False,
    old_estimator_fields: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, int]], str | None]:
    """Return the pilot prediction (or the role document), the pilot recommendations, the presets and the cold reason.

    The documents state the estimator as one ``engine.ais_perf_model`` entry for the worker type of the request.
    ``old_estimator_fields`` gives the documents of an earlier planner, which wrote the same settings under
    ``engine`` and under the worker's ``timing``.
    """
    historical_warm = False
    preset = request.parallelism()
    workload = request.workload
    common = {
        "traffic": {
            "source": {
                "type": "synthetic",
                "input_tokens": workload.input_tokens,
                "output_tokens": workload.output_tokens,
            },
            "load": {"type": "concurrency", "concurrency": workload.concurrency},
            "stop": {"requests": workload.request_count},
        },
        "evaluation": {"sla": {"ttft_ms": workload.slo.ttft_ms, "itl_ms": workload.slo.tpot_ms}},
    }
    engine = {
        "mode": "aggregated",
        "model": request.identity.model,
        "hardware": request.identity.gpu,
        "backend": request.identity.framework,
        "backend_version": request.identity.framework_version,
        **({"systems_paths": [str(root / "systems")]} if old_estimator_fields else {}),
        "context_length": request.search.context_length,
    }
    # The estimator settings, in the order of the keys of an entry.
    estimator: dict[str, Any] = {"estimation_mode": "fpm_interpolation", "fallback_policy": "deny"}
    # Recommendation otherwise expands scheduler defaults into extra domains.
    worker = {
        "scheduler": request.scheduler_limits(),
        "timing": {"type": "default", **(estimator if old_estimator_fields else {})},
    }
    if request.collection.gpu_memory_utilization is not None:
        worker["kv_cache"] = {"capacity": {"memory_fraction": request.collection.gpu_memory_utilization}}
    reason = None
    if request.fpm_profile is not None:
        estimator["estimator_config"] = {"fpm_interpolation": {"method": "direct"}}
        if old_estimator_fields:
            engine["fpm_profile"] = request.fpm_profile.model_dump(mode="json")
            worker["timing"]["estimator_config"] = estimator["estimator_config"]
        deployment = request.profile_deployment()
        resources = deployment.resources
        if resources.cache_layout == "grouped":
            # Replay reuses prefixes only when the deployment passes the grouped prefix-caching requirements that the
            # prediction checks. Replay takes the grouped rules from the label, so the vLLM version of the evidence
            # must also be the label. Otherwise the plan keeps the cold replay and records why.
            if not grouped_cold:
                try:
                    reason = _grouped_cold_reason(
                        request,
                        deployment,
                        worker["scheduler"]["max_batched_tokens"],
                        raise_geometry_error=restore_unchecked_geometry,
                    )
                except GroupedPrefixGeometryError:
                    # These planners did not apply the native geometry check to convolution or P/D workers.
                    historical_warm = True
            worker.setdefault("kv_cache", {})["prefix_caching"] = (
                not grouped_cold and reason is None and not historical_warm
            )
        else:
            # Replay of a linear profile with runtime probe evidence uses the measured block size.
            observed = _probe_observed_resources(request)
            block_size = None if observed is None else linear_block_size(observed)
            if block_size is not None:
                worker.setdefault("kv_cache", {})["block_size"] = block_size
    if not old_estimator_fields:
        estimator["systems_paths"] = [str(root / "systems")]
        if request.fpm_profile is not None:
            estimator["fpm_profile"] = request.fpm_profile.model_dump(mode="json")
        engine["ais_perf_model"] = [{"worker_type": request.worker_type or "aggregated", **estimator}]
    if request.worker_type in {"prefill", "decode"}:
        # A role is independently collectable. A complete P/D serving config
        # also needs the independently accepted counterpart and runtime support.
        if historical_warm:
            worker["kv_cache"]["prefix_caching"] = True
        if old_estimator_fields:
            worker["timing"]["systems_paths"] = [str(root / "systems")]
        return (
            {
                "schema_version": "aisimulate-onboarding-worker/v1",
                "worker_type": request.worker_type,
                "serving_mode": "disaggregated",
                "engine": {
                    **engine,
                    "mode": "disaggregated",
                    "workers": {request.worker_type: {**worker, "parallelism": preset}},
                },
                "collection": request.collection_settings(),
            },
            {},
            [preset],
            reason,
        )
    prediction = {
        **common,
        "engine": {**engine, "workers": {"aggregated": {**worker, "parallelism": preset}}},
    }
    CorePredictionConfig.model_validate(prediction)
    recommendation = {
        **common,
        "engine": {**engine, "workers": {"aggregated": {**worker, "parallelism": {"preset": [preset]}}}},
        "optimization": {
            "target": request.search.objective,
            # Match this validation worker even when it exceeds the runtime's default cap.
            # This is derived scope, not a declaration of available deployment GPUs.
            "constraints": {"max_candidate_gpus": request.worker_gpus},
        },
        "optimizer": {"algorithm": "random", "max_trials": 1, "parallelism": 1, "seed": request.search.seed},
    }
    CoreRecommendationConfig.model_validate(recommendation)
    if historical_warm:
        # The two validated pilot documents share this worker's cache settings.
        worker["kv_cache"]["prefix_caching"] = True
    return prediction, {"pilot": recommendation}, [preset], reason


def _evidence_version(request: SupportRequest, deployment) -> str:
    """The vLLM version of a profile's evidence.

    The import records it in the runtime memory of the profile. A profile imported before that field existed takes the
    version that `onboard probe-runtime` records as runtime_framework_version of the request when it differs from an
    explicit dataset label. Without either, the label is the version.
    """
    memory = deployment.resources.runtime_memory
    recorded = None if memory is None else memory.runtime_framework_version
    return recorded or request.identity.runtime_framework_version or deployment.backend_version


def _grouped_cold_reason(
    request: SupportRequest, deployment, max_batched_tokens: int, *, raise_geometry_error: bool = False
) -> str | None:
    """Why the plan of a grouped profile runs without prefix caching; None when it runs with it."""
    memory = deployment.resources.runtime_memory
    if memory is not None and memory.enable_prefix_caching is True:
        version = _evidence_version(request, deployment)
        if version not in GROUPED_PREFIX_CACHING_VERSIONS:
            return (
                f"Grouped prefix caching is not modeled for vLLM {version}, so the plan of this profile runs without "
                "prefix caching, although its runtime memory records prefix caching on."
            )
        if version != deployment.backend_version:
            return (
                f"The evidence of this profile comes from vLLM {version}, but its label is "
                f"{deployment.backend_version}, and replay takes the grouped prefix-caching rules from the label, so "
                "the plan of this profile runs without prefix caching, although its runtime memory records prefix "
                "caching on."
            )
    try:
        grouped_prefix_caching_requirements(
            deployment,
            backend_version=deployment.backend_version,
            architecture=request.fpm_profile.architecture,
            prefix_match_unit=None,
            max_batched_tokens=max_batched_tokens,
            pd_rank=request.worker_type in {"prefill", "decode"},
        )
    except ValueError as exc:
        if raise_geometry_error and isinstance(exc, GroupedPrefixGeometryError):
            raise
        return f"The plan of this profile runs without prefix caching: {exc}"
    return None


def prefix_caching_note(request: SupportRequest) -> str | None:
    """The reason of a cold plan, for a grouped profile whose runtime memory records prefix caching on.

    The plan records the same text as fpm.prefix_caching_reason. A profile whose probe ran without prefix caching gets
    no note, although its plan records the reason. check_plan still accepts a cold plan that was saved without it.
    """
    if request.fpm_profile is None or request.identity.framework_version is None:
        return None
    deployment = request.profile_deployment()
    memory = deployment.resources.runtime_memory
    if deployment.resources.cache_layout != "grouped" or memory is None or memory.enable_prefix_caching is not True:
        return None
    return _grouped_cold_reason(request, deployment, request.scheduler_limits()["max_batched_tokens"])


def _commands(
    request: SupportRequest,
    root: Path,
    recommendation_names: list[str],
    *,
    legacy_cli: bool = False,
    bind_hardware: bool = True,
) -> dict[str, Any]:
    command_name = "aisimulate" if legacy_cli else "aisim"
    commands = {
        "fpm_plan_local": fpm_cli_args(request, output_dir=root, plan_only=True, bind_hardware=bind_hardware),
        "fpm_run_local": [
            command_name,
            "onboard",
            "collect-fpm",
            "--config",
            str(root / "request.yaml"),
            "--output-dir",
            str(root),
            "--execute",
        ],
        "predict": [
            [
                command_name,
                "predict",
                "--config",
                str(root / "predict/pilot.yaml"),
                "--output-dir",
                str(root / "predict-results/pilot"),
                "--format",
                "json",
            ]
        ],
        "recommend": [
            [
                command_name,
                "recommend",
                "--config",
                str(root / f"recommend/{name}.yaml"),
                "--output-dir",
                str(root / f"recommend-results/{name}"),
                "--format",
                "json",
            ]
            for name in recommendation_names
        ],
    }
    if request.worker_type in {"prefill", "decode"}:
        commands["predict"] = []
        commands["recommend"] = []
    from .runtime import runtime_collection_inputs, runtime_probe_manifest

    if request.system_spec is not None:
        commands.pop("fpm_run_local")
        return commands
    if runtime_probe_manifest(request) is not None:
        _, deployment = runtime_collection_inputs(request, None)
        for name, value in deployment.model_dump(exclude_none=True).items():
            for item in value if name == "container_mount" else [value]:
                encoded = json.dumps(item, ensure_ascii=False) if name == "extra_env" else str(item)
                commands["fpm_run_local"].extend(("--" + name.replace("_", "-"), encoded))
    if request.fpm_profile is not None and (
        not request.profile_deployment().resources.memory_ready or runtime_probe_manifest(request) is not None
    ):
        commands["finalize"] = [
            command_name,
            "onboard",
            "finalize",
            "--config",
            str(root / "request.yaml"),
            "--output-dir",
            str(root),
            "--resolved-output-dir",
            str(root.with_name(root.name + "-resolved")),
        ]
    return commands


def _planner_configs(request: SupportRequest, root: Path, planner: _PlannerVersion, *, old_estimator_fields: bool):
    """Render replay inputs independently of historical collection admission."""
    grouped_cold = planner <= _PlannerVersion.BEFORE_GROUPED_PREFIX_CACHING
    if not grouped_cold and planner < _PlannerVersion.CURRENT and request.fpm_profile is not None:
        deployment = request.profile_deployment()
        # These were the releases supported by the original grouped planner.
        release = _evidence_version(request, deployment)
        grouped_cold = release not in ("0.31.0", "0.32.0", "0.33.0") or (
            planner <= _PlannerVersion.BEFORE_CONVOLUTION_PREFIX_CACHING
            and any(group.kind == "convolution" for group in deployment.resources.cache_groups)
        )
    return (
        _configs(
            request,
            root,
            grouped_cold=grouped_cold,
            restore_unchecked_geometry=planner <= _PlannerVersion.BEFORE_NATIVE_GEOMETRY_CHECK,
            old_estimator_fields=old_estimator_fields,
        ),
        grouped_cold,
    )


def _plan_documents(
    request: SupportRequest,
    root: Path,
    *,
    planner: _PlannerVersion = _PlannerVersion.CURRENT,
    recorded_reason: str | None = None,
    memory_system_spec: dict[str, Any] | None = None,
    refresh_validation: bool = False,
    old_estimator_fields: bool | None = None,
) -> tuple[dict[str, Any], dict[Path, bytes]]:
    spec_name = f"{request.identity.gpu}.yaml"
    if request.system_spec is None:
        package_spec = find_spec("aisim_core")
        if package_spec is None:
            raise ValueError("aisim_core package resources are required for packaged system specifications")
        # Consult the resource loader without executing the package's native imports.
        source_spec = files(module_from_spec(package_spec)) / "systems" / spec_name
        if not source_spec.is_file():
            raise ValueError(
                f"GPU {request.identity.gpu!r} has no packaged system specification; "
                "provide --system-spec at init to use existing FPM data"
            )
    legacy_cli = planner == _PlannerVersion.BEFORE_CLI_RENAME
    if request.identity.framework_version is None:
        return _pending_version_documents(request, root, legacy_cli=legacy_cli)
    if old_estimator_fields is None:
        old_estimator_fields = planner <= _PlannerVersion.BEFORE_AIS_PERF_MODEL
    replay_planner = _PlannerVersion.CURRENT if refresh_validation else planner
    configs, grouped_cold = _planner_configs(
        request, root, replay_planner, old_estimator_fields=old_estimator_fields and not refresh_validation
    )
    prediction, recommendations, presets, reason = configs
    validation_changed = (
        refresh_validation
        and planner != _PlannerVersion.CURRENT
        and request.fpm_profile is not None
        and request.profile_deployment().resources.cache_layout == "grouped"
        and configs != _planner_configs(request, root, planner, old_estimator_fields=old_estimator_fields)[0]
    )
    commands = _commands(
        request,
        root,
        list(recommendations),
        legacy_cli=legacy_cli,
        bind_hardware=planner > _PlannerVersion.BEFORE_CAMPAIGN_HARDWARE,
    )
    runtime_prerequisite = (
        "Prepare and verify the declared model/tokenizer snapshots, visible GPUs, model access and compatible "
        "Dynamo self-benchmark runtime. At collection, choose Kubernetes with the packaged Generator and "
        "required deployment permissions, or a caller-owned sbatch/salloc Slurm allocation with Pyxis/Enroot, "
        "an explicit --image and a campaign directory shared at the same absolute path across allocated nodes. "
        "The Slurm allocation must match the collector plan's node count and provide the required GPUs per node. "
        "This plan does not download a pinned checkpoint or inspect a running worker. "
    )
    plan = {
        "schema_version": "aisimulate-support-plan/v2",
        "request_id": request_id(request),
        "validation_id": validation_id(request),
        "search": {
            "candidate_count": len(presets),
            "candidates": [{"parallelism": preset, "required_gpus": request.worker_gpus} for preset in presets],
            "detail": (
                "Prediction and recommendation are single-worker validation examples for the selected topology. "
                "The recommendation GPU cap equals that worker's required GPUs; no available allocation is declared. "
                "Set deployment replicas and optimization budgets in ordinary predict/recommend configs."
            ),
            "baseline_rule": "Selected single worker; model parallelism legality and memory fit remain unchecked.",
        },
        "fpm": {
            "status": "planned",
            "collection_gpus_required": request.worker_gpus,
            "resource_requirement": (
                "At least this many GPUs are required for one selected worker (attention TP times attention DP). "
                "Actual available GPUs, placement and collector runtime resources remain unchecked."
            ),
            "plan_command": commands["fpm_plan_local"],
            "runtime_limits": request.collection_settings(),
            "sampling": (
                "Dynamo self-benchmark generates the prefill/decode grid from CUDA graph sizes and the reviewed "
                "runtime limits. The new-token budget, per-request context, scheduler sequence bound and total KV "
                "capacity are separate quantities. Exact points resolve at runtime; validation traffic and SLAs "
                "do not change these collection settings. Smoke and limited runs do not publish formal FPM data."
            ),
        },
        "prerequisites": [
            {
                "id": "model_integration",
                "status": "not_checked",
                "detail": (
                    "Verify pinned model metadata, memory/cache accounting, and chosen parallelism. Without an "
                    "FPM profile, predict/recommend uses a registered analytical class and SOL transfer; follow "
                    "docs/perf-model/extending.md for that route. Supply an FPM identity/resource "
                    "profile to use direct interpolation without a class. Per-operation silicon data is not required."
                ),
            },
            {
                "id": "runtime",
                "status": "not_checked",
                "detail": runtime_prerequisite
                + (
                    "Without an FPM profile, the collector does not enforce model/tokenizer revision or "
                    "vLLM version declarations; use and verify pinned local snapshots and a pinned runtime."
                ),
            },
            {
                "id": "fpm_data",
                "status": "not_checked",
                "detail": "Collect matching prefill/decode timings into the local systems tree before prediction or "
                "recommendation. Creating a plan establishes neither timing coverage nor memory fit.",
            },
        ],
        "accuracy": {
            "status": "not_assessed",
            "detail": "No measured accuracy or E2E validation is claimed by this plan.",
        },
        "outputs": {
            "request": str(root / "request.yaml"),
            "prediction_configs": [str(root / "predict/pilot.yaml")],
            "recommendation_configs": [str(root / f"recommend/{name}.yaml") for name in recommendations],
            "recommendation_results": [str(root / f"recommend-results/{name}") for name in recommendations],
            "commands": str(root / "commands.json"),
            "systems_root": str(root / "systems"),
        },
    }
    if validation_changed:
        # Distinguish an explicit replay refresh from an edited historical plan
        # combining a warm pilot with a collection bound that only existed cold.
        plan["validation_planner"] = "current"
    if reason is not None and (replay_planner == _PlannerVersion.CURRENT or recorded_reason is not None):
        # check_plan passes the reason text of a saved plan, which this rendering keeps only when it records a reason.
        plan["fpm"]["prefix_caching_reason"] = reason if recorded_reason is None else recorded_reason
    elif (
        grouped_cold
        and recorded_reason is not None
        and request.fpm_profile is not None
        and request.profile_deployment().resources.cache_layout == "grouped"
    ):
        # A grouped plan that was saved cold with its reason, for a profile that this planner plans with prefix caching.
        plan["fpm"]["prefix_caching_reason"] = recorded_reason
    if "prefill_cudagraph_policy" in request.collection.model_fields_set:
        plan["fpm"]["launch"] = (
            f"{'AISimulate' if legacy_cli else 'AISim'} launches and manages benchmark workers "
            "when collection is executed; no separately "
            "launched HTTP server is required. vLLM initializes the model, caches and CUDA graphs; Dynamo "
            "self-benchmark generates and measures the feasible grid. Initialization and planning do not launch GPUs."
        )
    if request.fpm_profile is not None:
        from aisim_core.sdk.memory import estimate_kv_cache

        deployment = request.profile_deployment()
        scheduler = request.scheduler_limits()
        capacity = None
        if deployment.resources.memory_ready:
            if memory_system_spec is not None:
                spec = memory_system_spec
            elif request.system_spec is None and planner <= _PlannerVersion.BEFORE_OFFLINE_HARDWARE:
                # Older v2 plans used SDK overrides or the composed default,
                # whose hardware was packaged. The environment hardware root
                # was not consulted. Reproduce that without composing op data.
                spec = yaml.safe_load(_legacy_hardware_path(request).read_text())
            else:
                spec = yaml.safe_load(
                    request.system_spec if request.system_spec is not None else source_spec.read_text()
                )
            capacity = spec["gpu"]["mem_capacity"]
        estimate = (
            estimate_kv_cache(
                request.identity.model,
                request.identity.gpu,
                request.identity.framework,
                backend_version=request.identity.framework_version,
                max_num_tokens=scheduler["max_batched_tokens"],
                max_batch_size=scheduler["max_sequences"],
                memory_fraction_kind="of_total",
                memory_fraction_value=request.collection.memory_fraction,
                tp_size=deployment.tp,
                pp_size=deployment.pp,
                attention_dp_size=deployment.dp,
                moe_tp_size=deployment.moe_tp,
                moe_ep_size=deployment.moe_ep,
                fpm_profile=request.fpm_profile,
                context_length=request.search.context_length,
                # Price memory against the exact hardware definition this plan saves. No operation-data lookup is
                # needed when creating or verifying an FPM-only plan on an offline host.
                gpu_memory_capacity_bytes_override=capacity,
                **({"worker_type": request.worker_type} if request.worker_type is not None else {}),
            )
            if deployment.resources.memory_ready
            else {"memory_source": "pending", "simulation_ready": False}
        )
        if not deployment.resources.memory_ready:
            plan["fpm"]["scheduling_policy"] = (
                "Synchronous scheduling in both phases; current collector prefill benchmarking requires it. "
                "This is a collection policy, not the default for arbitrary vLLM serving."
                if audited_memory_release(request.identity.framework_version) is not None
                else "Native timing collection policy; runtime memory observation is unavailable for this vLLM version."
            )
        elif deployment.resources.cache_layout == "grouped":
            if planner <= _PlannerVersion.BEFORE_WINDOW_STARTUP_BOUND:
                # Windows used one chunk before e08c69e70. Align state added its startup pages in 900472e40.
                memory = deployment.resources.runtime_memory
                state_startup = (
                    planner == _PlannerVersion.BEFORE_WINDOW_STARTUP_BOUND
                    and memory is not None
                    and memory.mamba_cache_mode == "align"
                )
                context, chunk = request.search.context_length, scheduler["max_batched_tokens"]
                peak = 0
                for group in estimate["cache_groups"]:
                    block, window = group["block_size_tokens"], group.get("sliding_window")
                    if group["kind"] == "state":
                        pages = group["blocks_per_request"]
                        if state_startup and group.get("prefix_cacheable"):
                            pages += 1 + (group.get("prefill_checkpoint_blocks") or 0)
                    elif window is not None:
                        pages = min(-(-context // block), -(-(window - 1 + chunk + block - 1) // block))
                    else:
                        pages = -(-context // block)
                    peak += pages * group["page_size_bytes"]
                estimate["request_peak_cache_bytes"] = peak
            if estimate["request_peak_cache_bytes"] > estimate["total_kv_size_bytes"]:
                source = "observed" if deployment.resources.memory_source == "runtime" else "declared"
                raise _PoolRefusal(
                    f"{source} FPM resources leave insufficient rank-local bytes for grouped cache peak allocation"
                )
        elif deployment.resources.memory_source == "runtime":
            # vLLM starts when one full-context request fills the observed capacity exactly.
            if estimate["total_kv_size_tokens"] < request.search.context_length:
                raise _PoolRefusal(
                    "observed FPM resources leave insufficient rank-local KV capacity for the runtime context"
                )
        elif estimate["total_kv_size_tokens"] <= request.search.context_length:
            raise _PoolRefusal(
                "declared FPM resources leave insufficient rank-local KV capacity for the runtime context"
            )
        plan["resources"] = estimate
        plan["search"]["baseline_rule"] = (
            "Selected profile deployment; declared topology and rank-local resource bounds pass CPU admission. "
            "Serving-runtime compatibility and silicon accuracy remain unchecked."
        )
        plan["prerequisites"][0].update(
            status="declared_profile_validated",
            detail=(
                "The pinned identity, declared deployment, scheduler envelope and resource budget validate without "
                "an analytical model class. Verify the profile's resource provenance against the serving runtime. "
                "Generated configs use direct interpolation; matching timing coverage is still required."
            ),
        )
        plan["prerequisites"][1]["detail"] = runtime_prerequisite + (
            "During collection execution, the collector checks the observed worker vLLM version against the "
            "profile's literal backend version before benchmarking on either executor. Model/tokenizer "
            "revision declarations and this version check do not verify the loaded checkpoint weights."
        )
        plan["prerequisites"][2]["detail"] = (
            "Collect matching prefill/decode timings into the local systems tree before prediction or recommendation. "
            "The profile resource estimate does not establish timing coverage or measured accuracy."
        )
        if not deployment.resources.memory_ready:
            plan["search"]["baseline_rule"] = (
                "Selected profile deployment; memory remains pending runtime initialization. "
                "Collection is permitted; prediction, recommendation and replay require finalized memory."
            )
            # A version's prerequisite text must not change once plans are saved with it, because check_plan
            # compares saved plans byte for byte. The text therefore names only the plan's own version, and
            # 0.27.0 and every version without memory observation keep the legacy text.
            version = request.identity.framework_version
            release = audited_memory_release(version)
            layouts = (
                f"vLLM {version} layouts if the vLLM files that the observers read match audited vLLM {release}. "
                "Otherwise memory stays unresolved."
                if release is not None and release != version
                else f"supported vLLM {version} layouts."
                if version in MEMORY_OBSERVATION_VERSIONS and version != "0.27.0"
                else "supported vLLM 0.27.0 layouts; other versions can collect timings but leave memory unresolved."
            )
            plan["prerequisites"][0].update(
                status="runtime_memory_pending",
                detail=(
                    "Identity, precision, topology and cache geometry are declared. Runtime memory is collected "
                    f"during worker initialization for {layouts} No activation or non-KV byte declaration is "
                    "required. Run onboard finalize after successful collection, then review the resolved profile."
                ),
            )
        elif deployment.resources.memory_source == "runtime":
            plan["search"]["baseline_rule"] = (
                "Selected deployment uses observed cache capacity for the exact recorded runtime settings. "
                "Timing coverage and silicon accuracy require separate validation."
            )
            # A linear profile has no cache groups. The text for a grouped profile is unchanged.
            geometry = "grouped geometry" if deployment.resources.cache_layout == "grouped" else "cache geometry"
            plan["prerequisites"][0].update(
                status="runtime_memory_resolved",
                detail=f"Observed cache capacity and {geometry} are bound to this deployment and runtime envelope.",
            )
        plan["outputs"]["fpm_model_profile"] = str(root / "fpm-model-profile.json")
    role_only = request.worker_type in {"prefill", "decode"}
    if request.worker_type is not None:
        plan["fpm"]["worker_type"] = request.worker_type
        plan["fpm"]["collection_phases"] = list(request.collection_phases)
        plan["fpm"]["serving_mode"] = "disaggregated" if role_only else "aggregated"
    if role_only:
        plan["outputs"]["prediction_configs"] = []
        plan["outputs"]["worker_config"] = str(root / "worker.yaml")
        plan["search"]["detail"] = (
            "This plan collects one independently accepted P/D serving role. worker.yaml is a role configuration "
            "artifact, not an executable prediction or recommendation config. Combine compatible, independently "
            "accepted prefill and decode profiles in an ordinary serving configuration before simulation."
        )
        plan["fpm"]["sampling"] = (
            f"Dynamo self-benchmark generates only the {request.worker_type} grid for this accepted role. "
            "The other role is collected independently. Decode initializes representative state locally; actual "
            "P/D transfer is not required. Timing collection and qualification do not establish replay readiness."
        )
        plan["prerequisites"][2]["detail"] = (
            f"Collect and qualify matching {request.worker_type} timings in this role's systems tree. "
            "Do not merge or replace another role's timing or memory evidence."
        )
        plan["replay"] = {
            "status": "not_assessed",
            "detail": (
                "An independently accepted counterpart and supported P/D replay configuration are required. "
                "The guided validate-fpm path currently handles aggregated serving only; grouped-cache P/D "
                "handoff support is outside collection qualification."
            ),
        }
    if request.fpm_profile is not None and request.fpm_profile.architecture == _GLM_ARCHITECTURE:
        # The texts above say that Dynamo generates the grid. The collection plan of this architecture freezes a point
        # list that the planner generates, so these texts have their own wording.
        if role_only:
            plan["fpm"]["sampling"] = (
                f"The GLM-5.3-Flash producer measures only the {request.worker_type} points of the list that the "
                "collection plan generates and freezes for this accepted role. The other role is collected "
                "independently. Decode initializes representative state locally; actual P/D transfer is not required. "
                "Timing collection and qualification do not establish replay readiness."
            )
        else:
            plan["fpm"]["sampling"] = (
                "The GLM-5.3-Flash producer measures a point list that the collection plan generates from the "
                "reviewed runtime limits and the accepted profile's hash block size and cache capacity. The new-token "
                "budget, per-request context, scheduler sequence bound and total KV capacity are separate quantities. "
                "The list is frozen into the plan, so the point count is fixed at plan time; validation traffic and "
                "SLAs do not change these collection settings. Smoke and limited runs do not publish formal FPM data."
            )
        if "launch" in plan["fpm"]:
            plan["fpm"]["launch"] = (
                f"{'AISimulate' if legacy_cli else 'AISim'} launches and manages benchmark workers "
                "when collection is executed; no separately "
                "launched HTTP server is required. vLLM initializes the model, caches and CUDA graphs; the "
                "GLM-5.3-Flash producer measures the point list that the collection plan freezes. Initialization and "
                "planning do not launch GPUs."
            )
    if request.system_spec is not None:
        plan["fpm"]["collection_execution"] = "external_launcher_required"
        plan["fpm"]["launch"] = EXTERNAL_SYSTEM_COLLECTION
        plan["fpm"]["sampling"] = "Use timings collected for the selected model, runtime, topology and serving role."
        plan["prerequisites"][1]["detail"] = EXTERNAL_SYSTEM_COLLECTION
        if request.fpm_profile is not None and not deployment.resources.memory_ready:
            plan["search"]["baseline_rule"] = "The selected profile still needs resolved memory for Replay."
            plan["prerequisites"][0]["detail"] = (
                "Supply a matching FPM profile with resolved memory to use the generated prediction "
                "and recommendation configurations."
            )
    yaml_documents = {
        Path("request.yaml"): request.model_dump(mode="json", exclude_none=True),
        Path("worker.yaml" if role_only else "predict/pilot.yaml"): prediction,
        **{Path(f"recommend/{name}.yaml"): config for name, config in recommendations.items()},
    }
    documents = {path: yaml.safe_dump(data, sort_keys=False).encode() for path, data in yaml_documents.items()}
    if request.fpm_profile is not None:
        documents[Path("fpm-model-profile.json")] = (
            json.dumps(request.fpm_profile.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        ).encode()
        from .finalization import finalization_manifest

        manifest = finalization_manifest(request)
        if manifest is not None:
            documents[Path("finalization.json")] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    documents[Path("systems") / spec_name] = (
        request.system_spec.encode("utf-8") if request.system_spec is not None else source_spec.read_bytes()
    )
    documents[Path("commands.json")] = (json.dumps(commands, indent=2, sort_keys=True) + "\n").encode()
    plan["generated_files_sha256"] = {
        path.as_posix(): hashlib.sha256(content).hexdigest() for path, content in documents.items()
    }
    documents[Path("support-plan.json")] = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    return plan, documents


def _pending_version_documents(
    request: SupportRequest, root: Path, *, legacy_cli: bool = False
) -> tuple[dict[str, Any], dict[Path, bytes]]:
    """Offline registration before the target image supplies a data identity."""
    command = [
        "aisimulate" if legacy_cli else "aisim",
        "onboard",
        "collect-fpm",
        "--config",
        str(root / "request.yaml"),
        "--output-dir",
        str(root),
    ]
    documents = {
        Path("request.yaml"): yaml.safe_dump(
            request.model_dump(mode="json", exclude_none=True), sort_keys=False
        ).encode(),
        Path("commands.json"): (json.dumps({"fpm_run_local": command}, indent=2, sort_keys=True) + "\n").encode(),
    }
    if request.fpm_profile is not None:
        documents[Path("fpm-model-profile.json")] = (
            json.dumps(request.fpm_profile.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        ).encode()
    plan = {
        "schema_version": "aisimulate-support-plan/v2",
        "request_id": request_id(request),
        "validation_id": validation_id(request),
        "status": "pending_runtime_version",
        "identity": request.identity.model_dump(mode="json", exclude_none=True),
        "fpm": {"status": "pending_runtime_version", "simulation_ready": False},
        "outputs": {
            "request": str(root / "request.yaml"),
            "commands": str(root / "commands.json"),
            "prediction_configs": [],
            "recommendation_configs": [],
        },
        "next": "collect-fpm --execute --image IMAGE probes the target runtime and freezes runtime-resolved/",
        "generated_files_sha256": {
            path.as_posix(): hashlib.sha256(data).hexdigest() for path, data in documents.items()
        },
    }
    documents[Path("support-plan.json")] = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    return plan, documents


@contextmanager
def plan_lock(root: Path) -> Iterator[None]:
    """Keep one stable lock inode; the OS releases ownership on process exit."""

    lock = root / _LOCK_NAME
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"onboarding lock must be a regular file: {lock}")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another onboarding operation holds {lock}") from exc
        yield
    finally:
        os.close(descriptor)


def _check_paths(root: Path) -> None:
    for relative in (
        "request.yaml",
        "support-plan.json",
        "fpm-model-profile.json",
        "commands.json",
        "worker.yaml",
        "predict",
        "predict/pilot.yaml",
        "recommend",
        "recommend/pilot.yaml",
        "systems",
        "systems/data",
        "fpm-checkpoint",
        "fpm-artifacts",
    ):
        if (root / relative).is_symlink():
            raise ValueError(f"refusing symlinked plan output {root / relative}")
    pending = [root / relative for relative in ("systems/data", "fpm-checkpoint", "fpm-artifacts")]
    while pending:
        path = pending.pop()
        if path.is_symlink():
            raise ValueError(f"refusing symlinked plan output {path}")
        if path.is_dir():
            pending.extend(path.iterdir())


def _collection_hardware_spec(
    hardware: Path, system: str, *, system_spec: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Use the collector's owned JSON mapping and effective node size."""
    from aisim.generator.naive import _get_system_config
    from aisim_core.sdk.system_spec import parse_system_spec_yaml

    spec = json.loads(json.dumps(parse_system_spec_yaml(hardware.read_bytes()) if system_spec is None else system_spec))
    spec.setdefault("node", {})["num_gpus_per_node"] = _get_system_config(system, system_spec=spec)["gpus_per_node"]
    return spec


def _retained_collector_hardware_matches(
    root: Path,
    hardware: Path,
    checkpoint_dir: Path,
    *,
    system: str,
    system_spec: dict[str, Any] | None = None,
    cell_limit: int | None = None,
) -> bool | None:
    """Compare hardware with hashed collector admission and retained placement.

    Collector admission records capacity even for pending-memory profiles;
    retained renders also distinguish equal-capacity hardware with different
    placement. Selection here does not replace the collector's full resume gate.
    """
    from collector.fpm_forward.repeatability import load_repeatability_source
    from collector.fpm_forward.runner import CHECKPOINT_SCHEMA, FPM_MANIFEST_FILENAME, _validated_terminal_database
    from collector.fpm_forward.runtime_probe import _node_layout, _rendered_node_layout

    spec = _collection_hardware_spec(hardware, system, system_spec=system_spec)
    verified = False
    formal_cell_ids = set()
    # A committed formal publication closes the campaign, including smoke.
    # Check it before asking for placement files that may already be pruned.
    for name in ("fpm_forward.json", "fpm_forward_smoke.json"):
        checkpoint = checkpoint_dir / name
        if not checkpoint.exists():
            continue
        saved = json.loads(checkpoint.read_text())
        digest = saved.get("plan_sha256")
        if (
            saved.get("schema") != CHECKPOINT_SCHEMA
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("invalid retained collector checkpoint identity")
        campaign = root / "fpm-artifacts" / digest[:16]
        if checkpoint.name == "fpm_forward_smoke.json":
            campaign /= "smoke"
        plan = load_repeatability_source(campaign)
        if plan.sha256 != digest:
            raise ValueError("retained collector plan differs from its checkpoint")
        if plan.system_spec is not None and plan.system_spec != spec:
            return False
        capacities = {
            estimate.gpu_capacity_bytes
            for decision in plan.topology_memory_admission
            for estimate in decision.estimates
        }
        if not capacities or None in capacities:
            raise ValueError("retained collector admission has no verifiable GPU capacity")
        if capacities != {spec["gpu"]["mem_capacity"]}:
            return False
        terminal = checkpoint.name == "fpm_forward.json" and _validated_terminal_database(plan, saved)
        if checkpoint.name == "fpm_forward.json":
            formal_cell_ids = set(saved.get("cells", {}))
        # Onboarding smoke without a limit selects every cell. A bounded smoke
        # must not require placement evidence for cells it will not reuse.
        for cell in plan.cells[:cell_limit]:
            if checkpoint.name == "fpm_forward_smoke.json" and cell.cell_id in formal_cell_ids:
                continue  # Formal attempts supersede smoke placement, including failed attempts.
            entry = saved.get("cells", {}).get(cell.cell_id)
            if entry is None:
                continue
            manifest = campaign / "cells" / cell.cell_id / FPM_MANIFEST_FILENAME
            if terminal and not manifest.exists():
                continue  # Published campaigns can reclaim their cell manifests.
            if entry.get("status") != "passed" and not manifest.exists():
                continue  # The attempt was checkpointed before rendering.
            if _rendered_node_layout(cell.topology.total_gpus, manifest) != _node_layout(
                cell.topology.total_gpus, spec
            ):
                return False
        if terminal:
            # Use retained formal placement when available, but do not reopen
            # smoke or require reclaimed evidence after verified publication.
            return True
        verified = True
    return True if verified else None


def _verified_plan_documents(
    request: SupportRequest, root: Path, *, allow_missing: bool = False
) -> tuple[SupportRequest, dict[str, Any], dict[Path, bytes], _PlannerVersion, bool]:
    """Return the complete matched rendering after verifying retained inputs."""

    _check_paths(root)
    matched_planner = _PlannerVersion.CURRENT
    matched_old_fields = False
    if allow_missing and not (root / "support-plan.json").exists():
        plan, documents = _plan_documents(request, root)
        _check_interrupted_plan(request, root, documents)
        return request, plan, documents, matched_planner, matched_old_fields
    try:
        prior = json.loads((root / "support-plan.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"a readable onboarding plan is required in {root}; run aisim onboard plan first") from exc
    if not isinstance(prior, dict) or prior.get("schema_version") != "aisimulate-support-plan/v2":
        raise ValueError(
            f"legacy or invalid onboarding plan in {root}; regenerate in a new output directory. "
            "Legacy plans used validation traffic to choose collection bounds and cannot be reused implicitly."
        )
    if prior.get("request_id") != request_id(request):
        raise ValueError(f"refusing to mix a different request identity in {root}; choose a new output directory")
    try:
        saved = SupportRequest.from_yaml(root / "request.yaml")
    except ValueError as exc:
        raise ValueError(f"saved request in {root} was modified or cannot be read") from exc
    if request_id(saved) != prior["request_id"] or validation_id(saved) != prior.get("validation_id"):
        raise ValueError(f"saved request identity in {root} was modified or differs from the requested plan")
    # The recorded reason explains why a plan is cold, and the decision is compared; so its text is not compared, and a
    # later change of a requirement message does not refuse a saved plan. Any value but a string stays compared.
    saved_fpm = prior.get("fpm")
    recorded_reason = saved_fpm.get("prefix_caching_reason") if isinstance(saved_fpm, dict) else None
    if not isinstance(recorded_reason, str):
        recorded_reason = None
    try:
        expected, documents = _plan_documents(saved, root, recorded_reason=recorded_reason)
        refusal, completed = None, True
    except ValueError as exc:
        if not _pool_refusal(exc):
            raise
        expected, refusal, completed = None, exc, False
    if prior != expected:
        # Validate the entire original presentation, including its generated-file
        # hashes. Do not rewrite saved commands/evidence or ignore differing fields.
        # A plan saved before replay modeled grouped prefix caching keeps its
        # grouped replay cold until `onboard plan --overwrite` writes it again.
        # A plan saved before hardware was priced from the saved YAML may need
        # its original SDK capacity to fit even one full-context request.
        # A plan saved before the peak bound counted vLLM's startup blocks keeps
        # its value until `onboard plan --overwrite` writes it again. A plan saved
        # before its configs stated the estimator under engine.ais_perf_model keeps
        # the old estimator fields until `onboard plan --overwrite` writes it again. When its
        # pool is too small for the plan of this checkout, it keeps its value,
        # because the planner refuses to write it again. Only the pool refusal of
        # a rendering is caught; every other error of a rendering is raised.
        # Match either the historical writer or its supported overwrite: current
        # replay pilots with the same historical collection inputs and admission.
        # Hardware binding and estimator YAML changed on separate branches.
        # Match both complete presentations without accepting mixed files.
        for planner, old_fields in product(reversed(tuple(_PlannerVersion)), (False, True)):
            if planner == _PlannerVersion.CURRENT and not old_fields:
                continue  # The current rendering was already tried above.
            try:
                expected, documents = _plan_documents(
                    saved,
                    root,
                    planner=planner,
                    recorded_reason=recorded_reason,
                    refresh_validation=prior.get("validation_planner") == "current",
                    old_estimator_fields=old_fields,
                )
            except ValueError as exc:
                if not _pool_refusal(exc):
                    raise
                continue
            completed = True
            if prior == expected:
                matched_planner = planner
                matched_old_fields = old_fields
                break
        else:
            # The pool refusal stands only when every rendering refused the pool.
            if not completed:
                raise refusal
            raise ValueError(
                f"generated plan input {root / 'support-plan.json'} was modified; choose a new output directory"
            )
    # Recompute the manifest rather than trusting hashes in an edited plan. An
    # evaluation-only refresh must never bless modified collector inputs.
    for relative, content in documents.items():
        destination = root / relative
        if destination.is_symlink():
            raise ValueError(f"refusing symlinked plan output {destination}")
        if not destination.exists() and allow_missing:
            continue
        if not destination.is_file() or destination.read_bytes() != content:
            raise ValueError(
                f"generated plan input {destination} was modified or missing; choose a new output directory"
            )
    from .finalization import verify_finalized_data

    verify_finalized_data(saved, root)
    return saved, prior, documents, matched_planner, matched_old_fields


def check_plan(
    request: SupportRequest,
    root: Path,
    *,
    allow_missing: bool = False,
    for_collection: bool = False,
    checkpoint_dir: Path | None = None,
    smoke: bool = False,
    cell_limit: int | None = None,
) -> Path | None:
    """Verify saved identity and optionally select the hardware source for collection.

    A saved support-plan.json must equal a complete supported rendering of the saved request, and each generated file
    must hold the bytes of that rendering, or may be absent with allow_missing. Historical renderings preserve the
    earlier command name, hardware binding, cache bounds and estimator YAML layout together with their hashes.
    The text of fpm.prefix_caching_reason, the reason of a cold plan, is not compared: a rendering that holds the key
    takes the string of the saved plan, so only the presence of the key is compared, and a value that is not a string
    is refused. A cold rendering of a grouped profile keeps the string of the saved plan also when this planner
    computes no reason, so a plan that was saved cold with its reason verifies when this planner plans its profile
    with prefix caching on.
    """

    saved, prior, documents, matched_planner, old_fields = _verified_plan_documents(
        request, root, allow_missing=allow_missing
    )
    if allow_missing or not for_collection:
        # Plain archive verification does not select worker hardware. Overwrite
        # separately checks retained admission before repairing generated files.
        return None
    selected = _verified_collection_hardware(
        saved,
        root,
        prior,
        documents,
        matched_planner,
        checkpoint_dir or root / "fpm-checkpoint",
        old_estimator_fields=old_fields,
        cell_limit=cell_limit if smoke else None,
    )
    return selected[0] if selected is not None else None


def _verified_collection_hardware(
    saved: SupportRequest,
    root: Path,
    prior: dict[str, Any],
    documents: dict[Path, bytes],
    matched_planner: _PlannerVersion,
    checkpoint_dir: Path,
    *,
    old_estimator_fields: bool,
    cell_limit: int | None = None,
    require_unambiguous: bool = True,
) -> tuple[Path, dict[str, Any]] | None:
    """Select collection hardware from a fully verified rendering, including during repair."""
    recorded_reason = prior.get("fpm", {}).get("prefix_caching_reason")
    if not isinstance(recorded_reason, str):
        recorded_reason = None
    if saved.fpm_profile is not None and saved.system_spec is None:
        from aisim_core.sdk.system_spec import parse_system_spec_yaml

        campaign_hardware = root / "systems" / f"{saved.identity.gpu}.yaml"
        # The verified generated bytes remain available when overwrite repairs
        # a missing YAML. Never substitute the collector's SDK override for them.
        campaign_spec = parse_system_spec_yaml(documents[campaign_hardware.relative_to(root)])
        if matched_planner <= _PlannerVersion.BEFORE_CAMPAIGN_HARDWARE:
            # Capacity-only historical renderings cannot distinguish node layouts.
            # Vary the source within the matched presentation: a CLI rename or
            # an older cache bound must not hide an otherwise matching candidate.
            # Retained collection placement, then verified probe placement,
            # disambiguates otherwise matching sources.
            candidates = []
            for planner in (_PlannerVersion.BEFORE_OFFLINE_HARDWARE, _PlannerVersion.BEFORE_CAMPAIGN_HARDWARE):
                try:
                    hardware = (
                        _legacy_hardware_path(saved)
                        if planner == _PlannerVersion.BEFORE_OFFLINE_HARDWARE
                        else campaign_hardware
                    )
                except _MissingLegacyHardware:
                    # This is an alternative to an already verified rendering.
                    # Required legacy sources still fail during verification above.
                    continue
                try:
                    spec = campaign_spec
                    if hardware != campaign_hardware:
                        spec = parse_system_spec_yaml(hardware.read_bytes())
                except ValueError:
                    continue  # Duplicate keys cannot qualify an alternative hardware candidate.
                try:
                    rendered, _ = _plan_documents(
                        saved,
                        root,
                        planner=matched_planner,
                        recorded_reason=recorded_reason,
                        memory_system_spec=spec,
                        refresh_validation=prior.get("validation_planner") == "current",
                        old_estimator_fields=old_estimator_fields,
                    )
                except ValueError as exc:
                    if not _pool_refusal(exc):
                        raise
                    continue
                if rendered == prior:
                    from collector.fpm_forward.runtime_probe import _node_layout

                    try:
                        _node_layout(
                            saved.worker_gpus, _collection_hardware_spec(hardware, saved.identity.gpu, system_spec=spec)
                        )
                    except ValueError:
                        continue  # A capacity match may still be impossible to place.
                    retained = _retained_collector_hardware_matches(
                        root,
                        hardware,
                        checkpoint_dir,
                        system=saved.identity.gpu,
                        system_spec=spec,
                        cell_limit=cell_limit,
                    )
                    if retained is False or (
                        retained is None
                        and not saved.profile_deployment().resources.memory_ready
                        and hardware != campaign_hardware
                    ):
                        continue
                    candidates.append((hardware, spec))
            if not candidates:
                raise ValueError("no hardware candidate matches the retained legacy collection")
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) == 2:
                layouts = [
                    _node_layout(
                        saved.worker_gpus, _collection_hardware_spec(path, saved.identity.gpu, system_spec=spec)
                    )
                    for path, spec in candidates
                ]
                if layouts[0] != layouts[1]:
                    if not require_unambiguous:
                        # Repair keeps the verified generated bytes and never
                        # launches workers. Either archive-compatible source
                        # suffices after a publication reclaims its placement.
                        return candidates[0]
                    from collector.fpm_forward.runtime_probe import probe_node_layout

                    from .runtime import runtime_probe_manifest, verify_runtime_profile

                    manifest = runtime_probe_manifest(saved)
                    result = verify_runtime_profile(saved) if manifest is not None else None
                    if result is None:
                        raise ValueError(
                            "legacy plan hardware node layout is ambiguous; accept a matching runtime probe "
                            "or regenerate in a new output directory"
                        )
                    layout = probe_node_layout(
                        result["provenance"], Path(manifest["observations_index"]).parent, saved.worker_gpus
                    )
                    if layout not in layouts:
                        raise ValueError("legacy plan hardware node layout differs from the accepted runtime probe")
                    return candidates[layouts.index(layout)]
        if (
            matched_planner <= _PlannerVersion.BEFORE_OFFLINE_HARDWARE
            and saved.profile_deployment().resources.memory_ready
        ):
            hardware = _legacy_hardware_path(saved)
            return hardware, parse_system_spec_yaml(hardware.read_bytes())
        return campaign_hardware, campaign_spec


def _check_interrupted_plan(request: SupportRequest, root: Path, documents: dict[Path, bytes]) -> None:
    """Require intact inputs before completing a plan whose manifest was never written."""

    try:
        saved = SupportRequest.from_yaml(root / "request.yaml")
    except (OSError, ValueError) as exc:
        raise ValueError(f"saved request in {root} was modified or cannot be read") from exc
    if saved != request:
        raise ValueError(f"saved request identity in {root} differs from the requested plan")
    for relative, content in documents.items():
        destination = root / relative
        if destination.exists() and (not destination.is_file() or destination.read_bytes() != content):
            raise ValueError(f"generated plan input {destination} was modified; choose a new output directory")


def create_plan(request: SupportRequest, output_dir: str | Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Write a plan or safely refresh validation inputs for the same collection."""

    root = Path(output_dir).expanduser().resolve()
    # Validate a fresh request before creating any output. Existing campaigns
    # must first identify their historical rendering, which may fit an older bound.
    fresh = _plan_documents(request, root) if not root.exists() else None
    root.mkdir(parents=True, exist_ok=True)
    with plan_lock(root):
        _check_paths(root)
        nonempty = any(path.name != _LOCK_NAME for path in root.iterdir())
        checkpoint_dirs = set()
        planner = _PlannerVersion.CURRENT
        if nonempty:
            if not overwrite:
                raise ValueError(f"output directory {root} is nonempty; use overwrite only for the same collection")
            saved, prior, verified_documents, matched_planner, old_fields = _verified_plan_documents(
                request, root, allow_missing=True
            )
            checkpoints = root / "fpm-checkpoint"
            checkpoint_dirs = {
                checkpoint.parent
                for name in ("fpm_forward.json", "fpm_forward_smoke.json")
                for checkpoint in checkpoints.rglob(name)
                if checkpoint.is_file()
            }
            if checkpoint_dirs:
                # Retain collection admission and command encoding, while replay
                # pilots use the current validation rules on every overwrite.
                planner = matched_planner
        plan, documents = (
            fresh if fresh is not None else _plan_documents(request, root, planner=planner, refresh_validation=True)
        )
        if checkpoint_dirs:
            hardware = Path("systems") / f"{request.identity.gpu}.yaml"
            if yaml.safe_load(verified_documents[hardware]) != yaml.safe_load(documents[hardware]):
                raise ValueError(
                    "overwrite would change the hardware or memory binding of retained collection; "
                    "keep the saved plan or choose a new output directory"
                )
            archives = root / "fpm-artifacts"
            has_archive = any(archives.glob("*/collection-plan.json")) or any(
                archives.glob("*/smoke/collection-plan.json")
            )
            if request.fpm_profile is not None and has_archive:
                for checkpoint_dir in sorted(checkpoint_dirs):
                    selected = _verified_collection_hardware(
                        saved,
                        root,
                        prior,
                        verified_documents,
                        matched_planner,
                        checkpoint_dir,
                        old_estimator_fields=old_fields,
                        require_unambiguous=False,
                    )
                    hardware_path, spec = selected or (root / hardware, yaml.safe_load(documents[hardware]))
                    if (
                        _retained_collector_hardware_matches(
                            root, hardware_path, checkpoint_dir, system=request.identity.gpu, system_spec=spec
                        )
                        is False
                    ):
                        raise ValueError(
                            "overwrite would change the hardware binding of retained collection; "
                            "keep the saved plan or choose a new output directory"
                        )
        # Inspect every generated file before writing any file. Existing data,
        # checkpoints and results are never replaced or deleted. Only verified
        # generated inputs may change after an evaluation-only request edit.
        pending: dict[Path, bytes] = {}
        for relative, content in documents.items():
            destination = root / relative
            if destination.is_symlink():
                raise ValueError(f"refusing symlinked plan output {destination}")
            if not destination.exists() or destination.read_bytes() != content:
                pending[relative] = content
        for relative, content in pending.items():
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                with destination.open("xb") as handle:
                    handle.write(content)
            else:
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
                        temporary = Path(handle.name)
                        handle.write(content)
                    os.replace(temporary, destination)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        (root / "systems/data").mkdir(parents=True, exist_ok=True)
    return plan
