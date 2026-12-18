# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent native sweep repetitions with auditable measurement evidence.

AISim selects coordinates already measured by the source campaign. Dynamo
owns their admission and execution through its existing explicit-point API:
https://github.com/ai-dynamo/dynamo/blob/b83b1d9304ebfc624709ac46db32b1b6f1ff1615/components/src/dynamo/vllm/benchmark_points.py
No runtime scheduler implementation is copied or replaced here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import tempfile
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from aisim.fpm_contract import FPM_MANIFEST_FILENAME, validate_fpm_k8s_placement

from . import planner
from .capabilities import ModelCapabilityProfile, ResolvedDTypeProfile
from .config import (
    FPMCollectionOptions,
    archive_generator_overrides,
    resolve_archived_generator_overrides,
)
from .execution_evidence import _deployment_hashes, file_evidence, inspect_execution_evidence
from .glm53flash_points import GLM_SMOKE_MANIFEST
from .measurement_evidence import compare_measurements, extract_measurement_evidence
from .memory_admission import DTypeMemoryEstimate, TopologyMemoryDecision
from .model_capability import ResolvedModelConfig
from .native_artifact import (
    PRODUCER_RECEIPT_FILENAME,
    NativeCollection,
    NativePointMeasurement,
    _rank_artifacts,
    _replace_producer_receipt,
    select_native_measurements,
    validate_native_collection,
)
from .planner import BackendPolicy, FPMCollectionPlan, _canonical_hash, _hash_stable_admission
from .private_inputs import RECEIPT, is_native_result, private_delivery_path, private_values, reclaim_delivery
from .runner import (
    CHECKPOINT_SCHEMA,
    FPM_RECOVERABLE_STATUSES,
    _atomic_json,
    _cell_runner,
    _file_manifest,
    _file_metadata,
    _profile_free_system_spec,
    _recover_completed_attempt,
    _render_cell,
    _sweep_slurm_delivery,
    _validate_points_receipts,
    run_collection,
)
from .runtime_memory import cell_from_dict, validate_saved_plan
from .types import ParallelTopology

PLAN_FILENAME = "repeatability-plan.json"
REPORT_FILENAME = "repeatability.json"
AGGREGATE_FILENAME = "repeatability-aggregate.json"
_LAUNCH_FILES = ("generator-request.json", "run.sh", "fpm_env.sh", "collector-runtime-env.sh")


class _IncompleteSample(ValueError):
    pass


def load_repeatability_deployment(
    source_campaign_dir: str | Path,
    *,
    resolve_environment: bool = False,
    saved_plan: dict | None = None,
    saved_overrides: bytes | None = None,
) -> dict[str, Any]:
    """Load the archived effective deployment inputs and verify their plan hash."""
    root = Path(source_campaign_dir).expanduser().resolve()
    path = root / "generator-overrides.json"
    if not path.is_file():
        raise ValueError(
            "source campaign lacks archived generator-overrides.json; supply the original explicit "
            "deployment inputs and verify their generator_config_sha256, or collect a new source campaign"
        )
    overrides = json.loads(path.read_bytes() if saved_overrides is None else saved_overrides)
    saved = json.loads((root / "collection-plan.json").read_text()) if saved_plan is None else saved_plan
    validate_saved_plan(saved)
    if not isinstance(overrides, dict):
        raise ValueError("archived deployment inputs must be an object")
    if not isinstance(overrides.get("K8sConfig", {}), dict):
        raise ValueError("archived K8sConfig must be an object")
    archive_generator_overrides(overrides)  # Validate before inspecting entry fields.
    references = any("value_from_env" in item for item in overrides.get("K8sConfig", {}).get("extra_env", []) or [])
    hashes = _deployment_hashes(overrides)
    # A resumed historical plan can retain its original literal-value hash
    # while its archive is upgraded to references. Reconstruct that hash only
    # with verified caller values; never trust a hash declared by the archive.
    if saved["generator_config_sha256"] not in hashes:
        resolved = resolve_archived_generator_overrides(overrides) if references else overrides
        if saved["generator_config_sha256"] not in _deployment_hashes(resolved):
            raise ValueError("archived deployment inputs differ from the source plan")
        return resolved
    if references and resolve_environment:
        return resolve_archived_generator_overrides(overrides)
    return overrides


def load_repeatability_source(source_campaign_dir: str | Path, *, saved_plan: dict | None = None) -> FPMCollectionPlan:
    """Load an exact archived runnable plan without resolving models or hardware.

    Deployment-only Generator inputs are supplied separately to run_repeatability
    and checked against the source's frozen generator_config_sha256. This loader
    never upgrades historical schemas or applies new planning defaults silently.
    """
    path = Path(source_campaign_dir).expanduser().resolve() / "collection-plan.json"
    saved = json.loads(path.read_text()) if saved_plan is None else saved_plan
    validate_saved_plan(saved)
    if saved["backend"] != "vllm":
        # The comparison reads Dynamo's vLLM measurement and execution evidence, which no other producer writes.
        raise ValueError(
            f"repeatability validation supports only vLLM campaigns; the source has backend {saved['backend']!r}"
        )
    if saved["schema_version"] != 11:
        raise ValueError(
            "repeatability execution requires a schema-v11 source campaign; historical data stays readable"
        )
    raw_options = saved["options"]
    option_names = {item.name for item in fields(FPMCollectionOptions)}
    options = {name: raw_options[name] for name in option_names if name in raw_options}
    for name, value in list(options.items()):
        if isinstance(value, list):
            options[name] = tuple(value)
    sampling = raw_options["prefill_sampling"]
    options.update(
        warmup_iterations=raw_options["global_warmup_iterations"],
        max_prefill_isl=sampling["max_isl"],
        max_prefill_batch_size=sampling["max_batch_size"],
        max_prefill_cudagraph_size=sampling["max_cudagraph_capture_size"],
        prefill_cudagraph_policy=sampling.get("cudagraph_policy", "explicit"),
    )
    if points := raw_options.get("benchmark_points"):
        options.update(
            benchmark_points_json=json.dumps(points["payload"], sort_keys=True, separators=(",", ":")),
            benchmark_points_sha256=points["sha256"],
            # A list that the planner generated names its generator and its drop counts. A user file has neither.
            benchmark_points_origin=points.get("origin"),
            benchmark_points_dropped_json=(
                json.dumps(points["dropped"], sort_keys=True, separators=(",", ":")) if "dropped" in points else None
            ),
        )
    capability = copy.deepcopy(saved["capability"])
    config = capability.pop("model_config")
    dtype = capability.pop("dtype")
    dtype["kv_cache_dtypes"] = tuple(dtype["kv_cache_dtypes"])
    resolved_dtype = ResolvedDTypeProfile(**dtype)
    resolved_capability = ModelCapabilityProfile(
        **capability,
        dtype=resolved_dtype,
        model_config=ResolvedModelConfig(
            config["payload"], source_kind=config["source_kind"], source_reference=str(path)
        ),
    )
    admissions = []
    for item in saved["topology_memory_admission"]:
        envelope = item["activation_envelope"]
        estimates = []
        for estimate in item["estimates"]:
            estimates.append(
                DTypeMemoryEstimate(**{key: value for key, value in estimate.items() if key != "headroom_bytes"})
            )
        admissions.append(
            TopologyMemoryDecision(
                topology=ParallelTopology(**item["topology"]),
                disposition=item["disposition"],
                source=item["source"],
                reason=item["reason"],
                estimates=tuple(estimates),
                max_new_tokens=envelope.get("requested_prefill_tokens", envelope.get("max_new_tokens")),
                max_batch_size=envelope["max_batch_size"],
                profile_max_num_tokens=envelope.get("max_num_tokens"),
            )
        )
    raw_dtype = dict(saved["dtype_profile"])
    raw_dtype["kv_cache_dtypes"] = tuple(raw_dtype["kv_cache_dtypes"])
    plan = FPMCollectionPlan(
        **{
            name: saved[name]
            for name in ("backend", "model_path", "system", "aic_revision", "generator_config_sha256", "sha256")
        },
        options=FPMCollectionOptions(**options),
        capability=resolved_capability,
        dtype_profile=ResolvedDTypeProfile(**raw_dtype),
        topologies=tuple(
            ParallelTopology(**{key: value for key, value in item.items() if key != "strategy"})
            for item in saved["topologies"]
        ),
        topology_memory_admission=tuple(admissions),
        backend_policies=tuple(BackendPolicy(**item) for item in saved["backend_policies"]),
        cells=tuple(cell_from_dict(item) for item in saved["cells"]),
        _fpm_profile_json=json.dumps(saved["fpm_profile"]) if "fpm_profile" in saved else None,
        _runtime_observation_json=json.dumps(saved["runtime_observation"]) if "runtime_observation" in saved else None,
        runtime_backend_version=saved.get("runtime_backend_version"),
        backend_version=saved.get("backend_version"),
        _system_spec_json=json.dumps(saved["system_spec"]) if "system_spec" in saved else None,
        _legacy_runtime_memory_policy_json=(
            json.dumps(saved["runtime_memory_policy"])
            if "runtime_backend_version" not in saved and "runtime_memory_policy" in saved
            else None
        ),
    )
    if plan.to_dict() != saved:
        raise ValueError("saved repeatability source cannot be reconstructed exactly by this collector version")
    return plan


def _coordinates(point: dict[str, Any]) -> dict[str, Any]:
    coordinates = {key: point[key] for key in ("batch_size", "total_kv_read_tokens")}
    if point["point_type"] == "prefill":
        coordinates["total_prefill_tokens"] = point["total_prefill_tokens"]
        for key in ("partition", "rows"):
            if point.get(key) is not None:
                coordinates[key] = point[key]
    return coordinates


def _point_key(point: dict[str, Any]) -> str:
    return _canonical_hash(_coordinates(point))


def _regime(measurement: NativePointMeasurement) -> tuple[Any, ...]:
    point = measurement.point
    return (
        measurement.kv_seed_regime,
        point.get("expected_cudagraph_mode"),
        point.get("expected_capture_size"),
        point.get("padding_tokens"),
    )


def _select_points(collection: NativeCollection, limit: int | None, *, cell_id: str) -> list[dict[str, Any]]:
    """Cover extremes and regime/boundary representatives with a fixed budget."""
    points = sorted(
        select_native_measurements(collection, cell_id=cell_id),
        key=lambda item: (
            item.point["batch_size"],
            item.point["total_prefill_tokens"],
            item.point["total_kv_read_tokens"],
            _point_key(item.point),
        ),
    )
    if len({_point_key(item.point) for item in points}) != len(points):
        raise ValueError("repeatability requires unique native coordinates; duplicate regimes cannot be blended")
    roles: list[set[str]] = [set() for _ in points]
    axes = {
        "batch": [item.point["batch_size"] for item in points],
        "kv_per_request": [item.point["total_kv_read_tokens"] / item.point["batch_size"] for item in points],
        "new_tokens": [item.point["total_prefill_tokens"] for item in points],
    }
    for name, values in axes.items():
        for index, value in enumerate(values):
            for label, edge in (("minimum", min(values)), ("maximum", max(values))):
                if value == edge:
                    roles[index].add(f"{name}_{label}")
    for index, item in enumerate(points):
        roles[index].add(f"regime:{item.kv_seed_regime or 'unreported'}:{item.point.get('expected_cudagraph_mode')}")
    # Select the first and last observed capture boundary with neighbours that
    # actually exist in this grid. We do not invent new coordinates or promise
    # every capture size is represented by a bounded subset.
    token_axis = [item.point["total_prefill_tokens"] or item.point["batch_size"] for item in points]
    captures = sorted({value for item in points if (value := item.point.get("expected_capture_size")) is not None})
    for boundary in sorted(set(captures[:1] + captures[-1:])):
        for label, values in (
            ("below", [value for value in token_axis if value < boundary]),
            ("at", [value for value in token_axis if value == boundary]),
            ("above", [value for value in token_axis if value > boundary]),
        ):
            if not values:
                continue
            target = max(values) if label == "below" else min(values)
            for index, value in enumerate(token_axis):
                if value == target:
                    roles[index].add(f"capture_{boundary}_{label}")
    uncovered = set().union(*roles) if limit is not None else set()
    selected = set() if limit is not None else set(range(len(points)))
    while uncovered:
        index = max(range(len(points)), key=lambda index: (len(roles[index] & uncovered), -index))
        if len(selected) == limit:
            raise ValueError(
                f"repeatability max_points_per_cell={limit} cannot cover observed regimes/extremes; "
                f"increase the bound (uncovered: {sorted(uncovered)})"
            )
        selected.add(index)
        uncovered -= roles[index]
    # Fill remaining slots evenly across the sorted native grid. Every sample
    # remains a measured point, including when the source grid itself is small.
    target_count = min(limit, len(points)) if limit is not None else len(points)
    candidates = [round(index * (len(points) - 1) / max(1, target_count - 1)) for index in range(target_count)]
    for index in [*candidates, *range(len(points))]:
        if len(selected) >= target_count:
            break
        selected.add(index)
    return [
        {
            "key": _point_key(points[index].point),
            "coordinates": _coordinates(points[index].point),
            "source_point": points[index].point,
            "source_wall_time_seconds": max(value for _, value in points[index].rank_wall_times),
            "source_rank_wall_times": [list(value) for value in points[index].rank_wall_times],
            "kv_seed_regime": points[index].kv_seed_regime,
            "selection_reasons": sorted(roles[index]) if limit is not None else ["full_native_sweep"],
        }
        for index in sorted(selected)
    ]


def freeze_repeatability_plan(
    source_plan: FPMCollectionPlan,
    source_campaign_dir: str | Path,
    source_checkpoint_path: str | Path,
    *,
    samples: int = 5,
    max_points_per_cell: int = 12,
    cv_threshold: float = 0.05,
    comparison_mode: str = "full_grid",
    max_attempts_per_sample: int = 2,
    source_agreement_threshold: float = 0.05,
    observation_evidence_version: int = 2,
    bind_source_placement: bool = True,
) -> dict[str, Any]:
    """Inspect validated source artifacts and return a deterministic frozen plan."""
    if type(observation_evidence_version) is not int or observation_evidence_version not in {1, 2}:
        raise ValueError("unsupported repeatability observation evidence version")
    if type(samples) is not int or samples < 2:
        raise ValueError("repeatability samples must be an integer >= 2")
    if type(max_points_per_cell) is not int or max_points_per_cell < 1:
        raise ValueError("repeatability max_points_per_cell must be a positive integer")
    if type(cv_threshold) not in (int, float) or not math.isfinite(cv_threshold) or cv_threshold < 0:
        raise ValueError("repeatability cv_threshold must be finite and nonnegative")
    if comparison_mode not in {"full_grid", "bounded"}:
        raise ValueError("repeatability comparison_mode must be full_grid or bounded")
    if type(max_attempts_per_sample) is not int or max_attempts_per_sample < 1:
        raise ValueError("repeatability max_attempts_per_sample must be a positive integer")
    if (
        type(source_agreement_threshold) not in (int, float)
        or not math.isfinite(source_agreement_threshold)
        or source_agreement_threshold < 0
    ):
        raise ValueError("repeatability source_agreement_threshold must be finite and nonnegative")
    root = Path(source_campaign_dir).expanduser().resolve()
    checkpoint_path = Path(source_checkpoint_path).expanduser().resolve()
    saved = json.loads((root / "collection-plan.json").read_text())
    validate_saved_plan(saved)
    if saved != source_plan.to_dict():
        raise ValueError("repeatability source plan differs from the saved campaign; reuse its exact frozen inputs")
    checkpoint = json.loads(checkpoint_path.read_text())
    if checkpoint.get("schema") != CHECKPOINT_SCHEMA or checkpoint.get("plan_sha256") != source_plan.sha256:
        raise ValueError("repeatability source checkpoint does not match its campaign")
    cells = []
    for cell in source_plan.cells:
        entry = checkpoint.get("cells", {}).get(cell.cell_id, {})
        if entry.get("status") != "passed" or not entry.get("attempt_id"):
            raise ValueError(f"repeatability requires a passed source cell: {cell.cell_id}")
        smoke = entry.get("smoke_manifest") == GLM_SMOKE_MANIFEST
        if smoke and comparison_mode == "full_grid":
            # A full_grid sample keeps the options of the source and runs without smoke, so it stages the whole list
            # and can never measure exactly the frozen coordinates of the subset.
            raise ValueError(
                f"repeatability source cell {cell.cell_id}: a smoke collection measured a subset of its point list, "
                "and a full_grid repeatability run stages the full list: use --repeatability-comparison-mode "
                "bounded, or a formal collection as the source"
            )
        cell_dir = root / "cells" / cell.cell_id
        collection = validate_native_collection(
            cell,
            cell_dir / "raw",
            expected_plan_sha256=source_plan.sha256,
            expected_attempt_id=entry["attempt_id"],
            deployment=source_plan.deployment_profile(cell),
        )
        _validate_points_receipts(
            source_plan,
            cell,
            cell_dir / "raw",
            entry["attempt_id"],
            smoke=smoke,
        )
        selected = _select_points(
            collection, max_points_per_cell if comparison_mode == "bounded" else None, cell_id=cell.cell_id
        )
        capture_sizes = sorted(
            {value for item in collection.points if (value := item.point.get("expected_capture_size")) is not None}
        )
        selected_boundaries = (
            sorted(set(capture_sizes[:1] + capture_sizes[-1:])) if comparison_mode == "bounded" else capture_sizes
        )
        manifest = {"schema_version": 3, "prefill": [], "decode": []}
        manifest[cell.workload_kind] = [item["coordinates"] for item in selected]
        placement = _freeze_source_placement(source_plan, cell, cell_dir) if bind_source_placement else None
        execution = inspect_execution_evidence(
            cell, cell_dir / "raw", collection, plan=source_plan, evidence_version=observation_evidence_version
        )
        if placement is not None and (placement["layout"] is None or placement["manifest"] is None):
            # Archives may omit launch files outside their original evidence
            # scope. Keep their diagnostics readable without qualifying or
            # launching a new population on unverified placement.
            execution["missing_evidence"] = [
                *execution.get("missing_evidence", []),
                "source placement evidence is unavailable",
            ]
            if execution["status"] == "qualified":
                execution["status"] = "incomplete"
        cells.append(
            {
                "cell_id": cell.cell_id,
                "phase": cell.workload_kind,
                "source_attempt_id": collection.collector_attempt_id,
                "source_runtime_run_id": collection.runtime_run_id,
                "source_measurement": extract_measurement_evidence(
                    cell_dir / "raw", collection, evidence_version=observation_evidence_version
                ),
                "source_point_count": len(collection.points),
                "points": selected,
                "selection_coverage": {
                    "covered_strata": sorted({reason for point in selected for reason in point["selection_reasons"]}),
                    "uncovered_strata": [],
                    "observed_expected_capture_sizes": capture_sizes,
                    "selected_capture_boundaries": selected_boundaries,
                    "unselected_capture_boundaries": sorted(set(capture_sizes) - set(selected_boundaries)),
                },
                "benchmark_points": manifest,
                "source_files": _file_manifest(cell_dir / "raw"),
                "source_launch": {
                    name: file_evidence(cell_dir / name) if (cell_dir / name).is_file() else None
                    for name in _LAUNCH_FILES
                },
                **({"source_placement": placement} if bind_source_placement else {}),
                "execution": execution,
            }
        )
    payload = {
        **({"observation_evidence_version": 2} if observation_evidence_version == 2 else {}),
        "schema_name": "aisimulate_fpm_repeatability_plan",
        "schema_version": 2,
        "source_plan_sha256": source_plan.sha256,
        "source_campaign_dir": str(root),
        "source_checkpoint": file_evidence(checkpoint_path),
        "source_deployment": file_evidence(root / "generator-overrides.json")
        if (root / "generator-overrides.json").is_file()
        else None,
        "policy": {
            "samples": samples,
            "max_points_per_cell": max_points_per_cell,
            "cv_threshold": cv_threshold,
            "comparison_mode": comparison_mode,
            "max_attempts_per_sample": max_attempts_per_sample,
            "source_agreement_threshold": source_agreement_threshold,
        },
        "sampling": "independent_native_full_sweep_launches"
        if comparison_mode == "full_grid"
        else "independent_native_subset_launches",
        "cells": cells,
    }
    return {**payload, "sha256": _canonical_hash(payload)}


def _subset_plan(
    source: FPMCollectionPlan, selected: dict[str, Any], *, comparison_mode: str = "bounded"
) -> FPMCollectionPlan:
    canonical = json.dumps(selected["benchmark_points"], sort_keys=True, separators=(",", ":"))
    options = replace(
        source.options,
        benchmark_points_json=canonical,
        benchmark_points_sha256=_canonical_hash(selected["benchmark_points"]),
        # A bounded sample is not the list that a generator produced, so it is labeled and staged as an explicit list.
        benchmark_points_origin=None,
        benchmark_points_dropped_json=None,
    )
    if comparison_mode == "full_grid":
        options = source.options
    plan = replace(
        source, options=options, cells=tuple(cell for cell in source.cells if cell.cell_id == selected["cell_id"])
    )
    # Use the ordinary collection-plan hash contract so existing native readers
    # can independently validate every sample campaign.
    payload = {
        "backend": plan.backend,
        "model_path": plan.model_path,
        "system": plan.system,
        "aic_revision": plan.aic_revision,
        "generator_config_sha256": plan.generator_config_sha256,
        "options": options.to_dict(),
        "capability": plan.capability.to_dict(),
        "dtype_profile": plan.dtype_profile.to_dict(),
        "point_generation": "dynamo_native_self_benchmark",
        "topology_memory_admission": [_hash_stable_admission(item) for item in plan.topology_memory_admission],
        "topologies": [item.to_dict() for item in plan.topologies],
        "policies": [item.to_dict() for item in plan.backend_policies],
        "cells": [cell.to_dict() for cell in plan.cells],
    }
    serialized = plan.to_dict()
    for key in (
        "fpm_profile",
        "system_spec",
        "runtime_memory_policy",
        "runtime_observation",
        "runtime_backend_version",
        "backend_version",
    ):
        if key in serialized:
            payload[key] = serialized[key]
    return replace(plan, sha256=_canonical_hash(payload))


def _worker_identity(evidence):
    return sorted(
        [
            {
                key: worker[key]
                for key in (
                    "dp_rank",
                    "tp_rank",
                    "pp_rank",
                    "backend_version",
                    "attention_groups",
                    "graph_config",
                    "resolved_config",
                )
            }
            for worker in evidence["observed_workers"]
        ],
        key=lambda worker: (worker["dp_rank"], worker["tp_rank"], worker["pp_rank"]),
    )


def _sample_evidence(plan: FPMCollectionPlan, selected: dict[str, Any], directory: Path) -> dict[str, Any]:
    checkpoint = json.loads((directory / "checkpoint" / "fpm_forward.json").read_text())
    cell = plan.cells[0]
    entry = checkpoint.get("cells", {}).get(cell.cell_id, {})
    if entry.get("status") not in {"passed", "cleanup_failed", *FPM_RECOVERABLE_STATUSES} or not entry.get(
        "attempt_id"
    ):
        raise _IncompleteSample("repeatability sample collector checkpoint is not complete")
    if checkpoint.get("schema") != CHECKPOINT_SCHEMA or checkpoint.get("plan_sha256") != plan.sha256:
        raise ValueError("repeatability sample collector checkpoint identity changed")
    root = directory / "artifacts" / plan.sha256[:16] / "cells" / cell.cell_id
    rank_payloads = _rank_artifacts(root / "raw")
    if not rank_payloads or len(rank_payloads) < cell.topology.dp:
        raise _IncompleteSample("repeatability sample is missing native rank artifacts")
    collection = validate_native_collection(
        cell,
        root / "raw",
        expected_plan_sha256=plan.sha256,
        expected_attempt_id=entry["attempt_id"],
        deployment=plan.deployment_profile(cell),
    )
    _validate_points_receipts(plan, cell, root / "raw", entry["attempt_id"])
    canonical = select_native_measurements(collection, cell_id=cell.cell_id)
    actual = {_point_key(item.point): item for item in canonical}
    expected = {item["key"]: item for item in selected["points"]}
    if len(actual) != len(canonical) or set(actual) != set(expected):
        raise ValueError("repeatability runtime did not measure exactly the frozen coordinates")
    for key, item in actual.items():
        original = expected[key]
        original_measurement = NativePointMeasurement(
            point=original["source_point"],
            rank_wall_times=(),
            kv_seed_regime=original["kv_seed_regime"],
        )
        if _regime(item) != _regime(original_measurement):
            raise ValueError(f"repeatability execution/seed regime changed for point {key}")
    evidence_version = selected["source_measurement"]["schema_version"]
    execution = inspect_execution_evidence(cell, root / "raw", collection, plan=plan, evidence_version=evidence_version)
    if selected["execution"]["status"] == execution["status"] == "qualified" and _worker_identity(
        execution
    ) != _worker_identity(selected["execution"]):
        raise ValueError("repeatability observed attention backend, graph or runtime configuration changed")
    return {
        "collector_status": entry["status"],
        "collector_error": {key: entry[key] for key in ("error_type", "error") if key in entry},
        "cleanup_error": entry.get("cleanup_error"),
        "attempt_id": collection.collector_attempt_id,
        "runtime_run_id": collection.runtime_run_id,
        "runtime_grid_digest": collection.runtime_grid_digest,
        "measurement": extract_measurement_evidence(root / "raw", collection, evidence_version=evidence_version),
        # Repeats compare latency only. A plan with measure_power runs each
        # attempt's own power window, but power is never compared or combined
        # across attempts.
        "points": {
            key: {
                "wall_time_seconds": max(value for _, value in item.rank_wall_times),
                "rank_wall_times": [list(value) for value in item.rank_wall_times],
                "point": item.point,
                "kv_seed_regime": item.kv_seed_regime,
            }
            for key, item in actual.items()
        },
        "raw_files": _file_manifest(root / "raw"),
        "launch": {name: file_evidence(root / name) if (root / name).is_file() else None for name in _LAUNCH_FILES},
        "execution": execution,
    }


def _source_node_layout(cell, directory):
    # The launcher is already part of schema-v2's frozen source_launch. Unlike
    # the live Kubernetes manifest, it remains available in existing archives.
    counts = re.findall(r"^export FPM_NODE_COUNT=(.*)$", (directory / "fpm_env.sh").read_text(), re.MULTILINE)
    if len(counts) != 1 or re.fullmatch(r"[1-9][0-9]*", counts[0]) is None or cell.topology.total_gpus % int(counts[0]):
        raise ValueError("repeatability source launcher has invalid node layout")
    nodes = int(counts[0])
    return {"nodes": nodes, "gpus_per_node": cell.topology.total_gpus // nodes}


def _freeze_source_placement(plan, cell, directory):
    from .runtime_probe import _node_layout, _rendered_node_layout

    layout = _source_node_layout(cell, directory) if (directory / "fpm_env.sh").is_file() else None
    manifest = directory / FPM_MANIFEST_FILENAME
    raw = manifest.read_bytes() if manifest.is_file() else None
    rendered = _rendered_node_layout(cell.topology.total_gpus, manifest, raw=raw) if raw is not None else None
    if layout is not None and (
        (rendered is not None and rendered != layout)
        or (plan.system_spec is not None and _node_layout(cell.topology.total_gpus, plan.system_spec) != layout)
    ):
        raise ValueError("repeatability source manifest node layout differs from its frozen launcher or hardware")
    return {"layout": layout, "manifest": file_evidence(manifest, raw) if raw is not None else None}


def _verify_source_placement(plan, selected, source):
    cell = plan.cells[0]
    directory = source / "cells" / cell.cell_id
    placement = selected.get("source_placement")
    if placement is not None and (placement["layout"] is None or placement["manifest"] is None):
        raise ValueError("repeatability launch requires retained source placement evidence")
    if file_evidence(directory / "fpm_env.sh") != selected["source_launch"]["fpm_env.sh"]:
        raise ValueError("repeatability source launcher changed")
    layout = _source_node_layout(cell, directory)
    if "source_placement" in selected:
        placement = selected["source_placement"]
        if layout != placement["layout"] or file_evidence(directory / FPM_MANIFEST_FILENAME) != placement["manifest"]:
            raise ValueError("repeatability source placement evidence changed")
    return layout


def _verify_sample_placement(plan, selected, directory, source):
    from .runtime_probe import _rendered_node_layout

    if "source_placement" not in selected and selected["source_launch"].get("fpm_env.sh") is None:
        # Offline assessment preserves the original archive's evidence scope.
        # Launching a new sample still requires _verify_source_placement below.
        return
    cell = plan.cells[0]
    sample = directory / "artifacts" / plan.sha256[:16] / "cells" / cell.cell_id
    if "source_placement" not in selected and not (sample / "fpm_env.sh").exists():
        return  # Older sample evidence also allowed an absent launcher.
    wanted = _verify_source_placement(plan, selected, source)
    layouts = [_source_node_layout(cell, sample)]
    if "source_placement" in selected:
        layouts.append(_rendered_node_layout(cell.topology.total_gpus, sample / FPM_MANIFEST_FILENAME))
    if any(layout != wanted for layout in layouts):
        raise ValueError("repeatability sample node layout differs from the retained source render")


def _record_sample_evidence(plan, selected, directory, frozen, report, attempt):
    evidence = _sample_evidence(plan, selected, directory)
    _verify_sample_placement(plan, selected, directory, Path(frozen["source_campaign_dir"]))
    used_attempts = {cell["source_attempt_id"] for cell in frozen["cells"]}
    used_runs = {cell["source_runtime_run_id"] for cell in frozen["cells"]}
    for entries in report["samples"].values():
        for entry in entries:
            for prior in entry["attempts"]:
                if prior.get("evidence"):
                    used_attempts.add(prior["evidence"]["attempt_id"])
                    used_runs.add(prior["evidence"]["runtime_run_id"])
    if evidence["runtime_run_id"] in used_runs:
        raise ValueError("repeatability reused a runtime run instead of an independent launch")
    if evidence["attempt_id"] in used_attempts:
        raise ValueError("repeatability reused a collector attempt instead of an independent launch")
    attempt["evidence"] = evidence
    if evidence["execution"]["status"] == "failed":
        attempt.update(
            status="failed",
            failure_kind="validation_failed",
            error="runtime execution evidence contradicts the frozen source",
        )
    elif evidence["collector_status"] == "cleanup_failed" or evidence["cleanup_error"] is not None:
        attempt.update(status="failed", failure_kind="cleanup_failed", error=evidence["cleanup_error"])
    elif evidence["collector_status"] in FPM_RECOVERABLE_STATUSES:
        attempt.update(
            status="failed",
            failure_kind="postprocessing_failed",
            error="complete native measurement retained; CPU-only post-processing recovery is required before "
            "qualification or further launches; GPU replacement is disabled",
        )
    elif not attempt.get("errors"):
        attempt["status"] = "passed"


def _retry_sample_cleanup(plan, selected, directory, attempt, generator_overrides):
    """Retry teardown alone, preserving the original measurement and checkpoint."""
    cell_root = directory / "artifacts" / plan.sha256[:16] / "cells" / selected["cell_id"]
    cleanup = {"status": "running"}
    attempt.setdefault("cleanup_attempts", []).append(cleanup)
    try:
        manifest = cell_root / FPM_MANIFEST_FILENAME
        if not manifest.is_file():
            raise ValueError("repeatability sample has no manifest to verify cleanup")
        resource = _cell_runner(plan, plan.cells[0], manifest, cell_root)
        delivery = private_delivery_path(cell_root)
        if delivery is not None and (delivery / "diagnostics").is_dir():
            resource.output_dir = delivery / "diagnostics"
        try:
            resource._private_values = private_values(generator_overrides, verify=True)
        except ValueError:
            resource._private_values = None
        resource.cleanup()
        if _sample_evidence(plan, selected, directory) != attempt["evidence"]:
            raise ValueError("repeatability sample evidence changed during cleanup")
        if delivery is not None and attempt["evidence"]["collector_status"] == "cleanup_failed":
            # Keep the original receipt in the immutable, verified sample manifest.
            reclaim_delivery(cell_root, keep_receipt=True)
        cleanup["status"] = "passed"
        if attempt["evidence"]["collector_status"] in FPM_RECOVERABLE_STATUSES:
            attempt.update(status="failed", failure_kind="postprocessing_failed")
        else:
            attempt["status"] = "passed"
    except (KeyboardInterrupt, SystemExit):
        cleanup["status"] = "interrupted"
        raise
    except Exception as error:
        cleanup.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        attempt.setdefault("cleanup_file_history", []).append(attempt.get("files", {}))
        attempt["files"] = _file_manifest(directory)


def _reconcile_diagnostic(attempt, files, cell_path):
    """Accept only the recorded preimage or the intended result of one atomic edit."""
    pending = attempt.get("pending_diagnostic")
    if pending is None:
        return
    name = pending["path"]
    relative = Path(name).relative_to(cell_path)
    receipt_deletion = relative == Path(RECEIPT) and pending["before"] is not None and pending["after"] is None
    producer_receipt_creation = (
        relative == Path(PRODUCER_RECEIPT_FILENAME) and pending["before"] is None and pending["after"] is not None
    )
    if not (receipt_deletion or producer_receipt_creation) and (
        ".." in relative.parts
        or len(relative.parts) < 2
        or relative.parts[0] not in {"raw", "logs"}
        or (relative.parts[0] == "raw" and is_native_result(relative))
    ):
        raise ValueError("invalid repeatability diagnostic recovery path")
    before, after = pending["before"], pending["after"]
    if (
        before is None
        and not producer_receipt_creation
        and not re.fullmatch(
            r"logs/transport-failures/[0-9a-f]{32}/(stdout\.log|stderr\.log|failure\.json)", relative.as_posix()
        )
    ):
        raise ValueError("unexpected new repeatability diagnostic")
    if attempt["files"].get(name) != before or files.get(name) not in (before, after):
        raise ValueError("repeatability diagnostic changed outside recovery")
    if files.get(name) == after:
        manifests = [(attempt["files"], name)]
        if relative.parts[0] == "raw":
            manifests.append((attempt["evidence"]["raw_files"], str(relative.relative_to("raw"))))
        for manifest, key in manifests:
            if after is None:
                manifest.pop(key)
            else:
                manifest[key] = after
        attempt["postprocessing_attempts"][-1].setdefault("diagnostic_changes", []).append(pending)
    del attempt["pending_diagnostic"]


def _verify_sweep(attempt, files, cell_path):
    pending = attempt["pending_sweep"]
    saved = attempt["files"]
    if attempt.get("evidence"):
        raise ValueError("unexpected sweep of a frozen repeatability sample")
    for name in (files.keys() | saved.keys()) - pending.keys():
        if files.get(name) != saved.get(name):
            raise ValueError("repeatability attempt files changed outside the journaled Slurm sweep")
    for name, after in pending.items():
        relative = Path(name).relative_to(cell_path)
        before = saved.get(name)
        if relative == Path(RECEIPT):
            allowed = before is not None and after is None
        else:
            result = len(relative.parts) >= 2 and relative.parts[0] in {"raw", "logs"}
            allowed = after is not None and (result or relative == Path("slurm-cpu-allocation.json"))
            if result and relative.parts[0] == "raw" and is_native_result(relative) and before not in (None, after):
                allowed = False
        if not allowed or ".." in relative.parts or files.get(name) not in (before, after):
            raise ValueError("repeatability attempt files changed outside the journaled Slurm sweep")


def _reconcile_sweep(attempt, files, cell_path, *, directory=None, reclaim=False):
    if "pending_sweep" not in attempt:
        return
    _verify_sweep(attempt, files, cell_path)
    receipt = str(cell_path / RECEIPT)
    remaining = private_delivery_path(directory / cell_path) if directory is not None and receipt in files else None
    if receipt not in files or (remaining is not None and not remaining.exists()):
        # Teardown precedes the saved journal. Once reclamation removed the
        # private directory, every public result must already match its final digest.
        if any(files.get(name) != after for name, after in attempt["pending_sweep"].items() if name != receipt):
            raise ValueError("repeatability Slurm delivery disappeared before all journaled results were retained")
        if remaining is not None and reclaim:
            reclaim_delivery(directory / cell_path)
            del files[receipt]
    attempt["files"] = files
    if receipt not in files:
        del attempt["pending_sweep"]
        attempt.pop("sweep_snapshot", None)


def _sweep_sample(plan, cell, directory, cell_root, overrides, root, report, attempt):
    cell_path = cell_root.relative_to(directory)
    delivery = private_delivery_path(cell_root)

    def publish(snapshot):
        files = _file_manifest(directory)
        if attempt.get("files", files) != files:
            raise ValueError("repeatability attempt files changed before Slurm sweep")
        attempt["files"] = files
        if snapshot.is_symlink() or not snapshot.is_dir() or any(path.is_symlink() for path in snapshot.rglob("*")):
            raise ValueError("invalid private repeatability sweep snapshot")
        after = {str(cell_path / name): digest for name, digest in _file_manifest(snapshot).items()}
        after[str(cell_path / RECEIPT)] = None
        if attempt.get("pending_sweep", after) != after:
            raise ValueError("repeatability Slurm results changed after their sweep was journaled")
        attempt["pending_sweep"] = after
        # Check every proposed mutation before journaling. A previous native
        # measurement may be verified, but cannot be silently replaced.
        _verify_sweep(attempt, files, cell_path)
        if "sweep_snapshot" not in attempt:
            # Keep the exact sanitized postimages in the verified private delivery
            # until reclamation. Losing the caller's credentials cannot alter them.
            if delivery is None:
                raise ValueError("repeatability Slurm sweep requires its private delivery receipt")
            saved = Path(tempfile.mkdtemp(dir=delivery, prefix="repeatability-sweep-"))
            shutil.copytree(snapshot, saved, dirs_exist_ok=True)
            attempt["sweep_snapshot"] = saved.name
        _atomic_json(root / REPORT_FILENAME, report)
        # Stage outside the sample, on its filesystem, so every public file
        # matches either its recorded preimage or its verified final digest.
        with tempfile.TemporaryDirectory(dir=root) as staging:
            temporary = Path(staging) / "file"
            for name, digest in after.items():
                if digest is not None and files.get(name) != digest:
                    destination = directory / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(snapshot / destination.relative_to(cell_root), temporary)
                    if _file_metadata(temporary) != digest:
                        raise ValueError("private repeatability sweep snapshot changed before publication")
                    os.replace(temporary, destination)

    try:
        if "pending_sweep" in attempt and "sweep_snapshot" in attempt:
            name = attempt["sweep_snapshot"]
            if (
                delivery is None
                or not isinstance(name, str)
                or not re.fullmatch(r"repeatability-sweep-[A-Za-z0-9_]+", name)
            ):
                raise ValueError("invalid private repeatability sweep snapshot")
            # A host can also stop partway through deleting the delivery,
            # after every result has already reached the public directory.
            files = _file_manifest(directory)
            _verify_sweep(attempt, files, cell_path)
            if any(files.get(key) != after for key, after in attempt["pending_sweep"].items() if after is not None):
                saved = delivery / name
                if not saved.exists():
                    raise ValueError(
                        "repeatability Slurm snapshot disappeared before all journaled results were retained"
                    )
                publish(saved)
            reclaim_delivery(cell_root)
        else:
            _sweep_slurm_delivery(plan, cell, cell_root, overrides, root, publish_snapshot=publish)
    finally:
        _reconcile_sweep(attempt, _file_manifest(directory), cell_path)
        _save_report(root, report)


def _retry_sample_postprocessing(plan, selected, directory, attempt, generator_overrides, root, report):
    """Validate salvaged artifacts without relaunching or rewriting their checkpoint."""
    recovery = {"status": "running"}
    attempt.setdefault("postprocessing_attempts", []).append(recovery)
    cell_path = Path("artifacts") / plan.sha256[:16] / "cells" / selected["cell_id"]

    def update(path, content):
        name = str(path.relative_to(directory))
        if "pending_diagnostic" in attempt:
            raise ValueError("previous diagnostic edit was interrupted")
        before = attempt["files"].get(name)
        if (_file_metadata(path) if path.exists() else None) != before:
            raise ValueError("repeatability diagnostic changed before recovery")
        after = None if content is None else {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
        if before == after:
            return
        attempt["pending_diagnostic"] = {"path": name, "before": before, "after": after}
        _atomic_json(root / REPORT_FILENAME, report)
        if content is None:
            path.unlink()
        elif path == directory / cell_path / PRODUCER_RECEIPT_FILENAME:
            _replace_producer_receipt(path, content, staging_dir=root)
        else:
            # Keep staging outside the immutable sample manifest. Only the
            # sanitized bytes are staged, and replacement is atomic.
            fd, stage = tempfile.mkstemp(dir=root, prefix=".redacted-")
            try:
                with os.fdopen(fd, "wb") as staging:
                    staging.write(content)
                os.replace(stage, path)
            finally:
                Path(stage).unlink(missing_ok=True)
        _reconcile_diagnostic(attempt, {name: after}, cell_path)

    try:
        checkpoint = json.loads((directory / "checkpoint" / "fpm_forward.json").read_text())
        entry = dict(checkpoint["cells"][selected["cell_id"]])
        if attempt.get("cleanup_attempts") and attempt["cleanup_attempts"][-1]["status"] == "passed":
            entry.pop("cleanup_error", None)
        recovered = _recover_completed_attempt(
            plan,
            plan.cells[0],
            directory / "artifacts" / plan.sha256[:16],
            entry,
            generator_overrides=generator_overrides,
            diagnostic_update=update,
        )
        if recovered is None:
            raise ValueError(
                "CPU-only recovery could not validate the retained observation; inspect collector artifacts "
                "and teardown before retrying recovery; the original GPU measurement cannot be replaced"
            )
        observed = _sample_evidence(plan, selected, directory)
        if observed != attempt["evidence"] or _file_manifest(directory) != attempt["files"]:
            raise ValueError("repeatability sample evidence changed during post-processing recovery")
        recovery.update(status="passed", artifact_recovery=recovered["artifact_recovery"])
        attempt["status"] = "passed"
    except (KeyboardInterrupt, SystemExit):
        recovery["status"] = "interrupted"
        raise
    except Exception as error:
        recovery.update(status="failed", error=f"{type(error).__name__}: {error}")


def _comparison_status(comparisons: list[dict[str, Any]]) -> str:
    if any(item["status"] == "mismatch" for item in comparisons):
        return "mismatch"
    if not comparisons or any(item["status"] != "comparable" for item in comparisons):
        return "unestablished"
    return "comparable"


def _summarize(frozen: dict[str, Any], report: dict[str, Any]) -> None:
    """Keep independent observations, identity eligibility and stability separate."""
    points = []
    required = frozen["policy"]["samples"]
    full_grid = frozen["policy"]["comparison_mode"] == "full_grid"
    execution_failed = any(cell["execution"]["status"] == "failed" for cell in frozen["cells"])
    execution_complete = True
    validation_failed = False
    for cell in frozen["cells"]:
        slots = report["samples"][cell["cell_id"]]
        latest = [sample["attempts"][-1] for sample in slots if sample["attempts"]]
        validation_failed |= any(item.get("failure_kind") == "validation_failed" for item in latest)
        # A valid observation is never superseded. Preserve even a completed
        # measurement whose collection subsequently failed during teardown.
        measured = [attempt for slot in slots for attempt in slot["attempts"] if attempt.get("evidence")]
        execution_failed |= any(item["evidence"]["execution"]["status"] == "failed" for item in measured)
        execution_complete &= len(measured) == required and all(
            item["status"] == "passed" and item["evidence"]["execution"]["status"] == "qualified" for item in measured
        )
        reference = measured[0]["evidence"].get("measurement", {}) if measured else {}
        for point in cell["points"]:
            key = point["key"]
            comparisons = []
            if measured:
                first_point = reference.get("points", {}).get(key, {})
                first_recorded = (
                    not reference.get("reasons")
                    and first_point.get("status") == "recorded"
                    and measured[0]["evidence"]["execution"]["status"] == "qualified"
                )
                comparisons.append(
                    {
                        "status": "mismatch"
                        if measured[0]["evidence"]["execution"]["status"] == "failed"
                        else "comparable"
                        if first_recorded
                        else "unestablished",
                        "reasons": [*reference.get("reasons", []), *first_point.get("reasons", [])],
                        "scope": "reference observation; independence checked by launch identities",
                    }
                )
                for item in measured[1:]:
                    comparison = compare_measurements(reference, item["evidence"].get("measurement", {}), point_key=key)
                    if item["evidence"]["execution"]["status"] != "qualified":
                        comparison = {
                            **comparison,
                            "status": "mismatch"
                            if item["evidence"]["execution"]["status"] == "failed"
                            else "unestablished",
                            "reasons": [*comparison["reasons"], "worker execution is not qualified"],
                        }
                    if (
                        measured[0]["evidence"]["execution"]["status"] == "qualified"
                        and item["evidence"]["execution"]["status"] == "qualified"
                        and _worker_identity(measured[0]["evidence"]["execution"])
                        != _worker_identity(item["evidence"]["execution"])
                    ):
                        comparison = {
                            **comparison,
                            "status": "mismatch",
                            "reasons": [*comparison["reasons"], "observed worker runtime configuration differs"],
                        }
                    comparisons.append(comparison)
            comparable = _comparison_status(comparisons)
            source_comparison = compare_measurements(
                cell["source_measurement"], reference, point_key=key, same_context=full_grid
            )
            if cell["execution"]["status"] != "qualified":
                source_comparison = {
                    **source_comparison,
                    "status": "mismatch" if cell["execution"]["status"] == "failed" else "unestablished",
                    "reasons": [*source_comparison["reasons"], "source worker execution is not qualified"],
                }
            raw_values = [item["evidence"]["points"][key]["wall_time_seconds"] for item in measured]
            # Raw timings remain visible even when identity cannot be established;
            # they must not be pooled into a qualified numerical population.
            values = raw_values if comparable == "comparable" else []
            mean = statistics.mean(values) if values else None
            median = statistics.median(values) if values else None
            stddev = statistics.stdev(values) if len(values) >= 2 else None
            cv = stddev / mean if stddev is not None else None
            inclusive = [point["source_wall_time_seconds"], *values]
            inclusive_stddev = statistics.stdev(inclusive) if values else None
            inclusive_cv = inclusive_stddev / statistics.mean(inclusive) if inclusive_stddev is not None else None
            difference = (
                abs(median / point["source_wall_time_seconds"] - 1)
                if median is not None and source_comparison["status"] == "comparable"
                else None
            )
            status = (
                "mismatch"
                if comparable == "mismatch"
                else "unestablished"
                if comparable != "comparable"
                else "incomplete"
                if len(values) != required
                else "passed"
                if cv is not None and cv <= frozen["policy"]["cv_threshold"]
                else "unstable"
            )
            points.append(
                {
                    "cell_id": cell["cell_id"],
                    "phase": cell["phase"],
                    "key": key,
                    "coordinates": point["coordinates"],
                    "source_wall_time_seconds": point["source_wall_time_seconds"],
                    "raw_samples_seconds": raw_values,
                    "samples_seconds": values,
                    "sample_count": len(values),
                    "raw_sample_count": len(raw_values),
                    "observations": [
                        {
                            "attempt_id": item["evidence"]["attempt_id"],
                            "runtime_run_id": item["evidence"]["runtime_run_id"],
                            "directory": item["directory"],
                            "status": item["status"],
                            **item["evidence"]["points"][key],
                        }
                        for item in measured
                    ],
                    "comparability": {"status": comparable, "comparisons": comparisons},
                    "source_comparison": source_comparison,
                    "mean_seconds": mean,
                    "median_seconds": median,
                    "minimum_seconds": min(values) if values else None,
                    "maximum_seconds": max(values) if values else None,
                    "sample_cv": cv,
                    "sample_stddev_seconds": stddev,
                    "source_inclusive_cv": inclusive_cv,
                    "source_inclusive_stddev_seconds": inclusive_stddev,
                    "source_inclusive_sample_count": len(inclusive),
                    "source_inclusive_usage": "diagnostic_only; source is not an independent fresh repetition",
                    "source_relative_difference": difference,
                    "source_agreement": (
                        "unestablished"
                        if difference is None or len(values) != required
                        else "passed"
                        if difference <= frozen["policy"]["source_agreement_threshold"]
                        else "failed"
                    ),
                    "status": status,
                }
            )
    counts = Counter(item["status"] for item in points)
    repeatability = (
        "unstable"
        if counts["unstable"]
        else "mismatch"
        if counts["mismatch"]
        else "unestablished"
        if counts["unestablished"]
        else "incomplete"
        if counts["incomplete"]
        else "passed"
    )
    new_status = (
        "unstable"
        if repeatability == "unstable"
        else "failed"
        if execution_failed or validation_failed or counts["mismatch"]
        else "qualified"
        if repeatability == "passed" and execution_complete
        else "unestablished"
        if repeatability == "unestablished"
        else "incomplete"
    )
    source_status = (
        "failed"
        if any(
            point["source_comparison"]["status"] == "mismatch" or point["source_agreement"] == "failed"
            for point in points
        )
        else "qualified"
        if full_grid
        and new_status == "qualified"
        and all(
            point["source_comparison"]["status"] == "comparable" and point["source_agreement"] == "passed"
            for point in points
        )
        else "unestablished"
    )
    report.update(
        points=points,
        repeatability={
            "status": repeatability,
            "cv_threshold": frozen["policy"]["cv_threshold"],
            "point_counts": dict(counts),
            "measurement_count": "independent fresh launches; adjacent internal steps are not repetitions",
            "time_unit": "seconds",
            "standard_deviation_denominator": "n - 1",
        },
        new_population={"status": new_status, "scope": "full_native_sweep" if full_grid else "bounded_diagnostic"},
        source_qualification={
            "status": source_status,
            "source_agreement_threshold": frozen["policy"]["source_agreement_threshold"],
            "agreement_metric": "abs(fresh_median / source_wall_time - 1)",
            "scope": "original_source" if full_grid else "bounded_subset_cannot_qualify_full_source",
        },
        execution={
            "status": "failed"
            if execution_failed or validation_failed
            else "qualified"
            if execution_complete
            else "incomplete"
        },
        status=(
            "failed"
            if new_status in {"failed", "unstable"} or source_status == "failed"
            else "passed"
            if new_status == source_status == "qualified"
            else "incomplete"
        ),
    )


def _save_report(root: Path, report: dict[str, Any]) -> None:
    """Publish an auditable derived estimate without replacing formal source data."""
    aggregate = {
        "schema_name": "aisimulate_fpm_repeatability_aggregate",
        "schema_version": 1,
        "plan_sha256": report["plan_sha256"],
        "status": report["new_population"]["status"],
        "scope": report["new_population"]["scope"],
        "method": "median_of_independent_launch_max_rank_estimates",
        "formal_source_replaced": False,
        "points": [
            {
                key: point[key]
                for key in (
                    "cell_id",
                    "phase",
                    "key",
                    "coordinates",
                    "median_seconds",
                    "samples_seconds",
                    "raw_samples_seconds",
                    "sample_cv",
                    "status",
                    "comparability",
                    "observations",
                )
            }
            for point in report["points"]
        ],
    }
    # The durable report must keep referencing its previous immutable aggregate
    # until the new report is committed. An interruption cannot orphan its hash.
    aggregate_path = root / f"{Path(AGGREGATE_FILENAME).stem}-{_canonical_hash(aggregate)}.json"
    if aggregate_path.exists():
        if json.loads(aggregate_path.read_text()) != aggregate:
            raise ValueError("repeatability aggregate generation changed")
    else:
        _atomic_json(aggregate_path, aggregate)
    report["aggregate"] = file_evidence(aggregate_path)
    _atomic_json(root / REPORT_FILENAME, report)


def assess_repeatability(
    frozen_plan: dict[str, Any],
    report: dict[str, Any],
    *,
    cv_threshold: float,
    source_agreement_threshold: float | None = None,
) -> dict[str, Any]:
    """Reassess preserved samples without scheduling any additional collection.

    The returned assessment records the original frozen plan and the changed
    criterion. A caller must retain it at a new report path, preserving history.
    Source and raw sample evidence are revalidated before any reassessment.
    """
    if type(cv_threshold) not in (int, float) or not math.isfinite(cv_threshold) or cv_threshold < 0:
        raise ValueError("repeatability cv_threshold must be finite and nonnegative")
    if report.get("plan_sha256") != frozen_plan.get("sha256"):
        raise ValueError("repeatability report does not match its frozen plan")
    payload = {key: value for key, value in frozen_plan.items() if key != "sha256"}
    if _canonical_hash(payload) != frozen_plan.get("sha256"):
        raise ValueError("repeatability frozen plan hash changed")
    if frozen_plan.get("schema_version") == 1:
        return _assess_legacy(frozen_plan, report, cv_threshold=cv_threshold)
    if frozen_plan.get("schema_version") != 2 or report.get("schema_version") != 2:
        raise ValueError("unsupported repeatability evidence schema")
    source = load_repeatability_source(frozen_plan["source_campaign_dir"])
    fresh = freeze_repeatability_plan(
        source,
        frozen_plan["source_campaign_dir"],
        frozen_plan["source_checkpoint"]["path"],
        observation_evidence_version=frozen_plan.get("observation_evidence_version", 1),
        bind_source_placement=all("source_placement" in cell for cell in frozen_plan["cells"]),
        **frozen_plan["policy"],
    )
    if fresh != frozen_plan:
        raise ValueError("repeatability source artifacts changed before reassessment")
    result = copy.deepcopy(report)
    _validate_saved_samples(source, frozen_plan, result, Path(result["output_dir"]).resolve())
    assessment_plan = copy.deepcopy(frozen_plan)
    assessment_plan["policy"]["cv_threshold"] = cv_threshold
    if source_agreement_threshold is not None:
        if (
            type(source_agreement_threshold) not in (int, float)
            or not math.isfinite(source_agreement_threshold)
            or source_agreement_threshold < 0
        ):
            raise ValueError("repeatability source_agreement_threshold must be finite and nonnegative")
        assessment_plan["policy"]["source_agreement_threshold"] = source_agreement_threshold
    result["assessment"] = {
        "source_report_sha256": _canonical_hash(report),
        "cv_threshold": cv_threshold,
        "source_agreement_threshold": assessment_plan["policy"]["source_agreement_threshold"],
    }
    _summarize(assessment_plan, result)
    return result


def _assess_legacy(frozen, report, *, cv_threshold):
    """Keep historical bounded reports inspectable without a protocol upgrade."""
    root = Path(frozen["source_campaign_dir"]).resolve()
    if file_evidence(Path(frozen["source_checkpoint"]["path"])) != frozen["source_checkpoint"]:
        raise ValueError("repeatability historical source checkpoint changed")
    for cell in frozen["cells"]:
        if _file_manifest(root / "cells" / cell["cell_id"] / "raw") != cell["source_files"]:
            raise ValueError("repeatability historical source artifacts changed")
    output = Path(report["output_dir"]).resolve()
    for samples in report["samples"].values():
        for sample in samples:
            for attempt in sample["attempts"]:
                path = (output / attempt["directory"]).resolve()
                if not path.is_relative_to(output) or _file_manifest(path) != attempt.get("files"):
                    raise ValueError("repeatability historical sample artifacts changed")
    result = copy.deepcopy(report)
    result["historical_assessment"] = {
        key: report[key] for key in ("status", "repeatability", "execution") if key in report
    }
    result["assessment"] = {
        "source_report_sha256": _canonical_hash(report),
        "cv_threshold": cv_threshold,
        "reason": "legacy bounded measurements lack a frozen comparable protocol",
    }
    result["status"] = "incomplete"
    result["source_qualification"] = {"status": "unestablished"}
    result["new_population"] = {"status": "unestablished", "scope": "legacy_diagnostic"}
    return result


def _validate_saved_samples(source, frozen, report, root, *, reclaim=False):
    if report.get("schema_version") != 2:
        raise ValueError("legacy repeatability evidence cannot resume execution; preserve it for offline inspection")
    if report.get("aggregate") and file_evidence(Path(report["aggregate"]["path"])) != report["aggregate"]:
        raise ValueError("repeatability aggregate artifact changed")
    if report.get("output_dir") != str(root):
        raise ValueError("repeatability report output directory changed")
    if report.get("policy") != frozen["policy"]:
        raise ValueError("repeatability saved measurement policy changed")
    expected_cells = {cell["cell_id"] for cell in frozen["cells"]}
    if set(report.get("samples", {})) != expected_cells:
        raise ValueError("repeatability saved sample cells do not match the plan")
    seen_attempts = {cell["source_attempt_id"] for cell in frozen["cells"]}
    seen_runs = {cell["source_runtime_run_id"] for cell in frozen["cells"]}
    for cell in frozen["cells"]:
        samples = report["samples"][cell["cell_id"]]
        if len(samples) != frozen["policy"]["samples"]:
            raise ValueError("repeatability saved sample count changed")
        plan = _subset_plan(source, cell, comparison_mode=frozen["policy"]["comparison_mode"])
        for index, sample in enumerate(samples, start=1):
            if sample.get("sample_index") != index or not isinstance(sample.get("attempts"), list):
                raise ValueError("repeatability saved sample indices are invalid")
            if len(sample["attempts"]) > frozen["policy"]["max_attempts_per_sample"]:
                raise ValueError("repeatability saved attempts exceed the frozen retry budget")
            for attempt_index, attempt in enumerate(sample["attempts"], start=1):
                relative = Path("samples") / cell["cell_id"] / f"sample-{index:02d}" / f"attempt-{attempt_index:02d}"
                directory = root / relative
                if attempt.get("directory") != str(relative) or not directory.resolve().is_relative_to(root):
                    raise ValueError("repeatability saved attempt directory is invalid")
                if attempt.get("status") not in {"running", "interrupted", "failed", "passed"}:
                    raise ValueError("repeatability saved attempt status is invalid")
                if attempt.get("files") is not None:
                    files = _file_manifest(directory)
                    cell_path = Path("artifacts") / plan.sha256[:16] / "cells" / cell["cell_id"]
                    _reconcile_sweep(attempt, files, cell_path, directory=directory, reclaim=reclaim)
                    _reconcile_diagnostic(attempt, files, cell_path)
                    if files != attempt["files"]:
                        raise ValueError("repeatability attempt files changed")
                    retries = attempt.get("postprocessing_attempts", [])
                    if retries and retries[-1]["status"] == "running":
                        retries[-1]["status"] = "interrupted"
                if attempt["status"] != "passed" and not attempt.get("evidence"):
                    continue
                if attempt_index != len(sample["attempts"]):
                    raise ValueError("repeatability valid measurement was superseded")
                evidence = _sample_evidence(plan, cell, directory)
                _verify_sample_placement(plan, cell, directory, Path(frozen["source_campaign_dir"]))
                if evidence != attempt.get("evidence"):
                    raise ValueError("saved repeatability sample evidence changed")
                if (
                    attempt["status"] == "passed"
                    and (evidence["collector_status"] == "cleanup_failed" or evidence["cleanup_error"] is not None)
                    and not (attempt.get("cleanup_attempts") and attempt["cleanup_attempts"][-1]["status"] == "passed")
                ):
                    raise ValueError("repeatability sample cleanup is not resolved")
                if (
                    attempt["status"] == "passed"
                    and evidence["collector_status"] in FPM_RECOVERABLE_STATUSES
                    and not (
                        attempt.get("postprocessing_attempts")
                        and attempt["postprocessing_attempts"][-1]["status"] == "passed"
                    )
                ):
                    raise ValueError("repeatability sample post-processing is not resolved")
                if evidence["attempt_id"] in seen_attempts:
                    raise ValueError("repeatability reused an attempt instead of an independent launch")
                if evidence["runtime_run_id"] in seen_runs:
                    raise ValueError("repeatability reused a runtime run instead of an independent launch")
                seen_attempts.add(evidence["attempt_id"])
                seen_runs.add(evidence["runtime_run_id"])


def run_repeatability(
    source_plan: FPMCollectionPlan,
    *,
    generator_overrides: dict[str, Any],
    source_campaign_dir: str | Path,
    source_checkpoint_path: str | Path,
    output_dir: str | Path,
    resume: bool = False,
    retry_failed: bool = False,
    samples: int = 5,
    max_points_per_cell: int = 12,
    cv_threshold: float = 0.05,
    comparison_mode: str = "full_grid",
    max_attempts_per_sample: int = 2,
    source_agreement_threshold: float = 0.05,
    observation_evidence_version: int | None = None,
) -> dict[str, Any]:
    """Repeat the original sweep, or collect an explicitly diagnostic bounded subset.

    The caller owns execution authorization and an allocation for the selected
    Kubernetes or Slurm transport. No serving data or formal table is replaced.
    """
    if retry_failed and not resume:
        raise ValueError("repeatability retry_failed requires resume")
    if source_plan.generator_config_sha256 not in _deployment_hashes(generator_overrides):
        raise ValueError("repeatability deployment inputs differ from the original launch")
    root = Path(output_dir).expanduser().resolve()
    previous = json.loads((root / PLAN_FILENAME).read_text()) if resume and (root / PLAN_FILENAME).exists() else None
    if observation_evidence_version is None:
        observation_evidence_version = previous.get("observation_evidence_version", 1) if previous is not None else 2
    frozen = freeze_repeatability_plan(
        source_plan,
        source_campaign_dir,
        source_checkpoint_path,
        samples=samples,
        max_points_per_cell=max_points_per_cell,
        cv_threshold=cv_threshold,
        comparison_mode=comparison_mode,
        max_attempts_per_sample=max_attempts_per_sample,
        source_agreement_threshold=source_agreement_threshold,
        observation_evidence_version=observation_evidence_version,
        bind_source_placement=previous is None or all("source_placement" in cell for cell in previous["cells"]),
    )
    source = Path(source_campaign_dir).expanduser().resolve()
    if root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("repeatability output must be separate from the source campaign")
    if root.exists() and any(root.iterdir()):
        if not resume:
            raise ValueError("repeatability output exists; use resume or a fresh directory")
        if json.loads((root / PLAN_FILENAME).read_text()) != frozen:
            raise ValueError("repeatability frozen plan or source artifacts changed")
        report = json.loads((root / REPORT_FILENAME).read_text())
        if report.get("plan_sha256") != frozen["sha256"]:
            raise ValueError("repeatability report does not match its frozen plan")
        _validate_saved_samples(source_plan, frozen, report, root, reclaim=True)
        _summarize(frozen, report)
    else:
        if resume:
            raise ValueError("repeatability resume requires existing validation evidence")
        root.mkdir(parents=True, exist_ok=True)
        _atomic_json(root / PLAN_FILENAME, frozen)
        report = {
            "schema_name": "aisimulate_fpm_repeatability",
            "schema_version": 2,
            "plan_sha256": frozen["sha256"],
            "source_plan_sha256": source_plan.sha256,
            "output_dir": str(root),
            "policy": frozen["policy"],
            "samples": {
                cell["cell_id"]: [{"sample_index": index + 1, "attempts": []} for index in range(samples)]
                for cell in frozen["cells"]
            },
        }
        _summarize(frozen, report)
        _save_report(root, report)
    if any(cell["execution"]["status"] == "failed" for cell in frozen["cells"]):
        # A stable repeat set cannot qualify a measured wrong-source campaign.
        # Retain its assessment without spending another benchmark launch.
        _atomic_json(root / REPORT_FILENAME, report)
        return report
    for selected in frozen["cells"]:
        plan = _subset_plan(source_plan, selected, comparison_mode=comparison_mode)
        for sample in report["samples"][selected["cell_id"]]:
            previous = sample["attempts"][-1] if sample["attempts"] else None
            if previous is not None:
                previous_dir = root / previous["directory"]
                if previous["status"] != "passed" and not previous.get("evidence"):
                    # Collection can finish before the final report is committed.
                    # Recover its verified observation without launching a replacement.
                    private_cell = previous_dir / "artifacts" / plan.sha256[:16] / "cells" / selected["cell_id"]
                    delivery = private_delivery_path(private_cell)
                    if delivery is not None and ((delivery / "diagnostics").is_dir() or previous.get("sweep_snapshot")):
                        # Host loss can precede the first public copy. Preserve the
                        # completed observation before considering a replacement.
                        _sweep_sample(
                            plan, plan.cells[0], previous_dir, private_cell, generator_overrides, root, report, previous
                        )
                    try:
                        _record_sample_evidence(plan, selected, previous_dir, frozen, report, previous)
                    except (FileNotFoundError, _IncompleteSample):
                        pass
                    except ValueError as error:
                        previous.update(status="failed", failure_kind="validation_failed", error=str(error))
                    previous["files"] = _file_manifest(previous_dir)
                    _summarize(frozen, report)
                    _save_report(root, report)
                if previous["status"] == "passed":
                    continue
                if previous.get("evidence"):
                    if retry_failed and previous.get("failure_kind") == "cleanup_failed":
                        try:
                            _retry_sample_cleanup(plan, selected, previous_dir, previous, generator_overrides)
                        finally:
                            _summarize(frozen, report)
                            _save_report(root, report)
                        if previous["status"] == "passed":
                            continue
                    if retry_failed and previous.get("failure_kind") == "postprocessing_failed":
                        try:
                            _retry_sample_postprocessing(
                                plan, selected, previous_dir, previous, generator_overrides, root, report
                            )
                        finally:
                            _summarize(frozen, report)
                            _save_report(root, report)
                        if previous["status"] == "passed":
                            continue
                    return report
                if not retry_failed:
                    return report
                if len(sample["attempts"]) >= max_attempts_per_sample:
                    raise ValueError("repeatability frozen retry budget exhausted; retain attempts and investigate")
                # A failed teardown must be resolved before any next launch.
                manifest = (
                    previous_dir
                    / "artifacts"
                    / plan.sha256[:16]
                    / "cells"
                    / selected["cell_id"]
                    / FPM_MANIFEST_FILENAME
                )
                if manifest.exists():
                    try:
                        _cell_runner(plan, plan.cells[0], manifest, manifest.parent).cleanup()
                    finally:
                        # Teardown failures may append transport diagnostics;
                        # retain the old snapshot and record the appended files.
                        previous.setdefault("cleanup_file_history", []).append(previous.get("files", {}))
                        previous["files"] = _file_manifest(previous_dir)
                        _atomic_json(root / REPORT_FILENAME, report)
            relative = (
                Path("samples")
                / selected["cell_id"]
                / f"sample-{sample['sample_index']:02d}"
                / f"attempt-{len(sample['attempts']) + 1:02d}"
            )
            if planner._git_revision() != source_plan.aic_revision:
                raise ValueError(
                    "repeatability launch requires the source collector revision; the current checkout/code "
                    "is unqualified for this campaign. Use the matching revision or collect a new source campaign. "
                    "Existing samples remain available for offline assessment."
                )
            if plan.options.executor == "slurm":
                validate_fpm_k8s_placement(generator_overrides.get("K8sConfig", {}), executor="slurm", prefix="fpm_")
            source_layout = _verify_source_placement(plan, selected, source)
            if source_plan.system_spec is None:
                # Legacy hashes did not freeze hardware. Check the actual sample
                # render against the retained source before any worker is launched;
                # equal memory admission alone cannot prove equal node placement.
                from .runtime_probe import _rendered_node_layout

                if plan.system_spec is None:
                    from aisim_core.sdk.perf_database import load_hardware_spec

                    # Bind the exact preview hardware to execution without changing
                    # the legacy serialized plan or its measurement identity.
                    hardware = (
                        _profile_free_system_spec(plan.system)
                        if plan.fpm_profile is None
                        else load_hardware_spec(plan.system)
                    )
                    plan = replace(plan, _execution_system_spec_json=json.dumps(hardware))
                with tempfile.TemporaryDirectory(prefix="aisim-repeatability-placement-") as preview:
                    preview_dir = Path(preview)
                    _render_cell(plan, plan.cells[0], preview_dir, generator_overrides, resolve_environment=False)
                    sample_layout = _rendered_node_layout(
                        plan.cells[0].topology.total_gpus, preview_dir / FPM_MANIFEST_FILENAME
                    )
                if sample_layout != source_layout:
                    raise ValueError("repeatability sample node layout differs from the retained source render")
            # Check delivery credentials before allocating an attempt. The collector
            # verifies the frozen identity and resolves references during rendering.
            resolve_archived_generator_overrides(generator_overrides)
            directory = root / relative
            directory.mkdir(parents=True, exist_ok=False)
            attempt = {"directory": str(relative), "status": "running"}
            sample["attempts"].append(attempt)
            _atomic_json(root / REPORT_FILENAME, report)
            try:
                validating = False
                errors = run_collection(
                    plan,
                    generator_overrides=generator_overrides,
                    checkpoint_dir=str(directory / "checkpoint"),
                    artifact_root=str(directory / "artifacts"),
                    diagnostic_publication_root=root,
                    resume=False,
                    retry_failed=False,
                    publish_database=False,
                )
                if errors:
                    attempt.update(status="failed", errors=errors, failure_kind="collection_error")
                validating = True
                _record_sample_evidence(plan, selected, directory, frozen, report, attempt)
            except (KeyboardInterrupt, SystemExit):
                attempt.update(status="interrupted", failure_kind="interrupted")
                raise
            except Exception as error:
                kind = (
                    "missing_evidence"
                    if isinstance(error, (FileNotFoundError, _IncompleteSample))
                    else "validation_failed"
                    if validating and isinstance(error, ValueError)
                    else "collection_error"
                )
                attempt.update(status="failed", failure_kind=kind, error=f"{type(error).__name__}: {error}")
            finally:
                attempt["files"] = _file_manifest(directory)
                _summarize(frozen, report)
                _save_report(root, report)
            if (
                attempt["status"] != "passed"
                or report["repeatability"]["status"] == "mismatch"
                or report["source_qualification"]["status"] == "failed"
            ):
                # Keep failures visible. Do not launch the remaining subset
                # repetitions into an uninvestigated runtime/cleanup failure.
                return report
    _summarize(frozen, report)
    _save_report(root, report)
    return report
