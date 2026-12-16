# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit frozen-plan bindings for independently collected memory evidence."""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from .schema import SupportRequest


def _file(path: str | Path, expected_sha256: str, *, model_config: bool = False) -> dict[str, str]:
    path = Path(path).absolute()
    if (path.is_symlink() and not model_config) or not path.is_file():
        raise ValueError(f"runtime evidence must be a regular file: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"runtime evidence changed after validation: {path}")
    return {"path": str(path), "sha256": expected_sha256}


def _read(reference: dict[str, str], *, plan: bool = False) -> tuple[Path, dict[str, Any], bytes]:
    from collector.fpm_forward.runtime_instrumentation import read_json_snapshot, validate_sha256
    from collector.fpm_forward.runtime_memory import validate_saved_plan

    path = Path(reference["path"]).absolute()
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"runtime evidence must be a regular file: {path}")
    validate_sha256(reference["sha256"], "bound collection plan" if plan else "bound runtime evidence")
    document, raw = read_json_snapshot(path)
    if plan:
        validate_saved_plan(document)
    if (document["sha256"] if plan else hashlib.sha256(raw).hexdigest()) != reference["sha256"]:
        raise ValueError(f"bound {'plan' if plan else 'artifact'} hash mismatch: {path}")
    return path, document, raw


def checkpoint_observation_index(checkpoint_path: Path, checkpoint: dict[str, Any]) -> Path:
    """Resolve a checkpoint's recorded observation index to a regular file.

    Relative paths are anchored to the checkpoint directory. Reject a symlink
    at the index itself; callers separately verify containment and byte hashes.
    """
    recorded = checkpoint.get("runtime_observations")
    if not isinstance(recorded, str) or not recorded.strip():
        raise ValueError("collector checkpoint records no runtime observation index")
    index = Path(recorded)
    if not index.is_absolute():
        index = checkpoint_path.resolve().parent / index
    if index.is_symlink() or not index.is_file():
        raise ValueError(f"runtime observation index must be a regular file: {index}")
    return index.resolve()


def _differences(accepted: Any, collection: Any, field: str = "") -> list[dict[str, Any]]:
    if accepted == collection:
        return []
    if isinstance(accepted, dict) and isinstance(collection, dict):
        return [
            difference
            for key in sorted(accepted.keys() | collection.keys())
            for difference in _differences(
                accepted.get(key, {"missing": True}), collection.get(key, {"missing": True}), field + "/" + key
            )
        ]
    return [{"field": field, "accepted": accepted, "collection": collection}]


def _source(request: SupportRequest) -> dict[str, Any]:
    from .runtime import verify_runtime_profile

    source = verify_runtime_profile(request)
    if source is None:
        raise ValueError("bound runtime comparison requires imported probe evidence")
    return source


def _collection_controls(cells, deployment, probe_environment=()):
    """Separate recorded collection controls for memory-only review, without editing plans."""
    from collector.fpm_forward.config import COLLECTION_CONTROL_NAMES, CONTENT_MODES, validate_collection_control
    from collector.fpm_forward.planner import BackendPolicy

    from aisim.generator.builders.fpm_builder import _benchmark_wait_timeout_seconds

    compared_cells, changes = [], []
    for cell in cells:
        policy = cell.backend_policy.to_dict()
        overrides = policy["generator_overrides"]
        params = overrides.get("params", {})
        agg = params.get("agg", {})
        args = agg.get("extra_cli_args", [])
        if not isinstance(args, list) or any(not isinstance(token, str) for token in args):
            raise ValueError("collection policy extra_cli_args must be a list of strings")
        remaining, deadline = [], []
        index = 0
        while index < len(args):
            token = args[index]
            if token == "--benchmark-timeout" or token.startswith("--benchmark-timeout="):
                if deadline:
                    raise ValueError("collection policy contains duplicate --benchmark-timeout controls")
                width = 2 if token == "--benchmark-timeout" else 1
                deadline = args[index : index + width]
                _benchmark_wait_timeout_seconds(deadline)
                index += width
            else:
                remaining.append(token)
                index += 1
        if "extra_cli_args" in agg:
            agg["extra_cli_args"] = remaining
            if not remaining:
                del agg["extra_cli_args"]
                if not agg:
                    params.pop("agg")
                if not params:
                    overrides.pop("params")
        compared_cells.append(replace(cell, backend_policy=BackendPolicy(**policy)))
        changes.extend(_differences([], deadline, f"/collection_controls/{cell.workload_kind}/benchmark_timeout"))

    deployment = deepcopy(deployment)
    k8s = deployment.get("K8sConfig", {})
    environment = k8s.get("extra_env", [])
    probe_entries = {item["name"]: item for item in probe_environment}
    retained, seen = [], set()
    if not isinstance(environment, list):
        raise ValueError("collection environment must be a list")
    for item in environment:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ValueError("collection environment requires named entries")
        name = item["name"]
        if name not in COLLECTION_CONTROL_NAMES:
            retained.append(item)
            continue
        if set(item) == {"name", "value_from_env", "value_sha256"} and item["value_from_env"] == name:
            # Older archives stored a digest even for public controls. Recover
            # recognized enum/default values or verify the original public input.
            candidates = [os.environ.get(name), *CONTENT_MODES, "zeros", "", "0", "1"]
            value = next(
                (
                    v
                    for v in candidates
                    if v is not None and hashlib.sha256(v.encode()).hexdigest() == item["value_sha256"]
                ),
                None,
            )
            if value is None:
                raise ValueError(f"historical collection control {name} requires the original value")
            item = {"name": name, "value": value}
        value = item.get("value")
        if (
            name in seen
            or set(item) != {"name", "value"}
            or not isinstance(value, str)
            or any(ord(char) < 32 for char in value)
        ):
            raise ValueError(f"collection control {name} requires one literal string value")
        seen.add(name)
        # Historical bindings accepted this spelling. Keep its recorded value
        # for review; launch-time validation still requires a supported mode.
        if (name, value) != ("DYN_BENCH_PREFILL_CONTENT", "zeros"):
            validate_collection_control(name, value)
        if name in probe_entries:
            expected = probe_entries[name]
            # Preserve the probe representation for historical digest-bound controls.
            if expected.get("value_sha256") == hashlib.sha256(value.encode()).hexdigest():
                retained.append(expected)
            else:
                retained.append(item)
        else:
            changes.extend(_differences({"missing": True}, value, "/collection_controls/environment/" + name))
    if "extra_env" in k8s:
        k8s["extra_env"] = retained
    return tuple(compared_cells), deployment, changes


def _plan(request: SupportRequest, binding: dict[str, Any], source: dict[str, Any]):
    from collector.fpm_forward.repeatability import load_repeatability_deployment, load_repeatability_source
    from collector.fpm_forward.runtime_instrumentation import contained_file
    from collector.fpm_forward.runtime_probe import (
        LAUNCH_SCHEMA,
        probe_node_layout,
        validate_collection_probe_launch,
    )

    path, saved, plan_bytes = _read(binding["plan"], plan=True)
    if path.name != "collection-plan.json":
        raise ValueError("bound runtime plan must be the archived collection-plan.json")
    plan = load_repeatability_source(path.parent, saved_plan=saved)
    reference = saved.get("runtime_observation")
    if (
        not isinstance(reference, dict)
        or not isinstance(reference.get("configuration"), str)
        or not reference["configuration"].strip()
    ):
        raise ValueError("bound collection plan lacks a recorded runtime configuration")
    launch = plan.runtime_launch
    original = source["provenance"]["launch"]
    # Paths locate config bytes; their hashes, sidecars and model revision identify
    # the checkpoint. All serving, precision and scheduler facts remain exact.
    expected, actual = deepcopy(original), deepcopy(launch)
    for value in (expected, actual):
        value.pop("deployment")
        # AISim source provenance is reviewed below, separately from the checkpoint.
        value["identity"].pop("aisimulate_revision", None)
        value["model_config"].pop("path")
        value["model_config"].setdefault("source_files", {})
    if actual != expected:
        raise ValueError(
            "collection immutable model/precision/settings differ: " + json.dumps(_differences(expected, actual))
        )
    phase = binding["phase"]
    cells = [cell for cell in plan.cells if cell.workload_kind == phase]
    if phase not in request.collection_phases or len(cells) != 1:
        raise ValueError("bound phase requires exactly one matching frozen collection cell")
    bundle = plan.runtime_instrumentation
    overrides_path = contained_file(path.parent, "generator-overrides.json")
    overrides_bytes = overrides_path.read_bytes()
    deployment = load_repeatability_deployment(path.parent, saved_plan=saved, saved_overrides=overrides_bytes)
    compared_cells, compared_deployment, controls = _collection_controls(
        plan.cells, deployment, launch["deployment"].get("extra_env") or ()
    )
    # Source identity was checked above; deployment/control differences are
    # reported below. Recover placement from the verified accepted evidence,
    # including for archived plans that predate the context field.
    total_gpus = cells[0].topology.total_gpus
    source_root = Path(source["provenance"]["observations_index"]["path"]).parent
    placement = probe_node_layout(source["provenance"], source_root, total_gpus)
    spec = plan.system_spec
    if spec is None:
        # Plan preflight precedes any collection attempt. Check its frozen
        # settings against accepted placement here; completed binding verification
        # must separately compare the attempt's retained render with that probe.
        spec = {"node": {"num_gpus_per_node": placement["gpus_per_node"]}}
    validate_collection_probe_launch(
        launch,
        bundle,
        model_path=plan.model_path,
        system=plan.system,
        backend=plan.backend,
        backend_version=plan.capability.aic_database_version,
        cells=compared_cells,
        options=plan.options,
        profile=plan.fpm_profile,
        generator_overrides=compared_deployment,
        phases=tuple(cell.workload_kind for cell in plan.cells),
        system_spec=spec,
        probe_context={
            "schema_version": LAUNCH_SCHEMA,
            "launch": launch,
            "bundle_sha256": bundle.sha256,
            "node_layout": placement,
        },
    )
    reviewed = {
        "accepted_bundle_sha256": source["provenance"]["bundle_sha256"],
        "collection_bundle_sha256": bundle.sha256,
        "collector_revision": plan.aic_revision,
        "generator_config_sha256": plan.generator_config_sha256,
        "changes": _differences(
            {
                "bundle_sha256": source["provenance"]["bundle_sha256"],
                "runtime": source["provenance"]["runtime"],
                "deployment": original["deployment"],
                "identity": original["identity"],
            },
            {
                "bundle_sha256": bundle.sha256,
                "runtime": bundle.manifest["runtime"],
                "deployment": launch["deployment"],
                "identity": launch["identity"],
            },
        ),
    }
    reviewed["changes"] = sorted([*reviewed["changes"], *controls], key=lambda item: item["field"])
    plan_file = {"path": str(path), "sha256": hashlib.sha256(plan_bytes).hexdigest()}
    deployment_file = {"path": str(overrides_path), "sha256": hashlib.sha256(overrides_bytes).hexdigest()}
    return plan_file, deployment_file, plan, cells[0], bundle, reviewed


def collection_runtime_review(request: SupportRequest, binding: dict[str, Any]) -> dict[str, Any]:
    """Describe exact runtime changes for review; never qualify observations.

    A caller must inspect these changes and add a recorded ``rationale`` before
    passing the resulting review in a binding. Settings mismatches still fail.
    """
    return _plan(request, binding, _source(request))[-1]


def _plans(request: SupportRequest, bindings: list[dict[str, Any]], source: dict[str, Any]):
    phases = [item["phase"] for item in bindings]
    if len(set(phases)) != len(phases) or set(phases) != set(request.collection_phases):
        raise ValueError("runtime bindings require each serving-role phase exactly once")
    verified = []
    for binding in bindings:
        try:
            values = _plan(request, binding, source)
            review = binding.get("review")
            required = values[-1]
            if (required["changes"] or review is not None) and (
                not isinstance(review, dict)
                or not isinstance(review.get("rationale"), str)
                or not review["rationale"].strip()
                or {key: value for key, value in review.items() if key != "rationale"} != required
            ):
                raise ValueError("exact runtime change review required: " + json.dumps(required, sort_keys=True))
            verified.append((binding, *values))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            raise ValueError(f"{binding['phase']}: {error}") from error
    return verified


def verify_collection_runtime_plans(request: SupportRequest, bindings: list[dict[str, Any]]) -> dict[str, Any]:
    """Check all phase plans before attempts exist; this is not memory evidence."""
    verified = _plans(request, bindings, _source(request))
    return {
        "status": "verified",
        "scope": "frozen collection plans and reviewed runtime changes only; live evidence remains required",
        "phases": {
            binding["phase"]: {
                "plan": deepcopy(binding["plan"]),
                "configuration": plan.runtime_configuration,
                "review": deepcopy(binding.get("review")),
            }
            for binding, _, _, plan, _, _, _ in verified
        },
    }


def _worker(result, phase=None):
    """The first worker record of the result, or of one of its phases."""
    return next(
        item["evidence"]
        for item in result["provenance"]["artifacts"]
        if item["evidence"]["kind"] == "worker" and (phase is None or item["evidence"]["phase"] == phase)
    )


def _geometry(result, phase=None):
    groups = _worker(result, phase)["cache"]["groups"]
    return [{key: value for key, value in group.items() if key != "pool_id"} for group in groups]


def _evidence(index: Path, result: dict[str, Any]) -> list[dict[str, str]]:
    from collector.fpm_forward.runtime_instrumentation import contained_file

    provenance = result["provenance"]
    files = [provenance["observations_index"]]
    for field in ("artifacts", "launch_artifacts", "runtime_artifacts"):
        files.extend(_file(contained_file(index.parent, ref["path"]), ref["sha256"]) for ref in provenance[field])
    instrumentation = provenance["instrumentation"]
    manifest = contained_file(index.parent, instrumentation["manifest"])
    files.append(_file(manifest, result["instrumentation_manifest_sha256"]))
    files.extend(
        _file(contained_file(manifest.parent, name), digest) for name, digest in instrumentation["files"].items()
    )
    return files


def verify_collection_runtime_bindings(request: SupportRequest, bindings: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify distinct successful phase attempts against unchanged accepted memory.

    Plan references carry the producer's semantic SHA; checkpoint/index references
    carry byte hashes. Recorded names, launch and bundle derive only from the plan.
    """
    from collector.fpm_forward.runner import CHECKPOINT_SCHEMA
    from collector.fpm_forward.runtime_instrumentation import contained_file, read_json
    from collector.fpm_forward.runtime_observations import validate_observation_phase
    from collector.fpm_forward.runtime_probe import probe_node_layout

    from .runtime import _resource_values, as_saved_resources, prefix_caching_evidence, runtime_probe_manifest

    source = _source(request)
    verified = _plans(request, bindings, source)
    manifest = runtime_probe_manifest(request)
    inputs = [*_evidence(Path(manifest["observations_index"]), source), *manifest["source_artifacts"]]
    phases = {}
    bound = request.profile_deployment().resources.runtime_memory.kv_cache_bytes
    for binding, plan_file, deployment_file, plan, cell, bundle, _ in verified:
        plan_path = Path(plan_file["path"])
        phase = binding["phase"]
        try:
            checkpoint_path, checkpoint, _ = _read(binding["checkpoint"])
            index, document, index_bytes = _read(binding["observations"])
            if not index.resolve().is_relative_to(plan_path.parent.resolve()):
                raise ValueError("runtime observation index escapes the frozen collection directory")
            if (
                checkpoint.get("schema") != CHECKPOINT_SCHEMA
                or checkpoint.get("plan_sha256") != plan.sha256
                or checkpoint_observation_index(checkpoint_path, checkpoint) != index.resolve()
                or checkpoint.get("runtime_observation_attempt_id") != binding["attempt_id"]
                or set(checkpoint.get("cells", {})) - {value.cell_id for value in plan.cells}
            ):
                raise ValueError("runtime checkpoint does not match the bound plan/index/attempt")
            saved = checkpoint.get("cells", {}).get(cell.cell_id, {})
            if (
                not isinstance(binding["collector_attempt_id"], str)
                or not binding["collector_attempt_id"].strip()
                or saved.get("status") != "passed"
                or saved.get("attempt_id") != binding["collector_attempt_id"]
                or saved.get("cleanup_error")
            ):
                raise ValueError("runtime phase does not match the successful native cell attempt")
            result = validate_observation_phase(
                index,
                plan.runtime_configuration,
                plan.runtime_launch,
                phase=phase,
                attempt_id=binding["attempt_id"],
                _index_snapshot=(document, index_bytes),
                expected_cell_id=cell.cell_id,
                expected_collector_attempt_id=binding["collector_attempt_id"],
            )
            if result["provenance"]["bundle_sha256"] != bundle.sha256:
                raise ValueError("runtime observation bundle differs from the frozen plan")
            total_gpus = cell.topology.total_gpus
            source_root = Path(source["provenance"]["observations_index"]["path"]).parent
            if probe_node_layout(result["provenance"], index.parent, total_gpus) != probe_node_layout(
                source["provenance"], source_root, total_gpus
            ):
                raise ValueError("formal collection hardware node layout differs from the accepted runtime probe")
            entry = document["configurations"][plan.runtime_configuration]
            attempt = next(value for value in entry["attempts"] if value["attempt_id"] == binding["attempt_id"])
            recorded = attempt["phases"][phase]
            launch_manifest = recorded["launch_manifest"]
            context = read_json(
                contained_file(index.parent, launch_manifest["path"]), expected_sha256=launch_manifest["sha256"]
            )
            for value in (recorded, context):
                if (
                    value.get("cell_id") != cell.cell_id
                    or value.get("collector_attempt_id") != binding["collector_attempt_id"]
                ):
                    raise ValueError("runtime phase does not match the successful native cell attempt")
            if recorded.get("status") != "passed":
                raise ValueError("runtime phase is not a passed collection attempt")
            original_settings, settings = (
                deepcopy(source["provenance"]["runtime_settings"]),
                deepcopy(result["provenance"]["runtime_settings"]),
            )
            settings_diff = _differences(original_settings, settings, "/runtime_settings")
            # Both spellings already passed _matches_model_path and revision/hash
            # checks independently. Do not normalize any other effective setting.
            settings["model_config"]["model"] = original_settings["model_config"]["model"]
            if settings != original_settings:
                raise ValueError(
                    "effective runtime/graph settings differ from accepted probe: " + json.dumps(settings_diff)
                )
            # The accepted probe covers every phase of the role, and its first worker record can belong to another
            # phase. The block size and Mamba cache mode of a state group follow the phase's prefix-caching mode,
            # so the bound phase compares with the same phase of the probe.
            if _geometry(result, phase) != _geometry(source, phase):
                raise ValueError("runtime cache group geometry differs from the accepted probe")
            for field in ("gpu", "device_name", "sm"):
                if _worker(result)["hardware"][field] != _worker(source)["hardware"][field]:
                    raise ValueError("runtime hardware across phases differs from the accepted probe")
            # The accepted record holds the prefix-caching settings and state block sizes of the role's first
            # phase, and this record holds those of the bound phase. Both leave the whole-record comparison: the
            # raw groups above compared the block sizes, and the settings compare per phase below. Both records
            # compare in the fields of the saved probe resources, so a session saved before transfer_bytes_per_block
            # existed is compared without it. The import of one phase takes the transfer bytes only from a phase with
            # prefix caching, so a bound phase without prefix caching leaves them out. A bound phase with prefix
            # caching compares them, also when its import holds none.
            saved = manifest["observed_resources"]
            expected = as_saved_resources(saved, _resource_values(source["resources"]))
            actual = as_saved_resources(saved, _resource_values(result["resources"]))
            prefix_caching_evidence(expected)
            cold = prefix_caching_evidence(actual).get("enable_prefix_caching") is False
            for values in (expected, actual):
                for group in values["cache_groups"]:
                    if cold:
                        group.pop("transfer_bytes_per_block", None)
                    if group["kind"] == "state":
                        group.pop("block_size_tokens")
            expected["runtime_memory"].pop("kv_cache_bytes")
            capacity = actual["runtime_memory"].pop("kv_cache_bytes")
            if actual != expected:
                raise ValueError("runtime cache layout or settings differ from the accepted probe")
            # vLLM 0.27.0 and 0.28.0 imports record no prefix-caching evidence.
            accepted = source["provenance"].get("prefix_caching", {}).get(phase)
            if result["provenance"].get("prefix_caching", {}).get(phase) != accepted:
                raise ValueError("runtime prefix-caching settings differ from the accepted probe")
            if capacity < bound:
                raise ValueError(f"runtime usable capacity {capacity} is smaller than the accepted bound {bound}")
            result["binding"] = deepcopy(binding)
            result["compatibility"] = {"status": "compatible", "runtime_settings_differences": settings_diff}
            phases[phase] = result
            inputs.extend(
                [
                    plan_file,
                    deployment_file,
                    {"path": str(checkpoint_path), "sha256": binding["checkpoint"]["sha256"]},
                    *_evidence(index, result),
                ]
            )
            inputs.extend(_file(bundle.root / name, digest) for name, digest in bundle.files.items())
            inputs.append(_file(bundle.manifest_path, bundle.manifest_sha256))
            config = plan.runtime_launch["model_config"]
            inputs.append(_file(config["path"], config["sha256"], model_config=True))
            inputs.extend(
                _file(Path(config["path"]).parent / name, digest, model_config=True)
                for name, digest in config.get("source_files", {}).items()
            )
        except (OSError, ValueError, TypeError, KeyError, AttributeError, StopIteration) as error:
            raise ValueError(f"{phase}: {error}") from error
    # The record holds the role's first collection phase, whatever order the caller binds the phases in.
    # _plans requires every collection phase exactly once.
    resources = deepcopy(phases[request.collection_phases[0]]["resources"])
    capacity = min(item["resources"]["runtime_memory"]["kv_cache_bytes"] for item in phases.values())
    provenance = {
        "source": "bound_collection_phases",
        "phases": {phase: item["provenance"] for phase, item in phases.items()},
    }
    resources["runtime_memory"].update(kv_cache_bytes=capacity, provenance=json.dumps(provenance, sort_keys=True))
    files_by_path = {}
    for ref in inputs:
        previous = files_by_path.setdefault(ref["path"], ref)
        if previous["sha256"] != ref["sha256"]:
            raise ValueError(f"runtime evidence has conflicting hashes for the same path: {ref['path']}")
    return {
        "status": "complete",
        "resources": resources,
        "phases": phases,
        "inputs": list(files_by_path.values()),
        "compatibility": {
            "status": "compatible",
            "scope": "memory compatibility only; collection-control review does not establish "
            "timing or measurement equivalence",
            "accepted_capacity_bytes": bound,
            "observed_capacity_bytes": capacity,
            "source_observations_index": manifest["observations_index"],
            "policy": "exact reviewed runtime changes; unchanged model, precision, effective settings and geometry; "
            "every phase/rank capacity at least the accepted bound",
        },
    }
