# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-backed runtime probing and CPU-only observation import."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from aisim.fpm_profile import FpmModelProfile

from .config_profile import (
    _unique_object,
    linear_block_bytes,
    linear_runtime_resources,
    load_model_config,
    profile_from_observations,
    validate_overrides,
)
from .runtime_collection import collection_runtime_review as collection_runtime_review
from .runtime_collection import verify_collection_runtime_bindings as verify_collection_runtime_bindings
from .runtime_collection import verify_collection_runtime_plans as verify_collection_runtime_plans
from .schema import (
    AGENTX_REFERENCE_CONTEXT,
    CollectionSpec,
    FPMDeployment,
    SearchProfile,
    SupportIdentity,
    SupportRequest,
    normalize_system_spec,
)

LEGACY_PROVENANCE_SCHEMA = "aisimulate-onboarding-runtime-probe/v1"
PROVENANCE_SCHEMA = "aisimulate-onboarding-runtime-probe/v2"
_PRECISION = (
    "gemm_quant_mode",
    "moe_quant_mode",
    "fmha_quant_mode",
    "kv_cache_dtype",
    "comm_quant_mode",
    "moe_backend",
    "attention_backend",
    "enable_wideep",
    "enable_eplb",
)
_TOPOLOGY = ("tensor_parallel", "attention_data_parallel", "moe_tensor_parallel", "moe_expert_parallel")


def add_runtime_parsers(actions: Any) -> None:
    from .cli import add_deployment_arguments

    probe = actions.add_parser(
        "probe-runtime", help="Preview or execute cache observations before profile geometry is known."
    )
    imported = actions.add_parser(
        "import-observations", help="Validate saved runtime evidence into fresh unaccepted profile drafts."
    )
    for parser in (probe, imported):
        parser.add_argument(
            "--checkpoint", required=True, help="Existing single onboarding checkpoint, outside output directories."
        )
        parser.add_argument(
            "--configuration", action="append", help="Existing checkpoint key; repeat or omit for every configuration."
        )
        parser.add_argument("--output-dir", required=True)
    probe.add_argument(
        "--instrumentation", help="Campaign-local YAML/JSON manifest; otherwise use a compatible bundled observer."
    )
    probe.add_argument(
        "--execute", action="store_true", help="Execute the serving role's phases for every selected configuration."
    )
    probe.add_argument("--resume", action="store_true")
    add_deployment_arguments(probe, default_executor=None)
    imported.add_argument(
        "--observations", required=True, help="Runner-owned observations.json index; observer code is never executed."
    )


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _inputs(state: Any, config: Any) -> dict[str, Any]:
    from .checkpoint import _merge

    return _merge(state.inputs, config.inputs)


def checkpoint_launch(
    state: Any,
    name: str,
    checkpoint: Path,
    deployment_overrides: dict[str, Any] | None = None,
    *,
    resolve_cpu_defaults: bool = False,
    resume_output_dir: Path | None = None,
    private_environment: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve stage-2 facts; configuration names never determine topology."""
    from collector.fpm_forward.config import model_requires_eager
    from collector.fpm_forward.runtime_probe import normalize_probe_launch

    config = state.configurations[name]
    inputs = _inputs(state, config)
    payload = deepcopy(config.draft_request)
    if "worker_type" in inputs:
        if "worker_type" in payload and payload["worker_type"] != inputs["worker_type"]:
            raise ValueError("inputs.worker_type conflicts with draft_request.worker_type")
        payload["worker_type"] = inputs["worker_type"]
    for section, model in (("identity", SupportIdentity), ("search", SearchProfile), ("collection", CollectionSpec)):
        values = dict(_object(payload.get(section, {}), f"draft_request.{section}"))
        for field in model.model_fields:
            if field in inputs:
                if field in values and values[field] is not None and values[field] != inputs[field]:
                    raise ValueError(f"inputs.{field} conflicts with draft_request.{section}.{field}")
                values[field] = inputs[field]
        payload[section] = values
    if not config.draft_request:
        payload["collection"].setdefault("prefill_cudagraph_policy", "runtime")
    if not payload.get("fpm_profile"):
        missing = [key for key in (*_TOPOLOGY, "context_length") if payload["search"].get(key) is None]
        if missing:
            raise ValueError("explicit search launch facts required: " + ", ".join(missing))
    # A probe validates launch selections, independently of a simulation
    # workload or the previous profile's observed resource envelope.
    identity = SupportIdentity.model_validate(payload["identity"])
    profile = FpmModelProfile.model_validate(payload["fpm_profile"]) if payload.get("fpm_profile") else None
    search_values = dict(payload["search"])
    if profile is not None:
        search_values.setdefault("context_length", min(profile.context_length, AGENTX_REFERENCE_CONTEXT))
    search = SearchProfile.model_validate(search_values)
    collection = CollectionSpec.model_validate(payload["collection"])
    topology = {
        "tp": search.tensor_parallel,
        "pp": 1,
        "dp": search.attention_data_parallel or 1,
        "moe_tp": search.moe_tensor_parallel or (search.tensor_parallel if identity.model_kind == "moe" else 1),
        "moe_ep": search.moe_expert_parallel or 1,
        "cp": 1,
    }
    if profile is not None and identity.framework_version is not None:
        # A checkpoint can retain its original version-pending profile while
        # the target-image probe records the resolved identity in inputs.
        profile = profile.model_copy(deep=True)
        for item in profile.deployments:
            if (
                item.backend_version is None
                and item.system == identity.gpu
                and item.backend == identity.framework
                and all(getattr(item, key) == value for key, value in topology.items())
                and (item.worker_type or "aggregated") == (payload.get("worker_type") or "aggregated")
            ):
                item.backend_version = identity.framework_version
        payload["fpm_profile"] = profile.model_dump(mode="json")
    precision = {}
    selected = (
        profile.select(
            model=identity.model,
            system=identity.gpu,
            backend=identity.framework,
            backend_version=identity.framework_version,
            tp_size=topology["tp"],
            attention_dp_size=topology["dp"],
            moe_tp_size=topology["moe_tp"],
            moe_ep_size=topology["moe_ep"],
            worker_type=payload.get("worker_type") or "aggregated",
        )
        if profile is not None
        else None
    )
    if selected is not None:
        precision.update({name: getattr(selected, name) for name in _PRECISION})
    resource_overrides = validate_overrides(inputs.get("resource_overrides"))
    provided = {key: value for key, value in resource_overrides.items() if key in _PRECISION}
    explicit = _object(inputs.get("precision", {}), "inputs.precision")
    if set(explicit) - set(_PRECISION):
        raise ValueError("unknown inputs.precision fields: " + ", ".join(sorted(set(explicit) - set(_PRECISION))))
    for key, value in explicit.items():
        if key in provided and provided[key] != value:
            raise ValueError(f"inputs.precision.{key} conflicts with resource_overrides")
        provided[key] = value
    for key, value in provided.items():
        if key in precision and precision[key] != value:
            raise ValueError(f"inputs.precision.{key} conflicts with draft profile; edit the draft before probing")
        precision[key] = value
    precision.setdefault("comm_quant_mode", "half")
    if "kv_cache_dtype" in precision:
        precision["kvcache_quant_mode"] = precision.pop("kv_cache_dtype")
    model = inputs.get("model_config")
    if isinstance(model, str):
        model = {"path": model}
    model = _object(model, "inputs.model_config (path string or path/sha256 object)")
    path = Path(model.get("path", "")).expanduser()
    # HF cache snapshots use symlinks into a blob directory. Keep the logical
    # parent so adjacent configuration sources are read from that snapshot.
    path = (path if path.is_absolute() else checkpoint.parent / path).absolute()
    model_config = load_model_config(path)
    if model.get("sha256") is not None and model["sha256"] != model_config.sha256:
        raise ValueError("model config content differs from inputs.model_config.sha256")
    # The collector's explicit local config loader reads this adjacent ModelOpt
    # sidecar. Preserve its bytes separately from the unmodified config.json.
    sidecar = path.parent / "hf_quant_config.json"
    source_files = {sidecar.name: _hash(sidecar)} if sidecar.is_file() else {}
    if model.get("source_files", source_files) != source_files:
        raise ValueError("model config sidecar files differ from inputs.model_config.source_files")
    deployment = {
        **_object(inputs.get("collection_deployment", {}), "inputs.collection_deployment"),
        **(deployment_overrides or {}),
    }
    environment = deployment.get("extra_env")
    deployment = FPMDeployment.model_validate(deployment).model_dump(mode="json", exclude_none=True)
    if resume_output_dir is not None:
        from collector.fpm_forward.runtime_probe import resolve_probe_cpu_policy

        deployment = resolve_probe_cpu_policy(name, deployment, resume_output_dir, resume=True)
    elif resolve_cpu_defaults and deployment["executor"] == "slurm":
        from collector.fpm_forward.config import resolve_slurm_cpu_policy

        cpus, binding = resolve_slurm_cpu_policy(deployment.get("cpus_per_task"), deployment.get("cpu_bind"))
        deployment.update(cpus_per_task=cpus, cpu_bind=binding)
    max_tokens = collection.max_num_tokens or (selected.resources.max_num_tokens if selected else 8192)
    max_sequences = collection.max_batch_size or (selected.resources.max_batch_size if selected else 256)
    if max_tokens < max_sequences:
        raise ValueError("resolved collection max_num_tokens must be at least max_batch_size")
    if private_environment is not None:
        private_environment[name] = deepcopy(environment)
    hardware = {}
    if payload.get("system_spec") is not None:
        if not isinstance(payload["system_spec"], str):
            raise ValueError("draft_request.system_spec must be a hardware YAML string")
        try:
            hardware["system_spec"] = normalize_system_spec(payload["system_spec"], identity)
            identity = identity.model_copy(update={"sm": hardware["system_spec"]["gpu"]["sm_version"]})
        except yaml.YAMLError as exc:
            raise ValueError("draft_request.system_spec contains invalid hardware YAML") from exc
        except ValueError as exc:
            if isinstance(exc.__cause__, yaml.YAMLError):
                raise ValueError("draft_request.system_spec contains invalid hardware YAML") from exc
            raise
    launch = normalize_probe_launch(
        {
            **({"worker_type": payload["worker_type"]} if payload.get("worker_type") is not None else {}),
            **hardware,
            "identity": identity.model_dump(mode="json", exclude_none=True),
            "topology": topology,
            "precision": precision,
            "collection": {
                "max_model_len": search.context_length,
                "max_num_batched_tokens": max_tokens,
                "max_num_seqs": max_sequences,
                "gpu_memory_utilization": collection.memory_fraction,
                "prefill_cudagraph_policy": collection.prefill_cudagraph_policy,
                "enforce_eager": model_requires_eager(model_config.suggestions.get("architecture"), collection),
                "max_prefill_cudagraph_size": collection.max_prefill_cudagraph_size,
                **{
                    field: getattr(collection, field)
                    for field in (
                        "cudagraph_mode",
                        "cudagraph_capture_sizes",
                        "max_cudagraph_capture_size",
                        "warmup_iterations",
                    )
                    if getattr(collection, field) is not None
                },
            },
            "model_config": {
                "path": str(path),
                "sha256": model_config.sha256,
                **({"source_files": source_files} if source_files else {}),
            },
            "deployment": deployment,
        },
        allow_pending_version=True,
    )
    return payload, launch, resource_overrides


def _snapshot(index: Path, name: str, destination: Path) -> tuple[Path, list[str]]:
    """Copy one active attempt, verifying bytes without executing observer code."""
    from collector.fpm_forward.runtime_instrumentation import contained_file, load_instrumentation, read_json

    content = index.read_bytes()
    document = read_json(index)
    saved = deepcopy(_object(document["configurations"].get(name, {}), "observation configuration"))
    attempts = saved.get("attempts", [])
    if not isinstance(attempts, list) or any(not isinstance(attempt, dict) for attempt in attempts):
        raise ValueError("observation attempts must be a list of objects")
    active = [attempt for attempt in attempts if attempt.get("attempt_id") == saved.get("active_attempt_id")]
    if len(active) == 1:
        saved["attempts"] = active
    destination.mkdir(parents=True)
    diagnostics = []

    def copy_file(relative: str, digest: str | None = None) -> None:
        try:
            source = contained_file(index.parent, relative)
            data = source.read_bytes()
            if digest is not None and hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"artifact hash mismatch: {relative}")
            target = destination / "raw" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f"conflicting snapshot artifact: {relative}")
            target.write_bytes(data)
        except (OSError, ValueError) as exc:
            diagnostics.append(str(exc))

    for attempt in saved.get("attempts", []):
        try:
            manifest_path = contained_file(index.parent, attempt["bundle"]["manifest"])
            bundle = load_instrumentation(manifest_path)
            if bundle.sha256 != attempt["bundle"]["sha256"]:
                raise ValueError("instrumentation bundle hash mismatch")
            copy_file(str(manifest_path.relative_to(index.parent)))
            for relative, digest in bundle.files.items():
                copy_file(str((bundle.root / relative).relative_to(index.parent)), digest)
            attempt["bundle"]["manifest"] = "raw/" + attempt["bundle"]["manifest"]
        except (KeyError, TypeError, OSError, ValueError) as exc:
            diagnostics.append(str(exc))
        for phase in _object(attempt.get("phases", {}), "observation phases").values():
            phase = _object(phase, "observation phase")
            for ref in [phase.get("launch_manifest", {}), *phase.get("artifacts", [])]:
                try:
                    copy_file(ref["path"], ref["sha256"])
                    ref["path"] = "raw/" + ref["path"]
                except (KeyError, TypeError) as exc:
                    diagnostics.append(f"invalid artifact reference: {exc}")
    (destination / "source-index.json").write_bytes(content)
    target = destination / "observations.json"
    target.write_text(_json({"schema_version": document.get("schema_version"), "configurations": {name: saved}}))
    return target, diagnostics


def runtime_probe_manifest(request: SupportRequest) -> dict[str, Any] | None:
    selected = request.profile_deployment()
    runtime = selected.resources.runtime_memory if selected else None
    if runtime is None:
        return None
    return _probe_provenance(runtime.provenance)


def _invalid_json_constant(value: str) -> None:
    raise ValueError(f"{value} is not a JSON value")


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"JSON number out of range: {value}")
    return number


def _parse_runtime_provenance(provenance: Any) -> dict[str, Any] | None:
    if not isinstance(provenance, str):
        return None
    text = provenance.lstrip(" \t\r\n").removeprefix("\ufeff")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_json_constant,
            parse_float=_finite_json_float,
        )
    except ValueError as error:
        start = re.sub(r"^[\s\ufeff]+", "", provenance)
        if not start.startswith(("{", "[")):
            return None
        # A comma or quote within an operator's unquoted label is ordinary text. An array starts
        # with a JSON value, a string, or a container. A date or build identifier is a whole word.
        label = re.match(r"^\[([^\]\r\n]+)\](?:\s|$)", start)
        if label and any(char.isalnum() for char in label[1]):
            first = re.split(r"[,\s]", label[1].lstrip(), maxsplit=1)[0]
            if first and first[0] not in '"[{}':
                try:
                    json.loads(first, parse_int=str, parse_float=str, parse_constant=str)
                except ValueError:
                    if not re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]*)?", first):
                        return None
        raise ValueError(f"invalid structured runtime memory provenance: {error}") from error
    if not isinstance(value, (dict, list)):
        return None
    if not isinstance(value, dict):
        raise ValueError("structured runtime memory provenance must be an object")
    return value


def _probe_provenance(provenance: Any) -> dict[str, Any] | None:
    value = _parse_runtime_provenance(provenance)
    schema = value.get("schema_version") if isinstance(value, dict) else None
    snapshot = value.get("nixl_observation") if isinstance(value, dict) else None
    if (
        schema != PROVENANCE_SCHEMA
        and isinstance(snapshot, dict)
        and ("worker_observations" in snapshot or "worker_observations_sha256" in snapshot)
    ):
        raise ValueError("a bound NIXL observation requires the current runtime probe schema")
    if schema not in (LEGACY_PROVENANCE_SCHEMA, PROVENANCE_SCHEMA):
        if isinstance(schema, str) and schema.startswith("aisimulate-onboarding-runtime-probe/"):
            raise ValueError(f"unsupported onboarding runtime probe version: {schema}")
        return None
    if (
        schema == LEGACY_PROVENANCE_SCHEMA
        and "nixl_observation" in value
        and (
            not isinstance(snapshot, dict)
            or ("worker_attention_backends" in snapshot and not isinstance(snapshot["worker_attention_backends"], list))
        )
    ):
        raise ValueError("invalid legacy NIXL observation")
    if value["schema_version"] != LEGACY_PROVENANCE_SCHEMA and (
        not isinstance(snapshot, dict)
        or not isinstance(snapshot.get("runtime_settings"), dict)
        or not isinstance(snapshot.get("worker_observations"), list)
        or not isinstance(snapshot.get("worker_observations_sha256"), str)
    ):
        raise ValueError("onboarding runtime probe is missing its NIXL observation")
    if (
        any(
            not isinstance(value.get(key), str) or not value[key]
            for key in ("checkpoint", "configuration", "observations_index")
        )
        or any(
            not isinstance(value.get(key), dict) for key in ("observed_resources", "model_metadata", "user_overrides")
        )
        or not isinstance(value.get("source_artifacts"), list)
        or any(
            not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or not isinstance(ref.get("sha256"), str)
            for ref in value.get("source_artifacts", [])
        )
    ):
        raise ValueError("invalid onboarding runtime probe provenance")
    return value


def _worker_attention_backends(evidence: dict[str, Any]) -> list:
    return [
        item["evidence"].get("attention_backend")
        for item in evidence["artifacts"]
        if item["evidence"]["kind"] == "worker"
    ]


# The original v2 compact writer retained lowercase backend selectors and omitted the installed worker version.
_LATER_WORKER_FIELDS = (
    "recorded_backend_sets",
    "runtime_version",
    "backend_class_count",
    "backend_class_groups",
    "backend_selected_names",
    "packed_backend_names_complete",
    "transfer_widths",
    "group_layers",
    "packed_mla_members",
    "packed_mla_group_count",
    "gpu_mla_pages",
    "backend_name_source",
)


def _old_worker_projection(rows: list[dict[str, Any]], fields: tuple[str, ...] = _LATER_WORKER_FIELDS) -> bool:
    return isinstance(rows, list) and all(
        isinstance(row, dict) and not any(key in row for key in fields) for row in rows
    )


def _has_selected_class_bounds(rows: list[dict[str, Any]]) -> bool:
    return isinstance(rows, list) and any(
        isinstance(row, dict)
        and isinstance(bounds := row.get("backend_selected_names"), dict)
        and "class_bounds" in bounds
        for row in rows
    )


def _has_page_or_query_geometry(rows: list[dict[str, Any]]) -> bool:
    return isinstance(rows, list) and any(
        isinstance(row, dict)
        and (
            "gpu_mla_pages" in row
            or (isinstance(heads := row.get("uniform_attention"), dict) and "query_heads" in heads)
        )
        for row in rows
    )


def _has_mla_region_sizes(rows: list[dict[str, Any]]) -> bool:
    return isinstance(rows, list) and any(
        isinstance(row, dict) and isinstance(pages := row.get("gpu_mla_pages"), dict) and "block_tokens" in pages
        for row in rows
    )


def _worker_observations(
    evidence: dict[str, Any],
    architecture: str | None = None,
    *,
    checkpoint: Path | None = None,
    kv_cache_bytes: int | None = None,
    cache_groups: list[dict[str, Any]] | None = None,
    old_projection: bool = False,
    previous_layouts: bool = False,
    include_coverage: bool = True,
    include_class_groups: bool = True,
    include_selected_names: bool = True,
    include_class_bounds: bool = True,
    include_transfer_widths: bool = True,
    include_group_layers: bool = True,
    include_packed_members: bool = True,
    include_packed_group_count: bool = True,
    include_page_or_query_geometry: bool = True,
    include_mla_region_sizes: bool = True,
) -> list:
    from aisim import _runtime

    records = []
    for item in evidence["artifacts"]:
        record = item["evidence"]
        if (
            checkpoint is not None
            and record.get("kind") in ("worker", "scheduler")
            and (reference := record.get("launch", {}).get("model_config"))
        ):
            # Preserve the observer's digest. Rust verifies the staged content against it.
            launch = {**record["launch"], "model_config": {**reference, "path": str(checkpoint)}}
            record = {**record, "launch": launch}
        records.append({**item, "evidence": record})
    workers = json.loads(
        _runtime.nixl_worker_observations(
            json.dumps({**evidence, "artifacts": records}),
            architecture,
            kv_cache_bytes,
            json.dumps(cache_groups) if cache_groups is not None else None,
            previous_layouts=previous_layouts,
        )
    )
    if old_projection:
        for worker in workers:
            for key in _LATER_WORKER_FIELDS:
                worker.pop(key, None)
    elif not include_coverage:
        # The next writer retained exact spelling but had no source for the selected
        # names and no upper bound for dotted class identities.
        for worker in workers:
            worker.pop("backend_name_source", None)
            if classes := worker.get("backend_class_count"):
                classes.pop("upper_bound", None)
    if old_projection or not include_page_or_query_geometry:
        for worker in workers:
            worker.pop("gpu_mla_pages", None)
            if (attention := worker.get("uniform_attention")) and "query_heads" in attention:
                del attention["query_heads"]
                # Older writers emitted a constructor only with KV dimensions or a known NemotronH layer order.
                if not attention.keys() - {"architecture", "ordered_architecture", "query_head_candidates"} and not (
                    attention.get("architecture") == "NemotronHForCausalLM" and attention.get("ordered_architecture")
                ):
                    del worker["uniform_attention"]
    if not include_mla_region_sizes:
        for worker in workers:
            if pages := worker.get("gpu_mla_pages"):
                pages.pop("block_tokens", None)
                pages.pop("region_widths", None)
    if not include_packed_group_count:
        for worker in workers:
            worker.pop("packed_mla_group_count", None)
    if not include_packed_members:
        for worker in workers:
            worker.pop("packed_mla_members", None)
    if not include_transfer_widths:
        for worker in workers:
            worker.pop("transfer_widths", None)
    if not include_group_layers:
        for worker in workers:
            worker.pop("group_layers", None)
    if not include_class_groups:
        for worker in workers:
            worker.pop("backend_class_groups", None)
    if not include_selected_names:
        for worker in workers:
            worker.pop("backend_selected_names", None)
    elif not include_class_bounds:
        for worker in workers:
            if selected := worker.get("backend_selected_names"):
                selected.pop("class_bounds", None)
    return workers


def _worker_observation_digest(
    snapshot: dict[str, Any],
    evidence: dict[str, Any],
    inventory: dict[str, Any],
    *,
    draft: bool = False,
    cell: dict[str, Any] | None = None,
) -> str:
    from aisim import _runtime

    source = (
        evidence["plan_sha256"]
        if evidence.get("source") == "vllm_initialized_cache"
        else evidence["observations_index"]["sha256"]
    )
    references = {k: inventory[k] for k in ("observations_index", "source_artifacts", "formal_data") if k in inventory}
    resources = inventory.get("observed_resources") if draft else cell
    return _runtime.nixl_observation_digest(
        json.dumps(snapshot),
        source,
        json.dumps(references),
        draft,
        json.dumps(resources) if resources is not None else None,
    )


def _probe_sources(index: Path, evidence: dict[str, Any], digests: dict[Path, str]) -> list[dict[str, str]]:
    root = index.parent
    kinds = {index: "observations_index", root / "launch.json": "launch", root / "model-config.json": "model_config"}
    for artifact in evidence["artifacts"]:
        kinds[root / artifact["path"]] = artifact["evidence"]["kind"]
    for launch in evidence["launch_artifacts"]:
        kinds[root / launch["path"]] = "launch_manifest"
    for artifact in evidence["runtime_artifacts"]:
        kinds[root / artifact["path"]] = artifact.get("kind", "runtime_artifact")
    if kinds.keys() - digests.keys():
        raise ValueError("runtime probe provenance is missing immutable source artifacts")
    return [
        {"path": str(path), "sha256": digest, **({"kind": kinds[path]} if path in kinds else {})}
        for path, digest in sorted(digests.items())
    ]


def _observed_transfer_settings(
    evidence: dict[str, Any],
    *,
    schema: str,
    inventory: dict[str, Any],
    old_projection: bool = False,
    previous_layouts: bool = False,
    include_coverage: bool = True,
    include_class_groups: bool = True,
    include_selected_names: bool = True,
    include_class_bounds: bool = True,
    include_transfer_widths: bool = True,
    include_group_layers: bool = True,
    include_packed_members: bool = True,
    include_packed_group_count: bool = True,
    include_page_or_query_geometry: bool = True,
    include_mla_region_sizes: bool = True,
) -> dict[str, Any]:
    """Retain the initialized NIXL fields when an import replaces raw rank records with source hashes."""
    settings = evidence["runtime_settings"]
    sections = {"model_config": ("model", "dtype"), "cache_config": ("cache_dtype",)}
    if schema != LEGACY_PROVENANCE_SCHEMA:
        sections["scheduler_config"] = ("disable_hybrid_kv_cache_manager",)
    snapshot = {
        "runtime_settings": {
            section: {key: settings[section][key] for key in fields if key in settings[section]}
            for section, fields in sections.items()
            if section in settings
        }
    }
    if schema == LEGACY_PROVENANCE_SCHEMA:
        snapshot["worker_attention_backends"] = _worker_attention_backends(evidence)
    else:
        architecture = inventory.get("model_metadata", {}).get("architecture")
        staged = Path(inventory["observations_index"]).with_name("model-config.json")
        snapshot["worker_observations"] = _worker_observations(
            evidence,
            architecture,
            checkpoint=staged if staged.is_file() else None,
            kv_cache_bytes=inventory["observed_resources"]["runtime_memory"]["kv_cache_bytes"],
            cache_groups=inventory["observed_resources"]["cache_groups"],
            old_projection=old_projection,
            previous_layouts=previous_layouts,
            include_coverage=include_coverage,
            include_class_groups=include_class_groups,
            include_selected_names=include_selected_names,
            include_class_bounds=include_class_bounds,
            include_transfer_widths=include_transfer_widths,
            include_group_layers=include_group_layers,
            include_packed_members=include_packed_members,
            include_packed_group_count=include_packed_group_count,
            include_page_or_query_geometry=include_page_or_query_geometry,
            include_mla_region_sizes=include_mla_region_sizes,
        )
        if version := evidence.get("runtime", {}).get("version"):
            snapshot["runtime"] = {"version": version}
        snapshot["worker_observations_sha256"] = _worker_observation_digest(snapshot, evidence, inventory, draft=True)
    return snapshot


def _resource_values(resources: dict[str, Any]) -> dict[str, Any]:
    values = deepcopy(resources)
    values.pop("provenance", None)
    values.get("runtime_memory", {}).pop("provenance", None)
    return values


# Cache group fields that sessions imported before these fields existed did not save. The import of a vLLM 0.33.0
# record writes prefix_cacheable, and it writes transfer_bytes_per_block only for the measured cache shape from a
# probe phase with prefix caching.
_LATER_GROUP_FIELDS = ("prefix_cacheable", "transfer_bytes_per_block")
# Later observations of the vLLM version and initialized model dtype.
_LATER_MEMORY_FIELDS = ("runtime_framework_version", "model_dtype")


def as_saved_resources(saved: dict[str, Any], fresh: dict[str, Any]) -> dict[str, Any]:
    """A fresh import of saved evidence, without each later field that the saved resources lack in its place.

    A session imported before these fields existed saved its cache groups and its runtime memory without them, and it
    still matches a fresh import of the same evidence. Each field of each group, and each later field of the runtime
    memory, counts on its own: a saved record that states a field must state the fresh value, and a saved record that
    states a field that the fresh import leaves out does not match.
    """
    result = deepcopy(fresh)
    saved_memory, memory = saved.get("runtime_memory"), result.get("runtime_memory")
    if isinstance(saved_memory, dict) and isinstance(memory, dict):
        for name in _LATER_MEMORY_FIELDS:
            if name not in saved_memory:
                memory.pop(name, None)
    saved_groups, groups = saved.get("cache_groups"), result.get("cache_groups")
    if isinstance(saved_groups, list) and isinstance(groups, list) and len(saved_groups) == len(groups):
        for old, new in zip(saved_groups, groups, strict=True):
            if isinstance(old, dict) and isinstance(new, dict):
                for name in _LATER_GROUP_FIELDS:
                    if name not in old:
                        new.pop(name, None)
    return result


def prefix_caching_evidence(resources: dict[str, Any]) -> dict[str, Any]:
    """Remove the prefix-caching settings from a runtime memory record and return them.

    The record holds the settings of one phase: the first collection phase of the role that its validation covers.
    Records of vLLM 0.27.0 and 0.28.0 hold none, so they give an empty result.
    """
    runtime = resources["runtime_memory"]
    return {
        key: runtime.pop(key)
        for key in ("enable_prefix_caching", "mamba_cache_mode", "hash_block_size_tokens")
        if key in runtime
    }


def _request_launch(request: SupportRequest, launch: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(launch)
    if request.worker_type is None:
        result.pop("worker_type", None)
    else:
        result["worker_type"] = request.worker_type
    result["identity"] = request.identity.model_dump(mode="json", exclude_none=True)
    if request.system_spec is None:
        result.pop("system_spec", None)
    else:
        # Probe launches are frozen through JSON, which stringifies numeric YAML mapping keys.
        result["system_spec"] = json.loads(
            json.dumps(normalize_system_spec(request.system_spec, request.identity), allow_nan=False)
        )
    parallel = request.parallelism()
    result["topology"].update(
        tp=parallel["tensor"],
        dp=parallel["attention_data"],
        moe_tp=parallel["moe_tensor"],
        moe_ep=parallel["moe_expert"],
    )
    selected = request.profile_deployment()
    result["precision"] = {
        ("kvcache_quant_mode" if key == "kv_cache_dtype" else key): getattr(selected, key) for key in _PRECISION
    }
    scheduler = request.scheduler_limits()
    result["collection"].update(
        max_model_len=request.search.context_length,
        max_num_batched_tokens=scheduler["max_batched_tokens"],
        max_num_seqs=scheduler["max_sequences"],
        gpu_memory_utilization=request.collection.memory_fraction,
        prefill_cudagraph_policy=request.collection.prefill_cudagraph_policy,
        max_prefill_cudagraph_size=request.collection.max_prefill_cudagraph_size
        or (2048 if request.collection.prefill_cudagraph_policy == "explicit" else None),
    )
    for field in ("cudagraph_mode", "cudagraph_capture_sizes", "max_cudagraph_capture_size"):
        value = getattr(request.collection, field)
        if value is None:
            result["collection"].pop(field, None)
        else:
            result["collection"][field] = value
    if "warmup_iterations" in result["collection"]:
        from collector.fpm_forward.config import FPM_WARMUP_ITERATIONS

        # A launch holds the count that the probe ran with: normalize_probe_launch writes the collector default
        # when the request names none. So None compares as that default and never removes the field.
        warmup = request.collection.warmup_iterations
        result["collection"]["warmup_iterations"] = FPM_WARMUP_ITERATIONS if warmup is None else warmup
    return result


def _ordered_runtime_evidence(value: Any) -> Any:
    """Compare recovered evidence with the portable manifest, including its embedded cell JSON."""
    if isinstance(value, list):
        return [_ordered_runtime_evidence(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if (
            key == "provenance"
            and "kv_cache_bytes" in value
            and isinstance(item, str)
            and (evidence := _parse_runtime_provenance(item)) is not None
        ):
            result[key] = _json(_ordered_runtime_evidence(evidence))
            continue
        item = _ordered_runtime_evidence(item)
        if isinstance(item, list) and key in (
            "source_artifacts",
            "formal_data",
            "artifacts",
            "runtime_artifacts",
            "launch_artifacts",
            "worker_observations",
            "rank_capacities",
            "worker_observation_digests",
        ):
            item.sort(key=_json)
        result[key] = item
    return result


def _has_indexed_cell(manifest: dict[str, Any]) -> bool:
    indexed = False
    compact = manifest.get("observation_provenance") in ("source_references", "source_references_v2")
    cells = manifest.get("cell_observations", [])
    if not isinstance(cells, list):
        raise ValueError("finalized cell_observations must be a list")
    if compact and not cells:
        raise ValueError("compact finalization requires a nonempty cell_observations list")
    for cell in cells:
        try:
            evidence = _parse_runtime_provenance(cell["runtime_memory"]["provenance"])
        except (KeyError, TypeError, ValueError) as error:
            if compact:
                raise ValueError(f"unreadable finalized runtime cell provenance: {error}") from error
            if isinstance(error, ValueError):
                raise
            continue
        if compact and (
            not isinstance(evidence, dict)
            or evidence.get("source") not in ("runtime_observations", "vllm_initialized_cache")
        ):
            raise ValueError("invalid finalized runtime cell provenance")
        indexed |= isinstance(evidence, dict) and evidence.get("source") == "runtime_observations"
    return indexed


def _matches_finalized_resources(
    request: SupportRequest,
    source: SupportRequest,
    observations: list[dict[str, Any]],
    evidence: dict[str, Any],
    manifest: dict[str, Any],
) -> bool:
    """Compare the complete saved resources with each applicable projection of the verified sources."""
    from .finalization import _finalized_resources

    actual = _ordered_runtime_evidence(request.profile_deployment().resources.model_dump(mode="json"))
    observation_format = manifest.get("observation_provenance", "source_references")
    projections = (False, True) if observation_format == "source_references_v2" else (False,)
    for previous_layouts in projections:
        expected, _ = _finalized_resources(
            source,
            observations,
            evidence,
            source_references="observation_provenance" in manifest,
            observation_format=observation_format,
            saved_manifest=manifest,
            previous_layouts=previous_layouts,
        )
        if actual == _ordered_runtime_evidence(expected):
            return True
    return False


def _matches_saved_launch(
    request: SupportRequest, expected: dict[str, Any], saved: dict[str, Any], *, _finalized_source: bool = False
) -> bool:
    """Bind a legacy launch to accepted collection inputs, including retained finalized sources."""
    if expected == saved:
        return True
    if "system_spec" not in expected or "system_spec" in saved:
        return False
    legacy = {key: value for key, value in expected.items() if key != "system_spec"}
    if legacy != saved:
        return False
    manifest = runtime_probe_manifest(request)
    if manifest is None:
        return False
    from .checkpoint import Checkpoint, Configuration, _context, _load, _resolve, _target
    from .plan import request_id

    try:
        checkpoint = _target(manifest["checkpoint"])
        state = _load(checkpoint)
        config = state.configurations[manifest["configuration"]]

        def candidates():
            yield state, config
            if _finalized_source:
                # Registration replaces the draft and clears acceptance. Only
                # finalized provenance verification may use retained acceptance.
                for item in reversed(config.history):
                    if item.get("acceptance") is not None:
                        yield (
                            Checkpoint(inputs=item["shared_inputs"], artifacts=item["shared_artifacts"]),
                            Configuration(
                                inputs=item["inputs"],
                                artifacts=item["artifacts"],
                                draft_request=item["draft_request"],
                                acceptance=item["acceptance"],
                            ),
                        )

        for accepted_state, accepted_config in candidates():
            if (
                accepted_config.acceptance is None
                or accepted_config.acceptance.sha256 != _context(accepted_state, accepted_config, "acceptance")
                or request_id(SupportRequest.model_validate(accepted_config.draft_request)) != request_id(request)
            ):
                continue
            # Check bytes without recursively verifying request/profile artifacts
            # through this same compatibility path. Validation-only edits do not
            # change collection identity or the accepted source snapshot.
            refs = (*accepted_state.artifacts.values(), *accepted_config.artifacts.values())
            if all(
                (path := _resolve(checkpoint.parent, ref.path)).is_file() and _hash(path) == ref.sha256
                for ref in refs
                if ref.scope == "input" and not ref.archived
            ):
                return True
    except (OSError, ValueError, KeyError):
        return False
    return False


def verify_runtime_profile(request: SupportRequest, *, _finalized_source: bool = False) -> dict[str, Any] | None:
    """Revalidate source files and the exact runtime binding of an imported draft."""
    manifest = runtime_probe_manifest(request)
    if manifest is None:
        from .finalization import (
            _verify_collection,
            finalization_manifest,
            verify_finalized_quality,
        )
        from .plan import request_id

        finalized = finalization_manifest(request)
        quality = verify_finalized_quality(finalized) if finalized is not None else None
        if finalized is not None and (
            _has_indexed_cell(finalized) or "runtime_compatibility" in finalized or "runtime_probe" in finalized
        ):
            compatible = finalized.get("runtime_compatibility")
            index = compatible.get("source_observations_index") if isinstance(compatible, dict) else None
            probe = _probe_provenance(json.dumps(finalized.get("runtime_probe")))
            if not index or probe is None or probe["observations_index"] != index:
                raise ValueError("finalized runtime compatibility requires its source runtime probe")
        if finalized is not None and "runtime_probe" in finalized:
            root = Path(finalized["source_directory"])
            original = SupportRequest.from_yaml(root / "request.yaml")
            if request_id(original) != finalized.get("source_request_id"):
                raise ValueError("finalized runtime source request changed")
            source = verify_runtime_profile(original, _finalized_source=True)
            if source is None or _ordered_runtime_evidence(finalized["runtime_probe"]) != _ordered_runtime_evidence(
                runtime_probe_manifest(original)
            ):
                raise ValueError("finalized runtime probe provenance changed")
            observations, evidence, _, _ = _verify_collection(
                original, root, memory_revision=finalized.get("memory_revision"), _finalized_source=True
            )
            if quality is not None:
                evidence["collection_quality"] = quality
            if not _matches_finalized_resources(request, original, observations, evidence, finalized):
                raise ValueError("finalized runtime resources differ from verified formal observations")
            launch = source["provenance"]["launch"]
            if _request_launch(request, launch) != _request_launch(original, launch):
                raise ValueError("finalized runtime settings changed; a compatible fresh probe is required")
            metadata = {
                key: getattr(request.fpm_profile, key) for key in ("architecture", "context_length", "num_experts")
            }
            if metadata != finalized["runtime_probe"]["model_metadata"]:
                raise ValueError("finalized model metadata changed; a compatible fresh probe is required")
        elif finalized is not None:
            from aisim import _runtime

            resources = request.profile_deployment().resources
            memory = resources.runtime_memory
            selected = None
            if finalized.get("observation_provenance") == "source_references_v2":
                selected = resources.model_dump_json(exclude={"runtime_memory": {"provenance"}}, exclude_none=True)
            _runtime.observed_model_dtype(memory.provenance, memory.model_dtype, selected)
        return None
    from collector.fpm_forward.runtime_instrumentation import read_json
    from collector.fpm_forward.runtime_observations import validate_observations

    covered = {}
    for ref in manifest["source_artifacts"]:
        path = Path(ref["path"])
        if path.is_symlink() or not path.is_file() or _hash(path) != ref["sha256"]:
            raise ValueError(f"runtime probe source artifact changed: {path}")
        covered[path] = ref["sha256"]
    index = Path(manifest["observations_index"])
    if {index, index.parent / "launch.json", index.parent / "model-config.json"} - covered.keys():
        raise ValueError("runtime probe provenance is missing immutable source artifacts")
    name = manifest["configuration"]
    launch = read_json(index)["configurations"][name]["launch"]
    result = validate_observations(index, {name: launch})[name]
    if result["status"] != "complete":
        raise ValueError("runtime probe evidence is incomplete: " + "; ".join(result["diagnostics"]))
    if not _matches_saved_launch(
        request, _request_launch(request, launch), launch, _finalized_source=_finalized_source
    ):
        raise ValueError("runtime-affecting draft edits require a compatible fresh probe")
    expected = as_saved_resources(manifest["observed_resources"], _resource_values(result["resources"]))
    if manifest["observed_resources"] != expected:
        raise ValueError("saved observed resources differ from immutable runtime evidence")
    if "nixl_observation" in manifest:
        saved = deepcopy(manifest["nixl_observation"])
        if manifest["schema_version"] == PROVENANCE_SCHEMA and sorted(
            manifest["source_artifacts"], key=_json
        ) != sorted(_probe_sources(index, result["provenance"], covered), key=_json):
            raise ValueError("runtime probe provenance differs from its immutable source artifacts")
        workers = saved.get("worker_observations", [])
        if "worker_observations" in saved:
            if saved["worker_observations_sha256"] != _worker_observation_digest(
                saved, result["provenance"], manifest, draft=True
            ):
                raise ValueError("saved NIXL settings differ from immutable runtime evidence")
            workers.sort(key=_json)
        # Both writers used v2. Reconstruct each complete snapshot, including its digest,
        # from the authenticated source records. A checkpoint must match one writer exactly.
        projections = (False, True) if manifest["schema_version"] == PROVENANCE_SCHEMA else (False,)
        for previous_layouts in projections:
            fresh = _observed_transfer_settings(
                result["provenance"],
                schema=manifest["schema_version"],
                inventory=manifest,
                old_projection=_old_worker_projection(workers),
                previous_layouts=previous_layouts,
                include_coverage=not _old_worker_projection(workers, ("backend_name_source",)),
                include_class_groups=not _old_worker_projection(workers, ("backend_class_groups",)),
                include_selected_names=not _old_worker_projection(workers, ("backend_selected_names",)),
                include_class_bounds=_has_selected_class_bounds(workers),
                include_transfer_widths=not _old_worker_projection(workers, ("transfer_widths",)),
                include_group_layers=not _old_worker_projection(workers, ("group_layers",)),
                include_packed_group_count=not _old_worker_projection(workers, ("packed_mla_group_count",)),
                include_packed_members=not _old_worker_projection(workers, ("packed_mla_members",)),
                include_page_or_query_geometry=_has_page_or_query_geometry(workers),
                include_mla_region_sizes=_has_mla_region_sizes(workers),
            )
            if "worker_observations" in fresh:
                fresh["worker_observations"].sort(key=_json)
            if saved == fresh:
                break
        else:
            raise ValueError("saved NIXL settings differ from immutable runtime evidence")
    selected = request.profile_deployment()
    actual = _resource_values(selected.resources.model_dump(mode="json"))
    observed_capacity = expected["runtime_memory"].pop("kv_cache_bytes")
    actual_capacity = actual["runtime_memory"].pop("kv_cache_bytes")
    # The draft holds the grouped evidence, or the same evidence in the linear layout. Only the evidence decides
    # which layouts exist. Import validated the complete role of this evidence with the same rule, so both records
    # hold the prefix-caching settings of the same phase, and the whole records compare. The draft records no other
    # phase: the source artifact hashes above pin the records, and so the settings, of every phase.
    linear = linear_runtime_resources(expected)
    if actual != expected and actual != linear:
        raise ValueError("runtime cache geometry or settings changed; a compatible fresh probe is required")
    overrides = (
        {}
        if actual_capacity == observed_capacity
        else {
            "runtime_memory.kv_cache_bytes": {
                "observed": observed_capacity,
                "value": actual_capacity,
                "source": "user override; assumption, not a runtime measurement",
            }
        }
    )
    if manifest.get("user_overrides", {}) != overrides:
        raise ValueError(
            "resource edits require checkpoint registration to preserve observed values and label user overrides"
        )
    if overrides and actual == linear:
        # The plan counts whole tokens of a linear profile, but vLLM allocates whole blocks. A whole multiple of the
        # smallest capacity that fills whole cache blocks in every group keeps the two counts equal. The grouped
        # estimate already counts whole blocks.
        block = linear_block_bytes(expected)
        if actual_capacity % block:
            raise ValueError(
                f"the runtime_memory.kv_cache_bytes override {actual_capacity} is not a whole multiple of {block} "
                f"bytes ({block // linear['kv_bytes_per_token']} tokens). That is the smallest capacity that fills "
                "whole cache blocks in every measured group. A linear runtime profile needs whole blocks. The nearest "
                f"lower capacity of whole blocks is {actual_capacity // block * block} bytes"
            )
    metadata = {key: getattr(request.fpm_profile, key) for key in ("architecture", "context_length", "num_experts")}
    if metadata != manifest["model_metadata"]:
        raise ValueError("model metadata edits require a compatible fresh probe")
    return result


def preserve_runtime_overrides(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Keep observed source values when checkpoint edits change a resource assumption."""
    profile = previous.get("fpm_profile")
    deployments = profile.get("deployments", []) if isinstance(profile, dict) else []
    if not isinstance(deployments, list):
        return current
    payload = deepcopy(current)
    for position, deployment in enumerate(deployments):
        if not isinstance(deployment, dict):
            continue
        resources = deployment.get("resources")
        runtime = resources.get("runtime_memory") if isinstance(resources, dict) else None
        manifest = _probe_provenance(runtime.get("provenance")) if isinstance(runtime, dict) else None
        if manifest is None or not payload.get("fpm_profile"):
            continue
        # Removing the whole profile leaves an incomplete draft. Its prior
        # request/evidence and acceptance are retained by checkpoint history.
        updated_deployments = payload["fpm_profile"].get("deployments", [])
        if position >= len(updated_deployments):
            continue
        updated_resources = updated_deployments[position].get("resources", {})
        updated_runtime = updated_resources.get("runtime_memory", {})
        updated = _probe_provenance(updated_runtime.get("provenance")) if isinstance(updated_runtime, dict) else None
        if updated is None:
            from .finalization import finalization_manifest
            from .plan import request_id

            request = SupportRequest.model_validate(current)
            finalized = finalization_manifest(request)
            if finalized is not None and (
                (
                    _ordered_runtime_evidence(finalized.get("runtime_probe")) == _ordered_runtime_evidence(manifest)
                    and finalized.get("source_request_id") == request_id(SupportRequest.model_validate(previous))
                )
                or (
                    isinstance(finalized.get("memory_revision"), dict)
                    and finalized["memory_revision"].get("request_id")
                    == request_id(SupportRequest.model_validate(previous))
                )
            ):
                verify_runtime_profile(request)
                return current
            raise ValueError(
                "runtime evidence cannot be removed from an imported profile; import a fresh compatible probe"
            )
        if updated["observations_index"] != manifest["observations_index"]:
            verify_runtime_profile(SupportRequest.model_validate(current))
            return current
        # Do not validate a complete simulation request here: runtime settings
        # may be edited before a compatible replacement probe is available.
        capacity = updated_runtime.get("kv_cache_bytes")
        observed = manifest["observed_resources"]["runtime_memory"]["kv_cache_bytes"]
        manifest["user_overrides"] = (
            {}
            if capacity == observed
            else {
                "runtime_memory.kv_cache_bytes": {
                    "observed": observed,
                    "value": capacity,
                    "source": "user override; assumption, not a runtime measurement",
                }
            }
        )
        updated_runtime["provenance"] = _json(manifest)
    return payload


def verify_checkpoint_runtime(state: Any, name: str, checkpoint: Path) -> None:
    request = SupportRequest.model_validate(state.configurations[name].draft_request)
    manifest = runtime_probe_manifest(request)
    if manifest is None:
        return
    from collector.fpm_forward.runtime_instrumentation import read_json

    _, launch, _ = checkpoint_launch(state, name, checkpoint)
    saved = read_json(Path(manifest["observations_index"]))["configurations"][name]["launch"]
    if not _matches_saved_launch(request, launch, saved):
        raise ValueError("checkpoint runtime inputs changed; a compatible fresh probe is required")


def runtime_collection_inputs(
    request: SupportRequest,
    deployment: FPMDeployment | None,
    *,
    system_spec: dict[str, Any] | None = None,
    _finalized_source: bool = False,
) -> tuple[list[str], FPMDeployment | None]:
    """Supply the collector's explicit opt-in flags from verified source evidence."""
    manifest = runtime_probe_manifest(request)
    if manifest is None:
        return [], deployment
    result = (
        verify_runtime_profile(request, _finalized_source=True)
        if _finalized_source
        else verify_runtime_profile(request)
    )
    if result is None:
        return [], deployment
    root = Path(manifest["observations_index"]).parent
    launch_path = root / "launch.json"
    if system_spec is not None:
        from collector.fpm_forward.runtime_instrumentation import read_json
        from collector.fpm_forward.runtime_probe import validate_probe_node_layout

        validate_probe_node_layout(result["provenance"], root, system_spec, request.worker_gpus)
        context_path = root / result["provenance"]["launch_artifacts"][0]["path"]
        if "node_layout" in read_json(context_path):
            launch_path = context_path
    from collector.fpm_forward.config import archive_generator_overrides, generator_environment_identity

    observed = deepcopy(result["provenance"]["launch"]["deployment"])
    environment = observed.get("extra_env")
    if environment is not None:
        archived = archive_generator_overrides({"K8sConfig": {"extra_env": environment}})["K8sConfig"]["extra_env"]
        names = {item["name"] for item in environment}
        observed["extra_env"] = [item for item in archived if item["name"] in names]
    observed_deployment = FPMDeployment.model_validate(observed)

    def identity(value):
        payload = value.model_dump(mode="json", exclude_none=True)
        payload["extra_env"] = generator_environment_identity(value.extra_env or [])
        return payload

    if deployment is not None and identity(deployment) != identity(observed_deployment):
        raise ValueError(
            "collection deployment differs from the runtime probe; use matching options or probe the changed deployment"
        )
    return [
        "--fpm-runtime-instrumentation",
        str(root / result["provenance"]["instrumentation"]["manifest"]),
        "--fpm-runtime-launch",
        str(launch_path),
        "--fpm-runtime-configuration",
        manifest["configuration"],
    ], observed_deployment


def verify_runtime_acceptance(request: SupportRequest) -> None:
    manifest = runtime_probe_manifest(request)
    if manifest is None:
        return
    from .checkpoint import _canonical_request, _load, report

    checkpoint = Path(manifest["checkpoint"])
    state = _load(checkpoint)
    name = manifest["configuration"]
    if name not in state.configurations or not report(state, checkpoint)["configurations"][name]["profile_accepted"]:
        raise ValueError(
            "formal collection requires explicit acceptance of the imported runtime profile in its checkpoint"
        )
    if _canonical_request(state.configurations[name], require_complete=True) != request.model_dump(
        mode="json", exclude_none=True
    ):
        raise ValueError("formal collection request differs from the accepted checkpoint draft")


def verify_collection_runtime(
    request: SupportRequest,
    observations: Path,
    *,
    collection_checkpoint: dict[str, Any] | None = None,
    memory_request: SupportRequest | None = None,
    _finalized_source: bool = False,
) -> dict[str, Any]:
    """Validate new raw observations before asserting conservative compatibility."""
    from collector.fpm_forward.runtime_observations import validate_observations
    from collector.fpm_forward.runtime_probe import probe_node_layout

    source = (
        verify_runtime_profile(request, _finalized_source=True)
        if _finalized_source
        else verify_runtime_profile(request)
    )
    if source is None:
        raise ValueError("formal runtime comparison requires imported probe evidence")
    manifest = runtime_probe_manifest(request)
    name = manifest["configuration"]
    result = validate_observations(observations, {name: source["provenance"]["launch"]})[name]
    if result["status"] != "complete":
        raise ValueError("formal runtime observations are incomplete: " + "; ".join(result["diagnostics"]))
    source_root = Path(source["provenance"]["observations_index"]["path"]).parent
    if probe_node_layout(result["provenance"], observations.parent, request.worker_gpus) != probe_node_layout(
        source["provenance"], source_root, request.worker_gpus
    ):
        raise ValueError("formal collection hardware node layout differs from the accepted runtime probe")
    if collection_checkpoint is not None:
        from collector.fpm_forward.runtime_instrumentation import contained_file, read_json

        entry = read_json(observations)["configurations"][name]
        active = entry["active_attempt_id"]
        if collection_checkpoint.get("runtime_observation_attempt_id") != active:
            raise ValueError("formal runtime observations belong to a different collection attempt")
        attempt = next(value for value in entry["attempts"] if value["attempt_id"] == active)
        seen = set()
        for phase in attempt["phases"].values():
            context = read_json(contained_file(observations.parent, phase["launch_manifest"]["path"]))
            cell = context.get("cell_id")
            native_attempt = context.get("collector_attempt_id")
            saved = collection_checkpoint.get("cells", {}).get(cell, {})
            if (
                not isinstance(cell, str)
                or cell in seen
                or not isinstance(native_attempt, str)
                or phase.get("cell_id") != cell
                or phase.get("collector_attempt_id") != native_attempt
                or saved.get("status") != "passed"
                or saved.get("attempt_id") != native_attempt
            ):
                raise ValueError("formal runtime phase does not match the successful native cell attempt")
            seen.add(cell)
        if seen != set(collection_checkpoint.get("cells", {})):
            raise ValueError("formal runtime observations do not cover every collected cell")
    for field in ("bundle_sha256", "runtime", "runtime_settings"):
        if source["provenance"][field] != result["provenance"][field]:
            raise ValueError(f"formal runtime {field} differs from the accepted probe; review a fresh compatible probe")

    # Both validations cover the complete role of the same launch with the same rule. Their first worker records
    # and their resource records therefore belong to the same phase, so the raw groups and the whole records,
    # including that phase's prefix-caching settings, compare as they are. The settings and the cache geometry of
    # the other phases compare per phase below.
    def geometry(evidence):
        groups = next(
            item["evidence"]["cache"]["groups"]
            for item in evidence["artifacts"]
            if item["evidence"]["kind"] == "worker"
        )
        return [{key: value for key, value in group.items() if key != "pool_id"} for group in groups]

    if geometry(source["provenance"]) != geometry(result["provenance"]):
        raise ValueError("formal runtime cache group geometry differs from the accepted probe")
    # Both imports compare in the fields of the saved probe resources. A session saved before a later cache group
    # field existed, such as transfer_bytes_per_block, is compared without that field, as it was then.
    saved = manifest["observed_resources"]
    expected = as_saved_resources(saved, _resource_values(source["resources"]))
    actual = as_saved_resources(saved, _resource_values(result["resources"]))
    expected["runtime_memory"].pop("kv_cache_bytes")
    capacity = actual["runtime_memory"].pop("kv_cache_bytes")
    if actual != expected:
        raise ValueError("formal runtime cache layout or settings differ from the accepted probe")
    # vLLM 0.27.0 and 0.28.0 imports record no prefix-caching evidence.
    accepted = source["provenance"].get("prefix_caching", {})
    formal = result["provenance"].get("prefix_caching", {})
    for phase in accepted:
        if phase in formal and formal[phase] != accepted[phase]:
            raise ValueError(f"{phase}: runtime prefix-caching settings differ from the accepted probe")
    # Import lets another phase differ from the first phase's groups only in state group block sizes, which it records
    # in phase_geometry_differences, and in the Mamba cache mode, which follows the prefix-caching settings compared
    # above. Equal differences therefore give every phase the cache geometry of the accepted probe. Only an import
    # of hybrid cache evidence, which vLLM 0.33.0 probe records hold, records differences.
    accepted_geometry = source["provenance"].get("phase_geometry_differences", [])
    formal_geometry = result["provenance"].get("phase_geometry_differences", [])
    for phase in request.collection_phases:
        if [item for item in formal_geometry if item.startswith(f"{phase}: ")] != [
            item for item in accepted_geometry if item.startswith(f"{phase}: ")
        ]:
            raise ValueError(f"{phase}: runtime cache group geometry differs from the accepted probe")
    bound = request.profile_deployment().resources.runtime_memory.kv_cache_bytes
    if memory_request is not None:
        if collection_checkpoint is None:
            raise ValueError("memory revision requires complete formal collection attempt bindings")
        _verify_memory_revision(request, memory_request, result, _finalized_source=_finalized_source)
        bound = memory_request.profile_deployment().resources.runtime_memory.kv_cache_bytes
    if capacity < bound:
        raise ValueError(
            f"formal runtime usable capacity {capacity} is smaller than the accepted bound {bound}; review new evidence"
        )
    result["compatibility"] = {
        "status": "compatible",
        "accepted_capacity_bytes": bound,
        "observed_capacity_bytes": capacity,
        "policy": "unchanged runtime/settings/geometry and observed usable capacity at least the accepted bound",
        "source_observations_index": manifest["observations_index"],
        "observations_index": str(observations),
        "observations_sha256": _hash(observations),
    }
    return result


def _verify_memory_revision(
    original: SupportRequest,
    revised: SupportRequest,
    observed: dict[str, Any],
    *,
    _finalized_source: bool = False,
) -> None:
    """Allow only a smaller capacity measured by these exact formal attempts."""
    selected = original.profile_deployment()
    position = original.fpm_profile.deployments.index(selected)
    payload = revised.model_dump(mode="json")
    try:
        resources = payload["fpm_profile"]["deployments"][position]["resources"]
        capacity = resources["runtime_memory"]["kv_cache_bytes"]
        resources["runtime_memory"]["kv_cache_bytes"] = selected.resources.runtime_memory.kv_cache_bytes
        resources["runtime_memory"]["provenance"] = selected.resources.runtime_memory.provenance
        resources["provenance"] = selected.resources.provenance
        payload["fpm_profile"]["provenance"] = original.fpm_profile.provenance
        # An original imported before the later group fields existed matches a revision that states them.
        payload["fpm_profile"]["deployments"][position]["resources"] = as_saved_resources(
            selected.resources.model_dump(mode="json"), resources
        )
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("memory revision requires the original runtime profile and deployment") from exc
    if payload != original.model_dump(mode="json"):
        raise ValueError("memory revision changed non-capacity onboarding inputs")
    if capacity >= selected.resources.runtime_memory.kv_cache_bytes:
        raise ValueError("memory revision must lower the original accepted capacity")
    source = runtime_probe_manifest(original)
    revision = runtime_probe_manifest(revised)
    if (
        source is None
        or revision is None
        or any(revision[key] != source[key] for key in ("checkpoint", "configuration", "model_metadata"))
        or revision["user_overrides"]
    ):
        raise ValueError("memory revision requires imported formal observations without capacity overrides")
    verified = (
        verify_runtime_profile(revised, _finalized_source=True)
        if _finalized_source
        else verify_runtime_profile(revised)
    )
    if verified is None or capacity != observed["resources"]["runtime_memory"]["kv_cache_bytes"]:
        raise ValueError("memory revision capacity must equal the verified formal observed minimum")

    def identity(evidence):
        value = deepcopy(evidence)
        value.pop("observations_index", None)
        # Observation imports relocate immutable bytes into a snapshot. Paths
        # can change; attempts, record contents and every artifact digest cannot.
        for field in ("artifacts", "launch_artifacts", "runtime_artifacts"):
            value[field] = sorted(
                [{key: item for key, item in ref.items() if key != "path"} for ref in value[field]],
                key=_json,
            )
        value["instrumentation"].pop("manifest")
        return value

    if identity(verified["provenance"]) != identity(observed["provenance"]):
        raise ValueError("memory revision is not derived from the same complete formal collection observations")


def _new_root(value: str, checkpoint: Path, *, fresh: bool) -> Path:
    raw = Path(value).expanduser()
    if raw.is_symlink():
        raise ValueError("runtime output must not be a symlink")
    root = raw.resolve()
    if checkpoint == root or checkpoint.is_relative_to(root):
        raise ValueError("keep the session checkpoint outside runtime output directories")
    if fresh and root.exists():
        raise ValueError("runtime import output must be a fresh directory")
    return root


def _selected(state: Any, requested: list[str] | None) -> list[str]:
    names = requested or list(state.configurations)
    if not names or len(names) != len(set(names)):
        raise ValueError("select at least one unique checkpoint configuration")
    unknown = set(names) - state.configurations.keys()
    if unknown:
        raise ValueError("unknown checkpoint configurations: " + ", ".join(sorted(unknown)))
    return names


def _draft(
    payload: dict[str, Any],
    launch: dict[str, Any],
    overrides: dict[str, Any],
    result: dict[str, Any],
    snapshot: Path,
    checkpoint: Path,
    name: str,
) -> SupportRequest:
    # Full workload validation belongs to simulation draft construction. A
    # prior profile may describe different settings; replace it only after
    # independently validating the newly observed resources below.
    request = SupportRequest.model_validate({**payload, "fpm_profile": None})
    precision = {
        ("kv_cache_dtype" if key == "kvcache_quant_mode" else key): value for key, value in launch["precision"].items()
    }
    model = load_model_config(launch["model_config"]["path"])
    if model.sha256 != launch["model_config"]["sha256"]:
        raise ValueError("model config changed during runtime import")
    profile = profile_from_observations(model, request, precision, result["resources"], overrides)
    if payload.get("fpm_profile"):
        provenance = json.loads(profile.provenance, object_pairs_hook=_unique_object)
        provenance["source_profile_provenance"] = payload["fpm_profile"].get("provenance")
        profile.provenance = _json(provenance)
    manifest = {
        "schema_version": PROVENANCE_SCHEMA,
        "checkpoint": str(checkpoint),
        "configuration": name,
        "observations_index": str(snapshot),
        "source_artifacts": _probe_sources(
            snapshot, result["provenance"], {path: _hash(path) for path in snapshot.parent.rglob("*") if path.is_file()}
        ),
        "observed_resources": _resource_values(result["resources"]),
        "model_metadata": {key: getattr(profile, key) for key in ("architecture", "context_length", "num_experts")},
        "user_overrides": {},
        "review_status": "requires_review",
        "timing_status": "not_established_by_runtime_probe",
    }
    manifest["nixl_observation"] = _observed_transfer_settings(
        result["provenance"], schema=PROVENANCE_SCHEMA, inventory=manifest
    )
    profile.deployments[0].resources.runtime_memory.provenance = _json(manifest)
    payload = deepcopy(payload)
    payload["fpm_profile"] = profile.model_dump(mode="json", exclude_none=True)
    return SupportRequest.model_validate(payload)


def import_observations(
    checkpoint: Path, observations: Path, output: Path, configurations: list[str] | None = None
) -> dict[str, Any]:
    from collector.fpm_forward.runtime_instrumentation import read_json
    from collector.fpm_forward.runtime_observations import validate_observations

    from .checkpoint import _load, save_checkpoint

    state = _load(checkpoint)
    names = _selected(state, configurations)
    output = _new_root(str(output), checkpoint, fresh=True)
    if observations.is_symlink():
        raise ValueError("runtime observation index cannot be a symlink")
    document = read_json(observations)
    if document.get("schema_version") != "aisimulate-runtime-observations/v1" or not isinstance(
        document.get("configurations"), dict
    ):
        raise ValueError("unsupported runtime observation index schema")
    output.mkdir(parents=True)
    results, patches = {}, {}
    for ordinal, name in enumerate(names, 1):
        directory = output / f"configuration-{ordinal:03d}"
        directory.mkdir()
        result = {
            "status": "incomplete",
            "resources": None,
            "diagnostics": [],
            "provenance": {"source_index": str(observations)},
        }
        request = None
        try:
            snapshot, diagnostics = _snapshot(observations, name, directory / "evidence")
            original, launch, overrides = checkpoint_launch(state, name, checkpoint)
            validated = validate_observations(snapshot, {name: launch})[name]
            result.update(validated)
            result["diagnostics"] += diagnostics
            if diagnostics:
                result["status"] = "incomplete"
            if result["status"] == "complete":
                # Frozen formal inputs belong to this configuration's immutable
                # snapshot, alongside its model configuration and raw records.
                (snapshot.parent / "launch.json").write_text(_json(launch))
                (snapshot.parent / "model-config.json").write_bytes(Path(launch["model_config"]["path"]).read_bytes())
                for relative, digest in launch["model_config"].get("source_files", {}).items():
                    source = Path(launch["model_config"]["path"]).parent / relative
                    content = source.read_bytes()
                    if hashlib.sha256(content).hexdigest() != digest:
                        raise ValueError(f"model configuration sidecar changed during import: {relative}")
                    (snapshot.parent / relative).write_bytes(content)
                request = _draft(original, launch, overrides, result, snapshot, checkpoint, name)
                (directory / "request.yaml").write_text(
                    yaml.safe_dump(request.model_dump(mode="json", exclude_none=True), sort_keys=False)
                )
                (directory / "fpm-model-profile.json").write_text(
                    _json(request.fpm_profile.model_dump(mode="json", exclude_none=True))
                )
        except (ValueError, OSError, KeyError, TypeError) as exc:
            result["status"] = "incomplete"
            result["diagnostics"].append(str(exc))
            (directory / "source-index.json").write_bytes(observations.read_bytes())
        validation = directory / "validation.json"
        validation.write_text(_json(result))
        old = state.configurations[name]
        artifacts = {}
        if request is not None and result["status"] == "complete":
            artifacts.update(
                {
                    key: {"archived": True}
                    for key, ref in old.artifacts.items()
                    if not ref.archived
                    and (ref.kind in {"request", "profile"} or ref.scope != "input" or key.startswith("runtime-"))
                }
            )
        token = uuid.uuid4().hex[:12]
        for number, path in enumerate(sorted(directory.rglob("*"))):
            if path.is_file():
                kind = (
                    "request"
                    if path.name == "request.yaml"
                    else "profile"
                    if path.name == "fpm-model-profile.json"
                    else "file"
                )
                artifacts[f"runtime-{token}-{number}"] = {
                    "path": str(path),
                    "kind": kind,
                    "scope": "input",
                    "archived": result["status"] != "complete",
                }
        patch = {
            "artifacts": artifacts,
            "history": [
                *old.history,
                {
                    "event": "runtime_observations_import",
                    "validation": str(validation),
                    "sha256": _hash(validation),
                    "status": result["status"],
                    "diagnostics": result["diagnostics"],
                    "archived_artifacts": [key for key, ref in artifacts.items() if ref.get("archived")],
                    "reason": "Fresh evidence supersedes prior drafts and dependent collection/validation outputs."
                    if result["status"] == "complete"
                    else "Failed import retained as historical evidence; current profile inputs are unchanged.",
                },
            ],
            "progress": {
                "stage": 3,
                "status": "in_progress" if result["status"] == "complete" else "blocked",
                "blockers": result["diagnostics"],
                "next_action": "Review and accept this exact draft."
                if result["status"] == "complete"
                else "Resolve runtime evidence diagnostics and import a fresh attempt.",
            },
        }
        if request is not None and result["status"] == "complete":
            patch["draft_request"] = request.model_dump(mode="json", exclude_none=True)
        patches[name] = patch
        results[name] = {
            "status": result["status"],
            "diagnostics": result["diagnostics"],
            "validation": str(validation),
        }
        if request is not None and result["status"] == "complete":
            results[name].update(
                request=str(directory / "request.yaml"), profile=str(directory / "fpm-model-profile.json")
            )
            # The layout outcome of a cache_layout or kv_bytes_per_token claim; the profile provenance keeps it too.
            reason = json.loads(request.fpm_profile.provenance, object_pairs_hook=_unique_object).get(
                "cache_layout_reason"
            )
            if reason is not None:
                results[name]["cache_layout_reason"] = reason
            # Without a typed layout claim the profile stays grouped; name the linear form when one is exact.
            linear = linear_runtime_resources(result["resources"])
            if linear is not None and not {"cache_layout", "kv_bytes_per_token", "cache_groups"} & set(overrides):
                results[name]["linear_layout_hint"] = (
                    "a linear layout describes this measurement exactly "
                    f"(kv_bytes_per_token={linear['kv_bytes_per_token']}); to get a linear profile, add "
                    "cache_layout: linear to inputs.resource_overrides of this configuration in the checkpoint and "
                    "run onboard import-observations again into a fresh --output-dir"
                )
            # Keep the reason when the probe could not establish the connector transfer bytes.
            if "transfer_bytes_reason" in result:
                results[name]["transfer_bytes_reason"] = result["transfer_bytes_reason"]
    state, _ = save_checkpoint(
        checkpoint, patch={"configurations": patches}, expected_revision=state.revision, accept=[]
    )
    result = {
        "checkpoint": str(checkpoint),
        "revision": state.revision,
        "status": "complete" if all(value["status"] == "complete" for value in results.values()) else "incomplete",
        "configurations": results,
    }
    (output / "import.json").write_text(_json(result))
    return result


def _recorded_probe_launch(root: Path, name: str, entry: dict[str, Any]) -> dict[str, Any] | None:
    """Recover the launch identity from the latest attempt's retained phase contexts."""
    from collector.fpm_forward.runtime_instrumentation import contained_file, read_json, validate_sha256
    from collector.fpm_forward.runtime_probe import LAUNCH_SCHEMA

    launch = _object(entry.get("launch"), "saved observation launch")
    attempts = entry.get("attempts")
    if not isinstance(attempts, list):
        raise ValueError("saved runtime probe attempts must be a list")
    if not attempts:
        return None
    attempt = _object(attempts[-1], "saved probe attempt")
    phases = _object(attempt.get("phases"), "saved probe phases")
    recorded = None
    for phase, payload in phases.items():
        reference = _object(payload, "saved probe phase").get("launch_manifest")
        if reference is None:  # The host can stop before it saves the first launch context.
            continue
        reference = _object(reference, "saved probe launch manifest")
        context = read_json(
            contained_file(root, reference.get("path")),
            expected_sha256=validate_sha256(reference.get("sha256"), "saved probe launch manifest"),
        )
        if (
            context.get("schema_version") != LAUNCH_SCHEMA
            or context.get("configuration") != name
            or context.get("attempt_id") != attempt.get("attempt_id")
            or context.get("phase") != phase
            or context.get("launch") != launch
        ):
            raise ValueError("saved probe launch differs from its archived phase context")
        recorded = launch
    return recorded


def _publish_staged_probe_reports(state, output):
    # A stopped command may have committed the checkpoint without publishing
    # its pre-plan report. Only a checkpoint-bound digest can authorize replay.
    for config in state.configurations.values():
        for event in config.history:
            if (
                event.get("event") != "runtime_probe"
                or event.get("output_dir") != str(output)
                or not event.get("report")
            ):
                continue
            path = Path(event["report"])
            if path.parent != output or not re.fullmatch(r"onboarding-probe-[0-9a-f]{32}\.json", path.name):
                continue
            staged = output.parent / f".{path.name}.pending"
            if not staged.exists():
                continue
            # Keep one lock inode for this output, outside its fresh-directory check.
            key = hashlib.sha256(os.fsencode(output.name)).hexdigest()
            lock = output.parent / f".onboarding-probe-reports-{key}.lock"
            descriptor = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    raise ValueError(f"runtime probe report lock must be a regular file: {lock}")
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                if staged.exists():
                    if output.is_symlink():
                        raise ValueError("runtime output must not be a symlink")
                    output.mkdir(parents=True, exist_ok=True)
                    _publish_probe_report(path, staged, event["sha256"])
            finally:
                os.close(descriptor)


def _publish_probe_report(path: Path, staged: Path, expected_digest: str):
    if staged.is_symlink() or not staged.is_file():
        raise ValueError("staged runtime probe report must be a regular file")
    content = staged.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_digest:
        raise ValueError("staged runtime probe report differs from its checkpoint")
    if path.exists():
        if path.is_symlink() or _hash(path) != expected_digest:
            raise ValueError("runtime probe report differs from its checkpoint")
    else:
        # Stage the final rename on the output filesystem, including
        # when the chosen probe directory is a separate mount point.
        local = path.with_name(f".{path.name}.publishing")
        if local.is_symlink() or path.is_symlink():
            raise ValueError("runtime probe report cannot be a symlink")
        if local.exists():
            if not local.is_file() or not content.startswith(local.read_bytes()):
                raise ValueError("partial runtime probe report differs from its checkpoint")
            local.unlink()
        with local.open("xb") as stream:
            stream.write(content)
        local.replace(path)
    staged.unlink(missing_ok=True)


def run_runtime_command(args: argparse.Namespace) -> int:
    from collector.fpm_forward.runtime_instrumentation import contained_file, read_json
    from collector.fpm_forward.runtime_probe import INDEX_SCHEMA, normalize_probe_launch, probe_runtime

    from .checkpoint import _load, _target, save_checkpoint

    checkpoint = _target(args.checkpoint)
    if args.support_action == "import-observations":
        result = import_observations(
            checkpoint, Path(args.observations).expanduser().absolute(), Path(args.output_dir), args.configuration
        )
        print(_json(result), end="")
        return 0 if result["status"] == "complete" else 1
    state = _load(checkpoint)
    names = _selected(state, args.configuration)
    output = _new_root(args.output_dir, checkpoint, fresh=False)
    _publish_staged_probe_reports(state, output)
    overrides = {key: getattr(args, key) for key in FPMDeployment.model_fields if getattr(args, key, None) is not None}
    launches, failed, private_environment, detected = {}, {}, {}, {}
    deferred_detection = set()
    frozen_launches = {}
    if args.execute and args.resume and (output / "probe-plan.json").is_file():
        frozen = read_json(contained_file(output, "probe-plan.json"))
        if frozen.get("schema_version") != "aisimulate-runtime-probe-plan/v1":
            raise ValueError("unsupported saved runtime probe plan")
        frozen_launches = _object(frozen.get("configurations"), "saved probe configurations")

    recorded_configurations = {}
    if args.execute and args.resume and (output / "observations.json").is_file():
        observations = read_json(contained_file(output, "observations.json"))
        if observations.get("schema_version") != INDEX_SCHEMA:
            raise ValueError("unsupported saved runtime probe observations")
        recorded_configurations = _object(observations.get("configurations"), "saved observation configurations")

    def detect_version(name, launch):
        from collector.fpm_forward.config import resolve_archived_generator_overrides

        from .versioning import detect_runtime_versions

        deployment = dict(launch["deployment"])
        deployment["extra_env"] = resolve_archived_generator_overrides(
            {"K8sConfig": {"extra_env": private_environment[name] or []}}
        )["K8sConfig"]["extra_env"]
        return detect_runtime_versions(FPMDeployment.model_validate(deployment), gpu=launch["identity"].get("gpu"))[
            "backend_version"
        ]

    def before_worker_launch(name, launch):
        if name in deferred_detection:
            return detect_version(name, launch)
        return detected.get(name) or launch["identity"]["runtime_framework_version"]

    for name in names:
        try:
            _, launches[name], _ = checkpoint_launch(
                state,
                name,
                checkpoint,
                overrides,
                resolve_cpu_defaults=not args.resume,
                resume_output_dir=output if args.resume else None,
                private_environment=private_environment,
            )
            if args.execute and launches[name]["identity"].get("runtime_framework_version") is None:
                from collector.fpm_forward.bundled_instrumentation import bundled_instrumentation

                # A preview can replace probe-plan.json with a different selection.
                # The recorded attempt retains the version used for its configuration.
                frozen = None
                if name in recorded_configurations:
                    entry = _object(recorded_configurations[name], "saved observation configuration")
                    frozen = _recorded_probe_launch(output, name, entry)
                if frozen is None and name in frozen_launches:
                    frozen = _object(frozen_launches[name], "saved probe launch")
                if frozen is not None:
                    identity = launches[name]["identity"]
                    frozen_identity = _object(frozen.get("identity"), "saved probe identity")
                    for field in ("framework_version", "runtime_framework_version"):
                        if identity.get(field) is None and field in frozen_identity:
                            identity[field] = frozen_identity[field]
                    if normalize_probe_launch(launches[name]) != frozen:
                        raise ValueError("launch settings changed; use a fresh probe output directory")
                    if args.instrumentation or bundled_instrumentation(
                        identity.get("runtime_framework_version") or identity.get("framework_version")
                    ):
                        deferred_detection.add(name)
                        continue
                actual = detect_version(name, launches[name])
                detected[name] = actual
                # Preserve old numeric launch identities when observation agrees.
                # Custom labels carry a separate runtime pin into instrumentation.
                # The detected version also goes to the probe beside the launches.
                # The probe reads it when the launch identity holds no runtime
                # version and no bundle exists for the requested version, and it
                # compares it with the instrumentation version before any launch.
                if actual != launches[name]["identity"].get("framework_version"):
                    launches[name]["identity"]["runtime_framework_version"] = actual
                if launches[name]["identity"].get("framework_version") is None:
                    launches[name]["identity"]["framework_version"] = actual
                launches[name] = normalize_probe_launch(launches[name])
        except (ValueError, OSError) as exc:
            launches.pop(name, None)
            failed[name] = {"status": "incomplete", "diagnostics": [str(exc)]}
    result = (
        probe_runtime(
            launches,
            instrumentation=args.instrumentation,
            output_dir=output,
            execute=args.execute,
            resume=args.resume,
            private_environment=private_environment,
            previous_reports={
                event["report"]: event["sha256"]
                for name in names
                for event in state.configurations[name].history
                if event.get("event") == "runtime_probe"
                and event.get("output_dir") == str(output)
                and event.get("report")
                and event.get("sha256")
            },
            detected_versions=detected,
            **({"before_worker_launch": before_worker_launch} if deferred_detection else {}),
        )
        if launches
        else {"status": "failed", "configurations": {}}
    )
    pending_preview = result["status"] == "pending_runtime_version"
    result["configurations"].update(failed)
    if failed:
        result["status"] = "partial" if launches else "failed"
    report_reference = {"output_dir": str(output)}
    staged_report = None
    if not pending_preview:
        path = output / f"onboarding-probe-{uuid.uuid4().hex}.json"
        if (output / "probe-plan.json").exists():
            path.write_text(_json(result))
            report_reference.update(report=str(path), sha256=_hash(path))
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            staged_report = output.parent / f".{path.name}.pending"
            with staged_report.open("x") as stream:
                stream.write(_json(result))
            report_reference.update(report=str(path), sha256=_hash(staged_report))
    # Pending previews have no executable probe plan yet. Record their result
    # directly in the checkpoint without occupying the future probe directory.
    patches = {}
    for name in names:
        config = state.configurations[name]
        patch = {
            "history": [
                *config.history,
                {
                    "event": "runtime_probe",
                    **report_reference,
                    "result": result["configurations"][name],
                },
            ]
        }
        if name in launches:
            patch["inputs"] = {"collection_deployment": launches[name]["deployment"]}
            label = launches[name]["identity"].get("framework_version")
            declared_label = config.draft_request.get("identity", {}).get("framework_version") or _inputs(
                state, config
            ).get("framework_version")
            if label is not None and declared_label is None:
                patch["inputs"]["framework_version"] = label
            actual = launches[name]["identity"].get("runtime_framework_version")
            if actual is not None:
                patch["inputs"]["runtime_framework_version"] = actual
        patches[name] = patch
    state, _ = save_checkpoint(
        checkpoint, patch={"configurations": patches}, expected_revision=state.revision, accept=[]
    )
    if staged_report is not None:
        _publish_staged_probe_reports(state, output)
    result.update(checkpoint=str(checkpoint), revision=state.revision)
    print(_json(result), end="")
    return 0 if result["status"] in {"preview", "completed"} else 1
