# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve CLI inputs into the FPM campaign runner's frozen plan."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml

from aisim_core.sdk.fpm_profile import FpmModelProfile, load_fpm_profile

from .config import FPMCollectionOptions
from .planner import FPMCollectionPlan, build_collection_plan

ResolvedFPMInputs = tuple[FPMCollectionPlan, dict[str, Any]]


# FPM owns every engine/workload field.  The optional YAML is deliberately a
# deployment-only document so a stale campaign scaffold cannot silently change
# the frozen sampling envelope or its memory contract.
_DEPLOYMENT_K8S_FIELDS = frozenset(
    {
        "k8s_namespace",
        "k8s_image",
        "k8s_image_pull_secret",
        "transport",
        "k8s_pvc_name",
        "k8s_pvc_mount_path",
        "k8s_model_path_in_pvc",
        "k8s_hf_home",
        "worker_extra_pod_spec",
        "fpm_shared_memory_size",
        "fpm_resource_labels",
        "fpm_orchestrator",
        # Multi-node MNNVL placement: claim an existing ComputeDomain's
        # ResourceClaimTemplate, and the node label of one NVLink clique.
        "fpm_compute_domain_claim_template",
        "fpm_nvlink_clique_label",
        # Concrete engine environment entries; contract-variable names are
        # rejected at render time and collisions with Collector-owned values
        # fail closed in the runner.
        "extra_env",
    }
)


def _deep_merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _unique_environment_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate object key in K8sConfig.extra_env")
    return fields


class _EnvironmentLoader(yaml.SafeLoader):
    def __init__(self, stream):
        super().__init__(stream)
        self.checked_mappings = set()

    _merge_key = object()

    def flatten_mapping(self, node):
        # Aliases revisit the same node after PyYAML has expanded its merge keys.
        if node not in self.checked_mappings:
            keys = [
                self._merge_key if key.tag == "tag:yaml.org,2002:merge" else self.construct_object(key, deep=True)
                for key, _ in node.value
            ]
            _unique_environment_fields([(key, None) for key in keys])
            self.checked_mappings.add(node)
        super().flatten_mapping(node)


def _inline_overrides(items: list[str] | None) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"--generator-set requires KEY=VALUE, got {item!r}")
        dotted, raw_value = item.split("=", 1)
        keys = [part for part in dotted.split(".") if part]
        if not keys:
            raise ValueError(f"invalid --generator-set key: {dotted!r}")
        cursor = payload
        for key in keys[:-1]:
            child = cursor.setdefault(key, {})
            if not isinstance(child, dict):
                raise TypeError(f"conflicting --generator-set path: {dotted!r}")
            cursor = child
        if keys in (["K8sConfig"], ["K8sConfig", "extra_env"]):
            try:
                # Decode JSON strings (including supplementary Unicode), with
                # the same unquoted scalar types as --generator-config YAML.
                cursor[keys[-1]] = json.loads(
                    raw_value,
                    object_pairs_hook=_unique_environment_fields,
                    parse_float=yaml.safe_load,
                    parse_constant=yaml.safe_load,
                )
            except json.JSONDecodeError:
                cursor[keys[-1]] = yaml.load(raw_value, Loader=_EnvironmentLoader)
        else:
            cursor[keys[-1]] = yaml.safe_load(raw_value)
    return payload


def _load_generator_overrides(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if args.generator_config:
        with open(args.generator_config, encoding="utf-8") as handle:
            loaded = yaml.load(handle, Loader=_EnvironmentLoader) or {}
        if not isinstance(loaded, dict):
            raise TypeError("--generator-config must contain a YAML mapping")
        payload = loaded
    payload = _deep_merge(payload, _inline_overrides(args.generator_set))
    unsupported_sections = set(payload) - {"K8sConfig"}
    if unsupported_sections:
        raise ValueError(
            f"FPM --generator-config is deployment-only; unsupported top-level sections: {sorted(unsupported_sections)}"
        )
    raw_k8s = payload.get("K8sConfig", {})
    if not isinstance(raw_k8s, dict):
        raise TypeError("K8sConfig must be a mapping")
    unsupported_k8s = set(raw_k8s) - _DEPLOYMENT_K8S_FIELDS
    if unsupported_k8s:
        raise ValueError(
            "FPM --generator-config contains Collector-owned or unsupported K8sConfig fields: "
            f"{sorted(unsupported_k8s)}"
        )
    extra_env = raw_k8s.get("extra_env")
    if extra_env is not None:
        from .config import archive_generator_overrides

        if not isinstance(extra_env, list) or any(not isinstance(entry, dict) for entry in extra_env):
            raise TypeError("K8sConfig.extra_env must be a list of named environment entries")
        # Validate both literal entries and digest-bound archived references.
        # Preserve literals only in this in-memory delivery input.
        archive_generator_overrides(payload)
    if args.generator_dynamo_version:
        payload["generator_dynamo_version"] = args.generator_dynamo_version
    if args.generated_config_version:
        raise ValueError("FPM uses the default benchmark templates; do not set --generated-config-version")
    k8s: dict[str, Any] = {}
    if args.namespace:
        k8s["k8s_namespace"] = args.namespace
    if args.transport:
        k8s["transport"] = args.transport
    if getattr(args, "fpm_orchestrator", None):
        k8s["fpm_orchestrator"] = args.fpm_orchestrator
    if args.image_pull_secret:
        k8s["k8s_image_pull_secret"] = args.image_pull_secret
    if args.model_cache:
        parts = args.model_cache.split(":")
        if len(parts) > 3 or not parts[0]:
            raise ValueError("--model-cache must be NAME[:MOUNT[:SUBPATH]] with a non-empty PVC name")
        k8s["k8s_pvc_name"] = parts[0]
        if len(parts) > 1 and parts[1]:
            k8s["k8s_pvc_mount_path"] = parts[1]
        if len(parts) > 2 and parts[2]:
            k8s["k8s_model_path_in_pvc"] = parts[2]
    if k8s:
        payload = _deep_merge(payload, {"K8sConfig": k8s})
    return payload


def resolve_inputs(args: argparse.Namespace, case_plan) -> ResolvedFPMInputs:
    profile_path = getattr(args, "fpm_model_profile", None)
    fpm_profile = None
    if profile_path is not None:
        payload = yaml.safe_load(Path(profile_path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("--fpm-model-profile must contain a JSON or YAML mapping")
        fpm_profile = load_fpm_profile(payload)
    system_spec = None
    if getattr(args, "fpm_system_spec", None) is not None:
        from aisim_core.sdk.system_spec import parse_system_spec_yaml

        try:
            system_spec = parse_system_spec_yaml(Path(args.fpm_system_spec).expanduser().read_bytes())
        except (ValueError, yaml.YAMLError) as error:
            raise ValueError(f"--fpm-system-spec {args.fpm_system_spec}: invalid hardware YAML: {error}") from error
        if not isinstance(system_spec, dict):
            raise ValueError("--fpm-system-spec must contain a hardware YAML mapping")
    return _resolve_inputs(args, case_plan, fpm_profile=fpm_profile, system_spec=system_spec)


def resolve_preview_inputs(
    args: argparse.Namespace,
    case_plan,
    *,
    fpm_profile: FpmModelProfile,
    system_spec: dict[str, Any],
) -> ResolvedFPMInputs:
    """Validate an unsaved onboarding preview using its in-memory profile and hardware."""
    if not args.plan_only or args.resume:
        raise ValueError("in-memory preview inputs require --plan-only without --resume")
    return _resolve_inputs(args, case_plan, fpm_profile=fpm_profile, system_spec=system_spec)


def _resolve_inputs(
    args: argparse.Namespace,
    case_plan,
    *,
    fpm_profile: FpmModelProfile | None,
    system_spec: dict[str, Any] | None,
) -> ResolvedFPMInputs:
    if case_plan is None or not case_plan.model_path:
        raise ValueError("fpm_forward requires a resolved --model-path or single-model case plan")
    if not args.gpu:
        raise ValueError("fpm_forward requires --gpu to identify the target AIC system")

    options = FPMCollectionOptions.from_args(args)
    generator_overrides = copy.deepcopy(_load_generator_overrides(args))
    runtime_paths = tuple(
        getattr(args, name, None)
        for name in ("fpm_runtime_instrumentation", "fpm_runtime_launch", "fpm_runtime_configuration")
    )
    runtime_inputs = {}
    if any(value is not None for value in runtime_paths):
        if not all(isinstance(value, str) and value for value in runtime_paths):
            raise ValueError(
                "--fpm-runtime-instrumentation, --fpm-runtime-launch and "
                "--fpm-runtime-configuration are required together"
            )
        from .runtime_probe import load_collection_probe_context

        runtime_inputs = {
            "runtime_instrumentation": runtime_paths[0],
            "runtime_launch": load_collection_probe_context(Path(runtime_paths[1]).expanduser(), runtime_paths[2]),
            "runtime_configuration": runtime_paths[2],
        }
    plan = build_collection_plan(
        backend=args.backend,
        model_path=case_plan.model_path,
        system=args.gpu,
        selected_ops=set(case_plan.selected_ops),
        options=options,
        model_architecture=case_plan.model_architecture,
        has_model_cases=bool(case_plan.model_cases_paths),
        model_config_path=getattr(args, "fpm_model_config", None),
        fpm_profile=fpm_profile,
        collector_config={
            "runtime_backend_version": getattr(args, "fpm_runtime_backend_version", None),
            **(
                {"aic_database_version": args.fpm_backend_version}
                if getattr(args, "fpm_backend_version", None) is not None
                else {}
            ),
        },
        generator_overrides=generator_overrides,
        system_spec=system_spec,
        **runtime_inputs,
    )
    return plan, generator_overrides


def resolve_run_inputs(args: argparse.Namespace, case_plan, *, smoke_all_cells: bool = False) -> ResolvedFPMInputs:
    """Validate execution-only arguments and resolve an immutable FPM plan."""

    if args.limit is not None and not args.smoke:
        raise ValueError("fpm_forward --limit is allowed only with --smoke")
    if args.limit is not None and args.limit < 1:
        raise ValueError("fpm_forward --limit must be a positive cell count")
    plan, overrides = resolve_inputs(args, case_plan)
    if smoke_all_cells and args.smoke and args.limit is None:
        args.limit = len(plan.cells)
    if args.resume:
        from .runner import _target_cells, resume_legacy_profile_plan

        filename = "fpm_forward_smoke.json" if args.smoke else "fpm_forward.json"
        plan = resume_legacy_profile_plan(
            plan,
            Path(args.checkpoint_dir).expanduser().resolve() / filename,
            args.fpm_artifact_root or "fpm_forward_artifacts",
            smoke=args.smoke,
            generator_overrides=overrides,
            publish_database=True,
            publish_partial=bool(getattr(args, "fpm_publish_partial", None)),
            placement_cell_ids={cell.cell_id for cell in _target_cells(plan, smoke=args.smoke, cell_limit=args.limit)},
        )
    return plan, overrides


def run_resolved(args: argparse.Namespace, resolved_inputs: ResolvedFPMInputs) -> list[dict[str, object]]:
    """Execute already-resolved inputs without reclassifying runtime failures as CLI errors."""

    plan, generator_overrides = resolved_inputs
    from .runner import run_collection

    return run_collection(
        plan,
        generator_overrides=generator_overrides,
        checkpoint_dir=args.checkpoint_dir,
        artifact_root=args.fpm_artifact_root or "fpm_forward_artifacts",
        resume=args.resume,
        retry_failed=args.resume_retry_failed,
        smoke=args.smoke,
        cell_limit=args.limit,
        database_root=args.fpm_database_root,
        publish_partial=bool(getattr(args, "fpm_publish_partial", None)),
    )


def run_from_args(args: argparse.Namespace, case_plan) -> list[dict[str, object]]:
    """Resolve and execute an FPM collection for non-CLI callers."""

    return run_resolved(args, resolve_run_inputs(args, case_plan))
