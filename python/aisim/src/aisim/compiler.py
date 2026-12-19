# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified native port; original paths and license: root THIRD_PARTY_NOTICES.md.
# Source: https://github.com/LPhgh/aisimulate/tree/af56328c4ba7ffa1b8c42c8375244568c2e7bb8c

"""Lower the public configuration model to runner and Sweeper contracts."""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from typing import Any

from pydantic import ValidationError

from aisim_core._native import validate_afd_attention_tp, validate_afd_routing_location
from aisim_core.decoder_config import decoder_config_key, decoder_config_problem, wrapper_key_problem
from aisim_core.sdk.common import DefaultHFModels
from aisim_core.sdk.hf_model_files import HuggingFaceDownloadError
from aisim_core.sdk.rust_engine_step import UNKNOWN_IDENTITY
from aisim_core.sdk.utils import (
    _download_hf_config,
    _load_available_hf_config,
    _load_local_config,
    _load_model_config_from_model_path,
)

from .capacity import (
    estimate_kv_bytes_per_token,
    materialize_aic_num_gpu_blocks,
    reject_pipeline_parallelism,
    resolve_model_context_length,
    resolve_model_context_length_from_config,
)
from .config.ais_perf_model import check_entry_identity
from .config.cli import CorePredictionConfig
from .config.common import ENGINE_MODEL_CONTROL_FIELDS, omit_inactive_moe_controls
from .config.engine import (
    EnginePredictionConfig,
    FrontendMeasurementConfig,
    FrontendPredictionConfig,
    HostWorkerPredictionConfig,
    VisionPredictionConfig,
    WorkerPredictionConfig,
    fpm_profile_deployment,
    has_afd,
    is_afd_worker,
    resolve_block_size,
)
from .config.traffic import SyntheticSessionSource, SyntheticSource, TraceSource
from .estimator_readiness import unready_estimator_message
from .state_size import resolve_state_size, runtime_memory_blocks
from .sweeper.afd_parallel import AFDTopology, validate_afd_model
from .sweeper.kv_estimate import resolve_backend_version
from .sweeper.model_hw import resolve_model_hardware
from .sweeper.provider import AdapterReplaySpec, JSONValue, validate_router_prefill_hardware
from .sweeper.replay import BackendDeploymentSpec, ReplaySpec, resolve_afd_replay_identity


def prediction_to_replay_spec(
    config: CorePredictionConfig,
    *,
    adapter_specs: dict[str, AdapterReplaySpec] | None = None,
    execution_mode: str = "offline",
    cpu_overhead_endpoint: str | None = None,
    cpu_overhead_host_cpu: str | None = None,
    estimate_missing_state_cache: bool = False,
) -> ReplaySpec:
    """Compile one concrete public prediction config.

    ``estimate_missing_state_cache`` sizes the request state of a recurrent-state model that configures no
    ``kv_cache.state_cache``, where :func:`aisim_core.sdk.estimate_state_cache` supports the model. The result is the
    one ``state_cache: {}`` gives, reported as ``default_estimate`` with a warning, because no measurement confirms
    it. Without the option, native Replay refuses such a model.

    ``cpu_overhead_endpoint`` (for example ``"chat"``) opts in to the measured serving-path CPU overhead of the
    pinned ``host-cost`` dataset (:mod:`aisim_core.host_cost.replay`) for token replay without adapters. It
    fills ``engine.tokenization`` and ``engine.extra_cpu_overhead`` only where the config leaves them unset, and only
    for a deployment that has been measured; there is no default for any other. ``cpu_overhead_host_cpu`` is the
    serving nodes' host CPU model (for example ``"Intel(R) Xeon(R) Platinum 8559C"``) and is required with it: a
    system name does not say which CPU its hosts have, and a measurement is used only on the CPU it was taken on.
    """
    if (cpu_overhead_endpoint is None) != (cpu_overhead_host_cpu is None):
        raise ValueError("cpu_overhead_endpoint and cpu_overhead_host_cpu must be given together")

    if (
        config.engine.speculation is not None
        and config.engine.speculation.kind == "ngram"
        and (adapter_specs or execution_mode != "offline")
    ):
        raise ValueError("ngram speculation requires the offline engine stack without adapters")
    if config.engine.speculation is not None and execution_mode != "offline":
        raise ValueError("speculation requires offline execution")
    if has_afd(config.engine.workers) and (adapter_specs or execution_mode != "offline"):
        raise ValueError("AFD roles require the offline engine stack without adapters")
    for role in ("aggregated", "prefill", "decode"):
        worker = getattr(config.engine.workers, role)
        if is_afd_worker(worker):
            validate_afd_routing_location(worker.afd.routing_location)
            validate_afd_attention_tp(worker.afd.tp_a)
    workload, concurrency = _traffic(config)
    deployment = _deployment(
        config.engine, workload=workload, estimate_missing_state_cache=estimate_missing_state_cache
    )
    if cpu_overhead_endpoint is not None and not adapter_specs:
        deployment = _apply_measured_cpu_overhead(
            deployment, config.engine, cpu_overhead_endpoint, cpu_overhead_host_cpu
        )
    metadata = dict(deployment.performance_model_metadata)
    for role, field in (
        ("aggregated", "agg_engine_args"),
        ("prefill", "prefill_engine_args"),
        ("decode", "decode_engine_args"),
    ):
        timing = (getattr(deployment, field) or {}).get("timing_model", {})
        if timing.get("provider") == "aic" and "estimation_mode" in timing.get("config", {}):
            identity = {
                key: value
                for key, value in timing["config"].items()
                if key
                not in {
                    "gpu_memory_utilization",
                    "mem_fraction_static",
                    "free_gpu_memory_fraction",
                    "cuda_graph_reserved_bytes",
                }
            }
            metadata[role] = {**metadata.get(role, {}), "provider": "aic", "config": identity}
    deployment = replace(deployment, performance_model_metadata=metadata)
    if config.engine.mode == "disaggregated":
        assert config.engine.workers.prefill is not None
        for adapter in (adapter_specs or {}).values():
            validate_router_prefill_hardware(
                adapter,
                (
                    config.engine.workers.prefill.afd.a_system
                    if is_afd_worker(config.engine.workers.prefill)
                    else config.engine.workers.prefill.hardware
                )
                or config.engine.hardware,
            )
    if config.engine.workers.encoder is not None:
        if adapter_specs or execution_mode != "offline":
            raise ValueError("encoder pools require the offline engine stack without adapters")
        pool = _prediction_encoder(config, workload)
        metadata = dict(deployment.performance_model_metadata)
        if pool.native is not None:
            from .config.epd import encoder_metadata

            metadata["encoder"] = encoder_metadata(pool)
        deployment = replace(deployment, encoder=pool, performance_model_metadata=metadata)
    evaluation = config.evaluation.model_dump(mode="json", exclude_none=True)
    goal: dict[str, JSONValue] = {
        "sla": evaluation.get("sla") if evaluation else None,
    }
    if deployment.encoder is not None and deployment.encoder.mode == "analytical" and goal["sla"] is not None:
        goal["strict_sla"] = True
    return resolve_afd_replay_identity(
        ReplaySpec(
            backend_deployment=deployment,
            workload=workload,
            goal=goal,
            execution_mode=execution_mode,
            concurrency=concurrency,
            adapters=dict(adapter_specs or {}),
        )
    )


def _pin_estimator_version_aliases(
    deployment: BackendDeploymentSpec,
    engine: EnginePredictionConfig,
    *,
    sized_version: str | None = None,
    snapshot_default: str | None = None,
) -> BackendDeploymentSpec:
    alias = deployment.backend_version in {"current", "previous", "next"}
    # An omitted version is serialized as an empty string. Pin the release
    # selected for automatic geometry just as for an explicit alias.
    sized_default = not deployment.backend_version and sized_version is not None
    if not alias and snapshot_default is None and not sized_default:
        return deployment
    from aisim_core.sdk import RustForwardPassPerfModel

    from .sweeper.state_snapshot import state_snapshot_reference

    updates = {}
    metadata = dict(deployment.performance_model_metadata)
    # A policy promotion after sizing must not relabel blocks from the old
    # release. Fixed-only timing can retain it; ordinary timing must agree.
    versions = {sized_version} if sized_version not in (None, "current", "previous", "next") else set()
    if snapshot_default is not None:
        versions.add(snapshot_default)
    unversioned = []
    for role, field in (
        ("aggregated", "agg_engine_args"),
        ("prefill", "prefill_engine_args"),
        ("decode", "decode_engine_args"),
    ):
        args = getattr(deployment, field)
        timing = (args or {}).get("timing_model", {})
        if timing.get("provider") != "aic" or "estimation_mode" not in timing.get("config", {}):
            continue
        config = dict(timing["config"])
        # For an omitted version, only the ordinary peer needs selection.
        # Snapshot restoration must retain the exact saved spelling.
        if snapshot_default is not None and state_snapshot_reference(config):
            continue
        memory = {
            name: config.pop(name)
            for name in (
                "gpu_memory_utilization",
                "mem_fraction_static",
                "free_gpu_memory_fraction",
                "cuda_graph_reserved_bytes",
            )
            if name in config
        }
        model = RustForwardPassPerfModel.best_available(config)
        try:
            diagnostics = model.diagnostics()
        finally:
            model.close()
        if diagnostics["readiness"] != "ready":
            raise ValueError(unready_estimator_message(diagnostics))
        resolved = diagnostics["provenance"]["config"]
        # A regression or learned identity may not know its version; it then
        # neither resolves the alias nor conflicts with a role that does.
        if resolved["backend_version"] != UNKNOWN_IDENTITY:
            version = resolved["backend_version"]
            if version in {"current", "previous", "next"}:
                from .sweeper.state_snapshot import resolve_hardware_version_alias

                worker = getattr(engine.workers, role)
                version = resolve_hardware_version_alias(
                    version,
                    system=worker.hardware or engine.hardware,
                    backend=deployment.backend,
                    roots=resolved["systems_paths"] or worker.timing.systems_paths or engine.systems_paths,
                    role=role,
                )
                # Frozen artifacts bind this spelling into their identity.
                # Only the deployment and sizing use the concrete release.
            versions.add(version)
        else:
            unversioned.append(role)
        replay_config = {**resolved, **memory}
        updates[field] = {**args, "timing_model": {**timing, "config": replay_config}}
        metadata[role] = {**metadata.get(role, {}), "provider": "aic", "config": resolved, "selection": diagnostics}
    if not versions and unversioned:
        # No role knows its version: the alias resolves on the hardware those
        # roles run on, which their identities do not record.
        from .sweeper.state_snapshot import resolve_hardware_version_alias

        for role in unversioned:
            worker = getattr(engine.workers, role)
            versions.add(
                resolve_hardware_version_alias(
                    deployment.backend_version,
                    system=worker.hardware or engine.hardware,
                    backend=deployment.backend,
                    roots=worker.timing.systems_paths or engine.systems_paths,
                    role=role,
                )
            )
    if not versions:
        geometry = _kv_geometry_version(engine)
        if geometry not in (None, "current", "previous", "next"):
            versions.add(geometry)
    if len(versions) > 1:
        raise ValueError(
            f"estimator version alias resolves to different backend versions across roles: {sorted(versions)}"
        )
    if updates:
        updates["performance_model_metadata"] = metadata
    if versions:
        updates["backend_version"] = versions.pop()
    return replace(deployment, **updates)


def _prediction_encoder(config: CorePredictionConfig, workload):
    from .sweeper.config import EncoderSearch
    from .sweeper.epd import replay_workload, resolve_encoder_pools

    engine = config.engine
    encoder = engine.workers.encoder
    assert encoder is not None
    shape = EncoderSearch(
        hardware_sku=encoder.hardware,
        backend_version=encoder.backend_version,
        tp=[encoder.tensor],
        batch_size=[encoder.batch_size],
        workers=[encoder.replicas],
        latency_correction=encoder.latency_correction,
        rate_degradation=encoder.rate_degradation,
        mode=encoder.mode,
        host_profile=encoder.host_profile.model_dump(mode="json") if encoder.host_profile is not None else None,
        frontend=encoder.frontend.model_dump(mode="json") if encoder.frontend is not None else None,
        transfer_bandwidth_gb_per_second=(
            encoder.transfer.bandwidth_gb_per_second if encoder.transfer is not None else None
        ),
    )
    pools = resolve_encoder_pools(
        model_name=engine.model,
        hardware_sku=engine.hardware,
        backends=[engine.backend],
        backend_version=engine.backend_version,
        context_length=(
            resolve_model_context_length(engine.model) if engine.context_length == "max" else engine.context_length
        ),
        encoder=shape,
        workload=replay_workload(workload),
    )
    if len(pools) != 1:
        raise ValueError("prediction requires exactly one feasible encoder pool")
    return next(iter(pools.values()))


def _extra_cpu_overhead(engine: EnginePredictionConfig) -> dict[str, JSONValue] | None:
    extra = getattr(engine, "extra_cpu_overhead", None)
    if extra is None or not extra.active:
        return None
    payload: dict[str, JSONValue] = {"base_ms": extra.base_ms, "per_input_token_ms": extra.per_input_token_us / 1000.0}
    if extra.jitter_ms:
        payload["jitter_ms"] = extra.jitter_ms
    return payload


def _apply_measured_cpu_overhead(
    deployment: BackendDeploymentSpec, engine: EnginePredictionConfig, endpoint: str, host_cpu: str
) -> BackendDeploymentSpec:
    """Fill unset CPU-overhead stages and keep jitter on top of measured coefficients."""
    configured_extra = engine.extra_cpu_overhead
    fill_extra = configured_extra is None or configured_extra.jitter_only
    if engine.tokenization is not None and not fill_extra:
        return deployment
    if has_afd(engine.workers) or engine.workers.encoder is not None:
        return deployment
    worker = engine.workers.aggregated if engine.mode == "aggregated" else engine.workers.prefill
    if worker is None or worker.frontend is not None or worker.host_profile is not None:
        return deployment  # an SGLang frontend stage already prices the request path
    system = worker.hardware or engine.hardware
    version = deployment.backend_version
    if not version or version in {"current", "previous", "next"}:
        if worker.timing.type != "default":
            # A self-contained timing model reads no performance data, so it has no version to key a measurement by
            # (and resolving one would compose the default operation tables). Set ``engine.backend_version``.
            return deployment
        # An omitted version is the documented ``current`` default; resolve it (and any alias the estimator did not
        # pin) as the runtime does: the ``current`` slot, else the latest version under slotless roots.
        from aisim_core.sdk.perf_database import get_latest_database_version, resolve_query_version

        from .sweeper.forward_pass_estimator import resolve_systems_paths

        roots = list(resolve_systems_paths(worker.timing.systems_paths or engine.systems_paths))
        try:
            version = (
                get_latest_database_version(system, engine.backend, systems_paths=roots)
                if version in {None, "", "current"}
                else resolve_query_version(system, engine.backend, version, systems_paths=roots)
            )
        except ValueError:
            version = None
        if not version:
            return deployment  # no version to resolve: nothing to key a measurement by
    from aisim_core.host_cost.replay import measured_overhead

    measured = measured_overhead(
        backend=engine.backend,
        backend_version=version,
        endpoint=endpoint,
        system=system,
        host_cpu=host_cpu,
        model=engine.model,
    )
    if measured is None:
        return deployment
    updates: dict[str, JSONValue] = {}
    if engine.tokenization is None:
        tokenization = measured.tokenization
        updates["tokenization"] = {
            "workers": tokenization["workers"],
            "base_ms": tokenization["base_ms"],
            "per_input_token_ms": tokenization["per_input_token_us"] / 1000.0,
        }
    if fill_extra and measured.extra_cpu_overhead is not None:
        extra = measured.extra_cpu_overhead
        overhead = {
            "base_ms": extra["base_ms"],
            "per_input_token_ms": extra["per_input_token_us"] / 1000.0,
        }
        if configured_extra is not None and configured_extra.jitter_ms:
            overhead["jitter_ms"] = configured_extra.jitter_ms
        updates["extra_cpu_overhead"] = overhead
    return replace(deployment, **updates) if updates else deployment


def _detokenization(engine: EnginePredictionConfig) -> dict[str, JSONValue] | None:
    detokenization = getattr(engine, "detokenization", None)
    if detokenization is None or not detokenization.active:
        return None
    return {
        "workers": detokenization.workers,
        "base_ms": detokenization.base_ms,
        "per_output_ms": detokenization.per_output_us / 1000.0,
    }


def _deployment(
    engine: EnginePredictionConfig,
    *,
    workload: dict[str, JSONValue],
    estimate_missing_state_cache: bool = False,
) -> BackendDeploymentSpec:
    if has_afd(engine.workers):
        return _roles_with_afd_deployment(engine, workload=workload)
    estimated_roles: frozenset[str] = frozenset()
    if estimate_missing_state_cache:
        engine, estimated_roles = _with_default_state_cache(engine)
    mode = "agg" if engine.mode == "aggregated" else "disagg"
    # Check every replayed role before any role sizes its state or KV cache.
    for role in ("aggregated",) if mode == "agg" else ("prefill", "decode"):
        worker = getattr(engine.workers, role)
        if worker is not None:
            reject_pipeline_parallelism(role, worker.parallelism.pipeline, backend=engine.backend)
            # Only AIC timing reads a pipeline width; fixed and polynomial timing price one stage.
            if worker.parallelism.pipeline > 1 and worker.timing.type != "default":
                raise ValueError(
                    f"pipeline parallelism on {role} requires an AIC timing model, not {worker.timing.type!r} timing"
                )
    resolve_role_versions = False
    snapshot_default = None
    if mode == "disagg":
        from aisim_core.sdk.perf_database import load_system_spec

        from .sweeper.forward_pass_estimator import request_systems_paths, resolve_systems_paths

        workers = (engine.workers.prefill, engine.workers.decode)
        memory_only_roles = all(peer is None or peer.timing.type in ("fixed", "polynomial") for peer in workers)
        if engine.backend_version is None:
            # A known snapshot release constrains the whole deployment before
            # catalog defaults or capacity estimates can choose another one.
            saved = {
                version
                for role, worker in zip(("prefill", "decode"), workers, strict=True)
                if worker is not None and (version := _snapshot_alias_version(engine, worker, role)) is not None
            }
            if len(saved) > 1:
                raise ValueError(f"P/D snapshots require one common backend_version, got {sorted(saved)}")
            if saved:
                snapshot_default = saved.pop()
                engine = engine.model_copy(update={"backend_version": snapshot_default})
        resolve_role_versions = engine.backend_version is None and any(
            worker is not None
            and (worker.timing.type == "default" or (memory_only_roles and _needs_kv_geometry(engine, worker, role)))
            and (worker.hardware is not None or worker.timing.systems_paths is not None)
            for role, worker in zip(("prefill", "decode"), workers, strict=True)
        )
        root_kwargs = {}
        for role, worker in zip(("prefill", "decode"), workers, strict=True):
            paths = engine.systems_paths
            if worker is not None and worker.timing.systems_paths is not None:
                paths = worker.timing.systems_paths
            # Expanding an unset root can fetch operation tables. Fixed and polynomial
            # roles without overrides only need directory validation of explicit roots.
            if (
                worker is not None
                and worker.timing.type != "default"
                and worker.hardware is None
                and paths is None
                and not resolve_role_versions
            ):
                request_systems_paths(None)
                continue
            # Only AIC timing reads operation tables; fixed and polynomial roles keep directory-only resolution.
            dataset_config = None
            if worker is not None and worker.timing.type == "default":
                dataset_config = _worker_dataset_config(engine, worker)
            root_kwargs[role] = {"systems_paths": list(resolve_systems_paths(paths, dataset_config=dataset_config))}
            if (
                worker is not None
                and worker.hardware is not None
                and not load_system_spec(worker.hardware, **root_kwargs[role])
            ):
                raise ValueError(f"unknown workers.{role}.hardware {worker.hardware!r}: no system configuration found")
        if resolve_role_versions:
            from aisim_core.sdk.perf_database import get_version_slots

            from .sweeper.state_snapshot import is_frozen_forest

            versions = {}
            # Ordinary timing establishes an omitted release before a frozen
            # identity is constructed or compared with the deployment.
            ordered = sorted(
                zip(("prefill", "decode"), workers, strict=True),
                key=lambda item: item[1] is not None and is_frozen_forest(_worker_dataset_config(engine, item[1])),
            )
            for role, worker in ordered:
                if worker is None or (
                    worker.timing.type != "default"
                    and (not memory_only_roles or not _needs_kv_geometry(engine, worker, role))
                ):
                    continue
                system = worker.hardware or engine.hardware
                if worker.timing.type == "default":
                    timing_engine = engine
                    if is_frozen_forest(_worker_dataset_config(engine, worker)) and len(set(versions.values())) == 1:
                        timing_engine = engine.model_copy(update={"backend_version": next(iter(versions.values()))})
                    selected = _ready_timing_config(
                        _worker_timing_config(timing_engine, worker, role, version_inferred=timing_engine is not engine)
                    )
                    version = selected["backend_version"]
                    if version in {"current", "previous", "next"}:
                        from .sweeper.state_snapshot import resolve_hardware_version_alias

                        version = resolve_hardware_version_alias(
                            version,
                            system=system,
                            backend=engine.backend,
                            roots=selected["systems_paths"] or worker.timing.systems_paths or engine.systems_paths,
                            role=role,
                        )
                    if version not in (None, UNKNOWN_IDENTITY):
                        versions[role] = version
                    worker = worker.model_copy(
                        update={"timing": worker.timing.model_copy(update={"systems_paths": selected["systems_paths"]})}
                    )
                    engine = engine.model_copy(update={"workers": engine.workers.model_copy(update={role: worker})})
                    continue
                slots = get_version_slots(
                    system, engine.backend, **root_kwargs[role], snapshot_backed=True, include_next=False
                )
                versions[role] = (
                    slots["current"] if slots else resolve_backend_version(system, engine.backend, **root_kwargs[role])
                )
            if len(set(versions.values())) > 1:
                raise ValueError(
                    "heterogeneous P/D hardware requires one common backend_version; "
                    f"latest versions for backend={engine.backend!r} are {versions}. "
                    "Set engine.backend_version to a version supported by both SKUs."
                )
            if versions:
                engine = engine.model_copy(update={"backend_version": next(iter(versions.values()))})

    vision: VisionPredictionConfig | None = None

    @cache
    def geometry_version() -> str | None:
        return _kv_geometry_version(engine, vision=vision)

    def finish(deployment: BackendDeploymentSpec) -> BackendDeploymentSpec:
        return _pin_estimator_version_aliases(
            deployment,
            engine,
            sized_version=geometry_version() if geometry_version.cache_info().currsize else None,
            snapshot_default=snapshot_default,
        )

    common: dict[str, Any] = {
        "deployment_mode": mode,
        "backend": engine.backend,
        "backend_version": engine.backend_version or "",
        "tokenization": engine.tokenization.replay_payload() if engine.tokenization is not None else None,
        "extra_cpu_overhead": _extra_cpu_overhead(engine),
        "detokenization": _detokenization(engine),
    }
    if mode == "agg":
        assert engine.workers.aggregated is not None
        worker, vl_metadata, vision = _host_worker(engine, engine.workers.aggregated, workload)
        _require_exclusive_context_parallelism(worker)
        parallel = _parallel_mapping(worker, prefix="")
        worker, state_size = _resolve_state_cache(
            engine, worker, "aggregated", default_estimate="aggregated" in estimated_roles
        )
        return finish(
            BackendDeploymentSpec(
                parallel_config=parallel,
                performance_model_metadata={
                    "aggregated": {**_state_metadata(engine, worker, state_size), **vl_metadata}
                },
                agg_engine_args=_worker_engine_args(
                    engine,
                    worker,
                    "aggregated",
                    transfer_bytes_per_token=None,
                    vision=vision,
                    geometry_version=geometry_version,
                ),
                num_workers=worker.parallelism.replicas,
                **common,
            )
        )
    assert engine.workers.prefill is not None and engine.workers.decode is not None
    prefill, vl_metadata, vision = _host_worker(engine, engine.workers.prefill, workload)
    _require_disaggregated_context_parallelism(engine.backend, prefill, engine.workers.decode)
    prefill, prefill_state = _resolve_state_cache(
        engine, prefill, "prefill", default_estimate="prefill" in estimated_roles
    )
    decode, decode_state = _resolve_state_cache(
        engine, engine.workers.decode, "decode", default_estimate="decode" in estimated_roles
    )
    transfer_bytes_per_token = None
    prefill_deployment = fpm_profile_deployment(engine, prefill, "prefill") if engine.fpm_profile is not None else None
    # A grouped prefill rank derives its transfer payload from its cache groups.
    if engine.kv_transfer is not None and (
        prefill_deployment is None or prefill_deployment.resources.cache_layout != "grouped"
    ):
        configured = engine.kv_transfer.bytes_per_token
        if configured == "auto" and prefill_state is not None:
            # The state estimate already resolved this role's token KV bytes.
            configured = prefill.kv_cache.bytes_per_token
        transfer_bytes_per_token = _resolve_kv_bytes_per_token(
            engine,
            prefill,
            configured,
            role="prefill",
            geometry_version=geometry_version,
        )
    parallel = {
        **_parallel_mapping(prefill, prefix="prefill_"),
        **_parallel_mapping(decode, prefix="decode_"),
    }
    return finish(
        BackendDeploymentSpec(
            parallel_config=parallel,
            performance_model_metadata={
                "prefill": {**_state_metadata(engine, prefill, prefill_state), **vl_metadata},
                "decode": _state_metadata(engine, decode, decode_state),
            },
            prefill_engine_args=_worker_engine_args(
                engine,
                prefill,
                "prefill",
                transfer_bytes_per_token=transfer_bytes_per_token,
                vision=vision,
                version_inferred=resolve_role_versions or snapshot_default is not None,
                geometry_version=geometry_version,
            ),
            decode_engine_args=_worker_engine_args(
                engine,
                decode,
                "decode",
                transfer_bytes_per_token=transfer_bytes_per_token,
                version_inferred=resolve_role_versions or snapshot_default is not None,
                geometry_version=geometry_version,
            ),
            num_prefill_workers=prefill.parallelism.replicas,
            num_decode_workers=decode.parallelism.replicas,
            **common,
        )
    )


# Checkpoint architectures that native Replay refuses without request-state geometry and that
# ``estimate_state_cache`` sizes. Kimi K3.1 automatic sizing is not qualified, and DeepSeek V4 replays
# without a state cache unless the configuration asks for one.
_DEFAULT_STATE_ESTIMATE_ARCHITECTURES = frozenset({"KimiK3ForConditionalGeneration"})


def _default_state_cache_error(engine: EnginePredictionConfig, error: ValueError) -> ValueError:
    cause = (
        "; ".join(item["msg"].removeprefix("Value error, ") for item in error.errors())
        if isinstance(error, ValidationError)
        else str(error)
    )
    return ValueError(
        f"{engine.model} keeps a recurrent state for every request, and this configuration sets no "
        "kv_cache.state_cache. The default estimate, the same as `state_cache: {}`, does not apply to this "
        f"configuration: {cause}. Set kv_cache.state_cache explicitly, or change the configuration so that "
        "the estimate applies."
    )


def _with_default_state_cache(engine: EnginePredictionConfig) -> tuple[EnginePredictionConfig, frozenset[str]]:
    """Add ``state_cache: {}`` to a recurrent-state model whose workers configure no state cache.

    Native Replay refuses such a model, because token KV capacity does not hold its request state.
    A prediction sizes that state with the automatic estimate instead of stopping. Everything the
    estimate does not cover keeps the native check: another backend, a custom timing model, an
    ``engine.fpm_profile`` (its memory resources decide) and a model without automatic sizing.
    """
    if engine.backend != "vllm" or engine.fpm_profile is not None:
        return engine, frozenset()
    roles = [
        role
        for role in (("aggregated",) if engine.mode == "aggregated" else ("prefill", "decode"))
        if getattr(engine.workers, role) is not None
    ]
    workers = [getattr(engine.workers, role) for role in roles]
    if not roles or any(
        worker.kv_cache.state_cache is not None or worker.timing.type != "default" for worker in workers
    ):
        return engine, frozenset()
    from .sweeper.state_snapshot import saved_snapshot_config

    # A fitted snapshot can restore an FPM profile even when engine.fpm_profile is unset.
    # Its resources own that role's cache geometry. Exclude it before parsing a checkpoint
    # that the profile-backed path may not need to read at all.
    roles = [
        role
        for role, worker in zip(roles, workers, strict=True)
        if saved_snapshot_config(
            worker.timing.estimator_config if worker.timing.estimator_config is not None else engine.estimator_config
        ).get("fpm_profile")
        is None
    ]
    if not roles:
        return engine, frozenset()
    try:
        raw = _load_model_config_from_model_path(engine.model, include_processor=False)
    except (OSError, ValueError, KeyError, HuggingFaceDownloadError):
        # The unchanged compilation below reports a checkpoint it cannot read.
        return engine, frozenset()
    # Fitted token-only models can have only text_config.architectures, or no SDK
    # parser at all. Inspect the raw declaration before asking the K3 sizing path
    # to parse model geometry; native Replay still validates every other model.
    architectures = raw.get("architectures")
    if (
        not isinstance(architectures, list)
        or not architectures
        or not isinstance(architectures[0], str)
        or architectures[0] not in _DEFAULT_STATE_ESTIMATE_ARCHITECTURES
    ):
        return engine, frozenset()
    # Synthesized state bypasses native Replay's checkpoint check just like authored geometry.
    # Preserve its decoder and architecture validation before making that declaration for the user.
    try:
        if (problem := wrapper_key_problem(raw)) is not None:
            raise ValueError(problem)
        key = decoder_config_key(raw)
        decoder = raw.get(key) if key is not None else raw
        if key is not None and (problem := decoder_config_problem(key, decoder)) is not None:
            raise ValueError(problem)
        for metadata in (raw, decoder):
            names = metadata.get("architectures")
            if names is not None and (
                not isinstance(names, list)
                or not names
                or not all(isinstance(name, str) for name in names)
                or not names[0].strip()
            ):
                raise ValueError("checkpoint architectures must contain a nonempty architecture list of strings")
    except ValueError as error:
        raise _default_state_cache_error(engine, error) from error
    # Validate what an authored `state_cache: {}` would have to pass. Only authored fields are
    # reloaded, because the compiler reads `model_fields_set` to tell them from defaults.
    raw = engine.model_dump(mode="python", exclude_unset=True)
    # This excluded field retains the normalized identities checked during compilation.
    if engine.ais_perf_model is not None:
        raw["ais_perf_model"] = engine.ais_perf_model
    # op_level/fpm_interpolation reconstruct forward_model during validation and mark it as set.
    # Restore the excluded legacy field only when estimation_mode cannot reconstruct its choice.
    for role in ("aggregated", "prefill", "decode"):
        worker = getattr(engine.workers, role)
        if (
            worker is not None
            and "forward_model" in worker.timing.model_fields_set
            and worker.timing.estimation_mode not in {"op_level", "fpm_interpolation"}
        ):
            raw.setdefault("workers", {}).setdefault(role, {}).setdefault("timing", {})["forward_model"] = (
                worker.timing.forward_model
            )
    for role in roles:
        raw.setdefault("workers", {}).setdefault(role, {}).setdefault("kv_cache", {})["state_cache"] = {}
    try:
        return type(engine).model_validate(raw), frozenset(roles)
    except ValueError as error:
        raise _default_state_cache_error(engine, error) from error


def _resolve_state_cache(
    engine: EnginePredictionConfig, worker: WorkerPredictionConfig, role: str, *, default_estimate: bool = False
) -> tuple[WorkerPredictionConfig, dict[str, Any] | None]:
    """Return the worker with resolved state geometry and its sizing report."""
    cache = worker.kv_cache
    if cache.state_cache is None:
        return worker, None
    try:
        size = resolve_state_size(
            engine,
            worker,
            role,
            kvcache_quant_mode=(
                _kv_geometry_controls(engine, worker)["kvcache_quant_mode"]
                if cache.state_cache.bytes_per_request is None
                else None
            ),
        )
    except ValueError as error:
        if not default_estimate:
            raise
        raise _default_state_cache_error(engine, error) from error
    if default_estimate:
        warning = (
            f"{engine.model} keeps a recurrent state for every request, and the {role} worker sets no "
            f"kv_cache.state_cache. This prediction estimates state at {size['bytes_per_request']} bytes "
            f"per request per rank and reserves {size['state_blocks']} cache blocks "
            f"({size['allocated_bytes_per_request']} bytes per request per rank). No measurement of this deployment "
            "confirms the estimate, so treat results that depend on cache capacity as unverified. To replace "
            "it, set kv_cache.state_cache.bytes_per_request to the state the engine allocates, together with "
            "numeric kv_cache.block_size and kv_cache.bytes_per_token for that rank."
        )
        warnings.warn(warning, UserWarning, stacklevel=2)
        size = {**size, "source": "default_estimate", "warning": warning}
    state = cache.state_cache.model_copy(
        update={
            "bytes_per_request": size["bytes_per_request"],
            "sliding_window_lookahead_tokens": size.get("sliding_window_lookahead_tokens"),
        }
    )
    resolved = cache.model_copy(
        update={
            "state_cache": state,
            "block_size": size["block_size"],
            "bytes_per_token": size["kv_bytes_per_token"],
        }
    )
    return worker.model_copy(update={"kv_cache": resolved}), size


def _state_metadata(
    engine: EnginePredictionConfig, worker: WorkerPredictionConfig, state_size: dict[str, Any] | None
) -> dict[str, Any]:
    metadata = _worker_performance_model_metadata(engine, worker)
    if state_size is not None:
        metadata["state_cache"] = state_size
    return metadata


def _afd_timing(engine, settings):
    from .afd_config import afd_worker_timing

    return afd_worker_timing(
        settings,
        attention_backend=engine.attention_backend,
        # Estimator policy passthrough for the afd provider: the
        # native path honors these verbatim.
        estimator={
            key: value
            for key, value in {
                "database_mode": engine.database_mode,
                "transfer_policy": engine.transfer_policy,
                "systems_paths": engine.systems_paths,
                "estimation_mode": engine.estimation_mode,
                "fallback_policy": engine.fallback_policy,
                "estimator_config": engine.estimator_config,
                "enable_shared_layer": engine.enable_shared_layer,
                "strict_provenance": engine.strict_provenance,
            }.items()
            if value not in (None, "SILICON", "auto", "deny", {})
        },
        quant={
            key: value
            for key, value in {
                "gemm_quant_mode": engine.gemm_quant_mode,
                "moe_quant_mode": engine.moe_quant_mode,
                "fmha_quant_mode": engine.fmha_quant_mode,
                "kvcache_quant_mode": engine.kvcache_quant_mode,
                "comm_quant_mode": engine.comm_quant_mode,
            }.items()
            if value is not None
        },
    )


def _afd_node_width(system, paths):
    from aisim_core.sdk.perf_database import _read_system_spec_from_paths

    from .sweeper.forward_pass_estimator import resolve_systems_paths

    # A plan can narrow to a root used by an earlier plan. Its hardware YAML
    # may have changed since that root entered load_system_spec's cache.
    spec = _read_system_spec_from_paths(resolve_systems_paths(paths), system)
    if not spec:
        raise ValueError(f"unknown hardware_sku {system!r}: no system config found on the selected AFD paths")
    return int(spec["node"]["num_gpus_per_node"])


def _afd_role(engine, worker, role, workload, *, model_config, pool_roots=None):
    from .afd_config import afd_worker_runtime

    afd = worker.afd
    settings = worker.model_dump(mode="python", exclude_none=True)
    systems_paths = worker.timing.systems_paths if worker.timing is not None else None
    systems_paths = systems_paths or engine.systems_paths
    a_system, f_system = afd.a_system or engine.hardware, afd.f_system or engine.hardware
    a_paths, f_paths = map(list, pool_roots) if pool_roots else (systems_paths, systems_paths)
    if pool_roots:
        settings.setdefault("timing", {})["systems_paths"] = list(dict.fromkeys((*a_paths, *f_paths)))
    facts = resolve_model_hardware(engine.model, a_system, backend=engine.backend, systems_paths=a_paths)
    a_width = _afd_node_width(a_system, a_paths)
    f_width = a_width if a_system == f_system and a_paths == f_paths else _afd_node_width(f_system, f_paths)
    topology = AFDTopology.from_mapping(
        {
            **afd.model_dump(
                mode="python", exclude={"a_system", "f_system", "chunked_prefill_size", "tp_a", "a_batch_size"}
            ),
            "a_tp_size": afd.tp_a,
            "batch_size_per_a_replica": afd.a_batch_size,
            "gpus_per_node": a_width,
            "f_gpus_per_node": f_width,
            "is_moe": facts.is_moe,
            "num_experts": facts.num_experts,
            "a_system": a_system,
            "f_system": f_system,
        }
    )
    if (
        worker.parallelism is not None
        and "attention_data" in worker.parallelism.model_fields_set
        and worker.parallelism.attention_data != topology.a_replica_count
    ):
        raise ValueError("parallelism.attention_data conflicts with the AFD A-replica count")
    context_length = worker.context_length or engine.context_length
    default_context_length = None
    if context_length == "max":
        # Reuse the checkpoint already resolved for this role. A second loader
        # can resolve a different Hub revision or misinterpret a local ~/ path.
        default_context_length = resolve_model_context_length_from_config(model_config["raw_config"], engine.model)
        fixed_workload = workload.get("source_type") == "synthetic" and workload.get("random_range_ratio", 1) == 1
        if fixed_workload and "context_length" not in engine.model_fields_set:
            context_length = None
        else:
            context_length = default_context_length
    performance_metadata: dict[str, dict[str, JSONValue]] = {
        role: {
            "provider": "afd",
            "measurement_required": False,
            "config": topology.provenance()["topology"],
            "provenance": topology.provenance(),
            # Identity for the native materializer: the runner does not read
            # the frozen measurement provenance.
            "model": engine.model,
            "hardware": engine.hardware,
            # An omitted fixed-workload window lets the native memory gate
            # reserve the measured request length separately from scheduler headroom.
            "context_length": context_length,
            # Keep the public model ceiling and default batching budget even
            # when the KV declaration is workload-sized.
            **({"default_context_length": default_context_length} if context_length is None else {}),
            **_afd_timing(engine, settings),
            # MTP draft depth for the native verify-width cost + sampler
            # acceptance; 0 when MTP is off. nextn_accepted feeds
            # the rank's burst sampler (the runner lowers it to conditional
            # accept rates); EnginePredictionConfig validates it is non-None
            # and within [0, nextn] whenever nextn > 0.
            "nextn": engine.nextn or 0,
            **{name: getattr(engine, name) for name in ("moe_kernel_source",) if getattr(engine, name) is not None},
            **({"nextn_accepted": engine.nextn_accepted} if engine.nextn else {}),
        }
    }
    raw = {
        "afd": {
            **topology.provenance()["topology"],
            **({"chunked_prefill_size": afd.chunked_prefill_size} if afd.chunked_prefill_size is not None else {}),
        },
        "startup_time": worker.startup_seconds,
        "aic_model_path": engine.model,
        **afd_worker_runtime(settings),
    }
    return raw, performance_metadata[role], topology


def _roles_with_afd_deployment(engine, *, workload):
    roles = ("aggregated",) if engine.mode == "aggregated" else ("prefill", "decode")
    for role in roles:
        worker = getattr(engine.workers, role)
        if not is_afd_worker(worker):
            reject_pipeline_parallelism(role, worker.parallelism.pipeline)
        if not is_afd_worker(worker) and (_prefill_cp(worker.parallelism) != 1 or _decode_cp(worker.parallelism) != 1):
            raise ValueError(f"AFD companion ({role}) workers do not support context parallelism; set both to 1")
    model_config = validate_afd_model(engine.model)
    # All role hardware uses one literal backend version. Check each unique data root.
    from .sweeper.forward_pass_estimator import (
        ForwardPassEstimatorResolutionError,
        afd_pool_requests,
        alias_policy_revision,
        policy_systems_paths,
        resolve_afd_selection,
        resolve_systems_paths,
    )

    def needs_policy(worker):
        if is_afd_worker(worker):
            return True
        if worker.timing.type != "default":
            return False
        timing = worker.timing
        if timing.systems_paths or engine.systems_paths:
            return True
        # A rootless, unversioned fitted companion cannot constrain the A/F
        # release. Do not compose the default dataset just to watch its policy.
        from .sweeper.state_snapshot import saved_snapshot_config

        controls = timing.estimator_config if timing.estimator_config is not None else engine.estimator_config
        saved = saved_snapshot_config(controls)
        if not saved and engine.backend_version is None:
            return (timing.estimation_mode or engine.estimation_mode) not in {"fpm_regression", "fpm_learned"}
        return saved.get("backend_version") != UNKNOWN_IDENTITY

    # A local operation pin supersedes even an explicit "default". Choose it
    # before probing policies, reading hardware or assembling timing metadata.
    from aisim_core.data.ensure import pin_from_environment

    pin = pin_from_environment()
    operation_pin = pin is not None and pin.categories == ("op-latency",)
    afd_roots = {}
    for role in roles:
        worker = getattr(engine.workers, role)
        if is_afd_worker(worker):
            requested_roots = (
                worker.timing.systems_paths if worker.timing is not None else None
            ) or engine.systems_paths
            # A saved source yields to explicit roots. Resolve both SKUs from
            # the original request before making their selected roots explicit.
            pool_roots = [
                resolve_systems_paths(
                    requested_roots,
                    dataset_config={
                        "model": engine.model,
                        "system": system,
                        "backend": engine.backend,
                        "backend_version": engine.backend_version,
                        **(
                            {"enable_shared_layer": engine.enable_shared_layer}
                            if engine.enable_shared_layer is not None
                            else {}
                        ),
                    },
                )
                for system in dict.fromkeys(
                    (worker.afd.a_system or engine.hardware, worker.afd.f_system or engine.hardware)
                )
            ]
            afd_roots[role] = tuple(dict.fromkeys(root for roots in pool_roots for root in roots))

    # Bind the entire selection, including the ordinary companion chosen
    # before the A/F probes. The pool resolver alone cannot detect that race.
    def companion_policy_paths(worker):
        paths = worker.timing.systems_paths or engine.systems_paths
        if engine.backend_version is not None:
            return policy_systems_paths(paths, engine.backend_version)
        if worker.timing.type == "default":
            from .sweeper.state_snapshot import saved_snapshot_config

            controls = worker.timing.estimator_config
            saved = saved_snapshot_config(controls if controls is not None else engine.estimator_config)
            if saved:
                version = saved.get("backend_version")
                return policy_systems_paths(paths, version) if version in {"current", "previous", "next"} else ()
        return resolve_systems_paths(paths)

    policy_roots = tuple(
        afd_roots[role] if role in afd_roots else companion_policy_paths(worker)
        for role in roles
        if engine.backend_version in (None, "current", "previous", "next")
        for worker in (getattr(engine.workers, role),)
        if needs_policy(worker)
    )
    revisions = tuple(alias_policy_revision(engine.backend_version, roots) for roots in policy_roots)

    systems = set()
    snapshot_version = None
    companion_kind = "snapshot"
    prepared_afd = {}
    companion_versions = {}
    direct_roots = {}
    pool_requests = []
    for role in roles:
        worker = getattr(engine.workers, role)
        if is_afd_worker(worker):
            roots = afd_roots[role]
            if len(roots) <= 1 and not operation_pin:
                # Even one implicit SDK root can change after compilation.
                direct_roots[role] = roots
                systems.update(
                    (system or engine.hardware, roots) for system in (worker.afd.a_system, worker.afd.f_system)
                )
                continue
            # Pure EP makes an authored F-EP count the only supported
            # F width. Do not validate it against a shadow hardware file
            # before Core has selected the actual measurement sources.
            afd = worker.afd
            width = afd.f_moe_ep_size
            if width is None:
                width = afd.n_f_nodes * _afd_node_width(afd.f_system or engine.hardware, list(roots))
            settings = worker.model_dump(mode="python", exclude_none=True)
            settings.setdefault("timing", {})["systems_paths"] = list(roots)
            meta = _afd_timing(engine, settings)
            prepared_afd[role] = None
            pool_requests.extend(
                afd_pool_requests(
                    model=engine.model,
                    backend=engine.backend,
                    version=engine.backend_version,
                    topology={
                        "a_system": afd.a_system,
                        "f_system": afd.f_system,
                        "routing_location": afd.routing_location,
                        "a_tp_size": afd.tp_a,
                        "f_rank_count": width,
                        "f_moe_ep_size": width,
                    },
                    hardware=engine.hardware,
                    nextn=engine.nextn or 0,
                    moe_kernel_source=engine.moe_kernel_source,
                    **meta,
                )
            )
        elif worker.timing.type == "default":
            # A fitted snapshot can validate its alias without operation
            # tables. Resolve the A/F pools independently and compare below.
            snapshot_version = _snapshot_alias_version(engine, worker, role)
            if (
                snapshot_version is None
                and worker.timing.type == "default"
                and (
                    engine.backend_version in (None, "current", "previous", "next")
                    or (worker.timing.estimation_mode or engine.estimation_mode) in {"fpm_regression", "fpm_learned"}
                )
            ):
                from aisim_core.sdk import RustForwardPassPerfModel

                from .sweeper.state_snapshot import afd_companion_version

                # Compare the concrete request with the worker's hardware policy
                # before restoring an alias from the staged timing dataset.
                config = _worker_timing_config(engine, worker, role, restore_forest_alias=False)
                config["backend_version"] = afd_companion_version(
                    config, roots=worker.timing.systems_paths or engine.systems_paths, role=role
                )
                model = RustForwardPassPerfModel.best_available(config)
                try:
                    diagnostics = model.diagnostics()
                finally:
                    model.close()
                if diagnostics["readiness"] != "ready":
                    raise ValueError(unready_estimator_message(diagnostics))
                selected = diagnostics["provenance"]["config"]
                if selected["backend_version"] not in (None, UNKNOWN_IDENTITY):
                    companion_versions[role] = selected["backend_version"]
                    snapshot_version = selected["backend_version"]
                    if snapshot_version in {"current", "previous", "next"}:
                        from .sweeper.state_snapshot import resolve_hardware_version_alias

                        # Frozen estimators can retain an alias without reading
                        # operation tables. Compare the companion's deployed
                        # release with the A/F pools, using its effective policy.
                        snapshot_version = resolve_hardware_version_alias(
                            snapshot_version,
                            system=worker.hardware or engine.hardware,
                            backend=engine.backend,
                            roots=selected["systems_paths"] or worker.timing.systems_paths or engine.systems_paths,
                            role=role,
                        )
                    companion_kind = "estimator"
                worker = worker.model_copy(
                    update={"timing": worker.timing.model_copy(update={"systems_paths": selected["systems_paths"]})}
                )
                engine = engine.model_copy(update={"workers": engine.workers.model_copy(update={role: worker})})
                # A ready estimator saved without a version cannot constrain
                # the pools. Its hardware need not have any operation tables.
                if snapshot_version is None:
                    continue
            if snapshot_version is None:
                paths = resolve_systems_paths(worker.timing.systems_paths or engine.systems_paths)
                systems.add((worker.hardware or engine.hardware, paths))
    version, roots_by_role, pool_roots = resolve_afd_selection(
        engine.backend, engine.backend_version, tuple(sorted(systems)), pool_requests=tuple(pool_requests)
    )
    prefill_attention_roots = direct_roots.get("prefill")
    for index, (role, roots) in enumerate(zip(prepared_afd, roots_by_role, strict=True)):
        if role == "prefill":
            # Transfer geometry belongs to the selected A pool. An F-only
            # source can precede it even in the exported literal root order.
            prefill_attention_roots = pool_roots[2 * index]
        # A literal export can reorder roots. Resolve geometry from the same
        # source as each pool's operation tables, even for a repeated SKU.
        prepared_afd[role] = _afd_role(
            engine,
            getattr(engine.workers, role),
            role,
            workload,
            model_config=model_config,
            pool_roots=pool_roots[2 * index : 2 * index + 2],
        )
        _, meta, topology = prepared_afd[role]
        meta["estimator"]["systems_paths"] = list(roots)
        original = pool_requests[2 * index : 2 * index + 2]
        if original[1].tp != topology.f_rank_count:
            # Omitted EP follows the measured hardware. Re-probe the final
            # width and literal root order before exporting that topology.
            from .sweeper.forward_pass_estimator import preserves_afd_selection

            final = afd_pool_requests(
                model=engine.model,
                backend=engine.backend,
                version=version,
                topology=topology.provenance()["topology"],
                hardware=engine.hardware,
                quant=meta["quant"],
                estimator=meta["estimator"],
                nextn=meta["nextn"],
                attention_backend=meta.get("attention_backend"),
                moe_kernel_source=meta.get("moe_kernel_source"),
            )
            if not preserves_afd_selection(final, pool_roots[2 * index : 2 * index + 2], version, roots):
                raise ForwardPassEstimatorResolutionError("AFD selected pool roots changed at the final F width")
    if revisions != tuple(alias_policy_revision(engine.backend_version, roots) for roots in policy_roots):
        raise ForwardPassEstimatorResolutionError("version policy changed while resolving AFD roles; retry the request")
    if snapshot_version is not None and version != snapshot_version:
        raise ValueError(
            f"AFD pools resolve to {version!r}, but the companion {companion_kind} records {snapshot_version!r}"
        )
    # Literal-version availability is validated by each pool's canonical Rust
    # model constructor. Rechecking it through the global Python catalog scans
    # unrelated platforms and duplicates the same validation at replay startup.
    engine = engine.model_copy(update={"backend_version": version})
    args, metadata, parallel, counts = {}, {}, {}, {}
    transfer_bytes = None
    if engine.kv_transfer is not None:
        worker = engine.workers.prefill
        if is_afd_worker(worker):
            configured = engine.kv_transfer.bytes_per_token
            transfer_bytes = (
                configured
                if configured != "auto"
                else estimate_kv_bytes_per_token(
                    engine.model,
                    tp_size=worker.afd.tp_a,
                    backend=engine.backend,
                    backend_version=version,
                    system=worker.afd.a_system or engine.hardware,
                    systems_paths=list(prefill_attention_roots),
                    pp_size=1,
                    moe_tp_size=worker.afd.tp_a,
                    moe_ep_size=1,  # KV belongs to one A replica, independently of F-pool EP.
                    **_kv_geometry_controls(engine, worker),
                )
            )
        else:
            transfer_bytes = _resolve_kv_bytes_per_token(
                engine, worker, engine.kv_transfer.bytes_per_token, role="prefill"
            )
    for role in roles:
        worker = getattr(engine.workers, role)
        if is_afd_worker(worker):
            if role in direct_roots:
                roots = direct_roots[role]
                raw, meta, topology = _afd_role(
                    engine, worker, role, workload, model_config=model_config, pool_roots=(roots, roots)
                )
                meta["estimator"]["systems_paths"] = list(roots)
            else:
                raw, meta, topology = prepared_afd[role]
            metadata[role] = meta
            parallel[role] = {"type": "afd", **topology.provenance()}
            counts[role] = 1
            parallel["replicas" if role == "aggregated" else f"{role}_replicas"] = 1
            if engine.kv_transfer is not None:
                raw.update(
                    kv_transfer_bytes_per_token=transfer_bytes, kv_transfer_timing_mode=engine.kv_transfer.timing_mode
                )
                if engine.kv_transfer.bandwidth_gb_per_second is not None:
                    raw["kv_transfer_bandwidth"] = engine.kv_transfer.bandwidth_gb_per_second
        else:
            if isinstance(worker, HostWorkerPredictionConfig):
                unsupported = [name for name in ("vision", "host_profile") if getattr(worker, name) is not None]
                if unsupported:
                    raise ValueError(f"AFD companion ({role}) does not support {unsupported}")
                try:
                    _check_frontend_measurement(engine, worker, workload)
                except ValueError as exc:
                    raise ValueError(f"AFD companion ({role}) frontend: {exc}") from exc
            _require_exclusive_context_parallelism(worker)
            prefix = "" if role == "aggregated" else f"{role}_"
            parallel.update(_parallel_mapping(worker, prefix=prefix))
            timing_engine = (
                engine.model_copy(update={"backend_version": companion_versions[role]})
                if role in companion_versions
                else engine
            )
            metadata[role] = _worker_performance_model_metadata(timing_engine, worker)
            raw = _worker_engine_args(
                timing_engine, worker, role, transfer_bytes_per_token=transfer_bytes, geometry_version=lambda: version
            )
            counts[role] = worker.parallelism.replicas
        args["agg_engine_args" if role == "aggregated" else f"{role}_engine_args"] = raw
    return BackendDeploymentSpec(
        deployment_mode="agg" if engine.mode == "aggregated" else "disagg",
        backend=engine.backend,
        backend_version=version,
        parallel_config=parallel,
        performance_model_metadata=metadata,
        num_workers=counts.get("aggregated", 0),
        num_prefill_workers=counts.get("prefill", 0),
        num_decode_workers=counts.get("decode", 0),
        **args,
    )


def _require_exclusive_context_parallelism(worker: WorkerPredictionConfig) -> None:
    """Aggregated workers model prefill CP and decode CP as mutually exclusive.

    This is a deployment-topology rule, deliberately NOT a ModelConfig rule:
    disaggregated deployments carry the two knobs on different workers, so the
    same ModelConfig fields are valid there without any cross-check. In one
    aggregated engine the frameworks either do not compose the two at all
    (SGLang's prefill CP and DCP paths never reference each other) or only for
    a narrow model class (vLLM: sparse MLA with ``ag_rs``), so the simulator
    prices them one at a time.
    """
    parallel = worker.parallelism
    if _prefill_cp(parallel) > 1 and _decode_cp(parallel) > 1:
        raise ValueError(
            "aggregated workers support at most one of parallelism.prefill_context and "
            f"parallelism.decode_context above 1 (got prefill_context={parallel.prefill_context}, "
            f"decode_context={parallel.decode_context}); use a disaggregated deployment to apply "
            "prefill CP on the prefill worker and decode CP on the decode worker"
        )


def _require_disaggregated_context_parallelism(
    backend: str, prefill: WorkerPredictionConfig, decode: WorkerPredictionConfig
) -> None:
    """Disaggregated roles carry their own knobs, with two layout constraints.

    A prefill engine gains nothing from striping its KV (the KV only passes
    through), so decode CP on the prefill worker is accepted only as the
    PCP+DCP layout, i.e. equal to its prefill CP. vLLM's NIXL connector
    additionally refuses to pair a replicated-PCP prefill (pcp > 1, dcp = 1)
    with a DCP-sharded decode, and requires the two DCP sizes to divide one
    another (``nixl/base_worker.py``). SGLang re-lays the KV out per decode
    DCP rank on the prefill side and has no such pairing rule.
    """
    p, d = prefill.parallelism, decode.parallelism
    p_dcp, d_dcp = _decode_cp(p), _decode_cp(d)
    if p_dcp not in (1, _prefill_cp(p)):
        raise ValueError(
            f"prefill workers accept parallelism.decode_context only as 1 or equal to prefill_context "
            f"(got decode_context={p.decode_context}, prefill_context={p.prefill_context}); a prefill "
            "engine only stripes its KV to match a PCP+DCP layout"
        )
    if backend != "vllm" or d_dcp == 1:
        return
    if _prefill_cp(p) > 1 and p_dcp == 1:
        raise ValueError(
            f"vLLM cannot pair a replicated-PCP prefill worker (prefill_context={p.prefill_context}, "
            f"decode_context=1) with a DCP-sharded decode worker (decode_context={d.decode_context}); "
            "set the prefill worker's decode_context equal to its prefill_context or drop one knob"
        )
    if d_dcp % p_dcp and p_dcp % d_dcp:
        raise ValueError(
            f"vLLM requires the prefill and decode DCP sizes to divide one another (got prefill "
            f"decode_context={p.decode_context}, decode decode_context={d.decode_context})"
        )


def _parallel_mapping(worker: WorkerPredictionConfig, *, prefix: str) -> dict[str, JSONValue]:
    parallel = worker.parallelism
    mapping: dict[str, JSONValue] = {
        f"{prefix}replicas": parallel.replicas,
        f"{prefix}tp": parallel.tensor,
        f"{prefix}pp": parallel.pipeline,
        f"{prefix}attention_dp": parallel.attention_data,
        f"{prefix}moe_tp": parallel.moe_tensor,
        f"{prefix}moe_ep": parallel.moe_expert,
        **({f"{prefix}dcp": parallel.decode_context} if parallel.decode_context is not None else {}),
        **_prefill_cp_knob(parallel, f"{prefix}cp"),
    }
    return mapping


def _prefill_cp_knob(parallel: Any, cp_key: str) -> dict[str, int]:
    """Prefill CP, spelled out only when above one so cp=1 deployments, engine
    args and estimator identities stay byte-identical to pre-CP outputs. Decode
    CP is carried by ``decode_context`` itself: ``None`` (not requested) is
    distinct from an explicit 1 for the FPM cell identity."""
    return {cp_key: _prefill_cp(parallel)} if _prefill_cp(parallel) != 1 else {}


def _prefill_cp(parallel: Any) -> int:
    """The priced prefill-CP size: unset (``None``) means one."""
    return parallel.prefill_context or 1


def _decode_cp(parallel: Any) -> int:
    """The priced decode-CP size: unrecorded (``None``) means one."""
    return parallel.decode_context or 1


def _host_worker(
    engine: EnginePredictionConfig, worker: HostWorkerPredictionConfig, workload: dict[str, JSONValue]
) -> tuple[HostWorkerPredictionConfig, dict[str, JSONValue], VisionPredictionConfig | None]:
    """Resolve the language worker that hosts the scheduler loop: the aggregated or the prefill worker.

    Images without a dedicated encoder pool are encoded on it.
    """
    worker, vl_metadata = _resolve_host_profile(engine, worker, workload)
    _check_frontend_measurement(engine, worker, workload)
    vision = None
    if workload.get("images") is not None and engine.workers.encoder is None:
        vision = worker.vision or VisionPredictionConfig()
    return worker, vl_metadata, vision


def _resolve_host_profile(
    engine: EnginePredictionConfig, worker: HostWorkerPredictionConfig, workload: dict[str, JSONValue]
) -> tuple[HostWorkerPredictionConfig, dict[str, JSONValue]]:
    """Fill the worker's frontend stages from its measured host cost table, if it names one."""
    if worker.host_profile is None:
        return worker, {}
    from .vl.table import resolve_frontend

    images = workload.get("images")
    if not isinstance(images, dict):
        raise ValueError("host_profile requires an image workload")
    frontend, digest = resolve_frontend(
        worker.host_profile, model=engine.model, images=images, tensor=worker.parallelism.tensor
    )
    resolved = worker.model_copy(update={"frontend": frontend, "host_profile": None})
    return resolved, {"vl": {"host_profile_digest": digest, "frontend": worker.host_profile.frontend}}


def _check_frontend_measurement(
    engine: EnginePredictionConfig, worker: HostWorkerPredictionConfig, workload: dict[str, JSONValue]
) -> None:
    """Stages measured on one model, workload and feature transport price only that combination."""
    measured = worker.frontend.measured_for if worker.frontend is not None else None
    if measured is None:
        return
    images = workload.get("images")
    if not isinstance(images, dict):
        raise ValueError(f"frontend stages were measured for {measured.describe()}; this workload has no images")
    needed = FrontendMeasurementConfig.for_workload(engine.model, measured.frontend, images, worker.parallelism.tensor)
    if needed != measured:
        raise ValueError(
            f"frontend stages were measured for {measured.describe()}; this prediction needs {needed.describe()}"
        )


def sglang_host_engine_args(
    *,
    host_loop: bool,
    vision: VisionPredictionConfig | None,
    max_batched_tokens: int,
    frontend: FrontendPredictionConfig | None,
) -> dict[str, JSONValue]:
    """Rank arguments of the SGLang host-aware VL path, shared by predict and the sweeper.

    SGLang reads its batch budget from `sglang.chunked_prefill_size`; the public
    token knob only becomes effective on this path so other predictions keep
    their bytes. The frontend's measurement record stays on the Python side.
    """
    result: dict[str, JSONValue] = {}
    sglang: dict[str, JSONValue] = {}
    if host_loop or vision is not None:
        sglang["chunked_prefill_size"] = max_batched_tokens
    if vision is not None:
        sglang["vlm_cache_bytes"] = vision.cache_mib << 20
        result["vision"] = True
    if host_loop:
        sglang["host_loop"] = True
    if sglang:
        result["sglang"] = sglang
    if frontend is not None:
        result["frontend"] = frontend.model_dump(mode="json", exclude={"measured_for"})
    return result


def _worker_performance_model_metadata(
    engine: EnginePredictionConfig, worker: WorkerPredictionConfig
) -> dict[str, JSONValue]:
    parallel = worker.parallelism
    sharded_moe = parallel.moe_tensor * parallel.moe_expert > 1
    config: dict[str, JSONValue] = {
        "backend": engine.backend,
        "backend_version": engine.backend_version,
        "system": worker.hardware or engine.hardware,
        "model_path": engine.model,
        "tp_size": parallel.tensor,
        "attention_dp_size": parallel.attention_data,
        "moe_tp_size": parallel.moe_tensor if sharded_moe else None,
        "moe_ep_size": parallel.moe_expert if sharded_moe else None,
        "nextn": engine.nextn or None,
        "forward_model": worker.timing.forward_model,
        **{
            name: getattr(engine, name)
            for name in ENGINE_MODEL_CONTROL_FIELDS
            if getattr(engine, name) not in (None, False)
        },
        **({"decoder_replay": True} if engine.decoder_replay else {}),
        **{
            field: getattr(engine, field)
            for field in ("enable_shared_layer", "strict_provenance")
            if getattr(engine, field) is not None
        },
    }
    if parallel.decode_context is not None:
        config["dcp"] = parallel.decode_context
    for field in (
        "gemm_quant_mode",
        "moe_quant_mode",
        "fmha_quant_mode",
        "kvcache_quant_mode",
        "comm_quant_mode",
        "attention_backend",
    ):
        value = getattr(worker.timing, field)
        if value is not None:
            config[field] = value
    config["database_mode"] = worker.timing.database_mode or engine.database_mode
    systems_paths = worker.timing.systems_paths or engine.systems_paths
    if systems_paths is not None:
        config["systems_paths"] = systems_paths
    if engine.speculation is not None:
        config["speculation"] = engine.speculation.cost_config()
    if worker.timing.fpm_parquet_path is not None:
        config["fpm_parquet_path"] = worker.timing.fpm_parquet_path
    config.update(_prefill_cp_knob(parallel, "cp_size"))
    return {
        "provider": "aic",
        "config": config,
    }


def _worker_timing_config(
    engine: EnginePredictionConfig,
    worker: WorkerPredictionConfig,
    role: str,
    *,
    vision: VisionPredictionConfig | None = None,
    version_inferred: bool = False,
    restore_forest_alias: bool = True,
) -> dict[str, Any]:
    """Build the same canonical request for timing selection and geometry preflight."""
    from aisim_core.data.ensure import pin_from_environment
    from aisim_core.sdk import ForwardPassPerfModelConfig
    from aisim_core.sdk.rust_engine_step import _ensure_dataset

    from .sweeper.forward_pass_estimator import request_systems_paths, resolve_systems_paths
    from .sweeper.state_snapshot import (
        resolve_snapshot_version,
        saved_snapshot_config,
        snapshot_pinned_controls,
        spell_as_saved,
    )

    backend = engine.backend
    parallel = worker.parallelism
    block_size = resolve_block_size(backend, worker.kv_cache.block_size)
    timing = worker.timing
    sharded_moe = parallel.moe_tensor * parallel.moe_expert > 1
    estimator_config = timing.estimator_config if timing.estimator_config is not None else engine.estimator_config
    # A role timed by a state snapshot reads controls the sweeper never
    # searches from the snapshot unless the engine states them, and its
    # packed data from the snapshot wherever the configuration places it.
    saved = saved_snapshot_config(estimator_config)
    snapshot = snapshot_pinned_controls(saved)
    # With a dataset pinned (AISIM_DATASET, AISIM_DATA_LOCAL or `aisim init`), select it from the request roots
    # here, as construction would: expanding them first would freeze the packaged default, and native replay of a
    # role that skips capacity materialization (an explicit state cache) builds from the compiled roots.
    dataset_pinned = pin_from_environment() is not None
    roots = timing.systems_paths or engine.systems_paths
    if not roots and saved:
        from .sweeper.state_snapshot import packed_systems_root

        packed = packed_systems_root(estimator_config)
        if packed is not None:
            roots = [packed]
    explicit_default = any(path.strip().lower() == "default" for path in roots or ())
    fitted_companion = (
        has_afd(engine.workers)
        and not roots
        and (timing.estimation_mode or engine.estimation_mode) in {"fpm_regression", "fpm_learned"}
    )
    roots_for = (
        request_systems_paths if dataset_pinned or explicit_default or fitted_companion else resolve_systems_paths
    )
    canonical = ForwardPassPerfModelConfig(
        model=engine.model,
        fpm_profile=engine.fpm_profile.model_dump(mode="json") if engine.fpm_profile is not None else None,
        system=worker.hardware or engine.hardware,
        backend=backend,
        backend_version=engine.backend_version,
        worker_type=role,
        decoder_replay=engine.decoder_replay
        if "decoder_replay" in engine.model_fields_set
        else bool(snapshot.get("decoder_replay")),
        enable_shared_layer=engine.enable_shared_layer
        if engine.enable_shared_layer is not None
        else snapshot.get("enable_shared_layer"),
        strict_provenance=bool(
            engine.strict_provenance if engine.strict_provenance is not None else snapshot.get("strict_provenance")
        ),
        fpm_fmha_quant_mode=snapshot.get("fpm_fmha_quant_mode"),
        tp=parallel.tensor,
        pp=parallel.pipeline,
        attention_dp=parallel.attention_data,
        dcp=parallel.decode_context,
        moe_tp_size=parallel.moe_tensor if sharded_moe else None,
        moe_ep_size=parallel.moe_expert if sharded_moe else None,
        **_prefill_cp_knob(parallel, "cp_size"),
        kv_block_size=block_size,
        nextn=engine.nextn,
        **{name: _worker_model_control(engine, worker, name, saved) for name in ENGINE_MODEL_CONTROL_FIELDS},
        speculation=engine.speculation.cost_config() if engine.speculation is not None else None,
        estimation_mode=timing.estimation_mode or engine.estimation_mode,
        fallback_policy=timing.fallback_policy or engine.fallback_policy,
        estimator_config=estimator_config,
        database_mode=timing.database_mode or engine.database_mode,
        transfer_policy=timing.transfer_policy if timing.transfer_policy is not None else engine.transfer_policy,
        systems_paths=roots_for(roots, require_directories=not snapshot),
        # A rank hosting the vision tower prices encoder calls through the same estimator.
        encoder_parallel=vision.encoder_parallel if vision is not None else None,
    )
    timing_config = omit_inactive_moe_controls(canonical.to_dict(resolve_systems_paths=not dataset_pinned))
    if saved:
        # Restoration compares the saved identity exactly, including how
        # it spells unset context parallelism, MoE and model controls.
        timing_config.update(spell_as_saved(saved, timing_config))
    # An entry must repeat the requested version, even when the snapshot
    # restores an unknown version or the dataset resolves an alias.
    requested = timing_config
    if version_inferred or saved.get("backend_version") == UNKNOWN_IDENTITY:
        # A common release inferred from both roles was never stated by the caller.
        requested = {**timing_config, "backend_version": None if version_inferred else engine.backend_version}
    check_entry_identity(engine.ais_perf_model, role, requested)
    if saved and timing_config.get("backend_version") in {"current", "previous", "next"}:
        timing_config["backend_version"] = resolve_snapshot_version(
            timing_config["backend_version"],
            saved.get("backend_version"),
            system=worker.hardware or engine.hardware,
            backend=backend,
            roots=timing.systems_paths or engine.systems_paths,
            role=role,
        )
    elif saved.get("backend_version") in {"current", "previous", "next"}:
        from .sweeper.state_snapshot import resolve_hardware_version_alias

        saved_version = saved["backend_version"]
        resolved = resolve_hardware_version_alias(
            saved_version,
            system=worker.hardware or engine.hardware,
            backend=backend,
            roots=timing.systems_paths or engine.systems_paths,
            role=role,
        )
        if timing_config.get("backend_version") == resolved:
            timing_config["backend_version"] = saved_version

    # A pin that yields (a saved `aisim init` source under named roots or an FPM mode) keeps the request roots,
    # so a literal `default` stays visible and native construction resolves unset roots to the default data. A
    # state snapshot restores its own inputs, so a snapshot's saved spelling never meets a selected dataset.
    def with_fpm_parquet_path(config: dict) -> dict:
        if timing.fpm_parquet_path is not None:
            interpolation = config["estimator_config"].setdefault("fpm_interpolation", {})
            if interpolation.get("fpm_parquet_path", timing.fpm_parquet_path) != timing.fpm_parquet_path:
                raise ValueError("conflicting fpm_parquet_path and estimator_config.fpm_interpolation.fpm_parquet_path")
            interpolation["fpm_parquet_path"] = timing.fpm_parquet_path
        return config

    timing_config = with_fpm_parquet_path(timing_config)
    if dataset_pinned:
        # Selection sees the user's library path, which staging keeps instead of supplying its own.
        from aisim_core.data.ensure import DataConflictError

        request = with_fpm_parquet_path(canonical.to_dict(resolve_systems_paths=False))
        try:
            ensured = _ensure_dataset(request, None)
        except DataConflictError as exc:
            # AFD validates a literal deployment against the frozen companion
            # before restoring its alias. Keep the role in that validation error.
            if not restore_forest_alias and engine.backend_version not in (None, "current", "previous", "next"):
                from aisim_core.sdk.rust_engine_step import _frozen_bound_version

                bound = _frozen_bound_version(request)
                if bound in ("current", "previous", "next"):
                    raise ValueError(f"{role} snapshot records {bound!r}. {exc}") from exc
            raise
        if ensured is not None:
            timing_config = omit_inactive_moe_controls(ensured.config)
    if (
        restore_forest_alias
        and not saved
        and timing_config.get("backend_version") not in (None, "current", "previous", "next")
    ):
        from aisim_core.sdk.rust_engine_step import _frozen_bound_version

        from .sweeper.state_snapshot import resolve_hardware_version_alias

        bound = _frozen_bound_version(timing_config)
        if bound in {"current", "previous", "next"}:
            selected = resolve_hardware_version_alias(
                bound,
                system=worker.hardware or engine.hardware,
                backend=backend,
                roots=timing_config.get("systems_paths") or timing.systems_paths or engine.systems_paths,
                role=role,
            )
            if selected != timing_config["backend_version"]:
                raise ValueError(
                    f"{role} frozen backend version {bound!r} resolves to {selected!r}, "
                    f"conflicts with deployment {timing_config['backend_version']!r}"
                )
            timing_config["backend_version"] = bound
    # Selection has finished. Native replay (including explicit state-cache paths) requires directories,
    # and a later environment/cache change must not select a different default dataset.
    if "default" in (timing_config.get("systems_paths") or ()):
        timing_config["systems_paths"] = list(
            resolve_systems_paths(timing_config["systems_paths"], require_directories=not snapshot)
        )
    return timing_config


def _ready_timing_config(config):
    """Return the release and roots selected by the actual timing provider."""
    from aisim_core.sdk import RustForwardPassPerfModel

    model = RustForwardPassPerfModel.best_available(config)
    try:
        diagnostics = model.diagnostics()
    finally:
        model.close()
    if diagnostics["readiness"] != "ready":
        raise ValueError(unready_estimator_message(diagnostics))
    return diagnostics["provenance"]["config"]


def _check_timing_peer_release(engine, peer, role, version):
    """Admit a literal on the timing worker before bypassing the memory worker's policy."""
    from aisim_core.sdk.perf_database import UnlistedQueryVersionError, resolve_query_version

    from .sweeper.state_snapshot import is_frozen_forest

    config = _worker_timing_config(engine, peer, role)
    if is_frozen_forest(config):
        return
    if config.get("estimation_mode") == "fpm_interpolation":
        # Let the library validate the requested release and the SDK enforce
        # any applicable query policy before sizing a memory-only companion.
        selected = _ready_timing_config(config)["backend_version"]
        if selected != version:
            raise ValueError(f"{role} interpolation selected {selected!r}, expected backend_version={version!r}")
        return
    # Core tries timing roots independently. A hardware-only first root
    # cannot veto the selected second root's release.
    roots = config.get("systems_paths") or [None]
    for index, root in enumerate(roots):
        try:
            resolve_query_version(peer.hardware or engine.hardware, engine.backend, version, systems_paths=root)
            return
        except UnlistedQueryVersionError:
            if index == len(roots) - 1:
                raise


def _worker_engine_args(
    engine: EnginePredictionConfig,
    worker: WorkerPredictionConfig,
    role: str,
    *,
    transfer_bytes_per_token: int | None,
    vision: VisionPredictionConfig | None = None,
    version_inferred: bool = False,
    geometry_version: Callable[[], str | None] | None = None,
) -> dict[str, JSONValue]:
    backend = engine.backend
    parallel = worker.parallelism
    cache = worker.kv_cache
    capacity = cache.capacity
    memory_fraction = capacity.memory_fraction
    identity_fields = (
        "gemm_quant_mode",
        "moe_quant_mode",
        "fmha_quant_mode",
        "kvcache_quant_mode",
        "comm_quant_mode",
        "attention_backend",
    )
    if engine.workers.encoder is not None and any(
        getattr(worker.timing, field) is not None for field in identity_fields
    ):
        raise ValueError("explicit timing identity requires the canonical forward-pass provider")
    if parallel.decode_context is not None:
        if parallel.tensor % parallel.decode_context:
            raise ValueError("decode_context must divide tensor parallelism")
        if worker.timing.type != "default" or engine.workers.encoder is not None:
            raise ValueError("DCP requires the canonical forward-pass timing provider")
    if capacity.type == "default" and memory_fraction is None:
        memory_fraction = 0.88 if backend == "sglang" else 0.9
    block_size = resolve_block_size(backend, cache.block_size)
    chunk = worker.scheduler.chunked_prefill_size
    if chunk is not None and chunk // parallel.attention_data < block_size:
        raise ValueError(
            f"workers.{role}.scheduler.chunked_prefill_size={chunk} must provide at least one "
            f"block ({block_size} tokens) per attention_data rank ({parallel.attention_data})"
        )
    payload: dict[str, JSONValue] = {
        "worker_type": role,
        "engine_type": backend,
        "aic_backend": backend,
        "aic_system": worker.hardware or engine.hardware,
        "aic_model_path": engine.model,
        "aic_tp_size": parallel.tensor,
        "aic_attention_dp_size": parallel.attention_data,
        "max_num_batched_tokens": worker.scheduler.max_batched_tokens,
        "max_num_seqs": worker.scheduler.max_sequences,
        "prefill_schedule_interval": worker.scheduler.prefill_schedule_interval,
        "prefill_decode_interval": worker.scheduler.prefill_decode_interval,
        "block_size": block_size,
        "enable_prefix_caching": cache.prefix_caching,
        "startup_time": worker.startup_seconds,
    }
    if worker.wait_power_w is not None:
        payload["wait_power_w"] = worker.wait_power_w
    if backend == "sglang" and role == "decode" and cache.decode_radix_cache:
        payload["sglang"] = {"disaggregation_decode_enable_radix_cache": True}
    if worker.scheduler.async_scheduling is not None:
        payload["async_scheduling"] = worker.scheduler.async_scheduling
    if worker.scheduler.launch is not None:
        payload["launch"] = worker.scheduler.launch.model_dump(mode="json")
    if engine.speculation is not None:
        payload["speculation"] = engine.speculation.model_dump(mode="json")
    if engine.backend_version is not None:
        payload["aic_backend_version"] = engine.backend_version
    if engine.systems_paths is not None and worker.timing.type != "default":
        from .sweeper.forward_pass_estimator import resolve_systems_paths

        payload["systems_path"] = list(resolve_systems_paths(engine.systems_paths))
    if engine.decoder_replay:
        payload["aic_decoder_replay"] = True
    for field in ("database_mode", "enable_shared_layer", "strict_provenance"):
        value = getattr(engine, field)
        if value is not None:
            payload[f"aic_{field}"] = value
    if parallel.pipeline != 1:
        payload["aic_pp_size"] = parallel.pipeline
    payload.update(_prefill_cp_knob(parallel, "aic_cp_size"))
    if _decode_cp(parallel) != 1:
        payload["aic_dcp_size"] = parallel.decode_context
    if parallel.moe_tensor * parallel.moe_expert > 1:
        payload["aic_moe_tp_size"] = parallel.moe_tensor
        payload["aic_moe_ep_size"] = parallel.moe_expert
    if worker.timing.type == "default" and worker.timing.forward_model != "op_level":
        # Only the non-default forward model is spelled out, so op_level specs stay byte-identical.
        payload["aic_forward_model"] = worker.timing.forward_model
        if worker.timing.fpm_parquet_path is not None:
            payload["aic_fpm_parquet_path"] = worker.timing.fpm_parquet_path
    if backend == "vllm" or isinstance(engine.context_length, int) or worker.context_length is not None:
        effective_context_length = (
            worker.context_length
            if worker.context_length is not None
            else engine.context_length
            if isinstance(engine.context_length, int)
            else engine.fpm_profile.context_length
            if engine.fpm_profile is not None
            else resolve_model_context_length(engine.model)
        )
        payload["max_model_len"] = effective_context_length
    if cache.prefix_match_unit is not None:
        payload["prefix_match_unit"] = cache.prefix_match_unit
    deployment = (
        fpm_profile_deployment(engine, worker, role)
        if engine.fpm_profile is not None and (cache.prefix_caching or role != "aggregated")
        else None
    )
    if deployment is not None and deployment.resources.cache_layout == "grouped":
        if cache.prefix_caching:
            # The rank hashes at the profile's hash_block_size_tokens.
            payload["prefix_match_unit"] = (
                cache.prefix_match_unit or deployment.resources.runtime_memory.hash_block_size_tokens
            )
        # The rank follows the grouped rules of the deployment's backend_version: the prefix-caching rules, and on a
        # prefill or decode rank also the transfer rules.
        payload["vllm_version"] = deployment.backend_version
    if cache.state_cache is not None:
        payload["state_cache"] = {"bytes_per_request": cache.state_cache.bytes_per_request}
        if (window := cache.state_cache.resolved_sliding_window()) is not None:
            payload["state_cache"]["sliding_window"] = window
        if cache.state_cache.num_speculative_states is not None:
            payload["state_cache"]["num_speculative_states"] = cache.state_cache.num_speculative_states
        # Default-off switches stay absent so existing specs remain byte-identical.
        for flag in ("prefill_checkpoint", "junction_checkpoints"):
            if getattr(cache.state_cache, flag):
                payload["state_cache"][flag] = True
        payload["kv_cache_bytes_per_token"] = cache.bytes_per_token
    if capacity.type == "default" and cache.state_cache is not None:
        assert isinstance(cache.bytes_per_token, int)
        # Derived from the profile's recorded pool, so the runner must not treat it as a user-fixed capacity.
        payload["num_gpu_blocks"] = runtime_memory_blocks(engine, worker, role, block_size * cache.bytes_per_token)
        payload["num_gpu_blocks_is_explicit"] = False
    elif capacity.type == "fixed":
        if capacity.blocks is not None:
            payload["num_gpu_blocks"] = capacity.blocks
        else:
            assert capacity.bytes is not None and isinstance(cache.bytes_per_token, int)
            payload["num_gpu_blocks"] = capacity.bytes // (block_size * cache.bytes_per_token)
    else:
        assert memory_fraction is not None
        payload["cuda_graph_reserved_bytes"] = capacity.cuda_graph_reserved_bytes
        payload[
            {
                "vllm": "gpu_memory_utilization",
                "sglang": "mem_fraction_static",
                "trtllm": "free_gpu_memory_fraction",
            }[backend]
        ] = memory_fraction
    if worker.timing.type == "fixed":
        payload["timing_model"] = {
            "type": "fixed",
            "prefill_ms": worker.timing.prefill_ms,
            "decode_ms": worker.timing.decode_ms,
        }
    elif worker.timing.type == "polynomial":
        payload["timing_model"] = {"type": "polynomial"}
    if worker.timing.type != "default":
        if capacity.type == "default" and cache.state_cache is None:
            # Fixed and polynomial timing have no estimator to pin this release.
            version = geometry_version() if geometry_version is not None else _kv_geometry_version(engine)
            if version is not None:
                if role in ("prefill", "decode") and worker.timing.type in ("fixed", "polynomial"):
                    from aisim_core.sdk.memory.kv_cache import _companion_capacity_version

                    from .sweeper.state_snapshot import resolve_hardware_version_alias, saved_snapshot_config

                    peer_role = "decode" if role == "prefill" else "prefill"
                    peer = getattr(engine.workers, peer_role)
                    if is_afd_worker(peer):
                        # A/F selection has already admitted this release. The
                        # companion's catalog supplies no timing for the pair.
                        version = _companion_capacity_version(version, version)
                    elif peer is not None and peer.timing.type == "default":
                        controls = peer.timing.estimator_config
                        saved = saved_snapshot_config(controls if controls is not None else engine.estimator_config)
                        saved_version = saved.get("backend_version")
                        if saved_version in ("current", "previous", "next"):
                            saved_version = resolve_hardware_version_alias(
                                saved_version,
                                system=peer.hardware or engine.hardware,
                                backend=backend,
                                roots=peer.timing.systems_paths or engine.systems_paths,
                                role=peer_role,
                            )
                        if not saved and engine.backend_version not in {None, "current", "previous", "next"}:
                            _check_timing_peer_release(engine, peer, peer_role, version)
                        version = _companion_capacity_version(version, saved_version or version)
                payload["aic_backend_version"] = version
            payload = materialize_aic_num_gpu_blocks(payload)
        for name in (
            "systems_path",
            "aic_backend_version",
            "aic_system",
            "aic_model_path",
            "aic_moe_tp_size",
            "aic_moe_ep_size",
            "aic_cp_size",
            "aic_dcp_size",
        ):
            payload.pop(name, None)
    if worker.timing.type == "default" and engine.workers.encoder is None:
        timing_config = _worker_timing_config(engine, worker, role, vision=vision, version_inferred=version_inferred)
        for key in (
            "gpu_memory_utilization",
            "mem_fraction_static",
            "free_gpu_memory_fraction",
            "cuda_graph_reserved_bytes",
        ):
            if key in payload:
                timing_config[key] = payload[key]
        payload["timing_model"] = {"type": "external", "provider": "aic", "config": timing_config}
        payload["tensor_parallel_size"] = parallel.tensor
        payload["dp_size"] = parallel.attention_data
        for key in tuple(payload):
            if key.startswith("aic_") and key != "aic_nextn":
                payload.pop(key)
        if timing_config.get("system") == UNKNOWN_IDENTITY and timing_config.get("backend_version") in {
            "current",
            "previous",
            "next",
        }:
            # The restoration sentinel cannot resolve a saved release alias
            # at replay startup. Keep the deployed SKU outside that identity.
            payload["aic_system"] = worker.hardware or engine.hardware
    if engine.enable_chunked_prefill is not None and role != "decode":
        payload["enable_chunked_prefill"] = engine.enable_chunked_prefill
    if engine.nextn:
        payload["aic_nextn"] = engine.nextn
        payload["aic_nextn_accepted"] = engine.nextn_accepted
        if engine.nextn_acceptance_sampling != "independent":
            payload["nextn_acceptance_sampling"] = engine.nextn_acceptance_sampling
    host_offload = cache.host_offload
    if host_offload is not None or cache.hicache is not None:
        payload["kv_cache_bytes_per_token"] = _resolve_kv_bytes_per_token(
            engine,
            worker,
            cache.bytes_per_token,
            role=role,
            geometry_version=geometry_version,
        )
    if transfer_bytes_per_token is not None:
        payload["kv_transfer_bytes_per_token"] = transfer_bytes_per_token
    if host_offload is not None:
        payload["native_host_offload"] = host_offload.model_dump(mode="json")
    if cache.g3_offload is not None:
        payload["g3_offload"] = cache.g3_offload.model_dump(mode="json")
    if cache.kvcr is not None:
        payload["kvcr"] = cache.kvcr.model_dump(mode="json")
    if engine.kv_connector is not None:
        if engine.kv_connector.endpoint is None:
            raise ValueError("engine.kv_connector.launch starts its workers in predict only")
        payload["kv_connector"] = engine.kv_connector.model_dump(mode="json", exclude={"launch"})
    if engine.kv_transfer is not None:
        transfer = engine.kv_transfer
        if transfer.bandwidth_gb_per_second is not None:
            payload["kv_transfer_bandwidth"] = transfer.bandwidth_gb_per_second
        payload["kv_transfer_timing_mode"] = transfer.timing_mode
    if backend == "sglang" and isinstance(worker, HostWorkerPredictionConfig):
        payload.update(
            sglang_host_engine_args(
                host_loop=worker.host_loop,
                vision=vision,
                max_batched_tokens=worker.scheduler.max_batched_tokens,
                frontend=worker.frontend,
            )
        )
    if chunk is not None:
        payload.setdefault("sglang", {}).update(
            chunked_prefill_size=chunk,
            max_prefill_tokens=worker.scheduler.max_batched_tokens,
        )
    # After the host arguments, which replace the `sglang` entry.
    swa_prefix_tails = _swa_prefix_tails(engine, worker, role)
    if swa_prefix_tails is not None:
        sglang = payload.setdefault("sglang", {})
        assert isinstance(sglang, dict)
        sglang["swa_prefix_tails"] = swa_prefix_tails
    if cache.hicache is not None:
        payload.setdefault("sglang", {})["hicache"] = cache.hicache.model_dump(mode="json")
    if worker.scheduler.load_balance_method != "round_robin":
        if role not in ("aggregated", "decode"):
            raise ValueError(
                f"workers.{role}.scheduler.load_balance_method is supported only for the aggregated and decode roles"
            )
        # Replay-only: the runner moves it to the aggregated or decode pool's placement.
        payload["load_balance_method"] = worker.scheduler.load_balance_method
    if worker.scheduler.session_affinity:
        # Replay-only: the runner moves it to the placement of the role's pool.
        payload["session_affinity"] = True
    if backend == "sglang":
        if worker.scheduler.scheduler_select_time_ms:
            payload.setdefault("sglang", {})["scheduler_select_time_ms"] = worker.scheduler.scheduler_select_time_ms
        # SGLang chunks a prefill at `--chunked-prefill-size`, the public `max_batched_tokens`. Without it
        # the scheduler keeps its 8192 default, and a PD prefill or aggregate worker launched with a smaller
        # chunk is priced on passes several times larger than any it runs. Replay chunks whole pages,
        # so an unaligned budget rounds down to one, on the host-aware path too.
        sglang = payload.get("sglang")
        if role != "decode":
            sglang = payload.setdefault("sglang", {})
            assert isinstance(sglang, dict)
            sglang.setdefault("chunked_prefill_size", worker.scheduler.max_batched_tokens)
        if (
            isinstance(sglang, dict)
            and chunk is None
            and isinstance(fallback := sglang.get("chunked_prefill_size"), int)
        ):
            sglang["chunked_prefill_size"] = max(block_size, fallback // block_size * block_size)
    return payload


def _worker_model_control(engine, worker, name: str, saved: dict):
    """Resolve explicit role/engine controls before the named snapshot's identity."""
    value = getattr(worker.timing, name, None)
    if value is None:
        value = getattr(engine, name)
        if name == "enable_eplb" and name not in engine.model_fields_set and name in saved:
            return saved[name]
    return saved.get(name) if value is None else value


_SWA_PREFIX_ARCHITECTURES = frozenset({"DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"})


def _swa_prefix_tails(engine: EnginePredictionConfig, worker: WorkerPredictionConfig, role: str) -> int | None:
    """SGLang keeps a DeepSeek-V4 sequence's sliding-window KV only at its tail, so a prefix hit ends
    where a whole window is still cached. `auto` turns this on for a DeepSeek-V4 checkpoint that is
    a supported model or a local directory, with SGLang's default of four tails per running request."""
    configured = worker.kv_cache.swa_prefix_tails
    if configured is None:
        return None
    if engine.backend != "sglang":
        if configured == "auto":
            return None
        raise ValueError(f"workers.{role}.kv_cache.swa_prefix_tails is supported only for backend=sglang")
    if role == "decode" or not worker.kv_cache.prefix_caching:
        return None
    if configured != "auto":
        return configured
    # Supported or local models only: resolving any other model path would download it. Only the
    # raw architecture is read, so a model without a performance model keeps SWA reuse off.
    try:
        if os.path.isdir(engine.model):
            raw = _load_local_config(engine.model)
        elif engine.model in DefaultHFModels:
            # AISim distributes no model config. The run of a supported model downloads this one anyway;
            # without it here, a model's first run would replay without SWA reuse and every later run with it.
            raw = _load_available_hf_config(engine.model) or _download_hf_config(engine.model)
        else:
            return None
    except json.JSONDecodeError as error:
        # A config that is present but corrupt is invalid input, not a model without SWA reuse.
        raise ValueError(f"{engine.model} config is not valid JSON: {error}") from error
    except (OSError, ValueError, HuggingFaceDownloadError):
        # A missing or unreadable config is not a DeepSeek-V4 checkpoint `auto` can recognize.
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{engine.model} config must be a JSON object")
    architectures = raw.get("architectures") or []
    if not isinstance(architectures, list) or not all(isinstance(name, str) for name in architectures):
        raise ValueError(f"{engine.model} config architectures must be a list of strings")
    if not _SWA_PREFIX_ARCHITECTURES.intersection(architectures[:1]):
        return None
    return 4 * worker.scheduler.max_sequences


def _kv_geometry_controls(engine, worker) -> dict[str, str | None]:
    """Use the same authored/restored dtype and layout for every KV consumer."""
    from .sweeper.state_snapshot import saved_snapshot_config

    controls = worker.timing.estimator_config if worker.timing is not None else None
    saved = saved_snapshot_config(controls if controls is not None else engine.estimator_config)

    def control(name: str) -> str | None:
        value = _worker_model_control(engine, worker, name, saved)
        # Unknown is an exact restoration identity, not a physical KV dtype
        # or layout. Geometry may still derive those from checkpoint metadata.
        return None if value == "unknown" else value

    return {name: control(name) for name in ("attention_backend", "kvcache_quant_mode")}


def _snapshot_alias_version(engine: EnginePredictionConfig, worker: WorkerPredictionConfig, role: str) -> str | None:
    """Validate a known snapshot release without requiring local operation tables."""
    if worker.timing.type != "default":
        return None
    from .sweeper.state_snapshot import resolve_hardware_version_alias, resolve_snapshot_version, saved_snapshot_config

    timing = worker.timing
    controls = timing.estimator_config if timing.estimator_config is not None else engine.estimator_config
    saved = saved_snapshot_config(controls).get("backend_version")
    if saved in (None, UNKNOWN_IDENTITY):
        return None
    if engine.backend_version is not None:
        resolve_snapshot_version(
            engine.backend_version,
            saved,
            system=worker.hardware or engine.hardware,
            backend=engine.backend,
            roots=timing.systems_paths or engine.systems_paths,
            role=role,
        )
    # Release comparisons need a concrete version even when the request and
    # snapshot use different aliases. Only restoration takes the saved spelling.
    if saved in {"current", "previous", "next"}:
        return resolve_hardware_version_alias(
            saved,
            system=worker.hardware or engine.hardware,
            backend=engine.backend,
            roots=timing.systems_paths or engine.systems_paths,
            role=role,
        )
    return saved


def _worker_dataset_config(engine: EnginePredictionConfig, worker: WorkerPredictionConfig) -> dict[str, Any]:
    dataset_config = {
        "model": engine.model,
        "system": worker.hardware or engine.hardware,
        "backend": engine.backend,
        "backend_version": engine.backend_version,
        "estimation_mode": worker.timing.estimation_mode or engine.estimation_mode,
        "estimator_config": worker.timing.estimator_config
        if worker.timing.estimator_config is not None
        else engine.estimator_config,
    }
    # Dataset selection must honor the same shared-layer choice as construction.
    if engine.enable_shared_layer is not None:
        dataset_config["enable_shared_layer"] = engine.enable_shared_layer
    return dataset_config


def _needs_kv_geometry(engine, worker, role) -> bool:
    """Whether this worker consumes release-dependent automatic KV geometry."""
    return (
        worker.kv_cache.capacity.type != "fixed"
        or (
            worker.kv_cache.bytes_per_token == "auto"
            and (worker.kv_cache.host_offload is not None or worker.kv_cache.hicache is not None)
        )
        or (role == "prefill" and engine.kv_transfer is not None and engine.kv_transfer.bytes_per_token == "auto")
    )


def _kv_geometry_version(engine: EnginePredictionConfig, *, vision: VisionPredictionConfig | None = None) -> str | None:
    """Use the validated release for shared transfer and both workers' caches.

    Resolve timing sources before sizing. A fixed or unversioned peer cannot
    choose a different release. Keep the alias on the engine so ordinary
    estimators still resolve it independently and conflicts are rejected.
    """
    requested = engine.backend_version
    if requested is None:
        # Only an ordinary timing peer can supply the omitted release
        # for a fixed or polynomial worker. Keep standalone defaults lazy.
        if engine.mode != "disaggregated":
            return None
        workers = (engine.workers.prefill, engine.workers.decode)
        if not (
            any(worker.timing.type == "default" for worker in workers)
            and any(worker.timing.type in ("fixed", "polynomial") for worker in workers)
        ):
            return None
    elif requested not in {"current", "previous", "next"}:
        return requested
    versions = set()
    for role in ("aggregated", "prefill", "decode"):
        worker = getattr(engine.workers, role)
        if worker is not None and not is_afd_worker(worker):
            version = _snapshot_alias_version(engine, worker, role)
            if version is not None:
                versions.add(version)
    if len(versions) > 1:
        raise ValueError(
            f"estimator version alias resolves to different backend versions across roles: {sorted(versions)}"
        )
    if versions:
        return versions.pop()
    # A fitted identity with an unknown version defers to an ordinary
    # estimator. Only fall back to hardware policy if neither knows a release.
    from .sweeper.state_snapshot import resolve_hardware_version_alias, saved_snapshot_config

    fitted = {}
    memory_only_peer = False
    ordinary = []
    roles = ("aggregated",) if engine.mode == "aggregated" else ("prefill", "decode")
    for role in roles:
        worker = getattr(engine.workers, role)
        if worker is None or is_afd_worker(worker):
            continue
        if worker.timing.type != "default":
            memory_only_peer |= worker.timing.type in ("fixed", "polynomial")
            continue
        controls = worker.timing.estimator_config
        if saved_snapshot_config(controls if controls is not None else engine.estimator_config):
            fitted[role] = worker
        else:
            ordinary.append((role, worker))
    for ordinary_role, worker in ordinary:
        # Core tries each root independently. A combined policy lookup can
        # choose a release from a hardware-only root that timing skips.
        resolved = _ready_timing_config(
            _worker_timing_config(engine, worker, ordinary_role, vision=vision if ordinary_role != "decode" else None)
        )
        selected = resolved["backend_version"]
        if selected in {"current", "previous", "next"}:
            # A frozen forest can retain the request's alias. Resolve it on
            # that worker before a memory-only peer consumes the release.
            selected = resolve_hardware_version_alias(
                selected,
                system=worker.hardware or engine.hardware,
                backend=engine.backend,
                roots=resolved["systems_paths"] or worker.timing.systems_paths or engine.systems_paths,
                role=ordinary_role,
            )
        if selected not in (None, UNKNOWN_IDENTITY):
            versions.add(selected)
    if len(versions) > 1:
        raise ValueError(
            f"estimator version alias resolves to different backend versions across roles: {sorted(versions)}"
        )
    if versions:
        return versions.pop()
    if requested is None:
        return None
    geometry_roles = dict(fitted)
    if not fitted and memory_only_peer:
        # Fixed timing has no release identity. Resolve only workers whose
        # automatic cache geometry (or transfer payload) actually consumes it.
        geometry_roles = {
            role: getattr(engine.workers, role)
            for role in roles
            if getattr(engine.workers, role) is not None
            and _needs_kv_geometry(engine, getattr(engine.workers, role), role)
        }
    for role, worker in geometry_roles.items():
        if (
            role == "decode"
            and len(geometry_roles) == 1
            and engine.kv_transfer is not None
            and engine.kv_transfer.bytes_per_token == "auto"
            and worker.kv_cache.capacity.type == "fixed"
            and (
                worker.kv_cache.bytes_per_token != "auto"
                or (worker.kv_cache.host_offload is None and worker.kv_cache.hicache is None)
            )
        ):
            from aisim_core.sdk.perf_database import get_version_slots

            from .sweeper.forward_pass_estimator import resolve_systems_paths

            slots = get_version_slots(
                worker.hardware or engine.hardware,
                engine.backend,
                list(resolve_systems_paths(worker.timing.systems_paths or engine.systems_paths)),
                snapshot_backed=True,
                include_next=requested == "next",
            )
            if not slots or requested not in slots:
                # Decode needs no release for its fixed, fully sized cache.
                # Only the source's automatic P/D transfer consumes this slot.
                role, worker = "prefill", engine.workers.prefill
        versions.add(
            resolve_hardware_version_alias(
                requested,
                system=worker.hardware or engine.hardware,
                backend=engine.backend,
                roots=worker.timing.systems_paths or engine.systems_paths,
                role=role,
            )
        )
    if len(versions) > 1:
        raise ValueError(
            f"estimator version alias resolves to different backend versions across roles: {sorted(versions)}"
        )
    return versions.pop() if versions else requested


def _resolve_kv_bytes_per_token(
    engine: EnginePredictionConfig,
    worker: WorkerPredictionConfig,
    configured: int | str,
    *,
    role: str,
    geometry_version: Callable[[], str | None] | None = None,
) -> int:
    if configured != "auto":
        return configured
    paths = worker.timing.systems_paths or engine.systems_paths
    parallel = worker.parallelism
    sharded_moe = parallel.moe_tensor * parallel.moe_expert > 1
    return estimate_kv_bytes_per_token(
        engine.model,
        tp_size=parallel.tensor,
        pp_size=parallel.pipeline,
        moe_tp_size=parallel.moe_tensor if sharded_moe else None,
        moe_ep_size=parallel.moe_expert if sharded_moe else None,
        backend=engine.backend,
        backend_version=geometry_version() if geometry_version is not None else _kv_geometry_version(engine),
        attention_dp_size=parallel.attention_data,
        cp_size=_prefill_cp(parallel),
        dcp_size=_decode_cp(parallel),
        system=worker.hardware or engine.hardware,
        **({"systems_paths": paths} if engine.fpm_profile is None else {}),
        **(
            {
                "fpm_profile": engine.fpm_profile.model_dump(mode="json"),
                "worker_type": role,
            }
            if engine.fpm_profile is not None
            else {}
        ),
        **_kv_geometry_controls(engine, worker),
    )


def _traffic(
    config: CorePredictionConfig,
) -> tuple[dict[str, JSONValue], int | None]:
    traffic = config.traffic
    source = traffic.source
    load = traffic.load
    stop = traffic.stop
    workload: dict[str, JSONValue] = {
        "source_type": source.type,
        "load_type": load.type,
    }
    concurrency: int | None = None
    if isinstance(source, TraceSource):
        workload.update(
            trace_paths=list(source.paths),
            trace_path=source.paths[0],
            trace_format=source.format,
            trace_block_size=source.block_size,
        )
        if source.nested_timestamp_basis is not None:
            workload["weka_nested_timestamp_basis"] = source.nested_timestamp_basis
        if source.client is not None:
            workload["weka_client"] = source.client
        if source.chat_template is not None:
            workload["weka_chat_template"] = source.chat_template.model_dump(mode="json")
        if load.type == "concurrency":
            workload["replay_concurrency"] = load.concurrency
        else:
            workload["arrival_speedup_ratio"] = load.speedup or 1.0
            if load.agentic_lanes is not None:
                workload["agentic_lanes"] = load.agentic_lanes
            if load.agentic_snapshot is not None:
                workload["agentic_snapshot"] = load.agentic_snapshot.model_dump(mode="json")
            if load.agentic_warmup:
                workload["agentic_warmup"] = True
            if load.agentic_warmup_policy != "repeated_prefixes":
                workload["agentic_warmup_policy"] = load.agentic_warmup_policy
            if load.agentic_profile is not None:
                workload["agentic_profile"] = load.agentic_profile.model_dump(mode="json")
        if stop is not None and stop.max_virtual_time_seconds is not None:
            workload["max_sim_time_ms"] = 1_000.0 * stop.max_virtual_time_seconds
        return workload, None

    if isinstance(source, SyntheticSource):
        workload.update(
            isl=source.input_tokens, osl=source.output_tokens, cached_prefix_tokens=source.cached_prefix_tokens
        )
        if source.images is not None:
            workload["images"] = source.images.model_dump(mode="json")
        stop_count = stop.requests if stop is not None else None
        relative = stop.requests_per_load_unit if stop is not None else None
    else:
        assert isinstance(source, SyntheticSessionSource)
        workload.update(
            isl=source.new_input_tokens_per_turn,
            osl=source.output_tokens_per_turn,
            turns_per_session=source.session.turns,
            shared_prefix_ratio=source.session.shared_prefix_ratio,
            num_prefix_groups=source.session.prefix_groups,
            inter_turn_delay_ms=source.session.inter_turn_delay_ms,
        )
        stop_count = stop.sessions if stop is not None else None
        relative = stop.sessions_per_load_unit if stop is not None else None

    if load.type == "concurrency":
        concurrency = load.concurrency
        workload["concurrency"] = concurrency
        load_unit = float(concurrency or 0)
    elif load.type == "poisson":
        rate = load.requests_per_second or load.sessions_per_second
        workload["request_rate"] = rate
        workload["arrival_seed"] = load.seed if load.seed is not None else 42
        load_unit = float(rate or 0.0)
    elif load.type == "constant_rate":
        rate = load.requests_per_second or load.sessions_per_second
        workload["arrival_interval_ms"] = 1_000.0 / float(rate or 0.0)
        load_unit = float(rate or 0.0)
    else:
        # Candidate-relative materialization is shared with the Sweeper. A
        # concrete predict compiler retains the requested fraction so the
        # runner can derive the in-flight cap from concrete KV capacity.
        workload["kv_load_ratio"] = load.fraction
        load_unit = float(load.fraction or 0.0)
    if stop_count is not None:
        workload["request_count"] = stop_count
    else:
        assert relative is not None
        workload["num_request_ratio"] = relative
        if load.type != "kv_capacity_fraction":
            workload["request_count"] = max(1, round(relative * load_unit))
    return workload, concurrency
