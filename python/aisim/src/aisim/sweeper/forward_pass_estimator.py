# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve exact per-role Sweeper forward-pass estimator contracts."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from aisim_core.sdk import (
    ForwardPassPerfModelConfig,
    RustForwardPassPerfModel,
)
from aisim_core.sdk.rust_engine_step import UNKNOWN_IDENTITY

from ..config.engine import SPECULATION_ADAPTER
from ..estimator_readiness import unready_estimator_message
from .config import ENGINE_MODEL_CONTROL_FIELDS, SearchSpace
from .deploy import _role_hardware_sku
from .replay import ForwardPassEstimatorSpec


class ForwardPassEstimatorResolutionError(ValueError):
    """A configured forward-pass estimator identity cannot be resolved exactly."""


class _ResolvedEstimators(dict[str, ForwardPassEstimatorSpec]):
    """Timing identities plus the separately validated deployment release."""

    def __init__(self, estimators, deployment_version):
        super().__init__(estimators)
        self.deployment_version = deployment_version


def resolve_systems_paths(
    configured: list[str] | None,
    *,
    require_directories: bool = True,
    dataset_config: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Expand and validate request-scoped system roots without setting globals."""

    return tuple(
        resolve_estimator_preflight(configured, require_directories=require_directories, dataset_config=dataset_config)[
            "systems_paths"
        ]
    )


def resolve_estimator_preflight(
    configured: list[str] | None,
    *,
    require_directories: bool = True,
    dataset_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Keep the pin's resolved release beside its hardware roots for capacity sizing."""

    from aisim_core.sdk.rust_engine_step import (
        _carries_state_snapshot,
        _ensure_dataset,
        _resolve_forward_pass_systems_paths,
    )

    resolved = dict(dataset_config or {})
    from aisim_core.sdk.rust_engine_step import _packed_snapshot_systems_root

    if _carries_state_snapshot(resolved.get("estimator_config")) and (
        resolved.get("estimation_mode") in {"fpm_learned", "fpm_regression"}
        or _packed_snapshot_systems_root(resolved.get("estimator_config")) is not None
        or any(
            root.strip().lower() != "default" for root in request_systems_paths(configured, require_directories=False)
        )
    ):
        from aisim_core.data.systems import is_system_spec
        from aisim_core.sdk.perf_database import _read_system_spec_from_paths
        from aisim_core.sdk.rust_engine_step import _snapshot_hardware_systems_paths

        # Self-contained timing needs hardware, not an unrelated operation pin.
        # An unavailable hardware definition still needs the pin's normal
        # hardware-only loader; do not treat an arbitrary directory as evidence.
        # Keep omitted roots empty so packed hardware can win over ambient SDK
        # roots. Version-policy resolution consults ambient roots separately.
        hardware_roots = _snapshot_hardware_systems_paths({**resolved, "systems_paths": tuple(configured or ())})
        if is_system_spec(_read_system_spec_from_paths(tuple(hardware_roots), resolved.get("system"))):
            return {**resolved, "systems_paths": hardware_roots}
    if dataset_config is not None:
        from aisim_core.data.ensure import pin_from_environment

        pin = pin_from_environment()
        # Operation pins are complete before candidate topology enumeration.
        if pin is not None and "op-latency" in pin.categories:
            request = {**dataset_config, "systems_paths": request_systems_paths(configured)}
            if _carries_state_snapshot(request.get("estimator_config")):
                from aisim_core.data.ensure import ensure_data
                from aisim_core.sdk.rust_engine_step import _names_systems_paths

                ensured = (
                    None
                    if pin.saved_source and _names_systems_paths(request)
                    else ensure_data(
                        {**request, "estimation_mode": "fpm_learned", "fallback_policy": "deny"},
                        pin,
                        op_latency_only=True,
                    )
                )
            else:
                ensured = _ensure_dataset(request, pin, op_latency_only=True)
            if ensured is not None:
                configured = ensured.config["systems_paths"]
                resolved = ensured.config

    return {
        **resolved,
        "systems_paths": list(
            _resolve_forward_pass_systems_paths(tuple(configured or ()), require_directories=require_directories)
        ),
    }


def request_systems_paths(configured: list[str] | None, *, require_directories: bool = True) -> tuple[str, ...]:
    """Request roots, preserving unset roots and an explicit ``default`` until dataset selection.

    Unset roots and the literal ``default`` eventually expand to the same default root, but only the literal token is a
    choice that outranks the source saved by ``aisim init``. The token is resolved again when the native
    configuration is built, so keeping it in the request only keeps that choice visible.
    """

    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    entries = tuple(configured or ())
    if not any(isinstance(entry, str) and entry.strip().lower() == "default" for entry in entries):
        return tuple(
            _resolve_forward_pass_systems_paths(entries, require_directories=require_directories, resolve_default=False)
        )

    # Keep the token and normalize the other roots in place, never composing the default dataset: a pin selects its
    # data from these request roots first. Each custom root stays where it was written; resolving one alone would
    # read a default-root path as an expansion of unset roots and swap in AICONFIGURATOR_SYSTEMS_PATH.
    def normalize(entry: object) -> str:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("systems_paths entries must be nonempty strings")
        if entry.strip().lower() == "default":
            return "default"
        path = os.path.abspath(os.path.expanduser(entry))
        if require_directories and not os.path.isdir(path):
            raise ValueError(f"forward-pass systems path is not a directory: {path}")
        return path

    return tuple(dict.fromkeys(normalize(entry) for entry in entries))


def resolve_afd_backend_version(
    backend: str, requested: str | None, systems: tuple[tuple[str, tuple[str, ...]], ...]
) -> str:
    """Pin one version across the actual A/F and ordinary role data roots."""
    if requested is not None and requested not in {"current", "previous", "next"}:
        # Each pool's canonical constructor validates literal availability.
        return requested
    from aisim_core.sdk.perf_database import resolve_query_version

    from .kv_estimate import resolve_backend_version

    versions = {
        resolve_query_version(system, backend, requested, systems_paths=list(roots))
        if requested is not None
        else resolve_backend_version(system, backend, systems_paths=list(roots))
        for system, roots in systems
    }
    if len(versions) != 1:
        raise ForwardPassEstimatorResolutionError(
            "backend version alias or defaults resolve differently across AFD/P/D hardware; "
            "specify one common literal engine.backend_version"
        )
    return versions.pop()


_DEFAULT_BLOCK_SIZE = {"vllm": 64, "sglang": 1, "trtllm": 32}


def resolve_afd_estimator_roots(config: dict[str, Any]) -> None:
    """Expand explicit default tokens before native AFD construction."""
    from aisim_core.data.default_systems import default_systems_path

    roots = config.get("systems_paths")
    if any(isinstance(root, str) and root.strip().lower() == "default" for root in roots or ()):
        # Native AFD consumes roots verbatim. Preserve their order and explicit
        # default choice even when an environment root is also configured.
        config["systems_paths"] = list(
            dict.fromkeys(
                default_systems_path() if root == "default" else root for root in request_systems_paths(roots)
            )
        )


def resolve_afd_pool_version(model, backend, requested, hardware, topology, metadata, *, cache=None):
    """Resolve the original alias through each pool's canonical constructor.

    Match the native AFD pool requests, including their partition and TP/EP
    widths: the first catalog root need not be a constructible pool root.
    """
    import aisim_core

    def pool_diagnostics(payload):
        # Native AFD pools use their supplied roots directly, without the
        # Python SDK's dataset-pin staging. Match the replay constructor.
        perf = RustForwardPassPerfModel(aisim_core.RustForwardPassPerfModel.best_available(payload))
        try:
            diagnostics = perf.diagnostics()
        finally:
            perf.close()
        if diagnostics["provenance"]["selected_estimation_mode"] != "op_level" or diagnostics["readiness"] != "ready":
            raise ForwardPassEstimatorResolutionError("AFD requires ready op-level pool estimators")
        return diagnostics

    versions = set()
    f_width = topology["n_f_nodes"] * topology.get("f_gpus_per_node", topology["gpus_per_node"])
    for pool, width, ep in (("a", topology["a_tp_size"], 1), ("f", f_width, topology["f_moe_ep_size"])):
        config = {
            "model": model,
            "system": topology.get(f"{pool}_system") or hardware,
            "backend": backend,
            "backend_version": requested,
            "worker_type": "aggregated",
            "tp": width,
            "moe_tp_size": width // ep,
            "moe_ep_size": ep,
            "afd_pool_role": pool,
            "afd_routing_location": topology["routing_location"],
            "nextn": metadata.get("nextn") or 0,
            **metadata.get("quant", {}),
            **metadata.get("estimator", {}),
            **{name: metadata[name] for name in ("attention_backend", "moe_kernel_source") if metadata.get(name)},
        }
        # Match the native replay wire contract, including string transfer
        # policies. The SDK JSON helper may substitute an environment root
        # for an explicit composed-default path; AFD replay uses these roots
        # verbatim, so both probes must do the same.
        if isinstance(config.get("transfer_policy"), str):
            config["transfer_policy"] = [config["transfer_policy"]]
        resolve_afd_estimator_roots(config)
        key = json.dumps(config, sort_keys=True)
        if cache is not None and key in cache:
            versions.add(cache[key])
            continue
        payload = key
        diagnostics = pool_diagnostics(payload)
        version = diagnostics["provenance"]["config"]["backend_version"]
        # Replay receives the literal version and the original ordered roots.
        # An earlier root can support that literal while advertising a
        # different alias. Validate the actual replay selection before caching.
        replay_config = json.loads(payload)
        # A single effective root cannot switch; avoid reconstructing those
        # pools. Multi-root checks run once per cached pool configuration.
        if requested != version and len(request_systems_paths(replay_config.get("systems_paths"))) != 1:
            literal = pool_diagnostics(json.dumps({**replay_config, "backend_version": version}))
            selected_root = diagnostics["provenance"]["selected_systems_root"]
            replay_root = literal["provenance"]["selected_systems_root"]
            if selected_root != replay_root:
                raise ForwardPassEstimatorResolutionError(
                    f"AFD {pool} pool alias {requested!r} selects root {selected_root!r}, but literal "
                    f"{version!r} replay selects root {replay_root!r}; specify the intended systems_paths root"
                )
        if cache is not None:
            cache[key] = version
        versions.add(version)
    if len(versions) != 1:
        raise ForwardPassEstimatorResolutionError("backend versions resolve differently across AFD pools")
    return versions.pop()


def _role_prefix(role: str) -> str:
    return "" if role == "agg" else f"{role}_"


def resolve_estimator_policy_alias(config: dict[str, Any], role: str) -> None:
    """Resolve a self-contained estimator's version without requiring operation data."""
    alias = config.get("backend_version")
    if alias not in {"current", "previous", "next"}:
        return
    from aisim_core.sdk.perf_database import get_version_slots

    system, backend = config["system"], config["backend"]
    from aisim_core.sdk.rust_engine_step import _carries_state_snapshot, _ensure_dataset

    if config.get("estimation_mode") == "fpm_learned" and not _carries_state_snapshot(config.get("estimator_config")):
        # An explicit operation pin governs ordinary learned companions even
        # with named hardware roots. Snapshots retain their own role policy.
        ensured = _ensure_dataset(config, None, op_latency_only=True)
        if ensured is not None and ensured.config.get("backend_version") not in {None, "current", "previous", "next"}:
            config["backend_version"] = ensured.config["backend_version"]
            return
    if not config.get("systems_paths"):
        from aisim_core.data.ensure import pin_from_environment, pinned_backend_version

        pin = pin_from_environment()
        # Match _ensure_dataset: standalone fitted timing does not opt into
        # the operation source saved by init, including during capacity sizing.
        skip_saved = (
            pin is not None
            and pin.saved_source
            and config.get("estimation_mode") in {"fpm_learned", "fpm_regression"}
            and not _carries_state_snapshot(config.get("estimator_config"))
        )
        pinned = None if skip_saved else pinned_backend_version(system, backend, alias)
        if pinned is not None:
            config["backend_version"] = pinned
            return
    from aisim_core.data.default_systems import default_backend_version

    roots = config.get("systems_paths") or request_systems_paths(None)
    if (
        not roots
        and config.get("estimation_mode") == "fpm_learned"
        and not _carries_state_snapshot(config.get("estimator_config"))
    ):
        from aisim_core.data.default_systems import resolved_default_systems_path
        from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

        # Reuse a composed policy without re-reading its raw dataset catalog.
        cached = resolved_default_systems_path()
        if cached is None and any(
            os.environ.get(name) for name in ("AISIM_OP_LATENCY_LOCAL", "AISIM_OP_LATENCY_DATASET")
        ):
            # An explicit default-dataset source still owns release policy;
            # only a cold, unpinned artifact uses the packaged policy.
            config["backend_version"] = default_backend_version(system, backend, alias)
            return
        roots = [cached or os.fspath(PACKAGED_SYSTEMS_DIR)]
    if not roots or [root.strip().lower() for root in roots] == ["default"]:
        # Match SDK discovery's effective fleet even before it initializes
        # its roots. Only policy/catalog inputs are needed for fitted timings.
        config["backend_version"] = default_backend_version(system, backend, alias)
        return
    # Choose the first policy document, as the SDK does for ordinary root
    # lists. A default token reads only verified catalog/policy inputs.
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    lookup_roots = [
        os.fspath(PACKAGED_SYSTEMS_DIR)
        if root.strip().lower() == "default"
        else os.path.abspath(os.path.expanduser(root))
        for root in roots
    ]
    if alias == "next" and any(root.strip().lower() == "default" for root in roots):
        from aisim_core.sdk.perf_database import _load_query_slots_doc

        policy = None
        for root in roots:
            if root.strip().lower() == "default":
                break
            if os.path.isfile(os.path.join(os.path.expanduser(root), "query_versions.yaml")):
                policy = _load_query_slots_doc((os.path.abspath(os.path.expanduser(root)),))
                if policy is None:
                    raise ValueError(f"cannot resolve engine.backend_version={alias!r} for the {role} role on {system}")
                break
        config["backend_version"] = default_backend_version(
            system,
            backend,
            alias,
            policy=policy,
            extra_roots=tuple(
                os.path.abspath(os.path.expanduser(root)) for root in roots if root.strip().lower() != "default"
            ),
        )
        return
    for root in roots:
        if root.strip().lower() == "default":
            config["backend_version"] = default_backend_version(system, backend, alias)
            return
        if os.path.isfile(os.path.join(os.path.expanduser(root), "query_versions.yaml")):
            break
    slots = get_version_slots(system, backend, lookup_roots, snapshot_backed=True) or {}
    if alias not in slots:
        raise ValueError(f"cannot resolve engine.backend_version={alias!r} for the {role} role on {system}")
    config["backend_version"] = slots[alias]


def require_agreed_backend_versions(versions: dict[str, str]) -> None:
    """Check concrete versions across roles, ignoring an unknown fitted identity."""
    known = {role: version for role, version in versions.items() if version != UNKNOWN_IDENTITY}
    if len(set(known.values())) > 1:
        raise ForwardPassEstimatorResolutionError(f"inconsistent backend versions across roles: {known}")


def require_agreed_estimator_versions(
    configs: dict[str, dict[str, Any]], *, hardware_by_role: dict[str, str] | None = None
) -> str | None:
    """Compare deployment releases without changing immutable fitted identities."""
    known = {role: config for role, config in configs.items() if config["backend_version"] != UNKNOWN_IDENTITY}
    from aisim_core.sdk.rust_engine_step import _carries_state_snapshot, _names_systems_paths

    if len(configs) < 2 and not any(
        _carries_state_snapshot(config.get("estimator_config")) for config in known.values()
    ):
        # Standalone fitted estimators need no additional data or policy.
        return next((config["backend_version"] for config in known.values()), None)

    systems = {
        hardware_by_role.get(role, UNKNOWN_IDENTITY)
        if config.get("system", UNKNOWN_IDENTITY) == UNKNOWN_IDENTITY and hardware_by_role is not None
        else config.get("system", UNKNOWN_IDENTITY)
        for role, config in known.items()
    }
    if (
        len(systems) == 1
        and UNKNOWN_IDENTITY not in systems
        and len({config["backend_version"] for config in known.values()}) == 1
        and all(
            config.get("estimation_mode") == "fpm_learned"
            and not config.get("systems_paths")
            and not _names_systems_paths(config)
            and not _carries_state_snapshot(config.get("estimator_config"))
            for config in configs.values()
        )
    ):
        # The same rootless system has one policy, so its shared authored alias
        # needs no lookup. Different systems must compare concrete releases.
        return next(iter(known.values()))["backend_version"]
    versions = {}
    for role, config in known.items():
        config = dict(config)
        if config.get("estimation_mode") in {"fpm_learned", "fpm_regression"}:
            if config.get("system") == UNKNOWN_IDENTITY and hardware_by_role is not None:
                config["system"] = hardware_by_role[role]
            resolve_estimator_policy_alias(config, role)
        versions[role] = config["backend_version"]
    require_agreed_backend_versions(versions)
    return next(iter(versions.values()), None)


def prepare_snapshot_companion(config: dict[str, Any], role: str) -> dict[str, Any]:
    """Resolve a companion's release while retaining its immutable identity spelling."""
    if config.get("estimation_mode") != "fpm_learned":
        return config
    from aisim_core.sdk.rust_engine_step import _carries_state_snapshot, _ensure_dataset, _learned_bound_backend_version

    if _carries_state_snapshot(config.get("estimator_config")):
        return config
    authored = config["backend_version"]
    # Read only the binding's spelling. Core still validates the whole artifact,
    # including its normalized source digest and every other identity field.
    bound = _learned_bound_backend_version(config)
    aliases = {"current", "previous", "next"}
    if authored not in aliases and bound not in aliases:
        return config
    ensured = _ensure_dataset(config, None)
    config = dict(ensured.config if ensured is not None else config)
    resolve_estimator_policy_alias(config, role)
    if bound == authored:
        config["backend_version"] = authored
    elif bound in aliases:
        policy = {**config, "backend_version": bound}
        resolve_estimator_policy_alias(policy, role)
        if policy["backend_version"] != config["backend_version"]:
            raise ForwardPassEstimatorResolutionError(
                f"{role} learned companion binding {bound!r} resolves to {policy['backend_version']!r}, "
                f"not requested release {config['backend_version']!r}"
            )
        config["backend_version"] = bound
    return config


class ForwardPassEstimatorResolver:
    """Resolve and cache Core-owned estimator identities for concrete roles.

    The search-space request alone is not an estimator identity: whole-forward
    FPM cells include topology and backend block size. ``resolve_candidate`` is
    called after a suggestion has been unrolled but before its ``ReplaySpec``
    reaches a runner. Every exact role request crosses the canonical Core
    constructor, and the returned config/provenance is carried unchanged.
    """

    def __init__(self, search_space: SearchSpace) -> None:
        self._search_space = search_space
        self._resolved: dict[str, ForwardPassEstimatorSpec] = {}
        self._afd_versions: dict[tuple | str, str] = {}

    def resolve_shape(self, backend, role, shape, block_size=None) -> ForwardPassEstimatorSpec:
        """Select the canonical role inputs before topology capacity pruning."""
        prefix = _role_prefix(role)
        sample = {
            "backend": backend,
            "hardware_sku": self._search_space.hardware_sku_for(role),
            f"{prefix}tp": shape.tp,
            f"{prefix}pp": shape.pp,
            f"{prefix}attention_dp": shape.dp,
            f"{prefix}moe_tp": shape.moe_tp,
            f"{prefix}moe_ep": shape.moe_ep,
            f"{role}_block_size": block_size,
            f"{role}_fpm_parquet_path": getattr(self._search_space, f"{role}_fpm_parquet_path"),
        }
        return self._resolve(self._request(sample, role), role)

    def resolve_afd_version(self, sample: dict[str, Any], resolved: dict[str, ForwardPassEstimatorSpec]) -> str:
        """Resolve pool aliases once per hardware/root identity, before replay."""
        space = self._search_space
        backend = sample["backend"]
        requested = space.snapshot_version_alias or space.requested_backend_version(backend)
        if space.snapshot_version_alias is not None or any(
            space.state_snapshot_role(role) is not None for role in resolved
        ):
            from ..afd_config import afd_worker_timing

            configs = {role: spec.config for role, spec in resolved.items()}
            if space.snapshot_version_alias is not None:
                configs["snapshot"] = {"backend_version": space.requested_backend_version(backend)}
            for role, topology in sample["afd_roles"].items():
                settings = sample.get("afd_worker_settings", {}).get(role, {})
                metadata = {
                    "nextn": sample.get("aic_nextn") or 0,
                    **{name: sample[name] for name in ("attention_backend", "moe_kernel_source") if sample.get(name)},
                }
                metadata.update(
                    afd_worker_timing(settings, quant=sample.get("quant", {}), estimator=sample.get("estimator", {}))
                )
                # The sampler carries effective global estimator settings.
                if space.systems_paths is not None:
                    metadata["estimator"].setdefault("systems_paths", space.systems_paths)
                configs[role] = {
                    "backend_version": resolve_afd_pool_version(
                        space.model_name,
                        backend,
                        requested,
                        sample["hardware_sku"],
                        topology,
                        metadata,
                        cache=self._afd_versions,
                    )
                }
            try:
                version = require_agreed_estimator_versions(
                    configs, hardware_by_role={role: _role_hardware_sku(sample, role) for role in resolved}
                )
            except ForwardPassEstimatorResolutionError as exc:
                raise ForwardPassEstimatorResolutionError(
                    "backend versions resolve differently across AFD/snapshot roles"
                ) from exc
            return version
        systems = set()
        roles = ("aggregated",) if sample["deployment_mode"] == "agg" else ("prefill", "decode")
        for role in roles:
            if role in sample["afd_roles"]:
                topology = sample["afd_roles"][role]
                settings = sample.get("afd_worker_settings", {}).get(role, {})
                roots = resolve_systems_paths(
                    (settings.get("timing") or {}).get("systems_paths") or space.systems_paths
                )
                systems.update(
                    (topology.get(name) or sample["hardware_sku"], roots) for name in ("a_system", "f_system")
                )
            else:
                legacy = "agg" if role == "aggregated" else role
                systems.add(
                    (_role_hardware_sku(sample, legacy), resolve_systems_paths(space.systems_paths_for(legacy)))
                )
        key = (backend, requested, tuple(sorted(systems)))
        if key not in self._afd_versions:
            self._afd_versions[key] = resolve_afd_backend_version(backend, requested, key[2])
        version = self._afd_versions[key]
        if any(spec.backend_version != version for spec in resolved.values()):
            raise ForwardPassEstimatorResolutionError(
                "Core resolved inconsistent backend versions across AFD/P/D roles"
            )
        return version

    def _request(self, sample: dict[str, Any], role: str) -> ForwardPassPerfModelConfig:
        backend = str(sample["backend"])
        prefix = _role_prefix(role)
        moe_tp = int(sample[f"{prefix}moe_tp"])
        moe_ep = int(sample[f"{prefix}moe_ep"])
        # Context-parallel knobs are optional columns (the compiler spells them
        # out only when != 1); keep 1 out of the identity so pre-CP candidates
        # resolve to the same estimator as before.
        cp_size = int(sample.get(f"{prefix}cp") or 1)
        block_size = sample[f"{role}_block_size"]
        if block_size is None:
            block_size = _DEFAULT_BLOCK_SIZE[backend]
        transfer_policy: Any = self._search_space.transfer_policy
        if isinstance(transfer_policy, list):
            transfer_policy = tuple(transfer_policy)
        controls = self._search_space.role_estimator_controls.get(role, {})
        nextn = sample.get("aic_nextn")
        if nextn is None:
            nextn = self._search_space.aic_nextn
        estimator_config = deepcopy(controls.get("estimator_config", self._search_space.estimator_config))
        path = sample.get(f"{role}_fpm_parquet_path")
        if path is not None:
            interpolation = estimator_config.setdefault("fpm_interpolation", {})
            if interpolation.get("fpm_parquet_path", path) != path:
                raise ValueError("conflicting fpm_parquet_path and estimator_config.fpm_interpolation.fpm_parquet_path")
            interpolation["fpm_parquet_path"] = path
        # A snapshot pins every estimator control; the candidate supplies the
        # engine identity, which restoration compares with the saved one.
        snapshot = self._search_space.state_snapshot_role(role)
        pinned = snapshot.estimator_controls() if snapshot is not None else {}
        if snapshot is not None:
            controls, estimator_config = pinned, pinned["estimator_config"]
        fields = dict(
            model=self._search_space.model_name,
            fpm_profile=self._search_space.fpm_profile,
            system=_role_hardware_sku(sample, role),
            backend=backend,
            worker_type="aggregated" if role == "agg" else role,
            backend_version=(
                snapshot.identity["backend_version"]
                if snapshot is not None
                else self._search_space.snapshot_version_alias or self._search_space.requested_backend_version(backend)
            ),
            tp=int(sample[f"{prefix}tp"]),
            pp=int(sample[f"{prefix}pp"]),
            attention_dp=int(sample[f"{prefix}attention_dp"]),
            dcp=sample.get(f"{prefix}dcp"),
            moe_tp_size=moe_tp if moe_tp * moe_ep > 1 else None,
            moe_ep_size=moe_ep if moe_tp * moe_ep > 1 else None,
            cp_size=cp_size if cp_size != 1 else None,
            nextn=int(nextn or 0),
            **{name: getattr(self._search_space, name) for name in ENGINE_MODEL_CONTROL_FIELDS},
            speculation=SPECULATION_ADAPTER.validate_python(sample["speculation"]).cost_config()
            if sample.get("speculation") is not None
            else None,
            kv_block_size=int(block_size),
            estimation_mode=controls.get("estimation_mode", self._search_space.estimation_mode),
            database_mode=controls.get("database_mode", self._search_space.database_mode),
            transfer_policy=controls.get("transfer_policy", transfer_policy),
            systems_paths=(
                tuple(self._search_space.systems_paths_for(role) or ())
                if snapshot is not None
                else request_systems_paths(self._search_space.systems_paths_for(role))
            ),
            fallback_policy=controls.get("fallback_policy", self._search_space.fallback_policy),
            estimator_config=estimator_config,
            # A language worker hosting the vision tower prices encoder calls too.
            encoder_parallel=(sample.get(f"{role}_vision") or {}).get("encoder_parallel"),
            **{
                name: pinned[name]
                for name in ("decoder_replay", "enable_shared_layer", "strict_provenance", "fpm_fmha_quant_mode")
                if name in pinned
            },
        )
        if snapshot is not None:
            fields.update(snapshot.saved_spellings(fields))
        return ForwardPassPerfModelConfig(**fields)

    def _resolve(
        self,
        request: ForwardPassPerfModelConfig,
        role: str,
        *,
        warm_decode: bool = False,
        max_model_len: int | None = None,
    ) -> ForwardPassEstimatorSpec:
        # Bind an external file before caching so identical relative spellings
        # from different working directories cannot reuse another pair.
        interpolation = request.estimator_config.get("fpm_interpolation", {})
        path = interpolation.get("fpm_parquet_path")
        if isinstance(path, str) and path and not Path(path).is_absolute():
            estimator_config = deepcopy(request.estimator_config)
            estimator_config["fpm_interpolation"]["fpm_parquet_path"] = str(Path(path).absolute())
            request = replace(request, estimator_config=estimator_config)
        model: RustForwardPassPerfModel | None = None
        try:
            request_payload = RustForwardPassPerfModel.normalize_config(request)
            if request_payload.get("fpm_profile") is not None:
                from aisim_core.sdk.fpm_profile import _require_forward_pass_profile_memory

                _require_forward_pass_profile_memory(request_payload)
            cache_key = json.dumps((request_payload, warm_decode, max_model_len), sort_keys=True)
            cached = self._resolved.get(cache_key)
            if cached is not None:
                return deepcopy(cached)
            construction = request
            if self._search_space.snapshot_version_alias is not None or any(
                self._search_space.state_snapshot_role(other) is not None for other in ("agg", "prefill", "decode")
            ):
                construction = prepare_snapshot_companion(
                    {**request_payload, "systems_paths": list(request.systems_paths)}, role
                )
            model = RustForwardPassPerfModel.best_available(construction)
            diagnostics = model.diagnostics()
            provenance = diagnostics.get("provenance")
            hardware_facts = None
            if (
                diagnostics.get("readiness") == "ready"
                and isinstance(provenance, dict)
                and provenance.get("selected_systems_root")
            ):
                # Read the selected engine's owned hardware before closing it.
                # Python's hardware cache can predate native model construction.
                hardware_facts = {"sm_version": model.gpu_sm_version()}
            if (
                warm_decode
                and request_payload.get("fpm_profile") is not None
                and diagnostics.get("readiness") == "ready"
            ):
                model.validate_warm_decode_timing(
                    max_model_len=max_model_len or request_payload["fpm_profile"]["context_length"]
                )
        except Exception as exc:
            raise ForwardPassEstimatorResolutionError(
                "Core cannot construct the exact forward-pass estimator for "
                f"role={role}, model={request.model}, system={request.system}, "
                f"backend={request.backend}, tp={request.tp}, pp={request.pp}, "
                f"attention_dp={request.attention_dp}, moe_tp={request.moe_tp_size}, "
                f"moe_ep={request.moe_ep_size}, kv_block_size={request.kv_block_size}: {exc}"
            ) from exc
        finally:
            if model is not None:
                model.close()

        if not isinstance(provenance, dict) or not isinstance(provenance.get("config"), dict):
            raise ForwardPassEstimatorResolutionError(
                f"Core returned no resolved provenance for {request.system}/{request.backend}/{role}"
            )
        resolved_config = dict(provenance["config"])
        if diagnostics.get("readiness") != "ready":
            raise ForwardPassEstimatorResolutionError(
                f"estimator for {role} is not ready: {unready_estimator_message(diagnostics)}"
            )
        if not resolved_config.get("backend_version"):
            raise ForwardPassEstimatorResolutionError(
                f"Core did not resolve an exact backend version for {request.system}/{request.backend}/{role}"
            )
        selected_root = provenance.get("selected_systems_root")
        if selected_root and resolved_config.get("systems_paths") != [str(selected_root)]:
            raise ForwardPassEstimatorResolutionError(
                "Core provenance must pin its selected systems root in the resolved config: "
                f"config={resolved_config.get('systems_paths')!r}, selected={selected_root!r}"
            )
        if request.estimator_config.get("state_snapshot"):
            # Native restore drops policy-only tokens. Agreement and replay
            # still need the authored policy, including its root precedence.
            resolved_config["systems_paths"] = list(request.systems_paths)
        for field in (
            "model",
            "fpm_profile",
            "system",
            "backend",
            "tp",
            "pp",
            "attention_dp",
            "dcp",
            "moe_tp_size",
            "moe_ep_size",
            "nextn",
            "speculation",
            "kv_block_size",
            "worker_type",
            *ENGINE_MODEL_CONTROL_FIELDS,
        ):
            if resolved_config.get(field) != request_payload.get(field):
                raise ForwardPassEstimatorResolutionError(
                    f"Core changed exact candidate field {field!r}: "
                    f"requested={request_payload.get(field)!r}, resolved={resolved_config.get(field)!r}"
                )
        spec = ForwardPassEstimatorSpec(
            config=resolved_config,
            options=None,
            diagnostics=diagnostics,
            hardware_facts=hardware_facts,
        )
        self._resolved[cache_key] = deepcopy(spec)
        return spec

    def resolve_candidate(self, sample: dict[str, Any]) -> dict[str, ForwardPassEstimatorSpec]:
        """Resolve every concrete engine role before replay trial execution."""

        mode = sample["deployment_mode"]
        if mode not in {"agg", "disagg"} or self._search_space.encoder is not None:
            return {}
        roles = ("agg",) if mode == "agg" else ("prefill", "decode")
        roles = tuple(
            role for role in roles if ("aggregated" if role == "agg" else role) not in sample.get("afd_roles", {})
        )
        resolved = {
            role: self._resolve(
                self._request(sample, role),
                role,
                warm_decode=role == "decode" and bool(sample.get("decode_enable_prefix_caching")),
                max_model_len=sample.get("decode_context_length") or sample.get("context_length")
                if role == "decode"
                else None,
            )
            for role in roles
            if sample.get(f"{role}_timing_model") is None
        }
        # A regression or learned role may not know its version; the others agree.
        configs = {role: spec.config for role, spec in resolved.items()}
        if self._search_space.snapshot_version_alias is not None:
            # A snapshot in another searched deployment mode still pins the
            # shared engine identity used by enumeration and memory sizing.
            configs["snapshot"] = {
                "backend_version": self._search_space.requested_backend_version(str(sample["backend"]))
            }
        deployment_version = require_agreed_estimator_versions(
            configs, hardware_by_role={role: _role_hardware_sku(sample, role) for role in resolved}
        )
        return _ResolvedEstimators(resolved, deployment_version)
