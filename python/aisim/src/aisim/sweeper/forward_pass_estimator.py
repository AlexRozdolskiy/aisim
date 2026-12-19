# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve exact per-role Sweeper forward-pass estimator contracts."""

from __future__ import annotations

import hashlib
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
from aisim_core.sdk.perf_database import _provisional_next
from aisim_core.sdk.rust_engine_step import UNKNOWN_IDENTITY

from ..config.engine import SPECULATION_ADAPTER
from ..estimator_readiness import unready_estimator_message
from .config import ENGINE_MODEL_CONTROL_FIELDS, SearchSpace
from .deploy import _role_hardware_sku
from .replay import ForwardPassEstimatorSpec


class ForwardPassEstimatorResolutionError(ValueError):
    """A configured forward-pass estimator identity cannot be resolved exactly."""


class UnreadyAFDPool(ForwardPassEstimatorResolutionError):
    """The selected AFD topology has no usable, release-compatible pair of estimators."""


def resolve_systems_paths(
    configured: list[str] | None,
    *,
    require_directories: bool = True,
    dataset_config: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Expand and validate request-scoped system roots without setting globals."""

    from aisim_core.sdk.rust_engine_step import _ensure_dataset, _resolve_forward_pass_systems_paths

    if dataset_config is not None:
        from aisim_core.data.ensure import pin_from_environment

        pin = pin_from_environment()
        # Hardware/version/capacity preflight precedes topology enumeration. An operation-data pin is already
        # fully specified at that point; FPM pins need the complete candidate identity at best_available().
        if pin is not None and pin.categories == ("op-latency",):
            ensured = _ensure_dataset({**dataset_config, "systems_paths": request_systems_paths(configured)}, pin)
            if ensured is not None:
                configured = ensured.config["systems_paths"]

    return tuple(_resolve_forward_pass_systems_paths(tuple(configured or ()), require_directories=require_directories))


def policy_systems_paths(configured: list[str] | None, alias: str) -> tuple[str, ...]:
    """Read authored slots without fetching operation data for a rootless snapshot."""
    if not configured and alias in ("current", "previous"):
        from aisim_core.data.default_systems import configured_policy_systems_path, resolved_default_systems_path
        from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
        from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

        roots = _resolve_forward_pass_systems_paths((), resolve_default=False)
        if roots:
            return tuple(roots)
        composed = resolved_default_systems_path()
        if composed is not None:
            return (composed,)
        policy = configured_policy_systems_path()
        if policy is not None:
            return (policy, str(PACKAGED_SYSTEMS_DIR))
        return (resolved_default_systems_path() or str(PACKAGED_SYSTEMS_DIR),)
    # Explicit roots keep their precedence. Fleet-wide next needs measurements.
    return resolve_systems_paths(configured)


def request_systems_paths(configured: list[str] | None, *, require_directories: bool = True) -> tuple[str, ...]:
    """Request roots, preserving unset roots and an explicit ``default`` until dataset selection.

    Unset roots and the literal ``default`` eventually expand to the same default root, but only the literal token is a
    choice that outranks the source saved by ``aisim init``. The token is resolved again when the native
    configuration is built, so keeping it in the request only keeps that choice visible.
    """

    from aisim_core.sdk.rust_engine_step import _names_systems_paths, _resolve_forward_pass_systems_paths

    entries = tuple(configured or ())
    if not entries and not _names_systems_paths({}):
        # SDK default setup is still an omitted choice. Preserve it until the
        # saved source has had the same chance to answer as in best_available.
        return ()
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


AliasPolicyRevision = tuple[tuple[tuple[str, tuple[int, ...]] | None, ...], int]


def alias_policy_revision(version: str | None, roots: list[str] | tuple[str, ...]) -> AliasPolicyRevision | None:
    """Bind cached selection and literal admission to each root's policy."""
    from aisim_core.sdk.perf_database import _SYSTEMS_CACHE_GENERATION, VersionPolicyError, _version_policy_revision

    # Core tries roots individually, each with its own policy. A higher root
    # may have hardware but no tables, so every candidate policy matters.
    def revision(root: str) -> tuple[str, tuple[int, ...]] | None:
        try:
            return _version_policy_revision([root])
        except VersionPolicyError:
            # Native selection reports a broken policy only if it reaches this
            # root. An empty stamp differs from both a missing and a valid file.
            return root, ()

    return tuple(revision(root) for root in roots), _SYSTEMS_CACHE_GENERATION


def replay_memory_controls(config: dict[str, Any], worker_type: str) -> dict[str, Any]:
    """Normalize model controls without choosing a measurement source.

    Rust accepts filesystem paths only. Leave symbolic roots such as
    "default" for dataset selection and validation in _candidate_request.
    """
    controls = {k: v for k, v in config.items() if k not in ("systems_path", "systems_paths")}
    return RustForwardPassPerfModel.normalize_replay_config(controls, worker_type)


def hardware_revision(hardware: str, roots: tuple[str, ...]) -> tuple[bytes | None, ...] | None:
    """Invalidate cached estimates and root selections after in-place or atomic hardware YAML edits."""
    revisions = []
    for root in roots:
        try:
            data = (Path(root) / f"{hardware}.yaml").read_bytes()
            revisions.append(hashlib.sha256(data).digest())
        except FileNotFoundError:
            revisions.append(None)
        except OSError:
            # An unused fallback need not be readable. Disable reuse and let
            # Core diagnose it only if selection reaches this root.
            return None
    return tuple(revisions)


def _dataset_revision(request: ForwardPassPerfModelConfig) -> tuple | None:
    """Identify the pin applied by best_available after request normalization."""
    from aisim_core.data.ensure import pin_from_environment
    from aisim_core.data.fetch import _FULL_SHA, DATASET_INDEX_PATH
    from aisim_core.sdk.rust_engine_step import _FPM_ESTIMATION_MODES, _names_systems_paths

    if (request.estimator_config or {}).get("state_snapshot") is not None:
        return ()  # The snapshot restores its own inputs.
    pin = pin_from_environment()
    if pin is None or (
        pin.saved_source and (request.estimation_mode in _FPM_ESTIMATION_MODES or _names_systems_paths(request))
    ):
        return ()
    if pin.local_root is None:
        # A branch or tag is not a commit. Let Core resolve it on each call.
        return (pin,) if _FULL_SHA.fullmatch(pin.revision or "") else None
    # The dataset index records the category digests, including the version policy.
    # Read only this small file, including when a root is republished in place.
    try:
        root = pin.local_root.resolve()
        index = (root / DATASET_INDEX_PATH).read_bytes()
    except OSError:
        return None  # Preserve the dataset loader's own diagnostics.
    return pin, root, hashlib.sha256(index).digest()


def _cacheable_pool_hardware(pool_requests):
    revisions = tuple(
        hardware_revision(request.system, resolve_systems_paths(request.systems_paths)) for request in pool_requests
    )
    return None if None in revisions else revisions


def _pool_hardware_snapshot(pool_requests):
    # An unreadable fallback disables caching, but must not mask changes to
    # readable YAMLs between the attention and FFN probes. Each root gets
    # its own stamp (None for unreadable, (None,) for absent).
    return tuple(
        (request.system, root, hardware_revision(request.system, (root,)))
        for request in pool_requests
        for root in resolve_systems_paths(request.systems_paths)
    )


def _pool_dataset_revisions(pool_requests):
    revisions = tuple(_dataset_revision(request) for request in pool_requests)
    return None if None in revisions else revisions


def preserves_afd_selection(pair, expected_roots, version, ordered):
    for request, expected in zip(pair, expected_roots, strict=True):
        model = RustForwardPassPerfModel.best_available(
            replace(request, backend_version=version, systems_paths=ordered)
        )
        try:
            diagnostics = model.diagnostics()
            if diagnostics["readiness"] != "ready":
                return False
            selected = tuple(diagnostics["provenance"]["config"]["systems_paths"])
        finally:
            model.close()
        if selected != expected:
            return False
    return True


def _afd_policy_revisions(requested, systems, pool_requests):
    return tuple(alias_policy_revision(requested, roots) for _, roots in systems) + tuple(
        alias_policy_revision(requested, resolve_systems_paths(request.systems_paths)) for request in pool_requests
    )


def resolve_afd_backend_version(
    backend: str, requested: str | None, systems: tuple[tuple[str, tuple[str, ...]], ...]
) -> str:
    """Return the common release for callers that only need the version."""
    version, _, _ = resolve_afd_selection(backend, requested, systems)
    return version


_AFDSelection = tuple[str, tuple[tuple[str, ...], ...], tuple[tuple[str, ...], ...]]


def resolve_afd_selection(
    backend: str,
    requested: str | None,
    systems: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    pool_requests: tuple[ForwardPassPerfModelConfig, ...] = (),
) -> _AFDSelection:
    """Pin one release and retain both the role order and each pool's actual source."""
    literal = requested not in (None, "current", "previous", "next")
    if literal and not pool_requests:
        return requested, (), ()
    from aisim_core.sdk.perf_database import resolve_query_version

    from .kv_estimate import resolve_backend_version

    # Pool probes read policies independently. Matching releases do not
    # describe a valid deployment if the policy changed between probes.
    revisions = _afd_policy_revisions(requested, systems, pool_requests)
    hardware = _pool_hardware_snapshot(pool_requests)
    dataset = _pool_dataset_revisions(pool_requests)
    versions = (
        {requested}
        if literal
        else {
            resolve_query_version(system, backend, requested, systems_paths=list(roots))
            if requested is not None
            else resolve_backend_version(system, backend, systems_paths=list(roots))
            for system, roots in systems
        }
    )
    selected_roots = []
    for request in pool_requests:
        model = RustForwardPassPerfModel.best_available(request)
        try:
            diagnostics = model.diagnostics()
        finally:
            model.close()
        if diagnostics["readiness"] != "ready":
            raise UnreadyAFDPool(unready_estimator_message(diagnostics))
        versions.add(diagnostics["provenance"]["config"]["backend_version"])
        selected_roots.append(tuple(diagnostics["provenance"]["config"]["systems_paths"]))
    if revisions != _afd_policy_revisions(requested, systems, pool_requests):
        raise ForwardPassEstimatorResolutionError("version policy changed while resolving AFD pools; retry the request")
    if len(versions) != 1:
        # A stable but incompatible A/F pair rules out just this topology.
        # A simultaneous source edit must still invalidate the entire plan.
        if len(versions) > 1 and len(pool_requests) == 2 and not systems:
            if hardware != _pool_hardware_snapshot(pool_requests) or dataset != _pool_dataset_revisions(pool_requests):
                raise ForwardPassEstimatorResolutionError("AFD pool sources changed; retry the request")
            raise UnreadyAFDPool(f"AFD pools resolve to different releases: {sorted(versions)}")
        raise ForwardPassEstimatorResolutionError(
            "backend version alias or defaults resolve differently across AFD/P/D hardware; "
            "specify one common literal engine.backend_version"
        )
    version = versions.pop()
    role_roots = []
    for index, (a_roots, f_roots) in enumerate(zip(selected_roots[::2], selected_roots[1::2], strict=True)):
        if a_roots != f_roots:
            # A role has one ordered root list for both pools. Distinct roots
            # are representable only if replaying the literal preserves both
            # selections. Drop unselected roots and verify the possible orders
            # through Core; this rare preparation path does no query-time work.
            pair = pool_requests[2 * index : 2 * index + 2]
            selected = tuple(dict.fromkeys((*a_roots, *f_roots)))
            configured = resolve_systems_paths(pair[0].systems_paths)
            roots = tuple(root for root in configured if root in selected)
            roots += tuple(root for root in selected if root not in roots)
            expected = (a_roots, f_roots)
            failure = None
            for ordered in (roots, roots[::-1]):
                try:
                    if preserves_afd_selection(pair, expected, version, ordered):
                        a_roots = ordered
                        break
                except ValueError as exc:
                    # The original pool requests succeeded. An attempted literal
                    # ordering can fail before reaching a later selected root.
                    failure = exc
            else:
                raise ForwardPassEstimatorResolutionError(
                    "AFD A/F pool roots cannot be preserved at one literal backend version; "
                    "specify one common timing.systems_paths root" + (f": {failure}" if failure is not None else "")
                ) from failure
        role_roots.append(a_roots)
    # The literal order probes also read policy and hardware. A mixed
    # revision must never enter the resolver cache.
    if revisions != _afd_policy_revisions(requested, systems, pool_requests):
        raise ForwardPassEstimatorResolutionError("version policy changed while resolving AFD pools; retry the request")
    if hardware != _pool_hardware_snapshot(pool_requests):
        raise ForwardPassEstimatorResolutionError("hardware changed while resolving AFD pools; retry the request")
    if dataset != _pool_dataset_revisions(pool_requests):
        raise ForwardPassEstimatorResolutionError("dataset changed while resolving AFD pools; retry the request")
    return version, tuple(role_roots), tuple(selected_roots)


def afd_pool_requests(
    *,
    model,
    backend,
    version,
    topology,
    hardware,
    quant,
    estimator,
    nextn=0,
    attention_backend=None,
    moe_kernel_source=None,
):
    """Describe each physical pool to the canonical constructor, as native AFD does.

    Root admission and alias selection belong to best_available, not a combined
    catalog: a policy-only root cannot borrow a later root's operation tables.
    """
    f_width = topology.get("f_rank_count") or topology["n_f_nodes"] * (
        topology.get("f_gpus_per_node") or topology["gpus_per_node"]
    )
    f_ep = topology["f_moe_ep_size"]
    estimator = {key: value for key, value in estimator.items() if value is not None}
    if isinstance(estimator.get("transfer_policy"), str):
        estimator["transfer_policy"] = [estimator["transfer_policy"]]
    requests = []
    for pool, tp, moe_tp, moe_ep in (
        ("a", topology["a_tp_size"], topology["a_tp_size"], 1),
        ("f", f_width, f_width // f_ep, f_ep),
    ):
        requests.append(
            ForwardPassPerfModelConfig(
                model=model,
                system=topology.get(f"{pool}_system") or hardware,
                backend=backend,
                backend_version=version,
                worker_type="aggregated",
                tp=tp,
                pp=1,
                attention_dp=1,
                moe_tp_size=moe_tp,
                moe_ep_size=moe_ep,
                afd_pool_role=pool,
                afd_routing_location=topology["routing_location"],
                nextn=nextn,
                attention_backend=attention_backend,
                moe_kernel_source=moe_kernel_source,
                **quant,
                **estimator,
            )
        )
    return tuple(requests)


_DEFAULT_BLOCK_SIZE = {"vllm": 64, "sglang": 1, "trtllm": 32}


def _role_prefix(role: str) -> str:
    return "" if role == "agg" else f"{role}_"


class ForwardPassEstimatorResolver:
    """Resolve and cache Core-owned estimator identities for concrete roles.

    The search-space request alone is not an estimator identity: whole-forward
    FPM cells include topology and backend block size. ``resolve_candidate`` is
    called after a suggestion has been unrolled but before its ``ReplaySpec``
    reaches a runner. Every exact role request crosses the canonical Core
    constructor, and the returned config/provenance is carried unchanged.
    """

    def __init__(self, search_space: SearchSpace) -> None:
        from .state_snapshot import validate_snapshot_aliases

        validate_snapshot_aliases(search_space)
        self._search_space = search_space
        self._resolved: dict[tuple, ForwardPassEstimatorSpec] = {}
        self._afd_versions: dict[tuple, _AFDSelection] = {}
        self._afd_candidate_policy: tuple | None = None
        self._measurements: dict[tuple, tuple] = {}

    def _source_revision(self, request, roots, hardware):
        """Track admission of newly published tables in higher-priority roots."""
        dataset = _dataset_revision(request)
        if hardware is None or dataset is None:
            return None
        if (request.estimator_config or {}).get("state_snapshot") is not None:
            return dataset

        measurements = self._measurement_revision(
            request.system, request.backend, request.backend_version, roots, hardware
        )
        return None if measurements is None else (dataset, *measurements)

    def _measurement_revision(self, system, backend, requested_version, roots, hardware):
        if hardware is None:
            return None
        from aisim_core.sdk.perf_database import (
            _FleetObservation,
            _iter_backend_version_dirs,
            _read_system_spec_from_paths,
            _version_slots,
        )

        def admission_revision(fleet_dependent):
            # Both backward fill and a literal outside the authored slots
            # depend on fleet-wide next eligibility, even with a local version
            # directory. Reuse the SDK's observed fleet cache across shapes.
            return tuple(
                version == (_version_slots(system, backend, [root], dirless_version=version) or {}).get("next")
                for root, version in fleet_dependent
            )

        key = (
            system,
            backend,
            requested_version,
            tuple(roots),
            alias_policy_revision(requested_version, roots),
        )
        prior = self._measurements.get(key)
        if prior is not None and prior[0] == hardware and prior[1].unchanged():
            try:
                return prior[2], admission_revision(prior[3])
            except (OSError, ValueError, TypeError):
                return None

        # Observe the directories Core searches, including absent data roots.
        # Reuse the fleet probe's same-tick and symlink checks across shapes.
        observation = _FleetObservation()
        fleet_dependent = []
        try:
            for root in roots:
                spec = _read_system_spec_from_paths((root,), system)
                if not spec:
                    continue
                if not isinstance(spec, dict):
                    # Leave malformed fallbacks to Core if actually selected.
                    return None
                data = os.path.join(root, spec.get("data_dir", ""))
                observation.observe(data)
                versions = set()
                for version, path in _iter_backend_version_dirs(data, backend, observe=observation.observe):
                    versions.add(version)
                    observation.observe(path)
                    for name in os.listdir(path):
                        entry = os.path.join(path, name)
                        if os.path.islink(entry):
                            observation.observe(entry)
                # Explicit next queries pin a fleet release until a cache refresh.
                # Only Core may admit it when the request reaches this root.
                if requested_version == "next":
                    continue
                slots = _version_slots(system, backend, [root], include_next=False)
                requested = requested_version or "current"
                version = (slots or {}).get(requested, requested)
                if slots and (version not in versions or version not in slots.values()):
                    fleet_dependent.append((root, version))
            admission = admission_revision(fleet_dependent)
        except (OSError, ValueError, TypeError):
            # Only Core can decide whether an unreadable fallback is required.
            return None
        if not observation.complete:
            return None
        token = object()
        self._measurements[key] = hardware, observation, token, fleet_dependent
        return token, admission

    def _pool_source_revisions(self, pools, hardware):
        if hardware is None:
            return None
        revisions = tuple(
            self._source_revision(request, resolve_systems_paths(request.systems_paths), revision)
            for request, revision in zip(pools, hardware, strict=True)
        )
        return None if None in revisions else revisions

    def resolve_afd_version(self, sample: dict[str, Any], resolved: dict[str, ForwardPassEstimatorSpec]) -> str:
        """Resolve pool aliases once per hardware/root identity, before replay."""
        space = self._search_space
        backend = sample["backend"]
        requested = space.requested_backend_version(backend)
        systems = set()
        pools = []
        pool_roles = []
        direct_roots = {}
        roles = ("aggregated",) if sample["deployment_mode"] == "agg" else ("prefill", "decode")
        for role in roles:
            if role in sample["afd_roles"]:
                topology = sample["afd_roles"][role]
                settings = sample.get("afd_worker_settings", {}).get(role, {})
                roots = resolve_systems_paths(
                    (settings.get("timing") or {}).get("systems_paths") or space.systems_paths
                )
                if len(roots) <= 1:
                    effective_roots = resolve_systems_paths(
                        (settings.get("timing") or {}).get("systems_paths") or space.systems_paths,
                        dataset_config={
                            "model": sample["model_name"],
                            "system": topology.get("a_system") or sample["hardware_sku"],
                            "backend": backend,
                            "backend_version": requested,
                        },
                    )
                    if effective_roots == roots:
                        direct_roots[role] = list(roots)
                        systems.update(
                            (topology.get(name) or sample["hardware_sku"], roots) for name in ("a_system", "f_system")
                        )
                        continue
                from aisim.afd_config import afd_worker_timing

                pool_roles.append(role)
                timing = afd_worker_timing(
                    settings,
                    quant=sample["quant"],
                    estimator=sample["estimator"],
                    attention_backend=sample.get("attention_backend"),
                )
                pools.extend(
                    afd_pool_requests(
                        model=sample["model_name"],
                        backend=backend,
                        version=requested,
                        topology=topology,
                        hardware=sample["hardware_sku"],
                        quant=timing["quant"],
                        estimator=timing["estimator"],
                        nextn=sample.get("mtp_depth", sample.get("aic_nextn")) or 0,
                        attention_backend=timing.get("attention_backend"),
                        moe_kernel_source=sample.get("moe_kernel_source"),
                    )
                )
            else:
                legacy = "agg" if role == "aggregated" else role
                if (getattr(space, f"{legacy}_timing_model") or {}).get("type") in ("fixed", "polynomial"):
                    # Memory-only companions consume the A/F release; their
                    # hardware policy cannot constrain timing selection.
                    continue
                if legacy in resolved and (
                    resolved[legacy].backend_version == UNKNOWN_IDENTITY
                    or requested in {None, "current", "previous", "next"}
                ):
                    # Compare the canonical companion selection below. A
                    # combined policy lookup can select a hardware-only root.
                    continue
                systems.add(
                    (_role_hardware_sku(sample, legacy), resolve_systems_paths(space.systems_paths_for(legacy)))
                )
        ordered = tuple(sorted(systems))
        revisions = _afd_policy_revisions(requested, ordered, pools)
        hardware = _cacheable_pool_hardware(pools)
        dataset = self._pool_source_revisions(pools, hardware)

        def direct_catalog_revision():
            # Direct pools have no estimator request. Even a declared alias
            # needs current hardware and loadable measurements on each SKU.
            catalogs = tuple(
                self._measurement_revision(system, backend, requested, roots, hardware_revision(system, roots))
                for system, roots in ordered
            )
            return None if None in catalogs else catalogs

        direct = direct_catalog_revision()
        key = (
            backend,
            requested,
            ordered,
            revisions,
            hardware,
            dataset,
            direct,
            tuple(resolve_systems_paths(request.systems_paths) for request in pools),
            tuple(json.dumps(request.to_dict(resolve_systems_paths=False), sort_keys=True) for request in pools),
        )
        cacheable = hardware is not None and dataset is not None and direct is not None
        selection = self._afd_versions.get(key) if cacheable else None
        if selection is None:
            provisional = _provisional_next.get()
            selection = resolve_afd_selection(backend, requested, ordered, pool_requests=tuple(pools))
            if (
                cacheable
                and hardware == _cacheable_pool_hardware(pools)
                and revisions == _afd_policy_revisions(requested, ordered, pools)
                and dataset == self._pool_source_revisions(pools, hardware)
                and direct == direct_catalog_revision()
                and provisional is _provisional_next.get()
            ):
                self._afd_versions[key] = selection
        version, roots_by_role, pool_roots = selection
        # The literal replay order may put a feed-forward-only root first.
        # Keep the selected attention source on both fresh and cached trials.
        sample.pop("afd_prefill_attention_systems_paths", None)
        if sample.get("kv_transfer_bytes_per_token") == "auto":
            if "prefill" in pool_roles:
                sample["afd_prefill_attention_systems_paths"] = list(pool_roots[2 * pool_roles.index("prefill")])
            elif "prefill" in direct_roots:
                sample["afd_prefill_attention_systems_paths"] = direct_roots["prefill"]
        sample["afd_selected_systems_paths"] = direct_roots | {
            role: list(roots) for role, roots in zip(pool_roles, roots_by_role, strict=True)
        }
        if any(
            self.resolved_role_version(sample, role, spec) not in {UNKNOWN_IDENTITY, version}
            for role, spec in resolved.items()
        ):
            raise ForwardPassEstimatorResolutionError(
                "Core resolved inconsistent backend versions across AFD/P/D roles"
            )
        if self._afd_candidate_policy is not None:
            candidate, roots, revisions = self._afd_candidate_policy
            if candidate is sample and revisions != tuple(alias_policy_revision(requested, root) for root in roots):
                raise ForwardPassEstimatorResolutionError(
                    "version policy changed while resolving AFD roles; retry the request"
                )
        return version

    def resolved_role_version(self, sample: dict[str, Any], role: str, spec: ForwardPassEstimatorSpec) -> str:
        """Concrete deployed release, separate from a snapshot's restoration spelling."""
        version = spec.backend_version
        if version in {"current", "previous", "next"}:
            return self.resolve_deployment_alias(sample, version, roles=(role,), resolved={role: spec})
        return version

    def resolve_deployment_alias(
        self,
        sample: dict[str, Any],
        alias: str,
        *,
        roles: tuple[str, ...],
        resolved: dict[str, ForwardPassEstimatorSpec] | None = None,
        prefill_fallback: bool = False,
    ) -> str:
        """Resolve an alias on the specified timing or automatic-capacity roles."""
        from aisim_core.sdk.perf_database import get_version_slots

        from .state_snapshot import state_snapshot_reference

        versions = set()
        for role in roles:
            system = _role_hardware_sku(sample, role)
            space = self._search_space
            spec = (resolved or {}).get(role)
            # Ordinary timing must agree on the root Core actually selected.
            # Fitted/snapshot timing can instead rely on hardware-only policy.
            if (
                spec is not None
                and state_snapshot_reference(spec.config) is None
                and (spec.performance_data_root or spec.config.get("systems_paths"))
            ):
                roots = (
                    (spec.performance_data_root,) if spec.performance_data_root else tuple(spec.config["systems_paths"])
                )
            else:
                # Read the requested policy, rather than a snapshot's packed roots.
                controls = space.role_estimator_controls.get(role, {})
                roots = policy_systems_paths(
                    space.systems_paths_for(role)
                    if sample.get(f"{role}_timing_model") is not None
                    else controls.get("systems_paths", space.systems_paths),
                    alias,
                )
            slots = get_version_slots(
                system, sample["backend"], list(roots), snapshot_backed=True, include_next=alias == "next"
            )
            if not slots or alias not in slots:
                if prefill_fallback and roles == ("decode",):
                    return self.resolve_deployment_alias(sample, alias, roles=("prefill",))
                raise ForwardPassEstimatorResolutionError(
                    f"cannot resolve backend version alias {alias!r} for {role} on {system}/{sample['backend']}"
                )
            versions.add(slots[alias])
        if len(versions) != 1:
            raise ForwardPassEstimatorResolutionError(
                f"backend version alias resolves differently across candidate hardware: {sorted(versions)}"
            )
        return versions.pop()

    def _candidate_request(self, sample: dict[str, Any], role: str) -> ForwardPassPerfModelConfig:
        """Direct SDK AIC timing participates in release selection too."""
        timing = sample.get(f"{role}_timing_model") or {}
        if timing.get("type") == "external" and timing.get("provider") == "aic":
            from .state_snapshot import resolve_snapshot_version, saved_snapshot_config, state_snapshot_reference

            raw = timing.get("config")
            if not isinstance(raw, dict):
                raise ForwardPassEstimatorResolutionError(f"{role} external AIC timing config must be a mapping")
            config = dict(raw)
            if config.get("backend_version") is None:
                requested = self._search_space.for_deployment_mode(sample["deployment_mode"]).requested_backend_version(
                    sample["backend"]
                )
                saved = saved_snapshot_config(config.get("estimator_config")).get("backend_version")
                config["backend_version"] = (
                    resolve_snapshot_version(
                        requested,
                        saved,
                        system=_role_hardware_sku(sample, role),
                        backend=sample["backend"],
                        roots=self._search_space.systems_paths_for(role),
                        role=role,
                    )
                    if requested is not None and saved != UNKNOWN_IDENTITY
                    else saved
                )
            # Match capacity's role and search roots before consulting ambient
            # defaults. Explicit worker paths (including legacy paths) win.
            if (
                not config.get("systems_paths")
                and not config.get("systems_path")
                and (
                    state_snapshot_reference(config) is not None
                    or self._search_space.external_data_config(role) is not None
                )
            ):
                roots = self._search_space.systems_paths_for(role)
                if roots is not None:
                    config["systems_paths"] = roots
            try:
                normalized = RustForwardPassPerfModel.normalize_replay_config(
                    config, "aggregated" if role == "agg" else role
                )
                entries = normalized.get("systems_paths", ())
                if "default" in entries:
                    # This resolver validates before construction, so select
                    # the operation-data pin before normalize_config expands
                    # the SDK token. Direct SDK callers defer it to best_available.
                    normalized["systems_paths"] = resolve_systems_paths(
                        list(entries),
                        require_directories=state_snapshot_reference(config) is None,
                        dataset_config=normalized,
                    )
                return ForwardPassPerfModelConfig(**normalized)
            except (TypeError, ValueError) as exc:
                raise ForwardPassEstimatorResolutionError(f"invalid {role} external AIC timing config: {exc}") from exc
        return self._request(sample, role)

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
            backend_version=self._search_space.for_deployment_mode(
                "agg" if role == "agg" else "disagg"
            ).requested_backend_version(backend),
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
            systems_paths=request_systems_paths(self._search_space.systems_paths_for(role)),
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
            fields.update(
                snapshot.saved_spellings(
                    fields,
                    roots=self._search_space.role_estimator_controls.get(role, {}).get(
                        "systems_paths", self._search_space.systems_paths
                    ),
                )
            )
        if sample.get("afd_roles"):
            from .state_snapshot import afd_companion_version

            fields["backend_version"] = afd_companion_version(
                fields, roots=self._search_space.systems_paths_for(role), role=role
            )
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
            roots = request_payload.get("systems_paths") or []
            revision = alias_policy_revision(request.backend_version, roots)
            hardware = hardware_revision(request.system, roots)
            dataset = self._source_revision(request, roots, hardware)
            cache_key = (
                json.dumps((request_payload, warm_decode, max_model_len, revision), sort_keys=True),
                hardware,
                dataset,
            )
            cached = self._resolved.get(cache_key) if dataset is not None and hardware is not None else None
            if cached is not None:
                return deepcopy(cached)
            provisional = _provisional_next.get()
            model = RustForwardPassPerfModel.best_available(request)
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
        if hardware != hardware_revision(request.system, roots):
            raise ForwardPassEstimatorResolutionError("hardware changed during estimator selection; retry the request")
        if (
            dataset is not None
            and revision == alias_policy_revision(request.backend_version, roots)
            and dataset == self._source_revision(request, roots, hardware)
            and provisional is _provisional_next.get()
        ):
            self._resolved[cache_key] = deepcopy(spec)
        return spec

    def resolve_candidate(self, sample: dict[str, Any]) -> dict[str, ForwardPassEstimatorSpec]:
        """Resolve every concrete engine role before replay trial execution."""
        from .state_snapshot import validate_snapshot_aliases

        mode = sample["deployment_mode"]
        if mode not in {"agg", "disagg"} or self._search_space.encoder is not None:
            return {}
        # A caller may reuse this resolver after editing the version, role
        # hardware or roots. Validate before substituting saved spellings or
        # reusing a cached estimator.
        roles = ("agg",) if mode == "agg" else ("prefill", "decode")
        roles = tuple(
            role for role in roles if ("aggregated" if role == "agg" else role) not in sample.get("afd_roles", {})
        )
        self._afd_candidate_policy = None
        space = self._search_space
        requested = space.requested_backend_version(sample["backend"])

        def needs_policy(role):
            timing = sample.get(f"{role}_timing_model") or {}
            if timing.get("type") in ("fixed", "polynomial"):
                return False
            from .state_snapshot import saved_snapshot_config

            config = timing.get("config") or {}
            version = config.get("backend_version")
            if version is None:
                version = saved_snapshot_config(config.get("estimator_config")).get("backend_version")
            return not (
                version == UNKNOWN_IDENTITY
                and sample.get(f"{role}_num_gpu_blocks") is not None
                and not (role == "prefill" and sample.get("kv_transfer_bytes_per_token") == "auto")
                and not (
                    sample.get(f"{role}_native_host_offload") is not None
                    and sample.get(f"{role}_kv_bytes_per_token", "auto") == "auto"
                )
            )

        if roles and sample.get("afd_roles") and requested in (None, "current", "previous", "next"):
            roots = [
                (
                    policy_systems_paths(
                        # A packed snapshot uses the requested policy, while an
                        # external AIC companion can supply its own data roots.
                        space.role_estimator_controls.get(role, {}).get("systems_paths", space.systems_paths),
                        requested,
                    )
                    if requested is not None
                    else ()
                )
                if space.state_snapshot_role(role) is not None
                else resolve_systems_paths(space.systems_paths_for(role))
                for role in roles
                if needs_policy(role)
            ]
            roots.extend(
                resolve_systems_paths((settings.get("timing") or {}).get("systems_paths") or space.systems_paths)
                for role in sample["afd_roles"]
                for settings in (sample.get("afd_worker_settings", {}).get(role, {}),)
            )
            self._afd_candidate_policy = (
                sample,
                roots,
                tuple(alias_policy_revision(requested, root) for root in roots),
            )
        validate_snapshot_aliases(self._search_space, sample)
        resolved = {
            role: self._resolve(
                self._candidate_request(sample, role),
                role,
                warm_decode=role == "decode" and bool(sample.get("decode_enable_prefix_caching")),
                max_model_len=sample.get("decode_context_length") or sample.get("context_length")
                if role == "decode"
                else None,
            )
            for role in roles
            if sample.get(f"{role}_timing_model") is None
            or (
                sample[f"{role}_timing_model"].get("type") == "external"
                and sample[f"{role}_timing_model"].get("provider") == "aic"
            )
        }
        # An agreed alias on standalone frozen forests is part of the learned
        # identity. Comparing those configs needs no default operation dataset.
        if self.preserves_standalone_alias(sample, resolved):
            return resolved
        for role, spec in resolved.items():
            if sample.get(f"{role}_timing_model") is None or requested is None:
                continue
            version = self.resolved_role_version(sample, role, spec)
            if version == UNKNOWN_IDENTITY:
                continue
            expected = (
                self.resolve_deployment_alias(sample, requested, roles=(role,), resolved=resolved)
                if requested in {"current", "previous", "next"}
                else requested
            )
            if version != expected:
                raise ForwardPassEstimatorResolutionError(
                    f"external {role} backend version {version!r} conflicts with requested {requested!r} ({expected!r})"
                )
        # A regression or learned role may not know its version; the others agree.
        versions = {self.resolved_role_version(sample, role, spec) for role, spec in resolved.items()} - {
            UNKNOWN_IDENTITY
        }
        if len(versions) > 1:
            raise ForwardPassEstimatorResolutionError(
                f"Core resolved inconsistent backend versions across candidate roles: {sorted(versions)}"
            )
        return resolved

    def preserves_standalone_alias(self, sample: dict[str, Any], resolved: dict[str, ForwardPassEstimatorSpec]) -> bool:
        """Whether every active role shares an alias without operation-data identity."""
        space = self._search_space
        requested = space.requested_backend_version(sample["backend"])
        roles = ("agg",) if sample["deployment_mode"] == "agg" else ("prefill", "decode")
        return (
            requested in ("current", "previous", "next")
            and not sample.get("afd_roles")
            and len({_role_hardware_sku(sample, role) for role in roles}) == 1
            and len(resolved) == len(roles)
            and all(
                spec.backend_version == requested
                and not spec.config.get("systems_paths")
                and space.state_snapshot_role(role) is None
                and spec.config.get("estimation_mode") == "fpm_learned"
                and spec.config.get("estimator_config", {}).get("fpm_learned", {}).get("adaptation") == "frozen"
                for role, spec in resolved.items()
            )
        )
