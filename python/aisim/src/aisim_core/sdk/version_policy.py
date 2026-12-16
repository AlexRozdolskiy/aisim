# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared request-root and self-contained estimator release policy."""

from __future__ import annotations

import json
import os
from typing import Any


def _alias_policy_roots(roots) -> tuple[str, ...]:
    """Keep packed snapshot timing inputs out of independent fleet policy discovery."""
    result = []
    for root in roots:
        if root.strip().lower() == "default":
            result.append(root)
            continue
        path = os.path.realpath(os.path.expanduser(root))
        parent = os.path.dirname(path)
        if (
            os.path.basename(path) == "systems"
            and os.path.basename(parent) == "perf_db"
            and os.path.isfile(os.path.join(os.path.dirname(parent), "manifest.json"))
        ):
            directory = os.path.dirname(parent)
            try:
                with open(os.path.join(directory, "manifest.json"), encoding="utf-8") as handle:
                    manifest = json.load(handle)
            except (FileNotFoundError, json.JSONDecodeError):
                manifest = None
            if isinstance(manifest, dict) and manifest.get("schema") == "aisimulate_fpm_state_snapshot":
                from aisim_core.sdk.rust_engine_step import _packed_snapshot_systems_root

                packed = _packed_snapshot_systems_root({"state_snapshot": {"path": directory}})
                if packed is not None and os.path.realpath(packed) == path:
                    continue
        result.append(root)
    return tuple(result)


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


def resolve_estimator_policy_alias(config: dict[str, Any], role: str, *, hardware_paths: tuple[str, ...] = ()) -> None:
    """Resolve a self-contained estimator's version; fallback hardware never supplies fleet policy or data."""
    from aisim_core.data.ensure import MissingVersionSlotError, data_download_budget
    from aisim_core.sdk.perf_database import NoQueryableVersionsError

    policy = config
    if not config.get("systems_paths") and config.get("systems_path"):
        roots = config["systems_path"]
        policy = {**config, "systems_paths": [roots] if isinstance(roots, str) else roots}
    try:
        # Direct replay/SDK calls also need fresh policy and fleet evidence,
        # including mixed default/custom next discovery. Nested prediction
        # calls retain the enclosing request's cache and download accounting.
        with data_download_budget():
            _resolve_estimator_policy_alias(policy, role, hardware_paths=hardware_paths)
    except MissingVersionSlotError as exc:
        raise NoQueryableVersionsError(str(exc)) from exc
    if policy is not config and "backend_version" in policy:
        config["backend_version"] = policy["backend_version"]


def _resolve_estimator_policy_alias(config: dict[str, Any], role: str, *, hardware_paths: tuple[str, ...]) -> None:
    alias = config.get("backend_version")
    if alias not in {"current", "previous", "next"}:
        return
    from aisim_core.sdk.perf_database import NoQueryableVersionsError, get_version_slots

    system, backend = config["system"], config["backend"]
    from aisim_core.sdk.rust_engine_step import _carries_state_snapshot, _ensure_dataset, _packed_snapshot_systems_root

    if config.get("estimation_mode") == "fpm_learned" and not _carries_state_snapshot(config.get("estimator_config")):
        # An explicit operation pin governs ordinary learned companions even
        # with named hardware roots. Snapshots retain their own role policy.
        ensured = _ensure_dataset(config, None, op_latency_only=True)
        if ensured is not None and ensured.config.get("backend_version") not in {None, "current", "previous", "next"}:
            config["backend_version"] = ensured.config["backend_version"]
            return
    from aisim_core.sdk.rust_engine_step import _rebase_packed_snapshot_roots

    packed_root = _packed_snapshot_systems_root(config.get("estimator_config"))
    requested_roots = tuple(config.get("systems_paths") or ())
    if packed_root is not None:
        requested_roots = _rebase_packed_snapshot_roots(requested_roots, packed_root)
    configured_roots = _alias_policy_roots(requested_roots)
    if not configured_roots:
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

    if not configured_roots:
        requested_roots = (*requested_roots, *request_systems_paths(None))
        if packed_root is not None:
            requested_roots = _rebase_packed_snapshot_roots(requested_roots, packed_root)
    roots = configured_roots or _alias_policy_roots(requested_roots)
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
                    raise NoQueryableVersionsError(
                        f"cannot resolve engine.backend_version={alias!r} for the {role} role on {system}"
                    )
                break
        if policy is not None and (policy.get("overrides") or {}).get(system, {}).get(backend) is not None:
            # Frozen roles never expose next. Their selected policy is enough
            # to reject the slot, even when the default catalog is cold/offline.
            raise NoQueryableVersionsError(
                f"cannot resolve engine.backend_version={alias!r} for the {role} role on {system}"
            )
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
    # Packed roots still supply hardware for policy-only overrides. They must
    # never contribute their copied policy or single-system measurements.
    hardware_roots = list(
        dict.fromkeys(
            [
                *lookup_roots,
                *(
                    os.path.abspath(os.path.expanduser(root))
                    for root in requested_roots
                    if root.strip().lower() != "default"
                ),
                *hardware_paths,
                *([packed_root] if packed_root else []),
            ]
        )
    )
    slots = get_version_slots(system, backend, lookup_roots, snapshot_backed=True, hardware_paths=hardware_roots) or {}
    if alias not in slots:
        raise NoQueryableVersionsError(
            f"cannot resolve engine.backend_version={alias!r} for the {role} role on {system}"
        )
    config["backend_version"] = slots[alias]
