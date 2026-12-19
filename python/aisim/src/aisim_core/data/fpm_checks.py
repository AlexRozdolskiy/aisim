# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FPM entry checks for dataset validation (a later ``aisim data validate`` calls these).

Each function returns findings and never raises for a bad entry, so a validator can report them all:

* :func:`check_fpm_entry`: the required roles are present exactly once, and the library and its sidecar match the
  entry manifest (size, SHA-256, row count, sidecar ``parquet_sha256`` and ``row_count``, optional ``resources``).
* :func:`check_fpm_identities`: one identity (model, hardware, framework, version, parallelism, precision) maps to
  at most one entry.
* :func:`check_fpm_dataset`: both checks over every entry of a local dataset root.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import ValidationError

import aisim_core
from aisim_core.data import Manifest, _file, _verify, configuration_id
from aisim_core.data.fpm_library import (
    EVALUATION_ROLES,
    LIBRARY_SCHEMA_IDS,
    MAX_WORKLOAD_COORDINATE,
    NATIVE_CUDA_POLICIES,
    NATIVE_MEDIAN_POLICIES,
    NATIVE_REQUIRED_COLUMNS,
    NATIVE_REQUIRED_COLUMNS_V7,
    NATIVE_REQUIRED_COLUMNS_V8,
    POWER_WINDOW_BACKENDS,
    ROLE_LIBRARY,
    ROLE_METADATA,
    FpmContractError,
    FpmMeasurementManifest,
    check_effective_measurement_policy,
    check_library_model,
    read_library_metadata,
    recover_reconstructed_metadata,
)
from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY

ROLE_LEGACY_PROFILE = "fpm-profile"


@dataclass(frozen=True)
class FpmFinding:
    code: str  # stable identifier, e.g. "missing-role"
    path: str  # manifest path the finding belongs to
    message: str

    def __str__(self) -> str:
        return f"{self.path}: [{self.code}] {self.message}"


def check_fpm_entry(root: Path, manifest_path: str, *, include_measurements: bool = False) -> list[FpmFinding]:
    """Check one entry manifest against the files under ``root``.

    Prediction-tier files (library and sidecar) are always verified. Evaluation-tier files are verified only with
    ``include_measurements``; a default fetch does not download them.
    """
    root = Path(root)
    found: list[FpmFinding] = []

    def add(code: str, message: str) -> None:
        found.append(FpmFinding(code, manifest_path, message))

    try:
        manifest = Manifest.model_validate_json(_file(root, manifest_path).read_bytes())
        expected_id = configuration_id(manifest.category, manifest.purpose, manifest.identity)
    except (OSError, ValueError, ValidationError) as exc:
        return [FpmFinding("invalid-manifest", manifest_path, str(exc).splitlines()[0])]
    if manifest.category != "fpm":
        add("wrong-category", f"expected category fpm, got {manifest.category!r}")
    if manifest.purpose != "execution-profile":
        add("wrong-purpose", f"expected purpose execution-profile, got {manifest.purpose!r}")
    if manifest.configuration_id != expected_id:
        add("configuration-identity", "configuration_id does not match the manifest identity")
    for name in ("artifact_id", "path", "runtime_path"):  # the structure the loader requires
        values = [getattr(a, name) for a in manifest.artifacts if getattr(a, name) is not None]
        if len(values) != len(set(values)):
            add("duplicate-artifact", f"duplicate artifact {name}")
    by_role = defaultdict(list)
    for artifact in manifest.artifacts:
        by_role[artifact.role].append(artifact)
    if not by_role.get(ROLE_LIBRARY) and not by_role.get(ROLE_METADATA) and by_role.get(ROLE_LEGACY_PROFILE):
        # The older execution-profile bundle, with the same opt-in measurement checks as libraries.
        if len(by_role[ROLE_LEGACY_PROFILE]) != 1:
            add("duplicate-role", f"role {ROLE_LEGACY_PROFILE!r} must appear exactly once")
        for artifact in manifest.artifacts:
            if not include_measurements and artifact.role in EVALUATION_ROLES:
                continue
            try:
                verified = _verify(root, artifact)
            except (OSError, ValueError) as exc:
                add("hash-mismatch", f"{artifact.role}: {exc}")
                continue
            if artifact.role == "measurement-manifest":
                try:
                    _check_measurement_manifest(verified, artifact.format)
                except (OSError, ValueError) as exc:
                    add("invalid-measurement-manifest", str(exc))
            if artifact.role == ROLE_LEGACY_PROFILE:
                from aisim_core.fpm_profile import load_fpm_profile

                try:
                    if artifact.format != "json":
                        raise ValueError("fpm-profile artifact must be JSON")
                    load_fpm_profile(verified.read_text())
                except (OSError, ValueError) as exc:
                    add("invalid-profile", f"{artifact.role}: {str(exc).splitlines()[0]}")
        return found
    for role in (ROLE_LIBRARY, ROLE_METADATA):
        count = len(by_role.get(role, ()))
        if count != 1:
            add(
                "missing-role" if count == 0 else "duplicate-role",
                f"role {role!r} must appear exactly once, found {count}",
            )
    if by_role.get("measurement-data") and not by_role.get("measurement-manifest"):
        add("missing-role", "role 'measurement-manifest' is required when 'measurement-data' is present")
    library = next(iter(by_role.get(ROLE_LIBRARY, [])), None)
    sidecar = next(iter(by_role.get(ROLE_METADATA, [])), None)
    if len(by_role.get(ROLE_LIBRARY, [])) != 1 or len(by_role.get(ROLE_METADATA, [])) != 1:
        return found

    if library.artifact_schema not in LIBRARY_SCHEMA_IDS:
        add("library-schema", f"library schema {library.artifact_schema!r}; supported: {LIBRARY_SCHEMA_IDS!r}")
    if library.format != "parquet" or library.rows is None:
        add("library-declaration", "fpm-library must declare format='parquet' and a row count")
        return found
    checked = [library, sidecar]
    if include_measurements:
        checked += [a for role in EVALUATION_ROLES for a in by_role.get(role, [])]
    for artifact in checked:
        try:
            verified = _verify(root, artifact)
        except (OSError, ValueError) as exc:
            add("hash-mismatch", f"{artifact.role}: {exc}")
            continue
        if artifact.role == "measurement-manifest":
            try:
                _check_measurement_manifest(verified, artifact.format)
            except (OSError, ValueError) as exc:
                add("invalid-measurement-manifest", str(exc))
    if any(f.code == "hash-mismatch" for f in found):
        return found
    try:
        names = pq.ParquetFile(_file(root, library.path)).schema_arrow.names
        if duplicates := sorted(name for name, count in Counter(names).items() if count > 1):
            add("library-columns", f"duplicate library columns: {', '.join(duplicates)}")
            return found
        columns = set(names)
    except (OSError, ValueError) as exc:
        add("library-columns", f"cannot read the library columns: {exc}")
        columns = None
    required = {"/v7": NATIVE_REQUIRED_COLUMNS_V7, "/v8": NATIVE_REQUIRED_COLUMNS_V8}.get(
        library.artifact_schema[-3:], NATIVE_REQUIRED_COLUMNS
    )
    if columns is not None and (absent := [c for c in required if c not in columns]):
        add("library-columns", f"library lacks columns the native loader requires: {', '.join(absent)}")
    coordinate_minima = {"batch_size": 1, "total_prefill_tokens": 0, "total_kv_read_tokens": 0}
    if columns is not None and {*coordinate_minima, "workload_kind"} <= columns:
        try:
            # Publication validation only: stream the coordinate columns with bounded memory.
            parquet = pq.ParquetFile(_file(root, library.path))
            for batch in parquet.iter_batches(batch_size=4096, columns=[*coordinate_minima, "workload_kind"]):
                for name, minimum in coordinate_minima.items():
                    values = batch.column(name)
                    if (
                        not pa.types.is_integer(values.type)
                        or values.null_count
                        or pc.any(pc.less(values, minimum)).as_py()
                        or pc.any(pc.greater(values, MAX_WORKLOAD_COORDINATE)).as_py()
                    ):
                        raise ValueError(f"{name} must contain integers in [{minimum}, {MAX_WORKLOAD_COORDINATE}]")
                phase = batch.column("workload_kind")
                if any(kind not in ("prefill", "decode") for kind in phase.unique().to_pylist()):
                    raise ValueError("workload_kind must be prefill or decode")
                # The native reader requires positive prefill work for prefill and exactly zero for decode.
                prefill = pc.greater(batch.column("total_prefill_tokens"), 0)
                if pc.any(pc.not_equal(pc.equal(phase, "prefill"), prefill)).as_py():
                    raise ValueError("total_prefill_tokens must be positive for prefill and zero for decode")
        except (OSError, ValueError, pa.ArrowException) as exc:
            add("library-coordinates", str(exc))
    if (
        columns is not None
        and library.artifact_schema.endswith("/v8")
        and {"power_w", "measurement_policy", "backend"} <= columns
    ):
        try:
            parquet = pq.ParquetFile(_file(root, library.path))
            if not pa.types.is_float64(parquet.schema_arrow.field("power_w").type):
                raise ValueError("power_w must be a nullable Parquet DOUBLE column")
            for batch in parquet.iter_batches(batch_size=4096, columns=["power_w", "measurement_policy", "backend"]):
                values = pc.drop_null(batch.column("power_w"))
                if pc.any(pc.invert(pc.and_(pc.is_finite(values), pc.greater(values, 0)))).as_py():
                    raise ValueError("power_w must be null or finite and greater than 0")
                for row in batch.select(["measurement_policy", "backend"]).to_pylist():
                    policy = row["measurement_policy"]
                    if (
                        not isinstance(policy, str)
                        or policy not in POWER_WINDOW_BACKENDS
                        or row["backend"] != POWER_WINDOW_BACKENDS[policy]
                    ):
                        raise ValueError("every schema-8 row must declare a measurement_policy matching its backend")
        except (OSError, ValueError, pa.ArrowException) as exc:
            add("library-power", str(exc))
    if columns is not None and library.artifact_schema.endswith(("/v6", "/v7")) and "measurement_policy" in columns:
        try:
            parquet = pq.ParquetFile(_file(root, library.path))
            for batch in parquet.iter_batches(batch_size=4096, columns=["measurement_policy"]):
                if any(
                    isinstance(policy, str) and policy in POWER_WINDOW_BACKENDS
                    for policy in batch.column("measurement_policy").to_pylist()
                ):
                    raise ValueError("power-window row policies require a schema-8 library")
        except (OSError, ValueError, pa.ArrowException) as exc:
            add("library-measurement-policy", str(exc))
    if columns is not None and "latency_ms" in columns:
        try:
            parquet = pq.ParquetFile(_file(root, library.path))
            for batch in parquet.iter_batches(batch_size=4096, columns=["latency_ms"]):
                values = batch.column("latency_ms")
                if (
                    not (pa.types.is_integer(values.type) or pa.types.is_floating(values.type))
                    or values.null_count
                    or pc.any(pc.invert(pc.and_(pc.is_finite(values), pc.greater(values, 0)))).as_py()
                ):
                    raise ValueError("latency_ms must contain finite values greater than 0")
        except (OSError, ValueError) as exc:
            add("library-latency", str(exc))
    try:
        metadata = read_library_metadata(_file(root, sidecar.path))
    except (FpmContractError, ValueError) as exc:
        add("invalid-sidecar", str(exc))
        return found
    if library.artifact_schema != f"aic_fpm_forward_perf/v{metadata['schema_version']}":
        add("library-schema", "sidecar schema_version differs from the library schema declared by the manifest")
    if metadata.get("parquet_sha256") != library.sha256:
        add("sidecar-hash", "sidecar parquet_sha256 differs from the library in the manifest")
    if library.rows is not None and metadata.get("row_count") != library.rows:
        add("sidecar-rows", f"sidecar row_count {metadata.get('row_count')} differs from library rows {library.rows}")
    effective = None
    if not found:
        try:  # the check staging applies to a historical reconstructed sidecar
            check_library_model(metadata, _file(root, library.path), manifest.identity.model)
            effective, _ = recover_reconstructed_metadata(
                metadata,
                _file(root, library.path),
                parquet_sha256=library.sha256,
                metadata_sha256=sidecar.sha256,
            )
            check_effective_measurement_policy(
                effective,
                system=manifest.identity.hardware,
                backend=manifest.identity.framework,
                backend_version=manifest.identity.framework_version,
            )
        except (FpmContractError, OSError, ValueError) as exc:
            add("invalid-sidecar", str(exc))
    if not found and effective is not None and columns is not None:
        try:
            for code, message in _check_row_declarations(_file(root, library.path), effective, manifest, columns):
                add(code, message)
            if effective["schema_version"] in (7, 8):
                finding = _check_execution_rows(_file(root, library.path), columns, effective["measurement_policy"])
                if finding is not None:
                    add(*finding)
        except (OSError, ValueError, pa.ArrowException) as exc:
            add("library-rows", f"cannot scan the library rows: {exc}")
    return found


def _check_execution_rows(parquet: Path, columns: set[str], policy: str) -> tuple[str, str] | None:
    # Match the native schema-7 reader. A legacy full-text row can predate KV seed provenance.
    required = [*EXECUTION_COLUMNS, "workload_kind", "total_kv_read_tokens"]
    speculative_policy = policy == "vllm_native_fpm_model_step_cuda_v1"
    topology = ["tp", "pp", "dp", "cp", "moe_ep", "moe_tp"]
    if speculative_policy:
        if "dcp" in columns:
            topology.append("dcp")
        required.extend([*topology, "enable_wideep", "enable_eplb"])
    median = NATIVE_MEDIAN_POLICIES.get(policy)
    evidence = {}
    if median:
        _, protocol, boundary = median
        evidence = dict(
            measurement_policy=policy,
            global_warmup_iterations=0,
            warmup_repeats=5,
            measurement_repeats=10,
            state_protocol=protocol,
            timing_boundary=boundary,
        )
    elif policy in NATIVE_CUDA_POLICIES:
        evidence = dict(measurement_policy=policy, timing_scope="model_step_cuda")
        required.extend(("measurement_reduction", "source_sample_count"))
    required.extend(evidence)
    if missing := set(required) - columns:
        return "library-measurement-policy", f"schema-7 {policy!r} is missing row evidence: {sorted(missing)}"
    if "kv_seed_regime" in columns:
        required.append("kv_seed_regime")
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=4096, columns=required):
        for name in EXECUTION_COLUMNS:
            values = batch.column(name)
            if values.null_count or not (pa.types.is_string(values.type) or pa.types.is_large_string(values.type)):
                return "library-execution-identity", f"schema-7 {name} must contain recorded, non-null strings"
        try:
            speculative_profiles = {
                label
                for label in batch.column("execution_profile").unique().to_pylist()
                if label.startswith("speculative_round")
                and aisim_core.RustForwardPassPerfModel._is_speculative_fpm_selector(label)
            }
        except ValueError as exc:
            return "library-execution-identity", str(exc)
        if speculative_policy and any(batch.column(name).type != pa.int64() for name in topology):
            return "library-execution-identity", "speculative-round topology requires native INT64 columns"
        for row in batch.to_pylist():
            if any(type(row[name]) is not type(value) or row[name] != value for name, value in evidence.items()):
                return "library-measurement-policy", f"row measurement evidence differs from {policy!r}"
            execution = tuple(row[name] for name in EXECUTION_COLUMNS)
            config_bound = execution != LEGACY_EXECUTION_IDENTITY
            speculative = row["execution_profile"] in speculative_profiles
            if speculative != speculative_policy:
                return (
                    "library-measurement-policy",
                    "speculative-round execution requires the native CUDA measurement policy and vice versa",
                )
            if speculative and (
                row["tp"] is None
                or not 1 <= row["tp"] <= MAX_WORKLOAD_COORDINATE
                or row["moe_tp"] not in (1, row["tp"])
                or any(row.get(name, 1) != 1 for name in ("pp", "dp", "cp", "moe_ep", "dcp"))
                or row["enable_wideep"] is not False
                or row["enable_eplb"] is not False
                or row["engram_residency"] != "none"
                or row["input_modality"] != "text"
            ):
                return "library-execution-identity", "speculative-round data requires vLLM pure TP and text execution"
            if policy == "vllm_native_ar_model_step_cuda_v1" and config_bound:
                return (
                    "library-measurement-policy",
                    "the autoregressive native CUDA policy requires full text execution",
                )
            if policy in NATIVE_CUDA_POLICIES:
                count, reduction = row["source_sample_count"], row["measurement_reduction"]
                if type(count) is not int or not (
                    (reduction == "single_sample" and count == 1)
                    or (reduction == "actual_upper_median" and 2 <= count <= MAX_WORKLOAD_COORDINATE)
                ):
                    return "library-measurement-policy", "native CUDA timing reduction and sample count disagree"
            seed = row.get("kv_seed_regime")
            if median and seed == "fake_fallback":
                return "library-measurement-policy", "native median measurements cannot use fake_fallback KV state"
            if (
                (config_bound or policy == "vllm_native_ar_model_step_cuda_v1")
                and (row["workload_kind"] == "decode" or row["total_kv_read_tokens"] > 0)
                and seed != "real_kv"
            ):
                return "library-kv-seed", "config-bound cached prefill/decode requires real_kv provenance"
    return None


_MEDIAN_ROW_POLICY = {
    "per_row_single_sample_or_median_of_3": "kvwarm_median_of_3",
    "per_row_single_sample_or_full_grid_median_v1": "independent_full_grid_median_of_3",
}
_SINGLE_SAMPLE_POLICY = "dynamo_native_single_sample_v1"


def _check_row_declarations(
    parquet: Path, metadata: dict, manifest: Manifest, columns: set[str]
) -> list[tuple[str, str]]:
    """Bind the rows to what the sidecar and entry declare, as native admission does (bounded scan).

    Returns ``(code, message)`` findings for: a row naming another system, backend or backend version than the
    entry; a DCP that disagrees with the sidecar selector or is not positive and a divisor of ``tp``; and the
    per-row measurement policy and repeat columns that a per-row sidecar policy requires.
    """
    identity = manifest.identity
    wanted = ["system", "backend", "backend_version", "tp", "dcp", "measurement_policy", "measurement_repeats"]
    present = [name for name in wanted if name in columns]
    runtime: dict[str, set] = {"system": set(), "backend": set(), "backend_version": set()}
    dcp_pairs: set[tuple] = set()
    policy_pairs: set[tuple] = set()
    dcp_nulls = False
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=4096, columns=present):
        table = pa.Table.from_batches([batch])
        for name in runtime:
            runtime[name].update(table.column(name).unique().to_pylist())
        if "dcp" in columns:
            dcp_nulls = dcp_nulls or table.column("dcp").null_count > 0
            dcp_pairs.update((row["tp"], row["dcp"]) for row in table.group_by(["tp", "dcp"]).aggregate([]).to_pylist())
        if {"measurement_policy", "measurement_repeats"} <= columns:
            policy_pairs.update(
                (row["measurement_policy"], row["measurement_repeats"])
                for row in table.group_by(["measurement_policy", "measurement_repeats"]).aggregate([]).to_pylist()
            )
    findings: list[tuple[str, str]] = []
    declared_runtime = {
        "system": identity.hardware,
        "backend": identity.framework,
        "backend_version": identity.framework_version,
    }
    for name, expected in declared_runtime.items():
        if runtime[name] != {expected}:
            findings.append(
                (
                    "library-runtime",
                    f"library rows name {name} {sorted(map(str, runtime[name]))}; the entry declares {expected!r}",
                )
            )
    selector = metadata.get("configuration_selector")
    if "dcp" in columns:
        if dcp_nulls:
            findings.append(
                ("library-dcp", "library dcp must not contain nulls; omit the column when DCP is unrecorded")
            )
        for tp, dcp in sorted(dcp_pairs, key=str):
            if type(dcp) is not int or type(tp) is not int or dcp <= 0 or tp <= 0 or tp % dcp:
                findings.append(("library-dcp", f"library dcp {dcp!r} must be positive and divide tp {tp!r}"))
    if isinstance(selector, dict):
        # Unrecorded DCP is not DCP1: a declared selector must equal the rows' recorded value (or its absence).
        recorded = {dcp for _, dcp in dcp_pairs} if "dcp" in columns else {None}
        if recorded != {selector.get("dcp")}:
            findings.append(
                (
                    "library-dcp",
                    f"library rows record dcp {sorted(recorded, key=str)}; the sidecar selector declares "
                    f"{selector.get('dcp')!r}",
                )
            )
    median = _MEDIAN_ROW_POLICY.get(metadata.get("measurement_policy"))
    if median is not None:
        if not {"measurement_policy", "measurement_repeats"} <= columns:
            findings.append(
                (
                    "library-measurement-policy",
                    f"per-row policy {metadata['measurement_policy']!r} requires the measurement_policy and "
                    "measurement_repeats columns",
                )
            )
        elif bad := policy_pairs - {(_SINGLE_SAMPLE_POLICY, 1), (median, 3)}:
            findings.append(
                (
                    "library-measurement-policy",
                    f"library measurement policy/repeats {sorted(bad, key=str)} are inconsistent with "
                    f"{metadata['measurement_policy']!r}",
                )
            )
    return findings


def _check_measurement_manifest(path: Path, fmt: str) -> None:
    """Apply the strict v5 reader as well as the artifact's byte-level checks."""
    if fmt != "json":
        raise ValueError("measurement-manifest artifact must be JSON")
    FpmMeasurementManifest.model_validate_json(path.read_bytes())


def identity_key(manifest: Manifest) -> str:
    """Stable key for the entry identity (the hash input without the settings that do not identify data)."""
    identity = manifest.identity
    return json.dumps(
        [
            identity.model,
            identity.hardware,
            identity.framework,
            identity.framework_version,
            identity.parallelism,
            identity.precision,
            identity.dp_attention,
            identity.multinode,
            identity.offload_mode,
        ],
        sort_keys=True,
        separators=(",", ":"),
    )


def check_fpm_identities(entries: Iterable[tuple[str, Manifest]]) -> list[FpmFinding]:
    """Reject two entries with one identity: callers could not choose between their libraries."""
    seen: dict[str, str] = {}
    found = []
    for path, manifest in entries:
        key = identity_key(manifest)
        if key in seen:
            found.append(
                FpmFinding("duplicate-identity", path, f"same identity as {seen[key]}; merge or remove one entry")
            )
        else:
            seen[key] = path
    return found


def _check_entry_matches_manifest(entry, manifest: Manifest) -> list[FpmFinding]:
    """Catalog selection reads the entry; loading reads the manifest. They must describe one configuration."""
    path = entry.manifest.path
    found = []
    for name in ("configuration_id", "purpose", "identity"):
        if getattr(entry, name) != getattr(manifest, name):
            found.append(FpmFinding("entry-mismatch", path, f"catalog {name} differs from the manifest"))
    if manifest.category != "fpm":
        found.append(FpmFinding("entry-mismatch", path, f"catalog category fpm, manifest {manifest.category!r}"))
    return found


def check_fpm_dataset(root: Path, *, include_measurements: bool = False) -> list[FpmFinding]:
    """Check every FPM entry listed by ``catalog/fpm.json`` (or ``catalog/dataset.json``) of a local root."""
    from aisim_core.data import CategoryIndex, DatasetIndex

    root = Path(root)
    try:
        dataset = DatasetIndex.model_validate_json(_file(root, "catalog/dataset.json").read_bytes())
        reference = dataset.categories["fpm"]
        index = CategoryIndex.model_validate_json(_verify(root, reference.index).read_bytes())
    except (KeyError, OSError, ValueError, ValidationError) as exc:
        return [FpmFinding("invalid-catalog", "catalog/dataset.json", f"cannot read the fpm category: {exc}")]
    found: list[FpmFinding] = []
    manifests = []
    for entry in index.entries:
        try:  # the catalog records the manifest's digest; a manifest changed without its reference must not load
            _verify(root, entry.manifest)
        except (OSError, ValueError) as exc:
            found.append(FpmFinding("hash-mismatch", entry.manifest.path, f"indexed manifest: {exc}"))
            continue
        entry_findings = check_fpm_entry(root, entry.manifest.path, include_measurements=include_measurements)
        found += entry_findings
        if any(f.code == "invalid-manifest" for f in entry_findings):
            continue  # An unhashable identity is invalid even if the manifest's JSON can be parsed.
        try:
            manifest = Manifest.model_validate_json(_file(root, entry.manifest.path).read_bytes())
        except (OSError, ValueError, ValidationError):
            continue  # already reported as invalid-manifest
        found += _check_entry_matches_manifest(entry, manifest)
        manifests.append((entry.manifest.path, manifest))
    return found + check_fpm_identities(manifests)
