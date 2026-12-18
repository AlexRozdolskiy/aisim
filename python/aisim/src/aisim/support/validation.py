# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate collected FPM timings through ordinary cold aggregated replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Any

import yaml

from aisim.config import CorePredictionConfig
from aisim.config.common import load_yaml
from aisim.output import prepare_output_directory

from .plan import check_plan, plan_lock, request_id
from .schema import SupportRequest


def add_validation_parser(actions: Any) -> None:
    parser = actions.add_parser(
        "validate-fpm",
        help="Check collected direct-FPM query coverage with a local Weka/AgentX trace.",
        description=(
            "Run ordinary predict with cold aggregated replay, one client lane, HBM-only cache and no speculation. "
            "The trace may contain one play or a selected corpus. All selected requests must finish and every "
            "native timing lookup must resolve for coverage to pass. Accuracy is not assessed. "
            "This command does not download traces or collect GPU measurements."
        ),
    )
    parser.add_argument("-c", "--config", required=True, help="Reviewed onboarding request.")
    parser.add_argument("--output-dir", required=True, help="Existing matching collection plan directory.")
    parser.add_argument("--trace", required=True, help="Local Weka JSON/JSONL file; replay its full contents.")
    parser.add_argument(
        "--validation-output-dir", required=True, help="Separate directory for config, replay and coverage evidence."
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace previous validation outputs.")


def _file_identity(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest, "size_bytes": path.stat().st_size}


def _fpm_artifacts(plan: Path) -> list[dict[str, Any]]:
    return [
        _file_identity(path) for path in sorted((plan / "systems/data").rglob("fpm_forward_perf.*")) if path.is_file()
    ]


def _selects_row(row: dict[str, Any], requested: tuple[str, ...]) -> bool:
    """Mirror ``select_cell`` in the native ``perf_database/fpm_forward.rs`` (onboarding carries no DCP)."""

    from aisim_core.fpm_profile import FPM_PROFILE_MATCH_COLUMNS
    from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY

    identity = tuple("" if row.get(name) is None else str(row[name]) for name in FPM_PROFILE_MATCH_COLUMNS)
    # An absent execution column takes its legacy value, as the native loader does.
    identity += tuple(
        LEGACY_EXECUTION_IDENTITY[index] if name not in row else ("" if row[name] is None else str(row[name]))
        for index, name in enumerate(EXECUTION_COLUMNS)
    )
    if row.get("dcp") is not None:
        identity += (str(row["dcp"]),)
    legacy = len(requested) == len(FPM_PROFILE_MATCH_COLUMNS) and identity == requested + LEGACY_EXECUTION_IDENTITY
    return identity == requested or legacy


def _context_extent(request: SupportRequest, plan: Path) -> dict[str, Any]:
    """Longest one-request context the published rows of the replayed cell measure, per phase.

    Direct-FPM interpolation never extrapolates, so a trace request longer than the measured extent cannot be
    covered. Only the cell that replay selects counts: the profile deployment's system, backend and version
    directory, and the native cell identity of that deployment. Like direct replay, it skips ``fake_fallback`` rows.
    Without a profile deployment, the extent is unavailable. One-request rows give the context directly: prefill
    reads ``total_kv_read_tokens`` and adds ``total_prefill_tokens``; decode reads ``total_kv_read_tokens``.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.data.fpm_library import MAX_WORKLOAD_COORDINATE

    phases = ("prefill", "decode")
    extent: dict[str, Any] = {"context_length": request.search.context_length}
    for phase in phases:
        extent[phase] = {"max_request_context_tokens": None, "max_total_kv_read_tokens": None}
    deployment = request.profile_deployment()
    if deployment is None:
        extent["unavailable"] = "no FPM profile deployment identifies the replayed cell"
        return extent
    requested = tuple(deployment.match_identity())
    if deployment.execution_profile is not None:
        requested += tuple(deployment.execution_identity(request.fpm_profile.model_revision))
    path = plan.joinpath(
        "systems/data", deployment.system, deployment.backend, deployment.backend_version, "fpm_forward_perf.parquet"
    )
    if not path.is_file():
        extent["unavailable"] = "the published FPM timing table is missing"
        return extent
    required = {
        "model_path": lambda dtype: dtype in (pa.string(), pa.large_string()),
        "workload_kind": lambda dtype: dtype in (pa.string(), pa.large_string()),
        "batch_size": pa.types.is_integer,
        "total_kv_read_tokens": pa.types.is_integer,
        "total_prefill_tokens": pa.types.is_integer,
        "latency_ms": pa.types.is_float64,
    }
    try:
        table = pq.read_table(path)
        for name, check_type in required.items():
            index = table.schema.get_field_index(name)
            if index < 0 or not check_type(table.schema.field(index).type) or table[index].null_count:
                extent["unavailable"] = f"the published FPM timing table has an invalid {name} column"
                return extent
        if not set(table["workload_kind"].unique().to_pylist()).issubset(phases):
            extent["unavailable"] = "the published FPM timing table has an invalid workload_kind column"
            return extent
        rows = table.to_pylist()
    except (OSError, ValueError) as error:
        # The extent is a diagnostic: a read failure must not hide the completed replay evidence.
        extent["unavailable"] = f"the published FPM rows could not be read: {error}"
        return extent
    if any(not math.isfinite(row["latency_ms"]) or row["latency_ms"] <= 0 for row in rows):
        extent["unavailable"] = "latency_ms must contain finite values greater than 0"
        return extent
    # Match the coordinate domains enforced by the native timing-table loader.
    if any(
        not 1 <= row["batch_size"] <= MAX_WORKLOAD_COORDINATE
        or not 0 <= row["total_kv_read_tokens"] <= MAX_WORKLOAD_COORDINATE
        or not 0 <= row["total_prefill_tokens"] <= MAX_WORKLOAD_COORDINATE
        or (row["workload_kind"] == "prefill" and row["total_prefill_tokens"] == 0)
        or (row["workload_kind"] == "decode" and row["total_prefill_tokens"] != 0)
        for row in rows
    ):
        extent["unavailable"] = "the published FPM timing table has invalid workload coordinates"
        return extent
    for row in rows:
        phase_name = row["workload_kind"]
        if row["model_path"] != request.identity.model or not _selects_row(row, requested):
            continue
        if row.get("kv_seed_regime") == "fake_fallback":
            # Direct replay omits fabricated-KV rows from both timing indexes (load_pair in fpm_forward.rs).
            continue
        phase = extent[phase_name]
        total = row["total_kv_read_tokens"]
        phase["max_total_kv_read_tokens"] = max(phase["max_total_kv_read_tokens"] or 0, total)
        if row["batch_size"] == 1:
            context = total + (row["total_prefill_tokens"] if phase_name == "prefill" else 0)
            phase["max_request_context_tokens"] = max(phase["max_request_context_tokens"] or 0, context)
    return extent


def _mark_extent(request: SupportRequest, extent: dict[str, Any]) -> list[str]:
    """Mark each phase's context extent and explain any unknown result or shortfall.

    The replay coverage report remains the pass criterion because the trace determines which contexts are queried.
    """

    if "unavailable" in extent:
        return [f"the context extent is unavailable: {extent['unavailable']}"]
    target = request.search.context_length
    deployment = request.profile_deployment()
    memory = deployment.resources.runtime_memory if deployment is not None else None
    hash_block = memory.hash_block_size_tokens if memory is not None else None
    # Dynamo leaves one token free. Prefill rounds the cached prefix down to a whole hash block.
    prefill_gap = hash_block if hash_block is not None and hash_block < target else 1
    notes = []
    for phase in request.collection_phases:
        value = extent[phase]["max_request_context_tokens"]
        if value is None:
            extent[phase]["reaches_context"] = None
            notes.append(f"No one-request context was measured for {phase}.")
            continue
        gap = prefill_gap if phase == "prefill" else 1
        threshold = max(1, target - gap)
        if phase == "prefill" and hash_block is None and value < threshold:
            extent[phase]["reaches_context"] = None
            notes.append(
                "The prefill context threshold is unknown because the profile does not record the hash block size."
            )
            continue
        extent[phase]["reaches_context"] = value >= threshold
        if not extent[phase]["reaches_context"]:
            notes.append(
                f"{phase} rows reach a one-request context of {value} tokens, short of the reviewed "
                f"{target}-token context. Longer one-request contexts cannot be interpolated."
            )
    return notes


def _prediction_config(request: SupportRequest, plan: Path, trace: Path) -> dict[str, Any]:
    """Retain the reviewed deployment and replace only evaluation inputs."""

    if request.worker_type in {"prefill", "decode"}:
        raise ValueError(
            "validate-fpm currently supports aggregated replay only. This independent P/D role can run "
            "validate-collection; full replay requires a separately accepted counterpart and a supported "
            "P/D serving configuration. Collection does not require actual P/D handoff."
        )
    prediction = load_yaml(plan / "predict/pilot.yaml")
    prediction["traffic"] = {
        "source": {
            "type": "trace",
            "paths": [str(trace)],
            "format": "weka",
            "nested_timestamp_basis": "absolute",
        },
        "load": {"type": "trace_timestamps", "agentic_lanes": 1},
    }
    prediction["evaluation"] = {}
    engine = prediction["engine"]
    if engine["mode"] != "aggregated" or engine.get("speculation") is not None:
        raise ValueError("FPM replay validation requires aggregated serving with speculation disabled")
    worker = engine["workers"]["aggregated"]
    deployment = request.profile_deployment()
    if deployment is not None and deployment.resources.cache_layout == "grouped":
        # validate-fpm tests FPM timing, so its replay stays cold even when the plan reuses prefixes. On a grouped
        # rank only prefix caching reads prefix_match_unit, so the unit goes too.
        cache = worker.setdefault("kv_cache", {})
        cache["prefix_caching"] = False
        cache.pop("prefix_match_unit", None)
    timing = worker["timing"]
    timing["estimation_mode"] = "fpm_interpolation"
    timing["fallback_policy"] = "deny"
    interpolation = timing.setdefault("estimator_config", {}).setdefault("fpm_interpolation", {})
    interpolation.update(method="direct", collect_coverage=True)
    if engine["model"] != request.identity.model:
        raise ValueError("saved prediction model differs from the reviewed collection identity")
    CorePredictionConfig.model_validate(prediction)
    return prediction


def _completion_issues(report: dict[str, Any]) -> list[str]:
    """Check terminal evidence, including requests that a failed play never dispatched."""

    issues = []
    graph = report.get("agentic_graph", {})
    count = graph.get("node_count", 0)
    if not isinstance(count, int) or count <= 0:
        return ["replay did not report a nonempty AgentX request graph"]
    if report.get("num_requests") != count or report.get("completed_requests") != count:
        issues.append("not every selected request completed")
    records = report.get("per_request", [])
    if len(records) != count or any(
        row.get("terminal_status") != "completed" or row.get("output_length") != row.get("requested_output_length")
        for row in records
    ):
        issues.append("request evidence is missing, failed, or has incomplete output")
    outcomes = report.get("agentic_play_outcomes", [])
    if (
        not outcomes
        or len(outcomes) != graph.get("play_count")
        or any(row.get("status") != "completed" or row.get("settled_at_ms") is None for row in outcomes)
    ):
        issues.append("not every selected play reached completed settlement")
    return issues


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _predict_generated_config(command: list[str]) -> int:
    """Run the ordinary supervised predict command on a config that onboarding wrote.

    The same compiler, capacity checks, timing provider, source importer and
    host limits apply as for a prediction the user starts. Onboarding still
    writes the old estimator fields, so their deprecation warning is silenced
    here: the user did not write this file and has nothing to convert.
    """
    from aisim.supervision import main as predict
    from aisim_core.ais_perf_model import AisPerfModelDeprecationWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AisPerfModelDeprecationWarning)
        return predict(command)


def run_validation(args: argparse.Namespace) -> int:
    request = SupportRequest.from_yaml(args.config)
    plan = Path(args.output_dir).expanduser().resolve()
    trace = Path(args.trace).expanduser().resolve()
    output = Path(args.validation_output_dir).expanduser().resolve()
    if not trace.is_file() or trace.suffix.lower() not in {".json", ".jsonl"}:
        raise ValueError("--trace must be a local Weka JSON or JSONL file")
    if output == plan or plan in output.parents or output in plan.parents:
        raise ValueError("validation output must be separate from the collection plan directory")
    for source in (Path(args.config).expanduser().resolve(), trace):
        if source == output or output in source.parents:
            raise ValueError(f"validation output must not contain the input file {source}")
    with plan_lock(plan):
        check_plan(request, plan)
        prediction = _prediction_config(request, plan, trace)
        if request.fpm_profile is not None:
            request.profile_deployment().resources.require_memory()
        collection = json.loads((plan / "support-plan.json").read_text(encoding="utf-8"))
    for relative in ("predict.yaml", "validation.json", "prediction"):
        if (output / relative).is_symlink():
            raise ValueError(f"refusing symlinked validation output {output / relative}")
    prepare_output_directory(output, overwrite=args.overwrite)
    prepare_output_directory(output / "prediction", overwrite=args.overwrite)
    prediction_path = output / "predict.yaml"
    prediction_path.write_text(yaml.safe_dump(prediction, sort_keys=False), encoding="utf-8")
    report_path = output / "validation.json"
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "incomplete",
        "accuracy": "not_assessed",
        "collection_id": request_id(request),
        "collection_plan": _file_identity(plan / "support-plan.json"),
        "trace": _file_identity(trace),
        "fpm_artifacts": _fpm_artifacts(plan),
        "scope": {
            "replay": "cold_aggregated",
            "agentic_lanes": 1,
            "nested_timestamp_basis": "absolute",
            "cache": "hbm_only",
            "speculation": "disabled",
            "model_projection": request.identity.model,
            "selected_corpus": "complete_local_file",
        },
        "prediction_config": _file_identity(prediction_path),
        "prediction_report": str(output / "prediction/prediction.json"),
        "coverage_report": str(output / "prediction/fpm-coverage.json"),
        "collection_schema_version": collection.get("schema_version"),
        "issues": ["replay has not completed"],
    }
    _write_report(report_path, report)
    command = [
        "predict",
        "--config",
        str(prediction_path),
        "--output-dir",
        str(output / "prediction"),
        "--capture-per-request",
        "--format",
        "json",
    ]
    if args.overwrite:
        command.append("--overwrite")
    try:
        exit_code = _predict_generated_config(command)
    except SystemExit as exc:
        exit_code = int(exc.code) if isinstance(exc.code, int) else 1
    except KeyboardInterrupt:
        report["issues"] = ["replay interrupted; coverage remains incomplete"]
        _write_report(report_path, report)
        raise
    report["prediction_exit_code"] = exit_code
    coverage_path = Path(report["coverage_report"])
    coverage = json.loads(coverage_path.read_text(encoding="utf-8")) if coverage_path.is_file() else None
    report["fpm_query_coverage"] = coverage
    if coverage_path.is_file():
        report["coverage_evidence"] = _file_identity(coverage_path)
    issues = []
    if exit_code != 0:
        issues.append(f"predict exited with status {exit_code}; replay coverage is incomplete")
    prediction_report = Path(report["prediction_report"])
    if prediction_report.is_file():
        report["prediction_evidence"] = _file_identity(prediction_report)
        replay = json.loads(prediction_report.read_text(encoding="utf-8"))
        issues.extend(_completion_issues(replay))
        report["agentic_graph"] = replay.get("agentic_graph")
        report["agentic_model_projection"] = replay.get("agentic_model_projection")
    else:
        issues.append("no completed prediction report was produced")
    extent = _context_extent(request, plan)
    report["context_extent"] = extent
    for note in _mark_extent(request, extent):
        print(f"FPM context extent: {note}")
    if not coverage or coverage.get("status") != "covered":
        issues.append(
            "native direct-FPM query coverage did not pass; inspect the coverage report for missing coordinates"
        )
    if _file_identity(trace) != report["trace"]:
        issues.append("trace file changed during validation")
    if _fpm_artifacts(plan) != report["fpm_artifacts"]:
        issues.append("FPM library files changed during validation")
    with plan_lock(plan):
        check_plan(request, plan)
    report["issues"] = issues
    report["status"] = "covered" if not issues else "incomplete"
    _write_report(report_path, report)
    print(f"FPM replay coverage: {report['status']}; accuracy: not assessed. Saved {report_path}")
    return 0 if not issues else (exit_code or 1)
