# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated exact-wheel replay process; all outputs remain private until scored."""

import argparse
import hashlib
import importlib.resources
import inspect
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.e2e_accuracy.simulation_features import build as build_features
from scripts.release.package_identity import runtime_module

LEGACY_PROBE = object()


def probe_path(probe, version, hardware):
    """A relative operation-table path from an ``op_data_probe`` template over ``{version}`` and ``{hardware}``."""
    message = "op_data_probe must be a relative path template over {version} and {hardware}"
    if not isinstance(probe, str):
        raise ValueError(message)
    try:
        relative = probe.format(version=version, hardware=hardware)
    except (KeyError, IndexError, ValueError, AttributeError) as exc:
        raise ValueError(message) from exc
    if not relative or relative.startswith("/") or "\\" in relative or ".." in relative.split("/"):
        raise ValueError(message)
    return relative


def _op_data_root():
    """Where the evaluated wheel reads operation tables.

    A wheel from the pinned-dataset release composes its root from the dataset. Older release wheels (for example
    ``release/0.14.0``) have no ``aisim_core.data.default_systems`` and package their tables, so read those.
    """
    try:
        default_systems = runtime_module("aisim_core.data.default_systems")
    except ImportError:
        return importlib.resources.files(runtime_module("aisim_core")) / "systems/data"
    return Path(default_systems.default_systems_path()) / "data"


def predict(config_path, output):
    started = time.monotonic()
    # Branch wheels have different capabilities. Import inside this isolated
    # boundary so an older wheel produces an explicit unsupported outcome.
    try:
        api = runtime_module("aisim")
        compiler = runtime_module("aisim.compiler")
        database = runtime_module("aisim_core.sdk.perf_database")
        dashboard = runtime_module("aisim.replay.dashboard")
        requirements = api.ReplayOutputRequirements(
            include_raw_report=True, capture_per_request=True, capture_telemetry=True
        )
    except (ImportError, AttributeError, TypeError):
        return {"outcome": "unsupported", "reason": "replay_telemetry_unavailable"}
    config = json.loads(config_path.read_text())
    engine = config["engine"]
    pinned = config.pop("prediction_database_version", None)
    host_cpu = config.pop("serving_host_cpu", None)
    # The early availability probe names one operation table. Without this key it is the reviewed B300 GLM/Qwen3.5
    # table; a config for another model or system names its own (``{version}``, ``{hardware}``), or null for none, and
    # then unavailable data surfaces from the replay itself.
    probe = config.pop("op_data_probe", LEGACY_PROBE)
    version = pinned or database.get_latest_database_version(system=engine["hardware"], backend=engine["backend"])
    if not version:
        return {"outcome": "unsupported", "reason": "database_unavailable"}
    if pinned:
        # A reviewed pin names the collection the accuracy baselines were scored on. It leaves the
        # query slots when newer collections are promoted and stays readable as a raw data
        # coordinate; this process serves one prediction, so the opt-in reaches nothing else.
        os.environ["AIC_ALLOW_UNLISTED_VERSIONS"] = "1"
    engine["backend_version"] = version
    relative = data_file = None
    if probe is not None:
        try:
            data_root = _op_data_root()
        except ImportError:
            return {"outcome": "unsupported", "reason": "database_unavailable", "prediction_backend_version": version}
        if probe is LEGACY_PROBE:
            relative = (
                f"b300_sxm/sparse_attention/sglang/{version}/dsa_generation_module_perf.parquet"
                if engine["backend"] == "sglang"
                else f"b300_sxm/attention/vllm/{version}/context_attention_perf.parquet"
            )
        else:
            relative = probe_path(probe, version, engine["hardware"])
        data_file = data_root / relative
        if not data_file.is_file():
            return {"outcome": "unsupported", "reason": "database_unavailable", "prediction_backend_version": version}
    parsed = api.CorePredictionConfig.model_validate(config)
    # AgentX replays real chat requests: apply the measured serving-path CPU overhead where the wheel has it, only
    # when the operator stated the serving nodes' host CPU (no receipt records it; the SKU does not determine it).
    overhead = (
        {"cpu_overhead_endpoint": "chat", "cpu_overhead_host_cpu": host_cpu}
        if host_cpu is not None
        and "cpu_overhead_host_cpu" in inspect.signature(compiler.prediction_to_replay_spec).parameters
        else {}
    )
    if host_cpu is not None and not overhead:
        # An older wheel would drop the CPU model and replay without any host cost, silently.
        return {
            "outcome": "unsupported",
            "reason": "host_cost_lookup_unavailable",
            "prediction_backend_version": version,
        }
    spec = compiler.prediction_to_replay_spec(parsed, **overhead)
    factory = api.EngineReplayRunnerFactory()
    try:
        factory.capabilities().require_compatible(spec)
    except (ValueError, NotImplementedError):
        return {
            "outcome": "unsupported",
            "reason": "replay_capability_unavailable",
            "prediction_backend_version": version,
        }
    (output / "resolved-config.json").write_text(json.dumps(parsed.model_dump(mode="json"), allow_nan=False))
    compiled = asdict(spec)
    (output / "compiled-replay.json").write_text(json.dumps(compiled, allow_nan=False))
    host_cost = None
    if host_cpu is not None:
        # Without a configured or measured tokenization stage the point would score without required host costs.
        stage = compiled["backend_deployment"].get("tokenization")
        if stage is None:
            return {"outcome": "unsupported", "reason": "host_cost_unavailable", "prediction_backend_version": version}
        extra = compiled["backend_deployment"].get("extra_cpu_overhead")
        configured_extra = engine.get("extra_cpu_overhead")
        from_lookup = ["tokenization"] if engine.get("tokenization") is None else []
        if extra is not None and (
            configured_extra is None
            or (set(configured_extra) == {"jitter_ms"} and (extra["base_ms"] or extra["per_input_token_ms"]))
        ):
            from_lookup.append("extra_cpu_overhead")
        host_cost = {
            "serving_host_cpu": host_cpu,
            "from_lookup": from_lookup,
            "tokenization": stage,
            "extra_cpu_overhead": extra,
        }
    context_path = output / "feature-context.json"
    context = json.loads(context_path.read_text()) if context_path.exists() else None
    architecture, dspark_architectures = None, None
    if context is not None:
        try:
            utils = runtime_module("aisim_core.sdk.utils")
            common = runtime_module("aisim_core.sdk.common")
            architecture = utils.get_model_config_from_model_path(parsed.engine.model).get("architecture")
        except (ImportError, AttributeError):
            return {
                "outcome": "unsupported",
                "reason": "replay_telemetry_unavailable",
                "prediction_backend_version": version,
            }
        dspark_architectures = getattr(common, "DSPARK_ARCHITECTURES", None)
        features = build_features(
            parsed, spec, {}, context, architecture=architecture, dspark_architectures=dspark_architectures
        )
        (output / "simulation-features.json").write_text(json.dumps(features, allow_nan=False))
    runner = factory.create(worker_id=0)
    try:
        result = runner.run(spec, output_requirements=requirements)
    finally:
        runner.close()
    native = result.metadata["native_report"]
    if context is not None:
        features = build_features(
            parsed, spec, native, context, architecture=architecture, dspark_architectures=dspark_architectures
        )
        (output / "simulation-features.json").write_text(json.dumps(features, allow_nan=False))
    (output / "native.json").write_text(json.dumps(native, allow_nan=False))
    (output / "config.json").write_text(json.dumps(config, allow_nan=False))
    payload = dashboard.build_replay_dashboard_data(native, native["telemetry"], config=config)
    (output / "dashboard.json").write_text(json.dumps(payload, allow_nan=False))
    op_data = (
        [{"file": relative, "sha256": hashlib.sha256(data_file.read_bytes()).hexdigest()}]
        if data_file is not None and data_file.is_file()
        else []
    )
    return {
        "outcome": "completed",
        "reason": None,
        "prediction_backend_version": version,
        "wall_seconds": time.monotonic() - started,
        "op_data": op_data,
        **({} if host_cost is None else {"host_cost": host_cost}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        outcome = predict(args.config, args.output)
    except Exception as exc:
        # Detailed diagnostics remain encrypted, never copied into public labels.
        (args.output / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        outcome = {"outcome": "failed", "reason": "replay_failed"}
    (args.output / "outcome.json").write_text(json.dumps(outcome))
