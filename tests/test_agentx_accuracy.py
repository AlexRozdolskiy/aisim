# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AgentX arithmetic, complete accounting, and public publication boundaries."""

import hashlib
import io
import json
import os
import posixpath
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.e2e_accuracy import agentx_predict
from scripts.e2e_accuracy.agentx_contract import (
    SUMMARY_SCHEMA,
    aggregate,
    canonical,
    cohort,
    driver_digest,
    native_completion_qualified,
    score,
    validate_result,
)
from scripts.e2e_accuracy.run_agentx_accuracy import artifact, normalize_native
from scripts.pages.agentx_pages import unpack, validate_bundle
from scripts.release import package_identity


@pytest.fixture(autouse=True)
def op_level_only(monkeypatch):
    """These tests cover op-based publications; learned rows are covered in test_agentx_metrics.py."""
    import scripts.e2e_accuracy.run_agentx_accuracy as runner

    monkeypatch.setattr(runner, "STEP_CAPTURES", {})


def observation(key="a", **values):
    return {
        "key": key,
        "phase": "profile",
        "status": "completed",
        "start_ms": 0,
        "end_ms": 1000,
        "input_length": 10,
        "output_length": 100,
        "ttft_ms": 100,
        "tpot_ms": 10,
        **values,
    }


def current(run):
    """A result as the current driver writes it: op-based, with metrics and CPU-overhead fields."""
    from scripts.e2e_accuracy.agentx_metrics import request_metrics

    summary = [item for item in run.get("config_summary", []) if item["name"] != "Estimation"]
    run.update(
        performance_model="op_level",
        config_summary=[*summary, {"name": "Estimation", "value": "op_level"}],
        accuracy_metrics={**request_metrics(run["pairs"]), "step": None},
        cpu_overhead=None,
    )
    return run


def result(**changes):
    value = {
        "id": "agentx-446063",
        "category": "agentx",
        "model": "nvidia/GLM-5.3-NVFP4",
        "hardware": "B300",
        "backend": "sglang",
        "measured_backend_version": "0.5.20",
        "precision": "NVFP4",
        "tensor_parallel": 8,
        "lanes": 1,
        "initial_input_tokens": None,
        "cache_state": "recorded",
        "repeat": 0,
        "benchmark_url": None,
        "source_run_url": None,
        "boundary": "successful_profile_span",
        "measured_requests": 1,
        "outcome": "completed",
        "reason": None,
        "prediction_backend_version": "0.5.21",
        "cache_alignment": None,
        "config_summary": [],
        "report": None,
        **score(
            [observation()],
            [observation(ttft_ms=120, tpot_ms=15)],
            "successful_profile_span",
        ),
    }
    value.update(changes)
    return value


def simulation_record(identity="agentx-446063", revision="a" * 40, dataset="b" * 40):
    from scripts.e2e_accuracy.simulation_features import unavailable

    record = unavailable(
        {"benchmark_id": identity, "evaluated_revision": revision, "dataset_revision": dataset}, result(), "disabled"
    )
    record.update(execution_mode="offline", configuration_sha256="c" * 64)
    record["roles"][0].update(backend_version="0.5.21", compiled_sha256="d" * 64)
    return record


def bundle(run=None):
    run = result() if run is None else run
    snapshot = {
        "branch": "main",
        "commit_sha": "a" * 40,
        "dataset_revision": "b" * 40,
        "wheel_sha256": "c" * 64,
        "driver_sha256": "e" * 64,
        "cohort_sha256": "d" * 64,
        "run_id": "123",
        "run_attempt": 1,
        "preview": False,
        "completed_at": "2026-11-02T00:00:00+00:00",
    }
    summary_run = {k: v for k, v in run.items() if k not in {"pairs", "report"}}
    summary_run["detail_path"] = f"details/{run['id']}.json"
    files = {
        "summary.json": canonical({"schema": SUMMARY_SCHEMA, "snapshot": snapshot, "runs": [summary_run]}),
        summary_run["detail_path"]: canonical({"schema": SUMMARY_SCHEMA, "snapshot": snapshot, **run}),
    }
    seal(files, snapshot)
    return files


def seal(files, snapshot=None):
    snapshot = snapshot or json.loads(files["summary.json"])["snapshot"]
    files["qualification.json"] = canonical(
        {
            "schema": "aisimulate.agentx.qualification.v1",
            "status": "complete",
            "snapshot": snapshot,
            "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items() if k != "qualification.json"},
        }
    )


@pytest.mark.parametrize(
    "corruption", ["later_identity", "later_provenance", "earlier_accounting", "later_feature_parameters"]
)
def test_incomplete_silicon_evidence_cannot_hide_bundle_corruption(corruption):
    from test_benchmark_features import silicon_metadata

    features = silicon_metadata("incomplete-silicon")
    features["features"][0].update(state="unknown", evidence=[])
    first = result(id="incomplete-silicon", category="self_collected", feature_metadata=features)
    second = result(id="later-result")
    if corruption == "later_feature_parameters":
        offload = next(row for row in features["features"] if row["id"] == "cache.g2")
        offload["parameters"] = [{"name": "scope", "value": "local"}]
        expected_error = "Resolved offload scope required"
    elif corruption == "earlier_accounting":
        first["request_errors"]["ttft_ms"]["count"] += 1
        expected_error = "Request denominator does not reconcile"
    elif corruption == "later_provenance":
        second["simulation_features"] = simulation_record("later-result", revision="f" * 40)
        expected_error = "Simulation features differ"
    else:
        expected_error = "overview and detail disagree"
    files = bundle(first)
    other = bundle(second)
    summary = json.loads(files["summary.json"])
    summary["runs"].extend(json.loads(other["summary.json"])["runs"])
    files["summary.json"] = canonical(summary)
    detail = json.loads(other["details/later-result.json"])
    if corruption == "later_identity":
        detail["lanes"] += 1
    files["details/later-result.json"] = canonical(detail)
    seal(files)
    with pytest.raises(ValueError, match=expected_error):
        validate_bundle(files)


def test_macro_points_micro_requests_and_no_error_of_means():
    a = score([observation()], [observation(ttft_ms=200)], "successful_profile_span")
    b = score(
        [observation(str(i), ttft_ms=1000) for i in range(3)],
        [observation(str(i), ttft_ms=1000) for i in range(3)],
        "successful_profile_span",
    )
    combined = aggregate([a, b])
    assert combined["point_errors"]["ttft_ms"] == 50
    assert combined["request_errors"]["ttft_ms"] == {
        "mape": 25,
        "count": 4,
        "sum_ape": 100,
    }
    assert combined["coverage"]["measured"] == 4


@pytest.mark.parametrize("namespace", ["aisim", "aisimulate"])
@pytest.mark.parametrize("pinned", [False, True])
def test_predict_completes_without_the_legacy_sdk_alias(tmp_path, monkeypatch, namespace, pinned):
    """Exercise the worker and real namespace resolver with only the canonical database module available."""
    version = "0.31.0"
    config = {"engine": {"backend": "vllm", "hardware": "b300_sxm"}, "op_data_probe": None}
    if pinned:
        config["prediction_database_version"] = version
    path = tmp_path / "input.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "replay"
    output.mkdir()
    events = []

    @dataclass
    class Spec:
        backend_deployment: dict

    def latest(*, system, backend):
        assert not pinned, "A reviewed pin must not query the current database slot"
        assert (system, backend) == ("b300_sxm", "vllm")
        events.append("database")
        return version

    def parse(value):
        assert value == {"engine": {**config["engine"], "backend_version": version}}
        return SimpleNamespace(engine=SimpleNamespace(**value["engine"]), model_dump=lambda **_: value)

    native = {"telemetry": {"requests": []}}

    def replay(spec, output_requirements):
        assert spec.backend_deployment == {"backend_version": version}
        assert output_requirements == {
            "include_raw_report": True,
            "capture_per_request": True,
            "capture_telemetry": True,
        }
        events.append("replay")
        return SimpleNamespace(metadata={"native_report": native})

    runner = SimpleNamespace(run=replay, close=lambda: events.append("close"))
    modules = {
        namespace: SimpleNamespace(
            ReplayOutputRequirements=lambda **kwargs: kwargs,
            CorePredictionConfig=SimpleNamespace(model_validate=parse),
            EngineReplayRunnerFactory=lambda: SimpleNamespace(
                capabilities=lambda: SimpleNamespace(require_compatible=lambda _: None), create=lambda **_: runner
            ),
        ),
        namespace + ".compiler": SimpleNamespace(
            prediction_to_replay_spec=lambda parsed: Spec({"backend_version": parsed.engine.backend_version})
        ),
        namespace + "_core.sdk.perf_database": SimpleNamespace(get_latest_database_version=latest),
        namespace + ".replay.dashboard": SimpleNamespace(build_replay_dashboard_data=lambda *a, **k: {"fixture": True}),
    }
    imported = []
    original_import = package_identity.importlib.import_module

    def import_module(name, *args, **kwargs):
        if name.split(".")[0] not in {"aisim", "aisim_core", "aisimulate", "aisimulate_core"}:
            return original_import(name, *args, **kwargs)
        imported.append(name)
        if name in modules:
            return modules[name]
        root = name.split(".")[0]
        raise ModuleNotFoundError(name, name=root if root not in modules else name)

    monkeypatch.setattr(package_identity.importlib, "import_module", import_module)
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "0")
    result = agentx_predict.predict(path, output)
    assert result["outcome"] == "completed"
    assert result["prediction_backend_version"] == version
    assert events == (["database"] if not pinned else []) + ["replay", "close"]
    assert namespace + "_core.sdk.perf_database" in imported
    assert not any(name in imported for name in ("aisim.sdk.perf_database", "aisimulate.sdk.perf_database"))
    assert json.loads((output / "native.json").read_text()) == native
    assert json.loads((output / "dashboard.json").read_text()) == {"fixture": True}
    assert json.loads((output / "resolved-config.json").read_text())["engine"]["backend_version"] == version


@pytest.mark.parametrize("backend,version", [("sglang", "0.5.21"), ("vllm", "0.31.0")])
def test_reviewed_database_pin_overrides_current_slot_and_never_borrows_data(tmp_path, monkeypatch, backend, version):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "engine": {
                    "backend": backend,
                    "backend_version": "measured",
                    "hardware": "B300",
                },
                "prediction_database_version": version,
            }
        )
    )
    captured = []

    def parsed(value):
        captured.append(value)
        return value

    def unsupported(spec):
        raise NotImplementedError("Older wheel has no replay capability")

    api = SimpleNamespace(
        ReplayOutputRequirements=lambda **kwargs: kwargs,
        CorePredictionConfig=SimpleNamespace(model_validate=parsed),
        EngineReplayRunnerFactory=lambda: SimpleNamespace(
            capabilities=lambda: SimpleNamespace(require_compatible=unsupported)
        ),
    )
    modules = {
        "aisim": api,
        "aisim_core": SimpleNamespace(),
        "aisim.compiler": SimpleNamespace(prediction_to_replay_spec=lambda value: value),
        # No get_latest_database_version: the reviewed pin must take precedence.
        "aisim_core.sdk.perf_database": SimpleNamespace(),
        "aisim.replay.dashboard": SimpleNamespace(),
        # The predictor reads operation data from the default systems root; point it at the fixture
        # instead of downloading the pinned dataset.
        "aisim_core.data.default_systems": SimpleNamespace(default_systems_path=lambda: tmp_path / "systems"),
    }
    # predict() runs as its own process; here the opt-in it sets must not outlive the test.
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "0")
    monkeypatch.setattr(agentx_predict, "runtime_module", modules.__getitem__)
    missing = agentx_predict.predict(config, tmp_path)
    assert missing["reason"] == "database_unavailable"
    assert missing["prediction_backend_version"] == version
    assert not captured
    # The pinned collection stays readable after newer collections take the query slots.
    assert os.environ["AIC_ALLOW_UNLISTED_VERSIONS"] == "1"

    relative = (
        f"sparse_attention/sglang/{version}/dsa_generation_module_perf.parquet"
        if backend == "sglang"
        else f"attention/vllm/{version}/context_attention_perf.parquet"
    )

    # A release wheel from before the dataset cutover (release/0.14.0) has no default_systems module and packages
    # its operation tables, so the evaluator keeps reading those instead of reporting the database unavailable.
    def without_default_systems(name):
        if name == "aisim_core.data.default_systems":
            raise ModuleNotFoundError("Older wheel has no default systems root")
        return modules[name]

    legacy = tmp_path / "legacy-wheel"
    monkeypatch.setattr(agentx_predict, "runtime_module", without_default_systems)
    monkeypatch.setattr(agentx_predict.importlib.resources, "files", lambda _: legacy)
    assert agentx_predict.predict(config, tmp_path) == missing  # no tables there either
    packaged = legacy / "systems/data/b300_sxm" / relative
    packaged.parent.mkdir(parents=True)
    packaged.write_bytes(b"packaged fixture data")
    result = agentx_predict.predict(config, tmp_path)
    assert result["reason"] == "replay_capability_unavailable"  # past the data check, stopped by the stub capability
    assert captured[0]["engine"]["backend_version"] == version
    captured.clear()

    monkeypatch.setattr(agentx_predict, "runtime_module", modules.__getitem__)
    data = tmp_path / "systems/data/b300_sxm" / relative
    data.parent.mkdir(parents=True)
    data.write_bytes(b"fixture data")
    result = agentx_predict.predict(config, tmp_path)
    assert result["reason"] == "replay_capability_unavailable"
    assert captured[0]["engine"]["backend_version"] == version
    assert "prediction_database_version" not in captured[0]


@pytest.mark.parametrize("host_cpu", [None, "Intel(R) Xeon(R) Platinum 8559C"])
def test_measured_cpu_overhead_needs_the_stated_serving_host_cpu(tmp_path, monkeypatch, host_cpu):
    config = {
        "engine": {
            "backend": "vllm",
            "backend_version": "measured",
            "hardware": "b300_sxm",
        }
    }
    if host_cpu is not None:
        config["serving_host_cpu"] = host_cpu
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**config, "prediction_database_version": "0.31.0"}))
    data = tmp_path / "systems/data/b300_sxm/attention/vllm/0.31.0/context_attention_perf.parquet"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"fixture data")
    calls = []

    def compile_spec(value, cpu_overhead_endpoint=None, cpu_overhead_host_cpu=None):
        calls.append((value, cpu_overhead_endpoint, cpu_overhead_host_cpu))
        return value

    def unsupported(spec):
        raise NotImplementedError("stub capability")

    modules = {
        "aisim": SimpleNamespace(
            ReplayOutputRequirements=lambda **kwargs: kwargs,
            CorePredictionConfig=SimpleNamespace(model_validate=lambda value: value),
            EngineReplayRunnerFactory=lambda: SimpleNamespace(
                capabilities=lambda: SimpleNamespace(require_compatible=unsupported)
            ),
        ),
        "aisim_core": SimpleNamespace(),
        "aisim.compiler": SimpleNamespace(prediction_to_replay_spec=compile_spec),
        "aisim_core.sdk.perf_database": SimpleNamespace(),
        "aisim.replay.dashboard": SimpleNamespace(),
        "aisim_core.data.default_systems": SimpleNamespace(default_systems_path=lambda: tmp_path / "systems"),
    }
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "0")
    monkeypatch.setattr(agentx_predict, "runtime_module", modules.__getitem__)
    assert agentx_predict.predict(path, tmp_path)["reason"] == "replay_capability_unavailable"
    [(parsed, endpoint, cpu)] = calls
    assert "serving_host_cpu" not in parsed
    # The SKU alone never implies a host CPU: without a stated one, nothing is measured in.
    assert (endpoint, cpu) == ((None, None) if host_cpu is None else ("chat", host_cpu))


def stubbed_host_cost_predict(tmp_path, monkeypatch, *, compiled, engine=None, lookup_parameter=True):
    """Run ``predict`` with a host CPU stated, on a stub wheel whose compiler returns ``compiled`` as the deployment."""
    config = {
        "engine": {"backend": "vllm", "hardware": "b300_sxm", **(engine or {})},
        "serving_host_cpu": "Intel(R) Xeon(R) Platinum 8559C",
        "prediction_database_version": "0.31.0",
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    data = tmp_path / "systems/data/b300_sxm/attention/vllm/0.31.0/context_attention_perf.parquet"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"fixture data")

    def with_lookup(value, cpu_overhead_endpoint=None, cpu_overhead_host_cpu=None):
        return {"backend_deployment": compiled}

    def without_lookup(value):
        return {"backend_deployment": compiled}

    native = {"telemetry": {"requests": []}}
    runner = SimpleNamespace(run=lambda spec, output_requirements: SimpleNamespace(metadata={"native_report": native}))
    runner.close = lambda: None
    modules = {
        "aisim": SimpleNamespace(
            ReplayOutputRequirements=lambda **kwargs: kwargs,
            CorePredictionConfig=SimpleNamespace(
                model_validate=lambda value: SimpleNamespace(model_dump=lambda **_: value)
            ),
            EngineReplayRunnerFactory=lambda: SimpleNamespace(
                capabilities=lambda: SimpleNamespace(require_compatible=lambda _: None), create=lambda worker_id: runner
            ),
        ),
        "aisim_core": SimpleNamespace(),
        "aisim.compiler": SimpleNamespace(
            prediction_to_replay_spec=with_lookup if lookup_parameter else without_lookup
        ),
        "aisim_core.sdk.perf_database": SimpleNamespace(),
        "aisim.replay.dashboard": SimpleNamespace(build_replay_dashboard_data=lambda *a, **k: {}),
        "aisim_core.data.default_systems": SimpleNamespace(default_systems_path=lambda: tmp_path / "systems"),
    }
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "0")
    monkeypatch.setattr(agentx_predict, "runtime_module", modules.__getitem__)
    monkeypatch.setattr(agentx_predict, "asdict", lambda value: value)
    return agentx_predict.predict(path, tmp_path)


TOKENIZATION = {"workers": 6, "base_ms": 0.0, "per_input_token_ms": 0.0014}
EXTRA = {"base_ms": 6.2, "per_input_token_ms": 0.0002}


def test_a_stated_host_cpu_with_a_measured_deployment_records_the_host_cost_the_replay_used(tmp_path, monkeypatch):
    result = stubbed_host_cost_predict(
        tmp_path, monkeypatch, compiled={"tokenization": TOKENIZATION, "extra_cpu_overhead": EXTRA}
    )
    assert result["outcome"] == "completed"
    assert result["host_cost"] == {
        "serving_host_cpu": "Intel(R) Xeon(R) Platinum 8559C",
        "from_lookup": ["tokenization", "extra_cpu_overhead"],
        "tokenization": TOKENIZATION,
        "extra_cpu_overhead": EXTRA,
    }


def test_a_stated_host_cpu_the_lookup_cannot_match_is_unsupported_not_scored_without_host_cost(tmp_path, monkeypatch):
    result = stubbed_host_cost_predict(
        tmp_path, monkeypatch, compiled={"tokenization": None, "extra_cpu_overhead": None}
    )
    assert result["outcome"] == "unsupported" and result["reason"] == "host_cost_unavailable"
    assert "host_cost" not in result


def test_a_stated_host_cpu_is_not_silently_dropped_by_a_wheel_without_the_lookup(tmp_path, monkeypatch):
    result = stubbed_host_cost_predict(
        tmp_path,
        monkeypatch,
        compiled={"tokenization": TOKENIZATION, "extra_cpu_overhead": None},
        lookup_parameter=False,
    )
    assert result["outcome"] == "unsupported" and result["reason"] == "host_cost_lookup_unavailable"


def test_a_caller_set_tokenization_wins_over_the_lookup_and_is_not_reported_as_looked_up(tmp_path, monkeypatch):
    result = stubbed_host_cost_predict(
        tmp_path,
        monkeypatch,
        compiled={"tokenization": TOKENIZATION, "extra_cpu_overhead": None},
        engine={"tokenization": {"workers": 6, "base_ms": 0.0, "per_input_token_us": 1.4}},
    )
    assert result["outcome"] == "completed" and result["host_cost"]["from_lookup"] == []


@pytest.fixture
def synthetic_host_cost(tmp_path, monkeypatch):
    """A local SGLang host-cost dataset with synthetic, exactly linear timings; no serving measurements."""
    pytest.importorskip("aisim._runtime")
    from aisim_core.data import DatasetIndex, Manifest
    from aisim_core.data.host_cost import register_entries, write_entry, write_unqueued_entry

    cpu, model = "fixture CPU", "Qwen/Qwen3-0.6B"
    root, run = tmp_path / "host-cost", tmp_path / "host-run"
    (root / "catalog").mkdir(parents=True)
    (root / "catalog/dataset.json").write_text(
        DatasetIndex(
            schema_version="aisim-dataset-index/v1", dataset_id="test/host-cost", categories={}
        ).model_dump_json(by_alias=True)
    )
    run.mkdir()
    (run / "environment.json").write_text(
        json.dumps(
            {
                "framework": "sglang",
                "framework_version": "0.5.23",
                "tokenizer_key": "qwen3",
                "model": model,
                "tokenizer_class": "Tokenizer",
                "tokenizer_is_fast": True,
                "tokenizer_workers": 6,
                "host": {"cpu_model": cpu, "cpu_threads": 24},
            }
        )
    )
    (run / "rows.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "request": i,
                    "tokens": i * 1000,
                    "body_kb": 1.0,
                    "json_ms": 0.0,
                    "validate_ms": 0.0,
                    "template_ms": 0.0,
                    "encode_ms": i * 1.4,
                }
            )
            + "\n"
            for i in range(1, 61)
        )
    )
    tokenizer = write_entry(root, run, system="b300_sxm", model=model, gpu_time=None)
    unqueued = write_unqueued_entry(
        root,
        framework="sglang",
        version="0.5.23",
        system="b300_sxm",
        endpoint="chat",
        model=model,
        runs=[{"run": "synthetic", "base_ms": 6.2, "total_per_input_token_us": 1.6}],
        tokenizer_manifest=Manifest.model_validate_json((root / tokenizer).read_bytes()),
        method={"measure": "synthetic test fixture"},
    )
    register_entries(root, [tokenizer, unqueued])
    monkeypatch.setenv("AISIM_HOST_COST_LOCAL", str(root))
    return cpu, model


@pytest.mark.parametrize("case", ["matched", "unmatched_cpu", "explicit", "jitter_only"])
def test_predict_compiles_and_reports_real_sglang_host_cost(tmp_path, monkeypatch, synthetic_host_cost, case):
    import aisim
    from aisim.replay import dashboard

    cpu, model = synthetic_host_cost
    engine = {
        "model": model,
        "hardware": "b300_sxm",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "workers": {"aggregated": {"timing": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1}}},
    }
    if case == "explicit":
        engine["tokenization"] = {"workers": 2, "base_ms": 3, "per_input_token_us": 4}
    if case == "jitter_only":
        engine["extra_cpu_overhead"] = {"jitter_ms": 2.0}
    if case == "unmatched_cpu":
        cpu = "another CPU"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {"engine": engine, "serving_host_cpu": cpu, "prediction_database_version": "0.5.23", "op_data_probe": None}
        )
    )
    native = {"telemetry": {"requests": []}}
    runner = SimpleNamespace(
        run=lambda spec, output_requirements: SimpleNamespace(metadata={"native_report": native}), close=lambda: None
    )
    monkeypatch.setattr(
        aisim,
        "EngineReplayRunnerFactory",
        lambda: SimpleNamespace(
            capabilities=lambda: SimpleNamespace(require_compatible=lambda _: None), create=lambda worker_id: runner
        ),
    )
    monkeypatch.setattr(dashboard, "build_replay_dashboard_data", lambda *a, **k: {})
    result = agentx_predict.predict(config, tmp_path)
    compiled = json.loads((tmp_path / "compiled-replay.json").read_text())["backend_deployment"]
    if case == "unmatched_cpu":
        assert (result["outcome"], result["reason"]) == ("unsupported", "host_cost_unavailable")
        assert compiled["tokenization"] is None and compiled["extra_cpu_overhead"] is None
        assert "host_cost" not in result
    else:
        expected_tokenization = (
            {"workers": 2, "base_ms": 3, "per_input_token_ms": 0.004} if case == "explicit" else TOKENIZATION
        )
        expected_extra = {**EXTRA, "jitter_ms": 2.0} if case == "jitter_only" else EXTRA
        assert result["outcome"] == "completed"
        assert compiled["tokenization"] == pytest.approx(expected_tokenization)
        assert compiled["extra_cpu_overhead"] == pytest.approx(expected_extra)
        assert result["host_cost"] == {
            "serving_host_cpu": cpu,
            "from_lookup": ["extra_cpu_overhead"] if case == "explicit" else ["tokenization", "extra_cpu_overhead"],
            "tokenization": compiled["tokenization"],
            "extra_cpu_overhead": compiled["extra_cpu_overhead"],
        }


@pytest.mark.parametrize("missing", ["utils", "common", "lookup"])
def test_optional_wheel_feature_capabilities_report_unsupported(tmp_path, monkeypatch, missing):
    parsed = SimpleNamespace(engine=SimpleNamespace(model="test/model"), model_dump=lambda **_: {})
    api = SimpleNamespace(
        ReplayOutputRequirements=lambda **_: {},
        CorePredictionConfig=SimpleNamespace(model_validate=lambda _: parsed),
        EngineReplayRunnerFactory=lambda: SimpleNamespace(
            capabilities=lambda: SimpleNamespace(require_compatible=lambda _: None)
        ),
    )
    modules = {
        "aisim": api,
        "aisim_core": SimpleNamespace(),
        "aisim.compiler": SimpleNamespace(prediction_to_replay_spec=lambda _: {}),
        "aisim_core.sdk.perf_database": SimpleNamespace(),
        "aisim.replay.dashboard": SimpleNamespace(),
        "aisim_core.sdk.utils": SimpleNamespace()
        if missing == "lookup"
        else SimpleNamespace(get_model_config_from_model_path=lambda _: {}),
        "aisim_core.sdk.common": SimpleNamespace(),
        "aisim_core.data.default_systems": SimpleNamespace(default_systems_path=lambda: tmp_path / "systems"),
    }

    def import_module(name):
        if name == "aisim_core.sdk." + missing:
            raise ModuleNotFoundError(name)
        return modules[name]

    monkeypatch.setattr(agentx_predict, "runtime_module", import_module)
    monkeypatch.setattr(agentx_predict, "asdict", lambda value: value)
    data = tmp_path / "systems/data/b300_sxm/attention/vllm/0.31.0/context_attention_perf.parquet"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"synthetic op-data")
    config = tmp_path / "config.json"
    config.write_bytes(
        canonical({"engine": {"backend": "vllm", "hardware": "B300"}, "prediction_database_version": "0.31.0"})
    )
    (tmp_path / "feature-context.json").write_text("{}")
    assert agentx_predict.predict(config, tmp_path) == {
        "outcome": "unsupported",
        "reason": "replay_telemetry_unavailable",
        "prediction_backend_version": "0.31.0",
    }


def test_historical_driver_digest_preserves_the_original_file_closure():
    names = (
        "agentx_contract.py",
        "agentx_predict.py",
        "run_agentx_accuracy.py",
        "run_e2e_accuracy.py",
    )
    files = {"scripts/e2e_accuracy/" + name: name.encode() for name in names}
    expected = hashlib.sha256(
        canonical({name: hashlib.sha256(name.encode()).hexdigest() for name in names})
    ).hexdigest()
    assert driver_digest(files.__getitem__) == expected


def test_driver_digest_includes_runtime_namespace_selection():
    root = Path(__file__).resolve().parents[1]

    def changed(name):
        content = (root / name).read_bytes()
        return content + b"\n# changed namespace policy\n" if name == "scripts/release/package_identity.py" else content

    assert driver_digest(changed) != driver_digest()


@pytest.mark.parametrize("historical", [False, True])
def test_portable_driver_digest_tracks_cache_validation_location(historical):
    names = (
        "agentx_contract.py",
        "agentx_predict.py",
        "run_agentx_accuracy.py",
        "run_e2e_accuracy.py",
        "agentx_inputs.py",
    )
    files = {"scripts/e2e_accuracy/" + name: name.encode() for name in names}
    files["scripts/e2e_accuracy/agentx_contract.py"] = b'"agentx_inputs.py"'
    if historical:
        names += ("../../benchmarks/evidence/accuracy/qwen-weka/cache_probe.py",)
        files["scripts/e2e_accuracy/agentx_inputs.py"] = b"importlib.util.spec_from_file_location"
        files["benchmarks/evidence/accuracy/qwen-weka/cache_probe.py"] = b"historical geometry"
    expected = hashlib.sha256(
        canonical(
            {
                name: hashlib.sha256(files[posixpath.normpath("scripts/e2e_accuracy/" + name)]).hexdigest()
                for name in names
            }
        )
    ).hexdigest()
    assert driver_digest(files.__getitem__) == expected


def cutoff_native():
    return {
        "agentic_profile": {
            "profile_start_ms": 0,
            "admission_cutoff_ms": 600_000,
            "response_grace_deadline_ms": 630_000,
            "finished_at_ms": 630_000,
            "cancel_drain_deadline_ms": 640_000,
            "admission_closed": True,
            "cancel_drain_timed_out": False,
            "client_in_flight_requests": 0,
            "issued_requests": 2,
            "successful_responses": 1,
            "canceled_requests": 1,
            "server_unsettled_requests": 1,
            "unsettled_server_requests": 1,
        },
        "telemetry": {
            "completion_status": "server_unsettled",
            "phase_boundaries": [{"phase": "profile", "end_ms": 630_000}],
            "requests": [
                {
                    "phase": "profile",
                    "uuid": "ok",
                    "dispatched_at_ms": 1,
                    "terminal_time_ms": 100,
                    "terminal_status": "completed",
                },
                {
                    "phase": "profile",
                    "uuid": "cancel",
                    "dispatched_at_ms": 590_000,
                    "terminal_time_ms": 630_000,
                    "terminal_status": "canceled",
                },
            ],
            "lifecycle": [
                {"phase": "profile", "request_uuid": "ok", "event": "quiescent"},
                {
                    "phase": "profile",
                    "request_uuid": "cancel",
                    "event": "causal_terminal",
                    "status": "canceled",
                },
            ],
        },
    }


def test_profile_cutoff_accepts_accounted_client_cancellation_without_hiding_server_work():
    native = cutoff_native()
    assert native_completion_qualified(native, "successful_profile_span")
    assert native["telemetry"]["completion_status"] == "server_unsettled"
    assert native["agentic_profile"]["server_unsettled_requests"] == 1
    assert not native_completion_qualified(native, "complete_finite_cohort")
    assert native_completion_qualified({"telemetry": {"completion_status": "completed"}}, "complete_finite_cohort")


@pytest.mark.parametrize(
    "field,value",
    [
        ("admission_closed", False),
        ("cancel_drain_timed_out", True),
        ("client_in_flight_requests", 1),
        ("issued_requests", 3),
        ("canceled_requests", 0),
        ("successful_responses", 2),
        ("server_unsettled_requests", 2),
        ("unsettled_server_requests", 0),
        ("finished_at_ms", 629_999),
        ("finished_at_ms", 640_001),
    ],
)
def test_unsettled_profile_requires_complete_accounting_and_bounded_deadlines(field, value):
    native = cutoff_native()
    native["agentic_profile"][field] = value
    assert not native_completion_qualified(native, "successful_profile_span")


@pytest.mark.parametrize(
    "case",
    [
        "missing_profile",
        "unacknowledged",
        "unsettled_completed",
        "early_cancel",
        "late_admission",
        "failure",
        "timeout",
        "failed_preparation",
    ],
)
def test_unsettled_profile_rejects_unexplained_work_and_incomplete_replays(case):
    native = cutoff_native()
    telemetry = native["telemetry"]
    if case == "missing_profile":
        native.pop("agentic_profile")
    elif case == "unacknowledged":
        telemetry["lifecycle"].pop()
    elif case == "unsettled_completed":
        telemetry["lifecycle"].pop(0)
    elif case == "early_cancel":
        telemetry["requests"][1]["terminal_time_ms"] = 629_999
    elif case == "late_admission":
        telemetry["requests"][1]["dispatched_at_ms"] = 600_000
    elif case == "failure":
        telemetry["requests"][1]["terminal_status"] = "failed"
    elif case == "timeout":
        telemetry["completion_status"] = "time_limited"
    else:
        telemetry["phase_boundaries"].append({"phase": "preparation", "completion_status": "aborted"})
    assert not native_completion_qualified(native, "successful_profile_span")


def test_every_measured_request_accounted_and_metric_denominators():
    actual = [observation(str(i)) for i in range(7)] + [observation("warm", phase="preparation")]
    actual[1]["status"] = "failed"
    actual[6].update(ttft_ms=0, tpot_ms=None)
    predicted = [
        observation("0", input_length=20),
        observation("1"),
        observation("2"),
        observation("2"),
        observation("4", status="failed"),
        observation("5", output_length=99),
        observation("6"),
        observation("extra"),
    ]
    x = score(actual, predicted, "successful_profile_span")
    assert x["coverage"] == {
        "measured": 7,
        "predicted": 8,
        "matched": 2,
        "measurement_failed": 1,
        "ambiguous_prediction": 1,
        "missing_prediction": 1,
        "prediction_failed": 1,
        "output_length_mismatch": 1,
        "unmatched_predictions": 1,
        "input_length_mismatch": 1,
    }
    assert x["request_errors"]["ttft_ms"]["count"] == x["request_errors"]["tpot_ms"]["count"] == 1
    assert len(x["pairs"]) == 7
    assert x["pairs"][6]["ttft_ms_ape"] is None


def test_units_finite_cohort_delays_and_profile_boundary():
    rows = [
        observation("1", start_ms=5000, end_ms=6000),
        observation("2", start_ms=6100, end_ms=7100),
    ]
    assert cohort(rows)["output_tokens_s"] == pytest.approx(200000 / 2100)
    assert cohort(rows[:1], complete=True, expected=2)["output_tokens_s"] is None
    assert cohort([observation(end_ms=0)])["output_tokens_s"] is None
    x = score(
        [observation(), observation("warm", phase="preparation", ttft_ms=9000)],
        [],
        "complete_finite_cohort",
    )
    assert x["silicon"]["ttft_ms"] == 100
    assert all(v is None for v in x["point_errors"].values())
    assert x["request_errors"]["ttft_ms"]["count"] == 0
    ambiguous = score([observation(), observation()], [observation()], "successful_profile_span")
    assert ambiguous["coverage"]["ambiguous_measurement"] == 2
    assert ambiguous["coverage"]["measured"] == len(ambiguous["pairs"]) == 2
    assert ambiguous["request_errors"]["ttft_ms"]["count"] == 0
    unknown = score([observation(identity_valid=False)], [observation()], "successful_profile_span")
    assert unknown["coverage"]["missing_measurement_identity"] == 1
    assert unknown["request_errors"]["ttft_ms"]["count"] == 0
    excluded = score(
        [observation(status="failed", failure_reason="context_overflow")],
        [],
        "successful_profile_span",
    )
    assert excluded["coverage"]["context_overflow"] == 1
    assert excluded["coverage"]["measured"] == 1


def test_qwen_preparation_relabel_and_native_milliseconds():
    native = {
        "telemetry": {
            "requests": [
                {
                    "request_id": "warm",
                    "phase": "profile",
                    "terminal_status": "completed",
                    "arrival_time_ms": 100,
                    "terminal_time_ms": 400,
                    "input_length": 10,
                    "output_length": 1,
                    "ttft_ms": 300,
                    "itl_ms": 0,
                }
            ]
        }
    }
    rows = normalize_native(native, [observation("warm", phase="preparation")], "self_collected")
    assert rows[0]["phase"] == "preparation"
    assert rows[0]["ttft_ms"] == 300
    assert rows[0]["tpot_ms"] is None


def test_valid_public_bundle_reconciles():
    validate_result(result())
    assert validate_bundle(bundle())["runs"][0]["coverage"]["measured"] == 1


@pytest.mark.parametrize(
    "mutation",
    ["missing", "mixed", "private", "denominator", "coverage", "path", "checksum"],
)
def test_publication_rejects_invalid_bundles(mutation):
    files = bundle()
    name = "details/agentx-446063.json"
    detail = json.loads(files[name])
    if mutation == "missing":
        del files[name]
    elif mutation == "path":
        files["../secret.json"] = b"{}"
    else:
        if mutation == "mixed":
            detail["snapshot"]["dataset_revision"] = "e" * 40
        if mutation == "private":
            detail["report"] = {"prompt": "private words"}
        if mutation == "denominator":
            detail["pairs"][0]["ttft_ms_ape"] = 0
        if mutation == "coverage":
            detail["pairs"] = []
        if mutation == "checksum":
            detail["reason"] = "changed"
        files[name] = canonical(detail)
    if mutation != "checksum":
        seal(files)
    with pytest.raises((ValueError, KeyError)):
        validate_bundle(files)


def test_private_fields_cannot_hide_in_numerical_payload():
    r = result()
    r["pairs"][0]["silicon_ttft_ms"] = {"value": "private prompt"}
    with pytest.raises(ValueError):
        validate_result(r)
    r = result(config_summary=[{"name": "Cache", "value": [1, 2, 3]}])
    with pytest.raises(ValueError):
        validate_result(r)


def test_archive_rejects_duplicate_paths_and_symlink():
    for symlink in (False, True):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            if symlink:
                info = zipfile.ZipInfo("summary.json")
                info.external_attr = 0o120777 << 16
                archive.writestr(info, "target")
            else:
                archive.writestr("summary.json", "{}")
                with pytest.warns(UserWarning, match="Duplicate name"):
                    archive.writestr("summary.json", "{}")
        with pytest.raises(ValueError):
            unpack(stream.getvalue())


def test_checksum_failure_before_replay(tmp_path):
    (tmp_path / "data.json").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        artifact(
            tmp_path,
            {"artifacts": {"trace": {"path": "data.json", "sha256": "a" * 64, "bytes": 7}}},
            "trace",
        )


def silicon_inputs(tmp_path, run, features=None):
    from scripts.e2e_accuracy.agentx_contract import IDENTITY

    source = {k: run[k] for k in IDENTITY}
    source.update(
        schema="aisimulate.agentx.benchmark.v1",
        configuration_id="cfg-" + "a" * 64,
        corpus_id=None,
    )
    from scripts.e2e_accuracy.benchmark_features import SILICON_FEATURES

    features = (
        features
        if features is not None
        else {
            "schema": "aisimulate.benchmark.features.v1",
            "benchmark_id": run["id"],
            "taxonomy": None,
            "features": [
                {
                    "id": key,
                    "state": "unknown",
                    "observed": {"state": "unknown", "count": None},
                    "evidence": [],
                    "parameters": (
                        [{"name": "scope", "value": "unknown"}]
                        if key in {"cache.g2", "cache.g3"}
                        else [
                            {"name": "method", "value": "unknown"},
                            {"name": "draft_length", "value": None},
                        ]
                        if key == "speculation"
                        else []
                    ),
                }
                for key in sorted(SILICON_FEATURES)
            ],
        }
    )
    category = "official" if run["category"] == "agentx" else "self-collected"
    base = (
        tmp_path
        / f"data/e2e/agentx/{category}/model/B300/sglang/version/tp8/{source['configuration_id']}/active/{run['id']}"
    )
    base.mkdir(parents=True)
    source["artifacts"] = {}
    for role, value in {
        "feature_receipt": {"settings": {"synthetic": True}},
        "feature_metadata": features,
        "configuration": {
            "schema": "aisimulate.agentx.silicon-config.v1",
            "identity": {
                k: run[k]
                for k in (
                    "model",
                    "hardware",
                    "backend",
                    "measured_backend_version",
                    "precision",
                    "tensor_parallel",
                )
            },
        },
        "workload": {
            "schema": "aisimulate.agentx.workload.v1",
            "benchmark_id": run["id"],
            "corpus_id": None,
        },
        "observations": [observation()],
    }.items():
        content = canonical(value)
        (base / (role + ".json")).write_bytes(content)
        source["artifacts"][role] = {
            "path": role + ".json",
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
    content = canonical(source)
    path = base / "manifest.json"
    path.write_bytes(content)
    entry = {k: source[k] for k in ("id", "category", "configuration_id")}
    entry["manifest"] = {
        "path": path.relative_to(tmp_path).as_posix(),
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }
    catalog = {"schema": "aisimulate.agentx.inputs.v1", "runs": [entry]}
    catalog["snapshot_id"] = hashlib.sha256(canonical(catalog)).hexdigest()
    catalog_path = tmp_path / "catalog/e2e/agentx.json"
    catalog_path.parent.mkdir(parents=True)
    catalog_path.write_bytes(canonical(catalog))
    return catalog


def test_qualification_requires_exact_catalog_identities(tmp_path):
    from argparse import Namespace

    from scripts.e2e_accuracy.agentx_contract import (
        driver_digest,
    )
    from scripts.e2e_accuracy.run_agentx_accuracy import qualify

    run = current(result())
    run["simulation_features"] = simulation_record()
    catalog = silicon_inputs(tmp_path, run)
    snapshot = json.loads(bundle()["summary.json"])["snapshot"]
    del snapshot["completed_at"]
    snapshot.update(cohort_sha256=catalog["snapshot_id"], driver_sha256=driver_digest())
    args = Namespace(inputs=tmp_path, shards=tmp_path, shard_count=1, output=tmp_path / "public")
    for selected in ([], [run, run], [{**run, "model": "wrong/model"}]):
        (tmp_path / "shard-0.json").write_bytes(
            canonical({"snapshot": snapshot, "learned_fpm": True, "learned_speculative": True, "runs": selected})
        )
        with pytest.raises(ValueError):
            qualify(args)
    (tmp_path / "shard-0.json").write_bytes(
        canonical({"snapshot": snapshot, "learned_fpm": True, "learned_speculative": True, "runs": [run]})
    )
    qualify(args)
    files = {p.relative_to(args.output).as_posix(): p.read_bytes() for p in args.output.rglob("*.json")}
    assert validate_bundle(files)["runs"][0]["id"] == run["id"]


def test_a_campaign_with_a_stated_serving_cpu_qualifies(tmp_path, monkeypatch):
    from argparse import Namespace

    from scripts.e2e_accuracy import run_agentx_accuracy

    run = current(result())
    run["simulation_features"] = simulation_record()
    silicon_inputs(tmp_path, run)
    cpu = "Intel(R) Xeon(R) Platinum 8559C"
    stated = []

    def run_one(root, source, directory, timeout, context, performance_model, learned, workdir, serving_host_cpu=None):
        stated.append(serving_host_cpu)
        return run

    monkeypatch.setattr(run_agentx_accuracy, "run_one", run_one)
    # Op-based only, as on a wheel without the learned FPM, so the shard holds just this result.
    monkeypatch.setattr(run_agentx_accuracy, "learned_supported", lambda: False)
    shards = tmp_path / "shards"
    common = {
        "inputs": tmp_path,
        "output": shards,
        "shard_count": 1,
        "point_timeout": 1,
        "branch": "main",
        "commit": "a" * 40,
        "revision": "b" * 40,
        "wheel": None,
        "wheel_sha256": "c" * 64,
        "run_id": "123",
        "run_attempt": 1,
        "preview": True,
        "learned_workdir": None,
    }
    run_agentx_accuracy.campaign(Namespace(**common, shard_index=0, serving_host_cpu=cpu))
    assert stated == [cpu]
    shard = json.loads((shards / "shard-0.json").read_text())
    assert shard["snapshot"]["serving_host_cpu"] == cpu
    args = Namespace(inputs=tmp_path, shards=shards, shard_count=1, output=tmp_path / "public")
    run_agentx_accuracy.qualify(args)
    files = {p.relative_to(args.output).as_posix(): p.read_bytes() for p in args.output.rglob("*.json")}
    assert validate_bundle(files, preview=True)["runs"][0]["id"] == run["id"]
    assert "serving_host_cpu" not in json.loads(files["summary.json"])["snapshot"]
    # A shard without the stated CPU cannot merge with one that has it.
    without = {**shard, "snapshot": {k: v for k, v in shard["snapshot"].items() if k != "serving_host_cpu"}}
    (shards / "shard-1.json").write_bytes(canonical(without))
    with pytest.raises(ValueError, match="different revisions"):
        run_agentx_accuracy.qualify(Namespace(**{**vars(args), "shard_count": 2, "output": tmp_path / "mixed"}))


def test_a_published_campaign_identifies_a_wheel_without_the_legacy_api(tmp_path, monkeypatch):
    from argparse import Namespace

    from scripts.e2e_accuracy import run_agentx_accuracy, run_e2e_accuracy

    # AgentX is replay only: the evaluated wheel needs the runtime, not the legacy CLI.
    members = {"aisim/_runtime.py": b"runtime", "aisim/runner.py": b"runner", "aisim_core/__init__.py": b"core"}
    installed = tmp_path / "site-packages"
    wheel = tmp_path / "aisim-test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
            (installed / name).parent.mkdir(parents=True, exist_ok=True)
            (installed / name).write_bytes(content)
    distribution = SimpleNamespace(
        locate_file=lambda name: installed / name, version="test", files=list(members), metadata={"Name": "aisim"}
    )
    monkeypatch.setattr(run_e2e_accuracy, "installed_distribution", lambda: distribution)
    original_import = run_e2e_accuracy.importlib.import_module
    imported = []

    def import_from_wheel(name, *args, **kwargs):
        if name.split(".")[0] != "aisim":
            return original_import(name, *args, **kwargs)
        imported.append(name)
        return SimpleNamespace(__file__=str(installed / (name.replace(".", "/") + ".py")))

    monkeypatch.setattr(run_e2e_accuracy.importlib, "import_module", import_from_wheel)
    assert run_e2e_accuracy.wheel_identity(wheel)["baseline_api"] is None

    run = current(result())
    run["simulation_features"] = simulation_record()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    silicon_inputs(inputs, run)
    monkeypatch.setattr(run_agentx_accuracy, "run_one", lambda *args: run)
    monkeypatch.setattr(run_agentx_accuracy, "learned_supported", lambda: False)
    wheel_sha256 = hashlib.sha256(wheel.read_bytes()).hexdigest()
    args = {
        "inputs": inputs,
        "output": tmp_path / "shards",
        "shard_count": 1,
        "shard_index": 0,
        "point_timeout": 1,
        "branch": "main",
        "commit": "a" * 40,
        "revision": "b" * 40,
        "wheel": wheel,
        "wheel_sha256": wheel_sha256,
        "run_id": "123",
        "run_attempt": 1,
        "preview": False,
        "learned_workdir": None,
        "serving_host_cpu": None,
    }
    imported.clear()
    # Missing installation metadata must fail qualification before any shard output is created.
    distribution.files = None
    with pytest.raises(ValueError, match="does not record its files"):
        run_agentx_accuracy.campaign(Namespace(**args))
    assert not args["output"].exists()
    distribution.files = list(members)
    run_agentx_accuracy.campaign(Namespace(**args))
    assert imported == ["aisim._runtime", "aisim.runner"]
    shard = json.loads((args["output"] / "shard-0.json").read_text())
    assert shard["snapshot"]["wheel_sha256"] == wheel_sha256
    assert [item["id"] for item in shard["runs"]] == [run["id"]]
    # The identity check itself is unchanged: another wheel or a tampered runtime is refused.
    with pytest.raises(ValueError, match="differs from the evaluated wheel"):
        run_agentx_accuracy.campaign(Namespace(**{**args, "wheel_sha256": "c" * 64}))
    (installed / "aisim/runner.py").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="differs from qualified wheel"):
        run_agentx_accuracy.campaign(Namespace(**args))


@pytest.mark.parametrize(
    "problem",
    [
        None,
        "missing_metadata",
        "unknown",
        "na_without_evidence",
        "broad_inventory",
        "sub_block",
        "hybrid",
        "host",
        "storage",
        "scope",
        "speculation_method",
        "speculation_length",
        "disabled_speculation",
        "unretained",
        "pointer",
        "result_drift",
    ],
)
def test_new_self_collected_publication_requires_retained_complete_receipts(tmp_path, problem):
    from argparse import Namespace

    from test_benchmark_features import metadata, silicon_metadata

    from scripts.e2e_accuracy.run_agentx_accuracy import qualify

    identity = "fresh-silicon"
    features = silicon_metadata(identity)
    indexed = {row["id"]: row for row in features["features"]}
    if problem == "unknown":
        for row in features["features"]:
            row.update(state="unknown", evidence=[])
        indexed["speculation"]["parameters"][0]["value"] = "unknown"
    elif problem == "na_without_evidence":
        for row in features["features"]:
            row.update(state="not_applicable", evidence=[])
    elif problem == "broad_inventory":
        features = metadata()
        features["benchmark_id"] = identity
    elif problem in {"sub_block", "hybrid", "host", "storage"}:
        key = {
            "sub_block": "cache.sub_block_prefix_reuse",
            "hybrid": "cache.hybrid_state",
            "host": "cache.g2",
            "storage": "cache.g3",
        }[problem]
        indexed[key]["state"] = "enabled"
        if problem in {"host", "storage"}:
            indexed[key]["parameters"] = [{"name": "scope", "value": "local"}]
    elif problem == "scope":
        indexed["cache.g2"]["parameters"][0]["value"] = "unknown"
    elif problem in {"speculation_method", "speculation_length"}:
        indexed["speculation"].update(
            state="enabled",
            parameters=[
                {"name": "method", "value": "unknown" if problem == "speculation_method" else "mtp"},
                {"name": "draft_length", "value": None if problem == "speculation_length" else 3},
            ],
        )
    elif problem == "disabled_speculation":
        indexed["speculation"]["parameters"] = [
            {"name": "method", "value": "mtp"},
            {"name": "draft_length", "value": 3},
        ]
    elif problem in {"unretained", "pointer"}:
        indexed["cache.g1_prefix"]["evidence"][0].update(
            {"sha256": "f" * 64} if problem == "unretained" else {"pointer": "/missing"}
        )
    run = current(
        result(
            id=identity,
            category="self_collected",
            feature_metadata=features,
            simulation_features=simulation_record(identity),
        )
    )
    if problem == "missing_metadata":
        del run["feature_metadata"]
    catalog = silicon_inputs(tmp_path, run, features)
    if problem == "result_drift":
        run["feature_metadata"] = json.loads(json.dumps(features))
        run["feature_metadata"]["features"][0]["state"] = "not_applicable"
    snapshot = json.loads(bundle()["summary.json"])["snapshot"]
    snapshot.update(cohort_sha256=catalog["snapshot_id"], driver_sha256=driver_digest())
    args = Namespace(inputs=tmp_path, shards=tmp_path, shard_count=1, output=tmp_path / "public")
    (tmp_path / "shard-0.json").write_bytes(
        canonical({"snapshot": snapshot, "learned_fpm": True, "learned_speculative": True, "runs": [run]})
    )
    if problem is not None:
        with pytest.raises(ValueError):
            qualify(args)
        # A checksum-valid publication cannot bypass the public receipt contract.
        if problem not in {"unretained", "pointer", "result_drift"}:
            with pytest.raises(ValueError):
                validate_bundle(bundle(run))
    else:
        qualify(args)
        files = {p.relative_to(args.output).as_posix(): p.read_bytes() for p in args.output.rglob("*.json")}
        published = validate_bundle(files)["runs"][0]["feature_metadata"]
        assert published == features
        assert all(row["observed"] == {"state": "unknown", "count": None} for row in published["features"])


@pytest.mark.parametrize("incomplete_first", [True, False])
@pytest.mark.parametrize("missing_metadata", [True, False])
def test_publisher_keeps_qualified_artifact_when_another_receipt_is_incomplete(
    tmp_path, monkeypatch, incomplete_first, missing_metadata
):
    from test_benchmark_features import silicon_metadata

    from scripts.pages import agentx_pages as publisher

    release = "release/0.14.0"
    incomplete = silicon_metadata("fresh-weka")
    incomplete["features"][0].update(state="unknown", evidence=[])
    incomplete_run = result(id="fresh-weka", category="self_collected", feature_metadata=incomplete)
    if missing_metadata:
        del incomplete_run["feature_metadata"]
    archives, artifacts, jobs = {}, [], []
    for identity, branch, files in (
        (9, "main", bundle(incomplete_run)),
        (10, release, bundle()),
    ):
        for name in files.keys() - {"qualification.json"}:
            value = json.loads(files[name])
            value["snapshot"].update(branch=branch, driver_sha256=driver_digest())
            files[name] = canonical(value)
        seal(files)
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zipped:
            for name, content in files.items():
                zipped.writestr(name, content)
        archives[identity] = archive.getvalue()
        key = publisher.artifact_key(branch)
        artifacts.append({"id": identity, "name": f"e2e-agentx-web-{key}", "expired": False})
        jobs.append(
            {
                "name": f"Qualify AgentX accuracy ({key})",
                "status": "completed",
                "conclusion": "success",
                "run_id": 123,
                "head_sha": "a" * 40,
            }
        )
    if not incomplete_first:
        artifacts.reverse()
    run = {
        "id": 123,
        "run_attempt": 1,
        "event": "schedule",
        "head_branch": "main",
        "head_sha": "a" * 40,
        "path": ".github/workflows/e2e-accuracy.yml",
        "conclusion": "success",
        "repository": {"full_name": "ai-dynamo/aisim"},
        "head_repository": {"full_name": "ai-dynamo/aisim"},
    }

    def api(path, **kwargs):
        if path.endswith("/zip"):
            return archives[int(path.split("/")[-2])]
        return {"workflow_runs": [run]} if "workflows/" in path else run

    def git(args, **kwargs):
        if "for-each-ref" in args:
            return release + "\n"
        return (Path(__file__).resolve().parents[1] / args[-1].split(":", 1)[1]).read_bytes()

    monkeypatch.setattr(publisher, "api", api)
    monkeypatch.setattr(publisher, "api_items", lambda path, _: artifacts if path.endswith("/artifacts") else jobs)
    monkeypatch.setattr(publisher, "ancestor", lambda *args: True)
    monkeypatch.setattr(publisher.subprocess, "check_output", git)
    output = tmp_path / "published"
    publisher.prepare(tmp_path, output)
    assert not (output / publisher.artifact_key("main")).exists()
    accepted = output / publisher.artifact_key(release)
    assert validate_bundle(
        {path.relative_to(accepted).as_posix(): path.read_bytes() for path in accepted.rglob("*.json")}
    )
    assert json.loads((output / "updates.json").read_text()) == {
        "main": {"status": "failed", "run_id": "123"},
        release: {"status": "success", "run_id": "123"},
    }


@pytest.mark.parametrize("incomplete_corruption", ["driver", "run", "job"])
@pytest.mark.parametrize("missing_metadata", [True, False])
def test_publisher_requires_successful_trusted_job_and_exact_driver(
    tmp_path, monkeypatch, incomplete_corruption, missing_metadata
):
    from scripts.e2e_accuracy.agentx_contract import driver_digest
    from scripts.pages import agentx_pages as publisher

    files = bundle()
    for name in ("summary.json", "details/agentx-446063.json"):
        value = json.loads(files[name])
        value["snapshot"]["driver_sha256"] = driver_digest()
        files[name] = canonical(value)
    seal(files)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    run = {
        "id": 123,
        "run_attempt": 1,
        "event": "schedule",
        "head_branch": "main",
        "head_sha": "a" * 40,
        "path": ".github/workflows/e2e-accuracy.yml",
        "conclusion": "success",
        "repository": {"full_name": "ai-dynamo/aisim"},
        "head_repository": {"full_name": "ai-dynamo/aisim"},
    }
    key = publisher.artifact_key("main")
    job = {
        "name": f"Qualify AgentX accuracy ({key})",
        "status": "completed",
        "conclusion": "success",
        "run_id": 123,
        "head_sha": "a" * 40,
    }

    def api(path, **kwargs):
        if path.endswith("/zip"):
            return archive.getvalue()
        if "workflows/" in path:
            return {"workflow_runs": [run]}
        return run

    def items(path, _):
        if path.endswith("/artifacts"):
            return [{"id": 9, "name": f"e2e-agentx-web-{key}", "expired": False}]
        return [job]

    monkeypatch.setattr(publisher, "api", api)
    monkeypatch.setattr(publisher, "api_items", items)
    monkeypatch.setattr(publisher, "ancestor", lambda *args: True)

    def git(args, **kwargs):
        if "for-each-ref" in args:
            return ""
        return (Path(__file__).resolve().parents[1] / args[-1].split(":", 1)[1]).read_bytes()

    monkeypatch.setattr(publisher.subprocess, "check_output", git)
    publisher.prepare(tmp_path, tmp_path / "accepted")
    assert (tmp_path / "accepted" / key / "summary.json").exists()
    job["conclusion"] = "failure"
    publisher.prepare(tmp_path, tmp_path / "failed")
    assert not (tmp_path / "failed" / key).exists()
    assert json.loads((tmp_path / "failed/updates.json").read_text())["main"]["status"] == "failed"
    job["head_sha"] = "e" * 40
    with pytest.raises(ValueError, match="Untrusted"):
        publisher.prepare(tmp_path, tmp_path / "foreign")

    # Retained results from an older receipt contract cannot publish, but must
    # not take down the rest of the documentation deployment.
    from test_benchmark_features import silicon_metadata

    job["head_sha"] = run["head_sha"]
    job["conclusion"] = "success"
    features = silicon_metadata("fresh-weka")
    features["features"][0].update(state="unknown", evidence=[])
    incomplete_run = result(id="fresh-weka", category="self_collected", feature_metadata=features)
    if missing_metadata:
        del incomplete_run["feature_metadata"]
    files = bundle(incomplete_run)
    for name in ("summary.json", "details/fresh-weka.json"):
        value = json.loads(files[name])
        value["snapshot"]["driver_sha256"] = driver_digest()
        files[name] = canonical(value)
    seal(files)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)
    publisher.prepare(tmp_path, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete" / key).exists()
    assert json.loads((tmp_path / "incomplete/updates.json").read_text())["main"]["status"] == "failed"
    # Recoverable receipt age cannot bypass exact producer verification.
    corrupted = dict(files)
    if incomplete_corruption == "job":
        job["head_sha"] = "f" * 40
        expected_error = "Untrusted AgentX qualification job"
    else:
        for name in ("summary.json", "details/fresh-weka.json"):
            value = json.loads(corrupted[name])
            value["snapshot"]["driver_sha256" if incomplete_corruption == "driver" else "run_id"] = (
                "f" * 64 if incomplete_corruption == "driver" else "999"
            )
            corrupted[name] = canonical(value)
        seal(corrupted)
        expected_error = "driver differs" if incomplete_corruption == "driver" else "attempt mismatch"
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, content in corrupted.items():
            zipped.writestr(name, content)
    with pytest.raises(ValueError, match=expected_error):
        publisher.prepare(tmp_path, tmp_path / "incomplete-corrupt")
    job["head_sha"] = run["head_sha"]
    # Structural corruption is still an error, independently of receipt age.
    files["summary.json"] += b" "
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)
    with pytest.raises(ValueError, match="checksum"):
        publisher.prepare(tmp_path, tmp_path / "corrupt")


def predict_modules(tmp_path):
    api = SimpleNamespace(
        ReplayOutputRequirements=lambda **kwargs: kwargs,
        CorePredictionConfig=SimpleNamespace(model_validate=lambda value: value),
        EngineReplayRunnerFactory=lambda: SimpleNamespace(
            capabilities=lambda: SimpleNamespace(
                require_compatible=lambda spec: (_ for _ in ()).throw(NotImplementedError("stub capability"))
            )
        ),
    )
    return {
        "aisim": api,
        "aisim_core": SimpleNamespace(),
        "aisim.compiler": SimpleNamespace(prediction_to_replay_spec=lambda value: value),
        "aisim_core.sdk.perf_database": SimpleNamespace(),
        "aisim.replay.dashboard": SimpleNamespace(),
        "aisim_core.data.default_systems": SimpleNamespace(default_systems_path=lambda: tmp_path / "systems"),
    }


def probe_config(tmp_path, **extra):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "engine": {"backend": "sglang", "backend_version": "measured", "hardware": "h200_sxm"},
                "prediction_database_version": "0.5.23",
                **extra,
            }
        )
    )
    return path


def test_the_default_operation_data_probe_stays_the_reviewed_b300_table(tmp_path, monkeypatch):
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "0")
    monkeypatch.setattr(agentx_predict, "runtime_module", predict_modules(tmp_path).__getitem__)
    config = probe_config(tmp_path)
    assert agentx_predict.predict(config, tmp_path)["reason"] == "database_unavailable"
    # A table for the config's own hardware does not satisfy the default probe.
    own = tmp_path / "systems/data/h200_sxm/sparse_attention/sglang/0.5.23/dsa_generation_module_perf.parquet"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"h200 table")
    assert agentx_predict.predict(config, tmp_path)["reason"] == "database_unavailable"
    reviewed = tmp_path / "systems/data/b300_sxm/sparse_attention/sglang/0.5.23/dsa_generation_module_perf.parquet"
    reviewed.parent.mkdir(parents=True)
    reviewed.write_bytes(b"b300 table")
    assert agentx_predict.predict(config, tmp_path)["reason"] == "replay_capability_unavailable"


def test_a_null_probe_leaves_missing_operation_data_to_the_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "0")
    monkeypatch.setattr(agentx_predict, "runtime_module", predict_modules(tmp_path).__getitem__)
    outcome = agentx_predict.predict(probe_config(tmp_path, op_data_probe=None), tmp_path)
    assert outcome["reason"] == "replay_capability_unavailable"  # past the data check, stopped by the stub capability


def test_a_named_probe_must_exist_before_the_replay_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "0")
    monkeypatch.setattr(agentx_predict, "runtime_module", predict_modules(tmp_path).__getitem__)
    config = probe_config(tmp_path, op_data_probe="{hardware}/gemm/sglang/{version}/gemm_perf.parquet")
    assert agentx_predict.predict(config, tmp_path)["reason"] == "database_unavailable"
    table = tmp_path / "systems/data/h200_sxm/gemm/sglang/0.5.23/gemm_perf.parquet"
    table.parent.mkdir(parents=True)
    table.write_bytes(b"fixture table")
    assert (
        agentx_predict.predict(
            probe_config(tmp_path, op_data_probe="{hardware}/gemm/sglang/{version}/gemm_perf.parquet"), tmp_path
        )["reason"]
        == "replay_capability_unavailable"
    )


@pytest.mark.parametrize(
    "probe", ["{hardware}/x/{", "{hw}/a", 5, "", "/etc/passwd", "../x/{version}", "a/../b", "a\\b/{version}", ["a"]]
)
def test_an_invalid_probe_template_is_refused_with_an_explicit_message(tmp_path, monkeypatch, probe):
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "0")
    monkeypatch.setattr(agentx_predict, "runtime_module", predict_modules(tmp_path).__getitem__)
    with pytest.raises(ValueError, match="relative path template"):
        agentx_predict.predict(probe_config(tmp_path, op_data_probe=probe), tmp_path)
