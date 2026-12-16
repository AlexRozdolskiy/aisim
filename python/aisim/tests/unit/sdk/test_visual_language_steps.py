# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aisim_core.data import ensure
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel, perf_database
from aisim_core.sdk.errors import PerfDataNotAvailableError

pytestmark = pytest.mark.unit


@pytest.fixture
def library(tmp_path):
    scope = {
        "system": "test_hardware",
        "model": "example/visual",
        "model_revision": "1" * 40,
        "backend_version": "1.0",
        "clock": "vllm_visual_language_forward_cuda_v1",
        "kv_cache_dtype": "fp8",
        "weight_quantization": "nvfp4",
        "graph_config_sha256": "2" * 64,
        "topology": {"tp": 1, "pp": 1, "dp": 1, "cp": 1, "dcp": 1, "moe_tp": 1, "moe_ep": 1},
    }
    route = {
        "cohort": "c2",
        "conditioning_sha256": "3" * 64,
        "graph_mode": "full",
        "padded_tokens": 2,
        "padded_requests": 2,
        "slots": [
            {"phase": "prefill", "fresh_tokens": 1, "past_kv_tokens": 4, "prefill_runs_as_decode": True},
            {"phase": "decode", "fresh_tokens": 1, "past_kv_tokens": 9, "prefill_runs_as_decode": False},
        ],
    }
    path = tmp_path / "visual-language.parquet"
    pq.write_table(
        pa.table(
            {
                "schema_version": [1, 1],
                "scope_json": [json.dumps(scope)] * 2,
                "route_json": [json.dumps(route), json.dumps(route | {"cohort": "c4"})],
                "latency_ms": [4.25, 5.5],
            }
        ),
        path,
    )
    config = {
        "model": scope["model"],
        "system": scope["system"],
        "backend": "vllm",
        "backend_version": scope["backend_version"],
        "worker_type": "aggregated",
        "estimation_mode": "fpm_interpolation",
        "database_mode": "SILICON",
        "fallback_policy": "deny",
        "kvcache_quant_mode": "fp8",
        "moe_quant_mode": "nvfp4",
        "estimator_config": {
            "fpm_interpolation": {"method": "direct"},
            "correction": {"enabled": False},
            "visual_language_steps": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        },
    }
    return config, scope, route


def test_pinned_visual_language_routes_round_trip(library):
    config, scope, route = library
    with closing(RustForwardPassPerfModel.best_available(config)) as model:
        assert model.estimate_visual_language_step_ms({"scope": scope, "route": route}) == 4.25
        assert model.estimate_visual_language_step_ms({"scope": scope, "route": route | {"cohort": "c4"}}) == 5.5
        saved = json.loads(json.dumps(model.diagnostics()["provenance"]["config"]))
    with closing(RustForwardPassPerfModel.best_available(saved)) as reopened:
        assert reopened.estimate_visual_language_step_ms({"scope": scope, "route": route}) == 4.25


def test_visual_language_library_does_not_resolve_ambient_data(library, monkeypatch):
    config, scope, route = library

    def unexpected_data_resolution():
        pytest.fail("a pinned visual language library must open without ambient performance data")

    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(perf_database, "get_systems_paths", unexpected_data_resolution)
    monkeypatch.setattr(ensure, "pin_from_environment", unexpected_data_resolution)
    typed_config = ForwardPassPerfModelConfig(**config)
    assert typed_config.to_dict()["systems_paths"] == []
    normalized = RustForwardPassPerfModel.normalize_config(typed_config)
    pinned_library = config["estimator_config"]["visual_language_steps"]
    assert normalized["estimator_config"]["visual_language_steps"] == pinned_library
    with closing(RustForwardPassPerfModel.best_available(normalized)) as model:
        assert model.estimate_visual_language_step_ms({"scope": scope, "route": route}) == 4.25


def test_visual_language_route_does_not_alias(library):
    config, scope, route = library
    with closing(RustForwardPassPerfModel.best_available(config)) as model:
        for mismatched in (
            route | {"slots": route["slots"][::-1]},
            route | {"cohort": "unmeasured"},
            route | {"conditioning_sha256": "4" * 64},
            route | {"padded_tokens": 4, "padded_requests": 4},
        ):
            with pytest.raises(PerfDataNotAvailableError):
                model.estimate_visual_language_step_ms({"scope": scope, "route": mismatched})
        with pytest.raises(PerfDataNotAvailableError):
            model.estimate_visual_language_step_ms({"scope": scope | {"graph_config_sha256": "5" * 64}, "route": route})
        with pytest.raises(PerfDataNotAvailableError):
            model.estimate_forward_pass_time_ms(
                {
                    "version": 1,
                    "dp_rank": 0,
                    "scheduled_requests": {"num_decode_requests": 1, "sum_decode_kv_tokens": 9},
                }
            )


def test_visual_language_selection_rejects_mismatched_config(library):
    config, _, _ = library
    with pytest.raises(ValueError, match="scope does not match"):
        RustForwardPassPerfModel.best_available(config | {"tp": 2})
    with pytest.raises(ValueError, match="requires aggregated vLLM or SGLang DP1"):
        RustForwardPassPerfModel.best_available(config | {"estimation_mode": "auto"})
    with pytest.raises(ValueError, match="omit fpm_profile"):
        RustForwardPassPerfModel.best_available(config | {"fpm_profile": {"model": config["model"]}})
    config["estimator_config"]["visual_language_steps"]["sha256"] = "0" * 64
    with pytest.raises(PerfDataNotAvailableError, match="SHA-256"):
        RustForwardPassPerfModel.best_available(config)


def test_sglang_visual_decode_binds_backend_and_full_singleton_route(library, tmp_path):
    config, scope, route = library
    scope = scope | {"clock": "sglang_visual_decode_runner_cuda_v1", "kv_cache_dtype": "bfloat16"}
    route = route | {
        "cohort": "c1",
        "slots": [route["slots"][1]],
        "padded_tokens": 1,
        "padded_requests": 1,
    }
    path = tmp_path / "sglang-visual-decode.parquet"
    pq.write_table(
        pa.table(
            {
                "schema_version": [1],
                "scope_json": [json.dumps(scope)],
                "route_json": [json.dumps(route)],
                "latency_ms": [3.5],
            }
        ),
        path,
    )
    config["kvcache_quant_mode"] = "bfloat16"
    config["estimator_config"]["visual_language_steps"] = {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    with pytest.raises(ValueError, match="scope does not match"):
        RustForwardPassPerfModel.best_available(config)
    with closing(RustForwardPassPerfModel.best_available(config | {"backend": "sglang"})) as model:
        assert model.estimate_visual_language_step_ms({"scope": scope, "route": route}) == 3.5
        with pytest.raises(ValueError, match="one FULL graph Decode slot"):
            model.estimate_visual_language_step_ms({"scope": scope, "route": route | {"graph_mode": "none"}})
        with pytest.raises(PerfDataNotAvailableError):
            model.estimate_visual_language_step_ms({"scope": scope, "route": route | {"conditioning_sha256": "4" * 64}})
        saved = model.diagnostics()["provenance"]["config"]
    with closing(RustForwardPassPerfModel.best_available(saved)) as reopened:
        assert reopened.estimate_visual_language_step_ms({"scope": scope, "route": route}) == 3.5
