# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manual G1 state-cache geometry reaches replay without AIC estimation."""

import copy
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Event, local

import pytest
from pydantic import ValidationError

from aisim import capacity, compiler, runner
from aisim.compiler import prediction_to_replay_spec
from aisim.config import CorePredictionConfig, CoreRecommendationConfig
from aisim.config.engine import (
    HostWorkerPredictionConfig,
    KvCachePredictionConfig,
    StateCacheConfig,
    WorkerPredictionConfig,
)
from aisim.runner import EngineReplayRunnerFactory, _materialize_engine_role

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]

FLASH = "deepseek-ai/DeepSeek-V4-Flash"

STATE = {"bytes_per_request": 1500}
WINDOW = {**STATE, "sliding_window_lookahead_tokens": 0}
KV = {"block_size": 64, "bytes_per_token": 16, "capacity": {"type": "fixed", "bytes": 8192}, "state_cache": STATE}
RANK = {"block_size": 64, "num_gpu_blocks": 8, "kv_cache_bytes_per_token": 16, "state_cache": STATE}


def _public(*, timing="fixed", **cache_overrides):
    return {
        "engine": {
            "mode": "aggregated",
            "backend": "vllm",
            "model": "manual-state-smoke",
            "hardware": "h200_sxm",
            "context_length": 2048,
            "workers": {
                "aggregated": {
                    "kv_cache": {**KV, **cache_overrides},
                    "timing": (
                        {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
                        if timing == "fixed"
                        else {"type": timing}
                    ),
                }
            },
        },
        "traffic": {
            "source": {"type": "synthetic", "input_tokens": 128, "output_tokens": 1},
            "load": {"type": "concurrency", "concurrency": 1},
            "stop": {"requests": 1},
        },
    }


class RecordingRuntime:
    execution_spec = None

    def run_replay_json(self, payload):
        self.execution_spec = json.loads(payload)
        return json.dumps({"duration_ms": 1.0, "completed_requests": 1})


@pytest.fixture
def forbid_estimators(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("manual state_cache must not invoke a KV estimator")

    for module, names in (
        (capacity, ("estimate_num_gpu_blocks", "estimate_kv_bytes_per_token", "materialize_aic_num_gpu_blocks")),
        (compiler, ("estimate_kv_bytes_per_token", "materialize_aic_num_gpu_blocks")),
        (runner, ("materialize_aic_num_gpu_blocks",)),
    ):
        for name in names:
            monkeypatch.setattr(module, name, unexpected)


@pytest.mark.parametrize("timing", ["fixed", "polynomial", "default"])
def test_manual_geometry_reaches_native_wire_without_estimation(forbid_estimators, timing):
    config = CorePredictionConfig.model_validate(_public(timing=timing))
    # Public export/reload must not make unused defaults conflict with the manual geometry.
    config = CorePredictionConfig.model_validate(config.model_dump(mode="json"))
    spec = prediction_to_replay_spec(config)
    args = spec.backend_deployment.agg_engine_args
    assert args["state_cache"] == STATE
    assert not {"gpu_memory_utilization", "cuda_graph_reserved_bytes"} & args.keys()
    assert args["num_gpu_blocks"] == 8
    assert args["block_size"] == 64
    assert args["kv_cache_bytes_per_token"] == 16
    runtime = RecordingRuntime()
    EngineReplayRunnerFactory(runtime=runtime).create(0).run(spec)
    engine = runtime.execution_spec["spec"]["engine"]
    assert engine["num_gpu_blocks_is_explicit"] is True
    assert engine["rank"]["state_cache"] == STATE
    assert engine["rank"]["block_size"] == 64
    assert engine["rank"]["num_gpu_blocks"] == 8
    if timing == "default":
        assert engine["rank"]["timing_model"]["config"]["kv_block_size"] == 64


@pytest.mark.parametrize("field", STATE)
def test_manual_geometry_requires_all_fields(field):
    state = {key: value for key, value in STATE.items() if key != field}
    with pytest.raises(ValidationError, match=field):
        StateCacheConfig.model_validate(state)


@pytest.mark.parametrize("field", STATE)
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "16", 1 << 64])
def test_manual_geometry_rejects_invalid_unsigned_integers(field, value):
    with pytest.raises(ValidationError, match=field):
        StateCacheConfig.model_validate({**STATE, field: value})


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"block_size": 1}, "at least two"),
        ({"bytes_per_token": (1 << 64) - 1}, "overflows"),
        ({"capacity": {"type": "fixed", "bytes": 2048}}, "must fit"),
        ({"capacity": {"type": "fixed", "bytes": 8192, "blocks": 8}}, "only one"),
        ({"capacity": {"type": "fixed"}}, "blocks or bytes"),
        ({"capacity": {"type": "default", "bytes": 8192}}, "rejects"),
        ({"capacity": {"type": "fixed", "bytes": 8192, "memory_fraction": 0.9}}, "rejects"),
        ({"block_size": None}, "explicit positive block_size"),
        ({"bytes_per_token": "auto"}, "explicit positive bytes_per_token"),
        ({"capacity": {"type": "default"}}, "requires fixed"),
        # A state cache with G2 needs block-sized matching and a vLLM 0.32 connector.
        ({"host_offload": {"num_host_blocks": 8}}, "prefix_match_unit equal to block_size"),
        ({"prefix_match_unit": 64, "host_offload": {"num_host_blocks": 8}}, "connector=offloading_v0_32"),
        (
            {
                "prefix_match_unit": 64,
                "host_offload": {"num_host_blocks": 8, "connector": "simple_cpu_v0_32"},
                "g3_offload": {"scope": "worker_local", "num_g3_blocks": 8},
            },
            "g3_offload",
        ),
        # A sliding-window state is offloaded by an offloading connector and without KVCR.
        (
            {"state_cache": WINDOW, "host_offload": {"num_host_blocks": 8, "connector": "simple_cpu_v0_32"}},
            "connector=simple_cpu_v0_32",
        ),
        (
            {"state_cache": WINDOW, "host_offload": {"num_host_blocks": 8}, "kvcr": {}},
            "does not support kvcr",
        ),
        ({"state_cache": {"bytes_per_request": 1500, "tokens_per_block": 64}}, "Extra inputs"),
    ],
)
def test_manual_geometry_rejects_unusable_capacity(overrides, error):
    with pytest.raises(ValidationError, match=error):
        KvCachePredictionConfig.model_validate({**KV, **overrides})


@pytest.mark.parametrize("connector", ["offloading_v0_24", "offloading_v0_32"])
def test_sliding_window_state_accepts_host_offload(connector, auto_k3_payload, forbid_estimators):
    host_offload = {"num_host_blocks": 8, "connector": connector}
    KvCachePredictionConfig.model_validate({**KV, "state_cache": WINDOW, "host_offload": host_offload})
    # Prefill and decode workers take either name too: a window runs the 0.32 rules on every worker.
    prediction_to_replay_spec(
        CorePredictionConfig.model_validate(_public_pd(state_cache=WINDOW, host_offload=host_offload))
    )
    if connector == "offloading_v0_32":
        # A recurrent state keeps that name to the aggregated worker, also when sizing infers its kind.
        error = "supported only for the aggregated worker"
        with pytest.raises(ValidationError, match=error):
            CorePredictionConfig.model_validate(_public_pd(prefix_match_unit=64, host_offload=host_offload))
        auto_k3_payload["engine"]["workers"]["aggregated"]["kv_cache"].update(
            block_size=768, prefix_match_unit=768, host_offload=host_offload
        )
        with pytest.raises(ValueError, match=error):
            prediction_to_replay_spec(CorePredictionConfig.model_validate(_to_pd(auto_k3_payload)))


@pytest.mark.parametrize(
    "capacity,expected",
    [
        ({"type": "fixed", "bytes": 8192}, 8),
        ({"type": "fixed", "bytes": 8193}, 8),
        ({"type": "fixed", "blocks": 8}, 8),
    ],
)
def test_fixed_bytes_and_existing_blocks_compile_to_same_pool(forbid_estimators, capacity, expected):
    config = CorePredictionConfig.model_validate(_public(capacity=capacity))
    args = prediction_to_replay_spec(config).backend_deployment.agg_engine_args
    assert args["num_gpu_blocks"] == expected
    assert args["state_cache"] == {"bytes_per_request": 1500}


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "8192", 1 << 64])
def test_capacity_bytes_requires_positive_u64(value):
    with pytest.raises(ValidationError):
        KvCachePredictionConfig.model_validate({**KV, "capacity": {"type": "fixed", "bytes": value}})


def test_byte_capacity_is_not_owned_by_state_cache():
    config = CorePredictionConfig.model_validate(_public(state_cache=None))
    args = prediction_to_replay_spec(config).backend_deployment.agg_engine_args
    assert args["num_gpu_blocks"] == 8
    assert "state_cache" not in args


@pytest.mark.parametrize("backend", ["sglang", "trtllm"])
def test_public_manual_cache_rejects_other_backends(backend):
    raw = _public()
    raw["engine"]["backend"] = backend
    with pytest.raises(ValidationError, match="state_cache requires backend=vllm"):
        CorePredictionConfig.model_validate(raw)


def _to_pd(raw, **engine_updates):
    """Run the aggregated worker as identical prefill and decode roles."""
    engine = raw["engine"]
    worker = engine["workers"].pop("aggregated")
    engine.update(
        mode="disaggregated", workers={"prefill": worker, "decode": json.loads(json.dumps(worker))}, **engine_updates
    )
    return raw


def _public_pd(**cache_overrides):
    return _to_pd(_public(**cache_overrides))


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_public_pd_state_cache_requires_both_roles(role):
    raw = _public_pd()
    del raw["engine"]["workers"][role]["kv_cache"]["state_cache"]
    with pytest.raises(ValidationError, match="both prefill and decode"):
        CorePredictionConfig.model_validate(raw)


def test_native_pd_state_cache_requires_both_roles():
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(_public_pd()))
    decode = {key: value for key, value in spec.backend_deployment.decode_engine_args.items() if key != "state_cache"}
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, decode_engine_args=decode))
    with pytest.raises(RuntimeError, match="both prefill and decode"):
        EngineReplayRunnerFactory().create(0).run(spec)


def test_native_prefill_bandwidth_requires_transfer_bytes():
    raw = _public_pd(state_cache=None)
    raw["traffic"]["source"]["output_tokens"] = 2
    raw["engine"]["kv_transfer"] = {"bytes_per_token": 16, "bandwidth_gb_per_second": 50}
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    prefill = dict(spec.backend_deployment.prefill_engine_args)
    del prefill["kv_transfer_bytes_per_token"]
    missing = replace(spec, backend_deployment=replace(spec.backend_deployment, prefill_engine_args=prefill))
    with pytest.raises(RuntimeError, match="kv_transfer_bandwidth requires kv_transfer_bytes_per_token"):
        EngineReplayRunnerFactory().create(0).run(missing)
    # Zero bandwidth keeps meaning "no transfer delay".
    prefill["kv_transfer_bandwidth"] = 0.0
    disabled = replace(spec, backend_deployment=replace(spec.backend_deployment, prefill_engine_args=prefill))
    assert EngineReplayRunnerFactory().create(0).run(disabled).metrics["completed_requests"] == 1


def test_manual_pd_state_transfer_adds_one_state_to_ttft():
    def ttft(state):
        raw = _public_pd() if state else _public_pd(state_cache=None)
        raw["traffic"]["source"]["output_tokens"] = 2
        raw["engine"]["kv_transfer"] = {
            "bytes_per_token": 16,
            "bandwidth_gb_per_second": 1e-6,
            "timing_mode": "full_prompt",
        }
        spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
        if state:
            for args in (spec.backend_deployment.prefill_engine_args, spec.backend_deployment.decode_engine_args):
                assert args["state_cache"] == STATE
        metrics = EngineReplayRunnerFactory().create(0).run(spec).metrics
        assert metrics["completed_requests"] == 1
        return metrics["mean_ttft_ms"]

    # The 1500-byte state crosses a 1000 B/s link once, on top of the prompt KV.
    assert ttft(True) - ttft(False) == pytest.approx(1500.0)


def test_recommendation_rejects_manual_cache_instead_of_dropping_it():
    raw = {"engine": _public()["engine"], "optimization": {"target": "throughput"}}
    with pytest.raises(ValidationError, match="state_cache currently supports prediction only"):
        CoreRecommendationConfig.model_validate(raw)


@pytest.mark.parametrize("defaults", [{}, {"cuda_graph_reserved_bytes": 0, "kv_transfer_timing_mode": "full_prompt"}])
@pytest.mark.parametrize("nested", [False, True])
def test_direct_engine_manual_geometry_does_not_estimate_or_replace_shared_fields(forbid_estimators, nested, defaults):
    raw = {**RANK, **defaults, "timing_model": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1}}
    engine = _materialize_engine_role("vllm", "", {}, {"rank": raw} if nested else raw, "aggregated")
    assert engine["rank"]["state_cache"] == STATE
    assert engine["rank"]["block_size"] == 64
    assert engine["rank"]["num_gpu_blocks"] == 8
    assert engine["num_gpu_blocks_is_explicit"]


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "override",
    [
        {"num_gpu_blocks": 0},
        {"block_size": None},
        {"kv_cache_bytes_per_token": None},
        {"gpu_memory_utilization": 0.9},
        {"cuda_graph_reserved_bytes": 1},
        {"native_host_offload": {"num_host_blocks": 8}},
        {"g3_offload": {"scope": "worker_local", "num_g3_blocks": 8}},
        {"kv_transfer_bytes_per_token": 16},
        {"kv_transfer_bandwidth": 0.0},
        {"kv_transfer_timing_mode": "destination_missing"},
    ],
)
def test_direct_engine_rejects_unsupported_overrides_before_estimating(forbid_estimators, nested, override):
    raw = {**RANK, **override}
    with pytest.raises(ValueError, match="state_cache"):
        _materialize_engine_role("vllm", "", {}, {"rank": raw} if nested else raw, "aggregated")


@pytest.mark.parametrize("role", ["aggregated", "prefill"])
def test_direct_engine_rejects_unsupported_topologies_before_estimating(forbid_estimators, role):
    with pytest.raises(ValueError, match="state_cache requires"):
        _materialize_engine_role("sglang", "", {}, {"state_cache": STATE}, role)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_direct_engine_accepts_pd_roles_with_transfer_fields(forbid_estimators, role):
    transfer = {
        "kv_transfer_bytes_per_token": 16,
        "kv_transfer_bandwidth": 50.0,
        "kv_transfer_timing_mode": "destination_missing",
        "timing_model": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1},
    }
    engine = _materialize_engine_role("vllm", "", {}, {**RANK, **transfer}, role)
    assert engine["rank"]["state_cache"] == STATE
    assert engine["rank"]["kv_transfer_bandwidth"] == 50.0


@pytest.mark.parametrize("field", ["num_gpu_blocks", "block_size", "kv_cache_bytes_per_token"])
def test_native_manual_state_requires_explicit_shared_fields(forbid_estimators, field):
    raw = {key: value for key, value in RANK.items() if key != field}
    with pytest.raises(ValueError, match=field):
        _materialize_engine_role("vllm", "", {}, raw, "aggregated")


def test_manual_state_reports_unavailable_memory_without_estimating(forbid_estimators):
    diagnostics = {}
    raw = {**RANK, "timing_model": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1}}
    engine = _materialize_engine_role("vllm", "", {}, raw, "aggregated", memory_diagnostics=diagnostics)
    assert engine["rank"]["num_gpu_blocks"] == 8
    assert diagnostics["aggregated"]["status"] == "unavailable"
    assert "total_gpu_capacity_bytes" not in diagnostics["aggregated"]


@pytest.mark.parametrize("role", ["agg_engine_args", "prefill_engine_args", "decode_engine_args"])
@pytest.mark.parametrize("nested", [False, True])
def test_state_cache_requires_runner_capability(role, nested):
    from aisim.sweeper.replay import RunnerCapabilities

    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(_public()))
    args = {"rank": dict(RANK)} if nested else dict(RANK)
    deployment = replace(
        spec.backend_deployment, agg_engine_args=None, prefill_engine_args=None, decode_engine_args=None
    )
    spec = replace(spec, backend_deployment=replace(deployment, **{role: args}))
    capabilities = RunnerCapabilities(supported_backend_topologies=(("vllm", "agg"),))
    with pytest.raises(ValueError, match="runner does not support state_cache"):
        capabilities.require_compatible(spec)
    replace(capabilities, supports_state_cache=True).require_compatible(spec)
    rank = args["rank"] if nested else args
    rank["state_cache"] = None
    capabilities.require_compatible(spec)
    del rank["state_cache"]
    capabilities.require_compatible(spec)


def test_native_engine_advertises_state_cache_support():
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(_public()))
    capabilities = EngineReplayRunnerFactory().capabilities()
    assert capabilities.supports_state_cache
    capabilities.require_compatible(spec)


def test_cli_rejects_state_cache_before_creating_unsupported_runner(tmp_path, monkeypatch, capsys):
    import yaml

    import aisim.main as cli
    from aisim.sweeper.replay import RunnerCapabilities

    class UnsupportedFactory:
        def capabilities(self):
            return RunnerCapabilities(supported_backend_topologies=(("vllm", "agg"),))

        def create(self, worker_id):
            pytest.fail("unsupported runner must not be created")

    config = tmp_path / "state.yaml"
    config.write_text(yaml.safe_dump(_public()), encoding="utf-8")
    output = tmp_path / "output"
    monkeypatch.setattr(cli, "resolve_runner_factory", lambda stack: UnsupportedFactory())
    with pytest.raises(SystemExit) as error:
        cli.main(["predict", "--stack", "dynamo", "--config", str(config), "--output-dir", str(output)])
    assert error.value.code == 2
    assert "runner does not support state_cache" in capsys.readouterr().err
    assert not output.exists()


def test_aligned_state_config_survives_public_export_and_engine_handoff(forbid_estimators):
    state = STATE
    config = CorePredictionConfig.model_validate(_public(state_cache=state, prefix_match_unit=16))
    config = CorePredictionConfig.model_validate_json(config.model_dump_json())
    spec = prediction_to_replay_spec(config)
    assert spec.backend_deployment.agg_engine_args["state_cache"] == state
    runtime = RecordingRuntime()
    EngineReplayRunnerFactory(runtime=runtime).create(0).run(spec)
    assert runtime.execution_spec["spec"]["engine"]["rank"]["state_cache"] == state
    assert runtime.execution_spec["spec"]["engine"]["rank"]["prefix_match_unit"] == 16


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1536", 1 << 64, 63, 65])
def test_aligned_state_config_rejects_invalid_geometry(value):
    with pytest.raises(ValidationError, match="prefix_match_unit"):
        CorePredictionConfig.model_validate(_public(prefix_match_unit=value))


def test_aligned_state_config_rejects_speculation():
    config = _public(prefix_match_unit=16)
    config["engine"]["speculation"] = {
        "kind": "ngram",
        "num_speculative_tokens": 1,
        "acceptance_rates": [1.0],
        "seed": 42,
    }
    with pytest.raises(ValidationError, match="speculative"):
        CorePredictionConfig.model_validate(config)
    with pytest.raises(ValueError, match="speculative"):
        _materialize_engine_role("vllm", "", {}, {**RANK, "prefix_match_unit": 16, "aic_nextn": 1}, "agg")


@pytest.mark.parametrize("nextn", [1, 5])
def test_aligned_state_config_rejects_positive_nextn_at_public_validation(nextn):
    config = _public(timing="default", prefix_match_unit=16)
    config["engine"].update(nextn=nextn, nextn_accepted=float(nextn))
    with pytest.raises(ValidationError, match="prefix_match_unit.*nextn > 0"):
        CorePredictionConfig.model_validate(config)


def test_aligned_state_config_allows_zero_nextn_through_engine_handoff(forbid_estimators):
    raw = _public(timing="default", prefix_match_unit=16)
    raw["engine"]["nextn"] = 0
    config = CorePredictionConfig.model_validate(raw)
    config = CorePredictionConfig.model_validate_json(config.model_dump_json())
    spec = prediction_to_replay_spec(config)
    assert "aic_nextn" not in spec.backend_deployment.agg_engine_args
    runtime = RecordingRuntime()
    EngineReplayRunnerFactory(runtime=runtime).create(0).run(spec)
    rank = runtime.execution_spec["spec"]["engine"]["rank"]
    assert rank.get("aic_nextn") is None
    assert rank["prefix_match_unit"] == 16


@pytest.mark.parametrize("canonical", [False, True])
def test_full_block_aligned_state_allows_mtp_through_engine_handoff(forbid_estimators, canonical):
    raw = _public(timing="default", prefix_match_unit=64)
    if canonical:
        raw["engine"]["speculation"] = {
            "kind": "mtp",
            "params": {"depth": 3},
            "expected_accepted_tokens": 2.12,
            "seed": 42,
        }
    else:
        raw["engine"].update(nextn=3, nextn_accepted=2.12)
    config = CorePredictionConfig.model_validate(raw)
    config = CorePredictionConfig.model_validate_json(config.model_dump_json())
    spec = prediction_to_replay_spec(config)
    runtime = RecordingRuntime()
    EngineReplayRunnerFactory(runtime=runtime).create(0).run(spec)
    rank = runtime.execution_spec["spec"]["engine"]["rank"]
    assert rank["aic_nextn"] == 3
    assert rank["prefix_match_unit"] == rank["block_size"] == 64


@pytest.mark.parametrize(
    "shared_prefix_tokens, expected_reused_tokens",
    [
        pytest.param(24192, 24192, id="partial-checkpoint-hit"),
        pytest.param(24191, 23040, id="one-token-before-checkpoint"),
        pytest.param(0, 0, id="no-shared-prefix"),
    ],
)
def test_aligned_state_config_reuses_retained_native_checkpoints(
    forbid_estimators, shared_prefix_tokens, expected_reused_tokens
):
    raw = _public(
        block_size=1536,
        prefix_match_unit=128,
        capacity={"type": "fixed", "blocks": 512},
        state_cache={"bytes_per_request": 1536 * 16},
    )
    raw["engine"]["context_length"] = 32768
    raw["engine"]["workers"]["aggregated"]["scheduler"] = {"max_batched_tokens": 8192}
    raw["traffic"]["source"].update(input_tokens=24300, output_tokens=2, cached_prefix_tokens=shared_prefix_tokens)
    raw["traffic"]["stop"]["requests"] = 2
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    result = EngineReplayRunnerFactory().create(0).run(spec)
    assert result.metrics["completed_requests"] == 2
    assert result.metrics["total_input_tokens"] == 48600
    assert result.metrics["total_output_tokens"] == 4
    # The first request is cold. Only the second can reuse a retained checkpoint;
    # a positive hit ratio alone would also accept an incorrect full-block hit.
    assert result.metrics["committed_prefill_tokens"] == 48600 - expected_reused_tokens
    assert result.metrics["prefix_cache_reused_ratio"] == pytest.approx(expected_reused_tokens / 48600)


def test_prefix_match_unit_requires_state_and_old_alignment_field_is_rejected():
    with pytest.raises(ValidationError, match="requires state_cache"):
        CorePredictionConfig.model_validate(_public(state_cache=None, prefix_match_unit=16))
    with pytest.raises(ValidationError, match="Extra inputs"):
        CorePredictionConfig.model_validate(_public(state_cache={**STATE, "prefill_block_size": 1536}))


@pytest.mark.parametrize(
    "controls,block_size,token_bytes,state_bytes",
    [
        ({}, 768, 27648, 61046784),
        ({"kvcache_quant_mode": "fp8"}, 1472, 13824, 58503168),
        ({"kvcache_quant_mode": "fp8", "block_size": 128}, 1536, 13824, 61046784),
        ({"kv_bytes_per_token": 13824, "block_size": 128}, 1536, 13824, 61046784),
    ],
)
def test_k3_state_estimator_resolves_attention_geometry(controls, block_size, token_bytes, state_bytes):
    from aisim_core.sdk import estimate_state_cache

    result = estimate_state_cache("moonshotai/Kimi-K3", tp_size=8, **controls)
    assert result["block_size"] == block_size
    assert result["kv_bytes_per_token"] == token_bytes
    assert result["raw_bytes_per_request"] == 56171520
    assert result["bytes_per_request"] == state_bytes
    assert result["padding_bytes_per_request"] == state_bytes - 56171520


def test_k3_state_estimator_pads_to_the_decode_cp_rank_page():
    from aisim_core.sdk import estimate_state_cache

    controls = {"tp_size": 8, "kvcache_quant_mode": "fp8"}
    physical = estimate_state_cache("moonshotai/Kimi-K3", block_size=1536, **controls)
    # vLLM widens the logical page by the DCP width: 12,288 logical tokens are 1,536 on each of 8 ranks.
    logical = estimate_state_cache("moonshotai/Kimi-K3", block_size=12288, dcp_size=8, **controls)
    assert (logical["block_size"], logical["kv_bytes_per_token"], logical["dcp_size"]) == (12288, 1728, 8)
    assert logical["block_size"] * logical["kv_bytes_per_token"] == 1536 * physical["kv_bytes_per_token"]
    for field in ("bytes_per_request", "raw_bytes_per_request", "padded_bytes_per_layer"):
        assert logical[field] == physical[field]
    assert logical["bytes_per_request"] == 61046784
    # DCP1 keeps its report shape.
    assert "dcp_size" not in physical
    # An unset block size requests vLLM's 64 tokens on each rank.
    unset = estimate_state_cache("moonshotai/Kimi-K3", dcp_size=8, **controls)
    assert (unset["block_size"], unset["bytes_per_request"]) == (8 * 1472, 58503168)
    # An authored token rate is already the rank's rate.
    authored = estimate_state_cache(
        "moonshotai/Kimi-K3", tp_size=8, block_size=12288, dcp_size=8, kv_bytes_per_token=1728
    )
    assert authored["bytes_per_request"] == 61046784


@pytest.mark.parametrize(
    "controls,error",
    [
        ({"dcp_size": 3}, "dcp_size must divide tp_size"),
        ({"dcp_size": 0}, "dcp_size must be an integer"),
        ({"dcp_size": 8, "block_size": 1600}, "multiple of 16 tokens on each of 8 decode context ranks"),
    ],
)
def test_k3_state_estimator_rejects_unusable_decode_cp(controls, error):
    from aisim_core.sdk import estimate_state_cache

    with pytest.raises(ValueError, match=error):
        estimate_state_cache("moonshotai/Kimi-K3", tp_size=8, kvcache_quant_mode="fp8", **controls)


@pytest.mark.parametrize(
    "model,controls,row,token_bytes,state_bytes,raw_state_bytes",
    [
        (FLASH, {}, 1002240, 3915, 26058240, 15420416),
        (FLASH, {"tp_size": 4, "kvcache_quant_mode": "fp8"}, 1002240, 3915, 26058240, 15420416),
        (FLASH, {"indexer_cache_dtype": "mxfp4"}, 917568, 3585, 23856768, 15420416),
        ("deepseek-ai/DeepSeek-V4-Pro", {"block_size": 256}, 1435968, 5610, 37335168, 23270400),
    ],
)
def test_dsv4_state_estimator_follows_vllm_pool_rows(model, controls, row, token_bytes, state_bytes, raw_state_bytes):
    from aisim_core.sdk import estimate_state_cache

    result = estimate_state_cache(model, **controls)
    # Each request holds one 256-token row per block plus 26 sliding-window rows:
    # two SWA groups x 3, the C4 compressor states 3 and the C128 states 17.
    assert result["block_size"] == 256
    assert result["bytes_per_block"] == row
    assert result["kv_bytes_per_token"] == token_bytes == -(-row // 256)
    assert result["fixed_blocks"] == 26
    assert result["bytes_per_request"] == state_bytes == 26 * row
    assert result["raw_bytes_per_request"] == raw_state_bytes
    assert result["padding_bytes_per_request"] == state_bytes - raw_state_bytes
    assert result["kv_cache_dtype"] == "fp8_ds_mla"
    assert result["indexer_cache_dtype"] == controls.get("indexer_cache_dtype", "fp8")
    json.dumps(result)


def test_dsv4_draft_tokens_widen_sliding_windows():
    from aisim_core.sdk import estimate_state_cache

    # vLLM with one MTP draft token keeps 4 + 4 + 4 + 18 sliding-window rows,
    # one more per group (63 rows at 8,255 tokens on B200 = 33 token rows + 30).
    result = estimate_state_cache(FLASH, num_speculative_tokens=1)
    assert (result["fixed_blocks"], result["bytes_per_request"]) == (30, 30 * 1002240)
    assert result["kv_bytes_per_token"] == 3915


@pytest.mark.parametrize(
    "model,controls,error",
    [
        (FLASH, {"pp_size": 2}, "requires vllm and PP=1"),
        (FLASH, {"backend": "sglang"}, "requires vllm and PP=1"),
        (FLASH, {"block_size": 128}, "256-token blocks"),
        (FLASH, {"kv_bytes_per_token": 3915}, "leave bytes_per_token as auto"),
        (FLASH, {"kvcache_quant_mode": "bfloat16"}, "fp8_ds_mla"),
        (FLASH, {"mamba_cache_dtype": "float32"}, "Kimi K3 only"),
        (FLASH, {"indexer_cache_dtype": "bfloat16"}, "auto, fp8 or mxfp4"),
        ("moonshotai/Kimi-K3", {"tp_size": 8, "indexer_cache_dtype": "fp8"}, "DeepSeek V4 only"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", {}, "Kimi K3 and DeepSeek V4"),
    ],
)
def test_dsv4_state_estimator_rejects_unsupported_controls(model, controls, error):
    from aisim_core.sdk import estimate_state_cache

    with pytest.raises(ValueError, match=error):
        estimate_state_cache(model, **controls)


def _auto_payload(model, capacity):
    payload = _public(block_size=None, bytes_per_token="auto", capacity={"type": "fixed", **capacity}, state_cache={})
    payload["engine"]["model"] = model
    payload["engine"]["workers"]["aggregated"]["parallelism"] = {"tensor": 8}
    return payload


@pytest.fixture
def auto_k3_payload():
    return _auto_payload("moonshotai/Kimi-K3", {"bytes": 8 * 21233664})


def test_auto_state_geometry_reaches_native_wire_and_fixed_budget(auto_k3_payload, forbid_estimators):
    config = CorePredictionConfig.model_validate(auto_k3_payload)
    config = CorePredictionConfig.model_validate_json(config.model_dump_json())
    spec = prediction_to_replay_spec(config)
    args = spec.backend_deployment.agg_engine_args
    assert args["block_size"] == 768
    assert args["kv_cache_bytes_per_token"] == 27648
    assert args["num_gpu_blocks"] == 8
    assert args["state_cache"] == {"bytes_per_request": 61046784}
    info = spec.backend_deployment.performance_model_metadata["aggregated"]["state_cache"]
    assert info["source"] == "inferred"
    assert info["state_blocks"] == 3
    assert info["allocated_bytes_per_request"] == 63700992
    runtime = RecordingRuntime()
    EngineReplayRunnerFactory(runtime=runtime).create(0).run(spec)
    rank = runtime.execution_spec["spec"]["engine"]["rank"]
    for field in ("block_size", "kv_cache_bytes_per_token", "num_gpu_blocks", "state_cache"):
        assert rank[field] == args[field]


def test_auto_pd_state_resolves_each_role_and_transfer_bytes(auto_k3_payload, forbid_estimators):
    _to_pd(auto_k3_payload, kv_transfer={"bytes_per_token": "auto", "bandwidth_gb_per_second": 50})
    decode = auto_k3_payload["engine"]["workers"]["decode"]
    decode["parallelism"] = {"tensor": 4}
    decode["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 8}
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(auto_k3_payload)).backend_deployment
    prefill_args, decode_args = deployment.prefill_engine_args, deployment.decode_engine_args
    assert (prefill_args["block_size"], prefill_args["state_cache"]) == (768, {"bytes_per_request": 61046784})
    assert (decode_args["block_size"], decode_args["state_cache"]) == (1472, {"bytes_per_request": 117006336})
    # MLA token bytes from the state estimate, not the naive all-layer estimate.
    assert prefill_args["kv_transfer_bytes_per_token"] == decode_args["kv_transfer_bytes_per_token"] == 27648
    for role in ("prefill", "decode"):
        assert deployment.performance_model_metadata[role]["state_cache"]["source"] == "inferred"


_FIXED_TIMING = {"type": "fixed", "prefill_ms": 1, "decode_ms": 1}


@pytest.fixture
def k3_without_state(auto_k3_payload):
    """Kimi K3 under the timing model for which native Replay requires request state, with no state_cache."""
    worker = auto_k3_payload["engine"]["workers"]["aggregated"]
    del worker["kv_cache"]["state_cache"]
    worker["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 8}
    worker["timing"] = {"type": "default"}
    return auto_k3_payload


def _default_estimate(payload):
    with pytest.warns(UserWarning, match="No measurement of this deployment confirms the estimate"):
        return prediction_to_replay_spec(
            CorePredictionConfig.model_validate(payload), estimate_missing_state_cache=True
        ).backend_deployment


def test_prediction_estimates_missing_k3_state_and_reports_it(k3_without_state):
    config = CorePredictionConfig.model_validate(k3_without_state)
    # Only a prediction asks for the estimate; every other caller leaves the refusal to native Replay.
    assert "state_cache" not in prediction_to_replay_spec(config).backend_deployment.agg_engine_args

    deployment = _default_estimate(k3_without_state)
    authored = copy.deepcopy(k3_without_state)
    authored["engine"]["workers"]["aggregated"]["kv_cache"]["state_cache"] = {}
    expected = prediction_to_replay_spec(CorePredictionConfig.model_validate(authored)).backend_deployment
    # The estimate is the one an authored `state_cache: {}` resolves.
    assert deployment.agg_engine_args == expected.agg_engine_args
    assert deployment.agg_engine_args["state_cache"] == {"bytes_per_request": 61046784}
    info = dict(deployment.performance_model_metadata["aggregated"]["state_cache"])
    assert info.pop("source") == "default_estimate"
    assert (
        "estimates state at 61046784 bytes per request per rank and reserves 3 cache blocks "
        "(63700992 bytes per request per rank)"
    ) in info.pop("warning")
    inferred = dict(expected.performance_model_metadata["aggregated"]["state_cache"])
    assert inferred.pop("source") == "inferred"
    assert info == inferred


def test_default_state_estimate_uses_the_decode_cp_rank_geometry(k3_without_state):
    # The published Kimi K3 TP8+DCP8 profile: 2,175 usable blocks of 12,288 logical tokens, 1,536 on each rank.
    worker = k3_without_state["engine"]["workers"]["aggregated"]
    worker["parallelism"] = {"tensor": 8, "moe_tensor": 8, "moe_expert": 1, "decode_context": 8}
    worker["kv_cache"].update(block_size=12288, capacity={"type": "fixed", "blocks": 2175})
    worker["timing"] = {"type": "default", "kvcache_quant_mode": "fp8"}
    deployment = _default_estimate(k3_without_state)
    args = deployment.agg_engine_args
    assert (args["block_size"], args["kv_cache_bytes_per_token"], args["num_gpu_blocks"]) == (12288, 1728, 2175)
    assert args["state_cache"] == {"bytes_per_request": 61046784}
    info = deployment.performance_model_metadata["aggregated"]["state_cache"]
    assert (info["source"], info["state_blocks"], info["dcp_size"]) == ("default_estimate", 3, 8)


def test_default_state_estimate_sizes_both_pd_roles(k3_without_state):
    _to_pd(k3_without_state, kv_transfer={"bytes_per_token": "auto", "bandwidth_gb_per_second": 50})
    with pytest.warns(UserWarning, match="worker sets no kv_cache.state_cache") as caught:
        deployment = prediction_to_replay_spec(
            CorePredictionConfig.model_validate(k3_without_state), estimate_missing_state_cache=True
        ).backend_deployment
    # One warning for each role, because each role sizes its own state.
    assert sorted(str(warning.message).split(" worker sets no ")[0].rsplit(" ", 1)[1] for warning in caught) == [
        "decode",
        "prefill",
    ]
    for role, args in (("prefill", deployment.prefill_engine_args), ("decode", deployment.decode_engine_args)):
        assert args["state_cache"] == {"bytes_per_request": 61046784}
        assert deployment.performance_model_metadata[role]["state_cache"]["source"] == "default_estimate"


@pytest.mark.parametrize(
    "change",
    [
        # A user-defined timing model has no checkpoint identity, so native Replay asks for no state.
        lambda engine: engine["workers"]["aggregated"].update(timing=_FIXED_TIMING),
        # DeepSeek V4 replays without a state cache unless the configuration asks for one.
        lambda engine: engine.update(model=FLASH),
    ],
)
def test_default_state_estimate_leaves_other_configurations_unchanged(k3_without_state, change, recwarn):
    change(k3_without_state["engine"])
    config = CorePredictionConfig.model_validate(k3_without_state)
    deployment = prediction_to_replay_spec(config, estimate_missing_state_cache=True).backend_deployment
    assert "state_cache" not in deployment.agg_engine_args
    assert "state_cache" not in deployment.performance_model_metadata["aggregated"]
    assert deployment == prediction_to_replay_spec(config).backend_deployment
    assert not [warning for warning in recwarn if "state_cache" in str(warning.message)]


@pytest.mark.parametrize(
    "cache_update, error",
    [
        ({"capacity": {"type": "default"}}, "state_cache requires fixed capacity"),
        (
            {
                "host_offload": {"num_host_blocks": 8},
                "g3_offload": {"scope": "worker_local", "num_g3_blocks": 8},
            },
            "state_cache does not support g3_offload",
        ),
    ],
)
def test_default_state_estimate_names_the_rule_it_cannot_meet(local_k3_prediction, cache_update, error):
    # The new state must pass cache-level and engine-level constraints, even on a typed copy.
    local_k3_prediction["engine"]["workers"]["aggregated"]["kv_cache"].update(cache_update)
    config = CorePredictionConfig.model_validate(local_k3_prediction)
    with pytest.raises(ValueError, match=f"default estimate.* does not apply to this configuration: {error}"):
        prediction_to_replay_spec(config, estimate_missing_state_cache=True)


def test_run_prediction_replays_k3_natively_on_the_default_estimate(k3_without_state):
    from aisim.predict import run_prediction

    # Formula-only timing needs a runtime identity, not operation tables.
    k3_without_state["engine"].update(hardware="gb300", backend_version="0.32.0", database_mode="SOL")
    k3_without_state["engine"]["workers"]["aggregated"]["parallelism"] = {"tensor": 8, "moe_tensor": 1, "moe_expert": 8}
    k3_without_state["traffic"]["source"]["output_tokens"] = 2
    k3_without_state["traffic"]["stop"]["requests"] = 2
    config = CorePredictionConfig.model_validate(k3_without_state)
    # Native Replay refuses the token-only cache that every other caller still compiles.
    with pytest.raises(RuntimeError, match="requires explicit state_cache geometry"):
        EngineReplayRunnerFactory().create(0).run(prediction_to_replay_spec(config))
    with pytest.warns(UserWarning, match="estimates state at 61046784 bytes per request per rank"):
        result = run_prediction(config, stack="engine", runner_factory=EngineReplayRunnerFactory())
    assert (result.summary["completed_requests"], result.summary["total_output_tokens"]) == (2, 4)
    assert result.native["state_cache"]["aggregated"]["source"] == "default_estimate"


@pytest.fixture
def local_k3_prediction(tmp_path):
    """Small fictional hybrid checkpoint; no private config or serving measurements."""
    checkpoint = tmp_path / "hybrid"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["KimiK3ForConditionalGeneration"],
                "text_config": {
                    "num_hidden_layers": 2,
                    "hidden_size": 64,
                    "num_attention_heads": 8,
                    "vocab_size": 256,
                    "max_position_embeddings": 2048,
                    "intermediate_size": 128,
                    "dtype": "bfloat16",
                    "q_lora_rank": 16,
                    "kv_lora_rank": 8,
                    "qk_nope_head_dim": 8,
                    "qk_rope_head_dim": 8,
                    "v_head_dim": 8,
                    "num_experts": 8,
                    "num_experts_per_token": 2,
                    "moe_intermediate_size": 64,
                    "routed_expert_hidden_size": 64,
                    "first_k_dense_replace": 1,
                    "linear_attn_config": {
                        "kda_layers": [1],
                        "full_attn_layers": [2],
                        "num_heads": 8,
                        "head_dim": 8,
                    },
                },
            }
        )
    )
    raw = _auto_payload(str(checkpoint), {"blocks": 64})
    raw["engine"].update(hardware="gb300", backend_version="0.32.0", database_mode="SOL")
    worker = raw["engine"]["workers"]["aggregated"]
    worker["timing"] = {"type": "default"}
    worker["parallelism"] = {"tensor": 8, "moe_tensor": 1, "moe_expert": 8}
    worker["kv_cache"].pop("state_cache")
    raw["traffic"]["source"].update(input_tokens=32, output_tokens=2)
    raw["traffic"]["stop"]["requests"] = 2
    return raw


@pytest.mark.parametrize("pd", [False, True])
@pytest.mark.parametrize("dcp", [1, 8])
@pytest.mark.parametrize("nested_cache", [False, True])
def test_default_state_estimate_preserves_typed_worker_controls(local_k3_prediction, pd, dcp, nested_cache):
    from aisim.predict import PredictionExecutionError, run_prediction

    raw = local_k3_prediction
    if pd:
        _to_pd(raw)
    typed = copy.deepcopy(raw)
    roles = ("prefill", "decode") if pd else ("aggregated",)
    for role in roles:
        rank_dcp = dcp if role != "prefill" else 1
        worker_type = WorkerPredictionConfig if role == "decode" else HostWorkerPredictionConfig
        worker = worker_type() if nested_cache else worker_type(kv_cache={"capacity": {"type": "fixed", "blocks": 64}})
        # Mutating default-created children sets their fields, without setting their parent fields.
        worker.parallelism.tensor = 8
        worker.parallelism.moe_expert = 8
        worker.parallelism.decode_context = rank_dcp
        worker.timing.kvcache_quant_mode = "fp8"
        worker.scheduler.max_batched_tokens = 512
        worker.kv_cache.block_size = 16 * rank_dcp
        worker.kv_cache.capacity.type = "fixed"
        worker.kv_cache.capacity.blocks = 64
        assert not {"parallelism", "timing"} & worker.model_fields_set
        if nested_cache:
            assert "kv_cache" not in worker.model_fields_set
        typed["engine"]["workers"][role] = worker
        raw["engine"]["workers"][role] = {
            "parallelism": {"tensor": 8, "moe_expert": 8, "decode_context": rank_dcp},
            "timing": {"kvcache_quant_mode": "fp8"},
            "scheduler": {"max_batched_tokens": 512},
            "kv_cache": {
                "block_size": 16 * rank_dcp,
                "capacity": {"type": "fixed", "blocks": 64},
                "state_cache": {},
            },
        }
    config = CorePredictionConfig.model_validate(typed)
    before = copy.deepcopy(config)
    authored = CorePredictionConfig.model_validate(raw)
    expected = prediction_to_replay_spec(authored).backend_deployment
    with pytest.warns(UserWarning, match="estimates state at"):
        actual = prediction_to_replay_spec(config, estimate_missing_state_cache=True).backend_deployment
    assert actual.parallel_config == expected.parallel_config
    for role in roles:
        field = "agg_engine_args" if role == "aggregated" else f"{role}_engine_args"
        assert getattr(actual, field) == getattr(expected, field)
        info = actual.performance_model_metadata[role]["state_cache"]
        # One local KDA head needs 3*8*3*2 + 8*8*4 = 400 bytes, padded to two 256-byte pages.
        assert info["bytes_per_request"] == 512
        assert info["source"] == "default_estimate"
    results = []
    for prediction in (authored, config):
        warning = pytest.warns(UserWarning, match="estimates state at") if prediction is config else nullcontext()
        with warning:
            if dcp > 1:
                # Formula-only vLLM K3 DCP timing is unsupported. Preserve its refusal instead of
                # silently running a different deployment with DCP disabled.
                with pytest.raises(
                    PredictionExecutionError, match="DCP timing requires measured vLLM FPM interpolation"
                ):
                    run_prediction(prediction, stack="engine", runner_factory=EngineReplayRunnerFactory())
            else:
                results.append(run_prediction(prediction, stack="engine", runner_factory=EngineReplayRunnerFactory()))
    if results:
        for result in results:
            assert (result.summary["completed_requests"], result.summary["total_output_tokens"]) == (2, 4)
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert results[0].summary[metric] == pytest.approx(results[1].summary[metric])
    assert config == before
    for role in roles:
        assert getattr(config.engine.workers, role).kv_cache.state_cache is None


@pytest.mark.parametrize("role", ["aggregated", "prefill", "decode"])
def test_default_state_estimate_checks_pipeline_before_checkpoint_discovery(local_k3_prediction, monkeypatch, role):
    if role != "aggregated":
        _to_pd(local_k3_prediction)
    worker = local_k3_prediction["engine"]["workers"][role]
    worker["parallelism"]["pipeline"] = 2
    worker["kv_cache"]["capacity"] = {"type": "default"}
    config = CorePredictionConfig.model_validate(local_k3_prediction)

    def unexpected(*args, **kwargs):
        pytest.fail("unsupported pipeline topology must fail before checkpoint discovery")

    monkeypatch.setattr(compiler, "_load_model_config_from_model_path", unexpected)
    with pytest.raises(ValueError, match="pipeline parallelism"):
        prediction_to_replay_spec(config, estimate_missing_state_cache=True)


@pytest.mark.parametrize("pd", [False, True])
@pytest.mark.parametrize(
    "decoder_update, error",
    [
        ({"text_config": {}}, "ambiguous nested text_config"),
        ({"llm_config": {"hidden_size": 64}}, "ambiguous nested llm_config in text_config"),
        ({"architectures": []}, "checkpoint architectures must contain a nonempty architecture"),
        ({"architectures": [""]}, "checkpoint architectures must contain a nonempty architecture"),
        ({"architectures": [" "]}, "checkpoint architectures must contain a nonempty architecture"),
        ({"architectures": "KimiK3ForConditionalGeneration"}, "architectures"),
        ({"architectures": ["KimiK3ForConditionalGeneration", None]}, "architectures|NoneType"),
    ],
)
def test_default_state_estimate_preserves_native_checkpoint_validation(local_k3_prediction, pd, decoder_update, error):
    from aisim.predict import run_prediction

    checkpoint = Path(local_k3_prediction["engine"]["model"]) / "config.json"
    document = json.loads(checkpoint.read_text())
    document["text_config"].update(decoder_update)
    checkpoint.write_text(json.dumps(document))
    # An explicit context length avoids the independent context-lookup validation.
    local_k3_prediction["engine"]["context_length"] = 2048
    if pd:
        _to_pd(local_k3_prediction)
    config = CorePredictionConfig.model_validate(local_k3_prediction)
    with pytest.raises(RuntimeError, match="cannot verify replay cache architecture"):
        EngineReplayRunnerFactory().create(0).run(prediction_to_replay_spec(config))
    with pytest.raises(ValueError, match=error):
        run_prediction(config, stack="engine", runner_factory=EngineReplayRunnerFactory())


@pytest.mark.parametrize("architectures", [None, ["KimiK3ForConditionalGeneration"]])
def test_default_state_estimate_accepts_optional_decoder_architecture(local_k3_prediction, architectures):
    from aisim.predict import run_prediction

    checkpoint = Path(local_k3_prediction["engine"]["model"]) / "config.json"
    document = json.loads(checkpoint.read_text())
    document["text_config"]["architectures"] = architectures
    checkpoint.write_text(json.dumps(document))
    with pytest.warns(UserWarning, match="estimates state at"):
        result = run_prediction(
            CorePredictionConfig.model_validate(local_k3_prediction),
            stack="engine",
            runner_factory=EngineReplayRunnerFactory(),
        )
    assert (result.summary["completed_requests"], result.summary["total_output_tokens"]) == (2, 4)
    assert result.native["state_cache"]["aggregated"]["source"] == "default_estimate"


@pytest.mark.parametrize("supports_state_cache", [False, True])
@pytest.mark.parametrize("state_mode", ["omitted_fixed", "omitted_default", "authored"])
def test_prediction_preserves_runner_owned_state_geometry(
    local_k3_prediction, supports_state_cache, state_mode, recwarn
):
    from aisim.predict import run_prediction
    from aisim.sweeper.replay import ReplayReport, RunnerCapabilities

    raw = local_k3_prediction
    cache = raw["engine"]["workers"]["aggregated"]["kv_cache"]
    if state_mode == "omitted_default":
        cache["capacity"] = {"type": "default"}
    authored_state = state_mode == "authored"
    if authored_state:
        cache["state_cache"] = {}

    class Runner:
        spec = None
        closed = False

        def run(self, spec, *, output_requirements=None):
            self.spec = spec
            return ReplayReport(metrics={"completed_requests": 2, "total_output_tokens": 4})

        def close(self):
            self.closed = True

    class Factory:
        created = False

        def capabilities(self):
            return RunnerCapabilities(
                supported_backend_topologies=(("vllm", "agg"),), supports_state_cache=supports_state_cache
            )

        def create(self, worker_id):
            self.created = True
            return injected_runner

    injected_runner, factory = Runner(), Factory()
    config = CorePredictionConfig.model_validate(raw)
    if authored_state and not supports_state_cache:
        with pytest.raises(ValueError, match="runner does not support state_cache"):
            run_prediction(config, stack="custom", runner_factory=factory)
        assert not factory.created
    else:
        result = run_prediction(config, stack="custom", runner_factory=factory)
        assert result.summary["completed_requests"] == 2
        assert result.replay_spec == injected_runner.spec
        args = injected_runner.spec.backend_deployment.agg_engine_args
        if authored_state:
            assert args["state_cache"]["bytes_per_request"] > 0
            assert result.native["state_cache"]["aggregated"]["source"] == "inferred"
        else:
            assert "state_cache" not in args
            assert "state_cache" not in result.native
        assert injected_runner.closed
        assert not [warning for warning in recwarn if "estimates state at" in str(warning.message)]


@pytest.mark.parametrize("include_raw_report", [False, True])
@pytest.mark.parametrize("pd", [False, True])
def test_opted_in_runner_retains_default_state_estimate_in_saved_result(
    local_k3_prediction, tmp_path, include_raw_report, pd
):
    from aisim.output import write_prediction_report
    from aisim.predict import run_prediction
    from aisim.sweeper.replay import ReplayOutputRequirements, ReplayReport, RunnerCapabilities

    if pd:
        _to_pd(local_k3_prediction)

    class Runner:
        def run(self, spec, *, output_requirements=None):
            return ReplayReport(metrics={"completed_requests": 2, "total_output_tokens": 4})

        def close(self):
            pass

    class Factory:
        def capabilities(self):
            return RunnerCapabilities(
                supported_backend_topologies=(("vllm", "agg"), ("vllm", "disagg")),
                supports_state_cache=True,
                uses_compiler_state_cache_estimate=True,
            )

        def create(self, worker_id):
            return Runner()

    with pytest.warns(UserWarning, match="estimates state at") as caught:
        result = run_prediction(
            CorePredictionConfig.model_validate(local_k3_prediction),
            stack="custom",
            runner_factory=Factory(),
            output_requirements=ReplayOutputRequirements(include_raw_report=include_raw_report),
        )
    write_prediction_report(tmp_path, result.native)
    saved = json.loads((tmp_path / "prediction.json").read_text())
    roles = ("prefill", "decode") if pd else ("aggregated",)
    assert set(saved["state_cache"]) == set(roles)
    assert len(caught) == len(roles)
    for role in roles:
        state = saved["state_cache"][role]
        assert state == result.replay_spec.backend_deployment.performance_model_metadata[role]["state_cache"]
        assert state["source"] == "default_estimate"
        assert state["warning"] in {str(warning.message) for warning in caught}


@pytest.mark.parametrize("pd", [False, True])
@pytest.mark.parametrize("state_mode", ["manual", "inferred", "default_estimate"])
@pytest.mark.parametrize("include_raw_report", [False, True])
def test_prediction_preserves_runner_state_report_fields(
    local_k3_prediction, tmp_path, pd, state_mode, include_raw_report
):
    from aisim.output import write_prediction_report
    from aisim.predict import run_prediction
    from aisim.sweeper.replay import ReplayOutputRequirements, ReplayReport, RunnerCapabilities

    if pd:
        _to_pd(local_k3_prediction)
    roles = ("prefill", "decode") if pd else ("aggregated",)
    for role in roles:
        cache = local_k3_prediction["engine"]["workers"][role]["kv_cache"]
        if state_mode == "manual":
            cache.update(block_size=64, bytes_per_token=16, state_cache=STATE)
        elif state_mode == "inferred":
            cache["state_cache"] = {}
    native = {
        "summary": {"completed_requests": 2, "total_output_tokens": 4},
        "state_cache": {
            "runtime_totals": {"allocated_bytes": 4096},
            **{role: {"runtime_allocations": 2, "source": "runner"} for role in roles},
        },
    }
    original = copy.deepcopy(native)

    class Runner:
        def run(self, spec, *, output_requirements=None):
            return ReplayReport(metrics=native["summary"], metadata={"native_report": native})

        def close(self):
            pass

    class Factory:
        def capabilities(self):
            return RunnerCapabilities(
                supported_backend_topologies=(("vllm", "agg"), ("vllm", "disagg")),
                supports_state_cache=True,
                uses_compiler_state_cache_estimate=state_mode == "default_estimate",
            )

        def create(self, worker_id):
            return Runner()

    warning = (
        pytest.warns(UserWarning, match="estimates state at") if state_mode == "default_estimate" else nullcontext()
    )
    with warning:
        result = run_prediction(
            CorePredictionConfig.model_validate(local_k3_prediction),
            stack="custom",
            runner_factory=Factory(),
            output_requirements=ReplayOutputRequirements(include_raw_report=include_raw_report),
        )
    write_prediction_report(tmp_path, result.native)
    saved = json.loads((tmp_path / "prediction.json").read_text())
    if include_raw_report:
        assert saved["state_cache"]["runtime_totals"] == original["state_cache"]["runtime_totals"]
    else:
        assert "runtime_totals" not in saved["state_cache"]
    for role in roles:
        compiled = result.replay_spec.backend_deployment.performance_model_metadata[role]["state_cache"]
        reported = original["state_cache"][role] if include_raw_report else {}
        assert saved["state_cache"][role] == {**reported, **compiled}
    assert native == original
    if include_raw_report:
        assert result.report.metadata["native_report"] == original
    else:
        assert "native_report" not in result.report.metadata


@pytest.mark.parametrize("scope", ["engine", "worker"])
@pytest.mark.parametrize("root_architectures", [None, [], ["Qwen3ForCausalLM"]])
def test_run_prediction_preserves_fitted_token_only_nested_decoder(tmp_path, scope, root_architectures, recwarn):
    from aisim.predict import PredictionExecutionError, run_prediction
    from aisim_core.sdk import RustForwardPassPerfModel

    checkpoint = tmp_path / "token-only"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "architectures": root_architectures,
                "text_config": {
                    "architectures": ["Qwen3ForCausalLM"],
                    "num_hidden_layers": 2,
                    "hidden_size": 64,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "intermediate_size": 128,
                    "vocab_size": 256,
                    "max_position_embeddings": 2048,
                    "dtype": "bfloat16",
                },
            }
        )
    )
    raw = _public(timing="default", state_cache=None)
    engine = raw["engine"]
    engine.update(model=str(checkpoint), backend_version="0.32.0", estimation_mode="fpm_regression")
    raw["traffic"]["source"]["output_tokens"] = 2
    raw["traffic"]["stop"]["requests"] = 2
    request = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment.agg_engine_args[
        "timing_model"
    ]["config"]
    for name in (
        "gpu_memory_utilization",
        "mem_fraction_static",
        "free_gpu_memory_fraction",
        "cuda_graph_reserved_bytes",
    ):
        request.pop(name, None)
    model = RustForwardPassPerfModel.best_available(request)
    try:
        # Synthetic timing observations exercise restoration, not serving accuracy.
        model.tune_with_fpms(
            [
                [
                    {
                        "version": 1,
                        "wall_time": 0.001 + index * 0.000001,
                        "scheduled_requests": {
                            "num_prefill_requests": int(index % 3 != 0),
                            "sum_prefill_tokens": 32 * (index + 1) if index % 3 != 0 else 0,
                            "num_decode_requests": 1 + index % 8 if index % 3 != 1 else 0,
                            "sum_decode_kv_tokens": 64 * (index + 1) if index % 3 != 1 else 0,
                        },
                    }
                ]
                for index in range(120)
            ]
        )
        assert model.readiness_report()["ready"]
        saved = model.save_state_snapshot(tmp_path / "snapshot")
        assert saved.get("fpm_profile") is None
    finally:
        model.close()
    target = engine if scope == "engine" else engine["workers"]["aggregated"]["timing"]
    target["estimator_config"] = saved["estimator_config"]
    if root_architectures == []:
        # Native Replay permits null/missing wrapper metadata but rejects an
        # explicitly empty architecture list. The default probe must preserve that gate.
        with pytest.raises(
            PredictionExecutionError, match="checkpoint architectures must contain a nonempty architecture"
        ):
            run_prediction(
                CorePredictionConfig.model_validate(raw), stack="engine", runner_factory=EngineReplayRunnerFactory()
            )
        return
    result = run_prediction(
        CorePredictionConfig.model_validate(raw), stack="engine", runner_factory=EngineReplayRunnerFactory()
    )
    assert (result.summary["completed_requests"], result.summary["total_output_tokens"]) == (2, 4)
    args = result.replay_spec.backend_deployment.agg_engine_args
    assert "state_cache" not in args
    assert "state_cache" not in result.native
    assert args["timing_model"]["config"]["estimator_config"] == saved["estimator_config"]
    assert not [warning for warning in recwarn if "default estimate" in str(warning.message)]


@pytest.mark.parametrize("timing", [_FIXED_TIMING, {"type": "polynomial"}])
def test_custom_timing_keeps_token_only_cache_without_checkpoint_validation(
    local_k3_prediction, timing, monkeypatch, recwarn
):
    from aisim.predict import run_prediction
    from aisim_core.sdk import models

    def unexpected(*args, **kwargs):
        pytest.fail("custom timing must not inspect the checkpoint for default state sizing")

    monkeypatch.setattr(models, "_get_model_info", unexpected)
    local_k3_prediction["engine"].pop("database_mode")
    worker = local_k3_prediction["engine"]["workers"]["aggregated"]
    worker["timing"] = timing
    worker["kv_cache"].update(block_size=64, bytes_per_token=16)
    result = run_prediction(
        CorePredictionConfig.model_validate(local_k3_prediction),
        stack="engine",
        runner_factory=EngineReplayRunnerFactory(),
    )
    assert (result.summary["completed_requests"], result.summary["total_output_tokens"]) == (2, 4)
    assert "state_cache" not in result.replay_spec.backend_deployment.agg_engine_args
    assert "state_cache" not in result.native
    assert not [warning for warning in recwarn if "estimates state at" in str(warning.message)]


def test_concurrent_state_estimates_preserve_warning_filters(local_k3_prediction, monkeypatch):
    config = CorePredictionConfig.model_validate(local_k3_prediction)
    engine_type = type(config.engine)
    validate = engine_type.model_validate
    entered, release = [Event(), Event()], [Event(), Event()]
    thread = local()
    # Isolate any leaked global filter binding even when this regression fails.
    filters = warnings.filters.copy()
    monkeypatch.setattr(warnings, "filters", filters.copy())

    def estimate(index):
        thread.index = index
        return compiler._with_default_state_cache(config.engine)

    def coordinated_validate(cls, raw):
        index = thread.index
        entered[index].set()
        assert release[index].wait(10), "validation was not released"
        return validate(raw)

    monkeypatch.setattr(engine_type, "model_validate", classmethod(coordinated_validate))
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(estimate, 0)
            assert entered[0].wait(10), "first validation was not reached"
            second = pool.submit(estimate, 1)
            assert entered[1].wait(10), "second validation was not reached"
            # Exit the first validation while the second is still active.
            release[0].set()
            first.result(timeout=10)
            release[1].set()
            second.result(timeout=10)
            assert warnings.filters == filters
        finally:
            for event in release:
                event.set()


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("pd", [False, True])
def test_default_state_estimate_preserves_estimator_identity(local_k3_prediction, tp, pd):
    raw = local_k3_prediction
    if pd:
        _to_pd(raw)
    raw["engine"]["ais_perf_model"] = {"tp": tp, "database_mode": raw["engine"].pop("database_mode")}
    config = CorePredictionConfig.model_validate(raw)
    identity = copy.deepcopy(config.engine.ais_perf_model)
    with pytest.warns(UserWarning, match="estimates state at"):
        if tp == 4:
            with pytest.raises(ValueError, match="entry for .* does not match.*tp: entry has 4"):
                prediction_to_replay_spec(config, estimate_missing_state_cache=True)
        else:
            spec = prediction_to_replay_spec(config, estimate_missing_state_cache=True)
            roles = ("prefill", "decode") if pd else ("aggregated",)
            for role in roles:
                assert spec.backend_deployment.performance_model_metadata[role]["config"]["tp"] == tp
    assert config.engine.ais_perf_model == identity
    for role in ("prefill", "decode") if pd else ("aggregated",):
        assert getattr(config.engine.workers, role).kv_cache.state_cache is None


@pytest.mark.parametrize(
    "scope,nested_architecture",
    [
        ("engine", False),
        ("engine", True),
        ("worker", False),
        ("worker", True),
        ("pd_prefill_shared", False),
        ("pd_decode_shared", False),
        ("pd_prefill_separate", False),
        ("pd_decode_separate", False),
    ],
)
def test_default_state_estimate_preserves_snapshot_cache_geometry(
    local_k3_prediction, tmp_path, scope, nested_architecture, recwarn
):
    from aisim.predict import run_prediction
    from aisim_core.sdk import RustForwardPassPerfModel

    raw = local_k3_prediction
    engine = raw["engine"]
    if nested_architecture:
        path = Path(engine["model"]) / "config.json"
        checkpoint = json.loads(path.read_text())
        checkpoint["text_config"]["architectures"] = checkpoint["architectures"]
        checkpoint["architectures"] = []
        path.write_text(json.dumps(checkpoint))
    engine.pop("database_mode")
    engine["estimation_mode"] = "fpm_regression"
    worker = engine["workers"]["aggregated"]
    worker["kv_cache"] = {"prefix_caching": False}
    engine["fpm_profile"] = {
        "schema_version": 1,
        "model": engine["model"],
        "architecture": "KimiK3ForConditionalGeneration",
        "model_revision": "synthetic-v1",
        "provenance": "Fictional cache resources for snapshot restoration, not serving measurements.",
        "context_length": 2048,
        "num_experts": 8,
        "deployments": [
            {
                "system": "gb300",
                "backend": "vllm",
                "backend_version": "0.32.0",
                "tp": 8,
                "dp": 1,
                "moe_tp": 1,
                "moe_ep": 8,
                "gemm_quant_mode": "bfloat16",
                "moe_quant_mode": "bfloat16",
                "fmha_quant_mode": "bfloat16",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "bfloat16",
                "resources": {
                    "weights_bytes": 100,
                    "activations_bytes": 20,
                    "runtime_overhead_bytes": 30,
                    "comm_overhead_bytes": 50,
                    "cache_layout": "grouped",
                    "cache_groups": [
                        {
                            "name": "full",
                            "kind": "attention",
                            "num_layers": 1,
                            "block_size_tokens": 64,
                            "page_size_bytes": 64,
                        },
                        {
                            "name": "state",
                            "kind": "state",
                            "num_layers": 1,
                            "block_size_tokens": 64,
                            "page_size_bytes": 64,
                            "blocks_per_request": 1,
                        },
                    ],
                    "max_num_tokens": 128,
                    "max_batch_size": 8,
                    "provenance": "Synthetic pages for snapshot restoration; no physical qualification.",
                },
            }
        ],
    }
    worker["scheduler"] = {"max_batched_tokens": 128, "max_sequences": 8}
    snapshot_role = scope.split("_")[1] if scope.startswith("pd_") else "aggregated"
    if snapshot_role != "aggregated":
        # A fictional linear profile accepts fixed blocks, including a shared typed cache.
        # It still excludes its role from default state insertion, just like a grouped profile.
        resources = engine["fpm_profile"]["deployments"][0]["resources"]
        resources.pop("cache_groups")
        resources.update(cache_layout="linear", kv_bytes_per_token=32)
        _to_pd(raw)
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment
    args = getattr(deployment, "agg_engine_args" if snapshot_role == "aggregated" else f"{snapshot_role}_engine_args")
    request = args["timing_model"]["config"]
    # Replay strips these capacity controls before constructing its timing model too.
    for name in (
        "gpu_memory_utilization",
        "mem_fraction_static",
        "free_gpu_memory_fraction",
        "cuda_graph_reserved_bytes",
    ):
        request.pop(name, None)
    model = RustForwardPassPerfModel.best_available(request)
    try:
        iterations = []
        for index in range(120):
            prefill = snapshot_role != "decode" and (snapshot_role == "prefill" or index % 3 != 0)
            decode = snapshot_role != "prefill" and (snapshot_role == "decode" or index % 3 != 1)
            iterations.append(
                [
                    {
                        "version": 1,
                        "wall_time": 0.001 + index * 0.000001,
                        "scheduled_requests": {
                            "num_prefill_requests": int(prefill),
                            "sum_prefill_tokens": 32 * (index + 1) if prefill else 0,
                            "num_decode_requests": 1 + index % 8 if decode else 0,
                            "sum_decode_kv_tokens": 64 * (index + 1) if decode else 0,
                        },
                    }
                ]
            )
        model.tune_with_fpms(iterations)
        assert model.readiness_report()["ready"]
        saved = model.save_state_snapshot(tmp_path / "snapshot")
    finally:
        model.close()
    del engine["fpm_profile"]
    if scope.startswith("pd_"):
        _, snapshot_role, ownership = scope.split("_")
        workers = engine["workers"]
        for role in ("prefill", "decode"):
            workers[role]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 64}
        workers[snapshot_role]["timing"]["estimator_config"] = saved["estimator_config"]
        estimated_role = "decode" if snapshot_role == "prefill" else "prefill"
        workers[estimated_role]["timing"].update(estimation_mode="op_level", database_mode="SOL")
        if ownership == "shared":
            cache = KvCachePredictionConfig.model_validate(worker["kv_cache"])
            for role in ("prefill", "decode"):
                workers[role]["kv_cache"] = cache
        config = CorePredictionConfig.model_validate(raw)
        assert (config.engine.workers.prefill.kv_cache is config.engine.workers.decode.kv_cache) == (
            ownership == "shared"
        )
        before = config.model_copy(deep=True)
        # A snapshot owns one role's cache; default sizing cannot bridge the mixed case,
        # even when the caller supplied the same typed cache for both roles.
        with pytest.raises(ValueError, match="default estimate.*both prefill and decode"):
            run_prediction(config, stack="engine", runner_factory=EngineReplayRunnerFactory())
        assert config == before
        assert config.engine.workers.prefill.kv_cache.state_cache is None
        assert config.engine.workers.decode.kv_cache.state_cache is None
        assert not [warning for warning in recwarn if "estimates state at" in str(warning.message)]
        return
    if scope == "engine":
        engine["estimator_config"] = saved["estimator_config"]
    else:
        # A role override must win over engine controls, just as it does for timing.
        engine["estimator_config"] = {"correction": {"enabled": False}}
        worker["timing"]["estimator_config"] = saved["estimator_config"]
    config = CorePredictionConfig.model_validate(raw)
    result = run_prediction(config, stack="engine", runner_factory=EngineReplayRunnerFactory())
    assert (result.summary["completed_requests"], result.summary["total_output_tokens"]) == (2, 4)
    args = result.replay_spec.backend_deployment.agg_engine_args
    assert "state_cache" not in args
    assert args["timing_model"]["config"]["estimator_config"] == saved["estimator_config"]
    assert not [warning for warning in recwarn if "default estimate" in str(warning.message)]


def _save_timing_snapshot(raw, role, path):
    from aisim_core.sdk import RustForwardPassPerfModel

    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment
    args = getattr(deployment, "agg_engine_args" if role == "aggregated" else f"{role}_engine_args")
    request = copy.deepcopy(args["timing_model"]["config"])
    # These capacity controls are not part of native Replay's timing-model request.
    for name in (
        "gpu_memory_utilization",
        "mem_fraction_static",
        "free_gpu_memory_fraction",
        "cuda_graph_reserved_bytes",
    ):
        request.pop(name, None)
    model = RustForwardPassPerfModel.best_available(request)
    try:
        saved = model.save_state_snapshot(path)
        assert saved.get("fpm_profile") is None
        return saved["estimator_config"]
    finally:
        model.close()


@pytest.mark.parametrize("scope", ["engine", "worker", "pd", "pd_mixed"])
@pytest.mark.parametrize("authored_state", [False, True])
def test_state_estimate_uses_snapshot_kv_dtype(local_k3_prediction, tmp_path, scope, authored_state):
    from aisim.predict import run_prediction

    raw = local_k3_prediction
    raw["engine"].update(estimation_mode="op_level", fallback_policy="deny", transfer_policy=[])
    if scope.startswith("pd"):
        _to_pd(raw, kv_transfer={"bytes_per_token": "auto", "bandwidth_gb_per_second": 0.000001})
    workers = raw["engine"]["workers"]
    dtypes = {role: "bfloat16" if scope == "pd_mixed" and role == "decode" else "fp8" for role in workers}
    for role, worker in workers.items():
        worker["timing"]["kvcache_quant_mode"] = dtypes[role]
        worker["kv_cache"].update(block_size=128, state_cache={}, prefix_caching=False)
    snapshots = {role: _save_timing_snapshot(raw, role, tmp_path / role) for role in workers}
    for role, worker in workers.items():
        saved = snapshots[role]
        if scope == "engine":
            raw["engine"]["estimator_config"] = saved
        else:
            # A worker snapshot overrides the engine's estimator controls.
            raw["engine"]["estimator_config"] = {"correction": {"enabled": False}}
            worker["timing"]["estimator_config"] = saved
        del worker["timing"]["kvcache_quant_mode"]
        if not authored_state:
            del worker["kv_cache"]["state_cache"]

    results = []
    for restate_dtype in (False, True):
        spelling = copy.deepcopy(raw)
        if restate_dtype:
            for role, worker in spelling["engine"]["workers"].items():
                worker["timing"]["kvcache_quant_mode"] = dtypes[role]
        with pytest.warns(UserWarning, match="estimates state at") if not authored_state else nullcontext():
            result = run_prediction(
                CorePredictionConfig.model_validate(spelling),
                stack="engine",
                runner_factory=EngineReplayRunnerFactory(),
            )
        assert (result.summary["completed_requests"], result.summary["total_output_tokens"]) == (2, 4)
        results.append(result)

    for role, dtype in dtypes.items():
        expected_rate, expected_state = (16, 2048) if dtype == "fp8" else (32, 4096)
        for result in results:
            args = getattr(
                result.replay_spec.backend_deployment,
                "agg_engine_args" if role == "aggregated" else f"{role}_engine_args",
            )
            # Independent geometry: one MLA layer stores (8 latent + 8 rotary) elements/token;
            # the KDA state is padded to one 128-token page, per TP8 rank.
            assert args["kv_cache_bytes_per_token"] == expected_rate
            assert args["state_cache"] == {"bytes_per_request": expected_state}
            if scope.startswith("pd"):
                assert args["kv_transfer_bytes_per_token"] == 16  # the prefill rank's FP8 payload
    assert results[0].summary["mean_ttft_ms"] == pytest.approx(results[1].summary["mean_ttft_ms"])


@pytest.mark.parametrize(
    "role_modes",
    [
        {"aggregated": "op_level"},
        {"aggregated": "fpm_interpolation"},
        {"prefill": "op_level", "decode": "auto"},
        {"prefill": "auto", "decode": "op_level"},
        {"prefill": "fpm_interpolation", "decode": "auto"},
        {"prefill": "auto", "decode": "fpm_interpolation"},
    ],
)
def test_default_state_estimate_preserves_unified_role_timing(local_k3_prediction, role_modes):
    raw = local_k3_prediction
    if "prefill" in role_modes:
        _to_pd(raw)
    raw["engine"]["ais_perf_model"] = [
        {"worker_type": role, "estimation_mode": mode, "database_mode": raw["engine"]["database_mode"]}
        for role, mode in role_modes.items()
    ]
    del raw["engine"]["database_mode"]
    authored = copy.deepcopy(raw)
    for worker in authored["engine"]["workers"].values():
        worker["kv_cache"]["state_cache"] = {}
    expected = prediction_to_replay_spec(CorePredictionConfig.model_validate(authored)).backend_deployment
    actual = _default_estimate(raw)
    for role, mode in role_modes.items():
        field = "agg_engine_args" if role == "aggregated" else f"{role}_engine_args"
        args = getattr(actual, field)
        assert args == getattr(expected, field)
        assert args["timing_model"]["config"]["estimation_mode"] == mode


@pytest.mark.parametrize("explicit_role", ["prefill", "decode"])
def test_run_prediction_replays_default_state_with_unified_role_timing(local_k3_prediction, explicit_role):
    from aisim.predict import run_prediction

    raw = _to_pd(local_k3_prediction)
    raw["engine"]["ais_perf_model"] = [
        {
            "worker_type": role,
            "estimation_mode": "op_level" if role == explicit_role else "auto",
            "database_mode": raw["engine"]["database_mode"],
        }
        for role in ("prefill", "decode")
    ]
    del raw["engine"]["database_mode"]
    authored = copy.deepcopy(raw)
    for worker in authored["engine"]["workers"].values():
        worker["kv_cache"]["state_cache"] = {}
    expected = run_prediction(
        CorePredictionConfig.model_validate(authored), stack="engine", runner_factory=EngineReplayRunnerFactory()
    )
    with pytest.warns(UserWarning, match="No measurement of this deployment confirms the estimate"):
        actual = run_prediction(
            CorePredictionConfig.model_validate(raw), stack="engine", runner_factory=EngineReplayRunnerFactory()
        )
    for result in (expected, actual):
        assert (result.summary["completed_requests"], result.summary["total_output_tokens"]) == (2, 4)
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert actual.summary[metric] == pytest.approx(expected.summary[metric])
    for role in ("prefill", "decode"):
        assert actual.native["state_cache"][role]["source"] == "default_estimate"
        field = f"{role}_engine_args"
        assert getattr(actual.replay_spec.backend_deployment, field) == getattr(
            expected.replay_spec.backend_deployment, field
        )


@pytest.mark.parametrize("pd", [False, True])
def test_default_state_estimate_preserves_legacy_auto_fpm_timing(local_k3_prediction, tmp_path, pd):
    raw = local_k3_prediction
    if pd:
        _to_pd(raw)
    for role, worker in raw["engine"]["workers"].items():
        worker["timing"].update(
            forward_model="fpm", estimation_mode="auto", fpm_parquet_path=str(tmp_path / f"{role}.parquet")
        )
    authored = copy.deepcopy(raw)
    for worker in authored["engine"]["workers"].values():
        worker["kv_cache"]["state_cache"] = {}
    expected = prediction_to_replay_spec(CorePredictionConfig.model_validate(authored)).backend_deployment
    actual = _default_estimate(raw)
    for role in raw["engine"]["workers"]:
        field = "agg_engine_args" if role == "aggregated" else f"{role}_engine_args"
        args = getattr(actual, field)
        assert args == getattr(expected, field)
        timing = args["timing_model"]["config"]
        assert timing["estimation_mode"] == "auto"
        assert timing["estimator_config"]["fpm_interpolation"]["fpm_parquet_path"] == str(tmp_path / f"{role}.parquet")


@pytest.mark.parametrize("dcp", [1, 8])
def test_default_state_warning_describes_a_valid_manual_override(local_k3_prediction, dcp):
    raw = local_k3_prediction
    raw["engine"]["workers"]["aggregated"]["parallelism"]["decode_context"] = dcp
    deployment = _default_estimate(raw)
    info = deployment.performance_model_metadata["aggregated"]["state_cache"]
    assert f"estimates state at {info['bytes_per_request']} bytes per request per rank" in info["warning"]
    assert (
        f"reserves {info['state_blocks']} cache blocks "
        f"({info['allocated_bytes_per_request']} bytes per request per rank)"
    ) in info["warning"]
    assert "logical kv_cache.block_size" in info["warning"]
    assert "per-rank kv_cache.bytes_per_token" in info["warning"]
    cache = raw["engine"]["workers"]["aggregated"]["kv_cache"]
    cache["state_cache"] = {"bytes_per_request": info["bytes_per_request"]}
    with pytest.raises(ValueError, match="explicit .*block_size|numeric .*block_size"):
        CorePredictionConfig.model_validate(raw)
    for key, report_key in (("block_size", "block_size"), ("bytes_per_token", "kv_bytes_per_token")):
        assert f"kv_cache.{key}" in info["warning"]
        cache[key] = info[report_key]
    manual = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment
    assert manual.agg_engine_args == deployment.agg_engine_args


def test_analytical_epd_preserves_default_state_provenance(local_k3_prediction, monkeypatch):
    from aisim.predict import run_prediction
    from aisim.sweeper.replay import EncoderPoolSpec
    from aisim_core import _native
    from aisim_core.sdk import engine as engine_module

    raw = local_k3_prediction
    raw["engine"].pop("database_mode")
    raw["engine"]["workers"]["encoder"] = {"mode": "analytical"}
    raw["traffic"]["source"]["images"] = {"height": 16, "width": 16, "count": 1}
    pool = EncoderPoolSpec(
        model=raw["engine"]["model"],
        system="gb300",
        backend="vllm",
        backend_version="0.32.0",
        tp=1,
        batch_size=1,
        workers=1,
        latency_ms=2.0,
        throughput_rps=100.0,
        memory_gib=0.1,
        rate_degradation=1.0,
        visual_tokens=1,
        image_height=16,
        image_width=16,
        image_count=1,
    )
    # Synthetic timing scopes avoid private checkpoints and hardware-specific operation data.
    # Keep the compiled Kimi identity, state sizing, native scheduling and overlay active.
    monkeypatch.setattr(compiler, "_prediction_encoder", lambda *_: pool)
    compile_engine = engine_module.compile_engine

    def synthetic_language_scopes(*args, **kwargs):
        spec = json.loads(_native.engine_spec_json_from_bincode(compile_engine(*args, **kwargs)))
        for phase in ("context", "generation"):
            spec[f"{phase}_ops"] = [
                {
                    "MeasuredComposite": {
                        "name": f"{phase}_synthetic_scope",
                        "system": "gb300",
                        "backend": "vllm",
                        "version": "0.32.0",
                        "is_context": phase == "context",
                        "weight_bytes": 0.0,
                        "scale_factor": 1.0,
                        "cells": [{"shape": [1, tokens, 0], "latency_ms": 1.0} for tokens in range(1, 36)],
                    }
                }
            ]
        return bytes(_native.engine_spec_bincode_from_json(json.dumps(spec)))

    monkeypatch.setattr(engine_module, "compile_engine", synthetic_language_scopes)
    config = CorePredictionConfig.model_validate(raw)
    with pytest.warns(UserWarning, match="estimates state at"):
        result = run_prediction(
            config,
            stack="engine",
            runner_factory=EngineReplayRunnerFactory(),
        )
    expected = result.replay_spec.backend_deployment.performance_model_metadata["aggregated"]["state_cache"]
    assert result.summary["completed_requests"] == 2
    assert result.summary["metric_semantics"] == "analytical_epd_overlay"
    assert result.report.metadata["state_cache"]["aggregated"] == expected
    assert result.native["state_cache"]["aggregated"] == expected
    assert expected["source"] == "default_estimate" and expected["warning"]


@pytest.mark.parametrize("role", ["aggregated", "prefill"])
@pytest.mark.parametrize("window", [{"lookahead_tokens": 1}, {"retention_interval": 128, "lookahead_tokens": 1}])
def test_resolved_state_config_keeps_its_sliding_window(window, role):
    raw = _public() if role == "aggregated" else _public_pd()
    # A typed worker is lifted to the host-aware role config.
    workers = raw["engine"]["workers"]
    workers[role]["kv_cache"]["state_cache"] = StateCacheConfig(bytes_per_request=1500, sliding_window=window)
    workers[role] = WorkerPredictionConfig.model_validate(workers[role])
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment
    args = deployment.agg_engine_args if role == "aggregated" else deployment.prefill_engine_args
    assert args["state_cache"] == {"bytes_per_request": 1500, "sliding_window": window}
    with pytest.raises(ValidationError):
        StateCacheConfig(bytes_per_request=10, sliding_window={"lookahead_tokens": 1 << 64})


@pytest.fixture
def auto_dsv4_payload():
    return _auto_payload(FLASH, {"blocks": 64})


@pytest.mark.parametrize(
    "state_cache,token_bytes,state_bytes",
    [({}, 3915, 26058240), ({"indexer_cache_dtype": "mxfp4"}, 3585, 23856768)],
)
def test_auto_dsv4_geometry_reaches_native_wire(
    auto_dsv4_payload, forbid_estimators, state_cache, token_bytes, state_bytes
):
    auto_dsv4_payload["engine"]["workers"]["aggregated"]["kv_cache"]["state_cache"] = state_cache
    config = CorePredictionConfig.model_validate(auto_dsv4_payload)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate_json(config.model_dump_json()))
    args = spec.backend_deployment.agg_engine_args
    assert (args["block_size"], args["kv_cache_bytes_per_token"], args["num_gpu_blocks"]) == (256, token_bytes, 64)
    assert args["state_cache"] == {"bytes_per_request": state_bytes, "sliding_window": {"lookahead_tokens": 64}}
    info = spec.backend_deployment.performance_model_metadata["aggregated"]["state_cache"]
    indexer = state_cache.get("indexer_cache_dtype", "fp8")
    assert (info["source"], info["state_blocks"], info["indexer_cache_dtype"]) == ("inferred", 26, indexer)
    assert EngineReplayRunnerFactory().create(0).run(spec).metrics["completed_requests"] == 1


@pytest.mark.parametrize(("global_dtype", "worker_dtype"), [("bfloat16", "fp8"), ("fp8", "bfloat16")])
def test_auto_state_sizes_the_worker_kv_dtype(auto_dsv4_payload, forbid_estimators, global_dtype, worker_dtype):
    # The worker's dtype overrides the global one, as it does for compute.
    auto_dsv4_payload["engine"].update(hardware="b200_sxm", kvcache_quant_mode=global_dtype)
    worker = auto_dsv4_payload["engine"]["workers"]["aggregated"]
    worker.update(timing={"type": "default", "kvcache_quant_mode": worker_dtype})
    worker["parallelism"]["moe_expert"] = 8
    config = CorePredictionConfig.model_validate(auto_dsv4_payload)
    if worker_dtype != "fp8":
        with pytest.raises(ValueError, match="fp8_ds_mla"):
            prediction_to_replay_spec(config)
        return
    args = prediction_to_replay_spec(config).backend_deployment.agg_engine_args
    assert args["state_cache"] == {"bytes_per_request": 26058240, "sliding_window": {"lookahead_tokens": 64}}


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"prefix_match_unit": 64}, "leave prefix_match_unit unset"),
        ({"state_cache": {"retention_interval": 384}}, "multiple of the resolved block_size"),
    ],
)
def test_auto_dsv4_validates_sliding_window_inputs(auto_dsv4_payload, forbid_estimators, changes, error):
    auto_dsv4_payload["engine"]["workers"]["aggregated"]["kv_cache"].update(changes)
    with pytest.raises(ValueError, match=error):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(auto_dsv4_payload))


def test_auto_dsv4_mtp_state_includes_draft_rows(auto_dsv4_payload, forbid_estimators):
    # MTP needs default timing; B200 has the DeepSeek V4 vLLM data.
    auto_dsv4_payload["engine"].update(hardware="b200_sxm", nextn=1, nextn_accepted=1.0)
    worker = auto_dsv4_payload["engine"]["workers"]["aggregated"]
    worker.update(timing={"type": "default"}, parallelism={"tensor": 8, "moe_expert": 8})
    worker["kv_cache"]["state_cache"] = {"retention_interval": 32768}
    config = CorePredictionConfig.model_validate(auto_dsv4_payload)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate_json(config.model_dump_json()))
    assert spec.backend_deployment.agg_engine_args["state_cache"] == {
        "bytes_per_request": 30067200,
        "sliding_window": {"lookahead_tokens": 64, "retention_interval": 32768},
    }


@pytest.mark.parametrize("mtp", [False, True])
def test_auto_dsv4_runs_with_host_offload_on_an_offloading_connector(auto_dsv4_payload, forbid_estimators, mtp):
    """Sizing knows the state is a sliding window: G2 keeps it under either offloading name, MTP with its block drop."""
    worker = auto_dsv4_payload["engine"]["workers"]["aggregated"]
    if mtp:
        # MTP needs default timing; B200 has the DeepSeek V4 vLLM data.
        speculation = {"kind": "mtp", "params": {"depth": 1}, "expected_accepted_tokens": 1.0}
        auto_dsv4_payload["engine"].update(hardware="b200_sxm", speculation=speculation)
        worker.update(timing={"type": "default"}, parallelism={"tensor": 8, "moe_expert": 8})
    kv_cache = worker["kv_cache"]
    for connector in ("offloading_v0_24", "offloading_v0_32"):
        kv_cache["host_offload"] = {"num_host_blocks": 64, "connector": connector}
        spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(auto_dsv4_payload))
        args = spec.backend_deployment.agg_engine_args
        assert args["native_host_offload"]["num_host_blocks"] == 64
        assert "sliding_window" in args["state_cache"]
        assert EngineReplayRunnerFactory().create(0).run(spec).metrics["completed_requests"] == 1
    kv_cache["host_offload"]["connector"] = "simple_cpu_v0_32"
    with pytest.raises(ValueError, match="connector=simple_cpu_v0_32"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(auto_dsv4_payload))


def test_auto_dsv4_pd_transfers_rows_and_state(auto_dsv4_payload, forbid_estimators):
    _to_pd(auto_dsv4_payload, kv_transfer={"bytes_per_token": "auto", "bandwidth_gb_per_second": 50})
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(auto_dsv4_payload)).backend_deployment
    for args in (deployment.prefill_engine_args, deployment.decode_engine_args):
        assert args["kv_transfer_bytes_per_token"] == 3915
        assert args["state_cache"] == {"bytes_per_request": 26058240, "sliding_window": {"lookahead_tokens": 64}}


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"capacity": {"type": "fixed", "bytes": 4 * 21233664 - 1}}, "capacity must fit"),
        ({"prefix_match_unit": 512}, "divisor"),
        ({"state_cache": {"retention_interval": 768}}, "requires inferred DeepSeek V4"),
        ({"state_cache": {"sliding_window_lookahead_tokens": 64}}, "requires bytes_per_request"),
    ],
)
def test_auto_state_validates_capacity_and_prefix_after_resolution(auto_k3_payload, changes, error):
    auto_k3_payload["engine"]["workers"]["aggregated"]["kv_cache"].update(changes)
    config = CorePredictionConfig.model_validate(auto_k3_payload)
    with pytest.raises(ValueError, match=error):
        prediction_to_replay_spec(config)


def test_prefill_checkpoint_matches_the_resolved_block_size(auto_k3_payload, forbid_estimators):
    # 64 is a requested page size that resolves to 768-token blocks.
    kv = auto_k3_payload["engine"]["workers"]["aggregated"]["kv_cache"]
    kv.update(block_size=64, prefix_match_unit=768, state_cache={"prefill_checkpoint": True})
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(auto_k3_payload))
    assert spec.backend_deployment.agg_engine_args["block_size"] == 768


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"state_cache": {"prefill_checkpoint": True}}, "prefill_checkpoint requires prefix_match_unit equal"),
        (
            {"state_cache": {}, "host_offload": {"num_host_blocks": 8, "connector": "offloading_v0_32"}},
            "host_offload requires prefix_match_unit equal",
        ),
    ],
)
def test_block_rules_reject_a_unit_below_the_resolved_block_size(auto_k3_payload, forbid_estimators, changes, error):
    # 128 divides the resolved 768-token block but is not equal to it.
    kv = auto_k3_payload["engine"]["workers"]["aggregated"]["kv_cache"]
    kv.update(block_size=64, prefix_match_unit=128, **changes)
    config = CorePredictionConfig.model_validate(auto_k3_payload)
    with pytest.raises(ValueError, match=error):
        prediction_to_replay_spec(config)


def test_auto_state_matches_manual_partial_prefix_replay(auto_k3_payload, forbid_estimators):
    payload = auto_k3_payload
    payload["engine"]["context_length"] = 32768
    worker = payload["engine"]["workers"]["aggregated"]
    worker["scheduler"] = {"max_batched_tokens": 8192}
    cache = worker["kv_cache"]
    cache.update(block_size=128, bytes_per_token=13824, prefix_match_unit=128)
    cache["capacity"] = {"type": "fixed", "blocks": 512}
    payload["traffic"]["source"].update(input_tokens=24300, output_tokens=2, cached_prefix_tokens=24192)
    payload["traffic"]["stop"]["requests"] = 2
    automatic = prediction_to_replay_spec(CorePredictionConfig.model_validate(payload))
    args = automatic.backend_deployment.agg_engine_args
    assert args["block_size"] == 1536
    assert args["prefix_match_unit"] == 128
    assert args["state_cache"] == {"bytes_per_request": 61046784}
    cache.update(block_size=1536, state_cache=args["state_cache"])
    manual = prediction_to_replay_spec(CorePredictionConfig.model_validate(payload))
    assert manual.backend_deployment.agg_engine_args == args
    for spec in (automatic, manual):
        metrics = EngineReplayRunnerFactory().create(0).run(spec).metrics
        assert metrics["completed_requests"] == 2
        assert metrics["total_output_tokens"] == 4
        assert metrics["committed_prefill_tokens"] == 48600 - 24192
        assert metrics["prefix_cache_reused_ratio"] == pytest.approx(24192 / 48600)


def _runtime_memory_profile(kv_cache_bytes):
    def deployment(system, kv_cache_bytes):
        runtime = {"kv_cache_bytes": kv_cache_bytes, "gpu_memory_utilization": 0.92, "max_model_len": 2048}
        resources = {"kv_bytes_per_token": 3585, "cache_layout": "linear", "max_num_tokens": 8192}
        return {
            "system": system, "backend": "vllm", "backend_version": "0.25.1", "tp": 8, "pp": 1, "dp": 1,
            "moe_tp": 8, "moe_ep": 1, "cp": 1, "gemm_quant_mode": "fp8_block", "moe_quant_mode": "fp8_block",
            "fmha_quant_mode": "fp8", "comm_quant_mode": "half", "kv_cache_dtype": "fp8", "worker_type": "aggregated",
            "resources": {**resources, "max_batch_size": 256, "provenance": "test"}
            | {"runtime_memory": {**runtime, "provenance": "test"}},
        }  # fmt: skip

    return {
        "schema_version": 1, "model": FLASH, "model_revision": "1" * 40, "architecture": "DeepseekV4ForCausalLM",
        "context_length": 2048, "num_experts": 256, "provenance": "test",
        # The other system's pool must not be read for this worker.
        "deployments": [deployment("h200_sxm", kv_cache_bytes), deployment("b200_sxm", 1 << 40)],
    }  # fmt: skip


def test_auto_dsv4_state_sizes_its_pool_from_profile_runtime_memory(auto_dsv4_payload, forbid_estimators):
    payload = auto_dsv4_payload
    worker = payload["engine"]["workers"]["aggregated"]
    worker["kv_cache"]["state_cache"] = {"indexer_cache_dtype": "mxfp4"}
    worker["kv_cache"]["capacity"] = {"memory_fraction": 0.92}
    worker["timing"] = {"type": "default"}
    worker["parallelism"]["moe_tensor"] = 8
    profile = _runtime_memory_profile(256 * 3585 * 50 + 7)
    # "max" resolves to the profile's context_length, which equals the recorded max_model_len.
    payload["engine"].update(backend_version="0.25.1", fpm_profile=profile, context_length="max")
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(payload))
    # The recorded bytes in whole blocks of the resolved geometry: a derived, not a user-fixed, capacity.
    assert spec.backend_deployment.agg_engine_args["num_gpu_blocks"] == 50
    runtime = RecordingRuntime()
    EngineReplayRunnerFactory(runtime=runtime).create(0).run(spec)
    assert runtime.execution_spec["spec"]["engine"]["num_gpu_blocks_is_explicit"] is False

    # Each setting that describes a pool other than the recorded one is rejected when the config is validated.
    def cache(engine):
        return engine["workers"]["aggregated"]["kv_cache"]

    def resources(engine):
        return engine["fpm_profile"]["deployments"][0]["resources"]

    def parallelism(engine):
        return engine["workers"]["aggregated"]["parallelism"]

    def grouped(engine):
        group = {"name": "kv", "kind": "attention", "num_layers": 1, "block_size_tokens": 256, "page_size_bytes": 1}
        resources(engine).update(cache_layout="grouped", cache_groups=[group], kv_bytes_per_token=None)
        cache(engine).update(prefix_caching=False)

    for match, change in (
        ("memory_fraction must match", lambda e: cache(e).pop("capacity")),
        (
            "exceeds .* runtime_memory.max_model_len",
            lambda e: resources(e)["runtime_memory"].update(max_model_len=2047),
        ),
        ("records runtime_memory", lambda e: resources(e).pop("runtime_memory")),
        ("unset cuda_graph_reserved_bytes", lambda e: cache(e)["capacity"].update(cuda_graph_reserved_bytes=1)),
        ("requires .*prefill_context=1", lambda e: parallelism(e).update(prefill_context=2)),
        ("requires .*decode_context=1", lambda e: parallelism(e).update(decode_context=2)),
        ("requires a linear FPM cache", grouped),
    ):
        invalid = copy.deepcopy(payload)
        change(invalid["engine"])
        with pytest.raises(ValueError, match=match):
            CorePredictionConfig.model_validate(invalid)


def test_speculative_state_reservations_reach_native_rank(forbid_estimators):
    state = {"bytes_per_request": 1500, "num_speculative_states": 2}
    raw = _public(
        timing="default",
        state_cache=state,
        prefix_match_unit=16,
        capacity={"type": "fixed", "blocks": 32},
    )
    raw["engine"].update(nextn=2, nextn_accepted=2.0)
    config = CorePredictionConfig.model_validate(raw)
    spec = prediction_to_replay_spec(config)
    runtime = RecordingRuntime()
    EngineReplayRunnerFactory(runtime=runtime).create(0).run(spec)
    assert runtime.execution_spec["spec"]["engine"]["rank"]["state_cache"] == state


def test_speculative_states_require_capacity_and_matching_depth():
    with pytest.raises(ValidationError, match="must fit"):
        KvCachePredictionConfig.model_validate({**KV, "state_cache": {**STATE, "num_speculative_states": 3}})
    raw = _public(state_cache={**STATE, "num_speculative_states": 1})
    with pytest.raises(ValidationError, match="must match"):
        CorePredictionConfig.model_validate(raw)


def test_speculative_states_do_not_multiply_inferred_state_geometry():
    raw = _public(timing="default", state_cache={"num_speculative_states": 1})
    raw["engine"].update(nextn=1, nextn_accepted=1.0)
    with pytest.raises(ValidationError, match="requires explicit bytes_per_request"):
        CorePredictionConfig.model_validate(raw)


MTP = {"kind": "mtp", "params": {"depth": 3}, "expected_accepted_tokens": 2.12}


def test_hybrid_switches_and_g2_under_mtp_reach_the_native_rank(forbid_estimators):
    state = {**STATE, "num_speculative_states": 3, "prefill_checkpoint": True, "junction_checkpoints": True}
    host = {"num_host_blocks": 64, "connector": "simple_cpu_v0_32"}
    raw = _public(
        timing="default",
        state_cache=state,
        prefix_match_unit=64,
        host_offload=host,
        capacity={"type": "fixed", "blocks": 32},
    )
    raw["engine"]["speculation"] = {**MTP, "disable_eagle_block_drop": True}
    config = CorePredictionConfig.model_validate(raw)
    config = CorePredictionConfig.model_validate_json(config.model_dump_json())
    runtime = RecordingRuntime()
    EngineReplayRunnerFactory(runtime=runtime).create(0).run(prediction_to_replay_spec(config))
    rank = runtime.execution_spec["spec"]["engine"]["rank"]
    assert rank["state_cache"] == state
    assert rank["native_host_offload"]["connector"] == "simple_cpu_v0_32"
    assert (rank["aic_nextn"], rank["disable_eagle_block_drop"]) == (3, True)


def test_hybrid_prefix_cache_switches_default_off(forbid_estimators):
    raw = _public(timing="default", prefix_match_unit=64)
    raw["engine"]["speculation"] = MTP
    config = CorePredictionConfig.model_validate(raw)
    # Configs that do not use the switches keep their descriptor and rank.
    engine = config.model_dump(mode="json")["engine"]
    assert "disable_eagle_block_drop" not in engine["speculation"]
    assert engine["workers"]["aggregated"]["kv_cache"]["state_cache"] == {
        **STATE,
        "mamba_cache_dtype": "auto",
        "indexer_cache_dtype": "auto",
        "retention_interval": None,
        "sliding_window_lookahead_tokens": None,
    }
    runtime = RecordingRuntime()
    EngineReplayRunnerFactory(runtime=runtime).create(0).run(prediction_to_replay_spec(config))
    rank = runtime.execution_spec["spec"]["engine"]["rank"]
    assert rank["state_cache"] == STATE
    assert "disable_eagle_block_drop" not in rank
    with pytest.raises(ValidationError, match="requires an explicit prefix_match_unit"):
        KvCachePredictionConfig.model_validate({**KV, "state_cache": {**STATE, "junction_checkpoints": True}})
    checkpoint = {**KV, "state_cache": {**STATE, "prefill_checkpoint": True}, "prefix_match_unit": 32}
    with pytest.raises(ValidationError, match="prefill_checkpoint requires prefix_match_unit equal to block_size"):
        KvCachePredictionConfig.model_validate(checkpoint)


def test_the_drop_switch_requires_vllm():
    raw = _public(timing="default", state_cache=None)
    raw["engine"]["backend"] = "sglang"
    raw["engine"]["speculation"] = {**MTP, "disable_eagle_block_drop": True}
    with pytest.raises(ValidationError, match="disable_eagle_block_drop requires backend=vllm"):
        CorePredictionConfig.model_validate(raw)


def test_mtp_with_g2_and_a_state_cache_needs_the_drop_off(auto_k3_payload, forbid_estimators):
    error = "with host_offload and state_cache requires disable_eagle_block_drop"
    host = {"num_host_blocks": 8, "connector": "simple_cpu_v0_32"}
    raw = _public(timing="default", state_cache=STATE, prefix_match_unit=64, host_offload=host)
    raw["engine"]["speculation"] = MTP
    with pytest.raises(ValidationError, match=error):
        CorePredictionConfig.model_validate(raw)
    # An inferred state is known to be recurrent only at sizing.
    auto_k3_payload["engine"]["speculation"] = MTP
    worker = auto_k3_payload["engine"]["workers"]["aggregated"]
    worker["timing"] = {"type": "default"}
    worker["kv_cache"].update(block_size=768, prefix_match_unit=768, host_offload=host)
    with pytest.raises(ValueError, match=error):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(auto_k3_payload))
