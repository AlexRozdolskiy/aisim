# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import yaml
from pydantic import ValidationError

from aisim import EngineReplayRunnerFactory
from aisim.config import CorePredictionConfig, CoreRecommendationConfig
from aisim.predict import run_prediction
from aisim.recommend import recommendation_to_sweeper, run_recommendation
from aisim.sweeper import Sweeper
from aisim.sweeper.config import SearchSpace, SmartSearchConfig
from aisim.sweeper.result import CandidateStatus

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]


def test_recommendation_tokenization_requires_engine_stack(monkeypatch, supervised_child_budget):
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    config = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "model": "example/model",
                "hardware": "h200_sxm",
                "mode": "aggregated",
                "workers": {"aggregated": {}},
                "tokenization": {"base_ms": 1.0},
            },
            "optimization": {"target": "throughput"},
        }
    )
    with pytest.raises(ValueError, match="engine.tokenization requires --stack engine"):
        run_recommendation(config, stack="dynamo", runner_factory=EngineReplayRunnerFactory(), show_progress=False)


@pytest.mark.parametrize(
    "settings",
    [
        {"afd_roles": {"aggregated": {"type": "afd", "afd": {"a_batch_size": 1}}}},
        {"encoder": {}},
        {"deployment_mode": ["unsupported"]},
    ],
    ids=["afd", "encoder", "deployment_mode"],
)
def test_sweeper_tokenization_requires_token_replay(settings):
    with pytest.raises(ValidationError, match="engine.tokenization requires token replay without AFD or encoder pools"):
        SearchSpace(model_name="example/model", hardware_sku="h200_sxm", tokenization={"base_ms": 1.0}, **settings)


@pytest.mark.parametrize(
    "field", ["agg_frontend", "agg_frontend_by_transport", "prefill_frontend", "prefill_frontend_by_transport"]
)
def test_sweeper_tokenization_rejects_sglang_frontend_stages(field):
    with pytest.raises(ValidationError, match="engine.tokenization cannot be combined with SGLang frontend stages"):
        SearchSpace(
            model_name="example/model",
            hardware_sku="h200_sxm",
            backend=["sglang"],
            tokenization={"base_ms": 1.0},
            **{field: {}},
        )


@pytest.mark.parametrize("mode", ["aggregated", "disaggregated"])
def test_tokenization_affects_agentx_score_sla_and_saved_replay(mode, tmp_path, monkeypatch, supervised_child_budget):
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    trace = tmp_path / "play.json"
    trace.write_text(
        json.dumps(
            {
                "id": "test",
                "models": ["model"],
                "block_size": 64,
                "hash_id_scope": "local",
                "requests": [
                    {"type": "s", "t": time, "model": "model", "in": 64, "out": 8, "hash_ids": [1]} for time in (0, 1)
                ],
            }
        ),
        encoding="utf-8",
    )
    worker = {
        "parallelism": {
            "preset": False,
            "replicas": 1,
            "tensor": 1,
            "pipeline": 1,
            "attention_data": 1,
            "moe_tensor": 1,
            "moe_expert": 1,
        },
        "scheduler": {"max_sequences": 8, "max_batched_tokens": 128},
        "timing": {"type": "fixed", "prefill_ms": 2, "decode_ms": 1},
        "kv_cache": {"block_size": 64, "bytes_per_token": 128, "capacity": {"type": "fixed", "blocks": 64}},
    }
    roles = ("aggregated",) if mode == "aggregated" else ("prefill", "decode")
    metric = "time_to_first_token.p50"
    raw = {
        "engine": {
            "model": "Qwen/Qwen3-0.6B",
            "hardware": "h200_sxm",
            "backend": "vllm",
            "mode": mode,
            "context_length": 128,
            "workers": dict.fromkeys(roles, worker),
        },
        "traffic": {
            "source": {"type": "trace", "format": "weka", "paths": [str(trace)], "block_size": 64},
            "load": {"type": "trace_timestamps", "agentic_lanes": 1},
        },
        "optimization": {
            "target": metric,
            "strict_sla": True,
            "constraints": {
                "max_candidate_gpus": len(roles),
                "metrics": [{"metric": metric, "operator": "lte", "threshold": 7.0}],
            },
        },
        "optimizer": {"algorithm": "random", "max_trials": 1, "parallelism": 1, "seed": 42},
    }
    if mode == "disaggregated":
        raw["engine"]["kv_transfer"] = {"bytes_per_token": 128, "bandwidth_gb_per_second": 50}
    factory = EngineReplayRunnerFactory(determinism="canonical_v1")

    def recommend():
        return run_recommendation(
            CoreRecommendationConfig.model_validate(raw), stack="engine", runner_factory=factory, show_progress=False
        )

    [baseline] = recommend().selected_candidates
    assert "tokenization" not in baseline.prediction_config["engine"]

    tokenization = {"workers": 2, "base_ms": 8.0, "per_input_token_us": 25.0}
    raw["engine"]["tokenization"] = tokenization
    result = recommend()
    [rejected] = result.candidates
    assert rejected.status == CandidateStatus.INFEASIBLE, rejected.reason
    assert metric in rejected.reason
    assert not result.selected_candidates

    raw["optimization"]["strict_sla"] = False
    [candidate] = recommend().selected_candidates
    expected_ttft = baseline.metrics["median_ttft_ms"] + 8.0 + 64 * 25.0 / 1000
    assert candidate.metrics["median_ttft_ms"] == pytest.approx(expected_ttft)
    assert candidate.score == pytest.approx(-expected_ttft)
    assert candidate.config["tokenization"] == tokenization

    saved = tmp_path / "prediction.yaml"
    saved.write_text(yaml.safe_dump(candidate.prediction_config), encoding="utf-8")
    prediction = CorePredictionConfig.from_yaml(saved)
    assert prediction.engine.tokenization.model_dump() == tokenization
    direct = run_prediction(prediction, stack="engine", runner_factory=factory)
    assert direct.summary["total_output_tokens"] == 16
    for name in ("median_ttft_ms", "output_throughput_tok_s"):
        assert direct.summary[name] == candidate.metrics[name]

    sdk_config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    sdk_path = tmp_path / "sweep.yaml"
    sdk_path.write_text(yaml.safe_dump(sdk_config.model_dump(mode="json", exclude_defaults=True)), encoding="utf-8")
    [swept] = Sweeper(runner_factory=factory, show_progress=False).run(SmartSearchConfig.from_yaml(sdk_path)).candidates
    assert swept.status == CandidateStatus.FEASIBLE, swept.reason
    assert swept.config["tokenization"] == tokenization
    assert swept.metrics["median_ttft_ms"] == pytest.approx(expected_ttft)
