# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from pydantic import ValidationError

import aisim.recommend as recommend_module
from aisim import EngineReplayRunnerFactory
from aisim.config import CorePredictionConfig, CoreRecommendationConfig
from aisim.config.engine import MtpDepthSearch, SchemeSpeculationConfig
from aisim.generator.request import SweeperCandidateError, from_sweeper_candidate
from aisim.predict import run_prediction
from aisim.recommend import _state_capacity_resolver, recommendation_to_sweeper, run_recommendation
from aisim.sweeper.model_hw import NoViableParallelConfig
from aisim.sweeper.parallel_enum import ParallelShape
from aisim.sweeper.result import CandidateStatus
from aisim.sweeper.search_space import enumerate_branches

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]


def _kimi_recommendation(*, mode="aggregated", blocks=64, context=8192):
    worker = {
        "parallelism": {
            "preset": [
                {"replicas": 1, "tensor": tp, "pipeline": 1, "attention_data": 1, "moe_tensor": tp, "moe_expert": 1}
                for tp in (4, 8)
            ]
        },
        "scheduler": {"max_batched_tokens": 128, "max_sequences": 1},
        "kv_cache": {"block_size": 64, "capacity": {"type": "fixed", "blocks": blocks}, "state_cache": {}},
    }
    return CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "model": "moonshotai/Kimi-K3",
                "hardware": "h200_sxm",
                "backend": "vllm",
                "backend_version": "0.32.0",
                "mode": mode,
                "context_length": context,
                "estimation_mode": "op_level",
                "database_mode": "SOL",
                "speculation": {"kind": "mtp", "depth": {"choices": [0, 1]}, "acceptance_rates": [1.0]},
                "workers": dict.fromkeys(("aggregated",) if mode == "aggregated" else ("prefill", "decode"), worker),
                **(
                    {"kv_transfer": {"bytes_per_token": "auto", "bandwidth_gb_per_second": 50}}
                    if mode != "aggregated"
                    else {}
                ),
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 8, "output_tokens": 4},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 2},
            },
            "optimization": {"target": "throughput", "constraints": {"max_candidate_gpus": 16}},
            "optimizer": {"algorithm": "random", "max_trials": 8, "parallelism": 1, "seed": 42},
        }
    )


def test_inferred_state_pages_survive_recommendation_pruning_and_replay(monkeypatch, supervised_child_budget):
    # Requested geometry holds only 4096 tokens. Prediction resolves TP4/TP8
    # pages to 1472/768 tokens, with three state pages reserved on each rank.
    config = CoreRecommendationConfig.model_validate_json(_kimi_recommendation().model_dump_json())
    factory = EngineReplayRunnerFactory(determinism="canonical_v1")
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    result = run_recommendation(config, stack="engine", runner_factory=factory, show_progress=False)
    pairs = set()
    for candidate in result.candidates:
        depth = candidate.config["mtp_depth"]
        tp = candidate.config["tp"]
        pairs.add((depth, tp))
        if depth:
            # K3's DSPARK graph intentionally rejects explicit MTP. Retaining
            # topology candidates must preserve that separate native failure.
            assert candidate.status == CandidateStatus.FAILED
            assert "Explicit MTP modeling is unsupported for KimiK3" in candidate.reason
            continue
        assert candidate.status == CandidateStatus.FEASIBLE, candidate.reason
        with pytest.raises(SweeperCandidateError, match="deployment generation is unsupported.*saved prediction YAML"):
            from_sweeper_candidate(candidate)
        saved = CorePredictionConfig.model_validate(candidate.prediction_config)
        assert saved.engine.workers.aggregated.parallelism.tensor == tp
        direct = run_prediction(saved, stack="engine", runner_factory=factory)
        assert direct.summary["total_output_tokens"] == 8
        for key in ("total_output_tokens", "output_throughput_tok_s", "mean_output_token_throughput_per_user"):
            assert candidate.metrics[key] == direct.summary[key]
    assert pairs == {(depth, tp) for depth in (0, 1) for tp in (4, 8)}


@pytest.mark.parametrize("mode", ["aggregated", "disaggregated"])
def test_inferred_state_capacity_is_rank_local_and_rejects_insufficient_pools(mode):
    config = _kimi_recommendation(mode=mode, blocks=8)
    smart = recommendation_to_sweeper(config)
    resolver = _state_capacity_resolver(config, smart)
    roles = ("aggregated",) if mode == "aggregated" else ("prefill", "decode")
    for role in roles:
        # Independent expected geometry from K3's TP8 sizing contract: five
        # remaining 768-token pages, rather than eight requested 64-token pages.
        assert resolver("vllm", role, ParallelShape(tp=8, dp=1, moe_tp=8, moe_ep=1)) == 5 * 768
    # Even the larger TP4 pages have only 5*1472=7360 tokens, below 8192.
    with pytest.raises(NoViableParallelConfig):
        enumerate_branches(smart, max_seq_len=8192, fixed_capacity_resolver=resolver)


@pytest.mark.parametrize("heterogeneous", [False, True])
def test_inferred_state_capacity_reaches_both_disaggregated_roles(heterogeneous):
    raw = _kimi_recommendation(mode="disaggregated").model_dump(mode="json")
    if heterogeneous:
        raw["engine"]["workers"]["prefill"]["hardware"] = "gb200"
    config = CoreRecommendationConfig.model_validate(raw)
    smart = recommendation_to_sweeper(config)
    branches = enumerate_branches(
        smart, max_seq_len=8192, fixed_capacity_resolver=_state_capacity_resolver(config, smart)
    )
    assert len(branches) == 1
    assert {(c.prefill.shape.tp, c.decode.shape.tp) for c in branches[0].parallel_configs} == {
        (p, d) for p in (4, 8) for d in (4, 8)
    }


@pytest.mark.parametrize("depths, expected_tokens", [([0, 1], 3584), ([1], 3072)])
def test_explicit_state_capacity_reserves_working_and_speculative_pages(depths, expected_tokens):
    raw = _kimi_recommendation().model_dump(mode="json")
    raw["engine"]["speculation"]["depth"]["choices"] = depths
    raw["engine"]["workers"]["aggregated"]["kv_cache"].update(
        bytes_per_token=8, state_cache={"bytes_per_request": 4096}
    )
    config = CoreRecommendationConfig.model_validate(raw)
    smart = recommendation_to_sweeper(config)
    resolver = _state_capacity_resolver(config, smart)
    # 4096 state bytes take eight 64-token pages. Depth one reserves another
    # eight scratch pages; the mixed search must retain depth zero's capacity.
    assert resolver("vllm", "aggregated", ParallelShape(tp=8, dp=1, moe_tp=8, moe_ep=1)) == expected_tokens


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_disaggregated_mtp_search_accepts_host_offload_without_kvcr(role):
    raw = _kimi_recommendation(mode="disaggregated").model_dump(mode="json")
    for worker in raw["engine"]["workers"].values():
        if worker is not None:
            worker["kv_cache"].pop("state_cache")
    raw["engine"]["workers"][role]["kv_cache"]["host_offload"] = {"num_host_blocks": 32}
    config = CoreRecommendationConfig.model_validate(raw)
    saved = CoreRecommendationConfig.model_validate_json(config.model_dump_json())
    assert saved.engine.speculation.depth.choices == [0, 1]
    assert getattr(saved.engine.workers, role).kv_cache.host_offload.num_host_blocks == 32


@pytest.mark.parametrize("role", ["aggregated", "prefill", "decode"])
@pytest.mark.parametrize("context", [3072, 3300], ids=["exact-fit", "insufficient"])
def test_selected_hybrid_geometry_must_hold_role_context(role, context):
    mode = "aggregated" if role == "aggregated" else "disaggregated"
    raw = _kimi_recommendation(mode=mode, context=3072).model_dump(mode="json")
    raw["engine"]["model"] = "Qwen/Qwen3-30B-A3B"
    for worker in raw["engine"]["workers"].values():
        if worker is not None:
            # Capacity is per rank, even with multiple attention-DP ranks.
            worker["parallelism"]["preset"] = [
                {"replicas": 1, "tensor": 1, "pipeline": 1, "attention_data": 2, "moe_tensor": 1, "moe_expert": 2}
            ]
            worker["kv_cache"].update(bytes_per_token=8, state_cache={"bytes_per_request": 4096})
    worker = raw["engine"]["workers"][role]
    worker["kv_cache"]["block_size"] = {"choices": [64, 128]}
    if role == "aggregated":
        raw["engine"]["context_length"] = context
    else:
        worker["context_length"] = context
    raw["optimizer"]["max_trials"] = 4
    config = CoreRecommendationConfig.model_validate(raw)
    result = run_recommendation(
        config,
        stack="engine",
        runner_factory=EngineReplayRunnerFactory(determinism="canonical_v1"),
        show_progress=False,
    )
    pairs = set()
    prefix = "agg" if role == "aggregated" else role
    for candidate in result.candidates:
        depth, block_size = candidate.config["mtp_depth"], candidate.config[f"{prefix}_block_size"]
        pairs.add((depth, block_size))
        # 64 * 64 tokens minus eight pages for the working state and eight
        # more for depth one's scratch state leaves 3584/3072 tokens per rank.
        if context == 3300 and (depth, block_size) == (1, 64):
            assert candidate.status == CandidateStatus.INFEASIBLE
            assert f"workers.{role}" in candidate.reason
            assert "3072" in candidate.reason and "3300" in candidate.reason
            assert candidate.prediction_config is None
        else:
            assert candidate.status == CandidateStatus.FEASIBLE, candidate.reason
            saved = CorePredictionConfig.model_validate(candidate.prediction_config)
            assert getattr(saved.engine.workers, role).kv_cache.block_size == block_size
    assert pairs == {(depth, block_size) for depth in (0, 1) for block_size in (64, 128)}


@pytest.mark.parametrize(
    "context, blocks, prefix_caching, depth_one_fits",
    [
        (3000, 64, True, False),
        (2561, 64, True, False),
        (2560, 64, True, True),
        (3000, 64, False, True),
        (128, 18, True, True),
    ],
    ids=["checkpoint-overflow", "output-overflow", "exact-fit", "prefix-caching-disabled", "eagle-block-drop"],
)
def test_selected_hybrid_geometry_reserves_prefill_checkpoint(
    context, blocks, prefix_caching, depth_one_fits, monkeypatch, supervised_child_budget
):
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    raw = _kimi_recommendation(context=context, blocks=blocks).model_dump(mode="json")
    raw["engine"]["model"] = "Qwen/Qwen3-30B-A3B"
    worker = raw["engine"]["workers"]["aggregated"]
    worker["parallelism"]["preset"] = [
        {"replicas": 1, "tensor": 1, "pipeline": 1, "attention_data": 1, "moe_tensor": 1, "moe_expert": 1}
    ]
    worker["kv_cache"].update(
        bytes_per_token=8,
        prefix_caching=prefix_caching,
        prefix_match_unit=64,
        state_cache={"bytes_per_request": 4096, "prefill_checkpoint": True},
    )
    raw["optimizer"]["max_trials"] = 2
    if context == 2560:
        worker["scheduler"]["max_batched_tokens"] = 4096
        raw["traffic"]["source"].update(input_tokens=context - 1, output_tokens=1)
        raw["traffic"]["stop"] = {"requests": 1}
    factory = EngineReplayRunnerFactory(determinism="canonical_v1")
    result = run_recommendation(
        CoreRecommendationConfig.model_validate(raw),
        stack="engine",
        runner_factory=factory,
        show_progress=False,
    )
    candidates = {candidate.config["mtp_depth"]: candidate for candidate in result.candidates}
    assert set(candidates) == {0, 1}
    assert candidates[0].status == CandidateStatus.FEASIBLE, candidates[0].reason
    candidate = candidates[1]
    if depth_one_fits:
        assert candidate.status == CandidateStatus.FEASIBLE, candidate.reason
        if context == 2560:
            saved = CorePredictionConfig.model_validate(candidate.prediction_config)
            direct = run_prediction(saved, stack="engine", runner_factory=factory)
            assert candidate.metrics["total_output_tokens"] == direct.summary["total_output_tokens"] == 1
    else:
        # Of 64 blocks, working state, scratch and the checkpoint each take eight.
        # The remaining 40 blocks hold 2560 tokens, including the first output token.
        assert candidate.status == CandidateStatus.INFEASIBLE
        assert "prefill checkpoint" in candidate.reason
        assert "2560" in candidate.reason and f"context_length={context}" in candidate.reason
        assert candidate.prediction_config is None


@pytest.mark.parametrize("block_sizes", [[1, 64], [64], [1]], ids=["mixed", "valid", "invalid"])
def test_explicit_state_block_size_search_skips_invalid_geometry(block_sizes):
    raw = _kimi_recommendation(context=256).model_dump(mode="json")
    raw["engine"]["speculation"] = {"kind": "mtp", "depth": {"choices": [0]}, "acceptance_rates": []}
    raw["engine"]["workers"]["aggregated"]["kv_cache"].update(
        block_size={"choices": block_sizes}, bytes_per_token=8, state_cache={"bytes_per_request": 4096}
    )
    if block_sizes == [1]:
        with pytest.raises(ValidationError, match="aggregated KV block_size has no value supported"):
            CoreRecommendationConfig.model_validate(raw)
        return

    config = CoreRecommendationConfig.model_validate(raw)
    smart = recommendation_to_sweeper(config)
    resolver = _state_capacity_resolver(config, smart)
    branches = enumerate_branches(smart, max_seq_len=256, fixed_capacity_resolver=resolver)
    assert len(branches) == 1
    assert {parallel.shape.tp for parallel in branches[0].parallel_configs} == {4, 8}


@pytest.mark.parametrize("mode", ["aggregated", "disaggregated"])
@pytest.mark.parametrize("backend", ["sglang", {"choices": ["vllm", "sglang"]}])
def test_state_cache_mtp_search_rejects_unsupported_backend_before_sampling(mode, backend):
    raw = _kimi_recommendation(mode=mode).model_dump(mode="json")
    raw["engine"].update(backend=backend, backend_version=None)
    with pytest.raises(ValidationError, match="state_cache requires backend=vllm"):
        CoreRecommendationConfig.model_validate(raw)


def test_state_cache_mtp_search_requires_absolute_load():
    raw = _kimi_recommendation().model_dump(mode="json")
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.5}
    with pytest.raises(ValidationError, match="hybrid state-cache recommendation requires an absolute traffic load"):
        CoreRecommendationConfig.model_validate(raw)


def test_depth_curve_is_conditional_and_excludes_bonus():
    sweep = MtpDepthSearch(kind="mtp", depth={"choices": [0, 1, 3]}, acceptance_rates=[0.5, 0.5, 0.25])
    assert sweep.at_depth(0) is None
    assert sweep.at_depth(1).expected_accepted_tokens == 0.5
    # P(reach 1) + P(reach 2) + P(reach 3).
    assert sweep.at_depth(3).expected_accepted_tokens == 0.5 + 0.25 + 0.0625
    with pytest.raises(ValidationError, match="largest MTP depth"):
        MtpDepthSearch(kind="mtp", depth={"choices": [0, 3]}, acceptance_rates=[1])
    with pytest.raises(ValidationError):
        MtpDepthSearch(kind="mtp", depth={"choices": [8]}, acceptance_rates=[1] * 8)


@pytest.mark.parametrize(
    "rates, error",
    [
        ([0.5], "one conditional probability per draft position"),
        ([0.5, 0.5, 0.25], "expected_accepted_tokens must match the MTP acceptance curve"),
    ],
)
def test_fixed_mtp_prediction_validates_acceptance_curve(rates, error):
    with pytest.raises(ValidationError, match=error):
        SchemeSpeculationConfig(kind="mtp", params={"depth": 3}, acceptance_rates=rates, expected_accepted_tokens=1.0)


@pytest.mark.parametrize("variant", ["attention", "attention-null-worker", "hybrid-offload"])
def test_mtp_search_replays_each_saved_depth_and_topology(variant, tmp_path, monkeypatch, supervised_child_budget):
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    hybrid = variant == "hybrid-offload"
    if variant == "attention-null-worker":
        original = recommend_module._candidate_prediction

        def candidate_prediction(*args, **kwargs):
            prediction = original(*args, **kwargs)
            prediction["engine"]["workers"]["encoder"] = None
            return prediction

        monkeypatch.setattr(recommend_module, "_candidate_prediction", candidate_prediction)
    raw = {
        "engine": {
            "model": "Qwen/Qwen3-8B",
            "hardware": "h200_sxm",
            "backend": "vllm",
            "backend_version": "0.32.0",
            "mode": "aggregated",
            "context_length": 128,
            "estimation_mode": "op_level",
            "database_mode": "SOL",
            "speculation": {
                "kind": "mtp",
                "depth": {"choices": [0, 3, 7]},
                "acceptance_rates": [1, 0.75, 0.5, 0.5, 0.5, 0.5, 0.5],
                "seed": 7,
                "disable_eagle_block_drop": True,
            },
            "workers": {
                "aggregated": {
                    "parallelism": {
                        "preset": [
                            {
                                "replicas": 1,
                                "tensor": tp,
                                "pipeline": 1,
                                "attention_data": 1,
                                "moe_tensor": 1,
                                "moe_expert": 1,
                            }
                            for tp in (1, 2)
                        ]
                    },
                    "scheduler": {"max_batched_tokens": 128, "max_sequences": 8},
                    "kv_cache": {
                        "block_size": 64,
                        "prefix_match_unit": 64,
                        "bytes_per_token": 128,
                        "capacity": {"type": "fixed", "blocks": 64},
                        "state_cache": {"bytes_per_request": 8192},
                        "host_offload": {
                            "scope": "dp_rank_local",
                            "num_host_blocks": 32,
                            "connector": "offloading_v0_32",
                        },
                    },
                }
            },
        },
        "traffic": {
            "source": {"type": "synthetic", "input_tokens": 8, "output_tokens": 20},
            "load": {"type": "concurrency", "concurrency": 1},
            "stop": {"requests": 2},
        },
        "optimization": {"target": "throughput", "constraints": {"max_candidate_gpus": 2}},
        "optimizer": {"algorithm": "random", "max_trials": 6, "parallelism": 1, "seed": 42},
    }
    if hybrid:
        trace = tmp_path / "play.json"
        play = {
            "id": "test",
            "models": ["model"],
            "block_size": 64,
            "hash_id_scope": "local",
            "requests": [{"type": "s", "t": t, "model": "model", "in": 64, "out": 20, "hash_ids": [1]} for t in (0, 1)],
        }
        trace.write_text(json.dumps(play), encoding="utf-8")
        raw["traffic"] = {
            "source": {"type": "trace", "format": "weka", "paths": [str(trace)], "block_size": 64},
            "load": {"type": "trace_timestamps", "agentic_lanes": 1},
        }
    else:
        cache = raw["engine"]["workers"]["aggregated"]["kv_cache"]
        for key in ("state_cache", "prefix_match_unit", "host_offload"):
            del cache[key]
    config = CoreRecommendationConfig.model_validate(raw)
    factory = EngineReplayRunnerFactory(determinism="canonical_v1")
    result = run_recommendation(config, stack="engine", runner_factory=factory, show_progress=False)
    pairs = set()
    for candidate in result.candidates:
        assert candidate.status == CandidateStatus.FEASIBLE, candidate.reason
        if variant == "attention-null-worker":
            assert candidate.prediction_config["engine"]["workers"]["encoder"] is None
        saved = CorePredictionConfig.model_validate(candidate.prediction_config)
        depth = candidate.config["mtp_depth"]
        pairs.add((depth, saved.engine.workers.aggregated.parallelism.tensor))
        assert (saved.engine.speculation.num_speculative_tokens if saved.engine.speculation else 0) == depth
        if depth:
            assert saved.engine.speculation.acceptance_rates == raw["engine"]["speculation"]["acceptance_rates"][:depth]
        if hybrid:
            state = saved.engine.workers.aggregated.kv_cache.state_cache
            assert (state.num_speculative_states or 0) == depth
        direct = run_prediction(saved, stack="engine", runner_factory=factory)
        assert direct.summary["total_output_tokens"] == 40
        for key in ("total_output_tokens", "output_throughput_tok_s", "mean_output_token_throughput_per_user"):
            assert candidate.metrics[key] == direct.summary[key]
    assert pairs == {(depth, tp) for depth in (0, 3, 7) for tp in (1, 2)}
