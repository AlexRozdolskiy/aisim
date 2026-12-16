# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A recommendation sizes the request state and the cache pool of a recurrent-state model itself."""

import dataclasses
import logging
import re
from pathlib import Path

import pytest

import aisim.recommend as recommend_module
import aisim.state_size as state_size_module
from aisim import EngineReplayRunnerFactory
from aisim.compiler import prediction_to_replay_spec
from aisim.config import CorePredictionConfig, CoreRecommendationConfig
from aisim.generator.request import SweeperCandidateError, from_sweeper_candidate
from aisim.predict import run_prediction
from aisim.recommend import _estimates_request_state, run_recommendation
from aisim.state_size import DEFAULT_STATE_ESTIMATE_ARCHITECTURES, STATE_CACHE_ARCHITECTURES
from aisim.sweeper.kv_estimate import estimate_kv_tokens, resolve_backend_version
from aisim.sweeper.model_hw import NoViableParallelConfig, parallel_configs_for
from aisim.sweeper.parallel_enum import ParallelShape
from aisim.sweeper.result import CandidateStatus

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]

KIMI_K3 = "moonshotai/Kimi-K3"
_STATE_WARNING = "keeps a recurrent state for every request"


def _kimi_recommendation(*, mode="aggregated", worker=None, gpus=32, **engine):
    """Kimi K3 with no cache settings at all; formula-only timing needs no operation tables."""
    roles = ("aggregated",) if mode == "aggregated" else ("prefill", "decode")
    return CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "model": KIMI_K3,
                "hardware": "b200_sxm",
                "backend": "vllm",
                "backend_version": "0.32.0",
                "mode": mode,
                "context_length": 2048,
                # An estimator policy belongs to default timing only.
                **({} if worker and "timing" in worker else {"estimation_mode": "op_level", "database_mode": "SOL"}),
                "workers": dict.fromkeys(roles, worker or {}),
                **engine,
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 64, "output_tokens": 4},
                "load": {"type": "concurrency", "concurrency": 2},
                "stop": {"requests": 4},
            },
            "optimization": {"target": "throughput", "constraints": {"max_candidate_gpus": gpus}},
            "optimizer": {"algorithm": "random", "max_trials": 4, "parallelism": 1, "seed": 42},
        }
    )


@pytest.mark.parametrize("mode", ["aggregated", "disaggregated"])
def test_recommendation_sizes_kimi_k3_state_and_pool_itself(mode, monkeypatch, caplog, supervised_child_budget):
    # The search's default scheduler range reaches 1024 sequences. A state reserved for each of them left
    # no shape any token capacity, and Replay refused every candidate that carried no state geometry.
    factory = EngineReplayRunnerFactory(determinism="canonical_v1")
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    with caplog.at_level(logging.WARNING, logger="aisim.recommend"):
        result = run_recommendation(
            _kimi_recommendation(mode=mode), stack="engine", runner_factory=factory, show_progress=False
        )
    # One notice for the search; each candidate records its own sizes.
    notices = [record.getMessage() for record in caplog.records if _STATE_WARNING in record.getMessage()]
    assert len(notices) == 1 and "default GPU-memory estimate" in notices[0]

    roles = ("aggregated",) if mode == "aggregated" else ("prefill", "decode")
    assert result.provenance.config["search_space"]["estimate_request_state"] is True
    assert len(result.candidates) == 4
    for candidate in result.candidates:
        assert candidate.status == CandidateStatus.FEASIBLE, candidate.reason
        # The weights alone overflow a B200 below 16 ranks, so the memory model, not a fixed pool, picks
        # the shapes.
        widths = {candidate.config[key] for key in (("tp",) if mode == "aggregated" else ("prefill_tp", "decode_tp"))}
        assert widths == {16}
        state = candidate.provenance.runner_metadata["state_cache"]
        assert sorted(state) == sorted(roles)
        for role in roles:
            assert state[role]["source"] == "default_estimate"
            assert state[role]["capacity_source"] == "gpu_memory_estimate"
            assert "comes from the default GPU-memory estimate" in state[role]["warning"]
        with pytest.raises(SweeperCandidateError, match="deployment generation is unsupported.*saved prediction YAML"):
            from_sweeper_candidate(candidate)
        # The saved configuration sets neither a state cache nor a capacity, and predicts the same result.
        saved = CorePredictionConfig.model_validate(candidate.prediction_config)
        for role in roles:
            cache = getattr(saved.engine.workers, role).kv_cache
            assert cache.state_cache is None and cache.capacity.type == "default"
        with pytest.warns(UserWarning, match="comes from the default GPU-memory estimate"):
            direct = run_prediction(saved, stack="engine", runner_factory=factory)
        assert direct.summary["completed_requests"] == 4
        for key in ("total_output_tokens", "output_throughput_tok_s", "mean_output_token_throughput_per_user"):
            assert candidate.metrics[key] == direct.summary[key]


def _compiled_free_tokens(*, slots, batched_tokens):
    """Tokens the compiled worker can cache beside one request state."""
    payload = {
        "engine": {
            "model": KIMI_K3,
            "hardware": "b200_sxm",
            "backend": "vllm",
            "mode": "aggregated",
            "context_length": 2048,
            "workers": {
                "aggregated": {
                    "parallelism": {"tensor": 16, "moe_tensor": 1, "moe_expert": 16},
                    "scheduler": {"max_batched_tokens": batched_tokens, "max_sequences": slots},
                }
            },
        },
        "traffic": {
            "source": {"type": "synthetic", "input_tokens": 64, "output_tokens": 4},
            "load": {"type": "concurrency", "concurrency": 1},
            "stop": {"requests": 1},
        },
    }
    with pytest.warns(UserWarning, match="comes from the default GPU-memory estimate"):
        deployment = prediction_to_replay_spec(
            CorePredictionConfig.model_validate(payload), estimate_missing_state_cache=True
        ).backend_deployment
    args = deployment.agg_engine_args
    state_blocks = deployment.performance_model_metadata["aggregated"]["state_cache"]["state_blocks"]
    return (args["num_gpu_blocks"] - state_blocks) * args["block_size"]


@pytest.mark.parametrize("slots, batched_tokens", [(256, 8192), (1024, 32768)])
def test_pruning_counts_the_tokens_the_compiled_worker_has_beside_one_state(slots, batched_tokens):
    version = resolve_backend_version("b200_sxm", "vllm")
    common = dict(
        model_name=KIMI_K3,
        hardware_sku="b200_sxm",
        backend="vllm",
        backend_version=version,
        max_batch_size=slots,
        max_num_tokens=batched_tokens,
    )
    shape = ParallelShape(tp=16, dp=1, moe_tp=1, moe_ep=16)
    one_request = estimate_kv_tokens(shape, request_state=True, **common)
    # Pruning and the candidate's own compilation count the same tokens.
    assert one_request == _compiled_free_tokens(slots=slots, batched_tokens=batched_tokens) > 2_000_000
    # The plain count reserves a state for every scheduler slot, which takes the whole pool at 1024 slots.
    per_slot = estimate_kv_tokens(shape, **common)
    assert per_slot < one_request and (per_slot == 0) == (slots == 1024)
    # Below 16 ranks the weights leave no pool to divide, whichever way the state is counted.
    narrow = ParallelShape(tp=8, dp=1, moe_tp=1, moe_ep=8)
    assert estimate_kv_tokens(narrow, request_state=True, **common) is None


def test_pruning_estimates_request_state_only_when_the_search_does():
    kwargs = dict(
        gpu_budget=16,
        deployment_mode="agg",
        backend="vllm",
        max_seq_len=2048,
        max_num_tokens=32768,
        max_batch_size=1024,
    )
    # A search that adds no state cache keeps the plain count, which its token-only workers are sized by.
    with pytest.raises(NoViableParallelConfig):
        parallel_configs_for(KIMI_K3, "b200_sxm", **kwargs)
    configs = parallel_configs_for(KIMI_K3, "b200_sxm", estimate_request_state=True, **kwargs)
    assert configs and {config.shape.tp for config in configs} == {16}


def test_fixed_timing_search_is_pruned_and_sized_as_before(monkeypatch, supervised_child_budget, caplog):
    # Fixed timing asks Replay for no state, so its token-only workers keep the per-slot count: the
    # default scheduler range still leaves no shape, and nothing announces an estimate.
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    config = _kimi_recommendation(worker={"timing": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}})
    with caplog.at_level(logging.WARNING, logger="aisim.recommend"), pytest.raises(NoViableParallelConfig):
        run_recommendation(config, stack="engine", runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    assert not [record for record in caplog.records if _STATE_WARNING in record.getMessage()]


def test_estimated_state_search_requires_an_absolute_load():
    raw = _kimi_recommendation().model_dump(mode="json")
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.5}
    config = CoreRecommendationConfig.model_validate(raw)
    with pytest.raises(ValueError, match="kv_capacity_fraction load does not count.*absolute traffic load"):
        _estimates_request_state(config, ["vllm"], EngineReplayRunnerFactory())


def test_fixed_pool_search_does_not_announce_a_gpu_memory_pool(caplog):
    worker = {"kv_cache": {"capacity": {"type": "fixed", "blocks": 4096}}}
    with caplog.at_level(logging.WARNING, logger="aisim.recommend"):
        assert _estimates_request_state(_kimi_recommendation(worker=worker), ["vllm"], EngineReplayRunnerFactory())
    (notice,) = [record.getMessage() for record in caplog.records if _STATE_WARNING in record.getMessage()]
    assert "Every vLLM candidate estimates that state. No measurement" in notice


def test_recommendation_reports_a_gpu_budget_below_the_model_weights(monkeypatch, supervised_child_budget):
    # Here the GPU budget is the cause, so the search names it before any replay.
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    with pytest.raises(NoViableParallelConfig, match="gpu_budget=8"):
        run_recommendation(
            _kimi_recommendation(gpus=8),
            stack="engine",
            runner_factory=EngineReplayRunnerFactory(),
            show_progress=False,
        )


@pytest.mark.parametrize("architecture", sorted(STATE_CACHE_ARCHITECTURES - DEFAULT_STATE_ESTIMATE_ARCHITECTURES))
def test_recommendation_refuses_a_recurrent_model_it_cannot_size(architecture, monkeypatch, caplog):
    for module in (recommend_module, state_size_module):
        monkeypatch.setattr(module, "checkpoint_architecture", lambda model: architecture)
    with (
        caplog.at_level(logging.WARNING, logger="aisim.recommend"),
        pytest.raises(ValueError, match=rf"\({architecture}\) keeps a recurrent state.*cannot size that state"),
    ):
        _estimates_request_state(_kimi_recommendation(), ["vllm"], EngineReplayRunnerFactory())
    assert not [record for record in caplog.records if _STATE_WARNING in record.getMessage()]
    # Another backend keeps its own state rules, such as SGLang's Mamba pool.
    assert not _estimates_request_state(_kimi_recommendation(), ["vllm", "sglang"], EngineReplayRunnerFactory())


class _Factory:
    def __init__(self, **capabilities):
        self._capabilities = dataclasses.replace(EngineReplayRunnerFactory().capabilities(), **capabilities)

    def capabilities(self):
        return self._capabilities


@pytest.mark.parametrize(
    "overrides, capabilities",
    [
        # A runner that owns missing geometry keeps it.
        ({}, {"uses_compiler_state_cache_estimate": False}),
        ({}, {"supports_state_cache": False}),
        # A model that Replay accepts with a token-only cache is searched as before.
        ({"model": "Qwen/Qwen3-32B"}, {}),
        # Fixed timing skips checkpoint-based state validation.
        ({"worker": {"timing": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}}}, {}),
    ],
    ids=["runner-owns-geometry", "runner-without-state-cache", "token-only-model", "fixed-timing"],
)
def test_recommendation_leaves_other_searches_unchanged(overrides, capabilities, caplog):
    with caplog.at_level(logging.WARNING, logger="aisim.recommend"):
        assert not _estimates_request_state(_kimi_recommendation(**overrides), ["vllm"], _Factory(**capabilities))
    assert not [record for record in caplog.records if _STATE_WARNING in record.getMessage()]


def test_state_cache_architectures_match_native_replay():
    source = (Path(__file__).parents[1] / "crates/core/src/python.rs").read_text(encoding="utf-8")
    body = re.search(r"fn architecture_requires_state_cache\(architecture: &str\) -> bool \{(.*?)\n\}", source, re.S)
    assert body is not None
    assert set(re.findall(r'"(\w+)"', body.group(1))) == STATE_CACHE_ARCHITECTURES
    assert DEFAULT_STATE_ESTIMATE_ARCHITECTURES <= STATE_CACHE_ARCHITECTURES
