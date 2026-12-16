# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend branch enumeration and runner-capability filtering."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

import aisim.sweeper as sweeper_api
import aisim.sweeper.search_space as search_space_module
from aisim.config import CoreRecommendationConfig
from aisim.recommend import recommendation_to_sweeper
from aisim.sweeper.config import SmartSearchConfig
from aisim.sweeper.deploy import build_backend_deployment
from aisim.sweeper.kv_estimate import NoPerfDatabase, resolve_backend_version
from aisim.sweeper.model_hw import ModelHardware, NoViableParallelConfig
from aisim.sweeper.parallel_enum import (
    DisaggParallelConfig,
    ParallelShape,
    ReplicaParallelConfig,
    enumerate_disagg_configs,
)
from aisim.sweeper.replay import RunnerCapabilities
from aisim.sweeper.sample import unroll_sample
from aisim.sweeper.sampler import RandomBranchSampler
from aisim.sweeper.search_space import (
    RunnerIncompatibleError,
    branch_knob_choices,
    enumerate_branches,
)
from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
from aisim_core.sdk.errors import ModelBuildRefusal
from aisim_core.sdk.memory import KVCacheEstimator

TRACE = str(Path(__file__).parent / "data" / "mooncake_tiny.jsonl")

_AGG_CFG = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
_DISAGG_DP1_CFG = DisaggParallelConfig(prefill=_AGG_CFG, decode=_AGG_CFG)
_DP8_CFG = ReplicaParallelConfig(ParallelShape(tp=1, dp=8, moe_tp=1, moe_ep=8), replicas=1)
_DISAGG_DP8_CFG = DisaggParallelConfig(prefill=_AGG_CFG, decode=_DP8_CFG)


def _config(**search_overrides) -> SmartSearchConfig:
    search_space = {
        "model_name": "deepseek-ai/DeepSeek-V3",
        "hardware_sku": "gb200",
        "backend": ["trtllm"],
        "deployment_mode": ["agg"],
        "gpu_budget": 16,
    }
    search_space.update(search_overrides)
    return SmartSearchConfig(
        search_space=search_space,
        workload={"trace_path": TRACE},
    )


def _capabilities(*pairs):
    return RunnerCapabilities(supported_backend_topologies=tuple(pairs))


def test_runner_incompatible_error_is_public():
    assert sweeper_api.RunnerIncompatibleError is RunnerIncompatibleError
    assert "RunnerIncompatibleError" in sweeper_api.__all__
    assert issubclass(RunnerIncompatibleError, NoViableParallelConfig)


def test_branch_knobs_are_backend_only_and_mode_specific():
    search_space = _config().search_space

    agg = branch_knob_choices(search_space, "agg")
    disagg = branch_knob_choices(search_space, "disagg")

    assert set(agg) == {"agg_max_num_batched_tokens", "agg_max_num_seqs"}
    assert set(disagg) == {
        "prefill_max_num_batched_tokens",
        "prefill_max_num_seqs",
        "decode_max_num_batched_tokens",
        "decode_max_num_seqs",
    }
    assert not {"router_mode", "planner_scaling_policy", "num_g2_blocks"} & set(agg)


def test_enumerate_real_backend_space_honors_runner_topologies():
    config = _config(
        deployment_mode=["agg", "disagg"],
        backend=["trtllm"],
        gpu_budget=16,
    )
    capabilities = _capabilities(("trtllm", "agg"))

    with pytest.warns(UserWarning, match="runner-incompatible.*trtllm"):
        branches = enumerate_branches(config, runner_capabilities=capabilities)

    assert [branch.deployment_mode for branch in branches] == ["agg"]
    branch = branches[0]
    assert branch.knob_choices["backend"] == ["trtllm"]
    assert branch.parallel_configs
    assert all(config.total_gpus <= 16 for config in branch.parallel_configs)
    assert all(branch.supported_backends[config] == frozenset({"trtllm"}) for config in branch.parallel_configs)
    assert "agg_max_num_seqs" in branch.knob_choices


# The bundled BF16 checkpoint also fits on one GPU. These topology tests do
# not need an uncached FP8 checkpoint or a live Hugging Face request.
@pytest.mark.model("Qwen/Qwen3-VL-30B-A3B-Instruct")
def test_single_gpu_moe_branch_materializes_backend_deployment():
    config = _config(
        model_name="Qwen/Qwen3-VL-30B-A3B-Instruct",
        hardware_sku="gb200",
        backend=["vllm"],
        deployment_mode=["agg"],
        gpu_budget=1,
    )
    (branch,) = enumerate_branches(
        config,
        runner_capabilities=_capabilities(("vllm", "agg")),
    )
    expected = ReplicaParallelConfig(
        ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1),
        replicas=1,
    )
    assert branch.parallel_configs == (expected,)

    selection = {
        "deployment_mode": "agg",
        **{name: values[0] for name, values in branch.knob_choices.items()},
    }
    sample = unroll_sample(
        search_space=config.search_space,
        selection=selection,
        parallel_config=expected,
    )
    deployment = build_backend_deployment(
        sample,
        backend_version=resolve_backend_version("gb200", "vllm"),
    )

    assert deployment.parallel_config == {
        "tp": 1,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp": 1,
        "moe_ep": 1,
        "strategy": "tp",
        "replicas": 1,
    }
    engine = deployment.agg_engine_args
    assert engine["aic_model_path"] == "Qwen/Qwen3-VL-30B-A3B-Instruct"
    assert engine["aic_tp_size"] == 1
    assert engine["aic_attention_dp_size"] == 1
    # Engine defaults are one, so the payload omits redundant MoE dimensions;
    # the explicit values remain in deployment.parallel_config above.
    assert "aic_moe_tp_size" not in engine
    assert "aic_moe_ep_size" not in engine


@pytest.mark.model("Qwen/Qwen3-VL-30B-A3B-Instruct")
def test_single_gpu_moe_disagg_branch_materializes_both_roles():
    config = _config(
        model_name="Qwen/Qwen3-VL-30B-A3B-Instruct",
        hardware_sku="gb200",
        backend=["vllm"],
        deployment_mode=["disagg"],
        gpu_budget=2,
    )
    (branch,) = enumerate_branches(
        config,
        runner_capabilities=_capabilities(("vllm", "disagg")),
    )
    role = ReplicaParallelConfig(
        ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1),
        replicas=1,
    )
    expected = DisaggParallelConfig(prefill=role, decode=role)
    assert branch.parallel_configs == (expected,)

    selection = {
        "deployment_mode": "disagg",
        **{name: values[0] for name, values in branch.knob_choices.items()},
    }
    sample = unroll_sample(
        search_space=config.search_space,
        selection=selection,
        parallel_config=expected,
    )
    deployment = build_backend_deployment(
        sample,
        backend_version=resolve_backend_version("gb200", "vllm"),
    )

    assert deployment.parallel_config == {
        "prefill_tp": 1,
        "prefill_pp": 1,
        "prefill_attention_dp": 1,
        "prefill_moe_tp": 1,
        "prefill_moe_ep": 1,
        "prefill_strategy": "tp",
        "prefill_replicas": 1,
        "prefill_hardware_sku": "gb200",
        "decode_tp": 1,
        "decode_pp": 1,
        "decode_attention_dp": 1,
        "decode_moe_tp": 1,
        "decode_moe_ep": 1,
        "decode_strategy": "tp",
        "decode_replicas": 1,
        "decode_hardware_sku": "gb200",
    }


@pytest.mark.model("Qwen/Qwen3-VL-30B-A3B-Instruct")
def test_heterogeneous_disagg_branch_is_kv_feasible_on_each_role_hardware():
    config = _config(
        model_name="Qwen/Qwen3-VL-30B-A3B-Instruct",
        hardware_sku="h200_sxm",
        prefill_hardware_sku="h200_sxm",
        decode_hardware_sku="gb200",
        backend=["vllm"],
        deployment_mode=["disagg"],
        gpu_budget=2,
    )

    (branch,) = enumerate_branches(config, max_seq_len=4096)

    role = ReplicaParallelConfig(
        ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1),
        replicas=1,
    )
    assert branch.parallel_configs == (DisaggParallelConfig(prefill=role, decode=role),)


def test_runner_incompatible_backend_is_removed_before_perf_lookup(monkeypatch):
    calls = []

    def fake_parallel_configs(
        model,
        hardware,
        *,
        gpu_budget,
        deployment_mode,
        backend,
        backend_version=None,
        min_gpu_budget=None,
        max_seq_len=None,
        role_runtime=None,
        role_max_seq_len=None,
        systems_paths=None,
    ):
        calls.append((deployment_mode, backend))
        return [_DISAGG_DP1_CFG]

    monkeypatch.setattr("aisim.sweeper.search_space.parallel_configs_for", fake_parallel_configs)
    config = _config(
        deployment_mode=["disagg"],
        backend=["trtllm", "vllm"],
        gpu_budget=8,
    )

    (branch,) = enumerate_branches(
        config,
        runner_capabilities=_capabilities(("vllm", "disagg")),
    )

    assert calls == [("disagg", "vllm")]
    assert branch.knob_choices["backend"] == ["vllm"]
    assert branch.supported_backends[_DISAGG_DP1_CFG] == frozenset({"vllm"})


def test_heterogeneous_disagg_enumerates_each_role_on_its_effective_hardware(monkeypatch):
    calls = []

    def fake_parallel_configs(
        model,
        hardware,
        *,
        gpu_budget,
        deployment_mode,
        backend,
        worker_type,
        backend_version=None,
        min_gpu_budget=None,
        max_seq_len=None,
        role_runtime=None,
        role_max_seq_len=None,
        systems_paths=None,
        config_filter=None,
    ):
        calls.append((hardware, deployment_mode, backend_version, role_runtime, role_max_seq_len, worker_type))
        candidates = [_AGG_CFG if hardware == "h200_sxm" else _DP8_CFG]
        return [candidate for candidate in candidates if config_filter is None or config_filter(candidate)]

    monkeypatch.setattr("aisim.sweeper.search_space.parallel_configs_for", fake_parallel_configs)
    monkeypatch.setattr("aisim.sweeper.search_space.resolve_backend_version", lambda *args, **kwargs: "1.0")
    config = _config(
        deployment_mode=["disagg"],
        hardware_sku="gb200",
        prefill_hardware_sku="h200_sxm",
        prefill_context_length=64_000,
        decode_context_length=128_000,
        gpu_budget=16,
    )

    (branch,) = enumerate_branches(config)

    assert [call[:3] for call in calls] == [
        ("h200_sxm", "agg", "1.0"),
        ("gb200", "agg", "1.0"),
    ]
    assert all(set(call[3]) == {"agg"} for call in calls)
    assert [call[4] for call in calls] == [{"agg": 64_000}, {"agg": 128_000}]
    assert [call[5] for call in calls] == ["prefill", "decode"]
    expected = DisaggParallelConfig(prefill=_AGG_CFG, decode=_DP8_CFG)
    assert branch.parallel_configs == (expected,)
    assert branch.supported_backends[expected] == frozenset({"trtllm"})


def test_heterogeneous_disagg_requires_one_common_implicit_backend_version(monkeypatch):
    def role_version(hardware, backend, **kwargs):
        del backend
        return {"h200_sxm": "prefill-version", "gb200": "decode-version"}[hardware]

    monkeypatch.setattr("aisim.sweeper.search_space.resolve_backend_version", role_version)
    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        lambda *args, **kwargs: pytest.fail("shape lookup must wait for a common backend version"),
    )
    config = _config(
        deployment_mode=["disagg"],
        hardware_sku="gb200",
        prefill_hardware_sku="h200_sxm",
    )

    with pytest.raises(NoPerfDatabase, match="requires one common backend_version"):
        search_space_module._heterogeneous_disagg_configs(
            config.search_space,
            backend="trtllm",
            max_seq_len=None,
        )


@pytest.mark.parametrize("shape_error", ["Invalid quantized MoE configuration: block size", "missing operation data"])
def test_canonical_capacity_keeps_shape_rejections_local(tmp_path, monkeypatch, shape_error):
    from types import SimpleNamespace

    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolutionError, ForwardPassEstimatorResolver

    roots = [str(tmp_path / name) for name in ("first", "second")]
    for root in roots:
        Path(root).mkdir()
    config = _config(deployment_mode=["disagg"], backend_version="current", systems_paths=roots)
    rejected = ParallelShape(tp=8, dp=1, moe_tp=8, moe_ep=1)
    visited = []

    def resolve(self, backend, role, shape, block_size):
        visited.append((role, shape))
        if shape == rejected:
            raise ForwardPassEstimatorResolutionError(shape_error)
        return SimpleNamespace(backend_version="1.0", systems_paths=roots[:1])

    def enumerate_role(*args, worker_type, fixed_capacity_resolver, **kwargs):
        shapes = [rejected, _AGG_CFG.shape]
        return [
            ReplicaParallelConfig(shape, replicas=1)
            for shape in shapes
            if fixed_capacity_resolver("trtllm", worker_type, shape) > 0
        ]

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_shape", resolve)
    monkeypatch.setattr(search_space_module, "parallel_configs_for", enumerate_role)
    monkeypatch.setattr("aisim.sweeper.kv_estimate.estimate_kv_tokens", lambda *args, **kwargs: 1024)
    assert search_space_module._heterogeneous_disagg_configs(
        config.search_space, backend="trtllm", max_seq_len=None
    ) == [_DISAGG_DP1_CFG]
    assert visited == [(role, shape) for role in ("prefill", "decode") for shape in (rejected, _AGG_CFG.shape)]


def test_heterogeneous_disagg_filters_authored_pairs_without_rebuilding_them(
    monkeypatch,
):
    space = _config(
        deployment_mode=["disagg"],
        prefill_hardware_sku="h200_sxm",
        backend_version="1.0",
        gpu_budget=500,
        min_gpu_budget=8,
    ).search_space
    role = [ReplicaParallelConfig(_AGG_CFG.shape, count) for count in range(1, 257)]
    pairs = [DisaggParallelConfig(rank, rank) for rank in reversed(role)]
    pairs += [DisaggParallelConfig(role[i], role[j]) for i, j in [(10, 20), (20, 10), (10, 5), (5, 20)]]

    def feasible(*args, worker_type, candidate_configs, **kwargs):
        excluded = role[10] if worker_type == "prefill" else role[20]
        return [candidate for candidate in candidate_configs if candidate != excluded]

    monkeypatch.setattr(search_space_module, "parallel_configs_for", feasible)
    monkeypatch.setattr(
        search_space_module,
        "DisaggParallelConfig",
        lambda **kw: pytest.fail("rebuilt a candidate pair"),
    )
    found = search_space_module._heterogeneous_disagg_configs(
        space, backend="trtllm", max_seq_len=512, candidate_configs=pairs
    )
    assert found == [
        pair for pair in pairs if 8 <= pair.total_gpus <= 500 and pair.prefill != role[10] and pair.decode != role[20]
    ]


@pytest.mark.filterwarnings("error")
def test_all_backends_runner_incompatible_raises_typed_terminal_error(monkeypatch):
    def unexpected_parallel_lookup(*args, **kwargs):
        pytest.fail("runner-incompatible backends must be rejected before perf lookup")

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        unexpected_parallel_lookup,
    )
    config = _config(
        deployment_mode=["disagg"],
        backend=["trtllm"],
        gpu_budget=8,
    )

    with pytest.raises(
        RunnerIncompatibleError,
        match=r"deployment_mode='disagg': runner-incompatible backends=\['trtllm'\]",
    ):
        enumerate_branches(
            config,
            runner_capabilities=_capabilities(("trtllm", "agg")),
        )


def test_all_modes_runner_incompatible_reports_each_mode(monkeypatch):
    def unexpected_parallel_lookup(*args, **kwargs):
        pytest.fail("runner-incompatible backends must be rejected before perf lookup")

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        unexpected_parallel_lookup,
    )
    config = _config(
        deployment_mode=["agg", "disagg"],
        backend=["vllm"],
        gpu_budget=2,
    )

    with pytest.raises(RunnerIncompatibleError) as error:
        enumerate_branches(
            config,
            runner_capabilities=_capabilities(("trtllm", "agg")),
        )

    message = str(error.value)
    assert "deployment_mode='agg': runner-incompatible backends=['vllm']" in message
    assert "deployment_mode='disagg': runner-incompatible backends=['vllm']" in message


def test_duplicate_runner_incompatible_backends_are_reported_once(monkeypatch):
    def unexpected_parallel_lookup(*args, **kwargs):
        pytest.fail("runner-incompatible backends must be rejected before perf lookup")

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        unexpected_parallel_lookup,
    )
    config = _config(
        deployment_mode=["agg"],
        backend=["vllm", "vllm"],
        gpu_budget=1,
    )

    with pytest.raises(RunnerIncompatibleError) as error:
        enumerate_branches(
            config,
            runner_capabilities=_capabilities(("trtllm", "agg")),
        )

    assert str(error.value).count("'vllm'") == 1


def test_duplicate_runner_compatible_backends_are_looked_up_once(monkeypatch):
    calls = []

    def fake_parallel_configs(*args, backend, **kwargs):
        calls.append(backend)
        return [_AGG_CFG]

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        fake_parallel_configs,
    )
    config = _config(
        deployment_mode=["agg"],
        backend=["vllm", "vllm"],
        gpu_budget=1,
    )

    (branch,) = enumerate_branches(
        config,
        runner_capabilities=_capabilities(("vllm", "agg")),
    )

    assert calls == ["vllm"]
    assert branch.knob_choices["backend"] == ["vllm"]


@pytest.mark.filterwarnings("error")
def test_mixed_terminal_failure_preserves_runner_details(monkeypatch):
    looked_up = []

    def no_perf_database(*args, backend, **kwargs):
        looked_up.append(backend)
        raise NoPerfDatabase(f"no performance data for {backend}")

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        no_perf_database,
    )
    config = _config(
        deployment_mode=["agg"],
        backend=["vllm", "trtllm"],
        gpu_budget=1,
    )

    with pytest.raises(
        NoViableParallelConfig,
        match=r"deployment_mode='agg': runner-incompatible backends=\['vllm'\]",
    ) as error:
        enumerate_branches(
            config,
            runner_capabilities=_capabilities(("trtllm", "agg")),
        )

    assert not isinstance(error.value, RunnerIncompatibleError)
    assert looked_up == ["trtllm"]


@pytest.mark.parametrize(
    "explicit_parallel_override",
    [
        {"parallel_configs_by_mode": {"agg": [{"tp": 1}]}},
        {"parallel_custom_configs_by_mode": {"agg": {"agg": [{"tp": 1}]}}},
    ],
)
def test_explicit_mode_runner_incompatibility_is_not_global(
    monkeypatch,
    explicit_parallel_override,
):
    calls = []

    def fake_parallel_configs(*args, deployment_mode, backend, **kwargs):
        calls.append((deployment_mode, backend))
        assert deployment_mode == "disagg"
        return [_DISAGG_DP1_CFG]

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        fake_parallel_configs,
    )
    config = _config(
        deployment_mode=["disagg", "agg"],
        backend=["vllm"],
        gpu_budget=2,
        **explicit_parallel_override,
    )

    with pytest.raises(
        NoViableParallelConfig,
        match=r"deployment_mode='agg'.*runner-incompatible backends=\['vllm'\]",
    ) as error:
        enumerate_branches(
            config,
            runner_capabilities=_capabilities(("vllm", "disagg")),
        )

    assert not isinstance(error.value, RunnerIncompatibleError)
    assert calls == [("disagg", "vllm")]


@pytest.mark.parametrize(
    "explicit_parallel_override",
    [
        {
            "parallel_configs_by_mode": {
                "agg": [{"tp": 1}],
                "disagg": [{"prefill": {"tp": 1}, "decode": {"tp": 1}}],
            }
        },
        {
            "parallel_custom_configs_by_mode": {
                "agg": {"agg": [{"tp": 1}]},
                "disagg": {
                    "prefill": [{"tp": 1}],
                    "decode": [{"tp": 1}],
                },
            }
        },
    ],
)
def test_explicit_all_modes_runner_incompatible_reports_each_mode(
    monkeypatch,
    explicit_parallel_override,
):
    def unexpected_parallel_lookup(*args, **kwargs):
        pytest.fail("runner-incompatible backends must be rejected before perf lookup")

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        unexpected_parallel_lookup,
    )
    config = _config(
        deployment_mode=["agg", "disagg"],
        backend=["vllm"],
        gpu_budget=2,
        **explicit_parallel_override,
    )

    with pytest.raises(RunnerIncompatibleError) as error:
        enumerate_branches(
            config,
            runner_capabilities=_capabilities(("trtllm", "agg")),
        )

    message = str(error.value)
    assert "deployment_mode='agg': runner-incompatible backends=['vllm']" in message
    assert "deployment_mode='disagg': runner-incompatible backends=['vllm']" in message


@pytest.mark.parametrize(
    "explicit_parallel_override",
    [
        {"parallel_configs": [{"tp": 1}]},
        {"parallel_custom_configs_by_mode": {"agg": {"agg": [{"tp": 1}]}}},
    ],
)
def test_explicit_parallel_config_preserves_runner_incompatibility(
    monkeypatch,
    explicit_parallel_override,
):
    def unexpected_parallel_lookup(*args, **kwargs):
        pytest.fail("runner-incompatible backends must be rejected before perf lookup")

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        unexpected_parallel_lookup,
    )
    config = _config(
        deployment_mode=["agg"],
        backend=["vllm"],
        gpu_budget=1,
        **explicit_parallel_override,
    )

    with pytest.raises(
        RunnerIncompatibleError,
        match=r"deployment_mode='agg': runner-incompatible backends=\['vllm'\]",
    ):
        enumerate_branches(
            config,
            runner_capabilities=_capabilities(("trtllm", "agg")),
        )


@pytest.mark.parametrize(
    "explicit_parallel_override",
    [
        {"parallel_configs": [{"tp": 1}]},
        {"parallel_custom_configs_by_mode": {"agg": {"agg": [{"tp": 1}]}}},
    ],
)
def test_explicit_parallel_config_preserves_mixed_runner_details(
    monkeypatch,
    explicit_parallel_override,
):
    looked_up = []

    def no_perf_database(*args, backend, **kwargs):
        looked_up.append(backend)
        raise NoPerfDatabase(f"no performance data for {backend}")

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        no_perf_database,
    )
    config = _config(
        deployment_mode=["agg"],
        backend=["vllm", "trtllm"],
        gpu_budget=1,
        **explicit_parallel_override,
    )

    with pytest.raises(
        NoViableParallelConfig,
        match=r"runner-incompatible backends=\['vllm'\]",
    ) as error:
        enumerate_branches(
            config,
            runner_capabilities=_capabilities(("trtllm", "agg")),
        )

    assert not isinstance(error.value, RunnerIncompatibleError)
    assert looked_up == ["trtllm"]


def test_runner_prunes_disaggregated_attention_dp_before_sampling(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        lambda *args, **kwargs: [_DISAGG_DP1_CFG, _DISAGG_DP8_CFG],
    )
    config = _config(
        deployment_mode=["disagg"],
        backend=["vllm"],
        gpu_budget=16,
    )

    (branch,) = enumerate_branches(
        config,
        runner_capabilities=_capabilities(("vllm", "disagg")),
    )

    assert branch.parallel_configs == (_DISAGG_DP1_CFG,)
    assert _DISAGG_DP8_CFG not in branch.supported_backends


def test_runner_can_advertise_disaggregated_attention_dp(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        lambda *args, **kwargs: [_DISAGG_DP1_CFG, _DISAGG_DP8_CFG],
    )
    config = _config(
        deployment_mode=["disagg"],
        backend=["vllm"],
        gpu_budget=16,
    )
    capabilities = RunnerCapabilities(
        supported_backend_topologies=(("vllm", "disagg"),),
        supports_disaggregated_attention_dp=True,
    )

    (branch,) = enumerate_branches(config, runner_capabilities=capabilities)

    assert branch.parallel_configs == (_DISAGG_DP1_CFG, _DISAGG_DP8_CFG)


def test_pinned_parallel_configs_replace_generated_menu():
    config = _config(
        model_name="meta-llama/Meta-Llama-3.1-8B",
        deployment_mode=["agg"],
        gpu_budget=32,
        parallel_configs=[{"tp": 4, "replicas": 2}, {"tp": 8, "replicas": 1}],
    )

    (branch,) = enumerate_branches(config)

    assert {(item.shape.tp, item.replicas) for item in branch.parallel_configs} == {
        (4, 2),
        (8, 1),
    }
    assert all(item.total_gpus == 8 for item in branch.parallel_configs)


@pytest.mark.parametrize(
    "backend,budget,has_capacity,accepted",
    [("vllm", 8, True, True), ("trtllm", 8, True, False), ("vllm", 7, True, False), ("vllm", 8, False, False)],
)
def test_explicit_hybrid_pin_uses_backend_and_capacity_checks(monkeypatch, backend, budget, has_capacity, accepted):
    monkeypatch.setattr(
        "aisim.sweeper.model_hw.resolve_model_hardware",
        lambda *args, **kwargs: ModelHardware(
            model_name="model",
            hardware_sku="hardware",
            backend=backend,
            is_moe=True,
            mla=False,
            enable_wideep=False,
            weight_bytes=1,
            vram_per_gpu=80,
            gpus_per_node=8,
            max_context=2048,
        ),
    )
    seen = []

    def feasible(shapes, **kwargs):
        seen.extend(shapes)
        return dict.fromkeys(shapes, 4096) if has_capacity else {}

    monkeypatch.setattr("aisim.sweeper.model_hw.feasible_shape_tokens", feasible)
    config = _config(
        deployment_mode=["agg"],
        backend=[backend],
        gpu_budget=budget,
        parallel_configs=[{"tp": 2, "attention_dp": 4, "moe_tp": 1, "moe_ep": 8, "replicas": 1}],
    )
    if not accepted:
        with pytest.raises(NoViableParallelConfig):
            enumerate_branches(config)
        return
    (branch,) = enumerate_branches(config)
    expected = ReplicaParallelConfig(ParallelShape(tp=2, dp=4, moe_tp=1, moe_ep=8), replicas=1)
    assert branch.parallel_configs == (expected,)
    assert seen == [expected.shape]


@pytest.mark.parametrize("replicas", [[3], [1, 2, 3]])
def test_pinned_gpu_budget_rejection_names_requirement_and_limit(monkeypatch, replicas):
    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        lambda *args, **kwargs: [_AGG_CFG],
    )
    config = _config(
        deployment_mode=["agg"],
        backend=["vllm"],
        gpu_budget=2,
        parallel_configs=[{"tp": 1, "replicas": n} for n in replicas],
    )
    with pytest.raises(
        NoViableParallelConfig,
        match=r"used_gpus=3 exceeds gpu_budget=2 \(optimization.constraints.max_candidate_gpus in recommend\)",
    ):
        enumerate_branches(config)


@pytest.fixture
def mixed_parallel_config(monkeypatch):
    """Use real topology/budget checks with deterministic model capacity."""

    def model_hardware(model, hardware, *, backend, **kwargs):
        return ModelHardware(
            model_name=model,
            hardware_sku=hardware,
            backend=backend,
            is_moe=False,
            mla=False,
            enable_wideep=False,
            weight_bytes=1,
            vram_per_gpu=80,
            gpus_per_node=8,
            max_context=2048,
        )

    monkeypatch.setattr("aisim.sweeper.model_hw.resolve_model_hardware", model_hardware)
    monkeypatch.setattr("aisim.sweeper.search_space.resolve_model_hardware", model_hardware)
    monkeypatch.setattr(
        "aisim.sweeper.model_hw.feasible_shape_tokens",
        lambda shapes, **kwargs: dict.fromkeys(shapes, 4096),
    )
    return _config(
        model_name="model",
        deployment_mode=["disagg"],
        backend=["vllm"],
        gpu_budget=2,
        parallel_custom_configs_by_mode={"disagg": {"prefill": [{"tp": 2, "replicas": 1}]}},
        parallel_independent_by_mode={
            "disagg": {f"decode_{name}": [1] for name in ("tp", "pp", "attention_dp", "moe_tp", "moe_ep", "replicas")}
        },
    )


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("unreachable_preset", [False, True])
def test_mixed_automatic_workers_fit_beside_role_presets(
    tmp_path, pinned_role, heterogeneous, replicas, unreachable_preset
):
    # Authored tiny Mixtral metadata, with the real builder's eight-expert limit.
    # Capacity is ample; this checks topology reachability, not timing accuracy.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MixtralForCausalLM"],
                "model_type": "mixtral",
                "num_hidden_layers": 2,
                "hidden_size": 256,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "intermediate_size": 256,
                "num_local_experts": 8,
                "num_experts_per_tok": 2,
                "vocab_size": 128,
                "max_position_embeddings": 8192,
            }
        )
    )
    preset = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2), replicas)
    entries = [{"tp": 2, "moe_ep": 2, "replicas": replicas}]
    if unreachable_preset:
        # EP16 exceeds the model's eight experts, but cannot coexist with a peer.
        entries.insert(0, {"tp": 16, "moe_ep": 16, "replicas": 1})
    config = _config(
        model_name=str(tmp_path),
        hardware_sku="gb300",
        decode_hardware_sku="b200_sxm" if heterogeneous else "gb300",
        backend=["sglang"],
        backend_version="0.5.23",
        deployment_mode=["disagg"],
        gpu_budget=16,
        parallel_custom_configs_by_mode={"disagg": {pinned_role: entries}},
    )

    (branch,) = enumerate_branches(config, max_seq_len=4096)

    # The joint topology enumerator never reaches a 16-GPU worker beside the preset.
    expected = {
        candidate
        for candidate in enumerate_disagg_configs(is_moe=True, backend="sglang", gpu_budget=16)
        if getattr(candidate, pinned_role) == preset
    }
    assert expected
    assert set(branch.parallel_configs) == expected


@pytest.fixture
def tiny_dense_model(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 2,
                "hidden_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "intermediate_size": 64,
                "vocab_size": 32,
                "max_position_embeddings": 8192,
            }
        )
    )
    return model


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("preset_widths", [(1, 3), (3, 1)])
def test_mixed_dense_presets_skip_unsupported_memory_width(
    tiny_dense_model, caplog, pinned_role, heterogeneous, preset_widths
):
    # Authored Llama metadata: TP3 passes the real builder's divisibility checks
    # but has no activation-memory coefficient. No timing prediction is made.
    path = tiny_dense_model / "config.json"
    metadata = json.loads(path.read_text())
    metadata.update(hidden_size=192, num_attention_heads=12, num_key_value_heads=3, intermediate_size=384)
    path.write_text(json.dumps(metadata))
    workers = {
        ("decode" if pinned_role == "prefill" else "prefill"): {"parallelism": {"preset": "default"}},
        pinned_role: {
            "parallelism": {
                "preset": [
                    {
                        "tensor": tp,
                        "pipeline": 1,
                        "attention_data": 1,
                        "moe_tensor": 1,
                        "moe_expert": 1,
                        "replicas": 1,
                    }
                    for tp in preset_widths
                ]
            }
        },
    }
    if heterogeneous:
        workers.setdefault("decode", {})["hardware"] = "b200_sxm"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": str(tiny_dense_model),
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": workers,
            },
            "optimization": {"constraints": {"max_candidate_gpus": 4}},
        }
    )
    (branch,) = enumerate_branches(recommendation_to_sweeper(public))
    # The base's automatic dense menu admits four pairs beside the TP1 preset.
    expected = {
        pair
        for pair in enumerate_disagg_configs(is_moe=False, backend="sglang", gpu_budget=4)
        if getattr(pair, pinned_role) == _AGG_CFG
    }
    assert len(expected) == 4
    assert set(branch.parallel_configs) == expected
    assert "activation-memory estimate does not support tp_size=3" in caplog.text


@pytest.fixture
def tiny_moe_model(tmp_path):
    # Synthetic 16-expert Mixtral: EP32 is refused by the real builder.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MixtralForCausalLM"],
                "model_type": "mixtral",
                "num_hidden_layers": 2,
                "hidden_size": 256,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "intermediate_size": 256,
                "num_local_experts": 16,
                "num_experts_per_tok": 2,
                "vocab_size": 128,
                "max_position_embeddings": 8192,
            }
        )
    )
    return tmp_path


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("is_moe", [False, True])
def test_mixed_presets_preserve_automatic_order_and_seeded_trials(
    tiny_dense_model, tiny_moe_model, pinned_role, heterogeneous, is_moe
):
    # Presets in the automatic menu used to filter that menu, irrespective of
    # authored order. Include different MoE strategies and replica counts.
    presets = (
        [
            ReplicaParallelConfig(ParallelShape(2, 1, 2, 1), 1),
            ReplicaParallelConfig(ParallelShape(2, 1, 1, 2), 1),
            ReplicaParallelConfig(ParallelShape(1, 2, 2, 1), 1),
            ReplicaParallelConfig(ParallelShape(1, 2, 1, 2), 1),
            ReplicaParallelConfig(_AGG_CFG.shape, 2),
            _AGG_CFG,
        ]
        if is_moe
        else [ReplicaParallelConfig(ParallelShape(2, 1, 1, 1), 1), _AGG_CFG]
    )
    workers = {
        ("decode" if pinned_role == "prefill" else "prefill"): {"parallelism": {"preset": "default"}},
        pinned_role: {
            "parallelism": {
                "preset": [
                    {
                        "tensor": pin.shape.tp,
                        "pipeline": pin.shape.pp,
                        "attention_data": pin.shape.dp,
                        "moe_tensor": pin.shape.moe_tp,
                        "moe_expert": pin.shape.moe_ep,
                        "replicas": pin.replicas,
                    }
                    for pin in presets
                ]
            }
        },
    }
    if heterogeneous:
        workers["decode"]["hardware"] = "b200_sxm"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": str(tiny_moe_model if is_moe else tiny_dense_model),
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": workers,
            },
            "optimization": {"constraints": {"max_candidate_gpus": 4}},
        }
    )
    (branch,) = enumerate_branches(recommendation_to_sweeper(public))
    expected = tuple(
        pair
        for pair in enumerate_disagg_configs(is_moe=is_moe, backend="sglang", gpu_budget=4)
        if getattr(pair, pinned_role) in presets
    )
    baseline = replace(branch, parallel_configs=expected)
    actual_trials = RandomBranchSampler(branch, seed=42).suggest(len(expected))
    baseline_trials = RandomBranchSampler(baseline, seed=42).suggest(len(expected))
    assert [(trial.parallel_config, trial.selection) for trial in actual_trials] == [
        (trial.parallel_config, trial.selection) for trial in baseline_trials
    ]
    assert branch.parallel_configs == expected
    if not is_moe and pinned_role == "prefill":
        assert len(expected) == 7
        assert actual_trials[0].parallel_config.total_gpus == 3


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("moe_dimension", ["moe_expert", "moe_tensor"])
@pytest.mark.parametrize("replicas", [None, {"range": {"min": 2, "max": 4, "scale": "log"}}])
def test_mixed_presets_reserve_topology_legal_peer_width(tiny_moe_model, pinned_role, moe_dimension, replicas):
    # The peer needs eight GPUs per replica from its MoE domain, even with TP/DP unset.
    peer = "decode" if pinned_role == "prefill" else "prefill"
    peer_parallelism = {"preset": False, moe_dimension: 8}
    if replicas is not None:
        peer_parallelism["replicas"] = replicas
    # One below the first reachable pair containing the refused 32-GPU preset.
    minimum_replicas = 1 if replicas is None else 2
    budget = 32 + 8 * minimum_replicas - 1
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": str(tiny_moe_model),
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": {
                    pinned_role: {
                        "parallelism": {
                            "preset": [
                                {
                                    "tensor": tp,
                                    "moe_expert": tp,
                                    "pipeline": 1,
                                    "attention_data": 1,
                                    "moe_tensor": 1,
                                    "replicas": 1,
                                }
                                for tp in (32, 2)
                            ]
                        }
                    },
                    peer: {"parallelism": peer_parallelism},
                },
            },
            "optimization": {"constraints": {"max_candidate_gpus": budget}},
        }
    )
    (branch,) = enumerate_branches(recommendation_to_sweeper(public))
    preset = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2), 1)
    # Independent reference: enumerate complete pairs, then apply authored
    # domains. Complete pairs over budget never reach capacity estimation.
    expected = {
        candidate
        for candidate in enumerate_disagg_configs(is_moe=True, backend="sglang", gpu_budget=budget)
        if getattr(candidate, pinned_role) == preset
        and getattr(getattr(candidate, peer).shape, "moe_ep" if moe_dimension == "moe_expert" else "moe_tp") == 8
        and (replicas is None or 2 <= getattr(candidate, peer).replicas <= 4)
    }
    assert expected
    assert set(branch.parallel_configs) == expected
    if replicas is None:
        assert len(expected) == 8

    # At the exact boundary the authored EP32 shape is reachable and its
    # refusal must still propagate, rather than becoming a skippable shape.
    public.optimization.constraints.max_candidate_gpus = budget + 1
    with pytest.raises(ValueError, match="ep size cannot be larger than num_experts 16") as error:
        enumerate_branches(recommendation_to_sweeper(public))
    assert isinstance(error.value.__cause__, AssertionError)


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("preset_widths", [(32, 2), (2, 32)])
@pytest.mark.parametrize(
    "budget,peer_width,replica_domain,peer_replicas",
    [
        (41, 1, {"choices": [1, 39]}, 39),
        (42, 8, {"range": {"min": 1, "max": 1_000_000, "scale": "log"}}, 5),
    ],
    ids=["discrete-replica-gap", "width-gap-with-large-replica-range"],
)
def test_mixed_presets_require_a_peer_within_both_gpu_bounds(
    tiny_moe_model, pinned_role, heterogeneous, preset_widths, budget, peer_width, replica_domain, peer_replicas
):
    peer = "decode" if pinned_role == "prefill" else "prefill"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": str(tiny_moe_model),
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": {
                    pinned_role: {
                        **({"hardware": "h200_sxm"} if heterogeneous else {}),
                        "parallelism": {
                            "preset": [
                                {
                                    "tensor": tp,
                                    "pipeline": 1,
                                    "attention_data": 1,
                                    "moe_tensor": 1,
                                    "moe_expert": tp,
                                    "replicas": 1,
                                }
                                for tp in preset_widths
                            ]
                        },
                    },
                    peer: {
                        "parallelism": {
                            "preset": False,
                            "tensor": peer_width,
                            "attention_data": 1,
                            "moe_tensor": 1,
                            "moe_expert": peer_width,
                            "replicas": replica_domain,
                        }
                    },
                },
            },
            "optimization": {"constraints": {"min_candidate_gpus": budget, "max_candidate_gpus": budget}},
        }
    )
    (branch,) = enumerate_branches(recommendation_to_sweeper(public))
    preset = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2), 1)
    peer_config = ReplicaParallelConfig(ParallelShape(tp=peer_width, dp=1, moe_tp=1, moe_ep=peer_width), peer_replicas)
    expected = DisaggParallelConfig(**{pinned_role: preset, peer: peer_config})
    assert expected.total_gpus == budget
    assert branch.parallel_configs == (expected,)

    # EP32 can pair at the lower boundary once it is admitted. It must then
    # retain its real builder error, irrespective of the successful sibling.
    public.optimization.constraints.min_candidate_gpus = 32 + peer_width
    with pytest.raises(ValueError, match="ep size cannot be larger than num_experts 16") as error:
        enumerate_branches(recommendation_to_sweeper(public))
    assert isinstance(error.value.__cause__, AssertionError)


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("preset_widths", [(4, 32), (32, 4)])
def test_mixed_budget_diagnostic_stops_before_unreachable_wider_preset(tiny_moe_model, pinned_role, preset_widths):
    peer = "decode" if pinned_role == "prefill" else "prefill"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": str(tiny_moe_model),
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": {
                    pinned_role: {
                        "parallelism": {
                            "preset": [
                                {
                                    "tensor": tp,
                                    "pipeline": 1,
                                    "attention_data": 1,
                                    "moe_tensor": 1,
                                    "moe_expert": tp,
                                    "replicas": 1,
                                }
                                for tp in preset_widths
                            ]
                        }
                    },
                    peer: {"parallelism": {"preset": False, "tensor": 1, "attention_data": 1, "moe_expert": 1}},
                },
            },
            "optimization": {"constraints": {"max_candidate_gpus": 4}},
        }
    )
    # TP4 + TP1 is KV-feasible and needs five GPUs. Building EP32 instead
    # would mask this useful budget witness with the real builder's assertion.
    with pytest.raises(NoViableParallelConfig, match="used_gpus=5 exceeds gpu_budget=4"):
        enumerate_branches(recommendation_to_sweeper(public))


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("refused_first", [False, True])
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_mixed_budget_diagnostic_validates_equal_cost_presets(
    tiny_moe_model, pinned_role, refused_first, heterogeneous
):
    model_config = tiny_moe_model / "config.json"
    metadata = json.loads(model_config.read_text())
    metadata["num_local_experts"] = 2
    model_config.write_text(json.dumps(metadata))
    # Both presets need four GPUs, but the real builder rejects EP4 with two
    # experts. A TP4/MoE-TP4 budget witness must not hide that authored error.
    presets = [
        {
            "tensor": 4,
            "pipeline": 1,
            "attention_data": 1,
            "moe_tensor": moe_tp,
            "moe_expert": moe_ep,
            "replicas": 1,
        }
        for moe_tp, moe_ep in ((4, 1), (1, 4))
    ]
    if refused_first:
        presets.reverse()
    peer = "decode" if pinned_role == "prefill" else "prefill"
    workers = {
        pinned_role: {"parallelism": {"preset": presets}},
        peer: {"parallelism": {"preset": False, "tensor": 1, "attention_data": 1, "moe_expert": 1}},
    }
    if heterogeneous:
        workers["decode"]["hardware"] = "b200_sxm"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": str(tiny_moe_model),
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": workers,
            },
            "optimization": {"constraints": {"max_candidate_gpus": 4}},
        }
    )
    with pytest.raises(ValueError, match="ep size cannot be larger than num_experts 2") as error:
        enumerate_branches(recommendation_to_sweeper(public))
    assert isinstance(error.value.__cause__, AssertionError)


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("reversed_presets", [False, True])
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_mixed_budget_diagnostic_names_the_first_of_equal_cost_presets(
    tiny_moe_model, pinned_role, reversed_presets, heterogeneous
):
    model_config = tiny_moe_model / "config.json"
    metadata = json.loads(model_config.read_text())
    metadata["num_local_experts"] = 2
    model_config.write_text(json.dumps(metadata))
    # Both presets are valid and need four GPUs. Validating the tie must not
    # change which pair the budget error names: the first listed preset.
    presets = [
        {
            "tensor": 4,
            "pipeline": 1,
            "attention_data": 1,
            "moe_tensor": moe_tp,
            "moe_expert": moe_ep,
            "replicas": 1,
        }
        for moe_tp, moe_ep in ((4, 1), (2, 2))
    ]
    if reversed_presets:
        presets.reverse()
    peer = "decode" if pinned_role == "prefill" else "prefill"
    workers = {
        pinned_role: {"parallelism": {"preset": presets}},
        peer: {"parallelism": {"preset": False, "tensor": 1, "attention_data": 1, "moe_expert": 1}},
    }
    if heterogeneous:
        workers["decode"]["hardware"] = "b200_sxm"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": str(tiny_moe_model),
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": workers,
            },
            "optimization": {"constraints": {"max_candidate_gpus": 4}},
        }
    )
    with pytest.raises(NoViableParallelConfig, match="used_gpus=5 exceeds gpu_budget=4") as error:
        enumerate_branches(recommendation_to_sweeper(public))
    first = ParallelShape(tp=4, dp=1, moe_tp=presets[0]["moe_tensor"], moe_ep=presets[0]["moe_expert"])
    assert f"{pinned_role}={ReplicaParallelConfig(shape=first, replicas=1)!r}" in str(error.value)


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("preset_width", [4, 32])
def test_mixed_budget_probe_validates_preset_after_empty_automatic_role(
    tiny_moe_model, pinned_role, heterogeneous, preset_width
):
    peer = "decode" if pinned_role == "prefill" else "prefill"
    workers = {
        pinned_role: {
            "parallelism": {
                "preset": [
                    {
                        "tensor": preset_width,
                        "pipeline": 1,
                        "attention_data": 1,
                        "moe_tensor": 1,
                        "moe_expert": preset_width,
                        "replicas": 1,
                    }
                ]
            }
        },
        peer: {
            "parallelism": {"preset": "default"},
            "kv_cache": {"capacity": {"type": "fixed", "blocks": 1}, "block_size": 64},
        },
    }
    if heterogeneous:
        workers["decode"]["hardware"] = "b200_sxm"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": str(tiny_moe_model),
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": workers,
            },
            "optimization": {"constraints": {"max_candidate_gpus": 4}},
        }
    )
    lowered = recommendation_to_sweeper(public)
    if preset_width == 32:
        # The real builder's authored EP32 refusal must survive even when the
        # automatic prefill role has already found its fixed KV pool too small.
        with pytest.raises(ValueError, match="ep size cannot be larger than num_experts 16") as error:
            enumerate_branches(lowered)
        assert isinstance(error.value.__cause__, AssertionError)
    else:
        # A valid preset still has no KV-feasible peer at any GPU budget.
        with pytest.raises(NoViableParallelConfig, match="pinned parallel_configs") as error:
            enumerate_branches(lowered)
        assert "used_gpus=" not in str(error.value)
        assert "increase the GPU budget" not in str(error.value)


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("capacity_source", ["blocks", "resolver", "estimated"])
@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
def test_mixed_shared_fixed_capacity_needs_no_performance_catalog(
    tmp_path, tiny_dense_model, pinned_role, capacity_source, backend
):
    systems = tmp_path / "systems"
    systems.mkdir()
    shutil.copyfile(PACKAGED_SYSTEMS_DIR / "gb300.yaml", systems / "gb300.yaml")
    with pytest.raises(NoPerfDatabase):
        resolve_backend_version("gb300", backend, systems_paths=[str(systems)])
    capacities = (
        {
            f"{role}_{key}": value
            for role in ("prefill", "decode")
            for key, value in (("num_gpu_blocks", 128), ("block_size", 64))
        }
        if capacity_source == "blocks"
        else {}
    )
    config = _config(
        model_name=str(tiny_dense_model),
        hardware_sku="gb300",
        systems_paths=[str(systems)],
        backend=[backend],
        deployment_mode=["disagg"],
        gpu_budget=2,
        parallel_custom_configs_by_mode={"disagg": {pinned_role: [{"tp": 1}]}},
        **capacities,
    )
    if capacity_source == "estimated":
        with pytest.raises(NoViableParallelConfig):
            enumerate_branches(config, max_seq_len=4096)
        return

    kwargs = {"fixed_capacity_resolver": lambda backend, role, shape: 8192} if capacity_source == "resolver" else {}
    (branch,) = enumerate_branches(config, max_seq_len=4096, **kwargs)

    assert branch.parallel_configs == (_DISAGG_DP1_CFG,)
    assert branch.supported_backends[_DISAGG_DP1_CFG] == frozenset({backend})


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("distinct", [None, "hardware", "roots"])
def test_mixed_presets_resolve_data_roots_as_without_presets(monkeypatch, pinned_role, distinct):
    """A role preset must not change which data roots a P/D search reads.

    Without role presets, roles that share hardware and roots resolve them
    once, from the prefill role; distinct hardware or roots resolve per role.
    """
    resolved, used = [], {}

    def roots(search_space, role, backend):
        resolved.append(role)
        return {"systems_paths": [f"/roots/{role}"]}

    def model_hardware(model, hardware, *, backend, systems_paths, **kwargs):
        return ModelHardware(
            model_name=model,
            hardware_sku=hardware,
            backend=backend,
            is_moe=False,
            mla=False,
            enable_wideep=False,
            weight_bytes=1,
            vram_per_gpu=80,
            gpus_per_node=8,
            max_context=2048,
        )

    def feasible(shapes, *, systems_paths, hardware_sku, **kwargs):
        used.setdefault(hardware_sku, set()).add(tuple(systems_paths))
        return dict.fromkeys(shapes, 4096)

    monkeypatch.setattr(search_space_module, "_estimator_root_kwargs", roots)
    monkeypatch.setattr("aisim.sweeper.model_hw.resolve_model_hardware", model_hardware)
    monkeypatch.setattr("aisim.sweeper.model_hw.feasible_shape_tokens", feasible)
    monkeypatch.setattr("aisim.sweeper.search_space.resolve_backend_version", lambda *args, **kwargs: "1.0")
    config = _config(
        model_name="model",
        deployment_mode=["disagg"],
        backend=["vllm"],
        gpu_budget=2,
        parallel_custom_configs_by_mode={"disagg": {pinned_role: [{"tp": 1, "replicas": 1}]}},
        **({"prefill_hardware_sku": "h200_sxm"} if distinct == "hardware" else {}),
        **({"role_estimator_controls": {"decode": {"systems_paths": ["/decode-only"]}}} if distinct == "roots" else {}),
    )

    configs = search_space_module._heterogeneous_disagg_configs(config.search_space, backend="vllm", max_seq_len=None)

    assert configs == [_DISAGG_DP1_CFG]
    if distinct is None:
        assert resolved == ["prefill"]
        assert used == {"gb200": {("/roots/prefill",)}}
    else:
        assert set(resolved) == {"prefill", "decode"}
        prefill_hardware = "h200_sxm" if distinct == "hardware" else "gb200"
        assert ("/roots/prefill",) in used[prefill_hardware]
        assert ("/roots/decode",) in used["gb200"]


@pytest.fixture
def tiny_fp8_moe_model(tmp_path):
    # Authored tiny FP8 MoE metadata. MoE-TP4 makes a 320-wide expert shard:
    # the real SGLang builder rejects it for its 128-element block, and the
    # real vLLM builder splits it.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Step3p7FlashForCausalLM"],
                "num_hidden_layers": 2,
                "hidden_size": 256,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "head_dim": 32,
                "vocab_size": 128,
                "max_position_embeddings": 8192,
                "intermediate_size": 512,
                "sliding_window": 128,
                "layer_types": ["full_attention", "sliding_attention"],
                "first_k_dense_replace": 0,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 1280,
                "share_expert_dim": 1280,
                "n_shared_experts": 1,
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            }
        )
    )
    return tmp_path


@pytest.mark.parametrize("pinned_role", ["agg", "prefill", "decode"])
@pytest.mark.parametrize("refused_first", [False, True])
def test_presets_skip_a_quantized_shard_for_its_backend_only(tiny_fp8_moe_model, caplog, pinned_role, refused_first):
    # One backend's release cannot split the quantized shard; the request is
    # not at fault, because another backend serves the same preset. The preset
    # is therefore skipped and logged for that backend only, as it was before
    # builder refusals were skipped. Raising its refusal instead would abort a
    # search that a sibling preset or the other backend completes.
    mode = "agg" if pinned_role == "agg" else "disagg"
    refused = ParallelShape(tp=4, dp=1, moe_tp=4, moe_ep=1)
    good = ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1)
    entry = {refused: {"tp": 4, "moe_tp": 4}, good: {"tp": 2, "moe_tp": 2}}

    def backends_by_preset(backends, shapes):
        config = _config(
            model_name=str(tiny_fp8_moe_model),
            hardware_sku="gb300",
            deployment_mode=[mode],
            backend=backends,
            backend_version={"sglang": "0.5.23"},
            gpu_budget=6,
            parallel_custom_configs_by_mode={mode: {pinned_role: [entry[shape] for shape in shapes]}},
        )
        (branch,) = enumerate_branches(config, max_seq_len=4096)
        served = {}
        for candidate, supported in branch.supported_backends.items():
            worker = candidate if mode == "agg" else getattr(candidate, pinned_role)
            served.setdefault(worker.shape, set()).update(supported)
        return served

    shapes = [refused, good] if refused_first else [good, refused]
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    assert backends_by_preset(["sglang"], shapes) == {good: {"sglang"}}
    assert "moe_tp=4 moe_ep=1: Invalid quantized MoE configuration" in caplog.text
    assert backends_by_preset(["sglang", "vllm"], shapes) == {refused: {"vllm"}, good: {"sglang", "vllm"}}
    assert backends_by_preset(["sglang", "vllm"], [refused]) == {refused: {"vllm"}}


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("fpm_role", ["prefill", "decode"])
@pytest.mark.parametrize("capacity_source", ["blocks", "resolver"])
@pytest.mark.parametrize("systems_paths", [None, ["default"]])
def test_mixed_presets_select_the_catalog_as_without_presets(
    monkeypatch, tmp_path, tiny_dense_model, pinned_role, fpm_role, capacity_source, systems_paths
):
    """The prefill role's timing selects the catalog of a shared-hardware P/D
    search, whichever role carries the preset.

    The revision saved by ``aisim init`` is not cached; the release default is.
    FPM-interpolation prefill timing or the literal ``default`` root reads the
    release default. Otherwise the saved revision is required and nothing else
    replaces it, although fixed pools need no measurement.
    """
    from aisim_core.data import default_systems
    from aisim_core.data.config import InitConfig, save_config
    from aisim_core.data.ensure import MissingDataError

    for name in (
        "AISIM_DATASET",
        "AISIM_DATA_LOCAL",
        "AISIM_DATA_CATEGORIES",
        "AISIM_OP_LATENCY_LOCAL",
        "AISIM_OP_LATENCY_DATASET",
        "AICONFIGURATOR_SYSTEMS_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "data-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    saved_revision = "1" * 40
    save_config(InitConfig(repo="ai-dynamo/aisim-data", revision=saved_revision))
    release_default = tmp_path / "release-default"
    release_default.mkdir()
    shutil.copyfile(PACKAGED_SYSTEMS_DIR / "gb300.yaml", release_default / "gb300.yaml")
    composed = []

    def compose(repo, revision, *args, **kwargs):
        composed.append(revision)
        return release_default

    monkeypatch.setattr(default_systems, "_compose", compose)
    monkeypatch.setattr(default_systems, "_resolved", {})
    fixed_role = "decode" if fpm_role == "prefill" else "prefill"
    workers = {
        fpm_role: {"timing": {"estimation_mode": "fpm_interpolation"}},
        fixed_role: {"timing": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1}},
    }
    for role, worker in workers.items():
        worker["parallelism"] = {
            "preset": [
                {"tensor": 1, "pipeline": 1, "attention_data": 1, "moe_tensor": 1, "moe_expert": 1, "replicas": 1}
            ]
            if role == pinned_role
            else "default"
        }
        if capacity_source == "blocks":
            worker["kv_cache"] = {"capacity": {"type": "fixed", "blocks": 128}, "block_size": 64}
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": str(tiny_dense_model),
                "hardware": "gb300",
                "backend": "vllm",
                "context_length": 4096,
                "systems_paths": systems_paths,
                "workers": workers,
            },
            "optimization": {"constraints": {"max_candidate_gpus": 2}},
        }
    )
    lowered = recommendation_to_sweeper(public)
    kwargs = {"fixed_capacity_resolver": lambda backend, role, shape: 8192} if capacity_source == "resolver" else {}
    if fpm_role == "decode" and systems_paths is None:
        with pytest.raises(MissingDataError, match="ai-dynamo/aisim-data"):
            enumerate_branches(lowered, **kwargs)
        assert not composed
        return
    (branch,) = enumerate_branches(lowered, **kwargs)
    assert branch.parallel_configs == (_DISAGG_DP1_CFG,)
    assert composed and saved_revision not in composed


@pytest.fixture
def dp1_only_builder(monkeypatch):
    def model_hardware(model, hardware, *, backend, **kwargs):
        return ModelHardware(
            model_name=model,
            hardware_sku=hardware,
            backend=backend,
            is_moe=True,
            mla=True,
            enable_wideep=False,
            weight_bytes=1,
            vram_per_gpu=80,
            gpus_per_node=8,
            max_context=4096,
        )

    monkeypatch.setattr("aisim.sweeper.model_hw.resolve_model_hardware", model_hardware)
    monkeypatch.setattr("aisim.sweeper.search_space.resolve_model_hardware", model_hardware)
    cause = NotImplementedError("model requires attention_dp_size=1")

    def build(cls, *args, attention_dp_size, **kwargs):
        if attention_dp_size != 1:
            raise cause
        # Synthetic memory only; the test asserts the search domain, not prediction accuracy.
        return cls(
            {
                "weights_bytes": 0,
                "activations_bytes": 0,
                "runtime_overhead_bytes": 0,
                "comm_overhead_bytes": 0,
                "non_kv_bytes": 0,
                "kv_size_per_token_bytes": 1,
                "gpu_memory_capacity_bytes": 100_000,
            }
        )

    monkeypatch.setattr(KVCacheEstimator, "from_request", classmethod(build))
    return cause


@pytest.mark.parametrize("backend,version", [("vllm", "0.32.0"), ("sglang", "0.5.23")])
@pytest.mark.parametrize("topology", ["automatic", "mixed", "refused-only", "pinned"])
def test_multiroot_alias_capacity_preserves_builder_refusals(
    tmp_path, monkeypatch, dp1_only_builder, backend, version, topology
):
    from types import SimpleNamespace

    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolutionError, ForwardPassEstimatorResolver

    roots = [str(tmp_path / name) for name in ("first", "second")]
    for root in roots:
        Path(root).mkdir()
    monkeypatch.setattr(search_space_module, "resolve_backend_version", lambda *a, **k: version)
    monkeypatch.setattr("aisim_core.sdk.perf_database.resolve_query_version", lambda *a, **k: version)
    visited = []

    def resolve(self, backend, role, shape, block_size):
        visited.append((role, shape))
        if shape.dp != 1:
            # Core erases the Python builder's exception type during timing
            # construction. The real memory probe below retains its cause.
            raise ForwardPassEstimatorResolutionError("Core cannot construct: model requires attention_dp_size=1")
        return SimpleNamespace(backend_version=version, systems_paths=roots)

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_shape", resolve)
    common = dict(
        model_name="model",
        hardware_sku="gb300",
        backend=[backend],
        deployment_mode=["disagg"],
        gpu_budget=6,
        systems_paths=roots,
        role_estimator_controls={"prefill": {"systems_paths": roots}, "decode": {"systems_paths": roots[:1]}},
    )
    common["parallel_independent_by_mode"] = {
        "disagg": {
            "prefill_tp": [1, 2],
            "prefill_attention_dp": [1, 2],
            "prefill_moe_tp": [1],
            "prefill_moe_ep": [2, 4],
            "prefill_replicas": [1],
        }
    }
    if topology == "refused-only":
        common["parallel_independent_by_mode"]["disagg"].update(prefill_tp=[1], prefill_attention_dp=[2])
    elif topology == "pinned":
        common.pop("parallel_independent_by_mode")
        common["parallel_custom_configs_by_mode"] = {"disagg": {"prefill": [{"tp": 1, "attention_dp": 2, "moe_ep": 2}]}}
    elif topology == "mixed":
        common["parallel_custom_configs_by_mode"] = {
            "disagg": {"decode": [{"tp": 1, "replicas": count} for count in range(1, 6)]}
        }
    literal = _config(**common, backend_version=version)
    aliased = _config(**common, backend_version="current")
    if topology not in {"automatic", "mixed"}:
        for request in (literal, aliased):
            with pytest.raises(ModelBuildRefusal, match="requires attention_dp_size=1") as error:
                enumerate_branches(request)
            assert error.value.__cause__ is dp1_only_builder
    else:
        [control], [actual] = enumerate_branches(literal), enumerate_branches(aliased)
        assert actual.parallel_configs == control.parallel_configs
        assert actual.parallel_configs
        assert all(pair.prefill.shape.dp == pair.decode.shape.dp == 1 for pair in actual.parallel_configs)
    assert any(shape.dp == 2 for role, shape in visited)
    assert len(visited) == len(set(visited))


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("peer_replicas", [1, {"choices": [1, 3]}, {"range": {"min": 1, "max": 1, "scale": "log"}}])
def test_mixed_automatic_shapes_require_a_sized_peer_within_both_gpu_bounds(
    monkeypatch, dp1_only_builder, pinned_role, heterogeneous, peer_replicas
):
    peer = "decode" if pinned_role == "prefill" else "prefill"
    cause = NotImplementedError("model requires tp_size<=8 and attention_dp_size=1")
    seen = []

    def build(cls, *args, tp_size, attention_dp_size, **kwargs):
        seen.append((tp_size, attention_dp_size))
        if tp_size > 8 or attention_dp_size > 1:
            raise cause
        return cls(
            {
                "weights_bytes": 0,
                "activations_bytes": 0,
                "runtime_overhead_bytes": 0,
                "comm_overhead_bytes": 0,
                "non_kv_bytes": 0,
                "kv_size_per_token_bytes": 1,
                "gpu_memory_capacity_bytes": 100_000,
            }
        )

    monkeypatch.setattr(KVCacheEstimator, "from_request", classmethod(build))
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": "model",
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": {
                    pinned_role: {
                        **({"hardware": "b200_sxm"} if heterogeneous and pinned_role == "decode" else {}),
                        "parallelism": {
                            "preset": [
                                {
                                    "tensor": 2,
                                    "pipeline": 1,
                                    "attention_data": 1,
                                    "moe_tensor": 1,
                                    "moe_expert": 2,
                                    "replicas": 1,
                                }
                            ]
                        },
                    },
                    peer: {
                        **({"hardware": "b200_sxm"} if heterogeneous and peer == "decode" else {}),
                        "parallelism": {"preset": False, "replicas": peer_replicas},
                    },
                },
            },
            "optimization": {"constraints": {"min_candidate_gpus": 18, "max_candidate_gpus": 18}},
        }
    )
    lowered = recommendation_to_sweeper(public)
    with pytest.raises(ModelBuildRefusal, match="requires tp_size<=8") as error:
        enumerate_branches(lowered)
    assert error.value.__cause__ is cause
    # The only successful estimate is the authored TP2 preset. With one or three
    # peer replicas, no width below 16 can complete an exact 18-GPU pair.
    assert seen[0] == (2, 1)
    assert all(tp * dp == 16 for tp, dp in seen[1:])


@pytest.mark.parametrize(
    "role,heterogeneous",
    [("aggregated", False), ("prefill", False), ("decode", False), ("prefill", True), ("decode", True)],
)
@pytest.mark.parametrize("allow_dp1", [False, True])
def test_independent_topology_preserves_builder_diagnostic(dp1_only_builder, role, heterogeneous, allow_dp1):
    workers = {name: {} for name in (("aggregated",) if role == "aggregated" else ("prefill", "decode"))}
    workers[role] = {
        "parallelism": {
            "preset": False,
            "tensor": 1,
            "pipeline": 1,
            "attention_data": {"choices": [1, 2]} if allow_dp1 else 2,
            "moe_tensor": 1,
            "moe_expert": {"choices": [1, 2]} if allow_dp1 else 2,
            "replicas": 1,
        }
    }
    if heterogeneous:
        workers["decode"]["hardware"] = "b200_sxm"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "aggregated" if role == "aggregated" else "disaggregated",
                "model": "model",
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": workers,
            },
            "optimization": {"constraints": {"max_candidate_gpus": 4}},
        }
    )
    lowered = recommendation_to_sweeper(public)
    if not allow_dp1:
        with pytest.raises(ModelBuildRefusal, match="requires attention_dp_size=1") as error:
            enumerate_branches(lowered)
        assert error.value.__cause__ is dp1_only_builder
        return
    (branch,) = enumerate_branches(lowered)
    assert branch.parallel_configs
    selected_role = "agg" if role == "aggregated" else role
    assert all(
        search_space_module._parallel_role(config, selected_role).shape.dp == 1 for config in branch.parallel_configs
    )


@pytest.mark.parametrize("constrained_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("gpu_budget", [6, 8])
def test_independent_roles_size_only_shapes_with_a_budget_peer(
    dp1_only_builder, constrained_role, heterogeneous, gpu_budget
):
    peer = "decode" if constrained_role == "prefill" else "prefill"
    workers = {
        constrained_role: {
            "parallelism": {
                "preset": False,
                "tensor": {"choices": [1, 4]},
                "attention_data": {"choices": [1, 2]},
                "moe_tensor": 1,
                "moe_expert": {"choices": [2, 4]},
                "replicas": 1,
            }
        },
        peer: {
            "parallelism": {
                "preset": False,
                "tensor": 4,
                "attention_data": 1,
                "moe_tensor": 1,
                "moe_expert": 4,
                "replicas": 1,
            }
        },
    }
    if heterogeneous:
        workers["decode"]["hardware"] = "b200_sxm"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": "model",
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": workers,
            },
            "optimization": {"constraints": {"max_candidate_gpus": gpu_budget}},
        }
    )
    lowered = recommendation_to_sweeper(public)
    if gpu_budget == 6:
        # TP4/DP1 sizes successfully but cannot pair with the four-GPU peer.
        # The only reachable shape, TP1/DP2, must retain its builder refusal.
        with pytest.raises(ModelBuildRefusal, match="requires attention_dp_size=1") as error:
            enumerate_branches(lowered)
        assert error.value.__cause__ is dp1_only_builder
    else:
        (branch,) = enumerate_branches(lowered)
        assert branch.parallel_configs
        assert all(candidate.total_gpus == 8 for candidate in branch.parallel_configs)


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("preset_count", [2, 100])
def test_mixed_budget_probe_reuses_role_shape_estimates(
    monkeypatch, dp1_only_builder, pinned_role, heterogeneous, preset_count
):
    calls = []
    pinned_tokens = 8192 if pinned_role == "decode" else 16384

    def estimate(model, hardware, backend, *, max_num_tokens, **kwargs):
        shape = tuple(kwargs[name] for name in ("tp_size", "attention_dp_size", "moe_tp_size", "moe_ep_size"))
        calls.append((hardware, backend, max_num_tokens, shape))
        # The pinned role never fits, so every replica group must be checked.
        return {"total_kv_size_tokens": 0 if max_num_tokens == pinned_tokens else 100_000}

    monkeypatch.setattr("aisim.sweeper.kv_estimate.estimate_kv_cache", estimate)
    config = _config(
        model_name="model",
        hardware_sku="gb300",
        decode_hardware_sku="b200_sxm" if heterogeneous else "gb300",
        backend=["sglang"],
        backend_version="0.5.23",
        deployment_mode=["disagg"],
        gpu_budget=2,
        prefill_max_num_batched_tokens=[16384],
        decode_max_num_batched_tokens=[8192],
        parallel_custom_configs_by_mode={
            "disagg": {pinned_role: [{"tp": 1, "replicas": replicas} for replicas in range(3, 3 + preset_count)]}
        },
    )
    # Caches live only for this backend's budget probe, never another search.
    for _ in range(2):
        calls.clear()
        with pytest.raises(NoViableParallelConfig, match="no configured backend can run the pinned"):
            enumerate_branches(config)
        assert calls
        assert len(calls) == len(set(calls))
        # An empty authored prefill role stops the group before decode sizing.
        expected_tokens = {16384} if pinned_role == "prefill" else {8192, 16384}
        assert {call[2] for call in calls} == expected_tokens


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("gpu_budget", [4, 5, 8])
@pytest.mark.parametrize("include_refused_pin,refused_tp", [(True, 1), (True, 2), (False, 1)])
def test_mixed_recommend_preserves_builder_refusals_for_role_presets(
    dp1_only_builder, caplog, pinned_role, heterogeneous, include_refused_pin, gpu_budget, refused_tp
):
    common = {"pipeline": 1, "moe_tensor": 1, "replicas": 1}
    good = {**common, "tensor": 4, "attention_data": 1, "moe_expert": 4}
    # TP2/DP2 is a legal hybrid outside the automatic pure-pattern menu.
    refused = {**common, "tensor": refused_tp, "attention_data": 2, "moe_expert": 2 * refused_tp}
    automatic_role = "decode" if pinned_role == "prefill" else "prefill"
    workers = {
        pinned_role: {"parallelism": {"preset": [refused, good] if include_refused_pin else [good]}},
        automatic_role: {"parallelism": {"preset": "default"}},
    }
    if heterogeneous:
        workers["prefill"]["hardware"] = "gb300"
        workers["decode"]["hardware"] = "b200_sxm"
    config = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": "model",
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": workers,
            },
            "optimization": {"constraints": {"max_candidate_gpus": gpu_budget}},
        }
    )
    lowered = recommendation_to_sweeper(config)
    assert not lowered.search_space.parallel_configs
    assert pinned_role in lowered.search_space.parallel_custom_configs_by_mode["disagg"]

    if include_refused_pin:
        with pytest.raises(ModelBuildRefusal, match="requires attention_dp_size=1") as error:
            enumerate_branches(lowered)
        assert error.value.__cause__ is dp1_only_builder
    elif gpu_budget == 4:
        with pytest.raises(NoViableParallelConfig, match="used_gpus=5 exceeds gpu_budget=4"):
            enumerate_branches(lowered)
        assert "Skipped" in caplog.text
    else:
        (branch,) = enumerate_branches(lowered)
        assert branch.parallel_configs
        for candidate in branch.parallel_configs:
            assert getattr(candidate, pinned_role).shape == ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)
            assert getattr(candidate, automatic_role).shape.dp == 1
        # At five GPUs only a width-one automatic worker fits beside TP4,
        # so there is no refused DP shape to build or warn about.
        assert ("Skipped" in caplog.text) == (gpu_budget > 5)


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_complete_pins_preserve_refusals_alongside_role_presets(dp1_only_builder, pinned_role, heterogeneous):
    preset = {"tp": 4, "moe_ep": 4}
    refused = {"tp": 1, "attention_dp": 2, "moe_ep": 2}
    other_role = "decode" if pinned_role == "prefill" else "prefill"
    config = _config(
        model_name="model",
        hardware_sku="gb300",
        decode_hardware_sku="b200_sxm" if heterogeneous else "gb300",
        backend=["sglang"],
        backend_version="0.5.23",
        deployment_mode=["disagg"],
        gpu_budget=8,
        parallel_configs=[{pinned_role: preset, other_role: shape} for shape in (refused, {"tp": 1})],
        parallel_custom_configs_by_mode={"disagg": {pinned_role: [preset]}},
    )

    with pytest.raises(ModelBuildRefusal, match="requires attention_dp_size=1") as error:
        enumerate_branches(config)
    assert error.value.__cause__ is dp1_only_builder


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize(
    "backend,tp,dp,moe_tp,moe_ep,capacity,gpu_budget,accepted",
    [
        ("sglang", 2, 2, 1, 4, True, 8, True),
        ("vllm", 2, 2, 1, 4, True, 8, True),
        ("trtllm", 2, 2, 1, 4, True, 8, False),
        ("vllm", 2, 2, 2, 2, True, 8, False),
        ("sglang", 2, 2, 1, 4, False, 8, False),
        ("sglang", 32, 1, 1, 32, True, 40, True),
        ("sglang", 32, 1, 1, 32, True, 32, False),
        ("sglang", 2, 2, 1, 4, True, 4, False),
    ],
)
def test_mixed_role_presets_use_explicit_topology_rules(
    dp1_only_builder,
    monkeypatch,
    pinned_role,
    heterogeneous,
    backend,
    tp,
    dp,
    moe_tp,
    moe_ep,
    capacity,
    gpu_budget,
    accepted,
):
    # Keep real topology and pairing checks; memory is synthetic and rank independent.
    sized_shapes = []

    def feasible(shapes, **kwargs):
        sized_shapes.append(tuple(dict.fromkeys(shapes)))
        return dict.fromkeys(shapes, 100_000) if capacity else {}

    monkeypatch.setattr("aisim.sweeper.model_hw.feasible_shape_tokens", feasible)
    pin = {"tp": tp, "attention_dp": dp, "moe_tp": moe_tp, "moe_ep": moe_ep, "replicas": 1}
    config = _config(
        model_name="model",
        hardware_sku="gb300",
        decode_hardware_sku="b200_sxm" if heterogeneous else "gb300",
        backend=[backend],
        backend_version="0.5.23",
        deployment_mode=["disagg"],
        gpu_budget=gpu_budget,
        parallel_custom_configs_by_mode={"disagg": {pinned_role: [pin]}},
    )

    if not accepted:
        match = (
            f"used_gpus={gpu_budget + 1} exceeds gpu_budget={gpu_budget}"
            if gpu_budget in (4, 32)
            else "pinned parallel_configs"
        )
        with pytest.raises(NoViableParallelConfig, match=match):
            enumerate_branches(config)
        return

    (branch,) = enumerate_branches(config)
    expected = ReplicaParallelConfig(ParallelShape(tp=tp, dp=dp, moe_tp=moe_tp, moe_ep=moe_ep), replicas=1)
    assert branch.parallel_configs
    assert {getattr(candidate, pinned_role) for candidate in branch.parallel_configs} == {expected}
    assert sized_shapes[0] == (expected.shape,)
    assert all(candidate.total_gpus <= gpu_budget for candidate in branch.parallel_configs)
    automatic_role = "decode" if pinned_role == "prefill" else "prefill"
    automatic_shapes = {getattr(candidate, automatic_role).shape for candidate in branch.parallel_configs}
    assert all(shape.gpus_per_worker <= 16 and (shape.tp == 1 or shape.dp == 1) for shape in automatic_shapes)


def test_mixed_parallel_budget_probe_handles_large_replica_range(mixed_parallel_config):
    mixed_parallel_config.search_space.parallel_independent_log_ranges_by_mode = {
        "disagg": {"decode_replicas": [1_000_000, 2_000_000]}
    }

    with pytest.raises(NoViableParallelConfig, match="used_gpus=1000002 exceeds gpu_budget=2"):
        enumerate_branches(mixed_parallel_config)


@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("replica_min", [1, 3])
def test_mixed_presets_bound_replica_range_before_bisection(dp1_only_builder, pinned_role, replica_min):
    peer = "decode" if pinned_role == "prefill" else "prefill"
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": "model",
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": {
                    pinned_role: {
                        "parallelism": {
                            "preset": [
                                {
                                    "tensor": 1,
                                    "pipeline": 1,
                                    "attention_data": 1,
                                    "moe_tensor": 1,
                                    "moe_expert": 1,
                                    "replicas": 1,
                                }
                            ]
                        }
                    },
                    peer: {
                        "parallelism": {
                            "preset": False,
                            "tensor": 1,
                            "attention_data": 1,
                            "moe_tensor": 1,
                            "moe_expert": 1,
                            "replicas": {"range": {"min": replica_min, "max": 10**19, "scale": "log"}},
                        }
                    },
                },
            },
            "optimization": {"constraints": {"max_candidate_gpus": 2}},
        }
    )
    lowered = recommendation_to_sweeper(public)
    if replica_min == 1:
        (branch,) = enumerate_branches(lowered)
        assert branch.parallel_configs == (_DISAGG_DP1_CFG,)
    else:
        with pytest.raises(NoViableParallelConfig, match="used_gpus=4 exceeds gpu_budget=2"):
            enumerate_branches(lowered)


@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("outcome", ["budget", "automatic-refusal", "authored-refusal", "unrelated-error"])
def test_mixed_budget_probe_continues_after_automatic_refusals(monkeypatch, dp1_only_builder, heterogeneous, outcome):
    refusals = []
    authored_cause = NotImplementedError("authored shape is unsupported")
    unrelated = ValueError("invalid memory setting")

    def estimate(*args, tp_size, attention_dp_size, **kwargs):
        if attention_dp_size in (2, 4):
            cause = authored_cause if attention_dp_size == 2 else dp1_only_builder
            try:
                raise cause
            except NotImplementedError as exc:
                refusal = ModelBuildRefusal(str(exc))
                refusals.append(refusal)
                raise refusal from exc
        if tp_size == 2 and outcome == "unrelated-error":
            raise unrelated
        # Synthetic memory: TP1 cannot fit, TP2 + TP4 is the first feasible pair.
        return {"total_kv_size_tokens": 100_000 if tp_size >= 2 else 0}

    monkeypatch.setattr("aisim.sweeper.kv_estimate.estimate_kv_cache", estimate)
    preset_shapes = [(1, 1), (4, 1)]
    if outcome == "authored-refusal":
        preset_shapes = [(1, 1), (2, 2)]
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": "model",
                "hardware": "gb300",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "workers": {
                    "decode": {
                        **({"hardware": "b200_sxm"} if heterogeneous else {}),
                        "parallelism": {
                            "preset": [
                                {
                                    "tensor": tp,
                                    "pipeline": 1,
                                    "attention_data": dp,
                                    "moe_tensor": 1,
                                    "moe_expert": tp * dp,
                                    "replicas": 1,
                                }
                                for tp, dp in preset_shapes
                            ]
                        },
                    },
                    "prefill": {
                        "parallelism": {
                            "preset": False,
                            "tensor": {"choices": [1, 2]} if outcome != "automatic-refusal" else 1,
                            "attention_data": {"choices": [1, 4]},
                            "moe_tensor": 1,
                            "moe_expert": {"choices": [2, 4]},
                            "replicas": 1,
                        }
                    },
                },
            },
            "optimization": {"constraints": {"max_candidate_gpus": 3}},
        }
    )
    lowered = recommendation_to_sweeper(public)
    if outcome == "budget":
        with pytest.raises(NoViableParallelConfig, match="used_gpus=6 exceeds gpu_budget=3"):
            enumerate_branches(lowered)
        assert refusals
    elif outcome == "unrelated-error":
        with pytest.raises(ValueError) as error:
            enumerate_branches(lowered)
        assert refusals[0].__cause__ is dp1_only_builder
        assert error.value is unrelated
    else:
        with pytest.raises(ModelBuildRefusal) as error:
            enumerate_branches(lowered)
        if outcome == "automatic-refusal":
            assert error.value is refusals[0]
            assert error.value.__cause__ is dp1_only_builder
        else:
            assert refusals[0].__cause__ is dp1_only_builder
            assert error.value.__cause__ is authored_cause


def test_mixed_parallel_budget_diagnostic_requires_kv_feasible_evidence(monkeypatch, mixed_parallel_config):
    monkeypatch.setattr(
        "aisim.sweeper.model_hw.feasible_shape_tokens",
        lambda shapes, **kwargs: {shape: 4096 for shape in shapes if shape.tp >= 2},
    )
    mixed_parallel_config.search_space.parallel_independent_by_mode["disagg"]["decode_tp"] = [1, 2]

    # TP1 would use only three GPUs, but it cannot hold the requested context.
    with pytest.raises(NoViableParallelConfig, match="used_gpus=4 exceeds gpu_budget=2"):
        enumerate_branches(mixed_parallel_config)


@pytest.mark.parametrize("failure", ["illegal-shape", "kv-capacity", "missing-perf-database"])
def test_mixed_parallel_nonbudget_failure_is_not_reported_as_budget(monkeypatch, mixed_parallel_config, failure):
    if failure == "illegal-shape":
        mixed_parallel_config.search_space.parallel_custom_configs_by_mode = {
            "disagg": {"prefill": [{"tp": 1, "attention_dp": 2}]}
        }
    elif failure == "kv-capacity":
        monkeypatch.setattr("aisim.sweeper.model_hw.feasible_shape_tokens", lambda shapes, **kwargs: {})
    elif failure == "missing-perf-database":

        def missing_database(*args, **kwargs):
            raise NoPerfDatabase("no performance database for this backend")

        monkeypatch.setattr("aisim.sweeper.model_hw.feasible_shape_tokens", missing_database)

    with pytest.raises(NoViableParallelConfig) as error:
        enumerate_branches(mixed_parallel_config)

    assert "used_gpus=" not in str(error.value)
    assert "increase the GPU budget" not in str(error.value)


def test_mixed_parallel_diagnostic_preserves_complete_pinned_constraints(mixed_parallel_config):
    # The complete TP1+TP1 pin conflicts with the role-specific TP2 preset.
    mixed_parallel_config.search_space.parallel_configs = [{"prefill": {"tp": 1}, "decode": {"tp": 1}}]

    with pytest.raises(NoViableParallelConfig, match="pinned parallel_configs") as error:
        enumerate_branches(mixed_parallel_config)

    assert "used_gpus=" not in str(error.value)
    assert "increase the GPU budget" not in str(error.value)


def test_mixed_parallel_budget_diagnostic_preserves_heterogeneous_role_context(monkeypatch, mixed_parallel_config):
    checked_roles = []

    def feasible(shapes, *, hardware_sku, max_seq_len, **kwargs):
        checked_roles.append((hardware_sku, max_seq_len))
        capacity = {"h200_sxm": 8192, "gb200": 4096}[hardware_sku]
        return dict.fromkeys(shapes, capacity) if max_seq_len < capacity else {}

    monkeypatch.setattr("aisim.sweeper.model_hw.feasible_shape_tokens", feasible)
    mixed_parallel_config.search_space = mixed_parallel_config.search_space.model_copy(
        update={
            "prefill_hardware_sku": "h200_sxm",
            "decode_hardware_sku": "gb200",
            "backend_version": "0.19.0",
            "prefill_context_length": 1024,
            "decode_context_length": 8192,
        }
    )

    with pytest.raises(NoViableParallelConfig) as error:
        enumerate_branches(mixed_parallel_config, max_seq_len=512)

    assert set(checked_roles) == {("h200_sxm", 1024), ("gb200", 8192)}
    assert "used_gpus=" not in str(error.value)
    assert "increase the GPU budget" not in str(error.value)


def test_illegal_pinned_parallel_config_is_rejected():
    config = _config(
        model_name="meta-llama/Meta-Llama-3.1-8B",
        deployment_mode=["agg"],
        gpu_budget=32,
        parallel_configs=[{"tp": 3, "replicas": 1}],
    )

    with pytest.raises(NoViableParallelConfig):
        enumerate_branches(config)


def test_infeasible_mode_is_skipped_while_viable_mode_remains(monkeypatch):
    def fake_parallel_configs(
        model,
        hardware,
        *,
        gpu_budget,
        deployment_mode,
        backend,
        backend_version=None,
        min_gpu_budget=None,
        max_seq_len=None,
        role_runtime=None,
        role_max_seq_len=None,
        systems_paths=None,
    ):
        if deployment_mode == "disagg":
            raise NoViableParallelConfig("disagg does not fit")
        return [_AGG_CFG]

    monkeypatch.setattr("aisim.sweeper.search_space.parallel_configs_for", fake_parallel_configs)
    config = _config(
        deployment_mode=["agg", "disagg"],
        backend=["trtllm"],
        gpu_budget=8,
    )

    with pytest.warns(UserWarning, match="disagg.*skipped"):
        branches = enumerate_branches(config)

    assert [branch.deployment_mode for branch in branches] == ["agg"]
    assert branches[0].supported_backends[_AGG_CFG] == frozenset({"trtllm"})


@pytest.mark.filterwarnings("ignore:smart-sweep.*deployment_mode=.* skipped.*:UserWarning")
def test_all_modes_infeasible_raises(monkeypatch):
    def always_raise(*args, **kwargs):
        raise NoViableParallelConfig("nothing fits")

    monkeypatch.setattr("aisim.sweeper.search_space.parallel_configs_for", always_raise)
    config = _config(
        deployment_mode=["agg", "disagg"],
        backend=["trtllm"],
        gpu_budget=1,
    )

    with pytest.raises(NoViableParallelConfig, match="no deployment_mode"):
        enumerate_branches(config)


def test_backend_without_perf_database_is_dropped(monkeypatch):
    def fake_parallel_configs(
        model,
        hardware,
        *,
        gpu_budget,
        deployment_mode,
        backend,
        backend_version=None,
        min_gpu_budget=None,
        max_seq_len=None,
        role_runtime=None,
        role_max_seq_len=None,
        systems_paths=None,
    ):
        if backend == "vllm":
            raise NoPerfDatabase("no vLLM perf database")
        return [_AGG_CFG]

    monkeypatch.setattr("aisim.sweeper.search_space.parallel_configs_for", fake_parallel_configs)
    config = _config(
        deployment_mode=["agg"],
        backend=["vllm", "trtllm"],
        gpu_budget=8,
    )

    (branch,) = enumerate_branches(config)

    assert branch.knob_choices["backend"] == ["trtllm"]
    assert branch.supported_backends[_AGG_CFG] == frozenset({"trtllm"})


def test_viable_backend_choices_preserve_user_order(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        lambda *args, **kwargs: [_AGG_CFG],
    )
    config = _config(
        deployment_mode=["agg"],
        backend=["trtllm", "vllm"],
        gpu_budget=8,
    )

    (branch,) = enumerate_branches(config)

    assert branch.knob_choices["backend"] == ["trtllm", "vllm"]


def test_kv_load_range_becomes_continuous_branch_dimension(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        lambda *args, **kwargs: [_AGG_CFG],
    )
    config = SmartSearchConfig(
        search_space={
            "model_name": "m",
            "hardware_sku": "h200_sxm",
            "backend": ["trtllm"],
            "deployment_mode": ["agg"],
        },
        workload={
            "isl": 1024,
            "osl": 1024,
            "kv_load_ratio": [0.0, 1.0],
            "num_request_ratio": 10,
        },
        goal={"target": "pareto"},
    )

    (branch,) = enumerate_branches(config)

    assert branch.float_ranges == {"kv_load_ratio": (0.0, 1.0)}
    assert "kv_load_ratio" not in branch.knob_choices


def test_scalar_kv_load_is_pinned_in_branch_selection(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        lambda *args, **kwargs: [_AGG_CFG],
    )
    config = SmartSearchConfig(
        search_space={
            "model_name": "m",
            "hardware_sku": "h200_sxm",
            "backend": ["trtllm"],
            "deployment_mode": ["agg"],
        },
        workload={
            "isl": 1024,
            "osl": 1024,
            "kv_load_ratio": 0.6,
            "num_request_ratio": 10,
        },
    )

    (branch,) = enumerate_branches(config)

    assert branch.float_ranges == {}
    assert branch.knob_choices["kv_load_ratio"] == [0.6]


def test_partial_illegal_pinned_config_raises(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        lambda *args, **kwargs: [_AGG_CFG],
    )
    config = _config(
        deployment_mode=["agg"],
        backend=["trtllm"],
        gpu_budget=8,
        parallel_configs=[{"tp": 1, "replicas": 1}, {"tp": 2, "replicas": 1}],
    )

    with pytest.raises(
        NoViableParallelConfig,
        match="legal/KV-feasible for no configured backend",
    ):
        enumerate_branches(config)


def test_partial_illegal_pin_preserves_runner_details(monkeypatch):
    calls = []

    def fake_parallel_configs(*args, backend, **kwargs):
        calls.append(backend)
        return [_AGG_CFG]

    monkeypatch.setattr(
        "aisim.sweeper.search_space.parallel_configs_for",
        fake_parallel_configs,
    )
    config = _config(
        deployment_mode=["agg"],
        backend=["vllm", "trtllm"],
        gpu_budget=8,
        parallel_configs=[{"tp": 1, "replicas": 1}, {"tp": 2, "replicas": 1}],
    )

    with pytest.raises(
        NoViableParallelConfig,
        match=r"deployment_mode='agg': runner-incompatible backends=\['vllm'\]",
    ):
        enumerate_branches(
            config,
            runner_capabilities=_capabilities(("trtllm", "agg")),
        )

    assert calls == ["trtllm"]


@pytest.mark.parametrize("field", ["tp", "pp", "attention_dp", "moe_tp", "moe_ep", "replicas"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2", None])
@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
def test_explicit_pin_rejects_invalid_dimensions(field, value, role):
    shape = {"tp": 2, "attention_dp": 4, "moe_tp": 1, "moe_ep": 8, "replicas": 1}
    shape[field] = value
    mode = "agg" if role == "agg" else "disagg"
    pin = shape if mode == "agg" else {"prefill": {"tp": 1}, "decode": {"tp": 1}, role: shape}
    with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
        _config(deployment_mode=[mode], parallel_configs=[pin])


@pytest.mark.parametrize("alias", ["current", "previous", "next"])
@pytest.mark.parametrize("different", [False, True])
@pytest.mark.parametrize("pinned_decode", [False, True])
def test_heterogeneous_preflight_compares_releases_for_each_role(
    tmp_path, monkeypatch, alias, different, pinned_decode
):
    import yaml

    roots = {}
    for role, system in (("prefill", "h200_sxm"), ("decode", "gb200")):
        root = tmp_path / role
        root.mkdir()
        release = "2.0" if role == "decode" and different else "1.0"
        (root / f"{system}.yaml").write_text(f"data_dir: data/{system}\n")
        (root / "query_versions.yaml").write_text(
            yaml.safe_dump(
                {
                    "defaults": {
                        "trtllm": {
                            "current": release if alias == "current" else "0.8",
                            "previous": release,
                        }
                    }
                }
            )
        )
        # Minimal availability evidence; preflight does not read performance values.
        versions = (release, "0.8") if alias != "next" else (release,)
        for version in versions:
            folder = root / "data" / system / "gemm" / "trtllm" / version
            folder.mkdir(parents=True)
            (folder / "gemm_perf.parquet").touch()
        roots[role] = str(root)
    config = _config(
        deployment_mode=["disagg"],
        prefill_hardware_sku="h200_sxm",
        backend_version=alias,
        role_estimator_controls={role: {"systems_paths": [root]} for role, root in roots.items()},
    )
    if pinned_decode:
        # Saved-source staging can already have resolved decode while an
        # explicit prefill root still carries the authored alias.
        def preflight(configured, **kwargs):
            return {
                **kwargs["dataset_config"],
                "systems_paths": configured,
                "backend_version": ("2.0" if different else "1.0") if configured == [roots["decode"]] else alias,
            }

        monkeypatch.setattr("aisim.sweeper.forward_pass_estimator.resolve_estimator_preflight", preflight)
    calls = []

    def shapes(*args, **kwargs):
        calls.append(kwargs["backend_version"])
        return [_AGG_CFG]

    monkeypatch.setattr(search_space_module, "parallel_configs_for", shapes)
    if different:
        with pytest.raises(NoPerfDatabase, match="requires one common backend_version"):
            search_space_module._heterogeneous_disagg_configs(config.search_space, backend="trtllm", max_seq_len=None)
        assert calls == []
    else:
        assert search_space_module._heterogeneous_disagg_configs(
            config.search_space, backend="trtllm", max_seq_len=None
        )
        assert calls == ["1.0", "1.0"]


@pytest.mark.parametrize(
    "missing_policy, alias", [(False, "previous"), (True, "current"), (True, "previous"), (True, "next")]
)
def test_missing_alias_slot_keeps_other_backend_candidates(tmp_path, monkeypatch, missing_policy, alias):
    import yaml

    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    root = tmp_path / "systems"
    root.mkdir()
    for system in ("h200_sxm", "gb200"):
        (root / f"{system}.yaml").write_text((PACKAGED_SYSTEMS_DIR / f"{system}.yaml").read_text())
        for backend in ("vllm", "sglang"):
            folder = root / "data" / system / "gemm" / backend / "1.0"
            folder.mkdir(parents=True)
            (folder / "gemm_perf.parquet").touch()
    defaults = {"vllm": {"current": "1.0", "previous": "1.0"}}
    if not missing_policy:
        defaults["sglang"] = {"current": "1.0"}
    (root / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": defaults}))
    config = _config(
        deployment_mode=["disagg"],
        backend=["sglang", "vllm"],
        backend_version={"sglang": alias, "vllm": alias},
        prefill_hardware_sku="h200_sxm",
        systems_paths=[str(root)],
    )
    monkeypatch.setattr(search_space_module, "parallel_configs_for", lambda *a, **k: [_AGG_CFG])
    (branch,) = enumerate_branches(config)
    assert branch.supported_backends[_DISAGG_DP1_CFG] == frozenset({"vllm"})


@pytest.mark.parametrize("unavailable_role", ["prefill", "decode"])
@pytest.mark.parametrize("policy_failure", ["missing-slot", "missing-backend", "malformed"])
@pytest.mark.parametrize("estimation_mode", ["auto", "fpm_learned"])
def test_canonical_capacity_diagnostic_keeps_unavailable_backend_local(
    tmp_path, monkeypatch, tiny_dense_model, unavailable_role, policy_failure, estimation_mode
):
    from types import SimpleNamespace

    import yaml

    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver
    from aisim_core.sdk.perf_database import resolve_query_version

    roots = {}
    for role in ("prefill", "decode"):
        root = tmp_path / role
        root.mkdir()
        (root / "gb200.yaml").write_text((PACKAGED_SYSTEMS_DIR / "gb200.yaml").read_text())
        defaults = {backend: {"current": "2.0", "previous": "1.0"} for backend in ("sglang", "vllm")}
        if role == unavailable_role:
            if policy_failure == "missing-slot":
                defaults["sglang"].pop("previous")
            elif policy_failure == "missing-backend":
                defaults.pop("sglang")
            else:
                defaults["sglang"] = []
        (root / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": defaults}))
        for backend in ("sglang", "vllm"):
            # Availability markers only; no timing values are read by this test.
            for version in ("1.0", "2.0"):
                folder = root / "data" / "gb200" / "gemm" / backend / version
                folder.mkdir(parents=True)
                (folder / "gemm_perf.parquet").touch()
        empty = root / "empty"
        empty.mkdir()
        roots[role] = [str(root), str(empty)]
    controls = {}
    for role, paths in roots.items():
        controls[role] = {"systems_paths": paths, "estimation_mode": estimation_mode}
        if estimation_mode == "fpm_learned":
            artifact = tmp_path / f"{role}-forest.json"
            artifact.write_text(
                json.dumps(
                    {
                        "schema": "aic_fpm_learned_forward_perf",
                        "schema_version": 1,
                        "worker_type": role,
                        "target": "ms",
                        "features": ["num_decode_requests"],
                        "stores": {
                            f"pure_{role}": {
                                "baseline": 1.0,
                                "trees": [
                                    {"left": [-1], "right": [-1], "feature": [-1], "threshold": [0.0], "value": [0.0]}
                                ],
                            }
                        },
                    }
                )
            )
            controls[role]["estimator_config"] = {
                "fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}
            }
    config = _config(
        model_name=str(tiny_dense_model),
        deployment_mode=["disagg"],
        backend=["sglang", "vllm"],
        backend_version={"sglang": "previous", "vllm": "previous"},
        gpu_budget=2,
        role_estimator_controls=controls,
    )
    visited = []
    resolve_shape = ForwardPassEstimatorResolver.resolve_shape

    def resolve(self, backend, role, shape, block_size):
        visited.append((backend, role))
        if backend == "sglang" and role == unavailable_role:
            return resolve_shape(self, backend, role, shape, block_size)
        # Stub only successful timing selection. Failures, diagnostic KV
        # sizing and version policy all exercise their production paths.
        version = resolve_query_version("gb200", backend, "previous", systems_paths=roots[role])
        return SimpleNamespace(backend_version=version, systems_paths=roots[role][:1])

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_shape", resolve)
    if policy_failure == "malformed":
        with pytest.raises(ValueError, match="invalid version policy"):
            enumerate_branches(config)
    else:
        (branch,) = enumerate_branches(config)
        assert branch.parallel_configs == (_DISAGG_DP1_CFG,)
        assert branch.knob_choices["backend"] == ["vllm"]
        assert branch.supported_backends[_DISAGG_DP1_CFG] == frozenset({"vllm"})
        if estimation_mode == "auto":
            assert {(backend, role) for backend, role in visited if backend == "vllm"} == {
                ("vllm", "prefill"),
                ("vllm", "decode"),
            }
    if estimation_mode == "auto":
        assert ("sglang", unavailable_role) in visited
    else:
        # Learned roles resolve policy before the canonical timing probes.
        assert visited == []


@pytest.mark.parametrize("policy", ["defaults: [", "defaults: []", "defaults: {sglang: []}"])
def test_heterogeneous_sweep_does_not_skip_malformed_policy(tmp_path, monkeypatch, policy):
    (tmp_path / "query_versions.yaml").write_text(policy)
    config = _config(
        deployment_mode=["disagg"],
        backend=["sglang", "vllm"],
        backend_version={"sglang": "current", "vllm": "current"},
        prefill_hardware_sku="h200_sxm",
        systems_paths=[str(tmp_path)],
    )
    monkeypatch.setattr(search_space_module, "parallel_configs_for", lambda *a, **k: [_AGG_CFG])
    with pytest.raises(ValueError, match="invalid version policy"):
        enumerate_branches(config)


@pytest.mark.parametrize("available_block", [64, None])
@pytest.mark.parametrize("log_range", [False, True])
def test_canonical_capacity_tries_each_allowed_block_size(tmp_path, monkeypatch, available_block, log_range):
    from types import SimpleNamespace

    from aisim.sweeper.forward_pass_estimator import (
        ForwardPassEstimatorResolutionError,
        ForwardPassEstimatorResolver,
    )

    roots = [str(tmp_path / name) for name in ("first", "second")]
    for root in roots:
        Path(root).mkdir()
    space = _config(
        deployment_mode=["disagg"],
        backend_version="current",
        systems_paths=roots,
        prefill_block_size=[32] if log_range else [32, 64],
        decode_block_size=[32] if log_range else [32, 64],
        engine_integer_log_ranges={"prefill_block_size": [32, 64], "decode_block_size": [32, 64]} if log_range else {},
    ).search_space
    visited = []

    def resolve(self, backend, role, shape, block_size):
        visited.append((role, block_size))
        if block_size != available_block:
            raise ForwardPassEstimatorResolutionError("No FPM cell matches the request")
        return SimpleNamespace(backend_version="1.0", systems_paths=roots[:1])

    def enumerate_role(*args, worker_type, fixed_capacity_resolver, **kwargs):
        if fixed_capacity_resolver("trtllm", worker_type, _AGG_CFG.shape):
            return [_AGG_CFG]
        return []

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_shape", resolve)
    monkeypatch.setattr(search_space_module, "parallel_configs_for", enumerate_role)
    monkeypatch.setattr("aisim.sweeper.kv_estimate.estimate_kv_tokens", lambda *args, **kwargs: 1024)
    if available_block is None:
        with pytest.raises(NoViableParallelConfig, match="no legal pair"):
            search_space_module._heterogeneous_disagg_configs(space, backend="trtllm", max_seq_len=None)
    else:
        assert search_space_module._heterogeneous_disagg_configs(space, backend="trtllm", max_seq_len=None) == [
            _DISAGG_DP1_CFG
        ]
    assert visited == [
        (role, block) for role in ("prefill", "decode") for block in (range(32, 65) if log_range else (32, 64))
    ]


def test_canonical_capacity_keeps_shape_that_fits_a_later_block_size(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver

    roots = [str(tmp_path / name) for name in ("first", "second")]
    for root in roots:
        Path(root).mkdir()
    space = _config(
        deployment_mode=["disagg"],
        backend_version="current",
        systems_paths=roots,
        prefill_block_size=[32, 64],
        decode_block_size=[32, 64],
    ).search_space
    active_block = {}
    visited = []

    def resolve(self, backend, role, shape, block_size):
        active_block[shape] = block_size
        visited.append((role, block_size))
        return SimpleNamespace(backend_version="1.0", systems_paths=roots[:1])

    def estimate(shape, **kwargs):
        return {32: 128, 64: 2048}[active_block[shape]]

    def enumerate_role(*args, worker_type, fixed_capacity_resolver, **kwargs):
        return [_AGG_CFG] if fixed_capacity_resolver("trtllm", worker_type, _AGG_CFG.shape) > 1024 else []

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_shape", resolve)
    monkeypatch.setattr("aisim.sweeper.kv_estimate.estimate_kv_tokens", estimate)
    monkeypatch.setattr(search_space_module, "parallel_configs_for", enumerate_role)
    assert search_space_module._heterogeneous_disagg_configs(space, backend="trtllm", max_seq_len=1024) == [
        _DISAGG_DP1_CFG
    ]
    assert visited == [(role, block) for role in ("prefill", "decode") for block in (32, 64)]


def test_multiroot_shape_timing_failure_keeps_viable_siblings(tmp_path, monkeypatch, dp1_only_builder):
    from types import SimpleNamespace

    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolutionError, ForwardPassEstimatorResolver

    roots = [str(tmp_path / name) for name in ("first", "second")]
    for root in roots:
        Path(root).mkdir()
    monkeypatch.setattr(search_space_module, "resolve_backend_version", lambda *a, **k: "0.32.0")
    monkeypatch.setattr("aisim_core.sdk.perf_database.resolve_query_version", lambda *a, **k: "0.32.0")
    visited = []

    def resolve(self, backend, role, shape, block_size):
        visited.append((role, shape.tp))
        if shape.tp > 1:
            raise ForwardPassEstimatorResolutionError("missing required table custom_allreduce_perf.parquet")
        return SimpleNamespace(backend_version="0.32.0", systems_paths=roots)

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_shape", resolve)
    common = dict(
        model_name="model",
        hardware_sku="h200_sxm",
        backend=["vllm"],
        deployment_mode=["disagg"],
        backend_version="current",
        gpu_budget=3,
        systems_paths=roots,
        role_estimator_controls={"prefill": {"systems_paths": roots}, "decode": {"systems_paths": roots[:1]}},
        parallel_independent_by_mode={
            "disagg": {
                "prefill_tp": [1, 2],
                "prefill_attention_dp": [1],
                "prefill_moe_tp": [1, 2],
                "prefill_moe_ep": [1],
                "prefill_replicas": [1],
                "decode_tp": [1],
                "decode_attention_dp": [1],
                "decode_moe_tp": [1],
                "decode_moe_ep": [1],
                "decode_replicas": [1],
            }
        },
    )
    [branch] = enumerate_branches(_config(**common))
    assert list(branch.parallel_configs) == [_DISAGG_DP1_CFG]
    assert ("prefill", 2) in visited


def test_canonical_capacity_defers_large_block_ranges_without_expanding_them(tmp_path, monkeypatch):
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver

    roots = [str(tmp_path / name) for name in ("first", "second")]
    for root in roots:
        Path(root).mkdir()
    space = _config(
        deployment_mode=["disagg"],
        backend_version="current",
        systems_paths=roots,
        prefill_block_size=[32],
        decode_block_size=[32],
        engine_integer_log_ranges={"prefill_block_size": [32, 1 << 40], "decode_block_size": [32, 1 << 40]},
    ).search_space

    def enumerate_role(*args, worker_type, fixed_capacity_resolver, **kwargs):
        return [_AGG_CFG] if fixed_capacity_resolver("trtllm", worker_type, _AGG_CFG.shape) > 1024 else []

    monkeypatch.setattr(
        ForwardPassEstimatorResolver, "resolve_shape", lambda *a, **k: pytest.fail("expanded a large range")
    )
    monkeypatch.setattr(search_space_module, "parallel_configs_for", enumerate_role)
    assert search_space_module._heterogeneous_disagg_configs(space, backend="trtllm", max_seq_len=1024) == [
        _DISAGG_DP1_CFG
    ]


@pytest.mark.parametrize("active_role", ["agg", "prefill", "decode"])
def test_inactive_external_snapshot_does_not_constrain_custom_timing(tmp_path, monkeypatch, active_role):
    inactive_role = "decode" if active_role == "agg" else "agg"
    config = _config(
        deployment_mode=["agg", "disagg"],
        backend_version="1.3.0rc10",
        systems_paths=[str(tmp_path)],
        **{
            f"{active_role}_timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            f"{inactive_role}_timing_model": {
                "type": "external",
                "provider": "aic",
                "config": {
                    "model": "example/model",
                    "system": "gb200",
                    "backend": "trtllm",
                    "backend_version": "0.30.0",
                    "estimator_config": {"state_snapshot": {"path": "unused"}},
                },
            },
        },
    )
    monkeypatch.setattr(
        "aisim.sweeper.forward_pass_estimator.resolve_estimator_preflight",
        lambda paths, **kwargs: {**kwargs["dataset_config"], "systems_paths": paths},
    )
    assert search_space_module._estimator_preflight_kwargs(config.search_space, active_role, "trtllm") == {
        "systems_paths": [str(tmp_path)],
        "backend_version": "1.3.0rc10",
    }
    assert not search_space_module._snapshot_custom_companion(config.search_space, active_role)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_sample_snapshot_detection_ignores_inactive_external_roles(mode):
    from aisim.sweeper.sample import sample_has_snapshot

    timing = {
        "type": "external",
        "provider": "aic",
        "config": {"estimator_config": {"state_snapshot": {"path": "saved"}}},
    }
    active, inactive = ("agg", "decode") if mode == "agg" else ("decode", "agg")
    assert not sample_has_snapshot({"deployment_mode": mode, f"{inactive}_timing_model": timing})
    assert sample_has_snapshot({"deployment_mode": mode, f"{active}_timing_model": timing})
