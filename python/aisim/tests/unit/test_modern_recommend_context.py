# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace

import pytest

from aisim.compiler import _worker_engine_args
from aisim.config.cli import CoreRecommendationConfig
from aisim.config.engine import EnginePredictionConfig
from aisim.recommend import recommendation_to_sweeper
from aisim.sweeper import model_hw
from aisim.sweeper.deploy import _engine_args_payload
from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
from aisim.sweeper.sample import unroll_sample

pytestmark = pytest.mark.unit


def _recommendation_config():
    return CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "model": "Qwen/Qwen3-32B",
                "hardware": "h200_sxm",
                "mode": "disaggregated",
                "context_length": 1_000_000,
                "workers": {
                    "prefill": {"context_length": 64_000},
                    "decode": {"context_length": 128_000},
                },
            },
            "optimization": {
                "target": "throughput_per_gpu",
                "constraints": {"max_candidate_gpus": 8},
            },
        }
    )


def test_recommendation_context_limits_reach_search_space():
    search = recommendation_to_sweeper(_recommendation_config())

    assert search.search_space.context_length == 1_000_000
    assert search.search_space.prefill_context_length == 64_000
    assert search.search_space.decode_context_length == 128_000


def test_aggregate_worker_context_limit_must_use_engine_field():
    config = _recommendation_config().model_dump(mode="python")
    config["engine"]["workers"]["aggregated"] = {"context_length": 64_000}

    with pytest.raises(ValueError, match="engine.context_length"):
        CoreRecommendationConfig.model_validate(config)


@pytest.mark.parametrize(
    ("role", "context_length", "minimum"),
    [("prefill", 1023, 1025), ("prefill", 1024, 1025), ("decode", 1151, 1152)],
)
def test_role_context_limits_cover_configured_workload(role, context_length, minimum):
    config = _recommendation_config().model_dump(mode="python")
    config["traffic"] = {
        "source": {"type": "synthetic", "input_tokens": 1024, "output_tokens": 128},
        "load": {"type": "concurrency", "concurrency": 1},
        "stop": {"requests": 1},
    }
    CoreRecommendationConfig.model_validate(config)
    config["engine"]["workers"][role]["context_length"] = context_length

    with pytest.raises(ValueError, match=f"{role}.*{minimum}"):
        CoreRecommendationConfig.model_validate(config)

    config["engine"]["workers"][role]["context_length"] = minimum
    CoreRecommendationConfig.model_validate(config)


def test_role_context_limits_cover_default_workload_without_traffic():
    config = _recommendation_config().model_dump(mode="python")
    config["engine"]["workers"]["prefill"]["context_length"] = 1024

    with pytest.raises(ValueError, match="prefill.*1025"):
        CoreRecommendationConfig.model_validate({**config, "traffic": None})


def test_worker_context_limit_overrides_engine_context_for_prediction():
    engine = EnginePredictionConfig(
        model="Qwen/Qwen3-32B",
        hardware="h200_sxm",
        backend="trtllm",
        context_length=1_000_000,
        workers={"aggregated": {}},
    )
    worker = engine.workers.aggregated
    assert worker is not None
    worker.context_length = 64_000

    payload = _worker_engine_args(engine, worker, "agg", transfer_bytes_per_token=None)

    assert payload["max_model_len"] == 64_000


def test_disagg_sample_preserves_role_context_limits():
    search = recommendation_to_sweeper(_recommendation_config()).search_space
    shape = ParallelShape(tp=1, pp=1, dp=1, moe_tp=1, moe_ep=1)
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(shape=shape, replicas=1),
        decode=ReplicaParallelConfig(shape=shape, replicas=1),
    )
    selection = {
        "deployment_mode": "disagg",
        "backend": "vllm",
        "prefill_max_num_batched_tokens": 8192,
        "prefill_max_num_seqs": 1,
        "decode_max_num_batched_tokens": 8192,
        "decode_max_num_seqs": 256,
    }

    sample = unroll_sample(search_space=search, selection=selection, parallel_config=parallel)

    assert sample["prefill_context_length"] == 64_000
    assert sample["decode_context_length"] == 128_000

    payload = _engine_args_payload(sample, "prefill", backend_version="0.24.0")
    assert payload["max_model_len"] == 64_000
    decode_payload = _engine_args_payload(sample, "decode", backend_version="0.24.0")
    assert decode_payload["max_model_len"] == 128_000

    for role in ("prefill", "decode"):
        sample[f"{role}_context_length"] = None
        assert _engine_args_payload(sample, role, backend_version="0.24.0")["max_model_len"] == 1_000_000
    sample["context_length"] = None
    for role in ("prefill", "decode"):
        assert "max_model_len" not in _engine_args_payload(sample, role, backend_version="0.24.0")


def test_role_context_limits_work_without_shared_model_context(monkeypatch):
    shape = ParallelShape(tp=1, pp=1, dp=1, moe_tp=1, moe_ep=1)
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(shape=shape, replicas=1),
        decode=ReplicaParallelConfig(shape=shape, replicas=1),
    )
    seen = {}

    monkeypatch.setattr(
        model_hw,
        "resolve_model_hardware",
        lambda *args, **kwargs: SimpleNamespace(max_context=None, is_moe=False, enable_wideep=False),
    )
    monkeypatch.setattr(model_hw, "enumerate_disagg_configs", lambda **kwargs: [parallel])

    def feasible(shapes, **kwargs):
        seen[kwargs["max_seq_len"]] = True
        # feasible_shape_tokens returns usable capacities above the role limit.
        return dict.fromkeys(shapes, kwargs["max_seq_len"] + 1)

    monkeypatch.setattr(model_hw, "feasible_shape_tokens", feasible)

    result = model_hw.parallel_configs_for(
        "example/model",
        "example-gpu",
        gpu_budget=2,
        deployment_mode="disagg",
        backend="vllm",
        role_max_seq_len={"prefill": 64_000, "decode": 128_000},
    )

    assert result == [parallel]
    assert seen == {64_000: True, 128_000: True}


@pytest.mark.parametrize("environment_root", [False, True])
@pytest.mark.parametrize("roots", [None, ["default"]])
@pytest.mark.parametrize("pinned", [False, True])
def test_compiled_timing_carries_the_pinned_dataset_roots(
    monkeypatch, tmp_path, roots, pinned, environment_root, request
):
    import aisim_core.data.ensure as ensure
    from aisim_core.data import default_systems
    from aisim_core.sdk import perf_database

    local_default = tmp_path / "default"
    local_default.mkdir()
    monkeypatch.setattr(default_systems, "default_systems_path", lambda: str(local_default))
    pinned_root = tmp_path / "pinned"
    pinned_root.mkdir()
    selected = []

    def ensure_data(config, pin):
        selected.append(config["systems_paths"])
        return ensure.EnsuredData(config={**config, "systems_paths": [str(pinned_root)]})

    # The source saved by `aisim init`: it selects data only for runs that name no roots.
    pin = ensure.DataPin(local_root=tmp_path, saved_source=True)
    monkeypatch.setattr(ensure, "pin_from_environment", lambda: pin if pinned else None)
    monkeypatch.setattr(ensure, "ensure_data", ensure_data)
    previous_paths = perf_database.explicit_systems_paths()
    perf_database.restore_systems_paths(None)
    request.addfinalizer(lambda: perf_database.restore_systems_paths(previous_paths))
    if environment_root:
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    else:
        monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    engine = EnginePredictionConfig(
        model="Qwen/Qwen3-32B",
        hardware="h200_sxm",
        backend="trtllm",
        workers={"aggregated": {}},
        **({"systems_paths": roots} if roots is not None else {}),
    )

    payload = _worker_engine_args(engine, engine.workers.aggregated, "agg", transfer_bytes_per_token=None)
    compiled = payload["timing_model"]["config"]["systems_paths"]

    if pinned and not roots and not environment_root:
        # Selection runs on the unexpanded request roots; native replay then reads the pinned roots it compiled.
        assert selected == [[]]
        assert compiled == [str(pinned_root)]
    elif roots or environment_root:
        # An explicit default outranks both the saved source and the environment, then compiles to a directory.
        assert selected == []
        assert compiled == ([str(local_default)] if roots else [str(tmp_path)])
    else:
        # Without a pin the roots are expanded to directories as before; consumers such as Dynamo replay read them.
        assert compiled and all(os.path.isabs(path) and os.path.isdir(path) for path in compiled)


def test_a_pinned_fpm_dataset_keeps_the_explicit_library_path(monkeypatch, tmp_path):
    import aisim_core.data.ensure as ensure

    library = tmp_path / "user.parquet"
    library.write_bytes(b"")
    seen = []

    def ensure_data(config, pin):
        # Like FPM staging: supply the staged library only when the configuration names none.
        seen.append(config["estimator_config"].get("fpm_interpolation", {}).get("fpm_parquet_path"))
        staged = {**config, "estimator_config": {**config["estimator_config"]}}
        interpolation = dict(staged["estimator_config"].get("fpm_interpolation") or {})
        interpolation.setdefault("fpm_parquet_path", str(tmp_path / "staged.parquet"))
        staged["estimator_config"]["fpm_interpolation"] = interpolation
        staged["systems_paths"] = [str(tmp_path)]
        return ensure.EnsuredData(config=staged)

    pin = ensure.DataPin(local_root=tmp_path, categories=("fpm",))
    monkeypatch.setattr(ensure, "pin_from_environment", lambda: pin)
    monkeypatch.setattr(ensure, "ensure_data", ensure_data)
    engine = EnginePredictionConfig(
        model="Qwen/Qwen3-32B",
        hardware="h200_sxm",
        backend="trtllm",
        workers={"aggregated": {"timing": {"estimation_mode": "fpm_interpolation", "fpm_parquet_path": str(library)}}},
    )

    payload = _worker_engine_args(engine, engine.workers.aggregated, "agg", transfer_bytes_per_token=None)
    compiled = payload["timing_model"]["config"]

    assert seen == [str(library)]  # selection sees the user's library
    assert compiled["estimator_config"]["fpm_interpolation"]["fpm_parquet_path"] == str(library)
    assert compiled["systems_paths"] == [str(tmp_path)]
