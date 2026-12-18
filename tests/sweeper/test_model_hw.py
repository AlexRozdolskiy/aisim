# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model/hardware resolution + KV-cache parallel-config validity via AIConfigurator.

Uses models whose configs resolve without HF auth (DeepSeek-V3, Qwen3-32B)."""

import pytest

import aisim.sweeper.model_hw as mh_mod
from aisim.sweeper.model_hw import (
    ModelHardware,
    NoViableParallelConfig,
    parallel_configs_for,
    resolve_model_hardware,
)
from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
from aisim_core.sdk.errors import ModelBuildRefusal

DEEPSEEK = "deepseek-ai/DeepSeek-V3"
QWEN = "Qwen/Qwen3-32B"
# The bundled Qwen3-VL MoE config lets the KV sizing tests run offline.
QWEN3_VL_MOE = "Qwen/Qwen3-VL-30B-A3B-Instruct"
MAVERICK = "meta-llama/Llama-4-Maverick-17B-128E-Instruct"  # 40 attention heads
DEEPSEEK_V41 = "deepseek-ai/DeepSeek-V4.1-Flash"  # no data-parallel attention contract
GLM53_FLASH = "zai-org/GLM-5.3-Flash"  # attention TP 1/2/4/8 only, no data-parallel attention


@pytest.mark.model(DEEPSEEK)
def test_resolve_deepseek_is_moe_mla_wideep():
    mh = resolve_model_hardware(DEEPSEEK, "h200_sxm", backend="trtllm")
    assert mh.is_moe and mh.mla and mh.enable_wideep
    assert mh.weight_bytes > 0
    assert mh.max_context == 163840  # DeepSeek-V3 max context


@pytest.mark.model(QWEN)
def test_resolve_dense_qwen():
    mh = resolve_model_hardware(QWEN, "h200_sxm", backend="trtllm")
    assert not mh.is_moe
    assert not mh.mla
    assert not mh.enable_wideep  # dense models never enable wideEP
    assert mh.max_context == 40960  # Qwen3-32B max context


@pytest.mark.model(QWEN)
def test_unknown_hardware_sku_raises():
    # A typo/unknown SKU must fail loudly rather than silently using default VRAM/GPUs.
    with pytest.raises(ValueError, match="unknown hardware_sku"):
        resolve_model_hardware(QWEN, "h200_typo", backend="trtllm")


def test_aic_core_system_spec_contract(monkeypatch):
    monkeypatch.setattr(
        mh_mod,
        "get_model_config_from_model_path",
        lambda model: {
            "architecture": "Qwen3ForCausalLM",
            "context": 40960,
            "n_routed_experts": 64,
        },
    )
    monkeypatch.setattr(mh_mod, "check_is_moe", lambda model_config: False)
    monkeypatch.setattr(
        mh_mod.perf_database,
        "load_system_spec",
        lambda hardware, systems_paths=None: {
            "gpu": {"mem_capacity": 80},
            "node": {"num_gpus_per_node": 8},
        },
    )

    def estimate_weights(model, *, backend):
        assert (model, backend) == ("model", "trtllm")
        return 123

    monkeypatch.setattr(mh_mod, "_estimate_model_weight_bytes", estimate_weights)

    mh = resolve_model_hardware("model", "hardware", backend="trtllm")

    assert mh.vram_per_gpu == 80
    assert mh.gpus_per_node == 8
    assert mh.weight_bytes == 123
    assert mh.num_experts == 64


def test_role_runtime_preserves_legacy_three_tuple_contract(monkeypatch):
    monkeypatch.setattr(
        mh_mod,
        "resolve_model_hardware",
        lambda *args, **kwargs: ModelHardware(
            model_name="model",
            hardware_sku="hardware",
            backend="vllm",
            is_moe=False,
            mla=False,
            enable_wideep=False,
            weight_bytes=1,
            vram_per_gpu=80,
            gpus_per_node=8,
            max_context=2048,
        ),
    )
    seen = {}

    def fake_feasible(shapes, **kwargs):
        seen.update(kwargs)
        return dict.fromkeys(shapes, 4096)

    monkeypatch.setattr(mh_mod, "feasible_shape_tokens", fake_feasible)

    configs = parallel_configs_for(
        "model",
        "hardware",
        gpu_budget=2,
        deployment_mode="agg",
        backend="vllm",
        max_seq_len=1024,
        role_runtime={"agg": (4096, 32, 0.75)},
    )

    assert configs
    assert seen["max_num_tokens"] == 4096
    assert seen["max_batch_size"] == 32
    assert seen["memory_fraction"] == 0.75


@pytest.mark.model(QWEN3_VL_MOE)
def test_single_gpu_moe_shape_passes_real_kv_feasibility():
    configs = parallel_configs_for(
        QWEN3_VL_MOE,
        "gb200",
        gpu_budget=1,
        deployment_mode="agg",
        backend="vllm",
    )

    expected = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1, pp=1)
    assert len(configs) == 1
    assert configs[0].shape == expected
    assert configs[0].replicas == 1


@pytest.mark.model(QWEN3_VL_MOE)
def test_single_gpu_moe_shape_still_fails_real_kv_infeasibility():
    with pytest.raises(
        NoViableParallelConfig,
        match=r"no parallel config holds a 1000000000-token sequence",
    ):
        parallel_configs_for(
            QWEN3_VL_MOE,
            "gb200",
            gpu_budget=1,
            deployment_mode="agg",
            backend="vllm",
            max_seq_len=1_000_000_000,
        )


@pytest.mark.model(DEEPSEEK)
def test_max_seq_len_defaults_to_model_context(monkeypatch):
    # Omitting max_seq_len uses the model's max context length.
    seen = {}

    def fake_feasible(shapes, *, max_seq_len, **kwargs):
        seen["max_seq_len"] = max_seq_len
        return dict.fromkeys(shapes, 10_000_000)

    monkeypatch.setattr(mh_mod, "feasible_shape_tokens", fake_feasible)
    parallel_configs_for(DEEPSEEK, "gb200", gpu_budget=16, deployment_mode="agg", backend="trtllm")
    assert seen["max_seq_len"] == 163840  # DeepSeek-V3 max context


def test_none_role_max_seq_len_falls_back_to_default_context(monkeypatch):
    seen = {}

    monkeypatch.setattr(
        mh_mod,
        "resolve_model_hardware",
        lambda *args, **kwargs: ModelHardware(
            model_name="model",
            hardware_sku="hardware",
            backend="vllm",
            is_moe=False,
            mla=False,
            enable_wideep=False,
            weight_bytes=1,
            vram_per_gpu=80,
            gpus_per_node=8,
            max_context=2048,
        ),
    )
    monkeypatch.setattr(
        mh_mod,
        "feasible_shape_tokens",
        lambda shapes, **kwargs: (seen.update(kwargs) or dict.fromkeys(shapes, 4096)),
    )

    parallel_configs_for(
        "model",
        "hardware",
        gpu_budget=2,
        deployment_mode="agg",
        backend="vllm",
        role_max_seq_len={"agg": None},
    )

    assert seen["max_seq_len"] == 2048


# --- KV-cache validity (the sole feasibility filter; no weight floor) ---


@pytest.mark.model(DEEPSEEK)
def test_kv_filter_keeps_only_feasible_shapes(monkeypatch):
    # Pretend only workers with >= 4 GPUs hold a sequence (KV estimate stubbed).
    def fake_feasible(shapes, **kwargs):
        return {s: 100_000 for s in dict.fromkeys(shapes) if s.gpus_per_worker >= 4}

    monkeypatch.setattr(mh_mod, "feasible_shape_tokens", fake_feasible)
    cfgs = parallel_configs_for(
        DEEPSEEK,
        "gb200",
        gpu_budget=16,
        deployment_mode="agg",
        backend="trtllm",
        max_seq_len=8192,
    )
    assert cfgs
    assert all(c.shape.gpus_per_worker >= 4 for c in cfgs)  # KV decides; no weight floor
    assert all(c.total_gpus <= 16 for c in cfgs)


@pytest.mark.model(DEEPSEEK)
def test_kv_filter_disagg_requires_both_roles_feasible(monkeypatch):
    def fake_feasible(shapes, **kwargs):
        return {s: 100_000 for s in dict.fromkeys(shapes) if s.gpus_per_worker >= 4}

    monkeypatch.setattr(mh_mod, "feasible_shape_tokens", fake_feasible)
    cfgs = parallel_configs_for(
        DEEPSEEK,
        "gb200",
        gpu_budget=16,
        deployment_mode="disagg",
        backend="trtllm",
        max_seq_len=8192,
    )
    assert cfgs
    for c in cfgs:
        assert c.prefill.shape.gpus_per_worker >= 4
        assert c.decode.shape.gpus_per_worker >= 4


@pytest.mark.model(DEEPSEEK)
def test_kv_filter_no_feasible_shape_raises(monkeypatch):
    monkeypatch.setattr(mh_mod, "feasible_shape_tokens", lambda shapes, **kwargs: {})
    with pytest.raises(NoViableParallelConfig, match="KV-cache estimate"):
        parallel_configs_for(
            DEEPSEEK,
            "gb200",
            gpu_budget=16,
            deployment_mode="agg",
            backend="trtllm",
            max_seq_len=8192,
        )


@pytest.mark.model(DEEPSEEK)
def test_kv_path_end_to_end_deepseek_gb200():
    cfgs = parallel_configs_for(
        DEEPSEEK,
        "gb200",
        gpu_budget=16,
        deployment_mode="agg",
        backend="trtllm",
        max_seq_len=8192,
    )
    assert cfgs
    # DeepSeek-V3 OOMs at 2 GPUs/worker; smallest feasible worker is >= 4 GPUs.
    assert all(c.shape.gpus_per_worker >= 4 for c in cfgs)
    assert all(c.total_gpus <= 16 for c in cfgs)


@pytest.mark.model(DEEPSEEK)
def test_kv_path_tiny_budget_raises():
    # 2 GPUs cannot hold DeepSeek-V3 at any shape -> no feasible config.
    with pytest.raises(NoViableParallelConfig):
        parallel_configs_for(
            DEEPSEEK,
            "gb200",
            gpu_budget=2,
            deployment_mode="agg",
            backend="trtllm",
            max_seq_len=8192,
        )


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.model(MAVERICK)
def test_tp_that_does_not_split_heads_is_skipped_not_fatal(caplog):
    # 40 heads rule out tp=16 but not tp=8; a 16-GPU budget enumerates both.
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    cfgs = parallel_configs_for(
        MAVERICK,
        "h100_sxm",
        gpu_budget=16,
        deployment_mode="agg",
        backend="trtllm",
        backend_version="1.3.0rc20",
        max_seq_len=4096,
    )
    assert cfgs
    assert {c.shape.tp for c in cfgs} <= {1, 2, 4, 8}
    assert "num_heads 40 should be divisible by tp_size 16" in caplog.text
    assert "tp=16 dp=1 moe_tp=1 moe_ep=16" in caplog.text


@pytest.mark.parametrize(
    ("model", "reason", "attention_tp"),
    [
        pytest.param(
            DEEPSEEK_V41,
            "DeepSeek-V4.1 text baseline requires attention_dp_size=1, pp_size=1 and cp_size=1",
            {2, 4, 8},
            marks=pytest.mark.model(DEEPSEEK_V41),
            id="deepseek-v41-flash",
        ),
        pytest.param(
            GLM53_FLASH,
            "GLM-5.3-Flash requires TP1/2/4/8 attention with DP=PP=CP=1",
            {2, 4, 8},
            marks=pytest.mark.model(GLM53_FLASH),
            id="glm-53-flash",
        ),
    ],
)
def test_shape_the_model_builder_refuses_is_skipped_not_fatal(caplog, model, reason, attention_tp):
    # A 16-GPU budget enumerates data-parallel shapes and tp=16; the model builder refuses both.
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    cfgs = parallel_configs_for(
        model,
        "gb300",
        gpu_budget=16,
        deployment_mode="agg",
        backend="sglang",
        max_seq_len=4096,
    )
    assert {c.shape.dp for c in cfgs} == {1}
    assert {c.shape.tp for c in cfgs} == attention_tp
    assert reason in caplog.text
    assert "tp=1 dp=2 moe_tp=1 moe_ep=2" in caplog.text
    assert "tp=16 dp=1 moe_tp=1 moe_ep=16" in caplog.text


@pytest.mark.model(DEEPSEEK_V41)
def test_pin_the_model_builder_refuses_keeps_its_own_error():
    # An explicit pin is reported, not skipped.
    pin = ReplicaParallelConfig(ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2), replicas=1)
    with pytest.raises(ValueError, match="DeepSeek-V4.1 text baseline requires attention_dp_size=1") as excinfo:
        parallel_configs_for(
            DEEPSEEK_V41,
            "gb300",
            gpu_budget=4,
            deployment_mode="agg",
            backend="sglang",
            max_seq_len=4096,
            candidate_configs=[pin],
        )
    assert not isinstance(excinfo.value, NoViableParallelConfig)


@pytest.mark.parametrize("refused_first", [True, False])
@pytest.mark.parametrize("refused_role", ["agg", "prefill", "decode"])
def test_refused_pin_raises_even_with_estimable_sibling(monkeypatch, refused_first, refused_role):
    # Exercise real enumeration and refusal classification without a private model config.
    monkeypatch.setattr(
        mh_mod,
        "resolve_model_hardware",
        lambda *args, **kwargs: ModelHardware(
            model_name="model",
            hardware_sku="hardware",
            backend="sglang",
            is_moe=True,
            mla=True,
            enable_wideep=False,
            weight_bytes=1,
            vram_per_gpu=80,
            gpus_per_node=8,
            max_context=4096,
        ),
    )
    cause = NotImplementedError("model requires attention_dp_size=1")
    refusal = ModelBuildRefusal(f"unsupported model/backend/GPU for KV-cache estimation: {cause}")
    estimated = []

    def estimate(model, hardware, backend, *, attention_dp_size, **kwargs):
        if attention_dp_size != 1:
            raise refusal from cause
        estimated.append(attention_dp_size)
        return {"total_kv_size_tokens": 10000}

    monkeypatch.setattr("aisim.sweeper.kv_estimate.estimate_kv_cache", estimate)
    refused = ReplicaParallelConfig(ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2), replicas=1)
    estimable = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), replicas=1)
    if refused_role == "agg":
        bad, good = refused, estimable
    else:
        bad = DisaggParallelConfig(
            prefill=refused if refused_role == "prefill" else estimable,
            decode=refused if refused_role == "decode" else estimable,
        )
        good = DisaggParallelConfig(prefill=estimable, decode=estimable)

    with pytest.raises(ValueError, match="requires attention_dp_size=1") as excinfo:
        parallel_configs_for(
            "model",
            "hardware",
            gpu_budget=8,
            deployment_mode="agg" if refused_role == "agg" else "disagg",
            backend="sglang",
            backend_version="v",
            max_seq_len=4096,
            candidate_configs=[bad, good] if refused_first else [good, bad],
        )
    assert excinfo.value is refusal
    assert excinfo.value.__cause__ is cause
    if not refused_first:
        assert estimated  # A sibling really succeeded before the refusal.


@pytest.mark.parametrize("tp", [0, 1])
def test_explicit_dense_pin_requires_positive_width_with_fixed_kv(monkeypatch, tp):
    monkeypatch.setattr(
        mh_mod,
        "resolve_model_hardware",
        lambda *args, **kwargs: ModelHardware(
            model_name="model",
            hardware_sku="hardware",
            backend="vllm",
            is_moe=False,
            mla=False,
            enable_wideep=False,
            weight_bytes=1,
            vram_per_gpu=80,
            gpus_per_node=8,
            max_context=2048,
        ),
    )
    pin = ReplicaParallelConfig(ParallelShape(tp=tp, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    kwargs = dict(
        gpu_budget=1,
        deployment_mode="agg",
        backend="vllm",
        max_seq_len=1024,
        role_runtime={"agg": (4096, 32, 0.75, 4096)},
        candidate_configs=[pin],
    )
    if tp == 0:
        with pytest.raises(NoViableParallelConfig):
            parallel_configs_for("model", "hardware", **kwargs)
    else:
        assert parallel_configs_for("model", "hardware", **kwargs) == [pin]


def test_pinned_roles_prepare_memory_only_for_authored_shapes(monkeypatch):
    from aisim.sweeper.parallel_enum import ReplicaParallelConfig

    facts = ModelHardware(
        model_name="model",
        hardware_sku="hardware",
        backend="sglang",
        is_moe=False,
        mla=False,
        enable_wideep=False,
        weight_bytes=1,
        vram_per_gpu=80,
        gpus_per_node=8,
        max_context=2048,
    )
    monkeypatch.setattr(mh_mod, "resolve_model_hardware", lambda *a, **k: facts)
    seen = []

    def feasible(shapes, **kwargs):
        seen.extend(shapes)
        return dict.fromkeys(shapes, 4096)

    monkeypatch.setattr(mh_mod, "feasible_shape_tokens", feasible)
    pinned = [
        ReplicaParallelConfig(shape=ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1), replicas=1),
        ReplicaParallelConfig(shape=ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1),
    ]
    assert (
        parallel_configs_for(
            "model",
            "hardware",
            backend="sglang",
            gpu_budget=64,
            deployment_mode="agg",
            candidate_configs=pinned,
            max_seq_len=1024,
        )
        == pinned
    )
    assert seen == [p.shape for p in pinned]


@pytest.mark.parametrize(
    "capacity,lower,upper", [(308, 16, 64), (330, 16, 33), (1, 16, 64), (0, 16, 64), (308, 64, 64)]
)
def test_automatic_page_range_matches_exhaustive_allocations(capacity, lower, upper):
    from aisim.sweeper.model_hw import _block_capacity

    # Enumerate physically allocatable whole-page token counts as an
    # independent oracle for the quotient-interval search.
    expected = max(tokens for size in range(lower, upper + 1) for tokens in range(0, capacity + 1, size))
    assert _block_capacity(capacity, (lower, upper)) == expected
