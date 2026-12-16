# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KV-cache feasibility wrapper around AIC Core's memory estimator."""

import pytest

import aisim.sweeper.kv_estimate as kv_estimate_mod
from aisim.sweeper.kv_estimate import (
    IllegalParallelShape,
    NoPerfDatabase,
    estimate_kv_tokens,
    feasible_shape_tokens,
    memory_fraction_kind,
    resolve_backend_version,
)
from aisim.sweeper.parallel_enum import ParallelShape
from aisim_core.sdk.errors import InvalidEngineConfigurationError, ModelBuildRefusal
from aisim_core.sdk.memory import KVCacheEstimator

_COMMON = {
    "model_name": "m",
    "hardware_sku": "hw",
    "backend": "trtllm",
    "backend_version": "v",
}


def test_memory_fraction_kind():
    assert memory_fraction_kind("trtllm") == "of_free"
    assert memory_fraction_kind("vllm") == "of_total"
    assert memory_fraction_kind("sglang") == "of_total"


def test_estimate_kv_tokens_returns_capacity(monkeypatch):
    monkeypatch.setattr(
        kv_estimate_mod,
        "estimate_kv_cache",
        lambda *args, **kwargs: {"total_kv_size_tokens": 123456},
    )
    sh = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)
    assert estimate_kv_tokens(sh, **_COMMON) == 123456


def test_estimate_kv_tokens_oom_returns_none(monkeypatch):
    def boom(*a, **k):
        raise ValueError("no KV budget: non-KV memory (361903882240 bytes) meets/exceeds the KV-cacheable budget")

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", boom)
    sh = ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2)
    assert estimate_kv_tokens(sh, **_COMMON) is None


def test_estimate_kv_tokens_propagates_other_errors(monkeypatch):
    def boom(*a, **k):
        raise ValueError("incompatible memory fraction")

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", boom)
    sh = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    with pytest.raises(ValueError, match="incompatible") as excinfo:
        estimate_kv_tokens(sh, **_COMMON)
    assert not isinstance(excinfo.value, IllegalParallelShape)


def test_feasible_shape_tokens_propagates_other_errors(monkeypatch):
    def boom(*a, **k):
        raise ValueError("incompatible memory fraction")

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", boom)
    with pytest.raises(ValueError, match="incompatible") as excinfo:
        feasible_shape_tokens([ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)], max_seq_len=1024, **_COMMON)
    assert not isinstance(excinfo.value, IllegalParallelShape)


def test_feasible_shape_tokens_filters_short_and_oom_and_dedups(monkeypatch):
    # token capacity == tp_size * 10000; tp_size==1 OOMs (no KV budget).
    calls = []

    def fake(model_path, system, backend, *, tp_size, **k):
        calls.append(tp_size)
        if tp_size == 1:
            raise ValueError("no KV budget: ...")
        return {"total_kv_size_tokens": tp_size * 10000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", fake)
    big = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)  # 40000 -> feasible
    small = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)  # 20000 -> < max_seq_len -> dropped
    oom = ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2)  # None -> dropped

    feasible = feasible_shape_tokens(
        [big, big, small, oom],  # big repeated -> deduped
        model_name="m",
        hardware_sku="hw",
        backend="trtllm",
        backend_version="v",
        max_seq_len=25000,
    )
    assert set(feasible) == {big}
    assert feasible[big] == 40000
    assert calls == [4, 2, 1]  # one estimate per distinct shape


def _reject_tp16(model_path, system, backend, *, tp_size, **kwargs):
    # Mirrors the memory estimator wrapping the model builder's head-split assertion.
    if tp_size == 16:
        try:
            raise AssertionError("num_heads 40 should be divisible by tp_size 16 ")
        except AssertionError as cause:
            raise ValueError(
                "unsupported model/backend/GPU for KV-cache estimation: "
                f"model={model_path}, backend={backend}, gpu_sku={system}: {cause}"
            ) from cause
    return {"total_kv_size_tokens": tp_size * 10000}


def test_estimate_kv_tokens_flags_tp_that_does_not_split_heads(monkeypatch):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_tp16)
    with pytest.raises(IllegalParallelShape, match=r"^num_heads 40 should be divisible by tp_size 16$"):
        estimate_kv_tokens(ParallelShape(tp=16, dp=1, moe_tp=1, moe_ep=16), **_COMMON)


@pytest.mark.parametrize("pinned", [True, False])
def test_feasible_shape_tokens_skips_and_logs_illegal_tp(monkeypatch, caplog, pinned):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_tp16)
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    tp8 = ParallelShape(tp=8, dp=1, moe_tp=1, moe_ep=8)
    tp16 = ParallelShape(tp=16, dp=1, moe_tp=1, moe_ep=16)
    tp2 = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)  # 20000 tokens, short of 25000

    feasible = feasible_shape_tokens(
        [tp8, tp16, tp2], pinned_shapes={tp8, tp16, tp2} if pinned else (), max_seq_len=25000, **_COMMON
    )

    assert feasible == {tp8: 80000}
    assert (
        "Skipped 1 parallel shape(s) that m cannot be split into (backend=trtllm): "
        "tp=16 dp=1 moe_tp=1 moe_ep=16: num_heads 40 should be divisible by tp_size 16"
    ) in caplog.text
    assert (
        "Excluded 1 parallel shape(s) whose KV cache cannot hold one 25000-token sequence "
        "(context length; backend=trtllm): tp=2 dp=1 moe_tp=1 moe_ep=2"
    ) in caplog.text


def _reject_data_parallel_and_tp16(model_path, system, backend, *, tp_size, attention_dp_size, **kwargs):
    # Mirrors the memory estimator wrapping a model builder that has no contract for a shape.
    if attention_dp_size != 1:
        try:
            raise NotImplementedError("model m requires attention_dp_size=1 ")
        except NotImplementedError as cause:
            raise ModelBuildRefusal(
                "unsupported model/backend/GPU for KV-cache estimation: "
                f"model={model_path}, backend={backend}, gpu_sku={system}: {cause}"
            ) from cause
    return _reject_tp16(model_path, system, backend, tp_size=tp_size, **kwargs)


def test_feasible_shape_tokens_skips_and_logs_shapes_the_model_builder_refuses(monkeypatch, caplog):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_data_parallel_and_tp16)
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    dp2 = ParallelShape(tp=2, dp=2, moe_tp=1, moe_ep=4)
    tp4 = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)

    # The refused shape comes first: one refusal must not end the enumeration.
    feasible = feasible_shape_tokens([dp2, tp4], max_seq_len=25000, **_COMMON)

    assert feasible == {tp4: 40000}
    assert (
        "Skipped 1 parallel shape(s) that m cannot be split into (backend=trtllm): "
        "tp=2 dp=2 moe_tp=1 moe_ep=4: model m requires attention_dp_size=1"
    ) in caplog.text


def test_feasible_shape_tokens_counts_a_shape_without_kv_budget_as_estimated(monkeypatch):
    def fake(model_path, system, backend, *, tp_size, attention_dp_size, **kwargs):
        if attention_dp_size == 1:
            raise ValueError("no KV budget: ...")
        return _reject_data_parallel_and_tp16(
            model_path, system, backend, tp_size=tp_size, attention_dp_size=attention_dp_size, **kwargs
        )

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", fake)
    shapes = [ParallelShape(tp=2, dp=2, moe_tp=1, moe_ep=4), ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)]

    # The model was built for the second shape, so the first refusal is about the shape.
    assert feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON) == {}


@pytest.mark.parametrize("refused_first", [True, False])
@pytest.mark.parametrize("estimable", [None, "capacity", "no-kv-budget"])
def test_quantized_shard_rejection_does_not_count_as_estimated(monkeypatch, caplog, refused_first, estimable):
    # Use the real estimator wrapper to distinguish a failed build from a
    # successfully built memory model with zero KV capacity.
    invalid_config = ValueError("invalid shared expert configuration")
    invalid_shard = ValueError(
        "Invalid quantized MoE configuration: (moe_intermediate_size=1280 / moe_tp_size=4) "
        "% weight_block_size=128 != 0."
    )

    def build(cls, *args, tp_size, **kwargs):
        if tp_size == 1:
            raise invalid_config
        if tp_size == 4:
            raise invalid_shard
        weights = 100_000 if estimable == "no-kv-budget" else 0
        return cls(
            {
                "weights_bytes": weights,
                "activations_bytes": 0,
                "runtime_overhead_bytes": 0,
                "comm_overhead_bytes": 0,
                "non_kv_bytes": weights,
                "kv_size_per_token_bytes": 1,
                "gpu_memory_capacity_bytes": 100_000,
            }
        )

    monkeypatch.setattr(KVCacheEstimator, "from_request", classmethod(build))
    refused = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    shard = ParallelShape(tp=4, dp=1, moe_tp=4, moe_ep=1)
    good = ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1)
    shapes = [refused, shard] if refused_first else [shard, refused]
    if estimable is None:
        with pytest.raises(ModelBuildRefusal, match="invalid shared expert configuration") as error:
            feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)
        assert error.value.__cause__ is invalid_config
        assert "Skipped" not in caplog.text
    else:
        feasible = feasible_shape_tokens([*shapes, good], max_seq_len=1024, **_COMMON)
        assert set(feasible) == ({good} if estimable == "capacity" else set())
        assert "Skipped 2 parallel shape(s)" in caplog.text
        assert str(invalid_shard) in caplog.text


@pytest.mark.parametrize("refused_first", [True, False])
@pytest.mark.parametrize("include_sibling", [True, False])
@pytest.mark.parametrize("pinned", [True, False])
def test_quantized_shard_is_skipped_and_logged_for_pinned_shapes_too(
    monkeypatch, caplog, refused_first, include_sibling, pinned
):
    # A refusal a pinned shape does not propagate: a backend release that
    # cannot split the quantized shard. The shape is skipped with the builder's
    # reason, exactly like an enumerated one, and its sibling is returned.
    invalid_shard = ValueError("Invalid quantized MoE configuration: misaligned expert shard")

    def estimate(*args, moe_tp_size, **kwargs):
        if moe_tp_size == 4:
            try:
                raise invalid_shard
            except ValueError as cause:
                raise ModelBuildRefusal(f"unsupported model/backend/GPU for KV-cache estimation: {cause}") from cause
        return {"total_kv_size_tokens": 40000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", estimate)
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    refused = ParallelShape(tp=8, dp=1, moe_tp=4, moe_ep=2)
    good = ParallelShape(tp=4, dp=1, moe_tp=2, moe_ep=2)
    shapes = ([refused, good] if refused_first else [good, refused]) if include_sibling else [refused]

    feasible = feasible_shape_tokens(
        shapes, pinned_shapes={refused, good} if pinned else (), max_seq_len=1024, **_COMMON
    )

    assert feasible == ({good: 40000} if include_sibling else {})
    assert "Skipped 1 parallel shape(s)" in caplog.text
    assert "tp=8 dp=1 moe_tp=4 moe_ep=2: Invalid quantized MoE configuration: misaligned expert shard" in caplog.text


@pytest.mark.parametrize("refused_first", [True, False])
@pytest.mark.parametrize("pin_refused", [True, False])
def test_feasible_shape_tokens_preserves_pin_identity(monkeypatch, caplog, refused_first, pin_refused):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_data_parallel_and_tp16)
    refused = ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2)
    estimable = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)
    shapes = [refused, estimable] if refused_first else [estimable, refused]
    # A successful pin must not authorize skipping another refused pin. Conversely,
    # a pin elsewhere in the enumeration must not prevent skipping an automatic shape.
    pinned = {refused, estimable} if pin_refused else {estimable}
    if pin_refused:
        with pytest.raises(
            ValueError,
            match=r"^unsupported model/backend/GPU for KV-cache estimation: .*: model m requires attention_dp_size=1 $",
        ) as excinfo:
            feasible_shape_tokens(shapes, pinned_shapes=pinned, max_seq_len=1024, **_COMMON)
        assert isinstance(excinfo.value.__cause__, NotImplementedError)
        assert "Skipped" not in caplog.text
    else:
        assert feasible_shape_tokens(shapes, pinned_shapes=pinned, max_seq_len=1024, **_COMMON) == {estimable: 40000}


@pytest.mark.parametrize("sibling_tokens", [None, 512, 40000])
def test_cached_estimates_reapply_each_groups_refusal_policy(monkeypatch, sibling_tokens):
    refused = ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2)
    estimable = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)
    cause = NotImplementedError("model requires attention_dp_size=1")
    calls = []

    def estimate(shape, **kwargs):
        calls.append(shape)
        if shape == refused:
            raise ModelBuildRefusal(str(cause)) from cause
        return sibling_tokens

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_tokens", estimate)
    cache = {}
    expected = {estimable: sibling_tokens} if sibling_tokens is not None and sibling_tokens > 1024 else {}
    assert feasible_shape_tokens([refused, estimable], shape_estimates=cache, max_seq_len=1024, **_COMMON) == expected
    # A cached successful sibling outside this group cannot hide all-refused
    # automatic shapes; an authored refusal must also propagate on reuse.
    with pytest.raises(ModelBuildRefusal) as automatic:
        feasible_shape_tokens([refused], shape_estimates=cache, max_seq_len=1024, **_COMMON)
    with pytest.raises(ModelBuildRefusal) as authored:
        feasible_shape_tokens(
            [estimable, refused], pinned_shapes={refused}, shape_estimates=cache, max_seq_len=1024, **_COMMON
        )
    assert automatic.value is authored.value
    assert authored.value.__cause__ is cause
    assert calls == [refused, estimable]


@pytest.mark.parametrize(
    "shapes",
    [
        [ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2), ParallelShape(tp=2, dp=2, moe_tp=1, moe_ep=4)],
        # A tensor-parallel size the model cannot be split into does not show that it can be built.
        [ParallelShape(tp=16, dp=1, moe_tp=1, moe_ep=16), ParallelShape(tp=2, dp=2, moe_tp=1, moe_ep=4)],
    ],
    ids=["every-shape-refused", "refused-and-illegal-tp"],
)
def test_feasible_shape_tokens_raises_the_refusal_when_no_shape_can_be_estimated(monkeypatch, caplog, shapes):
    refusals = []

    def estimate(*args, **kwargs):
        try:
            return _reject_data_parallel_and_tp16(*args, **kwargs)
        except ModelBuildRefusal as exc:
            refusals.append(exc)
            raise

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", estimate)
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")

    with pytest.raises(
        ValueError,
        match=r"^unsupported model/backend/GPU for KV-cache estimation: .*: model m requires attention_dp_size=1 $",
    ) as excinfo:
        feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)

    assert excinfo.value is refusals[0]
    assert not isinstance(excinfo.value, IllegalParallelShape)
    assert isinstance(excinfo.value.__cause__, NotImplementedError)
    assert "Skipped" not in caplog.text


def test_feasible_shape_tokens_propagates_other_errors_after_an_estimated_shape(monkeypatch):
    def fake(model_path, system, backend, *, tp_size, **kwargs):
        if tp_size == 2:
            raise ValueError("incompatible memory fraction")
        return {"total_kv_size_tokens": tp_size * 10000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", fake)
    shapes = [ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)]

    with pytest.raises(ValueError, match="incompatible") as excinfo:
        feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)
    assert not isinstance(excinfo.value, IllegalParallelShape)


@pytest.mark.parametrize("failure_first", [True, False])
@pytest.mark.parametrize(
    "error_type",
    [
        KeyError,
        TypeError,
        RuntimeError,
        AssertionError,
        InvalidEngineConfigurationError,
        ValueError,
        NotImplementedError,
    ],
)
def test_feasible_shape_tokens_classifies_native_build_errors(monkeypatch, caplog, failure_first, error_type):
    # Exercise the real estimator's broad ValueError wrapper, not a hand-built
    # approximation of it. Plain builder validation/capability rejections are
    # distinct from unexpected faults and specialized caller-control errors.
    cause = error_type("native build failed")
    calls = []

    def build(cls, *args, tp_size, **kwargs):
        calls.append(tp_size)
        if tp_size == 2:
            raise cause
        # Synthetic memory with ample capacity; no prediction value is asserted.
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
    failed = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)
    estimable = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)
    shapes = [failed, estimable] if failure_first else [estimable, failed]

    if error_type in (ValueError, NotImplementedError):
        assert set(feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)) == {estimable}
        assert "Skipped 1 parallel shape(s)" in caplog.text
        assert calls == [shape.tp for shape in shapes]
    else:
        with pytest.raises(ValueError, match="^unsupported model/backend/GPU for KV-cache estimation:") as excinfo:
            feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)
        assert excinfo.value.__cause__ is cause
        assert calls == ([2] if failure_first else [4, 2])
        assert "Skipped" not in caplog.text


def test_feasible_shape_tokens_does_not_trust_a_refusal_prefix(monkeypatch):
    cause = NotImplementedError("unsupported shape")
    wrapper = ValueError(f"unsupported model/backend/GPU for KV-cache estimation: {cause}")

    def estimate(*args, tp_size, **kwargs):
        if tp_size == 2:
            raise wrapper from cause
        return {"total_kv_size_tokens": 10000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", estimate)
    shapes = [ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)]
    with pytest.raises(ValueError) as excinfo:
        feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)
    assert excinfo.value is wrapper
    assert excinfo.value.__cause__ is cause


def test_feasible_shape_tokens_resolves_version_when_missing(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.kv_estimate.get_latest_database_version",
        lambda *a, **k: None,
    )
    with pytest.raises(NoPerfDatabase):
        feasible_shape_tokens(
            [ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1)],
            model_name="m",
            hardware_sku="nosuch_sku",
            backend="trtllm",
            max_seq_len=8192,
        )


def test_resolve_backend_version_missing(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.kv_estimate.get_latest_database_version",
        lambda *a, **k: None,
    )
    with pytest.raises(NoPerfDatabase):
        resolve_backend_version("nosuch_sku", "trtllm")


# --- integration: real AIC Core estimate ---


@pytest.mark.model("Qwen/Qwen3-32B")
def test_real_estimate_dense_qwen_feasible():
    ver = resolve_backend_version("h200_sxm", "trtllm")
    sh = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1)  # dense Qwen3-32B
    tokens = estimate_kv_tokens(
        sh,
        model_name="Qwen/Qwen3-32B",
        hardware_sku="h200_sxm",
        backend="trtllm",
        backend_version=ver,
    )
    assert tokens is not None and tokens > 0


@pytest.mark.model("deepseek-ai/DeepSeek-V3")
def test_real_estimate_deepseek_two_gpus_oom():
    ver = resolve_backend_version("gb200", "trtllm")
    sh = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)  # MoE TEP at 2 GPUs
    tokens = estimate_kv_tokens(
        sh,
        model_name="deepseek-ai/DeepSeek-V3",
        hardware_sku="gb200",
        backend="trtllm",
        backend_version=ver,
    )
    assert tokens is None  # 2 GPUs cannot hold DeepSeek-V3 -> no KV budget
