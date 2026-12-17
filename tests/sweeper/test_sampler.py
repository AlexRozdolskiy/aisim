# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vizier-backed sampler using the pinned Vizier/JAX stack."""

import json
import math
import os
import sys
import uuid
from dataclasses import replace

import pytest

from aisim.sweeper.parallel_enum import (
    DisaggParallelConfig,
    ParallelShape,
    ReplicaParallelConfig,
)
from aisim.sweeper.parallel_projection import (
    AGG_ATTENTION_MODE,
    AGG_FFN_MODE,
    AGG_GPUS_PER_ENGINE,
    USED_GPU_RATIO,
)
from aisim.sweeper.sampler import (
    InvalidSuggestionError,
    SeededBayesianBranchSampler,
    SmallestFirstBranchSampler,
    Suggestion,
    _add_integer_parameters,
    _decoder_for,
    _index_decoder,
    _vizier_algorithm,
    canonical_json,
    make_branch_sampler,
)
from aisim.sweeper.search_space import BranchSpace, ConditionalDimensionSpace, _union_scheduler_ranges

pytestmark = [
    pytest.mark.timeout(300),
    pytest.mark.filterwarnings(r"ignore::DeprecationWarning:(jax|jaxlib|equinox|jaxopt)(\..*)?"),
    pytest.mark.filterwarnings("ignore:.*JAXopt is no longer maintained.*"),
    # google-vizier 0.1.21 still uses RandomState.random_integers internally.
    pytest.mark.filterwarnings("ignore:This function is deprecated.*call randint.*:DeprecationWarning"),
]


def test_vizier_algorithm_defaults_and_preserves_legacy_override(monkeypatch):
    monkeypatch.delenv("AISIMULATE_SWEEPER_VIZIER_ALGO", raising=False)
    monkeypatch.delenv("SPICA_VIZIER_ALGO", raising=False)
    assert _vizier_algorithm() == "DEFAULT"

    monkeypatch.setenv("SPICA_VIZIER_ALGO", "RANDOM_SEARCH")
    assert _vizier_algorithm() == "RANDOM_SEARCH"


def test_vizier_algorithm_prefers_sweeper_override(monkeypatch):
    monkeypatch.setenv("SPICA_VIZIER_ALGO", "LEGACY")
    monkeypatch.setenv("AISIMULATE_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    assert _vizier_algorithm() == "RANDOM_SEARCH"


def test_decoder_for_categorical_strings_returns_str():
    decode = _decoder_for(["round_robin", "kv_router"])
    assert decode("kv_router") == "kv_router"
    assert isinstance(decode("kv_router"), str)


def test_decoder_for_discrete_int_rounds_to_native_int():
    decode = _decoder_for([256, 512, 1024])
    # Vizier stores discrete params as floats; decode must round back to int.
    assert decode("512.0") == 512
    assert decode(512.0) == 512
    assert isinstance(decode("512.0"), int)


def test_decoder_for_discrete_float_returns_native_float():
    decode = _decoder_for([0.0, 0.5, 1.0])
    result = decode("0.5")
    assert result == 0.5
    assert isinstance(result, float)


def test_index_decoder_maps_index_back_to_entry():
    raw = {"enable_throughput_scaling": True}
    decode = _index_decoder(["disabled", raw])
    assert decode("0.0") == "disabled"
    assert decode("1") == raw  # exact entry, including the dict


def _branch() -> BranchSpace:
    configs = tuple(ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), replicas=r) for r in (1, 2, 4))
    return BranchSpace(
        deployment_mode="agg",
        parallel_configs=configs,
        supported_backends={c: frozenset({"trtllm"}) for c in configs},
        knob_choices={
            "backend": ["trtllm"],  # single choice -> constant
            "adapter::example::mode": ["static"],  # constant adapter parameter
            "adapter::example::policy": ["disabled", "dynamic"],  # categorical
            "adapter::example::sampling": ["default", "large"],
            "adapter::example::sensitivity": ["default"],  # single choice
            "agg_max_num_batched_tokens": [8192, 16384],  # discrete int
            "agg_max_num_seqs": [256, 512, 1024],  # discrete int
            "adapter::example::weight": [
                0.0,
                0.5,
                1.0,
            ],  # discrete float
        },
    )


@pytest.mark.parametrize("missing", ["jax", "vizier"])
@pytest.mark.parametrize("algorithm", [None, "bayesian"])
def test_vizier_samplers_explain_missing_search_extra(monkeypatch, missing, algorithm):
    monkeypatch.setitem(sys.modules, missing, None)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    with pytest.raises(ImportError, match=r"pip install 'aisim\[search\]'"):
        make_branch_sampler(_branch(), study_id="missing-extra", algorithm=algorithm)
    assert "JAX_PLATFORMS" not in os.environ


def test_local_samplers_work_without_search_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "jax", None)
    monkeypatch.setitem(sys.modules, "vizier", None)
    random = make_branch_sampler(_branch(), study_id="random", algorithm="random")
    assert len(random.suggest(1)) == 1
    finite = make_branch_sampler(_branch(), study_id="finite", algorithm="bayesian", first_batch_size=1024)
    assert len(finite.suggest(1)) == 1


@pytest.mark.parametrize(
    ("top", "measured", "exact"),
    [(65, 128, True), (66, 65_536, True), (128, 1024, False), (100_000_000, 1_000_000_000, False)],
)
def test_sparse_log_scheduler_domains_preserve_budgets_and_scale(top, measured, exact):
    from vizier import pyvizier as vz

    name = "agg_max_num_batched_tokens"
    bounds = _union_scheduler_ranges([range(64, top + 1), range(measured, measured + 1)])
    branch = replace(
        _branch(),
        knob_choices={"backend": ["trtllm"]},
        integer_ranges={name: bounds},
        log_integer_ranges=frozenset({name}),
    )
    random = make_branch_sampler(branch, study_id="sparse", algorithm="random", seed=42)
    suggestions = [row.selection[name] for row in random.suggest(24)]
    assert all(64 <= value <= top or value == measured for value in suggestions)

    # The embedded and seeded Vizier samplers register their dimensions through the same function.
    space = vz.SearchSpace()
    decoders = {}
    _add_integer_parameters(space.root, vz, branch, decoders)
    parameter = space.get(name)
    if exact:
        assert parameter.scale_type == vz.ScaleType.LOG
        assert parameter.type == vz.ParameterType.DISCRETE
        expected = [*range(64, top + 1), measured]
        assert parameter.feasible_values == expected
        assert [decoders[name](value) for value in parameter.feasible_values] == expected
        if top == 65:
            assert set(suggestions) == {64, 65, 128}
    else:
        # Vizier enumerates the entire physical span for INTEGER parameters in its converters.
        assert parameter.type == vz.ParameterType.DOUBLE
        assert parameter.bounds == (0.0, 1.0)
        assert decoders[name](0.0) == 64
        assert decoders[name](1.0) == measured
        samples = [decoders[name](i / 1000) for i in range(1001)]
        assert samples == sorted(samples)
        assert all(64 <= n <= top or n == measured for n in samples)
        assert len([n for n in samples if n in (top, measured)]) < 25
    assert _union_scheduler_ranges([range(64, 100), range(64, 128)]) == (64, 127)


@pytest.mark.parametrize("algorithm", [None, "bayesian"], ids=["embedded", "seeded"])
@pytest.mark.parametrize(
    ("top", "measured", "single_group"),
    [
        (66, 65_536, False),
        (128, 256, False),
        (100_000, 100_000, False),
        (66, 65_536, True),
        (128, 256, True),
    ],
)
def test_vizier_samples_disjoint_ranges_without_enumerating_gaps(monkeypatch, algorithm, top, measured, single_group):
    from vizier import pyvizier as vz

    name = "agg_max_num_batched_tokens"
    bounds = _union_scheduler_ranges(
        [range(64, measured + 1)] if single_group else [range(64, top + 1), range(measured, measured + 1)]
    )
    branch = replace(
        _branch(),
        knob_choices={"backend": ["trtllm"]},
        integer_ranges={name: bounds},
        log_integer_ranges=frozenset({name}),
    )
    get_values = vz.ParameterConfig.feasible_values.fget

    def bounded_values(parameter):
        if parameter.name == name and parameter.type == vz.ParameterType.INTEGER:
            raise AssertionError(f"Vizier tried to enumerate the full scheduler range {parameter.bounds}")
        return get_values(parameter)

    monkeypatch.setattr(vz.ParameterConfig, "feasible_values", property(bounded_values))
    monkeypatch.setenv("AISIM_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    sampler = make_branch_sampler(branch, study_id=f"sparse_{uuid.uuid4().hex}", algorithm=algorithm, seed=42)
    (suggestion,) = sampler.suggest(1)
    value = suggestion.selection[name]
    assert isinstance(value, int) and (
        64 <= value <= measured if single_group else 64 <= value <= top or value == measured
    )


def test_seeded_bayesian_uses_float64_from_an_fp32_runtime() -> None:
    import jax
    import numpy as np

    previous = jax.config.x64_enabled
    try:
        jax.config.update("jax_enable_x64", False)
        sampler = SeededBayesianBranchSampler(_branch(), objectives=None, seed=13)
        suggestions = sampler.suggest(2)
        features = sampler._designer._converter.to_features([suggestion.handle for suggestion in suggestions])
        assert features.continuous.padded_array.dtype == np.dtype("float64")
        assert np.isfinite(features.continuous.padded_array).all()
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("multi_objective", [False, True])
def test_seeded_bayesian_fits_and_suggests_after_observation(multi_objective: bool) -> None:
    """Exercise GP fitting and scalarization beyond the initial seed proposal."""
    branch = _branch()
    branch = BranchSpace(
        deployment_mode=branch.deployment_mode,
        parallel_configs=(branch.parallel_configs[0],),
        supported_backends=branch.supported_backends,
        knob_choices={"backend": ["trtllm"]},
        float_ranges={"kv_load_ratio": (0.0, 1.0)},
    )
    objectives = [("throughput", True), ("latency", False)] if multi_objective else None
    sampler = SeededBayesianBranchSampler(branch, objectives=objectives, seed=13)
    for _ in range(3):
        suggestion = sampler.suggest(1)[0]
        ratio = suggestion.selection["kv_load_ratio"]
        assert 0.0 <= ratio <= 1.0
        assert suggestion.parallel_config == branch.parallel_configs[0]
        metrics = {"throughput": 1.0 + ratio, "latency": 1.0 + ratio**2} if multi_objective else {"objective": ratio}
        sampler.observe(suggestion, metrics)
        assert not sampler._active


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("agg_max_num_batched_tokens", None),  # Original missing-knob failure.
        (USED_GPU_RATIO, None),  # Projection must not silently supply a default.
        ("agg_max_num_batched_tokens", float("nan")),
        (USED_GPU_RATIO, float("inf")),
    ],
)
def test_seeded_bayesian_rejects_invalid_batch_before_registering_trials(monkeypatch, parameter, value) -> None:
    from vizier import pyvizier as vz

    sampler = SeededBayesianBranchSampler(_branch(), objectives=None, seed=13)
    valid = sampler._designer.suggest(1)[0]
    params = valid.parameters.as_dict()
    if value is None:
        del params[parameter]
    else:
        params[parameter] = value
    invalid = vz.TrialSuggestion(parameters=params)
    monkeypatch.setattr(sampler._designer, "suggest", lambda count: [valid, invalid])

    with pytest.raises(InvalidSuggestionError, match=parameter):
        sampler.suggest(2)
    assert sampler._active == {}


@pytest.mark.parametrize("top", [95, 100_000_000])
def test_scoped_scheduler_arms_preserve_finite_trials_and_compact_bounds(top):
    from aisim.sweeper.sampler import _expand_conditional_arms

    base = _branch()
    varying, fixed = base.parallel_configs[:2]
    name = "agg_max_num_batched_tokens"
    domain, point = range(64, top + 1), range(10**9, 10**9 + 1)
    branch = replace(
        base,
        parallel_configs=(varying, fixed),
        knob_choices={"backend": ["trtllm"]},
        integer_ranges={name: _union_scheduler_ranges([domain, point])},
        log_integer_ranges=frozenset({name}),
        scheduler_domains=(((varying,), {name: domain}), ((fixed,), {name: point})),
    )
    if top > 100:
        from vizier import pyvizier as vz

        arm = _expand_conditional_arms(branch)[0][1]
        assert arm.integer_ranges[name] == (64, top)
        space, decoders = vz.SearchSpace(), {}
        _add_integer_parameters(space.root, vz, arm, decoders)
        assert space.parameters[0].type == vz.ParameterType.DOUBLE
        assert [decoders[name](n) for n in (0.0, 1.0)] == [64, top]
    else:
        sampler = make_branch_sampler(branch, study_id=f"pinned_{uuid.uuid4().hex}", algorithm="bayesian", seed=17)
        first = sampler.suggest(4)
        pinned = [s for s in first if s.parallel_config == fixed]
        assert len(first) == 4 and len(pinned) == 1
        assert all(s.parallel_config == varying for s in sampler.suggest(2))
        sampler.observe(pinned[0], {"objective": 1.0})
        assert pinned[0].handle.inner_suggestion.handle.final_measurement.metrics["objective"].value == 1.0


def test_single_topology_scheduler_arm_survives_an_independent_projection_miss(monkeypatch):
    from vizier import pyvizier as vz

    prefill = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=4, moe_ep=1), replicas=1)
    decode = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    legal = DisaggParallelConfig(prefill=prefill, decode=decode)
    branch = BranchSpace(
        deployment_mode="disagg",
        parallel_configs=(legal,),
        supported_backends={legal: frozenset({"vllm"})},
        knob_choices={"backend": ["vllm"]},
        parallel_independent_choices={
            "prefill_tp": (2, 4),
            "prefill_pp": (1,),
            "prefill_attention_dp": (1,),
            "prefill_moe_tp": (4,),
            "prefill_moe_ep": (1,),
            "prefill_replicas": (1,),
        },
        parallel_custom_choices={"decode": (decode,)},
        scheduler_domains=(((legal,), {}),),
    )
    sampler = make_branch_sampler(branch, study_id="projected-single-topology", algorithm="bayesian", seed=11)
    designer = sampler._samplers[0]._designer
    template = designer.suggest(1)[0].parameters.as_dict()
    proposals = iter((2, 4))
    monkeypatch.setattr(
        designer,
        "suggest",
        lambda count: [
            vz.TrialSuggestion(parameters={**template, "prefill_tp": next(proposals)}) for _ in range(count)
        ],
    )
    (miss,) = sampler.suggest(1)
    assert miss.infeasible_reason
    sampler.observe_infeasible(miss, miss.infeasible_reason)
    assert not sampler.exhausted
    (hit,) = sampler.suggest(1)
    assert hit.infeasible_reason is None and hit.parallel_config == legal
    sampler.observe(hit, {"objective": 1.0})


@pytest.mark.parametrize("log_range", [False, True])
def test_conditional_scheduler_arm_survives_independent_projection_rejection(monkeypatch, log_range):
    from vizier import pyvizier as vz

    from aisim.sweeper.sampler import ConditionalBranchSampler
    from aisim.sweeper.search_space import _parallel_leaf_values

    prefill = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    decode = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    legal = DisaggParallelConfig(prefill=prefill, decode=decode)
    independent = {
        name: (value,) for name, value in _parallel_leaf_values(legal).items() if name.startswith("prefill_")
    }
    independent["prefill_tp"] = (2, 4)
    branch = BranchSpace(
        deployment_mode="disagg",
        parallel_configs=(legal,),
        supported_backends={legal: frozenset({"vllm"})},
        knob_choices={"backend": ["vllm"]},
        parallel_custom_choices={"decode": (decode,)},
        parallel_independent_choices=independent,
        parallel_independent_log_ranges={"prefill_tp": (2, 4)} if log_range else {},
        scheduler_domains=(((legal,), {"prefill_max_num_batched_tokens": range(128, 129)}),),
    )

    def factory(arm, _study_id, seed):
        inner = SeededBayesianBranchSampler(arm, objectives=None, seed=seed)
        # Exercise the real hybrid projector with a rejected TP2 proposal, then
        # the arm's sole legal TP4 topology, independent of optimizer randomness.
        proposals = iter([vz.TrialSuggestion(parameters={"prefill_tp": tp}) for tp in (2, 4)])
        monkeypatch.setattr(inner._designer, "suggest", lambda count: [next(proposals) for _ in range(count)])
        return inner

    sampler = ConditionalBranchSampler(branch, sampler_factory=factory, study_id="scoped-independent", seed=17)
    (miss,) = sampler.suggest(1)
    assert "infeasible" in miss.infeasible_reason
    sampler.observe_infeasible(miss, miss.infeasible_reason)
    assert not sampler.exhausted
    (valid,) = sampler.suggest(1)
    assert valid.infeasible_reason is None
    assert valid.parallel_config == legal
    assert valid.selection["prefill_max_num_batched_tokens"] == 128
    assert valid.projection.requested_features["prefill_tp"] == 4
    sampler.observe(valid, {"objective": 1.0})


def _conditional_branch() -> BranchSpace:
    parallel = ReplicaParallelConfig(
        ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1),
        replicas=1,
    )
    return BranchSpace(
        deployment_mode="agg",
        parallel_configs=(parallel,),
        supported_backends={parallel: frozenset({"vllm"})},
        knob_choices={
            "backend": ["vllm"],
            "adapter::router::mode": ["round_robin", "kv_router"],
        },
        conditional_dimensions=(
            ConditionalDimensionSpace(
                selector="adapter::router::mode",
                values=("kv_router",),
                knob_choices={"adapter::router::load_model": ["none", "aic"]},
                float_ranges={
                    "adapter::router::kv_weight": (0.01, 10.0),
                    "adapter::router::queue_weight": (0.0, 1.0),
                },
                log_float_ranges=frozenset({"adapter::router::kv_weight"}),
            ),
        ),
    )


def _assert_conditional_suggestions(suggestions: list[Suggestion]) -> None:
    modes = {suggestion.selection["adapter::router::mode"] for suggestion in suggestions}
    assert modes == {"round_robin", "kv_router"}
    for suggestion in suggestions:
        selection = suggestion.selection
        if selection["adapter::router::mode"] == "round_robin":
            assert "adapter::router::load_model" not in selection
            assert "adapter::router::kv_weight" not in selection
            assert "adapter::router::queue_weight" not in selection
        else:
            assert selection["adapter::router::load_model"] in {"none", "aic"}
            assert 0.01 <= selection["adapter::router::kv_weight"] <= 10.0
            assert 0.0 <= selection["adapter::router::queue_weight"] <= 1.0


def test_random_sampler_only_samples_active_conditional_children() -> None:
    sampler = make_branch_sampler(
        _conditional_branch(),
        study_id="test_conditional_random",
        algorithm="random",
        seed=17,
    )
    suggestions = sampler.suggest(8)
    _assert_conditional_suggestions(suggestions)
    sampler.observe(suggestions[0], {"objective": 1.0})
    sampler.observe_infeasible(suggestions[1], "test")


def test_random_rejects_empty_legal_domain_before_sampling() -> None:
    prefill = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    decode = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    legal = DisaggParallelConfig(prefill=prefill, decode=decode)
    branch = BranchSpace(
        deployment_mode="disagg",
        parallel_configs=(legal,),
        supported_backends={legal: frozenset({"vllm"})},
        knob_choices={"backend": ["vllm"]},
        parallel_custom_choices={"prefill": (prefill,)},
        parallel_independent_choices={
            "decode_replicas": (2,),
            "decode_tp": (1,),
            "decode_pp": (1,),
            "decode_attention_dp": (1,),
            "decode_moe_tp": (1,),
            "decode_moe_ep": (1,),
        },
    )

    with pytest.raises(ValueError, match="no feasible configuration"):
        make_branch_sampler(branch, study_id="infeasible-independent", algorithm="random", seed=1)


def test_vizier_sampler_only_decodes_active_conditional_children(monkeypatch) -> None:
    monkeypatch.setenv("AISIMULATE_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    sampler = make_branch_sampler(
        _conditional_branch(),
        study_id=f"test_conditional_vizier_{uuid.uuid4().hex}",
    )
    suggestions = sampler.suggest(8)
    _assert_conditional_suggestions(suggestions)
    sampler.observe(suggestions[0], {"objective": 1.0})
    sampler.observe_infeasible(suggestions[1], "test")


def test_seeded_bayesian_sampler_only_decodes_active_conditional_children() -> None:
    sampler = make_branch_sampler(
        _conditional_branch(),
        study_id="test_conditional_seeded_bayesian",
        algorithm="bayesian",
        seed=17,
    )
    suggestions = sampler.suggest(8)
    _assert_conditional_suggestions(suggestions)
    sampler.observe(suggestions[0], {"objective": 1.0})
    sampler.observe_infeasible(suggestions[1], "test")


def test_suggest_produces_valid_selections():
    branch = _branch()
    sampler = make_branch_sampler(branch, study_id="test_valid")
    suggestions = sampler.suggest(count=4)
    assert len(suggestions) == 4
    for s in suggestions:
        assert isinstance(s, Suggestion)
        # constants injected; branch identity present
        assert s.selection["deployment_mode"] == "agg" and s.selection["backend"] == "trtllm"
        assert s.selection["adapter::example::mode"] == "static"
        assert s.selection["adapter::example::sensitivity"] == "default"
        # searched knobs land within their choice sets, native types preserved
        assert s.selection["adapter::example::policy"] in {"disabled", "dynamic"}
        assert s.selection["agg_max_num_seqs"] in {256, 512, 1024}
        assert isinstance(s.selection["agg_max_num_seqs"], int)
        assert s.selection["adapter::example::weight"] in {0.0, 0.5, 1.0}
        # the chosen parallel config is one of the branch's
        assert s.parallel_config in branch.parallel_configs


def test_adapter_dict_choice_decodes_via_index():
    # An adapter parameter may mix a preset id and a structured choice; the sampler
    # categorizes over the index and decodes back to the exact entry.
    raw = {
        "enable_throughput_scaling": True,
        "enable_load_scaling": False,
        "throughput_adjustment_interval_seconds": 240,
        "load_adjustment_interval_seconds": 5,
    }
    pc = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), replicas=1)
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=(pc,),
        supported_backends={pc: frozenset({"trtllm"})},
        knob_choices={
            "backend": ["trtllm"],
            "adapter::example::policy": [
                "disabled",
                raw,
            ],  # str | dict -> index categorical
        },
    )
    sampler = make_branch_sampler(branch, study_id="test_dict_index")
    seen = [s.selection["adapter::example::policy"] for s in sampler.suggest(count=5)]
    assert seen, "expected suggestions"
    # every decoded entry is exactly one of the two originals (native type preserved)
    for entry in seen:
        assert entry == "disabled" or entry == raw
        assert isinstance(entry, (str, dict))


def test_arbitrary_json_choices_decode_via_index(monkeypatch):
    monkeypatch.setenv("AISIMULATE_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    choices = [True, None, ["nested"], {"mode": "structured"}, "literal", 1.5]
    pc = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), replicas=1)
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=(pc,),
        supported_backends={pc: frozenset({"vllm"})},
        knob_choices={
            "backend": ["vllm"],
            "adapter::example::json_choice": choices,
        },
    )

    sampler = make_branch_sampler(branch, study_id="test_json_choice_index")
    suggestions = sampler.suggest(count=12)

    assert suggestions
    for suggestion in suggestions:
        selected = suggestion.selection["adapter::example::json_choice"]
        assert any(type(selected) is type(choice) and selected == choice for choice in choices)


def test_parallel_suggestions_project_to_valid_configs(monkeypatch):
    monkeypatch.setenv("AISIMULATE_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    branch = _branch()
    sampler = make_branch_sampler(branch, study_id="test_structured_parallel")

    suggestions = sampler.suggest(count=4)

    assert suggestions
    for suggestion in suggestions:
        assert USED_GPU_RATIO in suggestion.handle.parameters
        assert suggestion.projection is not None
        assert suggestion.parallel_config in branch.parallel_configs
        assert suggestion.selection["backend"] in branch.supported_backends[suggestion.parallel_config]


def test_parallel_search_exposes_ordered_size_and_mode_dimensions(monkeypatch):
    monkeypatch.setenv("AISIMULATE_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    tep4 = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), replicas=4)
    dtp8 = ReplicaParallelConfig(ParallelShape(tp=1, dp=8, moe_tp=8, moe_ep=1), replicas=2)
    configs = (tep4, dtp8)
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=configs,
        supported_backends={config: frozenset({"vllm"}) for config in configs},
        knob_choices={"backend": ["vllm"]},
        gpu_budget=32,
    )
    sampler = make_branch_sampler(branch, study_id="test_structured_dimensions")

    suggestions = sampler.suggest(count=6)

    assert suggestions
    for suggestion in suggestions:
        params = suggestion.handle.parameters
        assert params[AGG_GPUS_PER_ENGINE] in (4, 8)
        assert params[AGG_ATTENTION_MODE] in ("tp", "dp")
        assert params[AGG_FFN_MODE] in ("tp", "ep")
        assert suggestion.parallel_config in configs


def test_single_parallel_config_is_pinned(monkeypatch):
    monkeypatch.setenv("AISIMULATE_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    pinned = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), replicas=8)
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=(pinned,),
        supported_backends={pinned: frozenset({"vllm"})},
        knob_choices={"backend": ["vllm"], "agg_max_num_seqs": [256, 512]},
        gpu_budget=32,
    )
    sampler = make_branch_sampler(branch, study_id="test_structured_pin")

    suggestions = sampler.suggest(count=3)

    assert suggestions
    assert all(suggestion.parallel_config == pinned for suggestion in suggestions)
    assert all(suggestion.projection is None for suggestion in suggestions)
    assert all(USED_GPU_RATIO not in suggestion.handle.parameters for suggestion in suggestions)


def test_fully_pinned_study_uses_only_internal_constant(monkeypatch):
    monkeypatch.setenv("AISIMULATE_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    pinned = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), replicas=8)
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=(pinned,),
        supported_backends={pinned: frozenset({"vllm"})},
        knob_choices={"backend": ["vllm"]},
        gpu_budget=32,
    )
    sampler = make_branch_sampler(branch, study_id="test_structured_fully_pinned")

    suggestion = sampler.suggest(count=1)[0]

    assert suggestion.parallel_config == pinned
    assert suggestion.projection is None
    assert dict(suggestion.handle.parameters) == {"_sweeper_constant": "0"}


def test_projection_is_written_to_trial_metadata(monkeypatch):
    monkeypatch.setenv("AISIMULATE_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    sampler = make_branch_sampler(_branch(), study_id="test_structured_metadata")
    suggestion = sampler.suggest(count=1)[0]

    sampler.observe(suggestion, {"objective": 1.0})

    metadata = suggestion.handle.materialize().metadata
    projection = json.loads(metadata["sweeper_projection"])
    assert projection["actual_parallel_config"]
    assert projection["requested_features"]
    assert projection["actual_features"]


def test_suggest_observe_round_trips():
    # Verify the ask/tell round-trip feeds back without error and the study
    # tracks the best observed score. (Convergence quality isn't asserted —
    # Vizier GP-bandit is slow, ~seconds per suggest, so keep trial counts low.)
    branch = _branch()
    sampler = make_branch_sampler(branch, study_id=f"test_round_trip_{uuid.uuid4().hex}")
    scores = []
    for _ in range(2):
        for s in sampler.suggest(count=2):
            score = float(s.selection["agg_max_num_seqs"])
            scores.append(score)
            sampler.observe(s, {"objective": score})
    assert len(scores) == 4
    best = next(iter(sampler._study.optimal_trials())).materialize()
    assert best.final_measurement.metrics["objective"].value == max(scores)


def _branch_with_kv_load() -> BranchSpace:
    b = _branch()
    return BranchSpace(
        deployment_mode=b.deployment_mode,
        parallel_configs=b.parallel_configs,
        supported_backends=b.supported_backends,
        knob_choices=b.knob_choices,
        float_ranges={"kv_load_ratio": (0.0, 1.0)},
    )


def test_pareto_study_sweeps_kv_load_and_returns_front(monkeypatch):
    # A multi-objective study: a continuous KV-load ratio + two maximized metrics.
    # Verifies the >=2-metric study builds, observe carries both, and optimal_trials() returns
    # a non-empty Pareto set whose trials carry both objectives.
    monkeypatch.setenv("AISIMULATE_SWEEPER_VIZIER_ALGO", "RANDOM_SEARCH")
    branch = _branch_with_kv_load()
    sampler = make_branch_sampler(
        branch,
        study_id=f"test_pareto_kv_load_{uuid.uuid4().hex}",
        objectives=[("throughput_per_gpu", True), ("throughput_per_user", True)],
    )
    for s in sampler.suggest(count=3):
        ratio = s.selection["kv_load_ratio"]
        assert 0.0 <= ratio <= 1.0
        # a tradeoff: throughput-per-gpu rises with load, per-user falls
        sampler.observe(
            s,
            {
                "throughput_per_gpu": ratio * 10.0,
                "throughput_per_user": 100.0 / (ratio + 1.0),
            },
        )
    optimal = list(sampler._study.optimal_trials())
    assert optimal  # multi-objective study -> non-empty Pareto frontier
    for t in optimal:
        metrics = t.materialize().final_measurement.metrics
        assert "throughput_per_gpu" in metrics and "throughput_per_user" in metrics


def test_bayesian_batch_exhausts_all_nine_points_once():
    branch = replace(
        _branch(),
        knob_choices={"backend": ["trtllm"], "agg_max_num_seqs": [32, 64, 128]},
    )
    sampler = make_branch_sampler(branch, study_id="small", algorithm="bayesian", first_batch_size=16)
    suggestions = sampler.suggest(16)
    assert len({(s.parallel_config, s.selection["agg_max_num_seqs"]) for s in suggestions}) == len(suggestions) == 9
    assert sampler.exhausted
    assert sampler.suggest(16) == []


def test_finite_bayesian_retry_limit_is_per_complete_configuration():
    branch = replace(
        _branch(),
        knob_choices={"backend": ["trtllm"], "agg_max_num_seqs": [32, 64, 128]},
    )
    sampler = make_branch_sampler(branch, study_id="bounded-retries", algorithm="bayesian", first_batch_size=16)
    suggestions = sampler.suggest(16)
    expected = {(s.parallel_config, canonical_json(s.selection)) for s in suggestions}
    assert len(expected) == 9
    for suggestion in suggestions:
        sampler.retry(suggestion)
    retried = sampler.suggest(16)
    assert len(retried) == 9
    assert {(s.parallel_config, canonical_json(s.selection)) for s in retried} == expected
    for suggestion in retried:
        sampler.retry(suggestion)
    assert sampler.exhausted
    assert sampler.suggest(16) == []


@pytest.mark.parametrize("first_batch_size", [12, 16])
def test_finite_bayesian_batch_refills_skewed_conditional_arms(first_batch_size):
    branch = replace(
        _replica_branch(1, prefer_smallest=False),
        knob_choices={"backend": ["vllm"], "mode": ["small", "large"]},
        conditional_dimensions=(
            ConditionalDimensionSpace(selector="mode", values=("small",), knob_choices={"small": [0, 1]}),
            ConditionalDimensionSpace(selector="mode", values=("large",), knob_choices={"large": list(range(10))}),
        ),
    )
    sampler = make_branch_sampler(
        branch, study_id="skewed", algorithm="bayesian", first_batch_size=first_batch_size, seed=17
    )
    suggestions = sampler.suggest(first_batch_size)
    expected = {
        canonical_json({"deployment_mode": "agg", "backend": "vllm", "mode": mode, mode: value})
        for mode, size in [("small", 2), ("large", 10)]
        for value in range(size)
    }
    assert len(suggestions) == 12
    assert {canonical_json(s.selection) for s in suggestions} == expected
    assert sampler.exhausted
    assert sampler.suggest(1) == []
    # A retry reopens its producing arm and keeps the conditional handle valid.
    failed = suggestions[-1]
    sampler.observe_infeasible(failed, "temporary host pressure")
    sampler.retry(failed)
    assert not sampler.exhausted
    (retried,) = sampler.suggest(2)
    assert retried.selection == failed.selection
    sampler.observe(retried, {"objective": 1.0})
    assert sampler.exhausted


@pytest.mark.parametrize("first_batch_size", [11, 12, 16])
def test_bayesian_batch_counts_only_supported_backend_topology_pairs(monkeypatch, first_batch_size):
    branch = _branch()
    first, second, third = branch.parallel_configs
    branch = replace(
        branch,
        supported_backends={
            first: frozenset({"vllm"}),
            second: frozenset({"vllm"}),
            third: frozenset({"vllm", "trtllm"}),
        },
        knob_choices={"backend": ["vllm", "trtllm"], "agg_max_num_seqs": [32, 64, 128]},
    )
    marker = object()
    monkeypatch.setattr("aisim.sweeper.sampler.SeededBayesianBranchSampler", lambda *args, **kwargs: marker)
    sampler = make_branch_sampler(
        branch, study_id="mixed_backends", algorithm="bayesian", first_batch_size=first_batch_size
    )
    if first_batch_size < 12:
        assert sampler is marker
        return

    assert sampler is not marker
    suggestions = sampler.suggest(first_batch_size)
    # Four legal pairs times three sequence limits: the full 2 x 3 product
    # would incorrectly count 18 points instead of 12.
    expected = {
        (backend, config, seqs)
        for backend, config in [("vllm", first), ("vllm", second), ("vllm", third), ("trtllm", third)]
        for seqs in (32, 64, 128)
    }
    assert {
        (s.selection["backend"], s.parallel_config, s.selection["agg_max_num_seqs"]) for s in suggestions
    } == expected
    assert len(suggestions) == 12
    assert sampler.exhausted
    assert sampler.suggest(first_batch_size) == []


def test_bayesian_keeps_adaptive_search_for_larger_or_continuous_spaces(monkeypatch):
    marker = object()
    monkeypatch.setattr(
        "aisim.sweeper.sampler.SeededBayesianBranchSampler",
        lambda *args, **kwargs: marker,
    )
    branch = replace(
        _branch(),
        knob_choices={"backend": ["trtllm"], "agg_max_num_seqs": [32, 64, 128]},
    )
    for space, size in [
        (branch, 8),
        (replace(branch, float_ranges={"kv_load_ratio": (0.1, 0.9)}), 16),
    ]:
        assert make_branch_sampler(space, study_id="adaptive", algorithm="bayesian", first_batch_size=size) is marker


def test_random_covers_topologies_and_exhausts_complete_configurations():
    from aisim.sweeper.sampler import RandomBranchSampler

    branch = _branch()
    sampler = RandomBranchSampler(branch, seed=11)
    first = sampler.suggest(len(branch.parallel_configs))
    assert {item.parallel_config for item in first} == set(branch.parallel_configs)
    all_suggestions = first + sampler.suggest(1000)
    keys = {(item.parallel_config, json.dumps(item.selection, sort_keys=True)) for item in all_suggestions}
    assert len(keys) == len(all_suggestions) == 3 * 2 * 2 * 2 * 3 * 3
    assert sampler.exhausted
    assert sampler.suggest(1) == []


def test_random_large_log_domain_is_lazy_and_honors_gpu_budget():
    from aisim.sweeper.sampler import RandomBranchSampler

    branch = replace(
        _branch(),
        gpu_budget=4,
        knob_choices={"backend": ["trtllm"]},
        integer_ranges={"agg_max_num_seqs": (1, 10**12)},
        log_integer_ranges=frozenset({"agg_max_num_seqs"}),
    )
    sampler = RandomBranchSampler(branch, seed=3)
    suggestions = sampler.suggest(32)
    assert len({item.selection["agg_max_num_seqs"] for item in suggestions}) == 32
    assert all(item.parallel_config.total_gpus == 4 for item in suggestions)
    assert all(1 <= item.selection["agg_max_num_seqs"] <= 10**12 for item in suggestions)
    assert not sampler.exhausted


def test_conditional_random_tries_other_scheduler_domains_before_returning_empty():
    branch = _branch()
    first, second = branch.parallel_configs[:2]
    knob = "agg_max_num_batched_tokens"
    branch = replace(
        branch,
        parallel_configs=(first, second),
        knob_choices={"backend": ["trtllm"]},
        integer_ranges={knob: (32, 35)},
        float_ranges={"kv_load_ratio": (0.5, math.nextafter(0.5, 1.0))},
        scheduler_domains=(
            ((first,), {knob: range(32, 33)}),
            ((second,), {knob: range(33, 36)}),
        ),
    )
    sampler = make_branch_sampler(branch, study_id="bounded-614673", algorithm="random", seed=17)
    suggestions = [sampler.suggest(1) for _ in range(6)]
    assert all(len(batch) == 1 for batch in suggestions)
    assert len({canonical_json(batch[0].selection) for batch in suggestions}) == 6
    remaining = sampler.suggest(100)
    assert len(remaining) == 2
    assert len({canonical_json(item.selection) for batch in suggestions + [remaining] for item in batch}) == 8
    assert sampler.suggest(1) == []


def test_conditional_random_skips_exhausted_arms():
    branch = _conditional_branch()
    branch = replace(
        branch,
        conditional_dimensions=tuple(
            replace(condition, float_ranges={}, log_float_ranges=frozenset())
            for condition in branch.conditional_dimensions
        ),
    )
    sampler = make_branch_sampler(branch, study_id="finite-conditional", algorithm="random", seed=7)
    suggestions = [item for _ in range(4) for item in sampler.suggest(1)]
    assert len(suggestions) == 3
    assert {item.selection["adapter::router::mode"] for item in suggestions} == {"round_robin", "kv_router"}
    assert sampler.exhausted


def test_continuous_random_batch_services_pending_retries_fifo():
    from aisim.sweeper.sampler import RandomBranchSampler

    sampler = RandomBranchSampler(replace(_branch(), float_ranges={"kv_load_ratio": (0.1, 0.9)}), seed=7)
    failed = sampler.suggest(2)
    for suggestion in failed:
        sampler.retry(suggestion)
    assert sampler.suggest(0) == []

    fresh = []
    for expected in failed:
        batch = sampler.suggest(3)
        assert len(batch) == 3
        assert batch[0] == expected
        assert all(suggestion not in failed for suggestion in batch[1:])
        fresh.extend(batch[1:])
    assert len({(item.parallel_config, json.dumps(item.selection, sort_keys=True)) for item in fresh}) == 4
    assert not sampler.exhausted


def test_single_slot_random_asks_allow_retries_and_new_configurations():
    from aisim.sweeper.sampler import RandomBranchSampler

    sampler = RandomBranchSampler(replace(_branch(), float_ranges={"kv_load_ratio": (0.1, 0.9)}), seed=7)
    failed = sampler.suggest(1)[0]
    sampler.retry(failed)
    fresh = []
    for _ in range(3):
        assert sampler.suggest(1) == [failed]
        # A persistent failure must not consume every subsequent single-slot ask.
        sampler.retry(failed)
        batch = sampler.suggest(1)
        assert len(batch) == 1 and batch[0] != failed
        fresh.extend(batch)
    assert len({(item.parallel_config, json.dumps(item.selection, sort_keys=True)) for item in fresh}) == 3


def _replica_branch(*replica_counts: int, prefer_smallest: bool = True) -> BranchSpace:
    configs = tuple(
        ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=r) for r in replica_counts
    )
    return BranchSpace(
        deployment_mode="agg",
        parallel_configs=configs,
        supported_backends={c: frozenset({"vllm"}) for c in configs},
        knob_choices={"backend": ["vllm"], "agg_max_num_seqs": [128, 256]},
        prefer_smallest=prefer_smallest,
    )


@pytest.mark.parametrize("algorithm", [None, "bayesian", "random"])
def test_min_gpus_branches_use_smallest_first_sampler(algorithm):
    sampler = make_branch_sampler(_replica_branch(8, 1, 4, 2), study_id="s", algorithm=algorithm, seed=3)
    assert isinstance(sampler, SmallestFirstBranchSampler)


def test_non_min_gpus_branches_keep_requested_sampler():
    sampler = make_branch_sampler(
        _replica_branch(8, 1, prefer_smallest=False), study_id="s", algorithm="bayesian", seed=3
    )
    assert not isinstance(sampler, SmallestFirstBranchSampler)


def test_smallest_first_visits_gpu_counts_in_ascending_order():
    sampler = SmallestFirstBranchSampler(_replica_branch(8, 1, 4, 2), seed=7)
    first_pass = [suggestion.parallel_config.total_gpus for suggestion in sampler.suggest(4)]
    assert first_pass == [1, 2, 4, 8]


def test_min_gpus_visits_every_measured_domain_in_order_across_batches():
    branch = _replica_branch(4, 2, 1, 3)
    four, two, one, three = branch.parallel_configs
    branch = replace(
        branch,
        scheduler_domains=(
            ((four, two), {"agg_max_num_seqs": (128, 256)}),
            ((one, three), {"agg_max_num_seqs": (64, 128)}),
        ),
    )
    sampler = make_branch_sampler(branch, study_id="ordered", seed=3)
    proposals = sampler.suggest(1) + sampler.suggest(2) + sampler.suggest(5)
    assert [row.parallel_config.total_gpus for row in proposals] == [1, 2, 3, 4] * 2
    for gpus, allowed in [(1, {64, 128}), (2, {128, 256}), (3, {64, 128}), (4, {128, 256})]:
        assert {
            row.selection["agg_max_num_seqs"] for row in proposals if row.parallel_config.total_gpus == gpus
        } == allowed
    assert sampler.exhausted
    sampler.retry(proposals[0])
    sampler.retry(proposals[3])
    sampler.observe(proposals[1], {"objective": -2})
    (retry,) = sampler.suggest(2)
    assert retry.parallel_config == proposals[0].parallel_config
    assert retry.selection == proposals[0].selection


def test_smallest_first_drops_larger_shapes_after_a_qualifying_one():
    sampler = SmallestFirstBranchSampler(_replica_branch(8, 1, 4, 2), seed=7)
    one, two = sampler.suggest(2)
    sampler.observe_infeasible(one, "sla")
    sampler.observe(two, {"objective": -2.0})
    assert sampler.best_gpus == 2
    later = []
    while not sampler.exhausted:
        batch = sampler.suggest(4)
        if not batch:
            break
        later.extend(suggestion.parallel_config.total_gpus for suggestion in batch)
    # Knob revisits continue at or below the best count; 4 and 8 GPUs are never tried.
    assert later and set(later) <= {1, 2}


def test_smallest_first_keeps_the_smaller_best_when_a_larger_one_qualifies_later():
    sampler = SmallestFirstBranchSampler(_replica_branch(1, 2, 4), seed=1)
    one, two, four = sampler.suggest(3)
    sampler.observe(one, {"objective": -1.0})
    sampler.observe(four, {"objective": -4.0})
    assert sampler.best_gpus == 1


def test_smallest_first_bound_uses_observed_gpus_including_extra_pools():
    # An encoder pool adds GPUs beyond the topology: 1 language GPU + 4 encoder GPUs
    # qualify at 5. A 2-language-GPU topology can still beat that and must stay.
    sampler = SmallestFirstBranchSampler(_replica_branch(1, 2, 8), seed=5)
    one, two, eight = sampler.suggest(3)
    sampler.observe(one, {"objective": -5.0})
    assert sampler.best_gpus == 5
    later = {suggestion.parallel_config.total_gpus for suggestion in sampler.suggest(8)}
    assert 2 in later
    assert 8 not in later


def test_smallest_first_does_not_retry_shapes_above_the_bound():
    sampler = SmallestFirstBranchSampler(_replica_branch(1, 2, 4), seed=1)
    one, two, four = sampler.suggest(3)
    sampler.observe(one, {"objective": -1.0})
    sampler.retry(four)  # e.g. a timeout reported after the 1-GPU success
    assert all(suggestion.parallel_config.total_gpus <= 1 for suggestion in sampler.suggest(4))


def test_conditional_min_gpus_timeout_leaves_second_trial_for_new_selector():
    sampler = make_branch_sampler(replace(_conditional_branch(), prefer_smallest=True), study_id="two-trials")
    (first,) = sampler.suggest(1)
    sampler.retry(first)  # The evaluator timed out on the first of two trials.
    (second,) = sampler.suggest(1)
    assert second.selection["adapter::router::mode"] != first.selection["adapter::router::mode"]
    (retry,) = sampler.suggest(1)
    assert retry.selection == first.selection


@pytest.mark.parametrize("values", [({"v": 1}, {"v": 2}), (["a"], ["b"]), (1, True)])
def test_min_gpus_retries_preserve_json_selector_identities(values):
    branch = _conditional_branch()
    selector = branch.conditional_dimensions[0].selector
    branch = replace(branch, knob_choices={**branch.knob_choices, selector: list(values)}, prefer_smallest=True)
    sampler = make_branch_sampler(branch, study_id="structured-selector", seed=3)
    (first,) = sampler.suggest(1)
    sampler.retry(first)
    (second,) = sampler.suggest(1)
    assert canonical_json(first.selection[selector]) != canonical_json(second.selection[selector])
    (retry,) = sampler.suggest(1)
    assert canonical_json(retry.selection) == canonical_json(first.selection)


def test_scheduler_arms_only_propose_their_own_independent_topologies():
    from aisim.sweeper.search_space import _parallel_leaf_values

    roles = [ReplicaParallelConfig(ParallelShape(tp=tp, dp=1, moe_tp=1, moe_ep=1), replicas=1) for tp in (1, 2)]
    pairs = tuple(DisaggParallelConfig(prefill=role, decode=role) for role in roles)
    independent = {
        name: (value,) for name, value in _parallel_leaf_values(pairs[0]).items() if name.startswith("prefill_")
    }
    independent["prefill_tp"] = (1, 2)
    branch = BranchSpace(
        deployment_mode="disagg",
        parallel_configs=pairs,
        supported_backends={p: frozenset({"vllm"}) for p in pairs},
        knob_choices={"backend": ["vllm"]},
        parallel_independent_choices=independent,
        parallel_custom_choices={"decode": tuple(roles)},
        scheduler_domains=tuple(((p,), {"prefill_max_num_batched_tokens": (128 * p.prefill.shape.tp,)}) for p in pairs),
    )
    sampler = make_branch_sampler(branch, study_id="two-envelopes", algorithm="bayesian")
    draws = [sampler.suggest(1)[0] for _ in range(2)]
    assert {draw.parallel_config for draw in draws} == set(pairs)
    for draw in draws:
        assert draw.infeasible_reason is None
        assert draw.selection["prefill_max_num_batched_tokens"] == 128 * draw.parallel_config.prefill.shape.tp


def test_conditional_min_gpus_arms_share_the_qualifying_bound():
    shapes = tuple(ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=r) for r in (1, 2, 4))
    base = _conditional_branch()
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=shapes,
        supported_backends={shape: frozenset({"vllm"}) for shape in shapes},
        knob_choices=base.knob_choices,
        conditional_dimensions=base.conditional_dimensions,
        prefer_smallest=True,
    )
    sampler = make_branch_sampler(branch, study_id="s", algorithm="bayesian", seed=11)
    # The round-robin arm qualifies at 1 GPU; the KV-router arm must then stop
    # suggesting 2- and 4-GPU pools even though it never observed a success itself.
    first = sampler.suggest(2)
    winner = next(
        s for s in first if s.selection["adapter::router::mode"] == "round_robin" and s.parallel_config.total_gpus == 1
    )
    sampler.observe(winner, {"objective": -1.0})
    later = []
    for _ in range(6):
        later.extend(sampler.suggest(2))
    assert any(suggestion.selection["adapter::router::mode"] == "kv_router" for suggestion in later)
    assert all(suggestion.parallel_config.total_gpus == 1 for suggestion in later)


def _interval_min_gpus_branch(*, continuous: bool = False) -> BranchSpace:
    # Deliberately put the interval-eligible topologies ahead of the DP1 preset.
    shapes = tuple(
        ReplicaParallelConfig(ParallelShape(tp=tp, dp=dp, moe_tp=1, moe_ep=tp * dp), replicas=1)
        for tp, dp in ((4, 2), (2, 2), (1, 2), (1, 1))
    )
    return BranchSpace(
        deployment_mode="agg",
        parallel_configs=shapes,
        supported_backends={shape: frozenset({"vllm"}) for shape in shapes},
        knob_choices={"backend": ["vllm"], "agg_max_num_seqs": [128, 256]},
        prefill_interval_choices={"prefill_schedule_interval": [1, 8]},
        float_ranges={"kv_load_ratio": (0.1, 0.9)} if continuous else {},
        prefer_smallest=True,
    )


@pytest.mark.parametrize("algorithm", [None, "bayesian", "random"])
@pytest.mark.parametrize("batch_size", [1, 2, 7])
@pytest.mark.parametrize("continuous", [False, True])
def test_min_gpus_orders_topology_coverage_across_interval_arms(algorithm, batch_size, continuous):
    sampler = make_branch_sampler(
        _interval_min_gpus_branch(continuous=continuous), study_id="s", algorithm=algorithm, seed=11
    )
    for _ in range(2):
        suggestions = []
        while len(suggestions) < 7:
            batch = sampler.suggest(min(batch_size, 7 - len(suggestions)))
            assert batch
            suggestions.extend(batch)
        assert [item.parallel_config.total_gpus for item in suggestions] == [1, 2, 2, 4, 4, 8, 8]
        assert {
            (item.parallel_config.total_gpus, item.selection.get("prefill_schedule_interval")) for item in suggestions
        } == {(1, None), (2, 1), (2, 8), (4, 1), (4, 8), (8, 1), (8, 8)}
    if not continuous:
        assert sampler.exhausted
        assert sampler.suggest(1) == []


@pytest.mark.parametrize("qualify", [False, True])
def test_interval_min_gpus_orders_pending_retries_and_prunes_them_after_qualification(qualify):
    sampler = make_branch_sampler(_interval_min_gpus_branch(continuous=True), study_id="s", seed=11)
    first = sampler.suggest(7)
    for item in first:
        sampler.observe_infeasible(item, "sla")
    one = next(item for item in first if item.parallel_config.total_gpus == 1)
    eight = next(item for item in first if item.parallel_config.total_gpus == 8)
    sampler.retry(eight)
    # A pending large retry must not move ahead of another arm's smaller shape.
    assert sampler.suggest(1)[0].parallel_config.total_gpus == 1
    retry_arm = sampler._samplers[eight.handle.arm_index]
    assert len(retry_arm._retries) == 1
    assert retry_arm._retries[0].selection == eight.selection
    if qualify:
        sampler.observe(one, {"objective": -1.0})
        sampler.retry(eight)  # A late timeout cannot reintroduce an over-bound shape.
        later = sampler.suggest(8)
        assert len(later) == 8
        assert {item.parallel_config.total_gpus for item in later} == {1}
    else:
        later = sampler.suggest(6)
        # The other arm's smaller shapes precede the retry, which then yields
        # its arm's slot back to fresh exploration under the retry protocol.
        assert [item.parallel_config.total_gpus for item in later] == [2, 4, 8, 2, 4, 8]
        assert later[2].selection == eight.selection
    assert not retry_arm._retries
