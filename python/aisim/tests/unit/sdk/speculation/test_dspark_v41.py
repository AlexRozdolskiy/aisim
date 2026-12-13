# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DSpark on DeepSeek-V4.1 (vLLM): native-op draft block, verify width, accounting.

Ground facts: the packaged V4.1 text config (dspark_block_size 5, target taps 37-39,
markov rank 256, 128 draft experts at top-3, compress ratio 0 for the three draft
layers) and vLLM models/deepseek_v41/nvidia/dspark.py (v0.33.0 4ba787ec, a2bcb565).
"""

from __future__ import annotations

import json

import pytest

from aisim_core.sdk import config as sdk_config
from aisim_core.sdk import models
from aisim_core.sdk.deepseek_v41 import MODEL_PATH
from aisim_core.sdk.engine import _ops_json
from aisim_core.sdk.speculation import SpeculationConfig
from aisim_core.sdk.speculation.dspark import DSparkScheme
from aisim_core.sdk.utils import get_model_config_from_model_path

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def draft_config():
    return get_model_config_from_model_path(MODEL_PATH)["raw_config"]["text_config"]


def _model(draft_config, backend="vllm", **params):
    speculation = SpeculationConfig(kind="dspark", params=params, draft_config=draft_config)
    return models.get_model(
        MODEL_PATH,
        sdk_config.ModelConfig(tp_size=4, moe_tp_size=1, moe_ep_size=4, speculation=speculation),
        backend,
    )


def _flatten(op):
    spec = json.loads(op._spec_json())
    while "TokenScale" in spec:
        spec = spec["TokenScale"]["op"]
    return spec


def test_scheme_resolves_the_v41_draft_geometry(draft_config):
    scheme = DSparkScheme.from_configs(None, SpeculationConfig(kind="dspark", params={}, draft_config=draft_config))
    assert (scheme.num_draft_tokens, scheme.num_draft_layers, scheme.markov_rank) == (5, 3, 256)
    assert scheme.target_layer_ids == (37, 38, 39)
    assert (scheme.draft_num_experts, scheme.draft_topk) == (128, 3)
    assert scheme.verify_width() == 6


def test_v41_dspark_materializes_into_the_native_graph(draft_config):
    model = _model(draft_config)
    assert model._nextn == 5  # verify width 6 rides the engine's decode multiplier
    for phase_ops in (model.context_ops, model.generation_ops):
        names = [op._name for op in phase_ops if op._name.startswith("draft_")]
        assert names, "draft ops are folded into the phase graph"
        assert _ops_json(phase_ops)  # every folded native op crosses the engine boundary
    generation = {op._name: _flatten(op) for op in model.generation_ops if op._name.startswith("draft_")}
    attention = [v["Dsv41Attention"] for v in generation.values() if "Dsv41Attention" in v]
    assert len(attention) == 3  # one native SWA layer per draft layer, no repetition count
    assert {a["role"] for a in attention} == {"swa"} and {a["compress_ratio"] for a in attention} == {0}
    assert {a["window_size"] for a in attention} == {128}
    assert {a["bounded_prefill"] for a in attention} == {False}
    assert not any("Dsv41Engram" in v for v in generation.values())  # no draft layer is an Engram layer
    moe = [v["Moe"] for v in generation.values() if "Moe" in v]
    assert len(moe) == 3 and {(m["num_experts"], m["topk"]) for m in moe} == {(128, 3)}
    assert "draft_dspark_main_proj" in {op._name for op in model.generation_ops}


def test_draft_widths_are_the_block_over_the_verify_width(draft_config):
    model = _model(draft_config)
    scaled = {}
    for item in json.loads(_ops_json(model.generation_ops)):
        if "TokenScale" in item:
            inner = next(iter(item["TokenScale"]["op"].values()))
            scaled[inner["name"]] = (item["TokenScale"]["numerator"], item["TokenScale"]["denominator"])
    draft_layers = {name: width for name, width in scaled.items() if name.startswith("draft_dspark_l")}
    assert len(draft_layers) > 3 * 10  # every op of the three draft layers
    assert set(draft_layers.values()) == {(5, 6)}


def test_draft_accounting_uses_the_physical_window_record(draft_config):
    model = _model(draft_config)
    scheme = model.spec_scheme
    assert (
        scheme.draft_kv_bytes_per_sequence(model, 4096)
        == 3 * 128 * model.extra_params.kv_entry_bytes(model.kv_cache_layout)[0]
    )
    assert (
        scheme.draft_kv_bytes_per_sequence(model, 64)
        == 3 * 64 * model.extra_params.kv_entry_bytes(model.kv_cache_layout)[0]
    )
    assert scheme.draft_weights_bytes(model) > 0


def test_v41_dspark_is_vllm_only(draft_config):
    with pytest.raises(ValueError, match="verified against vLLM source only"):
        _model(draft_config, backend="sglang")


def test_golden_acceptance_length_convention(draft_config):
    """Plan AL 3.51 (bonus included) is AISim's expected_accepted_tokens 2.51 (bonus excluded)."""
    from aisim.config.engine import SchemeSpeculationConfig
    from aisim.runner import _accept_rates_for_expected

    # vLLM config/speculative.py _acceptance_length_to_rates: drafts = length - 1,
    # minimum-variance schedule of unconditional rates over the k drafted positions.
    length, k = 3.51, 5
    drafts = length - 1
    vllm_rates = ([1.0] * int(drafts) + [drafts - int(drafts)] + [0.0] * k)[:k]
    # AISim lowers expected accepted draft tokens (range [0, k], bonus excluded) the same way.
    lowered = [float(r) for r in _accept_rates_for_expected(k, round(drafts, 2), role="test").split(",")]
    assert lowered == pytest.approx(vllm_rates)
    assert 1.0 + sum(lowered) == pytest.approx(length)  # tokens per verify step incl. bonus
    config = SchemeSpeculationConfig(
        kind="dspark",
        params={},
        draft_config=draft_config,
        expected_accepted_tokens=2.51,
    )
    assert config.num_speculative_tokens == 5
    with pytest.raises(ValueError):
        SchemeSpeculationConfig(kind="dspark", params={}, draft_config=draft_config, expected_accepted_tokens=5.01)
