# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 on vLLM through the InferenceX adapter: recipe flags to replay controls."""

from __future__ import annotations

import pytest

from aisim.sdk.config_adapter import AdapterOverrides, InferenceXSource, adapt_config
from aisim.sdk.config_adapter.dsv41_vllm import effective_max_active_seqs, load_dsv41_recipe

pytestmark = pytest.mark.unit

DSPARK = {
    "draft_sample_method": "probabilistic",
    "enable_adaptive_verification": False,
    "method": "dspark",
    "num_speculative_tokens": 5,
    "rejection_sample_method": "synthetic",
    "synthetic_acceptance_length": 3.51,
}
H200_RECIPE = {
    "per_point": {
        "c1": {"max-num-batched-tokens": 4096, "max-num-seqs": 16},
        "c128": {"max-num-batched-tokens": 4096, "max-num-seqs": 256},
    },
    "speculative_config": DSPARK,
    "engram_config": {"cpu_offload": True},
    "kv_block_size": 64,
}
B300_RECIPE = {
    "per_point": {
        "c1": {
            "max-num-active-seqs": None,
            "max-num-batched-tokens": 4096,
            "max-num-seqs": 1,
            "prefill-schedule-interval": 1,
        },
        "c4": {
            "max-num-active-seqs": 1,
            "max-num-batched-tokens": 4096,
            "max-num-seqs": 8,
            "prefill-schedule-interval": 16,
        },
        "c10": {
            "max-num-active-seqs": 2,
            "max-num-batched-tokens": 8192,
            "max-num-seqs": 16,
            "prefill-schedule-interval": 96,
        },
    },
    "speculative_config": DSPARK,
    "engram_config": {"cpu_offload": True, "use_thp": True},
    "kv_block_size": 128,
}


def _config(hardware, spec_method="dspark"):
    """A record with exactly the fields InferenceX rows carry (INFERENCEX_CONFIG_FIELDS)."""
    return {
        "model": "dsv41",
        "hardware": hardware,
        "framework": "vllm",
        "precision": "fp4",
        "spec_method": spec_method,
        "disagg": False,
        "is_multinode": False,
        "prefill_tp": 4,
        "prefill_ep": 4,
        "prefill_dp_attention": False,
        "prefill_num_workers": 1,
        "decode_tp": 4,
        "decode_ep": 4,
        "decode_dp_attention": False,
        "decode_num_workers": 1,
        "num_prefill_gpu": 4,
        "num_decode_gpu": 4,
    }


def _adapt(hardware, recipe, conc, **config):
    source = InferenceXSource(
        _config(hardware, **config), {"id": "b", "isl": 1024, "osl": 128, "conc": conc}, recipe=recipe
    )
    return adapt_config(source, AdapterOverrides(backend_version="0.33.0")).outcomes[0]


def test_record_without_a_recipe_is_rejected_not_guessed():
    source = InferenceXSource(_config("h200"), {"id": "b", "isl": 1024, "osl": 128, "conc": 1})
    outcome = adapt_config(source).outcomes[0]
    assert outcome.status == "rejected"
    assert "explicit input" in outcome.diagnostics[-1].message


def test_recipe_file_round_trips(tmp_path):
    import json

    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(H200_RECIPE))
    assert _adapt("h200", load_dsv41_recipe(path), 128).status == "adapted"


def test_h200_dspark_point_maps_model_speculation_and_scheduler():
    outcome = _adapt("h200", H200_RECIPE, 128)
    assert outcome.status == "adapted", outcome.diagnostics
    request = outcome.request
    assert request.model.path == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert (request.model.nextn, request.model.nextn_accepted) == (5, pytest.approx(2.51))
    controls = outcome.replay_controls
    assert controls["scheduler"] == {"max_sequences": 256, "max_batched_tokens": 4096}
    assert controls["speculation"]["expected_accepted_tokens"] == pytest.approx(2.51)
    assert controls["speculation"]["params"] == {"num_draft_tokens": 5, "num_draft_layers": 3}
    assert controls["engram_cpu_offload"] is True
    assert controls["kv_cache"] == {"block_size": 64}


@pytest.mark.parametrize(
    ("conc", "active", "interval"),
    [(1, None, None), (4, 1, 16), (10, 2, 96)],
)
def test_b300_points_carry_the_admission_cap_and_prefill_cadence(conc, active, interval):
    outcome = _adapt("b300", B300_RECIPE, conc)
    assert outcome.status == "adapted", outcome.diagnostics
    scheduler = outcome.replay_controls["scheduler"]
    assert scheduler.get("max_active_sequences") == active
    assert scheduler.get("prefill_schedule_interval") == interval
    assert scheduler.get("local_prefill_cadence") == (True if interval else None)
    assert outcome.replay_controls["kv_cache"] == {"block_size": 128}


def test_spec_off_record_has_no_speculation_controls():
    recipe = {k: v for k, v in H200_RECIPE.items() if k != "speculative_config"}
    outcome = _adapt("h200", recipe, 1, spec_method="none")
    assert outcome.status == "adapted", outcome.diagnostics
    assert "speculation" not in outcome.replay_controls
    assert outcome.request.model.nextn == 0


def test_inconsistent_recipe_and_missing_point_are_rejected():
    assert _adapt("h200", H200_RECIPE, 1, spec_method="none").status == "rejected"
    assert _adapt("h200", H200_RECIPE, 7).status == "rejected"


@pytest.mark.parametrize(
    ("configured", "seqs", "budget", "k", "expected"),
    [
        (None, 256, 4096, 5, None),  # 4096 // 5 = 819 does not bind
        (None, 1024, 4096, 5, 819),  # the draft pass fits 819 requests: unset cap becomes 819
        (2000, 1024, 4096, 5, 819),
        (2, 16, 8192, 5, 2),  # a smaller configured cap stands
    ],
)
def test_effective_active_seqs_follows_the_draft_pass_budget(configured, seqs, budget, k, expected):
    assert effective_max_active_seqs(configured, seqs, budget, k) == expected


def test_fill_in_drafting_needs_one_more_lookahead_slot():
    # vLLM v0.33.0 num_lookahead_tokens: k + 1 when the draft config sets sample_from_anchor false.
    assert effective_max_active_seqs(None, 1024, 4096, 5, sample_from_anchor=False) == 4096 // 6
