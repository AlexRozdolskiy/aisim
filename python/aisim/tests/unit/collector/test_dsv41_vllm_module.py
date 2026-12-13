# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The vLLM V4.1 module collector: plan, runner contract and row building (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from collector.op_plans import plan
from collector.sglang.dsv41_contract import build_manifest, validate_row
from collector.vllm import collect_dsv41_module as collector
from collector.vllm import dsv41_native_runner as runner
from collector.vllm.registry import REGISTRY as VLLM_REGISTRY

pytestmark = pytest.mark.unit

SWEEP = {"batch_sizes": [1, 2], "query_lengths": [3, 128], "prefix_lengths": [0, 256], "decode_steps": 2}


@pytest.mark.parametrize("sm", [90, 100, 103])
def test_vllm_plan_is_tp4_full_and_bounded_only(sm):
    rows = plan("dsv41_module", "vllm", sm).rows
    assert [row["id"] for row in rows] == [
        "dsv41_full_tp4_deepseek-ai_DeepSeek-V4.1-Flash",
        "dsv41_decoder_bounded_tp4_deepseek-ai_DeepSeek-V4.1-Flash",
    ]
    assert all(row["params"][1] == 4 for row in rows)


def test_vllm_plan_leaves_other_sms_out_and_sglang_keeps_its_tp_sweep():
    assert plan("dsv41_module", "vllm", 89).rows == []
    assert len(plan("dsv41_module", "sglang", 90).rows) == 8


def test_registry_entry_is_selectable_and_ranged_like_the_sibling_modules():
    entry = next(e for e in VLLM_REGISTRY if e.op == "dsv41_module")
    assert entry.module == "collector.vllm.collect_dsv41_module"
    # collect_ops skips an op marked unverified; the first silicon run must be able to collect it.
    assert not entry.unverified and not entry.unverified_sms
    from collector.version_resolver import build_collections

    (collection,) = build_collections(VLLM_REGISTRY, "vllm", "0.33.0", ["dsv41_module"])
    assert not collection["unverified"] and not collection["unverified_sms"]
    assert collector.__compat__ == "vllm>=0.32.0,<=0.33.0"


def test_serving_flags_follow_each_cells_recipe():
    hopper, blackwell = runner.serving_flags(90), runner.serving_flags(103)
    assert hopper["attention_config"] == {"backend": "FLASHMLA_SPARSE_DSV41"}
    assert (hopper["block_size"], hopper["kv_cache_dtype"]) == (64, "auto")
    assert blackwell["attention_config"] == {"backend": "FLASHINFER_MLA_SPARSE_DSV41", "indexer_kv_dtype": "mxfp4"}
    assert (blackwell["block_size"], blackwell["kv_cache_dtype"]) == (128, "fp8")
    assert blackwell["engram_config"] == {"cpu_offload": True, "use_thp": True}
    assert hopper["engram_config"] == {"cpu_offload": True}
    with pytest.raises(ValueError):
        runner.serving_flags(89)


def test_runner_command_carries_the_sweep_and_the_sm():
    command = collector.runner_command(
        Path("m.json"), Path("out"), 4, SWEEP, checkpoint="ckpt", runtime_digest="sha256:" + "0" * 64,
        prompt_file="p.json", sm_version=90,
    )  # fmt: skip
    assert command[1:3] == ["-m", "collector.vllm.dsv41_native_runner"]
    assert command[command.index("--tp-size") + 1] == "4"
    assert command[command.index("--lengths") + 1 : command.index("--prefixes")] == ["3", "128"]
    assert command[command.index("--sm-version") + 1] == "90"


def test_bounded_profile_alone_requests_model_runner_v2(monkeypatch):
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    assert collector.runner_environment("decoder_bounded")["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    assert "VLLM_USE_V2_MODEL_RUNNER" not in collector.runner_environment("full")


def test_bounded_replay_log_must_match_the_profile():
    on = "INFO Decoder SWA bounded replay: in eager prefill steps, layer 37 writes"
    off = "WARNING Decoder SWA bounded replay is off: the drafter"
    collector.check_bounded_replay_log(on, "decoder_bounded")
    collector.check_bounded_replay_log("", "full")
    for text, profile in ((off, "decoder_bounded"), ("", "decoder_bounded"), (on, "full")):
        with pytest.raises(RuntimeError):
            collector.check_bounded_replay_log(text, profile)


def test_dispatch_label_names_the_quant_method_of_a_linear():
    class Linear:
        quant_method = SimpleNamespace()

    label = runner.dispatch_label(Linear(), "forward")
    assert label.endswith("Linear.forward/types.SimpleNamespace")
    assert runner.dispatch_label(object(), "forward") == "builtins.object.forward"


@pytest.fixture(scope="module")
def manifest():
    return build_manifest(4, False, "vllm")


def test_manifest_covers_every_component_the_runner_times(manifest):
    components = {entry["component"] for entry in manifest["phases"]["context"]}
    assert components == {"attention", "mhc", "engram", "linear"}
    assert manifest["execution_profile"] == "full"
    assert build_manifest(4, True, "vllm")["execution_profile"] == "decoder_bounded"


def test_one_owner_layer_per_physical_key_and_mhc_skips_the_first_two_layers(manifest):
    selected = runner.select_entries(manifest, "context")
    assert all(layer >= 2 for (component, _), layer in selected.items() if component == "mhc")
    keys = {(e["component"], e["geometry"]) for e in manifest["phases"]["context"] if e["component"] != "mhc"}
    assert {k for k in selected if k[0] != "mhc"} == keys


def test_rows_from_events_validate_against_the_shared_contract(manifest):
    entries = [e for e in manifest["phases"]["context"] if e["layer"] == 2]
    events = [(e, 0.25, f"vllm.test.{e['component']}.forward") for e in entries]
    rows = runner.rows_from_events(events, manifest, "context", 2, 128, 256, True)
    assert rows and {r["component"] for r in rows} <= {"attention", "mhc", "engram", "linear"}
    provenance = {
        "source_sha256": "a" * 64,
        "config_sha256": manifest["config_sha256"],
        "runtime_digest": "sha256:" + "b" * 64,
        "execution_profile": "full",
        "sample": 0,
        "invocation": 1,
        "tp_rank": 0,
    }
    for row in rows:
        validate_row({**row, **provenance})
        assert row["used_cuda_graph"] is False
        if row["component"] != "attention":
            assert (row["batch_size"], row["prefix"], row["x"]) == (1, 0, 256)
    json.dumps(rows)


def test_decode_rows_use_absolute_length_and_no_prefix(manifest):
    entries = [e for e in manifest["phases"]["generation"] if e["component"] == "attention" and e["layer"] == 2]
    rows = runner.rows_from_events([(entries[0], 1.0, "w")], manifest, "generation", 2, 1, 1024 + 128 + 1, True)
    assert (rows[0]["batch_size"], rows[0]["prefix"], rows[0]["x"]) == (2, 0, 1 + 1024 + 128 + 1)
    assert rows[0]["kv_seed_regime"] == "real_kv"


def test_rows_record_the_version_the_runtime_gate_checked():
    # collect_vllm gates and records provenance with vllm.version.__version__; a distribution
    # version can carry an extra local suffix (such as a CUDA tag) that the pinned manifest does not.
    source = Path(collector.__file__).read_text()
    assert "from vllm.version import __version__ as version" in source
    assert "importlib.metadata" not in source
