# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Includes changes adapted from:
# https://github.com/ai-dynamo/aiconfigurator/blob/6290c161a354da5250c391bd43372b2e9c6f4a51/tests/unit/cli/test_estimate_speculative.py

"""Speculative-block wiring of single-point estimates (agg/static paths).

Uses Qwen3-8B model metadata and checked-in h100_sxm vLLM tables with the
eagle3 scheme (chain k3) to exercise resolution, model construction, native
cost estimation, and accepted-token projection together.

The tests compose one estimate from ``aisim_core`` and ``aisim.sdk.speculative``
(``speculative_estimate``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ..sdk.estimate_support import speculative_estimate

pytestmark = pytest.mark.unit

EAGLE3_CONFIG = {
    "model_type": "llama",
    "num_hidden_layers": 1,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "draft_vocab_size": 32000,
    "sliding_window": None,
    "use_sliding_window": False,
}
SPEC_BLOCK = {
    "method": "eagle3",
    "params": {"num_speculative_tokens": 3},
    "draft_config": EAGLE3_CONFIG,
    "accepted_tokens": 1.8,  # measured gsm8k chain E+1 = 2.80
}
COMMON = dict(
    model_path="Qwen/Qwen3-8B",
    system_name="h100_sxm",
    backend_name="vllm",
    backend_version="0.24.0",
    isl=64,
    osl=261,
    batch_size=8,
    gemm_quant_mode="bfloat16",
    kvcache_quant_mode="bfloat16",
    fmha_quant_mode="bfloat16",
)


def _tpot(mode, **inputs):
    return speculative_estimate(mode, **inputs).get_result_dict()["tpot"]


@pytest.fixture
def hybrid_warning_systems(tmp_path):
    """Synthetic target timing with the checked-in OP tables for draft work."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.data.default_systems import default_systems_path

    packaged = Path(default_systems_path())
    system = COMMON["system_name"]
    shutil.copy(packaged / f"{system}.yaml", tmp_path)
    data_dir = tmp_path / "data" / system
    data_dir.mkdir(parents=True)
    for family in (packaged / "data" / system).iterdir():
        if family.name == COMMON["backend_name"]:
            continue  # Keep the synthetic legacy FPM directory local, never a symlink.
        (data_dir / family.name).symlink_to(family, target_is_directory=family.is_dir())
    output = data_dir / COMMON["backend_name"] / COMMON["backend_version"]
    output.mkdir(parents=True)
    rows = []
    for kind, batch, tokens, kv, latency in (
        ("prefill", 1, 64, 0, 20.0),
        ("prefill", 1, 92, 0, 20.0),
        ("decode", 32, 0, 520, 10.0),
        ("decode", 28, 0, 455, 10.0),
        ("decode", 28, 0, 462, 10.0),
    ):
        rows.append(
            dict(
                cell_id=f"warning-{kind}",
                model_path=COMMON["model_path"],
                system=system,
                backend=COMMON["backend_name"],
                backend_version=COMMON["backend_version"],
                gemm_quant_mode="bfloat16",
                moe_quant_mode="bfloat16",
                fmha_quant_mode="bfloat16",
                comm_quant_mode="half",
                kv_cache_dtype="bfloat16",
                weight_quantization="bfloat16",
                tp=1,
                pp=1,
                dp=1,
                cp=1,
                moe_tp=1,
                moe_ep=1,
                moe_backend="auto",
                attention_backend="auto",
                enable_wideep=False,
                enable_eplb=False,
                workload_kind=kind,
                batch_size=batch,
                total_prefill_tokens=tokens,
                total_kv_read_tokens=kv,
                partition_policy="balanced_v1",
                latency_ms=latency,
            )
        )
    parquet = output / "fpm_forward_perf.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    parquet.with_suffix(".metadata.json").write_text(
        json.dumps(
            dict(
                schema_name="aic_fpm_forward_perf",
                schema_version=6,
                coordinate_system="iteration_totals_balanced_v1",
                measurement_policy="dynamo_native_single_sample_v1",
                row_count=len(rows),
                parquet_sha256=hashlib.sha256(parquet.read_bytes()).hexdigest(),
                system=system,
                backend=COMMON["backend_name"],
                backend_version=COMMON["backend_version"],
            )
        )
    )
    return tmp_path


@pytest.mark.parametrize("mode", ["static_gen", "agg"])
def test_hybrid_warning_survives_cli_import_with_default_filters(hybrid_warning_systems, mode):
    # A subprocess avoids pytest's warning filters and the modules that this session
    # already imported. The estimate imports its own modules before it builds the model.
    script = """
import json
import sys

sys.path.append(sys.argv[1])
from estimate_support import speculative_estimate

args = json.loads(sys.argv[2])
summary = speculative_estimate(**args)
costs = (summary.get_generation_latency_dict() if args["mode"] == "static_gen"
         else summary.get_per_ops_data()["mix_step"])
print(json.dumps({"tpot": summary.get_result_dict()["tpot"], "costs": costs}))
"""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONWARNINGS"}
    env["HF_HUB_OFFLINE"] = "1"
    timings = {}
    for forward_model in ("fpm", "op_level"):
        args = dict(
            **{**COMMON, "osl": 2},
            mode=mode,
            speculative=SPEC_BLOCK,
            forward_model=forward_model,
            systems_paths=str(hybrid_warning_systems),
        )
        result = subprocess.run(
            [sys.executable, "-c", script, str(Path(__file__).parents[1] / "sdk"), json.dumps(args)],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert ("FutureWarning: Hybrid FPM/OP speculative decoding" in result.stderr) == (forward_model == "fpm")
        timings[forward_model] = json.loads(result.stdout.splitlines()[-1])
        assert timings[forward_model]["tpot"] > 0

    hybrid = timings["fpm"]
    hybrid_drafts = {name: cost for name, cost in hybrid["costs"].items() if name.startswith("draft_")}
    op_drafts = {name: cost for name, cost in timings["op_level"]["costs"].items() if name.startswith("draft_")}
    assert hybrid_drafts == pytest.approx(op_drafts)
    assert sum(hybrid_drafts.values()) > 0
    # The warning preserves the synthetic target + native OP draft composition
    # and the 2.8 accepted-token projection. Static summaries round to 3 decimals
    # both before and after projection (at most 0.0005 / 2.8 + 0.0005 error).
    target_key, target_ms = ("fpm_forward_decode", 10.0) if mode == "static_gen" else ("fpm_forward_prefill", 20.0)
    assert hybrid["costs"][target_key] == pytest.approx(target_ms)
    assert hybrid["tpot"] == pytest.approx((target_ms + sum(op_drafts.values())) / 2.8, abs=0.0005 / 2.8 + 0.0005)


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize("consumer", ["task"])
def test_aggregate_prices_different_draft_work_at_identical_verification_width(consumer):
    from aisim.sdk.task_v2 import Task
    from aisim_core.sdk import common, models
    from aisim_core.sdk.config import ModelConfig
    from aisim_core.sdk.perf_database import get_database_view
    from aisim_core.sdk.rust_engine_step import _cached_engine_handle
    from aisim_core.sdk.speculation import SpeculationConfig

    costs, tpots = [], []
    for tree in ([1, 1, 1], [3]):
        block = {**SPEC_BLOCK, "params": {"tree_shape": tree}}
        args = {**COMMON, "isl": 4000, "osl": 64}
        task_args = {key: value for key, value in args.items() if key != "batch_size"}
        task = Task.from_yaml({"serving_mode": "agg", "speculative": block, **task_args})
        tpots.append(task.run_single_agg(tp=1, batch_size=8, ctx_tokens=128)["tpot"])
        model = models.get_model(
            COMMON["model_path"],
            ModelConfig(
                tp_size=1,
                pp_size=1,
                gemm_quant_mode=common.GEMMQuantMode.bfloat16,
                kvcache_quant_mode=common.KVCacheQuantMode.bfloat16,
                fmha_quant_mode=common.FMHAQuantMode.bfloat16,
                speculation=SpeculationConfig(kind="eagle3", params={"tree_shape": tree}, draft_config=EAGLE3_CONFIG),
            ),
            "vllm",
        )
        handle = _cached_engine_handle(model, get_database_view("h100_sxm", "vllm", "0.24.0"))
        indices = [i for i, op in enumerate(model.generation_ops) if op._name.startswith("draft_")]
        costs.append(sum(row[1] for row in handle.evaluate_generation_ops(indices, batch_size=28, s=4033)))
    # Target width, acceptance and prefill graph are equal; the measured
    # native draft-query difference must reach the public aggregate TPOT.
    assert costs[0] > costs[1]
    assert tpots[0] > tpots[1]
    assert tpots[0] - tpots[1] == pytest.approx((costs[0] - costs[1]) / 2.8, rel=1e-10)


class TestEstimateSpeculativeBlock:
    @pytest.mark.usefixtures("raw_data_coordinates")
    def test_agg_scheme_folds_acceptance(self):
        baseline = _tpot("agg", **COMMON)
        spec = _tpot("agg", speculative=SPEC_BLOCK, **COMMON)
        # verify-width rounds cost more than an AR step but commit 2.8
        # tokens: TPOT must land strictly between round/1 and baseline.
        assert 0 < spec < baseline
        # progress fold is 1 + accepted = 2.8: the speedup cannot exceed it.
        assert baseline / spec < 2.8
        # accepted_tokens must actually drive the projection: the same
        # scheme at zero acceptance pays the verify round for one token
        # per step and must be strictly slower.
        zero = _tpot("agg", speculative={**SPEC_BLOCK, "accepted_tokens": 0.0}, **COMMON)
        assert spec < zero

    @pytest.mark.usefixtures("raw_data_coordinates")
    def test_static_gen_scheme_projection(self):
        baseline = _tpot("static_gen", **COMMON)
        spec = _tpot("static_gen", speculative=SPEC_BLOCK, **COMMON)
        assert 0 < spec < baseline

    @pytest.mark.usefixtures("raw_data_coordinates")
    def test_mtp_sugar_still_desugars_to_nextn(self):
        # mtp inside the block must be EXACTLY the legacy pair: a wrong
        # acceptance mapping or a silent AR fallback would still produce a
        # positive tpot, so compare against the legacy nextn output.
        explicit = _tpot(
            "static_gen",
            speculative={"method": "mtp", "params": {"depth": 1}, "accepted_tokens": 0.7},
            **COMMON,
        )
        legacy = _tpot("static_gen", nextn=1, nextn_accepted=0.7, **COMMON)
        baseline = _tpot("static_gen", **COMMON)
        assert explicit == pytest.approx(legacy)
        assert explicit != pytest.approx(baseline)  # not an AR fallback


@pytest.mark.usefixtures("raw_data_coordinates")
def test_aggregate_draft_model_prices_full_native_draft_work():
    import math

    tpots, draft_costs = [], []
    for draft_path in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"):
        # A standalone draft model that proposes three tokens, of which 1.8 are accepted.
        block = {
            "method": "draft_model",
            "params": {"num_speculative_tokens": 3},
            "draft_model_path": draft_path,
            "accepted_tokens": 1.8,
        }
        tpots.append(_tpot("agg", ctx_tokens=128, speculative=block, **{**COMMON, "isl": 4000, "osl": 64}))
        # Independent width-one checkpoint estimates: one full prefill
        # amortized over chunks, plus three forwards for seven decode requests.
        prefill = speculative_estimate(
            "static_ctx", **{**COMMON, "model_path": draft_path, "batch_size": 1, "isl": 4000, "osl": 2}
        )
        generation = _tpot("static_gen", **{**COMMON, "model_path": draft_path, "batch_size": 7, "isl": 4032, "osl": 2})
        draft_costs.append(prefill.get_result_dict()["ttft"] / math.ceil(4000 / 128) + 3 * generation)
    assert tpots[1] > tpots[0]
    assert tpots[1] - tpots[0] == pytest.approx((draft_costs[1] - draft_costs[0]) / 2.8, rel=1e-10)
