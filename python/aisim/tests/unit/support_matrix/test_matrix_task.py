# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin the worker topologies and model configurations the FPE planner gets for a matrix cell.

The expected values were recorded on the shipped perf data from the AIC ``Task`` that
``MatrixTask`` replaced, so a change here is a change of what the FPE matrix probes.
"""

import json
import os
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest
from tools.support_matrix import support_matrix
from tools.support_matrix.fpe_support_matrix import STATUS_BUILD_FAILED, build_probe_plans
from tools.support_matrix.support_matrix import (
    MatrixTask,
    SupportMatrix,
    TestConstraints,
    _get_test_constraints,
)

from aisim_core.data.default_systems import default_systems_path
from aisim_core.sdk import common, perf_database
from aisim_core.sdk.deepseek_v41 import MODEL_PATH as DSV41
from aisim_core.sdk.models import get_model
from aisim_core.sdk.operations.base import resolve_op_data_path
from aisim_core.sdk.utils import get_model_config_from_model_path

pytestmark = pytest.mark.unit

GB200_TRTLLM = ("gb200", "trtllm", "1.4.0rc2")
GB200_VLLM = ("gb200", "vllm", "0.30.0")
H200_SGLANG = ("h200_sxm", "sglang", "0.5.23")

FUSED = [1, 2, 4, 8, 16]
TO_32 = [*FUSED, 32]
TO_64 = [*TO_32, 64]
TO_128 = [*TO_64, 128]
CP = [1, 2, 4, 8]

# (model, cell, mode, role) -> (topology count, distinct [tp, pp, dp, moe_tp, moe_ep, cp] sizes, outcomes).
# An outcome is "gemm/moe/kvcache/fmha[ context+generation comm backend]" or the error a topology raises.
CELLS = {
    # Dense model: one TP ladder, 16 wide on GB200, with the prefill-CP sweep on SGLang.
    ("Qwen/Qwen3-32B", GB200_TRTLLM, "agg", "agg"): (
        5,
        [FUSED, [1], [1], [1], [1], [1]],
        {"bfloat16/bfloat16/bfloat16/bfloat16": 5},
    ),
    ("Qwen/Qwen3-32B", H200_SGLANG, "agg", "agg"): (
        10,
        [CP, [1], [1], [1], [1], CP],
        {"bfloat16/bfloat16/bfloat16/bfloat16": 10},
    ),
    # Muse on SGLang: no topology mixes attention TP with CP.
    ("meta-models/Muse-Glimmer-30B", H200_SGLANG, "agg", "agg"): (
        7,
        [CP, [1], [1], [1], [1], CP],
        {"bfloat16/bfloat16/bfloat16/bfloat16": 7},
    ),
    # MoE with large-EP data: multi-node EP ladder, PP=2 workers on Blackwell, and an inferred
    # fp8 FMHA that falls back to bfloat16 on the roles that run context attention.
    ("deepseek-ai/DeepSeek-V3.2", GB200_TRTLLM, "agg", "agg"): (
        73,
        [FUSED, [1, 2], TO_64, FUSED, TO_64, [1]],
        {
            "fp8_block/fp8_block/fp8/bfloat16": 47,
            "fp8_block/fp8_block/fp8/bfloat16 nvlink_two_sided+nvlink_two_sided": 2,
            "fp8_block/fp8_block/fp8/bfloat16 trtllm_deepep_ht+trtllm_deepep_ll": 9,
            "ValueError": 11,
            "PerfDataNotAvailableError": 4,
        },
    ),
    ("deepseek-ai/DeepSeek-V3.2", GB200_TRTLLM, "disagg", "prefill"): (
        63,
        [FUSED, [1, 2], TO_32, FUSED, TO_32, [1]],
        {
            "fp8_block/fp8_block/fp8/bfloat16": 44,
            "fp8_block/fp8_block/fp8/bfloat16 nvlink_two_sided+nvlink_two_sided": 2,
            "fp8_block/fp8_block/fp8/bfloat16 trtllm_deepep_ht+trtllm_deepep_ll": 7,
            "ValueError": 6,
            "PerfDataNotAvailableError": 4,
        },
    ),
    ("deepseek-ai/DeepSeek-V3.2", GB200_TRTLLM, "disagg", "decode"): (
        73,
        [FUSED, [1, 2], TO_64, FUSED, TO_64, [1]],
        {
            "fp8_block/fp8_block/fp8/fp8": 47,
            "fp8_block/fp8_block/fp8/fp8 nvlink_two_sided+nvlink_two_sided": 2,
            "fp8_block/fp8_block/fp8/fp8 trtllm_deepep_ht+trtllm_deepep_ll": 9,
            "ValueError": 11,
            "PerfDataNotAvailableError": 4,
        },
    ),
    # SGLang large EP: the CP sweep stays off the decode worker, and a topology that resolves
    # DeepEP takes the fp8_block FMHA of the large-EP attention tables.
    ("deepseek-ai/DeepSeek-R1", H200_SGLANG, "agg", "agg"): (
        315,
        [FUSED, [1], TO_64, FUSED, TO_64, CP],
        {
            "fp8_block/fp8_block/fp8/bfloat16": 200,
            "fp8_block/fp8_block/fp8/fp8_block deepep_ht+deepep_ll": 60,
            "ValueError": 55,
        },
    ),
    ("deepseek-ai/DeepSeek-R1", H200_SGLANG, "disagg", "decode"): (
        105,
        [FUSED, [1], TO_64, FUSED, TO_64, [1]],
        {
            "fp8_block/fp8_block/fp8/fp8": 71,
            "fp8_block/fp8_block/fp8/fp8_block deepep_ht+deepep_ll": 19,
            "ValueError": 15,
        },
    ),
    # vLLM has no static multi-node ladder: it is the EP sizes the data covers.
    ("deepseek-ai/DeepSeek-R1", GB200_VLLM, "agg", "agg"): (
        44,
        [FUSED, [1], TO_128, FUSED, TO_128, [1]],
        {
            "fp8_block/fp8_block/fp8/bfloat16": 17,
            "fp8_block/fp8_block/fp8/bfloat16 deepep_ht+deepep_ll": 27,
        },
    ),
    # Native FP4 weights run as weight-only FP4 off Blackwell.
    ("nvidia/DeepSeek-V3.2-NVFP4", H200_SGLANG, "agg", "agg"): (
        135,
        [FUSED, [1], FUSED, FUSED, FUSED, CP],
        {"nvfp4_wo/nvfp4_wo/fp8/fp8": 121, "PerfDataNotAvailableError": 14},
    ),
    # GPT-OSS experts run as MXFP4 weights with MXFP8 activations on Blackwell TRT-LLM only.
    ("openai/gpt-oss-120b", GB200_TRTLLM, "agg", "agg"): (
        29,
        [FUSED, [1], FUSED, FUSED, FUSED, [1]],
        {"bfloat16/w4a8_mxfp4_mxfp8/bfloat16/bfloat16": 23, "PerfDataNotAvailableError": 4, "ValueError": 2},
    ),
    ("openai/gpt-oss-120b", GB200_VLLM, "agg", "agg"): (
        29,
        [FUSED, [1], FUSED, FUSED, FUSED, [1]],
        {"bfloat16/w4a16_mxfp4/bfloat16/bfloat16": 20, "PerfDataNotAvailableError": 9},
    ),
}


def _create_task(model, cell, mode):
    system, backend, version = cell
    return SupportMatrix._create_task(
        mode=mode,
        model=model,
        system=system,
        backend=backend,
        version=version,
        constraints=_get_test_constraints(model),
        database_mode="SILICON",
    )


@pytest.mark.parametrize(
    ("model", "cell", "mode", "role"),
    CELLS,
    ids=[f"{model.split('/')[-1]}-{'-'.join(cell)}-{role}" for model, cell, _mode, role in CELLS],
)
def test_matrix_cell_topologies_and_model_configs(model, cell, mode, role):
    task = _create_task(model, cell, mode)
    topologies = [tuple(choice) for choice in task.iter_parallel(role)]
    outcomes = Counter()
    for topology in topologies:
        try:
            config = task.build_model_config(role=role, parallel=topology)
        except Exception as error:
            outcomes[type(error).__name__] += 1
            continue
        quant_modes = (
            config.gemm_quant_mode,
            config.moe_quant_mode,
            config.kvcache_quant_mode,
            config.fmha_quant_mode,
        )
        outcome = "/".join(quant_mode.name for quant_mode in quant_modes)
        if config.moe_comm_backend:
            outcome += " " + "+".join(config.moe_comm_backend[phase] for phase in sorted(config.moe_comm_backend))
        outcomes[outcome] += 1

    sizes = [sorted(set(dimension)) for dimension in zip(*topologies, strict=True)]
    assert (len(topologies), sizes, dict(outcomes)) == CELLS[model, cell, mode, role]


def test_large_ep_topology_resolves_deepep_and_the_one_gpu_topology_stays_fused():
    # The outcome counts of a cell survive a swap between two of its topologies, so pin two.
    task = _create_task("deepseek-ai/DeepSeek-R1", H200_SGLANG, "agg")
    large_ep = task.build_model_config(role="agg", parallel=(1, 1, 16, 1, 16, 1))
    fused = task.build_model_config(role="agg", parallel=(1, 1, 1, 1, 1, 1))
    assert large_ep.moe_comm_backend == {"context": "deepep_ht", "generation": "deepep_ll"}
    assert not fused.moe_comm_backend


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_native_fp4_deepseek_v4_is_rejected_on_hopper(mode):
    with pytest.raises(ValueError, match=r"not supported on Hopper systems\. Use sgl-project/DeepSeek-V4-Pro-FP8"):
        _create_task("deepseek-ai/DeepSeek-V4-Pro", H200_SGLANG, mode)


# total_gpus -> (roles, planning status, planning error) of each plan of a dense cell. Disaggregated
# serving needs two workers: under that budget the mode is one failed row, never a worker topology.
SMALL_BUDGETS = {
    1: [
        (("agg",), "", ""),
        (("prefill", "decode"), STATUS_BUILD_FAILED, "total_gpus must be greater than 2 for disagg, got 1"),
    ],
    0: [(("prefill", "decode"), STATUS_BUILD_FAILED, "total_gpus must be greater than 2 for disagg, got 0")],
    -1: [
        (("agg",), STATUS_BUILD_FAILED, "total_gpus of agg must be no smaller than 0, got -1"),
        (("prefill", "decode"), STATUS_BUILD_FAILED, "total_gpus must be greater than 2 for disagg, got -1"),
    ],
}


@pytest.mark.parametrize("total_gpus", SMALL_BUDGETS)
def test_gpu_budget_under_the_minimum_fails_the_serving_mode(total_gpus):
    system, backend, version = GB200_TRTLLM
    plans = build_probe_plans(
        models={"Qwen/Qwen3-32B"},
        systems={system},
        backends={backend},
        backend_versions={version},
        constraints_for_model=lambda _model: TestConstraints(
            total_gpus=total_gpus, isl=256, osl=256, prefix=128, ttft=1500.0, tpot=50.0
        ),
    )
    rows = [(plan.roles, plan.planning_status, plan.planning_error_message) for plan in plans]
    assert rows == SMALL_BUDGETS[total_gpus]


# ---------------------------------------------------------------------------
# Resolution rules of one cell. These cases were pinned on the AIC ``Task`` and moved here with
# their expected values when ``MatrixTask`` took over its resolution.
# ---------------------------------------------------------------------------

# A GPU budget that clamps nothing (the old ``Task`` took ``None`` for "no budget").
NO_GPU_BUDGET = 10**6

BF16, FP8 = common.FMHAQuantMode.bfloat16, common.FMHAQuantMode.fp8
W4A8 = common.MoEQuantMode.w4a8_mxfp4_mxfp8
W4A8_TRTLLM = common.MoEQuantMode.w4a8_mxfp4_mxfp8_trtllm
GPT_OSS = "openai/gpt-oss-120b"
DSV3 = "deepseek-ai/DeepSeek-V3"
DSV32 = "deepseek-ai/DeepSeek-V3.2"
DSV4_RED_HAT = str(
    Path(__file__).resolve().parents[2] / "fixtures" / "support_matrix" / "RedHatAI--DeepSeek-V4-Flash-NVFP4-FP8"
)
DSR1 = "deepseek-ai/DeepSeek-R1"
QWEN3_32B = "Qwen/Qwen3-32B"
QWEN3_235B = "Qwen/Qwen3-235B-A22B"
QWEN3_FP8 = "Qwen/Qwen3-32B-FP8-Static-PerTensor"
NEMOTRON_ULTRA = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"


@pytest.fixture
def raw_versions(monkeypatch):
    """Let a case pin a data coordinate that is not a version slot (or no data at all)."""
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")


def _task(model, system, backend, version=None, *, mode="agg", total_gpus=NO_GPU_BUDGET, database_mode="SILICON"):
    """A matrix task on the newest packaged version of the backend, unless the case names one."""
    version = version or perf_database.get_latest_database_version(system=system, backend=backend)
    identity = dict(model_path=model, system_name=system, backend_name=backend, backend_version=version)
    if mode == "disagg":
        identity = {f"{role}_{name}": value for role in ("prefill", "decode") for name, value in identity.items()}
    return MatrixTask(
        serving_mode=mode, total_gpus=total_gpus, database_mode=database_mode, transfer_policy=None, **identity
    )


def _fmha(task, role="agg"):
    return task._quant[role]["fmha_quant_mode"]


def _moe(task, role="agg"):
    return task._quant[role]["moe_quant_mode"]


def test_moe_model_resolves_identity_and_default_search_lists():
    task = _task(DSV3, "h200_sxm", "trtllm", total_gpus=8)
    assert task._is_moe is True
    assert task._family == "DEEPSEEK"
    assert task._lists["agg"]["tp_list"] == [1, 2, 4, 8, 16]
    assert task._lists["agg"]["pp_list"] == [1]


def test_quant_modes_come_from_the_checkpoint():
    # DeepSeek-V3 is fp8_block in its Hugging Face config.
    assert _task(DSV3, "h200_sxm", "trtllm")._quant["agg"]["gemm_quant_mode"] == common.GEMMQuantMode.fp8_block


def test_kimi_k31_unspecified_kv_resolves_to_fp8(tmp_path):
    # The synthetic K3.1 checkpoint of sdk/models/test_kimi_k31.py: the bundled K3 config plus a DSA indexer.
    raw = deepcopy(get_model_config_from_model_path("moonshotai/Kimi-K3")["raw_config"])
    raw["architectures"] = ["KimiK31ForConditionalGeneration"]
    raw["model_type"] = "kimi_k31"
    raw["text_config"]["dsa_config"] = {
        "dsa_layers": list(raw["text_config"]["linear_attn_config"]["full_attn_layers"]),
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_num_heads": 32,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    }
    (tmp_path / "config.json").write_text(json.dumps(raw))
    task = _task(str(tmp_path), "b300_sxm", "sglang")
    assert task._quant["agg"]["kvcache_quant_mode"] == common.KVCacheQuantMode.fp8


def test_qwen36_inferred_gemm_provenance_reaches_the_mixed_precision_split():
    model = "nvidia/Qwen3.6-27B-NVFP4"
    task = _task(model, "gb300", "sglang", "next", total_gpus=32)
    model_config = task.build_model_config(role="agg", parallel=[1, 1, 1, 1, 1, 1])
    built = get_model(model, model_config, "sglang")
    by_name = {op._name: op for op in built.context_ops + built.generation_ops}

    assert model_config._gemm_quant_mode_is_explicit is False
    assert by_name["context_gdn_in_proj_gemm"]._quant_mode == common.GEMMQuantMode.fp8_static
    assert by_name["context_gdn_gate_ffn1_gemm"]._quant_mode == common.GEMMQuantMode.w4a16_nvfp4


def test_deepseek_prefill_downgrades_decode_keeps_fp8_fmha():
    """The packaged context_mla tables have no fp8 slice, so the prefill role falls back to
    bfloat16 FMHA. No generation table is keyed on FMHA, so decode keeps the checkpoint's fp8."""
    task = _task(DSV3, "h200_sxm", "sglang", mode="disagg")
    assert _fmha(task, "prefill") == BF16
    assert _fmha(task, "decode") == FP8
    assert task._fmha_from_data == {"prefill"}


def test_fmha_data_fallback_needs_a_bfloat16_slice_to_fall_back_to():
    # a100 has no fp8 hardware, and under the checkpoint's fp8 KV cache no slice can serve at
    # all: the inferred fp8 is kept, so the gap is reported instead of hidden.
    assert _fmha(_task(QWEN3_FP8, "a100_sxm", "sglang")) == FP8
    # A platform with fp8 data keeps fp8.
    assert _fmha(_task(QWEN3_FP8, "h200_sxm", "trtllm")) == FP8


def test_fmha_data_fallback_without_bf16_slice_left_untouched(monkeypatch):
    """A context table with FMHA data but neither an fp8 nor a bfloat16 slice (large-EP tables
    carry only fp8_block) gives nothing safe to fall back to: the inferred fp8 stays."""
    monkeypatch.setattr(perf_database, "context_fmha_supported_modes", lambda *args, **kwargs: ["fp8_block"])
    task = _task(QWEN3_FP8, "a100_sxm", "sglang")
    assert _fmha(task) == FP8
    assert task._fmha_from_data == set()


@pytest.mark.parametrize("model", [DSV32, "deepseek-ai/DeepSeek-V4-Pro"])
def test_deepseek_v32_v4_context_fmha_downgrade_is_data_driven(model):
    """The dsa / dsv4 context module tables of sglang on b200 carry only bfloat16 slices: the
    data fallback decides, not a model rule. Decode keeps the fp8 label."""
    task = _task(model, "b200_sxm", "sglang", mode="disagg")
    assert _fmha(task, "prefill") == BF16
    assert _fmha(task, "decode") == FP8


def test_trtllm_fp8_profiles_keep_the_inferred_fp8_fmha(raw_versions):
    assert _fmha(_task(DSV3, "h200_sxm", "trtllm", "1.3.0rc20")) == FP8


@pytest.mark.parametrize("model", ["deepseek-ai/DeepSeek-V4-Pro", "deepseek-ai/DeepSeek-V4-Flash"])
def test_dsv4_native_sglang_moe_remap(model):
    """Native DeepSeek-V4 on sglang runs its experts on the arch-specific kernel on Blackwell
    and is rejected on Hopper; other backends and the FP8 requants are exempt."""
    assert _moe(_task(model, "b200_sxm", "sglang")) == W4A8_TRTLLM
    with pytest.raises(ValueError, match="native FP4 routed-expert"):
        _task(model, "h200_sxm", "sglang")
    assert _moe(_task(model, "b200_sxm", "trtllm")) != W4A8_TRTLLM
    assert _moe(_task("sgl-project/DeepSeek-V4-Flash-FP8", "b200_sxm", "sglang")) != W4A8_TRTLLM


@pytest.mark.parametrize(
    ("model", "replacement"),
    [
        ("nvidia/DeepSeek-V4-Flash-NVFP4", "sgl-project/DeepSeek-V4-Flash-FP8"),
        ("nvidia/DeepSeek-V4-Pro-NVFP4", "sgl-project/DeepSeek-V4-Pro-FP8"),
    ],
)
def test_dsv4_nvfp4_exports_get_the_curated_hopper_rejection(model, replacement):
    """The ModelOpt NVFP4 exports carry the same native FP4 routed-expert weights, so a Hopper
    cell gets the use-the-FP8-build redirect, not a missing-data error downstream."""
    with pytest.raises(ValueError, match="native FP4 routed-expert") as error:
        _task(model, "h200_sxm", "sglang")
    assert replacement in str(error.value)


def test_dsv4_third_party_fp4_sglang_moe_remap_on_hopper():
    """Third-party FP4-expert DSV4 checkpoints are remapped by their expert dtype, not by path."""
    assert _moe(_task(DSV4_RED_HAT, "h200_sxm", "sglang")) == common.MoEQuantMode.w4a16_mxfp4_cutlass
    assert _moe(_task(DSV4_RED_HAT, "b200_sxm", "sglang")) == W4A8_TRTLLM
    # FP8-only requants (no FP4 expert dtype) are not remapped.
    fp8_requant = _moe(_task("sgl-project/DeepSeek-V4-Flash-FP8", "h200_sxm", "sglang"))
    assert fp8_requant not in (common.MoEQuantMode.w4a16_mxfp4_cutlass, W4A8_TRTLLM)


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(DSV4_RED_HAT, id="RedHatAI/DeepSeek-V4-Flash-NVFP4-FP8"),
        "sgl-project/DeepSeek-V4-Flash-FP8",
        "deepseek-ai/DeepSeek-V4-Flash",
    ],
)
def test_dsv4_fp8_kvcache_enforced(model):
    task = _task(model, "b200_sxm", "trtllm")
    assert task._quant["agg"]["kvcache_quant_mode"] == common.KVCacheQuantMode.fp8


@pytest.mark.parametrize(
    ("backend", "version", "expected_moe"),
    [
        # vLLM executes these experts on the w4a4 nvfp4 lane; TRT-LLM keeps the weight-only mode.
        ("vllm", "0.24.0", common.MoEQuantMode.nvfp4),
        ("trtllm", "1.3.0rc20", common.MoEQuantMode.w4a16_nvfp4),
    ],
)
def test_lightning_moe_resolves_to_the_backend_execution_lane(raw_versions, backend, version, expected_moe):
    task = _task("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4", "b200_sxm", backend, version)
    assert _moe(task) == expected_moe


def test_nvfp4_remapped_to_nvfp4_wo_on_hopper():
    task = _task(NEMOTRON_ULTRA, "h100_sxm", "trtllm")
    assert task._quant["agg"]["gemm_quant_mode"] == common.GEMMQuantMode.nvfp4_wo
    assert _moe(task) == common.MoEQuantMode.nvfp4_wo


def test_nvfp4_preserved_on_blackwell():
    task = _task(NEMOTRON_ULTRA, "b200_sxm", "trtllm")
    assert task._quant["agg"]["gemm_quant_mode"] == common.GEMMQuantMode.nvfp4
    assert _moe(task) == common.MoEQuantMode.nvfp4


@pytest.mark.usefixtures("raw_versions")
class TestGptOssBlackwellPromotion:
    """GPT-OSS on TRT-LLM runs its experts as MXFP4 weights with MXFP8 activations on a
    Blackwell-class system. ``dummy`` names a version without data: the rule needs none."""

    @pytest.mark.parametrize("system", ["b200_sxm", "b300_sxm", "gb200", "gb300"])
    def test_promotes_on_every_blackwell_system(self, system):
        assert _moe(_task(GPT_OSS, system, "trtllm", "dummy", total_gpus=8)) == W4A8

    def test_no_promotion_on_non_blackwell(self):
        assert _moe(_task(GPT_OSS, "h200_sxm", "trtllm", "dummy", total_gpus=8)) != W4A8

    def test_no_promotion_for_non_gptoss_model(self):
        assert _moe(_task(QWEN3_32B, "b200_sxm", "trtllm", "dummy", total_gpus=8)) != W4A8

    def test_no_promotion_on_non_trtllm_backend(self):
        assert _moe(_task(GPT_OSS, "b200_sxm", "vllm", "dummy", total_gpus=8)) != W4A8

    def test_disagg_promotes_both_roles(self):
        task = _task(GPT_OSS, "b200_sxm", "trtllm", "dummy", mode="disagg", total_gpus=16)
        assert _moe(task, "prefill") == W4A8
        assert _moe(task, "decode") == W4A8


def test_total_gpus_budget_filters_the_gpu_lists():
    task = _task(QWEN3_32B, "gb200", "trtllm", total_gpus=4)
    assert all(n <= 4 for n in task._lists["agg"]["num_gpu_list"])
    assert task._lists["agg"]["num_gpu_list"]  # not emptied
    disagg = _task(QWEN3_32B, "h200_sxm", "trtllm", mode="disagg", total_gpus=8)
    assert all(n <= 8 for n in disagg._lists["prefill"]["num_gpu_list"])
    assert all(n <= 8 for n in disagg._lists["decode"]["num_gpu_list"])


def test_large_pipeline_parallel_augments_dsv32_blackwell_defaults():
    """DeepSeek-V3.2 on Blackwell with at least 16 GPUs also gets PP=2 / TP=8 / 16-GPU workers."""
    lists = _task(DSV32, "b200_sxm", "trtllm", total_gpus=64)._lists["agg"]
    assert 16 in lists["num_gpu_list"]
    assert 8 in lists["tp_list"]
    assert 2 in lists["pp_list"]
    # Not applied below 16 GPUs, nor off Blackwell.
    assert 2 not in _task(DSV32, "b200_sxm", "trtllm", total_gpus=8)._lists["agg"]["pp_list"]
    assert 2 not in _task(DSV32, "h200_sxm", "trtllm", total_gpus=64)._lists["agg"]["pp_list"]


def test_sglang_agg_default_moe_ep_search():
    """The fused SGLang default search includes moe_ep > 1 (Qwen3 has no large-EP data here)."""
    lists = _task(QWEN3_235B, "h200_sxm", "sglang")._lists["agg"]
    assert lists["moe_tp_list"] == [1, 2, 4, 8, 16]
    assert lists["moe_ep_list"] == [1, 2, 4, 8, 16]


def test_decode_prefill_cp_defaults_to_one():
    task = _task(DSV3, "h200_sxm", "sglang", mode="disagg", total_gpus=32)
    assert task._lists["decode"]["cp_list"] == [1]


def test_default_cp_list_follows_the_family_capability(monkeypatch):
    """Any family whose model class supports CP on a backend sweeps it there (SGLang only)."""

    def cp_list(family, cell):
        monkeypatch.setattr(support_matrix, "get_model_family", lambda model: family)
        return _create_task(QWEN3_32B, cell, "agg")._lists["agg"]["cp_list"]

    for family in ("DEEPSEEKV32", "DEEPSEEKV4", "LLAMA", "GPT", "MOE", "GEMMA4MIX", "HYBRIDMOE"):
        assert cp_list(family, H200_SGLANG) == [1, 2, 4, 8], family
    assert cp_list("DEEPSEEKV32", GB200_TRTLLM) == [1]
    assert cp_list("LLAMA", GB200_TRTLLM) == [1]
    # An unknown family falls back to [1].
    assert cp_list("NOT_A_REAL_FAMILY", H200_SGLANG) == [1]


@pytest.mark.parametrize("backend", ["sglang", "vllm", "trtllm"])
@pytest.mark.parametrize("total_gpus", [4, 32])
def test_deepseek_v41_enumerates_matching_moe_parallel_widths(backend, total_gpus):
    task = _task(DSV41, "gb300", backend, total_gpus=total_gpus, database_mode="SOL")
    assert task._family == "DEEPSEEKV41"
    assert task._is_moe
    parallel = [tuple(choice) for choice in task.iter_parallel("agg")]
    assert (4, 1, 1, 1, 4, 1) in parallel
    assert all(tp * dp * cp == moe_tp * moe_ep for tp, _, dp, moe_tp, moe_ep, cp in parallel)


def test_muse_sglang_default_sweep_keeps_tensor_and_context_parallelism_separate():
    task = _task("meta-models/Muse-Glimmer-30B", "b300_sxm", "sglang", "0.5.14", total_gpus=32)
    parallel = list(task.iter_parallel("agg"))
    assert [8, 1, 1, 1, 1, 1] in parallel
    assert [1, 1, 1, 1, 1, 8] in parallel
    assert all(cp == 1 or (tp == 1 and dp == 1) for tp, _pp, dp, _moe_tp, _moe_ep, cp in parallel)


def test_database_mode_is_forwarded_to_view_loader(monkeypatch):
    calls = []
    database = object()

    def fake_get_database_view(*args, **kwargs):
        calls.append((args, kwargs))
        return database

    monkeypatch.setattr(perf_database, "get_database_view", fake_get_database_view)
    empirical = _task(DSV3, "h200_sxm", "trtllm", "1.3.0rc10", database_mode="EMPIRICAL")
    assert empirical._database() is database
    assert calls[-1][0] == ("h200_sxm", "trtllm", "1.3.0rc10")
    assert calls[-1][1]["database_mode"] == "EMPIRICAL"
    assert calls[-1][1]["allow_missing_data"] is True

    silicon = _task(DSV3, "h200_sxm", "trtllm", "1.3.0rc10", database_mode="SILICON")
    assert silicon._database() is database
    assert calls[-1][1]["database_mode"] == "SILICON"
    assert calls[-1][1]["allow_missing_data"] is False


# ---------------------------------------------------------------------------
# Large EP rides the default search: the perf data alone decides which topologies take a MoE
# communication backend.
# ---------------------------------------------------------------------------


@pytest.fixture
def h200_large_ep_data_present():
    system_data_root = str(Path(default_systems_path()) / "data" / "h200_sxm")
    paths = [
        resolve_op_data_path(system_data_root, "sglang", "0.5.6.post2", filename)
        for filename in (
            "wideep_deepep_normal_perf.parquet",
            "wideep_deepep_ll_perf.parquet",
            "wideep_context_moe_perf.parquet",
            "wideep_generation_moe_perf.parquet",
        )
    ]
    if not all(os.path.exists(path) for path in paths):
        pytest.skip("shipped h200_sxm sglang wideEP parquets not present")


def test_deepseek_r1_default_search_explores_large_ep(raw_versions, h200_large_ep_data_present):
    """Positive control: the shipped data covers the DeepSeek-R1 shape, so the default search
    offers large-EP topologies and resolves the DeepEP pair per phase."""
    task = _task(DSR1, "h200_sxm", "sglang", "0.5.14")
    assert 64 in task._lists["agg"]["moe_ep_list"]
    assert 64 in task._lists["agg"]["num_gpu_list"]

    topologies = [tuple(topology) for topology in task.iter_parallel("agg")]
    large = [topology for topology in topologies if task._is_large_ep("agg", topology)]
    assert large, "shipped coverage must yield large-EP topologies"
    assert len(large) < len(topologies), "the same task must keep exploring the fused regime"
    for topology in large:
        assert topology[3] == 1, topology  # moe_tp == 1 by the rule
        assert topology[4] > 1, topology
        config = task.build_model_config(role="agg", parallel=topology)
        assert config.moe_comm_backend == {"context": "deepep_ht", "generation": "deepep_ll"}, topology
        # The node width the large-EP graph needs is set together with the backend.
        assert config.num_gpus_per_node == 8


def test_qwen3_no_coverage_control_stays_fully_fused(raw_versions, h200_large_ep_data_present):
    """Negative control: same system, backend and tables, but no rows for the Qwen3-235B shape.
    The task keeps the fused defaults and no topology takes a communication backend."""
    task = _task(QWEN3_235B, "h200_sxm", "sglang", "0.5.14")
    assert task._coverage == {}
    assert task._lists["agg"]["moe_ep_list"] == [1, 2, 4, 8, 16]
    assert task._lists["agg"]["num_gpu_list"] == [1, 2, 4, 8, 16]

    topologies = [tuple(topology) for topology in task.iter_parallel("agg")]
    assert topologies
    assert not any(task._is_large_ep("agg", topology) for topology in topologies)
    assert task.build_model_config(role="agg", parallel=topologies[0]).moe_comm_backend is None


def test_trtllm_dp1_tep_topologies_stay_fused(raw_versions):
    """A dp=1 TEP topology cannot build a TRT-LLM large-EP model (it needs attention DP > 1),
    so it stays fused across the default search instead of failing in model construction."""
    task = _task("nvidia/DeepSeek-V3.1-NVFP4", "gb200", "trtllm", "1.3.0rc10", total_gpus=64)
    assert task._is_large_ep("agg", (2, 1, 1, 1, 2, 1)) is False
    assert task.build_model_config(role="agg", parallel=(2, 1, 1, 1, 2, 1)).moe_comm_backend is None
    # dp > 1 resolves from the shipped gb200 nvfp4 large-EP coverage.
    assert task._is_large_ep("agg", (1, 1, 2, 1, 2, 1)) is True
    assert task.build_model_config(role="agg", parallel=(1, 1, 2, 1, 2, 1)).moe_comm_backend is not None
    large = [topology for topology in task.iter_parallel("agg") if task._is_large_ep("agg", topology)]
    assert large
    assert all(topology[2] > 1 for topology in large), large
