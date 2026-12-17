# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next graph, precision, MTP and memory contracts.

The Qwen checkpoints are gated under the Qwen Community License and are not
vendored; these tests write a synthetic config with the published geometry.
"""

import json
import os
import re
from collections import Counter

import pyarrow.parquet as pq
import pytest

import aisim_core._native as core
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel, common, engine
from aisim_core.sdk.config import ModelConfig
from aisim_core.sdk.memory import capacity_prices_speculative_depth
from aisim_core.sdk.models import get_model
from aisim_core.sdk.models.qwen4_exp_sglang import SGLANG_STATE_POOL_SHARE, Qwen4ExpSglangModel, ple_table_rows
from aisim_core.sdk.operations.base import resolve_op_data_path
from aisim_core.sdk.perf_database import get_database_view
from aisim_core.sdk.rust_engine_step import estimate_mixed_step_breakdown_with_rust

pytestmark = pytest.mark.unit

LAYERS = 48
# PREFILL_HOST_EXPOSED and the b200_sxm rows of PREFILL_LAUNCH_COST in qwen38.rs.
PREFILL_HOST_EXPOSED = 0.182
B200_TP1_US = 20.4e-3
# B200 TP1 eager prefill (``--cuda-graph-backend-prefill disabled``): launches below
# and at or above 128 tokens, and ms per launch (Rust PREFILL_EAGER_LAUNCH_COST).
B200_TP1_EAGER = (2971, 3008, 40.0e-3)
B200_TP2_US = 25.0e-3


def _text_config(**overrides):
    config = {
        "hidden_size": 2560,
        "num_hidden_layers": LAYERS,
        "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(LAYERS)],
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mamba_ssm_dtype": "float32",
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hc_count": 4,
        "hc_lowrank": 320,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2560,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 20_000_000,
        "split_ngram_parts": 128,
        "make_ngram_vocab_size_divisible_by": 128,
        "mtp_num_hidden_layers": 1,
        "mtp": {"layer_types": ["full_attention"], "num_hidden_layers": 1},
        "rms_norm_eps": 1e-6,
    }
    config.update(overrides)
    return config


VISION = {
    "depth": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 4,
    "out_hidden_size": 2560,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 2304,
    "hidden_act": "gelu_pytorch_tanh",
    "deepstack_visual_indexes": [],
}

FP8_QUANT = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
    "modules_to_not_convert": [
        "lm_head",
        "model.language_model.embed_tokens",
        *[f"model.language_model.layers.{i}.linear_attn.in_proj_qkv" for i in range(LAYERS)],
        *[f"model.language_model.layers.{i}.self_attn.q_proj" for i in range(LAYERS)],
        *[f"model.language_model.layers.{i}.mlp.shared_expert.gate_proj" for i in range(LAYERS)],
        *[f"model.language_model.layers.{i}.mlp.gate" for i in range(LAYERS)],
    ],
}

# Synthetic ModelOpt NVFP4 layout: experts quantized; attention, GDN, shared
# experts and the whole MTP head excluded.
NVFP4_RADIX_QUANT = {
    "quant_method": "modelopt",
    "quant_algo": "NVFP4",
    "config_groups": {"group_0": {"targets": ["Linear"]}},
    "ignore": ["mtp.*", "*.self_attn.*", "*.linear_attn.*", "*.mlp.shared_expert.*", "lm_head"],
}


@pytest.fixture
def checkpoint(tmp_path):
    def write(quant=FP8_QUANT, text=None, vision=VISION, name="ckpt", hf_quant=None):
        path = tmp_path / name
        path.mkdir()
        if hf_quant is not None:
            (path / "hf_quant_config.json").write_text(json.dumps(hf_quant))
        config = {
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "text_config": text or _text_config(),
        }
        if vision is not None:
            config["vision_config"] = vision
        if quant is not None:
            config["quantization_config"] = quant
        (path / "config.json").write_text(json.dumps(config))
        return str(path)

    return write


def build(path, tp=2, ep=1, nextn=0, **kwargs):
    moe_tp = tp // ep
    config = ModelConfig(tp_size=tp, moe_tp_size=moe_tp, moe_ep_size=ep, nextn=nextn, **kwargs)
    return get_model(path, config, "sglang")


def _specs(ops):
    return [json.loads(op._spec_json()) for op in ops]


def _kinds(ops, kind):
    return [spec[kind] for spec in _specs(ops) if kind in spec]


def test_fp8_checkpoint_graph_replaces_attention_norms_and_adds_modules(checkpoint):
    model = build(checkpoint(), tp=2)
    assert isinstance(model, Qwen4ExpSglangModel)
    assert model.model_family == "QWEN4EXP"
    names = {op._name for op in model.context_ops}
    for removed in ("context_attention", "context_qkv_gemm", "context_proj_gemm", "context_gdn_norm"):
        assert removed not in names
    assert not any(name.endswith("_ffn_norm") for name in names)
    (qsa,) = _kinds(model.context_ops, "Qwen38Qsa")
    assert qsa["scale_factor"] == 12 and qsa["is_context"] and qsa["role"] == "target"
    assert (qsa["num_heads"], qsa["num_kv_heads"], qsa["head_dim"], qsa["tp_size"]) == (24, 2, 256, 2)
    assert qsa["indexer_dtype"] == "bfloat16" and qsa["kv_cache_dtype"] == "bfloat16"
    # Routed experts FP8 block; everything the checkpoint excludes stays BF16.
    assert model.config.moe_quant_mode == common.MoEQuantMode.fp8_block
    assert model._projection_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    assert model._shared_expert_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    gdn = [op for op in model.context_ops if op._name.startswith("context_gdn_") and "GDN" in type(op).__name__]
    assert {op._mamba_ssm_dtype for op in gdn} == {"float32"}
    (ple,) = _kinds(model.context_ops, "Qwen38Ple")
    assert ple["placement"] == "pinned" and ple["table_dtype"] == "float8_e4m3fn"
    assert ple["table_rows"] == 320_001_536


def test_gdn_lanes_survive_the_qwen38_graph_rewrite(checkpoint):
    """The QSA/HC/PLE rewrite keeps Qwen3.5's GDN ops and their SGLang lanes."""

    def gdn_lanes(model):
        lanes = {}

        def walk(spec):
            if isinstance(spec, dict):
                if isinstance(spec.get("Gdn"), dict):
                    lanes.setdefault(spec["Gdn"]["phase"], []).append(spec["Gdn"]["linear_attention_backend"])
                for child in spec.values():
                    walk(child)
            elif isinstance(spec, list):
                for child in spec:
                    walk(child)

        walk(_specs([*model.context_ops, *model.generation_ops]))
        return lanes

    path = checkpoint()
    lanes = gdn_lanes(
        build(
            path,
            tp=2,
            nextn=1,
            linear_attention_prefill_backend="flashinfer",
            linear_attention_decode_backend="triton",
        )
    )
    # With MTP the decode GDN kernels are target-verify ops that keep the decode lane.
    assert lanes == {"context": ["flashinfer", "flashinfer"], "verify": ["triton", "triton"]}
    assert gdn_lanes(build(path, tp=2)) == {"context": [None, None], "generation": [None, None]}


def _gdn_specs(ops):
    return {spec["Gdn"]["name"]: spec["Gdn"] for spec in _specs(ops) if "Gdn" in spec}


def test_mtp_target_verify_gdn_ops_carry_the_width_and_verify_lane(checkpoint):
    """With MTP the target's decode GDN kernels become SGLang target-verify ops at
    nextn + 1 tokens per request with the verify selectors; prefill, the draft and a
    graph without MTP keep their ops."""
    import pickle

    path = checkpoint()
    plain = build(path, tp=2)
    mtp = build(
        path,
        tp=2,
        nextn=3,
        linear_attention_decode_backend="flashinfer",
        linear_attention_prefill_backend="flashinfer",
        linear_attention_verify_backend="triton",
        linear_attention_replayssm_spec=True,
    )
    decode = _gdn_specs(plain.generation_ops)
    verify = _gdn_specs(mtp.generation_ops)
    assert set(decode) == set(verify) == {"generation_gdn_conv1d", "generation_gdn_recurrence"}
    for name, op in verify.items():
        assert op == dict(
            decode[name],
            phase="verify",
            linear_attention_backend="flashinfer",
            draft_tokens=4,
            linear_attention_verify_backend="triton",
            linear_attention_replayssm_spec=True,
            linear_attention_prefill_backend="flashinfer",
        )
    assert {(op["phase"], op["draft_tokens"]) for op in decode.values()} == {("generation", 0)}
    # Prefill GDN ops differ only by their lane; the draft runs no GDN layer.
    assert _gdn_specs(mtp.context_ops) == {
        name: dict(op, linear_attention_backend="flashinfer") for name, op in _gdn_specs(plain.context_ops).items()
    }
    assert not any(name.startswith("draft_") for name in _gdn_specs([*mtp.context_ops, *mtp.generation_ops]))
    (recurrence,) = [op for op in mtp.generation_ops if op._name == "generation_gdn_recurrence"]
    assert (recurrence._phase, recurrence._draft_tokens) == ("verify", 4)
    assert pickle.loads(pickle.dumps(recurrence))._spec_json() == recurrence._spec_json()


# The pinned SGLang 0.5.23 rows of the Qwen3.8-Flash-Next TP2 shard on h200_sxm
# (ai-dynamo/aisim-data a395fc63d0aeec25a6608bbb5ade98af1b0d1dc9,
# linear_attention/sglang/0.5.23/gdn_perf.parquet), float32 state, in ms: the verify
# rows at 8 requests x 4 tokens and the decode rows at batch 32.
_H200_TP2_VERIFY_REPLAYSSM = 0.010757440328598022
_H200_TP2_VERIFY_SPLIT = 0.002919999957084656
_H200_TP2_VERIFY_CONV = 0.00413919985294342
_H200_TP2_DECODE_TRITON = 0.027743680477142336
_H200_TP2_DECODE_FUSED_CONV = 0.0028332799673080446


@pytest.mark.parametrize("nextn", [0, 3])
def test_mtp_target_verify_prices_gdn_layers_from_the_verify_rows(checkpoint, nextn):
    """H200 TP2/EP2 serves Qwen3.8 MTP with ReplaySSM verify and a float32 state (its MoE
    layout has the verify zipf rows). A decode
    step of 8 requests verifies 32 tokens: each of the 36 GDN layers costs its verify
    rows (the ReplaySSM recurrence; the projection split and the conv update) instead
    of the single-token decode rows at batch 32, which a step without MTP keeps."""
    config = ForwardPassPerfModelConfig(
        model=checkpoint(),
        system="h200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=2,
        moe_tp_size=1,
        moe_ep_size=2,
        nextn=nextn,
        database_mode="HYBRID",
        estimation_mode="op_level",
        fallback_policy="deny",
        linear_attention_replayssm_spec=bool(nextn),
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        step = {
            "version": 1,
            "scheduled_requests": {
                "num_prefill_requests": 0,
                "sum_prefill_tokens": 0,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 32,
                "sum_decode_kv_tokens": 32 * 4096,
                "var_decode_kv_tokens": 0.0,
            },
        }
        detail = estimator.estimate_forward_pass_detailed([step])
        operations = {o["name"]: o for o in detail["ranks"][detail["max_rank"]]["operations"]}
    finally:
        estimator.close()
    recurrence, conv = operations["generation_gdn_recurrence"], operations["generation_gdn_conv1d"]
    if nextn:
        expected = (_H200_TP2_VERIFY_REPLAYSSM, _H200_TP2_VERIFY_CONV + _H200_TP2_VERIFY_SPLIT)
    else:
        expected = (_H200_TP2_DECODE_TRITON, _H200_TP2_DECODE_FUSED_CONV)
    assert recurrence["latency_ms"] == pytest.approx(36 * expected[0], rel=1e-12)
    assert conv["latency_ms"] == pytest.approx(36 * expected[1], rel=1e-12)
    assert {recurrence["source"], conv["source"]} == {"silicon"}


def test_raw_gdn_view_keeps_the_verify_width_axis():
    """The raw data plane nests verify rows by requests, then width, like context
    rows by batch, then sequence length (it keeps only float32-state rows)."""
    from aisim.sdk.perf_database import get_database
    from aisim_core.sdk.operations.mamba import GDNKernel

    db = get_database("h200_sxm", "sglang", "0.5.23")
    GDNKernel.load_data(db)
    rows = db._gdn_data["gdn_replayssm_spec_decode"]["verify"][(2560, 8, 128, 24, 128, 4)]
    assert rows[8][4]["latency"] == pytest.approx(_H200_TP2_VERIFY_REPLAYSSM, rel=1e-12)
    assert rows[8][3]["latency"] != rows[8][4]["latency"]


def test_hyper_connection_sites_follow_norm_fusion(checkpoint):
    path = checkpoint()
    fused = Counter()
    for spec in _kinds(build(path, tp=2, ep=1).generation_ops, "Qwen38Hc"):
        fused[spec["role"]] += spec["scale_factor"]
    # 2 reads and 2 writes per layer plus the final mix. The stack's first
    # read and the PLE layer's attention read are not prenormalized, and the
    # write before the PLE layer hands no norm on.
    assert fused == {
        "mix": 2,
        "mix_prenormed": 2 * LAYERS - 1,
        "combine": 1,
        "combine_and_normalize": 2 * LAYERS - 1,
    }
    unfused = Counter()
    for spec in _kinds(build(path, tp=2, ep=2).generation_ops, "Qwen38Hc"):
        unfused[spec["role"]] += spec["scale_factor"]
    assert unfused == {"mix": 2 * LAYERS + 1, "combine": 2 * LAYERS}


def test_mtp_draft_ops_price_extend_and_decodes_explicitly(checkpoint):
    model = build(checkpoint(), tp=2, nextn=3)
    # No uniform Qwen3.5 layer scaling.
    (qsa,) = [s for s in _kinds(model.generation_ops, "Qwen38Qsa") if s["name"] == "generation_qsa"]
    assert qsa["scale_factor"] == 12
    draft = [spec for spec in _specs(model.generation_ops) if json.dumps(spec).count('"draft_mtp_') > 0]
    extend_qsa = [s["Qwen38Qsa"] for s in draft if "Qwen38Qsa" in s]
    assert extend_qsa == [dict(extend_qsa[0], role="target", scale_factor=1.0)]
    decodes = [s["TokenScale"] for s in draft if "TokenScale" in s and "Qwen38Qsa" in s["TokenScale"]["op"]]
    (decode,) = decodes
    assert (decode["numerator"], decode["denominator"]) == (1, 4)
    assert decode["op"]["Qwen38Qsa"]["role"] == "mtp_draft"
    assert decode["op"]["Qwen38Qsa"]["scale_factor"] == 2
    # The draft decode's measured QSA cell is read at its depth; the target's has none.
    assert decode["op"]["Qwen38Qsa"]["draft_nextn"] == 3
    assert qsa["draft_nextn"] is None and extend_qsa[0]["draft_nextn"] is None
    # The MTP experts of the FP8 checkpoint are FP8 block (the routed MoE
    # sits inside the decode shared/routed overlap).
    assert model._mtp_moe_quant == common.MoEQuantMode.fp8_block
    overlap = [op for op in model.generation_ops if op._name == "draft_mtp_extend_moe_overlap"]
    assert len(overlap) == 1 and '"quant_mode":"fp8_block"' in overlap[0]._spec_json().replace(" ", "")
    # Draft prefill extends over the prompt.
    assert any(op._name == "draft_mtp_prefill_qsa" for op in model.context_ops)


@pytest.mark.parametrize(
    ("nextn", "kernels", "extend_ms", "decode_ms"),
    [(3, 26, 67.7e-3, 94.9e-3), (2, 26, 85.3e-3, 54.7e-3), (1, 8, 85.3e-3, 0.0)],
)
@pytest.mark.parametrize("database_mode", ["HYBRID", "SOL"])
def test_mtp_draft_graphs_price_their_framework_kernels(
    checkpoint, nextn, kernels, extend_ms, decode_ms, database_mode
):
    """Each replay of an MTP draft graph prices its framework kernels and idle gaps once:
    on SGLang 0.5.23 at nextn 3 an nsys-measured per-SKU and per-TP time (B200 TP1: 67.7 us
    per draft extend, 94.9 us per draft decode graph), at nextn 2 a CUPTI-measured one (85.3
    and 54.7 us: one replay of the draft decode graph runs its one decode). A depth without a
    cell reads the deployment's nearest measured depth (nextn 1 reads the nextn-2 draft extend
    and verify terms); a deployment without any cell prices its kernel count at the system's
    constant latency (3 us in b200_sxm.yaml). Without draft decodes (nextn 1) SGLang skips the
    18 top-k capture kernels and there is no draft decode graph. Nothing under SOL."""
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT)
    model = build(path, tp=1, nextn=nextn)
    (glue,) = [s for s in _kinds(model.generation_ops, "Qwen38MtpGraph") if s["name"] == "draft_mtp_extend_glue"]
    assert glue == {
        "name": "draft_mtp_extend_glue",
        "graph": "draft_extend",
        "tp_size": 1,
        "nextn": nextn,
        "fallback_kernels": kernels,
    }
    decode_glue = [s for s in _kinds(model.generation_ops, "Qwen38MtpGraph") if s["name"] == "draft_mtp_decode_glue"]
    expected = [8 * (nextn - 1)] if nextn > 1 else []
    assert [s["fallback_kernels"] for s in decode_glue] == expected
    assert all(s["graph"] == "draft_decode" for s in decode_glue)
    (verify_graph,) = [s for s in _kinds(model.generation_ops, "Qwen38MtpGraph") if s["graph"] == "verify"]
    assert verify_graph == {
        "name": "generation_verify_graph",
        "graph": "verify",
        "tp_size": 1,
        "nextn": nextn,
        "fallback_kernels": 0,
    }
    assert not any("glue" in op._name for op in model.context_ops)
    assert not any("glue" in op._name for op in build(checkpoint(name="plain"), tp=1, nextn=0).generation_ops)
    if database_mode == "SOL":
        extend_ms = decode_ms = 0.0
    config = ForwardPassPerfModelConfig(
        model=path,
        system="b200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=1,
        moe_tp_size=1,
        moe_ep_size=1,
        nextn=nextn,
        database_mode=database_mode,
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        for batch in (1, 8):
            step = {
                "version": 1,
                "scheduled_requests": {
                    "num_prefill_requests": 0,
                    "sum_prefill_tokens": 0,
                    "var_prefill_length": 0.0,
                    "sum_prefill_kv_tokens": 0,
                    "num_decode_requests": (nextn + 1) * batch,
                    "sum_decode_kv_tokens": (nextn + 1) * batch * 4096,
                    "var_decode_kv_tokens": 0.0,
                },
            }
            detail = estimator.estimate_forward_pass_detailed([step])
            operations = detail["ranks"][detail["max_rank"]]["operations"]
            latency = {o["name"]: o["latency_ms"] for o in operations}
            assert latency["draft_mtp_extend_glue"] == pytest.approx(extend_ms)
            assert latency.get("draft_mtp_decode_glue", 0.0) == pytest.approx(decode_ms)
            # One target-verify graph replay per verify forward. At nextn 3 B200 TP1 reads
            # it by batch (held at its 3-request value 277.4 us below, 430.2 us at 7-9
            # requests, held above); at nextn 2 the nextn-3 cell at 3-6 requests and the
            # nsys term (495.8 us) at 14-22, interpolated between (8 requests: 291.3 +
            # 204.5 * 2 / 8 us).
            # nextn 1 has no cell and reads the nextn-2 term.
            nextn2_ms = {1: 291.3e-3, 8: 342.425e-3}[batch]
            verify_ms = {3: {1: 277.4e-3, 8: 430.2e-3}[batch], 2: nextn2_ms, 1: nextn2_ms}[nextn]
            if database_mode == "SOL":
                verify_ms = 0.0
            assert latency["generation_verify_graph"] == pytest.approx(verify_ms)
    finally:
        estimator.close()


def test_composed_mixed_step_prices_the_verify_graph_once(checkpoint):
    """The agg estimator's composed step with decode requests runs one target verify,
    so it prices the verify graph term once (B200 TP1, nextn 3, by batch: 277.4 us
    per replay at 3 decode requests, 430.2 us at 8) beside the draft extend's (67.7
    us) and draft decode graph's (94.9 us); a prefill-only composed step prices none
    of them."""
    model = build(checkpoint(quant=NVFP4_NVIDIA_QUANT), tp=1, nextn=3)
    database = get_database_view("b200_sxm", "sglang", "0.5.23", database_mode="HYBRID")
    for gen, verify_ms in ((3, 277.4e-3), (8, 430.2e-3)):
        graphs = {
            "generation_verify_graph": verify_ms,
            "draft_mtp_extend_glue": 67.7e-3,
            "draft_mtp_decode_glue": 94.9e-3,
        }
        step = estimate_mixed_step_breakdown_with_rust(
            model, database, ctx_tokens=64, gen_tokens=gen, isl=512, osl=2, prefix=0
        )
        per_op = step["per_op_latency_ms"]
        for name, ms in graphs.items():
            assert per_op[name] == pytest.approx(ms), name
        # The decode component holds them, so the step total does too.
        assert step["component_latency_ms"]["decode_attention"] >= sum(graphs.values())
    prefill = estimate_mixed_step_breakdown_with_rust(
        model, database, ctx_tokens=64, gen_tokens=0, isl=512, osl=2, prefix=0
    )
    assert not set(graphs) & {name for name, ms in prefill["per_op_latency_ms"].items() if ms}


# MTP_ITERATION_US rows of qwen38.rs: (fixed us, per-request us) of the sampling,
# GDN state commit and other eager kernels between the forwards' timers, and the
# flat host idle, per decode iteration.
MTP_ITERATION = {
    ("b200_sxm", 1, 1): (((278.0, 25.90), (17.3, 34.76), (53.9, 2.16)), 128.4),
    ("h200_sxm", 2, 2): (((283.1, 37.96), (9.7, 10.14), (58.1, 1.32)), 126.8),
}
MTP_ITERATION_KERNELS = ("verify_post_sampling", "verify_post_state_commit", "verify_post_other")
# The forward passes of a decode iteration in the SGLang step scorer
# (scripts/fpm_accuracy/score_sglang_steps.py ``FORWARDS``): operation-name patterns.
DECODE_FORWARD_PATTERNS = (r"generation_", r"draft_.*_decode_", r"draft_.*_extend_")


def _mtp_decode_step(requests, nextn):
    """A decode-only step in the operation-level convention (requests packed by the verify width)."""
    width = nextn + 1
    return {
        "version": 1,
        "scheduled_requests": {
            "num_prefill_requests": 0,
            "sum_prefill_tokens": 0,
            "var_prefill_length": 0.0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": width * requests,
            "sum_decode_kv_tokens": width * requests * 65536,
            "var_decode_kv_tokens": 0.0,
        },
    }


# The serving GDN configuration of each measured cell used here: state dtype and
# ``--enable-linear-replayssm-spec`` (B200 TP1 verifies on FlashInfer, H200 TP2/EP2 on ReplaySSM).
SERVING_GDN = {("b200_sxm", 1, 1): ("bfloat16", False), ("h200_sxm", 2, 2): ("float32", True)}


@pytest.mark.parametrize(("system", "quant", "tp", "ep"), [("b200_sxm", "nvfp4", 1, 1), ("h200_sxm", "fp8", 2, 2)])
def test_mtp_iteration_terms_price_the_work_between_the_forwards(checkpoint, system, quant, tp, ep):
    """Each MTP decode iteration prices, once, the GPU work SGLang runs outside the
    forwards' DeviceTimer windows (sampling, the GDN state commit, other eager
    kernels: a measured fixed part plus a measured per-request mean times the
    running requests) and its flat host idle. The ``iteration_`` names match none of
    the step scorer's forward-pass patterns, so they add to the iteration only:
    every other decode op still matches exactly one forward pass. The deployment
    runs the GDN verify lane and state dtype its cell was measured with."""
    quant = {"nvfp4": NVFP4_NVIDIA_QUANT, "fp8": FP8_QUANT}[quant]
    ssm, replayssm = SERVING_GDN[(system, tp, ep)]
    path = checkpoint(quant=quant, text=_text_config(mamba_ssm_dtype=ssm))
    model = build(path, tp=tp, ep=ep, nextn=3, linear_attention_replayssm_spec=replayssm)
    names = [*(f"iteration_{name}" for name in MTP_ITERATION_KERNELS), "iteration_host_idle"]
    parts = ["sampling", "state_commit", "other", "host_idle"]
    specs = _kinds(model.generation_ops, "Qwen38MtpIteration")
    assert [{k: v for k, v in spec.items() if k != "gdn_verify_lane"} for spec in specs] == [
        {"name": name, "part": part, "tp_size": tp, "moe_ep_size": ep, "nextn": 3}
        for name, part in zip(names, parts, strict=True)
    ]
    # Every term carries the GDN verify ops' lane inputs.
    (gdn,) = {json.dumps(spec["gdn_verify_lane"], sort_keys=True) for spec in specs}
    gdn = json.loads(gdn)
    assert (gdn["mamba_ssm_dtype"], gdn["linear_attention_replayssm_spec"]) == (ssm, replayssm)
    verify = next(s for s in _kinds(model.generation_ops, "Gdn") if s["phase"] == "verify")
    assert gdn["linear_attention_decode_backend"] == verify["linear_attention_backend"]
    assert not _kinds(model.context_ops, "Qwen38MtpIteration")
    plain = build(checkpoint(quant=quant, name="plain"), tp=tp, ep=ep, nextn=0)
    assert not _kinds(plain.generation_ops, "Qwen38MtpIteration")
    kernels, idle = MTP_ITERATION[(system, tp, ep)]
    estimator = RustForwardPassPerfModel.best_available(
        _forward_pass_config(path, system, tp, ep, 3, "HYBRID", replayssm=replayssm)
    )
    try:
        for requests in (1, 8, 24):
            step = _mtp_decode_step(requests, 3)
            detail = estimator.estimate_forward_pass_detailed([step])
            operations = detail["ranks"][detail["max_rank"]]["operations"]
            latency = {o["name"]: o["latency_ms"] for o in operations}
            expected = [(fixed + per_request * requests) / 1000 for fixed, per_request in kernels] + [idle / 1000]
            for name, ms in zip(names, expected, strict=True):
                assert latency[name] == pytest.approx(ms, rel=1e-12), (name, requests)
                assert {o["source"] for o in operations if o["name"] == name} == {"estimated"}
            for operation in operations:
                hits = sum(bool(re.match(pattern, operation["name"])) for pattern in DECODE_FORWARD_PATTERNS)
                assert hits == (0 if operation["name"].startswith("iteration_") else 1), operation["name"]
            # The iteration's price holds them on top of the forward passes.
            total = estimator.estimate_forward_pass_time_ms([step])
            assert total == pytest.approx(sum(o["latency_ms"] for o in operations), rel=1e-12)
            forwards = sum(o["latency_ms"] for o in operations if not o["name"].startswith("iteration_"))
            assert total - forwards == pytest.approx(sum(expected), rel=1e-9)
    finally:
        estimator.close()


def test_mtp_iteration_terms_at_an_unmeasured_depth_read_the_nearest_measured_cell(checkpoint):
    """B200 TP1 has iteration cells at nextn 2 and 3. nextn 1 has none and reads the nextn-2
    row (sampling 271.0 + 24.20, state commit 13.9 + 35.66 and other 65.7 + 0.78 us per
    request, host idle 108.8 us), here at 4 requests; the engine labels it as derived."""
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT, text=_text_config(mamba_ssm_dtype="bfloat16"))
    model = build(path, tp=1, nextn=1)
    assert len(_kinds(model.generation_ops, "Qwen38MtpIteration")) == 4
    estimator = RustForwardPassPerfModel.best_available(_forward_pass_config(path, "b200_sxm", 1, 1, 1, "HYBRID"))
    try:
        detail = estimator.estimate_forward_pass_detailed([_mtp_decode_step(4, 1)])
        operations = detail["ranks"][detail["max_rank"]]["operations"]
        terms = [o["latency_ms"] for o in operations if o["name"].startswith("iteration_")]
        assert terms == pytest.approx([0.3678, 0.15654, 0.06882, 0.1088], rel=1e-9)
    finally:
        estimator.close()


@pytest.mark.parametrize(("nextn", "database_mode", "ssm"), [(3, "SOL", "bfloat16"), (3, "HYBRID", "float32")])
def test_mtp_iteration_terms_are_zero_where_not_measured(checkpoint, nextn, database_mode, ssm):
    """The terms are measured on SGLang 0.5.23 for the GDN verify lane and state dtype
    each cell served with; another state dtype (B200 TP1 was measured with a BF16
    state) prices none (the engine notes them as not measured), and SOL prices none."""
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT, text=_text_config(mamba_ssm_dtype=ssm))
    model = build(path, tp=1, nextn=nextn)
    assert len(_kinds(model.generation_ops, "Qwen38MtpIteration")) == 4
    estimator = RustForwardPassPerfModel.best_available(
        _forward_pass_config(path, "b200_sxm", 1, 1, nextn, database_mode)
    )
    try:
        detail = estimator.estimate_forward_pass_detailed([_mtp_decode_step(4, nextn)])
        operations = detail["ranks"][detail["max_rank"]]["operations"]
        terms = [o["latency_ms"] for o in operations if o["name"].startswith("iteration_")]
        assert terms == [0.0] * 4
    finally:
        estimator.close()


def test_nextn2_reads_the_nextn2_draft_qsa_and_iteration_cells(checkpoint):
    """At nextn 2 the builder runs one single-token draft decode per round and marks its
    QSA with its depth (``draft_nextn`` 2, which selects the nextn-2 draft QSA cell), and
    B200 TP1 on its served lane (FlashInfer, BF16 state) prices the nextn-2 iteration row:
    sampling 271.0 + 24.20, state commit 13.9 + 35.66 and other 65.7 + 0.78 us per
    request, host idle 108.8 us, extrapolated past the measured 1-22 requests."""
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT, text=_text_config(mamba_ssm_dtype="bfloat16"))
    model = build(path, tp=1, nextn=2)
    scaled = [s["TokenScale"] for s in _specs(model.generation_ops) if "TokenScale" in s]
    (decode,) = [s for s in scaled if "Qwen38Qsa" in s["op"]]
    assert (decode["numerator"], decode["denominator"]) == (1, 3)
    qsa = decode["op"]["Qwen38Qsa"]
    assert (qsa["role"], qsa["scale_factor"], qsa["draft_nextn"]) == ("mtp_draft", 1, 2)
    assert {s["draft_nextn"] for s in _kinds(model.generation_ops, "Qwen38Qsa")} == {None}
    assert {s["nextn"] for s in _kinds(model.generation_ops, "Qwen38MtpIteration")} == {2}
    names = [*(f"iteration_{name}" for name in MTP_ITERATION_KERNELS), "iteration_host_idle"]
    kernels = [(271.0, 24.20), (13.9, 35.66), (65.7, 0.78)]
    estimator = RustForwardPassPerfModel.best_available(_forward_pass_config(path, "b200_sxm", 1, 1, 2, "HYBRID"))
    try:
        for requests in (1, 8, 30):
            detail = estimator.estimate_forward_pass_detailed([_mtp_decode_step(requests, 2)])
            operations = detail["ranks"][detail["max_rank"]]["operations"]
            latency = {o["name"]: o["latency_ms"] for o in operations}
            expected = [(fixed + per_request * requests) / 1000 for fixed, per_request in kernels] + [108.8 / 1000]
            for name, ms in zip(names, expected, strict=True):
                assert latency[name] == pytest.approx(ms, rel=1e-12), (name, requests)
    finally:
        estimator.close()


def test_composed_mixed_step_prices_the_iteration_terms_with_its_decode_work(checkpoint):
    """The agg estimator's composed step with decode requests prices the iteration
    terms once at its running requests (B200 TP1: sampling 278.0 + 25.90 us per
    request); a prefill-only composed step prices none of them."""
    model = build(checkpoint(quant=NVFP4_NVIDIA_QUANT, text=_text_config(mamba_ssm_dtype="bfloat16")), tp=1, nextn=3)
    database = get_database_view("b200_sxm", "sglang", "0.5.23", database_mode="HYBRID")
    (kernels, idle) = MTP_ITERATION[("b200_sxm", 1, 1)]
    for gen in (3, 8):
        per_op = estimate_mixed_step_breakdown_with_rust(
            model, database, ctx_tokens=64, gen_tokens=gen, isl=512, osl=2, prefix=0
        )["per_op_latency_ms"]
        for name, (fixed, per_request) in zip(MTP_ITERATION_KERNELS, kernels, strict=True):
            assert per_op[f"iteration_{name}"] == pytest.approx((fixed + per_request * gen) / 1000, rel=1e-12)
        assert per_op["iteration_host_idle"] == pytest.approx(idle / 1000, rel=1e-12)
    prefill = estimate_mixed_step_breakdown_with_rust(
        model, database, ctx_tokens=64, gen_tokens=0, isl=512, osl=2, prefix=0
    )
    assert not [name for name, ms in prefill["per_op_latency_ms"].items() if name.startswith("iteration_") and ms]


@pytest.mark.parametrize(("tp", "host_ms"), [(1, 1511 * B200_TP1_US), (2, 1632 * B200_TP2_US)])
def test_prefill_host_floor_combines_with_the_gpu_time(checkpoint, tp, host_ms):
    """SGLang's eager prefill is host-bound when short: the last context op is a host
    floor H (launches x host time per launch, measured for b200_sxm TP1 and TP2),
    and the step is max(G + b H, H) of the other ops' time G, b = PREFILL_HOST_EXPOSED.
    Only MTP prefills carry it (the launch counts were measured with MTP on)."""
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT)
    model = build(path, tp=tp, nextn=3)
    assert json.loads(model.context_ops[-1]._spec_json()) == {
        "Qwen38PrefillHost": {
            "name": "context_host_launch",
            "tp_size": tp,
            "moe_ep_size": 1,
            "cuda_graph_backend_prefill": None,
        }
    }
    plain = build(checkpoint(name="plain"), tp=tp, nextn=0)
    assert not any(op._name == "context_host_launch" for op in plain.context_ops)
    config = ForwardPassPerfModelConfig(
        model=path,
        system="b200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=tp,
        moe_tp_size=tp,
        moe_ep_size=1,
        nextn=3,
        database_mode="HYBRID",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        step = {
            "version": 1,
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": 64,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
                "var_decode_kv_tokens": 0.0,
            },
        }
        detail = estimator.estimate_forward_pass_detailed([step])
        operations = detail["ranks"][detail["max_rank"]]["operations"]
        assert operations[-1]["name"] == "context_host_launch"
        gpu = sum(o["latency_ms"] for o in operations[:-1])
        step_ms = max(gpu + PREFILL_HOST_EXPOSED * host_ms, host_ms)
        assert operations[-1]["latency_ms"] == pytest.approx(step_ms - gpu)
        assert estimator.estimate_forward_pass_time_ms([step]) == pytest.approx(step_ms)
    finally:
        estimator.close()
    # The agg estimator composes its prefill steps here, with and without decode
    # requests. Both pay the floor of the prefill, computed on the prefill-only GPU
    # time (SGLang MTP runs the eager prefill and the graphed decode apart), so a
    # decode request never removes it.
    database = get_database_view("b200_sxm", "sglang", "0.5.23", database_mode="HYBRID")
    mixed = {
        gen: estimate_mixed_step_breakdown_with_rust(
            model, database, ctx_tokens=64, gen_tokens=gen, isl=64, osl=2, prefix=0
        )
        for gen in (0, 2)
    }
    floor = {gen: m["per_op_latency_ms"]["context_host_launch"] for gen, m in mixed.items()}
    gpu = mixed[0]["latency_ms"] - floor[0]
    assert floor[0] == pytest.approx(max(gpu + PREFILL_HOST_EXPOSED * host_ms, host_ms) - gpu)
    assert floor[2] == pytest.approx(floor[0])
    assert mixed[2]["latency_ms"] > mixed[0]["latency_ms"]


@pytest.mark.parametrize(
    ("tp", "ctx", "isl", "host_ms", "host_bound"),
    [(2, 64, 256, 1632 * B200_TP2_US, True), (1, 192, 96, 1511 * B200_TP1_US, False)],
)
def test_composed_prefill_floor_follows_the_chunk_tokens_per_request(checkpoint, tp, ctx, isl, host_ms, host_bound):
    """A chunked prefill (ctx < isl, host-bound here) and a step of two 96-token prefill
    requests (ctx > isl: 96 new tokens per request, below the 128-token switch although
    the step has 192; GPU-bound here) take the floor at min(ctx, isl - prefix) new tokens
    per request; decode work never changes the share, even when the prefill is host-bound."""
    model = build(checkpoint(quant=NVFP4_NVIDIA_QUANT), tp=tp, nextn=3)
    database = get_database_view("b200_sxm", "sglang", "0.5.23", database_mode="HYBRID")
    shares = []
    for gen in (0, 3):
        step = estimate_mixed_step_breakdown_with_rust(
            model, database, ctx_tokens=ctx, gen_tokens=gen, isl=isl, osl=2, prefix=0
        )
        shares.append(step["per_op_latency_ms"]["context_host_launch"])
        if gen == 0:
            gpu = step["latency_ms"] - shares[0]
    # Host-bound: the GPU time hides behind the floor, so the step is H alone.
    assert (gpu < (1 - PREFILL_HOST_EXPOSED) * host_ms) == host_bound
    assert shares[0] == pytest.approx(max(gpu + PREFILL_HOST_EXPOSED * host_ms, host_ms) - gpu)
    assert shares[1] == pytest.approx(shares[0])


def test_forward_pass_mixed_rank_prices_no_floor(checkpoint):
    """SGLang MTP never schedules a rank that mixes prefill and decode, so the forward-pass
    estimator prices none there (the agg estimator's composed steps do)."""
    config = ForwardPassPerfModelConfig(
        model=checkpoint(quant=NVFP4_NVIDIA_QUANT),
        system="b200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=1,
        moe_tp_size=1,
        moe_ep_size=1,
        nextn=3,
        database_mode="HYBRID",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        step = {
            "version": 1,
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": 64,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 4,
                "sum_decode_kv_tokens": 4 * 4096,
                "var_decode_kv_tokens": 0.0,
            },
        }
        detail = estimator.estimate_forward_pass_detailed([step])
        latency = {o["name"]: o["latency_ms"] for o in detail["ranks"][detail["max_rank"]]["operations"]}
        assert latency["context_host_launch"] == 0.0
    finally:
        estimator.close()


# The labels of Rust ``Qwen38PrefillHostOp::pricing_label`` on B200 TP1. Only a
# value priced from a row measured for another backend is labelled; B200 TP1 has
# a measured eager row, so ``disabled`` carries no label there.
GRAPH_BACKEND_LABELS = {
    None: "prefill graph backend unknown; priced as breakable",
    "breakable": None,
    "full": "full prefill graph not measured; priced as breakable",
    "disabled": None,
}


@pytest.mark.parametrize("backend", list(GRAPH_BACKEND_LABELS))
def test_prefill_graph_backend_reaches_the_floor_and_prices_its_launch_row(checkpoint, backend):
    """The deployment's ``cuda_graph_backend_prefill`` reaches the floor op and the
    engine identity. On B200 TP1 ``disabled`` prices the measured eager row; every
    other value prices the breakable launch table, and a value other than
    ``breakable`` there marks the floor ``estimated`` with a provenance note
    (test_replay_*)."""
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT)
    model = build(path, tp=1, nextn=3, cuda_graph_backend_prefill=backend)
    (floor,) = _kinds(model.context_ops, "Qwen38PrefillHost")
    assert floor["cuda_graph_backend_prefill"] == backend
    spec = json.loads(
        core.engine_spec_json_from_bincode(
            engine.compile_engine(
                path,
                "b200_sxm",
                "sglang",
                "0.5.23",
                tp_size=1,
                moe_tp_size=1,
                moe_ep_size=1,
                nextn=3,
                database_mode="HYBRID",
                cuda_graph_backend_prefill=backend,
            )
        )
    )
    assert spec["engine"]["cuda_graph_backend_prefill"] == backend
    assert spec["context_ops"][-1]["Qwen38PrefillHost"]["cuda_graph_backend_prefill"] == backend
    config = ForwardPassPerfModelConfig(
        model=path,
        system="b200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=1,
        moe_tp_size=1,
        moe_ep_size=1,
        nextn=3,
        database_mode="HYBRID",
        estimation_mode="op_level",
        fallback_policy="deny",
        cuda_graph_backend_prefill=backend,
    )
    assert config.to_dict().get("cuda_graph_backend_prefill") == backend
    assert ("cuda_graph_backend_prefill" in config.to_dict()) == (backend is not None)
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        assert estimator.diagnostics()["provenance"]["config"].get("cuda_graph_backend_prefill") == backend
        step = {
            "version": 1,
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": 64,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
                "var_decode_kv_tokens": 0.0,
            },
        }
        detail = estimator.estimate_forward_pass_detailed([step])
        operations = detail["ranks"][detail["max_rank"]]["operations"]
        gpu = sum(o["latency_ms"] for o in operations[:-1])
        host_ms = B200_TP1_EAGER[0] * B200_TP1_EAGER[2] if backend == "disabled" else 1511 * B200_TP1_US
        assert operations[-1]["name"] == "context_host_launch"
        assert operations[-1]["latency_ms"] == pytest.approx(max(gpu + PREFILL_HOST_EXPOSED * host_ms, host_ms) - gpu)
        labelled = GRAPH_BACKEND_LABELS[backend] is not None
        assert operations[-1]["source"] == ("estimated" if labelled else "empirical")
    finally:
        estimator.close()


def test_prefill_graph_backend_is_validated_before_the_model(checkpoint):
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT)
    for invalid in ("tc_piecewise", "Breakable", "", 1):
        with pytest.raises(
            ValueError, match="cuda_graph_backend_prefill must be one of 'full', 'breakable', 'disabled'"
        ):
            ModelConfig(cuda_graph_backend_prefill=invalid)
    for other in ("vllm", "trtllm"):
        config = ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, nextn=3, cuda_graph_backend_prefill="disabled")
        with pytest.raises(Exception, match="cuda_graph_backend_prefill requires backend=sglang"):
            get_model(path, config, other)
    fpm = ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, forward_model="fpm", cuda_graph_backend_prefill="full")
    with pytest.raises(Exception, match="cuda_graph_backend_prefill is not supported with forward_model='fpm'"):
        get_model(path, fpm, "sglang")
    assert core.CUDA_GRAPH_BACKENDS_PREFILL == ("full", "breakable", "disabled")


@pytest.mark.parametrize("backend", list(GRAPH_BACKEND_LABELS))
def test_replay_names_a_floor_priced_from_another_graph_backend(checkpoint, backend):
    """``aisim predict`` reports the floor's label as a note of the role's timing
    provenance (prediction.json and the ``Timing (<role>) note:`` line), next to the
    MTP decode-iteration terms' measured range."""
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig
    from aisim.output import format_prediction_stdout
    from aisim.runner import EngineReplayRunnerFactory

    engine_config = {
        "mode": "aggregated",
        # B200 TP1 serves with a BF16 GDN state, the iteration cell's dtype.
        "model": checkpoint(quant=NVFP4_NVIDIA_QUANT, text=_text_config(mamba_ssm_dtype="bfloat16")),
        "hardware": "b200_sxm",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "context_length": 4096,
        "estimation_mode": "op_level",
        "database_mode": "HYBRID",
        "nextn": 3,
        "nextn_accepted": 1.5,
        "workers": {
            "aggregated": {
                "parallelism": {"tensor": 1, "pipeline": 1, "attention_data": 1, "moe_tensor": 1, "moe_expert": 1},
                "scheduler": {"max_batched_tokens": 8192, "max_sequences": 4},
                "kv_cache": {"block_size": 16, "capacity": {"type": "fixed", "blocks": 128}},
            }
        },
        **({"cuda_graph_backend_prefill": backend} if backend is not None else {}),
    }
    config = CorePredictionConfig.model_validate(
        {
            "engine": engine_config,
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 64, "output_tokens": 2},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 1},
            },
        }
    )
    report = EngineReplayRunnerFactory().create(0).run(prediction_to_replay_spec(config))
    provenance = report.metadata["prediction_provenance"]["aggregated"]
    label = GRAPH_BACKEND_LABELS[backend]
    # The verify graph term notes the batches it was measured at (B200 TP1 at nextn
    # 3), and the MTP decode-iteration terms note, once, the requests their cell was
    # measured at (B200 TP1: 3-9), outside which they are extrapolated.
    verify = "generation_verify_graph: measured at 3, 4, 6 and 7-9 requests; interpolated between them; held elsewhere"
    iteration = "iteration_verify_post_sampling: measured at 3-9 requests; extrapolated elsewhere"
    floor = [] if label is None else [f"context_host_launch: {label}"]
    assert provenance["notes"] == [*floor, verify, iteration]
    lines = format_prediction_stdout({"prediction_provenance": {"aggregated": provenance}}, "table").splitlines()
    for note in provenance["notes"]:
        assert f"Timing (aggregated) note: {note}" in lines


def test_disaggregated_replay_notes_the_prefill_floor_on_the_prefill_role_only(checkpoint):
    """A disaggregated decode role runs no prefill, so with the prefill graph
    backend unset only the prefill role's provenance carries the floor's note;
    the decode role carries only its own MTP verify-graph and decode-iteration
    notes."""
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig
    from aisim.runner import EngineReplayRunnerFactory

    worker = {
        "parallelism": {"tensor": 1, "pipeline": 1, "attention_data": 1, "moe_tensor": 1, "moe_expert": 1},
        "scheduler": {"max_batched_tokens": 8192, "max_sequences": 4},
        "kv_cache": {"block_size": 16, "capacity": {"type": "fixed", "blocks": 128}},
    }
    config = CorePredictionConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                # B200 TP1 serves with a BF16 GDN state, the iteration cell's dtype.
                "model": checkpoint(quant=NVFP4_NVIDIA_QUANT, text=_text_config(mamba_ssm_dtype="bfloat16")),
                "hardware": "b200_sxm",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "estimation_mode": "op_level",
                "database_mode": "HYBRID",
                "nextn": 3,
                "nextn_accepted": 1.5,
                "workers": {"prefill": worker, "decode": worker},
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 64, "output_tokens": 2},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 1},
            },
        }
    )
    report = EngineReplayRunnerFactory().create(0).run(prediction_to_replay_spec(config))
    provenance = report.metadata["prediction_provenance"]
    assert provenance["prefill"]["notes"] == [f"context_host_launch: {GRAPH_BACKEND_LABELS[None]}"]
    # The decode role reads only its MTP verify-graph and decode-iteration terms:
    # the B200 TP1 verify graph notes its measured batches, the iteration cell
    # its request range, once each, and no prefill-floor note.
    assert provenance["decode"]["notes"] == [
        "generation_verify_graph: measured at 3, 4, 6 and 7-9 requests; interpolated between them; held elsewhere",
        "iteration_verify_post_sampling: measured at 3-9 requests; extrapolated elsewhere",
    ]


def test_replay_notes_the_nextn2_ranges(checkpoint):
    """At nextn 2 the role's timing provenance notes each graph term's measured
    ranges (B200 TP1: the verify graph's nextn-3 cell at 3-6 requests and its nsys
    term at 14-22, interpolated between) and the iteration's range and FPM-derived
    idle."""
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig
    from aisim.runner import EngineReplayRunnerFactory

    config = CorePredictionConfig.model_validate(
        {
            "engine": {
                "mode": "aggregated",
                "model": checkpoint(quant=NVFP4_NVIDIA_QUANT, text=_text_config(mamba_ssm_dtype="bfloat16")),
                "hardware": "b200_sxm",
                "backend": "sglang",
                "backend_version": "0.5.23",
                "context_length": 4096,
                "estimation_mode": "op_level",
                "database_mode": "HYBRID",
                "nextn": 2,
                "nextn_accepted": 1.5,
                "workers": {
                    "aggregated": {
                        "parallelism": {
                            "tensor": 1,
                            "pipeline": 1,
                            "attention_data": 1,
                            "moe_tensor": 1,
                            "moe_expert": 1,
                        },
                        "scheduler": {"max_batched_tokens": 8192, "max_sequences": 4},
                        "kv_cache": {"block_size": 16, "capacity": {"type": "fixed", "blocks": 128}},
                    }
                },
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 64, "output_tokens": 2},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 1},
            },
        }
    )
    report = EngineReplayRunnerFactory().create(0).run(prediction_to_replay_spec(config))
    notes = report.metadata["prediction_provenance"]["aggregated"]["notes"]
    expected = [
        "generation_verify_graph: measured at 3-6 requests at nextn 3 and 14-22 requests; "
        "interpolated between them; held elsewhere",
        "draft_mtp_extend_glue: measured at 1-22 requests; held elsewhere",
        "draft_mtp_decode_glue: measured at 1-22 requests; held elsewhere",
        "iteration_verify_post_sampling: measured at 1-22 requests; extrapolated elsewhere",
        "iteration_host_idle: host idle from the FPM wall minus the traced kernels",
    ]
    assert [note for note in notes if not note.startswith("context_host_launch")] == expected


@pytest.mark.parametrize(("tokens", "launches"), [(127, 1511), (128, 1695)])
def test_prefill_host_floor_switches_launch_count_at_128_new_tokens(checkpoint, tokens, launches):
    config = ForwardPassPerfModelConfig(
        model=checkpoint(quant=NVFP4_NVIDIA_QUANT),
        system="b200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=1,
        moe_tp_size=1,
        moe_ep_size=1,
        nextn=3,
        database_mode="HYBRID",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        step = {
            "version": 1,
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": tokens,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
                "var_decode_kv_tokens": 0.0,
            },
        }
        detail = estimator.estimate_forward_pass_detailed([step])
        operations = detail["ranks"][detail["max_rank"]]["operations"]
        gpu = sum(o["latency_ms"] for o in operations[:-1])
        host_ms = launches * B200_TP1_US
        assert operations[-1]["latency_ms"] == pytest.approx(max(gpu + PREFILL_HOST_EXPOSED * host_ms, host_ms) - gpu)
    finally:
        estimator.close()


def test_radixark_nvfp4_keeps_mtp_experts_bf16(checkpoint):
    text = _text_config(ple_embedding_dtype="float8_e4m3fn")
    model = build(checkpoint(quant=NVFP4_RADIX_QUANT, text=text), tp=1, nextn=3)
    assert model.config.moe_quant_mode == common.MoEQuantMode.nvfp4
    assert model._mtp_moe_quant == common.MoEQuantMode.bfloat16
    assert model._projection_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    (ple,) = _kinds(model.context_ops, "Qwen38Ple")
    assert ple["table_dtype"] == "float8_e4m3fn"


_NVIDIA_EXPERTS = [f"model.language_model.layers.{i}.mlp.experts" for i in range(LAYERS)]

# Synthetic nvidia ModelOpt MIXED_PRECISION layout: routed experts NVFP4, MTP
# experts block FP8. config.json names the MTP block-FP8 algorithm FP8_PB_WO
# and hf_quant_config.json FP8_BLOCK_SCALES, as the published checkpoint does.
NVFP4_NVIDIA_QUANT = {
    "quant_method": "modelopt",
    "quant_algo": "MIXED_PRECISION",
    "config_groups": {
        "group_0": {
            "weights": {"num_bits": 4, "type": "float", "group_size": 16},
            "input_activations": {"num_bits": 4, "type": "float", "group_size": 16},
            "targets": _NVIDIA_EXPERTS,
        },
        "group_1": {
            "weights": {"num_bits": 8, "type": "float", "group_size": 128},
            "input_activations": {"num_bits": 8, "type": "float", "group_size": 128, "dynamic": True},
            "targets": ["mtp.layers.0.mlp.experts"],
        },
    },
    "quantized_layers": {
        **{target: {"quant_algo": "NVFP4", "group_size": 16} for target in _NVIDIA_EXPERTS},
        "mtp.layers.0.mlp.experts": {"quant_algo": "FP8_PB_WO", "group_size": 128},
    },
}
NVFP4_NVIDIA_HF_QUANT = {
    "producer": {"name": "modelopt"},
    "quantization": {
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "quantized_layers": {
            **{target: {"quant_algo": "NVFP4", "group_size": 16} for target in _NVIDIA_EXPERTS},
            "mtp.layers.0.mlp.experts": {"quant_algo": "FP8_BLOCK_SCALES", "group_size": 128},
        },
    },
}


@pytest.mark.parametrize("hf_quant", [NVFP4_NVIDIA_HF_QUANT, None], ids=["both_files", "config_only"])
def test_nvidia_nvfp4_reads_both_block_fp8_names_for_mtp_experts(checkpoint, hf_quant):
    # SGLang's _BLOCK_FP8_ALGOS treats FP8_PB_WO and FP8_BLOCK_SCALES as one
    # layout, so the two files agree rather than conflict, and config.json's
    # FP8_PB_WO alone (SGLang reads it without hf_quant_config.json) is block FP8.
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT, hf_quant=hf_quant)
    model = build(path, tp=1, nextn=3)
    assert model.config.moe_quant_mode == common.MoEQuantMode.nvfp4
    assert model._mtp_moe_quant == common.MoEQuantMode.fp8_block
    assert model._projection_gemm_quant_mode == common.GEMMQuantMode.bfloat16


@pytest.mark.parametrize(
    ("tp", "nextn", "kv", "expected"),
    [
        # SGLang at TP1 with MTP on and an FP8 cache: 13 layers (12 QSA + the MTP
        # layer), each with full K/V (2 x 2 KV heads x 256 x 1 B = 1,024, the 13,312
        # B/token of the KV host pool) and one replicated BF16 compressed indexer key
        # per 4 tokens (1 head x 128 x 2 B / 4 = 64, the indexer host pool).
        (1, 3, "fp8", 13 * (1024 + 64)),
        (1, 0, "fp8", 12 * (1024 + 64)),
        (1, 3, "bfloat16", 13 * (2048 + 64)),
        # TP2 and TP4 shard the two KV heads to one per rank; the indexer is replicated.
        (2, 3, "fp8", 13 * (512 + 64)),
        (4, 3, "fp8", 13 * (512 + 64)),
    ],
)
def test_kv_bytes_per_token_counts_only_the_qsa_and_mtp_layers(checkpoint, tp, nextn, kv, expected):
    # GDN and PLE state are per-request pools, so the 36 GDN layers carry no per-token
    # bytes (48 layers of K/V alone would read 49,152 B at TP1 FP8). The value matches
    # the model's own per-token QSA accounting.
    from aisim.capacity import estimate_kv_bytes_per_token

    path = checkpoint()
    value = estimate_kv_bytes_per_token(
        path, tp_size=tp, pp_size=1, kvcache_quant_mode=kv, backend="sglang", backend_version="0.5.23", nextn=nextn
    )
    assert value == expected
    model = build(path, tp=tp, ep=1, nextn=nextn, kvcache_quant_mode=common.KVCacheQuantMode[kv])
    assert model._qsa_kv_bytes_per_token() == expected


def test_kv_and_state_memory(checkpoint):
    model = build(checkpoint(), tp=2)
    # 12 QSA layers x (2 x 1 KV head x 256 x 2 B + 128 x 2 B / 4).
    assert model._qsa_kv_bytes_per_token() == 12 * (1024 + 64)
    assert model.get_kvcache_bytes_per_sequence(1000) - model.get_kvcache_bytes_per_sequence(0) == 1000 * 13056
    with_mtp = build(checkpoint(name="mtp"), tp=2, nextn=3)
    assert with_mtp._qsa_kv_bytes_per_token() == 13 * (1024 + 64)
    # GDN state: 36 layers x (24 v heads x 128 x 128 x 4 B + conv (2*2048+6144)/2 x 3 x 2 B).
    gdn = 36 * (24 * 128 * 128 * 4 + (2 * 2048 + 6144) // 2 * 3 * 2)
    assert model._gdn_state_bytes_per_request() == gdn
    # PLE conv state: 4 x 2560 channels x 9 (conv 4, dilation 3) x 2 B + n-gram context.
    assert model._ple_state_bytes_per_request() == 4 * 2560 * 9 * 2 + 16
    # Pending QSA ring: ratio x (12 layers x 128 x 2 B + 3 x 8 B RoPE).
    assert model._qsa_state_bytes_per_request() == 4 * (12 * 128 * 2 + 24)


def test_pinned_ple_table_stays_off_device_and_vision_is_resident(checkpoint):
    model = build(checkpoint(), tp=2)
    table = (320_001_536 // 2) * 160  # FP8, 16 heads x 160 values per row
    assert model.ple_host_table_bytes() == table
    (ple,) = [op for op in model.context_ops if op._name == "context_ple_2"]
    assert ple.get_weights() < 1e8
    encoder = sum(op.get_weights() for op in model.encoder_ops)
    assert encoder > 0
    target = sum(op.get_weights() for op in model.context_ops)
    assert model.get_resident_weights_bytes() == pytest.approx(target + encoder)
    assert model.encoder_weights_resident


def test_ple_table_rows_follow_the_per_head_primes():
    cfg = common.Qwen4ExpConfig(
        layer_types=(),
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        indexer_n_heads=1,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        hc_count=2,
        hc_lowrank=1,
        ple_layer_ids=(1, 2),
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=100,
        split_ngram_parts=1,
        make_ngram_vocab_size_divisible_by=8,
    )
    # Primes after 99: 101, 103, 107, 109 | 113, 127, 131, 137.
    assert ple_table_rows(cfg, 0) == 424  # 420 padded to 8
    assert ple_table_rows(cfg, 1) == 512  # 508 padded to 8


def test_unsupported_topologies_fail_explicitly(checkpoint):
    path = checkpoint()
    # vLLM builds Qwen4ExpModel's own graph; only SGLang reaches this one.
    assert type(get_model(path, ModelConfig(tp_size=2, moe_tp_size=2), "vllm")).__name__ == "Qwen4ExpModel"
    with pytest.raises(NotImplementedError, match="data-parallel"):
        get_model(path, ModelConfig(tp_size=1, attention_dp_size=2, moe_tp_size=1, moe_ep_size=2), "sglang")
    with pytest.raises(NotImplementedError, match="BF16"):
        build(path, tp=2, gemm_quant_mode=common.GEMMQuantMode.fp8_block)


@pytest.mark.parametrize("nextn", [0, 3])
def test_canonical_sol_constructor_prices_prefill_and_decode(checkpoint, nextn):
    config = ForwardPassPerfModelConfig(
        model=checkpoint(),
        system="b200_sxm",
        backend="sglang",
        worker_type="aggregated",
        tp=2,
        moe_tp_size=2,
        moe_ep_size=1,
        nextn=nextn,
        database_mode="SOL",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    model = RustForwardPassPerfModel.best_available(config)
    try:
        prefill = model.static_phase_latency(batch_size=1, input_tokens=4096, output_tokens=2, prefill=True)
        decode = model.static_phase_latency(batch_size=8, input_tokens=8192, output_tokens=2, prefill=False)
        assert prefill > 0 and decode > 0
    finally:
        model.close()


def test_ple_placement_follows_the_serving_config_attributes(checkpoint):
    resident = build(checkpoint(text=_text_config(ple_offload_embedding=False), name="resident"), tp=4, ep=4)
    pinned = build(checkpoint(name="pinned"), tp=4, ep=4)
    (ple,) = _kinds(resident.context_ops, "Qwen38Ple")
    assert ple["placement"] == "resident" and resident.ple_host_table_bytes() == 0
    table = pinned.ple_host_table_bytes()
    assert table == (320_001_536 // 4) * 160
    assert resident.get_resident_weights_bytes() - pinned.get_resident_weights_bytes() == pytest.approx(table)
    file_backed = build(checkpoint(text=_text_config(ple_offload_backend="file"), name="file"), tp=4, ep=4)
    assert _kinds(file_backed.context_ops, "Qwen38Ple")[0]["placement"] == "file"
    with pytest.raises(ValueError, match="ple_offload_backend"):
        build(checkpoint(text=_text_config(ple_offload_backend="dram"), name="bad"), tp=4, ep=4)


def test_bf16_state_from_config_reaches_gdn_ops(checkpoint):
    model = build(checkpoint(text=_text_config(mamba_ssm_dtype="bfloat16")), tp=1)
    gdn = [op for op in model.generation_ops if "GDN" in type(op).__name__]
    assert gdn and {op._mamba_ssm_dtype for op in gdn} == {"bfloat16"}
    # BF16 state halves the recurrent bytes: 36 x 48 x 128 x 128 x 2 B plus conv.
    assert model._gdn_state_bytes_per_request() == 36 * (48 * 128 * 128 * 2 + (2 * 2048 + 6144) * 3 * 2)


def test_mtp_weights_share_the_target_embedding_and_lm_head(checkpoint):
    path = checkpoint()
    base = build(path, tp=2)
    mtp = build(path, tp=2, nextn=3)
    draft = [op for op in mtp.context_ops if op._name.startswith("draft_")]
    head = [op for op in draft if op._name in ("draft_mtp_prefill_embedding", "draft_mtp_prefill_logits_gemm")]
    assert len(head) == 2 and all(op.get_weights() > 0 for op in head)
    own = sum(op.get_weights() for op in draft) - sum(op.get_weights() for op in head)
    assert mtp.get_resident_weights_bytes() - base.get_resident_weights_bytes() == pytest.approx(own)


def test_ple_gather_is_all_reduced_under_tensor_parallelism(checkpoint):
    path = checkpoint()
    assert not [op for op in build(path, tp=1).context_ops if op._name == "context_ple_2_ar"]
    (ar,) = [op for op in build(path, tp=2).context_ops if op._name == "context_ple_2_ar"]
    assert json.loads(ar._spec_json())["CustomAllReduce"]["tp_size"] == 2


# ---------------------------------------------------------------------------
# MoE routing of the MTP target-verify forward
# ---------------------------------------------------------------------------


def _moe_specs(ops):
    """Every MoE op spec, including those nested in overlaps and token scales."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("Moe"), dict):
                found.append(node["Moe"])
                return
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(_specs(ops))
    return found


@pytest.mark.parametrize("nextn", [0, 1, 3])
def test_only_the_mtp_verify_moe_reads_the_zipf_routing(checkpoint, nextn):
    """With MTP every decode forward verifies nextn + 1 tokens per request; the
    decoder layers' MoE there reads zipf_1.04, and so does the MTP layer's MoE in
    the draft extend of the FP8 checkpoint (several tokens per request, checked on
    H200). The prefill, plain decode, the draft prefill and the single-token draft
    decodes keep power_law_1.2."""
    model = build(checkpoint(), tp=2, ep=2, nextn=nextn)
    generation = {moe["name"]: moe["workload_distribution"] for moe in _moe_specs(model.generation_ops)}
    context = {moe["name"]: moe["workload_distribution"] for moe in _moe_specs(model.context_ops)}
    target = {name: generation.pop(name) for name in ("generation_gdn_moe", "generation_full_moe")}
    assert set(target.values()) == {"zipf_1.04" if nextn else "power_law_1.2"}
    expected_draft = {"draft_mtp_extend_moe": "zipf_1.04"} if nextn else {}
    if nextn > 1:
        expected_draft["draft_mtp_decode_moe"] = "power_law_1.2"
    assert generation == expected_draft
    assert set(context.values()) == {"power_law_1.2"}
    assert ("draft_mtp_prefill_moe" in context) == bool(nextn)
    # A distribution named explicitly on the model config is kept.
    explicit = build(checkpoint(name="explicit"), tp=2, ep=2, nextn=nextn, workload_distribution="uniform")
    assert {moe["workload_distribution"] for moe in _moe_specs(explicit.generation_ops)} == {"uniform"}


def _moe_row_ms(database, quant, distribution, moe_tp, moe_ep, tokens):
    """The collected per-layer latency of one Qwen3.8 MoE row, read straight
    from the system's moe_perf.parquet (not through the engine)."""
    root = os.path.join(database.systems_root, database.system_spec["data_dir"])
    rows = pq.read_table(resolve_op_data_path(root, "sglang", "0.5.23", "moe_perf.parquet")).to_pylist()
    key = {
        "moe_dtype": quant,
        "distribution": distribution,
        "moe_tp_size": moe_tp,
        "moe_ep_size": moe_ep,
        "num_tokens": tokens,
        "hidden_size": 2560,
        "inter_size": 640,
        "topk": 10,
        "num_experts": 512,
    }
    (latency,) = {row["latency"] for row in rows if all(row[k] == v for k, v in key.items())}
    return latency


def _per_layer(database, moe, tokens, *, context):
    """One layer of ``moe`` (a spec from the model graph) through the engine:
    ``(latency_ms, source)``."""
    op = core.op_from_spec_json(json.dumps({"Moe": dict(moe, scale_factor=1.0)}))
    batch, seq = (1, tokens) if context else (tokens, 1)
    result = engine._evaluate_single_op(database, op, is_context=context, batch_size=batch, s=seq, x=tokens)
    return float(result), result.source


@pytest.mark.parametrize(
    ("system", "quant", "moe_quant", "mtp_quant", "tp", "ep"),
    [
        ("h200_sxm", FP8_QUANT, "fp8_block", "fp8_block", 2, 2),
        ("h200_sxm", FP8_QUANT, "fp8_block", "fp8_block", 4, 4),
        # B200 has BF16 but no block-FP8 rows for the MTP experts.
        ("b200_sxm", NVFP4_RADIX_QUANT, "nvfp4", "bfloat16", 2, 1),
        ("gb300", NVFP4_NVIDIA_QUANT, "nvfp4", "fp8_block", 4, 4),
    ],
)
@pytest.mark.parametrize("database_mode", ["HYBRID", "SILICON"])
def test_verify_moe_prices_the_zipf_rows_and_other_moe_the_power_law_rows(
    checkpoint, system, quant, moe_quant, mtp_quant, tp, ep, database_mode
):
    """Each MoE site equals its collected row: the verify MoE the zipf_1.04 row
    at the verify tokens (batch 8, nextn 3: 32), every other site the
    power_law_1.2 row the pricing read before (draft extend at 32 tokens, a draft
    decode and a plain decode at batch 8, prefill at 1024 tokens). Both kinds of
    rows time the busiest EP rank on rank 0; no imbalance factor applies on top."""
    path = checkpoint(quant=quant)
    moe_tp = tp // ep
    database = get_database_view(system, "sglang", "0.5.23", database_mode=database_mode)
    model = build(path, tp=tp, ep=ep, nextn=3)
    sites = {moe["name"]: moe for moe in _moe_specs([*model.context_ops, *model.generation_ops])}
    plain = build(path, tp=tp, ep=ep, nextn=0)
    (decode,) = [moe for moe in _moe_specs(plain.generation_ops) if moe["name"] == "generation_gdn_moe"]
    sites["plain_decode_moe"] = decode
    expected = {
        "generation_gdn_moe": (32, False, moe_quant, "zipf_1.04"),
        "generation_full_moe": (32, False, moe_quant, "zipf_1.04"),
        # The draft extend reads zipf_1.04 where the MTP experts have those rows (FP8 checkpoint).
        "draft_mtp_extend_moe": (32, False, mtp_quant, "zipf_1.04" if quant is FP8_QUANT else "power_law_1.2"),
        "draft_mtp_decode_moe": (8, False, mtp_quant, "power_law_1.2"),
        "plain_decode_moe": (8, False, moe_quant, "power_law_1.2"),
        "context_gdn_moe": (1024, True, moe_quant, "power_law_1.2"),
        "draft_mtp_prefill_moe": (1024, True, mtp_quant, "power_law_1.2"),
    }
    for name, (tokens, context, row_quant, distribution) in expected.items():
        moe = sites[name]
        assert (moe["quant_mode"], moe["workload_distribution"]) == (row_quant, distribution), name
        row = _moe_row_ms(database, row_quant, distribution, moe_tp, ep, tokens)
        assert _per_layer(database, moe, tokens, context=context) == (pytest.approx(row, rel=1e-12), "silicon"), name


def _forward_pass_config(path, system, tp, ep, nextn, database_mode, worker_type="aggregated", replayssm=False):
    return ForwardPassPerfModelConfig(
        model=path,
        system=system,
        backend="sglang",
        backend_version="0.5.23",
        worker_type=worker_type,
        tp=tp,
        moe_tp_size=tp // ep,
        moe_ep_size=ep,
        nextn=nextn,
        database_mode=database_mode,
        estimation_mode="op_level",
        fallback_policy="deny",
        linear_attention_replayssm_spec=replayssm,
    )


@pytest.mark.parametrize(
    ("database_mode", "system", "quant", "tp", "missing"),
    [
        # No zipf rows at moe_tp 4 on B200.
        ("HYBRID", "b200_sxm", NVFP4_NVIDIA_QUANT, 4, r'"nvfp4".*moe_tp_size: 4, moe_ep_size: 1'),
        # No block-FP8 zipf rows on Blackwell (the FP8 checkpoint is served on H200).
        ("HYBRID", "gb300", FP8_QUANT, 1, r'"fp8_block".*moe_tp_size: 1, moe_ep_size: 1'),
        ("SILICON", "gb300", FP8_QUANT, 1, r'"fp8_block".*moe_tp_size: 1, moe_ep_size: 1'),
    ],
)
def test_verify_moe_without_zipf_rows_is_not_ready(checkpoint, database_mode, system, quant, tp, missing):
    """A layout without zipf_1.04 rows makes an MTP decode-capable worker not
    ready, naming the distribution, precision and layout and calling the layout
    unsupported until those rows are collected, instead of pricing the verify MoE
    from the power-law rows or an estimate. The prefill and a decode without MTP
    do not read those rows."""
    path = checkpoint(quant=quant)
    unsupported = r".*unsupported until zipf_1\.04 rows are collected"
    with pytest.raises(Exception, match=r"routing distribution zipf_1\.04 .*" + missing + unsupported):
        RustForwardPassPerfModel.best_available(_forward_pass_config(path, system, tp, 1, 3, database_mode)).close()
    for nextn, worker_type in ((3, "prefill"), (0, "aggregated")):
        config = _forward_pass_config(path, system, tp, 1, nextn, database_mode, worker_type)
        RustForwardPassPerfModel.best_available(config).close()


@pytest.mark.parametrize("database_mode", ["HYBRID", "SILICON"])
def test_verify_moe_above_the_zipf_rows_raises(checkpoint, database_mode):
    """A zipf_1.04 layout prices up to its largest collected token count and raises above it,
    naming the distribution, the layout and both token counts, instead of holding the last
    utilization. The per-iteration counts are packed verify tokens (requests x (nextn + 1)).
    H200 TP2/EP2 holds rows up to 512 tokens (128 requests at nextn 3); H200 TP4/EP4 still
    ends at 64 tokens (16 requests)."""
    path = checkpoint()
    estimator = RustForwardPassPerfModel.best_available(_forward_pass_config(path, "h200_sxm", 2, 2, 3, database_mode))
    try:
        for tokens in (64, 68, 512):
            assert estimator.estimate_forward_pass_time_ms([_decode_step(tokens)]) > 0
        with pytest.raises(Exception, match=r"zipf_1\.04 end at 512 tokens .*moe_ep_size: 2.*num_tokens=516 is above"):
            estimator.estimate_forward_pass_time_ms([_decode_step(516)])
    finally:
        estimator.close()
    estimator = RustForwardPassPerfModel.best_available(_forward_pass_config(path, "h200_sxm", 4, 4, 3, database_mode))
    try:
        assert estimator.estimate_forward_pass_time_ms([_decode_step(64)]) > 0
        with pytest.raises(Exception, match=r"zipf_1\.04 end at 64 tokens .*moe_ep_size: 4.*num_tokens=68 is above"):
            estimator.estimate_forward_pass_time_ms([_decode_step(68)])
    finally:
        estimator.close()


def test_unmeasured_prefill_host_floor_is_zero(checkpoint):
    """B200 TP4 has no measured launch count, so its MTP prefill gets no floor."""
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT)
    model = build(path, tp=4, nextn=3)
    assert json.loads(model.context_ops[-1]._spec_json()) == {
        "Qwen38PrefillHost": {
            "name": "context_host_launch",
            "tp_size": 4,
            "moe_ep_size": 1,
            "cuda_graph_backend_prefill": None,
        }
    }
    config = _forward_pass_config(path, "b200_sxm", 4, 1, 3, "HYBRID", "prefill")
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        step = {
            "version": 1,
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": 64,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
                "var_decode_kv_tokens": 0.0,
            },
        }
        detail = estimator.estimate_forward_pass_detailed([step])
        operations = detail["ranks"][detail["max_rank"]]["operations"]
        assert operations[-1]["name"] == "context_host_launch"
        assert operations[-1]["latency_ms"] == 0.0
    finally:
        estimator.close()


# ---------------------------------------------------------------------------
# GDN input projections: SGLang's fused in_proj_qkvz + in_proj_ba GEMM
# ---------------------------------------------------------------------------


def _in_proj_switch(ops, phase):
    (switch,) = [
        spec["TokenSwitch"]
        for spec in _specs(ops)
        if "TokenSwitch" in spec and spec["TokenSwitch"]["name"] == f"{phase}_gdn_in_proj_gemm"
    ]
    return switch


@pytest.mark.parametrize("nextn", [0, 3])
def test_gdn_input_projections_are_one_token_switch(checkpoint, nextn):
    """SGLang runs the BF16 in_proj_qkvz and in_proj_ba as one GEMM up to 1024 tokens
    and as two above (qwen3_5.py ``finalize_fused_in_proj``, ``_forward_input_proj``).
    Each phase holds one switch under the in_proj name and no separate ba op."""
    model = build(checkpoint(), tp=2, nextn=nextn)
    assert model._gdn_ba_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    for phase, phase_ops in (("context", model.context_ops), ("generation", model.generation_ops)):
        names = [op._name for op in phase_ops]
        assert names.count(f"{phase}_gdn_in_proj_gemm") == 1
        assert f"{phase}_gdn_in_proj_ba_gemm" not in names
        switch = _in_proj_switch(phase_ops, phase)
        assert switch["max_tokens"] == 1024
        fused = switch["at_most"]["Gemm"]
        qkvz, ba = (op["Gemm"] for op in switch["above"])
        # TP2: in_proj_qkvz N = (2 x 16 x 128 + 2 x 48 x 128) / 2 = 8192 and
        # in_proj_ba N = 2 x 48 / 2 = 48, each against hidden 2560, in 36 GDN layers.
        assert (qkvz["name"], qkvz["n"], qkvz["k"]) == (f"{phase}_gdn_in_proj_gemm", 8192, 2560)
        assert (ba["name"], ba["n"], ba["k"]) == (f"{phase}_gdn_in_proj_ba_gemm", 48, 2560)
        assert (fused["n"], fused["k"]) == (8192 + 48, 2560)
        assert {fused["quant_mode"], qkvz["quant_mode"], ba["quant_mode"]} == {"bfloat16"}
        assert fused["scale_factor"] == qkvz["scale_factor"] == ba["scale_factor"] == 36
        # The engine admits this switch (both branches hold the same weights)
        # and refuses one whose branches differ.
        core.op_from_spec_json(json.dumps({"TokenSwitch": switch}))
        with pytest.raises(ValueError, match="same weights"):
            core.op_from_spec_json(json.dumps({"TokenSwitch": dict(switch, above=switch["above"][:1])}))
    # The MTP layer has no GDN.
    draft = [op._name for op in [*model.context_ops, *model.generation_ops] if op._name.startswith("draft_")]
    assert not [name for name in draft if "gdn" in name]


def test_gdn_input_projections_stay_split_without_bf16_ba_or_sglang(checkpoint, monkeypatch):
    """A quantized in_proj_ba, or a backend other than SGLang, keeps the two GEMMs."""
    linear = [i for i in range(LAYERS) if i % 4 != 3]
    hf_quant = {
        "producer": {"name": "modelopt"},
        "quantization": {
            "quant_algo": "NVFP4",
            "quantized_layers": {
                f"model.language_model.layers.{i}.linear_attn.in_proj_ba": {"quant_algo": "FP8"} for i in linear
            },
        },
    }
    quantized = build(checkpoint(quant=NVFP4_RADIX_QUANT, hf_quant=hf_quant, name="fp8_ba"), tp=2)
    assert quantized._projection_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    assert quantized._gdn_ba_gemm_quant_mode != common.GEMMQuantMode.bfloat16
    plain = build(checkpoint(name="plain"), tp=2)
    # Qwen3.8 is modeled for SGLang only; rebuild the graphs as another backend would.
    monkeypatch.setattr(plain, "_backend_name", "vllm")
    plain._build_context_ops()
    plain._build_generation_ops()
    for model in (quantized, plain):
        for phase, phase_ops in (("context", model.context_ops), ("generation", model.generation_ops)):
            names = [op._name for op in phase_ops]
            assert f"{phase}_gdn_in_proj_gemm" in names and f"{phase}_gdn_in_proj_ba_gemm" in names
            assert not [spec for spec in _specs(phase_ops) if "TokenSwitch" in spec]


def _split_in_proj(monkeypatch):
    """Build the pre-fusion graph: separate in_proj_qkvz and in_proj_ba GEMMs."""
    monkeypatch.setattr(Qwen4ExpSglangModel, "_fuses_gdn_in_proj", lambda self: False)


def _step_latencies(config, step):
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        detail = estimator.estimate_forward_pass_detailed([step])
        operations = detail["ranks"][detail["max_rank"]]["operations"]
        return estimator.estimate_forward_pass_time_ms([step]), {o["name"]: o["latency_ms"] for o in operations}
    finally:
        estimator.close()


def _decode_step(requests):
    return {
        "version": 1,
        "scheduled_requests": {
            "num_prefill_requests": 0,
            "sum_prefill_tokens": 0,
            "var_prefill_length": 0.0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": requests,
            "sum_decode_kv_tokens": requests * 4096,
            "var_decode_kv_tokens": 0.0,
        },
    }


def _prefill_step(tokens):
    return {
        "version": 1,
        "scheduled_requests": {
            "num_prefill_requests": 1,
            "sum_prefill_tokens": tokens,
            "var_prefill_length": 0.0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": 0,
            "sum_decode_kv_tokens": 0,
            "var_decode_kv_tokens": 0.0,
        },
    }


def test_fused_in_proj_drops_the_ba_gemm_from_a_verify_step(checkpoint, monkeypatch):
    """B200 TP2 with MTP (nextn 3), one request: the verify forward runs 4 tokens, so
    each of the 36 GDN layers launches one fused input-projection GEMM. The step drops
    by the old in_proj_ba op (36 launch-bound GEMMs), less the fused GEMM's growth
    over the in_proj_qkvz GEMM from the 48 extra output columns."""
    config = _forward_pass_config(checkpoint(quant=NVFP4_RADIX_QUANT), "b200_sxm", 2, 1, 3, "HYBRID")
    step = _decode_step(4)
    fused_ms, fused = _step_latencies(config, step)
    _split_in_proj(monkeypatch)
    split_ms, split = _step_latencies(config, step)
    assert "generation_gdn_in_proj_ba_gemm" not in fused
    ba = split["generation_gdn_in_proj_ba_gemm"]
    growth = fused["generation_gdn_in_proj_gemm"] - split["generation_gdn_in_proj_gemm"]
    assert ba > 0.1  # 36 GEMMs at the launch floor
    assert 0.0 <= growth < 0.005  # under 5 us per verify forward
    assert split_ms - fused_ms == pytest.approx(ba - growth, abs=1e-9)


@pytest.mark.parametrize(("tokens", "fused_branch"), [(1024, True), (1025, False)])
def test_prefill_fuses_the_input_projections_through_1024_tokens(checkpoint, monkeypatch, tokens, fused_branch):
    """A 1024-token prefill prices the fused GEMM, one token more the two GEMMs, as
    SGLang switches on ``hidden_states.shape[0] <= 1024``."""
    path = checkpoint(quant=NVFP4_RADIX_QUANT)
    config = _forward_pass_config(path, "b200_sxm", 2, 1, 0, "HYBRID", "prefill")
    _, fused = _step_latencies(config, _prefill_step(tokens))
    database = get_database_view("b200_sxm", "sglang", "0.5.23", database_mode="HYBRID")
    switch = _in_proj_switch(build(path, tp=2).context_ops, "context")

    def priced(spec):
        op = core.op_from_spec_json(json.dumps(spec))
        return float(engine._evaluate_single_op(database, op, is_context=True, batch_size=1, s=tokens, x=tokens))

    expected = priced(switch["at_most"]) if fused_branch else sum(priced(op) for op in switch["above"])
    assert fused["context_gdn_in_proj_gemm"] == pytest.approx(expected, rel=1e-12)
    _split_in_proj(monkeypatch)
    _, split = _step_latencies(config, _prefill_step(tokens))
    separate = split["context_gdn_in_proj_gemm"] + split["context_gdn_in_proj_ba_gemm"]
    assert (fused["context_gdn_in_proj_gemm"] == pytest.approx(separate, rel=1e-12)) == (not fused_branch)


@pytest.mark.parametrize("nextn", [0, 3])
def test_fused_in_proj_keeps_the_resident_weights(checkpoint, monkeypatch, nextn):
    """Both branches hold the same in_proj weights, so device memory does not change."""
    path = checkpoint()
    fused = build(path, tp=2, nextn=nextn)
    (switch,) = [op for op in fused.context_ops if op._name == "context_gdn_in_proj_gemm"]
    # 36 layers x (8192 + 48) x 2560 x 2 B (BF16).
    assert switch.get_weights() == 36 * 8240 * 2560 * 2
    _split_in_proj(monkeypatch)
    split = build(path, tp=2, nextn=nextn)
    in_proj = sum(op.get_weights() for op in split.context_ops if op._name.startswith("context_gdn_in_proj"))
    assert switch.get_weights() == in_proj
    assert fused.get_resident_weights_bytes() == split.get_resident_weights_bytes()


def test_sglang_capacity_reserves_the_state_pool_and_the_speculative_states(checkpoint):
    """SGLang's KV pool is its static pool less the recurrent-state share and, with MTP, one fixed state per
    verified token of every running request. See the B200 capacity study linked in the memory guide."""
    budget = 64 * 2**30
    kept = 1.0 - SGLANG_STATE_POOL_SHARE
    plain = build(checkpoint(), tp=1)
    state, per_token = plain._fixed_state_bytes_per_request(), plain._qsa_kv_bytes_per_token()
    assert plain.get_kvcache_batch_capacity(budget, 16) == int(budget * kept // per_token)
    # Without speculation the running requests reserve nothing outside the state pool.
    assert plain.get_kvcache_batch_capacity(budget, 2) == plain.get_kvcache_batch_capacity(budget, 16)
    assert plain.get_kvcache_batch_capacity(budget, 0) == 0

    mtp = build(checkpoint(name="mtp"), tp=1, nextn=3)
    draft_token = mtp._qsa_kv_bytes_per_token()
    assert draft_token == per_token * 13 / 12  # 12 target QSA layers and the MTP layer's draft KV
    assert mtp._fixed_state_bytes_per_request() == state
    assert mtp.get_kvcache_batch_capacity(budget, 16) == int((budget * kept - 16 * 4 * state) // draft_token)
    assert mtp.get_kvcache_batch_capacity(budget, 2) > mtp.get_kvcache_batch_capacity(budget, 16)
    assert mtp.get_kvcache_batch_capacity(16 * 4 * state / kept, 16) == 0


def test_only_sglang_qwen38_capacity_prices_the_speculative_depth(checkpoint, tmp_path):
    path = checkpoint()
    assert capacity_prices_speculative_depth(path, "sglang")
    assert not capacity_prices_speculative_depth(path, "vllm")
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}))
    assert not capacity_prices_speculative_depth(str(other), "sglang")
