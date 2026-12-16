# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron shortcut registration for fitted-estimator simulation.

The config is synthetic and tiny: it exercises every layer kind with sizes
chosen for hand-checkable arithmetic, not the geometry of a real checkpoint.
"""

import json
import pickle
import shutil
from importlib import resources
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aisim_core.data.default_systems import default_systems_path
from aisim_core.sdk import common, utils
from aisim_core.sdk import config as sdk_config
from aisim_core.sdk.engine import EngineHandle
from aisim_core.sdk.memory import KVCacheEstimator, estimate_kv_cache
from aisim_core.sdk.memory.nemotron_shortcut import index_state_buffer_bytes, nemotron_shortcut_state_cache
from aisim_core.sdk.models import check_is_moe, get_model
from aisim_core.sdk.models.helpers import _infer_quant_modes_from_raw_config
from aisim_core.sdk.models.nemotron_shortcut import CAPACITY_REFUSAL, OP_LEVEL_REFUSAL
from aisim_core.sdk.nemotron_shortcut import NemotronShortcutConfig
from aisim_core.sdk.operations import ContextNVSAModule, GDPKernel, GenerationNVSAModule
from aisim_core.sdk.perf_database import get_database_view
from aisim_core.sdk.utils import _parse_hf_config_json

pytestmark = pytest.mark.unit

ARCHITECTURE = "Nemotron4ForConditionalGeneration"
# Two GDP layers, two attention layers, two MoE layers and one dense MLP layer.
LAYER_TYPES = ["linear_attention", "shortcut_moe_gdp", "attn", "mlp", "shortcut_moe_attn"]


def _text_config():
    return {
        "layer_types": list(LAYER_TYPES),
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 128,
        "vocab_size": 100,
        "max_position_embeddings": 4096,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "gdp_num_heads": 2,
        "gdp_num_groups": 2,
        "gdp_key_head_dim": 8,
        "gdp_head_dim": 8,
        "gdp_conv_kernel": 4,
        "gdp_num_householder": 2,
        "moe_latent_size": 16,
        "moe_shared_expert_intermediate_size": 32,
        "wide_residual_num_streams": 2,
        "tie_word_embeddings": False,
        "wide_residual_learned_retention": True,
        "moe_use_norm_before_up_proj": True,
        "moe_shortcut_post_norm": False,
        # Sparse attention, so the attention layers carry the indexer.
        "index_topk": 2048,
    }


def _raw_config():
    return {"architectures": [ARCHITECTURE], "text_config": _text_config()}


@pytest.fixture
def model_path(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_raw_config()))
    return str(tmp_path)


def _model(model_path, tp_size=1, moe_tp_size=1, moe_ep_size=1, attention_dp_size=1):
    model_config = sdk_config.ModelConfig(
        tp_size=tp_size,
        pp_size=1,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
        attention_dp_size=attention_dp_size,
        gemm_quant_mode=common.GEMMQuantMode.bfloat16,
        kvcache_quant_mode=common.KVCacheQuantMode.bfloat16,
    )
    return get_model(model_path, model_config, "vllm")


def test_architecture_parses_text_config():
    assert common.ARCHITECTURE_TO_MODEL_FAMILY[ARCHITECTURE] == "NEMOTRONSHORTCUT"
    info = utils._parse_hf_config_json(_raw_config())
    assert (info["layers"], info["hidden_size"], info["n"], info["n_kv"], info["d"]) == (5, 64, 4, 1, 16)
    assert (info["num_experts"], info["topk"], info["moe_inter_size"]) == (8, 2, 32)
    cfg = info["extra_params"]
    assert isinstance(cfg, NemotronShortcutConfig)
    assert cfg.layer_types == tuple(LAYER_TYPES)
    assert cfg.index_head_dim == 128
    # Convolution: keys once plus once per step, values once per step: 8*2*(1+2) + 8*2*2.
    assert cfg.gdp_conv_dim == 80
    # Packed in_proj: gate (8*2), convolution inputs (80), betas and decay (2*(2+1)).
    assert cfg.gdp_in_proj_rows == 102


def test_full_attention_spelling_matches_attn():
    # vLLM names the attention block "full_attention"; internal checkpoints spell it "attn".
    layer_types = ["full_attention" if kind == "attn" else kind for kind in LAYER_TYPES]
    from aisim_core.sdk.nemotron_shortcut import ATTENTION_LAYER_KINDS

    cfg = NemotronShortcutConfig.from_text_config({**_text_config(), "layer_types": layer_types})
    assert cfg.count(ATTENTION_LAYER_KINDS) == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"layer_types": ["attn", "unknown"]}, "Unknown Nemotron shortcut layer types"),
        ({"layer_types": []}, "non-empty layer_types"),
        ({"layer_types": ["attn", {"kind": "mlp"}]}, "entries must be strings"),
        ({"num_hidden_layers": 4}, "num_hidden_layers must equal"),
        ({"gdp_num_groups": 1}, "gdp_num_groups equal to gdp_num_heads"),
        ({"gdp_head_dim": 0}, "gdp_head_dim must be a positive integer"),
        ({"index_head_dim": 64}, "128-dim indexer"),
        ({"index_head_dim": 0}, "128-dim indexer"),
        ({"index_topk": 0}, "index_topk must be a positive integer or null"),
        ({"index_topk": False}, "index_topk must be a positive integer or null"),
        ({"num_key_value_heads": 2}, "sparse attention needs num_key_value_heads 1"),
        ({"tie_word_embeddings": None}, "must declare tie_word_embeddings"),
        ({"wide_residual_learned_retention": None}, "must declare wide_residual_learned_retention"),
        ({"moe_use_norm_before_up_proj": None}, "must declare moe_use_norm_before_up_proj"),
        ({"moe_shortcut_post_norm": None}, "must declare moe_shortcut_post_norm"),
    ],
)
def test_invalid_config_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        NemotronShortcutConfig.from_text_config({**_text_config(), **change})


def test_full_attention_accepts_several_kv_heads():
    # Only vLLM's sparse attention is limited to one KV head; without index_topk it builds full attention.
    text_config = {**_text_config(), "num_key_value_heads": 2}
    del text_config["index_topk"]
    assert not NemotronShortcutConfig.from_text_config(text_config).sparse_attention
    # A sparse-attention config with no attention layer has nothing to limit.
    text_config = {**_text_config(), "num_key_value_heads": 2, "layer_types": ["linear_attention", "mlp"]}
    assert NemotronShortcutConfig.from_text_config(text_config).sparse_attention


def test_unset_index_head_dim_uses_the_vllm_indexer_width():
    # vLLM serves only a 128-dim indexer; an unset width takes it.
    assert NemotronShortcutConfig.from_text_config({**_text_config(), "index_head_dim": None}).index_head_dim == 128


def test_missing_layer_types_without_layer_count_is_refused():
    text_config = _text_config()
    del text_config["layer_types"]
    with pytest.raises(ValueError, match="num_hidden_layers"):
        utils._parse_hf_config_json({"architectures": [ARCHITECTURE], "text_config": text_config})


@pytest.mark.parametrize(
    "name",
    ["tie_word_embeddings", "wide_residual_learned_retention", "moe_use_norm_before_up_proj", "moe_shortcut_post_norm"],
)
def test_optional_vllm_flags_remain_validated_and_required_for_vllm(name, tmp_path):
    text = _text_config()
    del text[name]
    cfg = NemotronShortcutConfig.from_text_config(text, require_vllm_flags=False)
    assert getattr(cfg, name) is None
    with pytest.raises(ValueError, match=f"must declare {name}"):
        NemotronShortcutConfig.from_text_config({**text, name: None}, require_vllm_flags=False)
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [ARCHITECTURE], "text_config": text}))
    with pytest.raises(ValueError, match=f"must declare {name}"):
        _model(str(tmp_path))


def test_moe_classification_follows_layer_types():
    info = utils._parse_hf_config_json(_raw_config())
    assert check_is_moe("", model_info=info)
    dense = {**_text_config(), "layer_types": ["linear_attention", "attn", "mlp"]}
    assert not check_is_moe(
        "", model_info=utils._parse_hf_config_json({"architectures": [ARCHITECTURE], "text_config": dense})
    )


def test_omitted_moe_dimension_is_inferred(model_path):
    # TP2 with EP1 and no MoE TP shards the routed experts over moe_tp 2, as an explicit moe_tp 2 does.
    inferred = _model(model_path, tp_size=2, moe_tp_size=None)
    assert inferred.config.moe_tp_size == 2
    explicit = _model(model_path, tp_size=2, moe_tp_size=2)
    assert inferred.get_resident_weights_bytes() == explicit.get_resident_weights_bytes()


def test_op_level_timing_is_refused(model_path):
    model = _model(model_path)
    for phase in ("context_ops", "generation_ops"):
        with pytest.raises(NotImplementedError) as error:
            getattr(model, phase)
        assert str(error.value) == OP_LEVEL_REFUSAL
        setattr(model, phase, [])
        with pytest.raises(NotImplementedError, match="no op-level graph"):
            setattr(model, phase, [object()])


def test_attention_kv_elements_per_token(model_path):
    # Two attention layers x (K and V) x one KV head x head_dim 16.
    assert _model(model_path).get_kvcache_elements_per_token() == 2 * 2 * 1 * 16


def test_resident_weights_bytes_bf16_tp1(model_path):
    bf16, fp32, hidden, streams = 2, 4, 64, 2
    # Untied embedding and head: vocabulary 100 padded to 128 rows.
    embeddings = 2 * 128 * hidden * bf16
    # Stream logits are BF16 parameters; only A_log, dt_bias and the router bias are FP32.
    final = hidden * bf16 + streams * bf16
    # GDP: in_proj (102 rows), out_proj (value dim 16), conv (80 x 4), norm (16); A_log and dt_bias in FP32.
    gdp = (102 * hidden + hidden * 16 + 80 * 4 + 16) * bf16 + 2 * 2 * fp32
    # Attention: Q and O (64 x 64); one KV head (2 x 16 rows) and the 128-dim indexer Q/K (2 x 128 rows).
    attention = 2 * 64 * hidden * bf16 + (2 * 16 + 2 * 128) * hidden * bf16
    mlp = 2 * hidden * 128 * bf16
    # Eight routed experts, each two 16 x 32 latent matrices, BF16 here (no MXFP8 checkpoint).
    experts = 8 * 2 * 16 * 32 * bf16
    # Latent projections, latent norm, router gate; FP32 router bias; shared expert; two input norms.
    moe_rest = (2 * 16 * hidden + 16 + 8 * hidden) * bf16 + 8 * fp32 + 2 * hidden * 32 * bf16 + 2 * hidden * bf16
    norm = hidden * bf16
    dense_streams, moe_streams = 3 * streams * bf16, 7 * streams * bf16
    layers = [
        norm + gdp + dense_streams,  # linear_attention
        norm + gdp + experts + moe_rest + moe_streams,  # shortcut_moe_gdp
        norm + attention + dense_streams,  # attn
        norm + mlp + dense_streams,  # mlp
        norm + attention + experts + moe_rest + moe_streams,  # shortcut_moe_attn
    ]
    expected = embeddings + final + sum(layers)
    assert expected == 264_512
    assert _model(model_path).get_resident_weights_bytes() == expected


def test_tied_embeddings_store_one_vocabulary_matrix(tmp_path):
    # Tied embedding and head share one 128 x 64 BF16 matrix instead of two.
    raw = _raw_config()
    raw["text_config"]["tie_word_embeddings"] = True
    (tmp_path / "config.json").write_text(json.dumps(raw))
    expected = 264_512 - 128 * 64 * 2
    assert expected == 248_128
    assert _model(str(tmp_path)).get_resident_weights_bytes() == expected


def test_full_attention_has_no_indexer(tmp_path):
    # Without index_topk vLLM builds full attention: no indexer Q/K (2 x 128 x 64 BF16) on either attention layer.
    raw = _raw_config()
    del raw["text_config"]["index_topk"]
    raw["text_config"]["index_head_dim"] = 64  # unused without the indexer
    (tmp_path / "config.json").write_text(json.dumps(raw))
    expected = 264_512 - 2 * (2 * 128 * 64 * 2)
    assert expected == 198_976
    assert _model(str(tmp_path)).get_resident_weights_bytes() == expected


@pytest.mark.parametrize(
    ("flag", "value", "delta"),
    [
        # One 64-wide BF16 norm after the shortcut read, on each of the two MoE layers.
        ("moe_shortcut_post_norm", True, 2 * 64 * 2),
        # No retention logit: two streams x BF16 fewer on each of the seven residual connections.
        ("wide_residual_learned_retention", False, -7 * 2 * 2),
        # No 16-wide BF16 latent norm before the up-projection, on each of the two MoE layers.
        ("moe_use_norm_before_up_proj", False, -2 * 16 * 2),
    ],
)
def test_optional_modules_follow_their_flags(tmp_path, flag, value, delta):
    raw = _raw_config()
    raw["text_config"][flag] = value
    (tmp_path / "config.json").write_text(json.dumps(raw))
    assert _model(str(tmp_path)).get_resident_weights_bytes() == 264_512 + delta


# Bundled system metadata and a literal release keep the capacity tests offline: resolving "current"
# would fetch the default op-latency dataset into a cold cache.
_BUNDLED_SYSTEMS = str(resources.files("aisim_core").joinpath("systems"))
_VLLM_RELEASE = "0.32.0"


def test_capacity_from_a_memory_budget_is_refused(model_path):
    # The attention K/V rate alone would spend the whole budget on tokens, with no GDP state or indexer keys.
    with pytest.raises(ValueError, match="requires runtime cache reservations"):
        _model(model_path).get_kvcache_rank_batch_capacity(2**30, 256)
    # The refusal is not replaced by the config-only fallback.
    with pytest.raises(ValueError) as error:
        estimate_kv_cache(
            model_path,
            "h200_sxm",
            "vllm",
            _VLLM_RELEASE,
            max_num_tokens=8192,
            max_batch_size=256,
            memory_fraction_kind="of_total",
            memory_fraction_value=0.9,
            allow_naive_fallback=True,
            systems_path=_BUNDLED_SYSTEMS,
        )
    assert CAPACITY_REFUSAL in str(error.value)


@pytest.mark.parametrize("layer_types", [["linear_attention", "attn"], ["shortcut_moe_gdp", "attn"], ["attn", "mlp"]])
def test_config_only_capacity_is_refused_for_any_layout(tmp_path, monkeypatch, layer_types):
    # When the model cannot be built, the config-only fallback refuses too: it sizes neither the GDP state
    # nor the sparse-attention indexer keys, including for a layout with no GDP layer.
    raw = _raw_config()
    raw["text_config"]["layer_types"] = layer_types
    (tmp_path / "config.json").write_text(json.dumps(raw))

    def unavailable(*args, **kwargs):
        raise RuntimeError("native model build unavailable")

    monkeypatch.setattr(KVCacheEstimator, "from_request", unavailable)
    with pytest.raises(ValueError, match="naive KV-cache estimation does not support Nemotron shortcut"):
        estimate_kv_cache(
            str(tmp_path),
            "h200_sxm",
            "vllm",
            _VLLM_RELEASE,
            max_num_tokens=8192,
            max_batch_size=256,
            memory_fraction_kind="of_total",
            memory_fraction_value=0.9,
            allow_naive_fallback=True,
            gpu_memory_capacity_bytes_override=80 * 2**30,
            systems_path=_BUNDLED_SYSTEMS,
        )


def test_tensor_parallel_shards_weights(model_path):
    # TP2 halves the sharded parts; the single KV head, indexer and latent projections stay replicated.
    tp1 = _model(model_path).get_resident_weights_bytes()
    tp2 = _model(model_path, tp_size=2, moe_tp_size=2).get_resident_weights_bytes()
    assert tp1 / 2 < tp2 < tp1


def test_uneven_expert_parallelism_sizes_the_busiest_rank(model_path):
    # Eight experts over EP3 leave three on the busiest rank: 3 x 1024 elements per MoE layer, not 8 x 1024 // 3.
    bf16, per_expert, moe_layers = 2, 2 * 16 * 32, 2
    expected = 264_512 - moe_layers * (8 - 3) * per_expert * bf16
    assert expected == 244_032
    assert _model(model_path, moe_ep_size=3, attention_dp_size=3).get_resident_weights_bytes() == expected


def test_uneven_moe_tensor_parallelism_sizes_the_busiest_rank(model_path):
    # MoE TP3 splits the 32 intermediate rows 11/11/10, so the busiest rank holds 11 rows of every expert.
    bf16, moe_layers = 2, 2
    expected = 264_512 - moe_layers * 8 * 2 * 16 * (32 - 11) * bf16
    assert expected == 243_008
    assert _model(model_path, moe_tp_size=3, attention_dp_size=3).get_resident_weights_bytes() == expected


# Every non-expert linear, the untied output head included, stays BF16 in a supported MXFP8 checkpoint;
# these patterns exclude them.
_NON_EXPERT_EXCLUSIONS = ["*mixer*", "*self_attn*", "*.mlp.*", "*latent_proj", "*shared_experts*", "lm_head"]


def _mxfp8_model_path(tmp_path, exclusions, quant_algo="MXFP8"):
    (tmp_path / "config.json").write_text(json.dumps(_raw_config()))
    quantization = {"quant_algo": quant_algo, "exclude_modules": exclusions}
    (tmp_path / "hf_quant_config.json").write_text(json.dumps({"quantization": quantization}))
    return str(tmp_path)


def test_mxfp8_experts_add_one_e8m0_scale_per_block(tmp_path):
    # Each MoE layer holds 8 x 1024 expert weights: one byte each plus one scale byte per 32, instead of two bytes.
    expert_weights, moe_layers = 8 * 2 * 16 * 32, 2
    mxfp8 = expert_weights + expert_weights // 32
    expected = 264_512 - moe_layers * (expert_weights * 2 - mxfp8)
    assert expected == 248_640
    model = _model(_mxfp8_model_path(tmp_path, _NON_EXPERT_EXCLUSIONS))
    assert model.get_resident_weights_bytes() == expected


@pytest.mark.parametrize(
    "expert_exclusions",
    [
        ["model.language_model.layers.1.moe.experts", "model.language_model.layers.4.moe.experts"],
        ["moe.experts"],
        ["*.moe.experts"],
    ],
    ids=["exact", "substring", "wildcard"],
)
def test_excluded_mxfp8_experts_stay_bf16(tmp_path, expert_exclusions):
    model = _model(_mxfp8_model_path(tmp_path, _NON_EXPERT_EXCLUSIONS + expert_exclusions))
    assert model.get_resident_weights_bytes() == 264_512


def test_mxfp8_sparse_attention_indexer_is_refused(tmp_path):
    # vLLM quantizes the sparse-attention indexer unless excluded; only full attention has none.
    exclusions = ["*mixer*", "*self_attn.?_proj", "*.mlp.*", "*latent_proj", "*shared_experts*", "lm_head"]
    with pytest.raises(ValueError, match=r"model\.language_model\.layers\.2\.self_attn\.indexer\.q_proj"):
        _model(_mxfp8_model_path(tmp_path, exclusions))
    full = tmp_path / "full_attention"
    full.mkdir()
    raw = _raw_config()
    del raw["text_config"]["index_topk"]
    (full / "config.json").write_text(json.dumps(raw))
    (full / "hf_quant_config.json").write_text((tmp_path / "hf_quant_config.json").read_text())
    _model(str(full))


def test_mxfp8_non_expert_linear_is_refused(tmp_path):
    exclusions = [pattern for pattern in _NON_EXPERT_EXCLUSIONS if pattern != "*.mlp.*"]
    with pytest.raises(ValueError, match=r"MXFP8 routed experts only; model\.language_model\.layers\.3\.mlp\.up_proj"):
        _model(_mxfp8_model_path(tmp_path, exclusions))


def test_mxfp8_untied_output_head_is_refused(tmp_path):
    # vLLM quantizes an untied lm_head unless excluded; a tied head shares the BF16 embedding.
    exclusions = [pattern for pattern in _NON_EXPERT_EXCLUSIONS if pattern != "lm_head"]
    with pytest.raises(ValueError, match="MXFP8 routed experts only; lm_head is quantized"):
        _model(_mxfp8_model_path(tmp_path, exclusions))
    tied = tmp_path / "tied"
    tied.mkdir()
    raw = _raw_config()
    raw["text_config"]["tie_word_embeddings"] = True
    (tied / "config.json").write_text(json.dumps(raw))
    (tied / "hf_quant_config.json").write_text((tmp_path / "hf_quant_config.json").read_text())
    _model(str(tied))


def test_other_quantization_is_refused(tmp_path):
    with pytest.raises(ValueError, match="BF16 or MXFP8 checkpoints"):
        _model(_mxfp8_model_path(tmp_path, [], quant_algo="NVFP4"))


def test_mxfp8_keeps_bf16_gemms_only_for_this_architecture():
    raw_config = {"quant_algo": "mxfp8"}
    assert (
        _infer_quant_modes_from_raw_config(raw_config, ARCHITECTURE)["gemm_quant_mode"] is common.GEMMQuantMode.bfloat16
    )
    with pytest.raises(ValueError, match="Unsupported quant algorithm: mxfp8"):
        _infer_quant_modes_from_raw_config(raw_config, "Qwen3ForCausalLM")


def _trtllm_text_config():
    return {
        "architectures": ["NemotronShortcutForCausalLM"],
        "model_type": "nemotron4_text",
        "hidden_size": 5632,
        "num_attention_heads": 32,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 262272,
        "max_position_embeddings": 1048576,
        "intermediate_size": 22528,
        "layer_types": ["linear_attention", "shortcut_moe_attn"],
        "gdp_num_heads": 40,
        "gdp_num_groups": 40,
        "gdp_head_dim": 64,
        "gdp_key_head_dim": 128,
        "gdp_num_householder": 3,
        "gdp_conv_kernel": 4,
        "index_head_dim": 128,
        "index_topk": 2048,
        "n_routed_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 7168,
        "moe_latent_size": 1536,
        "moe_shared_expert_intermediate_size": 7168,
        "wide_residual_num_streams": 3,
        "residual_in_fp32": True,
        "num_nextn_predict_layers": 2,
        "mtp_use_repeated_layer": True,
        "moe_shortcut_disable_mtp": True,
    }


def test_text_and_vision_config():
    text = _trtllm_text_config()
    parsed = _parse_hf_config_json(text)
    assert parsed["layers"] == 2
    assert parsed["extra_params"].gdp_num_heads == 40
    assert parsed["extra_params"].vision_config is None
    document = {
        "architectures": ["Nemotron4ForConditionalGeneration"],
        "text_config": text,
        "spatial_merge_size": 2,
        "separate_video_embedder": True,
        "vision_config": {
            "num_hidden_layers": 30,
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "intermediate_size": 6144,
            "patch_size": 14,
            "image_size": 1540,
        },
    }
    cfg = _parse_hf_config_json(document)["extra_params"]
    assert cfg.vision_config.projector_dims == ((8192, 2048), (2048, 5632), (5632, 5632))


def test_mixed_precision_trunk_not_overwritten_by_fp8_or_mtp():
    raw = {
        "quant_algo": "mixed_precision",
        "kv_cache_quant_algo": "nvfp4",
        "hf_quant_config": {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.0.mixer.in_proj": {"quant_algo": "NVFP4"},
                    "model.language_model.layers.1.self_attn.q_proj": {"quant_algo": "FP8"},
                    "model.language_model.layers.1.moe.experts.0.up_proj": {"quant_algo": "NVFP4"},
                    "model.language_model.mtp.eh_proj": {"quant_algo": "FP8"},
                },
            }
        },
    }
    modes = _infer_quant_modes_from_raw_config(raw, "Nemotron4ForConditionalGeneration")
    assert modes["gemm_quant_mode"] == common.GEMMQuantMode.nvfp4
    assert modes["moe_quant_mode"] == common.MoEQuantMode.nvfp4
    assert modes["kvcache_quant_mode"] == common.KVCacheQuantMode.nvfp4
    groups = {
        "quant_algo": "mixed_precision",
        "quantization_config": {
            "config_groups": {
                "fp4": {
                    "weights": {"num_bits": 4, "type": "float", "group_size": 16},
                    "input_activations": {"num_bits": 4, "type": "float", "group_size": 16},
                    "targets": ["model.language_model.layers.0.mixer.in_proj"],
                },
                "fp8": {
                    "weights": {"num_bits": 8, "type": "float"},
                    "input_activations": {"num_bits": 8, "type": "float"},
                    "targets": ["model.language_model.layers.1.self_attn.q_proj"],
                },
            }
        },
    }
    assert _infer_quant_modes_from_raw_config(groups, "Nemotron4ForConditionalGeneration")["gemm_quant_mode"] == (
        common.GEMMQuantMode.nvfp4
    )


def test_native_operation_pickle_and_query_phase():
    gdp = GDPKernel("gdp", 1.0, "gdp_decode", "verify", 5632, 4, 40, 40, 64, 128, 3, 3, True)
    assert pickle.loads(pickle.dumps(gdp))._verify_width == 3
    for cls, phase in ((ContextNVSAModule, True), (GenerationNVSAModule, False)):
        op = cls("nvsa", 1.0, "Nemotron", 32, 1, 256, 1, 1, 128, 2048, "nvfp4", "bfloat16")
        assert pickle.loads(pickle.dumps(op))._kv_cache_dtype == common.KVCacheQuantMode.nvfp4
        _, kwargs = op._engine_query_plan({"batch_size": 1, "s": 2048})
        assert kwargs["is_context"] is phase


def test_state_geometry_and_exact_index_buffers():
    text = _trtllm_text_config()
    text["layer_types"] = ["linear_attention"] * 40 + ["shortcut_moe_attn"] * 12
    info = _parse_hf_config_json(text)
    info["raw_config"] = {"quant_algo": "nvfp4", "kv_cache_quant_algo": "nvfp4"}
    geometry = nemotron_shortcut_state_cache(
        info,
        tp_size=1,
        kvcache_quant_mode=None,
        nextn=0,
        max_batch_size=4,
        max_seq_len=2048,
    )
    assert geometry["total_bytes_per_token"] == 6528
    assert geometry["state_bytes_per_request"] == 59_187_200
    assert geometry["index_state_buffer_bytes"] == 16
    mtp = nemotron_shortcut_state_cache(
        info,
        tp_size=2,
        kvcache_quant_mode=None,
        nextn=2,
        max_batch_size=4,
        max_seq_len=2049,
    )
    assert mtp["total_bytes_per_token"] == 7072
    assert mtp["state_bytes_per_request"] == 29_593_600
    assert mtp["mtp_intermediate_scratch_bytes_per_slot"] == 3 * 29_593_600
    expected = 12 * 4 + 12 * 2048 * 4 + 12 * 2052 * 4
    assert mtp["index_state_buffer_bytes"] == expected
    assert index_state_buffer_bytes(4, 2049, 2, 2048, False) == expected + 12 * 2 * 2048 * 4


def test_estimate_state_cache_trtllm(tmp_path):
    from aisim_core.sdk.memory.state import estimate_state_cache

    text = _trtllm_text_config()
    text["layer_types"] = ["linear_attention"] * 40 + ["shortcut_moe_attn"] * 12
    (tmp_path / "config.json").write_text(json.dumps(text))
    result = estimate_state_cache(
        str(tmp_path),
        backend="trtllm",
        tp_size=2,
        kvcache_quant_mode="nvfp4",
        num_speculative_tokens=2,
        max_batch_size=4,
        max_seq_len=2049,
    )
    assert result["total_bytes_per_token"] == 7072
    assert result["state_bytes_per_request"] == 29_593_600
    for dcp_size in (0, 2, True):
        with pytest.raises(ValueError, match="dcp_size"):
            estimate_state_cache(str(tmp_path), backend="trtllm", dcp_size=dcp_size)


def test_state_geometry_refuses_missing_index_topk():
    text = _trtllm_text_config()
    del text["index_topk"]
    info = _parse_hf_config_json(text)
    with pytest.raises(ValueError, match="index_topk"):
        nemotron_shortcut_state_cache(
            info, tp_size=1, kvcache_quant_mode=None, nextn=0, max_batch_size=1, max_seq_len=1024
        )


@pytest.fixture
def checkpoint(tmp_path):
    text = _trtllm_text_config()
    text["layer_types"] = (
        ["linear_attention"] * 16 + ["shortcut_moe_gdp"] * 24 + ["shortcut_moe_attn"] * 12 + ["mlp"] * 4
    )
    document = {
        "architectures": ["Nemotron4ForConditionalGeneration"],
        "model_type": "nemotron4",
        "text_config": text,
        "spatial_merge_size": 2,
        "separate_video_embedder": True,
        "vision_config": {
            "num_hidden_layers": 30,
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "intermediate_size": 6144,
            "patch_size": 14,
            "image_size": 1540,
        },
    }
    targets = {}
    for index, kind in enumerate(text["layer_types"]):
        fp4, fp8 = [], []
        if kind in ("linear_attention", "shortcut_moe_gdp"):
            fp4 += ["mixer.in_proj", "mixer.out_proj"]
        if kind == "mlp":
            fp4 += ["mlp.up_proj", "mlp.down_proj"]
        if kind in ("shortcut_moe_gdp", "shortcut_moe_attn"):
            fp4 += ["moe.shared_experts.up_proj", "moe.shared_experts.down_proj", "moe.experts"]
            fp8 += ["moe.fc1_latent_proj", "moe.fc2_latent_proj"]
        if kind == "shortcut_moe_attn":
            fp8 += [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "self_attn.indexer.q_proj",
                "self_attn.indexer.k_proj",
            ]
        targets.update({f"model.language_model.layers.{index}.{key}": {"quant_algo": "NVFP4"} for key in fp4})
        targets.update({f"model.language_model.layers.{index}.{key}": {"quant_algo": "FP8"} for key in fp8})
    targets["lm_head"] = {"quant_algo": "FP8"}
    (tmp_path / "config.json").write_text(json.dumps(document))
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "modelopt", "version": "0.0.0"},
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_quant_algo": "NVFP4",
                    "quantized_layers": targets,
                    "exclude_modules": ["model.language_model.mtp*"],
                },
            }
        )
    )
    return tmp_path


def _trtllm_model(checkpoint, tp=1, ep=1, adp=1, nextn=0, language_only=True, **overrides):
    from aisim_core.sdk.config import ModelConfig
    from aisim_core.sdk.models import get_model

    config = ModelConfig(
        tp_size=tp,
        pp_size=1,
        attention_dp_size=adp,
        moe_tp_size=tp * adp // ep,
        moe_ep_size=ep,
        nextn=nextn,
        language_only=language_only,
        **overrides,
    )
    return get_model(str(checkpoint), config, "trtllm")


def _op(model, name, generation=False):
    return next(op for op in (model.generation_ops if generation else model.context_ops) if op._name == name)


@pytest.mark.parametrize("change", [{"layer_types": ["attn"]}, {"index_topk": None}])
def test_trtllm_refuses_unsupported_attention_layout(tmp_path, change):
    from aisim_core.sdk.errors import InvalidEngineConfigurationError

    text = {**_trtllm_text_config(), **change}
    (tmp_path / "config.json").write_text(json.dumps(text))
    with pytest.raises(InvalidEngineConfigurationError):
        _trtllm_model(tmp_path)


@pytest.mark.parametrize(
    ("distribution", "expected"),
    [("power_law", "power_law_1.2"), ("balanced", "balanced"), ("power_law_1.2", "power_law_1.2")],
)
def test_bf16_moe_source_and_distribution(checkpoint, distribution, expected):
    model = _trtllm_model(
        checkpoint, nextn=2, moe_quant_mode=common.MoEQuantMode.bfloat16, workload_distribution=distribution
    )
    for generation in (False, True):
        phase = "generation" if generation else "context"
        moe = _op(model, f"{phase}_moe_experts", generation)
        assert moe._quant_mode == common.MoEQuantMode.bfloat16
        assert moe._workload_distribution == expected
        assert moe._moe_kernel_source == "torch_grouped_mm_bf16"
    draft = _op(model, "draft_context_experts")
    assert draft._workload_distribution == expected
    assert draft._moe_kernel_source == "torch_grouped_mm_bf16"

    custom = _trtllm_model(checkpoint, moe_quant_mode=common.MoEQuantMode.bfloat16, moe_kernel_source="custom_bf16")
    assert _op(custom, "context_moe_experts")._moe_kernel_source == "custom_bf16"


def test_collector_parquet_prices_native_ops(checkpoint, tmp_path):
    root = tmp_path / "systems"
    root.mkdir()
    shutil.copyfile(Path(default_systems_path()) / "b200_sxm.yaml", root / "b200_sxm.yaml")
    data = root / "data" / "b200_sxm" / "trtllm" / "1.4.0rc7"
    data.mkdir(parents=True)
    model_name = "nvidia/nemotron4-super-nvfp4-aggressive-nvsa-20261118"
    geometry = {
        "batch_size": 1,
        "d_model": 5632,
        "d_conv": 4,
        "num_heads": 40,
        "num_groups": 40,
        "head_v_dim": 64,
        "head_k_dim": 128,
        "num_householder": 3,
        "write_intermediate_state": False,
        "model_name": model_name,
        "power": 100.0,
    }
    gdp = [
        {
            **geometry,
            "kernel_source": "gdp_recurrent",
            "phase": "context",
            "seq_len": 128,
            "verify_width": 0,
            "latency": 3.0,
        },
        {
            **geometry,
            "kernel_source": "gdp_decode",
            "phase": "generation",
            "seq_len": 1,
            "verify_width": 1,
            "latency": 5.0,
        },
    ]
    nvsa = {
        "architecture": "Nemotron4ForConditionalGeneration",
        "kv_cache_dtype": "nvfp4",
        "fmha_quant_mode": "bfloat16",
        "num_heads": 32,
        "verify_width": 1,
        "index_topk": 2048,
        "batch_size": 1,
        "seq_len": 128,
        "prefix": 0,
        "power": 100.0,
        "kernel_source": "nemotron_shortcut_nvfp4",
    }
    moe = {
        "moe_dtype": "bfloat16",
        "num_tokens": 128,
        "hidden_size": 1536,
        "inter_size": 7168,
        "topk": 10,
        "num_experts": 512,
        "moe_tp_size": 1,
        "moe_ep_size": 1,
        "distribution": "power_law_1.2",
        "kernel_source": "torch_grouped_mm_bf16",
        "default_eligible": False,
        "model_name": model_name,
        "latency": 13.0,
        "power": 100.0,
    }
    for filename, rows in (
        ("gdp_perf.parquet", gdp),
        ("nvsa_context_module_perf.parquet", [{**nvsa, "latency": 7.0}]),
        ("nvsa_generation_module_perf.parquet", [{**nvsa, "latency": 11.0}]),
        ("moe_perf.parquet", [moe]),
    ):
        pq.write_table(pa.Table.from_pylist(rows), data / filename)
    db = get_database_view(
        "b200_sxm",
        "trtllm",
        "1.4.0rc7",
        systems_paths=str(root),
        database_mode="SILICON",
        shared_layer=False,
        strict_provenance=False,
        allow_unlisted_version=True,
    )
    handle = EngineHandle.for_database(db, systems_path=str(root))
    model = _trtllm_model(checkpoint, moe_quant_mode=common.MoEQuantMode.bfloat16)
    for name, generation, expected in (
        ("context_gdp_recurrent", False, 3.0),
        ("generation_gdp_recurrent", True, 5.0),
        ("context_attn_nvsa", False, 7.0),
        ("generation_attn_nvsa", True, 11.0),
        ("context_moe_experts", False, 13.0),
    ):
        op = _op(model, name, generation)
        op._scale_factor = 1.0
        result = handle.evaluate_ops_json(f"[{op._spec_json()}]", is_context=not generation, batch_size=1, s=128, x=128)
        assert result[0][1] == pytest.approx(expected)


def test_checkpoint_graph_precision_and_width(checkpoint):
    model = _trtllm_model(checkpoint, tp=2, ep=2, nextn=2)
    assert model._cache_bytes_per_token() == 7072
    assert model._gdp_state_bytes_per_request() == 29_593_600
    assert _op(model, "context_wide_update")._scale_factor == 92 * 3
    assert _op(model, "context_wide_read")._scale_factor == 129 * 2
    assert _op(model, "context_rmsnorm")._scale_factor == 129 * 4
    assert _op(model, "generation_rmsnorm", True)._scale_factor == 129 * 4 * 3
    assert _op(model, "generation_rmsnorm", True)._draft_token_width == (1, 3)
    assert _op(model, "context_gdp_gated_norm")._scale_factor == 40 * 4
    assert _op(model, "context_moe_fc2_norm")._scale_factor == 36 * 4
    assert _op(model, "context_moe_shared_relu2")._scale_factor == 36 * 4
    assert _op(model, "context_mlp_relu2")._scale_factor == 4 * 4
    assert _op(model, "context_moe_routing")._scale_factor == 36 * 5
    assert _op(model, "draft_context_input_norms")._scale_factor == 8
    for name in ("attn_norm", "moe_norm", "final_norm", "fc2_norm", "shared_relu2"):
        assert _op(model, f"draft_context_{name}")._scale_factor == 4
    assert _op(model, "draft_context_routing")._scale_factor == 5
    wide = json.loads(_op(model, "context_wide_update")._spec_json())["Elementwise"]
    # u64 dimensions round each kernel independently; this geometry loses two bytes.
    assert wide["bytes_per_token"] * 3 == 2 * (39424 + 33792) - 2
    assert _op(model, "context_gdp_in_proj")._scale_factor == 40
    assert (_op(model, "context_gdp_in_proj")._n, _op(model, "context_gdp_in_proj")._k) == (15440, 5632)
    assert _op(model, "context_gdp_in_proj")._quant_mode == common.GEMMQuantMode.nvfp4
    assert _op(model, "context_mlp_up")._quant_mode == common.GEMMQuantMode.nvfp4
    assert _op(model, "context_moe_shared_up")._quant_mode == common.GEMMQuantMode.nvfp4
    for name, out in (("q", 4096), ("k", 256), ("v", 256), ("idx_q", 128), ("idx_k", 128)):
        op = _op(model, f"context_attn_{name}_proj")
        assert (op._n, op._k, op._quant_mode) == (out, 5632, common.GEMMQuantMode.fp8_static)
    assert _op(model, "context_attn_o_proj")._quant_mode == common.GEMMQuantMode.fp8_static
    assert _op(model, "context_moe_experts")._moe_kernel_source == "flashinfer_masked_nvfp4_eager"
    assert _op(model, "generation_moe_experts", True)._moe_kernel_source == "flashinfer_masked_nvfp4_graph"
    assert _op(model, "draft_context_experts")._moe_kernel_source == "torch_grouped_mm_bf16"
    assert _op(model, "draft_context_eh_proj")._quant_mode == common.GEMMQuantMode.bfloat16
    assert _op(model, "draft_generation_next_nvsa", True)._draft_token_width == (1, 3)
    assert _op(model, "draft_generation_next_nvsa", True)._scale_factor == 1
    assert _op(model, "generation_wide_read", True)._draft_token_width == (1, 3)
    assert _op(model, "generation_gdp_ar", True)._draft_token_width == (1, 3)
    assert _op(model, "generation_moe_latent_ar", True)._h == 1536


@pytest.mark.parametrize("nextn", [0, 1, 2, 3])
@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 2)])
def test_draft_passes_and_single_rank_collectives(checkpoint, nextn, tp, ep):
    from aisim_core.sdk.operations import CustomAllReduce

    model = _trtllm_model(checkpoint, tp=tp, ep=ep, nextn=nextn)
    draft = [op for op in model.generation_ops if op._name.endswith("_eh_proj")]
    assert sum(op._scale_factor for op in draft) == nextn
    if nextn:
        assert _op(model, "draft_generation_eh_proj", True)._scale_factor == 1
    if nextn > 1:
        followup = _op(model, "draft_generation_next_eh_proj", True)
        assert followup._scale_factor == nextn - 1
        assert followup._draft_token_width == (1, nextn + 1)
    else:
        assert not any(op._name.startswith("draft_generation_next_") for op in model.generation_ops)
    for phase in (model.context_ops, model.generation_ops):
        assert any(isinstance(op, CustomAllReduce) for op in phase) == (tp > 1)


def test_adp_latent_communications_and_override(checkpoint):
    model = _trtllm_model(checkpoint, tp=1, ep=2, adp=2)
    assert _op(model, "context_moe_latent_ag")._num_elements_per_token == 1536
    assert _op(model, "context_moe_route_ag")._num_elements_per_token == 20
    assert _op(model, "context_moe_route_ag")._scale_factor == 72
    assert _op(model, "context_moe_latent_rs")._num_elements_per_token == 3072
    assert _op(model, "generation_moe_route_ag", True)._scale_factor == 72
    draft = _trtllm_model(checkpoint, tp=1, ep=2, adp=2, nextn=2)
    assert _op(draft, "draft_context_route_ag")._scale_factor == 2
    assert _op(draft, "draft_context_latent_rs")._num_elements_per_token == 3072
    assert not any(op._name == "context_moe_latent_ar" for op in model.context_ops)
    override = _trtllm_model(
        checkpoint, gemm_quant_mode=common.GEMMQuantMode.bfloat16, moe_quant_mode=common.MoEQuantMode.bfloat16
    )
    assert _op(override, "context_attn_qkv_proj")._quant_mode == common.GEMMQuantMode.bfloat16
    assert _op(override, "context_attn_qkv_proj")._n == 32 * 256 + 2 * 256
    assert _op(override, "context_attn_idx_qk_proj")._quant_mode == common.GEMMQuantMode.bfloat16
    assert _op(override, "context_attn_idx_qk_proj")._n == 2 * 128
    assert not any(op._name == "context_attn_q_proj" for op in override.context_ops)
    assert _op(override, "context_moe_experts")._quant_mode == common.MoEQuantMode.bfloat16
    lane = _trtllm_model(checkpoint, nextn=2, moe_kernel_source="custom_nvfp4")
    assert _op(lane, "context_moe_experts")._moe_kernel_source == "custom_nvfp4"
    assert _op(lane, "draft_context_experts")._moe_kernel_source == "torch_grouped_mm_bf16"


def test_unlisted_modelopt_projection_is_bf16(checkpoint):
    sidecar_path = checkpoint / "hf_quant_config.json"
    sidecar = json.loads(sidecar_path.read_text())
    targets = sidecar["quantization"]["quantized_layers"]
    for key in list(targets):
        if key.endswith(".self_attn.k_proj"):
            del targets[key]
    sidecar_path.write_text(json.dumps(sidecar))
    model = _trtllm_model(checkpoint)
    assert _op(model, "context_attn_k_proj")._quant_mode == common.GEMMQuantMode.bfloat16
    assert _op(model, "context_attn_v_proj")._quant_mode == common.GEMMQuantMode.fp8_static


def test_heterogeneous_layer_precision_fails_closed(checkpoint):
    from aisim_core.sdk.errors import InvalidEngineConfigurationError

    sidecar_path = checkpoint / "hf_quant_config.json"
    sidecar = json.loads(sidecar_path.read_text())
    targets = sidecar["quantization"]["quantized_layers"]
    key = next(key for key in targets if key.endswith(".self_attn.k_proj"))
    del targets[key]
    sidecar_path.write_text(json.dumps(sidecar))
    with pytest.raises(InvalidEngineConfigurationError, match="inconsistent checkpoint precision"):
        _trtllm_model(checkpoint)


def test_resident_cache_vision_and_scratch(checkpoint):
    trunk = _trtllm_model(checkpoint)
    mtp = _trtllm_model(checkpoint, nextn=2)
    vision = _trtllm_model(checkpoint, language_only=False)
    tp2 = _trtllm_model(checkpoint, tp=2, ep=2, nextn=2)
    assert trunk._cache_bytes_per_token() == 6528
    assert trunk.get_kvcache_bytes_per_sequence(0) == 59_187_200
    assert trunk.get_kvcache_max_tokens(59_187_200 + 6528 * 11) == 11
    assert trunk.get_kvcache_batch_capacity(2 * 59_187_200 + 6528 * 17, 2) == 17
    assert 239e9 < trunk.get_resident_weights_bytes() < 243e9
    assert 22e9 < mtp.get_resident_weights_bytes() - trunk.get_resident_weights_bytes() < 24e9
    # Vision encoder weights live on encoder_ops so kv_cache/base_backend add them once.
    assert vision.get_resident_weights_bytes() == trunk.get_resident_weights_bytes()
    assert 3e9 < sum(op.get_weights() for op in vision.encoder_ops) < 4e9
    assert tp2.get_resident_weights_bytes() < mtp.get_resident_weights_bytes()
    assert mtp.get_mtp_intermediate_scratch_bytes(4) == 4 * 3 * 59_187_200
    assert mtp.get_index_state_buffer_bytes(4, 2048) == 48
    assert mtp.get_index_state_buffer_bytes(4, 2049) == 12 * (4 + 2048 * 4 + 2052 * 4)
    assert len([op for op in vision.encoder_ops if "encoder_projector_fc" in op._name and "gemm" in op._name]) == 3
    assert [op._name for op in vision.encoder_ops if "encoder_projector_fc" in op._name and "act" in op._name] == [
        "encoder_projector_fc1_act"
    ]
    assert [
        (op._k, op._n) for op in vision.encoder_ops if "encoder_projector_fc" in op._name and "gemm" in op._name
    ] == [
        (8192, 2048),
        (2048, 5632),
        (5632, 5632),
    ]


def test_sparse_offload_and_state_replay_graphs(checkpoint):
    from aisim_core.sdk.errors import InvalidEngineConfigurationError

    sparse = _trtllm_model(checkpoint, sparse_kv_offload={"miss_rate": 0.5, "fetch_overlap": 0.25})
    assert sparse._cache_bytes_per_token() == 3072
    for op in (_op(sparse, "context_attn_nvsa"), _op(sparse, "generation_attn_nvsa", True)):
        assert op._sparse_kv_offload
        assert op._sparse_kv_miss_rate == 0.5
        assert op._sparse_kv_fetch_overlap == 0.25
    replay = _trtllm_model(checkpoint, nextn=2, spec_state_mode="state_replay")
    promotion = _trtllm_model(checkpoint, nextn=2)
    assert replay.get_mtp_intermediate_scratch_bytes(4) == 0
    assert promotion.get_mtp_intermediate_scratch_bytes(4) == 4 * 3 * 59_187_200
    replay_verify = [op for op in replay.generation_ops if isinstance(op, GDPKernel)]
    promotion_verify = [op for op in promotion.generation_ops if isinstance(op, GDPKernel)]
    assert replay_verify and all(not op._write_intermediate_state for op in replay_verify)
    assert any(op._write_intermediate_state for op in promotion_verify)
    with pytest.raises(InvalidEngineConfigurationError):
        _trtllm_model(checkpoint, nextn=2, sparse_kv_offload={"miss_rate": 0.5, "fetch_overlap": 0.0})
    with pytest.raises(InvalidEngineConfigurationError):
        _trtllm_model(checkpoint, sparse_kv_offload={"miss_rate": float("nan"), "fetch_overlap": 0.0})


def test_state_replay_memory_helper(checkpoint):
    from aisim_core.sdk.memory.state import estimate_state_cache

    result = estimate_state_cache(
        str(checkpoint), backend="trtllm", num_speculative_tokens=2, spec_state_mode="state_replay"
    )
    assert result["mtp_intermediate_scratch_bytes_per_slot"] == 0


def test_sparse_offload_public_perf_model(checkpoint):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    common_config = dict(
        model=str(checkpoint),
        system="gb200",
        backend="trtllm",
        worker_type="aggregated",
        tp=2,
        moe_tp_size=1,
        moe_ep_size=2,
        database_mode="SOL",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    base = RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**common_config))
    sparse = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            **common_config,
            estimator_config={"op_level": {"sparse_kv_offload": {"miss_rate": 1.0, "fetch_overlap": 0.0}}},
        )
    )
    try:
        base_ms = base.static_phase_latency(batch_size=1, input_tokens=4096, output_tokens=2, prefill=False)
        sparse_ms = sparse.static_phase_latency(batch_size=1, input_tokens=4096, output_tokens=2, prefill=False)
        assert sparse_ms > base_ms
    finally:
        base.close()
        sparse.close()


def test_state_replay_public_perf_model(checkpoint):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    config = dict(
        model=str(checkpoint),
        system="gb200",
        backend="trtllm",
        worker_type="aggregated",
        tp=2,
        moe_tp_size=1,
        moe_ep_size=2,
        nextn=2,
        database_mode="SOL",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    promotion = RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**config))
    replay = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(**config, estimator_config={"op_level": {"spec_state_mode": "state_replay"}})
    )
    try:
        promotion_ms = promotion.static_phase_latency(batch_size=1, input_tokens=4096, output_tokens=2, prefill=False)
        replay_ms = replay.static_phase_latency(batch_size=1, input_tokens=4096, output_tokens=2, prefill=False)
        assert 0 < replay_ms < promotion_ms
    finally:
        promotion.close()
        replay.close()


def test_backend_memory_counts_vision_once_and_mtp_scratch(checkpoint):
    from types import SimpleNamespace

    from aisim_core.sdk.backends.trtllm_backend import TRTLLMBackend

    model = _trtllm_model(checkpoint, nextn=2, language_only=False)
    backend = TRTLLMBackend()
    db = SimpleNamespace(system_spec={"misc": {"nccl_mem": {1: 0}, "other_mem": 0}})
    encoder = backend._get_encoder_component_memory(model, 1, 1)
    usage = backend._get_memory_usage(
        model,
        db,
        batch_size=4,
        beam_width=1,
        isl=4096,
        osl=1,
        num_tokens=1024,
        encoder_memory=encoder,
        mtp_activation_scaling=False,
    )
    assert usage["weights"] == pytest.approx(model.get_resident_weights_bytes() / (1 << 30) + encoder["weights"])
    expected = (
        2 * 1024 * 8192 * 22
        + 1024 * 5632 * 512 * 10 / 128 * 4
        + model.get_additional_activation_bytes(1024)
        + model.get_index_state_buffer_bytes(4, model._context_length)
        + model.get_mtp_intermediate_scratch_bytes(4)
        + encoder["activations"] * (1 << 30)
    )
    assert usage["activations"] * (1 << 30) == pytest.approx(expected)


@pytest.mark.parametrize("backend_name", ["vllm", "sglang"])
def test_non_trtllm_backend_memory_uses_generic_accounting(model_path, monkeypatch, backend_name):
    from types import SimpleNamespace

    from aisim_core.sdk.backends.factory import get_backend

    original = _model(model_path)
    model = get_model(model_path, original.config, backend_name)
    model._nextn = 1
    backend = get_backend(backend_name)
    db = SimpleNamespace(system_spec={"misc": {"nccl_mem": {1: 0}, "other_mem": 0}})
    monkeypatch.setattr(
        model, "get_mtp_intermediate_scratch_bytes", lambda _: pytest.fail("unexpected TRT-LLM scratch")
    )
    args = {"batch_size": 1, "beam_width": 1, "isl": 1024, "osl": 1, "num_tokens": 1 << 20}
    baseline = backend._get_memory_usage(model, db, **args)
    monkeypatch.setattr(model, "get_additional_activation_bytes", lambda _: 1 << 30)
    usage = backend._get_memory_usage(model, db, encoder_memory={"weights": 1.5}, **args)

    assert usage["weights"] == pytest.approx(model.get_resident_weights_bytes() / (1 << 30) + 1.5)
    assert usage["activations"] - baseline["activations"] == pytest.approx(2 * (1 + backend.ACTIVATION_OVERHEAD_FRAC))


@pytest.mark.parametrize(
    "system,tp,ep,adp",
    [
        ("gb200", 2, 2, 1),
        ("gb200", 4, 4, 1),
        ("gb200", 1, 2, 2),
        ("b300_sxm", 1, 1, 1),
    ],
)
@pytest.mark.parametrize("nextn", [0, 2])
def test_sol_forward_pass(checkpoint, system, tp, ep, adp, nextn):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    perf = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=str(checkpoint),
            system=system,
            backend="trtllm",
            worker_type="aggregated",
            tp=tp,
            attention_dp=adp,
            moe_tp_size=tp * adp // ep,
            moe_ep_size=ep,
            nextn=nextn,
            database_mode="SOL",
            estimation_mode="op_level",
            fallback_policy="deny",
        )
    )
    try:
        assert perf.static_phase_latency(batch_size=1, input_tokens=4096, output_tokens=2, prefill=True) > 0
        assert perf.static_phase_latency(batch_size=1, input_tokens=4096, output_tokens=2, prefill=False) > 0
        metrics = [
            {
                "dp_rank": rank,
                "scheduled_requests": {"num_decode_requests": 1, "sum_decode_kv_tokens": 4096},
            }
            for rank in range(adp)
        ]
        assert perf.estimate_forward_pass_time_ms(metrics) > 0
    finally:
        perf.close()


def test_silicon_missing_native_data_fails_closed(checkpoint):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel
    from aisim_core.sdk.errors import PerfDataNotAvailableError

    with pytest.raises(PerfDataNotAvailableError) as error:
        perf = RustForwardPassPerfModel.best_available(
            ForwardPassPerfModelConfig(
                model=str(checkpoint),
                system="gb200",
                backend="trtllm",
                worker_type="aggregated",
                tp=2,
                moe_tp_size=1,
                moe_ep_size=2,
                database_mode="SILICON",
                estimation_mode="op_level",
                fallback_policy="deny",
            )
        )
        try:
            perf.static_phase_latency(batch_size=1, input_tokens=4096, output_tokens=2, prefill=True)
        finally:
            perf.close()
    assert "no_nvfp4_kv_data" not in str(error.value)


def test_trtllm_tied_embeddings_exclude_lm_head_from_resident_weights(tmp_path):
    untied_dir, tied_dir = tmp_path / "untied", tmp_path / "tied"
    untied_dir.mkdir()
    tied_dir.mkdir()
    text = _trtllm_text_config()
    (untied_dir / "config.json").write_text(
        json.dumps({"architectures": ["Nemotron4ForConditionalGeneration"], "text_config": text})
    )
    (tied_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Nemotron4ForConditionalGeneration"],
                "text_config": {**text, "tie_word_embeddings": True},
            }
        )
    )
    cfg = sdk_config.ModelConfig(tp_size=2, moe_tp_size=1, moe_ep_size=2)
    untied = get_model(str(untied_dir), cfg, "trtllm")
    tied = get_model(str(tied_dir), cfg, "trtllm")
    expected_delta = (text["vocab_size"] // 2) * text["hidden_size"] * 2
    assert untied.get_resident_weights_bytes() - tied.get_resident_weights_bytes() == pytest.approx(expected_delta)


def test_logits_gemm_naming_and_flat_causallm_nvsa_arch(checkpoint, tmp_path):
    from aisim_core.sdk.nemotron_shortcut import ARCHITECTURE

    config = json.loads((checkpoint / "config.json").read_text())
    flat = dict(config["text_config"], architectures=["NemotronShortcutForCausalLM"])
    (tmp_path / "config.json").write_text(json.dumps(flat))
    model = _trtllm_model(tmp_path, nextn=1)
    assert _op(model, "context_logits_gemm")._n == flat["vocab_size"]
    assert _op(model, "draft_context_logits_gemm")._n == flat["vocab_size"]
    assert _op(model, "context_attn_nvsa")._architecture == ARCHITECTURE
    assert _op(model, "generation_attn_nvsa", True)._architecture == ARCHITECTURE


def test_index_state_memory_without_context_length_uses_sequence_budget(checkpoint):
    from types import SimpleNamespace
    from unittest.mock import patch

    from aisim_core.sdk.backends.factory import get_backend

    model = _trtllm_model(checkpoint, nextn=2)
    backend = get_backend("trtllm")
    db = SimpleNamespace(system_spec={"misc": {"nccl_mem": {1: 0}, "other_mem": 0}})
    with patch.object(model, "get_index_state_buffer_bytes", wraps=model.get_index_state_buffer_bytes) as index_bytes:
        backend._get_memory_usage(
            model,
            db,
            batch_size=4,
            beam_width=1,
            isl=4096,
            osl=8,
            num_tokens=1024,
            max_seq_len=1,
            mtp_activation_scaling=False,
        )
    index_bytes.assert_called_once_with(4, model._context_length)

    model._context_length = None
    usage = backend._get_memory_usage(
        model, db, batch_size=4, beam_width=1, isl=4096, osl=8, num_tokens=1024, mtp_activation_scaling=False
    )
    assert usage["activations"] > 0


def test_index_state_buffer_scales_with_batch_size_not_tokens(checkpoint):
    from types import SimpleNamespace

    from aisim_core.sdk.backends.factory import get_backend

    model = _trtllm_model(checkpoint, nextn=2)
    backend = get_backend("trtllm")
    db = SimpleNamespace(system_spec={"misc": {"nccl_mem": {1: 0}, "other_mem": 0}})
    small_bs = backend._get_memory_usage(
        model, db, batch_size=4, beam_width=1, isl=4096, osl=1, num_tokens=1024, mtp_activation_scaling=False
    )
    big_bs = backend._get_memory_usage(
        model, db, batch_size=8, beam_width=1, isl=4096, osl=1, num_tokens=1024, mtp_activation_scaling=False
    )
    delta_bytes = (big_bs["activations"] - small_bs["activations"]) * (1 << 30)
    expected_delta = (
        model.get_index_state_buffer_bytes(8, model._context_length)
        - model.get_index_state_buffer_bytes(4, model._context_length)
        + model.get_mtp_intermediate_scratch_bytes(8)
        - model.get_mtp_intermediate_scratch_bytes(4)
    )
    assert delta_bytes == pytest.approx(expected_delta)


def test_kv_cache_colocated_encoder_counts_vision_once_and_fpm_rejects_shortcut_knobs(checkpoint):
    from aisim_core.sdk.memory import estimate_kv_cache

    common_kwargs = {
        "system": "gb300",
        "backend": "trtllm",
        "memory_fraction_kind": "of_free",
        "memory_fraction_value": 0.9,
        "max_num_tokens": 4096,
        "max_batch_size": 4,
        "tp_size": 2,
        "moe_ep_size": 2,
        "gpu_memory_capacity_bytes_override": 288 * (1 << 30),
    }
    base = estimate_kv_cache(str(checkpoint), colocated_encoder=False, **common_kwargs)
    colocated = estimate_kv_cache(str(checkpoint), colocated_encoder=True, **common_kwargs)
    vision = _trtllm_model(checkpoint, tp=2, ep=2, language_only=False)
    expected_vision = sum(op.get_weights() for op in vision.encoder_ops)
    assert colocated["memory_breakdown"]["weights_bytes"] - base["memory_breakdown"]["weights_bytes"] == pytest.approx(
        expected_vision
    )

    for kwargs in (
        {"sparse_kv_offload": {"miss_rate": 0.5, "fetch_overlap": 0.0}},
        {"spec_state_mode": "state_replay"},
    ):
        with pytest.raises(ValueError, match="FPM profiles do not support"):
            estimate_kv_cache(str(checkpoint), fpm_profile={}, **common_kwargs, **kwargs)


def test_state_cache_validates_trtllm_layer_types_and_mtp(checkpoint, tmp_path):
    import copy

    from aisim_core.sdk.memory import estimate_state_cache

    base = json.loads((checkpoint / "config.json").read_text())
    bad_layers = tmp_path / "bad_layers"
    bad_layers.mkdir()
    cfg = copy.deepcopy(base)
    cfg["text_config"]["layer_types"] = ["attn"]
    cfg["text_config"]["num_hidden_layers"] = 1
    (bad_layers / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="layer types"):
        estimate_state_cache(str(bad_layers), backend="trtllm")

    bad_mtp = tmp_path / "bad_mtp"
    bad_mtp.mkdir()
    cfg = copy.deepcopy(base)
    cfg["text_config"]["mtp_use_repeated_layer"] = False
    (bad_mtp / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="MTP"):
        estimate_state_cache(str(bad_mtp), backend="trtllm", num_speculative_tokens=1)


def test_strict_shortcut_config_vision_and_conflicting_config_groups(checkpoint, tmp_path):
    import copy

    from aisim_core.sdk.models import _get_model_info
    from aisim_core.sdk.models.helpers import merged_mixed_precision_targets
    from aisim_core.sdk.nemotron_shortcut import NemotronShortcutConfig

    with pytest.raises(ValueError, match="conflicting algorithms"):
        merged_mixed_precision_targets(
            {
                "quantization_config": {
                    "config_groups": {
                        "g0": {"targets": ["Linear"], "weights": {"num_bits": 8, "type": "float"}},
                        "g1": {"targets": ["Linear"], "weights": {"num_bits": 4, "type": "float"}},
                    }
                }
            }
        )

    base = json.loads((checkpoint / "config.json").read_text())
    for bad, match in (
        ({"index_topk": 6}, "multiple of 4"),
        ({"residual_in_fp32": "false"}, "residual_in_fp32 must be a boolean"),
        ({"mtp_use_repeated_layer": 1}, "mtp_use_repeated_layer must be a boolean"),
        ({"num_nextn_predict_layers": -1}, "num_nextn_predict_layers"),
        ({"num_nextn_predict_layers": True}, "num_nextn_predict_layers"),
    ):
        text = dict(base["text_config"], **bad)
        with pytest.raises(ValueError, match=match):
            NemotronShortcutConfig.from_text_config(text, require_vllm_flags=False)

    for index, (bad_vision, match) in enumerate(
        (
            ({"model_type": "siglip"}, "pixtral"),
            ({"head_dim": 64}, "head_dim"),
            ({"patch_size": 0}, "patch_size"),
        )
    ):
        case_dir = tmp_path / f"vision_{index}"
        case_dir.mkdir()
        cfg = copy.deepcopy(base)
        cfg["vision_config"].update(bad_vision)
        (case_dir / "config.json").write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match=match):
            _get_model_info(str(case_dir))
