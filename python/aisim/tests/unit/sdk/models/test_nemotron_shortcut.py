# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron shortcut registration for fitted-estimator simulation.

The config is synthetic and tiny: it exercises every layer kind with sizes
chosen for hand-checkable arithmetic, not the geometry of a real checkpoint.
"""

import json
from importlib import resources

import pytest

from aisim_core.sdk import common, utils
from aisim_core.sdk import config as sdk_config
from aisim_core.sdk.memory import KVCacheEstimator, estimate_kv_cache
from aisim_core.sdk.models import check_is_moe, get_model
from aisim_core.sdk.models.helpers import _infer_quant_modes_from_raw_config
from aisim_core.sdk.models.nemotron_shortcut import CAPACITY_REFUSAL, OP_LEVEL_REFUSAL
from aisim_core.sdk.nemotron_shortcut import NemotronShortcutConfig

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
