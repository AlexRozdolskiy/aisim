# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""K3.1's sparse attention must retain the K3 backbone without borrowing dense MLA."""

import json
import pickle
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from aisim_core import _native
from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
from aisim_core.sdk import (
    ForwardPassPerfModelConfig,
    RustForwardPassPerfModel,
    common,
    config,
    engine,
    memory,
    perf_database,
)
from aisim_core.sdk.config_builders import resolve_dspark_nextn, resolve_nextn_auto
from aisim_core.sdk.errors import InvalidEngineConfigurationError
from aisim_core.sdk.models import get_model, resolve_context_fmha_by_data
from aisim_core.sdk.models.helpers import attention_op_keys, resolve_kimi_k3_moe_arch_mode
from aisim_core.sdk.models.kimi_k31_allreduce import (
    apply_kimi_fused_allreduce,
    generation_inventory_digest,
)
from aisim_core.sdk.speculation.base import SpeculationConfig
from aisim_core.sdk.utils import _parse_hf_config_json, get_model_config_from_model_path

pytestmark = pytest.mark.unit

ARCHITECTURE = "KimiK31ForConditionalGeneration"


@pytest.fixture
def k31_config():
    # Synthetic extension of the already bundled K3 fixture. This is not a
    # copied K3.1 checkpoint config; the indexer fields define the tested contract.
    raw = deepcopy(get_model_config_from_model_path("moonshotai/Kimi-K3")["raw_config"])
    raw["architectures"] = [ARCHITECTURE]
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
    return raw


def _write_checkpoint(tmp_path, raw):
    (tmp_path / "config.json").write_text(json.dumps(raw))
    return str(tmp_path)


def _model_config(**overrides):
    overrides.setdefault("kvcache_quant_mode", common.KVCacheQuantMode.bfloat16)
    return config.ModelConfig(tp_size=8, moe_tp_size=1, moe_ep_size=8, **overrides)


@pytest.mark.parametrize("architecture", ["KimiK3ForConditionalGeneration", ARCHITECTURE])
@pytest.mark.parametrize("pp_size", [2, 3, 4, 8])
def test_kimi_rank_memory_requires_pipeline_stage_geometry(tmp_path, k31_config, architecture, pp_size):
    k31_config["architectures"] = [architecture]
    if architecture == "KimiK3ForConditionalGeneration":
        k31_config["text_config"].pop("dsa_config")
    model = get_model(_write_checkpoint(tmp_path, k31_config), _model_config(pp_size=pp_size), "sglang")
    # Whole-decoder geometry remains 24 latent layers of 512 + 64 elements.
    # Its 93 layers do not identify an equal resident token/state layout per stage.
    assert model.get_kvcache_elements_per_token() == 24 * (512 + 64)
    for query in (
        model.get_kvcache_rank_bytes_per_token,
        lambda: model.get_kvcache_rank_bytes_per_sequence(128),
        lambda: model.get_kvcache_rank_batch_capacity(1 << 30, 8),
    ):
        with pytest.raises(ValueError, match="requires the resident attention layers on each stage"):
            query()


def _specs(model, phase):
    return json.loads(engine._ops_json(getattr(model, f"{phase}_ops")))


def test_k31_gb300_compiles_shipped_allreduce_profile(tmp_path, k31_config, monkeypatch, caplog):
    checkpoint = _write_checkpoint(tmp_path, k31_config)
    monkeypatch.setattr("aisim_core.sdk.models.helpers._resolve_model_checkpoint", lambda *_: (checkpoint, None))

    def compile_wire(version, root, shared_layer=False):
        spec = engine.compile_engine(
            "moonshotai/Kimi-K3.1-Pro",
            "gb300",
            "sglang",
            version,
            systems_path=str(root),
            shared_layer=shared_layer,
            tp_size=8,
            moe_tp_size=8,
            moe_quant_mode="w4a8_mxfp4_mxfp8",
            attention_backend="flashmla",
        )
        return json.loads(_native.engine_spec_json_from_bincode(spec))

    wire = compile_wire("0.5.21", PACKAGED_SYSTEMS_DIR, shared_layer=True)
    (moe,) = [op for op in wire["generation_ops"] if "KimiK31FusedMoe" in op.get("Fallback", {}).get("primary", {})]
    (fused,) = [
        op for op in wire["generation_ops"] if "KimiK31FusedAllReduce" in op.get("Fallback", {}).get("primary", {})
    ]
    components = fused["Fallback"]["fallback"]
    assert len(components) == 7
    for phase, ops in (("context", wire["context_ops"]), ("generation", components)):
        (pre_dispatch,) = [
            op["MoeDispatch"] for op in ops if op.get("MoeDispatch", {}).get("name") == f"{phase}_moe_pre_dispatch"
        ]
        assert pre_dispatch["attn_ar_modeled"] is True
    cells = fused["Fallback"]["primary"]["KimiK31FusedAllReduce"]["cells"]
    assert [(c["batch"], c["past"]) for c in cells] == [(b, s) for b in (1, 4) for s in (512, 2048, 6144)]
    profile = Path("profiles/kimi_k31/gb300/sglang/0.5.21/kimi_k31_fused_allreduce_graph.json")
    shipped = (PACKAGED_SYSTEMS_DIR / profile).read_bytes()
    card = json.loads(shipped)
    custom_root = tmp_path / "custom"
    path = custom_root / profile
    path.parent.mkdir(parents=True)
    (custom_root / "gb300.yaml").symlink_to(PACKAGED_SYSTEMS_DIR / "gb300.yaml")
    path.write_bytes(shipped)
    native_slot = path.parent.parent / card["native_version"]
    missing = compile_wire(card["native_version"], custom_root)
    assert fused not in missing["generation_ops"] and all(op in missing["generation_ops"] for op in components)
    assert str(native_slot / path.name) in caplog.text
    native_slot.mkdir()
    (native_slot / path.name).symlink_to(path)
    native_ar = compile_wire(card["native_version"], custom_root)
    for ar_only in (native_ar, compile_wire("0.5.21", PACKAGED_SYSTEMS_DIR)):
        assert fused in ar_only["generation_ops"] and moe not in ar_only["generation_ops"]
        assert all(op in ar_only["generation_ops"] for op in moe["Fallback"]["fallback"])
    moe_card = (PACKAGED_SYSTEMS_DIR / profile).with_name("kimi_k31_fused_moe_graph.json")
    (native_slot / moe_card.name).symlink_to(moe_card)
    native = compile_wire(card["native_version"], custom_root)
    assert native["engine"]["backend_version"] == card["native_version"]
    assert native.get("afd_plan") is None
    assert fused in native["generation_ops"] and moe in native["generation_ops"]
    assert native["context_ops"] == missing["context_ops"] == wire["context_ops"]
    deployment = {**wire["engine"], "backend_version": "0.5.21"}
    for key in ("native_version", "native_image_digest", "config_sha256", "generation_inventory_sha256"):
        path.write_text(json.dumps({**card, key: "mismatch"}))
        with pytest.raises(InvalidEngineConfigurationError, match="incompatible native Kimi all-reduce"):
            apply_kimi_fused_allreduce(components, deployment, str(custom_root))
    row_without_latency = {k: v for k, v in card["rows"][0].items() if k != "exposed_ms"}
    for payload in ("{", json.dumps({**card, "rows": [row_without_latency]})):
        path.write_text(payload)
        with pytest.raises(InvalidEngineConfigurationError, match="incompatible native Kimi all-reduce"):
            apply_kimi_fused_allreduce(components, deployment, str(custom_root))
    # The incompatible card is present in both slots. These gates must run before loading it.
    (path.parent.parent / "0.5.20").symlink_to(path.parent, target_is_directory=True)
    for change in ({"model_name": checkpoint}, {"backend_version": "0.5.20"}, {"tp_size": 4}):
        assert apply_kimi_fused_allreduce(components, {**deployment, **change}, str(custom_root)) is components

    # Match each inventory digest so these cases reach the component-scope checks.
    digest = generation_inventory_digest(components)
    path.write_text(json.dumps({**card, "generation_inventory_sha256": digest.upper()}))
    assert apply_kimi_fused_allreduce(components, deployment, str(custom_root))[-1] == fused
    kind, payload = next(iter(components[0].items()))
    for ops in (
        components[1:],
        [*components[1:], components[1]],
        [{"Gemm": payload}, *components[1:]],
        [{kind: {**payload, "scale_factor": 0}}, *components[1:]],
    ):
        path.write_text(json.dumps({**card, "generation_inventory_sha256": generation_inventory_digest(ops)}))
        assert apply_kimi_fused_allreduce(ops, deployment, str(custom_root)) is ops
    assert apply_kimi_fused_allreduce(components, wire["engine"], str(PACKAGED_SYSTEMS_DIR)) is components
    assert "generation inventory SHA-256" in caplog.text
    caplog.clear()
    assert apply_kimi_fused_allreduce(components, wire["engine"], str(tmp_path)) is components
    assert "native calibration is missing" in caplog.text
    for spec in (fused, moe):
        wrapped = _native.op_from_spec_json(json.dumps(spec))
        assert json.loads(pickle.loads(pickle.dumps(wrapped._primary))._spec_json()) == spec["Fallback"]["primary"]
        for op in (wrapped, pickle.loads(pickle.dumps(wrapped))):
            assert json.loads(op._primary._spec_json()) == spec["Fallback"]["primary"]
            assert [json.loads(child._spec_json()) for child in op._fallback] == spec["Fallback"]["fallback"]

    moe_components = moe["Fallback"]["fallback"]
    gemm = next(op for op in moe_components if "Gemm" in op)
    serial = [fused["Fallback"]["primary"], moe["Fallback"]["primary"], gemm]
    primary = {"Overlap": {"name": "serial", "group_a": serial, "group_b": []}}
    fallback = [*components, *moe_components, gemm]
    wrapped = _native.op_from_spec_json(
        json.dumps({"Fallback": {"name": "paired", "primary": primary, "fallback": fallback}})
    )
    assert wrapped.get_weights() == sum(child.get_weights() for child in wrapped._fallback)


@pytest.mark.parametrize("explicit", [None, common.KVCacheQuantMode.bfloat16])
def test_k31_unspecified_kv_uses_fp8_in_model(tmp_path, k31_config, explicit):
    path = _write_checkpoint(tmp_path, k31_config)
    mc = _model_config(kvcache_quant_mode=explicit, attention_backend="flashmla")
    model = get_model(path, mc, "sglang")
    expected = explicit or common.KVCacheQuantMode.fp8
    assert model.config.kvcache_quant_mode == expected


def test_k31_unspecified_kv_requires_fp8_layout(tmp_path, k31_config):
    with pytest.raises(ValueError, match="FP8 KV requires attention_backend"):
        get_model(_write_checkpoint(tmp_path, k31_config), _model_config(kvcache_quant_mode=None), "sglang")


def test_k31_bf16_analytic_sol_prices_without_measured_coverage(tmp_path, k31_config):
    # Analytic BF16 SOL needs no measured DSA rows.
    model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=_write_checkpoint(tmp_path, k31_config),
            system="b300_sxm",
            backend="sglang",
            worker_type="aggregated",
            tp=8,
            moe_tp_size=1,
            moe_ep_size=8,
            database_mode="SOL",
            estimation_mode="op_level",
            kvcache_quant_mode="bfloat16",
        )
    )
    assert (
        model.estimate_forward_pass_time_ms(
            [
                {
                    "version": 1,
                    "wall_time": 0.0,
                    "scheduled_requests": {
                        "num_prefill_requests": 0,
                        "sum_prefill_tokens": 0,
                        "num_decode_requests": 1,
                        "sum_decode_kv_tokens": 4096,
                    },
                }
            ]
        )
        > 0
    )


@pytest.mark.parametrize("phase", ["context", "generation"])
@pytest.mark.parametrize("backend", ["flashmla", "trtllm_mla"])
@pytest.mark.parametrize("has_requested_lane", [False, True])
def test_k31_silicon_capability_requires_selected_physical_lane(phase, backend, has_requested_lane):
    requested = "flashmla_kv" if backend == "flashmla" else "trtllm"
    other = "trtllm" if backend == "flashmla" else "flashmla_kv"
    bucket = requested if has_requested_lane else other
    gemm_slice = {common.GEMMQuantMode.bfloat16: {ARCHITECTURE: {bucket: {12: object()}}}}
    db = SimpleNamespace(
        supported_quant_mode={"dsa_context_module": ["bfloat16"], "dsa_generation_module": ["fp8"]},
        _context_dsa_module_data={common.FMHAQuantMode.bfloat16: {common.KVCacheQuantMode.fp8: gemm_slice}},
        _generation_dsa_module_data={common.KVCacheQuantMode.fp8: gemm_slice},
    )
    identity = dict(architecture=ARCHITECTURE, attention_backend=backend, gemm_quant_mode=common.GEMMQuantMode.bfloat16)
    # BF16 FMHA on an FP8 KV cache: the context table is keyed by FMHA, the generation one by KV.
    if phase == "context":
        modes = perf_database.context_fmha_supported_modes(
            db, "dsa_context_module", common.KVCacheQuantMode.fp8, **identity
        )
        assert ("bfloat16" in modes) is has_requested_lane
    else:
        modes = perf_database.dsa_generation_supported_modes(db, **identity)
        assert ("fp8" in modes) is has_requested_lane


def test_fpm_cell_precision_is_independent_of_context_op_precision(tmp_path, k31_config):
    k31_config["quantization_config"] = {"quant_method": "fp8"}
    k31_config["quant_algo"] = "fp8"
    db = SimpleNamespace(
        supported_quant_mode={"dsa_context_module": ["bfloat16"], "dsa_generation_module": ["bfloat16"]},
    )
    mc = _model_config(
        kvcache_quant_mode=common.KVCacheQuantMode.fp8, attention_backend="flashmla", forward_model="fpm"
    )
    resolve_context_fmha_by_data(mc, _write_checkpoint(tmp_path, k31_config), db, "sglang", is_context_role=True)
    assert mc.fmha_quant_mode == common.FMHAQuantMode.fp8


def test_k31_parser_preserves_backbone_and_marks_sparse_layers(k31_config):
    parsed = _parse_hf_config_json(k31_config)
    baseline = get_model_config_from_model_path("moonshotai/Kimi-K3")
    extra = parsed["extra_params"]
    assert parsed["architecture"] == ARCHITECTURE
    assert extra.layer_types.count("linear_attention") == 69
    assert extra.layer_types.count("sparse_attention") == 24
    assert "full_attention" not in extra.layer_types
    assert extra.vision_config == baseline["extra_params"].vision_config
    assert extra.dsa_config.index_num_heads == 32
    assert extra.dsa_config.index_topk == 2048
    assert baseline["extra_params"].dsa_config is None
    assert baseline["extra_params"].layer_types.count("full_attention") == 24
    assert common.ARCHITECTURE_TO_MODEL_FAMILY[ARCHITECTURE] == "KIMIK3"


@pytest.mark.parametrize("phase", ["context", "generation"])
@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_k31_graph_replaces_only_attention_without_double_counting(tmp_path, k31_config, phase, backend):
    model = get_model(_write_checkpoint(tmp_path, k31_config), _model_config(), backend)
    baseline = get_model("moonshotai/Kimi-K3", _model_config(), backend)
    specs = _specs(model, phase)
    dsa = [spec[f"Dsa{phase.capitalize()}"] for spec in specs if f"Dsa{phase.capitalize()}" in spec]
    assert len(dsa) == 1
    assert dsa[0]["architecture"] == ARCHITECTURE
    assert dsa[0]["scale_factor"] == 24
    assert dsa[0]["num_heads"] == 12
    assert dsa[0]["index_topk"] == 2048
    assert dsa[0]["full_frac"] == 1.0
    assert not any("mla" in op._name or "draft" in op._name for op in getattr(model, f"{phase}_ops"))
    assert not any("dsa_gate" in op._name for op in getattr(model, f"{phase}_ops"))
    # The native DSA module includes the output gate. Hand-counted at TP8:
    # q_a=11,010,048; q_b=3,538,944; kv_a=4,128,768; kv_b=1,572,864;
    # o=11,010,048; index q=6,291,456, score=229,376, k=917,504;
    # output gate=11,010,048. 49,709,056 BF16 params/layer * 24 layers.
    module = next(op for op in getattr(model, f"{phase}_ops") if op._name == f"{phase}_dsa_module")
    assert module.get_weights() == 2_386_034_688
    unchanged = lambda op: not any(part in op._name for part in ("_mla_", "_dsa_", "_attention", "_bmm_"))
    assert [op._spec_json() for op in getattr(model, f"{phase}_ops") if unchanged(op)] == [
        op._spec_json() for op in getattr(baseline, f"{phase}_ops") if unchanged(op)
    ]
    assert [op._spec_json() for op in model.encoder_ops] == [op._spec_json() for op in baseline.encoder_ops]


@pytest.mark.parametrize(
    "kv_quant,backend,extra_bytes_per_token",
    [
        (common.KVCacheQuantMode.bfloat16, None, 3168),
        (common.KVCacheQuantMode.fp8, "trtllm_mla", 3168),
        (common.KVCacheQuantMode.fp8, "flashmla", 5088),
    ],
)
def test_k31_cache_retains_history_and_adds_indexer(tmp_path, k31_config, kv_quant, backend, extra_bytes_per_token):
    model = get_model(
        _write_checkpoint(tmp_path, k31_config),
        _model_config(kvcache_quant_mode=kv_quant, attention_backend=backend),
        "sglang",
    )
    baseline = get_model("moonshotai/Kimi-K3", _model_config(kvcache_quant_mode=kv_quant), "sglang")
    assert model.get_kvcache_elements_per_token() == 24 * 576
    assert model.get_kvcache_bytes_per_sequence(0) == baseline.get_kvcache_bytes_per_sequence(0)
    # 24 indexer caches * (128 FP8 key bytes + one FP32 scale). FlashMLA
    # additionally keeps the 64-wide tail BF16 and four FP32 latent scales:
    # 24 * (64 + 16) = 1920 bytes more than K3's raw-FP8 latent entry.
    for length in (2048, 2049, 16384):
        assert (
            model.get_kvcache_bytes_per_sequence(length) - baseline.get_kvcache_bytes_per_sequence(length)
            == extra_bytes_per_token * length
        )
        budget = model.get_kvcache_bytes_per_sequence(length)
        assert model.get_kvcache_rank_bytes_per_sequence(length) == budget
        assert model.get_kvcache_max_tokens(budget) == length
        assert model.get_kvcache_rank_batch_capacity(budget, 1) == length


@pytest.mark.parametrize("tp,state_bytes", [(1, 2_246_860_800), (2, 1_123_430_400), (4, 561_715_200), (8, 280_857_600)])
@pytest.mark.parametrize(
    "kv_quant,backend,token_bytes",
    [
        (common.KVCacheQuantMode.bfloat16, None, 30_816),
        (common.KVCacheQuantMode.fp8, "trtllm_mla", 16_992),
        (common.KVCacheQuantMode.fp8, "flashmla", 18_912),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 8])
def test_k31_capacity_reserves_state_for_every_request(
    tmp_path, k31_config, tp, state_bytes, kv_quant, backend, token_bytes, batch_size
):
    model = get_model(
        _write_checkpoint(tmp_path, k31_config),
        config.ModelConfig(
            tp_size=tp,
            moe_tp_size=1,
            moe_ep_size=tp,
            kvcache_quant_mode=kv_quant,
            attention_backend=backend,
        ),
        "sglang",
    )
    # Hand-counted: 69 KDA layers, 96/TP heads, 128x128 FP32 state,
    # three BF16 Q/K/V conv windows of width three, and the existing five-slot
    # proxy. Paged bytes are 24 * (latent entry + 132 indexer bytes), with
    # latent entries 1152 BF16, 576 raw FP8, or 656 FlashMLA packed FP8 bytes.
    assert model.get_kvcache_bytes_per_sequence(0) == state_bytes
    assert model.get_kvcache_rank_bytes_per_token() == token_bytes
    state_budget = batch_size * state_bytes
    total_tokens = batch_size * 2048
    budget = state_budget + total_tokens * token_bytes
    assert model.get_kvcache_bytes_per_sequence(2048) * batch_size == budget
    for capacity in (model.get_kvcache_batch_capacity, model.get_kvcache_rank_batch_capacity):
        assert capacity(budget, batch_size) == total_tokens
        assert capacity(budget - 1, batch_size) == total_tokens - 1
        assert capacity(state_budget + token_bytes, batch_size) == 1
        for insufficient in (0, -1, state_budget - 1, state_budget, state_budget + token_bytes - 1):
            assert capacity(insufficient, batch_size) == 0
        assert capacity(budget, 0) == 0
    if batch_size == 1:
        assert model.get_kvcache_max_tokens(budget) == 2048


def test_k31_native_capacity_metadata_excludes_fixed_state(tmp_path, k31_config, monkeypatch):
    path = _write_checkpoint(tmp_path, k31_config)
    # Eight TP8 requests, each with 2048 tokens: 8 * 280857600 fixed state
    # bytes + 16384 * 18912 paged bytes = 2556715008 bytes. Synthetic backend
    # overhead isolates the real model's capacity/metadata contract.
    budget = 2_556_715_008
    monkeypatch.setattr(
        memory,
        "get_backend",
        lambda _: SimpleNamespace(_get_memory_usage=lambda *_a, **_k: dict(weights=0, activations=0, others=0, nccl=0)),
    )
    monkeypatch.setattr(
        memory.perf_database,
        "get_database",
        lambda *_a, **_k: SimpleNamespace(
            backend="sglang", version="0.5.21", system_spec={"gpu": {"mem_capacity": budget}}
        ),
    )
    result = memory.estimate_kv_cache(
        path,
        "test_gpu",
        "sglang",
        max_num_tokens=8192,
        max_batch_size=8,
        tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        kvcache_quant_mode="fp8",
        attention_backend="flashmla",
        memory_fraction_kind="of_total",
        memory_fraction_value=1.0,
    )
    assert result["source"] == "native"
    assert result["total_kv_size_bytes"] == budget
    assert result["kv_size_per_token_bytes"] == 18_912
    assert result["total_kv_size_tokens"] == 16_384


@pytest.mark.parametrize("backend", [None, "default", "fa3"])
def test_k31_bad_fp8_layout_cannot_fall_back_to_naive_capacity(tmp_path, k31_config, monkeypatch, backend):
    path = _write_checkpoint(tmp_path, k31_config)
    monkeypatch.setattr(
        memory.perf_database,
        "get_database",
        lambda *_a, **_k: SimpleNamespace(
            backend="sglang", version="0.5.21", system_spec={"gpu": {"mem_capacity": 200 * 1024**3}}
        ),
    )
    with pytest.raises(ValueError, match="Kimi K3|K3.1"):
        memory.estimate_kv_cache(
            path,
            "test_gpu",
            "sglang",
            max_num_tokens=8192,
            max_batch_size=8,
            tp_size=8,
            moe_tp_size=1,
            moe_ep_size=8,
            kvcache_quant_mode="fp8",
            attention_backend=backend,
            memory_fraction_kind="of_total",
            memory_fraction_value=0.9,
            allow_naive_fallback=True,
            gpu_memory_capacity_bytes_override=200 * 1024**3,
        )


@pytest.mark.parametrize("backend", ["flashmla", "trtllm_mla"])
def test_k31_explicit_fp8_layout_reaches_both_native_ops_and_deepcopy(tmp_path, k31_config, backend):
    model = get_model(
        _write_checkpoint(tmp_path, k31_config),
        _model_config(kvcache_quant_mode=common.KVCacheQuantMode.fp8, attention_backend=backend),
        "sglang",
    )
    for phase in ("context", "generation"):
        module = next(op for op in getattr(model, f"{phase}_ops") if op._name == f"{phase}_dsa_module")
        assert json.loads(module._spec_json())[f"Dsa{phase.capitalize()}"]["attention_backend"] == backend
        assert deepcopy(module)._spec_json() == module._spec_json()


@pytest.mark.parametrize("backend", [None, "default", "fa3", "flashinfer"])
def test_k31_fp8_requires_explicit_physical_cache_layout(tmp_path, k31_config, backend):
    with pytest.raises(ValueError, match="Kimi K3.1.*attention_backend"):
        get_model(
            _write_checkpoint(tmp_path, k31_config),
            _model_config(kvcache_quant_mode=common.KVCacheQuantMode.fp8, attention_backend=backend),
            "sglang",
        )


def test_k31_rejects_unqualified_int8_kv(tmp_path, k31_config):
    with pytest.raises(ValueError, match="supports only bfloat16 or fp8"):
        get_model(
            _write_checkpoint(tmp_path, k31_config),
            _model_config(kvcache_quant_mode=common.KVCacheQuantMode.int8, attention_backend="flashmla"),
            "sglang",
        )


@pytest.mark.parametrize("value", [None, [], {}, False])
def test_k31_requires_dsa_definition(k31_config, value):
    k31_config["text_config"]["dsa_config"] = value
    with pytest.raises(ValueError, match="Kimi K3.1"):
        _parse_hf_config_json(k31_config)


@pytest.mark.parametrize("value", [[4, 4], [0], [94], [True], [4.0], [], "4", [1, 4], [4]])
def test_k31_rejects_invalid_sparse_layer_partition(k31_config, value):
    k31_config["text_config"]["dsa_config"]["dsa_layers"] = value
    with pytest.raises(ValueError, match="Kimi K3.1"):
        _parse_hf_config_json(k31_config)


@pytest.mark.parametrize(
    "name,value",
    [
        ("index_topk", 1024),
        ("index_head_dim", 64),
        ("index_num_heads", 64),
        ("index_rope_dim", 64),
        ("index_rope_dim", False),
        ("index_k_norm_type", "rmsnorm"),
        ("index_topk_freq", 2),
        ("index_skip_topk_offset", 0),
    ],
)
def test_k31_rejects_unmodeled_indexer_geometry(k31_config, name, value):
    k31_config["text_config"]["dsa_config"][name] = value
    with pytest.raises(ValueError, match=name):
        _parse_hf_config_json(k31_config)


@pytest.mark.parametrize(
    "name,value",
    [("hidden_size", 4096), ("num_attention_heads", 95), ("mla_use_nope", False), ("mla_use_output_gate", False)],
)
def test_k31_rejects_unmodeled_attention_geometry(k31_config, name, value):
    k31_config["text_config"][name] = value
    with pytest.raises(ValueError, match=name):
        _parse_hf_config_json(k31_config)


def test_k31_rejects_tp_that_truncates_dsa_query_heads(tmp_path, k31_config):
    k31_config["text_config"]["linear_attn_config"]["num_heads"] = 100
    model_config = config.ModelConfig(tp_size=5, moe_tp_size=5, kvcache_quant_mode=common.KVCacheQuantMode.bfloat16)
    with pytest.raises(ValueError, match="DSA query heads .*TP5"):
        get_model(_write_checkpoint(tmp_path, k31_config), model_config, "sglang")


def test_k3_cannot_silently_discard_a_sparse_definition(k31_config):
    k31_config["architectures"] = ["KimiK3ForConditionalGeneration"]
    with pytest.raises(ValueError, match="requires architecture KimiK31"):
        _parse_hf_config_json(k31_config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"nextn": 7},
        {"speculation": SpeculationConfig(kind="mtp", params={"depth": 1})},
        {"speculation": SpeculationConfig(kind="dspark", params={"block_size": 7})},
    ],
)
def test_k31_rejects_unqualified_speculative_decoding(tmp_path, k31_config, overrides):
    with pytest.raises(ValueError, match="non-speculative decoding only"):
        get_model(_write_checkpoint(tmp_path, k31_config), _model_config(**overrides), "sglang")


def test_k31_does_not_inherit_k3_dspark_or_decode_cp(tmp_path, k31_config):
    path = _write_checkpoint(tmp_path, k31_config)
    assert resolve_nextn_auto(path) == 0
    assert ARCHITECTURE not in common.DSPARK_ARCHITECTURES
    assert resolve_dspark_nextn(path) is None
    with pytest.raises(ValueError, match="decode context parallelism"):
        get_model(path, _model_config(dcp_size=2), "sglang")


def test_k31_does_not_borrow_k3_physical_state_layout(tmp_path, k31_config):
    from aisim_core.sdk.memory.state import estimate_state_cache

    with pytest.raises(ValueError, match="Kimi K3.1 automatic vLLM physical-state sizing is not qualified"):
        estimate_state_cache(_write_checkpoint(tmp_path, k31_config), tp_size=8)


@pytest.mark.parametrize("backend", ["sglang", "vllm", "trtllm"])
def test_k31_attention_support_uses_dsa_keys(backend):
    assert attention_op_keys("KIMIK3", backend, architecture=ARCHITECTURE) == (
        "dsa_context_module",
        "dsa_generation_module",
    )


def test_k31_blackwell_moe_quantization_matches_k3(k31_config, monkeypatch):
    from aisim_core.sdk.models import helpers

    monkeypatch.setattr(
        helpers, "_get_model_info", lambda _path: {"architecture": ARCHITECTURE, "raw_config": k31_config}
    )
    assert resolve_kimi_k3_moe_arch_mode("moonshotai/Kimi-K3.1-Pro", "b200_sxm", "sglang") == (
        common.MoEQuantMode.w4a8_mxfp4_mxfp8
    )
    assert resolve_kimi_k3_moe_arch_mode("moonshotai/Kimi-K3.1-Pro", "h200_sxm", "sglang") is None


def test_k31_canonical_sol_constructor_and_saved_identity(tmp_path, k31_config):
    path = _write_checkpoint(tmp_path, k31_config)
    options = ForwardPassPerfModelConfig(
        model=path,
        system="gb300",
        backend="sglang",
        worker_type="aggregated",
        kvcache_quant_mode="bfloat16",
        tp=8,
        moe_tp_size=1,
        moe_ep_size=8,
        database_mode="SOL",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    predictor = RustForwardPassPerfModel.best_available(options)
    try:
        resolved = predictor.diagnostics()["provenance"]["config"]
        assert resolved["model"] == path
        saved = ForwardPassPerfModelConfig(**resolved).to_dict()
        saved.pop("cp_size", None)
        assert saved == resolved
        for prefill in (True, False):
            assert (
                predictor.static_phase_latency(batch_size=1, input_tokens=16384, output_tokens=2, prefill=prefill) > 0
            )
    finally:
        predictor.close()


@pytest.mark.parametrize("architecture", ["KimiK3ForConditionalGeneration", ARCHITECTURE])
def test_local_kimi_moe_mode_matches_checkpoint_identity(tmp_path, k31_config, architecture):
    k31_config["architectures"] = [architecture]
    if architecture == "KimiK3ForConditionalGeneration":
        k31_config["text_config"].pop("dsa_config")
    local = _write_checkpoint(tmp_path, k31_config)
    assert resolve_kimi_k3_moe_arch_mode(local, "b200_sxm", "sglang") == common.MoEQuantMode.w4a8_mxfp4_mxfp8
    assert resolve_kimi_k3_moe_arch_mode(local, "h200_sxm", "sglang") is None


@pytest.mark.parametrize("mode", ["SOL", "SILICON"])
@pytest.mark.parametrize("measured", [False, True])
def test_inferred_k31_fmha_sol_is_independent_of_measured_rows(tmp_path, k31_config, mode, measured):
    # Declare FP8 compute inference while the exact physical DSA slice is BF16.
    k31_config["quantization_config"] = {"quant_method": "fp8"}
    k31_config["quant_algo"] = "fp8"
    path = _write_checkpoint(tmp_path, k31_config)
    kv = common.KVCacheQuantMode.fp8
    gemm = common.GEMMQuantMode.bfloat16
    db = SimpleNamespace(
        _default_database_mode=common.DatabaseMode[mode],
        supported_quant_mode={"dsa_context_module": ["bfloat16"]} if measured else {},
        _context_dsa_module_data={
            common.FMHAQuantMode.bfloat16: {kv: {gemm: {ARCHITECTURE: {"flashmla_kv": {12: object()}}}}}
        }
        if measured
        else {},
    )
    mc = _model_config(gemm_quant_mode=gemm, kvcache_quant_mode=kv, attention_backend="flashmla")
    resolve_context_fmha_by_data(mc, path, db, "sglang", is_context_role=True)
    expected = common.FMHAQuantMode.bfloat16 if measured and mode == "SILICON" else common.FMHAQuantMode.fp8
    assert get_model(path, mc, "sglang").config.fmha_quant_mode == expected
