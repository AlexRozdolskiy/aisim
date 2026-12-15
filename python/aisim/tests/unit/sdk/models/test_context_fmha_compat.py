# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the estimate-path data-driven context-FMHA guard.

NVBug 6401867: the single-point ``cli estimate`` / AFD path resolved fp8 FMHA
for DeepSeek-V3 context MLA (no perf data) and crashed with a
PerfDataNotAvailableError traceback. ``resolve_context_fmha_by_data`` mirrors
the resolve-time data fallback that the planner applies: the
perf DB's fmha-keyed context table decides, not a hand-written model list.
"""

import json
from types import SimpleNamespace

import pytest
from tools.support_matrix.support_matrix import MatrixTask

import aisim_core.sdk.models.helpers as helpers
from aisim_core.sdk import common, config, memory, models, perf_database
from aisim_core.sdk.models import resolve_context_fmha_by_data
from aisim_core.sdk.perf_database import get_database, load_system_spec

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("explicit", [None, common.FMHAQuantMode.fp8])
def test_direct_context_construction_uses_runtime_precision(monkeypatch, explicit):
    # Stop after real model construction: this checks the final native op
    # identity without depending on performance tables or a mocked builder.
    # The engine entry point is pinned by
    # test_compile_sglang_mla_resolves_compute_before_building_ops.
    class ModelBuilt(BaseException):
        pass

    captured = []
    real_get_model = models.get_model

    def capture(model_path, model_config, backend_name, database=None):
        captured.append(real_get_model(model_path, model_config, backend_name, database=database))
        raise ModelBuilt

    monkeypatch.setattr(memory, "get_model", capture)
    monkeypatch.setattr(models, "get_model", capture)
    db = SimpleNamespace(backend="sglang", version="0.5.14", system_spec={"gpu": {"sm_version": 90}})
    monkeypatch.setattr(memory.perf_database, "get_database", lambda *args, **kwargs: db)
    with pytest.raises(ModelBuilt):
        memory.KVCacheEstimator.from_request(
            "deepseek-ai/DeepSeek-V3",
            "h200_sxm",
            "sglang",
            backend_version="0.5.14",
            tp_size=8,
            moe_tp_size=8,
            max_num_tokens=8192,
            max_batch_size=256,
            fmha_quant_mode=explicit.name if explicit is not None else None,
        )

    expected = explicit or common.FMHAQuantMode.bfloat16
    block = next(op for op in captured[0].context_ops if op._name == "context_mla_block")
    specs = json.loads(block._spec_json())["Fallback"]
    assert specs["primary"]["MlaModuleContext"]["fmha_quant_mode"] == expected.name
    attention = next(spec["ContextMla"] for spec in specs["fallback"] if "ContextMla" in spec)
    assert attention["fmha_quant_mode"] == expected.name


@pytest.mark.parametrize("explicit", [None, common.FMHAQuantMode.fp8])
@pytest.mark.parametrize("wide_ep", [False, True])
def test_hopper_mla_execution_is_resolved_before_model_construction(explicit, wide_ep):
    # FP8 table availability must not change the audited FA3 execution dtype. The
    # config carries the modes the planner resolves for this checkpoint on H200.
    path = "deepseek-ai/DeepSeek-V3"
    mc = config.ModelConfig(
        moe_tp_size=1,
        moe_ep_size=1,
        gemm_quant_mode=common.GEMMQuantMode.fp8_block,
        moe_quant_mode=common.MoEQuantMode.fp8_block,
        kvcache_quant_mode=common.KVCacheQuantMode.fp8,
        fmha_quant_mode=common.FMHAQuantMode.fp8,
        attention_backend="fa3",
        system="h200_sxm",
        num_gpus_per_node=8,
        _gemm_quant_mode_is_explicit=False,
    )
    helpers.resolve_sglang_mla_compute(
        mc,
        path,
        "sglang",
        "0.5.14",
        load_system_spec("h200_sxm"),
        fmha_quant_mode_explicit=explicit is not None,
    )
    expected = explicit or common.FMHAQuantMode.bfloat16
    assert mc.fmha_quant_mode == expected
    if wide_ep:
        mc.moe_comm_backend = {"context": "deepep_ht", "generation": "deepep_ll"}
        mc.moe_tp_size = 1
        mc.moe_ep_size = mc.attention_dp_size = 32
    model = models.get_model(path, mc, "sglang")
    specs = [json.loads(op._spec_json()) for op in model.context_ops]
    if wide_ep:
        attention = next(spec["WideEpContextMla"] for spec in specs if "WideEpContextMla" in spec)
    else:
        block = next(spec["Fallback"] for spec in specs if "Fallback" in spec)
        attention = next(spec["ContextMla"] for spec in block["fallback"] if "ContextMla" in spec)
    assert attention["fmha_quant_mode"] == expected.name


def test_get_model_preserves_a_resolved_fp8_fmha():
    """get_model()'s FMHA guards fire only when fmha arrives unset: an fp8 the
    caller resolved must survive model build. The guards in
    _apply_model_quant_defaults used to re-downgrade on the value, silently
    undoing the resolution at every sweep point. The fp8 value is pinned
    explicitly: no current-slot vllm data resolves fp8 fmha for DSA models, so
    an inference-based vehicle would bind this test to a data coordinate."""
    mc = config.ModelConfig(
        tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        gemm_quant_mode=common.GEMMQuantMode.fp8_block,
        moe_quant_mode=common.MoEQuantMode.fp8_block,
        kvcache_quant_mode=common.KVCacheQuantMode.fp8,
        fmha_quant_mode=common.FMHAQuantMode.fp8,
        system="b200_sxm",
        num_gpus_per_node=8,
        _gemm_quant_mode_is_explicit=False,
    )
    models.get_model("deepseek-ai/DeepSeek-V3.2", mc, "vllm")
    assert mc.fmha_quant_mode == common.FMHAQuantMode.fp8


def test_mla_precision_resolver_export_identity():
    assert "resolve_sglang_mla_compute" in models.__all__
    assert models.resolve_sglang_mla_compute is helpers.resolve_sglang_mla_compute


# DeepSeek-V3 ships fp8_block weights → inference resolves FMHA to fp8.
_V3_FP8_RAW = {"quant_algo": "fp8_block"}
_V3_BF16_RAW = {"quant_algo": None}


@pytest.fixture
def fake_model_info(monkeypatch):
    """Patch _get_model_info so the helper resolves a chosen (arch, raw_config)."""

    def _install(architecture, raw_config):
        monkeypatch.setattr(
            helpers,
            "_get_model_info",
            lambda _model_path: {"architecture": architecture, "raw_config": raw_config},
        )

    return _install


def _mc(fmha=None, *, forward_model="op_level"):
    return config.ModelConfig(fmha_quant_mode=fmha, forward_model=forward_model)


def _db(**supported):
    """Database stub exposing only supported_quant_mode."""
    return SimpleNamespace(supported_quant_mode=supported)


# V3 on trtllm consults the "context_mla" op key.
_BF16_ONLY_DB = _db(context_mla=["bfloat16"])
_FP8_DB = _db(context_mla=["bfloat16", "fp8"])
_NO_INFO_DB = _db()


@pytest.mark.parametrize("kv", [common.KVCacheQuantMode.bfloat16, common.KVCacheQuantMode.fp8])
def test_hopper_mla_compute_is_independent_of_table_coverage(fake_model_info, kv, caplog):
    fake_model_info(
        "DeepseekV3ForCausalLM",
        {**_V3_FP8_RAW, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "torch_dtype": "bfloat16"},
    )
    mc = _mc()
    mc.kvcache_quant_mode = kv
    db = _db(context_mla=["fp8", "bfloat16"])
    db.version = "0.5.14"
    db.system_spec = {"gpu": {"sm_version": 90}}
    with caplog.at_level("INFO"):
        resolve_context_fmha_by_data(mc, "local-r1", db, "sglang", is_context_role=True)
    assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16
    assert mc.kvcache_quant_mode == kv
    assert "FA3 execution dtype" in caplog.text
    assert "falling back" not in caplog.text


@pytest.mark.parametrize(
    "override",
    [
        {"fmha": common.FMHAQuantMode.fp8},
        {"forward_model": "fpm"},
        {"sm": 100},
        {"sm": 103},
        {"version": "0.5.13"},
        {"version": "0.5.15"},
        {"backend": "trtllm"},
        {"attention_backend": "flashinfer"},
        {"moe_comm_backend": {"context": "deepep_ht"}},
        {"architecture": "DeepseekV32ForCausalLM"},
        {"raw": {"kv_lora_rank": 256}},
        {"raw": {"torch_dtype": "float16"}},
    ],
)
def test_hopper_mla_mapping_preserves_explicit_modes_and_unaudited_paths(fake_model_info, override):
    raw = {**_V3_FP8_RAW, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "torch_dtype": "bfloat16"}
    raw.update(override.get("raw", {}))
    fake_model_info(override.get("architecture", "DeepseekV3ForCausalLM"), raw)
    mc = _mc(override.get("fmha"), forward_model=override.get("forward_model", "op_level"))
    mc.attention_backend = override.get("attention_backend")
    mc.moe_comm_backend = override.get("moe_comm_backend")
    helpers.resolve_sglang_mla_compute(
        mc,
        "local-r1",
        override.get("backend", "sglang"),
        override.get("version", "0.5.14"),
        {"gpu": {"sm_version": override.get("sm", 90)}},
    )
    assert mc.fmha_quant_mode == override.get("fmha")


@pytest.mark.parametrize("sm", [90, 100, 103, 120])
@pytest.mark.parametrize("architecture", ["DeepseekV3ForCausalLM", "KimiK25ForConditionalGeneration"])
def test_trtllm_mla_bf16_fmha_on_fp8_kv_resolves_to_fp8(fake_model_info, sm, architecture, caplog):
    """TRT-LLM runs FP8 context MLA on an FP8 KV cache there, so even an explicit bf16 means fp8."""
    fake_model_info(architecture, _V3_FP8_RAW)
    mc = _mc(common.FMHAQuantMode.bfloat16)
    mc.kvcache_quant_mode = common.KVCacheQuantMode.fp8
    with caplog.at_level("WARNING"):
        helpers.resolve_trtllm_mla_compute(mc, "local-mla", "trtllm", {"gpu": {"sm_version": sm}})
    assert mc.fmha_quant_mode == common.FMHAQuantMode.fp8
    assert "TRT-LLM runs MLA attention in FP8" in caplog.text


def test_trtllm_mla_uses_the_checkpoint_kv_when_unset(fake_model_info):
    fake_model_info("DeepseekV3ForCausalLM", _V3_FP8_RAW)  # fp8_block checkpoint: FP8 KV
    mc = _mc(common.FMHAQuantMode.bfloat16)
    helpers.resolve_trtllm_mla_compute(mc, "local-mla", "trtllm", {"gpu": {"sm_version": 100}})
    assert mc.fmha_quant_mode == common.FMHAQuantMode.fp8


@pytest.mark.parametrize(
    "override",
    [
        {"backend": "sglang"},
        {"backend": "vllm"},
        {"sm": 80},
        {"sm": 89},
        {"kv": common.KVCacheQuantMode.bfloat16},
        {"fmha": None},
        {"fmha": common.FMHAQuantMode.fp8},
        {"forward_model": "fpm"},
        {"architecture": "Qwen3ForCausalLM"},
        {"architecture": "DeepseekV32ForCausalLM"},
        {"from_data": True},
    ],
)
def test_trtllm_mla_mapping_leaves_other_paths(fake_model_info, override):
    fake_model_info(override.get("architecture", "DeepseekV3ForCausalLM"), _V3_FP8_RAW)
    fmha = override.get("fmha", common.FMHAQuantMode.bfloat16)
    mc = _mc(fmha, forward_model=override.get("forward_model", "op_level"))
    mc.kvcache_quant_mode = override.get("kv", common.KVCacheQuantMode.fp8)
    # A bfloat16 the Task's data fallback chose stays: the tables it consulted have no fp8 slice.
    mc._fmha_quant_mode_from_data = override.get("from_data")
    helpers.resolve_trtllm_mla_compute(
        mc, "local-mla", override.get("backend", "trtllm"), {"gpu": {"sm_version": override.get("sm", 100)}}
    )
    assert mc.fmha_quant_mode == fmha


def test_trtllm_explicit_bf16_fmha_on_fp8_kv_reads_the_fp8_slice(fake_model_info):
    """The estimate-path guard resolves before consulting the table, so an fp8-only table serves it."""
    fake_model_info("DeepseekV3ForCausalLM", _V3_FP8_RAW)
    mc = _mc(common.FMHAQuantMode.bfloat16)
    mc.kvcache_quant_mode = common.KVCacheQuantMode.fp8
    db = _db(context_mla=["fp8"])
    db.version = "1.3.0rc29"
    db.system_spec = {"gpu": {"sm_version": 90}}
    resolve_context_fmha_by_data(mc, "local-mla", db, "trtllm", is_context_role=True)
    assert mc.fmha_quant_mode == common.FMHAQuantMode.fp8


def test_context_role_inferred_fp8_downgrades_to_bf16(fake_model_info, caplog):
    """Auto-inferred fp8 FMHA with a bf16-only context table falls back to bf16."""
    fake_model_info("DeepseekV3ForCausalLM", _V3_FP8_RAW)
    mc = _mc(fmha=None)
    with caplog.at_level("WARNING"):
        resolve_context_fmha_by_data(mc, "deepseek-ai/DeepSeek-V3", _BF16_ONLY_DB, "trtllm", is_context_role=True)
    assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16
    assert any("falling back to bfloat16" in r.message for r in caplog.records)


def test_estimate_path_data_fallback_survives_the_disagg_resolver(fake_model_info):
    """The bfloat16 the estimate-path fallback chose is marked data-driven, so the
    second MLA resolution the disaggregated and static estimates run before
    get_model does not promote it back to fp8 and read rows the table lacks."""
    fake_model_info("DeepseekV3ForCausalLM", _V3_FP8_RAW)
    mc = _mc(fmha=None)
    resolve_context_fmha_by_data(mc, "deepseek-ai/DeepSeek-V3", _BF16_ONLY_DB, "trtllm", is_context_role=True)
    assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16
    assert mc._fmha_quant_mode_from_data is True
    helpers.resolve_trtllm_mla_compute(mc, "deepseek-ai/DeepSeek-V3", "trtllm", {"gpu": {"sm_version": 100}})
    assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16


def test_estimate_path_data_fallback_reaches_the_built_context_ops():
    """Context ops are built with the bfloat16 the data fallback chose, after the
    MLA resolution a context worker runs before get_model."""
    db = SimpleNamespace(
        backend="trtllm",
        version="1.3.0rc29",
        system_spec={"gpu": {"sm_version": 100}},
        supported_quant_mode={"context_mla": ["bfloat16"]},
    )
    path = "deepseek-ai/DeepSeek-V3"
    mc = config.ModelConfig(tp_size=8, moe_tp_size=8)
    resolve_context_fmha_by_data(mc, path, db, "trtllm", is_context_role=True)
    assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16
    helpers.resolve_sglang_mla_compute(mc, path, "trtllm", db.version, db.system_spec)
    helpers.resolve_trtllm_mla_compute(mc, path, "trtllm", db.system_spec)

    built = models.get_model(path, mc, "trtllm", database=db)
    assert built.config.fmha_quant_mode == common.FMHAQuantMode.bfloat16
    block = next(op for op in built.context_ops if op._name == "context_mla_block")
    specs = json.loads(block._spec_json())["Fallback"]
    assert specs["primary"]["MlaModuleContext"]["fmha_quant_mode"] == "bfloat16"
    attention = next(spec["ContextMla"] for spec in specs["fallback"] if "ContextMla" in spec)
    assert attention["fmha_quant_mode"] == "bfloat16"


def test_trtllm_large_ep_context_fmha_capability_is_judged_on_the_granular_table(monkeypatch):
    """The granular context_mla table carries only a bfloat16 fmha slice under the fp8
    KV cache while the module table keeps its fp8 slice: the granular key reports
    bfloat16 only, because the merged list's module-only fp8 rows cannot serve the
    large-EP path, and a bfloat16 the data fallback chose survives the TRT-LLM resolver."""

    class GranularWithoutFp8:
        """The real gb200 TRT-LLM database with its granular context_mla table cut down to bfloat16 fmha."""

        def __init__(self, database):
            self._database = database

        def __getattr__(self, name):
            return getattr(self._database, name)

        @property
        def _context_mla_data(self):
            real = self._database._context_mla_data
            bf16 = next(k for k in real if getattr(k, "name", str(k)) == "bfloat16")
            kv_bf16 = next(k for k in real[bf16] if getattr(k, "name", str(k)) == "bfloat16")
            return {bf16: {common.KVCacheQuantMode.fp8: real[bf16][kv_bf16]}}

    database = GranularWithoutFp8(get_database("gb200", "trtllm", "1.3.0rc29"))

    def supported(ctx_op):
        return perf_database.context_fmha_supported_modes(
            database,
            ctx_op,
            common.KVCacheQuantMode.fp8,
            architecture="DeepseekV3ForCausalLM",
            attention_backend=None,
            gemm_quant_mode=common.GEMMQuantMode.nvfp4,
        )

    assert supported("context_mla_granular") == ["bfloat16"]
    assert supported("context_mla") == ["bfloat16", "fp8"]
    # A context worker re-runs the TRT-LLM resolver on the built ModelConfig: a
    # bfloat16 the data fallback chose must survive it, or the fp8 lookup it
    # would cause misses.
    monkeypatch.setattr(MatrixTask, "_database", lambda self: database)
    task = MatrixTask(
        serving_mode="agg",
        model_path="deepseek-ai/DeepSeek-V3",
        system_name="gb200",
        backend_name="trtllm",
        backend_version=database.version,
        total_gpus=8,
        database_mode="SILICON",
        transfer_policy=None,
    )
    mc = task.build_model_config(role="agg", parallel=(1, 1, 2, 1, 2, 1))
    assert mc.moe_comm_backend is not None
    assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16
    assert mc._fmha_quant_mode_from_data is True
    helpers.resolve_trtllm_mla_compute(mc, "deepseek-ai/DeepSeek-V3", "trtllm", load_system_spec("gb200"))
    assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16


def test_context_role_inferred_fp8_kept_when_data_exists(fake_model_info):
    """With an fp8 slice in the context table, the inference survives (left to get_model)."""
    fake_model_info("DeepseekV3ForCausalLM", _V3_FP8_RAW)
    mc = _mc(fmha=None)
    resolve_context_fmha_by_data(mc, "deepseek-ai/DeepSeek-V3", _FP8_DB, "trtllm", is_context_role=True)
    assert mc.fmha_quant_mode is None


def test_context_role_explicit_fp8_raises(fake_model_info):
    """Explicit fp8 FMHA with no fp8 slice raises a concise error, no traceback."""
    fake_model_info("DeepseekV3ForCausalLM", _V3_FP8_RAW)
    mc = _mc(fmha=common.FMHAQuantMode.fp8)
    with pytest.raises(ValueError, match="has no 'context_mla' perf data"):
        resolve_context_fmha_by_data(mc, "deepseek-ai/DeepSeek-V3", _BF16_ONLY_DB, "trtllm", is_context_role=True)


def test_generation_role_keeps_fp8(fake_model_info):
    """Generation-only roles (static_gen / decode) keep fp8 — no downgrade, no error."""
    fake_model_info("DeepseekV3ForCausalLM", _V3_FP8_RAW)
    # Explicit fp8 must NOT raise for a gen role.
    mc = _mc(fmha=common.FMHAQuantMode.fp8)
    resolve_context_fmha_by_data(mc, "deepseek-ai/DeepSeek-V3", _BF16_ONLY_DB, "trtllm", is_context_role=False)
    assert mc.fmha_quant_mode == common.FMHAQuantMode.fp8
    # Auto-inferred case: helper leaves it for get_model to resolve to fp8.
    mc_auto = _mc(fmha=None)
    resolve_context_fmha_by_data(mc_auto, "deepseek-ai/DeepSeek-V3", _BF16_ONLY_DB, "trtllm", is_context_role=False)
    assert mc_auto.fmha_quant_mode is None


def test_context_role_explicit_bf16_is_untouched(fake_model_info):
    """An explicit non-fp8 request is respected (no error, no change)."""
    fake_model_info("KimiK25ForConditionalGeneration", _V3_FP8_RAW)
    mc = _mc(fmha=common.FMHAQuantMode.bfloat16)
    resolve_context_fmha_by_data(mc, "moonshotai/Kimi-K2.5", _BF16_ONLY_DB, "trtllm", is_context_role=True)
    assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16


def test_no_db_information_is_untouched(fake_model_info):
    """Without table info (synthetic what-if system), the inference is kept."""
    fake_model_info("DeepseekV3ForCausalLM", _V3_FP8_RAW)
    mc = _mc(fmha=None)
    resolve_context_fmha_by_data(mc, "deepseek-ai/DeepSeek-V3", _NO_INFO_DB, "trtllm", is_context_role=True)
    assert mc.fmha_quant_mode is None
    # Explicit fp8 is also left for the query path to surface (no early raise).
    mc_explicit = _mc(fmha=common.FMHAQuantMode.fp8)
    resolve_context_fmha_by_data(mc_explicit, "deepseek-ai/DeepSeek-V3", _NO_INFO_DB, "trtllm", is_context_role=True)
    assert mc_explicit.fmha_quant_mode == common.FMHAQuantMode.fp8


def test_bf16_v3_checkpoint_needs_no_downgrade(fake_model_info):
    """A bf16 V3 checkpoint infers no fp8, so the helper is a no-op."""
    fake_model_info("DeepseekV3ForCausalLM", _V3_BF16_RAW)
    mc = _mc(fmha=None)
    resolve_context_fmha_by_data(mc, "deepseek-ai/DeepSeek-V3-bf16", _BF16_ONLY_DB, "trtllm", is_context_role=True)
    assert mc.fmha_quant_mode is None


def test_generic_arch_consults_context_attention(fake_model_info, caplog):
    """Non-MLA families consult the generic context_attention table."""
    fake_model_info("Qwen3MoeForCausalLM", {"quant_algo": "fp8"})
    db = _db(context_attention=["bfloat16"])
    mc = _mc(fmha=None)
    with caplog.at_level("WARNING"):
        resolve_context_fmha_by_data(mc, "Qwen/Qwen3-235B", db, "sglang", is_context_role=True)
    assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16
    assert any("context_attention" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    ("fmha", "expected"),
    [
        (None, common.FMHAQuantMode.fp8),
        (common.FMHAQuantMode.fp8, common.FMHAQuantMode.fp8),
    ],
)
def test_fpm_does_not_apply_op_level_context_fmha_guard(fake_model_info, fmha, expected):
    """Whole-model FPM identity must not be rewritten from op-level table coverage."""
    fake_model_info("DeepseekV3ForCausalLM", _V3_FP8_RAW)
    mc = _mc(fmha=fmha, forward_model="fpm")

    resolve_context_fmha_by_data(
        mc,
        "deepseek-ai/DeepSeek-V3",
        _BF16_ONLY_DB,
        "trtllm",
        is_context_role=True,
    )

    assert mc.fmha_quant_mode == expected


@pytest.mark.parametrize("explicit", [False, True])
def test_k31_context_capability_does_not_borrow_other_architecture_fp8(fake_model_info, explicit):
    architecture = "KimiK31ForConditionalGeneration"
    fake_model_info(architecture, _V3_FP8_RAW)
    mc = _mc(common.FMHAQuantMode.fp8 if explicit else None)
    mc.kvcache_quant_mode = common.KVCacheQuantMode.fp8
    mc.gemm_quant_mode = common.GEMMQuantMode.bfloat16
    db = _db(dsa_context_module=["fp8", "bfloat16"])
    db._context_dsa_module_data = {
        common.FMHAQuantMode.fp8: {
            common.KVCacheQuantMode.fp8: {common.GEMMQuantMode.bfloat16: {"DeepseekV32ForCausalLM": {1: object()}}}
        },
        common.FMHAQuantMode.bfloat16: {
            common.KVCacheQuantMode.fp8: {common.GEMMQuantMode.bfloat16: {architecture: {"trtllm": {1: object()}}}}
        },
    }
    if explicit:
        with pytest.raises(ValueError, match="fmha_quant_mode=fp8 has no"):
            resolve_context_fmha_by_data(mc, "local-k31", db, "sglang", is_context_role=True)
    else:
        resolve_context_fmha_by_data(mc, "local-k31", db, "sglang", is_context_role=True)
        assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16


@pytest.mark.parametrize("gemm", [None, common.GEMMQuantMode.fp8])
@pytest.mark.parametrize("explicit", [False, True])
def test_k31_context_capability_resolves_default_gemm_before_selecting_slice(fake_model_info, gemm, explicit):
    architecture = "KimiK31ForConditionalGeneration"
    # Attention is excluded from this compressed checkpoint's GEMM quantization,
    # while checkpoint inference still chooses FP8 FMHA and FP8 KV.
    raw = {
        "quant_algo": "compressed-tensors",
        "kv_cache_quant_algo": "fp8",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "float"}}},
            "ignore": ["self_attn"],
        },
    }
    inferred = helpers._infer_quant_modes_from_raw_config(raw, architecture)
    assert inferred.get("gemm_quant_mode") is None
    assert inferred["fmha_quant_mode"] == common.FMHAQuantMode.fp8
    fake_model_info(architecture, raw)
    mc = _mc(common.FMHAQuantMode.fp8 if explicit else None)
    mc.gemm_quant_mode = gemm
    mc.kvcache_quant_mode = common.KVCacheQuantMode.fp8
    mc.attention_backend = "flashmla"
    db = _db(dsa_context_module=["fp8", "bfloat16"])
    db._context_dsa_module_data = {
        fmha: {common.KVCacheQuantMode.fp8: {quant: {architecture: {"flashmla_kv": {12: object()}}}}}
        for fmha, quant in (
            (common.FMHAQuantMode.bfloat16, common.GEMMQuantMode.bfloat16),
            (common.FMHAQuantMode.fp8, common.GEMMQuantMode.fp8),
        )
    }
    if explicit and gemm is None:
        with pytest.raises(ValueError, match="fmha_quant_mode=fp8 has no"):
            resolve_context_fmha_by_data(mc, "local-k31", db, "sglang", is_context_role=True)
    else:
        resolve_context_fmha_by_data(mc, "local-k31", db, "sglang", is_context_role=True)
        assert mc.fmha_quant_mode == (
            common.FMHAQuantMode.bfloat16 if gemm is None else (common.FMHAQuantMode.fp8 if explicit else None)
        )


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("attention_backend", ["flashmla", "trtllm_mla"])
def test_k31_context_capability_requires_requested_backend(fake_model_info, explicit, attention_backend):
    architecture = "KimiK31ForConditionalGeneration"
    fake_model_info(architecture, _V3_FP8_RAW)
    mc = _mc(common.FMHAQuantMode.fp8 if explicit else None)
    mc.kvcache_quant_mode = common.KVCacheQuantMode.fp8
    mc.gemm_quant_mode = common.GEMMQuantMode.bfloat16
    mc.attention_backend = attention_backend
    requested = "flashmla_kv" if attention_backend == "flashmla" else "trtllm"
    other = "trtllm" if attention_backend == "flashmla" else "flashmla_kv"
    db = _db(dsa_context_module=["fp8", "bfloat16"])
    db._context_dsa_module_data = {
        common.FMHAQuantMode.fp8: {
            common.KVCacheQuantMode.fp8: {common.GEMMQuantMode.bfloat16: {architecture: {other: {1: object()}}}}
        },
        common.FMHAQuantMode.bfloat16: {
            common.KVCacheQuantMode.fp8: {common.GEMMQuantMode.bfloat16: {architecture: {requested: {1: object()}}}}
        },
    }

    # Exercise the capability query with the same resolved identity as the
    # estimate resolver. No model construction or prediction is mocked.
    def supported():
        return perf_database.context_fmha_supported_modes(
            db,
            "dsa_context_module",
            common.KVCacheQuantMode.fp8,
            architecture=architecture,
            attention_backend=attention_backend,
            gemm_quant_mode=common.GEMMQuantMode.bfloat16,
        )

    assert supported() == ["bfloat16"]
    if explicit:
        with pytest.raises(ValueError, match="fmha_quant_mode=fp8 has no 'dsa_context_module' perf data"):
            resolve_context_fmha_by_data(mc, "local-k31", db, "sglang", is_context_role=True)
    else:
        resolve_context_fmha_by_data(mc, "local-k31", db, "sglang", is_context_role=True)
        assert mc.fmha_quant_mode == common.FMHAQuantMode.bfloat16

    # Once this exact backend has FP8 data, both explicit and inferred modes
    # must remain unchanged instead of forcing every K3.1 context to BF16.
    db._context_dsa_module_data[common.FMHAQuantMode.fp8][common.KVCacheQuantMode.fp8][common.GEMMQuantMode.bfloat16][
        architecture
    ][requested] = {1: object()}
    mc.fmha_quant_mode = common.FMHAQuantMode.fp8 if explicit else None
    resolve_context_fmha_by_data(mc, "local-k31", db, "sglang", is_context_role=True)
    assert mc.fmha_quant_mode == (common.FMHAQuantMode.fp8 if explicit else None)
    assert supported() == ["bfloat16", "fp8"]


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("matching_gemm", [False, True])
@pytest.mark.parametrize("attention_backend", ["flashmla", "trtllm_mla"])
def test_k31_context_capability_requires_matching_gemm(fake_model_info, explicit, matching_gemm, attention_backend):
    architecture = "KimiK31ForConditionalGeneration"
    fake_model_info(architecture, _V3_FP8_RAW)
    mc = _mc(common.FMHAQuantMode.fp8 if explicit else None)
    mc.gemm_quant_mode = common.GEMMQuantMode.fp8
    mc.kvcache_quant_mode = common.KVCacheQuantMode.fp8
    mc.attention_backend = attention_backend
    bucket = "flashmla_kv" if attention_backend == "flashmla" else "trtllm"
    db = _db(dsa_context_module=["fp8", "bfloat16"])
    fp8_gemm = common.GEMMQuantMode.fp8 if matching_gemm else common.GEMMQuantMode.bfloat16
    db._context_dsa_module_data = {
        common.FMHAQuantMode.fp8: {common.KVCacheQuantMode.fp8: {fp8_gemm: {architecture: {bucket: {1: object()}}}}},
        common.FMHAQuantMode.bfloat16: {
            common.KVCacheQuantMode.fp8: {common.GEMMQuantMode.fp8: {architecture: {bucket: {1: object()}}}}
        },
    }
    assert perf_database.context_fmha_supported_modes(
        db,
        "dsa_context_module",
        mc.kvcache_quant_mode,
        architecture=architecture,
        attention_backend=attention_backend,
        gemm_quant_mode=mc.gemm_quant_mode,
    ) == (["bfloat16", "fp8"] if matching_gemm else ["bfloat16"])
    if explicit and not matching_gemm:
        with pytest.raises(ValueError, match="fmha_quant_mode=fp8 has no"):
            resolve_context_fmha_by_data(mc, "local-k31", db, "sglang", is_context_role=True)
    else:
        resolve_context_fmha_by_data(mc, "local-k31", db, "sglang", is_context_role=True)
        assert mc.fmha_quant_mode == (
            (common.FMHAQuantMode.fp8 if explicit else None) if matching_gemm else common.FMHAQuantMode.bfloat16
        )
