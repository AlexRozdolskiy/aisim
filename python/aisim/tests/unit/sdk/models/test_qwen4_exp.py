# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-Flash-Next (Qwen4-Exp) modeling contracts.

The checkpoint mixes two attention families and adds three branches Qwen3.5 has
no equivalent for, so these tests pin the op graph against tensor shapes read
from the published safetensors headers rather than against the Python builder:

* GDN is 16 key / 48 value heads at 128 dims (``in_proj_qkv`` 10240).
* QSA is 24 q / 2 kv heads at 256 dims with a doubled ``q_proj`` (12288).
* The indexer is 4 query / 1 KV head at 128 dims (``index_qk_proj`` 640).
* The gated residual mist is 4 branches x 2560 wide at low-rank 320.
* The n-gram table is 20e6 x 2560 = 51.2e9 parameters (102.4 GB BF16).
"""

import dataclasses
import json
import pickle
import types

import pytest

from aisim_core.sdk import common, config, models
from aisim_core.sdk.models.qwen4_exp import Qwen4ExpModel
from aisim_core.sdk.operations.embedding import Embedding, HostEmbedding
from aisim_core.sdk.operations.msa import ContextMSAModule, GenerationMSAModule

pytestmark = pytest.mark.unit

BF16 = "Qwen/Qwen3.8-Flash-Next"
FP8 = "Qwen/Qwen3.8-Flash-Next-FP8"

# Byte sizes of the two published repositories (sum of every tensor).
REPO_BYTES = {BF16: 360.0e9, FP8: 185.5e9}


def _model_config(tp_size=8, *, nextn=1, gemm_quant_mode=None):
    return config.ModelConfig(
        tp_size=tp_size,
        moe_tp_size=1,
        moe_ep_size=tp_size,
        nextn=nextn,
        gemm_quant_mode=gemm_quant_mode,
    )


def _build(model_path=BF16, **kwargs):
    return models.get_model(model_path, _model_config(**kwargs), "vllm")


def _by_name(phase_ops):
    """Flatten OverlapOp groups into one name->op map (later duplicates win)."""
    out = {}
    stack = list(phase_ops)
    while stack:
        op = stack.pop()
        if hasattr(op, "_group_a"):
            stack.extend(op._group_a)
            stack.extend(op._group_b)
        else:
            out[op._name] = op
    return out


def _with_prefix(ops_by_name, prefix):
    return {name: op for name, op in ops_by_name.items() if name.startswith(prefix)}


def _walk(phase_ops):
    """Every leaf op, descending into the overlap composites."""
    for op in phase_ops:
        group_a = getattr(op, "_group_a", None)
        if group_a is not None:
            yield from _walk(group_a)
            yield from _walk(getattr(op, "_group_b", ()))
        else:
            yield op


def _hc_op_modes(model):
    """GEMM precisions of the built hyper-connection ops, both phases."""
    return {
        op._quant_mode
        for phase in (model.context_ops, model.generation_ops)
        for op in _walk(phase)
        if "_hc_" in op._name and getattr(op, "_quant_mode", None) is not None
    }


def _replicated_weights_bytes(model):
    """Per-rank bytes of weights that are *not* TP-sharded.

    Both runtimes keep the gated-residual projections and the PLE merged
    ``kv_proj`` whole on every rank (``nn.Linear`` and
    ``ReplicatedLinear``/``disable_tp=True``), so the per-rank inventory already
    contains the full copy of each. Reconstructing the checkpoint total by
    multiplying the inventory by TP would count these TP times.
    """
    total = 0.0
    for phase_ops, only in ((model.context_ops, None), (model.generation_ops, "draft_")):
        for op in _walk(phase_ops):
            name = getattr(op, "_name", "")
            if only is None and name.startswith("draft_"):
                continue  # draft weights only appear in the generation inventory
            if only is not None and not name.startswith(only):
                continue
            if "_hc_" in name or name.endswith(("_key_proj_gemm", "_value_proj_gemm")):
                total += op.get_weights()
    return total


@pytest.mark.parametrize("model_path", [BF16, FP8])
def test_builds_for_both_published_checkpoints(model_path):
    model = _build(model_path)

    assert type(model).__name__ == "Qwen4ExpModel"
    assert model.model_family == "QWEN4EXP"
    assert model.context_ops and model.generation_ops
    # A multimodal checkpoint expands its vision tower through the shared builder.
    assert model.encoder_ops, "vision tower must be modeled, not skipped"


def test_qsa_maps_onto_msa_with_checkpoint_geometry():
    """MSA prices the block-sparse core; every dimension comes from the config."""
    ctx = _by_name(_build().context_ops)
    msa = ctx["context_qsa_attention"]

    assert isinstance(msa, ContextMSAModule)
    assert msa._scale_factor == 12.0  # 12 full_attention layers
    # tp=8: 24 q heads -> 3 local, 2 kv heads -> 1 local (ceil).
    assert (msa._num_heads, msa._num_kv_heads) == (3, 1)
    assert (msa._hidden_size, msa._head_dim) == (2560, 256)
    # block_topk (512 blocks) x compress_ratio (4 tokens/block) = 2048 tokens.
    assert (msa._block_size, msa._index_topk) == (4, 2048)
    assert (msa._index_n_heads, msa._index_head_dim) == (4, 128)


def test_qsa_fused_projection_halves_stay_inside_the_module():
    """QSA's fused q+gate and indexer-K slices are priced by the module op.

    They are the module's own GEMM columns, so SILICON/HYBRID — which return
    the measured whole-module latency — must not see a second charge for them.
    """
    ctx = _by_name(_build().context_ops)

    msa = ctx["context_qsa_attention"]
    # q_proj is 12288 = 2 x 24 x 256, so the gate slice is one 6144 chunk
    # (6144 / tp 8 = 768 per rank).
    assert msa._output_gate_dim == 24 * 256 // 8
    # index_qk_proj is 640 = (4 + 1) x 128; MSA prices only the query half, so
    # the op carries the key half's width (1 x 128, replicated).
    assert msa._indexer_k_dim == 128
    # No supplementary GEMMs outside the module: they would be double-charged.
    assert "context_qsa_output_gate_gemm" not in ctx
    assert "context_qsa_indexer_k_gemm" not in ctx


def test_hyper_connection_blocks_replace_the_absent_layer_norms():
    """Two 4-branch residual mixers per layer: attention side and MLP side."""
    ctx = _by_name(_build().context_ops)

    down = _with_prefix(ctx, "context_gdn_attn_hc_down_gemm")
    assert len(down) == 1
    down = down["context_gdn_attn_hc_down_gemm"]
    # hc_count * hidden = 4 * 2560 = 10240, unsharded: both runtimes build the
    # gated-residual projections as replicated linears (nn.Linear in SGLang,
    # ReplicatedLinear / disable_tp=True in vLLM), so TP does not divide them.
    assert (down._n, down._k) == (320, 10240)
    up = ctx["context_gdn_attn_hc_up_gemm"]
    assert (up._n, up._k) == (10240, 320)
    inject = ctx["context_gdn_attn_hc_inject_gemm"]
    assert (inject._n, inject._k) == (4, 10240)

    # 48 decoder layers split 36 GDN / 12 QSA, each with an attn and an MLP block.
    mixers = [name for name in ctx if name.endswith("_hc_down_gemm")]
    assert len(mixers) == 2 * 2, "one attn + one mlp mixer per layer family"
    assert ctx["context_gdn_attn_hc_down_gemm"]._scale_factor == 36.0
    assert ctx["context_qsa_mlp_hc_down_gemm"]._scale_factor == 12.0


def test_ple_branch_is_priced_once_with_the_checkpoint_dtype():
    ctx = _by_name(_build().context_ops)

    tables = [op for op in ctx.values() if isinstance(op, Embedding) and "ngram" in op._name]
    assert len(tables) == 1
    table = tables[0]
    # 20e6 rows TP-sharded, 2560-wide rows.
    assert (table._row_size, table._column_size) == (20_000_000 // 8, 2560)
    assert table._scale_factor == 1.0  # one PLE layer (1-based id 2)

    model = _build(FP8)
    # FP8 releases store the table as F8_E4M3: 172 GB of FP8 weights is
    # 120.8 GB routed experts + 51.2 GB of table. BF16 pricing would add 51 GB.
    assert model._ple_table_gemm_quant_mode == common.GEMMQuantMode.fp8_block
    assert _build(BF16)._ple_table_gemm_quant_mode == common.GEMMQuantMode.bfloat16

    # The dtype reaches the op, not just the resolver property: the table's
    # residency and its per-token lookup both read one byte per element on the
    # FP8 artifact. The op is built once, so the inventory counts the table
    # once at that width (a separate `table_delta` would double-count it).
    elements = (20_000_000 // 8) * 2560
    assert table._quant_mode == common.GEMMQuantMode.bfloat16
    assert table.get_weights() == elements * 2
    fp8_table = _by_name(_build(FP8).context_ops)["context_ple_ngram_embedding"]
    assert fp8_table._quant_mode == common.GEMMQuantMode.fp8_block
    assert fp8_table.get_weights() == elements * 1
    # Op graphs cross worker boundaries pickled, so the dtype has to survive
    # reconstruct: `__getnewargs_ex__` carries it.
    assert pickle.loads(pickle.dumps(fp8_table))._quant_mode == common.GEMMQuantMode.fp8_block
    assert pickle.loads(pickle.dumps(table))._quant_mode == common.GEMMQuantMode.bfloat16


@pytest.mark.parametrize("model_path", [BF16, FP8])
def test_resident_weights_match_the_published_checkpoint(model_path):
    """The inventory must reproduce each repository's real byte size."""
    model = _build(model_path)
    per_rank = model.get_resident_weights_bytes()

    # The inventory is per rank. TP-sharded weights recover by multiplying by
    # TP, but the replicated share (gated residual + the PLE merged projection)
    # is already whole on every rank and must not be counted TP times.
    replicated = _replicated_weights_bytes(model)
    total = (per_rank - replicated) * model.config.tp_size + replicated

    # What is left over is the vision tower (carried by encoder_ops, not the
    # decoder inventory) and the packed-vs-inventory rounding.
    assert abs(total - REPO_BYTES[model_path]) / REPO_BYTES[model_path] < 0.02


def test_ple_branch_prices_every_checkpoint_module():
    """All nine ``layers.1.ple.*`` tensors must reach the op graph.

    Read off the published safetensors headers: the table (128 storage shards
    behind a 16-head gather) plus ``key_proj``, ``value_proj``, ``conv1d`` and
    the ``norm_key``/``norm_query``/``norm_conv`` group norms. A missing
    ``value_proj`` under-reported the PLE branch by 6.6M parameters per layer,
    so this pins the whole set rather than a representative member.
    """
    ctx = _by_name(_build().context_ops)

    expected = {
        "context_ple_ngram_embedding",
        "context_ple_key_proj_gemm",
        "context_ple_value_proj_gemm",
        "context_ple_norm_key",
        "context_ple_norm_query",
        "context_ple_conv1d",
        "context_ple_norm_conv",
    }
    missing = expected - set(ctx)
    assert not missing, f"PLE modules absent from the op graph: {sorted(missing)}"

    # kv_proj is the merged [hc_count * hidden, hidden] projection from the
    # gathered table width, replicated in both runtimes.
    key, value = ctx["context_ple_key_proj_gemm"], ctx["context_ple_value_proj_gemm"]
    assert (key._n, key._k) == (10240, 2560)
    assert (value._n, value._k) == (2560, 2560)
    # One PLE layer, so every branch op carries the same 1.0 layer count.
    assert {ctx[name]._scale_factor for name in expected if name != "context_ple_ngram_embedding"} == {1.0}


def test_kv_cache_prices_both_qsa_index_key_buffers():
    model = _build()
    # 13 QSA layers own KV here: the 12 decoder layers plus the MTP draft layer
    # the default ``nextn=1`` builds (see test_mtp_draft_layer_owns_a_kv_slot).
    # Each layer is 2 kv heads ceil-sharded to 1 x 256 dims x 2 = 512 elements,
    # and its index state is TWO key arrays at one 128-dim key per 4-token block
    # (raw ring + compressed) plus three int64 MRoPE axes quoted as 12 BF16
    # words: 2 x 32 + 12 = 76. 13 x 512 = 6656 and 13 x 76 = 988.
    assert model.get_kvcache_elements_per_token() == 6656 + 988 == 7644
    # The side buffers are BF16/int64 whatever the main pool stores, so the
    # byte figure is not elements x pool width: 6656 x 2 + 13 x (2 x 32 x 2 + 24)
    # = 13,312 + 1,976 = 15,288 at BF16. The constant GDN state the parent adds
    # is held out by differencing two lengths.
    assert model.get_kvcache_bytes_per_sequence(1) - model.get_kvcache_bytes_per_sequence(0) == 15288
    assert model.get_kvcache_bytes_per_sequence(10) - model.get_kvcache_bytes_per_sequence(0) == 152880
    # An fp8 main pool halves only the main K/V; the side buffers do not move.
    model_fp8 = models.get_model(
        FP8,
        dataclasses.replace(_model_config(), kvcache_quant_mode=common.KVCacheQuantMode.fp8),
        "vllm",
    )
    assert model_fp8.config.kvcache_quant_mode == common.KVCacheQuantMode.fp8
    fp8_token_bytes = model_fp8.get_kvcache_bytes_per_sequence(1) - model_fp8.get_kvcache_bytes_per_sequence(0)
    assert fp8_token_bytes == 6656 + 1976 == 8632
    # Capacity is the exact inverse of that curve at both pool widths: the
    # largest admitted length fits the token-linear budget, one more does not.
    budget = 1 << 30
    for candidate in (model, model_fp8):
        gdn = candidate._gdn_state_bytes_per_request()
        tokens = candidate.get_kvcache_max_tokens(budget)
        per_token = candidate.get_kvcache_bytes_per_sequence(1) - candidate.get_kvcache_bytes_per_sequence(0)
        assert tokens == int((budget - gdn) // per_token)
        assert (tokens + 1) * per_token > budget - gdn


def test_mtp_draft_layer_owns_a_kv_slot():
    """``nextn`` draft QSA layers add their own token-linear KV and index state.

    vLLM names the draft layers ``layers.{num_hidden_layers + idx}``, which only
    means something if they take a slot of their own in the paged pool. Counting
    only the decoder's 12 QSA layers would admit 1/13 more tokens than the
    budget holds whenever MTP is on.
    """
    plain, draft = _build(nextn=0), _build(nextn=1)
    assert plain._qsa_cache_layers() == 12
    assert draft._qsa_cache_layers() == 13

    # One extra layer: 2 kv heads ceil-sharded to 1 x 256 dims x 2 = 512
    # elements, plus 2 x 32 + 12 = 76 of index state.
    assert draft.get_kvcache_elements_per_token() - plain.get_kvcache_elements_per_token() == 588
    draft_bytes = draft.get_kvcache_bytes_per_sequence(1) - draft.get_kvcache_bytes_per_sequence(0)
    plain_bytes = plain.get_kvcache_bytes_per_sequence(1) - plain.get_kvcache_bytes_per_sequence(0)
    assert draft_bytes - plain_bytes == 512 * 2 + (2 * 32 * 2 + 24) == 1176

    # Capacity is priced from the same curve, and no draft KV is added when MTP
    # is off.
    budget = 1 << 30
    gdn = draft._gdn_state_bytes_per_request()
    assert draft.get_kvcache_max_tokens(budget) == int((budget - gdn) // draft_bytes)
    assert plain.get_kvcache_max_tokens(budget) > draft.get_kvcache_max_tokens(budget)


def test_draft_residency_follows_physical_layers_not_the_step_count():
    """``nextn`` draft steps reuse the checkpoint's resident MTP layer(s).

    ``Qwen4ExpMultiTokenPredictor`` builds ``mtp_num_hidden_layers`` draft
    layers and selects one per step with ``spec_step_idx % num_mtp_layers``
    (``vllm/models/qwen4_exp/nvidia/mtp.py`` @0.32.0). A second draft step is
    therefore a second pass over the same weights, so the op counts scale with
    the step count (that is the timed work) while the footprint must not.
    """
    one, two, plain = _build(nextn=1), _build(nextn=2), _build(nextn=0)

    def draft_op_weights(model):
        return sum(op.get_weights() for op in model.generation_ops if op._name.startswith("draft_"))

    # Timed work doubles: the graph prices two draft passes per decode.
    assert draft_op_weights(two) == 2 * draft_op_weights(one) > 0

    # Footprint does not. One draft layer's contribution is its draft ops plus
    # its own QSA projections (the module op reports zero weights).
    projections = one._qsa_projection_elements_per_layer() * one._projection_gemm_quant_mode.value.memory
    per_layer = draft_op_weights(one) + projections
    assert one.get_resident_weights_bytes() - plain.get_resident_weights_bytes() == per_layer
    assert two.get_resident_weights_bytes() - plain.get_resident_weights_bytes() == per_layer

    # KV follows the physical layer too: the extra step appends to the same
    # slot, so capacity is identical for one step and two.
    assert two._qsa_cache_layers() == one._qsa_cache_layers() == 13
    assert two.get_kvcache_elements_per_token() == one.get_kvcache_elements_per_token()

    # A checkpoint that ships two MTP layers is two resident copies.
    two.extra_params = dataclasses.replace(two.extra_params, mtp_num_hidden_layers=2)
    assert two._qsa_cache_layers() == 14
    assert two.get_resident_weights_bytes() - plain.get_resident_weights_bytes() == 2 * per_layer


@pytest.mark.parametrize(
    ("model_path", "moe_mode"),
    [(BF16, common.MoEQuantMode.bfloat16), (FP8, common.MoEQuantMode.fp8_block)],
)
def test_quant_modes_follow_checkpoint_exclusions(model_path, moe_mode):
    """Only the routed experts are quantized in the FP8 release."""
    model = _build(model_path)

    assert model.config.moe_quant_mode == moe_mode
    # q/k/v/o, the GDN block, shared experts, hyper connections, PLE projections
    # and the MTP FC pair are all in modules_to_not_convert.
    assert model._projection_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    assert model._shared_expert_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    assert model._hc_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    assert model._ple_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    assert model._mtp_fc_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    # The built ops agree: every hyper-connection GEMM — down, up and the
    # below-grid injection — is BF16 under the checkpoint's exclusions.
    assert _hc_op_modes(model) == {common.GEMMQuantMode.bfloat16}


def test_explicit_gemm_mode_reaches_the_families_the_checkpoint_excludes():
    """An explicit ``gemm_quant_mode`` must price every GEMM at that mode.

    ``create`` passes ``allow_checkpoint_split=False`` when the caller set the
    mode, and the parent then keeps its projection / dense-FFN / shared-expert /
    GDN ``in_proj_ba`` families there. The Qwen4-Exp additions resolve through
    ``_extra_gemm_mode``, which used to consult ``modules_to_not_convert``
    unconditionally, so the hyper-connection, PLE and MTP FC families stayed
    BF16 and the override was applied non-uniformly.
    """
    explicit = common.GEMMQuantMode.fp8_block
    model = _build(FP8, gemm_quant_mode=explicit)

    assert model._allow_checkpoint_split is False
    assert model._projection_gemm_quant_mode == explicit
    assert model._shared_expert_gemm_quant_mode == explicit
    assert model._hc_gemm_quant_mode == explicit
    assert model._ple_gemm_quant_mode == explicit
    assert model._mtp_fc_gemm_quant_mode == explicit
    # The resolver property is not enough: the injection GEMM used to hardcode
    # BF16 while its down/up siblings followed the resolver.
    assert _hc_op_modes(model) == {explicit}


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_fp8_qsa_module_keys_on_the_bf16_kernels_the_runtime_runs(backend):
    """The FP8 release keeps attention in BF16, so the QSA module and KV do too.

    Only routed experts and the n-gram table are quantized; the checkpoint
    carries no ``kv_cache_scheme`` and lists every attention projection in
    ``modules_to_not_convert``, so both runtimes run the QSA module at the
    projection dtype. Inferring an FP8 KV pool from the model-wide mode alone
    produced a DsaKey (``kv=fp8``, and ``fmha=fp8`` on SGLang) that no collected
    row can satisfy — the FP8 checkpoint was unpriceable in SILICON.
    """
    for model_path in (BF16, FP8):
        model = models.get_model(model_path, _model_config(), backend)
        assert model.config.kvcache_quant_mode == common.KVCacheQuantMode.bfloat16
        assert model.config.fmha_quant_mode == common.FMHAQuantMode.bfloat16

        module = _by_name(model.context_ops)["context_qsa_attention"]
        spec = json.loads(module._spec_json())["MsaContext"]
        assert spec["kv_cache_dtype"] == "bfloat16"
        assert spec["fmha_quant_mode"] == "bfloat16"


@pytest.mark.parametrize(
    ("explicit_kv", "expected_kv", "expected_fmha"),
    [
        (None, common.KVCacheQuantMode.bfloat16, common.FMHAQuantMode.bfloat16),
        ("fp8", common.KVCacheQuantMode.fp8, common.FMHAQuantMode.fp8),
        ("none", common.KVCacheQuantMode.bfloat16, common.FMHAQuantMode.bfloat16),
        ("bfloat16", common.KVCacheQuantMode.bfloat16, common.FMHAQuantMode.bfloat16),
    ],
)
def test_checkpoint_exclusions_only_default_the_kv_pool(explicit_kv, expected_kv, expected_fmha):
    """The checkpoint-scoped BF16 default must not clobber an explicit algorithm.

    ``test_fp8_qsa_module_keys_on_the_bf16_kernels_the_runtime_runs`` builds a
    ``ModelConfig`` directly, so it never reaches
    ``_infer_quant_modes_from_raw_config`` where the guard lives. This walks
    the raw config path instead: an absent key gets the BF16 default, while an
    explicit ``fp8`` (or either spelling of an explicit unquantized pool) keeps
    the caller's pool.
    """
    from aisim_core.sdk import utils
    from aisim_core.sdk.models import helpers

    raw = dict(utils._load_model_config_from_model_path(FP8))
    if explicit_kv is not None:
        raw["kv_cache_quant_algo"] = explicit_kv
    modes = helpers._infer_quant_modes_from_raw_config(raw, raw["architectures"][0])
    assert modes["kvcache_quant_mode"] == expected_kv
    assert modes["fmha_quant_mode"] == expected_fmha


def test_explicit_kv_quant_mode_still_wins_over_the_checkpoint_default():
    """A caller that asks for an FP8 KV pool must keep it (and fail loudly)."""
    model = models.get_model(
        FP8,
        dataclasses.replace(_model_config(), kvcache_quant_mode=common.KVCacheQuantMode.fp8),
        "vllm",
    )
    module = _by_name(model.context_ops)["context_qsa_attention"]
    assert json.loads(module._spec_json())["MsaContext"]["kv_cache_dtype"] == "fp8"


def test_qsa_indexer_projection_reads_as_unquantized():
    """Regression: the indexer is excluded under a name DeepSeek never uses.

    QSA names its fused indexer projection ``self_attn.indexer.index_qk_proj``.
    The projection markers only knew wq_b/wk/weights_proj, so the indexer read
    as quantized even though the checkpoint keeps it BF16, which under-predicts
    indexer GEMM cost.
    """
    from aisim_core.sdk.models.helpers import attention_projection_exclusions
    from aisim_core.sdk.utils import get_model_config_from_model_path

    raw = get_model_config_from_model_path(FP8)["raw_config"]
    assert "indexer" in attention_projection_exclusions(raw)
    assert attention_projection_exclusions(get_model_config_from_model_path(BF16)["raw_config"]) == frozenset()


def test_generation_prices_the_mtp_draft_outside_the_mixed_stack():
    """MTP's draft layer is QSA, so scaling the GDN/QSA mix would mis-assign it."""
    gen = _by_name(_build().generation_ops)

    # The decoder keeps its real counts; ``mtp_scale_factor`` must not leak in.
    assert gen["generation_qsa_attention"]._scale_factor == 12.0
    assert gen["generation_gdn_in_proj_gemm"]._scale_factor == 36.0
    assert gen["generation_qsa_attention"]._scale_factor != 12.0 * _build()._mtp_scale_factor

    draft = _with_prefix(gen, "draft_")
    assert isinstance(draft["draft_attention"], GenerationMSAModule)
    # One draft step: the count is the step count, and the (nextn + 1) = 2-token
    # verify batch is narrowed out of the lookup, not multiplied out after it.
    assert draft["draft_attention"]._scale_factor == 1.0
    assert draft["draft_attention"]._draft_token_width == (1, 2)
    # No GDN in the draft: its layer_types are ["full_attention"].
    assert not [name for name in draft if "gdn" in name]
    # fc_embedding / fc_hidden are ``ColumnParallelLinear(h, h,
    # gather_output=True)``: at TP8 each rank owns n=320 output columns at the
    # full k=2560 reduction width.
    assert (draft["draft_fc_embedding_gemm"]._n, draft["draft_fc_embedding_gemm"]._k) == (320, 2560)
    assert (draft["draft_fc_hidden_gemm"]._n, draft["draft_fc_hidden_gemm"]._k) == (320, 2560)
    # pre_fc_norm_hidden normalizes the whole hc_count*h manifold on every rank
    # (no TP shard): 2 bytes in + 2 bytes out per element, hc_count=4, h=2560.
    assert json.loads(draft["draft_pre_fc_norm_hidden"]._spec_json())["Elementwise"]["bytes_per_token"] == 81920.0


def test_nextn_zero_drops_the_draft_stack_and_matches_scaling():
    gen = _by_name(_build(nextn=0).generation_ops)

    assert not [name for name in gen if name.startswith("draft_")]
    assert gen["generation_qsa_attention"]._scale_factor == 12.0


@pytest.mark.parametrize("nextn", [1, 2, 3])
def test_draft_ops_narrow_the_verify_batch_out_of_the_lookup(nextn):
    """The generation walk widens every op to ``nextn + 1`` tokens; a draft step
    runs one token per request.

    The engine multiplies the generation batch by ``nextn + 1`` for the
    target's verification width. The MTP draft runs ``nextn`` steps of a single
    token per request, so each draft op carries the engine's typed width marker
    ``(1, nextn + 1)`` and its repetition count stays ``nextn``. Narrowing the
    lookup (rather than scaling a verify-width latency down afterwards) matters
    because batch curves are not linear.
    """
    model = _build(nextn=nextn)
    draft = [op for op in model.generation_ops if op._name.startswith("draft_")]
    assert draft

    for op in draft:
        assert op._draft_token_width == (1, nextn + 1), op._name
    for op in _walk(draft):
        count = getattr(op, "_scale_factor", None)
        if count is not None:
            assert count == nextn, op._name


def test_ple_table_shard_width_must_divide_tp():
    """The n-gram table is a ``VocabParallelEmbedding``: rows // tp must be exact.

    ``_ple_ops`` prices ``ngram_vocab_size_base // tp`` rows, so an indivisible
    table would silently under-report resident weights on every rank.
    """
    model = _build()
    validator = Qwen4ExpModel._validate_qwen4exp_geometry

    def probe(tp_size, vocab_base):
        fake = types.SimpleNamespace(
            _hidden_size=2560,
            config=config.ModelConfig(tp_size=tp_size),
            extra_params=dataclasses.replace(model.extra_params, ngram_vocab_size_base=vocab_base),
        )
        validator(fake)

    probe(8, 20000000)
    with pytest.raises(ValueError, match="must be divisible by tp_size"):
        probe(3, 20000002)


def test_pipeline_parallel_is_rejected_while_ple_is_active():
    """PP divides the resident inventory; the PLE table is TP-sharded only.

    The stage whose layers own the PLE branches keeps the full per-rank table
    shard, so a flat ``/ pp_size`` under-reports that stage by the table's share
    and can accept a placement that cannot fit.
    """
    model = _build()
    validator = Qwen4ExpModel._validate_qwen4exp_geometry

    def probe(pp_size, ple_layer_ids):
        fake = types.SimpleNamespace(
            _hidden_size=2560,
            config=config.ModelConfig(tp_size=8, pp_size=pp_size),
            extra_params=dataclasses.replace(model.extra_params, ple_layer_ids=ple_layer_ids),
        )
        validator(fake)

    probe(1, model.extra_params.ple_layer_ids)
    with pytest.raises(ValueError, match="pipeline-stage aware"):
        probe(2, model.extra_params.ple_layer_ids)
    # Without PLE nothing in the inventory is stage-dependent.
    probe(2, ())


def test_draft_weights_are_part_of_the_resident_inventory():
    """The draft layer shares no weights with the GDN decoder stack."""
    with_mtp = _build(nextn=1)
    without = _build(nextn=0)

    draft = sum(op.get_weights() for op in with_mtp.generation_ops if op._name.startswith("draft_"))
    assert draft > 0
    assert with_mtp.get_resident_weights_bytes() > without.get_resident_weights_bytes()


@pytest.mark.parametrize("model_path", [BF16, FP8])
def test_qsa_projection_weights_are_part_of_the_resident_inventory(model_path):
    """Qwen4-Exp's only attention op reports zero weights, so price them here.

    ``Op::MsaContext``/``Op::MsaGeneration`` return 0 resident bytes; that is
    MiniMax-M3's silicon-only accounting and would silently drop every QSA
    projection from this checkpoint's inventory. The delta over the op sum is
    the 12 decoder layers' Q/K/V/O plus the indexer at the checkpoint's
    resolved projection precision (BF16 for both repositories).
    """
    model = _build(model_path, nextn=0)
    op_sum = sum(op.get_weights() for op in model.context_ops)
    projections = model.get_resident_weights_bytes() - op_sum

    # The module op itself keeps reporting zero. MiniMax-M3's inventory is built
    # from these same op weights, so leaving the Rust arm untouched is what
    # keeps M3's residency unchanged; Qwen4 prices the bytes in its own
    # override, once.
    (module,) = [op for op in model.context_ops if getattr(op, "_name", "") == "context_qsa_attention"]
    assert module.get_weights() == 0.0

    tp = model.config.tp_size
    local_heads = max(1, model._num_heads // tp)
    local_kv_heads = max(1, model._num_kv_heads // tp)
    cfg = model.extra_params
    index_width = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
    per_layer = model._hidden_size * (
        2 * local_heads * model._head_size
        + 2 * local_kv_heads * model._head_size
        + local_heads * model._head_size
        + index_width
    )
    layers = cfg.layer_types.count("full_attention")
    assert projections == layers * per_layer * model._projection_gemm_quant_mode.value.memory


@pytest.mark.parametrize("model_path", [BF16, FP8])
@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_sol_prices_both_phases_through_the_rust_engine(model_path, backend):
    """The whole graph must be priceable, not merely constructible.

    SOL needs no collected rows, so this is the only end-to-end guard that runs
    without SILICON data for Qwen4-Exp shapes (MQSA rows are not collected yet).
    """
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=model_path,
            system="h200_sxm",
            backend=backend,
            worker_type="aggregated",
            tp=8,
            moe_tp_size=1,
            moe_ep_size=8,
            nextn=1,
            database_mode="SOL",
            estimation_mode="op_level",
            fallback_policy="deny",
        )
    )
    try:
        prefill = model.static_phase_latency(batch_size=1, input_tokens=8192, output_tokens=2, prefill=True)
        decode = model.static_phase_latency(batch_size=1, input_tokens=8192, output_tokens=2, prefill=False)
    finally:
        model.close()

    assert prefill > 0
    assert decode > 0
    # A single decode step is orders of magnitude cheaper than prefill; a
    # collapsed ratio means the phase graphs were swapped or mis-scaled.
    assert prefill / decode > 10


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_qsa_module_ops_read_the_checkpoint_architecture(backend):
    """MSA tables are keyed by architecture, so QSA must not read the M3 slice.

    The accepted C3.3 rows are keyed by
    ``Qwen4ExpForConditionalGeneration``; an op that keeps the
    ``MiniMaxM3ForCausalLM`` default would miss them (and, if the tables shared a
    slice, interpolate M3 head geometry). The rows reach a default install once
    an ``ai-dynamo/aisim-data`` revision carries them; this test pins the key,
    not the publication state.
    """
    model = models.get_model(BF16, _model_config(), backend)
    qsa = [
        op
        for op in _walk(model.context_ops + model.generation_ops)
        if isinstance(op, (ContextMSAModule, GenerationMSAModule))
    ]
    assert qsa, "Qwen3.8-Flash-Next must build QSA module ops"
    assert {op._architecture for op in qsa} == {"Qwen4ExpForConditionalGeneration"}


def test_geometry_guards_reject_unpricable_configs():
    model = _build()
    cfg = model.extra_params

    for broken, message in (
        (dataclasses.replace(cfg, hc_count=1), "hyper-connection"),
        (dataclasses.replace(cfg, indexer_budget=2), "block_topk"),
        (dataclasses.replace(cfg, indexer_n_heads=0), "indexer geometry"),
    ):
        model.extra_params = broken
        with pytest.raises(ValueError, match=message):
            model._validate_qwen4exp_geometry()
    model.extra_params = cfg
    model._validate_qwen4exp_geometry()


def test_the_checkpoint_architecture_maps_to_its_own_family():
    """The Rust state-cache gate reads this mapping, not the wrapper name.

    ``fitted_architecture_requires_state_cache`` resolves the architecture
    through ``ARCHITECTURE_TO_MODEL_FAMILY`` and requires explicit request
    state for the registered recurrent families. A missing entry would fall
    into the "unknown decoder" branch for this config but would also make the
    family-list membership untestable, so pin the mapping itself.
    """
    assert common.ARCHITECTURE_TO_MODEL_FAMILY["Qwen4ExpForConditionalGeneration"] == "QWEN4EXP"


# ---------------------------------------------------------------------------
# TensorRT-LLM (modeling_v2) decomposition, pinned-host PLE, NVFP4 mixed quant
# ---------------------------------------------------------------------------


def _write_nvfp4_checkpoint(tmp_path, *, ple_offload_embedding=None, ple_offload_backend=None):
    """Create a minimal local NVFP4 ModelOpt MIXED_PRECISION Qwen4-Exp checkpoint."""
    from aisim_core.sdk.utils import _load_model_config_from_model_path

    base = json.loads(json.dumps(_load_model_config_from_model_path(BF16)))
    text_cfg = base["text_config"]
    if ple_offload_embedding is not None:
        text_cfg["ple_offload_embedding"] = ple_offload_embedding
    if ple_offload_backend is not None:
        text_cfg["ple_offload_backend"] = ple_offload_backend
    cfg_layers = {
        f"model.language_model.layers.{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
        for i in range(text_cfg["num_hidden_layers"])
    }
    cfg_layers["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = {"quant_algo": "FP8"}
    cfg_layers["mtp.layers.0.mlp.experts"] = {"quant_algo": "FP8_PB_WO", "group_size": 128}
    base["quantization_config"] = {
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "quantized_layers": cfg_layers,
    }
    hf_layers = dict(cfg_layers)
    hf_layers["mtp.layers.0.mlp.experts"] = {"quant_algo": "FP8_BLOCK_SCALES", "group_size": 128}
    (tmp_path / "config.json").write_text(json.dumps(base))
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": hf_layers}})
    )
    return str(tmp_path)


def test_trtllm_uses_qwen4exp_model_with_pinned_host_ple_and_nvfp4_partition(tmp_path):
    ckpt = _write_nvfp4_checkpoint(tmp_path)
    mc = config.ModelConfig(
        tp_size=4, moe_tp_size=1, moe_ep_size=4, nextn=3, kvcache_quant_mode=common.KVCacheQuantMode.fp8
    )
    model = models.get_model(ckpt, mc, "trtllm")

    assert type(model) is Qwen4ExpModel
    assert model.model_family == "QWEN4EXP"
    assert model.config.gemm_quant_mode == common.GEMMQuantMode.bfloat16
    assert model.config.moe_quant_mode == common.MoEQuantMode.nvfp4
    assert model.config.kvcache_quant_mode == common.KVCacheQuantMode.fp8
    assert model.config.fmha_quant_mode == common.FMHAQuantMode.bfloat16
    assert model._ple_placement == "pinned"
    assert model._ple_table_gemm_quant_mode == common.GEMMQuantMode.fp8_static
    assert model._mtp_moe_quant_mode == common.MoEQuantMode.fp8_block

    ctx = _by_name(model.context_ops)
    gen = _by_name(model.generation_ops)

    # Pinned-host PLE table emits HostEmbedding (0 GPU weights), not GPU Embedding.
    assert isinstance(ctx["context_ple_ngram_embedding"], HostEmbedding)
    assert ctx["context_ple_ngram_embedding"].get_weights() == 0.0
    assert isinstance(gen["generation_ple_ngram_embedding"], HostEmbedding)

    # Embedding is replicated (no embedding_ar), hc_final has no inject, and lm_head adds vocab all-gather.
    assert ctx["context_embedding"]._row_size == model._vocab_size
    assert "context_embedding_ar" not in ctx
    assert "context_hc_final_hc_down_gemm" in ctx
    assert "context_hc_final_hc_inject_gemm" not in ctx
    assert "context_logits_ag" in ctx
    assert "generation_logits_ag" in gen
    assert gen["generation_embedding"]._scale_factor == 1.0
    assert gen["generation_logits_gemm"]._scale_factor == 1.0

    # Trunk MoE overlaps routed + collective with replicated shared expert; no pre_dispatch under attn_dp=1.
    assert "context_gdn_moe_pre_dispatch" not in ctx
    assert "generation_gdn_moe_pre_dispatch" not in gen
    assert any(op._name == "context_gdn_moe_overlap" for op in model.context_ops)
    assert any(op._name == "generation_gdn_moe_overlap" for op in model.generation_ops)
    assert ctx["context_gdn_shared_gate_up_gemm"]._n == 2 * model.extra_params.shared_expert_inter_size

    # MTP draft pass 0 runs at full verify width; passes 1..nextn and shared_head narrow to (1, nextn + 1).
    # fc_embedding / fc_hidden are replicated; MTP experts use EP-only sharding and fp8_block precision.
    assert "draft_0_moe" in ctx
    assert "draft_0_moe" in gen
    assert "draft_step_moe" in gen
    assert gen["draft_0_fc_embedding_gemm"]._n == model._hidden_size
    assert gen["draft_0_fc_hidden_gemm"]._n == model._hidden_size
    assert gen["draft_0_fc_hidden_gemm"]._draft_token_width == (4, 1)
    assert gen["draft_step_fc_hidden_gemm"]._draft_token_width == (4, 4)
    assert gen["draft_0_fc_hidden_gemm"].get_weights() == model._hidden_size * model._hidden_size * 2
    assert "draft_fhc_hc_down_gemm" in gen
    assert "draft_fhc_hc_inject_gemm" not in gen
    assert gen["draft_fhc_hc_down_gemm"]._draft_token_width == (1, 4)
    assert getattr(gen["draft_0_moe"], "_draft_token_width", None) is None
    assert gen["draft_step_moe"]._draft_token_width == (1, 4)
    assert gen["draft_0_moe"]._quant_mode == common.MoEQuantMode.fp8_block
    assert gen["draft_0_moe"]._moe_tp_size == 1
    assert gen["draft_0_moe"]._moe_ep_size == 4
    assert gen["draft_logits_gemm"]._draft_token_width == (1, 4)

    # Pinned-host PLE table (51.2 GB FP8) must NOT enter GPU resident weights.
    resident_dir = tmp_path / "resident"
    resident_dir.mkdir()
    resident_ckpt = _write_nvfp4_checkpoint(resident_dir, ple_offload_embedding=False)
    resident_model = models.get_model(
        resident_ckpt,
        config.ModelConfig(
            tp_size=4, moe_tp_size=1, moe_ep_size=4, nextn=3, kvcache_quant_mode=common.KVCacheQuantMode.fp8
        ),
        "trtllm",
    )
    assert resident_model._ple_placement == "resident"
    table_shard_bytes = (model.extra_params.ngram_vocab_size_base // 4) * model.extra_params.ple_embed_dim * 1.0
    assert resident_model.get_resident_weights_bytes() - model.get_resident_weights_bytes() == pytest.approx(
        table_shard_bytes
    )


def test_trtllm_attention_dp_emits_pre_and_post_dispatch_and_skips_vocab_ag(tmp_path):
    ckpt = _write_nvfp4_checkpoint(tmp_path)
    mc = config.ModelConfig(
        tp_size=1,
        attention_dp_size=4,
        moe_tp_size=1,
        moe_ep_size=4,
        nextn=3,
        kvcache_quant_mode=common.KVCacheQuantMode.fp8,
    )
    model = models.get_model(ckpt, mc, "trtllm")
    ctx = _by_name(model.context_ops)
    gen = _by_name(model.generation_ops)

    assert "context_gdn_moe_pre_dispatch" in ctx
    assert "context_gdn_moe_post_dispatch" in ctx
    assert "generation_gdn_moe_pre_dispatch" in gen
    assert "generation_gdn_moe_post_dispatch" in gen
    assert "context_logits_ag" not in ctx
    assert "generation_logits_ag" not in gen
    assert model.get_additional_activation_bytes(16) == 16 * 4 * 2560 * 2


def test_trtllm_ple_parser_and_placement_validation(tmp_path):
    from aisim_core.sdk.utils import _load_model_config_from_model_path, _parse_hf_config_json

    base = json.loads(json.dumps(_load_model_config_from_model_path(BF16)))
    bad_ids = json.loads(json.dumps(base))
    bad_ids["text_config"]["ple_layer_ids"] = [True]
    with pytest.raises(ValueError, match="integer layer ids"):
        _parse_hf_config_json(bad_ids)

    bad_offload = json.loads(json.dumps(base))
    bad_offload["text_config"]["ple_offload_embedding"] = "yes"
    with pytest.raises(ValueError, match="ple_offload_embedding must be a boolean"):
        _parse_hf_config_json(bad_offload)

    for bad_backend in ("file", False, 0, "", []):
        for offload_flag in (True, None):
            bad_offload_backend = json.loads(json.dumps(base))
            if offload_flag is not None:
                bad_offload_backend["text_config"]["ple_offload_embedding"] = offload_flag
            bad_offload_backend["text_config"]["ple_offload_backend"] = bad_backend
            with pytest.raises(ValueError, match="ple_offload_backend only supports 'pinned'"):
                _parse_hf_config_json(bad_offload_backend)

    # Positional Qwen4ExpConfig construction keeps vision_config/image/video_token_id order intact.
    parsed_cfg = _parse_hf_config_json(base)["extra_params"]
    positional = common.Qwen4ExpConfig(
        parsed_cfg.layer_types,
        parsed_cfg.linear_conv_kernel_dim,
        parsed_cfg.linear_key_head_dim,
        parsed_cfg.linear_value_head_dim,
        parsed_cfg.linear_num_key_heads,
        parsed_cfg.linear_num_value_heads,
        parsed_cfg.indexer_head_dim,
        parsed_cfg.indexer_n_heads,
        parsed_cfg.indexer_kv_heads,
        parsed_cfg.indexer_budget,
        parsed_cfg.indexer_compress_ratio,
        parsed_cfg.hc_count,
        parsed_cfg.hc_lowrank,
        parsed_cfg.ple_layer_ids,
        parsed_cfg.ple_embed_dim,
        parsed_cfg.ple_conv_kernel_size,
        parsed_cfg.ngram_size,
        parsed_cfg.heads_per_ngram,
        parsed_cfg.ngram_vocab_size_base,
        parsed_cfg.split_ngram_parts,
        parsed_cfg.topk,
        parsed_cfg.num_experts,
        parsed_cfg.moe_inter_size,
        parsed_cfg.shared_expert_inter_size,
        parsed_cfg.mtp_num_hidden_layers,
        parsed_cfg.vision_config,
        parsed_cfg.image_token_id,
        parsed_cfg.video_token_id,
    )
    assert positional.vision_config == parsed_cfg.vision_config
    assert positional.ple_placement is None

    # Absent or null ple_offload_backend defaults to "pinned" when offload is enabled.
    default_pinned = json.loads(json.dumps(base))
    default_pinned["text_config"]["ple_offload_embedding"] = True
    assert _parse_hf_config_json(default_pinned)["extra_params"].ple_placement == "pinned"
    default_pinned["text_config"]["ple_offload_backend"] = None
    assert _parse_hf_config_json(default_pinned)["extra_params"].ple_placement == "pinned"

    # Direct config validation rejects unsupported placements on every backend, and rejects pp_size > 1
    # for pinned PLE as well as resident PLE.
    parsed = _parse_hf_config_json(base)
    for backend in ("vllm", "sglang", "trtllm"):
        for invalid_placement in ("file", "bogus"):
            bad_cfg = dataclasses.replace(parsed["extra_params"], ple_placement=invalid_placement)
            with pytest.raises(ValueError, match="ple_placement only supports 'resident' or 'pinned'"):
                Qwen4ExpModel(
                    BF16,
                    "QWEN4EXP",
                    parsed["architecture"],
                    parsed["layers"],
                    parsed["n"],
                    parsed["n_kv"],
                    parsed["d"],
                    parsed["hidden_size"],
                    parsed["inter_size"],
                    parsed["vocab"],
                    parsed["context"],
                    config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1),
                    bad_cfg,
                    raw_config=base,
                    backend_name=backend,
                )
        pinned_cfg = dataclasses.replace(parsed["extra_params"], ple_placement="pinned")
        with pytest.raises(ValueError, match="pp_size .* above 1 is unsupported"):
            Qwen4ExpModel(
                BF16,
                "QWEN4EXP",
                parsed["architecture"],
                parsed["layers"],
                parsed["n"],
                parsed["n_kv"],
                parsed["d"],
                parsed["hidden_size"],
                parsed["inter_size"],
                parsed["vocab"],
                parsed["context"],
                config.ModelConfig(tp_size=1, pp_size=2, moe_tp_size=1, moe_ep_size=1),
                pinned_cfg,
                raw_config=base,
                backend_name=backend,
            )

    # Explicit pinned placement works on vLLM and SGLang too, emitting HostEmbedding with zero table bytes.
    pinned_dir = tmp_path / "pinned_vllm"
    pinned_dir.mkdir()
    pinned_ckpt = _write_nvfp4_checkpoint(pinned_dir, ple_offload_embedding=True)
    for backend in ("vllm", "sglang"):
        pinned_model = models.get_model(
            pinned_ckpt,
            config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1),
            backend,
        )
        assert pinned_model._ple_placement == "pinned"
        ctx = _by_name(pinned_model.context_ops)
        assert isinstance(ctx["context_ple_ngram_embedding"], HostEmbedding)
        assert ctx["context_ple_ngram_embedding"].get_weights() == 0.0


def test_mtp_moe_and_ple_table_quant_overrides_and_exclusions(tmp_path):
    # 1. Explicit moe_quant_mode overrides checkpoint MTP expert split; explicit gemm_quant_mode does not.
    ckpt = _write_nvfp4_checkpoint(tmp_path)
    moe_override = models.get_model(
        ckpt,
        config.ModelConfig(
            tp_size=1, moe_tp_size=1, moe_ep_size=1, nextn=3, moe_quant_mode=common.MoEQuantMode.bfloat16
        ),
        "trtllm",
    )
    assert moe_override.config.moe_quant_mode == common.MoEQuantMode.bfloat16
    assert moe_override._mtp_moe_quant_mode == common.MoEQuantMode.bfloat16
    assert _by_name(moe_override.generation_ops)["draft_0_moe"]._quant_mode == common.MoEQuantMode.bfloat16

    gemm_override = models.get_model(
        ckpt,
        config.ModelConfig(
            tp_size=1, moe_tp_size=1, moe_ep_size=1, nextn=3, gemm_quant_mode=common.GEMMQuantMode.bfloat16
        ),
        "trtllm",
    )
    assert gemm_override.config.moe_quant_mode == common.MoEQuantMode.nvfp4
    assert gemm_override._mtp_moe_quant_mode == common.MoEQuantMode.fp8_block
    assert _by_name(gemm_override.generation_ops)["draft_0_moe"]._quant_mode == common.MoEQuantMode.fp8_block

    # 2. Excluded FP8 ngram_embedding target must remain BF16 (doubling resident table bytes).
    excl_dir = tmp_path / "excl_ngram"
    excl_dir.mkdir()
    excl_ckpt = _write_nvfp4_checkpoint(excl_dir, ple_offload_embedding=False)
    cfg_json = json.loads((excl_dir / "config.json").read_text())
    cfg_json["quantization_config"]["exclude_modules"] = ["*ngram_embedding*"]
    (excl_dir / "config.json").write_text(json.dumps(cfg_json))
    excl_model = models.get_model(excl_ckpt, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1), "trtllm")
    assert excl_model._ple_table_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    expected_bf16 = excl_model.extra_params.ngram_vocab_size_base * excl_model.extra_params.ple_embed_dim * 2
    assert _by_name(excl_model.context_ops)["context_ple_ngram_embedding"].get_weights() == expected_bf16

    # 3. Excluded MTP expert target must resolve to BF16 (not fall back to trunk NVFP4).
    excl_mtp_dir = tmp_path / "excl_mtp"
    excl_mtp_dir.mkdir()
    excl_mtp_ckpt = _write_nvfp4_checkpoint(excl_mtp_dir)
    mtp_cfg = json.loads((excl_mtp_dir / "config.json").read_text())
    mtp_cfg["quantization_config"]["exclude_modules"] = ["mtp.layers.0.mlp.experts"]
    (excl_mtp_dir / "config.json").write_text(json.dumps(mtp_cfg))
    excl_mtp_model = models.get_model(
        excl_mtp_ckpt, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, nextn=3), "trtllm"
    )
    assert excl_mtp_model.config.moe_quant_mode == common.MoEQuantMode.nvfp4
    assert excl_mtp_model._mtp_moe_quant_mode == common.MoEQuantMode.bfloat16

    # 3b. "mtp.*" exclusion applies even when quantized_layers omits any MTP target; explicit moe_quant_mode still wins.
    omitted_mtp_dir = tmp_path / "omitted_mtp"
    omitted_mtp_dir.mkdir()
    omitted_mtp_ckpt = _write_nvfp4_checkpoint(omitted_mtp_dir)
    for fname, section in (("config.json", "quantization_config"), ("hf_quant_config.json", "quantization")):
        doc = json.loads((omitted_mtp_dir / fname).read_text())
        doc[section]["quantized_layers"].pop("mtp.layers.0.mlp.experts", None)
        if fname == "config.json":
            doc[section]["exclude_modules"] = ["mtp.*"]
        (omitted_mtp_dir / fname).write_text(json.dumps(doc))
    omitted_model = models.get_model(
        omitted_mtp_ckpt, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, nextn=3), "trtllm"
    )
    assert omitted_model.config.moe_quant_mode == common.MoEQuantMode.nvfp4
    assert omitted_model._mtp_moe_quant_mode == common.MoEQuantMode.bfloat16
    assert _by_name(omitted_model.generation_ops)["draft_0_moe"]._quant_mode == common.MoEQuantMode.bfloat16
    omitted_override = models.get_model(
        omitted_mtp_ckpt,
        config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, nextn=3, moe_quant_mode=common.MoEQuantMode.fp8),
        "trtllm",
    )
    assert omitted_override._mtp_moe_quant_mode == common.MoEQuantMode.fp8

    # 4. Reusing a ModelConfig across consecutive get_model() calls preserves initial explicitness.
    reused_unset = config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, nextn=3)
    m1 = models.get_model(ckpt, reused_unset, "trtllm")
    m2 = models.get_model(ckpt, reused_unset, "trtllm")
    assert reused_unset._moe_quant_mode_is_explicit is False
    assert reused_unset._gemm_quant_mode_is_explicit is False
    assert m1._mtp_moe_quant_mode == common.MoEQuantMode.fp8_block
    assert m2._mtp_moe_quant_mode == common.MoEQuantMode.fp8_block

    reused_explicit = config.ModelConfig(
        tp_size=1, moe_tp_size=1, moe_ep_size=1, nextn=3, moe_quant_mode=common.MoEQuantMode.bfloat16
    )
    m3 = models.get_model(ckpt, reused_explicit, "trtllm")
    m4 = models.get_model(ckpt, reused_explicit, "trtllm")
    assert reused_explicit._moe_quant_mode_is_explicit is True
    assert m3._mtp_moe_quant_mode == common.MoEQuantMode.bfloat16
    assert m4._mtp_moe_quant_mode == common.MoEQuantMode.bfloat16


def test_host_embedding_python_wrapper_properties_and_pickle():
    op = HostEmbedding("ple_host", 2.0, 20_000_000, 2560, quant_mode=common.GEMMQuantMode.fp8_static)
    assert op._name == "ple_host"
    assert op._scale_factor == 2.0
    assert op._row_size == 20_000_000
    assert op._column_size == 2560
    assert op._seq_split == 1
    assert op.get_weights() == 0.0
    restored = pickle.loads(pickle.dumps(op))
    assert restored._name == op._name
    assert restored._row_size == op._row_size
    assert restored._column_size == op._column_size
    assert restored.get_weights() == 0.0


def test_fpm_rejects_pinned_ple_placement(tmp_path):
    from aisim_core.sdk.fpm_config import FpmCompileConfig

    ckpt = _write_nvfp4_checkpoint(tmp_path)
    fpm_cfg = FpmCompileConfig(options={"text_only": True})
    with pytest.raises(NotImplementedError, match="pinned-host PLE placement"):
        models.get_model(
            ckpt,
            config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, forward_model="fpm", fpm_config=fpm_cfg),
            "trtllm",
        )

    resident_dir = tmp_path / "resident_fpm"
    resident_dir.mkdir()
    resident_ckpt = _write_nvfp4_checkpoint(resident_dir, ple_offload_embedding=False)
    resident_fpm = models.get_model(
        resident_ckpt,
        config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, forward_model="fpm", fpm_config=fpm_cfg),
        "trtllm",
    )
    assert resident_fpm.forward_model == "fpm"


def test_mixed_precision_mtp_and_vision_exclusion_isolation():
    from aisim_core.sdk.models.helpers import _infer_quant_modes_from_raw_config
    from aisim_core.sdk.utils import _load_model_config_from_model_path

    # MTP FP8_BLOCK_SCALES experts must not turn an FP8 trunk into fp8_block.
    base = json.loads(json.dumps(_load_model_config_from_model_path(BF16)))
    raw_mtp = json.loads(json.dumps(base))
    raw_mtp["quant_algo"] = "mixed_precision"
    raw_mtp["quantization_config"] = {
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "quantized_layers": {
            "model.language_model.layers.0.mlp.experts": {"quant_algo": "FP8"},
            "mtp.layers.0.mlp.experts": {"quant_algo": "FP8_BLOCK_SCALES", "group_size": 128},
        },
    }
    inferred = _infer_quant_modes_from_raw_config(raw_mtp, architecture="Qwen4ExpForConditionalGeneration")
    assert inferred["moe_quant_mode"] == common.MoEQuantMode.fp8

    # Vision-only q_proj exclusion on an FP8-block Qwen4Exp checkpoint keeps decoder KV/FMHA at FP8.
    raw_vision = json.loads(json.dumps(base))
    raw_vision["quant_algo"] = "fp8_block"
    raw_vision["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": ["vision_tower.blocks.0.attn.q_proj"],
    }
    vis_inferred = _infer_quant_modes_from_raw_config(raw_vision, architecture="Qwen4ExpForConditionalGeneration")
    assert vis_inferred["kvcache_quant_mode"] == common.KVCacheQuantMode.fp8
    assert vis_inferred["fmha_quant_mode"] == common.FMHAQuantMode.fp8

    # Genuine decoder self_attn exclusion still falls back to BF16 KV/FMHA.
    raw_decoder = json.loads(json.dumps(raw_vision))
    raw_decoder["quantization_config"]["modules_to_not_convert"] = ["model.layers.3.self_attn.q_proj"]
    dec_inferred = _infer_quant_modes_from_raw_config(raw_decoder, architecture="Qwen4ExpForConditionalGeneration")
    assert dec_inferred["kvcache_quant_mode"] == common.KVCacheQuantMode.bfloat16
    assert dec_inferred["fmha_quant_mode"] == common.FMHAQuantMode.bfloat16


def test_trtllm_qwen4_exp_sol_and_cuda_graph_padding(tmp_path):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    ckpt = _write_nvfp4_checkpoint(tmp_path)
    base_kwargs = dict(
        model=ckpt,
        system="gb300",
        backend="trtllm",
        worker_type="aggregated",
        tp=1,
        moe_tp_size=1,
        moe_ep_size=1,
        nextn=3,
        kvcache_quant_mode="fp8",
        database_mode="SOL",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    padded_model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            **base_kwargs,
            estimator_config={"op_level": {"cuda_graph_batch_sizes": [1, 2, 4, 8, 16]}},
        )
    )
    try:
        # Logical batch 5 (20 packed verify tokens) pads to captured graph batch 8 (32 packed).
        b5 = padded_model.estimate_forward_pass_time_ms(
            [{"scheduled_requests": {"num_decode_requests": 20, "sum_decode_kv_tokens": 20 * 1024}}]
        )
        b8 = padded_model.estimate_forward_pass_time_ms(
            [{"scheduled_requests": {"num_decode_requests": 32, "sum_decode_kv_tokens": 32 * 1024}}]
        )
        assert b5 > 0
        assert b5 == pytest.approx(b8)
    finally:
        padded_model.close()
