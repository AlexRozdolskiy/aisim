# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next (``Qwen4ExpForConditionalGeneration``) text graph for SGLang.

``Qwen4ExpModel.create`` builds this model for the SGLang backend; the other
backends use ``Qwen4ExpModel``. Both read the same ``Qwen4ExpConfig``.

Execution boundaries follow sgl-project/sglang v0.5.23
(297e54fd105e974cdf401e5b4d20253a22c16f90, Apache-2.0):
``srt/models/qwen4_exp.py``, ``srt/models/qwen4_exp_mtp.py``,
``srt/layers/hyperconnection.py`` and ``srt/layers/attention/qsa/``.

Relative to Qwen3.5 (whose GDN and MoE blocks are reused, the MoE of the MTP
target-verify forward with its own routing, ``VERIFY_MOE_DISTRIBUTION``):

* full-attention layers are QSA modules (projections, indexer, sparse GQA
  attention, output gate) priced by ``qwen38_module_perf``;
* the per-layer RMSNorms are replaced by gated hyper-connections over
  ``hc_count`` residual streams (a read ``mix`` and a write ``combine`` around
  every attention/linear and MLP block, plus one final ``mix``), priced by
  this architecture's ``mhc_module_perf`` rows;
* the layers in ``ple_layer_ids`` add a per-layer n-gram embedding (PLE). Its
  table is offloaded to pinned host memory by default for a BF16 model on
  CUDA (``arg_groups/model_overrides/qwen4_exp.py``); the host gather is
  prefetched during the previous layer and is not priced;
* the MTP head is one QSA + MoE layer with hyper-connections and no PLE. Each
  speculative round runs one draft extend over the verified width and
  ``nextn - 1`` single-token draft decodes (``speculative/eagle_worker_v2.py``
  ``draft`` and ``_draft_extend_for_decode``); the decodes reuse the target
  top-k and skip the indexer (``qwen4_exp.py`` ``_compute_qsa_topk_indices``);
* with MTP, each decode iteration also prices the GPU work SGLang runs between
  the forwards' timers (sampling, the GDN state commit, other eager kernels)
  and its host idle, outside every forward pass;
* with MTP, the target's GDN layers run the TARGET_VERIFY kernels over the
  ``nextn + 1`` verified tokens (``layers/attention/linear/gdn_backend.py``
  ``forward_extend``) and read the ``gdn_perf`` verify rows instead of decode rows;
* the BF16 GDN input projections run as one fused GEMM up to 1024 tokens and as
  two GEMMs above (``srt/models/qwen3_5.py`` ``Qwen3_5GatedDeltaNet``, which
  ``qwen4_exp.py`` reuses).
"""

from __future__ import annotations

import json
import math

import aisim_core._native as core
import aisim_core.sdk.operations as ops
from aisim_core.sdk import common
from aisim_core.sdk.models.helpers import _mixed_precision_layer_algo, quant_exclude_patterns
from aisim_core.sdk.models.qwen35 import Qwen35Model
from aisim_core.sdk.utils import _get_language_quantization_config

# Routing of the decoder layers' MoE in the MTP target-verify forward: Zipf
# with s = 1.04, fitted to SGLang 0.5.23 serving's distinct experts per EP rank,
# which no power-law exponent of the collector reaches
# (aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-moe-zipf-routing/).
# Like the power-law rows, its
# rows time the busiest EP rank (rank 0), the rank that bounds the layer, so no
# imbalance factor applies on top. Prefill and plain decode keep the power
# law. The MTP layer's MoE reads these rows in the draft extend on the FP8
# checkpoint and keeps the power law otherwise
# (``Qwen4ExpSglangModel._mtp_extend_reads_verify_routing``).
VERIFY_MOE_DISTRIBUTION = "zipf_1.04"

# Framework kernels of one draft extend that no priced module covers. SGLang
# replays the draft extend as one CUDA graph (eagle_draft_extend_cuda_graph_runner.py
# ``capture_one_shape``/``execute``). Besides the MTP layer's modules it runs:
# - 18 kernels that capture the extend's QSA top-k rows for the draft decodes to
#   reuse (qwen_sparse_attn_backend.py ``_capture_mtp_sparse_indices_from_extend_lens``:
#   cumulative sum, clamps, compares, ``where``, index selects and copies). Only
#   the draft extend runs them, so no collector times them. With one speculative
#   step (nextn 1) there are no draft decodes and SGLang does not capture
#   (eagle_worker_v2.py ``_configure_qsa_mtp_index_share``), so these 18 drop out;
#   no nsys cell measures that case;
# - 3 of the logits processor: the row gathers before and after the LM head and
#   the logit softcap;
# - 5 copies and small metadata kernels (``_fa2_valid_counts``, a buffer copy in
#   the MoE block, the MTP input-fusion add).
# nsys of the v0.5.23 graph counts these 26 at TP1 with a BF16 KV cache (B200,
# GB300); the FP8 KV cache, TP4 and H200 add 2-9 more (aisim-data-internal
# 639a307567bb5e1b35693815f83b8425c25cbf98,
# evidence/data/fpm/<model>/<system>/sglang/0.5.23/<cell>/nsys). On SGLang 0.5.23 at
# ``nextn`` 3 (and at ``nextn`` 2 on B200 TP1 and GB300 TP1) the Rust ``Qwen38MtpGraphOp``
# prices them, with the graph's idle gaps, at a measured per-SKU time per replay (nsys;
# GB300 TP4 and ``nextn`` 2 CUPTI); elsewhere it falls back to this count at the system's
# ``mem_empirical_constant_latency``.
_DRAFT_EXTEND_GLUE_KERNELS = 26
_DRAFT_EXTEND_TOPK_CAPTURE_KERNELS = 18

# Framework kernels of one MTP draft decode that no priced module covers. The
# draft decodes run in one CUDA graph (eagle_draft_cuda_graph_runner.py); each
# decode runs 3 kernels of the top-1 draft sampling (``_draft_topk1_partial_argmax_kernel``,
# ``_draft_topk1_finalize_kernel`` and the logits copy) and 5 input and buffer
# kernels (the step's position and token copies, the MTP input-fusion add, a
# buffer copy in the MoE block), plus the 10-kernel selection lookup that
# replaces the indexer on the side stream. nsys of the v0.5.23 graph counts the 8
# per decode at TP1 and TP4 (B200, GB300, B300; more on H200 TP2); evidence as
# for the draft extend above. ``Qwen38MtpGraphOp`` prices them per replay of the
# draft decode graph as for the draft extend; the fallback counts these 8.
_DRAFT_DECODE_GLUE_KERNELS = 8

# Qwen3.5 per-layer ops the Qwen3.8 layer does not run: its RMSNorms live in
# the hyper-connections, and full attention is one QSA module.
_REPLACED_SUFFIXES = (
    "_gdn_norm",
    "_full_attn_norm",
    "_qkv_gemm",
    "_attention",
    "_proj_gemm",
    "_ffn_norm",
)


# SGLang fuses the GDN input projections into one GEMM up to this many rows
# (see ``Qwen4ExpSglangModel._fused_gdn_in_proj``).
_GDN_IN_PROJ_FUSED_MAX_TOKENS = 1024


# Share of SGLang's static pool (the memory left after the weights) that v0.5.23
# gives the recurrent-state (Mamba) pool when --max-mamba-cache-size is unset.
# Fitted to two B200 server logs: 289 state slots at TP1 and 949 at TP2
# (see the B200 study in docs/perf-model/memory.md). The slot size itself is
# ``Qwen4ExpSglangModel._fixed_state_bytes_per_request``.
SGLANG_STATE_POOL_SHARE = 0.2615


def _native(kind: str, **values):
    return core.op_from_spec_json(json.dumps({kind: values}))


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def ple_table_rows(cfg: common.Qwen4ExpConfig, ple_layer_index: int) -> int:
    """Padded rows of one PLE layer's n-gram table.

    Head ``h`` of PLE layer ``i`` holds the ``(i * heads + h + 1)``-th prime
    after ``ngram_vocab_size_base - 1`` rows; the layer total is padded to
    ``make_ngram_vocab_size_divisible_by`` (sglang ``Qwen4ExpPLEEmbedding.
    _build_head_vocab_and_offsets``).
    """
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    prime = cfg.ngram_vocab_size_base - 1
    skip = ple_layer_index * heads
    total = 0
    for index in range(skip + heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        if index >= skip:
            total += prime
    multiple = cfg.make_ngram_vocab_size_divisible_by
    return math.ceil(total / multiple) * multiple


def _ple_table_dtype(cfg: common.Qwen4ExpConfig, raw_config: dict) -> str:
    """SGLang ``_ple_table_is_fp8``: declared by config, an FP8 checkpoint, or
    a ModelOpt MIXED_PRECISION FP8 entry for the n-gram table."""
    if cfg.ple_embedding_dtype == "float8_e4m3fn":
        return "float8_e4m3fn"
    quant = _get_language_quantization_config(raw_config)
    quant = quant if isinstance(quant, dict) else {}
    if str(quant.get("quant_method", "")).lower() == "fp8":
        return "float8_e4m3fn"
    hf_quant = raw_config.get("hf_quant_config")
    layer_maps = [quant.get("quantized_layers")]
    if isinstance(hf_quant, dict) and isinstance(hf_quant.get("quantization"), dict):
        layer_maps.append(hf_quant["quantization"].get("quantized_layers"))
    for layer_map in layer_maps:
        if not isinstance(layer_map, dict):
            continue
        for target, metadata in layer_map.items():
            algo = metadata.get("quant_algo") if isinstance(metadata, dict) else metadata
            if "ngram_embedding" in str(target) and str(algo).upper() == "FP8":
                return "float8_e4m3fn"
    return "bfloat16"


def _mtp_moe_quant_mode(raw_config: dict, default: common.MoEQuantMode) -> common.MoEQuantMode:
    """MTP routed-expert precision of the checkpoint.

    RadixArk NVFP4 excludes ``mtp.*`` (BF16); nvidia NVFP4 lists the MTP experts
    as block FP8 (FP8_PB_WO in config.json, FP8_BLOCK_SCALES in
    hf_quant_config.json); the Qwen FP8 checkpoint block-quantizes every expert.
    """
    for pattern in quant_exclude_patterns(raw_config):
        p = str(pattern)
        if p in ("mtp.*", "model.mtp.*") or (p.startswith("mtp.layers") and "experts" in p):
            return common.MoEQuantMode.bfloat16
    quant = _get_language_quantization_config(raw_config)
    quant = quant if isinstance(quant, dict) else {}
    hf_quant = raw_config.get("hf_quant_config")
    layer_maps = [quant.get("quantized_layers")]
    if isinstance(hf_quant, dict) and isinstance(hf_quant.get("quantization"), dict):
        layer_maps.append(hf_quant["quantization"].get("quantized_layers"))
    for layer_map in layer_maps:
        if not isinstance(layer_map, dict):
            continue
        for target, metadata in layer_map.items():
            if str(target).startswith("mtp.") and str(target).endswith("mlp.experts"):
                # The shared normalizer folds FP8_PB_WO into FP8_BLOCK_SCALES,
                # as SGLang's _BLOCK_FP8_ALGOS does (modelopt_quant.py:800-803).
                algo = _mixed_precision_layer_algo(metadata)
                if algo == "fp8_block_scales":
                    return common.MoEQuantMode.fp8_block
                if algo == "nvfp4":
                    return common.MoEQuantMode.nvfp4
    if str(quant.get("quant_method", "")).lower() == "fp8" and quant.get("weight_block_size"):
        return common.MoEQuantMode.fp8_block
    return default


class Qwen4ExpSglangModel(Qwen35Model):
    """Text-only Qwen3.8-Flash-Next on SGLang (QSA + GDN + MoE + HC + PLE + MTP)."""

    def __init__(self, *args, raw_config: dict | None = None, backend_name: str, **kwargs) -> None:
        if backend_name != common.BackendName.sglang.value:
            raise NotImplementedError("Qwen3.8-Flash-Next is modeled for the SGLang backend only")
        self._qwen38_raw_config = raw_config or {}
        super().__init__(*args, raw_config=raw_config, backend_name=backend_name, **kwargs)

    # Qwen35Model.__init__ builds the graphs; these hooks run inside it.
    def _qwen38_setup(self) -> None:
        if getattr(self, "_qwen38_ready", False):
            return
        cfg = self.extra_params
        if not isinstance(cfg, common.Qwen4ExpConfig):
            raise TypeError("Qwen4ExpSglangModel requires Qwen4ExpConfig extra_params")
        # SGLang's QSA indexer has one KV head (layers/attention/qsa/config.py),
        # its hyper-connections need two or more streams, and the PLE splits
        # its width evenly over the n-gram heads.
        if cfg.indexer_kv_heads != 1:
            raise NotImplementedError("Qwen3.8-Flash-Next QSA on SGLang requires indexer_kv_heads == 1")
        if cfg.hc_count < 2:
            raise NotImplementedError("Qwen3.8-Flash-Next on SGLang requires hc_count >= 2")
        if cfg.ple_layer_ids and cfg.ple_embed_dim % ((cfg.ngram_size - 1) * cfg.heads_per_ngram):
            raise ValueError("Qwen3.8-Flash-Next ple_embed_dim must be divisible by the total n-gram heads")
        model_config = self.config
        if (
            model_config.pp_size != 1
            or model_config.cp_size != 1
            or model_config.attention_dp_size != 1
            or model_config.moe_backend is not None
        ):
            raise NotImplementedError(
                "Qwen3.8-Flash-Next is modeled with TP attention (DP=PP=CP=1) and the standard "
                "local-expert MoE; data-parallel attention, PP, CP and DeepEP/large-EP are not supported"
            )
        if self._nextn and cfg.mtp_num_hidden_layers != 1:
            raise NotImplementedError("Qwen3.8-Flash-Next MTP is modeled for the 1-layer NEXTN head")
        if self._projection_gemm_quant_mode != common.GEMMQuantMode.bfloat16:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next attention, GDN and hyper-connection projections are BF16 in every "
                "supported checkpoint; got projection quant mode "
                f"{self._projection_gemm_quant_mode.name}"
            )
        kv = model_config.kvcache_quant_mode
        if kv not in (common.KVCacheQuantMode.bfloat16, common.KVCacheQuantMode.fp8):
            raise NotImplementedError("Qwen3.8-Flash-Next QSA KV cache must be BF16 or FP8")
        # SGLang offloads the PLE table to pinned host memory unless the config
        # says otherwise (arg_groups/model_overrides/qwen4_exp.py).
        self._ple_placement = cfg.ple_placement or "pinned"
        self._qsa_indexer_dtype = "bfloat16"
        self._ple_dtype = _ple_table_dtype(cfg, self._qwen38_raw_config)
        self._mtp_moe_quant = _mtp_moe_quant_mode(self._qwen38_raw_config, model_config.moe_quant_mode)
        # Hyper-connection norm fusion (``combine_and_normalize`` feeding the
        # next ``mix``) runs only without DP/CP/EP or an all-to-all backend
        # (qwen4_exp.py ``hc_norms``).
        self._hc_fused = model_config.moe_ep_size == 1
        # MTP draft cost is modeled explicitly below (draft_* ops), not by
        # Qwen3.5's uniform per-layer scaling.
        self._mtp_scale_factor = 1.0
        self._qwen38_ready = True

    @property
    def activation_hidden_size(self) -> int:
        return self.extra_params.hc_count * self._hidden_size

    def _mtp_extend_reads_verify_routing(self) -> bool:
        """Whether the MTP layer's MoE in the draft extend reads the verify routing.

        The draft extend runs ``nextn + 1`` tokens per request, as the target verify
        does, and its MoE follows the zipf_1.04 rows the target verify reads: on
        H200 (FP8 block experts, TP2/EP2 and TP4/EP4, batches 7-14) those rows are
        10 % below to 4 % above the nsys time of the MTP-layer MoE in the draft
        extend of SGLang v0.5.23 serving, and the power_law_1.2 rows 2-27 % above
        (aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-moe-zipf-routing/mtp-layer/).
        Routing that
        several tokens of one request share is what the zipf fit reproduces; for
        the single-token draft decodes the power_law_1.2 rows are 10 % below to
        11 % above nsys and zipf_1.04 11-23 % below, so they keep the power law. Checked where the
        MTP experts have zipf_1.04 rows of their own quantization: the FP8
        checkpoint, whose target experts are FP8 block like its MTP experts. The
        NVFP4 checkpoints keep power_law_1.2 for the MTP layer, unchecked: their
        MTP experts are FP8 or BF16 and no zipf_1.04 rows exist in those
        quantizations."""
        return (
            bool(self._nextn)
            and self.config.workload_distribution == "power_law"
            and self.config.moe_quant_mode == common.MoEQuantMode.fp8_block
            and self._mtp_moe_quant == common.MoEQuantMode.fp8_block
        )

    def _generation_moe_distribution(self) -> str:
        """With MTP every generation forward verifies ``nextn + 1`` tokens per
        request; its decoder-layer MoE reads the verify routing in place of
        the default power law. A distribution the config names explicitly is
        kept, and the Rust lookup admits no other rows for ``zipf_1.04``."""
        if self._nextn and self.config.workload_distribution == "power_law":
            return VERIFY_MOE_DISTRIBUTION
        return super()._generation_moe_distribution()

    # ------------------------------------------------------------------
    # Module ops
    # ------------------------------------------------------------------

    def _qsa(self, name: str, count: float, context: bool, role: str = "target"):
        cfg: common.Qwen4ExpConfig = self.extra_params
        return _native(
            "Qwen38Qsa",
            name=name,
            scale_factor=float(count),
            is_context=context,
            role=role,
            tp_size=self.config.tp_size,
            hidden_size=self._hidden_size,
            num_heads=self._num_heads,
            num_kv_heads=self._num_kv_heads,
            head_dim=self._head_size,
            indexer_n_heads=cfg.indexer_n_heads,
            indexer_head_dim=cfg.indexer_head_dim,
            indexer_budget=cfg.indexer_budget,
            indexer_compress_ratio=cfg.indexer_compress_ratio,
            kv_cache_dtype=self.config.kvcache_quant_mode.name,
            indexer_dtype=self._qsa_indexer_dtype,
            projection_quant_mode="bfloat16",
            # The draft decode's measured QSA cell depends on the depth (Rust
            # ``Qwen38QsaOp::draft_attention_ms``).
            draft_nextn=int(self._nextn) if role == "mtp_draft" else None,
        )

    def _hc(self, name: str, count: float, role: str):
        cfg: common.Qwen4ExpConfig = self.extra_params
        return _native(
            "Qwen38Hc",
            name=name,
            scale_factor=float(count),
            role=role,
            hidden_size=self._hidden_size,
            hc_count=cfg.hc_count,
            hc_lowrank=cfg.hc_lowrank,
        )

    def _hc_sites(
        self, prefix: str, blocks: float, final_mixes: float, plain_reads: float, plain_writes: float = 0
    ) -> list:
        """Hyper-connection call sites: a read and a write around each of
        ``blocks`` wrapped blocks (two per decoder layer) plus ``final_mixes``
        stream collapses.

        Where the topology allows the norm fusion (``hc_norms``), every write
        hands the next read its norm except ``plain_writes`` (the write before
        each PLE layer, whose embedding update intervenes), and every read
        consumes it except ``plain_reads`` (a stack's first read and each PLE
        layer's attention read). The fused pair runs fused only for one row
        on SM10x; the engine resolves it to the plain calls at other shapes
        (``Qwen38HcOp::effective_role``).
        """
        mixes = blocks + final_mixes
        if not self._hc_fused:
            return [
                self._hc(f"{prefix}_hc_mix", mixes, "mix"),
                self._hc(f"{prefix}_hc_combine", blocks, "combine"),
            ]
        plain = min(mixes, plain_reads)
        sites = [self._hc(f"{prefix}_hc_mix", plain, "mix")]
        if mixes > plain:
            sites.append(self._hc(f"{prefix}_hc_mix_prenormed", mixes - plain, "mix_prenormed"))
        if plain_writes:
            sites.append(self._hc(f"{prefix}_hc_combine", plain_writes, "combine"))
        sites.append(self._hc(f"{prefix}_hc_combine_and_normalize", blocks - plain_writes, "combine_and_normalize"))
        return sites

    def _ple_ops(self, prefix: str, context: bool) -> list:
        cfg: common.Qwen4ExpConfig = self.extra_params
        result = []
        for index, layer in enumerate(cfg.ple_layer_ids):
            result.append(
                _native(
                    "Qwen38Ple",
                    name=f"{prefix}_ple_{layer}",
                    scale_factor=1.0,
                    is_context=context,
                    tp_size=self.config.tp_size,
                    hidden_size=self._hidden_size,
                    embed_dim=cfg.ple_embed_dim,
                    hc_count=cfg.hc_count,
                    ngram_size=cfg.ngram_size,
                    heads_per_ngram=cfg.heads_per_ngram,
                    conv_kernel=cfg.ple_conv_kernel_size,
                    table_rows=ple_table_rows(cfg, index),
                    table_dtype=self._ple_dtype,
                    placement=self._ple_placement,
                )
            )
            if self.config.tp_size > 1:
                # The vocabulary-sharded gather is all-reduced over TP before
                # the PLE forward consumes it (qwen4_exp.py ``_embed_ngram_ids``).
                result.append(
                    ops.CustomAllReduce(f"{prefix}_ple_{layer}_ar", 1, cfg.ple_embed_dim, self.config.tp_size)
                )
        return result

    def _gdn_verify(self, op):
        """The MTP target-verify form of a decode GDN kernel.

        With MTP, the target forward of a decode step is SGLang's TARGET_VERIFY
        over ``nextn + 1`` tokens per request. Its GDN layers run the projection
        split, a multi-token conv update and the verify recurrence of the lane
        that ``--enable-linear-replayssm-spec``, ``--linear-attn-verify-backend``
        or, unset, the decode lane selects. The op keeps its decode lane, which an
        unset verify lane follows and the decode-row fallback reads, and the
        prefill lane, without which an explicit FlashInfer verify beside a Triton
        decode runs Triton (Rust ``GdnOp::query``).
        """
        spec = json.loads(op._spec_json())["Gdn"]
        return ops.GDNKernel(
            spec["name"],
            spec["scale_factor"],
            spec["kernel_source"],
            "verify",
            spec["d_model"],
            spec["num_k_heads"],
            spec["head_k_dim"],
            spec["num_v_heads"],
            spec["head_v_dim"],
            spec["d_conv"],
            mamba_ssm_dtype=spec["mamba_ssm_dtype"],
            linear_attention_backend=spec["linear_attention_backend"],
            draft_tokens=int(self._nextn) + 1,
            linear_attention_verify_backend=self.config.linear_attention_verify_backend,
            linear_attention_replayssm_spec=bool(self.config.linear_attention_replayssm_spec),
            linear_attention_prefill_backend=self.config.linear_attention_prefill_backend,
        )

    def _fuses_gdn_in_proj(self) -> bool:
        """SGLang concatenates ``in_proj_qkvz`` and ``in_proj_ba`` when both are
        unquantized BF16 without bias (``Qwen3_5GatedDeltaNet.finalize_fused_in_proj``)."""
        bf16 = common.GEMMQuantMode.bfloat16
        return (
            self._backend_name == common.BackendName.sglang.value
            and self._projection_gemm_quant_mode == bf16
            and self._gdn_ba_gemm_quant_mode == bf16
        )

    def _fused_gdn_in_proj(self, name: str, qkvz, ba):
        """The GDN input projections as SGLang v0.5.23 runs them on CUDA.

        ``Qwen3_5GatedDeltaNet._forward_input_proj`` runs one ``bf16_gemm_dispatch``
        over the fused weight when ``hidden_states.shape[0] <= 1024``, and the two
        projections separately above that (SGLang's comment: the merged GEMM is about
        10 % slower than two separate GEMMs above ~1k rows). The op keeps the
        ``in_proj`` name; the merged-N GEMM is interpolated in N from the BF16 GEMM
        table until the collector measures the exact (m, N_qkvz + N_ba, K) shape.
        Both branches hold the same weights.
        """
        qkvz_spec = json.loads(qkvz._spec_json())
        ba_spec = json.loads(ba._spec_json())
        # Same layer count and K (hidden size); the weights concatenate along N.
        q, b = qkvz_spec["Gemm"], ba_spec["Gemm"]
        fused = ops.GEMM(f"{name}_fused", q["scale_factor"], q["n"] + b["n"], q["k"], common.GEMMQuantMode.bfloat16)
        return core.op_from_spec_json(
            json.dumps(
                {
                    "TokenSwitch": {
                        "name": name,
                        "max_tokens": _GDN_IN_PROJ_FUSED_MAX_TOKENS,
                        "at_most": json.loads(fused._spec_json()),
                        "above": [qkvz_spec, ba_spec],
                    }
                }
            )
        )

    def _qwen38_ops(self, phase: str, base_ops: list) -> list:
        """Rewrite Qwen3.5's phase graph into the Qwen3.8 layer stack."""
        cfg: common.Qwen4ExpConfig = self.extra_params
        context = phase == "context"
        counts = self._count_layer_types()
        replaced = {f"{phase}{suffix}" for suffix in _REPLACED_SUFFIXES}
        verified = {"generation_gdn_conv1d", "generation_gdn_recurrence"} if self._nextn else set()
        in_proj, in_proj_ba = f"{phase}_gdn_in_proj_gemm", f"{phase}_gdn_in_proj_ba_gemm"
        fuse_in_proj = self._fuses_gdn_in_proj()
        if fuse_in_proj:
            by_name = {op._name: op for op in base_ops}
            fused_in_proj = self._fused_gdn_in_proj(in_proj, by_name[in_proj], by_name[in_proj_ba])
        result = []
        for op in base_ops:
            name = op._name
            if name in replaced or name.endswith("_ffn_norm"):
                if name == f"{phase}_attention":
                    result.append(self._qsa(f"{phase}_qsa", counts["full"], context))
                continue
            if name in verified:
                result.append(self._gdn_verify(op))
                continue
            if fuse_in_proj and name in (in_proj, in_proj_ba):
                if name == in_proj:
                    result.append(fused_in_proj)
                continue
            result.append(op)
            if name == f"{phase}_embedding_ar":
                # The embedding is widened to hc_count streams; PLE layers add
                # their n-gram embedding to the streams before their read.
                result.extend(self._ple_ops(phase, context))
                result.extend(
                    self._hc_sites(
                        phase,
                        2 * self._num_layers,
                        final_mixes=1,
                        plain_reads=1 + len(cfg.ple_layer_ids),
                        plain_writes=sum(1 for layer in cfg.ple_layer_ids if layer > 1),
                    )
                )
        return result

    # ------------------------------------------------------------------
    # MTP (NEXTN) draft
    # ------------------------------------------------------------------

    def _mtp_layer_ops(self, prefix: str, context: bool, role: str, count: int) -> list:
        """``count`` forwards of the MTP head: input fusion, one QSA + MoE
        layer with hyper-connections, the final stream mix and the shared LM
        head."""
        cfg: common.Qwen4ExpConfig = self.extra_params
        h = self._hidden_size
        tp = self.config.tp_size
        bf16 = common.GEMMQuantMode.bfloat16
        workload = (
            self.config.workload_distribution + "_1.2"
            if self.config.workload_distribution == "power_law"
            else self.config.workload_distribution
        )
        if prefix == "draft_mtp_extend" and self._mtp_extend_reads_verify_routing():
            workload = VERIFY_MOE_DISTRIBUTION
        layer = [
            # The shared token embedding, the two pre-fusion RMSNorms, then
            # fc_embedding on the embedding and fc_hidden on each of the
            # hc_count streams (qwen4_exp_mtp.py ``_fuse_residual_linear_shared``).
            ops.Embedding(f"{prefix}_embedding", count, self._vocab_size // tp, h, 0.3),
            ops.CustomAllReduce(f"{prefix}_embedding_ar", count, h, tp),
            ops.ElementWise(f"{prefix}_pre_fc_norm_embedding", count, 2 * h, 2 * h, 0.8),
            ops.ElementWise(f"{prefix}_pre_fc_norm_hidden", count, 2 * cfg.hc_count * h, 2 * cfg.hc_count * h, 0.8),
            ops.GEMM(f"{prefix}_fc_embedding_gemm", count, h, h, bf16),
            self._token_scaled(ops.GEMM(f"{prefix}_fc_hidden_gemm", count, h, h, bf16), cfg.hc_count, 1),
            *self._hc_sites(prefix, 2 * count, final_mixes=count, plain_reads=count),
            self._qsa(f"{prefix}_qsa", count, context, role=role),
            ops.CustomAllReduce(f"{prefix}_qsa_ar", count, h, tp),
        ]
        ffn = self._ffn_context_ops if context else self._ffn_generation_ops
        layer += [
            op
            for op in ffn(
                prefix,
                count,
                h,
                tp,
                self.config.moe_tp_size,
                self.config.moe_ep_size,
                self.config.attention_dp_size,
                self._dense_ffn_gemm_quant_mode,
                self._shared_expert_gemm_quant_mode,
                self._mtp_moe_quant,
                workload,
                cfg,
            )
            if not op._name.endswith("_ffn_norm")
        ]
        layer.append(ops.GEMM(f"{prefix}_logits_gemm", count, self._vocab_size // tp, h, bf16))
        return layer

    @staticmethod
    def _token_scaled(op, numerator: int, denominator: int):
        """Price ``op`` at ``numerator / denominator`` of the step's tokens."""
        return core.op_from_spec_json(
            json.dumps(
                {
                    "TokenScale": {
                        "op": json.loads(op._spec_json()),
                        "numerator": int(numerator),
                        "denominator": int(denominator),
                    }
                }
            )
        )

    def _mtp_generation_ops(self) -> list:
        """Per speculative round: one draft extend over the verified width, with
        its graph's framework kernels, and ``nextn - 1`` single-token draft
        decodes. The engine prices the generation phase at ``batch * (nextn + 1)``
        tokens; draft decodes and draft logits run at ``batch`` tokens."""
        nextn = int(self._nextn)
        width = nextn + 1
        draft = []
        for op in self._mtp_layer_ops("draft_mtp_extend", context=False, role="target", count=1):
            # Logits only for each request's last accepted token.
            draft.append(self._token_scaled(op, 1, width) if op._name.endswith("_logits_gemm") else op)
        # The graph's framework kernels and idle gaps (see _DRAFT_EXTEND_GLUE_KERNELS).
        glue = (
            _DRAFT_EXTEND_GLUE_KERNELS if nextn > 1 else _DRAFT_EXTEND_GLUE_KERNELS - _DRAFT_EXTEND_TOPK_CAPTURE_KERNELS
        )
        tp = self.config.tp_size
        draft.append(self._mtp_graph("draft_mtp_extend_glue", "draft_extend", tp, nextn, glue))
        if nextn > 1:
            decode = self._mtp_layer_ops("draft_mtp_decode", context=False, role="mtp_draft", count=nextn - 1)
            draft.extend(self._token_scaled(op, 1, width) for op in decode)
            kernels = _DRAFT_DECODE_GLUE_KERNELS * (nextn - 1)
            draft.append(self._mtp_graph("draft_mtp_decode_glue", "draft_decode", tp, nextn, kernels))
        return draft

    @staticmethod
    def _mtp_graph(name: str, graph: str, tp: int, nextn: int, fallback_kernels: int):
        """One replay of an MTP draft or target-verify graph's framework kernels and idle gaps."""
        return _native(
            "Qwen38MtpGraph", name=name, graph=graph, tp_size=tp, nextn=nextn, fallback_kernels=fallback_kernels
        )

    # ------------------------------------------------------------------
    # Graph construction (called from Qwen35Model.__init__)
    # ------------------------------------------------------------------

    def _build_context_ops(self) -> None:
        self._qwen38_setup()
        super()._build_context_ops()
        self.context_ops = self._qwen38_ops("context", self.context_ops)
        if self._nextn:
            # The draft extends over the prompt after the target prefill.
            self.context_ops.extend(self._mtp_layer_ops("draft_mtp_prefill", context=True, role="target", count=1))
            # With the breakable prefill CUDA graph (SGLang's CUDA default) this prefill
            # makes about 1,500-1,850 eager launches, so a short prefill is bound by the
            # host. The engine combines this floor with the GPU time of the ops above; it
            # must stay last. Its launch counts and host time per launch were measured
            # with MTP on, per prefill graph backend (Rust ``Qwen38PrefillHostOp``,
            # which also labels a backend priced from another backend's table).
            floor = _native(
                "Qwen38PrefillHost",
                name="context_host_launch",
                tp_size=self.config.tp_size,
                moe_ep_size=self.config.moe_ep_size,
                cuda_graph_backend_prefill=self.config.cuda_graph_backend_prefill,
            )
            self.context_ops.append(floor)

    def _build_generation_ops(self) -> None:
        self._qwen38_setup()
        super()._build_generation_ops()
        self.generation_ops = self._qwen38_ops("generation", self.generation_ops)
        if self._nextn:
            # The target-verify CUDA graph's framework kernels and idle gaps, once per
            # verify forward (nsys-measured per SKU and TP; no fallback kernels).
            tp = self.config.tp_size
            self.generation_ops.append(self._mtp_graph("generation_verify_graph", "verify", tp, int(self._nextn), 0))
            self.generation_ops.extend(self._mtp_generation_ops())
            self.generation_ops.extend(self._mtp_iteration_ops())

    def _gdn_verify_lane_inputs(self) -> dict | None:
        """The inputs the GDN verify lane resolves from, copied from this model's
        first GDN verify op (Rust ``GdnVerifyLaneInputs``): the iteration terms
        are measured per verify lane and state dtype."""

        def find(spec):
            if isinstance(spec, dict):
                gdn = spec.get("Gdn")
                if isinstance(gdn, dict) and gdn.get("phase") == "verify":
                    return gdn
                return next((hit for value in spec.values() if (hit := find(value)) is not None), None)
            if isinstance(spec, list):
                return next((hit for value in spec if (hit := find(value)) is not None), None)
            return None

        gdn = next((hit for op in self.generation_ops if (hit := find(json.loads(op._spec_json()))) is not None), None)
        if gdn is None:
            return None
        return {
            "mamba_ssm_dtype": gdn["mamba_ssm_dtype"],
            "linear_attention_decode_backend": gdn["linear_attention_backend"],
            "linear_attention_verify_backend": gdn["linear_attention_verify_backend"],
            "linear_attention_replayssm_spec": gdn["linear_attention_replayssm_spec"],
            "linear_attention_prefill_backend": gdn["linear_attention_prefill_backend"],
            "head_k_dim": gdn["head_k_dim"],
            "head_v_dim": gdn["head_v_dim"],
        }

    def _mtp_iteration_ops(self) -> list:
        """The decode iteration's GPU work between the forwards' DeviceTimer windows
        (the verify's sampling, the GDN state commit, other eager kernels) and its
        host idle, inside the FPM wall: once per iteration, serial with the three
        forwards. Their ``iteration_`` names put them in no forward pass. Measured
        per ``nextn``, system, TP/EP size, GDN verify lane and state dtype on SGLang
        0.5.23 (Rust ``Qwen38MtpIterationOp``); elsewhere they price 0 and are noted
        as not measured."""
        lane = self._gdn_verify_lane_inputs()
        return [
            _native(
                "Qwen38MtpIteration",
                name=f"iteration_{name}",
                part=part,
                tp_size=self.config.tp_size,
                moe_ep_size=self.config.moe_ep_size,
                nextn=int(self._nextn),
                gdn_verify_lane=lane,
            )
            for name, part in (
                ("verify_post_sampling", "sampling"),
                ("verify_post_state_commit", "state_commit"),
                ("verify_post_other", "other"),
                ("host_idle", "host_idle"),
            )
        ]

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def get_resident_weights_bytes(self) -> float:
        """Target weights, the MTP head (once) and the vision tower, which
        SGLang loads for text-only serving unless the checkpoint is
        language-model-only. The PLE table counts only when resident."""
        target = sum(op.get_weights() for op in self.context_ops if not op._name.startswith("draft_"))
        # The draft shares the target's embedding and LM head
        # (speculative/eagle_worker_v2.py, models/qwen3_5_mtp.py).
        shared = {"draft_mtp_prefill_embedding", "draft_mtp_prefill_logits_gemm"}
        mtp = sum(
            op.get_weights() for op in self.context_ops if op._name.startswith("draft_") and op._name not in shared
        )
        encoder = 0.0 if self.config.language_only else sum(op.get_weights() for op in self.encoder_ops)
        return float(target + mtp + encoder)

    @property
    def encoder_weights_resident(self) -> bool:
        """The language worker already holds the vision tower (see above),
        unless it serves the language model only."""
        return not self.config.language_only

    def ple_host_table_bytes(self) -> float:
        """Per-rank PLE table bytes outside device memory (pinned host or file)."""
        cfg: common.Qwen4ExpConfig = self.extra_params
        if self._ple_placement == "resident":
            return 0.0
        width = cfg.ple_embed_dim // ((cfg.ngram_size - 1) * cfg.heads_per_ngram)
        element = 1 if self._ple_dtype == "float8_e4m3fn" else 2
        tp = self.config.tp_size
        return float(
            sum(math.ceil(ple_table_rows(cfg, i) / tp) * width * element for i in range(len(cfg.ple_layer_ids)))
        )

    def _qsa_kv_bytes_per_token(self) -> float:
        """Full K/V plus the compressed indexer key of every QSA layer, plus the
        MTP layer's draft KV when speculation is on."""
        cfg: common.Qwen4ExpConfig = self.extra_params
        tp = self.config.tp_size
        layers = cfg.layer_types.count("full_attention") + (cfg.mtp_num_hidden_layers if self._nextn else 0)
        kv_heads = max(1, math.ceil(self._num_kv_heads / tp))
        full = 2 * kv_heads * self._head_size * self.config.kvcache_quant_mode.value.memory
        index_bytes = 1 if self._qsa_indexer_dtype == "fp8_e4m3" else 2
        compressed = cfg.indexer_kv_heads * cfg.indexer_head_dim * index_bytes / cfg.indexer_compress_ratio
        return layers * (full + compressed)

    def _qsa_state_bytes_per_request(self) -> float:
        """Pending BF16 indexer keys of the open compression group and their
        three-axis int64 RoPE positions (qsa_kv_pool.py)."""
        cfg: common.Qwen4ExpConfig = self.extra_params
        layers = cfg.layer_types.count("full_attention")
        return cfg.indexer_compress_ratio * (layers * cfg.indexer_kv_heads * cfg.indexer_head_dim * 2 + 3 * 8)

    def _ple_state_bytes_per_request(self) -> float:
        """PLE dilated short-conv state (BF16) and the n-gram context
        (ple_state_pool.py)."""
        cfg: common.Qwen4ExpConfig = self.extra_params
        state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
        conv = len(cfg.ple_layer_ids) * cfg.hc_count * self._hidden_size * state_len * 2
        return conv + (cfg.ngram_size - 1) * 8

    def get_kvcache_elements_per_token(self) -> int:
        return math.ceil(self._qsa_kv_bytes_per_token() / self.config.kvcache_quant_mode.value.memory)

    def _fixed_state_bytes_per_request(self) -> float:
        return (
            self._gdn_state_bytes_per_request()
            + self._ple_state_bytes_per_request()
            + self._qsa_state_bytes_per_request()
        )

    def get_kvcache_bytes_per_sequence(self, seq_len: int) -> float:
        return max(0, seq_len) * self._qsa_kv_bytes_per_token() + self._fixed_state_bytes_per_request()

    def get_kvcache_max_tokens(self, kv_budget_bytes: float) -> int:
        # One request's fixed state, the Qwen3.5 single-pool convention.
        per_token = self._qsa_kv_bytes_per_token()
        budget = kv_budget_bytes - self._fixed_state_bytes_per_request()
        if budget <= 0 or per_token <= 0:
            return 0
        return int(budget // per_token)

    def get_kvcache_batch_capacity(self, kv_budget_bytes: float, max_batch_size: int) -> int:
        """Tokens of SGLang's GPU KV pool with ``max_batch_size`` running requests.

        SGLang splits its static pool (the memory left after the weights) before it
        sizes the KV pool. The recurrent-state (Mamba) pool takes
        ``SGLANG_STATE_POOL_SHARE`` of it when ``--max-mamba-cache-size`` is unset.
        With speculation every running request also keeps one fixed state per
        verified token (``nextn + 1``). The rest holds the token KV, which includes
        the MTP layer's draft KV (``_qsa_kv_bytes_per_token``). An explicit
        ``--max-mamba-cache-size`` is not an input here: pass that pool as fixed
        ``kv_cache.capacity`` blocks.
        """
        per_token = self._qsa_kv_bytes_per_token()
        depth = int(self._nextn or 0)
        speculative = max_batch_size * (depth + 1) * self._fixed_state_bytes_per_request() if depth else 0.0
        budget = float(kv_budget_bytes) * (1.0 - SGLANG_STATE_POOL_SHARE) - speculative
        if max_batch_size <= 0 or budget <= 0 or per_token <= 0:
            return 0
        return int(budget // per_token)
