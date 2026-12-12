# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-Flash-Next (Qwen4-Exp): GDN + QSA hybrid MoE with PLE and gated residual.

Shares the Qwen3.5 GDN contract (``linear_*``) but differs in four structural
ways, each of which is priced explicitly below:

1. **QSA replaces GQA on full-attention layers.** Qwen Sparse Attention is a
   block-sparse GQA: a compressed indexer scores KV blocks of ``block_size``
   tokens and full attention runs over the top-``block_topk`` blocks. It is
   modeled with the MSA module op (``index_topk = block_topk * block_size``).
2. **Gated residual ("hyper connection").** Every attention and MLP block is
   preceded by a 4-way residual mixer: an RMS norm over the concatenated
   ``hc_count * hidden_size`` manifold, a low-rank down/up pair
   (``hidden*hc_count -> hc_lowrank -> hidden*hc_count``) and a tiny
   ``-> hc_count`` injection GEMM. These replace the usual
   ``input_layernorm``/``post_attention_layernorm`` weights, which the
   checkpoint does not contain. The manifold is **replicated**, not TP-sharded:
   both runtimes build these as replicated linears even though the rest of the
   decoder shards, so the full ``hc_count * hidden_size`` width is the per-rank
   cost.
3. **N-gram PLE.** One decoder layer carries a 20M-row x 2560-wide n-gram
   embedding table (51.2e9 parameters, 102.4 GB BF16) plus the eight modules
   that consume it: a merged ``kv_proj`` (``ple_embed_dim -> [hc_count *
   hidden_size, hidden_size]``), a depthwise ``conv1d`` over the manifold and
   the ``norm_key``/``norm_query``/``norm_conv`` group norms. Only the table is
   TP-sharded; the projections and norms are replicated like the mixers.
4. **MTP draft layer is QSA, not GDN.** The draft stack is
   ``mtp_num_hidden_layers`` (one in this checkpoint) full-attention (QSA) MoE
   layers with their own hyper-connection blocks and
   ``fc_embedding``/``fc_hidden`` projections, so the mixed decoder stack cannot
   be scaled by ``mtp_scale_factor`` without assigning the draft to the wrong op
   class (12 QSA layers would become 12.25 instead of 13). Additional ``nextn``
   steps reuse those resident layers.

Geometry is taken from the checkpoint, not inferred: GDN is 16 key / 48 value
heads at 128 dims (``in_proj_qkv`` 10240 = 2*16*128 + 48*128), QSA is 24 q / 2 kv
heads at 256 dims with a doubled ``q_proj`` (12288 = 2*24*256, sigmoid output
gate), and the indexer is 4 query / 1 KV head at 128 dims (``index_qk_proj``
640 = (4+1)*128).

Modeling caveats that gate accuracy qualification (see
``QWEN38_FLASH_NEXT_PROVENANCE.md`` next to this file):

* The MSA module op prices its own projections from a formula
  (Q, K+V, O, indexer-Q). Qwen4-Exp fuses two more halves into those
  projections: the sigmoid output gate that shares q_proj's weight, and the
  indexer K half of ``index_qk_proj``. The op carries their widths
  (``output_gate_dim`` / ``indexer_k_dim``) so the formula prices them inside
  the module that is measured, rather than as GEMMs outside it. That matters
  because SILICON/HYBRID return the whole module's measured latency: an
  outside GEMM would be charged twice once the QSA rows resolve.
* The MSA analytic path assumes an FP8 indexer. This checkpoint keeps the
  indexer in BF16 (it is listed in ``modules_to_not_convert``), so the analytic
  graph under-predicts index time; the measured QSA module rows are the anchor
  when the lookup resolves.
* Without ``msa_context_module_perf`` / ``msa_generation_module_perf`` rows at
  Qwen4-Exp shapes the op would otherwise fall back to a DSA cross-op transfer,
  which the MiniMax-M3 work measured 15-28x below silicon. The module op now
  enforces that: a non-M3 ``architecture`` with no rows raises the terminal
  empirical miss instead of borrowing (``operators/msa.rs``). No
  Qwen-geometry rows are published in ``ai-dynamo/aisim-data`` yet, so
  SILICON and HYBRID raise and SOL answers analytically. Serving accuracy
  (8-GPU serve vs replay) is not yet qualified.
* The n-gram table is priced as TP-sharded HBM residency, which is the
  ``EngramConfig.cpu_offload=False`` case. vLLM 0.31 defaults that flag to
  ``True``, keeping the table in pinned host memory and looking it up through
  UVA; leaving the default would make this inventory over-report GPU memory by
  the table's share. HBM residency is the only model AISim implements for
  n-gram tables, and the DeepSeek-V4.1 FPM identity pins the same flag
  explicitly (``sdk/fpm_identity.py`` raises unless it is ``False``), so the
  launch must pin it here too: ``--engram-config '{"cpu_offload": false}'`` on
  vLLM (``EngramConfig`` is only exposed as that grouped option) and
  ``--no-ple-offload-embedding`` on SGLang. Per rank the table is
  ``num_embeddings / etp_size``, where the ETP group is TP x DP only when
  ``EngramConfig.embedding_across_dp`` is on.
* Sharding is deliberately uneven and was read off the pinned runtime source
  rather than assumed. The n-gram table is a ``VocabParallelEmbedding`` (each
  rank holds ``vocab / tp`` rows), while the gated-residual projections, the
  PLE merged ``kv_proj``, its conv and its norms are replicated on every rank
  (``ReplicatedLinear`` / ``MergedColumnParallelLinear(disable_tp=True)`` in
  vLLM, plain ``nn.Linear`` in SGLang). Treating the replicated share as
  TP-sharded under-reports per-rank memory by ~1.2 GB and under-predicts the
  gated-residual and PLE compute by the TP factor.
* The FP8 release stores the table with a single per-tensor ``weight_scale``,
  while the model reports the model-wide GEMM mode (``fp8_block``). The
  embedding op is priced by bytes, and both modes are one byte per element, so
  this is a label mismatch with no cost effect.
"""

from __future__ import annotations

import aisim_core.sdk.operations as ops
from aisim_core.sdk import common
from aisim_core.sdk.models.base import BaseModel, register_model
from aisim_core.sdk.models.helpers import (
    _modelopt_key_excluded,
    modelopt_mixed_precision_targets,
    quant_exclude_patterns,
)
from aisim_core.sdk.models.qwen35 import Qwen35Model
from aisim_core.sdk.speculation.mtp import MTPScheme

# Substrings that identify a module family in the checkpoint's exclusion globs.
_HC_EXCLUSION_MARKER = "hyper_connection"
_PLE_EXCLUSION_MARKER = ".ple."
_MTP_FC_EXCLUSION_MARKERS = ("fc_embedding", "fc_hidden")
# The n-gram table follows the checkpoint dtype: only its shard-projection
# siblings are listed in ``modules_to_not_convert``.
_PLE_TABLE_QUANT_MARKER = "ngram_embedding"

# Prefix on every MTP draft op. ``BaseModel.get_resident_weights_bytes`` skips
# draft-prefixed ops in the phase inventory; this class adds them back through
# ``get_resident_weights_bytes`` because a QSA draft layer shares no weights
# with the GDN decoder.
_DRAFT_PREFIX = "draft_"


def _excluded_gemm_mode(raw_config: dict, markers: tuple[str, ...], default: common.GEMMQuantMode):
    """``default`` unless a checkpoint exclusion glob names one of ``markers``.

    Mirrors ``_qwen35_mixed_precision_gemm_modes`` for the module families Qwen4-Exp
    adds. A checkpoint that excludes a family keeps it in BF16 regardless of the
    model-wide mode, which is what both serving engines do.
    """
    patterns = (str(p).lower() for p in quant_exclude_patterns(raw_config))
    if any(marker in pattern for pattern in patterns for marker in markers):
        return common.GEMMQuantMode.bfloat16
    return default


@register_model("QWEN4EXP")
class Qwen4ExpModel(Qwen35Model):
    """Qwen3.8-Flash-Next decoder: GDN + QSA hybrid MoE with PLE and gated residual."""

    @classmethod
    def create(cls, model_info: dict, model_config, backend_name: str) -> BaseModel:
        return cls(
            model_info["model_path"],
            model_info["model_family"],
            model_info["architecture"],
            model_info["layers"],
            model_info["n"],
            model_info["n_kv"],
            model_info["d"],
            model_info["hidden_size"],
            model_info["inter_size"],
            model_info["vocab"],
            model_info["context"],
            model_config,
            model_info["extra_params"],
            raw_config=model_info["raw_config"],
            allow_checkpoint_split=not model_info["gemm_quant_mode_is_explicit"],
            allow_moe_checkpoint_split=not model_info.get("moe_quant_mode_is_explicit", False),
            backend_name=backend_name,
        )

    def __init__(
        self,
        *args,
        raw_config: dict | None = None,
        allow_checkpoint_split: bool = True,
        allow_moe_checkpoint_split: bool = True,
        backend_name: str,
    ) -> None:
        # Qwen35Model.__init__ builds the op graphs, so the raw config the extra
        # quant families resolve against must be reachable before ``super()``.
        # Nothing later in the chain resets it. The split permission is stored
        # alongside it: the parent resolves its own families before dispatching
        # to the overridden builders, which resolve the extra ones through
        # ``_extra_gemm_mode``.
        self._raw_config = raw_config or {}
        self._allow_checkpoint_split = allow_checkpoint_split
        self._allow_moe_checkpoint_split = allow_moe_checkpoint_split
        # Qwen35Model.__init__ validates the shared GDN contract, resolves the
        # SSM state dtype, the projection/shared-expert/FFN quant modes and the
        # vision tower, then dispatches to the overridden builders below.
        super().__init__(
            *args,
            raw_config=raw_config,
            allow_checkpoint_split=allow_checkpoint_split,
            backend_name=backend_name,
        )
        assert isinstance(self.extra_params, common.Qwen4ExpConfig), (
            "Qwen4ExpModel requires Qwen4ExpConfig extra_params"
        )

    # ------------------------------------------------------------------
    # Quantization: the module families Qwen4-Exp adds over Qwen3.5
    # ------------------------------------------------------------------

    def _extra_gemm_mode(self, markers: tuple[str, ...]) -> common.GEMMQuantMode:
        """Checkpoint-resolved GEMM mode for one added module family (cached).

        Resolution is deferred to first use because ``self.config`` only exists
        once ``BaseModel.__init__`` has run, while the op graphs are built later
        in the same constructor.

        ``allow_checkpoint_split`` gates the exclusion lookup exactly as
        ``_qwen35_mixed_precision_gemm_modes`` does for the families the parent
        owns: an explicit ``gemm_quant_mode`` is the caller's decision for every
        GEMM, so the checkpoint's ``modules_to_not_convert`` must not keep the
        hyper-connection, PLE or MTP FC families at BF16. The n-gram table is
        unaffected either way — it is not excluded, so it already resolves to
        the configured mode.
        """
        cache = self.__dict__.setdefault("_extra_mode_cache", {})
        if markers not in cache:
            cache[markers] = (
                _excluded_gemm_mode(self._raw_config, markers, self.config.gemm_quant_mode)
                if self._allow_checkpoint_split
                else self.config.gemm_quant_mode
            )
        return cache[markers]

    @property
    def _hc_gemm_quant_mode(self) -> common.GEMMQuantMode:
        return self._extra_gemm_mode((_HC_EXCLUSION_MARKER,))

    @property
    def _ple_gemm_quant_mode(self) -> common.GEMMQuantMode:
        return self._extra_gemm_mode((_PLE_EXCLUSION_MARKER,))

    @property
    def _mtp_fc_gemm_quant_mode(self) -> common.GEMMQuantMode:
        return self._extra_gemm_mode(_MTP_FC_EXCLUSION_MARKERS)

    @property
    def _ple_placement(self) -> str:
        """Resolved PLE n-gram table placement: ``resident`` or ``pinned``.

        Uses the config's explicit offload setting when present; otherwise
        defaults to ``pinned`` host memory on TensorRT-LLM (matching
        ``modeling_v2``'s default host table) and ``resident`` HBM on vLLM and
        SGLang.
        """
        cfg: common.Qwen4ExpConfig = self.extra_params
        if cfg.ple_placement is not None:
            return cfg.ple_placement
        return "pinned" if self._backend_name == "trtllm" else "resident"

    @property
    def _ple_table_gemm_quant_mode(self) -> common.GEMMQuantMode:
        """Dtype of the 51.2e9-parameter n-gram table.

        FP8 releases quantize the table: its shards are absent from
        ``modules_to_not_convert`` while ``ple.conv1d``/``key_proj``/``value_proj``
        are listed, and the FP8 repository stores it as F8_E4M3 (172 GB of FP8
        weights = 120.8 GB routed experts + 51.2 GB table). Pricing it BF16
        over-reports resident weights by 51 GB per model.

        ModelOpt MIXED_PRECISION checkpoints (such as the NVFP4 release) list
        ``ngram_embedding`` directly under ``quantized_layers`` with ``FP8``
        while leaving dense GEMMs in BF16.

        The same mode is the table's lookup width: a lookup reads only the rows
        it touches, so each token costs ``ple_embed_dim`` bytes here — 1 on FP8,
        2 on BF16.
        """
        if self._allow_checkpoint_split:
            targets = modelopt_mixed_precision_targets(self._raw_config)
            if targets:
                patterns = [str(p) for p in quant_exclude_patterns(self._raw_config)]
                for key, algo in targets.items():
                    if _PLE_TABLE_QUANT_MARKER in key.lower() and not _modelopt_key_excluded(key, patterns):
                        if algo == "fp8":
                            return common.GEMMQuantMode.fp8_static
                        if algo in ("fp8_block", "mxfp8"):
                            return common.GEMMQuantMode.fp8_block
                        if algo == "nvfp4":
                            return common.GEMMQuantMode.nvfp4
        return self._extra_gemm_mode((_PLE_TABLE_QUANT_MARKER,))

    @property
    def _mtp_moe_quant_mode(self) -> common.MoEQuantMode:
        """Routed-expert precision for the MTP draft layer.

        ModelOpt MIXED_PRECISION checkpoints can quantize the MTP experts at a
        different precision than the trunk (e.g. ``FP8_PB_WO``/``FP8_BLOCK_SCALES``
        on the NVFP4 checkpoint). Falls back to ``self.config.moe_quant_mode``
        when an explicit caller override is set or no distinct MTP expert entry
        is declared.
        """
        if self._allow_moe_checkpoint_split:
            patterns = [str(p) for p in quant_exclude_patterns(self._raw_config)]
            targets = modelopt_mixed_precision_targets(self._raw_config)
            if targets:
                for key, algo in targets.items():
                    lower = key.lower()
                    if lower.startswith("mtp.") and lower.endswith(".experts"):
                        if _modelopt_key_excluded(key, patterns):
                            return common.MoEQuantMode.bfloat16
                        if algo in ("fp8_block", "mxfp8"):
                            return common.MoEQuantMode.fp8_block
                        if algo == "fp8":
                            return common.MoEQuantMode.fp8
                        if algo == "nvfp4":
                            return common.MoEQuantMode.nvfp4
            if _modelopt_key_excluded("mtp.layers.0.mlp.experts", patterns):
                return common.MoEQuantMode.bfloat16
        return self.config.moe_quant_mode

    def _validate_qwen4exp_geometry(self) -> None:
        """Reject geometries the op graph cannot price, before any op is built."""
        cfg: common.Qwen4ExpConfig = self.extra_params
        if cfg.indexer_head_dim <= 0 or cfg.indexer_n_heads <= 0 or cfg.indexer_kv_heads <= 0:
            raise ValueError("Qwen3.8-Flash-Next QSA indexer geometry must be positive")
        if cfg.qsa_block_topk <= 0:
            raise ValueError(
                "Qwen3.8-Flash-Next QSA block_topk must be positive "
                f"(indexer_budget={cfg.indexer_budget}, compress_ratio={cfg.indexer_compress_ratio})"
            )
        if cfg.hc_count <= 1:
            raise ValueError("Qwen3.8-Flash-Next hyper-connection needs hc_count > 1")
        backend = getattr(self, "_backend_name", None)
        placement = (
            cfg.ple_placement if cfg.ple_placement is not None else ("pinned" if backend == "trtllm" else "resident")
        )
        if placement not in ("resident", "pinned"):
            raise ValueError(
                f"Qwen3.8-Flash-Next ple_placement only supports 'resident' or 'pinned'; got {placement!r}"
            )
        # The HC blocks are replicated, so ``hc_count * hidden`` is never divided
        # by TP (see ``_hc_block_ops``); there is no divisibility precondition.
        # An HBM-resident PLE table, however, is a ``VocabParallelEmbedding`` and IS sharded;
        # a pinned-host table lives in host RAM and does not require TP sharding.
        if cfg.ple_layer_ids:
            if placement == "resident" and cfg.ngram_vocab_size_base % self.config.tp_size != 0:
                raise ValueError(
                    f"ngram_vocab_size_base ({cfg.ngram_vocab_size_base}) must be divisible by "
                    f"tp_size ({self.config.tp_size}) for the PLE table shard"
                )
            if self.config.pp_size > 1:
                # The backend divides the whole resident inventory by ``pp_size``,
                # but PLE weights (the table when resident, plus GPU-resident
                # key_proj/value_proj GEMMs even when pinned) live on the owning
                # pipeline stage rather than dividing evenly across stages.
                raise ValueError(
                    "Qwen3.8-Flash-Next PLE residency is not pipeline-"
                    f"stage aware; pp_size ({self.config.pp_size}) above 1 is unsupported "
                    "while the checkpoint carries PLE layers"
                )

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def get_resident_weights_bytes(self) -> float:
        """Phase inventory, the QSA projection weights, and the MTP draft layers.

        The QSA draft stack shares no weights with the GDN decoder stack, so the
        context-op inventory cannot imply it. Draft ops are ``draft_``-prefixed
        and therefore excluded from the base sum; they are added back here at
        one physical draft layer's weight (``_mtp_physical_layers``), even though
        their op counts carry the per-decode draft step count.

        ``Op::MsaContext``/``Op::MsaGeneration`` report zero resident weight
        bytes, which is right for MiniMax-M3 (its module row is silicon-only) but
        leaves Qwen4-Exp with no attention weights in the inventory at all — the
        MSA module op is its only attention op. The projections are priced here
        from the same formula the op's own SOL memory uses, at the checkpoint's
        resolved projection precision.

        The n-gram table is priced by its op at the checkpoint dtype (FP8
        releases store it as F8_E4M3), so the base inventory already counts it
        once, correctly: ``_ple_ops`` passes ``_ple_table_gemm_quant_mode`` to
        the ``Embedding``.
        """
        draft = sum(
            op.get_weights()
            for op in self.generation_ops
            if op._name.startswith(_DRAFT_PREFIX) and not op._name.endswith("logits_gemm")
        )
        if draft:
            # ``_draft_ops`` repeats the stack once per draft *step*
            # (``nextn``), but the module holds only the checkpoint's physical
            # MTP layers and cycles through them per step. Resident bytes
            # follow the layers; only the per-step work follows the count.
            draft = draft * self._mtp_physical_layers() / max(1, int(self._nextn))
        qsa_projections = (
            self._qsa_cache_layers()
            * self._qsa_projection_elements_per_layer()
            * self._projection_gemm_quant_mode.value.memory
        )
        return float(super().get_resident_weights_bytes() + qsa_projections + draft)

    def get_additional_activation_bytes(self, num_tokens: int) -> float:
        if self._backend_name == "trtllm":
            # The hc_count BF16 hyper-connection residual streams.
            return float(num_tokens * self.extra_params.hc_count * self._hidden_size * 2)
        return super().get_additional_activation_bytes(num_tokens)

    def _mtp_physical_layers(self) -> int:
        """Physical MTP draft layers the checkpoint ships.

        ``nextn`` is the number of draft *steps* per decode, not a layer count:
        ``Qwen4ExpMultiTokenPredictor`` builds
        ``getattr(config, "mtp_num_hidden_layers", 1)`` layers and selects one
        per step with ``spec_step_idx % num_mtp_layers``
        (``vllm/models/qwen4_exp/nvidia/mtp.py`` @0.32.0). With the checkpoint's
        single draft layer every extra step reuses the same resident weights, so
        the step count scales the draft compute but not its footprint.
        """
        return max(1, int(self.extra_params.mtp_num_hidden_layers))

    def _qsa_cache_layers(self) -> int:
        """QSA layers that own a KV slot: the decoder's plus any MTP draft's.

        vLLM builds the draft stack as ``Qwen4ExpMTP`` with one
        ``Qwen4ExpDecoderLayer(layer_type="qwen_sparse_attention")`` per MTP
        layer and names them ``layers.{num_hidden_layers + idx}``
        (``vllm/models/qwen4_exp/nvidia/mtp.py`` @0.32.0). The offset only means
        something when the draft layers take their own slot in the same paged
        pool, and each one runs the full QSA attention with its own indexer, so
        their per-token K/V and index side buffers are additional layers, not
        shares of the decoder's.

        The count is the checkpoint's *physical* MTP layers
        (``mtp_num_hidden_layers``), not the draft step count: a step that
        reuses a layer appends to that layer's existing slot. Gated on the MTP
        scheme because scheme-based speculation rewrites ``_nextn`` to a verify
        width post-construction.
        """
        cfg: common.Qwen4ExpConfig = self.extra_params
        return cfg.layer_types.count("full_attention") + (
            self._mtp_physical_layers() if isinstance(self.spec_scheme, MTPScheme) else 0
        )

    def _qsa_projection_elements_per_layer(self) -> int:
        """Parameters of one QSA layer's projections, per TP/EP rank.

        ``Op::MsaContext``/``Op::MsaGeneration`` return zero resident weight
        bytes (``crates/core/src/perfmodel/operators/op.rs`` keeps MiniMax-M3's
        zero-width accounting, where the module row is silicon-only). Qwen4-Exp's
        only attention op *is* that module, so without this the resident
        inventory has no attention weights at all. The terms mirror the module's
        own SOL memory (``operators/msa.rs`` ``gemm_weight_elems``): Q, K+V, O,
        indexer Q, and the two slices Qwen4-Exp fuses into those projections —
        the sigmoid output gate that shares q_proj's weight and the indexer K
        half of ``index_qk_proj``.

        Sharding follows the runtime: q/k/v/o are Column/Row-parallel, while the
        indexer's ``index_qk_proj`` is a ``ReplicatedLinear``
        (``indexer_qsa.py``), so its width stays checkpoint-exact on every rank.
        Norm weights are not counted, matching the shared attention ops.
        """
        tp = self.config.tp_size
        local_heads = max(1, self._num_heads // tp)
        local_kv_heads = max(1, self._num_kv_heads // tp)
        cfg: common.Qwen4ExpConfig = self.extra_params
        index_width = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
        return self._hidden_size * (
            2 * local_heads * self._head_size  # q_proj, doubled by the output gate
            + 2 * local_kv_heads * self._head_size  # k_proj + v_proj
            + local_heads * self._head_size  # o_proj
            + index_width  # replicated indexer Q and the fused K half
        )

    def get_kvcache_elements_per_token(self) -> int:
        """Full-attention KV plus both indexer side buffers, in BF16-equivalent
        elements.

        QSA does not cache indexer queries or values. It keeps two key buffers,
        each ``index_kv_heads * index_head_dim`` per ``indexer_compress_ratio``
        tokens: the raw key ring (``qsa_key_state_buffer_pool``) and the
        compressed key cache (``qsa_compressed_k_buffer_pool``). The raw ring
        also stores three int64 MRoPE position axes per token, quoted here as
        their 12 BF16 words. The side buffers never follow the main pool's
        dtype, so the byte and capacity methods below re-price them at their
        real widths instead of multiplying every element by the pool dtype.

        This is SGLang's pool shape, where the raw ring is sized to the
        request's whole cached length (``qsa_compressed_capacity =
        ceil(state_size / ratio)``) and therefore scales per token. vLLM instead
        declares one fixed ring page per request; its collector's generation
        filter prices that shape separately, because the shared capacity
        estimator has no request count.
        """
        n_kv_per_tp = (self._num_kv_heads + self.config.tp_size - 1) // self.config.tp_size
        per_token = 2 * n_kv_per_tp * self._head_size
        return self._qsa_cache_layers() * per_token + self._qsa_side_elements_per_token()

    def _qsa_side_elements_per_token(self) -> int:
        """The index side buffers of one token, in BF16 elements (all layers)."""
        cfg: common.Qwen4ExpConfig = self.extra_params
        block_size = max(1, cfg.indexer_compress_ratio)
        keys = cfg.indexer_kv_heads * cfg.indexer_head_dim
        keys_per_token = (keys + block_size - 1) // block_size
        # Two key arrays (raw ring + compressed) and three int64 MRoPE axes,
        # which are 4 BF16 words each.
        return self._qsa_cache_layers() * (2 * keys_per_token + 12)

    def _qsa_side_bytes_per_token(self) -> float:
        """True bytes/token of the index side buffers (all layers).

        Both key arrays are BF16 whatever the main pool stores, and the MRoPE
        position tail is int64, so these bytes cannot be derived by multiplying
        the element count by the pool's element size.
        """
        cfg: common.Qwen4ExpConfig = self.extra_params
        block_size = max(1, cfg.indexer_compress_ratio)
        keys = cfg.indexer_kv_heads * cfg.indexer_head_dim
        keys_per_token = (keys + block_size - 1) // block_size
        return self._qsa_cache_layers() * (2 * keys_per_token * 2 + 3 * 8)

    def get_kvcache_bytes_per_sequence(self, seq_len: int) -> float:
        """Token-linear KV bytes, with the side buffers at their real widths."""
        seq_len = max(0, seq_len)
        pool_element_bytes = self.config.kvcache_quant_mode.value.memory
        correction = self._qsa_side_bytes_per_token() - pool_element_bytes * self._qsa_side_elements_per_token()
        return super().get_kvcache_bytes_per_sequence(seq_len) + seq_len * correction

    def get_kvcache_max_tokens(self, kv_budget_bytes: float) -> int:
        """Capacity inverse of :meth:`get_kvcache_bytes_per_sequence`."""
        pool_element_bytes = self.config.kvcache_quant_mode.value.memory
        main_elements = self.get_kvcache_elements_per_token() - self._qsa_side_elements_per_token()
        per_token = pool_element_bytes * main_elements + self._qsa_side_bytes_per_token()
        budget = kv_budget_bytes - self._gdn_state_bytes_per_request()
        if budget <= 0 or per_token <= 0:
            return 0
        return int(budget // per_token)

    # ------------------------------------------------------------------
    # Op builders shared by both phases
    # ------------------------------------------------------------------

    def _hc_block_ops(
        self, phase: str, prefix: str, count: float, cfg: common.Qwen4ExpConfig, *, with_inject: bool = True
    ) -> list:
        """One gated-residual ("hyper connection") block.

        Norm over the ``hc_count * hidden`` manifold, down to ``hc_lowrank``, back
        up, and a ``-> hc_count`` injection GEMV that weights the branches
        (omitted on stack-final mixers where ``with_inject=False``).

        Every width here is the full, unsharded one. Both runtimes build these as
        ``ReplicatedLinear``, and the down+inject pair as a
        ``MergedColumnParallelLinear`` with ``disable_tp=True``: the manifold
        state is replicated on every rank, so neither the activations nor the
        weights divide by TP. Dividing them would under-report both compute and
        resident memory.
        """
        hc_w = cfg.hc_count * self._hidden_size
        ops_list = [
            ops.ElementWise(f"{prefix}_hc_norm", count, 2 * hc_w, 2 * hc_w, 0.8),
            ops.GEMM(f"{prefix}_hc_down_gemm", count, cfg.hc_lowrank, hc_w, self._hc_gemm_quant_mode),
            ops.GEMM(
                f"{prefix}_hc_up_gemm",
                count,
                hc_w,
                cfg.hc_lowrank,
                self._hc_gemm_quant_mode,
                low_precision_input=True,
            ),
        ]
        if with_inject:
            # hc_count-wide output sits far below the collected GEMM n-grid.
            ops_list.append(
                ops.GEMM(
                    f"{prefix}_hc_inject_gemm",
                    count,
                    cfg.hc_count,
                    hc_w,
                    self._hc_gemm_quant_mode,
                    below_grid_sol=True,
                )
            )
        return ops_list

    def _qsa_ops(self, phase: str, prefix: str, count: float, cfg: common.Qwen4ExpConfig) -> list:
        """QSA block: the MSA module op, priced with the checkpoint's fused halves.

        The MSA module op prices Q, K+V, O, indexer-Q and — through
        ``output_gate_dim`` / ``indexer_k_dim`` — the two halves Qwen4-Exp fuses
        into those projections: the sigmoid output gate that shares q_proj's
        weight (``2 * heads * head_dim`` wide) and the indexer K half of the
        fused ``index_qk_proj`` (``indexer_kv_heads * indexer_head_dim``). Both
        stay inside the op because the module is what the collector measures:
        SILICON and HYBRID return the whole module's latency, so a separate
        GEMM outside it would be charged twice. See the module docstring.
        """
        tp = self.config.tp_size
        local_heads = max(1, self._num_heads // tp)
        local_kv_heads = max(1, self._num_kv_heads // tp)
        module_cls = ops.ContextMSAModule if phase == "context" else ops.GenerationMSAModule
        module = module_cls(
            f"{prefix}_attention",
            count,
            local_heads,
            local_kv_heads,
            self._hidden_size,
            self._head_size,
            self._head_size,
            cfg.indexer_n_heads,
            cfg.indexer_head_dim,
            cfg.qsa_block_topk * cfg.indexer_compress_ratio,
            cfg.indexer_compress_ratio,
            self.config.kvcache_quant_mode,
            self.config.fmha_quant_mode,
            self._projection_gemm_quant_mode,
            # QSA rows live under the checkpoint's own architecture in the msa
            # tables; the op must not read the M3 slice.
            architecture="Qwen4ExpForConditionalGeneration",
            # Fused projection halves the M3 formula has no slot for.
            output_gate_dim=local_heads * self._head_size,
            indexer_k_dim=cfg.indexer_kv_heads * cfg.indexer_head_dim,
        )
        return [
            # q/k RMSNorm plus the fused residual add.
            ops.ElementWise(f"{prefix}_norm", count, 2 * self._hidden_size, 2 * self._hidden_size, 0.8),
            module,
        ]

    def _ple_ops(self, phase: str, prefix: str, count: float, cfg: common.Qwen4ExpConfig) -> list:
        """n-gram PLE branch, mirroring the checkpoint's nine modules.

        Checked against the runtime rather than inferred: the table is gathered
        per n-gram head (16 heads x 160 dims = 2560), a single merged
        ``kv_proj`` maps that to ``[hc_count * hidden, hidden]`` = ``[10240,
        2560]``, and ``ple_gate`` consumes its ``key``/``value`` halves together
        with the residual hidden state under ``norm_key``/``norm_query``.
        ``conv1d`` is depthwise over the manifold (kernel 4, dilation
        ``ngram_size``) and ``norm_conv`` follows it.

        The checkpoint stores ``key_proj`` and ``value_proj`` as the two halves
        of that merged projection, so the pair is emitted as two GEMMs whose
        combined FLOPs are exact.

        Sharding is deliberately uneven, and both halves were read off the
        runtime source:

        * the table is ``VocabParallelEmbedding`` over the ETP group, so each
          rank holds ``vocab // tp`` rows (``etp_size`` is TP, and TP x DP only
          when ``EngramConfig.embedding_across_dp`` is on, which it is not by
          default); the checkpoint dtype of those rows is the op's
          ``quant_mode``, so residency and lookup both read it;
        * ``kv_proj``, the three grouped norms and ``conv1d`` are all replicated
          (``MergedColumnParallelLinear(disable_tp=True)`` and plain ``nn``
          modules), so their widths do not divide by TP.

        Placement caveat: vLLM's ``EngramConfig.cpu_offload`` defaults to
        ``True``, which keeps the table in pinned host memory and looks it up
        through UVA. The residency priced here (HBM, TP-sharded) is the
        ``cpu_offload=False`` case, which is what this project requires for the
        FPM execution identity; the collection launch must pin that flag. See
        ``QWEN38_FLASH_NEXT_PROVENANCE.md`` next to this file.
        """
        h = self._hidden_size
        hc_w = cfg.hc_count * h
        table_op = (
            ops.HostEmbedding(
                f"{prefix}_ngram_embedding",
                count,
                cfg.ngram_vocab_size_base,
                cfg.ple_embed_dim,
                quant_mode=self._ple_table_gemm_quant_mode,
            )
            if self._ple_placement == "pinned"
            else ops.Embedding(
                f"{prefix}_ngram_embedding",
                count,
                cfg.ngram_vocab_size_base // self.config.tp_size,
                cfg.ple_embed_dim,
                0.3,
                quant_mode=self._ple_table_gemm_quant_mode,
            )
        )
        return [
            table_op,
            # Merged kv_proj, first half: 2560 -> hc_count * hidden.
            ops.GEMM(f"{prefix}_key_proj_gemm", count, hc_w, cfg.ple_embed_dim, self._ple_gemm_quant_mode),
            # Merged kv_proj, second half: 2560 -> 2560.
            ops.GEMM(f"{prefix}_value_proj_gemm", count, h, cfg.ple_embed_dim, self._ple_gemm_quant_mode),
            ops.ElementWise(f"{prefix}_norm_key", count, 2 * hc_w, 2 * hc_w, 0.8),
            # The query side reuses the residual hidden state under the same
            # grouped norm, so its width is counted at the manifold width.
            ops.ElementWise(f"{prefix}_norm_query", count, 2 * hc_w, 2 * hc_w, 0.8),
            # Depthwise conv over the manifold: d_conv taps per element.
            ops.ElementWise(
                f"{prefix}_conv1d",
                count,
                cfg.ple_conv_kernel_size * hc_w,
                hc_w,
                0.8,
            ),
            ops.ElementWise(f"{prefix}_norm_conv", count, 2 * hc_w, 2 * hc_w, 0.8),
        ]

    def _trtllm_ffn_ops(
        self,
        prefix: str,
        count: float,
        h: int,
        moe_tp: int,
        moe_ep: int,
        attn_dp: int,
        shared_expert_gemm_q: common.GEMMQuantMode,
        moe_q: common.MoEQuantMode,
        workload_dist: str,
        cfg: common.Qwen4ExpConfig,
        *,
        is_context: bool,
        overlap_shared: bool,
    ) -> list:
        """TensorRT-LLM ``modeling_v2`` FFN block for Qwen4-Exp.

        Differs from vLLM/SGLang in three ways:
        - the shared expert is replicated (not TP-sharded) and runs on a side
          stream overlapped with routed MoE + its collective on trunk layers
          (serial on the MTP draft layer);
        - attention TP omits ``pre_dispatch`` because attention already emits
          its explicit ``CustomAllReduce``, avoiding double-counting;
        - hyper-connection ``hc_pre_moe`` replaces ``ffn_norm``.
        """
        if cfg.num_experts <= 0:
            tp = self.config.tp_size
            dense_q = self._dense_ffn_gemm_quant_mode
            return [
                ops.GEMM(f"{prefix}_gate_ffn1_gemm", count, 2 * self._inter_size // tp, h, dense_q),
                ops.ElementWise(f"{prefix}_act_gate", count, 2 * self._inter_size // tp, self._inter_size // tp, 0.8),
                ops.GEMM(
                    f"{prefix}_ffn2_gemm",
                    count,
                    h,
                    self._inter_size // tp,
                    dense_q,
                    low_precision_input=True,
                ),
                ops.CustomAllReduce(f"{prefix}_ffn_ar", count, h, tp),
            ]

        routed_ops: list = []
        if cfg.num_experts >= 128:
            routed_ops.append(
                ops.GEMM(f"{prefix}_router_gemm", count, cfg.num_experts, h, common.GEMMQuantMode.bfloat16)
            )
        if attn_dp > 1:
            routed_ops.append(
                ops.MoEDispatch(
                    f"{prefix}_moe_pre_dispatch",
                    count,
                    h,
                    cfg.topk,
                    cfg.num_experts,
                    moe_tp,
                    moe_ep,
                    attn_dp,
                    True,
                    quant_mode=moe_q,
                    sms=self.config.sms,
                    moe_backend=self.config.moe_backend,
                    is_context=is_context,
                    attn_ar_modeled=True,
                    backend=self._backend_name,
                )
            )
        routed_ops.append(
            ops.MoE(
                f"{prefix}_moe",
                count,
                h,
                cfg.moe_inter_size,
                cfg.topk,
                cfg.num_experts,
                moe_tp,
                moe_ep,
                moe_q,
                workload_dist,
                attn_dp,
                is_context=is_context,
                moe_backend=self.config.moe_backend,
                moe_kernel_source=self.config.moe_kernel_source,
                enable_eplb=False,
            )
        )
        routed_ops.append(
            ops.MoEDispatch(
                f"{prefix}_moe_post_dispatch",
                count,
                h,
                cfg.topk,
                cfg.num_experts,
                moe_tp,
                moe_ep,
                attn_dp,
                False,
                quant_mode=moe_q,
                sms=self.config.sms,
                moe_backend=self.config.moe_backend,
                is_context=is_context,
                attn_ar_modeled=True,
                backend=self._backend_name,
            )
        )
        shared_ops = (
            self._shared_expert_ops(prefix, count, h, 1, shared_expert_gemm_q, cfg)
            if cfg.shared_expert_inter_size > 0
            else []
        )
        ops_list: list = []
        if shared_ops and overlap_shared:
            ops_list.append(ops.OverlapOp(f"{prefix}_moe_overlap", group_a=routed_ops, group_b=shared_ops))
        else:
            ops_list.extend(routed_ops)
            ops_list.extend(shared_ops)
        if cfg.shared_expert_inter_size > 0:
            ops_list.append(self._shared_merge_op(prefix, count, h))
        return ops_list

    # ------------------------------------------------------------------
    # Context (prefill)
    # ------------------------------------------------------------------

    def _build_context_ops(self) -> None:
        self._validate_qwen4exp_geometry()
        cfg: common.Qwen4ExpConfig = self.extra_params
        h = self._hidden_size
        tp = self.config.tp_size
        pp = self.config.pp_size
        moe_tp = self.config.moe_tp_size
        moe_ep = self.config.moe_ep_size
        attn_dp = self.config.attention_dp_size
        attn_ar_folded = self._sglang_folds_attn_ar()
        projection_gemm_q = self._projection_gemm_quant_mode
        dense_ffn_gemm_q = self._dense_ffn_gemm_quant_mode
        shared_expert_gemm_q = self._shared_expert_gemm_quant_mode
        moe_q = self.config.moe_quant_mode
        workload_dist = (
            self.config.workload_distribution + "_1.2"
            if self.config.workload_distribution == "power_law"
            else self.config.workload_distribution
        )
        counts = self._count_layer_types()

        nk = cfg.linear_num_key_heads
        hk = cfg.linear_key_head_dim
        nv = cfg.linear_num_value_heads
        hv = cfg.linear_value_head_dim
        d_conv = cfg.linear_conv_kernel_dim

        gdn_nk_per_tp = nk // tp
        gdn_nv_per_tp = nv // tp

        self.context_ops = (
            [ops.Embedding("context_embedding", 1, self._vocab_size, h, 0.3)]
            if self._backend_name == "trtllm"
            else [
                ops.Embedding("context_embedding", 1, self._vocab_size // tp, h, 0.3),
                ops.CustomAllReduce("context_embedding_ar", 1, h, tp),
            ]
        )

        # --- linear_attention (GDN) layers ---
        if counts["linear"] > 0:
            c = counts["linear"]
            gdn_in_proj_out = (nk * hk + nk * hk + nv * hv + nv * hv) // tp
            gdn_ba_out = 2 * nv // tp
            gdn_out_proj_in = nv * hv // tp
            self.context_ops.extend(self._hc_block_ops("context", "context_gdn_attn", c, cfg))
            self.context_ops.extend(
                [
                    ops.ElementWise("context_gdn_norm", c, 2 * h, 2 * h, 0.8),
                    ops.GEMM("context_gdn_in_proj_gemm", c, gdn_in_proj_out, h, projection_gemm_q),
                    # 2*nv/tp drops below the collected GEMM n-grid at high TP.
                    ops.GEMM("context_gdn_in_proj_ba_gemm", c, gdn_ba_out, h, projection_gemm_q, below_grid_sol=True),
                    ops.GDNKernel(
                        "context_gdn_conv1d",
                        c,
                        "causal_conv1d_fn",
                        "context",
                        h,
                        gdn_nk_per_tp,
                        hk,
                        gdn_nv_per_tp,
                        hv,
                        d_conv,
                        mamba_ssm_dtype=self._mamba_ssm_dtype,
                    ),
                    ops.GDNKernel(
                        "context_gdn_scan",
                        c,
                        "chunk_gated_delta_rule",
                        "context",
                        h,
                        gdn_nk_per_tp,
                        hk,
                        gdn_nv_per_tp,
                        hv,
                        d_conv,
                        mamba_ssm_dtype=self._mamba_ssm_dtype,
                    ),
                    ops.GEMM(
                        "context_gdn_out_proj_gemm",
                        c,
                        h,
                        gdn_out_proj_in,
                        projection_gemm_q,
                        low_precision_input=True,
                    ),
                    *([] if attn_ar_folded else [ops.CustomAllReduce("context_gdn_ar", c, h, tp)]),
                ]
            )
            self.context_ops.extend(self._hc_block_ops("context", "context_gdn_mlp", c, cfg))
            self.context_ops.extend(
                self._trtllm_ffn_ops(
                    "context_gdn",
                    c,
                    h,
                    moe_tp,
                    moe_ep,
                    attn_dp,
                    shared_expert_gemm_q,
                    moe_q,
                    workload_dist,
                    cfg,
                    is_context=True,
                    overlap_shared=True,
                )
                if self._backend_name == "trtllm"
                else self._ffn_context_ops(
                    "context_gdn",
                    c,
                    h,
                    tp,
                    moe_tp,
                    moe_ep,
                    attn_dp,
                    dense_ffn_gemm_q,
                    shared_expert_gemm_q,
                    moe_q,
                    workload_dist,
                    cfg,
                )
            )

        # --- full_attention (QSA) layers ---
        if counts["full"] > 0:
            c = counts["full"]
            self.context_ops.extend(self._hc_block_ops("context", "context_qsa_attn", c, cfg))
            self.context_ops.extend(self._qsa_ops("context", "context_qsa", c, cfg))
            self.context_ops.extend(
                [
                    *([] if attn_ar_folded else [ops.CustomAllReduce("context_qsa_ar", c, h, tp)]),
                ]
            )
            self.context_ops.extend(self._hc_block_ops("context", "context_qsa_mlp", c, cfg))
            self.context_ops.extend(
                self._trtllm_ffn_ops(
                    "context_qsa",
                    c,
                    h,
                    moe_tp,
                    moe_ep,
                    attn_dp,
                    shared_expert_gemm_q,
                    moe_q,
                    workload_dist,
                    cfg,
                    is_context=True,
                    overlap_shared=True,
                )
                if self._backend_name == "trtllm"
                else self._ffn_context_ops(
                    "context_qsa",
                    c,
                    h,
                    tp,
                    moe_tp,
                    moe_ep,
                    attn_dp,
                    dense_ffn_gemm_q,
                    shared_expert_gemm_q,
                    moe_q,
                    workload_dist,
                    cfg,
                )
            )

        # --- n-gram PLE branches (1-based ple_layer_ids; decoder layers only) ---
        n_ple = len(cfg.ple_layer_indices)
        if n_ple:
            self.context_ops.extend(self._ple_ops("context", "context_ple", n_ple, cfg))

        if self._backend_name == "trtllm":
            self.context_ops.extend(self._hc_block_ops("context", "context_hc_final", 1, cfg, with_inject=False))

        self.context_ops.extend(
            [
                ops.GEMM("context_logits_gemm", 1, self._vocab_size // tp, h, common.GEMMQuantMode.bfloat16),
                *(
                    [
                        ops.NCCL(
                            "context_logits_ag",
                            1,
                            "all_gather",
                            self._vocab_size,
                            tp,
                            self.config.comm_quant_mode,
                        )
                    ]
                    if self._backend_name == "trtllm" and tp > 1
                    else []
                ),
                *(
                    self._trtllm_draft_ops("context", cfg, workload_dist, h, attn_dp)
                    if self._backend_name == "trtllm" and self._nextn > 0
                    else []
                ),
                ops.P2P("context_p2p", pp - 1, h, pp),
            ]
        )

    # ------------------------------------------------------------------
    # Generation (decode)
    # ------------------------------------------------------------------

    def _build_generation_ops(self) -> None:
        self._validate_qwen4exp_geometry()
        cfg: common.Qwen4ExpConfig = self.extra_params
        h = self._hidden_size
        tp = self.config.tp_size
        pp = self.config.pp_size
        moe_tp = self.config.moe_tp_size
        moe_ep = self.config.moe_ep_size
        attn_dp = self.config.attention_dp_size
        attn_ar_folded = self._sglang_folds_attn_ar()
        projection_gemm_q = self._projection_gemm_quant_mode
        dense_ffn_gemm_q = self._dense_ffn_gemm_quant_mode
        shared_expert_gemm_q = self._shared_expert_gemm_quant_mode
        moe_q = self.config.moe_quant_mode
        workload_dist = (
            self.config.workload_distribution + "_1.2"
            if self.config.workload_distribution == "power_law"
            else self.config.workload_distribution
        )
        counts = self._count_layer_types()

        nk = cfg.linear_num_key_heads
        hk = cfg.linear_key_head_dim
        nv = cfg.linear_num_value_heads
        hv = cfg.linear_value_head_dim
        d_conv = cfg.linear_conv_kernel_dim

        gdn_nk_per_tp = nk // tp
        gdn_nv_per_tp = nv // tp

        # The decoder stack is priced at its real layer counts; the MTP draft
        # layer is a separate group below (see the module docstring). Only the
        # per-iteration token I/O keeps the ``mtp_scale_factor`` convention.
        sf = self._mtp_scale_factor

        self.generation_ops = (
            [ops.Embedding("generation_embedding", 1, self._vocab_size, h, 0.3)]
            if self._backend_name == "trtllm"
            else [
                ops.Embedding("generation_embedding", 1 * sf, self._vocab_size // tp, h, 0.3),
                ops.CustomAllReduce("generation_embedding_ar", 1 * sf, h, tp),
            ]
        )

        # --- linear_attention (GDN) layers ---
        if counts["linear"] > 0:
            c = counts["linear"]
            gdn_in_proj_out = (nk * hk + nk * hk + nv * hv + nv * hv) // tp
            gdn_ba_out = 2 * nv // tp
            gdn_out_proj_in = nv * hv // tp
            self.generation_ops.extend(self._hc_block_ops("generation", "generation_gdn_attn", c, cfg))
            self.generation_ops.extend(
                [
                    ops.ElementWise("generation_gdn_norm", c, 2 * h, 2 * h, 0.8),
                    ops.GEMM("generation_gdn_in_proj_gemm", c, gdn_in_proj_out, h, projection_gemm_q),
                    ops.GEMM(
                        "generation_gdn_in_proj_ba_gemm", c, gdn_ba_out, h, projection_gemm_q, below_grid_sol=True
                    ),
                    ops.GDNKernel(
                        "generation_gdn_conv1d",
                        c,
                        "causal_conv1d_update",
                        "generation",
                        h,
                        gdn_nk_per_tp,
                        hk,
                        gdn_nv_per_tp,
                        hv,
                        d_conv,
                        mamba_ssm_dtype=self._mamba_ssm_dtype,
                    ),
                    ops.GDNKernel(
                        "generation_gdn_recurrence",
                        c,
                        "fused_sigmoid_gating_delta_rule_update",
                        "generation",
                        h,
                        gdn_nk_per_tp,
                        hk,
                        gdn_nv_per_tp,
                        hv,
                        d_conv,
                        mamba_ssm_dtype=self._mamba_ssm_dtype,
                    ),
                    ops.GEMM(
                        "generation_gdn_out_proj_gemm",
                        c,
                        h,
                        gdn_out_proj_in,
                        projection_gemm_q,
                        low_precision_input=True,
                    ),
                    *([] if attn_ar_folded else [ops.CustomAllReduce("generation_gdn_ar", c, h, tp)]),
                ]
            )
            self.generation_ops.extend(self._hc_block_ops("generation", "generation_gdn_mlp", c, cfg))
            self.generation_ops.extend(
                self._trtllm_ffn_ops(
                    "generation_gdn",
                    c,
                    h,
                    moe_tp,
                    moe_ep,
                    attn_dp,
                    shared_expert_gemm_q,
                    moe_q,
                    workload_dist,
                    cfg,
                    is_context=False,
                    overlap_shared=True,
                )
                if self._backend_name == "trtllm"
                else self._ffn_generation_ops(
                    "generation_gdn",
                    c,
                    h,
                    tp,
                    moe_tp,
                    moe_ep,
                    attn_dp,
                    dense_ffn_gemm_q,
                    shared_expert_gemm_q,
                    moe_q,
                    workload_dist,
                    cfg,
                )
            )

        # --- full_attention (QSA) layers ---
        if counts["full"] > 0:
            c = counts["full"]
            self.generation_ops.extend(self._hc_block_ops("generation", "generation_qsa_attn", c, cfg))
            self.generation_ops.extend(self._qsa_ops("generation", "generation_qsa", c, cfg))
            self.generation_ops.extend(
                [*([] if attn_ar_folded else [ops.CustomAllReduce("generation_qsa_ar", c, h, tp)])]
            )
            self.generation_ops.extend(self._hc_block_ops("generation", "generation_qsa_mlp", c, cfg))
            self.generation_ops.extend(
                self._trtllm_ffn_ops(
                    "generation_qsa",
                    c,
                    h,
                    moe_tp,
                    moe_ep,
                    attn_dp,
                    shared_expert_gemm_q,
                    moe_q,
                    workload_dist,
                    cfg,
                    is_context=False,
                    overlap_shared=True,
                )
                if self._backend_name == "trtllm"
                else self._ffn_generation_ops(
                    "generation_qsa",
                    c,
                    h,
                    tp,
                    moe_tp,
                    moe_ep,
                    attn_dp,
                    dense_ffn_gemm_q,
                    shared_expert_gemm_q,
                    moe_q,
                    workload_dist,
                    cfg,
                )
            )

        # --- n-gram PLE branches (draft stack carries none) ---
        n_ple = len(cfg.ple_layer_indices)
        if n_ple:
            self.generation_ops.extend(self._ple_ops("generation", "generation_ple", n_ple, cfg))

        if self._backend_name == "trtllm":
            self.generation_ops.extend(
                self._hc_block_ops("generation", "generation_hc_final", 1, cfg, with_inject=False)
            )

        # --- MTP draft stack: nextn steps x (QSA layer + MoE + 2 HC blocks + mixer) ---
        if self._nextn > 0:
            self.generation_ops.extend(
                self._trtllm_draft_ops("generation", cfg, workload_dist, h, attn_dp)
                if self._backend_name == "trtllm"
                else self._draft_ops(cfg, workload_dist, h, moe_tp, moe_ep, attn_dp)
            )

        head_sf = 1 if self._backend_name == "trtllm" else 1 * sf
        self.generation_ops.extend(
            [
                ops.GEMM("generation_logits_gemm", head_sf, self._vocab_size // tp, h, common.GEMMQuantMode.bfloat16),
                *(
                    [
                        ops.NCCL(
                            "generation_logits_ag",
                            1,
                            "all_gather",
                            self._vocab_size,
                            tp,
                            self.config.comm_quant_mode,
                        )
                    ]
                    if self._backend_name == "trtllm" and tp > 1
                    else []
                ),
                ops.P2P("generation_p2p", (pp - 1) * head_sf, h, pp),
            ]
        )

    def _trtllm_draft_pass_ops(
        self,
        phase: str,
        prefix: str,
        count: float,
        cfg: common.Qwen4ExpConfig,
        workload_dist: str,
        h: int,
        attn_dp: int,
    ) -> list:
        """One TRT-LLM ``modeling_v2`` MTP QSA + EP-MoE draft pass (serial shared expert)."""
        tp = self.config.tp_size
        mtp_ep = tp * attn_dp
        mtp_moe_q = self._mtp_moe_quant_mode
        # TRT-LLM modeling_v2 keeps fc_embedding and fc_hidden replicated [h, h]
        # on every rank (weights.py:1421-1432). fc_hidden runs across hc_count
        # streams (modeling.py:2545); scale rows via TokenScaleOp so weight
        # accounting stays at one [h, h] matrix.
        fc_hidden = ops.GEMM(f"{prefix}_fc_hidden_gemm", count, h, h, self._mtp_fc_gemm_quant_mode)
        fc_hidden._draft_token_width = (cfg.hc_count, 1)
        ops_list = [
            ops.GEMM(f"{prefix}_fc_embedding_gemm", count, h, h, self._mtp_fc_gemm_quant_mode),
            ops.ElementWise(
                f"{prefix}_pre_fc_norm_hidden",
                count,
                2 * cfg.hc_count * h,
                2 * cfg.hc_count * h,
                0.8,
            ),
            fc_hidden,
            ops.ElementWise(f"{prefix}_pre_fc_norm_embedding", count, 2 * h, 2 * h, 0.8),
        ]
        ops_list.extend(self._hc_block_ops(phase, f"{prefix}_attn", count, cfg))
        ops_list.extend(self._qsa_ops(phase, prefix, count, cfg))
        if tp > 1:
            ops_list.append(ops.CustomAllReduce(f"{prefix}_qsa_ar", count, h, tp))
        ops_list.extend(self._hc_block_ops(phase, f"{prefix}_mlp", count, cfg))
        ops_list.extend(
            self._trtllm_ffn_ops(
                prefix,
                count,
                h,
                1,
                mtp_ep,
                attn_dp,
                self._shared_expert_gemm_quant_mode,
                mtp_moe_q,
                workload_dist,
                cfg,
                is_context=(phase == "context"),
                overlap_shared=False,
            )
        )
        return ops_list

    def _trtllm_draft_ops(
        self,
        phase: str,
        cfg: common.Qwen4ExpConfig,
        workload_dist: str,
        h: int,
        attn_dp: int,
    ) -> list:
        """TRT-LLM MTP draft passes: pass 0 at verify width, passes 1..nextn at 1 token/req."""
        tp = self.config.tp_size
        ops_list = self._trtllm_draft_pass_ops(phase, f"{_DRAFT_PREFIX}0", 1.0, cfg, workload_dist, h, attn_dp)
        if phase == "generation" and self._nextn > 1:
            rest = self._trtllm_draft_pass_ops(
                phase,
                f"{_DRAFT_PREFIX}step",
                float(self._nextn - 1),
                cfg,
                workload_dist,
                h,
                attn_dp,
            )
            denom = int(self._nextn) + 1
            for op in rest:
                prev = getattr(op, "_draft_token_width", None)
                op._draft_token_width = (prev[0], prev[1] * denom) if prev is not None else (1, denom)
            ops_list.extend(rest)

        # MTPLayer.shared_head (modeling.py:6394-6409): stack-final mixer (no inject)
        # followed by shared lm_head (+ vocab all-gather under TP), at 1 token/req in decode.
        head_count = 1.0 if phase == "context" else float(self._nextn)
        head_ops: list = [
            *self._hc_block_ops(phase, f"{_DRAFT_PREFIX}fhc", head_count, cfg, with_inject=False),
            ops.GEMM(
                f"{_DRAFT_PREFIX}logits_gemm",
                head_count,
                self._vocab_size // tp,
                h,
                common.GEMMQuantMode.bfloat16,
            ),
        ]
        if tp > 1:
            head_ops.append(
                ops.NCCL(
                    f"{_DRAFT_PREFIX}logits_ag",
                    head_count,
                    "all_gather",
                    self._vocab_size,
                    tp,
                    self.config.comm_quant_mode,
                )
            )
        if phase == "generation":
            width = (1, int(self._nextn) + 1)
            for op in head_ops:
                op._draft_token_width = width
        ops_list.extend(head_ops)
        return ops_list

    def _draft_ops(
        self,
        cfg: common.Qwen4ExpConfig,
        workload_dist: str,
        h: int,
        moe_tp: int,
        moe_ep: int,
        attn_dp: int,
    ) -> list:
        """MTP draft stack priced at ``nextn`` draft steps.

        The draft layer is full-attention (from ``text_config.mtp.layer_types``),
        so pricing it by scaling the mixed GDN/QSA decoder would move 1/12 of the
        QSA work onto GDN. ``fc_embedding``/``fc_hidden`` project the draft token
        embedding and the final manifold state into the draft hidden width; the
        model-level ``hyper_connection_mixer`` appears once per draft stack.

        Every op here carries ``nextn`` as its repetition count: the module
        holds only ``mtp_num_hidden_layers`` physical layers and cycles through
        them per step (``spec_step_idx % num_mtp_layers``), so ``nextn`` steps
        mean ``nextn`` passes over one resident layer. That makes these counts
        right for the timed work and wrong for the footprint, which
        ``get_resident_weights_bytes`` divides back out.

        Each step drafts **one token per request**, while the generation walk
        widens every op to the ``nextn + 1`` verification batch. The draft ops
        therefore carry a query-width marker ``(1, nextn + 1)``: the engine
        narrows the lookup back to the request batch *before* pricing, which
        matters because batch curves are not linear (``nextn * f(1)`` is not
        ``f(nextn)`` for a fused kernel). Scheme-based drafts use the same
        channel (``speculation.materialize._fold_width``).

        Widths follow ``vllm/models/qwen4_exp/nvidia/mtp.py`` @v0.31.0:

        * both projections are ``ColumnParallelLinear(hidden, hidden,
          gather_output=True)``, so each rank owns ``hidden / tp`` output
          columns and the full ``hidden`` reduction width;
        * ``pre_fc_norm_hidden`` is ``GemmaRMSNorm(hidden * hc_count)`` on every
          rank — full width, no TP shard (mtp.py:229);
        * ``pre_fc_norm_embedding`` is ``GemmaRMSNorm(hidden)``.

        The ``gather_output=True`` all-gather the ``fc_*`` pair performs is not
        priced by any op; it is a constant per draft token and is left out
        rather than approximated.
        """
        c = float(self._nextn)
        tp = self.config.tp_size
        ops_list = [
            ops.GEMM(f"{_DRAFT_PREFIX}fc_embedding_gemm", c, h // tp, h, self._mtp_fc_gemm_quant_mode),
            ops.ElementWise(
                f"{_DRAFT_PREFIX}pre_fc_norm_hidden",
                c,
                2 * cfg.hc_count * h,
                2 * cfg.hc_count * h,
                0.8,
            ),
            ops.GEMM(f"{_DRAFT_PREFIX}fc_hidden_gemm", c, h // tp, h, self._mtp_fc_gemm_quant_mode),
            ops.ElementWise(f"{_DRAFT_PREFIX}pre_fc_norm_embedding", c, 2 * h, 2 * h, 0.8),
        ]
        # The draft stack's own residual mixer (weights live under ``mtp.``).
        ops_list.extend(self._hc_block_ops("generation", f"{_DRAFT_PREFIX}mixer", c, cfg))
        ops_list.extend(self._hc_block_ops("generation", f"{_DRAFT_PREFIX}attn", c, cfg))
        ops_list.extend(self._qsa_ops("generation", _DRAFT_PREFIX.rstrip("_"), c, cfg))
        ops_list.extend(self._hc_block_ops("generation", f"{_DRAFT_PREFIX}mlp", c, cfg))
        ops_list.extend(
            self._ffn_generation_ops(
                _DRAFT_PREFIX.rstrip("_"),
                c,
                h,
                tp,
                moe_tp,
                moe_ep,
                attn_dp,
                self._dense_ffn_gemm_quant_mode,
                self._shared_expert_gemm_quant_mode,
                self.config.moe_quant_mode,
                workload_dist,
                cfg,
            )
        )
        # One draft token per request per step: narrow the walk's
        # ``nextn + 1`` verification batch back out of the lookup. Set on the
        # top-level items so an overlap group is wrapped once, not per member.
        width = (1, int(self._nextn) + 1)
        for op in ops_list:
            op._draft_token_width = width
        return ops_list
