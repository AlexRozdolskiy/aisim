// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Includes changes adapted from:
// https://github.com/ai-dynamo/aiconfigurator/blob/6290c161a354da5250c391bd43372b2e9c6f4a51/aic-core/rust/aiconfigurator-core/src/operators/op.rs

//! `Op` enum: unified typed dispatch for every operator family.
//!
//! Mirrors Python's `model.context_ops` / `model.generation_ops` /
//! `model.encoder_ops` lists — each entry is one typed op carrying its
//! config-time parameters. Session code iterates the list and calls
//! `op.query(db, runtime)` exactly the way Python's `_run_context_phase` /
//! `_run_generation_phase` iterate `for op in model.context_ops:
//! op.query(database, **runtime_kwargs)`.
//!
//! Module-level ops with separate context/generation queries (MLA module,
//! DSA, DSV4) get one variant per phase so a single `query` method handles
//! dispatch.

use crate::operators::{Glm53AttentionOp, Glm53FfnOp, Glm53MhcOp, Glm53PrimitiveOp, Glm53RouterOp};
use serde::{Deserialize, Serialize};

use crate::common::error::AicError;
use crate::operators::{
    AfdCombineOp, AfdFCollectiveOp, AfdTransferOp, ContextAttentionOp, ContextMlaOp,
    CustomAllReduceOp, DsaModuleOp, Dsv4MegaMoeOp, Dsv4ModuleOp, Dsv41AttentionOp, Dsv41EngramOp,
    Dsv41LinearOp, Dsv41MhcOp, Dsv41StageOp, ElementwiseOp, EmbeddingOp, EncoderAttentionOp,
    FpmForwardOp, GdnOp, GemmOp, GenerationAttentionOp, GenerationMlaOp, KdaOp, Mamba2Op,
    MhcModuleOp, MlaBmmOp, MlaModuleOp, MoEDispatchOp, MoeAllToAllOp, MoeExpertComputeOp, MoeOp,
    MsaModuleOp, NcclOp, P2POp, PerformanceResult, Source, VisionEncoderOp, WideEpContextMlaOp,
    WideEpGenerationMlaOp,
};
use crate::perf_database::PerfDatabase;

/// The single [`RuntimeContext`] field an op's result depends on
/// ([`Op::memo_field`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemoField {
    NumTokens,
    BatchSize,
}

impl MemoField {
    pub(crate) fn of(self, ctx: &RuntimeContext) -> u32 {
        match self {
            Self::NumTokens => ctx.num_tokens,
            Self::BatchSize => ctx.batch_size,
        }
    }
}

/// Runtime context passed to every op's `query`.
///
/// Mirrors Python's `**kwargs` payload to `op.query(database, ...)`. Each
/// op variant extracts the fields it needs; non-applicable fields are
/// safely ignored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuntimeContext {
    /// Per-rank batch size for attention queries (context: prefill batch;
    /// generation: decode batch).
    pub batch_size: u32,
    /// Beam width (1 for static / agg / disagg; >1 for beam-search modes,
    /// which are not currently exercised by the engine-step path).
    pub beam_width: u32,
    /// Sequence length passed to attention queries. For context phase this
    /// is `effective_isl = isl - prefix`. For generation phase this is the
    /// current `isl + step + 1` decode position.
    pub s: u32,
    /// Prefix length already in KV cache (context phase only; 0 otherwise).
    pub prefix: u32,
    /// Total per-rank token count for compute-bound ops (GEMM, Embedding,
    /// Elementwise, MoE, MoE dispatch, comm). Python passes this as `x` to
    /// `op.query`. For context: `batch_size * effective_isl`. For
    /// generation: `batch_size * beam_width`.
    pub num_tokens: u32,
    /// Sequence-imbalance correction multiplier for context attention.
    pub seq_imbalance_correction_scale: f64,
    /// Sequence-imbalance correction multiplier for generation attention.
    pub gen_seq_imbalance_correction_scale: f64,
    /// Number of vision-encoder tokens per image (encoder phase only).
    pub num_image_tokens: u32,
    /// Generation only: the longest per-request KV length of the decode
    /// batch whose mean is `s`, in the convention of `s`. 0 when the
    /// per-request lengths are unknown, which every query without request
    /// detail passes; only an op that reads it (the Qwen3.8 QSA indexer
    /// term) changes with it.
    pub max_decode_kv: u32,
}
impl Default for RuntimeContext {
    fn default() -> Self {
        Self {
            batch_size: 1,
            beam_width: 1,
            s: 1,
            prefix: 0,
            num_tokens: 1,
            seq_imbalance_correction_scale: 1.0,
            gen_seq_imbalance_correction_scale: 1.0,
            num_image_tokens: 0,
            max_decode_kv: 0,
        }
    }
}

/// Typed operator. One variant per Python `operations` family.
///
/// Module-level ops with separate context/generation queries become
/// distinct variants so dispatch is unambiguous.
///
/// Serializes as the wire-format op for [`crate::perfmodel::engine::spec::EngineSpec`]
/// (re-exported there as `OpSpec`). All config-time fields are plain
/// serializable data, so the enum and its recursive `Overlap`/`Fallback`
/// children round-trip through bincode.
///
/// `Op::Vision` is part of the shared session path and derives serde with
/// the rest, but it is **never emitted into a compiled `EngineSpec`**:
/// `compile_engine` decomposes the vision encoder into its child
/// `Gemm`/`EncoderAttention`/`Elementwise` ops instead.
/// Production specs therefore never contain a `Vision` variant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Op {
    Gemm(GemmOp),
    Embedding(EmbeddingOp),
    Elementwise(ElementwiseOp),
    ContextAttention(ContextAttentionOp),
    GenerationAttention(GenerationAttentionOp),
    EncoderAttention(EncoderAttentionOp),
    ContextMla(ContextMlaOp),
    GenerationMla(GenerationMlaOp),
    MlaModuleContext(MlaModuleOp),
    MlaModuleGeneration(MlaModuleOp),
    MlaBmm(MlaBmmOp),
    Moe(MoeOp),
    MoeDispatch(MoEDispatchOp),
    CustomAllReduce(CustomAllReduceOp),
    Nccl(NcclOp),
    P2P(P2POp),
    Vision(VisionEncoderOp),
    DsaContext(DsaModuleOp),
    DsaGeneration(DsaModuleOp),
    /// MiniMax Sparse Attention (MSA) context module — no silicon data;
    /// answers only under HYBRID/EMPIRICAL via cross-op DSA util transfer.
    MsaContext(MsaModuleOp),
    /// MSA generation module (`s` = total KV length).
    MsaGeneration(MsaModuleOp),
    Dsv4Context(Dsv4ModuleOp),
    Dsv4Generation(Dsv4ModuleOp),
    Mhc(MhcModuleOp),
    Mamba2(Mamba2Op),
    Gdn(GdnOp),
    /// SGLang WideEP context MLA — replaces `ContextMlaOp` in the
    /// `WideEPDeepSeekModel` variant. SGLang-only perf data.
    WideEpContextMla(WideEpContextMlaOp),
    /// SGLang WideEP generation MLA — replaces `GenerationMlaOp` in the
    /// `WideEPDeepSeekModel` variant.
    WideEpGenerationMla(WideEpGenerationMlaOp),
    /// Two op groups that execute in parallel on different CUDA streams.
    /// Mirrors Python `aisim_core.sdk.operations.overlap.OverlapOp`:
    /// `latency = max(sum(group_a), sum(group_b))`.
    Overlap(OverlapOp),
    /// Try a primary op; on perf-DB miss, fall back to summing a list of
    /// granular ops. Mirrors Python
    /// `aisim_core.sdk.operations.overlap.FallbackOp`: supports the
    /// transitional state where some systems have module-level profiling
    /// data and others still ship per-kernel granular data.
    Fallback(FallbackOp),
    /// SGLang DeepSeek-V4 MegaMoE routed module (Python
    /// `DeepSeekV4MegaMoEModule`): one variant for both phases — the op's
    /// `is_context` field selects the phase inside the unified table.
    /// Measured-SILICON-only; see `operators/dsv4.rs::Dsv4MegaMoeOp`.
    ///
    /// APPENDED after `Fallback` on purpose: bincode enum indices are
    /// positional, so appending does not shift existing variants and
    /// `ENGINE_SPEC_SCHEMA_VERSION` stays unchanged. Do NOT insert new
    /// variants mid-enum.
    Dsv4MegaMoe(Dsv4MegaMoeOp),
    /// Kimi Delta Attention (KDA) kernel for Kimi-K3 linear_attention
    /// layers — Python `KDAKernel` (a `GDNKernel` subclass with a distinct
    /// `kda_perf` table, an fp32-state SOL byte model, a "verify" phase and
    /// a `draft_tokens` field). APPENDED at the end (see the bincode note on
    /// `Dsv4MegaMoe`); the new serialized variant bumped
    /// `ENGINE_SPEC_SCHEMA_VERSION` to 5 (renumbered to 6 at its merge).
    Kda(KdaOp),
    /// Whole-model forward pass (Python `forward_model="fpm"`): with the FPM
    /// rewrite each phase op list is exactly one of these, answering from the
    /// collected `fpm_forward_perf` cells instead of a granular composition.
    /// NOT related to the `crate::fpm` (ForwardPassPerfModel) module.
    /// APPENDED at the end (see the bincode note on `Dsv4MegaMoe`); claimed
    /// `ENGINE_SPEC_SCHEMA_VERSION` 5 concurrently with #1460/#1435 and was
    /// renumbered to 9 across the intervening wire-format landings.
    FpmForward(FpmForwardOp),
    /// Unified large-EP MoE all-to-all comm phase (Python
    /// `operations.moe_comm.MoEAllToAll`) — one variant serves every backend
    /// and every phase; the op's `phase` / `comm_backend` fields select the
    /// slice. Measured-SILICON-only; see `operators/moe_a2a.rs`.
    ///
    /// APPENDED after `FpmForward` — same positional-index rule as above.
    MoeAllToAll(MoeAllToAllOp),
    /// Unified large-EP MoE expert compute (Python
    /// `operations.moe_comm.MoEExpertCompute`) — one variant for both inference phases;
    /// the op's `inference_phase` field selects the slice.
    /// Measured-SILICON-only; see `operators/moe_expert_compute.rs`.
    MoeExpertCompute(MoeExpertComputeOp),
    /// Draft query width relative to the target verification width. The
    /// ratio changes query dimensions before lookup, never the result.
    /// Appended as part of the speculative-decoding schema-18 migration.
    TokenScale(TokenScaleOp),
    Dsv41Attention(Dsv41AttentionOp),
    Dsv41Mhc(Dsv41MhcOp),
    Dsv41Engram(Dsv41EngramOp),
    Dsv41Stage(Dsv41StageOp),
    Dsv41Linear(Dsv41LinearOp),
    // Append-only: GLM-5.3-Flash composites follow the DeepSeek V4.1 variants.
    Glm53Attention(Glm53AttentionOp),
    Glm53Mhc(Glm53MhcOp),
    Glm53Router(Glm53RouterOp),
    Glm53Ffn(Glm53FfnOp),
    Glm53Primitive(Glm53PrimitiveOp),
    MeasuredComposite(crate::operators::measured_composite::MeasuredCompositeOp),
    /// AFD cross-pool unidirectional P2P transfer (A->F or F->A) — port of
    /// Python `operations/afd_transfer.py::AFDTransfer` (A/F volume math +
    /// P2P twin; `comm_overhead_factor` scales latency only).
    /// APPENDED after `MeasuredComposite` — same positional-index rule as above;
    /// the four AFD variants bump `ENGINE_SPEC_SCHEMA_VERSION` 29 -> 30.
    AfdTransfer(AfdTransferOp),
    /// AFD F-node intra-node AllGather along the token dimension (Python
    /// `AFDFAllGather`). Shares `AfdFCollectiveOp` with ReduceScatter; the
    /// `operation` field carries the NCCL flavor.
    AfdFAllGather(AfdFCollectiveOp),
    /// AFD F-node intra-node ReduceScatter after F compute (Python
    /// `AFDFReduceScatter`).
    AfdFReduceScatter(AfdFCollectiveOp),
    /// AFD A-side cross-EP local HBM reduce-add (Python `AFDCombine`).
    AfdCombine(AfdCombineOp),
    /// Whole-decode exposed communication from a qualified Kimi graph trace.
    /// Tag 51 preserves existing v32 encodings. Older readers reject this new tag on decode.
    KimiK31FusedAllReduce(crate::operators::kimi_fused_allreduce::KimiK31FusedAllReduceOp),
    /// Whole-decode MoE compute from a qualified Kimi graph trace.
    /// Tag 52 preserves existing v32 encodings. Older v32 readers reject this new tag on decode.
    KimiK31FusedMoe(crate::operators::kimi_fused_moe::KimiK31FusedMoeOp),
    /// Qwen3.8-Flash-Next QSA full-attention layer (`self_attention` module,
    /// excluding the TP all-reduce). Appended; schema 34.
    Qwen38Qsa(crate::operators::qwen38::Qwen38QsaOp),
    /// Qwen3.8-Flash-Next PLE forward on gathered n-gram rows. Appended.
    Qwen38Ple(crate::operators::qwen38::Qwen38PleOp),
    /// Qwen3.8-Flash-Next gated hyper-connection call site. Appended.
    Qwen38Hc(crate::operators::qwen38::Qwen38HcOp),
    /// Qwen3.8-Flash-Next eager prefill host floor: the last context op; the
    /// context walker combines it with the other ops' time. Appended.
    Qwen38PrefillHost(crate::operators::qwen38::Qwen38PrefillHostOp),
    /// Qwen3.8-Flash-Next MTP draft graph's framework kernels and idle time
    /// (an nsys-measured per-SKU op constant). Appended.
    Qwen38MtpGraph(crate::operators::qwen38::Qwen38MtpGraphOp),
    /// One unit of work whose runtime implementation depends on the forward's
    /// token count: `at_most` up to `max_tokens` tokens, the sequential `above`
    /// ops past it. Appended in the unreleased schema 34.
    TokenSwitch(TokenSwitchOp),
    /// Qwen3.8-Flash-Next MTP decode iteration's GPU work between the phase
    /// timers and its host idle (measured per-SKU op constants). Appended in
    /// the unreleased schema 34.
    Qwen38MtpIteration(crate::operators::qwen38::Qwen38MtpIterationOp),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenScaleOp {
    pub op: Box<Op>,
    #[serde(deserialize_with = "positive_token_width")]
    pub numerator: u32,
    #[serde(deserialize_with = "positive_token_width")]
    pub denominator: u32,
}

fn positive_token_width<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    let width = u32::deserialize(d)?;
    if width == 0 {
        return Err(serde::de::Error::custom(
            "draft token widths must be positive",
        ));
    }
    Ok(width)
}

impl TokenScaleOp {
    pub fn scale_tokens(&self, value: u32) -> Result<u32, AicError> {
        if self.numerator == 0 || self.denominator == 0 {
            return Err(AicError::InvalidEngineConfig(
                "draft token widths must be positive".into(),
            ));
        }
        // Widen before multiplication so intermediate u32 overflow cannot
        // corrupt an otherwise representable query. Integer division keeps
        // the established floor convention on non-aligned ad-hoc queries.
        let scaled = u64::from(value) * u64::from(self.numerator) / u64::from(self.denominator);
        u32::try_from(scaled).map_err(|_| {
            AicError::InvalidEngineConfig("draft query token count exceeds u32".into())
        })
    }
}

/// One unit of work that the runtime executes differently by the forward's
/// token count (`RuntimeContext::num_tokens`): up to and including
/// `max_tokens` tokens it runs `at_most`; above that it runs the `above` ops
/// one after another. Example: SGLang fuses the Qwen3.5 GDN input projections
/// into one GEMM only up to 1024 rows.
///
/// Invariant: both branches hold the same resident weights (they are two
/// executions of one set of parameters), so [`Op::weight_bytes`] reads
/// `at_most` alone. [`Self::validate`] enforces it, and deserialization (JSON
/// and bincode) runs `validate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TokenSwitchFields")]
pub struct TokenSwitchOp {
    pub name: String,
    /// Largest token count that runs `at_most`.
    pub max_tokens: u32,
    pub at_most: Box<Op>,
    /// Ops summed in order above `max_tokens`.
    pub above: Vec<Op>,
}

/// The serialized [`TokenSwitchOp`] fields, in its order, before validation.
#[derive(Deserialize)]
struct TokenSwitchFields {
    name: String,
    max_tokens: u32,
    at_most: Box<Op>,
    above: Vec<Op>,
}

impl TryFrom<TokenSwitchFields> for TokenSwitchOp {
    type Error = AicError;

    fn try_from(fields: TokenSwitchFields) -> Result<Self, AicError> {
        let op = Self {
            name: fields.name,
            max_tokens: fields.max_tokens,
            at_most: fields.at_most,
            above: fields.above,
        };
        op.validate()?;
        Ok(op)
    }
}

/// Relative tolerance of the equal-weights check: rounding in the per-op
/// byte formulas, never a real difference in parameters.
const TOKEN_SWITCH_WEIGHT_RTOL: f64 = 1e-9;

impl TokenSwitchOp {
    /// Reject a zero `max_tokens`, an empty `above` and branches
    /// whose resident weights differ.
    pub fn validate(&self) -> Result<(), AicError> {
        if self.max_tokens == 0 {
            return Err(AicError::InvalidEngineConfig(
                "token switch max_tokens must be positive".into(),
            ));
        }
        if self.above.is_empty() {
            return Err(AicError::InvalidEngineConfig(
                "token switch needs at least one op above max_tokens".into(),
            ));
        }
        let at_most = self.at_most.weight_bytes();
        let above = self.above.iter().map(Op::weight_bytes).sum::<f64>();
        // Written so that a NaN on either side fails.
        let tolerance = TOKEN_SWITCH_WEIGHT_RTOL * at_most.abs().max(above.abs());
        if !((at_most - above).abs() <= tolerance) {
            return Err(AicError::InvalidEngineConfig(format!(
                "token switch {:?} branches must hold the same weights: at_most {at_most} B, \
                 above {above} B",
                self.name
            )));
        }
        Ok(())
    }

    /// Every op of both branches: `at_most`, then `above` in order.
    pub fn ops(&self) -> impl Iterator<Item = &Op> {
        std::iter::once(self.at_most.as_ref()).chain(&self.above)
    }
}

/// Inline-defined here (rather than a sibling module under `operators/`)
/// because the variants of an overlap group are themselves `Op` values —
/// the definition is cyclic with `Op` and the implementation is small.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverlapOp {
    pub name: String,
    pub group_a: Vec<Op>,
    pub group_b: Vec<Op>,
}

impl OverlapOp {
    pub fn new(name: impl Into<String>, group_a: Vec<Op>, group_b: Vec<Op>) -> Self {
        Self {
            name: name.into(),
            group_a,
            group_b,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FallbackOp {
    pub name: String,
    /// Try this first. On `AicError::PerfDatabase`-class failure (missing
    /// file / missing data point), the fallback chain is used instead.
    pub primary: Box<Op>,
    pub fallback: Vec<Op>,
}

impl FallbackOp {
    pub fn new(name: impl Into<String>, primary: Op, fallback: Vec<Op>) -> Self {
        Self {
            name: name.into(),
            primary: Box::new(primary),
            fallback,
        }
    }
}

impl Op {
    /// Constant per-op weight bytes (PR-6): the engine-side replacement for
    /// Python's `Operation.get_weights` math. Structural, not data-driven —
    /// computed from op fields alone, never from perf tables. Ops with no
    /// resident weights (attention/MLA kernels — their weights live on the
    /// adjacent GEMMs — comm ops, dispatch, elementwise, MSA, the mamba
    /// KERNEL ops) are 0.0, exactly like their Python `_weights = 0.0`.
    /// `FpmForward` carries its snapshot verbatim (Python returns
    /// `_weight_bytes` WITHOUT the scale_factor multiply); every non-zero
    /// family multiplies its own scale_factor inside its `weight_bytes`.
    pub fn weight_bytes(&self) -> f64 {
        self.weight_bytes_with_coverage().0
    }

    // A trace-only MoE op needs its component branch to account for resident
    // weights. Keep the known bytes and whether they cover the entire subtree.
    fn weight_bytes_with_coverage(&self) -> (f64, bool) {
        fn sum(ops: &[Op]) -> (f64, bool) {
            ops.iter()
                .map(Op::weight_bytes_with_coverage)
                .fold((0.0, true), |(total, complete), (bytes, covered)| {
                    (total + bytes, complete && covered)
                })
        }

        let bytes = match self {
            Op::Dsv41Attention(o) => o.weight_bytes(),
            Op::Dsv41Mhc(o) => o.weight_bytes(),
            Op::Dsv41Engram(o) => o.weight_bytes(),
            Op::Dsv41Stage(o) => o.weight_bytes(),
            Op::Dsv41Linear(o) => o.weight_bytes(),
            Op::Glm53Attention(o) => o.weight_bytes(),
            Op::Glm53Mhc(o) => o.weight_bytes(),
            Op::Qwen38Qsa(o) => o.weight_bytes(),
            Op::Qwen38Ple(o) => o.weight_bytes(),
            Op::Qwen38Hc(o) => o.weight_bytes(),
            Op::Qwen38PrefillHost(_) => 0.0,
            Op::Qwen38MtpGraph(_) => 0.0,
            Op::Qwen38MtpIteration(_) => 0.0,
            Op::Glm53Router(o) => o.weight_bytes(),
            Op::Glm53Ffn(o) => o.weight_bytes(),
            Op::MeasuredComposite(o) => o.weight_bytes,
            Op::KimiK31FusedAllReduce(_) => 0.0,
            Op::KimiK31FusedMoe(_) => return (0.0, false),
            Op::Glm53Primitive(o) => o.weight_bytes(),
            Op::TokenScale(o) => return o.op.weight_bytes_with_coverage(),
            // Both branches hold the same weights (`TokenSwitchOp` invariant).
            Op::TokenSwitch(o) => return o.at_most.weight_bytes_with_coverage(),
            Op::Gemm(o) => o.weights_bytes(),
            Op::Embedding(o) => o.weights_bytes(),
            Op::Moe(o) => o.weight_bytes(),
            Op::MoeExpertCompute(o) => o.weight_bytes(),
            Op::Dsv4MegaMoe(o) => o.weight_bytes(),
            Op::Mhc(o) => o.weight_bytes(),
            Op::DsaContext(o) | Op::DsaGeneration(o) => o.weight_bytes(),
            Op::Dsv4Context(o) | Op::Dsv4Generation(o) => o.weight_bytes(),
            Op::FpmForward(o) => o.weight_bytes,
            Op::Fallback(o) => {
                let (primary, complete) = o.primary.weight_bytes_with_coverage();
                if (complete && primary > 0.0) || (!complete && o.fallback.is_empty()) {
                    return (primary, complete);
                }
                return sum(&o.fallback);
            }
            // Both overlap groups own resident weights, even when their work overlaps.
            Op::Overlap(o) => {
                let (a, complete_a) = sum(&o.group_a);
                let (b, complete_b) = sum(&o.group_b);
                return (a + b, complete_a && complete_b);
            }
            Op::Elementwise(_)
            | Op::ContextAttention(_)
            | Op::GenerationAttention(_)
            | Op::EncoderAttention(_)
            | Op::ContextMla(_)
            | Op::GenerationMla(_)
            | Op::MlaModuleContext(_)
            | Op::MlaModuleGeneration(_)
            | Op::MlaBmm(_)
            | Op::MoeDispatch(_)
            | Op::CustomAllReduce(_)
            | Op::Nccl(_)
            | Op::P2P(_)
            | Op::Vision(_)
            | Op::MsaContext(_)
            | Op::MsaGeneration(_)
            | Op::Mamba2(_)
            | Op::Gdn(_)
            | Op::Kda(_)
            | Op::WideEpContextMla(_)
            | Op::WideEpGenerationMla(_)
            // Python AFD comm ops carry `_weights = 0.0` (orchestration ops
            // with no resident weights).
            | Op::AfdTransfer(_)
            | Op::AfdFAllGather(_)
            | Op::AfdFReduceScatter(_)
            | Op::AfdCombine(_)
            | Op::MoeAllToAll(_) => 0.0,
        };
        (bytes, true)
    }

    /// Peel shape-preserving wrappers around a single primary.
    pub(super) fn without_identity_wrappers(&self) -> &Op {
        let mut op = self;
        loop {
            op = match op {
                Op::TokenScale(scale)
                    if scale.numerator != 0 && scale.numerator == scale.denominator =>
                {
                    &scale.op
                }
                Op::Overlap(group) => match (group.group_a.as_slice(), group.group_b.as_slice()) {
                    ([only], []) | ([], [only]) => only,
                    _ => return op,
                },
                _ => return op,
            };
        }
    }

    pub(crate) fn child_groups(&self) -> [&[Op]; 2] {
        match self {
            Op::Fallback(o) => [std::slice::from_ref(o.primary.as_ref()), &o.fallback],
            Op::Overlap(o) => [&o.group_a, &o.group_b],
            Op::TokenScale(o) => [std::slice::from_ref(o.op.as_ref()), &[]],
            Op::TokenSwitch(o) => [std::slice::from_ref(o.at_most.as_ref()), &o.above],
            Op::Dsv41Stage(o) => [&o.children, &[]],
            Op::FpmForward(o) => [&o.sol_ops, &[]],
            Op::Glm53Attention(o) => [&o.measured, &[]],
            Op::Glm53Ffn(o) => [&o.children, &o.measured],
            Op::Glm53Primitive(o) => [&o.children, &o.measured],
            _ => [&[], &[]],
        }
    }

    /// Stable op name (Python `op._name`). Used by session code to filter
    /// (e.g. context-attention exclusion in mix-step composition) and for
    /// debugging.
    pub fn name(&self) -> &str {
        match self {
            Op::Dsv41Attention(o) => &o.name,
            Op::Dsv41Mhc(o) => &o.name,
            Op::Dsv41Engram(o) => &o.name,
            Op::Dsv41Stage(o) => &o.name,
            Op::Dsv41Linear(o) => &o.name,
            Op::Glm53Attention(o) => &o.name,
            Op::Glm53Mhc(o) => &o.name,
            Op::Qwen38Qsa(o) => &o.name,
            Op::Qwen38Ple(o) => &o.name,
            Op::Qwen38Hc(o) => &o.name,
            Op::Qwen38PrefillHost(o) => &o.name,
            Op::Qwen38MtpGraph(o) => &o.name,
            Op::Qwen38MtpIteration(o) => &o.name,
            Op::Glm53Router(o) => &o.name,
            Op::Glm53Ffn(o) => &o.name,
            Op::MeasuredComposite(o) => &o.name,
            Op::KimiK31FusedAllReduce(o) => &o.name,
            Op::KimiK31FusedMoe(o) => &o.name,
            Op::Glm53Primitive(o) => &o.name,
            Op::TokenScale(o) => o.op.name(),
            Op::TokenSwitch(o) => &o.name,
            Op::Gemm(o) => &o.name,
            Op::Embedding(o) => &o.name,
            Op::Elementwise(o) => &o.name,
            Op::ContextAttention(o) => &o.name,
            Op::GenerationAttention(o) => &o.name,
            Op::EncoderAttention(o) => &o.name,
            Op::ContextMla(o) => &o.name,
            Op::GenerationMla(o) => &o.name,
            Op::MlaModuleContext(o) => &o.name,
            Op::MlaModuleGeneration(o) => &o.name,
            Op::MlaBmm(o) => &o.name,
            Op::Moe(o) => &o.name,
            Op::MoeDispatch(o) => &o.name,
            Op::CustomAllReduce(o) => &o.name,
            Op::Nccl(o) => &o.name,
            Op::P2P(o) => &o.name,
            Op::Vision(o) => &o.name,
            Op::DsaContext(o) => &o.name,
            Op::DsaGeneration(o) => &o.name,
            Op::MsaContext(o) => &o.name,
            Op::MsaGeneration(o) => &o.name,
            Op::Dsv4Context(o) => &o.name,
            Op::Dsv4Generation(o) => &o.name,
            Op::Mhc(o) => &o.name,
            Op::Mamba2(o) => &o.name,
            Op::Gdn(o) => &o.name,
            Op::WideEpContextMla(o) => &o.name,
            Op::WideEpGenerationMla(o) => &o.name,
            Op::FpmForward(o) => &o.name,
            Op::Overlap(o) => &o.name,
            Op::Fallback(o) => &o.name,
            Op::Dsv4MegaMoe(o) => &o.name,
            Op::Kda(o) => &o.name,
            Op::MoeAllToAll(o) => &o.name,
            Op::MoeExpertCompute(o) => &o.name,
            Op::AfdTransfer(o) => &o.name,
            Op::AfdFAllGather(o) => &o.name,
            Op::AfdFReduceScatter(o) => &o.name,
            Op::AfdCombine(o) => &o.name,
        }
    }

    /// Rename the op (Python's post-construction `op._name = ...` rewiring:
    /// hybrid layer-type prefixes rename block ops after the shared builder
    /// returns them). Every variant carries `name`.
    pub fn set_name(&mut self, name: String) {
        match self {
            Op::Dsv41Attention(o) => o.name = name,
            Op::Dsv41Mhc(o) => o.name = name,
            Op::Dsv41Engram(o) => o.name = name,
            Op::Dsv41Stage(o) => o.name = name,
            Op::Dsv41Linear(o) => o.name = name,
            Op::Glm53Attention(o) => o.name = name,
            Op::Glm53Mhc(o) => o.name = name,
            Op::Qwen38Qsa(o) => o.name = name,
            Op::Qwen38Ple(o) => o.name = name,
            Op::Qwen38Hc(o) => o.name = name,
            Op::Qwen38PrefillHost(o) => o.name = name,
            Op::Qwen38MtpGraph(o) => o.name = name,
            Op::Qwen38MtpIteration(o) => o.name = name,
            Op::Glm53Router(o) => o.name = name,
            Op::Glm53Ffn(o) => o.name = name,
            Op::MeasuredComposite(o) => o.name = name,
            Op::KimiK31FusedAllReduce(o) => o.name = name,
            Op::KimiK31FusedMoe(o) => o.name = name,
            Op::Glm53Primitive(o) => o.name = name,
            Op::TokenScale(o) => o.op.set_name(name),
            Op::TokenSwitch(o) => o.name = name,
            Op::Gemm(o) => o.name = name,
            Op::Embedding(o) => o.name = name,
            Op::Elementwise(o) => o.name = name,
            Op::ContextAttention(o) => o.name = name,
            Op::GenerationAttention(o) => o.name = name,
            Op::EncoderAttention(o) => o.name = name,
            Op::ContextMla(o) => o.name = name,
            Op::GenerationMla(o) => o.name = name,
            Op::MlaModuleContext(o) => o.name = name,
            Op::MlaModuleGeneration(o) => o.name = name,
            Op::MlaBmm(o) => o.name = name,
            Op::Moe(o) => o.name = name,
            Op::MoeDispatch(o) => o.name = name,
            Op::CustomAllReduce(o) => o.name = name,
            Op::Nccl(o) => o.name = name,
            Op::P2P(o) => o.name = name,
            Op::Vision(o) => o.name = name,
            Op::DsaContext(o) => o.name = name,
            Op::DsaGeneration(o) => o.name = name,
            Op::MsaContext(o) => o.name = name,
            Op::MsaGeneration(o) => o.name = name,
            Op::Dsv4Context(o) => o.name = name,
            Op::Dsv4Generation(o) => o.name = name,
            Op::Mhc(o) => o.name = name,
            Op::Mamba2(o) => o.name = name,
            Op::Gdn(o) => o.name = name,
            Op::WideEpContextMla(o) => o.name = name,
            Op::WideEpGenerationMla(o) => o.name = name,
            Op::FpmForward(o) => o.name = name,
            Op::Overlap(o) => o.name = name,
            Op::Fallback(o) => o.name = name,
            Op::Dsv4MegaMoe(o) => o.name = name,
            Op::Kda(o) => o.name = name,
            Op::MoeAllToAll(o) => o.name = name,
            Op::MoeExpertCompute(o) => o.name = name,
            Op::AfdTransfer(o) => o.name = name,
            Op::AfdFAllGather(o) => o.name = name,
            Op::AfdFReduceScatter(o) => o.name = name,
            Op::AfdCombine(o) => o.name = name,
        }
    }

    /// Uniform repetition-count mutator for draft forwards.
    pub fn set_scale_factor(&mut self, scale_factor: f64) {
        match self {
            Op::TokenScale(o) => o.op.set_scale_factor(scale_factor),
            // Each branch repeats the same work.
            Op::TokenSwitch(o) => {
                o.at_most.set_scale_factor(scale_factor);
                for op in &mut o.above {
                    op.set_scale_factor(scale_factor);
                }
            }
            Op::MeasuredComposite(o) => o.scale_factor = scale_factor,
            Op::KimiK31FusedAllReduce(o) => o.scale_factor = scale_factor,
            Op::KimiK31FusedMoe(o) => o.scale_factor = scale_factor,
            Op::Gemm(o) => o.scale_factor = scale_factor,
            Op::Embedding(o) => o.scale_factor = scale_factor,
            Op::Elementwise(o) => o.scale_factor = scale_factor,
            Op::ContextAttention(o) => o.scale_factor = scale_factor,
            Op::GenerationAttention(o) => o.scale_factor = scale_factor,
            Op::EncoderAttention(o) => o.scale_factor = scale_factor,
            Op::ContextMla(o) => o.scale_factor = scale_factor,
            Op::GenerationMla(o) => o.scale_factor = scale_factor,
            Op::MlaModuleContext(o) => o.scale_factor = scale_factor,
            Op::MlaModuleGeneration(o) => o.scale_factor = scale_factor,
            Op::MlaBmm(o) => o.scale_factor = scale_factor,
            Op::Moe(o) => o.scale_factor = scale_factor,
            Op::MoeDispatch(o) => o.scale_factor = scale_factor,
            Op::CustomAllReduce(o) => o.scale_factor = scale_factor,
            Op::Nccl(o) => o.scale_factor = scale_factor,
            Op::P2P(o) => o.scale_factor = scale_factor,
            Op::Vision(o) => o.scale_factor = scale_factor,
            Op::DsaContext(o) => o.scale_factor = scale_factor,
            Op::DsaGeneration(o) => o.scale_factor = scale_factor,
            Op::MsaContext(o) => o.scale_factor = scale_factor,
            Op::MsaGeneration(o) => o.scale_factor = scale_factor,
            Op::Dsv4Context(o) => o.scale_factor = scale_factor,
            Op::Dsv4Generation(o) => o.scale_factor = scale_factor,
            Op::Mhc(o) => o.scale_factor = scale_factor,
            Op::Mamba2(o) => o.scale_factor = scale_factor,
            Op::Gdn(o) => o.scale_factor = scale_factor,
            Op::WideEpContextMla(o) => o.scale_factor = scale_factor,
            Op::WideEpGenerationMla(o) => o.scale_factor = scale_factor,
            Op::FpmForward(_) => {} // no scale_factor on this family (composite/whole-model)
            Op::Overlap(_) => {}    // no scale_factor on this family (composite/whole-model)
            Op::Fallback(_) => {}   // no scale_factor on this family (composite/whole-model)
            // V4.1 operators encode individual stages, without a repetition field.
            // The Python setter rejects these families before reaching this mutator.
            Op::Dsv41Attention(_)
            | Op::Dsv41Mhc(_)
            | Op::Dsv41Engram(_)
            | Op::Dsv41Stage(_)
            | Op::Dsv41Linear(_)
            | Op::Glm53Attention(_)
            | Op::Glm53Mhc(_)
            | Op::Glm53Router(_)
            | Op::Glm53Ffn(_)
            | Op::Glm53Primitive(_) => {}
            Op::Dsv4MegaMoe(o) => o.scale_factor = scale_factor,
            Op::Kda(o) => o.scale_factor = scale_factor,
            Op::MoeAllToAll(o) => o.scale_factor = scale_factor,
            Op::MoeExpertCompute(o) => o.scale_factor = scale_factor,
            Op::AfdTransfer(o) => o.scale_factor = scale_factor,
            Op::AfdFAllGather(o) => o.scale_factor = scale_factor,
            Op::AfdFReduceScatter(o) => o.scale_factor = scale_factor,
            Op::AfdCombine(o) => o.scale_factor = scale_factor,
            Op::Qwen38Qsa(o) => o.scale_factor = scale_factor,
            Op::Qwen38Ple(o) => o.scale_factor = scale_factor,
            Op::Qwen38Hc(o) => o.scale_factor = scale_factor,
            Op::Qwen38PrefillHost(_) => {}  // one floor per forward
            Op::Qwen38MtpGraph(_) => {}     // one graph replay
            Op::Qwen38MtpIteration(_) => {} // once per decode iteration
        }
    }

    /// CP sequence-shard factor for the token-major families that carry one;
    /// 1 for every other variant (their constructors' CP audit gate refuses
    /// `seq_split > 1`, so 1 is exact, not a guess). Backs the Python-side
    /// `Operation._seq_split` default read.
    pub fn seq_split(&self) -> u32 {
        match self {
            Op::TokenScale(o) => o.op.seq_split(),
            Op::Gemm(o) => o.seq_split,
            Op::Embedding(o) => o.seq_split,
            Op::Elementwise(o) => o.seq_split,
            Op::CustomAllReduce(o) => o.seq_split,
            Op::Nccl(o) => o.seq_split,
            Op::P2P(o) => o.seq_split,
            Op::Mhc(o) => o.seq_split,
            _ => 1,
        }
    }

    /// The eager prefill host floor, which the context walker combines with
    /// the other context ops instead of adding.
    pub fn is_prefill_host_floor(&self) -> bool {
        matches!(self, Op::Qwen38PrefillHost(_))
    }

    /// A Qwen3.8 MTP draft or target-verify graph term: framework kernels and
    /// idle time of one graph replay per verify forward.
    pub fn is_mtp_graph(&self) -> bool {
        matches!(self, Op::Qwen38MtpGraph(_))
    }

    /// A Qwen3.8 MTP decode iteration term: GPU work between the forwards'
    /// timers or host idle, once per decode iteration and in no forward pass.
    pub fn is_mtp_iteration(&self) -> bool {
        matches!(self, Op::Qwen38MtpIteration(_))
    }

    /// True if this op's name matches Python's mix-step filter for the
    /// context-attention bucket. Python uses literal string equality on
    /// `"context_attention"` — that's the LLAMA / MOE attention op name.
    /// Models with module-level attention (e.g. Kimi's
    /// `context_mla_module`) have names that don't match this filter, so
    /// they're treated as non-attention in the mix-step composition
    /// (matching Python's intent: the module already represents the full
    /// fused attention+projection work and shouldn't be re-decomposed).
    ///
    /// GLM-5.3-Flash attention ops carry per-layer names (`attention_N`), so
    /// they are classified by their explicit phase instead (see
    /// [`Self::is_glm53_attention`]).
    pub fn is_context_attention(&self) -> bool {
        self.is_glm53_attention(true)
            || self.is_qwen38_qsa(true)
            || self.name() == "context_attention"
    }

    /// True if this op's name matches Python's mix-step filter for the
    /// generation-attention bucket (`"generation_attention"`), or it is a
    /// generation-phase GLM-5.3-Flash attention op.
    pub fn is_generation_attention(&self) -> bool {
        self.is_glm53_attention(false)
            || self.is_qwen38_qsa(false)
            || self.name() == "generation_attention"
    }

    /// GLM-5.3-Flash per-layer attention of the given phase. Mixed steps must
    /// query it at its own prefill or decode shape rather than in the shared
    /// token-major pass.
    fn is_glm53_attention(&self, context: bool) -> bool {
        matches!(self, Op::Glm53Attention(o) if o.is_context == context)
    }

    /// Qwen3.8-Flash-Next QSA module of the given phase. The module includes
    /// its projections, so a mixed step prices each phase's QSA once at that
    /// phase's own shape (projections are not repeated in the shared pass).
    fn is_qwen38_qsa(&self, context: bool) -> bool {
        matches!(self, Op::Qwen38Qsa(o) if o.is_context == context)
    }

    /// Identifies the logits projection GEMM by name. Python special-cases
    /// `logits_gemm` in `_run_context_phase` to use `x=batch_size` instead
    /// of `x=batch_size * effective_isl`.
    pub fn is_logits_gemm(&self) -> bool {
        match self {
            Op::TokenScale(o) => o.op.is_logits_gemm(),
            _ => matches!(self, Op::Gemm(_)) && self.name().contains("logits_gemm"),
        }
    }

    /// The one runtime field [`Self::query`] reads for this op, when it reads
    /// only one: its result is then a pure function of that field, so equal
    /// values price identically whatever the rest of the context holds. A
    /// composite qualifies when every member reads the same field: an overlap
    /// or fallback queries its members at its own context, and a token scale
    /// queries its op at a scaled one. A token scale that scales up has no
    /// field: scaling the other of batch size and token count can overflow
    /// `u32`. A token switch chooses its branch by the token count, so it has
    /// a field only when every op of both branches reads the token count.
    /// `None` also for ops that read several fields (attention, the
    /// whole-model forward) or none of the rank walks' fields.
    pub(crate) fn memo_field(&self) -> Option<MemoField> {
        fn common<'o>(ops: impl IntoIterator<Item = &'o Op>) -> Option<MemoField> {
            let mut field = None;
            for op in ops {
                let member = op.memo_field()?;
                if *field.get_or_insert(member) != member {
                    return None;
                }
            }
            field
        }
        match self {
            Op::Dsv41Mhc(_)
            | Op::Dsv41Engram(_)
            | Op::Dsv41Linear(_)
            | Op::Glm53Router(_)
            | Op::Gemm(_)
            | Op::Embedding(_)
            | Op::Elementwise(_)
            | Op::Moe(_)
            | Op::MoeDispatch(_)
            | Op::CustomAllReduce(_)
            | Op::Nccl(_)
            | Op::P2P(_)
            | Op::Qwen38Ple(_)
            | Op::Qwen38Hc(_)
            | Op::Mhc(_) => Some(MemoField::NumTokens),
            Op::MlaBmm(_) => Some(MemoField::BatchSize),
            Op::TokenScale(op) if op.numerator <= op.denominator => op.op.memo_field(),
            Op::Overlap(op) => common(op.group_a.iter().chain(&op.group_b)),
            Op::Fallback(op) => common(std::iter::once(op.primary.as_ref()).chain(&op.fallback)),
            Op::TokenSwitch(op) => common(op.ops()).filter(|field| *field == MemoField::NumTokens),
            _ => None,
        }
    }

    /// Query this op with the given runtime. Returns the scaled latency
    /// from the underlying op's `query` method.
    pub fn query(
        &self,
        db: &PerfDatabase,
        ctx: &RuntimeContext,
    ) -> Result<PerformanceResult, AicError> {
        self.query_with_decode_history(db, ctx, ctx.s.saturating_sub(1))
    }

    /// The Kimi graph is indexed by KV history before the decode token.
    /// Component operators retain the caller's sequence-length convention.
    pub(crate) fn query_with_decode_history(
        &self,
        db: &PerfDatabase,
        ctx: &RuntimeContext,
        past: u32,
    ) -> Result<PerformanceResult, AicError> {
        // A validated graph trace has no roofline. Report the miss at the leaf
        // so compound primaries select their nearest effective component fallback.
        if db.database_mode == crate::common::enums::DatabaseMode::SolFull
            && let Some(validation) = match self {
                Op::KimiK31FusedAllReduce(curve) => {
                    Some(curve.validate_database(&db.silicon_view()))
                }
                Op::KimiK31FusedMoe(curve) => Some(curve.validate_database(&db.silicon_view())),
                _ => None,
            }
        {
            validation?;
            return Err(AicError::PerfDatabase(format!(
                "{} graph calibration has no SOL roofline",
                self.name()
            )));
        }
        match self {
            Op::Dsv41Attention(op) => op.query(db, ctx),
            Op::Dsv41Mhc(op) => op.query(db, ctx.num_tokens),
            Op::Dsv41Engram(op) => op.query(db, ctx.num_tokens),
            Op::Dsv41Stage(op) => op.query(db, ctx),
            Op::Dsv41Linear(op) => op.query(db, ctx.num_tokens),
            Op::Glm53Attention(op) => op.query(db, ctx),
            Op::Glm53Mhc(op) => op.query(db, ctx),
            Op::Qwen38Qsa(op) => op.query(db, ctx),
            Op::Qwen38Ple(op) => op.query(db, ctx.num_tokens),
            Op::Qwen38Hc(op) => op.query(db, ctx.num_tokens),
            Op::Qwen38PrefillHost(op) => op.query(db, ctx.s),
            Op::Qwen38MtpGraph(op) => op.query(db, ctx.batch_size),
            Op::Qwen38MtpIteration(op) => op.query(db, ctx.batch_size),
            Op::Glm53Router(op) => op.query(db, ctx.num_tokens),
            Op::Glm53Ffn(op) => op.query(db, ctx),
            Op::MeasuredComposite(op) => op.query(db, ctx),
            Op::KimiK31FusedAllReduce(op) => op.query(db, &RuntimeContext { s: past, ..*ctx }),
            Op::KimiK31FusedMoe(op) => op.query(db, &RuntimeContext { s: past, ..*ctx }),
            Op::Glm53Primitive(op) => op.query(db, ctx),
            Op::TokenScale(op) => {
                let scaled = RuntimeContext {
                    batch_size: op.scale_tokens(ctx.batch_size)?,
                    num_tokens: op.scale_tokens(ctx.num_tokens)?,
                    ..*ctx
                };
                op.op.query_with_decode_history(db, &scaled, past)
            }
            Op::TokenSwitch(op) => {
                op.validate()?;
                if ctx.num_tokens <= op.max_tokens {
                    op.at_most.query_with_decode_history(db, ctx, past)
                } else {
                    // The fallback chain's sequential sum. Unlike that chain it
                    // keeps the SOL decomposition, which these ops export as
                    // separate list entries.
                    Ok(query_sequence(&op.above, db, ctx, past)?.clamp_non_negative())
                }
            }
            Op::Gemm(op) => op.query(db, ctx.num_tokens, None),
            Op::Embedding(op) => op.query(db, ctx.num_tokens),
            Op::Elementwise(op) => op.query(db, ctx.num_tokens),
            Op::ContextAttention(op) => op.query(
                db,
                ctx.batch_size,
                ctx.s,
                ctx.prefix,
                ctx.seq_imbalance_correction_scale,
            ),
            Op::GenerationAttention(op) => op.query(
                db,
                ctx.batch_size,
                ctx.s,
                ctx.gen_seq_imbalance_correction_scale,
            ),
            Op::EncoderAttention(op) => op.query(db, ctx.batch_size, ctx.s),
            Op::ContextMla(op) => op.query(db, ctx.batch_size, ctx.s, ctx.prefix),
            Op::GenerationMla(op) => op.query(db, ctx.batch_size, ctx.s),
            Op::MlaModuleContext(op) => op.query_context(db, ctx.batch_size, ctx.s, ctx.prefix),
            Op::MlaModuleGeneration(op) => op.query_generation(db, ctx.batch_size, ctx.s),
            // Python's `MLABmm.query` uses `batch_size` as the BMM table's
            // tokens-axis index (the table's `num_tokens` column equals the
            // op's per-request count, which is `batch_size`). Pass
            // `ctx.batch_size`, not `ctx.num_tokens`.
            Op::MlaBmm(op) => op.query(db, ctx.batch_size),
            Op::Moe(op) => op.query(db, ctx.num_tokens),
            Op::MoeDispatch(op) => op.query(db, ctx.num_tokens),
            Op::CustomAllReduce(op) => op.query(db, ctx.num_tokens),
            Op::Nccl(op) => op.query(db, ctx.num_tokens),
            Op::P2P(op) => op.query(db, ctx.num_tokens),
            Op::Vision(op) => op.query(db, ctx.num_image_tokens),
            Op::DsaContext(op) => op.query_context(db, ctx.batch_size, ctx.s, ctx.prefix),
            Op::DsaGeneration(op) => op.query_generation(db, ctx.batch_size, ctx.s),
            Op::MsaContext(op) => op.query_context(db, ctx.batch_size, ctx.s, ctx.prefix),
            Op::MsaGeneration(op) => op.query_generation(db, ctx.batch_size, ctx.s),
            Op::Dsv4Context(op) => op.query_context(db, ctx.batch_size, ctx.s, ctx.prefix),
            Op::Dsv4Generation(op) => op.query_generation(db, ctx.batch_size, ctx.s),
            Op::Mhc(op) => op.query(db, ctx.num_tokens),
            Op::Mamba2(op) => op.query(db, ctx.batch_size, ctx.s),
            Op::Gdn(op) => op.query(db, ctx.batch_size, ctx.s),
            Op::WideEpContextMla(op) => op.query(db, ctx.batch_size, ctx.s, ctx.prefix),
            Op::WideEpGenerationMla(op) => op.query(db, ctx.batch_size, ctx.s),
            // Whole-model op: consumes batch_size/s/prefix/beam_width from the
            // context (num_tokens is ignored, mirroring Python's kwargs use).
            Op::FpmForward(op) => op.query(db, ctx),
            Op::Overlap(op) => {
                // Mirrors Python `OverlapOp.query`: each group accumulates
                // through `PerformanceResult` addition from a zero/empirical
                // seed (`total_a = PerformanceResult(0.0, energy=0.0,
                // source="empirical"); total_a += ...`), then latency =
                // max(group_a_total, group_b_total) while ENERGY = group_a +
                // group_b (both groups consume power even though they overlap
                // in time). The source is `(total_a + total_b).source` — the
                // seeds and `plus`'s zero-identity rule make zero-valued
                // members (empty groups, nested empty composites, zero-cost
                // legs) source-NEUTRAL instead of poisoning the tag to Mixed.
                let total_a = query_sequence(&op.group_a, db, ctx, past)?;
                let total_b = query_sequence(&op.group_b, db, ctx, past)?;
                let latency_ms = total_a.latency_ms.max(total_b.latency_ms);
                let energy_wms = total_a.energy_wms + total_b.energy_wms;
                let merged = total_a.plus(total_b);
                Ok(
                    PerformanceResult::with_energy(latency_ms, energy_wms, merged.source)
                        .with_moe_comm_fallbacks(merged.moe_comm_fallbacks)
                        .clamp_non_negative(),
                )
            }
            Op::Fallback(op) => {
                // Mirrors Python `FallbackOp.query`: try the primary; on
                // perf-DB-class failure, sum the fallback chain instead.
                // (Python additionally caches `primary_unavailable=True` to
                // skip subsequent retries — we don't bother here because the
                // hot-path penalty is one `OnceLock::get` per call on a
                // populated path and one retry on a missing one.)
                //
                // Under HYBRID the primary is evaluated against a SILICON
                // view (Python swaps in `_get_configured_database_view(db,
                // SILICON, transfer_policy)`): a missing module table must
                // fall to the granular fallback chain, not be hybrid-
                // estimated at module level. The fallback ops then run
                // against the ORIGINAL (hybrid) database.
                let silicon_db;
                let primary_db: &PerfDatabase =
                    if db.database_mode == crate::common::enums::DatabaseMode::Hybrid {
                        silicon_db = db.silicon_view();
                        &silicon_db
                    } else {
                        db
                    };
                match op.primary.query_with_decode_history(primary_db, ctx, past) {
                    // Primary result passes through verbatim — its energy
                    // rides along (Python returns `self._primary.query(...)`).
                    Ok(r) => Ok(r),
                    Err(error) if error.is_missing_perf_data() => {
                        // Fallback chain: Python sums PerformanceResults
                        // from a zero/empirical seed (`total =
                        // PerformanceResult(0.0, energy=0.0,
                        // source="empirical"); total += op.query(...)`), so
                        // latency AND energy both accumulate and an empty (or
                        // all-zero) chain keeps the empirical seed tag via
                        // `plus`'s zero-identity rule.
                        let total = query_sequence(&op.fallback, db, ctx, past)?;
                        // Keep the complete component roofline for the trace's diagnostic.
                        if db.database_mode == crate::common::enums::DatabaseMode::SolFull
                            && crate::operators::kimi_fused_allreduce::needs_component_fallback(
                                &op.primary,
                            )
                        {
                            return Ok(total.clamp_non_negative());
                        }
                        Ok(PerformanceResult::with_energy(
                            total.latency_ms,
                            total.energy_wms,
                            total.source,
                        )
                        .with_moe_comm_fallbacks(total.moe_comm_fallbacks)
                        .clamp_non_negative())
                    }
                    Err(other) => Err(other),
                }
            }
            // Rank-LOCAL token count, like Moe/MoeDispatch (Python passes the
            // same `x`); the megamoe table is indexed by local-rank tokens
            // and the op must NOT re-multiply by attention_dp_size.
            Op::Dsv4MegaMoe(op) => op.query(db, ctx.num_tokens),
            // Like Gdn: the op derives its phase coordinates internally
            // (verify divides the (nextn+1)-scaled batch by draft_tokens).
            Op::Kda(op) => op.query(db, ctx.batch_size, ctx.s),
            // Both large-EP ops take Python's `x` (moe_comm.py:657, :1291) —
            // the same per-rank token count every other compute/comm op gets.
            // The per-op token rescaling (`// attention_tp_size` for the comm
            // side, `* attention_dp_size` for the compute side) happens INSIDE
            // each `query`, exactly where Python does it.
            Op::MoeAllToAll(op) => op.query(db, ctx.num_tokens),
            Op::MoeExpertCompute(op) => op.query(db, ctx.num_tokens),
            // AFD comm ops: `num_tokens` is Python's kwargs `x` — the token
            // count held by a single A-rank (the session/model layer passes
            // `afd_a_batch_tokens`, not a per-rank GEMM token count).
            Op::AfdTransfer(op) => op.query(db, ctx.num_tokens),
            Op::AfdFAllGather(op) => op.query(db, ctx.num_tokens),
            Op::AfdFReduceScatter(op) => op.query(db, ctx.num_tokens),
            Op::AfdCombine(op) => op.query(db, ctx.num_tokens),
        }
    }
}

/// Ops run one after another, summed with `PerformanceResult::plus` from a
/// zero empirical seed (Python `total = PerformanceResult(0.0, energy=0.0,
/// source="empirical"); total += op.query(...)`): latency and energy add,
/// and zero-valued members are source-neutral, so an empty or all-zero
/// sequence reports `empirical`. The first error is returned.
fn query_sequence(
    ops: &[Op],
    db: &PerfDatabase,
    ctx: &RuntimeContext,
    past: u32,
) -> Result<PerformanceResult, AicError> {
    ops.iter().try_fold(
        PerformanceResult::new(0.0, Source::Empirical),
        |total, op| Ok(total.plus(op.query_with_decode_history(db, ctx, past)?)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::enums::{DatabaseMode, GemmQuantMode};
    use crate::operators::gemm::GemmOp;
    use crate::perf_database::PerfDatabase;
    use crate::perf_database::energy_test_fixtures::{Col, write_parquet};

    /// Minimal systems root with ONE bf16 GEMM row: an exact-hit silicon
    /// leaf at `num_tokens=128`, and a guaranteed typed data miss for any
    /// fp8 query (no fp8 table exists).
    fn one_row_gemm_db() -> (tempfile::TempDir, PerfDatabase) {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let data =
            crate::perf_database::energy_test_fixtures::write_energy_systems_root(tmp.path());
        write_parquet(
            &data.join("gemm_perf.parquet"),
            &[
                Col::Str("gemm_dtype", vec!["bfloat16"]),
                Col::I64("m", vec![128]),
                Col::I64("n", vec![1024]),
                Col::I64("k", vec![1024]),
                Col::F64("latency", vec![1.0]),
                Col::F64("power", vec![100.0]),
            ],
        );
        let db = PerfDatabase::load(tmp.path(), "testsys", "vllm", "1.0").expect("db must load");
        (tmp, db)
    }

    fn silicon_leaf() -> Op {
        Op::Gemm(GemmOp::new("hit", 1024, 1024, GemmQuantMode::Bfloat16))
    }

    fn missing_leaf() -> Op {
        Op::Gemm(GemmOp::new("miss", 1024, 1024, GemmQuantMode::Fp8))
    }

    fn ctx() -> RuntimeContext {
        RuntimeContext {
            num_tokens: 128,
            ..RuntimeContext::default()
        }
    }

    fn empty_overlap(name: &str) -> Op {
        Op::Overlap(OverlapOp::new(name, vec![], vec![]))
    }

    #[test]
    fn draft_token_scale_preserves_nonlinear_query_and_recursive_metadata() {
        let (_tmp, db) = one_row_gemm_db();
        for (numerator, denominator) in [(1, 4), (5, 6), (8, 6)] {
            for leaf in [
                silicon_leaf(),
                Op::Overlap(OverlapOp::new("group", vec![silicon_leaf()], vec![])),
            ] {
                let mut wrapped = Op::TokenScale(TokenScaleOp {
                    op: Box::new(leaf.clone()),
                    numerator,
                    denominator,
                });
                let query = RuntimeContext {
                    batch_size: 32 * denominator,
                    num_tokens: 32 * denominator,
                    ..ctx()
                };
                let expected_query = RuntimeContext {
                    batch_size: 32 * numerator,
                    num_tokens: 32 * numerator,
                    ..ctx()
                };
                let actual = wrapped.query(&db, &query).unwrap();
                let expected = leaf.query(&db, &expected_query).unwrap();
                assert_eq!(actual.latency_ms, expected.latency_ms);
                assert_eq!(actual.energy_wms, expected.energy_wms);
                assert_eq!(actual.source, expected.source);
                assert_eq!(wrapped.weight_bytes(), leaf.weight_bytes());
                wrapped.set_name("draft_renamed".into());
                assert_eq!(wrapped.name(), "draft_renamed");
                let bytes = bincode::serialize(&wrapped).unwrap();
                assert_eq!(bincode::deserialize::<Op>(&bytes).unwrap(), wrapped);
            }
        }
    }

    /// BF16 GEMM rows at 128 and 129 tokens for two widths (k = 1024): a
    /// switch at 128 tokens hits measured rows on both sides.
    fn switch_gemm_db() -> (tempfile::TempDir, PerfDatabase) {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let data =
            crate::perf_database::energy_test_fixtures::write_energy_systems_root(tmp.path());
        write_parquet(
            &data.join("gemm_perf.parquet"),
            &[
                Col::Str("gemm_dtype", vec!["bfloat16"; 4]),
                Col::I64("m", vec![128, 129, 128, 129]),
                Col::I64("n", vec![1024, 1024, 2048, 2048]),
                Col::I64("k", vec![1024; 4]),
                Col::F64("latency", vec![1.0, 1.25, 3.0, 3.5]),
                Col::F64("power", vec![100.0, 120.0, 200.0, 220.0]),
            ],
        );
        let db = PerfDatabase::load(tmp.path(), "testsys", "vllm", "1.0").expect("db must load");
        (tmp, db)
    }

    fn bf16_gemm(name: &str, n: u32) -> Op {
        Op::Gemm(GemmOp::new(name, n, 1024, GemmQuantMode::Bfloat16))
    }

    /// The fused (n = 2048) GEMM up to 128 tokens; two n = 1024 GEMMs above.
    fn gemm_switch() -> TokenSwitchOp {
        TokenSwitchOp {
            name: "in_proj".into(),
            max_tokens: 128,
            at_most: Box::new(bf16_gemm("fused", 2048)),
            above: vec![bf16_gemm("first", 1024), bf16_gemm("second", 1024)],
        }
    }

    #[test]
    fn token_switch_takes_at_most_through_max_tokens_and_the_sum_above() {
        let (_tmp, db) = switch_gemm_db();
        let switch = Op::TokenSwitch(gemm_switch());
        let at = |num_tokens| RuntimeContext {
            num_tokens,
            ..ctx()
        };
        // At max_tokens: the fused row (128, 2048, 1024) of the fixture,
        // 3.0 ms at 200 W = 600 W*ms.
        let at_most = switch.query(&db, &at(128)).unwrap();
        assert_eq!(at_most.latency_ms, 3.0);
        assert_eq!(at_most.energy_wms, 600.0);
        assert_eq!(at_most.source, Source::Silicon);
        // One token more: the (129, 1024, 1024) row twice, as the two
        // separate ops would report: 2 x 1.25 ms and 2 x 1.25 ms x 120 W.
        let above = switch.query(&db, &at(129)).unwrap();
        assert_eq!(above.latency_ms, 2.5);
        assert_eq!(above.energy_wms, 300.0);
        assert_eq!(above.source, Source::Silicon);
        // The branch reads the token count alone, so results memoize by it.
        assert_eq!(switch.memo_field(), Some(MemoField::NumTokens));
        let batch_op = Op::MlaBmm(crate::operators::MlaBmmOp::new(
            "bmm",
            32,
            GemmQuantMode::Bfloat16,
            true,
        ));
        let mixed = Op::TokenSwitch(TokenSwitchOp {
            above: vec![batch_op.clone()],
            ..gemm_switch()
        });
        assert_eq!(mixed.memo_field(), None);
        let batch_only = Op::TokenSwitch(TokenSwitchOp {
            at_most: Box::new(batch_op.clone()),
            above: vec![batch_op],
            ..gemm_switch()
        });
        assert_eq!(batch_only.memo_field(), None);
    }

    #[test]
    fn token_switch_keeps_its_name_weights_and_scale_across_branches() {
        // Qwen3.8-Flash-Next TP2: 36 GDN layers, in_proj_qkvz N = 8192 and
        // in_proj_ba N = 48 against hidden 2560, fused to N = 8240 (BF16).
        let gemm = |name: &str, n| {
            let mut op = GemmOp::new(name, n, 2560, GemmQuantMode::Bfloat16);
            op.scale_factor = 36.0;
            Op::Gemm(op)
        };
        let mut switch = Op::TokenSwitch(TokenSwitchOp {
            name: "generation_gdn_in_proj_gemm".into(),
            max_tokens: 1024,
            at_most: Box::new(gemm("fused", 8240)),
            above: vec![gemm("qkvz", 8192), gemm("ba", 48)],
        });
        // 36 x 8240 x 2560 x 2 B, equal to the two separate GEMMs' weights.
        let separate = gemm("qkvz", 8192).weight_bytes() + gemm("ba", 48).weight_bytes();
        assert_eq!(switch.weight_bytes(), 36.0 * 8240.0 * 2560.0 * 2.0);
        assert_eq!(switch.weight_bytes(), separate);
        // The equal-weights check admits this switch, also when deserialized.
        let Op::TokenSwitch(qwen38) = &switch else {
            unreachable!()
        };
        qwen38.validate().unwrap();
        let json = serde_json::to_string(&switch).unwrap();
        assert_eq!(serde_json::from_str::<Op>(&json).unwrap(), switch);
        let bytes = bincode::serialize(&switch).unwrap();
        assert_eq!(bincode::deserialize::<Op>(&bytes).unwrap(), switch);
        assert_eq!(switch.name(), "generation_gdn_in_proj_gemm");
        switch.set_name("renamed".into());
        assert_eq!(switch.name(), "renamed");
        switch.set_scale_factor(1.0);
        let Op::TokenSwitch(inner) = &switch else {
            unreachable!()
        };
        assert_eq!(inner.at_most.name(), "fused");
        for op in inner.ops() {
            assert!(matches!(op, Op::Gemm(g) if g.scale_factor == 1.0));
        }
        assert_eq!(switch.weight_bytes(), 8240.0 * 2560.0 * 2.0);
        assert_eq!(switch.seq_split(), 1);
        assert!(!switch.is_logits_gemm());
    }

    #[test]
    fn token_switch_round_trips_through_json_and_bincode() {
        let switch = Op::TokenSwitch(gemm_switch());
        let json = serde_json::to_string(&switch).unwrap();
        assert!(json.starts_with(r#"{"TokenSwitch":{"name":"in_proj","max_tokens":128,"#));
        assert_eq!(serde_json::from_str::<Op>(&json).unwrap(), switch);
        let bytes = bincode::serialize(&switch).unwrap();
        assert_eq!(bincode::deserialize::<Op>(&bytes).unwrap(), switch);
    }

    #[test]
    fn token_switch_rejects_zero_max_tokens_empty_above_and_unequal_weights() {
        let (_tmp, db) = one_row_gemm_db();
        for (invalid, message) in [
            (
                TokenSwitchOp {
                    max_tokens: 0,
                    ..gemm_switch()
                },
                "max_tokens must be positive",
            ),
            (
                TokenSwitchOp {
                    above: vec![],
                    ..gemm_switch()
                },
                "at least one op above max_tokens",
            ),
            // 2048 x 1024 x 2 B against 1024 x 1024 x 2 B: half the
            // fused weights are missing above.
            (
                TokenSwitchOp {
                    above: vec![bf16_gemm("first", 1024)],
                    ..gemm_switch()
                },
                "branches must hold the same weights",
            ),
        ] {
            let op = Op::TokenSwitch(invalid);
            let json = serde_json::to_string(&op).unwrap();
            let error = serde_json::from_str::<Op>(&json).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
            let bytes = bincode::serialize(&op).unwrap();
            assert!(bincode::deserialize::<Op>(&bytes).is_err());
            // Directly constructed values fail at query, in every branch.
            for num_tokens in [1, 128, 129] {
                let ctx = RuntimeContext {
                    num_tokens,
                    ..ctx()
                };
                assert!(matches!(
                    op.query(&db, &ctx),
                    Err(AicError::InvalidEngineConfig(error)) if error.contains(message)
                ));
            }
        }
    }

    #[test]
    fn draft_token_scale_rejects_zero_and_overflow() {
        for (numerator, denominator) in [(0, 4), (1, 0)] {
            let wrapped = Op::TokenScale(TokenScaleOp {
                op: Box::new(silicon_leaf()),
                numerator,
                denominator,
            });
            let json = serde_json::to_string(&wrapped).unwrap();
            assert!(
                serde_json::from_str::<Op>(&json)
                    .unwrap_err()
                    .to_string()
                    .contains("positive")
            );
            let bytes = bincode::serialize(&wrapped).unwrap();
            assert!(bincode::deserialize::<Op>(&bytes).is_err());
        }
        let wrapped = TokenScaleOp {
            op: Box::new(silicon_leaf()),
            numerator: u32::MAX,
            denominator: 1,
        };
        assert!(wrapped.scale_tokens(2).is_err());
        assert_eq!(wrapped.scale_tokens(1).unwrap(), u32::MAX);
    }

    // Zero-valued composite provenance oracle (review #1552 round 4): the
    // legacy Python accumulators start from `PerformanceResult(0.0,
    // energy=0.0, source="empirical")` and `__add__` treats a (0.0, 0.0)
    // operand as a source-neutral identity, so zero-valued members must
    // never poison a composite's tag to Mixed and empty composition must
    // report `empirical`.

    #[test]
    fn empty_overlap_source_is_empirical() {
        let (_tmp, db) = one_row_gemm_db();
        let r = empty_overlap("e").query(&db, &ctx()).expect("query");
        assert_eq!(r.latency_ms, 0.0);
        assert_eq!(r.energy_wms, 0.0);
        assert_eq!(r.source, Source::Empirical);
    }

    #[test]
    fn half_empty_overlap_keeps_leaf_source() {
        let (_tmp, db) = one_row_gemm_db();
        let op = Op::Overlap(OverlapOp::new("half", vec![silicon_leaf()], vec![]));
        let r = op.query(&db, &ctx()).expect("query");
        assert!((r.latency_ms - 1.0).abs() < 1e-12);
        assert_eq!(r.source, Source::Silicon);
    }

    #[test]
    fn nested_zero_overlap_is_source_neutral_same_group() {
        let (_tmp, db) = one_row_gemm_db();
        let op = Op::Overlap(OverlapOp::new(
            "same",
            vec![silicon_leaf(), empty_overlap("nested")],
            vec![],
        ));
        let r = op.query(&db, &ctx()).expect("query");
        assert!((r.latency_ms - 1.0).abs() < 1e-12);
        assert_eq!(
            r.source,
            Source::Silicon,
            "zero-valued nested composite must be source-neutral"
        );
    }

    #[test]
    fn nested_zero_overlap_is_source_neutral_opposite_group() {
        let (_tmp, db) = one_row_gemm_db();
        let op = Op::Overlap(OverlapOp::new(
            "opp",
            vec![silicon_leaf()],
            vec![empty_overlap("nested")],
        ));
        let r = op.query(&db, &ctx()).expect("query");
        assert!((r.latency_ms - 1.0).abs() < 1e-12);
        assert_eq!(
            r.source,
            Source::Silicon,
            "zero-valued opposite group must be source-neutral"
        );
    }

    #[test]
    fn failed_primary_empty_fallback_is_empirical() {
        let (_tmp, db) = one_row_gemm_db();
        let op = Op::Fallback(FallbackOp::new("fb", missing_leaf(), vec![]));
        let r = op.query(&db, &ctx()).expect("query");
        assert_eq!(r.latency_ms, 0.0);
        assert_eq!(r.energy_wms, 0.0);
        assert_eq!(r.source, Source::Empirical);
    }

    #[test]
    fn failed_primary_fallback_chain_keeps_leaf_source() {
        let (_tmp, db) = one_row_gemm_db();
        let op = Op::Fallback(FallbackOp::new("fb", missing_leaf(), vec![silicon_leaf()]));
        let r = op.query(&db, &ctx()).expect("query");
        assert!((r.latency_ms - 1.0).abs() < 1e-12);
        assert_eq!(r.source, Source::Silicon);
    }

    #[test]
    fn fallback_uses_chain_for_gemm_interpolation_coverage_miss() {
        for mode in [DatabaseMode::Silicon, DatabaseMode::Hybrid] {
            let (_tmp, mut db) = one_row_gemm_db();
            db.database_mode = mode;
            // The only collected (n, k) site is (1024, 1024). This
            // otherwise valid bf16 query is beyond its two-octave radius.
            let primary = Op::Gemm(GemmOp::new(
                "outside_collected_sites",
                16384,
                16384,
                GemmQuantMode::Bfloat16,
            ));
            assert!(matches!(
                primary.query(&db.silicon_view(), &ctx()),
                Err(AicError::InterpolationCoverage(_))
            ));
            let op = Op::Fallback(FallbackOp::new(
                "coverage_fallback",
                primary,
                vec![silicon_leaf(), silicon_leaf()],
            ));
            let result = op.query(&db, &ctx()).expect("usable fallback chain");
            // Two exact measured rows, each 1 ms at 100 W, sum to
            // 2 ms and 200 W*ms; no empirical primary estimate is used.
            assert_eq!(result.latency_ms, 2.0, "{mode:?}");
            assert_eq!(result.energy_wms, 200.0, "{mode:?}");
            assert_eq!(result.source, Source::Silicon, "{mode:?}");
        }
    }

    #[test]
    fn fallback_preserves_invalid_primary_configuration() {
        for mode in [DatabaseMode::Silicon, DatabaseMode::Hybrid] {
            let (_tmp, mut db) = one_row_gemm_db();
            db.database_mode = mode;
            let primary = Op::TokenScale(TokenScaleOp {
                op: Box::new(silicon_leaf()),
                numerator: 0,
                denominator: 1,
            });
            let op = Op::Fallback(FallbackOp::new(
                "invalid_primary",
                primary,
                vec![silicon_leaf()],
            ));
            assert!(matches!(
                op.query(&db, &ctx()),
                Err(AicError::InvalidEngineConfig(message))
                    if message == "draft token widths must be positive"
            ));
        }
    }
}
