<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qwen3.8-Flash-Next text modeling

`Qwen/Qwen3.8-Flash-Next` (`architectures: ["Qwen4ExpForConditionalGeneration"]`)
uses the pinned checkpoint configuration
[`de4b8e4d43b917e7706784d8bb445c9af86a3540`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/config.json);
the FP8 release is the same geometry at
[`236dfdf285828023ca3bcd3f37366c58a3469b13`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/blob/236dfdf285828023ca3bcd3f37366c58a3469b13/config.json).
Both are multimodal: the decoder fields live under `text_config`, and the
packaged [provenance note](../../../python/aisim/src/aisim_core/sdk/models/QWEN38_FLASH_NEXT_PROVENANCE.md)
records the upstream revisions and the serving facts read from the pinned
runtimes.

The text decoder is the modeling and collection target. `vision_config` is
expanded into the same encoder op graph as Qwen3.5 and Qwen3-VL so multimodal
requests are not silently unpriced, but the tower is not measured here.

## Decoder structure

48 decoder layers: 36 GDN linear-attention layers and 12 QSA compressed
sparse-attention layers (`full_attention_interval: 4`, indices 3, 7, …, 47),
one n-gram PLE branch at layer 2, 512 routed experts with top-10 routing and a
640-wide shared expert, and a one-layer QSA MTP draft. Three structural families
are priced explicitly rather than folded into the Qwen3.5 template:

- **QSA replaces GQA on full-attention layers.** Qwen Sparse Attention is a
  block-sparse GQA: an indexer scores KV blocks and full attention runs over the
  top blocks. AISim models it through the MSA module op with
  `index_topk = block_topk * block_size`; it is not modeled as dense attention
  with a shortened context. Geometry is 24 query / 2 KV heads at 256 dims with
  a doubled `q_proj` (sigmoid output gate) and a 4-query / 1-KV indexer at 128
  dims.
- **Gated residual ("hyper connection").** Each attention and MLP block is
  preceded by a 4-way residual mixer over a `hc_count * hidden_size` = 10240
  manifold: an RMS norm, a low-rank down/up pair and a small injection GEMM.
  These replace `input_layernorm`/`post_attention_layernorm`, which the
  checkpoint does not contain.
- **N-gram PLE.** A 20M-row × 2560-wide embedding table (51.2e9 parameters) plus
  a merged `kv_proj`, a depthwise `conv1d` and group norms. See
  [memory](#memory-and-residency).

The MTP draft runs `nextn` steps, each on one token per request, while the
generation walk widens every op to the `nextn + 1` verification batch. Draft
ops therefore narrow that batch back out of the engine lookup instead of
scaling a verify-width latency down afterwards, and their resident weights stay
at the checkpoint's single physical draft layer.

## Backends and precision

The analytical op-level graph is built in `Qwen4ExpModel` (`QWEN4EXP`) for vLLM,
SGLang and TensorRT-LLM (`modeling_v2`), with backend-specific execution
differences selected via `if self._backend_name == "trtllm"` branches rather
than a standalone model class:

- **TensorRT-LLM (`modeling_v2`).** Models replicated token embeddings, the
  final hyper-connection mixer, vocab-split `lm_head` / `mtp_head` all-gather,
  replicated shared experts overlapped with routed MoE and collectives on trunk
  layers (serial on MTP draft), MTP pass 0 at verify width with passes
  `1..nextn` narrowed to one token per request (`TokenScaleOp`), and
  checkpoint-resolved MTP expert precision (e.g. `fp8_block` on the NVFP4
  ModelOpt `MIXED_PRECISION` checkpoint). The PLE n-gram table defaults to
  pinned host memory (`HostEmbeddingOp`, zero GPU resident weight bytes, priced
  over host interconnect bandwidth `node.pcie_bw`). Optional decode CUDA-graph
  batch padding is configured across TensorRT-LLM models via
  `estimator_config.op_level.cuda_graph_batch_sizes`. Collector plans in
  [`collector/skips.py`](../../../python/aisim/collector/skips.py) still omit
  TRT-LLM QSA rows until a TRT-LLM QSA collector lands; SOL works end-to-end.
- **vLLM and SGLang.** Keep TP-sharded embeddings and HBM-resident PLE by
  default.

The FP8 release quantizes **routed experts and the n-gram table**. Its
`modules_to_not_convert` covers `self_attn.*`, `indexer`, `linear_attn.*`,
`mlp.shared_expert.*`, `mlp.gate*`, the attention/MLP hyper-connections, `ple.*`,
`visual.*`, `mtp.*`, `lm_head` and `embed_tokens`. QSA, its KV pool and the
indexer therefore run in BF16 under both artifacts, as do the PLE projections
and norms — only the 51.2e9-parameter table is stored quantized (F8_E4M3). The
SDK keeps KV and FMHA quantization in BF16 for this architecture even though the
checkpoint reports the model-wide `fp8_block` mode; an explicit
`kv_cache_quant_algo` or `kvcache_quant_mode` still wins and fails loudly when
the data are missing. The same applies to `gemm_quant_mode`: when it is set
explicitly it prices every GEMM family at that mode, hyper-connections, PLE and
the MTP FC pair included; without one, `modules_to_not_convert` keeps those
families in BF16. Consequently the QSA module rows carry exactly one precision
triple (`compute`, `kv_cache`, `gemm` = BF16) and serve both artifacts.

## QSA collection

QSA dispatches inside the existing MSA module op, so its rows live in
`msa_context_module_perf` / `msa_generation_module_perf` next to MiniMax-M3's.
The persisted `architecture` column keys them apart, and the Rust `MsaModuleOp`
selects the row by that field rather than assuming M3. Only the vLLM collector
plans QSA module rows: SGLang prices this model's QSA from its own module
table, and [`collector/skips.py`](../../../python/aisim/collector/skips.py)
keeps the SGLang MSA plans free of it.

A module case is one phase, head shard and `(batch, seq_len, prefix_len)` point
for one checkpoint:

- **Head axis.** The module is collected at one TP rank's shard — 24, 12, 6 and
  3 query heads at TP 1/2/4/8, from the row's declared
  `tensor_parallel_sizes`. The shared MSA/DSA head grid carries 24 and 12 but
  not 6 or 3, so the declared shard axis supplies the counts the grid lacks;
  the shared grid keeps its own order for the rest.
- **Compressed blocks.** The checkpoint declares `indexer_compress_ratio: 4`,
  and a compressed route addresses a prefix only in whole groups. The op plan
  raises each declared prefix to a group boundary (deduping collisions such as
  prefix 1 → 4) and drops a raised point that would cross the rotary-table
  bound rather than moving it.
- **Capacity.** The worker refuses a point whose KV cache cannot fit before
  allocating it, with a `FIXME(kernel-limit): does not fit` reason. The
  remaining shapes still measure; the refusal is recorded, not silently
  dropped.

Inspect the retained plan before a GPU run:

```bash
python3 collector/collect.py --backend vllm \
  --model-path Qwen/Qwen3.8-Flash-Next \
  --ops msa_context_module msa_generation_module --sm 90 --plan-only
```

On H200 that reports 4744 context cases in 36 groups and 736 generation cases
in 44 groups, all BF16. `--sm` is what makes the op plans print; without it the
command only resolves the case plan.

## Memory and residency

PLE n-gram table residency defaults by backend (`ple_placement` / checkpoint
`ple_offload_embedding` + `ple_offload_backend` select placement explicitly):

- **TensorRT-LLM** defaults to **pinned host memory** (`HostEmbeddingOp`, zero
  GPU resident weight bytes, priced over `node.pcie_bw`), matching
  `modeling_v2`'s default host table.
- **vLLM and SGLang** default to **HBM residency sharded over TP**
  (`num_embeddings / tp` rows per rank). Because vLLM and SGLang default to
  host offload differently at runtime, a collection or serving run targeting
  resident PLE must pin the flag:

| Runtime | Flag |
| --- | --- |
| vLLM | `--engram-config '{"cpu_offload": false}'` |
| SGLang | `--no-ple-offload-embedding` |

Leaving those runtime defaults on vLLM/SGLang without setting
`ple_offload_embedding: true` keeps the whole table in pinned host memory —
102.4 GB in BF16, 51.2 GB in the FP8 release — and breaks the memory identity
between model and process.

Sharding is deliberately uneven and was read off the pinned runtime source. The
n-gram table is a `VocabParallelEmbedding`, but the gated-residual projections,
the PLE merged `kv_proj`, its `conv1d` and its norms are replicated on every rank
(`ReplicatedLinear` / `MergedColumnParallelLinear(disable_tp=True)` in vLLM,
plain `nn.Linear` in SGLang). Treating them as TP-sharded would under-report
per-rank memory by ~1.2 GB and under-predict mixer compute by the TP factor.
Backend activation coefficients remain heuristic; runtime allocator
measurements are still required to qualify capacity.

Pipeline parallelism above one is rejected while the checkpoint carries PLE
layers. The backend divides the whole resident inventory by `pp_size`, but the
table is sharded by TP only and lives on the stage(s) whose layer range owns
those branches, so dividing it across stages under-reports that stage by the
table's share (102.4 GB at TP1 in BF16) and can accept a placement that cannot
fit. Only the resident inventory is stage-independent without PLE.

## Result provenance

No Qwen3.8-Flash-Next operation rows are in `ai-dynamo/aisim-data` yet, so
SILICON and HYBRID raise the typed data miss for QSA on both backends.
EMPIRICAL fails closed for the same reason: there is no measured QSA utility,
and the M3-calibrated DSA transfer must not be borrowed for another
architecture (`operators/msa.rs` enforces it). SOL answers analytically.

An earlier H200 campaign collected BF16 QSA module, GEMM, MoE and GDN rows on
vLLM 0.31.0 and SGLang 0.5.21. They were not published: vLLM 0.31.0 is not a
queryable dataset version, so the vLLM lane needs a collection on the family's
current vLLM release before its rows can be published. SGLang prices QSA from
its own module table instead of these rows.

The QSA module prices the checkpoint's fused halves itself: the MSA op's
projection formula (Q, K+V, O, indexer-Q) carries two extra widths
(`output_gate_dim` / `indexer_k_dim`) for QSA's sigmoid output gate, which
shares `q_proj`'s weight, and the indexer K half of the fused `index_qk_proj`.
Both are charged inside the module the collector measures, so SILICON and
HYBRID — which return that measured latency — do not double-charge them. The
analytical indexer path still assumes an FP8 indexer; this checkpoint keeps it
in BF16, so the analytical graph alone under-predicts index time and the module
rows are the measured anchor.

Serving accuracy is not established, the FP8 routed-expert precision shares
the BF16 QSA rows by construction (no FP8 attention row exists or is
expected), and no power claim is made. The
[self-service guide](../fpm-self-service/implementation.md) owns campaign,
transport, validation and publication steps.

## Known limits

These are interim-model gaps measured on H200 (TP1–TP4) in #1073's held-out
step captures with MTP on and carried here as known limits, not regressions:
replay does not model them yet. #1073 already implements all six for SGLang
(step-validated); the verify-shape, draft-QSA and MoE-routing items carry over
to the vLLM port.

- **Fused input projections.** SGLang fuses `in_proj_qkvz` and `in_proj_ba` into
  one BF16 GEMM when both are unquantized and tokens ≤ 1024; the graph prices
  `ba` separately, which added about 153–214 µs per verify pass (36
  launch-floor GEMMs) in the captures, and the share grows with TP.
- **Verify shape.** Verify is priced as decode rows × the speculative factor.
  That misses the GDN multi-token verify kernel (decode rows put H200 TP2 GDN
  at about 4.6 ms vs 0.9 ms measured per verify) and the QSA indexer's switch
  from 256 to 16 CTAs per row at 33 rows (H200) / 37 rows (B200/B300), where
  serving steps about 4.4× and decode rows about 1.4×.
- **MTP draft QSA.** The draft reuses the target's token selection and skips
  the indexer, so pricing its QSA from target generation rows over-prices it
  about 2× in the captures (B200 TP1: 139 µs priced vs 80 µs measured per
  draft pass).
- **Hyper-connection blocks.** These are priced as synthetic GEMMs and
  elementwise ops. SGLang runs dedicated mHC mix/combine kernels whose count
  changes with token count (3 → 6 mix kernels at 28 tokens on B200); a measured
  module row tracks serving better, though even module rows run −20..−30 % on
  H200 in that data.
- **MTP MoE routing.** The MoE rows use the default routing distribution. With
  MTP, a request's verify tokens pick correlated experts: at 32 verify tokens
  serving touched about 72 distinct local experts vs 99 under `power_law_1.2`,
  and the power-law row read 173 µs per layer vs about 145 µs measured (H200
  EP2). #1073 collects verify MoE with a zipf(1.04) distribution fitted to
  serving routing.
- **Eager prefill host floor.** SGLang's eager (breakable-graph) prefill
  launches about 2000 kernels per forward at about 25 µs host cost per launch
  on H200, a CPU floor the op sum does not model. Adding it took #1073's
  held-out prefill error from 14.2 % to 6.2 % (mean of 8 cells) and is
  consistent with the TTFT gap in a single-stream serving capture.
