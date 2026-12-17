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

The analytical graph on this page is built for vLLM. SGLang has its own module
operations and memory layout, described in [SGLang execution](#sglang-execution),
which also covers the two NVFP4 checkpoints. TensorRT-LLM leaves the model out
of every plan in
[`collector/skips.py`](../../../python/aisim/collector/skips.py): neither the
pinned TRT-LLM nor the checkpoint has a QSA attention path, so there is no
silicon-true row to collect.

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

On vLLM the n-gram table is priced as **HBM residency sharded over TP**
(`num_embeddings / tp` rows per rank). SGLang prices the pinned-host default
and the flags below itself ([SGLang memory](#memory)). Both runtimes keep the
table in host memory by default, so a vLLM collection or serving run must pin
the flag, and an SGLang run that keeps the table resident must say so:

| Runtime | Flag |
| --- | --- |
| vLLM | `--engram-config '{"cpu_offload": false}'` |
| SGLang | `--no-ple-offload-embedding` |

Leaving the defaults keeps the whole table in pinned host memory — 102.4 GB in
BF16, 51.2 GB in the FP8 release — and breaks the memory identity between model
and process.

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

No vLLM Qwen3.8-Flash-Next operation rows are in `ai-dynamo/aisim-data` yet,
so SILICON and HYBRID raise the typed data miss for QSA on vLLM. SGLang reads
its own published module tables ([SGLang execution](#sglang-execution)).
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

These are gaps of the vLLM graph, measured on H200 (TP1–TP4) in SGLang's
held-out step captures with MTP on. The SGLang model implements all six
(step-validated, [SGLang execution](#sglang-execution)); the verify-shape,
draft-QSA and MoE-routing items carry over to a vLLM port.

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
  EP2). The SGLang model reads verify MoE rows collected with a zipf(1.04)
  distribution fitted to serving routing.
- **Eager prefill host floor.** SGLang's eager (breakable-graph) prefill
  launches about 2000 kernels per forward at about 25 µs host cost per launch
  on H200, a CPU floor the op sum does not model. Adding it took the SGLang
  model's held-out prefill error from 14.2 % to 6.2 % (mean of 8 cells) and is
  consistent with the TTFT gap in a single-stream serving capture.

## SGLang execution

Paths written `aisim-data-internal:evidence/...` in this section are in the
internal dataset `ai-dynamo/aisim-data-internal` at revision
`e3c3f8a68a02c4ff1ff64057063645151faad1d9`. They hold the derivations and
scripts behind this section's constants.

On SGLang, `Qwen4ExpForConditionalGeneration` (`qwen4_exp`) is priced by its
own module operations (`Qwen4ExpSglangModel`), modeled for SGLang
v0.5.23 ([`297e54fd105e974cdf401e5b4d20253a22c16f90`](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90))
with attention TP, MoE TP or EP over the same ranks, DP=PP=CP=1 and the
standard local-expert MoE. The checkpoints are gated under the Qwen Community
License and are not bundled: pass a local directory or a Hugging Face path.

| Checkpoint | Revision | Routed experts | MTP experts |
| --- | --- | --- | --- |
| `Qwen/Qwen3.8-Flash-Next-FP8` | `7fb48d708ca6cd8eeed8f4db0433be18af96984f` | FP8 block 128 | FP8 block |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | `7b719225242aacd3dbd3f9407468c2ee9a9d2594` | NVFP4 | BF16 |
| `nvidia/Qwen3.8-Flash-Next-NVFP4` | `fc694b54fb0174e0913e6adf86691ef85a4ead47` | NVFP4 | FP8 block |

Attention, Gated DeltaNet (GDN), shared-expert, router and hyper-connection
projections are BF16 in all three; AISim rejects a projection precision
override. The PLE n-gram table is FP8 E4M3.

### Layer stack

The 48 decoder layers alternate three GDN layers with one QSA layer. The GDN
and MoE blocks are Qwen3.5's (`QWEN35` family operations). Qwen3.8 differs in
four places:

| Component | Execution boundary | Data |
| --- | --- | --- |
| QSA attention | One `self_attention` call: fused QKV and output-gate projection, Q/K norm and partial RoPE, the replicated indexer (Q/K projection, compressed-key update, block top-k of `indexer_budget` tokens), sparse GQA attention and `o_proj`. The TP all-reduce is a separate operation. | `qwen38_module_perf.parquet`, component `qsa` |
| Hyper-connections | A read (`mix`) and a write (`combine`) around every attention, GDN and MLP block, plus one final `mix`. With attention DP, CP and expert parallelism all at 1, a write can hand the next read its norm (`combine_and_normalize`, `mix_prenormed`), except around the PLE layer and at the stack's first read. SGLang takes that fused pair only for one BF16 row on SM10x (the side-stream gate path); every other shape runs the plain calls, and AISim resolves the role per query. | `mhc_module_perf.parquet` rows with `architecture: Qwen4ExpForConditionalGeneration` |
| PLE | The forward of each `ple_layer_ids` layer on gathered n-gram rows: projections, grouped norms, gate and the dilated short convolution. Under TP the vocabulary-sharded gather is all-reduced first (a separate all-reduce operation). | `qwen38_module_perf.parquet`, component `ple` |
| Norms | The per-layer RMSNorms of Qwen3.5 live inside the hyper-connections and are not priced separately. | — |

The QSA and PLE tables are read only from the exact runtime version: earlier
versions, declared donors and other backends are not admitted. `SILICON`
requires rows for each operation's key; `HYBRID` prices a missing key at its
analytical bound, labeled `sol`; `EMPIRICAL` is unsupported. Within a key,
utilization is interpolated over the measured batch, prefix and work axes.

#### QSA indexer CTA switch and the longest request

The indexer's decode score kernel (`kernel_kernel`, `qsa/mqa.py`) runs 256
CTAs per query row below `ceil(SMs / 4)` rows and 16 from there on: 33 rows
on H200 (132 SMs), 37 on B200 and B300 (148) and 38 on GB300 (152). The system
specs carry no SM count, so AISim lists these four systems. A target decode
QSA query reads only `qsa` rows whose batch lies on the query's side of the
switch; beyond the last such row the boundary utilization holds. Other
systems, and the MTP draft decode, which skips the indexer, interpolate across
it.

Past the switch the kernel's time follows the batch's longest request rather
than its mean context. Optional `qsa_indexer` rows (phase `generation`, role
`target`) time the kernel alone, per call and layer. They are keyed like the
`qsa` rows but without the attention heads (`num_heads`, `num_kv_heads`,
`head_dim`), which the kernel does not read and the rows record as 0:

| Column | Meaning |
| --- | --- |
| `batch_size` | `R`, the query rows (4 per request for MTP verify) |
| `prefix` | `L_short`, the absolute KV length of all rows but one request's 4 |
| `x` | `L_long`, the absolute KV length of that request's 4 rows |
| `kernel_source` | the kernel's CTAs per row, `ctas16` or `ctas256` |

With them, at MTP `nextn` 3 each target decode QSA op (the verify and the MTP
draft extend, which runs the indexer) adds per layer

`max(0, idx(R, L_rest, L_max) - idx(R, L_mean, L_mean))`, with
`L_rest = max(0, (n * L_mean - L_max) / (n - 1))`

when `R` is at or past the switch. `R` is the op's query rows (verify:
requests times `nextn + 1`), `L_mean` the mean KV length the `qsa` rows are
read at, `L_max` the longest decode request's and `n = R / 4` the requests in
the rows' layout. `idx` is piecewise linear in `R` over rows on the same side
of the switch and over the triangular `(L_short, L_long)` grid, and holds the
boundary value outside them: 37 to 39 rows read 40, more than 512 rows read
512. The term is 0 without these rows, below the switch, without
per-request lengths and at any verify width other than 4.

Two choices keep the term from pricing what the `qsa` rows already price:

- `L_rest` keeps the layout's mean at the batch's: the long request's excess
  over the mean comes out of the other requests. Placing them at `L_mean`
  would price that excess, `4 * (L_max - L_mean)` KV tokens over the long
  request's rows, a second time: the `qsa` rows at the batch's mean already
  include it.
- Each grid `L_short` curve is measured only from `L_long = L_short` up. Where
  the next grid `L_short` lies above the query's `L_long`, `idx` interpolates
  toward the uniform point `(L_long, L_long)` on the diagonal between the two
  grid values' uniform rows. It does not read that next curve's first point,
  which would price a uniform length between 32768 and 131072 partly at
  `(131072, 131072)` and understate the term.

On a recorded B300 TP1 c24 verify step (24 requests, 96 query rows, mean past
KV 81087, longest 253313) the published B300 rows give 0.1058 ms per layer.
The term remains an approximation in these ways:

- The rows time one request's 4 rows at `L_long` and every other row at one
  `L_short`. A spread among the other requests, or several long ones, is
  priced as that layout.
- The term is measured only at `nextn` 3. The rows time 4 query rows per
  request, and the op sees only query rows, so `n` is `R / 4`. Reading the
  rows at another width would extrapolate that layout, so at any other
  `nextn`, and in plain decode, the engine passes no longest request and the
  QSA op prices the batch's mean KV length alone, as without these rows.
- Between grid points `idx` is piecewise linear. The kernel's 1-CTA-per-row
  step from `4 * SMs` rows (592 on B300) is not modeled.

B200 has no `qsa_indexer` rows. From the switch each of its target decode QSA
ops adds per layer, at every verify width,

`max(0, qsa(R_switch, L_max) - qsa(R_switch, L_mean))`

with `qsa` the op's own `qsa` rows read at the switch's 37 query rows. This is
a derivation, not a measurement, and the op reports its price as estimated.
It rests on the B300 rows, which share B200's SM count: one request at
`L_long` adds the same time from 40 to 512 query rows, so the term does not
grow with the batch. The `qsa` rows time every request at one length, and
their growth with the KV length at the switch stands in for the long request.
It prices the excess over `L_mean` rather than over `L_rest`, holds the sparse
attention and projections in that growth, and prices several long requests as
one. With `qsa_indexer` rows for B200 the measured term above replaces it.
Against SGLang servers on B200 it leaves the decode step 0 to 6 % short at 42
to 72 query rows, where the mean alone was 9 to 18 % short
([evidence](https://huggingface.co/datasets/ai-dynamo/aisim-data/blob/0dc6ececb81dc9bd6ed686a1c65ccc899b6d59e9/audit/qwen38-sglang-b200/qwen38-sglang-decode-step-b200/README.md#the-longest-request-term)).
A kernel profile of held requests on B200 shows one kernel carrying the step
(0.29 ms per decode step at 36 query rows with one 162k-token request, 2.57 ms
at 42), and a hold ladder at `nextn` 3 is priced within 6 %.

The per-request lengths come from the
`ForwardPassMetrics` lists `extend_lengths` and `past_kv_lengths` of a rank
without prefill tokens, one entry per query row like the operation-level
counters: a verify request's `nextn + 1` rows each at its length, one token
each. Replay's iteration pricing passes them for every decode-only rank when
the table has the rows and the deployment runs MTP at `nextn` 3, and on B200
at every verify width; its per-phase decode pricing passes only the mean and
gets no term. The AgentX step scorer's operation-level query
(`scripts/e2e_accuracy/agentx_learned.py`) packs a recorded decode step's
lists the same way.

SGLang offloads the PLE table to pinned host memory for a BF16 model on CUDA
and prefetches the next PLE layer's rows on a side stream during the previous
layer. AISim does not price that gather and keeps the table out of device
weights (`ple_host_table_bytes()` reports the per-rank host bytes).

### Deployment overrides

AISim reads two serving choices from the text config, the way SGLang resolves
them:

| Serving flag | Config field AISim reads | Default |
| --- | --- | --- |
| `--ple-offload-embedding` / `--no-ple-offload-embedding`, `--ple-offload-backend` | `ple_offload_embedding` (`false` = resident table), `ple_offload_backend` (`pinned` or `file`) — SGLang writes both onto the text config at load | pinned |
| `--mamba-ssm-dtype` | `mamba_ssm_dtype` (`text_config` first, then the root) | checkpoint value |

To model a deployment that overrides them, for example BF16 SSM state on
Blackwell or a resident PLE table, point `model` at a local copy of the
checkpoint config with those fields set.

### MTP (NEXTN)

With `nextn > 0` the generation graph adds the MTP head explicitly instead of
Qwen3.5's uniform `(nextn + L) / L` scaling. Each speculative round prices:

- the target layers at the engine's verify width `batch * (nextn + 1)`, their
  MoE with the [verify routing](#moe-routing-of-the-verify-forward). The
  GDN layers price SGLang's target-verify kernels from the `gdn_perf.parquet`
  verify rows at `batch` requests of `nextn + 1` tokens (see
  [GDN verification](#gdn-verification));
- one draft extend of the MTP layer (input fusion, hyper-connections, a QSA
  layer that runs the indexer, the MoE block) at the verify width, with LM-head
  logits for one token per request;
- the draft-extend CUDA graph's framework kernels that no module table
  covers (the capture of the extend's QSA top-k rows that the draft decodes
  reuse, the logits row gathers and softcap, copies) and its idle gaps;
- `nextn - 1` single-token draft decodes at `batch` tokens, whose QSA reads
  the selection the draft extend captured and skips the indexer (role
  `mtp_draft`), and the draft-decode graph's framework kernels (the selection
  lookup that replaces the indexer, the top-1 draft sampling, input and buffer
  copies) and idle gaps;
- once per decode iteration, the eager GPU work SGLang runs between the
  forwards (sampling, the GDN state commit, other kernels) and its host idle,
  outside every forward pass (see
  [Decode iteration outside the forwards](#decode-iteration-outside-the-forwards)).

The prefill adds one draft extend over the prompt. Each MTP forward also runs
the shared token embedding and its all-reduce and two pre-fusion norms. The
MTP layer's weights and its KV cache are counted; the embedding and LM head
are shared with the target and counted once.

On SGLang 0.5.23 two parts of the draft rounds are measured per-SKU op
constants, not table rows (seed-42 AgentX serving, measured per SKU with nsys;
the GB300 TP4 MTP cells and the `nextn` 2 cells with CUPTI):

- **Framework kernels and idle gaps**, per replay of the draft-extend graph
  and of the draft-decode graph: the exclusive time of the kernels no module
  op covers plus the idle time inside the graph window, minus the model's own
  small ops of that kind. Kernels inside a MoE block belong to the MoE op and
  are not counted. Measured at `nextn` 3, and at `nextn` 2 on B200 TP1 and
  GB300 TP1. Each decode iteration replays each graph once; the draft-decode
  graph runs all `nextn - 1` decodes in that replay. So a measured GPU and TP
  at another `nextn` derives each term from its nearest measured `nextn` (`nextn`
  2 below 3 where the deployment has `nextn` 2 ranges, else `nextn` 3): the
  draft extend as measured there, the draft-decode graph scaled by its draft
  decodes, `(nextn - 1) / (source nextn - 1)`. The prediction provenance notes
  such a term `not measured at this nextn; derived from the deployment's term
  at nextn N` (`, scaled by its draft decodes` for the draft-decode graph). On
  B200 TP1, measured at both depths, the rule prices the `nextn` 2 draft-decode
  graph at 47.5 us from the `nextn` 3 cell against 54.7 us measured. Another
  SGLang version or an unmeasured GPU or TP size counts the framework kernels
  instead (26 per draft extend, 8 at `nextn` 1 when SGLang skips the top-k
  capture, 8 per draft decode) at `mem_empirical_constant_latency`.
- **The draft decode's QSA call apart from its projection GEMMs** (sparse
  attention over the captured selection, K/V preparation, Q/K norm with RoPE,
  output gate, draft-graph QSA metadata), per decode and layer, linear in the
  draft's requests within each GPU's measured range and held at its ends
  outside. The projection GEMMs come from the GEMM table. The collector cannot
  time this call on its own: it runs only inside the draft worker, on the
  selection its draft extend captured. Without a measured cell the draft
  decode reads the target decode rows at a context of at most
  `indexer_budget`, which still hold the indexer stage the draft skips.

| System | TP | Draft extend graph (us) | Draft decode graph (us, both decodes) | Draft QSA attention (us per decode: base + per request, requests) |
| --- | --- | --- | --- | --- |
| `b200_sxm` | 1 | 67.7 | 94.9 | 14.02 + 1.268 r, 3-9 |
| `b200_sxm` | 2 | 64.1 | 86.2 | 15.73 + 0.192 r, 2-4 |
| `b300_sxm` | 1 | 78.2 | 105.1 at 9-12; 76.39 + 3.339 r at 2-8 (CUPTI); 81.8 at 1 | 8.14 + 1.809 r, 9-12; 17.97 + 0.827 r, 2-8 (CUPTI); 15.52, 1 |
| `b300_sxm` | 4 | 85.5 | 101.5 | 12.86, 1 |
| `gb300` | 1 | 63.8 | 72.9 | 16.47, 2 |
| `gb300` | 4 | 80.4 | 123.3 | 13.12, 1 |
| `h200_sxm` | 2 | 92.7 | 128.0 | 47.23 + 1.035 r, 7-14 |
| `h200_sxm` | 4 | 99.8 | 138.3 | 45.66 + 1.194 r, 7-10 |

B300 TP1 also has ranges below its nsys cell (9-12): 1 request from an nsys
capture (job 1807862, point 447135), and 2-8 requests from a CUPTI capture
through SGLang's torch-profiler window (job 1789062, point 447136, seed 42),
the pass-weighted least-squares line through its per-batch terms. The draft
decode graph term rises from 93.1 to 111.0 us over 2-8 requests under CUPTI;
only its step from CUPTI's own 9-12 level (114.8 us) is used, on the nsys
cell, so the line ends near the cell at 8 requests and starts at 83.1 us at 2.
The 1-request values come from a deployment with a BF16 KV cache, the others
from FP8 KV caches; the lookup does not key on the KV-cache dtype. The draft QSA under CUPTI matches the nsys cell at 9
and 12 requests, so it is used directly. The ranges meet between 1 and 2 and
between 8 and 9.

A cell is looked up by `nextn`, system and TP size only; the captures behind
the table above ran SGLang v0.5.23 at `nextn` 3 with each cell's serving EP
size, KV dtype and checkpoint, which the lookup does not check. The derivation
and per-batch medians are in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph/`.

At `nextn` 2 the draft-decode graph runs one decode, which carries the
graph's QSA metadata alone. Two deployments are measured there, with the same
derivation on CUPTI captures through SGLang's torch-profiler window (seed 42,
FP8 KV cache, HiCache, 3 draft tokens), each as one or more ranges of running
requests:

| System | TP | Requests | `nextn` 2 draft extend graph (us) | `nextn` 2 draft decode graph (us, one decode) | `nextn` 2 draft QSA attention (us per decode) | Capture |
| --- | --- | --- | --- | --- | --- | --- |
| `b200_sxm` | 1 | 1-22 | 85.3 | 54.7 | 17.38 + 1.003 r | job 3142950, point 447673 |
| `gb300` | 1 | 10-12 | 86.7 | 52.6 | 29.86 | job 2545227, point 447619 |
| `gb300` | 1 | 36-72 | 104.9 | 38.99 + 0.865 r | 50.78 at 36, 39.61 + 0.686 r at 37-72 | job 2544362, point 447621 |

A flat value is the pass-weighted median over the range's batches, a line the
pass-weighted least-squares fit. These terms are not flat in batch everywhere:
the GB300 draft decode term rises from 70.2 to 99.8 us over 36-72 requests
(a line) and the draft extend term from 92.8 to 106.0 us (kept flat, its
median). The GB300 draft QSA at 36 requests is its measured median, and its
line above is fitted to the batches above 36 only. Between the two GB300
ranges every term is **interpolated** linearly between its values at 12 and
36 requests; outside the ranges it is held at the nearest measured end. The
prediction provenance notes each graph term's ranges, for example
`draft_mtp_decode_glue: measured at 10-12 and 36-72 requests; interpolated
between them; held elsewhere`. Each traced graph window
lies within 5 % of the profiler-free FPM DeviceTimer median at every batch
with 10 or more steps in both, except one B200 draft-extend batch (2
requests, +5.6 %). An nsys capture of the B200 point (job 3144237, 14-22
requests) gives 82.6 and 57.2 us for the two graph terms and a draft QSA
line within -5.1..+1.4 % of the CUPTI one; it validates the B200 cells and
does not enter them.

At `nextn` 2 every other measured GPU and TP derives its draft graph terms
from its `nextn` 3 cells (the draft-decode graph at half, one draft decode
against two), as at any other `nextn`, and its draft decodes read the `nextn` 3
draft QSA cell above (measured with two draft decodes per graph). Every
`nextn` other than 2 and 3 reads the `nextn` 3 draft QSA cells too. The draft
QSA cell's depth comes from the op's `draft_nextn`; an op serialized without
it reads the `nextn` 3 cell. The derivation, the per-batch terms and the
script that prints these rows are in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-iteration-nextn2/`.

The GB300 TP4 cells come from an nsys-free CUPTI capture (job 2514194): SGLang
under nsys hangs at the capture-range start on GB300, so SGLang's
torch-profiler window traced the graphs through CUPTI instead, with the same
derivation on its batch-1 passes. On GB300 TP1 the method reproduces the nsys
draft extend term at 1.011x, the draft decode term at 1.064x and the draft QSA
cell at 1.010x, but not the verify term (0.719x: the tracers split kernel and
idle time differently), so the GB300 TP4 verify cell stays derived. The
draft decode agreement on GB300 TP1 comes from offsetting errors (framework
kernels +15.3 us, idle -10.6 us under CUPTI), and a TP1 calibration cannot
test waits that occur only at TP>1. The GB300 TP4 draft decode term (123.3 us
against 69.3 us derived) is framework-kernel time whose mechanism is not
isolated. On the seed-7 pairs the measured cells move the draft extend MAPE
from 7.26 to 4.26 % and the draft phase from 5.52 to 5.86 % (bias +5.65 %;
a what-if on the earlier build's scored pairs,
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph/cupti/whatif_seed7.txt`;
scoring the build with the measured cells gives 4.26 and 5.87 %,
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph/seed7/c3340d4fb_vs_83a068333.md`):
the derived cells scored better on the draft phase, and the measured cells
are kept for the draft extend. The capture is in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph/cupti/`.

Every GPU and TP not in the tables is unmeasured and counts its framework
kernels. The graph terms are reported with source `estimated`.

The **target-verify CUDA graph** has the same kind of term, once per verify
forward (`generation_verify_graph`): the exclusive time of the framework
kernels outside the module families (GEMM, MoE, GDN, mHC, QSA and PLE,
communication) plus the idle time inside the graph window, minus the model's
own small ops of that kind (embedding and norms: 147.7 to 156.3 us per cell),
from the same captures. Each `nextn` 3 verify cell below is nearly flat in
batch within its measured range; three deployments step with the batch and
are read by batch (below the table). On SGLang 0.5.23 at `nextn` 3, and at
`nextn` 2 on B200 TP1 and GB300 TP1 (below); a measured GPU and TP at another
`nextn` reads the term of its nearest measured `nextn` at the same running
requests (noted `not measured at this nextn; derived from the deployment's
term at nextn N`); elsewhere the verify forward has no such term. The GDN gated RMSNorm is a GDN kernel, so the
term leaves it out. Part of the idle lies between kernels of one MoE, mHC or
QSA block, which the module rows may already time: at most 55-135 us per
verify on Blackwell and 510-540 us on H200. The derivation, the per-batch medians and that bound are in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph/`.
The agg estimator's composed mixed steps price the verify graph term and the
two draft graph terms once per step that has decode requests, with the decode
work; a prefill-only composed step prices none of them.

| System | TP | Verify graph (us per replay) | Batch range |
| --- | --- | --- | --- |
| `b200_sxm` | 1 | 291.3 | 3-9 (407-430 at 7-9 in one capture; open) |
| `b200_sxm` | 2 | 290.3 | 2-4 |
| `b300_sxm` | 1 | 453.8 | 9-12 |
| `b300_sxm` | 4 | 258.9 | 1 |
| `gb300` | 1 | 267.1 | 2 |
| `gb300` | 4 | 267.1 | unmeasured: the GB300 TP1 value |
| `h200_sxm` | 2 | 926.9 | 7-14 |
| `h200_sxm` | 4 | 1008.2 | 7-10 |

On three deployments the `nextn` 3 verify term steps with the batch, so it is
read by batch instead of the cell: flat inside each range below,
interpolated between two and held at the nearest end outside them. The
prediction provenance notes the ranges, for example
`generation_verify_graph: measured at 1, 4 and 5-10 requests; interpolated
between them; held elsewhere`. On B300 TP1 the verify and draft decode notes
end with `; 1 request from a BF16 KV cache, the others FP8`.

| System | TP | Requests | `nextn` 3 verify graph (us per replay) | Source |
| --- | --- | --- | --- | --- |
| `h200_sxm` | 4 | 1 / 4 / 5-10 | 708.9 / 766.8 / 1008.2 | nsys jobs 6814299 (point 447795) and 6811043 (point 447796); 5-10 the cell |
| `b200_sxm` | 1 | 3 / 4 / 6 / 7-9 | 277.4 / 290.8 / 291.3 / 430.2 | the cell's nsys captures per batch; 7-9 their pass-weighted median, from the quiesced capture |
| `b300_sxm` | 1 | 1 / 2 / 3 / 4 / 5 / 6 / 7-12 | 263.3 / 362.9 / 367.2 / 375.9 / 365.2 / 377.4 / 453.8 | 1: nsys job 1807862 (point 447135); 2-6: the cell plus the step of CUPTI job 1789062 (point 447136) from its own 9-12 level; 7-12 the cell |

The H200 TP4 term rises by about 240 us of idle between 4 and 5 requests; no
capture holds 2-3 requests, which are interpolated. The B300 TP1 values at
2-6 requests use CUPTI only for the step, because the two tracers split the
verify graph's kernel and idle time differently. Its 1-request value comes
from a BF16 KV cache and the others from FP8 KV caches, whose verify graph
runs about 60 us of FP8 conversion and elementwise kernels (24 at 9-12
requests) that the BF16 capture does not; the lookup does not key on the
KV-cache dtype. So the 100 us between 1 and 2 requests mixes a real step,
the CUPTI step's error and the KV-cache dtype, which no capture separates. The derivation, the
per-batch terms and the script that prints these rows are in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph-by-batch/`.

At `nextn` 2 the verify graph term is read from nsys only: CUPTI splits the
verify graph's kernel and idle time differently from nsys (0.719x on GB300
TP1, above), so the `nextn` 2 CUPTI terms (B200 TP1 271.3 us, GB300 TP1 342.4
and 408.5 us) are not used. Ranges as for the draft graphs, interpolated
between and held outside:

| System | TP | Requests | `nextn` 2 verify graph (us per replay) | Source |
| --- | --- | --- | --- | --- |
| `b200_sxm` | 1 | 3-6 | 291.3 | the `nextn` 3 nsys cell's value (the pass-weighted median over 3-9 requests; `nextn` 3 itself prices 277.4-291.3 us by batch at 3-6 requests) |
| `b200_sxm` | 1 | 14-22 | 495.8 | nsys job 3144237, point 447673 (491.0-498.5 us per batch) |
| `gb300` | 1 | 2 | 267.1 | the `nextn` 3 nsys cell, at every batch |

The B200 TP1 term grows with the batch (its `nextn` 3 capture already shows
407-430 us at 7-9 requests), so it is interpolated between 6 and 14 requests;
the nsys window lies within -0.2..+3.0 % of the profiler-free FPM
DeviceTimer median at its batches. The GB300 TP1 term is **likely too low**
at `nextn` 2: no nsys capture measures it there, and its only `nextn` 2
evidence, CUPTI, gives 342.4 us at 10-12 requests and 408.5 us at 36-72
against 192.0 us at `nextn` 3 and 2 requests under the same tracer.

#### Decode iteration outside the forwards

SGLang times the three forwards of a decode iteration (draft decode graph,
target verify, draft-extend graph) separately, but the iteration's wall
(`FpmTiming`: first timed start to last timed end) also holds the eager GPU
work it runs between them and the GPU idle while the host launches that work.
With `nextn > 0` each decode iteration prices it once, as four operations
named `iteration_*` that belong to no forward pass, so the verify, draft and
draft-extend prices are unchanged and only the iteration grows:

- `iteration_verify_post_sampling`: the verify's speculative sampling
  (FlashInfer top-k/top-p renorm, the tree speculative sampling, softmax,
  argmax);
- `iteration_verify_post_state_commit`: the GDN state commit of the accepted
  tokens (the ReplaySSM compact commit, or the masked state and conv-window
  scatters of the other GDN lanes);
- `iteration_verify_post_other`: every other eager kernel there (index and
  copy kernels, the accept bookkeeping, the TP broadcast, eager rows between
  the forwards);
- `iteration_host_idle`: the GPU idle inside the wall.

Each kernel part is a fixed part plus a per-request part times the running
requests, held at 0 or more; the host idle is flat in batch. A cell is keyed by
`nextn`. All are measured on SGLang 0.5.23 at
`nextn` 3 per system and TP/EP size from the seed-42 AgentX serving captures
of the [MTP graph terms](#mtp-nextn) (nsys; GB300 with CUPTI through
SGLang's torch-profiler window), per decode iteration on rank 0:

- per batch size (running requests) with at least 5 traced iterations, the
  mean of each part's summed kernel time. Means, not medians: the H200 TP2/EP2
  state commit is bimodal (20-25 % of its iterations take 250-490 us). The
  per-request part is the median of the slopes from the smallest batch to
  each larger one, the fixed part the smallest batch's mean minus its batch
  times that. A negative slope is priced flat;
- the host idle is the median of the per-batch median idle. A batch is left
  out when its traced iteration lies more than 5 % from the profiler-free FPM
  (wall minus timed device time) at that batch; a batch the FPM has fewer
  than 50 steps of is kept unchecked (H200 TP2/EP2 at 14, H200 TP4/EP4 at 10,
  B200 TP1 at 8-9 requests). Only the checked batches would give 145.6 us
  instead of 126.8 (H200 TP2/EP2), 119.9 instead of 111.0 (H200 TP4/EP4) and
  127.6 instead of 128.4 (B200 TP1).

GB300 has one captured batch per cell, so its kernel parts take the
per-request parts of the B300 row at the same TP/EP size, labelled
"per-request part from B300 (same SM103 kernels)"; its fixed parts are
measured at its batch. The GB300 TP4/EP4 CUPTI capture stalls the host (about
940 us more idle per iteration than its FPM shows), so its idle is the FPM
median minus the traced kernels. That FPM is the flag-free seed-7 recapture,
the step scorer's held-out seed, so the GB300 TP4/EP4 seed-7 iteration score
is not held out; the seed-42 capture (run with a recipe environment flag)
would give 126.6 us. Values in us per decode iteration, `r` = running
requests:

| System | TP / EP | GDN verify lane, state | Sampling | State commit | Other | Host idle | Measured requests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `b200_sxm` | 1 / 1 | FlashInfer, BF16 | 278.0 + 25.90 r | 17.3 + 34.76 r | 53.9 + 2.16 r | 128.4 | 3-9 |
| `b200_sxm` | 2 / 1 | FlashInfer, BF16 | 293.4 + 23.91 r | 14.6 + 18.28 r | 76.0 + 1.21 r | 133.9 | 2-4 |
| `b300_sxm` | 1 / 1 | ReplaySSM, BF16 | 178.3 + 30.22 r | 18.2 + 49.01 r | 45.8 + 1.43 r | 107.0 | 9-12 (nsys) |
| `b300_sxm` | 4 / 4 | ReplaySSM, BF16 | 213.0 + 28.89 r | 9.8 + 12.99 r | 74.2 (flat) | 118.3 | 1-2 |
| `gb300` | 1 / 1 | ReplaySSM, BF16 | 216.6 + 30.22 r | 12.6 + 49.01 r | 60.0 + 1.43 r | 114.0 | 2; per-request part from B300 (same SM103 kernels) |
| `gb300` | 4 / 4 | ReplaySSM, BF16 | 214.8 + 28.89 r | 9.9 + 12.99 r | 78.5 (flat) | 124.6 (FPM minus kernels) | 1; per-request part from B300 (same SM103 kernels) |
| `h200_sxm` | 2 / 2 | ReplaySSM, FP32 | 283.1 + 37.96 r | 9.7 + 10.14 r | 58.1 + 1.32 r | 126.8 | 7-14 |
| `h200_sxm` | 4 / 4 | FlashInfer, FP32 | 247.2 + 41.74 r | 15.1 + 18.73 r | 65.6 + 1.09 r | 111.0 | 7-10 |

A cell applies only to a deployment whose GDN verify ops resolve to the cell's
verify lane (see [GDN verification](#gdn-verification)) with the cell's GDN
state dtype (`mamba_ssm_dtype`): the lane and dtype each capture served with.
The state commit is a different kernel per lane (ReplaySSM's compact commit
against the masked state scatters), and the other parts are not shown to be
lane-independent: on H200 TP2/EP2 the FPM wall minus device time at one
request is 540 us on the FlashInfer lane (c1) against 475-477 us on
ReplaySSM (c8, c12, c16; evidence `fpm_bybs.csv`). A
deployment that serves with `--enable-linear-replayssm-spec` must set
`linear_attention_replayssm_spec: true` (and any explicit decode or verify
lane) for its cell to apply; otherwise its terms are 0 and noted
`not measured on this GDN verify lane / state dtype; no term`. A deployment
that declares no GDN lane flag resolves to SGLang v0.5.23's defaults:

| Configuration without lane flags | Resolves to | Cell |
| --- | --- | --- |
| B200 TP1/EP1 or TP2/EP1, BF16 state | FlashInfer | yes |
| B200, FP32 state (also when the checkpoint declares no state dtype) | Triton | no |
| B300 or GB300, BF16 state | FlashInfer | no: needs `linear_attention_replayssm_spec: true` |
| H200 TP2/EP2, FP32 state | Triton | no: needs `linear_attention_replayssm_spec: true` |
| H200 TP4/EP4, FP32 state | Triton | no: needs `linear_attention_decode_backend: flashinfer` |

Outside its measured requests a cell is **extrapolated** linearly; batches
past the largest CUDA-graph size or the captured concurrency do not fail.
Against the profiler-free FPM wall minus device time (median per batch, every
batch with 50 or more steps of each cell's AgentX captures served on the cell's
lane and state dtype) the sum of the
four terms is within -2.5..+5.0 % inside the measured requests (H200 TP2/EP2
-1.2..+10.9 %, +10.9 % at 13 requests) and within -6.0..+9.7 % when
extrapolated, except H200 TP2/EP2 (+0.1..+18.8 %): its FPM steps up by about
100 us between 6 and 7 requests, so in the c8, c12 and c16 captures the cell
prices +10.4..+18.8 % (+50..+108 us per iteration) above it at 1-6 requests
and +11.3 / +10.5 % (+139 / +140 us) at 18 / 20 requests (see
[Limits](#limits)). The prediction provenance notes, once per priced cell,
`measured at <a-b> requests; extrapolated elsewhere` on its first
`iteration_*` operation.

B300 TP1 is measured at 9-12 requests (nsys); everywhere else it is
**extrapolated**, and against the profiler-free FPM over 1-24 requests it
prices -6.0..+3.7 %. A CUPTI capture of B300 TP1 over 2-29 requests (job
1789062) is not used: at 3-7 requests its kernels plus idle lie +5..+9 % above
the FPM, all of it kernel time (the idle matches), which fails the 5 %
closure rule fixed before the run. That capture shows a known non-linearity
the per-request part averages over: the sampling kernels step up by about
95 us between 14 and 15 requests and again between 16 and 17.

At `nextn` 2 (3 draft tokens) two deployments have their own cells, from
CUPTI captures through SGLang's torch-profiler window (seed-42 AgentX
serving, FP8 KV cache, HiCache, rank 0), GB300 TP1 as two ranges of running
requests. Every host idle here is the profiler-free FPM wall minus device
time minus the traced kernels, as for GB300 TP4/EP4 at `nextn` 3:

| System | TP / EP | GDN verify lane, state | Requests | Sampling | State commit | Other | Host idle | Capture |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `b200_sxm` | 1 / 1 | FlashInfer, BF16 | 1-22 | 271.0 + 24.20 r | 13.9 + 35.66 r | 65.7 + 0.78 r | 108.8 | job 3142950, point 447673 |
| `gb300` | 1 / 1 | ReplaySSM, BF16 | 2-12 | 124.5 + 26.36 r | 163.3 + 34.57 r | 19.4 + 4.11 r | 96.7 | job 2545227, point 447619 |
| `gb300` | 1 / 1 | ReplaySSM, BF16 | 36-72 | 495.4 + 16.95 r | -60.3 + 51.36 r | 60.2 + 0.71 r | 19.8 | job 2544362, point 447621 |

- B200 TP1 takes its kernel parts from the CUPTI bucket means, by the `nextn`
  3 method. Its traced iteration fails the 5 % FPM closure at 1-3, 6 and 7
  requests through its idle, so the traced idle (148.5 us) is replaced by the
  FPM-implied one. An nsys capture of the same point (job 3144237) validates
  the kernels: at the 14-22 requests it covers, each kernel type and the
  kernel union lie within -4.1..+0.5 % of the CUPTI bucket means (batches
  with 10 or more iterations in both), and its in-span idle lies 16-30 us
  below the CUPTI idle, the part the row replaces. At 1-13 requests the row
  rests on the CUPTI per-request parts.
- GB300 TP1 at 2-12 requests: the trace of point 447619 holds 10-12 requests
  only, so the iteration total is the point's profiler-free FPM (its first
  300 s, before any trace window) fitted as a line over 2-12 requests
  (403.9 + 65.05 us per request). Less the host idle, it is split among the
  kernel parts by their shares of the traced kernel time at 11-12 requests
  (sampling 40.5 %, state commit 53.1 %, other 6.3 %). The prediction
  provenance notes these kernel parts as apportioned from the FPM.
- GB300 TP1 at 36-72 requests: the kernel parts by the `nextn` 3 method. The
  trace closes against the FPM, but the profiler adds 74-108 us per
  iteration inside its windows, most of the 127.6 us traced idle, so the idle
  is FPM-implied. The state commit's fixed part is negative (a line through
  36-72 requests); each kernel part is held at 0 or more.
- Between 12 and 36 requests each GB300 part is **interpolated** linearly
  between the two rows' values at 12 and 36 requests; below 2 and above 72
  requests it is **extrapolated** along the nearer row.

The prediction provenance notes the ranges once, for example `measured at
2-12 and 36-72 requests; interpolated between them; extrapolated elsewhere`.
Against the profiler-free FPM wall minus device time (every batch with 10 or
more steps) the sum of the four terms prices B200 TP1 -3.0..+5.0 % at 1-22
requests and -2.8..+0.1 % at 23-26, and GB300 TP1 -2.0..+1.9 % at the
measured requests of both points, -5.3..-0.5 % interpolated (13-31 requests
of point 447621) and +1.8 % at 1 request. The per-bucket tables, the FPM
tables, the nsys validation and the script that prints these rows are in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-iteration-nextn2/`.

A deployment with a cell at another `nextn` only (same system, TP/EP size, GDN
verify lane and state dtype) reads its cell at the nearest measured `nextn`
(the lower on a tie) at the same running requests, noted `not measured at this
nextn; priced from the deployment's cell at the nearest measured nextn`: this
work runs once per iteration at every depth, and on B200 TP1, measured at both
depths, the `nextn` 3 cell prices a `nextn` 2 iteration at +3.7..+3.9 % of the
`nextn` 2 cell over 1-22 requests. It is a derivation, not a measurement.
Every other system, TP/EP size, GDN verify lane, state dtype or SGLang version
has no such term (0 ms), and the prediction provenance notes each
`iteration_*` operation with why: `not measured on this GDN verify lane / state
dtype; no term` when the system and TP/EP size have a cell on SGLang 0.5.23
and the deployment's GDN verify lane resolves to
another lane or its state dtype differs, else `not measured for this system,
TP/EP size, SGLang version or nextn; no term`. The GB300 `nextn` 3 kernel
parts are noted "per-request part from B300 (same SM103 kernels)" and the
GB300 TP4/EP4 and both `nextn` 2 host idles "host idle from the FPM wall minus
the traced kernels".
Under SOL the terms are 0. The agg estimator's composed mixed steps price
them once per step that has decode requests, at its decode requests; a
prefill-only composed step prices none. The derivation, the per-batch tables,
the FPM comparison and the held-out step scores are in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-iteration/`.

A step scorer that splits a decode iteration into its forward passes by
operation name must count the `iteration_*` operations in the whole
iteration only; the SGLang step scorer does so from ai-dynamo/aisim#1103
on. An earlier scorer finds them in no forward pass and reports every
forward pass as unavailable.

#### MoE routing of the verify forward

With `nextn > 0` every decode forward is a target verify, and the routed-expert
MoE of the 48 decoder layers (`generation_gdn_moe` and `generation_full_moe`,
inside the `generation_*_moe_overlap` operations) reads the `moe_perf` rows of
distribution `zipf_1.04`. On the FP8 checkpoint the MTP layer's MoE in the
draft extend (`draft_mtp_extend_moe`) reads them too. Every other MoE keeps the
collector's default `power_law_1.2`: the prefill (`context_*_moe`), decode
without MTP, the MTP draft prefill and draft decodes (`draft_mtp_prefill_moe`,
`draft_mtp_decode_moe`), and the MTP draft extend on the NVFP4 checkpoints. A
non-default `workload_distribution` on the model configuration is kept.

At 1 to 64 tokens the Triton and FlashInfer TRT-LLM MoE kernels are bound by
expert-weight reads, so their time follows the distinct experts each EP rank
holds. Serving's counts follow Zipf routing with `s = 1.04` at every verify
batch (RMS error 1.9 experts); no power-law exponent of the collector reaches
them. At H200 TP2/EP2, batch 8 (32 tokens), the published `zipf_1.04` row is
148.5 us per layer, the `power_law_1.2` row 176.5 us and serving's full MoE
span 147.4 us (mean).

Serving's expert recorder did not record the MTP layer's draft passes, so the
MTP layer is checked against nsys instead. On H200 (FP8 block experts, TP2/EP2
and TP4/EP4, batches 7-14) the `zipf_1.04` rows price the MTP layer's MoE in
the draft extend, which runs `nextn + 1` tokens per request as the verify does,
from 10 % below to 4 % above its nsys time; the `power_law_1.2` rows are 2-27 %
above. For the single-token draft decodes the `power_law_1.2` rows are 10 %
below to 11 % above nsys and the `zipf_1.04` rows 11-23 % below, so the draft
decodes keep the power law. The NVFP4 checkpoints keep
`power_law_1.2` for the MTP layer, unchecked: their MTP experts are FP8 or BF16,
and no `zipf_1.04` rows exist in those quantizations. The fit, the swap test,
the MTP-layer check and the H200 measurements are in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-moe-zipf-routing/`;
[MoE workload sampling](../collector/moe-sampling.md#zipf-routing) describes the
draw.

The rows came in `ai-dynamo/aisim-data` commits
`110914c60a61b39810100c115666dc84cda4675b` (H200) and
`257447fcdd891ec901f069109ce105c7af989eb8` (Blackwell), on SGLang v0.5.23 at
the token counts 1, 2 and 4 to 64 in steps of 4:

| System | Routed experts | `moe_tp` / `moe_ep` | Serving cells | MoE runner |
| --- | --- | --- | --- | --- |
| `h200_sxm` | FP8 block | 1 / 2, 1 / 4 | TP2/EP2, TP4/EP4 | Triton |
| `b200_sxm` | NVFP4 | 1 / 1, 2 / 1 | TP1, TP2 | FlashInfer TRT-LLM |
| `b300_sxm`, `gb300` | NVFP4 | 1 / 1, 1 / 4 | TP1, TP4/EP4 | FlashInfer TRT-LLM |

Rows above 64 tokens (72, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
448 and 512) exist for the layouts whose serving cells verify more than 16
requests at once: `h200_sxm` FP8 block 1 / 2 (commit
`c35bf006f7e53507c30f82945d75ee3eef02f5e9`) and NVFP4 1 / 1 on `b200_sxm`,
`b300_sxm` and `gb300` (commit `843977fb42ef1a68056b05ac045369769945bb7f`).
They were appended; the rows up to 64 tokens are unchanged. The same jobs
re-measured those rows: every re-measured row is within 5 % of the published
one, with a median difference of 0.6-2.0 % per system. Every re-measured H200
row and the GB300 rows at 36-64 tokens ran 1.5-4 % faster than the published
ones, so the appended rows there may sit that much low against the rows below
them. The draw above 64 tokens has no serving check: an
AgentX concurrency-24 run on H200 TP2/EP2 had too few verify forwards above 60
tokens to test it. The `gb300` NVFP4 1 / 4 rows above 64 tokens were
appended later (commit `7b6a96fbdddce7a896abafb7811ad32830605d4c`), again
leaving the rows up to 64 tokens unchanged. The other layouts (`h200_sxm`
1 / 4, `b200_sxm` 2 / 1 and `b300_sxm` 1 / 4) still end at 64 tokens; the
end-to-end replays of their serving cells run at most 9 requests at once.

Above the largest collected token count of a layout (64 tokens, batch 17 and
more at `nextn` 3, for the layouts without the larger rows) the verify MoE is
not priced. Holding the 64-token utilization and
scaling with the roofline, as other MoE curves do, would keep the verify MoE
near its 64-token value, because that roofline is bound by the weight reads and
barely grows (H200 TP2/EP2: 202.6 us at 64 tokens, 202.9 us at 128, where the
`power_law_1.2` rows rise from 261.8 to 298.7 us); it under-priced the layer by
25-45 % there. Under `SILICON` and `HYBRID` such a query is an error at query
time (see **Missing rows**). Between collected token counts the rows are
interpolated as before. Larger verify batches need `zipf_1.04` rows beyond 64
tokens.

**Busiest rank.** Like a power-law row, each `zipf_1.04` row times EP rank 0
after the collector swaps the busiest rank onto it (for Zipf the rank with the
most distinct experts, for the power law the most tokens), so a row is the time
of the rank that bounds the layer. At 32 tokens that rank holds 75.1 distinct
experts at EP2 (serving's busiest rank: 75.0) and 40.8 at EP4 (40.6). AISim
prices the row as is, with no imbalance factor on top. With attention DP 1 the
per-iteration query has one rank.

**Missing rows.** `zipf_1.04` is read only from its own rows at the exact
precision, shape and `moe_tp`/`moe_ep` layout: no `uniform` fallback, no other
distribution or shape, no estimate. Every layout outside the table above is
therefore unsupported for MTP decode and aggregated workers until `zipf_1.04`
rows are collected for it: for example B200 TP4, H200 without expert
parallelism (`moe_ep` 1) and the FP8 checkpoint on Blackwell. Under `SILICON`
and `HYBRID` the forward-pass model reports such a worker not ready at
construction, with an error that names the missing slice (precision,
distribution, shape and layout) and says the layout is unsupported until those
rows are collected. A prefill worker and a decode without MTP do not read
these rows.

A layout that has rows can still be queried above its largest collected
token count, which readiness cannot know at construction. Under `SILICON` and
`HYBRID` that query raises an error naming the distribution, the layout, the
queried tokens and the largest collected tokens; the step is unsupported until
rows above that count are collected. No utilization is held flat beyond the
rows and no other distribution stands in. `SOL` is unchanged: the distribution
does not enter the MoE roofline. `EMPIRICAL` estimates from the utilization of
the `zipf_1.04` rows; above the largest collected token count it holds that
count's utilization and scales with the roofline, reported as `empirical`.

### GDN input projections

SGLang fuses the two GDN input projections, `in_proj_qkvz` and `in_proj_ba`,
when both are unquantized BF16 without bias (`Qwen3_5GatedDeltaNet`
`finalize_fused_in_proj` in `srt/models/qwen3_5.py`, which `qwen4_exp.py`
reuses). The GDN projections are BF16 in all three checkpoints. On CUDA,
`_forward_input_proj` then runs one GEMM over the concatenated weight for a
forward of at most 1024 tokens, and the two projections as separate GEMMs
above 1024 tokens, where the merged GEMM is about 10 % slower. Verify, decode
and prefill forwards of up to 1024 tokens therefore launch one input-projection
GEMM per GDN layer: nsys of SGLang v0.5.23 serving on B200, B300, GB300 and
H200 shows 36 per verify forward and no separate `in_proj_ba` kernel.

AISim mirrors this switch with one `TokenSwitch` operation named
`<phase>_gdn_in_proj_gemm`: up to 1024 tokens it prices one BF16 GEMM with
N = N(`in_proj_qkvz`) + N(`in_proj_ba`) and K = hidden size; above, it sums the
two separate GEMMs. Both branches hold the same weights (the engine rejects a
switch whose branches differ), so resident memory does not change. The
[prefill host floor](#prefill-host-floor) is unchanged: its launch counts were
measured on serving, which already fuses at up to 1024 tokens.

The switch reads the token count the step is priced at, which can differ
from the forward's:

- A composed mixed step switches on its combined token count, prefill plus
  `gen x (nextn + 1)` verify tokens. That is an approximation: with MTP, SGLang
  runs the prefill and the verify as separate forwards, each with its own
  switch. When the prefill is at most 1024 tokens but the combined count is
  above, AISim prices both parts unfused, so the step carries the gap between
  the two-GEMM and fused prices at the combined count (the step up at 1025
  tokens described below). That error has not been measured on a composed
  step.
- A prefill-only step of `n` requests from forward-pass metrics is priced at
  `n x floor(tokens / n)` tokens (the per-request mean, as for every model), so
  up to `n - 1` tokens above 1024 still take the fused GEMM. Three requests
  with 1025 tokens are priced at 1023, where SGLang runs two GEMMs.

The merged widths (4120, 8240 and 16480 at K = 2560 for TP 4, 2 and 1) are
interpolated in N between base-grid widths of the BF16 GEMM table, because
the collector has not measured them. That prices the merged GEMM about 0.6 %
above `in_proj_qkvz` alone, and near 1024 tokens at 0.75-0.91 of the two
separate GEMMs, where SGLang's switch implies about 1. Every prediction
steps up at 1025 tokens: on B200 TP2 this operation is 1.12 ms per forward at
1024 tokens and 1.37 ms at 1025 tokens, a step of 0.25 ms with two parts:

- About 0.17 ms is the merged GEMM priced low at up to 1024 tokens: the two
  GEMMs would be 1.29 ms at 1024 tokens.
- The other 0.08 ms is the separate `in_proj_qkvz` GEMM's own rise from 1.116
  to 1.192 ms between 1024 and 1025 tokens. That is measured kernel
  behaviour, not a pricing error: the BF16 GEMM table holds measured rows for
  this shape at both 1024 and 1025 rows.

These are one-request prefills at c3340d4fb on op data `257447fc`
(`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph/gdn-in-proj-fusion/switch_step.py`,
output in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph/gdn-in-proj-fusion/switch_step.txt`).
The exact merged widths are in the collector's
`Qwen4ExpForConditionalGeneration` GEMM row but not yet collected.

### GDN verification

SGLang verifies the drafts with one TARGET_VERIFY forward over `nextn + 1`
tokens per request. Its GDN layers do not run the decode kernels: each layer
splits the projections (`fused_qkvzba_split_reshape_cat_contiguous`), updates
the convolution over the draft tokens (`causal_conv1d_update`) and runs the
recurrence of the verify lane. The GDN convolution and recurrence operations of
the MTP decode graph are therefore verify operations that sum those rows, as
the [linear-attention kernel lanes](../configuration.md#linear-attention-kernel-lanes)
describe. The serving configurations resolve as follows:

| System | TP | State | Serving flags | Verify recurrence |
| --- | --- | --- | --- | --- |
| `b200_sxm` | 1, 2 | BF16 | `--linear-attn-decode-backend flashinfer` | `flashinfer_gated_delta_rule_mtp` (TP2 adds `fused_qkv_split_gdn_prefill`) |
| `b300_sxm`, `gb300` | 1, 4 | BF16 | `--enable-linear-replayssm-spec --linear-attn-verify-backend triton` | `gdn_replayssm_spec_decode` |
| `h200_sxm` | 2 | FP32 | `--enable-linear-replayssm-spec` | `gdn_replayssm_spec_decode` |
| `h200_sxm` | 4 | FP32 | `--linear-attn-decode-backend flashinfer` | `flashinfer_gated_delta_rule_mtp` and `fused_qkv_split_gdn_prefill` |

Set `linear_attention_decode_backend`, `linear_attention_verify_backend` and
`linear_attention_replayssm_spec` to match, and `linear_attention_prefill_backend`
when the deployment passes `--linear-attn-prefill-backend`: an explicit
FlashInfer verify beside a Triton decode verifies on FlashInfer only after a
FlashInfer prefill, as in SGLang. Each verify convolution cell holds a
`causal_conv1d_update` row per state dtype (the collector times it in each
dtype's case); a BF16 deployment reads the BF16 row and an FP32 one the FP32 row,
whatever their order in the table. Rows exist for SGLang 0.5.23 on these
four systems, at 1-64 requests (SGLang's speculative CUDA-graph batch sizes),
widths 3 and 4 (`nextn` 2 and 3) and 16, 8 and 4 key heads (TP1, TP2, TP4). Other
batches and widths are interpolated or held at the nearest measured utilization.
A shape or lane without verify rows keeps the decode pricing, reported as
`estimated`. The gated RMSNorm (`_layer_norm_fwd_1pass_kernel`, 61-87 us per
verify across the captured cells) runs inside the verify graph and is not
priced. The state commit after the verify (the mamba-state scatter, or with
ReplaySSM spec-verify the compact commit) runs after the verify graph, outside
the step the FPM timer measures, so it belongs to the iteration, not the
verify step.

### Prefill host floor

SGLang runs an MTP prefill (target extend and draft prefill) as a breakable
CUDA graph by default on CUDA, with about 1,500-1,850 eager kernel launches
between the graph segments, so a short prefill waits on the host. The last prefill op is a
host floor `H`: the launches per prefill forward times the host time of one
launch. Both were measured on SGLang v0.5.23 for each system and TP/EP size
(on B200, B300 and GB300 a forward below 128 new tokens per request makes
about 180 fewer launches; the H200 count does not change). The host time of
one launch is the FPM wall divided by the launches, median over the
single-request benchmark shapes (32, 128 and 512 new tokens) that are
host-bound, with the GPU busy under half the forward in at least half of
their forwards. Single-request shapes are used because serving prefills
are 92 % single-request (AgentX seed 7, 18 serving points: 91.9 % one
request, 7.0 % two, of 12,308 prefill forwards). B300 TP4/EP4 has no host-bound shape, as rank 0's
GPU spins in collectives on every shape, so it takes the median of all its
shapes. The H200 values rest on one 128-token shape per cell whose GPU is
busy for about half of the wall, so they are upper bounds.
The engine prices the prefill as `max(G + 0.182 H, H)`, where `G` is the GPU
time of the other prefill ops; the floor op reports the difference from `G`.
A host-bound prefill hides its GPU work behind the launches. A GPU-bound one
leaves 0.182 of the host time exposed: measured as `(W - G) / H` (FPM wall,
nsys kernel union on rank 0) on 12 GPU-bound TP1 benchmark shapes, 2048 and
4096 new tokens x 1 and 2 requests. The per-GPU medians are close (B200
0.174, B300 0.185, GB300 0.177), so one value serves every GPU; 0.182 is the
mean of the 12 shapes. TP>1 shapes are left out because rank 0's GPU spins in
collectives there, so its busy time is not compute. H200 has no TP1 serving
cell and uses the same value.

| System | TP / EP | Launches (< 128 / >= 128 tokens) | Host us per launch | Shapes used |
| --- | --- | --- | --- | --- |
| `b200_sxm` | 1 / 1 | 1511 / 1695 | 20.4 | single-request, host-bound |
| `b200_sxm` | 2 / 1 | 1632 / 1816 | 25.0 | single-request, host-bound |
| `b300_sxm` | 1 / 1 | 1575 / 1759 | 23.8 | single-request, host-bound |
| `b300_sxm` | 4 / 4 | 1660 / 1844 | 26.7 | all (none host-bound) |
| `gb300` | 1 / 1 | 1539 / 1723 | 34.5 | single-request, host-bound |
| `gb300` | 4 / 4 | 1663 / 1847 | 37.3 | single-request, host-bound |
| `h200_sxm` | 2 / 2 | 1469 | 25.9 | single-request, host-bound (upper bound) |
| `h200_sxm` | 4 / 4 | 1469 | 28.5 | single-request, host-bound (upper bound) |

The per-shape measurements and the script that recomputes this table and
the exposed share are in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-prefill-host-floor/`.

These launch counts were captured without `--cuda-graph-backend-prefill`,
which SGLang v0.5.23 resolved to `breakable` for these deployments; nsys
shows graph launches in every prefill forward. The deployment's
[`engine.cuda_graph_backend_prefill`](../../replay/engine/README.md#prefill-cuda-graph-backend),
set only to the backend the deployment resolved to, selects the table.
`breakable` reads the table above. `disabled` (also set by
`--disable-cuda-graph` or `--disable-prefill-cuda-graph`) reads an eager
table, measured with `--cuda-graph-backend-prefill disabled` on the same
launch-cost harness. It has one row, B200 TP1: 2,971 launches below 128 new
tokens and 3,008 at or above, at 40.0 us per launch (FPM walls 151.2, 120.4
and 108.3 ms at 32, 128 and 512 tokens, all host-bound; no graph launch in
any forward). That is about 120 ms per single-request prefill against 34.6 ms
with the breakable graph: the eager forward makes about as many launches as
the breakable one replays inside its graphs (3,077 at 128 tokens), but each
costs about twice the host time. Other deployments with `disabled` read the
table above, labelled.
`full` is not measured and reads the table above, which over-prices it: a
full prefill graph launches far fewer kernels. An unset backend reads the
table above. Each value that reads the table above without being
`breakable` is labelled in the prediction provenance and its floor has
source `estimated`. An eager row keeps the exposed share 0.182, measured with
the breakable graph.

Any other system, TP/EP size or SGLang version, and a prefill without MTP,
get no floor. The agg estimator's composed steps pay the floor of their
prefill, computed on the prefill-only GPU time, with or without decode
requests (SGLang MTP runs the eager prefill and the graphed decode as
separate forwards). Such a composed step still prices its decode requests at
their marginal cost inside the prefill forward, not as a separate graphed
decode forward, so it is a lower bound at more than one request. A
forward-pass rank that mixes prefill and decode prices no floor; SGLang MTP
never schedules one. AFD rejects it. The calibration ran single-request
forwards without a cached prefix, so the 128-token switch is applied to the
new tokens per request. On B200 TP2 a two-request forward makes about 105
fewer launches; the single-request count is used.

### Memory

Per token, each QSA layer (and the MTP layer when `nextn > 0`) stores full K/V
for its rank's KV heads plus one compressed indexer key per
`indexer_compress_ratio` tokens. Each request also holds the GDN recurrent and
convolution state (in the checkpoint's `mamba_ssm_dtype`), the PLE
convolution state and n-gram context, and the QSA pending-key ring. The per-sequence byte estimate
excludes speculative GDN verification buffers. The batch capacity estimate
reserves them as described below. The vision tower is loaded for
text-only serving unless the checkpoint is language-model-only, so its weights
are resident.

SGLang reserves a recurrent-state pool and speculative state buffers before it
sizes the GPU KV pool. `kv_cache.capacity: {type: default}` reserves them too
(see [KV cache capacity reservation](../memory.md#kv-cache-capacity-reservation)):
on four recorded B200 logs it is 1.3 % to 3.4 % above the pool the server
allocated. A replay of a recorded run should pass the measured pool as
`capacity: {type: fixed, blocks: ...}`. `--max-mamba-cache-size` is not an
engine field; for a what-if with that flag,
[the B200 capacity study](https://huggingface.co/datasets/ai-dynamo/aisim-data/blob/0dc6ececb81dc9bd6ed686a1c65ccc899b6d59e9/audit/qwen38-sglang-b200/qwen38-sglang-kv-pool-b200/README.md)
has a pool model fitted to four B200 server logs (within 0.5 %, and within
0.3 % of twelve later pools).

### Limits

- Text only; the vision tower contributes memory, not timing.
- Replay bounds prefix reuse by KV tokens. An SGLang server can reuse a prefix
  only where it still holds a recurrent-state checkpoint, and its state pool
  can fill before its KV pool does. On B200 runs that cap
  `--max-running-requests` below the concurrency with a 192-slot state pool,
  no host cache and SGLang's default checkpoint settings, the server's cache
  hit rate was 4.2 to 8.1 points below replay's prefix reuse, which put
  replay up to 28 % too high on p90 interactivity and up to 3.2 times too low
  on p90 TTFT. The same configs with
  `--hybrid-cache-checkpoints-level 2 --mamba-track-interval 262144 --strip-thinking-cache`
  or with a host cache are within 0.9 points of replay's reuse, and replay is
  within 2 % of the flagged runs on interactivity and throughput
  ([evidence](https://huggingface.co/datasets/ai-dynamo/aisim-data/blob/0dc6ececb81dc9bd6ed686a1c65ccc899b6d59e9/audit/qwen38-sglang-b200/qwen38-sglang-prefix-reuse-b200/README.md)).
  Replay's results therefore stand for a server that sets these flags or has
  a host cache. With a host cache and the default settings the server still
  drops a conversation's checkpoints after 7 to 11 minutes (GPU and host
  state slots over the rate it writes them), and a request that returns
  later reads nothing from the cache; replay keeps most of that prefix. A
  conversation whose cache hit falls behind the end of its previous prompt
  stays behind on such a server in about 84 % of its next requests, until
  one prefills a full `--chunked-prefill-size` chunk (replay: 14 %), which
  costs 180 to 290 prefilled tokens per request. The flags above recover the
  first and halve the second; on two measured pairs with a host cache and 20
  and 24 running requests they raised p90 interactivity by 0.8 % and 2.7 %.
  A smaller `--max-mamba-cache-size` shortens that time: with 160 slots and
  a 150 or 200 GB host cache the pools held 4.2 to 4.9 minutes of
  checkpoints, under the AgentX client's 300 s idle cap; the server's hit
  rate was 4.1 to 5.2 points below replay's reuse and replay was 25 to 42 %
  too high on p90 interactivity. The evidence has two fitted lines that
  give this time for a config from replay's request rate and KV pool before
  it is run; replay does not apply them.
  The
  native
  [`sglang.mamba_cache`](../../replay/engine/kv-cache.md#native-sglang-mamba-checkpoints)
  state pool does not cover speculative decoding or HiCache.
- On B200 TP1 the decode step is priced within 6 % of SGLang servers up to 8
  running requests and, with the derived
  [longest-request term](#qsa-indexer-cta-switch-and-the-longest-request),
  within 8 % from 14 to 24 at `nextn` 2. Not priced: a batch runs on the CUDA
  graph of the next captured batch size, and at `nextn` 2 the step from 10 to
  12 requests is about 0.9 ms larger than its neighbours
  ([evidence](https://huggingface.co/datasets/ai-dynamo/aisim-data/blob/0dc6ececb81dc9bd6ed686a1c65ccc899b6d59e9/audit/qwen38-sglang-b200/qwen38-sglang-decode-step-b200/README.md)).
  Replay's p90 interactivity was 7 to 9 % too high on one-hour AgentX runs
  with 12 to 24 running requests and 10 % on the published concurrency-24
  point, and from 3 % under to 11 % over on twelve later runs with 12 to 32
  running requests; read it as up to 11 % too high from 12 running requests.
  Most of
  that is prefix reuse, not the step: those servers prefilled about a fifth
  more uncached tokens per request than replay, and with replay's reuse set
  to the server's it was within 4 %
  ([evidence](https://huggingface.co/datasets/ai-dynamo/aisim-data/blob/0dc6ececb81dc9bd6ed686a1c65ccc899b6d59e9/audit/qwen38-sglang-b200/qwen38-sglang-prefix-reuse-b200/README.md#host-cache-runs-at-12-to-24-running-requests)).
- `--qsa-indexer-dtype` is not expressible: AISim models the BF16 indexer.
  The deployment overrides above are config fields, not yet canonical
  configuration fields.
- Unset GDN kernel lanes resolve SGLang's defaults for the system and the SSM
  dtype, assuming SGLang's default chunked prefill size and CUDA 13 on SM10x
  (see [Linear-attention kernel lanes](../configuration.md#linear-attention-kernel-lanes)).
  Model a deployment that passes `--linear-attn-prefill-backend` or
  `--linear-attn-decode-backend` with `linear_attention_prefill_backend` or
  `linear_attention_decode_backend`.
- `--linear-attn-verify-backend` and `--enable-linear-replayssm-spec` map to
  `linear_attention_verify_backend` and `linear_attention_replayssm_spec`,
  which select the [GDN verification](#gdn-verification) lane.
- `--cuda-graph-backend-prefill` maps to `cuda_graph_backend_prefill`. The
  breakable prefill graph is measured, and the eager prefill (`disabled`) on
  B200 TP1 only: B200 TP1 with `disabled` reads its eager row, and every other
  deployment with `disabled` reads the breakable row, labelled. `full` is not
  measured and reads the breakable row, labelled (see
  [Prefill host floor](#prefill-host-floor)).
- QSA verification is priced as `nextn + 1` decode tokens per request; its
  shared-KV verify kernel has no width channel.
- The time between two decode iterations (after one iteration's wall and
  before the next one's, about 60-130 us on SGLang 0.5.23, about half of it
  eager kernels) is not priced; the
  [decode iteration terms](#decode-iteration-outside-the-forwards) cover the
  wall only.
- The H200 TP2/EP2 decode iteration terms over-price at low batch: against
  the profiler-free FPM wall minus device time they price +10.4..+18.8 %
  (+50..+108 us per iteration) at 1-6 requests in the c8, c12 and c16
  captures, where about 80 % of the c12 decode steps run, because its FPM
  steps up by about 100 us between 6 and 7 requests and the cell is measured
  at 7-14. Inside the measured range they reach +10.9 % (+110 us) at 13
  requests, and extrapolated +11.3 / +10.5 % (+139 / +140 us) at 18 / 20
  requests.
- The decode iteration terms are measured at `nextn` 3 per system, TP/EP size,
  GDN verify lane and state dtype, and at `nextn` 2 on B200 TP1 and GB300 TP1
  only. Another `nextn` of a measured deployment reads the nearest measured
  cell (a derivation, noted as such), so a comparison across `nextn` no longer
  favours the unmeasured depth; its error is unmeasured beyond the one
  deployment with both depths (B200 TP1, +3.7..+3.9 %). An unmeasured system,
  TP/EP size, lane or state dtype still prices 0 (noted `not measured for this
  system, TP/EP size, SGLang version or nextn; no term` or `not measured on
  this GDN verify lane / state dtype; no term`), so a comparison across TP/EP
  sizes, as a Sweeper ranking makes, favours the unmeasured configuration.
- A decode iteration cell is keyed by system, TP/EP size, `nextn`, GDN verify
  lane and state dtype, so a configuration must declare the lane and state
  it serves (`linear_attention_replayssm_spec`,
  `linear_attention_decode_backend`, `linear_attention_verify_backend`, and
  the checkpoint's `mamba_ssm_dtype`; see the cell table above): without
  them the resolved lane may have no cell, and the iteration prices no term
  (noted `not measured on this GDN verify lane / state dtype; no term`). For
  example, H200 TP4/EP4 needs
  `linear_attention_decode_backend: flashinfer` and the Blackwell cells a
  BF16 state. The KV dtype the captures ran with (B300 TP1 FP8) is not part
  of the key.
- At `nextn` 2 GB300 TP1 is measured at 2-12 and 36-72 requests and
  interpolated between them (its iteration total -5.3..-0.5 % against the
  FPM at 13-31 requests). The two ranges come from deployments that differ
  in QSA indexer dtype, prefill delayer and schedule policy; their
  profiler-free FPM wall - device time agrees within 10.2 us at the same
  batch (2-12 requests), so the ranges describe the iteration rather than
  the deployment. Its draft graph and draft QSA terms below 36
  requests are measured at 10-12 only, and its kernel parts at 2-12 requests
  are the FPM total split by the kernel shares traced at 11-12. The B200 TP1
  `nextn` 2 kernels are validated by nsys at 14-22 requests only, and its
  verify graph term is interpolated, not measured, at 7-13 requests. The
  GB300 TP1 `nextn` 2 verify graph term is the `nextn` 3 cell and likely too
  low (CUPTI-only evidence).
- At one request the forward passes already price above SGLang's timers,
  which the missing work between the timers used to hide. On the held-out
  seed with step configurations that declare the serving lane flags, B300
  TP1 at one request prices verify +3.3 % and draft +5.5 % and H200 TP4/EP4
  verify +4.3 % and draft +2.6 %; with the decode iteration terms their
  iteration bias is +2.9 % and +4.0 % (-3.4 and -1.3 % without the terms,
  scored before the lane flags were declared), which the end-to-end TPOT at
  one request shows as an overshoot. H200 TP2/EP2 at one request serves on
  the FlashInfer lane, has no measured cell and so no term; its iteration bias
  stays at -1.8 %.
- End to end: of 26 InferenceX AgentX points (SGLang v0.5.23, MTP), the number
  within gate (TTFT 10 %, TPOT 5 %, each plus 1 point; per point the end-to-end
  error |sum of predicted / sum of silicon - 1| and the p5-p95 quantile error).
  With the GDN verify lane key, the served GDN lane flags declared and the
  recipe's prefill-decode interval mapped (records aisim-infx-cache
  `e066585fe47abe8da871052b2dde4f699233518e`): TTFT end to end 10, TTFT quantile
  11, TPOT end to end 16, TPOT quantile 16, all four 6. Before the lane key
  (records `87155e82e05ca640e28b800b4966375a2f59c675`): 11, 10, 15, 19 and 5.
  The counts move because the verify GDN layers are now priced on the served
  lane, the interval mapping helps GB300 at concurrency 56 and 80 and exposes
  decode costs AISim does not model at B200 with HiCache at concurrency 24, and
  B300 at concurrency 48 moves just past the TPOT gate.
- Known MTP verify offsets the graph terms do not absorb
  (`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-mtp-graph/mhc-offsets/`):
  - mHC is priced below serving's mHC time on H200 (pass-weighted -578 us
    per verify at TP2, -871 at TP4) and B300 (-243 at TP1, -194 at TP4), and
    above it on B200 and GB300 (+138 at B200 TP1, +218 at B200 TP2, +261 at
    GB300 TP1);
  - on B200 TP1 from 28 verify tokens (batch 7 at `nextn` 3) SGLang runs each
    mHC mix as 6 kernels instead of 3 (777 instead of 486 mHC kernels per
    verify), a path the mHC rows do not cover;
  - nsys and CUPTI split the verify graph's time between kernels and idle
    differently (about 95 us less idle per verify under CUPTI on B200 TP1 and
    GB300 TP1), so a graph term from one tracer is not comparable with the
    other's. On B200 TP1 the windows agree within 0.9-1.2 % at batches 2 and
    3 (nsys has only 2 passes at batch 2). On GB300 TP1 they differ by 8.4 %
    (6620 against 6105 us at batch 2), mostly in QSA attention, which differs
    by context (the nsys capture started quiesced).
