<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Kimi K3.1 Pro

Kimi K3.1 Pro reuses the Kimi K3 hybrid backbone and replaces its 24 full MLA
layers with gated DSA. The 69 KDA layers, latent MoE geometry, hidden dimension,
and attention-head geometry are unchanged in the configurations inspected at
[K3 revision f831ab6](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json)
and [K3.1 Pro revision d9e99b0](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/d9e99b0792a5e93b78ea9bea62a68167e36ddd9e/config.json).
Load the Pro configuration dynamically using its own model identifier or a
local checkpoint directory. The Pro configuration is not bundled in AISimulate.

The parser recognizes `KimiK31ForConditionalGeneration` within the existing
KIMIK3 family, preserves its DSA configuration, and compiles sparse layers into
DSA module operators. Renaming Pro to K3 would discard this distinction.
The supported DSA geometry has 32 index heads of dimension 128, top-k 2048,
no index RoPE, and an independent indexer on every sparse layer.

The native module boundary includes attention projections, index selection,
sparse attention, the output gate, and output projection. Input normalization
and the attention tensor-parallel reduction remain separate model operators.
The gate projection and its parameter inventory are included once. Rust owns
the SOL calculation and uses the existing DSA roofline with K3.1 dimensions
and the additional gate work; hand-calculated tests cover prefill, cached-prefix
extension, decode, and parameter residency.

Top-k limits sparse attention reads, not resident history. Each sparse layer
keeps its full latent KV history and a separate 132-byte FP8 index entry per
token. The analytic model also permits hypothetical BF16 latent entries of
1152 bytes; the pinned SGLang runtime rejects BF16 KV, so this mode does not
claim serving support or measured coverage. For FP8 KV, an explicit
`flashmla` or `trtllm_mla` attention backend identifies the physical layout:
FlashMLA uses 656 bytes (FP8 latent, FP32 scales, BF16 RoPE), while TRTLLM
uses 576 raw FP8 bytes. Index storage is additional in both cases. KDA state
continues to use the existing K3 five-slot analytic state model. At PP=1, token KV is
18,912 bytes per token per rank with FlashMLA or 16,992 with TRTLLM MLA,
independent of TP; KDA state is sharded by attention heads. Batch capacity
reserves one state per admitted request, and token-byte metadata excludes
that fixed state. The analytic unified memory pool does not reproduce a
serving runtime's separately sized token and state pools.

Initial modeling covers ordinary decoding (`nextn=0`) with CP=1 and DCP=1.
K3's DSPARK contract does not establish K3.1 speculative support. Automatic
vLLM physical state-cache sizing also needs a K3.1-specific runtime contract.
Replay requires explicit manual state geometry under its vLLM G1 contract or
a compatible grouped FPM memory profile containing per-request state. Fixed
token capacity alone is rejected, including after estimator reload and at the
direct Rust entry point. See [state cache](../../replay/engine/kv-cache.md#state-cache)
for the supported configuration and its limits. Replay/Sweeper token geometry
preserves the source role's backend, cache layout and parallelism for transfers;
it does not fall back to an all-layer MLA estimate for this hybrid model.

The pinned native runtime requires FP8 KV and defaults both prefill and decode
to FlashMLA. Its TRTLLM option changes the physical cache format and uses raw
FP8 values; both phases must use the same layout. Collector rows record the
observed native pool layout in `kernel_source`, independently of the executed
attention kernel. In particular, a dense TRTLLM prefill kernel can consume a
FlashMLA packed cache. Rows with missing or ambiguous K3.1 layout markers are
rejected instead of being assigned by a kernel-name substring.

Op-based coverage is keyed by the Pro architecture and actual backend. K3,
DeepSeek, or GLM attention observations do not supply Pro DSA coverage. The
collector uses the native SGLang K3.1 module and a pinned runtime; initial
measurements and graph qualification are tracked separately from analytic SOL
support. Module measurements establish execution of their tested points, not
full-grid coverage or prediction accuracy. The whole-forward calibration below
uses the trained checkpoint.

The model case declaration retains TP1/2/4/8 (96/48/24/12 local heads).
The native full-node adapter owns its visible GPU group and runs each selected
case in a fresh subprocess, using the standard selection, checkpoint and
failure accounting. H100/H200 (SM90), B200/GB200 (SM100), and B300/GB300
(SM103) have native TP1/2/4/8 measurements with FP8 KV and eager forwards.
The registry admits these SMs; other targeted SMs remain unverified. Grace
TP8 spans two four-GPU hosts in one NVLink fabric. Graph serving is not
qualified by these eager measurements.

Decode history is established by real native prefill through bounded request
continuations, preserving every latent KV and index-K entry. The final native
decode batch retains the requested total history and batch size. This untimed
preparation avoids the monolithic one-batch helper's long-history scratch and
projection failures; it does not reduce the measured workload or replace the
native attention path. The original failed campaign and the independently
collected continuation results retain separate source and case-plan receipts.

Runtime source inspected for the module boundary and cache layout:
SGLang source commit `afcd7d6b487a9cbe73e25941971b4cc107e6f9ae`, embedded in the
[official K3.1 image](https://hub.docker.com/r/lmsysorg/sglang/tags?name=dev-kimi-k31-pro)
at index digest `sha256:67fc77d1cbe67de27ca54d874c82757a4844743fea899ea7d0df547e30c2c391`,
`python/sglang/srt/models/kimi_k3.py` and the DSA memory-pool implementations.
The source identity comes from the official image's `.k31-source-commit`, not
from its mutable tag alone.

## Measured coverage and accuracy limits

### DSA operations

See the [pinned operation dataset](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/314ce55a65a9a6ed4a2e08f6d902bd1d31a57b24/data/op-latency)
for the current measurements.

The November 9 expanded dataset covers H100, H200, B200, GB200 and GB300 at
TP1/2/4/8, plus B300 TP8. Its 504 new points join the unchanged 72 B300
TP1/2/4 points: 576 rows across 24 GPU/TP configurations, with 13 context and
11 generation coordinates per configuration. Projections are BF16 with FP8
packed FlashMLA KV. Context includes 128–16384 new tokens and cached-prefix
extensions; generation includes 2048–131072 total history. The
[expanded dataset README](https://github.com/ai-dynamo/aisim/blob/c8c2f448c83e1bcf67b4d84a8f24493de0d6771f/benchmarks/evidence/collector/kimi-k31-dsa-expanded-20261109/README.md)
records the exact selected coordinates, platform runtimes, topology and
provenance. The original 12 B300 preparation failures and successful follow-up
remain in the [initial dataset README](../../../benchmarks/evidence/collector/kimi-k31-dsa-b300-20261109/README.md).
The recorded strict-provenance, exact native Rust `silicon` lookups cover all
576 rows. These are data-integrity checks, not end-to-end prediction error
against SemiAnalysis, full-model qualification, or current-head CI evidence.

The runtime uses one dummy-initialized DSA layer, eager execution, CP=1, DCP=1
and no speculation. Systems beyond the six listed above, serving graph/overlap
behavior and SemiAnalysis configurations requiring speculation or context
parallelism remain outside this operation-level measurement scope.

### Whole-forward latency on GB300 TP8

The text-decoder FPM roofline combines gated DSA with KDA state traffic. The
measured vLLM configuration used FP8 sparse KV, BF16 convolution state and FP32
recurrent state. SOL transfer requires evidence of FP32 recurrence for every
requested phase. With insufficient evidence, automatic selection uses direct
interpolation. The native collector supports zero-history prefill and decode
with real KV and the same request's recurrent state. Speculative verification
and Mamba cache mode `align` are outside this coverage.
[Whole-forward model and native collection requirements](../methods/whole-forward.md#kda-hybrid-models)

The published tables contain 51 prefill and 80 decode coordinates, measured on
eight GB300 GPUs with TP8 and vLLM `0.1.dev24216+g266e88c05`. Direct FPM
interpolation had 4.75% mean absolute percentage error on 26 held-out
coordinates. Prefill missed its 20% p95 absolute-error threshold at **23.34%**
(10 points). Decode passed at **11.54%** (16 points). These results measure
native forward latency on that configuration.
[Published tables](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/cd1f3c995b7e77c8fdccf1c196078e17c07c7eba/data/fpm/moonshotai--Kimi-K3.1-Pro/gb300/vllm/0.1.dev24216-g266e88c05/tp8-dcp1/fpm)
and [accuracy report](https://huggingface.co/datasets/ai-dynamo/aisim-data/blob/825ae28c174172e604377d6c878d98c237778adb/data/fpm/moonshotai--Kimi-K3.1-Pro/gb300/vllm/0.1.dev24216-g266e88c05/tp8-dcp1/fpm/provenance/accuracy/fpm-both-phases.json).
