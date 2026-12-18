<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# P/D KV transfer

In `mode: disaggregated`, each request is prefilled by a `prefill` worker and
then decoded by a `decode` worker. `engine.kv_transfer` sets how long moving the
prompt's KV cache between them takes. Add it to a disaggregated configuration
such as the [P/D example](README.md#a-complete-pd-example):

```yaml
engine:
  mode: disaggregated
  kv_transfer:
    bytes_per_token: auto
    bandwidth_gb_per_second: 50
    timing_mode: destination_missing
```

Omitting `kv_transfer` is the same as `{}`: the transfer happens with no delay.
A native ReplaySpec or Sweeper search space whose prefill rank sets a positive
`kv_transfer_bandwidth` without `kv_transfer_bytes_per_token` is rejected; the
YAML above always resolves the bytes. A rank with `kv_cache_groups` is the
exception. It takes the bytes from its groups, and it refuses
`kv_transfer_bytes_per_token`. The YAML leaves that field out for such a rank.
A native ReplaySpec with grouped caches needs the same `vllm_version` and
`prefill_context_parallel_size: 1` on both roles. At equal TP, both roles need
identical `kv_cache_groups`. At different TP sizes, both roles must satisfy the
[grouped cross-TP rules](#grouped-cross-tp).

## Transfer fields

| Knob | Default | Recommend | Rules |
|---|---|---|---|
| `engine.kv_transfer.bytes_per_token` | `auto` | fixed | Positive integer or `auto`. Bytes moved per prompt token. `auto` derives it from the model and the prefill role's TP/PP/MoE shape. For DeepSeek V4 it is the per-token share of vLLM's padded `fp8_ds_mla` pool row, which holds the compressed KV and indexer keys, not the dense per-layer formula; without `state_cache` the transfer leaves out V4's sliding-window KV and compressor state (about 26 MB per request for V4 Flash at TP8). For a hybrid that splits its layers into full-attention and linear-attention layers (the Qwen3.5 family, Qwen3.8-2.4T-A95B, Kimi K3), `auto` counts the K/V (or MLA latent) of the full-attention layers only and leaves out the per-request recurrent state of the linear layers, which a transfer also moves; set `state_cache.bytes_per_request`, together with an explicit `kv_cache.bytes_per_token` and `block_size`, to charge it. It can differ from either worker's `kv_cache.bytes_per_token`. With `state_cache`, `auto` uses the prefill role's resolved `kv_cache.bytes_per_token`. Without it, an `fpm_profile` supplies its selected deployment's `kv_bytes_per_token`, which takes precedence over the model estimate, DeepSeek V4 included. A grouped FPM profile, which has no `kv_bytes_per_token`, does not use this field, and a value other than `auto` is refused. The transfer then takes its bytes from the `transfer_bytes_per_block` of each cache group, as described below. |
| `engine.kv_transfer.bandwidth_gb_per_second` | `null` | fixed | Positive, in decimal GB/s. Bandwidth of each prefill rank's sending link and each decode rank's receiving link; concurrent transfers [share them](#link-sharing). `null` means no transfer delay, not a zero-bandwidth link. |
| `engine.kv_transfer.timing_mode` | `destination_missing` | fixed | `destination_missing` charges prompt KV absent from the chosen decode worker's cache; SGLang bills whole uncached pages, including unused tail slots. `full_prompt` charges the logical prompt length without page rounding. |

All fields accept only concrete values; `recommend` does not search them.
`kv_transfer` is rejected in `aggregated` and `afd` modes.

A transfer alone on its links, with both roles at the same bandwidth, takes, in seconds,

```text
(transferred_tokens × bytes_per_token + state_bytes) / (bandwidth_gb_per_second × 10^9)
```

where `transferred_tokens` follows `timing_mode`. For SGLang,
`destination_missing` uses the number of uncached physical prompt pages multiplied
by the decode worker's `kv_cache.block_size`. This includes unused slots in the
last page. `full_prompt` uses the original logical prompt length, so
`destination_missing` can cost more than `full_prompt` even without a cache hit.

For example, a 10-token prompt with SGLang page size 4 occupies three pages.
With 16 bytes per token, bandwidth `0.000001` GB/s, no state bytes and no other
transfers, `full_prompt` bills 10 token slots (160 ms), while a cold
`destination_missing` transfer bills 12 slots (192 ms). If the decode cache
already holds one reusable four-token page, two pages remain: 8 slots (128 ms).
A shared six-token prefix still reuses only one complete page in this example.

Within `destination_missing`, a decode worker that already caches a shared prefix
receives the request sooner, so prefix reuse on the decode side can lower TTFT
even when compute time does not change. `state_bytes` is the prefill role's
`state_cache.bytes_per_request` for
[hybrid-KV models](kv-cache.md#state-cache), and 0 otherwise.

For a [grouped profile](kv-cache.md#other-cache-modes) the transferred bytes
are `full_blocks × bytes_per_full_block + fixed_bytes`. `full_blocks` is the
number of full-attention blocks of the transferred prompt, a partly filled last
block included. When the prefill stops one token short, the transferred prompt
leaves out the last prompt token, as the [request flow](#handoff) shows.
`fixed_bytes` holds one block of each state group and the window blocks of
each group with a `sliding_window`. Such a group moves only the blocks of the
transferred prompt inside the window of the next token. Block mode pads
skipped pages with null blocks at the transferred position. A full load keeps
that padding when the first decode pass recomputes the last prompt token.
The sampled decode query contributes to the forward pass's decode count.
Every executed prompt token contributes to `committed_prefill_tokens`, including
the token that produces the first sample.
Byte mode budgets that pass at the recompute position, which can include one
earlier window page. With `T` transferred
tokens, the connector moves
`cdiv(T, block) - floor(max(0, T - window + 1) / block)` blocks. `block` is the
group's own `block_size_tokens`. The bytes of one block come from the profile's
`transfer_bytes_per_block`. `bytes_per_full_block` adds them up over the
full-attention groups. With `destination_missing`, a decode worker that already
caches a prefix of the prompt does not receive the full-attention blocks of
that prefix again. For an external load, the local prefix ends on a multiple
of the scheduler block, the least common multiple of the group blocks.
The decode worker also reuses its cached pages where they overlap the loaded
sliding window, reducing transfer bytes (see [grouped caches](kv-cache.md#other-cache-modes)).
The connector prices each missing full-attention page using its own group's transfer width. A group that disables prefix caching transfers all its pages. For example, a 33-token prompt needs three 16-token pages in each of two groups with transfer widths of 64 and 128 KiB. The cold transfer is 576 KiB. With two pages cached in just the first or just the second group, it transfers 448 or 320 KiB respectively.

The state moves with every
transfer that reads any remote data. When the local hit covers the entire remote
prefill, `destination_missing` transfers zero bytes and the source still receives
its completion notification. A native disaggregated `ReplaySpec` with absent
or zero bandwidth uses its configured `handoff_latency_ms` for this handoff,
as it does for other unpriced transfers.
The two workers must agree on their model, KV dtype, attention backend and
observed model dtype when those facts are available.
An optional `runtime_memory.model_dtype` names vLLM's concrete initialized `ModelConfig.dtype`. Omit it when the archive lacks a resolved dtype.
Older observation and finalization records can retain it in their runtime settings.
When compatibility checking is enabled, the handshake compares the literal
`ModelConfig.model` and `CacheConfig.cache_dtype`. The physical KV dtypes
must agree for every transfer. A checkpoint repository revision alone cannot
identify changed weights, since two revisions may reference the same weight files.
The installed vLLM version must match the modeled release. The handshake
compares the full installed version strings, including any local build suffix.
Grouped prefix caching also requires the full recorded version to match its profile row.
The probe records each TP worker's attention backend names. Its sorted list of
mixed layers leaves the first registered backend unknown. The receiving worker
enforces the handshake hash by default. Decode receives for Pull, which hashes
the first backend name for every layout. A Push request with remote blocks
checks the handshake on decode before sending the registration and on prefill
before transferring those blocks. A request with zero remote tokens skips the
registration. The worker hashes the first backend name for a layer-outer cache. For a block-outer Push cache,
vLLM 0.31 takes one name per distinct attention class. Versions 0.32 and 0.33
take each distinct name once. Replay checks the 0.31 class count when the recorded
static attention layers match the initialized cache groups and FastPrefill is disabled.
The observer stores a class's module and qualified name as one dotted string.
When repeated strings admit more than one class identity, replay retains the possible counts.
vLLM also keeps the last class registered under a repeated identity. Two initialized
cache groups can therefore report different display names and contribute only one
of them to the handshake. Replay retains both possibilities when the capture omits
the registration order and per-group display names. If two single-layer groups report
different names, one shared class can select either name. Two distinct classes
must select both. One class can still supply at most one distinct name on 0.32 and 0.33.
Within a multi-layer group,
the GPU allocator and NIXL can visit layers in different orders. An external
backend registered twice under one class identity can then supply a NIXL name
absent from the physical list. A separate single-layer class still contributes
an observed name. Older compact profiles omitted group layer counts.
An external worker can also declare its selected NIXL names directly. Replay checks
that declaration against the physical observations of the same TP and DP worker.
On 0.31 the recorded classes also constrain how often the declared names can
occur in the packed handshake. If two classes supply a retained name and an
unknown name, their sorted order must agree across all routes on that TP rank.
On all three releases, a physical cache-group list alone can omit a cacheless attention layer.
That layer can supply the first backend for Pull or layer-outer Push, or another
name in the packed Push handshake.
Replay also requires complete backend evidence before rejecting disjoint names
when hash checking is disabled. Explicit deployment selectors must still agree
with their own captures and with each other.
The worker sorts the case-sensitive names and joins them with unescaped commas.
Every connected DP worker at a TP rank must admit the same string. If a worker
has one observed selection and at most one other selected class, its observed name
must begin or end that string, including any commas inside the name.
For example, `["A", "B,C"]` and `["A,B", "C"]` both
produce `A,B,C`, while `Fast,INDEXER` and `FAST,INDEXER` produce different
hashes. Older compact records lowercased these names. A match that depends on
their original capitalization remains possible. A complete anonymous phase retains one slot per worker, including unknown backends.
When a collected launch is bound to a single role, selecting its deployment
for the other role produces an error. In historical shared deployments, a
worker with no recorded phase can supply evidence for either role. A worker
tagged prefill or decode supplies evidence only for its recorded role.
Observations from different cells must describe the same workers in the selected
phase. Each TP rank can route to every DP peer at that TP rank. Their measured
backend sets must admit one common choice for those routes, even when the other
side has no measured backend identity.

Current runtime drafts and compact finalizations record a SHA-256 digest of
the worker observations, initialized settings and source references. The references
identify the observation index or the formal collection plan and individual files.
Runtime probe v2 and finalization `source_references_v2` bind each file path to
its hash and retained artifact kind, independently of reference order. The
original `source_references` format retains file references and rank capacities.
Source-backed onboarding verifies the files listed by the capture.
Replay checks the saved fields and rank coverage offline, including cells whose
workers have no recorded backend or layout. Reordering the workers preserves
their receipt. Older archives support the structural checks their recorded
coordinates and counts permit.

A vLLM 0.33.0 worker that receives PP1 MLA cache pages as whole packed rows
checks each member layer's byte offset and page width against its peer. Replay
applies that check when the saved layouts and GPU views identify the registered
pages. When the worker splits a manager block into several physical pages,
NIXL divides the layer's logical page width by that count. Older captures can
lack those measurements.

On vLLM 0.33.0, indexed import checks that Mamba state tensors occupy
consecutive bytes in the order recorded by the cache spec. Moving the second
view forward four bytes fails that check even if both views fit inside the
page. `aisim onboard finalize` validates the indexed observations before
saving the profile and rejects the gap. Detached replay and compaction also
reject the gap in raw observations from the stock recorder and memory observer.
Both detached paths can accept it from a custom recorder. A previously saved
`source_references_v2` receipt can still replay because it omits the raw views.

For known non-MLA GPU caches, the decode worker checks the physical KV layout.
When a probe omits the layout name, recorded layer and tensor byte strides narrow
the possible layouts. The ordinary attention views that identify their axes must
agree with one another and with any measured layout name. A raw byte view
can leave the layout unknown for that layer. The scheduler and every TP worker
within one DP engine share a resolved GPU layout. Attention views in hybrid
caches constrain that layout too. A worker using a CPU transfer buffer can
announce a different layout when it permutes ordinary attention into LBHNC.
Each worker must use one feasible registration for all its routable DP peers.
Current runtime probes and finalizations record GPU and transfer-buffer evidence
separately. Original captures constrain only the fields they retained.
Both collectors record each measured worker’s TP and DP coordinates. An original
compact receipt can retain the rank capacities without a worker layout.
A decoder using layout permutation requires one receive mode across its peers.
A native input and an input needing permutation cannot share that decoder. A
Mamba worker requires the hybrid cache manager. CSA-linear caches require a GPU
transfer buffer. Recorded `NHD` and `HND` names resolve to `LBNHC` and `LBHNC`.
With the decoder's permute option enabled and postprocessing available, vLLM
0.32.0 and 0.33.0 can convert a remote LBHNC cache to a local LBNHC cache.
The 0.31.0 conversion checks the remote LBHNC layout alone. A memory probe
without a connector leaves the serving permute option open.
Search skips pairs with incompatible workers. Contradictory observations within
a selected worker's profile raise a configuration error.
Grouped prefill and decode workers require a nonempty original prompt. For a
cold one-token prompt, the connector transfers the one-token payload even with
Mamba state. Decode credits zero computed tokens and recomputes that prompt
token, following the full-prompt rule in vLLM v0.32.0
[`scheduler.py:3163-3173`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/scheduler.py#L3163-L3173).
For the prompt-length check, see vLLM v0.31.0
[`input_processor.py:516-517`](https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/engine/input_processor.py#L516-L517),
vLLM v0.32.0
[`input_processor.py:565-566`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/input_processor.py#L565-L566)
and vLLM v0.33.0
[`input_processor.py:565-566`](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/engine/input_processor.py#L565-L566).
`transfer_bytes_per_block` is the bytes that vLLM's NIXL connector
reads for one block of the group on one TP rank, on vLLM 0.31.0, 0.32.0 or
0.33.0. So the result is the bytes that the connector reads for the request on
one rank. A live run of GLM-5.3-Flash measured the bytes of whole transfers on
vLLM 0.31.0 and 0.32.0. They give the value of the full-attention group and
the sum of the other groups. The values of the ring and the four KDA state
groups in the GLM-5.3-Flash test profiles of these two versions are a reading,
not a measurement of each group: they come from the regions that the connector
logged at start and a reading of the connector code, checked against that sum
and the descriptor counts. The evidence folder
[`nixl-pd-transfer-bytes-20261115`](../../../benchmarks/evidence/nixl-pd-transfer-bytes-20261115/README.md)
holds the numbers and the reading.
A later run on vLLM 0.33.0 measured the bytes of each group with a log of the
connector. They equal the values of vLLM 0.32.0. The evidence folder
[`nixl-pd-transfer-bytes-20261117`](https://github.com/ai-dynamo/aisim/blob/e347f817d4921f99010298cd9a0a63a4d395c092/benchmarks/evidence/nixl-pd-transfer-bytes-20261117/README.md)
holds the per-group measurements and the connector's region table.
[Memory accounting](../../perf-model/memory.md#fpm-profile-cache-groups-and-byte-budgets)
describes how to obtain the transfer bytes of a group.

In `destination_missing` mode, the destination retains local window pages that
still overlap the loaded window. Their per-group transfer widths are subtracted
from `fixed_bytes` when the destination reports its missing payload to the
handoff coordinator. In `full_prompt` mode the coordinator prices every transferred page.

Replay differs from vLLM in these known ways for a grouped profile:

- On a complete local hit with matching state, the replay destination still
  reserves blocks for its load and rounds its held full-attention prefix down
  to the scheduler block. It can wait for these blocks even when the Pull
  notification carries zero KV bytes. If the decode worker lacks the state
  of the transferred tokens, it recomputes from the prefix shared by every
  group. For a 65-token prompt with full attention cached through token 64
  and state available through token 32, the worker executes the remaining
  33 prompt tokens. With a 16-token budget the first pass reaches token 48. See [grouped caches](kv-cache.md#other-cache-modes).

The decode-side differences under
[grouped caches](kv-cache.md#other-cache-modes) can also change the
transferred blocks.

### Grouped cross-TP

Prefill and decode can use different attention TP sizes when one size divides
the other. Both roles must list the same cache groups in the same order.
Each group must have the same name, kind, layer count, sliding window, and
`prefix_cacheable` value. The state policy fields `blocks_per_request`,
`prefill_checkpoint_blocks`, and `prefill_checkpoint_alignment` must also match.
Each recorded membership must name exactly `num_layers` layers in its selected
group. Both profiles must agree when they record membership for the same group.
A layer can belong to only one group across the two profiles.
Replay uses the connector payload widths in `transfer_bytes_per_block` and
leaves allocation padding in each role's pool.

Sharded state conserves total bytes across the participating ranks. A state with
the same transfer width on both roles contributes one copy per handoff. Token
groups must use one shard ratio and block mapping across the plan. Replicated
attention can supply a copy to each decode rank. The transfer completes when
all participating rank pairs finish.

Each recorded KV head count on the smaller TP side must be a multiple of the
shard ratio. Corresponding layers must agree on recorded head widths. For
historical captures with missing head geometry, the simulator uses the
recorded group plan and transfer byte widths to model the handoff.

NIXL can send a physical state copy to each receiver replica. The cross-TP
model charges a single copy of replicated state across the request.

The model uses the profile's group blocks as transfer blocks. Push requires
matching block sizes and layouts. Pull can use a larger decode block for full
attention if the decode block size is a multiple of the prefill block size and
the decode profile identifies contiguous GPU blocks. A partly filled decode
block is charged at the prefill block granularity. The model follows the
[vLLM NIXL shard and block rules](https://github.com/vllm-project/vllm/blob/5a6706eb7264f6906bc32e39863abf7625d59605/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py#L263-L383).
It does not infer a separate kernel block size from a logical block size.

The prediction reports `kv_transfer_provenance` for cross-TP grouped pairs.
It includes both TP sizes, the maximum rank-pair count, the block ratio, and the
modeled byte widths for token and state groups.

<a id="link-sharing"></a>

### Link sharing

Each prefill rank sends over one link and each decode rank receives over one
link, both at `bandwidth_gb_per_second`. Transfers in flight at the same time
share these links max-min fairly: a link's bandwidth is split equally among
its transfers, and bandwidth a transfer cannot use because its other link is
the tighter one goes to that link's remaining transfers.

For example, two 1-second transfers from different prefill ranks into one
decode rank both finish after 2 seconds. Sent to two decode ranks, they both
finish after 1 second. Rates are recomputed whenever a transfer starts,
finishes or is canceled, so a transfer can speed up or slow down mid-flight.

A transfer keeps its share until its bytes arrive. Canceling a request releases
its share once the cancellation completes on both sides.

A rank is one attention-data-parallel rank of a worker. YAML gives both roles
the same bandwidth. A native ReplaySpec can set the roles'
`kv_transfer_bandwidth` separately; the slower link then limits even a transfer
alone on its links. A decode role that omits it leaves receiving links
unlimited, so only the prefill ranks' sending links are shared.
Grouped cross-TP uses a separate sending or receiving link for each TP rank
within the selected attention-DP rank.

<a id="handoff"></a>

## Request flow

1. SGLang reserves the decode destination before prefill starts. The prefill worker runs the prompt.
2. On vLLM and TensorRT-LLM the decode worker attempts to reserve its destination pages at source handoff. Transfer starts once prefill finishes and the destination is reserved. The prefill worker holds its pages through the wait and transfer. On vLLM, a grouped profile with a prefix-cacheable state group ends prefill one token short for prompts longer than one token. Both workers compute a one-token prompt.
3. After activation, the decode worker schedules any remaining prompt work.
   A grouped worker can take several passes to reach the final prompt token.
   Before preemption, a grouped decode handoff prices each unsampled prompt
   chunk with its prefill timing model. An unsampled chunk recomputed after
   preemption retains the existing zero prefill duration.
   A first-output forward that computes two or more prompt positions uses one
   prefill timing query for the whole chunk. A first-output forward that
   computes only the final prompt position uses one decode timing query.
   Both first-output cases sample in that same pass. All executed prompt
   positions count toward `committed_prefill_tokens`.

When a warm grouped decode worker can resume from a shorter Mamba state
prefix, the selected destination estimator must support prefill and decode.
Direct interpolation requires genuine measurements for both phases for that
worker in its selected systems root. A calibrated decode-role estimator can
time a cold handoff. Replay and recommendation check the worker before
simulation. See [timing model configuration](../../perf-model/configuration.md)
for the effective prefix alignment and phase requirements.

TTFT includes prefill queueing and compute, the destination reservation wait,
transfer time, decode queueing and all decode-worker passes through the first sample.
Transfer events share one virtual clock with compute and arrivals.

Backends order the handoff differently:

| Backend | Order |
| --- | --- |
| vLLM, TensorRT-LLM | Source-first: the prefill side finishes and then the decode side reserves space. |
| SGLang | Destination-first: the decode side reserves space before the transfer. |

TensorRT-LLM decode workers use `GUARANTEED_NO_EVICT` scheduling, which reserves
room for the whole output while transferred KV is held.

A vLLM decode worker admits the handoffs whose KV has arrived before a request
it preempted, which holds no KV while it waits to recompute. vLLM keeps
requests that received remote KV in a queue it schedules first
(`skipped_waiting`, `kv_holding_waiting` from v0.31.0). Under speculative
decoding the preempted request resumes once G1 also has room for its next
token; one that a G2 load restores is admitted without that room.

The two roles may use different `attention_data` sizes. A request moves from one
concrete prefill rank to one concrete decode rank. A trace request's
`prefill_dp_rank` chooses the prefill rank; if omitted, its `dp_rank` is used
for both roles.

## Limitations

- Transfer timing applies to the whole request. Linear caches use their configured
  byte width without a layout conversion model. Grouped caches follow the
  [cross-TP pairing rules](#grouped-cross-tp).
- Links are per rank. Ranks that share a NIC or a switch uplink do not
  contend beyond their own links.
- vLLM P/D can be combined with G2 host offload; see
  [KV cache](kv-cache.md#host-offload-g2). G3 offload belongs to the prefill workers.
