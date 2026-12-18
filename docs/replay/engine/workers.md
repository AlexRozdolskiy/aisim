<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Workers

A worker role (`aggregated`, `prefill` or `decode`) describes one pool of
identical workers. This page covers the role's shape and scheduler. KV cache,
timing and P/D transfer have their own pages; see the
[engine overview](README.md#read-by-block).

<a id="worker-types"></a>

`workers.aggregated`, `workers.prefill`, and `workers.decode` default to
`type: monolithic`; existing ordinary worker configurations need no changes.
`type: afd` uses a separate A/F configuration and supports the four combinations
in [AFD](analytical.md#deployment-combinations). Its public phase is determined
by the role, not a second configuration field.

Merge this fragment into an existing `engine` block from the [engine overview](README.md):

```yaml
engine:
  workers:
    aggregated:                 # or prefill / decode
      startup_seconds: 0
      parallelism:
        replicas: 2
        tensor: 4
        attention_data: 1
      scheduler:
        max_batched_tokens: 8192
        max_sequences: 256
```

## Worker fields

| Knob | Default | Recommend | Rules |
|---|---|---|---|
| `workers.<role>.type` | `monolithic` | fixed | `monolithic` uses the ordinary fields below; `afd` requires a role-local `afd` block described in [AFD](analytical.md#afd). |
| `workers.<role>.afd` | Required for `type: afd` | Topology domain | An independent A/F pool pair. Common hardware, parallelism, scheduler, KV cache and timing inputs use the [AFD normalization rules and supported subset](analytical.md#afd); conflicts and unsupported explicit values are rejected. |
| `workers.<role>.hardware` | `engine.hardware` | fixed | Ordinary workers: `prefill` and `decode` in disaggregated mode only. AFD: fallback for both A/F pools in any role, overridden by explicit pool hardware. One concrete system identifier; `auto` is rejected for ordinary role overrides. |
| `workers.<role>.context_length` | `engine.context_length` | fixed | Positive token limit. Recommendation accepts it for `prefill` and `decode` and for every AFD role; ordinary aggregated recommendations use `engine.context_length`. See [Context limits](#context-limits). |
| `workers.<role>.startup_seconds` | `0` | fixed | Nonnegative. Delay before a worker added during the run becomes ready. Initial workers are ready at time zero. |
| `workers.<role>.wait_power_w` | Unset | predict only | Finite nonnegative watts per GPU for in-pass attention-DP wait. Not accepted on AFD workers. See [attention-DP wait power](#attention-dp-wait-power). |
| `workers.<role>.parallelism.preset` | Not applicable | `default` | Recommend only. `default` searches the generated parallelism space; a list pins candidate shapes; `false` or `{}` disables presets so the individual fields below define the space. See [search space](../../sweeper/search-space.md). |
| `workers.<role>.parallelism.replicas` | `1` | Searched | Number of workers in this role. |
| `workers.<role>.parallelism.tensor` | `1` | Searched | Attention tensor parallelism. |
| `workers.<role>.parallelism.pipeline` | `1` | Searched | Pipeline stages. Engine replay requires `1`, including the [AFD+PD companion](analytical.md#afd), except for an SGLang disaggregated `prefill` worker (see [Pipeline-parallel SGLang prefill](#pipeline-parallel-sglang-prefill)). |
| `workers.<role>.parallelism.attention_data` | `1` | Searched | Attention data-parallel ranks per worker. |
| `workers.<role>.parallelism.moe_tensor` | `1` | Searched | MoE tensor parallelism. Repartitions the worker's GPUs and does not add GPUs. |
| `workers.<role>.parallelism.moe_expert` | `1` | Searched | MoE expert parallelism. Repartitions the worker's GPUs and does not add GPUs. |
| `workers.<role>.parallelism.prefill_context` | Unset (1) | predict only | Prefill context parallelism (vLLM `-pcp`, SGLang `--attn-cp-size`). Adds GPUs. |
| `workers.<role>.parallelism.decode_context` | Unset (1) | predict only | Decode context parallelism (vLLM `-dcp`, SGLang `--dcp-size`). Must divide `tensor`; adds no GPUs. Auto scalar KV sizing divides rank-local bytes by DCP, within the model's KV replication limit. |
| `workers.<role>.scheduler.max_batched_tokens` | `8192` | Prefill and aggregated: `{choices: [8192, 16384, 32768]}`; decode: fixed | Positive. Token budget for one scheduler pass: per attention-DP rank on vLLM, the worker's launch value on SGLang. Also the per-rank SGLang prefill ceiling when an explicit chunk is set. See [SGLang note](#batch-limits). |
| `workers.<role>.scheduler.chunked_prefill_size` | Unset (backend default) | Fixed, choices, or integer range | SGLang only. Positive worker-wide prefill chunk budget, divided by `attention_data` inside replay. See [Batch limits](#batch-limits). |
| `workers.<role>.scheduler.max_sequences` | `256`; `1` for `prefill` | Prefill: `{choices: [1, 2, 4, 8, 16, 32, 64, 128, 256]}`; others: `{choices: [256, 512, 1024]}` | Positive. Maximum running requests on one attention-DP rank. |
| `workers.<role>.scheduler.prefill_schedule_interval` | `1` | `{choices: [1, 8]}` for aggregated attention DP > 1 | vLLM only. See [vLLM prefill schedule interval](#vllm-prefill-schedule-interval). |
| `workers.<role>.scheduler.prefill_decode_interval` | `0` | `{choices: [0, 8]}` for aggregated attention DP > 1 | SGLang only. See [SGLang prefill/decode interval](#sglang-prefilldecode-interval). |
| `workers.<role>.scheduler.scheduler_select_time_ms` | `0` | predict only | A positive cost requires the built-in engine, `backend: sglang`, `host_loop: false`, and no AFD on the worker. See [SGLang batch-selection cost](#sglang-batch-selection-cost). |
| `workers.decode.scheduler.load_balance_method` | `round_robin` | predict only | SGLang PD decode only (`--load-balance-method`). `total_tokens` places a request on the attention-DP rank with the smallest scheduler token budget; `round_robin` takes ranks in turn. |
| `workers.aggregated.scheduler.load_balance_method` | `round_robin` | predict only | `round_robin`, `total_tokens`, or `trtllm_adp` (`backend: trtllm` only). `trtllm_adp` places a request on the attention-DP rank TensorRT-LLM's default attention-DP router picks. See [TensorRT-LLM attention-DP routing](#trtllm-adp-routing). |
| `workers.<role>.scheduler.session_affinity` | `false` | predict and fixed in recommend | Keep each session on its first worker and attention-DP rank. See [Session affinity](#session-affinity). |
| `workers.<role>.scheduler.async_scheduling` | vLLM: on except with ngram drafts or MTP + G2 without a recurrent state cache. TensorRT-LLM: on for aggregated and decode workers, off for prefill workers. | predict only | Boolean for [vLLM async scheduling](#vllm-async-scheduling) and [TensorRT-LLM overlap scheduling](#tensorrt-llm-overlap-scheduler). |
| `workers.aggregated.scheduler.launch` | Unset | predict only | vLLM only, with async scheduling, on one-GPU workers (`tensor`, `pipeline`, `attention_data` and `prefill_context` of 1) and `--stack engine`. `{decode_ms, piecewise_ms, eager_ms, max_cudagraph_capture_size, eager_queue_fraction}`: CPU launch costs measured on the deployment. Outputs leave once the next pass is launched, and an arrival joins the first pass decided after it. With an `offloading_v0_32` or `simple_cpu_v0_32` CPU tier, a finished load waits for vLLM Model Runner V2 to check the connector; V1 CPU-tier timing is not covered. See [CPU-tier loads](#vllm-cpu-tier-loads) and [vLLM pass launch](#vllm-pass-launch). |
| `workers.aggregated.scheduler.attention_dp_balance` | Unset | predict only | Aggregated TensorRT-LLM only. `{timeout_iters: 50, batching_wait_iters: 0}` by default when the block is present. Balances context prefills across attention-DP ranks. See [TensorRT-LLM attention-DP context balancing](#trtllm-adp-context-balancing). |
| `workers.{aggregated,prefill}.host_loop` | `false` | fixed | SGLang only; `aggregated` in aggregated mode, `prefill` in disaggregated mode. Each pass is one overlap-scheduler iteration. Implied by `frontend` and `host_profile`. See [SGLang host loop, frontend and vision](#sglang-host-loop-frontend-and-vision). |
| `workers.{aggregated,prefill}.frontend` | Unset | fixed | Ordered `stages`, each `{workers, service_ms, concurrency_scale}`, plus optional `measured_for` (model, frontend, feature transport and image shape the stages were measured on). Exclusive with `host_profile`. Unset together with `host_profile`, a worker with images encodes them on the GPU and prices no frontend stage, so its TTFT starts at the scheduler. |
| `workers.{aggregated,prefill}.host_profile` | Unset | fixed | `{path, frontend}` with `frontend` `python` (SGLang's default HTTP server with its `TokenizerManager`) or `rust` (the embedded Rust server, `SGLANG_RUST_SERVER=1`, whose Rust extensions are built from an SGLang source tree). Frontend stages from a host cost table written by `python -m aisim.vl.collect`; a relative `path` resolves against the working directory of `collect` and `predict` alike. The table describes SGLang's CPU image-processor path (`--image-processor-backend pil`); SGLang 0.5.19's default `auto` on a GPU host runs the fast torchvision processor on the serving GPU, which is not priced, so a deployment matches its table only when launched with that flag. No table is read or measured unless this field is set. Unavailable on a monolithic prefill companion of an AFD role. |
| `workers.{aggregated,prefill}.vision.cache_mib` | `100` | fixed | Non-negative MiB; `0` disables the embedding cache. SGLang multimodal embedding cache (`SGLANG_VLM_CACHE_SIZE_MB`) for images encoded on the worker. AFD deployments reject `vision`, including on an ordinary companion. |
| `workers.{aggregated,prefill}.vision.encoder_parallel` | `tp` | fixed | `tp` shards the vision tower over the tensor-parallel group; `dp` (`--mm-enable-dp-encoder`) replicates it and splits the images. Sets encoder timing, collectives and per-rank tower weights. Adds no ranks; see the four parallelism knobs under [Compatibility and scope](sglang-vl-host-loop.md#compatibility-and-scope). |
| `engine.enable_chunked_prefill` | Backend default (on) | fixed | Boolean. Applies to aggregated and prefill roles; `false` is rejected for SGLang and for AFD. |

In mixed AFD/monolithic prediction, the ordinary prefill companion can use
`host_loop` and explicit `frontend` stages. A frontend's `measured_for` must match
the actual workload; an image measurement cannot price text-only traffic.
`vision` and `host_profile` are rejected on the companion because AFD deployments
do not support image workloads. AFD workers themselves do not accept these fields.

A backend-specific scheduler field set to a non-default value on another
backend fails validation.

SGLang's checkpoint-aware `sglang.mamba_cache` is a separate
[native Replay option](kv-cache.md#native-sglang-mamba-checkpoints), not a field
under this Python worker schema. It requires an aggregated worker with
attention DP, prefill context parallelism and pipeline parallelism all equal
to one. Python prediction YAML and deployment generation do not enable it.

## Attention-DP wait power

Set `engine.workers.<role>.wait_power_w` to an assumed draw per GPU while
a rank waits on peers inside a forward pass. For example:

```yaml
engine:
  workers:
    aggregated:
      wait_power_w: 60
```

Use `aisim predict --stack engine --detail energy` to see estimated
`step_power_w` and total `attention_dp_wait_ms`. Prefill and decode roles
can each use a different assumption. AFD workers (`type: afd`) do not accept
this field. A role with wait and no configured watts
makes the step estimate unavailable. See the [power contract](../../perf-model/power.md).

## Context limits

Each worker's `context_length` overrides `engine.context_length` for that role.
Prediction supports the override on aggregated, prefill and decode workers.
Ordinary aggregated recommendations use the shared engine field; AFD
recommendations accept a local limit on every role.
Saved candidate YAML keeps inherited limits unset on the worker, so editing
`engine.context_length` still updates every worker without an explicit override.

For synthetic recommendation traffic, an explicit prefill limit must cover the
input tokens plus one generated token. An explicit decode limit must cover input
plus output tokens. The default synthetic workload applies when traffic is omitted.
Trace traffic is checked by runtime admission, not this fixed-length validator.

Sweeper uses the role limit, then the shared limit, then the model's maximum
context for KV-feasibility filtering. Generated worker payloads use the role
or shared limit; if both are unset, `max_model_len` remains unset. The model
fallback used for filtering is not copied into that payload. Ordinary roles
paired with AFD follow the same rule for their role. These are serving limits, not
measured performance data.

Native SGLang admission follows v0.5.22. For context limit `C`, KV token
capacity `K`, page size `B`, and prompt length `P`, its request limit is
`R = min(C - 1, K - 1)` (with unset `C` bounded by `K`). Prompts at or above
`R - 5`, or whose prompt plus one page cannot fit strictly below `K`, are
rejected. Requested outputs are clamped to the nonnegative minimum of the
requested count, `R - P - 1`, and `K - ceil(P / B) * B - B - 1`.
This can shorten generation even when the configured context is larger than
the prompt plus the requested outputs.

vLLM refuses to start with a context limit its KV cache cannot hold. Replay
accepts one, or none, and then treats the pool as the limit: a prompt longer
than the pool is rejected at admission, and a request whose decode outgrows
the pool is rejected once it has preempted itself and can never resume. With
MTP the token a request samples next counts toward that, and so do the copies
of a sliding-window state it resumes from. A `context_length` within the pool
ends generation at the limit instead.

## Parallelism

### GPU count

A role uses

```text
replicas × pipeline × tensor × attention_data × prefill_context
```

GPUs. `moe_tensor`, `moe_expert` and `decode_context` partition those GPUs
differently and do not add more. A deployment's GPU count is the sum over its
roles. In `recommend`, `optimization.constraints` bounds this sum.

Engine replay reports each role's GPUs per worker as
`tensor × attention_data × prefill_context`, times `pipeline` on an SGLang
disaggregated prefill worker. Engine replay rejects pipeline parallelism
greater than one on every other role before capacity estimation. GPU-hours sum each
role's worker-seconds times this count, divided by 3600. Aggregated workers use
the `decode_gpus_per_worker` and `decode_worker_seconds` report fields. Neither
DCP nor MoE EP adds another multiplier. Auto scalar KV sizing uses
rank-local token stripes under DCP and checks that the width does not exceed
the KV-head replication available under TP. It does not shard distinct KV
heads. Explicit byte rates remain the caller's rank-local values.

[AFD+PD](analytical.md#afd) replays its ordinary companion through the same
native engine, so the companion also requires `pipeline: 1` and uses the
ordinary worker GPU count above. AFD pool GPU counts follow their role-local
topology.

`prefill_context` and `decode_context` are modeled only for some model and
backend combinations, and an aggregated worker may set at most one of them above
1. See [decode context parallelism](../../perf-model/configuration.md#decode-context-parallelism)
for the supported models. Recommend searches only CP=1.

### Replicas and attention DP

`replicas` is the number of logical workers. Each worker has
`attention_data` rank schedulers. Each rank owns its own running requests,
scheduler limits and GPU KV cache. Tensor parallelism shards the same requests
across GPUs and does not add capacity for more sequences.

The ranks of one worker run their passes in lockstep. Every rank picks its own
batch, and the worker's pass ends when the slowest rank finishes. Tokens, KV
cache changes and timing become visible at that point. A rank with no work
still waits for the others, so a request that arrives mid-pass cannot start
early.

The default timing prices the whole pass at once: every rank's batch, idle
ranks included, goes to the performance model as one multi-rank
`ForwardPassMetrics` query, and each rank's forward takes that shared time from
its compute start. Fixed and polynomial timing, and the exceptions under
[engine replay timing](../../perf-model/configuration.md#engine-replay-timing),
keep pricing each rank's own prefill and decode, so the pass ends with the
slowest rank's own time.

<a id="session-affinity"></a>

Each attention-DP rank of each worker has its own prefix cache, so a
conversation reuses its history only on the rank that already holds it. With
`scheduler.session_affinity: true`, the first request of a session is placed by
the rules below and every later request of that session returns to the same
worker and rank. Disaggregated replay keeps one pin per session in the prefill
pool and another in the decode pool; one setting controls both, so the
`prefill` and `decode` roles must carry the same value. Pins last for the whole
run: there is no TTL, and a pinned session stays on its rank when that rank is
busier than the others. Requests without a session id are placed as before,
and plain `synthetic` traffic, where every request is its own session, ignores
the field.

`recommend` keeps the affinity setting fixed for all candidates of each
topology. Aggregated and disaggregated candidates can use different values.
`predict` and `recommend` reject affinity on AFD workers. The runner must
advertise session affinity support for the selected topologies.

Turn it on for multi-turn traffic served by more than one cache, such as a
[Weka trace](../workloads.md) on several workers or ranks, where each agent
conversation resends its history on every turn. Affinity only chooses among
ranks that already exist. It does not look at what each cache holds, and it
adds no cache capacity: sessions pinned to one rank can still evict each other
when their prompts exceed that rank's G1, which a
[host tier](kv-cache.md#agentic-g2) relieves.

On the `engine` stack, requests are placed round-robin across workers and then
across the ranks of each worker by default. With
`workers.decode.scheduler.load_balance_method: total_tokens`, an unpinned
disaggregated decode request instead goes to the rank with the smallest token
budget, breaking ties by running plus waiting request count and then rank order.
Each dispatch charges only its prompt length. Before dispatch, at most once per
20 ms of virtual time, replay replaces these speculative budgets with fresh
scheduler snapshots: KV tokens in use (excluding evictable cache) plus tokens
in unallocated queues. Allocated decode transfers are counted once. Termination
is reflected by the next fresh snapshot, rather than subtracting the original
prompt from a budget that may now include generated KV. Snapshots are taken at
visible decode-pass completions, at most once per rank per 20 ms plus terminal
passes; this models SGLang's load reporting without shared-memory polling.

<a id="trtllm-adp-routing"></a>

With `workers.aggregated.scheduler.load_balance_method: trtllm_adp` on
`backend: trtllm`, workers still take turns, and within the worker an unpinned
request goes to the attention-DP rank that TensorRT-LLM's default
`DefaultADPRouter` (no KV-cache-aware or KV-balanced admission) picks. A rank
is a candidate while its active requests are below the expected count,
`max(ceil((active requests + 1) / attention_data), busiest rank)`; among the
candidates the rank with the fewest active prompt tokens wins, then the fewest
active requests, then the lowest rank. A request counts as active from its
placement until it ends. With equal prompt lengths this puts a closed-loop
replacement on the rank its finished request left, where `round_robin` would
alternate. TensorRT-LLM routes the requests it fetches at the head of an
executor iteration together, largest prompt first, and keeps a request in its
shared waiting queue while every rank holds `max_batch_size` requests; replay
routes each request when it arrives and queues it on the chosen rank. The rule
adapts `adp_router.py` in
[TensorRT-LLM 7a44720abe](https://github.com/NVIDIA/TensorRT-LLM/tree/7a44720abe0f72f78f45a9db4cf95d1d443aec77/tensorrt_llm/_torch/pyexecutor/scheduler)
(Apache-2.0).

A trace request that names a `dp_rank` keeps that rank. Worker counts are fixed for the whole run. The
[Dynamo stack](../dynamo.md) replaces placement with the KV Router and can scale
worker counts with the Planner; `startup_seconds` then delays each added worker.

## Scheduler

<a id="batch-limits"></a>

### Batch limits

`max_sequences` is per attention-DP rank on both backends. `max_batched_tokens`
is per attention-DP rank on vLLM and the worker's launch value on SGLang (see
the note below). A prefill role defaults
to `max_sequences: 1`, so each prefill rank runs one request at a time unless
you raise it.

> **SGLang note.** Set `scheduler.chunked_prefill_size` to control the prefill
> chunk budget independently of `max_batched_tokens`. This is a **worker-wide**
> budget: replay divides it by `attention_data` once. For example, 8192 with
> two attention-DP ranks gives each rank a 4096-token chunk budget.
> Each rank must receive at least one KV block. With an explicit chunk,
> `max_batched_tokens` also sets the per-rank prefill admission ceiling
> (`--max-prefill-tokens`), consistently in replay and generated deployments.
> If omitted, aggregated and disaggregated prefill workers use
> `max_batched_tokens` rounded down to a whole KV block (at least one block).
> A decode worker keeps SGLang's 8192-token default.

AFD workers configure their chunk window through `afd.chunked_prefill_size`.

Predict takes a positive integer. Recommend also accepts `choices` or an
integer `range` (linear or logarithmic), independently for each worker role.
For example, this recommendation fragment searches the prefill worker's chunk
size while retaining the decode worker's default:

```yaml
engine:
  backend: sglang
  workers:
    prefill:
      scheduler:
        chunked_prefill_size:
          choices: [4096, 8192, 16384]
```

The saved candidate prediction config contains the selected integer, so
replaying it uses the same chunk budget. Explicit chunk settings require
`backend: sglang`; they cannot be combined with a search over other backends.
Chunks must satisfy replay's KV block-size alignment. Deployment artifact
generation additionally requires multiples of 64; it rejects other explicit
chunks instead of silently rounding the evaluated budget.

<a id="pipeline-parallel-sglang-prefill"></a>

### Pipeline-parallel SGLang prefill

An SGLang disaggregated `prefill` worker accepts `parallelism.pipeline` above
one with an AIC timing model. SGLang's PP event loop feeds the next chunk of a
prompt into the first stage while the previous chunk runs on later stages, so
replay retires passes at the per-stage rate: the timing provider prices the
whole forward and replay divides it by `pipeline`. Each chunk still crosses the
remaining `pipeline - 1` stages in order, a stage taking it once the stage
before has finished it and the stage itself has finished the chunk ahead. The
KV handoff starts when the prompt's last chunk leaves the last stage: after
`pipeline - 1` more passes for equal chunks, and later when a short last chunk
follows a longer one. The worker counts
`tensor × attention_data × prefill_context × pipeline` GPUs. Fixed and
polynomial timing price one stage, so they reject `pipeline` above one, as do
other roles and backends, before capacity estimation.

With chunked prefill (the default), a long prompt is split across passes that
each respect the token budget. With `enable_chunked_prefill: false` on vLLM, a
prompt larger than `max_batched_tokens` can never be scheduled and the run
fails. Keep `max_batched_tokens` at least as large as the longest prompt.

SGLang checks the whole remaining prompt before admitting its first chunk.
The check protects the matched prefix from eviction and reserves one page
plus the remaining output budget (clipped at 4096 tokens by default).
Each admitted chunk charges page-rounded input and one page of overhead;
only the final chunk also reserves outputs. Thus, a small chunk size cannot
make an otherwise unfit request admissible. An in-flight chunk runs before
new requests, including with LPM, and may use a partial-page compute budget
to make progress.

Running requests reserve their remaining output budget at `new_token_ratio`.
Its initial value is `min(0.7 * schedule_conservativeness, 1)`, its floor is
14% of that initial value, and each non-retracting running-batch update
decays it by one six-hundredth of the initial-to-floor distance. Retraction
re-estimates it from the survivors. Fully idle workers reset it; queued or
transfer-held work does not. A skipped decode waiting for an in-flight
completion neither retracts requests nor decays the ratio.

The output budget in these checks is the request's requested maximum, as
SGLang reserves room for `max_new_tokens`. A request that carries exact output
tokens and a larger maximum stops generating at the exact tokens, while
admission, the running reservation, the retraction estimate and decode
preallocation keep using the maximum. A Rust API request (`max_output_tokens`)
and an inline `ReplaySpec.requests` entry (`output_tokens`) can carry such a
pair. Trace files cannot: their loaders reject an exact-token count that
differs from the output length.

With HiCache, a retracted request that loads its prefix back from the host
needs room for its remaining output budget only, and it recomputes the prefix
when that load could never fit in the pool. This holds whether or not the
maximum equals the exact token count.

### SGLang computed KV at completion

Sampling an output token does not compute that token's KV. Prefill commits
the prompt, and a later decode forward consumes the sampled token. For a
prompt of `P` tokens and `N` outputs, serial decoding and aggregated overlap
length stops commit `P + N - 1` tokens. PD overlap can run the final token
through another forward before observing completion, committing `P + N`.
Cached prefixes are rounded down to whole pages.

Speculative decoding commits accepted drafts but leaves the sampled bonus
token uncomputed. A length stop at the bonus commits `P + N - 1`; a stop
inside an accepted draft run commits `P + N`. An already-finished speculative
row does not commit more KV while awaiting result observation. These are
computed-token boundaries using existing token-page keys; EAGLE bigram
identity and EOS-based stops are separate from this model.

These boundaries apply to the simulator's emitted token stream. The existing
P/D replay regenerates the first output on the decode worker instead of carrying
the prefill worker's sampled token, so speculative burst alignment can differ
from SGLang's transferred-token path. Speculative decode radix caching and decode
overlap are not supported by the public configuration.

### SGLang disaggregated capacity

SGLang decode preallocation reserves **512 tokens per active request** by
default, including requests in transfer and transferred requests waiting to
run. It also protects enough space for one running request to finish. A
candidate's matched prefix is pinned before checking the budget; only its
missing, page-rounded prompt needs new KV pages. Admission stops at the first
request that cannot fit. A prompt whose footprint plus the configured reserve
exceeds the whole pool is rejected at the destination command boundary.

The native Rust/JSON `engine.sglang` controls are:

| Field | Default | Meaning |
|---|---|---|
| `num_reserved_decode_tokens` | `512` | Decode headroom per preallocated request. A smaller value supports intentionally small synthetic KV pools; zero still retains the completion guard. |
| `disaggregation_decode_extra_slots` | unset | Extra decode request rows for transfers. Unset uses twice the explicit per-rank sequence limit when it is at most 32, otherwise zero. |

These controls apply to PD decode and are not YAML scheduler fields.
The effective running-request limit is capped at half the KV token capacity.
With native `max_num_seqs: null`, it is derived from KV capacity and context
length, bounded to 2,048–4,096 before that cap. An omitted `max_num_seqs` keeps
AISim's explicit default of 256. Decode has that many running
slots, the configured extra transfer rows, and twice the running limit in
transfer metadata slots. Transfer completion releases metadata; request rows
remain occupied until completion, cancellation, or retraction.

Retracted decodes restore private KV before new transfers are admitted or
transferred requests enter the running batch. They do not re-match the radix
cache or run a new prefill. The simulator models allocation and restoration
ordering, without a separate host-copy latency for these backups. On prefill
workers, completed sources retain their request row and KV until transfer
release, so waiting sources may be blocked even when no prefill is running.

<a id="vllm-prefill-schedule-interval"></a>

### vLLM prefill schedule interval

For `recommend`, set `workers.aggregated.scheduler.prefill_schedule_interval` to a
positive integer or a list under `choices`. Only aggregated vLLM candidates with
`attention_data > 1` use this domain. DP1 and disaggregated candidates use 1.

`prefill_schedule_interval: N` admits prefill work only on every `N`-th pass of
an attention-DP group. It mirrors vLLM's `prefill_schedule_interval`, which
keeps decode steps balanced across DP ranks. It has an effect only when
`attention_data` is above 1. vLLM 0.33.0 also applies the interval without
data parallelism, and it gives a dense DP rank its own cadence; see vLLM
v0.33.0 [`scheduler.py:396-425`](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/sched/scheduler.py#L396-L425)
and [`:780-791`](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/sched/scheduler.py#L780-L791).
Replay does not model that. A grouped FPM cache on vLLM 0.33.0 refuses an
interval above 1 with prefix caching. A grouped prefill or decode rank on vLLM
0.33.0 refuses it with prefix caching on or off. Both refusals also apply with
`attention_data` above 1, where vLLM 0.33.0 leaves the cadence of a MoE model
to its DP engine core, as replay models it. The validation of a rank does not
see the attention DP size. Where replay accepts the interval, it applies it
only for `attention_data` above 1.

```yaml
engine:
  mode: aggregated
  model: nvidia/Kimi-K2.5-NVFP4
  hardware: b200_sxm
  backend: vllm
  workers:
    aggregated:
      parallelism: {attention_data: 8, moe_expert: 8}
      scheduler: {prefill_schedule_interval: 4}
```

On the passes in between:

- running decodes continue;
- a prompt with more than one prefill token remaining waits;
- connector loads, received P/D handoffs, and prompts with at most one token
  left can still advance.

If an admitting pass had to leave requests waiting for scheduler capacity, the
next pass may admit again. The counter resets when the whole DP group drains.
vLLM checks for a drained group every 32 steps and may run extra dummy steps;
Replay resets immediately, so the phase can differ for requests that arrive in
that window. Behavior follows vLLM at commit
[`e2fa285`](https://github.com/vllm-project/vllm/tree/e2fa28594f7baad142a426b0b6a2cfe2c79201c7).

<a id="vllm-async-scheduling"></a>

### vLLM async scheduling

`async_scheduling` mirrors vLLM's `--async-scheduling` and
`--no-async-scheduling`. Replay defaults to async scheduling unless it uses
ngram drafts or combines [MTP and G2 host offload](speculation.md#registered-schemes)
without a recurrent state cache. Both configurations reject an explicit
`true`. vLLM v0.28.0 turns async scheduling off for ngram drafts, pooling models, some
speculative and executor settings and ROCm DeepEP DBO, so set it
explicitly to match such a deployment.

With async scheduling, a busy vLLM engine keeps two batches committed: one
running and the next queued behind it. When the running batch finishes, vLLM
processes its outputs, reads the requests that have arrived, and commits
another batch. Replay assumes that this happens before a client can react to
those outputs; without [`launch`](#vllm-pass-launch) it does not model when
outputs reach the client. The earliest batch a request may join is therefore
the first one committed after it arrives, and sequence limits, the token
budget or KV capacity can delay it further:

- A request that arrives while a pass runs skips the pass already queued and
  joins the one after it.
- A request that arrives as a pass ends counts as a reaction to that pass's
  outputs, such as a closed-loop client's next request, and also skips the
  pass committed at that boundary. An open-loop arrival that lands exactly on
  a pass end is therefore admitted one pass late.
- An idle engine admits an arrival at the next pass. So does an engine whose
  queued pass has no other work, because vLLM runs that empty batch at once.
- With [`engine.kv_connector`](README.md#kv-connector) on a worker with one
  rank in all, a request that arrives during a pass with connector work also
  joins the next pass. The driver that builds the engine states its
  tensor-parallel size; without a stated size of 1 the rule does not apply.

Requests submitted to a disaggregated prefill role follow the same rule. A
decode role admits received KV handoffs as before.

```yaml
engine:
  backend: vllm
  workers:
    aggregated:
      scheduler: {async_scheduling: false}
```

With `async_scheduling: false`, an arrival joins the next pass. Behavior
follows `EngineCore.step_with_batch_queue` and `VllmConfig.max_concurrent_batches`
in vLLM
[v0.28.0](https://github.com/vllm-project/vllm/tree/2cf0a6915ce544dc493a0990f2ea38d81601128a).
Pipeline parallelism deepens vLLM's batch queue, but engine replay does not
model it. AFD companion workers do not model async scheduling and reject
`true`.

Under KV pressure, async scheduling also changes when blocks are freed and
which requests can be preempted:

- vLLM frees a finished request's blocks when it processes the outputs of the
  pass the request finished in, after it has committed the next pass. Blocks
  that a request frees in pass k therefore first serve pass k+2. A pass with no
  work lets vLLM process the previous pass at once, so replay then commits
  another pass at the same instant. The empty pass runs no forward and carries
  no forward-pass snapshot, as Dynamo's vLLM recorder skips empty batches. The
  engine protocol still reports an all-zero `forward_pass_metrics` for it, which
  a consumer that mirrors that recorder skips.
- vLLM frees the blocks that a running request no longer needs, such as a
  previous state block or the blocks below a sliding window, on the processed
  token count, which leaves out the tokens of the pass in flight. A block
  skipped on that basis in pass k is freed when pass k+2 is formed if the
  request runs in it. See
  [KV cache](kv-cache.md#other-cache-modes). Replay does this on an aggregated
  worker with a grouped cache, except, with prefix caching on, in the
  layouts that the known differences in
  [KV cache](kv-cache.md#other-cache-modes) name: there it
  frees such a block when pass k+1 is formed, one pass earlier than vLLM. A
  prefill or decode worker with a grouped cache retires blocks by processed
  token count when pass k+2 is formed. For a hit inside a state block on an
  async grouped decode worker, replay releases the copy source at the end of
  the scheduling pass that takes the copy. A [state cache](kv-cache.md#state-cache)
  frees a previous state copy when pass k+1 is formed on every worker.
- With a CPU tier (`kv_cache.host_offload`), vLLM does not free the blocks of a
  request that the pass in flight runs until that pass ends, so it does not
  preempt that request. A running request that needs its blocks waits for the
  next pass instead.

vLLM defers the same frees for a P/D connector that consumes KV (`kv_role`
`kv_consumer` or `kv_both`). Replay does not model a P/D connector's role. It
applies the third rule with a CPU tier. On a prefill or decode worker with a
grouped cache it also does not preempt a request that the pass in flight
runs, whatever the role of the connector, so also where vLLM runs a prefill
worker as `kv_producer` and has no such rule (see
[KV cache](kv-cache.md#other-cache-modes)). A prefill or decode worker with a
linear cache and no CPU tier can preempt such a request. These rules follow
`Scheduler` and
`KVCacheManager.allocate_slots` in vLLM
[v0.30.0](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/sched/scheduler.py)
([`kv_cache_manager.py`](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/kv_cache_manager.py)),
the first release that stops the allocation instead of preempting such a
request.

<a id="vllm-pass-launch"></a>

### vLLM pass launch

Each iteration of vLLM's async engine loop decides a pass, launches it on the
GPU, then waits for the previous pass's sampled tokens and returns that pass's
outputs. `launch` models when this happens from the CPU time each launch
takes, so that:

- a pass's outputs reach the client once the next pass is launched, never
  before the pass ends. Without `launch` they leave at the pass end, which is
  too early when a short decode pass is followed by a pass with a long launch;
- an arrival joins the first pass decided after it. vLLM decides a pass once
  it has launched the previous one and the pass before that has ended, so a
  request that arrives early in a long pass can join the next pass, while
  counting passes would make it skip the pass already queued;
- with an `offloading_v0_32` or `simple_cpu_v0_32` CPU tier, a request whose
  prefix loads from that tier waits for vLLM to see the copy finish. See
  [CPU-tier loads](#vllm-cpu-tier-loads).

```yaml
engine:
  backend: vllm
  workers:
    aggregated:
      scheduler:
        launch:
          decode_ms: 5
          piecewise_ms: 50
          eager_ms: 150
          max_cudagraph_capture_size: 512
          eager_queue_fraction: 0.4
```

A pass with more than `max_cudagraph_capture_size` scheduled tokens (vLLM's
option of that name) runs eager, with or without prefill, and its launch takes
`eager_ms`. A smaller pass takes `piecewise_ms` with prefill and `decode_ms`
without. An eager pass launches many kernels, so once the CUDA launch queue is
full its launch ends no earlier than `eager_queue_fraction` of the way through
the pass. A launch never ends after its pass. An engine that was idle decides
a pass when a request arrives.

Measure the launch costs on your own deployment, for example from an Nsight
Systems trace of the engine core: the time from `schedule()` to the end of
`sample_tokens()` for each kind of pass, and for eager passes how far the GPU
has got when that launch ends. They depend mostly on the model, the engine
version and the host CPU; the values above are only an illustration.

FPM records from Dynamo's current vLLM producer already hold the part of the
next pass's launch that a pass did not hide (see
[collecting the FPM stream](../../perf-model/fpm_ml/learned-forward-pass-model.md#1-collect-the-fpm-stream)),
so timing fitted on them counts those launches twice with `launch` on, until
the producer times passes with CUDA events. When the timing fit sets
`estimator_config.fpm_regression.fit.linear.max_cudagraph_capture_size`, it
must equal `launch.max_cudagraph_capture_size`; replay rejects the role
otherwise.

`launch` needs aggregated vLLM workers with async scheduling and one GPU each
(`tensor`, `pipeline`, `attention_data` and `prefill_context` of 1): only then
does vLLM run its uniprocess executor, which launches a pass inside the engine
loop. With more GPUs its multiprocess executor returns a pass's outputs
independently of the next launch. `launch` keeps the same forward-time
estimate for a given batch. It can change which pass admits an arrival or a
CPU-tier restore, and a pass can wait for transfers before starting. With
[response detokenization](README.md#detokenization), a pass's outputs start
detokenizing when vLLM returns them. Only the `engine` stack, offline or
online, releases the outputs a rank holds, so other runners reject `launch`. Behavior
follows `EngineCore.step_with_batch_queue` in vLLM
[v0.30.0](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/engine/core.py),
its
[uniprocess executor](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/executor/uniproc_executor.py),
which
[`ParallelConfig`](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/config/parallel.py)
selects for one GPU, and the CUDA-graph
[`dispatch`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/cudagraph_utils.py)
of v0.32.0.

<a id="vllm-cpu-tier-loads"></a>

#### CPU-tier loads

vLLM Model Runner V2 starts an asynchronous CPU-tier load after the launch of
the pass that issued it, and learns that the load finished only when a later
pass checks the connector at the end of its own launch. It processes that pass's outputs after
it has decided the next pass, so the request is first schedulable two passes
after the check. For example, if pass 10 issues a load whose copy ends while
pass 11 is launching, pass 11's check sees it and pass 13 is the first pass
that can schedule the request.

With `launch`, replay follows these Model Runner V2 rules for the
[connector profiles](kv-cache.md#g2-connector-profiles) of vLLM v0.32.0.
Model Runner V1 checks the connector at a different point in the step; its
CPU-tier load timing is not covered by these rules.

Replay conservatively excludes the issuing pass's own poll, including when
an instantaneous copy ends at that poll's timestamp. The first eligible poll
belongs to a later pass; with a two-pass queue, a load issued by pass m and
seen by pass m+1 is first schedulable at m+3.

The connector-specific copy timing is:

- `offloading_v0_32`: each load is its own copy, which starts once the issuing
  pass's GPU work ends and the previous copy is done. Another request that
  needs the same blocks waits for the load until vLLM has seen the copy
  finish. Before launching a pass that preempts a request or reuses a GPU
  block still being copied to the CPU, vLLM waits for the affected stores.
  Replay checks block reuse at pass formation. For a preempted request,
  the wait also includes its store if it finishes between the queued
  decision and pass formation. The connector poll follows that wait.
- `simple_cpu_v0_32`: a copy thread copies the issuing pass's loads as one
  batch, from the end of that pass's launch, without waiting for its GPU work
  but after the previous batch; vLLM sees them finish together. If a store
  held a destination GPU block past the launch, the batch also waits for
  that store to finish before copying.
- `simple_cpu_v0_32`, preemption: before launching a pass that preempts a
  request, vLLM waits for transfers submitted by earlier passes. Replay
  starts the launch and forward no earlier than the latest completion of
  those transfers, including copies that finish between the scheduling
  decision and pass formation. The pass submits its own loads after launch.
  Its connector check, the return of the previous pass's outputs and the
  next decision follow from that launch.
- An engine that schedules nothing takes empty steps, each of which checks the
  connector. Replay prices them at zero, so such an engine sees a load when
  its copy ends. vLLM sleeps 1 ms after each empty step, so it schedules the
  request a few milliseconds later.

Replay releases a load's CPU source-block pins when the copy finishes, but
never before replay forms the issuing pass. A SimpleCPU copy can finish
earlier in the connector's timeline: if it ends at T + 55 ms but replay forms
the issuing pass at T + 100 ms, the physical pin release is clamped to
T + 100 ms. Poll eligibility still uses the earlier T + 55 ms copy end.
With `offloading_v0_32`, it still retains the load's lookup keys until the
scheduler activates the load after polling. vLLM keeps the source blocks
pinned until it observes completion. This is an approximation under cache
pressure: a competing store can evict the unpinned CPU blocks before the
poll, so a later request may miss rather than wait for the existing load.
Canceling one in-flight load in a SimpleCPU batch immediately releases its G2
source pins and G1 destination reservation in replay. The other loads keep the
batch's original completion time.

Each check comes at the end of a launch, and only `launch` times launches, so
the rule needs no setting of its own and applies only with `launch`. Without
it, a request can join the first pass decided after its copy ends. A uniform
token cache using `offloading_v0_24` keeps that behavior with `launch`. A
rank-local pool with a sliding-window [state cache](kv-cache.md#state-cache) follows
`offloading_v0_32` under either offloading name. With MTP and a CPU tier,
launch timing requires a recurrent state cache and
[`disable_eagle_block_drop: true`](speculation.md#prefix-caching). MTP with a
uniform or sliding-window cache and a CPU tier uses synchronous scheduling.
vLLM v0.33.0 checks the connector before the draft model's pass under MTP;
these profiles follow v0.32.0.
Behavior follows `ActiveKVConnector.post_forward` in vLLM
[v0.32.0](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/kv_connector.py),
called at the end of `GPUModelRunner.sample_tokens`; the scheduler's
`_update_from_kv_xfer_finished` and `_handle_blocked_waiting_request`; the
offloading connector's
[`transfer_async`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_offload/cpu/gpu_worker.py),
whose stream waits for the compute stream and the previous transfer; and
SimpleCPU's
[`build_connector_meta`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/simple_kv_offload/manager.py),
which puts a step's loads in one event, and its
[copy thread](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/simple_kv_offload/copy_backend.py).

<a id="tensorrt-llm-overlap-scheduler"></a>

### TensorRT-LLM overlap scheduler

`async_scheduling` mirrors TensorRT-LLM's PyExecutor overlap scheduler. Left
unset, it is on for aggregated and decode workers and off for disaggregated
prefill workers, which TensorRT-LLM's disaggregated serving guide and AISim's
own TensorRT-LLM generator rules run with `disable_overlap_scheduler: true`.
Set it when a deployment differs, for example to `false` on an aggregated
worker that sets `disable_overlap_scheduler: true`. Each executor
iteration fetches new requests, schedules and launches its batch while the
previous pass is still on the GPU, then waits for that pass and returns its
outputs (`PyExecutor._executor_loop_overlap`). Replay keeps the same two
batches committed and applies the rules of
[vLLM async scheduling](#vllm-async-scheduling):

- A request that arrives while pass k runs joins pass k+2: pass k+1 was
  scheduled before it arrived.
- A request that arrives as pass k ends, such as a closed-loop client's
  replacement for a request that pass k finished, joins pass k+3: TensorRT-LLM
  returns pass k's outputs only after it has launched pass k+1, and the
  replacement reaches the next iteration head, which schedules pass k+2, too
  late.
- An idle engine, or one whose committed pass has no work, admits an arrival
  at the next pass.
- A request that finishes in pass k releases its KV cache when the executor
  processes pass k's outputs (`_process_previous_batch`), after it has
  scheduled pass k+1, so those blocks first serve pass k+2.

Outputs and first tokens still leave at the end of their pass. The executor's
host time per iteration is not priced: the next pass starts when the previous
one ends. A request that finished in pass k gives up its `max_sequences` slot
at once, so a request already waiting can take it in pass k+1. TensorRT-LLM
counts a finishing request against `max_batch_size` until it has processed
pass k's outputs when the model has a recurrent-state pool, whose slots get no
overlap headroom (`should_enable_overlap_headroom`), so there the slot first
serves pass k+2. Closed-loop replacements, which join pass k+3, are not
affected.

```yaml
engine:
  backend: trtllm
  workers:
    aggregated:
      scheduler: {async_scheduling: false}
```

If a replay config uses `overlap_scheduler`, rename it to `async_scheduling`
and keep the same boolean value.

With `async_scheduling: false`, an arrival joins the next pass and a finished
request's blocks serve the next pass, as in TensorRT-LLM's serial
`_executor_loop`. Behavior follows
[TensorRT-LLM 7a44720abe](https://github.com/NVIDIA/TensorRT-LLM/blob/7a44720abe0f72f78f45a9db4cf95d1d443aec77/tensorrt_llm/_torch/pyexecutor/py_executor.py)
(Apache-2.0).

<a id="trtllm-adp-context-balancing"></a>

### TensorRT-LLM attention-DP context balancing

`attention_dp_balance` mirrors TensorRT-LLM's `_balance_adp_requests` for an
aggregated worker with attention DP greater than 1. While every rank is still
generating, a rank holding new context work waits for context work to be
present on every rank. If that does not happen within `timeout_iters` group
passes, replay admits the context anyway; `timeout_iters` counts group passes,
including pure-decode passes, as TensorRT-LLM does. Once every rank has context
work, `batching_wait_iters` counts additional full-generation passes to batch
before the contexts are admitted. A rank whose generation is not yet running
does not hold back cold-start context work.

```yaml
engine:
  backend: trtllm
  workers:
    aggregated:
      parallelism: {attention_data: 4}
      scheduler:
        attention_dp_balance: {timeout_iters: 50, batching_wait_iters: 0}
```

Behavior follows
[TensorRT-LLM a9aab960](https://github.com/NVIDIA/TensorRT-LLM/blob/a9aab9605ab233104355a72770a8cc13ce365280/tensorrt_llm/_torch/pyexecutor/py_executor.py)
(Apache-2.0).

### SGLang batch-selection cost

`scheduler_select_time_ms` adds measured CPU batch-selection time to each
productive pass of a non-overlapped SGLang worker. For attention DP, measure
the union of batch-selection intervals that lie between completion of the
previous pass on all ranks and the first forward launch of the next pass.
Use a cost representative of the deployment and workload. The engine clock
includes the cost once per group. Active and idle ranks exclude the selection
cost from forward-pass telemetry. Idle and same-timestamp retry passes with no
model work take their usual time.

Predict uses `type: afd` for AFD workers and rejects a positive selection cost
on those workers. The public predict timing schema accepts `default`, `fixed`,
and `polynomial`. Native replay configurations can also supply an external
timing model. Native validation rejects a positive selection cost with either
the `afd` or `aic-afd` external provider, including when AFD metadata is absent.

Use this option with forward-only timing and exclude any time already priced
by the configured timing provider, such as an observed whole-iteration cost.

<a id="sglang-prefilldecode-interval"></a>

### SGLang prefill/decode interval

For `recommend`, set `workers.aggregated.scheduler.prefill_decode_interval` to a
nonnegative integer or a list under `choices`. Only aggregated SGLang candidates
with `attention_data > 1` use this domain. DP1 and disaggregated candidates use 0.
A mixed-backend search can declare both intervals under the same aggregated worker.
The optimizer visits each eligible backend and interval in turn while searching its other settings.

`prefill_decode_interval: N` blocks new prefill and prefill-chunk continuation
for the next `N` scheduler rounds after a round that ran prefill (an EXTEND
forward). `0` disables it. For `N = 2`, with prefill still queued:

| Round | Work on a rank |
| --- | --- |
| 0 | Prefill; blocks the next two rounds |
| 1 | Decode, or idle |
| 2 | Decode, or idle |
| 3 | Prefill; blocks the next two rounds |

```yaml
engine:
  mode: aggregated
  model: nvidia/Kimi-K2.5-NVFP4
  hardware: b200_sxm
  backend: sglang
  workers:
    aggregated:
      parallelism: {attention_data: 8, moe_expert: 8}
      scheduler: {prefill_decode_interval: 20}
```

Each blocked round counts once, whether it decodes, emits several speculative
tokens, or is idle. Idle blocked rounds take zero modeled time. If any rank of
the DP group ran prefill, every rank of the group is blocked, as in SGLang's
synchronized DP attention. Received P/D handoffs can still start decoding.

Not modeled: mixed-chunk forwards, SGLang's separate prefill delayer, CPU and
collective overhead, and idle sleeping. In speculative DP attention, SGLang can
force a peer rank idle while another rank prefills; Replay still lets that peer
decode in the same round. Behavior follows SGLang at commit
[`20621aa`](https://github.com/sgl-project/sglang/blob/20621aa14bda7726a8a968f326198eac61717fef/python/sglang/srt/managers/scheduler.py#L1211).

<a id="sglang-host-loop-frontend-and-vision"></a>

### SGLang host loop, frontend and vision

`host_loop: true` models each pass of an SGLang aggregated or prefill worker as
one iteration of the overlap scheduler loop (`event_loop_overlap`): requests are
received at iteration boundaries and a forward's outputs become visible one
iteration later. `frontend` or `host_profile` adds the request path ahead of
the scheduler as pools of black-box stages and implies `host_loop`; `vision`
sizes the embedding cache and lays out the vision tower for images encoded on
the worker. In disaggregated mode the fields go on `workers.prefill` and
`workers.decode` stays a plain worker.

```yaml
traffic:
  source:
    type: synthetic
    input_tokens: 128
    output_tokens: 32
    images: {height: 1024, width: 1024, count: 1, encoding: png, identity: unique}
  load: {type: concurrency, concurrency: 4}
  stop: {requests: 32}
engine:
  model: Qwen/Qwen3-VL-8B-Instruct
  hardware: h200_sxm
  backend: sglang
  workers:
    aggregated:
      scheduler: {max_batched_tokens: 8192, max_sequences: 64}
      host_profile: {path: ./host-costs.json, frontend: python}
      vision: {cache_mib: 100, encoder_parallel: tp}
```

```bash
python -m aisim.vl.collect --config prediction.yaml --sglang-python <serving venv python>
aisim predict --stack engine --config prediction.yaml
```

`collect` times the real SGLang frontend objects on the serving host (no GPU
needed) and adds one row per feature transport the frontend serves, keyed by
model, frontend, feature transport and image shape, to the table at
`host_profile.path`; a prediction whose workload has no row fails and prints
the `collect` command that adds it. Requires
`backend: sglang`, `pipeline: 1`, `attention_data: 1` and context parallelism
(`prefill_context`, `decode_context`) at `1`; images encoded on the
worker also require default timing. Image traffic takes either this path or an
encoder pool ([EPD](analytical.md#epd)), never both. The reported stage means
and per-request milestones are listed in the
[CLI reference](../../reference/cli.md#standard-output); mechanics and
approximations are on [SGLang VL host loop](sglang-vl-host-loop.md).

`collect` runs from an interpreter with aisim installed (Python 3.11 to
3.13) and launches the measurement in the serving venv named by
`--sglang-python`; the two are separate environments whenever the serving
venv's Python is older than aisim supports. `engine.backend_version`
selects the packaged GPU performance data, while the table is measured with the
serving host's sglang 0.5.19, on which the frontend stages are defined; the two
pins are independent.

### Backend scheduling differences

Each backend uses its own scheduling and preemption rules. With attention DP
above 1, SGLang ranks divide `chunked_prefill_size` by `attention_data` and
scale the output-reservation conservativeness by 0.3, as SGLang does at launch.
P/D handoff order also differs by backend; see
[P/D KV transfer](kv-transfer.md#handoff).

## Limitations

- Placement on the `engine` stack is round-robin (or token-balanced with `total_tokens`, or TensorRT-LLM's attention-DP router with `trtllm_adp`) and ignores cache overlap.
- Worker counts are fixed unless the Dynamo Planner scales them.
- Attention-DP ranks are synchronized per pass. Rank-to-rank communication time
  is part of the forward-pass estimate, not a separately modeled event.
