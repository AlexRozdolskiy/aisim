<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Replay engine

`engine` describes the deployment that replays the [workload](../workloads.md):
the model, hardware and backend, the worker pools and their parallelism,
scheduler limits, KV cache, P/D transfer and speculative decoding. Every
`predict` and `recommend` configuration has one `engine` block next to
`traffic`.

```yaml
engine:
  mode: aggregated            # deployment shape
  model: Qwen/Qwen3-32B-FP8
  hardware: h200_sxm
  backend: vllm
  workers:                    # one entry per worker role
    aggregated:
      parallelism: {}         # replicas, TP, PP, attention DP, MoE TP/EP, CP
      scheduler: {}           # batch limits and backend cadence
      kv_cache: {}            # G1 capacity, prefix caching, G2/G3 offload
      timing: {}              # forward-pass timing provider
  # kv_transfer: {...}        # P/D only
  # speculation: {...}        # optional ngram speculative decoding
  # ais_perf_model: {...}     # optional perf model of each worker type
```

The smallest valid block sets `model`, `hardware` and an empty worker role:

```yaml
engine:
  model: Qwen/Qwen3-32B-FP8
  hardware: h200_sxm
  workers:
    aggregated: {}
```

With every other field omitted, it is equivalent to:

```yaml
engine:
  mode: aggregated
  model: Qwen/Qwen3-32B-FP8
  hardware: h200_sxm
  backend: vllm
  context_length: max
  workers:
    aggregated:
      parallelism: {replicas: 1, tensor: 1, pipeline: 1, attention_data: 1, moe_tensor: 1, moe_expert: 1}
      scheduler: {max_batched_tokens: 8192, max_sequences: 256}
      kv_cache:
        block_size: 64
        prefix_caching: true
        bytes_per_token: auto
        capacity: {type: default, memory_fraction: 0.9}
      timing: {type: default}
      startup_seconds: 0
```

In `recommend`, omitted `mode`, `backend` and parallelism fields become search
domains instead of the single values above; see
[Sweeper search space](../../sweeper/search-space.md).

## Read by block

| Block | Page |
| --- | --- |
| `engine.mode`, `model`, `hardware`, `backend`, `backend_version`, `context_length`, `workers` roles, `tokenization`, `extra_cpu_overhead`, `detokenization`, `kv_connector` | [This page](#deployment-fields) |
| `engine.workers.<role>.{hardware, startup_seconds, parallelism, scheduler}`, `engine.enable_chunked_prefill` | [Workers](workers.md) |
| `engine.workers.<role>.kv_cache` | [KV cache](kv-cache.md) |
| `engine.kv_transfer` | [P/D KV transfer](kv-transfer.md) |
| `engine.speculation`, `engine.nextn`, `engine.nextn_accepted`, `engine.nextn_acceptance_sampling` | [Speculative decoding](speculation.md) |
| `engine.workers.<role>.afd`, `engine.workers.encoder` | [Analytical AFD and EPD](analytical.md) |
| `engine.workers.{aggregated,prefill}.{host_loop, frontend, host_profile, vision}` | [Workers](workers.md#sglang-host-loop-frontend-and-vision); design on [SGLang VL host loop](sglang-vl-host-loop.md) |
| `engine.ais_perf_model` | [This page](#ais-perf-model); the value format is on [Performance-model configuration](../../perf-model/configuration.md#unified-perf-model-input) |
| `engine.workers.<role>.timing`, quantization and kernel selectors, and the deprecated estimator fields (`estimation_mode`, `database_mode` and the others listed under [Perf model](#ais-perf-model)) | [Performance-model configuration](../../perf-model/configuration.md) |

Engine prediction and recommendation accept `auto`, `op_level`,
`fpm_interpolation`, `fpm_regression`, and `fpm_learned` in their global and
worker timing selection schemas. Replay prices every pass of a regression or
learned role with one `ForwardPassMetrics` query over the worker's
attention-DP ranks, adding the per-request lengths a learned artifact reads,
and rejects such a role when its model lacks a workload store the role needs,
hosts the vision encoder or uses speculative decoding other than the MTP depth
a vLLM regression was fitted at; see
[engine replay timing](../../perf-model/configuration.md#engine-replay-timing).
These roles are latency-only, so their replay reports no power.

The lower-level Rust `EngineConfig` also accepts
`trtllm.hybrid_snapshots.prefill_eager_sync_overhead_ms` (default `0.0`).
For TRT-LLM, this adds that many milliseconds once per step containing an
individual prefill chunk larger than 128 tokens. It is not a replay YAML
field. The other lower-level `trtllm.hybrid_snapshots` fields are:

| Field | Default | Rules |
|---|---|---|
| `periodic_snapshot_interval` | Unset | Positive multiple of `block_size`. |
| `enable_branch_snapshot` | `true` | Retain a state at shared-prefix junctions when a state slot is available. |
| `force_chunk_at_snapshots` | `true` | End prefill chunks at configured snapshot boundaries. |
| `spec_state_mode` | `intermediate_promotion` | `intermediate_promotion` reserves a state slot for each speculative intermediate; `state_replay` does not. |

TRT-LLM recurrent `state_cache` requires a positive `max_state_slots` for its
independent state pool. Snapshot slots share that pool and old unpinned
snapshots are evicted when needed. Disaggregated workers with a state cache
must disable prefix caching. With native host offload, use the
`trtllm_kvcm_v2` connector and `prefix_match_unit` equal to `block_size`.

The lower-level Rust `EngineConfig` also accepts `trtllm.sparse_kv_offload`;
these are not replay YAML fields:

| Field | Default | Rules |
|---|---|---|
| `host_history_blocks` | Required | Positive host-history capacity across active and destination-reserved requests. |
| `arena_blocks_per_request` | Required | Positive GPU working-set blocks per request, at most `num_gpu_blocks`. |

History admission reserves each request through completion and waits FIFO for
capacity. Sparse offload requires TRT-LLM and cannot be combined with
speculative decoding. Configure the matching op-level timing settings separately
when pricing sparse host fetches.

Field tables on these pages use the following columns:

- **Default** is the value used when the field is omitted in `predict`.
- **Recommend** is `fixed` when `recommend` accepts only a concrete value,
  `predict only` when `recommend` rejects the field, or the default search
  domain when `recommend` searches it.

<a id="deployment-fields"></a>

## Deployment fields

| Knob | Default | Recommend | Rules |
|---|---|---|---|
| `engine.mode` | `aggregated` | `{choices: [aggregated, disaggregated]}` | `aggregated` or `disaggregated`. AFD is a per-role worker type described in [Analytical AFD and EPD](analytical.md). |
| `engine.model` | Required | fixed | Hugging Face ID or local model directory. |
| `engine.hardware` | Required | `auto` allowed | System identifier, such as `h200_sxm`. `auto` is recommendation-only and resolves from `optimization.hardware`. |
| `engine.backend` | `vllm` | `{choices: [vllm, sglang]}` | `vllm`, `sglang`, or `trtllm`. Selects both the scheduler semantics and the performance data. |
| `engine.backend_version` | `current` without an FPM profile | fixed | Selects performance data. Without an FPM profile, use a queryable alias or its version for the hardware and backend. Frozen learned artifacts retain an identity-bound alias in timing and recommendation exports; deployment checks and memory sizing use its resolved release. An FPM profile requires the literal version of a matching deployment. A grouped cache with prefix caching enabled or with prefill and decode ranks requires `0.31.0`, `0.32.0` or `0.33.0`. Replay passes this release to the rank as `vllm_version` for its prefix and transfer rules. See [backend versions](#backend-versions) and [grouped caches](kv-cache.md#other-cache-modes). |
| `engine.context_length` | `max` | fixed | Positive prompt-plus-output token limit, or `max`. With a number, prompts at or above the limit are rejected and generation stops at the limit. For ordinary workers, `max` applies the model config's maximum on vLLM; SGLang and TensorRT-LLM then run without a limit. For fixed synthetic AFD traffic, omission reserves the workload length while retaining the model ceiling and default prefill budget; explicit `max` applies the finite model window to both scheduling and reservation. See [AFD memory and capacity](analytical.md#memory-and-capacity). |
| `engine.workers` | Required | Per mode | Role mappings; see [Worker roles](#worker-roles). A role may be `{}` to use all defaults. |
| `engine.ais_perf_model` | Unset | fixed | One perf-model config, or a list with one config per worker type. Sets the estimator of each worker and replaces the deprecated estimator fields; see [Perf model](#ais-perf-model). Rejected with AFD, an encoder pool, and `fixed` or `polynomial` timing. |
| `engine.tokenization` | Unset (off) | fixed | Optional `workers` (positive integer, default `1`), `base_ms` and `per_input_token_us` (finite and non-negative, default `0`). Tokenizes each request on its worker before the engine; see [Request tokenization](#tokenization). A prediction caller that opts in to [measured CPU overhead](#measured-cpu-overhead) fills it when unset. Supports aggregated and disaggregated token replay on `--stack engine`. Prediction supports offline and online replay. Recommendation runs offline. Worker scaling, AFD, encoder pools and SGLang frontend stages are unsupported. |
| `engine.extra_cpu_overhead` | Unset (off) | predict only | Optional `base_ms`, `per_input_token_us` and `jitter_ms` (finite and non-negative, default `0`). Delays every request before the engine by `base_ms + per_input_token_us × input tokens`, plus a uniform per-request draw in `[0, jitter_ms)`, without queueing; see [Extra CPU overhead](#extra-cpu-overhead). Filled like `engine.tokenization` by [measured CPU overhead](#measured-cpu-overhead). Same replay support and rejections as `engine.tokenization`. |
| `engine.detokenization` | Unset (off) | predict only | Optional `workers` (positive integer, default `1`), `base_ms` and `per_output_us` (finite and non-negative, default `0`). Detokenizes each pass's outputs on the worker that emits tokens before the client receives them; see [Response detokenization](#detokenization). Aggregated and disaggregated token replay on `--stack engine` only, offline and online; worker scaling, AFD, encoder pools and `traffic.load.agentic_profile` are rejected. |
| `engine.kv_connector` | Unset (off) | predict only | Exactly one of `launch` (AISim starts the connector workers; `out_dir` required) and `endpoint` (Unix socket path of workers you start; may contain `{worker}` and `{dp_rank}`; expanded paths must be unique), and `timeout_ms` (positive integer, default `30000`, for each complete reply). Replies are limited to 64 KiB, including the newline. Lets an external KV cache manager supply prompt tokens to the simulated engine; see [External KV manager](#kv-connector). One aggregated vLLM worker role with prefix caching, in online execution (`predict --online`); offline execution, `host_offload`, `g3_offload`, `kvcr`, `state_cache`, `scheduler.launch`, pipeline or context parallelism and speculative decoding are rejected. |

<a id="tokenization"></a>

## Request tokenization

A serving engine tokenizes each request in its server process before the
scheduler sees it, and longer prompts take longer. `engine.tokenization` models
this on every worker that receives new requests: the aggregated workers, or the
prefill workers in a disaggregated deployment.

```yaml
engine:
  tokenization:
    workers: 1
    base_ms: 0.7
    per_input_token_us: 1.6
```

Each worker has its own tokenizer with `workers` servers. After placement, a
request waits for a free server on its worker, takes
`base_ms + per_input_token_us × input tokens` on it, and then reaches that
worker's engine. Servers are taken first come, first served.

When you set this block for `recommend`, AISim uses the same values for
every candidate. Tokenization time counts toward ranking and SLA checks.
The saved prediction file includes the block so replay uses the same settings.

- With `workers: 1`, requests on a worker are tokenized one at a time in
  arrival order. A long prompt delays every request behind it, and requests
  reach the engine in arrival order.
- With more workers, a short prompt can finish before a long one that arrived
  earlier and reach the engine first.

Measured per-token costs by framework, tokenizer and host CPU are in the
[host-cost data](../../reference/host-cost-schema.md); there is no default for a deployment that has not been
measured.

Without this block, requests reach each engine at their arrival time, and
requests that arrive together keep their authored order; see
[same-timestamp admission](../workloads.md#same-timestamp-admission).

Set `workers` to the number of requests your engine tokenizes concurrently per
worker. The corresponding engine options are:

| Engine | Option | Default |
|---|---|---|
| vLLM | `--renderer-num-workers` per API server, times `--api-server-count` | 1, times 1 without data parallelism |
| SGLang | `--tokenizer-worker-num` | 1 |
| TensorRT-LLM (`trtllm-serve`) | `--num_input_processor_workers`, where available | 8 |

Measure `base_ms` and `per_input_token_us` on your own deployment. One way is
to send prompts of different lengths one at a time and fit the time from
request arrival to engine admission against input length. The per-token cost
depends mostly on the model's tokenizer and the host CPU. The values above
are only an illustration.

- TTFT and end-to-end latency are measured from the arrival time, so they
  include tokenization, as a client would observe.
- With `--capture-per-request`, each record has `tokenized_ms`, the time the
  request reached its worker's engine. Subtract it from `first_token_ms` for
  the engine-side TTFT, or from `first_admit_ms` for the engine queue time.
- Under `load.type: concurrency`, a request being tokenized holds its
  concurrency slot.
- With `traffic.stop.max_virtual_time_seconds`, a request still being
  tokenized at the cutoff is reported as incomplete.
- When an agentic profile cancels a request that is still being tokenized,
  the request never reaches the engine. Its tokenizer time stays reserved,
  so requests behind it on that worker are not released earlier.
- `aisim predict --online` runs the stage at the same virtual times. With an
  [external KV manager](#kv-connector), a request reaches its engine when its
  tokenization ends, also while a worker is loading or saving.
- Setting both costs to `0` is the same as omitting the block.

<a id="extra-cpu-overhead"></a>

## Extra CPU overhead

The serving path spends host-CPU time besides tokenization before a request
reaches the scheduler: receiving the HTTP body, input processing, and work
that precedes the first streamed chunk. `engine.extra_cpu_overhead` models it
on the same workers as [tokenization](#tokenization). AISim has no default for
it: set it from a measurement of your deployment. The values below are only an
illustration.

```yaml
engine:
  tokenization:
    per_input_token_us: 1.5
  extra_cpu_overhead:
    base_ms: 30
    per_input_token_us: 0.25
```

- Replay adds `base_ms + per_input_token_us × input tokens / 1000` after
  tokenization, or after arrival when tokenization is disabled. This delay
  occupies no tokenizer capacity.
- Latency metrics still start at arrival, a request holds its concurrency slot
  while delayed, and all values `0` is the same as omitting the block.
- `jitter_ms` adds a uniform draw in `[0, jitter_ms)` to each request's delay.
  It lets requests the client sends together reach the scheduler in different
  passes. Draws use a fixed seed and stage entry order. The spread contributes
  to TTFT and can break rank lockstep under
  [TensorRT-LLM forced acceptance with attention DP](speculation.md#trtllm-forced-acceptance).
- Like tokenization, it is a replay stage in front of the engine, not part of
  the forward-pass estimator: it does not change `estimate_forward_pass_time_ms`.

<a id="measured-cpu-overhead"></a>

### Measured CPU overhead

Both stages can be filled from measurements instead of by hand. A caller opts
in by naming the request endpoint and the serving nodes' host CPU model, for
example `prediction_to_replay_spec(config, cpu_overhead_endpoint="chat",
cpu_overhead_host_cpu="Intel(R) Xeon(R) Platinum 8559C")`; the AgentX accuracy
harness does this when run with `--serving-host-cpu`. The two arguments go together: a system name does
not say which CPU its hosts have. Replay then reads the
[host-cost data](../../reference/host-cost-schema.md) of the dataset revision
pinned in `aisim_core/data/host_cost_pin.json`, keyed by backend, backend
version, endpoint, host CPU and tokenizer:

- `engine.tokenization` comes from the tokenizer measurement, and
  `engine.extra_cpu_overhead` from the unqueued measurement (client TTFT minus
  engine time at one request in flight). The unqueued fixed and per-token
  terms are the measured totals less the tokenizer's, so the two stages
  reproduce the measured total. A measured total smaller than its paired
  tokenizer stage cannot be split this way and is refused with an error.
- A configured stage overrides the measurement as a whole. A block containing
  only `jitter_ms` adds the spread to the measured unqueued coefficients when a
  measurement is available and uses jitter alone otherwise. Setting either
  coefficient explicitly keeps whole-stage precedence, with omitted coefficients
  defaulting to `0`. For example, `extra_cpu_overhead: {base_ms: 0}` turns off
  the unqueued stage and `extra_cpu_overhead: {base_ms: 1}` has zero per-token
  cost. To change one coefficient and keep the measured value of the other,
  set both.
- An uncollected backend version reuses the closest collected one (at or
  below it, else the nearest above). An omitted `engine.backend_version` is
  the `current` default and resolves the way replay resolves it for the
  performance data: the `current` slot, else the latest version under
  performance roots without slots. A `fixed` or `polynomial` timing model
  reads no performance data, so with the version omitted nothing is applied;
  set `engine.backend_version` to apply the measurement. Host CPU, tokenizer
  and endpoint must match exactly.
- The vLLM tokenizer measurement includes prefix-cache block hashing, which
  vLLM runs only with prefix caching on (its default). The fit is applied
  whatever `prefix_caching` says; with prefix caching off it overstates the
  queued tokenizer stage (on B300 Qwen2, 1.532 instead of about
  1.230 µs/token without hashing). Set `engine.tokenization` by hand for that
  case.
- A deployment with no tokenizer measurement gets nothing: there is no
  default. Adapters, AFD, encoder pools and SGLang frontend stages are left
  unchanged. Offline and online replay are filled alike.
- `AISIM_HOST_COST_LOCAL=<dir>` reads a local dataset copy and
  `AISIM_HOST_COST_DATASET=<repo>@<revision>` another revision.

Measured on B300 (Intel Xeon Platinum 8559C):

| Deployment | `engine.tokenization` | `engine.extra_cpu_overhead` |
|---|---|---|
| vLLM 0.31.0, chat, Qwen2 tokenizer | 1.532 µs/token | 29.5 ms + 0.149 µs/token |
| SGLang 0.5.20 (unqueued) and 0.5.21 (tokenizer), chat, GLM tokenizer | 0.29 ms + 1.217 µs/token | 12.29 ms + 0.342 µs/token |

<a id="detokenization"></a>

## Response detokenization

A serving engine returns generated tokens through its server processes, which
detokenize each request's new tokens, format streamed chunks and write them to
the clients. The client therefore receives every token, the first one
included, some time after the engine produced it, and more so when many
requests are running. `engine.detokenization` models this on every worker
that emits tokens: the aggregated workers, or the decode workers in a
disaggregated deployment.

```yaml
engine:
  detokenization:
    workers: 1
    base_ms: 0.5
    per_output_us: 40
```

Each worker has `workers` detokenizer servers, shared by its attention-DP
ranks, and each request belongs to one of them. When the engine returns a
pass's outputs, at the pass end or, with vLLM's
[`launch`](workers.md#vllm-pass-launch), once the next pass is launched, each
server takes the outputs of that pass that belong to it as one job, after the
jobs it has taken before. A job takes `base_ms + per_output_us × outputs`, where an
output is one request's new tokens in the pass, and the client receives every
output of the job when it ends.

- A pass with many running requests therefore delays all of its tokens, and
  when passes end faster than a server finishes its jobs, later passes wait
  for it.
- With more workers, the outputs of a pass are split over the servers and
  each server handles fewer of them.
- A request is assigned to a server by a hash of the request ID an agentic
  trace gives it, and otherwise of its position among the arriving requests.
  This stands in for how the serving engine spreads connections over its
  server processes, and repeated runs of a workload give every request the
  same server.
- A job's outputs reach the client together. vLLM hands a pass's outputs to
  the connections in chunks of `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` (128 by
  default), so with more than 128 outputs per server in one pass, replay
  delivers the earlier chunks somewhat late.

Set `workers` to the number of server processes that detokenize outputs. The
corresponding engine option is:

| Engine | Option | Default |
|---|---|---|
| vLLM | `--api-server-count` | 1 without data parallelism; with internal data-parallel load balancing, the data-parallel size |

Measure `base_ms` and `per_output_us` on your own deployment: record when the
engine produces each pass's outputs and when the client receives each token,
at a few concurrencies, and fit the delays. They depend mostly on the serving
frontend and the host CPU. The values above are only an illustration.

- Token times, TTFT, TPOT, end-to-end latency and throughput use the time the
  client receives each token. With `--capture-per-request`, `first_token_ms`,
  `last_token_ms` and `terminal_time_ms` are client receive times.
- A request finishes when the client receives the end of its response. A
  request that waits on it, such as the next request of a concurrency slot or
  a session's next turn, is released at that time.
- `aisim predict --online` runs the stage at the same virtual times. With an
  [external KV manager](#kv-connector), outputs that a worker holds until its
  next pass has been issued start detokenizing when the worker releases them.
- A rejected request carries no output, so it skips detokenization: the client
  learns of the rejection when the engine rejects the request, in both
  aggregated and disaggregated deployments, and the rejection does not delay
  the other outputs of its pass.
- The TTFT stage breakdown of an SGLang `host_loop` worker adds
  `mean_detokenization_ms`, the time from the engine emitting the first token
  to the client receiving it, so the stages still sum to TTFT. Without
  detokenization this stage is zero and TTFT ends when the engine emits the
  first token.
- With `traffic.stop.max_virtual_time_seconds`, a request whose response the
  client has not received by the cutoff is reported as incomplete.
- Replay telemetry samples count a completion when the engine finishes the
  request, before the client receives it.
- Setting both costs to `0` is the same as omitting the block.

<a id="kv-connector"></a>

## External KV manager

A vLLM deployment can keep KV cache outside the GPU in an external manager such
as LMCache, which vLLM reaches through its KV connector. `engine.kv_connector`
puts a real manager behind the simulated engine: AISim simulates the scheduler,
the GPU KV cache and the forward time, and a connector worker process hosts the
manager and performs its real lookups, loads and saves.

```yaml
engine:
  kv_connector:
    launch:
      out_dir: kv-workers
      lmcache_config: lmcache.yaml
      hash_seed: 0
    timeout_ms: 30000
```

- When a waiting request comes up for admission, the engine first takes its
  prefix hit in the GPU KV cache and then asks the worker how many of the
  following tokens the manager can load. Like vLLM, it leaves at least the
  last token to compute.
- Loaded tokens take GPU KV blocks but no compute and none of the pass's token
  budget. They count as cached tokens of the request, reported under the host
  tier, and later requests can reuse their blocks from the GPU KV cache.
- A request that does not fit yet holds nothing and is looked up again on the
  next pass. So is a preempted request when it resumes.
- For each pass that admits a request or continues a prefill, the worker
  loads before the forward and saves after it. Passes that only decode do no
  connector work: saves of generated tokens (LMCache `save_decode_cache`) are
  not modeled.

Because loads and saves take real time, the block requires online execution:
run `aisim predict --online`. Offline execution rejects it. An online run is
the same replay paced by the wall clock, so a prediction takes as long as the
workload it replays.

- A pass with connector work takes its real loads, then its modeled forward,
  then its real saves. Other passes keep their modeled time.
- Workers and attention-DP ranks load and save at the same time. Lookups
  run one worker after another, so a slow lookup delays the other workers'
  passes that start at that moment.
- vLLM runs the connector inside the engine process on a worker with one GPU
  and async scheduling. It then issues the next pass before it processes a
  pass's outputs, so those outputs wait for the next pass's loads, forward and
  saves when that pass has connector work. A pass whose connector work loads
  and saves nothing, such as a prefill continued short of the next LMCache
  chunk, keeps them only until the worker has answered it.
- If the host cannot keep up with the wall clock, connector work starts late
  and the times after it include the delay. AISim logs a warning with the
  largest delay it saw when that is more than 5 ms.

Every attention-DP rank of every replica has its own connector worker. With
`launch`, `predict` starts them before the run and stops them after it:

| `launch` field | Default | Meaning |
| --- | --- | --- |
| `out_dir` | Required | Directory for the workers' output; worker `{worker}-{dp_rank}` writes its files and `worker.log` under `<out_dir>/{worker}-{dp_rank}`. |
| `engine` | `lmcache` | `lmcache` runs vLLM's LMCache connector and LMCache, which must be installed; `fake` is an in-memory stand-in. |
| `lmcache_config` | Required with `lmcache` | The deployment's LMCache configuration file. |
| `args` | `[]` | Further [worker options](#kv-connector-worker), such as `--real-pool`. AISim passes `--socket`, `--out-dir`, `--block-size`, `--tp` (`parallelism.tensor`), `--engine`, `--lmcache-config`, `--model` (`engine.model`) and, when `kvcache_quant_mode` is set or an FPM profile supplies KV precision, `--kv-dtype` (`bfloat16`, `uint8` for `fp8`, `int8`; other modes are rejected). Of these, only `--model` and `--kv-dtype` may be given here, where they replace AISim's value; the others are rejected, so change the engine or `launch` configuration instead. When the model's `config.json` is not in the local cache, give `--model ""` with `--model-name`, `--num-layers`, `--num-kv-heads`, `--head-dim` and `--kv-dtype`; this takes the model as not MLA. Worker options require their full names; abbreviations are not accepted. |
| `hash_seed` | Unset | `PYTHONHASHSEED` of every worker; the `lmcache` engine needs the deployment's value here or in the environment. |
| `python` | The interpreter running AISim | Interpreter of an environment that has vLLM, LMCache and AISim installed. |
| `startup_timeout_s` | `300` | Seconds until every worker must accept connections; importing vLLM and LMCache can take a minute. |

A worker that does not start, or does not start in time, fails the prediction
with the end of its `worker.log`.

With `endpoint`, you start the workers, and one must be listening on each
socket before the run starts. `{worker}` is replaced with the replica's worker
ID and `{dp_rank}` with the rank; the endpoint needs `{worker}` with more than
one replica and `{dp_rank}` with `attention_data` above 1. The expanded paths
must be distinct: concatenating `{worker}{dp_rank}` can map different ranks to
the same socket, so use a separator such as `{worker}-{dp_rank}`.

<a id="kv-connector-worker"></a>

The worker is a separate program that speaks the engine's connector protocol.
The first command runs vLLM's LMCache connector and LMCache, which must be
installed; the second is an in-memory stand-in:

```bash
PYTHONHASHSEED=0 python -m aisim.kv_connector --socket /run/aisim/kv-0-0.sock \
  --out-dir kv-0-0 --block-size 16 --lmcache-config lmcache.yaml \
  --model Qwen/Qwen3-8B --tp 1
python -m aisim.kv_connector --engine fake --socket /run/aisim/kv-0-0.sock \
  --out-dir kv-0-0 --block-size 16
```

- The second command keeps prompt prefixes in chunks of `--chunk-size` tokens
  (default `256`).
- The first command runs on LMCache 0.5.6 and vLLM 0.31.x and stops on other
  versions unless `--any-version` is given.
- LMCache names stored objects with Python's hash: the first command needs
  `PYTHONHASHSEED` set to the deployment's value, the same for every worker.
- `lmcache.yaml` is the deployment's LMCache configuration. `save_decode_cache`,
  `use_layerwise`, `enable_blending`, `enable_async_loading`, `enable_p2p`,
  `enable_pd`, `nixl_async_put`, a NIXL pool (`nixl_pool_size` above 0) and
  storage other than the CPU pool and NIXL (`local_disk`, `remote_url`,
  storage plugins) are rejected. The `lmcache` engine runs on Linux.
- With `endpoint`: the socket file appears when the worker accepts
  connections; wait for it before starting the run. Delete a socket file that
  an interrupted worker left before starting the next one, so that the wait
  cannot see the old file. Do not test readiness by connecting: the worker
  serves the one client that connects.
- Give each worker its own `--out-dir`; a worker clears the files of an
  earlier run before starting its engine. Launched workers also clear them before
  spawning, so an argument error cannot leave successful results from a previous
  attempt. Reports have owner-only permissions. It receives `stats.json`
  (versions, pool layout, totals, memory, the error if any), `requests.jsonl`
  (hit, loaded and saved tokens per request),
  `steps.jsonl` (load and save time per pass) and, from the first command,
  `ops.jsonl` (lookups and storage reads and writes). The worker exits with
  status 0 only after a run that the engine closed without a failure.
  Memory totals omit processes that have exited. `memory.unreadable_pids`
  lists processes whose memory could not be read or parsed in any sample
  (`self` means the worker); a nonempty list means the totals and peaks may
  be incomplete. Memory reporting is `null` on systems without Linux PSS.

Options of the `lmcache` engine:

| Option | Default | Meaning |
| --- | --- | --- |
| `--model` | None | Model directory, or a Hugging Face ID whose `config.json` is already in the local cache; nothing is downloaded. Supplies the model name and the KV geometry as vLLM derives them. |
| `--model-name`, `--num-layers`, `--num-kv-heads`, `--head-dim`, `--kv-dtype` | From `--model` | Override single values; all five are required without `--model`. |
| `--tp` | `1` | Tensor-parallel size; the worker runs one LMCache engine per TP rank. |
| `--d2h-gbps`, `--h2d-gbps` | `37.4`, `77.3` | Bandwidth of the GPU-to-host copy of a save and the host-to-GPU copy of a load, in GB/s; `0` removes the wait. The defaults come from one measured deployment (Qwen3-8B at TP 1 on B200); set them for another model, TP size or GPU. |
| `--real-pool` | Off | Back the whole LMCache CPU pool with memory instead of the virtual pool. |
| `--numa-node` | `auto` | `auto`, `off` or a NUMA node number: the node that the worker's CPUs and memory are bound to. `auto` binds nothing when a `--real-pool` pool does not fit the node's free memory. |
| `--no-verify` | Off | Skip the header check of loaded objects. |
| `--existing-store` | Off | Save into a NIXL store that holds objects no connector worker wrote, or that has no directory to inspect. |
| `--rank-timeout` | `300` | Seconds the worker waits for one TP rank's reply before it stops with an error. |
| `--any-version` | Off | Run on other LMCache and vLLM versions. |

The worker has no GPU and moves no KV data: a GPU copy is a wait of bytes
divided by bandwidth, and stored objects carry synthetic content with the real
names and sizes. Each object starts with a header that identifies it, and a
load fails the run when the header does not match; a store that a real
deployment filled has no headers and needs `--no-verify`.

Saves write these synthetic objects into the NIXL store that the LMCache
configuration names, under the real names, where a serving deployment would
load them as KV data. The worker therefore starts without further options
only on a `nixl_path` directory that was empty when a connector worker first
used it; it records that in a file named `.aisim-kv-connector` in the
directory, so later runs and other workers share the store, and a directory
that replaces it is checked again. A directory that already holds other
objects, and a NIXL store without a directory, need `--existing-store`. The
option only states that no serving deployment reads the store; the worker
cannot check that. To compare against
a reference run, start from an empty store directory, as the reference did.

By default the CPU pool is virtual: it has LMCache's configured size, but all
objects share one object-sized body of memory, so the worker holds about one
object per TP rank instead of the whole pool. This needs LMCache's fixed-size
pool (NIXL storage with `nixl_buffer_device: cpu`); other configurations need
`--real-pool`. Storage reads and writes are
faster on the virtual pool than on real memory; use `--real-pool` when their
timing matters. LMCache's `local_cpu_use_hugepages` is honored.
Without hugepages, the virtual pool requires 4 KiB host pages. On hosts with
larger base pages, startup fails with the detected page size and asks for
`--real-pool`; the hugepage virtual pool does not have this restriction.
For a NUMA-bound worker, hugepage admission checks the bound node as well as the
host. Linux exposes hugepage reservations only globally, so the check conservatively
subtracts all host reservations from that node's free pages. Reserve enough pages
on the selected node before startup; free pages on other nodes cannot back its pool.

On a host with more than one NUMA node the worker binds its CPUs and memory to
one node at start-up, because a pool on another node than the worker's CPUs
makes loads and saves slower and less repeatable. `--numa-node auto` takes the
allowed node with the most free memory; `off` leaves placement to the
launcher. `auto` leaves the worker unbound when the system refuses the
binding or a `--real-pool` pool does not fit the node;
`stats.json` records the node or the reason.
If CPU binding fails after memory binding, the worker restores its previous
memory policy; failure to restore it stops the worker.

Two parts of vLLM's behavior are approximated. A resumed request is reported
to the manager as vLLM's V2 model runner reports it, like a new request.
Generated tokens are placeholders, since AISim produces no token IDs: reuse
of generated tokens' KV by a later turn (LMCache `save_decode_cache`) and a
resumed request's loads past the chunk boundary that follows its prompt are
not modeled.
The fake engine keys only known prompt tokens, so placeholder output tokens
cannot create cache hits on resume.

`timeout_ms` bounds the time to receive each complete reply, including all loads
or all saves of one pass. Receiving part of a reply does not restart the deadline.
Each reply is limited to 64 KiB (65,536 bytes), including its terminating newline;
an oversized reply is rejected even if it has no newline. Replies contain control
metadata, not KV tensors. A timeout, an oversized or malformed reply, a lost
connection or an error from the worker fails the run: the engine retains the
first failure for later calls and never treats a failure as a cache miss.

## Backend versions

Without an FPM profile, the accepted versions are the populated slots defined by
[`query_versions.yaml`](../../../python/aisim/src/aisim_core/systems/query_versions.yaml):

- `current` is the newest completed full collection for the backend, a
  systematic campaign over the whole case plan on the fleet;
- `previous` is the full collection that `current` replaced;
- `next` is the in-development version: the highest version newer than
  `current` for which any measurements have landed (single-op or
  single-model drops; whatever it lacks is served from `current` and older
  data). When nothing newer than `current` has data, `next` is the same
  version as `current`.

Versions outside these slots, including some support-matrix `PASS` rows, are
rejected with an error listing the accepted versions. Set
`engine.backend_version: current` or use a version in that list.
See [the support-matrix version boundary](../../perf-model/support-matrix.md#versions-the-cli-accepts).

A frozen learned artifact can bind its exact alias spelling into its canonical
identity. Timing and exported recommendation configurations preserve that alias;
each prediction resolves it again for deployment agreement, GPU capacity and KV
transfer sizing. Every timing-bearing role, including both AFD pools, must agree
on the concrete release. Fixed and polynomial peers use that shared release for
automatic capacity while retaining their own hardware configuration.

When checking estimator readiness, `predict` reports the path to a broken
`query_versions.yaml` policy. Malformed YAML or an invalid slot definition
causes a configuration error (exit code `2`). A dangling link encountered
during replay causes an execution error (exit code `1`). Fix the file or
its link before retrying. A lower-priority root cannot override a broken policy.

With `engine.fpm_profile`, set `engine.backend_version` to the literal version
recorded by the selected deployment, such as `0.33.0`. This also applies when
a catalog alias resolves to that version.

<a id="worker-roles"></a>

## Worker roles

`engine.workers` holds one mapping per worker role. The roles that must be
present follow `engine.mode`:

| `mode` | Required roles | Rejected roles |
| --- | --- | --- |
| `aggregated` | `aggregated` | `prefill`, `decode`, and `engine.kv_transfer` |
| `disaggregated` | `prefill` and `decode` | `aggregated` |
| AFD worker type | The same aggregated or P/D roles | Each role independently chooses ordinary or AFD execution; see [AFD](analytical.md#afd). |

Each ordinary (`type: monolithic`) role has the same sub-blocks (`parallelism`, `scheduler`, `kv_cache`,
`timing`, plus `hardware` and `startup_seconds`), configured independently. In
`recommend`, a mode domain may declare all three roles; each candidate keeps
only the roles its mode uses. An optional `encoder` role adds an analytical or
native EPD encoder pool; see [EPD](analytical.md#epd).

All roles share `model`, `backend` and `backend_version`;
per-role overrides of these fields are rejected. Only disaggregated `prefill`
and `decode` workers may override `hardware`.
Workers may override the shared `context_length`; see
[context limits](workers.md#context-limits) for prediction and recommendation rules.

<a id="ais-perf-model"></a>

## Perf model

`engine.ais_perf_model` sets the perf model that times each worker's forward
passes. It replaces the estimator fields under `engine` and under
`engine.workers.<role>.timing`.

```yaml
engine:
  mode: disaggregated
  model: Qwen/Qwen3-32B-FP8
  hardware: h200_sxm
  workers:
    prefill: {}
    decode: {}
  ais_perf_model:
    - worker_type: prefill
      estimation_mode: fpm_interpolation
      fallback_policy: deny
      systems_paths: [./fpm-data, default]
    - worker_type: decode
      estimation_mode: op_level
```

When every worker uses the same settings, write one config without
`worker_type`:

```yaml
engine:
  ais_perf_model:
    estimation_mode: op_level
    fallback_policy: deny
```

- **Worker types.** Aggregated mode uses `aggregated`. Disaggregated mode uses
  `prefill` and `decode`. In `recommend`, a mode domain uses the worker types
  of every listed mode, and an omitted mode uses all three. A list needs an
  entry for each of these worker types and none for another.
- **Estimator keys.** An entry sets `estimation_mode`, `fallback_policy`,
  `estimator_config`, `systems_paths`, `database_mode`, `transfer_policy` and
  `fpm_profile`.
- **Other keys.** Keys such as `model`, `system` or `tp` are only checked
  against the engine section. A different value is an error. `recommend` can
  check only a few of them. In `predict`, a key that is not a perf-model field
  is an error when the configuration is validated.
- **`from`.** An entry can start from a template file (`from: ./base.yaml`) or
  from a state snapshot (`from: {state_snapshot: {path: ...}}`). A string as
  the whole value is an error; write `from: <file>` to reuse a file.
- **Relative paths.** In a configuration file they start at that file's
  folder. Given with `--set`, they start at the working directory. Symbolic
  links are followed the way the system follows them; see
  [Relative paths](../../perf-model/configuration.md#relative-paths).
- **Repeated keys.** A key written twice inside `engine.ais_perf_model`, at
  any depth, is an error in a configuration file:
  `engine.ais_perf_model in predict.yaml: the key 'estimation_mode' is written twice (lines 9 and 11); write it once`.
  So is `ais_perf_model` written twice in the `engine` section, and an
  `engine` section written twice when one of them writes `ais_perf_model`;
  the error then names `the key 'ais_perf_model'` or `the key 'engine'`.
  `predict` and `recommend` exit with code `2` before they touch the output
  directory. A value given with `--set` is not checked, and any other
  repeated key in the file keeps its last value.

In this release the key is another spelling of the estimator fields. Entries
that agree are the engine-level spelling, entries that differ the per-worker
spelling. The example above is the same as the three prefill keys under
`engine.workers.prefill.timing` and `estimation_mode: op_level` under
`engine.workers.decode.timing`. Saved configurations and the candidate YAML
of `recommend` show those fields, not `ais_perf_model`.

Limits in this release:

- An AFD worker (`engine.workers.<role>.type: afd`), an encoder pool
  (`engine.workers.encoder`), and `timing.type: fixed` or `polynomial` on an
  active worker reject the key. They keep the estimator fields.
- A dataset entry (`from: {dataset: ...}`) is rejected in `predict` and
  `recommend`.
- A snapshot entry in `predict` still needs every saved estimator control
  written out.

The full rules, with the checks for each command, are in
[Unified perf-model input](../../perf-model/configuration.md#unified-perf-model-input).

### Deprecated estimator fields

These fields are deprecated. They work as before in this release, and the next
release removes them. Use `engine.ais_perf_model`.

| Deprecated field | In an entry of `engine.ais_perf_model` |
|---|---|
| `engine.estimation_mode`, `fallback_policy`, `estimator_config`, `systems_paths`, `database_mode`, `transfer_policy`, `fpm_profile` | The same key, in one config or in every entry. |
| `engine.workers.<role>.timing.estimation_mode`, `fallback_policy`, `estimator_config`, `systems_paths`, `database_mode`, `transfer_policy` | The same key, in the entry for that worker type. |
| `engine.systems_path`, `engine.workers.<role>.timing.forward_model`, `engine.workers.<role>.timing.fpm_parquet_path` | See the [list of old fields](../../perf-model/configuration.md#old-estimator-fields). |

- A configuration file that writes one of them prints one deprecation warning
  that lists the fields. A field that only repeats its default does not count.
- `aisim perf-model migrate prediction.yaml` shows the converted block
  and writes nothing. Add `--output prediction.yaml` to convert the file in
  place; comments and formatting of the file are not kept. See
  [perf-model tools](../../reference/cli.md#perf-model).
- An old field next to `engine.ais_perf_model` is an error, unless it holds
  the value the entries produce.
- `timing.type`, `timing.prefill_ms` and `timing.decode_ms` are not
  deprecated.

## A complete P/D example

```yaml
engine:
  mode: disaggregated
  model: Qwen/Qwen3-32B-FP8
  hardware: h200_sxm
  backend: sglang
  workers:
    prefill:
      parallelism: {replicas: 2, tensor: 2}
    decode:
      parallelism: {replicas: 1, tensor: 4}
      scheduler: {max_sequences: 512}
  kv_transfer:
    bandwidth_gb_per_second: 50
```

This deployment uses `2 × 2 + 1 × 4 = 8` GPUs. Run it with:

```bash
aisim predict --stack engine --config prediction.yaml --output-dir ./pd-prediction
```

## Where engine options are validated

Replay validates the `engine` block before running. Unsupported combinations,
such as a backend-specific field on another backend or G3 offload on a decode worker,
fail with an error naming the field. They are never silently ignored. For which
features combine with which backends and topologies, see
[feature support](../features.md).
