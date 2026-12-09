<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GPU co-location planning

`aisim colocate` sizes LLM engines on shares of a GPU, or on whole GPUs, and
packs them onto GPUs. Several models share one GPU by spatial partitioning:
each model runs on its own slice of the GPU's streaming multiprocessors (SMs),
the share ϕ, and a share of 1.0 is the whole GPU. The tool answers three questions from an SLA and from forward-pass times that you
measured at each share:

| Question | Action | Answer |
|---|---|---|
| Which share does each model need, and how many GPUs does the fleet take? | `aisim colocate plan` | Every model sized at every measured share, the chosen share, and a placement of every worker on a GPU. |
| Does one more model fit on this GPU next to what it already holds? | `aisim colocate admit` | The smallest admissible share that fits, or the test that turns the model away. |
| Which shares can serve this model at this rate? | `aisim colocate evaluate` | Every measured share with its checks, batches and memory. No GPU is involved. |

The calculation is in Rust (`crates/core/src/colocation`); Python reads the
files, fills two defaults, calls it and prints the answer.

This tool does not use an AISim performance model. Forward-pass time is neither
proportional to the SM share nor smooth in it, and AISim's performance data
has no SM-share axis, so the times are your measurements. Read [Limits](#limits) before you rely on a plan.

## Run the examples

Two examples in `examples/cli/colocate/` plan aggregated engines under
synthetic Poisson traffic. The header of each file gives the command and the
expected outcome. Their curve values are illustrative and are not an AISim
measurement.

| Example | What it shows | Outcome |
|---|---|---|
| `fractional.yaml` | Five Qwen3-4B engines, 2048 input tokens and 256 output tokens, each with its own stream of 0.1 requests per second, a 20 s TTFT ceiling, a 100 ms ITL ceiling and at least one hour, on average, to the first TTFT violation. | Share 0.20 is chosen and share 0.15 is rejected on the reliability target; the five engines fill one GPU. |
| `whole-gpu.yaml` | One Qwen3-4B engine, same workload, with a stream of 0.3 requests per second, a 10 s TTFT ceiling, a 50 ms ITL ceiling and a probability of at least 0.99 of meeting the TTFT ceiling throughout an hour. Its curve file has shares 0.50 and 1.00. | Share 0.50 is rejected on the reliability target (`P_SLA` about 0.47), and share 1.00, the whole GPU, is chosen (`P_SLA` about 0.9999); the engine takes one GPU. |

```bash
aisim colocate plan -c examples/cli/colocate/fractional.yaml --output-dir ./colocate-output
aisim colocate plan -c examples/cli/colocate/whole-gpu.yaml --output-dir ./colocate-whole-gpu
```

## The config file

Each action reads one YAML file, or JSON when the name ends in `.json`. A key
written twice is an error. The Rust core checks everything else: an unknown
or missing key, a value of the wrong type, and a value it does not accept (a
share that is not a multiple of 0.001, a rate that is not positive, an
incomplete reliability target). Its error names the field. A key that is
absent or `null` is not sent, and the core applies the default in the tables
below.

### `plan`

```yaml
gpu:
  hbm_bytes: 103079215104
  sm_count: 188
models:
  - name: qwen3-4b
    deployment: aggregated
    replicas: 5
    curves: qwen3-4b.curves.yaml
    sla: {rate_rps: 0.1, ttft_max_s: 20, itl_max_s: 0.1}
    arrivals: poisson
    reliability: {tau_min_s: 3600}
```

| Field | Default | Meaning |
|---|---|---|
| `gpu` | Required | The GPU every worker is placed on. See [`gpu`](#gpu). |
| `pools` | `separate` | Which workers may share a GPU. `separate`: aggregated engines, prefill workers and decode workers each have their own GPUs. `shared`: every worker may share a GPU with every other. |
| `existing_gpus` | None | GPUs that already hold workers. They are filled first, with their residents counted in both per-GPU tests. See [`existing_gpus`](#existing_gpus). |
| `models` | Required | The models to size and place, at least one. See [`models`](#models). |

<a id="gpu"></a>

#### `gpu`

| Field | Default | Meaning |
|---|---|---|
| `hbm_bytes` | From `system` | Memory capacity µ of one GPU, in bytes. |
| `system` | None | The name of a system spec packaged with AISim, such as `rtx_pro_6000_server`. When `hbm_bytes` is absent, the capacity is the spec's `gpu.mem_capacity`. One of `hbm_bytes` and `system` is required; when both are given, `hbm_bytes` is used and the spec is not read. |
| `sm_count` | None | SM count Φ of one GPU. It is used only to report the SM count a share corresponds to, `⌈ϕ Φ⌉`. It is not part of any test. |

<a id="existing_gpus"></a>

#### `existing_gpus`

| Field | Default | Meaning |
|---|---|---|
| `name` | None | A label, returned with the GPU. |
| `pool` | Required | `aggregated`, `prefill` or `decode` with `pools: separate`; `shared` with `pools: shared`. |
| `residents` | None | The workers the GPU holds: a list of `{share, memory_bytes}`, the SM share and the reserved memory of each. |

<a id="models"></a>

#### `models`

| Field | Default | Meaning |
|---|---|---|
| `name` | Required | A name that is unique in the file. It labels the model's workers in the output. |
| `deployment` | Required | `aggregated`: one engine performs prefill and decode. `disaggregated`: a prefill worker and a decode worker. `compare`: size the model both ways, report the memory of each and pack the fleet twice. |
| `replicas` | `1` | Independent copies of the model. See [Replicas and disaggregated pairs](#replicas-and-disaggregated-pairs). |
| `curves` | Required | The [curve file](#the-curve-file): its path, or the document inline. A relative path starts at the folder of the config file. |
| `sla` | Required | The SLA of one replica. See [`sla`](#sla). |
| `arrivals` | Required | `deterministic`: requests arrive at a fixed interval, and nothing queues. `poisson`: requests arrive at random, and the worker is a queue. |
| `reliability` | None | The [reliability target](#reliability-targets). Required with `arrivals: poisson`, refused with `deterministic`. |
| `sizing` | `nominal` | How an aggregated engine's decode batch is sized for memory. See [Nominal and conservative sizing](#nominal-and-conservative-sizing). |
| `itl_policy` | `mean` | `mean`: the mean time per token is within the ITL ceiling. `every_gap`: for an aggregated engine, a pass that carries a prefill chunk is within the ceiling as well, so no gap between two tokens exceeds it. |

<a id="sla"></a>

#### `sla`

| Field | Default | Meaning |
|---|---|---|
| `rate_rps` | Required | Arrival rate R of one replica, in requests per second. Required for every worker. A decode worker reads it only as its handoff rate, under deterministic arrivals and without `handoff_rate_rps`. |
| `ttft_max_s` | See below | Ceiling on the time to first token, in seconds. Read by an aggregated engine and by a prefill worker. |
| `itl_max_s` | See below | Ceiling on the inter-token latency, in seconds. Read by an aggregated engine and by a decode worker. |

A ceiling is required where a worker reads it:

| Config | `ttft_max_s` | `itl_max_s` |
|---|---|---|
| `plan`, every `deployment` | Required | Required |
| `admit` or `evaluate`, `worker: aggregated` | Required | Required |
| `admit` or `evaluate`, `worker: prefill` | Required | Optional, not read |
| `admit` or `evaluate`, `worker: decode` | Optional, not read | Required |

A ceiling that a worker does not read may be left out, and the answer is the
same with it or without it. When it is given it must still be a positive
number. A ceiling that a worker reads and does not find is an error that names
the field and the reader, such as `sla.ttft_max_s is required for a prefill
worker`; `plan` also names the model. The command then exits with code `2`.
The input and output lengths are not part of the SLA: they are the workload of
the curve file.

### `admit`

```yaml
gpu: {hbm_bytes: 103079215104, sm_count: 188}
residents:
  - {share: 0.2, memory_bytes: 9269411840}
candidate:
  worker: aggregated
  curves: qwen3-4b.curves.yaml
  sla: {rate_rps: 0.1, ttft_max_s: 20, itl_max_s: 0.1}
  arrivals: poisson
  reliability: {tau_min_s: 3600}
```

| Field | Default | Meaning |
|---|---|---|
| `gpu` | Required | The GPU, as for [`plan`](#gpu). |
| `residents` | None | What the GPU already holds: a list of `{share, memory_bytes}`. |
| `candidate` | Required | The worker to admit. |
| `candidate.worker` | Required | `aggregated`, `prefill` or `decode`. |
| `candidate.curves`, `.sla`, `.arrivals`, `.reliability`, `.sizing`, `.itl_policy` | As for a model | The same fields as a [model](#models) of `plan`. A decode worker has no queue, so it needs no reliability target; one may be given under Poisson arrivals and is not read. |
| `candidate.handoff_rate_rps` | See meaning | For a decode worker: the rate it must carry, in requests per second. When absent, the rate is `1 / T_p` of `prefill_share` if that is given, and `sla.rate_rps` under deterministic arrivals. |
| `candidate.prefill_share` | None | For a decode worker under Poisson arrivals: the share chosen for its prefill worker, a measured share of the same curve file. Give this or `handoff_rate_rps`, not both; under Poisson arrivals one of them is required. |

### `evaluate`

The fields of `candidate` at the top level, and `sm_count` (optional) to report
SM counts. The request sent to the core nests them under `candidate`, as for
`admit`:

```yaml
worker: decode
curves: qwen3-4b.curves.yaml
sla: {rate_rps: 0.1, itl_max_s: 0.1}
arrivals: poisson
prefill_share: 0.2
sm_count: 188
```

## The curve file

One curve file holds the measurements of one model on one GPU with one engine
and one workload (`schema: aisim-share-curves/v1`). A disaggregated model
reads its prefill and its decode measurements from the same file. The values
below show the format and are not measurements.

```yaml
schema: aisim-share-curves/v1
identity: {model: Qwen/Qwen3-4B, hardware: rtx_pro_6000_server, backend: vllm}
workload: {isl: 2048, osl: 256, chunk_tokens: 2048}
kv_bytes_per_token: 147456
shares:
  - phi: 0.20
    fixed_overhead_bytes: 8589934592
    prefill_chunk_s: 0.269
    batch: [1, 8]
    mixed_s: [0.269, 0.281]
    decode_gpu_s: [0.0150, 0.0162]
    decode_real_s: [0.0150, 0.0165]
```

| Field | Required | Meaning |
|---|---|---|
| `schema` | Yes | `aisim-share-curves/v1`. |
| `identity.model` | Yes | The model the curves were measured for. Provenance; it is also the model `kv_bytes_per_token` is derived for when that is absent. |
| `identity.hardware` | Yes | The GPU the curves were measured on. Provenance. |
| `identity.backend` | No | The serving engine: `vllm`, `sglang` or `trtllm`. Required to derive `kv_bytes_per_token`. |
| `identity.partitioning` | No | How the share was enforced, such as `mps_static`. Provenance. |
| `identity.power_cap_w` | No | The power cap the curves were measured under, in watts. Provenance. |
| `workload.isl` | Yes | Input sequence length, in tokens. Every request is taken to use the full length. |
| `workload.osl` | Yes | Output sequence length, in tokens. |
| `workload.chunk_tokens` | Yes | Prefill chunk size `c_p`, in tokens. A prompt takes `⌈isl / chunk_tokens⌉` forward passes. |
| `kv_bytes_per_token` | No | KV-cache bytes γ of one token of one request. See [Values that are filled in](#values-that-are-filled-in). |
| `shares` | Yes | One entry per measured share, in any order. |

Each entry of `shares`:

| Field | Required | Meaning |
|---|---|---|
| `phi` | Yes | The SM share, a multiple of 0.001 in (0, 1]. Each share appears once. |
| `fixed_overhead_bytes` | Yes | Memory that does not grow with traffic at this share, `K_oh`: weights, engine and CUDA context. Measure it with the KV pool fixed to the deployed size, so that an engine that sizes its pool from free memory does not count the pool as overhead. |
| `prefill_chunk_s` | For a prefill worker | `F_p`: the time of one prefill chunk alone, in seconds. |
| `batch` | With a series | The decode batch sizes the series below were measured at: positive and strictly increasing. |
| `mixed_s` | For an aggregated engine | `F_mixed(ϕ, b)`: one pass that carries a prefill chunk and one decode step for `b` requests, in seconds. One value per entry of `batch`. |
| `decode_gpu_s` | For an aggregated engine | `F_d^GPU(ϕ, b)`: the device time of one decode step, in seconds. It is the engine's occupancy. |
| `decode_real_s` | For an aggregated engine and a decode worker | `F_d^real(ϕ, b)`: the time per token a client observes, in seconds. It is the request's residency. |

A share that lacks a series a worker reads is not an error of the file: that
share is reported as not admissible for that worker (`missing_measurement`),
and the other shares are evaluated. One file may therefore serve only one
deployment.

## Values that are filled in

Two values may be left out. Each is filled before the request reaches the
core, and the output records where it came from, under `inputs` in the JSON
and in the summary.

| Value | Filled from | Recorded as |
|---|---|---|
| `kv_bytes_per_token` of a curve file | `aisim.capacity.estimate_kv_bytes_per_token` for `identity.model` on `identity.backend`, with no tensor or pipeline parallelism. It is derived from the checkpoint's geometry, which is read from a local checkpoint folder or from the model's Hugging Face configuration. | `source: analytic`, with the estimator, model and backend. A value the file states is `source: curve_file`. |
| `gpu.hbm_bytes` | `gpu.mem_capacity` of the packaged system spec `gpu.system`. | `source: system_spec`, with the system and the spec file. A value the config states is `source: config`. |

A derived `kv_bytes_per_token` is an analytic estimate, not a measurement. If
it cannot be derived (no `identity.backend`, an unknown backend, or a model
configuration that cannot be read), the command stops and asks for the value.

## Read the output

`plan` prints a summary and writes `colocation.json` to `--output-dir`.
`admit` and `evaluate` print a summary and write nothing. With
`--format json` each prints the JSON document instead.

```text
GPU: 96.00 GiB of memory (gpu.hbm_bytes), 188 SMs; pools separate
Curves
  qwen3-4b: examples/cli/colocate/qwen3-4b.curves.yaml; kv_bytes_per_token 147456, from the curve file

Models, at every measured share
model     worker      share  SM %  SMs  b_p  b_d  utilization  l_max  reliability                                   memory    verdict
qwen3-4b  aggregated  0.150  15.0  29   1    1    0.548        3      mean time to violation 34.3 min (target 1 h)  8.63 GiB  blocked by mean_time_to_violation_s
qwen3-4b  aggregated  0.200  20.0  38   1    1    0.411        4      mean time to violation 10.8 h (target 1 h)    8.63 GiB  chosen

Shares that are not admitted
  qwen3-4b aggregated at 0.150: mean_time_to_violation_s failed: 34.3 min < required 1 h

Packing: 1 GPU (1 new), lower bound 1; every model placed
pool        gpu  free share  free memory  placed
aggregated  0    0.000       52.84 GiB    5 x qwen3-4b aggregated at 0.200
```

This is the captured output of the fractional example, which is computed from
illustrative figures and is not a hardware measurement. The summary prints
the absolute path of each curve file; it is shortened here.

The first table has one row per model, worker and measured share:

| Column | Meaning |
|---|---|
| `worker` | `aggregated`, `prefill` or `decode`. A decode worker shows the handoff rate it is sized for. |
| `share`, `SM %`, `SMs` | The measured share, the same as a percentage, and `⌈ϕ Φ⌉` when `gpu.sm_count` is given. |
| `b_p`, `b_d` | Requests in prefill at once and requests generating at once. A prefill worker has no `b_d` and a decode worker no `b_p`. |
| `utilization` | `ρ_agg = R T_eff` for an aggregated engine and `ρ = R T_p` for a prefill worker. A decode worker has none: its load is its batch. |
| `l_max` | The queue ceiling under Poisson arrivals: the most requests that may wait without a TTFT violation. |
| `reliability` | The mean time to the first violation or `P_SLA` over the window, with the target. |
| `memory` | The memory the worker reserves at this share: `K_agg = K_oh + b_agg γ (ISL + OSL)`, `K_p = K_oh + b_p γ ISL` or `K_d = K_oh + b_d γ (ISL + OSL)`. |
| `verdict` | `chosen`: the smallest admissible share. `admissible`: a larger share that also meets the SLA. `blocked by NAME`: what first blocks the share, by its [name](#what-blocks-a-share). |

A quantity that a worker does not have, or that could not be computed at a
share, is shown as `-`.

<a id="what-blocks-a-share"></a>

Every share that is not admissible has a name for what first blocks it
(`verdict.blocking_check` in the JSON) and a sentence with the figures
(`verdict.blocking_reason`). The name is stable, so a script can test it:

| Name | Worker | The share is blocked because |
|---|---|---|
| `arrival_interval` | Aggregated | Prefill does not complete within the arrival interval (strictly within it under Poisson arrivals, where equality already makes the queue unstable). |
| `ttft_ceiling` | Aggregated, prefill | The time to first token of a request that does not wait is above `ttft_max_s`. |
| `itl_ceiling` | Aggregated, decode | The time per token is above `itl_max_s`. |
| `itl_ceiling_mixed_pass` | Aggregated | With `itl_policy: every_gap`, a pass that carries a prefill chunk is above `itl_max_s`. |
| `duty_cycle` | Aggregated | Under deterministic arrivals, the duty-cycle sum `ρ_agg = u_p + u_d` is above 1. |
| `stability` | Aggregated | Under Poisson arrivals, the utilization `ρ_agg` is 1 or more. |
| `prefill_utilization` | Prefill | The utilization `ρ = R T_p` is above 1 under deterministic arrivals, or 1 or more under Poisson arrivals. |
| `queue_ceiling` | Aggregated, prefill | Under Poisson arrivals, the queue ceiling is negative: even a request that does not wait is late. |
| `sla_survival_probability` | Aggregated, prefill | `P_SLA` over the window is below `p_tol`, for `p_tol` below 0.5. |
| `sla_violation_probability` | Aggregated, prefill | The probability of a violation within the window, `1 − P_SLA`, is above the budget `1 − p_tol`, for `p_tol` of 0.5 or more. The small side of the two is compared, so it keeps its precision. |
| `mean_time_to_violation_s` | Aggregated, prefill | The mean time to the first violation is below `tau_min_s`. |
| `missing_measurement` | All | The share has no measurement of a series the worker reads, such as `prefill_chunk_s` for a prefill worker. |
| `batch_beyond_measured` | All | The worker needs a batch larger than the largest batch the share was measured at. The curve is not extrapolated. |

A model that is not placed carries the name of its largest measured share, or
`gpu_memory_bytes` when every admissible share needs more memory than a GPU
has.

Under the table, the summary lists each blocked share with its reason. A
failed comparison is restated from the figures of its check: the computed
value and the limit. A check whose name ends in `_s` is a time
and is printed in seconds, minutes, hours or days; other figures are printed
as numbers, in the unit of the check (seconds for the latency ceilings). Any
other block prints the core's sentence, and so does a failed comparison whose
sentence says more than its figures. The JSON keeps the core's sentence and
every check with its full precision.

Each packing lists every GPU with the share and the memory left on it and the
workers placed there, and names every model that was not placed with the check
and the reason. `lower bound` is a GPU count no packing can beat, so the gap
of the heuristic is visible.

`colocation.json` has five keys:

| Key | Content |
|---|---|
| `schema` | `aisim-colocation-report/v1`. |
| `command` | `plan`, `admit` or `evaluate`. |
| `inputs` | The config file, each curve file, and the source of `kv_bytes_per_token` and of the memory capacity. |
| `request` | The request sent to the core (`aisim-colocation-{plan,admit,evaluate}-request/v1`), with every curve document inline. |
| `result` | The core's response, described below. |

Exit codes are in the [CLI reference](../../reference/cli.md#colocate).

### The JSON response

Every response sizes each worker in the same object:

| Field | Content |
|---|---|
| `worker` | `aggregated`, `prefill` or `decode`. |
| `handoff` | For a decode worker: the rate it is sized for, `{rate_rps, basis, prefill_share}`. `basis` is `arrival_rate`, `prefill_service_time` (`1 / T_p` at `prefill_share`) or `given`. |
| `shares` | One share report per measured share, in ascending order. |
| `options` | The admissible shares that no other admissible share dominates (no larger, no more memory and, for a prefill worker under Poisson arrivals, no faster handoff to decode), in ascending order. The first is the chosen share. Empty when no share is admissible. |
| `blocking_check`, `blocking_reason` | Only when `options` is empty: what blocks the largest measured share. |

A share report holds what the worker's admission computed at one share. A
field is absent when the worker kind does not have it or the share could not
compute it; `verdict` then says why.

| Field | Content |
|---|---|
| `share` | The measured share ϕ. |
| `verdict` | `admissible`; `checks`, every comparison evaluated, as `{name, value, comparison, limit, passed}`; and for a blocked share `blocking_check` and `blocking_reason` (see [What blocks a share](#what-blocks-a-share)). |
| `sm_count` | `⌈ϕ Φ⌉`, when `gpu.sm_count` is given and `memory` is present. |
| `memory` | `{fixed_overhead_bytes, kv_cache_bytes, total_bytes}`: `K_agg = K_oh + b_agg γ (ISL + OSL)`, `K_p = K_oh + b_p γ ISL` or `K_d = K_oh + b_d γ (ISL + OSL)`. The per-GPU memory test sums `total_bytes`. |
| `prefill_batch`, `decode_batch` | `b_p` and `b_d`, as sized for memory. Under `sizing: conservative` an aggregated engine's `decode_batch` can exceed `cycle.decode_batch`. |
| `occupancy_time_s`, `utilization` | `T_eff` and `ρ_agg`, or `T_p` and `ρ` for a prefill worker. |
| `decode_residency_s` | How long a request generates: `T_d,max`, or `OSL · F_d^real` for a decode worker. |
| `queue` | Under Poisson arrivals: `ceiling` (`l_max`), `capped`, and `reliability`, the evaluated target, absent when there is no stable queue to evaluate. |
| `measured` | The curve values used: `prefill_chunk_s`, or `mixed`, `decode_gpu` and `decode_real`, each `{value_s, measured_batch, envelope_batch}` (see [The batch axis steps up](#the-batch-axis-steps-up)). |
| `cycle` | For an aggregated engine: the solved cycle of one arrival interval, split between prefill and decode, with the nominal `decode_batch`, the `residency_bracket` and the duties. |
| `oscillated`, `notes` | Diagnostics, present only when set: the decode batch did not settle; notes such as a capped queue ceiling. |

The aggregated engine of the fractional example at share 0.20, with two of
its six checks:

```json
{"share": 0.2,
 "verdict": {"checks": [
   {"name": "itl_ceiling", "value": 0.015, "comparison": "at_most", "limit": 0.1, "passed": true},
   {"name": "mean_time_to_violation_s", "value": 38874.304161217035, "comparison": "at_least", "limit": 3600.0, "passed": true}],
   "admissible": true},
 "sm_count": 38,
 "memory": {"fixed_overhead_bytes": 8589934592.0, "kv_cache_bytes": 679477248.0, "total_bytes": 9269411840.0},
 "prefill_batch": 1, "decode_batch": 1,
 "occupancy_time_s": 4.109, "utilization": 0.4109, "decode_residency_s": 3.940077980710035,
 "queue": {"ceiling": 4, "capped": false, "reliability": {"utilization": 0.4109, "l_max": 4, "tick_s": 4.109,
   "measure": {"criterion": "mean_time_to_violation", "mean_time_to_violation_s": 38874.304161217035, "tau_min_s": 3600.0}, "passed": true}},
 "measured": {"mixed": {"value_s": 0.269, "measured_batch": 1, "envelope_batch": 1},
   "decode_gpu": {"value_s": 0.015, "measured_batch": 1, "envelope_batch": 1},
   "decode_real": {"value_s": 0.015, "measured_batch": 1, "envelope_batch": 1}},
 "cycle": {"decode_batch": 1, "fixed_point_iterations": 1, "prefill_time_s": 0.269, "decode_window_s": 9.731,
   "tokens_per_cycle": 649.7333333333333, "cycles_per_request": 0.3940077980710035,
   "residency_bracket": {"lower_s": 3.84, "upper_s": 68.864, "contains_residency": true, "above_lower_limit": true},
   "prefill_duty": 0.0269, "decode_duty": 0.384}}
```

To configure an engine at the chosen share, read its share report: the SM
share is `share` (`sm_count` SMs), the KV cache is `memory.kv_cache_bytes`,
the most concurrent sequences is `prefill_batch + decode_batch` (an absent
batch counts as 0), and the prefill chunk is `workload.chunk_tokens`.

| Response | Fields |
|---|---|
| `evaluate` (`aisim-colocation-evaluate/v1`) | `schema`; `identity` and `workload` of the curve file; the sizing fields above, at the top level; `curve_warnings`, when there are any. |
| `admit` (`aisim-colocation-admit/v1`) | `admitted`; `placement`, the admitted share, whose report is in `evaluation.shares`, or else `rejection: {test, reason}` with `test` one of `sla`, `compute` and `memory`; `gpu`, what the residents take (`share_per_mille_used`, `share_per_mille_free`, `memory_used_bytes`, `memory_free_bytes`); `candidates`, every admissible share with its `compute` and `memory` checks and `fits`; `evaluation`, the `evaluate` response. |
| `plan` (`aisim-colocation-plan/v1`) | `gpu` and `pools`; `models`, each with `name`, `deployment`, `replicas`, `identity`, `workload`, its sizings `aggregated`, `prefill` and `decode`, and for `compare` the `comparison` or `comparison_unavailable`; `packings`, one, or two with `compare` models (`compare_models_as`), each with `all_placed`, the GPU counts and lower bound, `pools[].gpus[]` with their `occupancy` and placed `workers`, and the `unplaced` models with `blocking_check` and `reason`. |

A model's `decode` is a list: one sizing at the arrival rate under
deterministic arrivals, and under Poisson arrivals one per option of
`prefill`, in the same order. A placed worker is `{model, replica, worker,
share, memory_bytes, moved_up_curve}`, with `handoff_rate_rps` for a decode
worker; its share report is in the model's sizing.

`evaluate` of a decode worker on the curve file of the fractional example, with `arrivals:
poisson` and `prefill_share: 0.2`: no measured share can serve it.

```json
{"schema": "aisim-colocation-evaluate/v1",
 "identity": {"model": "Qwen/Qwen3-4B", "hardware": "rtx_pro_6000_blackwell_workstation", "backend": "vllm", "partitioning": "kai_scheduler_sm_sharing"},
 "workload": {"isl": 2048, "osl": 256, "chunk_tokens": 2048},
 "worker": "decode",
 "handoff": {"rate_rps": 3.717472118959108, "basis": "prefill_service_time", "prefill_share": 0.2},
 "shares": [
   {"share": 0.15, "verdict": {"checks": [], "admissible": false, "blocking_check": "batch_beyond_measured",
     "blocking_reason": "batch 19 is beyond the largest measured batch 1 of decode_real_s; the curve is not extrapolated"}},
   {"share": 0.2, "verdict": {"checks": [], "admissible": false, "blocking_check": "batch_beyond_measured",
     "blocking_reason": "batch 15 is beyond the largest measured batch 1 of decode_real_s; the curve is not extrapolated"}}],
 "options": [],
 "blocking_check": "batch_beyond_measured",
 "blocking_reason": "no measured share is admissible; the largest measured share 0.200 is blocked: batch 15 is beyond the largest measured batch 1 of decode_real_s; the curve is not extrapolated"}
```

## Decisions

### The per-GPU tests

A worker fits on a GPU when two sums stay within the GPU:

- Compute: the shares on the GPU sum to at most 1. Shares
  are exact: a share is a whole number of thousandths, and the test is
  `Σ per-mille ≤ 1000` in integers, so five shares of 0.200 fill a GPU and
  the sum never fails or passes on floating-point rounding. A share that is
  not a multiple of 0.001 is an error. There is no test on SM counts;
  `gpu.sm_count` is for reporting.
- Memory: the reserved memory on the GPU sums to at most its capacity, in
  whole bytes. A worker's memory is rounded up and the
  capacity is rounded down.

### Measured shares only

A worker is evaluated at each share of the curve file and at no other. A share
between two measured points is not interpolated and a share outside them is
not extrapolated. Measured curves show why: prefill time need not fall
between two neighboring shares, and can then drop sharply at the next one. To
consider a share, measure it.

### The batch axis steps up

A lookup at a batch size uses the smallest measured batch at or above it, on
the running maximum of the measured values, so a looked-up time never falls as
the batch grows. A batch above the largest measured one is refused: the share
is not admissible (`batch_beyond_measured`), and the reason names the batch.
Measure up to the batch the SLA needs.

### Nominal and conservative sizing

`sizing` sets how much KV memory an aggregated engine reserves. It
changes memory only; the service time and the utilization are the same.

| Value | Decode batch for memory | Use when |
|---|---|---|
| `nominal` | `b_d = ⌈n_c⌉`, the batch at the mean arrival interval. | The arrival rate is known and stable. |
| `conservative` | `b_d = ⌈OSL · F_mixed · R⌉`, the upper limit of the residency bracket, where every token is spaced by a pass that carries a prefill chunk. | The division of each interval between prefill and decode may vary, or the load may grow: the model stays resident across the whole bracket. |

### Reliability targets

Under Poisson arrivals a request can queue behind others and miss its TTFT
ceiling. An aggregated engine and a prefill worker are therefore queues, and
the tool computes how reliably the queue stays below the ceiling `l_max`.
The queue is a Markov chain on its length, one tick per service time, with
Poisson arrivals in each tick; a violation is the first time the queue
exceeds `l_max`. Give one of:

| Target | Meaning |
|---|---|
| `{tau_min_s: 3600}` | The mean time to the first violation is at least `tau_min_s` seconds. It is measured from the queue's long-run distribution and has no horizon. |
| `{p_tol: 0.99, window_s: 3600}` | The SLA is met throughout a window of `window_s` seconds with probability at least `p_tol`, starting from an empty queue. The window is converted to `⌈window_s / Δt⌉` ticks, where the tick Δt is the worker's service time. |
| `{p_tol: 0.99, window_ticks: 40}` | The same, with the window given in ticks, `N`. |

Under deterministic arrivals nothing queues, and a target is refused rather
than ignored.

## Replicas and disaggregated pairs

- **A replica is an independent copy with its own request stream.** Every
  replica carries the model's full `sla.rate_rps`, as each engine of the
  fractional example does. The rate is not divided: `replicas: 3` serves
  three times `sla.rate_rps`. To spread one stream of rate `R` over `n`
  copies, write `rate_rps: R / n` yourself, and see [Limits](#limits).
- **An aggregated model** places one engine per replica.
- **A disaggregated model** places one prefill worker and one decode worker
  per replica, paired one to one. The prefill worker is sized
  for the arrival rate. The decode worker is sized for the rate its prefill
  worker hands it: `R` under deterministic arrivals, and `1 / T_p` of the
  prefill worker's share under Poisson arrivals, because a prefill worker that
  queues completes requests back to back at most. A faster prefill
  share therefore costs its decode worker a larger batch, and the decode
  worker is sized once for each prefill share that may be chosen.
- **A model is placed whole or not at all.** If one of its workers has no
  admissible share, none of its workers is placed.
- **`deployment: compare`** sizes the model both ways, reports the memory of
  one replica each way, with the fixed overhead aggregation saves against the
  KV memory it adds, and packs the fleet twice: once
  with every such model aggregated and once with every such model
  disaggregated.

Each pool is packed by first fit decreasing: workers are taken in descending
order of their smallest admissible share, and each goes to the first GPU that
passes both tests. A larger share can need less memory, because it serves the same load with a smaller batch, so where
memory blocks a worker's smallest share, the worker is moved up its curve
before a new GPU is opened. The order depends only on the request, so the same
request always gives the same placement.

## Python API

```python
from aisim.colocation import admit, evaluate, plan

result = plan("examples/cli/colocate/fractional.yaml")
print(result["packings"][0]["gpu_count"])
```

`plan`, `admit` and `evaluate` take the path of a config file, or the same
content as a mapping (with `base_dir` for relative curve paths), and return the
core's parsed response. A rejected config is a `ValueError`. A model that
cannot be placed, a candidate that is turned away and a worker with no
admissible share are results, not errors.

## Limits

- **You measure the curves.** AISim does not measure share curves, does not
  derive them from its performance models and does not check them against a
  GPU. A plan is as good as the curves.
- **Measure at constant power, with the neighbors under load.** A GPU with
  idle SMs may raise its clock, so a curve measured on an otherwise idle GPU
  is optimistic. Co-resident models contend for memory bandwidth, cache and
  power; measuring under realistic neighbor load puts that interference into
  the forward-pass times. Measure again
  when the model mix changes.
- **Every share and batch you want considered must be measured.** Nothing is
  interpolated or extrapolated on either axis.
- **Fixed request shape.** Every request uses the curve file's full input
  length and generates its full output length.
- **Batched prefill is not modeled.** A worker prefills one request at a time.
- **A pool of replicas that shares one stream is not modeled.** Replicas are
  independent queues. Splitting one stream over `n` replicas by hand treats
  each as its own Poisson stream and ignores what a load balancer does.
- **Prefill and decode replica counts are equal.** A deployment with more
  decode workers than prefill workers, or the reverse, is not modeled.
- **The packing is a heuristic.** First fit decreasing can use more GPUs than
  the best packing; compare the GPU count with the lower bound.
- **The method is not qualified in AISim.** AISim has not compared its
  predictions with measured serving. Validate a plan on the target system
  before a capacity or SLA decision.
