<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TRT-LLM FPM power acceptance on two H200 GPUs

This folder holds the acceptance run for AISIM-2520, which publishes TRT-LLM
forward-pass (FPM) power through the shared collector. The run used the
[collector pilot](../../../python/aisim/collector/fpm_forward/runtime/trtllm/README.md#run-the-collector-pilot)
at main `582e54b5f85f628c25a6406e76ed1d139f8b76b5`, which contains
pull requests #1055, #1056 and #1057.

Slurm job 7333135 ran on 11 December 2026, from 14:46:21 to 15:03:39 UTC.
It used two H200 SXM GPUs on one node. Both points published a measured `power_w`
into a schema-8 `aic_fpm_forward_perf` database.

The Rust performance model reads schema-8 databases, including `power_w`. The
profile query in [`profile-query.json`](receipts/profile-query.json) used it.
The Python loader for packaged FPM libraries,
[`fpm_library.py`](../../../python/aisim/src/aisim_core/data/fpm_library.py),
accepts only schema 6 and 7 at main `100b48c`, and it rejects schema 8 as a
planned follow-up. So this database can be queried but not yet loaded as a
packaged FPM library.

Each value below is marked **measured** (read from a run record), **declared**
(a requested or pinned setting) or **derived** (computed from records). The
receipts are sanitized copies of the run records: node, user, account and path
names are replaced, and GPU UUIDs are renamed `gpu-0` and `gpu-1`.
[`raw-sha256.txt`](receipts/raw-sha256.txt) holds the SHA-256 of every
unchanged raw file. The raw files themselves are not published.

## Results

| | Prefill | Decode | Kind |
| --- | --- | --- | --- |
| Point | batch 4, 8,192 new tokens, 0 cached KV tokens | batch 4, 32,642 KV-read tokens | measured |
| Published `power_w` (mean per GPU) | 699.88 W | 245.48 W | measured |
| Per-GPU energy (`energy_wms`) | 1,731,693 W·ms, 1,792,257 W·ms | 501,944 W·ms, 517,332 W·ms | measured |
| Per-GPU power in the window | 687.9 W, 711.9 W | 241.8 W, 249.2 W | derived from the per-GPU energy and the window time |
| `power_unavailable_reason` | null | null | measured |
| Published `latency_ms` | 345.89 | 41.65 | measured |
| Published power window (`window_s`) | 2.5175 s | 2.0761 s | measured |
| Iterations in the window | 7 | 49 | measured |
| NVML read time / closing wait | 32.5 ms / 9.5 ms | 20.1 ms / 10.5 ms | measured |
| `idle_budget_used` (2% read and idle budget) | 0.836 | 0.739 | measured |
| Counter-read displacement (`boundary_displacement_s`) | 32.8 ms | 19.6 ms | measured |
| Completion skew between ranks, opening / closing boundary | 0.022 ms / 0.007 ms | 0.168 ms / 0.131 ms | derived from the paired rank times |
| `observer_published` | true | true | measured |

`window_s` in each phase's `on/observer/published.json` is
`energy_end.before_s - energy_start.before_s` from its `on/observer/rank-0.json`:
the start of rank 0's closing NVML counter read minus the start of its opening
read. Rank 0 reads both GPUs. The full-precision intervals are
2.5175212869944517 s for prefill and 2.0761013610026566 s for decode. Dividing
each GPU's `energy_wms` by `1000 × window_s` reproduces the per-GPU watts above;
their means reproduce the published `power_w`.

The `common_energy_window_s` in [`acceptance.json`](receipts/acceptance.json)
(2.5084 s prefill, 2.0638 s decode) is
`energy_end.before_s - energy_start.after_s`. It excludes the opening read's
duration and is used to validate the minimum window and read/idle budget,
not as the denominator for published power.

The published `latency_ms` is the wall time of the single sampled iteration
before the window (`trtllm_observer_single_sample_power_window_v1`). The window
steps are reported separately below. For prefill, the median step in the window
is 359.2 ms, 3.8% above the sample.

`boundary_displacement_s` is the largest gap between either rank's completion of
a boundary iteration and the start or end time of the NVML read for that
boundary. The completion skew between the two ranks at each boundary is
below 0.2 ms.

### Observer overhead

Each phase served the same seeded traffic twice on the same two GPUs, once with
the observer off and once with it on. The change is on minus off.

| | Prefill | Decode | Kind |
| --- | --- | --- | --- |
| Serving rate | −1.95% | −2.17% | derived |
| Mean power | −1.95% | −0.15% | derived |

### Step wall times in the window

`wall_s` is the interval between consecutive TRT-LLM executor iteration
completions on one rank. It runs from the observer's previous
`_handle_responses` hook to the current one, timed on the host monotonic clock
(`trtllm_pyexecutor_completion_interval`). The `_prepare_and_schedule_batch`
hook only marks where the time before scheduling (`outside_s`) ends.

| Phase, rank | n | Mean | Median | P90 | Min | Max | Kind |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Prefill, rank 0 | 7 | 360.11 ms | 359.18 ms | 370.66 ms | 348.05 ms | 370.66 ms | measured |
| Prefill, rank 1 | 7 | 360.11 ms | 359.18 ms | 370.68 ms | 348.03 ms | 370.68 ms | measured |
| Decode, rank 0 | 49 | 42.31 ms | 41.63 ms | 42.50 ms | 40.98 ms | 66.70 ms | measured |
| Decode, rank 1 | 49 | 42.30 ms | 41.62 ms | 42.76 ms | 41.09 ms | 66.40 ms | measured |

P90 is the nearest-rank value, the ⌈0.9 n⌉-th sorted step. With 7 prefill
steps, that is the largest step.

Decode stability gate (at most 10% change between the medians of the first and
last five steps; derived):
- rank 0: 41.72 ms to 41.95 ms, +0.54%;
- rank 1: 41.71 ms to 41.77 ms, +0.16%.

Both ranks ran the same iterations with the same scheduled shapes: prefill
iterations 12 to 18 and decode iterations 172 to 220. Decode KV grew from 32,650
to 32,842 tokens, 4 tokens per step. Prefill KV drift was 0.

## Run record

This table answers the
[benchmark guidelines](../../../docs/perf-model/collector/README.md#benchmark-guidelines).

| Topic | Value | Kind |
| --- | --- | --- |
| Effective settings | TP2, DP1, PP1, CP1 and MoE TP2/EP1. FP8 block weights, BF16 KV cache and BF16 attention. Eager mode (`cuda_graph_config: null`), overlap scheduler off, chunked prefill off and KV block reuse off. Maximum batch size 4 and maximum 8,192 tokens per iteration. Speculation off. These come from the runtime's `device-*.json` and `engine-options.json`. | measured |
| Runtime | TensorRT-LLM 1.3.0rc29, as logged by the engine. The NGC image `nvidia/tensorrt-llm/release` with digest `sha256:e9dab9fccc550dcc04356962ff152908d692e0e47ba143f57402a24a4ad64b77`, recorded as `image_digest` in `collector-provenance.json`. The observer bundle pins the hash of `tensorrt_llm/_torch/pyexecutor/py_executor.py` (`receipts/bundle/runtime-source-sha256.json`). | measured |
| Model | `Qwen/Qwen3-32B-FP8` at `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`. All 14 files were checked against the checkpoint manifest before launch; hashing them took 28.2 s. | measured |
| Other software | The collector ran from main `582e54b`. Its Rust extension was built locally from that commit as a `manylinux_2_28` abi3 wheel, not taken from CI. The OpenEngine bindings and the Dynamo sidecar interpreter came from an earlier local pilot environment; their revisions were not recorded. | declared; their revisions are null |
| Workload | Synthetic token IDs from seed 18335. Prefill: 80 prompts of 2,048 tokens with 1 output token each, 20 at a time. Decode: 4 prompts of 8,000 tokens with 384 output tokens each, started together. Each arm sends one 128-token warmup request first. | declared (fixed in `trtllm_runner.py`) |
| Warmup and cache | Every arm starts a new engine process. One warmup request is served before the drive. The observer anchors its window at an iteration with the planned shape: iteration 11 for prefill and 171 for decode. Earlier iterations, including warmup and admission, are excluded. KV block reuse is off, so no prefix cache carries over. | measured |
| Measurement boundaries | Energy is per-GPU cumulative NVML energy, read by rank 0 at the opening and closing step boundaries. Rank 1 confirms each boundary. Power is the energy difference divided by `window_s`, the interval between the starts of rank 0's opening and closing counter reads, as defined above. Setup, model load, warmup and teardown are outside the window. | measured |
| Rank handling | Both TP ranks were timed and had to agree on every iteration and shape. Rank 0 publishes one row per point. The decode stability gate is applied to each rank separately. | measured |
| GPU time | 1,038 s of wall time on 2 GPUs, or 2,076 GPU-seconds, from the Slurm job record. Queue wait is excluded. The phase split is in the table below. | measured |
| Provenance | Run IDs `slurm-7333135-2813f77fda76435793c0ba2f1ce59e9c` (prefill) and `slurm-7333135-5d803b1f799e40549a08da222d2dd991` (decode). Plan SHA-256 `5c1c2a3b75d9f9da058604e5e50eb871a0ece10c9873224a919b808b7e270940`. Grid digest `6f5a1037af3d5719967cffc376c3f61609759f5d956e679a88fcbde942890e20`. Parquet SHA-256 `f23026b3f43ebd76cea5003f0a6a5651c6a0813a6e2a57676a0ca0a8f407a22a`. All are in `receipts/database-metadata.json`. | measured |

### GPU time by phase

Each engine arm ran as one Slurm step that loads the engine, serves the warmup
and the drive, and shuts down. The job record does not split load, warmup and
teardown inside a step, so those are null.

| Phase | Wall time | GPU-seconds (× 2) | Kind |
| --- | --- | --- | --- |
| Collector setup before the first engine, including the 28.2 s model hash | 36 s | 72 | measured (job start to step 0) |
| Engine steps, total: prefill off 288 s, prefill on 224 s, decode off 237 s, decode on 241 s | 990 s | 1,980 | measured |
| Within those steps: engine load and warmup | null | null | not captured |
| Within those steps: serving drive (prefill 7.2 s and 7.4 s; decode 17.4 s and 17.8 s) | 49.8 s | 99.6 | measured (first to last drive NVML read) |
| Within those steps: published power windows (prefill 2.5175 s, decode 2.0761 s) | 4.5936 s | 9.1872 | derived (sum of recorded `window_s`; × 2 GPUs) |
| Within those steps: teardown | null | null | not captured |
| Gaps between steps and after the last step | 12 s | 24 | measured |

## Exclusions and failures

- Earlier pilot job 6466527, on 26 November 2026 at `a2e06a7`, before #1057 was
  final: prefill power was unavailable (`ambiguous_energy_boundaries`) and its
  latency was kept. Decode measured 225.8 W. That run is superseded by this
  one and is not used here.
- In this job, the two observer-off engines were stopped by forced Slurm step
  termination after their energy readings were taken. They show as `CANCELLED`
  in the job record. The collector sends a graceful shutdown request only when
  the observer is on, because only the observer has to publish at shutdown. Both
  observer-on engines shut down cleanly.
- No retries. No measured point was dropped.

## Files

| Path | Contents |
| --- | --- |
| `receipts/acceptance.json` | The collector's acceptance output: both published rows and the database path |
| `receipts/profile-query.json` | Profile query through the collector, returning `power_w` for both points |
| `receipts/database-metadata.json` | Schema-8 database metadata, including the parquet SHA-256. This is the raw `fpm_forward_perf.metadata.json`, renamed because the repository ignores that file name |
| `receipts/plan.json`, `receipts/allocation.json` | Collection plan, and the model check and hash time |
| `receipts/bundle/` | Observer bundle manifest and pinned runtime-source hash |
| `receipts/<phase>/on/observer/` | Per-rank step records, NVML boundary readings, boundary handshakes and device settings |
| `receipts/<phase>/{on,off}/` | Launch command, engine options, runtime context and serving drive with energy for each arm |
| `receipts/raw-sha256.txt` | SHA-256 of all 82 unchanged raw files, with the node name replaced |
