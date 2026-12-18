<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Weka corpus scan reuse in recommendation waves

The benchmark measures completed candidate replays per second of host wall time.
Each run evaluates six native AgentX candidates in three waves of two workers.
The candidates use 4, 6, 8, 10, 12, and 14 lanes. Different lane counts in each
wave cause the scheduler to start a new pool for the next wave.

## Results

Each figure is the median of three runs. Each run completed six candidates.
The two variants produced the same normalized reports for each lane count.
The [raw JSONL output](runs.jsonl) contains both records from each of the 12
runs. The [SHA-256 manifest](SHA256SUMS) pins the benchmark output, script, and settings probe.

| Trace | Baseline candidates/s | Candidate candidates/s | Speedup | Baseline wall time, median (range) | Candidate wall time, median (range) | Peak RSS, baseline / candidate medians |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 plays | 0.401 | 0.745 | 1.86× | 14.95 s (14.77–15.00) | 8.05 s (8.03–8.05) | 663.9 / 659.4 MiB |
| 200 plays | 0.091 | 0.238 | 2.62× | 66.26 s (65.62–67.12) | 25.25 s (25.19–25.59) | 1,067.3 / 1,068.6 MiB |

Each baseline run scanned the corpus six times in the coordinator and six times
across its workers. With the patch, the coordinator scanned once and the
workers reused its counters.

### Effective settings

The requested values come from `kimi-k3.yaml` after `measure.py` applies its
overrides. [Base configuration](../weka-worker-reuse/kimi-k3.yaml).

A separate candidate replay of each trace size supplied the runtime fields
below. Its normalized report hashes match both measured variants. `null` marks
an unset input or an unreported value in the compact replay report. This
benchmark uses CPU replay. [Settings probe output](probe-effective-settings.jsonl).

| Setting | Requested | Runtime observation |
| --- | --- | --- |
| Model precision and KV dtype | Precision `null`, KV dtype `null` | Precision `null`, KV dtype `null` |
| Parallelism | TP 16, PP 1, attention DP 1, MoE TP 16, EP 1, prefill CP `null`, DCP `null` | Individual degrees `null`. The aggregated report gives `decode_gpus_per_worker=16` and `prefill_gpus_per_worker=0`. |
| CUDA graph policy and captured sizes | Policy `null`, sizes `null` | Policy `null`, sizes `null` |
| Backend and timing model | Simulated vLLM 0.32.0 with op-level SOL timing | Serving backend `null`. The report gives AIC `op_level`, mode `SOL`, and timing data version `0.32.0`. |
| Scheduler bounds | 8,192 batched tokens and 128 sequences | Batched token and sequence limits `null` |
| AISim version in the replay report | `null` | `null` |

The `aisim` distribution installed in the shared Python environment reported
version `0.16.0`. The native extension SHA-256 in Setup identifies the loaded
binary for both measured variants.

## Setup

- The baseline is `4636a8890fbcb5619afd63cdc543f67afc3b2c5b`. The candidate is
  `41b3446901d84e6d968e6779199b1c011f4ff2d4`. Both use the same release build
  of the baseline native extension and the same Python 3.12.3 dependencies. The
  extension SHA-256 is `8e755f3e4a766fe6e7762d0890fc82faf4153d1ef2b1cee5056e9f36fab9e85a`.
- Host: two physical cores on an Intel Core i9-10980XE, one logical CPU per core.
  Each runtime uses one thread. The supervisor sets a 12 GB host limit and
  samples process-tree memory. The simulator uses no physical GPUs.
- Simulated deployment: Kimi K3, GB200, vLLM 0.32.0, aggregated TP16, one replica,
  analytical op-level SOL timing, and no speculative decoding. The context limit
  is 262,144 tokens. The KV cache has 4,096 384-token blocks per rank and uses
  prefix caching. The scheduler allows 8,192 batched tokens and 128 sequences.
- Traffic: 64-token Weka source blocks, absolute nested timestamps, recorded
  request lengths, AgentX snapshot seed 42, live trajectory warmup, and a
  120-second simulated profile window. The test uses the same trace and settings
  for both variants in each pair.
- Timing starts before wave admission and ends after pool shutdown. It includes
  source inspection, worker startup, replay, and report transfer. It excludes
  trace download, configuration compilation, and supervisor startup. Each run
  starts with empty process caches. File data can stay in the OS page cache.

## Reproduction

Use the [pinned AgentX trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl).
Keep the first 32 or 200 complete plays whose requests fit 262,144 tokens,
including requests from child agents. Set the selector count to 200 for the larger sample.
[Trace selection script](https://github.com/ai-dynamo/aisim/blob/103a2f6cba4aec93cc0d335f30be071ae873e396/benchmarks/evidence/vllm-trace-admission/benchmark.py).

| Sample | Source requests | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| 32 plays | 2,065 | 15,839,165 | `32f48684cd46688f082b4379d22b28b29cfdc2718536b680bcae70a72a0ac60b` |
| 200 plays | 13,551 | 92,098,991 | `c9de4b32e66790f5e33d964cdecf8f7329714bdb34d6ea0eb6133a59e148626f` |

Build the baseline release extension and use it in both source trees. Set
`TREE`, `LABEL`, `TRACE`, `CPU_PAIR`, `PYTHON`, and `MEASURE` to the checkout,
variant label, trace file, two CPU IDs, Python executable, and script path.
Use absolute paths. The recorded runs used `CPU_PAIR=4,5`, labels `baseline`
and `candidate`, and files `agentx-32.jsonl` and `agentx-200.jsonl`.
For each trace, run baseline first in pairs one and three. Run candidate first
in pair two. [Benchmark script](measure.py).

```sh
PYTHONPATH="$TREE/python/aisim/src" taskset -c "$CPU_PAIR" \
  "$PYTHON" "$MEASURE" supervise "$TRACE" "$TREE" "$LABEL"
```

To capture effective settings, generate the probe in a temporary directory.
[Settings probe patch](probe-effective-settings.patch).

```sh
probe_dir=$(mktemp -d)
patch -o "$probe_dir/probe-effective-settings.py" measure.py < probe-effective-settings.patch
```

Run the benchmark command once per trace with the candidate checkout,
`LABEL=candidate`, and `MEASURE="$probe_dir/probe-effective-settings.py"`.

The script reports the number of corpus scans and the SHA-256 of each replay
report. It removes host wall time and the two rates that use it. It also
normalizes the checkout path. Make sure that each candidate report hash and
completed request count match across the two variants.
The supervisor emits both records after it confirms three uninterrupted waves
of two workers. If the scheduler interrupts a wave or changes the widths,
the script rejects the run. To make sure that the files match the manifest,
use `sha256sum -c SHA256SUMS` in this directory.
