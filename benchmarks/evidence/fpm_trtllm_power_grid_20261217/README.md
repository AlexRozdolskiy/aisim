<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TRT-LLM FPM power on H200, B200, and GB200

Full-grid collection and matched-serving Replay for
[AISIM-2520](https://linear.app/nvidia/issue/AISIM-2520). The
[earlier H200 acceptance run](../fpm_trtllm_power_h200_20261211/README.md)
verified two collector points. This campaign collected 30 prefill and 48 decode
points per GPU and scored nine serving cases.

| GPU | Measured grid | Concurrency | Measured W/GPU | Replay W/GPU | Replay error | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H200 SXM | 78/78 | 1 | 211.66 | 214.09 | +1.15% | 100% |
| H200 SXM | 78/78 | 4 | 225.73 | 232.69 | +3.08% | 100% |
| H200 SXM | 78/78 | 8 | 225.40 | 232.90 | +3.33% | 100% |
| B200 SXM | 78/78 | 1 | 305.62 | 306.20 | +0.19% | 100% |
| B200 SXM | 78/78 | 4 | 317.27 | 315.87 | −0.44% | 100% |
| B200 SXM | 78/78 | 8 | 317.48 | 315.87 | −0.51% | 100% |
| GB200 | 78/78 | 1 | 249.80 | 251.32 | +0.61% | 100% |
| GB200 | 78/78 | 4 | 260.18 | 254.99 | −2.00% | 100% |
| GB200 | 78/78 | 8 | 260.85 | 254.99 | −2.25% | 100% |

The signed error is `100 × (Replay W/GPU / nominal measured W/GPU − 1)`.
Coverage is the fraction of modeled active-forward time with a power estimate.
Each recorded case passed the campaign gates of at least 90% coverage and at
most 10% absolute error against either endpoint of the measured power interval.
The maximum absolute nominal error was 3.33%.

| GPU | Schema-8 profile | Replay result | Verification |
| --- | --- | --- | --- |
| H200 SXM | [Parquet](h200_sxm/fpm_forward_perf.parquet), [metadata](h200_sxm/fpm_forward_perf.metadata.json) | [Report](h200_sxm/matched-power.json) | [Receipt](h200_sxm/verification.json) |
| B200 SXM | [Parquet](b200_sxm/fpm_forward_perf.parquet), [metadata](b200_sxm/fpm_forward_perf.metadata.json) | [Report](b200_sxm/matched-power.json) | [Receipt](b200_sxm/verification.json) |
| GB200 | [Parquet](gb200/fpm_forward_perf.parquet), [metadata](gb200/fpm_forward_perf.metadata.json) | [Report](gb200/matched-power.json) | [Receipt](gb200/verification.json) |

## Run record

- **Runtime and model.** The observed backend was TensorRT-LLM 1.3.0rc29 on
  two GPUs per run. The checkpoint was Qwen/Qwen3-32B-FP8 at
  `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`. The profile metadata records
  the collector revision and the source plan and runtime grid hashes. H200 and
  B200 encode the campaign overlay in the revision string. GB200 metadata
  records base revision `9727d80456d4a9cc41e8f482fc8b5be99127ddfd`. Its verification
  receipt identifies the source and collector-overlay archives separately. GB200 used
  the ARM64 TensorRT-LLM release image
  `sha256:e0d013b7bd8ba11fe6360c08179370cbb29b47ca3c9612c688c8bde25f161b56`.
  H200 and B200 used release image
  `sha256:e9dab9fccc550dcc04356962ff152908d692e0e47ba143f57402a24a4ad64b77`.
- **Effective settings.** Aggregated eager TP2, PP1, attention DP1, CP1 and
  MoE TP2/EP1, with FP8 block weights, BF16 attention and BF16 KV. CUDA graph
  capture, chunked prefill, speculation and prefix block reuse were disabled
  for the scored workload. The scheduler bounds were four sequences and 8,192
  batched tokens per iteration. Replay used a context limit of 40,960 and
  the observed primary KV blocks per rank at 32 tokens per block: 25,819
  on H200, 34,121 on B200 and 35,412 on GB200.
- **Workload and warmup.** Each case served eight discarded warmup requests
  (seed 18334) and 64 measured synthetic requests (seed 18335), each with 2,048
  input and 256 output tokens. The client maintained concurrency 1, 4, or 8.
  Model weights were loaded before warmup and there was no prefix reuse.
  Replay used the captured arrival times and token counts and verified a
  one-to-one request join. Each capture's normalized arrival offsets and
  original input hashes are in its verification receipt.
- **Grid collection and measurement.** The persistent collector reused one
  engine per observer arm while changing points. All three collectors disabled
  cross-request KV block reuse. Decode kept each active request's own KV
  history. No forced cache eviction was recorded between points. Both TP ranks
  agreed on the step and shape. Published latency uses the collector's single
  sampled iteration. Published power is the mean of both GPUs' power over the
  separate synchronized NVML energy window. Serving power uses cumulative
  NVML energy attributed to the scheduler-active forward region. Setup, model
  load, warmup, teardown and inactive time are outside the serving denominator.
  Replay derives active-forward power from the profile and prices each
  scheduler iteration through the FPM estimator. The receipts include measured
  TTFT, TPOT and end-to-end mean, median and nearest-rank P90 over 64 requests.
  ITL is unavailable. All nine raw serving captures retained only submission,
  first and last output timestamps, frame counts, and output token counts per
  request. The receipts leave ITL mean, median, P90 and sample count unavailable.
- **GPU time.** Slurm job 7684441 used 7,094 wall seconds (14,188 GPU-seconds)
  and job 7770192 used 7,492 wall seconds (14,984 GPU-seconds), excluding queue
  wait. The allocation totals include the job setup and any in-job scoring.
  The phase split and GB200 allocation totals are null in the receipts.
  Each load records its measured scheduler-active time separately.

## Qualification and reruns

- **H200.** All 78 points qualified. The Slurm job failed at offline Replay
  setup because that build rejects a vLLM-only scheduler field for TRT-LLM.
  The CPU rerun omitted that field and used the original profile and captures.
- **B200.** The initial 3% NVML read and closing-wait allowance withheld power
  for three prefill windows. The saved measurements used approximately
  3.23%, 3.06%, and 3.20% of their respective common windows. Offline
  revalidation with a 3.3% allowance qualified those three points, and Replay
  reran against the resulting 78-powered-row profile and original captures.
- **GB200.** A decode window at batch 4 and a target of 9,216 aggregate
  KV-read tokens initially failed latency stability. The missing power
  endpoint left C4 and C8 at 53.82% coverage. The targeted reacquisition
  staggered prompt lengths, retained the achieved coordinate of 9,213 KV-read
  tokens, and published a qualified measured replacement. The other 77 rows
  matched the baseline. C4 measured power used the bracketed portion of the
  capture, covering 99.9966% of its scheduler-active time. That measurement
  fraction is distinct from the 100% Replay coverage. C1 was rerun against
  the repaired profile and reproduced its original score. All three final
  results use Parquet SHA-256
  `d3b3d702ad5061591c5fd996aa63f71ebc6f4e35639b4c283baf5b70676337ba`.

## Evidence verification

Each unchanged Parquet matches the SHA-256 in its metadata and Replay
report. For each profile, a PyArrow read verified 78 unique coordinates
with positive latency and power, and every row agreed with the corresponding
exact native lookup. The reports retain the recorded measurement bounds,
predicted energy and power, request join count and coverage. Nominal error and
the two-bound error were independently recomputed from the recorded watts.
Each verification receipt records the Parquet keys, column types, units, row
and column counts, coverage and anomalies. The receipts hash the unchanged
native and serving inputs.
Raw captures and infrastructure identifiers stay in the run archives.
