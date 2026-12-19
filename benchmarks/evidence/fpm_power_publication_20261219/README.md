<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nine-profile FPM power publication

This is a CPU-only publication/readback check, not a new GPU measurement.
The [receipt](verification.json) hash-links the unchanged [verifier output](readback.json),
records the exact clean Python source revision and native runtime identity,
and records all nine packaged profile fetches and
10,039 exact native power queries. Existing null-power rows and native fake-KV
healing retain their existing semantics. The native extension was built from
the merged revision recorded in the receipt; Python staging and validation
used the source changes in this PR. No Rust estimator changes are included.

The six new SGLang/TRT-LLM entries are in
[dataset PR #22](https://huggingface.co/datasets/ai-dynamo/aisim-data/discussions/22).
The manifest pins that PR's immutable commit while dataset merge permission
is pending. A dataset maintainer must merge the PR before final integration;
all FPM consumers must then move together with
`scripts/ci/set_fpm_dataset_pin.py --revision MERGED_SHA`.
The existing vLLM profile bytes remain unchanged.

All six entries pass `aisim data validate` and publication redaction checks.
They each contain 30 uncached prefill and 48 decode measured-power rows.
The dataset entry includes its aggregate matched-serving power report and
a hash-linked schema-8 pair. No model weights, prompts, raw requests,
credentials, images or cluster hostnames are added.

## Measurement provenance

These are existing Qwen3-32B-FP8 measurements at model revision
`aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`, two GPUs per deployment,
eager TP2/DP1, FP8-block weights and BF16 KV.
SGLang used stock 0.5.23 with overlap scheduling and the driver overlay
identified in each sidecar. TRT-LLM used 1.3.0rc29 and its observer policy.
Speculation and cross-request prefix reuse were disabled; decode retained
each request's own KV. Collector warmup counts are recorded per row.
Serving discarded eight warmup requests before 64 scored requests of 2,048
input and 256 output tokens at each of concurrency 1, 4 and 8.

Latency comes from one recorded scheduler iteration. Profile power comes
from separate aligned cumulative NVML windows, averaged across the two GPUs.
Both ranks' shape and decode stability evidence qualified the windows.
Matched-serving comparisons use the captured submit times and token lengths.
They measure mean per-GPU active-forward power, excluding setup, model load,
warmup, teardown and idle time. All 18 new backend/GPU/load cases have 100%
modeled power coverage and meet the 10% error criterion. This is not a latency
qualification; GB200 SGLang fixed-arrival Replay retains admission queues.
Separate per-token ITL and the allocation-wide setup/measure/teardown split
are unavailable in the public aggregate receipts and are not invented.

The SGLang campaign recorded grid wall times of 825 s (H200) and 842 s (B200),
and serving wall times of 1,920 s and 1,814 s respectively. Each used two GPUs;
GPU-seconds are twice those values. GB200 allocation time is unavailable.
Failed and superseded SGLang attempts are retained in the original campaign
archives, but their durations are unavailable in the publication receipt.
TRT-LLM timing and anomalies, including B200's 3.3% NVML timing allowance
and the repaired GB200 decode point, remain in the
[original evidence](../fpm_trtllm_power_grid_20261217/README.md).
No GPU allocation or hardware write was performed for this publication check.

## Reproduce

From this checkout with AISim's Python and native dependencies installed:

```bash
AIC_ALLOW_UNLISTED_VERSIONS=1 python benchmarks/evidence/fpm_power_publication_20261219/verify.py --output /tmp/fpm-power-readback.json
```

This fetches the nine development profiles at the packaged immutable pin,
stages each pair through the Python loader and checks the native power at
every recorded non-null, real-KV coordinate. It requires no GPU.
