<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qwen3-32B-FP8 Replay power on B200 SXM and GB200

The measurements used Qwen/Qwen3-32B-FP8 at checkpoint
`aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`, TP2/PP1/DP1, and vLLM 0.34.0
from Dynamo `c2dba18c6db916153db553925e1da51ccda0ef99`. The runtime OCI
digests were B200 SXM
`sha256:62d85e8a01c7739bc271bdb59f14b44b43ce2b581799ac51bd1083caf53f9653`
and GB200
`sha256:80b94471345a83f09ef4dbe482d6f5efd08dae11bbb0434e05823ed2871069f8`.

Each load had eight warmup requests followed by 64 scored requests with
2,048 input tokens and 256 output tokens per request. Replay used captured
submit offsets with unique synthetic prefix IDs. Measured watts are the NVML
energy over scheduler busy intervals divided by active time and GPU count.
Both sides used submit, first visible token, and last visible token timestamps
to compute the request-level latency statistics. The review wheel and commands
are in the [matched-arrival example](../../docs/perf-model/power.md#compare-against-captured-b200-sxm-and-gb200-arrivals).
The [published dataset PR](https://huggingface.co/datasets/ai-dynamo/aisim-data/discussions/13)
records profile provenance.

Pairs are measured / Replay. The power error uses measured watts as its
denominator.

| GPU | Captured concurrency | Active-forward W/GPU | Power error | `power_coverage` | Mean TTFT (ms) | Mean TPOT (ms) | Mean request latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B200 SXM | 1 | 690.06 / 687.87 | −0.32% | 100% | 41.92 / 42.37 | 6.51 / 6.29 | 1700.85 / 1647.22 |
| B200 SXM | 4 | 721.73 / 723.93 | +0.31% | 100% | 132.34 / 143.07 | 6.89 / 6.34 | 1889.26 / 1758.38 |
| B200 SXM | 8 | 766.19 / 762.04 | −0.54% | 100% | 226.01 / 252.16 | 7.26 / 6.77 | 2076.80 / 1977.75 |
| GB200 | 1 | 688.97 / 686.21 | −0.40% | >99.99% | 45.28 / 53.63 | 5.89 / 6.11 | 1546.99 / 1610.99 |
| GB200 | 4 | 728.67 / 719.15 | −1.31% | >99.99% | 124.35 / 122.71 | 6.39 / 6.98 | 1754.99 / 1903.72 |
| GB200 | 8 | 782.88 / 770.57 | −1.57% | >99.99% | 212.77 / 217.74 | 6.84 / 6.98 | 1958.17 / 1996.54 |

All six cases passed the 90% coverage and 10% aggregate active-forward
power error criteria across the NVML energy-attribution bounds. At
captured concurrency 4, Replay reached eight in-flight requests on
GB200, where mean request latency was 8.5% high. On B200 SXM, peak
in-flight concurrency matched the capture at all three loads. The
aggregate includes 31 mixed prefill/decode steps on B200 SXM and 62 on
GB200. NVML sampling could not isolate their energy tightly enough to
evaluate the separate 10% mixed-step power criterion.
