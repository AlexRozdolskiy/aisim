<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KVCR quickstart validation with Dynamo 1.8.0

Validated on 2026-12-11, Linux x86-64, Python 3.12.11, CPU-only. This record
supersedes the [2026-11-04 record](kvcr-quickstart-20261104.md) for the current
example, which selects the `kvcr` router policy through `router.policy_config`.

## Environment and inputs

- Dynamo Python package and native runtime: source at
  `0a5d963b7a3269e06cce16e915635b9db7537472` (1.8.0 release branch).
- AISim: `0.15.0`, built from `0a87348f575a7751b7e79d99d3547c68c8a9f467`, the
  revision that Dynamo commit pins.
- Native runtime: `maturin build --release --features ais-forward-pass`, Rust 1.96.1.
  `uv pip check` passed for all 135 installed packages.
- Configuration: [dynamo-kvcr-predict.yaml](../../examples/cli/dynamo-kvcr-predict.yaml)
  with [dynamo-kvcr-router.yaml](../../examples/cli/dynamo-kvcr-router.yaml), unmodified.
- Trace: unmodified [Dynamo 1,000-request fixture](https://github.com/ai-dynamo/dynamo/blob/280df2a1e4166917a293f3c50d28e54b3ab348ab/lib/bench/testdata/mooncake_trace_1000.jsonl),
  Git blob `ebf55fdabc577f3f486e499b12c6050ce1dbf9f0`, 187,043 bytes.

## Commands

From a directory holding the downloaded trace and the two example files at
their repository paths:

```bash
aisim predict --stack dynamo --config examples/cli/dynamo-kvcr-predict.yaml \
  --output-dir kvcr-on
aisim predict --stack dynamo --config examples/cli/dynamo-kvcr-predict.yaml \
  --output-dir kvcr-off \
  --set engine.workers.aggregated.kv_cache.kvcr=null
```

The no-policy row removes the `policy_config` line from the example and keeps KVCR on.

## Results

All values are simulated and measured from `prediction.json`; each run has
1,000 TTFT samples.

| Case | Completed requests | Successful / partial pulls | Loaded blocks | Pulled bytes | Mean TTFT (ms) | Median TTFT (ms) | P90 TTFT (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| KVCR on, run 1 | 1,000 | 1 / 3 | 867 | 3,636,461,568 | 89,567.48 | 86,749.05 | 177,034.21 |
| KVCR on, run 2 | 1,000 | 1 / 3 | 867 | 3,636,461,568 | 89,567.48 | 86,749.05 | 177,034.21 |
| KVCR off | 1,000 | Not emitted | Not emitted | Not emitted | 89,459.40 | 82,759.58 | 178,758.03 |
| KVCR on, no `policy_config` | 1,000 | 0 / 0 | 0 | 0 | 89,459.40 | 82,759.58 | 178,758.03 |

Without the policy file the router sends no fetch hints, so the run matches the
KVCR-off run. A policy file that keeps `dynamo-default-cost-fn` and lists the
`kv_fetch` hint gave 0 / 2 pulls and 672 loaded blocks in the same environment.

These results establish that the example exercises peer reuse through the
Dynamo adapter. They do not establish GPU fidelity or a speedup. The KVCR-off
run uses the same policy file and matches the no-policy run, so the on/off TTFT
difference comes from enabling KVCR. That changes both the four pulls and the
`kvcr` policy's credit for blocks a worker could copy, and no run here separates
the two. The two workers are overloaded (mean TTFT near 90 s). The capacity,
bytes per token, and transfer settings are user-specified assumptions.
