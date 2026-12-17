<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Compare small diagnostic evaluations

Use [export_diagnostics.py](export_diagnostics.py) when two `aisim-eval/v1` records
contain predictions for the **same measured cases**. This is useful for a change
such as a Qwen3.8 decode correction. Include a short-context control and a
long-context case on each side of the proposed boundary. Keep the same
request counts, graph sizes, runtime and cache policy across model revisions.

## What the exporter accepts

- Complete diagnostic records, each with a true `diagnostic` assumption,
  a single `metric` assumption such as `decode_step_ms`, and every prediction
  in `results.worst_n`. With the current schema this limits the input to ten cases.
  For larger studies use the [full per-case exports](compare_predictions.md).
- Identical truth identities, including the configuration IDs and artifact
  digests. Each record must have its original hash-based filename and its
  truth table at the recorded relative path. Use trusted, locally validated data.
- One explicit unit shared by both records. The exporter copies this label
  without conversion. Check it against the collection protocol first.

From a [development environment](../../DEVELOPMENT.md), set `OLD` and `NEW` to
the local evaluation record paths. Choose a new directory for each export.

```bash
python scripts/dev/export_diagnostics.py --baseline "$OLD" --candidate "$NEW" --unit ms --out comparison
python scripts/dev/compare_predictions.py --truth comparison/truth.json \
  --baseline comparison/baseline.json --candidate comparison/candidate.json
```

Each output row has a stable case ID and a workload ID based on the truth table
digest. The exporter reads the exact bytes it hashed, recomputes the stored
error statistics and checks coverage. The three JSON files retain the original
record or table hashes. They omit the raw input descriptions. Treat labels as
potentially sensitive when sharing a report.

## Try the workflow offline

```bash
python -m pytest -q scripts/dev/test_export_diagnostics.py
```

The end-to-end test builds two synthetic cases at 10 ms. A candidate changes
one prediction from 8 to 9.5 ms and leaves the control at 10 ms. The first
case improves by 15 percentage points. A [regression fixture](regression_cases.md)
with a five-point selection threshold keeps that case alone. A future result
of 8 ms exceeds the example's one-point tolerance.

The conversion checks recorded arithmetic. It does not execute either model,
verify that the inputs were independently collected or promote the evaluation
tier. Use fresh held-out measurements for an independent accuracy claim.
