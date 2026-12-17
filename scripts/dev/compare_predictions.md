<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Compare prediction accuracy before and after a change

Use [compare_predictions.py](compare_predictions.py) with a fixed set of measurements and
predictions exported from two revisions. The script needs Python 3.11+ with the standard library.
It runs offline on CPU and reads three local JSON files. It does not build a predictor, choose
measurements, refresh goldens or publish evidence.

## Example

Use these **synthetic** files to see how a prediction can cross the measured value and get worse.

`truth.json`

```json
{
  "source": "synthetic observations",
  "rows": [
    {"case_id": "a", "workload_id": "train", "metric": "decode_step", "unit": "ms", "split": "calibration", "value": 100},
    {"case_id": "b", "workload_id": "blind", "metric": "decode_step", "unit": "ms", "split": "held_out", "value": 50}
  ]
}
```

`before.json`

```json
{
  "source": "synthetic baseline",
  "rows": [
    {"case_id": "a", "workload_id": "train", "metric": "decode_step", "unit": "ms", "value": 50},
    {"case_id": "b", "workload_id": "blind", "metric": "decode_step", "unit": "ms", "value": 55}
  ]
}
```

`after.json`

```json
{
  "source": "synthetic candidate",
  "rows": [
    {"case_id": "b", "workload_id": "blind", "metric": "decode_step", "unit": "ms", "value": 44},
    {"case_id": "a", "workload_id": "train", "metric": "decode_step", "unit": "ms", "value": 100}
  ]
}
```

Run from the repository root.

```bash
python scripts/dev/compare_predictions.py --truth truth.json --baseline before.json --candidate after.json
python scripts/dev/compare_predictions.py --truth truth.json --baseline before.json --candidate after.json \
  --max-regression-pp 1 --json
```

The first command reports both cases and exits 0. The second prints JSON and exits 1. On case
`b`, the signed relative error goes from +10% to −12%. The absolute error increases by 2 percentage
points, exceeding the limit of 1. The 50-point improvement on case `a` cannot hide that regression.

## Build a comparable set

- Record an immutable evidence reference in the truth `source` and the code revision and data pins
  in each prediction `source`. Keep [measurement provenance](../../docs/perf-model/collector/README.md#benchmark-guidelines)
  with the source. Verify the references yourself. The script checks labels and numbers only.
- Choose a stable `workload_id` for each complete scenario. Include effective deployment settings,
  workload and seed, warmup, cache policy, rank handling and timing boundaries in its identity.
  A digest of these inputs works well. Use one ID across all metrics from that scenario and across
  revisions. Never include a prediction value in the ID.
- Use a unique `(case_id, metric)` pair per row. A case always refers to one workload. Include the
  statistic and aggregation in the metric identity when relevant. Units must match exactly.
  Input order is irrelevant. Duplicate keys, extra fields and coverage mismatches fail the comparison.
- Declare a `split` on every truth row only. Use `calibration` for fitting, `diagnostic` for examples
  inspected during development and `held_out` for independent validation. The same workload cannot
  appear in multiple splits. Only populated splits are shown. Separate IDs cannot prove independence,
  so check that a held-out group was never used to select the change.
- Supply finite numeric values, positive for measurements and nonnegative for predictions.
  Missing observations must remain missing. Investigate incomplete coverage before comparison.
  If a subset is justified, document every exclusion and apply it consistently to all three files.
  This local comparison format is separate from the [AISim evaluation record](../../python/aisim/src/aisim_core/data/eval.py).

## Interpret the report

Signed relative error is `100 × (prediction − truth) / truth`. The script rounds it to nine decimal
places. Per-row `delta_abs_error_pp` is the candidate absolute relative error minus the baseline
absolute relative error, rounded to nine decimal places. A positive value marks a regression.
The summary reports the mean absolute percentage error (MAPE) for each split, metric and unit.
Every row carries equal weight within a group.

`--json` preserves the source labels, matched inputs, signed errors, deltas, grouped summaries,
regression count, threshold and decision. The threshold applies per row across **all** splits.
Choose a tolerance before inspecting results. Keep reports local until reviewed for disclosure.

| Exit | Meaning |
| --- | --- |
| 0 | Valid comparison. No threshold supplied, or every increase is at or below the limit. |
| 1 | At least one increase strictly exceeds `--max-regression-pp`. The report is still emitted. |
| 2 | Invalid arguments or input. Read the error on stderr. |

Run the offline tests with `python -m unittest discover -s scripts/dev -p test_compare_predictions.py`.
