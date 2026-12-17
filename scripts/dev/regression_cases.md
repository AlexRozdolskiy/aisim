<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Protect a measured improvement with a regression case

Use [regression_cases.py](regression_cases.py) after [comparing predictions](compare_predictions.md).
It saves matched measurements and predictions for selected cases. Future checks score a fresh
prediction export against the same measurements. Both commands use only the Python standard library.

## Select and review cases

Choose the two limits independently. `--min-improvement-pp` must be positive and determines which
improvements are large enough to preserve. `--tolerance-pp` must be nonnegative and specifies how
much accuracy a future revision may lose on **any** selected row. Both use percentage points of
absolute relative error. Base the tolerance on measurement uncertainty or a reviewed accuracy
requirement. Record the rationale alongside the fixture.

Try the synthetic inputs in [the comparison example](compare_predictions.md#example).

```bash
python scripts/dev/regression_cases.py generate \
  --truth truth.json --baseline before.json --candidate after.json \
  --min-improvement-pp 1 --tolerance-pp 0.5 --output cases.json
```

The generator checks all three exports for matching coverage, workload identity and units. It
keeps calibration and diagnostic rows whose absolute relative error fell by at least the requested
amount. Held-out rows always stay out of the fixture, even if they improved. Keep the full comparison
for independent accuracy reporting. Selecting improvements alone cannot establish overall accuracy.

The example saves case `a`, which improved from 50% error to zero. The `aisim-dev-regression/v1`
file contains both limits and the selected rows in three comparison documents. `truth` holds the
measurements and split labels. `baseline` preserves the previous predictions. `reference` holds the
improved predictions. Each retains its source label. Review the selection, provenance and limits
before adopting a fixture. Keep it local until reviewed for disclosure.

## Check a future export

For a synthetic failure, save this example as `future.json`.

```json
{
  "source": "synthetic future",
  "rows": [
    {"case_id": "a", "workload_id": "train", "metric": "decode_step", "unit": "ms", "value": 101}
  ]
}
```

```bash
python scripts/dev/regression_cases.py check --cases cases.json --predictions future.json --json
```

Here the new absolute error is 1% and the reference error is zero. The increase of 1 percentage
point exceeds the 0.5-point tolerance. The command emits a report and exits 1. A prediction of
100.5 meets the limit exactly and exits 0. A prediction may cross the measured value without
regressing if its absolute error stays within the limit.

- The report compares the **saved reference** (`baseline` in the report) with **future predictions**
  (`candidate`). Omit `--json` for a table.
- By default the future export must cover exactly the saved rows. With `--allow-extra` a full export
  can include other valid rows. The report counts those rows in `ignored_prediction_count`.
  Missing cases, duplicate keys and changed workload or unit labels still fail.
- Invalid input, an empty selection or an existing output path exits 2. The checker rechecks
  eligibility from the saved values. It never writes to the fixture. To revise an approved case,
  generate a separate file and review the differences.
- Run the predictor separately at the revision under test. Record the inputs and revisions with
  the export. The script cannot authenticate provenance or run the predictor, and it does not
  modify AISim parity goldens.

Run `python -m unittest discover -s scripts/dev -p test_regression_cases.py` to test both commands.
