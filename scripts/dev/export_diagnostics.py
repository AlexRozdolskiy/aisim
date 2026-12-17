# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export two small diagnostic eval records for offline prediction comparison.

The records must include every case in worst_n. Validate the truth bytes,
case identities and reported arithmetic without executing any predictor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa

from aisim_core.data.eval import (
    TRUTH_COLUMNS,
    TRUTH_SCHEMA_ID,
    EvalRecord,
    compute_results,
    is_diagnostic,
    load_record,
)
from aisim_core.data.hygiene import checked_path
from aisim_core.data.parquet import read_parquet

if __package__:
    from .compare_predictions import compare
else:
    from compare_predictions import compare


def _rows(record: EvalRecord, directory: Path) -> tuple[str, str, list[dict]]:
    if record.status != "complete" or not is_diagnostic(record):
        raise ValueError("expected a complete diagnostic evaluation")
    metrics = [a.value for a in record.assumptions if a.name == "metric"]
    if len(metrics) != 1 or not isinstance(metrics[0], str) or not metrics[0].strip():
        raise ValueError("expected one metric assumption")
    refs = [a for a in record.truth.artifacts if a.artifact_id == record.truth.truth_table_artifact_id]
    if len(refs) != 1 or refs[0].artifact_schema != TRUTH_SCHEMA_ID:
        raise ValueError("expected a unique evaluation truth table")
    ref = refs[0]
    blob = checked_path(directory, ref.path).read_bytes()
    if len(blob) != ref.bytes or hashlib.sha256(blob).hexdigest() != ref.sha256:
        raise ValueError("truth table failed the size or digest check")
    table = read_parquet(pa.BufferReader(blob), TRUTH_SCHEMA_ID)
    if tuple(table.column_names) != TRUTH_COLUMNS:
        raise ValueError("unexpected truth table columns")
    scores = record.results
    predicted = {v.case_id: v for v in scores.worst_n}
    n = table.num_rows
    if (
        not n
        or scores.exclusions
        or ref.rows not in (None, n)
        or not (scores.n_total == scores.n_scored == len(predicted) == len(scores.worst_n) == n)
    ):
        raise ValueError("need every prediction, cannot compare a truncated worst_n or partial coverage")
    cases = []
    rows = []
    seen = set()
    for item in table.to_pylist():
        key = item["case_id"]
        truth = item["truth_value"]
        if key in seen or key not in predicted or predicted[key].truth != truth:
            raise ValueError("case or truth mismatch")
        seen.add(key)
        value = predicted[key].predicted
        cases.append((key, truth, value))
        rows.append({"case_id": key, "workload_id": f"{ref.sha256}/{key}", "truth": truth, "predicted": value})
    recomputed = compute_results(cases)
    for field in ("n_scored", "mape_pct", "coverage", "residual_quantiles_pct", "worst_n"):
        if getattr(recomputed, field) != getattr(scores, field):
            raise ValueError(f"stored {field} is inconsistent with per-case values")
    return metrics[0], ref.sha256, rows


def export(baseline: Path, candidate: Path, unit: str) -> dict[str, dict]:
    before, after = load_record(baseline), load_record(candidate)
    if before.truth != after.truth:
        raise ValueError("both records must describe the same configuration and truth")
    metric, digest, left = _rows(before, baseline.parent)
    other_metric, _, right = _rows(after, candidate.parent)
    if metric != other_metric:
        raise ValueError("metric mismatch")
    result = {
        "truth": {"source": f"sha256:{digest}", "rows": []},
        "baseline": {"source": before.record_id, "rows": []},
        "candidate": {"source": after.record_id, "rows": []},
    }
    for old, new in zip(left, right, strict=True):
        labels = dict(case_id=old["case_id"], workload_id=old["workload_id"], metric=metric, unit=unit)
        result["truth"]["rows"].append(dict(**labels, value=old["truth"], split="diagnostic"))
        for name, values in (("baseline", old), ("candidate", new)):
            result[name]["rows"].append(dict(**labels, value=values["predicted"]))
    compare(**result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--unit", required=True, help="unit used by both records, with no conversion")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args(argv)
    try:
        files = export(args.baseline, args.candidate, args.unit)
        args.out.mkdir()
        for name, data in files.items():
            (args.out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
