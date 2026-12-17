#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare two sets of predictions against the same measurements, offline."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SPLITS = ("calibration", "diagnostic", "held_out")
LABELS = ("case_id", "workload_id", "metric", "unit")
# Match the precision of aisim_core.data.eval.Results without importing the SDK.
ROUND_DIGITS = 9


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    obj = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError(f"duplicate JSON field {name!r}")
        obj[name] = value
    return obj


def _label(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip() and value.isprintable()


def _number(value: object, name: str) -> None:
    if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
        raise ValueError(f"{name} must be a finite nonnegative number")


def _index(document: dict, role: str) -> dict[tuple[str, str], dict]:
    if not isinstance(document, dict) or set(document) != {"source", "rows"} or not _label(document["source"]):
        raise ValueError(f"{role} needs a source label and rows")
    if not isinstance(document["rows"], list) or not document["rows"]:
        raise ValueError(f"{role} needs a nonempty list of rows")

    fields = {*LABELS, "value"}
    if role == "truth":
        fields.add("split")
    index = {}
    workloads = {}
    splits = {}
    for i, row in enumerate(document["rows"]):
        where = f"{role} row {i + 1}"
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError(f"{where} must contain exactly {sorted(fields)}")
        for field in LABELS:
            if not _label(row[field]):
                raise ValueError(
                    f"{where} needs a nonempty {field} without surrounding whitespace or control characters"
                )
        _number(row["value"], f"{where} value")
        case, work = row["case_id"], row["workload_id"]
        key = (case, row["metric"])
        if key in index:
            raise ValueError(f"{where} duplicates {key}")
        if workloads.setdefault(case, work) != work:
            raise ValueError(f"{where} changes workload_id within case {case!r}")
        if role == "truth":
            if row["value"] == 0:
                raise ValueError(f"{where} requires a positive truth value for relative error")
            if row["split"] not in SPLITS:
                raise ValueError(f"{where} split must be one of {SPLITS}")
            if splits.setdefault(work, row["split"]) != row["split"]:
                raise ValueError(f"{where} assigns workload {work!r} to multiple splits")
        index[key] = row
    return index


def load_input(path: Path, *, truth: bool = False) -> dict:
    """Read one comparison input. Reject ambiguous JSON before any matching."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        _index(document, "truth" if truth else "predictions")
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return document


def _error(predicted: float, truth: float, key: tuple[str, str]) -> float:
    error = (predicted - truth) / truth * 100.0
    if not math.isfinite(error):
        raise ValueError(f"non-finite relative error for {key}")
    return round(error, ROUND_DIGITS)


def _summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["metric"], row["unit"]].append(row)

    result = []
    for (split, metric, unit), group in sorted(groups.items()):
        before = statistics.mean(abs(r["baseline_rel_error_pct"]) for r in group)
        after = statistics.mean(abs(r["candidate_rel_error_pct"]) for r in group)
        result.append(
            {
                "split": split,
                "metric": metric,
                "unit": unit,
                "count": len(group),
                "baseline_mape_pct": round(before, ROUND_DIGITS),
                "candidate_mape_pct": round(after, ROUND_DIGITS),
                "delta_mape_pp": round(after - before, ROUND_DIGITS),
                "regression_count": sum(r["regressed"] for r in group),
            }
        )
    return result


def compare(truth: dict, baseline: dict, candidate: dict, *, max_regression_pp: float | None = None) -> dict:
    """Return a deterministic report for equally covered cases. Positive deltas are worse."""
    if max_regression_pp is not None:
        _number(max_regression_pp, "max_regression_pp")

    measured = _index(truth, "truth")
    old = _index(baseline, "baseline")
    new = _index(candidate, "candidate")
    for role, predictions in (("baseline", old), ("candidate", new)):
        if measured.keys() != predictions.keys():
            missing = sorted(measured.keys() - predictions.keys())
            extra = sorted(predictions.keys() - measured.keys())
            raise ValueError(f"{role} coverage mismatch, missing {missing}, extra {extra}")
        for key, ref in measured.items():
            for field in ("workload_id", "unit"):
                if predictions[key][field] != ref[field]:
                    raise ValueError(f"{role} {field} mismatch for {key}")

    rows = []
    for key, ref in sorted(measured.items()):
        value = ref["value"]
        before = _error(old[key]["value"], value, key)
        after = _error(new[key]["value"], value, key)
        delta = round(abs(after) - abs(before), ROUND_DIGITS)
        rows.append(
            {
                **{name: ref[name] for name in LABELS},
                "split": ref["split"],
                "truth": value,
                "baseline": old[key]["value"],
                "candidate": new[key]["value"],
                "baseline_rel_error_pct": before,
                "candidate_rel_error_pct": after,
                "delta_abs_error_pp": delta,
                "regressed": delta > 0,
            }
        )
    return {
        "sources": {"truth": truth["source"], "baseline": baseline["source"], "candidate": candidate["source"]},
        "rows": rows,
        "summary": _summary(rows),
        "regression_count": sum(r["regressed"] for r in rows),
        "max_regression_pp": max_regression_pp,
        "threshold_exceeded": max_regression_pp is not None
        and any(r["delta_abs_error_pp"] > max_regression_pp for r in rows),
    }


def _print_report(report: dict) -> None:
    for role, source in report["sources"].items():
        print(role, source)
    print("\nSplit  Metric  Unit  Count  Baseline MAPE  Candidate MAPE  Change (pp)  Regressions")
    for s in report["summary"]:
        print(
            f"{s['split']}  {s['metric']}  {s['unit']}  {s['count']}  "
            f"{s['baseline_mape_pct']:.4f}%  {s['candidate_mape_pct']:.4f}%  "
            f"{s['delta_mape_pp']:+.4f}  {s['regression_count']}"
        )
    print("\nSplit  Case  Metric  Unit  Truth  Baseline  Candidate  Change in absolute error (pp)")
    for r in report["rows"]:
        print(
            f"{r['split']}  {r['case_id']}  {r['metric']}  {r['unit']}  "
            f"{r['truth']}  {r['baseline']}  {r['candidate']}  {r['delta_abs_error_pp']:+.9g}"
        )
    threshold = report["max_regression_pp"]
    if threshold is None:
        print("\nReport only. No threshold was set.")
    else:
        status = "exceeded" if report["threshold_exceeded"] else "met"
        print(f"\nPer-row regression limit of {threshold:g} pp {status}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("truth", "baseline", "candidate"):
        parser.add_argument(
            f"--{name}", required=True, type=Path, help=f"{name} JSON file (see compare_predictions.md)"
        )
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument(
        "--max-regression-pp",
        type=float,
        help="exit 1 if any row's absolute relative error increases by more than this many percentage points",
    )
    args = parser.parse_args(argv)
    try:
        report = compare(
            load_input(args.truth, truth=True),
            load_input(args.baseline),
            load_input(args.candidate),
            max_regression_pp=args.max_regression_pp,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        _print_report(report)
    return int(report["threshold_exceeded"])


if __name__ == "__main__":
    raise SystemExit(main())
