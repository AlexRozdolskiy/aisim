#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Save specific prediction improvements and check them against future predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from . import compare_predictions as comparison
else:
    import compare_predictions as comparison

SCHEMA = "aisim-dev-regression/v1"
FIELDS = {"schema_version", "truth", "baseline", "reference", "min_improvement_pp", "tolerance_pp"}


def _limits(min_improvement_pp: float, tolerance_pp: float) -> None:
    comparison._number(min_improvement_pp, "min_improvement_pp")
    comparison._number(tolerance_pp, "tolerance_pp")
    if min_improvement_pp == 0:
        raise ValueError("min_improvement_pp must be positive")


def _subset(document: dict, selected: set[tuple[str, str]]) -> dict:
    index = {(row["case_id"], row["metric"]): row for row in document["rows"]}
    missing = selected - index.keys()
    if missing:
        raise ValueError(f"missing predictions for {sorted(missing)}")
    return {"source": document["source"], "rows": [index[key] for key in sorted(selected)]}


def generate(truth: dict, baseline: dict, candidate: dict, *, min_improvement_pp: float, tolerance_pp: float) -> dict:
    """Select qualifying improvements without turning independent observations into fixtures."""
    _limits(min_improvement_pp, tolerance_pp)
    report = comparison.compare(truth, baseline, candidate)
    selected = {
        (row["case_id"], row["metric"])
        for row in report["rows"]
        if row["split"] != "held_out" and -row["delta_abs_error_pp"] >= min_improvement_pp
    }
    if not selected:
        raise ValueError("no calibration or diagnostic cases meet the minimum improvement")
    return {
        "schema_version": SCHEMA,
        "min_improvement_pp": min_improvement_pp,
        "tolerance_pp": tolerance_pp,
        "truth": _subset(truth, selected),
        "baseline": _subset(baseline, selected),
        "reference": _subset(candidate, selected),
    }


def check(fixture: dict, predictions: dict, *, allow_extra: bool = False) -> dict:
    """Recheck fixture eligibility, then compare future accuracy against the approved reference."""
    if not isinstance(fixture, dict) or set(fixture) != FIELDS or fixture["schema_version"] != SCHEMA:
        raise ValueError(f"expected {SCHEMA} with fields {sorted(FIELDS)}")
    threshold = fixture["min_improvement_pp"]
    tolerance = fixture["tolerance_pp"]
    _limits(threshold, tolerance)
    truth = fixture["truth"]
    reference = fixture["reference"]
    original = comparison.compare(truth, fixture["baseline"], reference)
    for row in original["rows"]:
        if row["split"] == "held_out" or -row["delta_abs_error_pp"] < threshold:
            raise ValueError(f"ineligible fixture row {row['case_id']!r} for {row['metric']!r}")

    # Validate all rows first. Filtering an ambiguous prediction file could mask duplicates.
    if allow_extra:
        comparison._index(predictions, "predictions")
        keys = {(row["case_id"], row["metric"]) for row in original["rows"]}
        chosen = _subset(predictions, keys)
    else:
        chosen = predictions
    result = comparison.compare(truth, reference, chosen, max_regression_pp=tolerance)
    result["ignored_prediction_count"] = len(predictions["rows"]) - len(chosen["rows"])
    return result


def _generate(args: argparse.Namespace) -> int:
    truth = comparison.load_input(args.truth, truth=True)
    fixture = generate(
        truth,
        comparison.load_input(args.baseline),
        comparison.load_input(args.candidate),
        min_improvement_pp=args.min_improvement_pp,
        tolerance_pp=args.tolerance_pp,
    )
    text = json.dumps(fixture, indent=2, sort_keys=True, allow_nan=False)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text + "\n")
    count = len(fixture["truth"]["rows"])
    excluded = sum(row["split"] == "held_out" for row in truth["rows"])
    print(f"Saved {count} cases to {args.output}. Excluded {excluded} held-out rows.")
    return 0


def _check(args: argparse.Namespace) -> int:
    fixture = json.loads(args.cases.read_text(encoding="utf-8"), object_pairs_hook=comparison._unique_keys)
    report = check(fixture, comparison.load_input(args.predictions), allow_extra=args.allow_extra)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(
            f"Comparing the saved reference with future predictions. Ignored {report['ignored_prediction_count']} rows."
        )
        comparison._print_report(report)
    return int(report["threshold_exceeded"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    save = commands.add_parser("generate", help="save improved calibration and diagnostic rows", allow_abbrev=False)
    save.set_defaults(run=_generate)
    for name in ("truth", "baseline", "candidate"):
        save.add_argument(f"--{name}", required=True, type=Path, help=f"{name} comparison JSON")
    save.add_argument("--output", type=Path, required=True, help="new regression fixture file")
    save.add_argument(
        "--min-improvement-pp", required=True, type=float, help="minimum improvement in percentage points"
    )
    save.add_argument("--tolerance-pp", required=True, type=float, help="maximum future loss in percentage points")
    verify = commands.add_parser("check", help="check a future prediction file", allow_abbrev=False)
    verify.set_defaults(run=_check)
    verify.add_argument("--cases", required=True, type=Path, help="saved regression fixture")
    verify.add_argument("--predictions", required=True, type=Path, help="future predictions in comparison JSON format")
    verify.add_argument("--allow-extra", action="store_true", help="permit predictions outside the selected case set")
    verify.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
