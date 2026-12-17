# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the two-predictor comparison command."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.dev.compare_predictions import compare, load_input


def inputs():
    # Same metric and unit in each cohort so that pooling them would change the result.
    rows = [
        dict(case_id="a", workload_id="train", metric="decode_step", unit="ms"),
        dict(case_id="b", workload_id="blind", metric="decode_step", unit="ms"),
        dict(case_id="c", workload_id="probe", metric="decode_step", unit="ms"),
    ]

    def predictions(source, values):
        return {"source": source, "rows": [dict(r, value=v) for r, v in zip(rows, values, strict=True)]}

    truth = predictions("synthetic", [100, 50, 20])
    for row, split in zip(truth["rows"], ["calibration", "held_out", "diagnostic"], strict=True):
        row["split"] = split
    return truth, predictions("old", [50, 55, 22]), predictions("new", [100, 44, 18])


class CompareTests(unittest.TestCase):
    def test_signed_error_and_worsening_per_case_even_when_overall_error_improves(self):
        truth, old, new = inputs()
        new["rows"].reverse()
        report = compare(truth, old, new, max_regression_pp=1)
        self.assertEqual(report["sources"], {"truth": "synthetic", "baseline": "old", "candidate": "new"})
        self.assertEqual([r["delta_abs_error_pp"] for r in report["rows"]], [-50, 2, 0])
        self.assertEqual([r["regressed"] for r in report["rows"]], [False, True, False])
        blind = report["rows"][1]
        self.assertEqual((blind["baseline_rel_error_pct"], blind["candidate_rel_error_pct"]), (10, -12))
        self.assertEqual(report["regression_count"], 1)
        self.assertTrue(report["threshold_exceeded"])
        self.assertFalse(compare(truth, old, new, max_regression_pp=2)["threshold_exceeded"])

    def test_summary_keeps_splits_metrics_and_units_separate(self):
        docs = inputs()
        for doc in docs:
            row = doc["rows"][1]
            doc["rows"].extend(
                [
                    dict(row, metric="ttft", value=4),
                    dict(row, case_id="d", unit="us", value=10),
                    dict(row, case_id="e", value=8),
                ]
            )
        groups = {(s["split"], s["metric"], s["unit"]): s for s in compare(*docs)["summary"]}
        self.assertEqual(len(groups), 5)
        held = groups["held_out", "decode_step", "ms"]
        self.assertEqual(held["count"], 2)
        self.assertEqual((held["baseline_mape_pct"], held["candidate_mape_pct"], held["delta_mape_pp"]), (5, 6, 1))
        self.assertEqual(held["regression_count"], 1)
        self.assertEqual(groups["diagnostic", "decode_step", "ms"]["delta_mape_pp"], 0)

    def test_only_calibration_is_never_reported_as_held_out(self):
        docs = inputs()
        for doc in docs:
            doc["rows"] = doc["rows"][:1]
        docs[1]["rows"][0]["value"] = 0
        report = compare(*docs)
        self.assertEqual([s["split"] for s in report["summary"]], ["calibration"])
        self.assertEqual(report["rows"][0]["baseline_rel_error_pct"], -100)

    def test_fail_on_mismatched_unit_workload_or_coverage(self):
        for role in (1, 2):
            for field, replacement in (("unit", "us"), ("workload_id", "other"), ("metric", "ttft")):
                with self.subTest(role=role, field=field):
                    docs = inputs()
                    docs[role]["rows"][0][field] = replacement
                    with self.assertRaisesRegex(ValueError, "mismatch"):
                        compare(*docs)
            docs = inputs()
            docs[role]["rows"].pop()
            with self.assertRaisesRegex(ValueError, "missing"):
                compare(*docs)

    def test_reject_ambiguous_rows_and_split_leakage(self):
        for i in range(3):
            docs = inputs()
            rows = docs[i]["rows"]
            rows.append(dict(rows[0]))
            with self.assertRaisesRegex(ValueError, "duplicates"):
                compare(*docs)
        docs = inputs()
        rows = docs[0]["rows"]
        rows[0]["workload_id"] = rows[1]["workload_id"]
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            compare(*docs)
        rows[0].update(case_id="b", metric="ttft", workload_id="other")
        with self.assertRaisesRegex(ValueError, "within case"):
            compare(*docs)

    def test_inputs_must_be_explicit(self):
        for key, value in (("rows", []), ("source", ""), ("source", " x")):
            docs = inputs()
            docs[0][key] = value
            with self.assertRaises(ValueError):
                compare(*docs)
        for role, key, value in ((0, "split", "test"), (2, "split", "held_out"), (1, "unit", ""), (0, "case_id", None)):
            docs = inputs()
            docs[role]["rows"][0][key] = value
            with self.assertRaises(ValueError):
                compare(*docs)

    def test_nonfinite_or_negative_values_cannot_pass(self):
        for bad in [float("nan"), float("inf"), True, "50", None, -1, 10**400]:
            with self.subTest(bad=bad):
                docs = inputs()
                if bad is not None:  # None requests an informational report without a threshold.
                    with self.assertRaises(ValueError):
                        compare(*docs, max_regression_pp=bad)
                docs[2]["rows"][0]["value"] = bad
                with self.assertRaises(ValueError):
                    compare(*docs)
        docs = inputs()
        docs[0]["rows"][0]["value"] = 0
        with self.assertRaisesRegex(ValueError, "positive truth"):
            compare(*docs)
        docs[0]["rows"][0]["value"] = 1e-320
        with self.assertRaisesRegex(ValueError, "non-finite relative error"):
            compare(*docs)

    def test_duplicate_json_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ambiguous.json"
            path.write_text('{"source":"old","source":"new","rows":[]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                load_input(path)

    def test_cli_report_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            command = [sys.executable, str(Path(__file__).with_name("compare_predictions.py"))]
            docs = inputs()
            for name, doc in zip(("truth", "baseline", "candidate"), docs, strict=True):
                path = Path(folder) / f"{name}.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                command.extend([f"--{name}", str(path)])

            def run(*args):
                return subprocess.run([*command, *args], capture_output=True, text=True, check=False)

            human = run()
            self.assertEqual(human.returncode, 0, human.stderr)
            self.assertIn("held_out", human.stdout)
            self.assertIn("Report only", human.stdout)
            gated = run("--max-regression-pp", "1", "--json")
            self.assertEqual(gated.returncode, 1, gated.stderr)
            self.assertEqual(json.loads(gated.stdout), compare(*docs, max_regression_pp=1))
            self.assertEqual(run("--max-regression-pp", "2").returncode, 0)
            self.assertEqual(run("--max-regression-pp", "nan").returncode, 2)
            (Path(folder) / "candidate.json").write_text("null", encoding="utf-8")
            invalid = run("--json")
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("candidate.json", invalid.stderr)
            self.assertEqual(invalid.stdout, "")
