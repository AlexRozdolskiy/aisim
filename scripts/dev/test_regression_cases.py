# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test regression selection, reproducibility and strict checks on future rows."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.dev.regression_cases import check, generate


def inputs():
    def document(source, values):
        return {
            "source": source,
            "rows": [
                {"case_id": key, "workload_id": f"w-{key}", "metric": "decode_step", "unit": "ms", "value": value}
                for key, value in zip("abc", values, strict=True)
            ],
        }

    truth = document("synthetic", [100, 50, 10])
    for row, split in zip(truth["rows"], ("calibration", "diagnostic", "held_out"), strict=True):
        row["split"] = split
    # Absolute errors improve by 16, 10 and 20 pp respectively.
    return truth, document("old", [80, 44, 12]), document("reference", [104, 49, 10])


def fixture():
    return generate(*inputs(), min_improvement_pp=10, tolerance_pp=0.5)


class RegressionCaseTests(unittest.TestCase):
    def test_selection_preserves_provenance_and_excludes_held_out_even_when_best(self):
        docs = inputs()
        for doc in docs:
            doc["rows"].reverse()
        cases = generate(*docs, min_improvement_pp=10, tolerance_pp=0.5)
        self.assertEqual(cases, fixture())
        self.assertEqual([r["split"] for r in cases["truth"]["rows"]], ["calibration", "diagnostic"])
        for name, doc in zip(("truth", "baseline", "reference"), docs, strict=True):
            self.assertEqual(cases[name]["source"], doc["source"])
            self.assertEqual([r["case_id"] for r in cases[name]["rows"]], ["a", "b"])
        with self.assertRaisesRegex(ValueError, "no calibration or diagnostic"):
            generate(*docs, min_improvement_pp=17, tolerance_pp=0.5)

    def test_tolerance_is_for_loss_of_accuracy_not_distance_from_saved_prediction(self):
        cases = fixture()
        future = inputs()[2]
        future["rows"].pop()
        future["rows"][0]["value"] = 95.5  # Crosses the observation. Absolute error goes from 4% to 4.5%.
        report = check(cases, future)
        self.assertFalse(report["threshold_exceeded"])
        self.assertEqual(report["rows"][0]["delta_abs_error_pp"], 0.5)
        future["rows"][0]["value"] = 95.4
        self.assertTrue(check(cases, future)["threshold_exceeded"])

    def test_extra_rows_require_opt_in_and_missing_rows_always_fail(self):
        predictions = inputs()[2]
        with self.assertRaisesRegex(ValueError, "extra"):
            check(fixture(), predictions)
        self.assertEqual(check(fixture(), predictions, allow_extra=True)["ignored_prediction_count"], 1)
        predictions["rows"].pop(0)
        for extra in (False, True):
            with self.assertRaisesRegex(ValueError, "missing"):
                check(fixture(), predictions, allow_extra=extra)

    def test_extra_rows_cannot_hide_mixed_workloads_duplicate_keys_or_unit_changes(self):
        for field in ("workload_id", "unit"):
            docs = inputs()
            docs[2]["rows"][0][field] = "different"
            with self.assertRaisesRegex(ValueError, "mismatch"):
                generate(*docs, min_improvement_pp=10, tolerance_pp=0.5)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                check(fixture(), docs[2], allow_extra=True)
        predictions = inputs()[2]
        predictions["rows"].append(predictions["rows"][-1])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            check(fixture(), predictions, allow_extra=True)

    def test_reject_bad_thresholds_on_generation_and_recheck(self):
        for key in ("min_improvement_pp", "tolerance_pp"):
            for invalid in (-1, False, None, "1", float("nan"), float("inf")):
                limits = {"min_improvement_pp": 1, "tolerance_pp": 0, key: invalid}
                with self.assertRaises(ValueError):
                    generate(*inputs(), **limits)
                cases = fixture()
                cases[key] = invalid
                with self.assertRaises(ValueError):
                    check(cases, inputs()[2], allow_extra=True)
        with self.assertRaises(ValueError):
            generate(*inputs(), min_improvement_pp=0, tolerance_pp=0)

    def test_recheck_eligibility(self):
        cases = fixture()
        cases["truth"]["rows"][0]["split"] = "held_out"
        with self.assertRaisesRegex(ValueError, "ineligible"):
            check(cases, inputs()[2], allow_extra=True)
        cases = fixture()
        cases["reference"]["rows"][0]["value"] = 150
        with self.assertRaisesRegex(ValueError, "ineligible"):
            check(cases, inputs()[2], allow_extra=True)
        cases = fixture()
        cases["schema_version"] = "other"
        with self.assertRaises(ValueError):
            check(cases, inputs()[2], allow_extra=True)

    def test_cli_creates_once_and_never_updates_fixture_from_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = Path(__file__).with_name("regression_cases.py").resolve()

            def run(*args):
                return subprocess.run(
                    [sys.executable, "-B", script, *args], cwd=root, capture_output=True, text=True, check=False
                )

            write = ["generate", "--min-improvement-pp", "10", "--tolerance-pp", "0.5"]
            for name, doc in zip(("truth", "baseline", "candidate"), inputs(), strict=True):
                path = root / f"{name}.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                write.extend([f"--{name}", str(path)])
            cases = root / "cases.json"
            result = run(*write, "--output", cases)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Excluded 1 held-out", result.stdout)
            initial = cases.read_bytes()
            self.assertEqual(json.loads(initial), fixture())
            self.assertEqual(run(*write, "--output", cases).returncode, 2)
            self.assertEqual(run(*write, "--output", "truth.json").returncode, 2)
            self.assertEqual(json.loads((root / "truth.json").read_bytes()), inputs()[0])

            verify = ["check", "--cases", cases, "--predictions", "future.json", "--json"]
            predictions = inputs()[2]
            future = root / "future.json"
            future.write_text(json.dumps(predictions), encoding="utf-8")
            self.assertEqual(run(*verify).returncode, 2)
            self.assertEqual(run(*verify, "--allow-extra").returncode, 0)
            predictions["rows"].pop()
            predictions["rows"][0]["value"] = 75
            future.write_text(json.dumps(predictions), encoding="utf-8")
            result = run(*verify)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertTrue(json.loads(result.stdout)["threshold_exceeded"])
            self.assertEqual(cases.read_bytes(), initial)
