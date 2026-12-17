# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Doctor checks with synthetic fixtures and no network, native module or GPU."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import doctor

sys.path.pop(0)


class DoctorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.patch(mock.patch.dict(os.environ, {}, clear=True))

    def patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_fixture_counts_use_override_and_check_hashes(self):
        manifest = self.root / "manifest.json"
        payload = b"{}"
        entry = {"name": "a.json", "bytes": 2, "sha256": doctor.fixtures.digest(payload)}
        manifest.write_text(json.dumps({"files": [entry]}))
        self.patch(mock.patch.object(doctor.fixtures, "MANIFEST", manifest))
        os.environ["AICONFIGURATOR_MODEL_CONFIGS_PATH"] = str(self.root)
        result = doctor.fixture_check(False)
        self.assertEqual(result.status, "warn")
        self.assertEqual(result.counts, {"total": 1, "missing": 1, "invalid": 0})
        self.assertEqual(doctor.fixture_check(True).status, "fail")
        path = self.root / "a.json"
        path.write_bytes(b"[]")
        invalid = doctor.fixture_check(False)
        self.assertEqual(invalid.status, "fail")
        self.assertEqual(invalid.counts["invalid"], 1)
        self.assertEqual(path.read_bytes(), b"[]")
        path.write_bytes(payload)
        self.assertEqual(doctor.fixture_check(True).status, "pass")

    def test_bad_manifest_is_not_an_empty_success(self):
        manifest = self.root / "manifest.json"
        self.patch(mock.patch.object(doctor.fixtures, "MANIFEST", manifest))
        for text in ("", '{"files": []}', '{"files": [{"name":"../outside.json"}]}'):
            manifest.write_text(text)
            self.assertEqual(doctor.fixture_check(False).status, "fail")

    def test_systems_require_tables_and_matching_composition_marker(self):
        pin = self.root / "pin.json"
        pin.write_text(json.dumps({"repo_id": "owner/data", "revision": "a" * 40}))
        self.patch(mock.patch.object(doctor, "PIN", pin))
        self.assertEqual(doctor.systems_check(False).status, "warn")
        self.assertEqual(doctor.systems_check(True).status, "fail")
        os.environ["AICONFIGURATOR_SYSTEMS_PATH"] = str(self.root)
        self.assertEqual(doctor.systems_check(False).status, "fail")
        (self.root / "data").mkdir()
        (self.root / "data" / "op.parquet").touch()
        self.assertEqual(doctor.systems_check(False).status, "warn")
        marker = self.root / ".aisim-default-systems.json"
        marker.write_text("[]")
        self.assertEqual(doctor.systems_check(False).status, "fail")
        for repo, sha in (("other/data", "a"), ("owner/data", "b")):
            marker.write_text(json.dumps({"source": "hf", "repo": repo, "revision": sha * 40}))
            self.assertEqual(doctor.systems_check(True).status, "fail")
        marker.write_text(json.dumps({"source": "hf", "repo": "owner/data", "revision": "a" * 40}))
        self.assertEqual(doctor.systems_check(True).status, "pass")
        os.environ["AISIM_OP_LATENCY_LOCAL"] = "custom"
        self.assertEqual(doctor.systems_check(True).status, "fail")

    def test_native_probe_catches_foreign_installation(self):
        for package, module in (("aisim", "_runtime"), ("aisim_core", "_native")):
            root = self.root / package
            root.mkdir()
            (root / "__init__.py").touch()
            (root / f"{module}.py").touch()
        os.environ["PYTHONPATH"] = str(self.root)
        self.assertIn("different installation", doctor.native_check().detail)
        with mock.patch.object(doctor, "SOURCE", self.root):
            self.assertIn("compiled extension", doctor.native_check().detail)
        self.assertFalse(list(self.root.rglob("__pycache__")))

    def test_pytest_compatibility(self):
        for version, expected in (("9.0.2", "fail"), ("9.0.3", "pass"), ("9.1.1", "pass"), ("9.2.0", "fail")):
            with mock.patch.object(doctor, "version", return_value=version):
                self.assertEqual(doctor.pytest_check().status, expected)

    def test_probe_failures_do_not_leak_subprocess_output(self):
        with mock.patch.object(doctor.subprocess, "run", side_effect=OSError("sensitive path")):
            for probe in (doctor.tool("cargo", "check installation"), doctor.native_check()):
                self.assertEqual(probe.status, "fail")
                self.assertNotIn("sensitive", probe.detail)

    def test_json_exit_and_flags(self):
        for status, code in (("pass", 0), ("warn", 0), ("fail", 1)):
            result = doctor.Check("fixtures", status, "detail", counts={"missing": 1})
            with (
                mock.patch.object(doctor, "checks", return_value=[result]) as checks,
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(doctor.main(["--json", "--require-systems", "--require-fixtures"]), code)
            checks.assert_called_once_with(True, True)
            report = json.loads(out.getvalue())
            self.assertEqual(report["ok"], code == 0)
            self.assertEqual(report["checks"][0]["counts"], {"missing": 1})


if __name__ == "__main__":
    unittest.main()
