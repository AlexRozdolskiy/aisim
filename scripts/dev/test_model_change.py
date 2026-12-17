# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test model discovery and diff selection in small isolated trees."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_change as mc

sys.path.pop(0)


class ModelChangeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.write(
            f"{mc.SDK}/common.py", 'ARCHITECTURE_TO_MODEL_FAMILY = {"Qwen4ExpForConditionalGeneration": "QWEN4EXP"}'
        )
        self.model = f"{mc.MODELS}/qwen4_exp.py"
        self.write(
            self.model, '"""Qwen3.8-Flash-Next"""\n@register_model("QWEN4EXP")\nclass Qwen: pass\nraise RuntimeError'
        )
        self.backend = f"{mc.MODELS}/qwen4_exp_sglang.py"
        self.write(self.backend)
        self.rust = f"{mc.RUST}/operators/qwen38.rs"
        self.write(self.rust)
        self.sdk_test = f"{mc.UNITS}/models/test_qwen4_exp_sglang.py"
        self.write(self.sdk_test)
        for path in mc.PARITY:
            self.write(path)

    def write(self, name, text=""):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_static_alias_family_and_architecture_lookup(self):
        for query in ("org/Qwen3.8-Flash-Next", "QWEN4EXP", "Qwen4ExpForConditionalGeneration"):
            result = mc.locate(self.root, query, "sglang")
            self.assertEqual(result["sdk_models"], [self.model, self.backend])
            self.assertEqual(result["architectures"], ["Qwen4ExpForConditionalGeneration"])
            self.assertIn(self.sdk_test, result["sdk_tests"])
        self.assertIn(self.rust, mc.locate(self.root, "Qwen3.8-Flash-Next", "")["rust_candidates"])
        self.assertFalse(mc.locate(self.root, "missing", "sglang")["ok"])
        self.assertNotIn(self.backend, mc.locate(self.root, "QWEN4EXP", "vllm")["sdk_models"])

    def test_model_timing_and_bindings_choose_parity_and_sdk_once(self):
        plan = mc.test_plan(self.root, [self.model, self.rust, mc.BINDINGS, self.sdk_test])
        self.assertTrue(plan["ok"])
        self.assertEqual([c[0] for c in plan["commands"]], ["cargo", "cargo", "python"])
        self.assertIn("embed-python", plan["commands"][1])
        tests = plan["commands"][-1]
        self.assertEqual(tests.count(self.sdk_test), 1)
        self.assertTrue(set(mc.PARITY) <= set(tests))

    def test_docs_and_memory_routing(self):
        self.write("scripts/ci/check_documentation_links.py")
        self.write("docs/report.md")
        docs = mc.test_plan(self.root, ["docs/report.md"])
        self.assertEqual(docs["commands"], [["python", "scripts/ci/check_documentation_links.py", "docs/report.md"]])
        budget = f"{mc.UNITS}/test_kv_cache_budget_semantics.py"
        self.write(budget)
        plan = mc.test_plan(self.root, [self.backend, f"{mc.SDK}/memory/kv_cache.py"])
        self.assertTrue(plan["ok"])
        self.assertIn(budget, plan["commands"][0])

    def test_missing_files_and_unknown_paths_block_execution(self):
        paths = [self.model, "misc.sh", "docs/a;command.md"]
        (self.root / mc.PARITY[0]).unlink()
        with (
            mock.patch.object(mc, "ROOT", self.root),
            mock.patch.object(mc, "changed", return_value=("abc", paths)),
            mock.patch.object(mc, "execute") as run,
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(mc.main(["test", "--changed", "--json", "--run"]), 1)
        self.assertEqual(json.loads(out.getvalue())["execution"], "blocked")
        run.assert_not_called()
        plan = mc.test_plan(self.root, paths)
        self.assertEqual(plan["missing_or_unsafe"], [mc.PARITY[0]])
        self.assertEqual(plan["unmapped"], paths[1:])
        self.assertFalse(mc.test_plan(self.root, [])["ok"])

    def test_preview_and_runner_propagate_failure(self):
        with (
            mock.patch.object(mc, "ROOT", self.root),
            mock.patch.object(mc, "changed", return_value=("abc", [self.rust])),
            mock.patch.object(mc.subprocess, "run", return_value=mock.Mock(returncode=1)) as run,
        ):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(mc.main(["test", "--changed", "--json"]), 0)
            self.assertEqual(json.loads(out.getvalue())["execution"], "preview")
            run.assert_not_called()
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(mc.main(["test", "--changed", "--json", "--run"]), 1)
            self.assertEqual(json.loads(out.getvalue())["execution"], "failed")
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][0], "cargo")

    def test_merge_base_includes_commits_dirty_index_worktree_and_untracked(self):
        def git(*args):
            return subprocess.check_output(
                ["git", "-c", "core.hooksPath=.git/disabled-hooks", *args], cwd=self.root, text=True
            ).strip()

        def commit(message):
            git(
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgSign=false",
                "commit",
                "-qm",
                message,
            )

        git("init", "-q", "-b", "base")
        git("add", ".")
        commit("base")
        base = git("rev-parse", "HEAD")
        git("checkout", "-qb", "upstream")
        self.write("upstream")
        git("add", "upstream")
        commit("unrelated")
        git("checkout", "-qb", "feature", base)
        self.write("committed")
        git("add", "committed")
        commit("feature")
        self.write("staged")
        git("add", "staged")
        self.write(self.model, "# dirty\n")
        self.write("new file")
        ancestor, paths = mc.changed(self.root, "upstream")
        self.assertEqual(ancestor, base)
        self.assertEqual(set(paths), {self.model, "committed", "staged", "new file"})
        with self.assertRaises(subprocess.CalledProcessError):
            mc.changed(self.root, "--bad-option")


if __name__ == "__main__":
    unittest.main()
