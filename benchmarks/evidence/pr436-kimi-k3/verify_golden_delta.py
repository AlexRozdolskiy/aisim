# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproduce PR #436's committed golden delta without rewriting fixtures.

Run from the repository root with the matching optimized wheel installed.
All predictions use Rust; Python only selects builders and compares results.
"""

import ast
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[3]
PARITY = ROOT / "crates/core/parity_tests/perfmodel"
sys.path.insert(0, str(PARITY))

import pin_goldens as pins

import aisim._runtime as native
import aisim_core
import aisim_core.sdk.models.kimi_k3 as kimi
from aisim_core.sdk import rust_engine_step

PARENT = "08f2e7372b8ef40e62259abdd102f87cc095260f"
PINNED = "4474707fd84e5ff09d7025c5e93bb6c564fb60a1"
MAIN = "93105851352b5801bc9b542b7c0592fd977fa62d"
GOLDEN = "crates/core/parity_tests/perfmodel/goldens/engine_step.json"
MODEL = "python/aisim/src/aisim_core/sdk/models/kimi_k3.py"
DATA = "python/aisim/src/aisim_core/systems"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def exact(actual, expected):
    assert actual.keys() == expected.keys(), (actual, expected)
    if "values" not in actual:
        assert actual == expected, (actual, expected)
        return
    assert actual["values"].keys() == expected["values"].keys()
    for metric, value in expected["values"].items():
        assert math.isclose(actual["values"][metric], value, rel_tol=1e-12, abs_tol=1e-9), (
            metric,
            actual,
            expected,
        )


def main():
    parent_fixture = json.loads(git("show", f"{PARENT}:{GOLDEN}"))
    pinned_fixture = json.loads(git("show", f"{PINNED}:{GOLDEN}"))
    before = parent_fixture["cases"]
    after = pinned_fixture["cases"]
    assert json.loads((ROOT / GOLDEN).read_text())["cases"] == after
    # There is no profile-table change in the golden-only commit. Any residual
    # between the parent fixture and its live builder predates that commit.
    assert git("rev-parse", f"{PARENT}:{DATA}") == git("rev-parse", f"{PINNED}:{DATA}")
    assert git("rev-parse", f"{MAIN}:{DATA}") == git("rev-parse", f"{PINNED}:{DATA}")
    cls = next(node for node in ast.parse(git("show", f"{MAIN}:{MODEL}")).body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_ffn_ops")
    namespace = dict(vars(kimi))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), MODEL, "exec"), namespace)
    main_builder = namespace["_ffn_ops"]
    original = kimi.KimiK3Model._ffn_ops

    def restored_builder(self, *args, **kwargs):
        operations = original(self, *args, **kwargs)
        for index, operation in enumerate(operations):
            if operation._name.endswith("_moe_pre_dispatch"):
                spec = json.loads(operation._spec_json())
                assert spec["MoeDispatch"]["attn_ar_modeled"]
                spec["MoeDispatch"]["attn_ar_modeled"] = False
                operations[index] = aisim_core.op_from_spec_json(json.dumps(spec))
        return operations

    def record(builder, case, surface):
        kimi.KimiK3Model._ffn_ops = builder
        rust_engine_step._engine_handle_cache_clear()
        return pins._engine_step_record(case, surface)

    rows = []
    errors = []
    try:
        for (case_id, surface), case in sorted(pins._engine_step_population().items()):
            if not case_id.startswith("kimi-k3-"):
                continue
            baseline = record(main_builder, case, surface)
            restored = record(restored_builder, case, surface)
            exact(restored, baseline)
            candidate = record(original, case, surface)
            exact(candidate, after[case_id][surface])
            frozen = before[case_id][surface]
            if "values" not in baseline:
                exact(baseline, frozen)
                errors.append({"case": case_id, "surface": surface, "unchanged": baseline})
                continue
            for metric, old in frozen["values"].items():
                new = candidate["values"][metric]
                live = baseline["values"][metric]
                assert abs(live - old) <= max(abs(old) * pins.engine_parity.PARITY_RTOL, 1e-9)
                if old != new:
                    rows.append(
                        {
                            "case": case_id,
                            "surface": surface,
                            "metric": metric,
                            "before_pin_source": parent_fixture["post_freeze_pins"][f"{case_id}::{surface}"][
                                "git_head"
                            ],
                            "after_pin_source": pinned_fixture["post_freeze_pins"][f"{case_id}::{surface}"]["git_head"],
                            "before_ms": old,
                            "after_ms": new,
                            "delta_ms": new - old,
                            "delta_percent": 100 * (new - old) / old,
                            "live_with_proxy_ms": live,
                            "proxy_removal_delta_ms": new - live,
                            "preexisting_frozen_drift_ms": live - old,
                        }
                    )
    finally:
        kimi.KimiK3Model._ffn_ops = original
        rust_engine_step._engine_handle_cache_clear()
    assert len(rows) == 24 and len(errors) == 2
    percentages = [row["delta_percent"] for row in rows]
    print(
        json.dumps(
            {
                "kind": "predicted latency regression attribution; no silicon measurement",
                "parent": PARENT,
                "pinned": PINNED,
                "baseline_builder": MAIN,
                "native_build_source": PARENT,
                "native_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                "native_profile": "release, opt-level=3, thin LTO, codegen-units=1, extension-module+jemalloc",
                "systems_tree": git("rev-parse", f"{PARENT}:{DATA}"),
                "case_count": len(after),
                "changed_values": len(rows),
                "delta_percent_range": [min(percentages), max(percentages)],
                "decomposition": "after-before = proxy_removal_delta + preexisting_frozen_drift; identical tables",
                "rows": rows,
                "unchanged_errors": errors,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
