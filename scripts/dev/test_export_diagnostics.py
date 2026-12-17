# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the comparison handoff with generated data and no GPU or network."""

from pathlib import Path

import pytest

from aisim_core.data.eval import EvalRecord, PredictionIdentity, compute_results, write_truth_table
from scripts.dev.compare_predictions import compare
from scripts.dev.export_diagnostics import export, main
from scripts.dev.regression_cases import check, generate


def record(root: Path, name: str, values: list[float], *, diagnostic=True, metric="decode_step_ms"):
    root.mkdir()
    rows = [(f"case-{i}", {"requests": i + 1}, 10.0) for i in range(len(values))]
    table = write_truth_table(root / "truth.parquet", rows)
    prediction = PredictionIdentity.build("synthetic", {}, "f" * 64, code_version=name)
    case = EvalRecord.model_validate(
        {
            "schema_version": "aisim-eval/v1",
            "tier": "submitted",
            "assumptions": [
                {"kind": "truth", "name": "diagnostic", "value": diagnostic, "status": "verified"},
                {"kind": "truth", "name": "metric", "value": metric, "status": "verified"},
            ],
            "truth": {
                "layer": "fpm",
                "configuration_ids": ["synthetic"],
                "truth_table_artifact_id": table.artifact_id,
                "artifacts": [table],
                "identity": dict(
                    hardware="b200_sxm",
                    framework="sglang",
                    framework_version="synthetic",
                    model="example/model",
                    operation_family=None,
                    effective_settings={},
                    unresolved_identity=None,
                ),
            },
            "prediction": prediction,
            "producer": {"kind": "ci", "name": "test", "evaluator_revision": "synthetic"},
            "created_at": "2026-01-01T00:00:00Z",
            "simulation_cost": {},
            "results": compute_results([(key, t, v) for (key, _, t), v in zip(rows, values, strict=True)]),
        }
    )
    path = root / f"{case.record_id}.json"
    path.write_text(case.model_dump_json(by_alias=True), encoding="utf-8")
    return path


def test_preserve_the_improved_case(tmp_path):
    a = record(tmp_path / "old", "old", [8.0, 10.0])
    b = record(tmp_path / "new", "new", [9.5, 10.0])
    inputs = export(a, b, "ms")
    assert [row["delta_abs_error_pp"] for row in compare(**inputs)["rows"]] == [-15.0, 0.0]
    fix = generate(**inputs, min_improvement_pp=5.0, tolerance_pp=1.0)
    assert [row["case_id"] for row in fix["truth"]["rows"]] == ["case-0"]
    assert check(fix, inputs["baseline"], allow_extra=True)["threshold_exceeded"]
    assert not check(fix, inputs["candidate"], allow_extra=True)["threshold_exceeded"]
    out = tmp_path / "export"
    args = ["--baseline", str(a), "--candidate", str(b), "--unit", "ms", "--out", str(out)]
    main(args)
    assert {f.name for f in out.iterdir()} == {"baseline.json", "candidate.json", "truth.json"}
    with pytest.raises(SystemExit):
        main(args)


def test_reject_truncated_ranking(tmp_path):
    a = record(tmp_path / "old", "old", [9.0] * 11)
    with pytest.raises(ValueError, match="truncated"):
        export(a, a, "ms")


@pytest.mark.parametrize(
    ("kwargs", "reason"), [({"diagnostic": False}, "diagnostic"), ({"metric": "tokens"}, "metric")]
)
def test_require_matching_diagnostics(tmp_path, kwargs, reason):
    a = record(tmp_path / "a", "a", [8.0])
    b = record(tmp_path / "b", "b", [9.0], **kwargs)
    with pytest.raises(ValueError, match=reason):
        export(a, b, "ms")


def test_refuse_different_truth(tmp_path):
    a = record(tmp_path / "a", "a", [8.0])
    b = record(tmp_path / "b", "b", [9.0, 9.0])
    with pytest.raises(ValueError, match="same configuration"):
        export(a, b, "ms")


def test_recheck_truth_bytes_and_score(tmp_path):
    a = record(tmp_path / "a", "a", [8.0])
    case = EvalRecord.model_validate_json(a.read_bytes())
    case.results.mape_pct = 0.0
    edited = a.parent / f"{case.record_id}.json"
    edited.write_text(case.model_dump_json(by_alias=True), encoding="utf-8")
    with pytest.raises(ValueError, match="mape_pct"):
        export(a, edited, "ms")
    (a.parent / "truth.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        export(a, a, "ms")
