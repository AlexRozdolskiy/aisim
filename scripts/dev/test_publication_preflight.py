# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise local and public validation on synthetic dataset roots."""

import json
import shutil
from pathlib import Path

import publication_preflight as preflight
import pytest

from aisim_core.data.catalog import build_catalog
from aisim_core.data.hygiene import CandidatePolicy
from aisim_core.data.promote import register_manifests


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    register_manifests(root, [], preflight.DEFAULT_REPO)
    build_catalog(root)
    return root


def run(base: Path, candidate: Path, capsys) -> dict:
    exit_code = preflight.main(["--base", str(base), "--candidate", str(candidate)])
    report = json.loads(capsys.readouterr().out)
    assert exit_code == (0 if report["ok"] else 1)
    return report


def test_catalog_only_warns_even_if_checks_pass(base, tmp_path, capsys):
    candidate = shutil.copytree(base, tmp_path / "candidate")
    result = run(base, candidate, capsys)
    assert result["ok"]
    assert result["candidate"]["catalog_checked"]
    assert result["candidate"]["local_manifests"] == 0
    assert "zero-local-manifests" in result["candidate"]["warnings"]
    assert result["candidate"]["validator_fingerprint"] == result["base"]["validator_fingerprint"]


def test_invalid_audit_files_and_public_disclosure(base, tmp_path, capsys):
    candidate = shutil.copytree(base, tmp_path / "candidate")
    audit = candidate / "audit"
    audit.mkdir()
    (audit / "steps.py").write_text("raise AssertionError('never execute dataset code')\n")
    (candidate / "README.md").write_text("---\nslurm_job_id: synthetic-example\n---\n")
    result = run(base, candidate, capsys)
    assert not result["ok"]
    assert result["candidate"]["public_payload_files"] == result["base"]["public_payload_files"] + 1
    assert result["candidate"]["local_manifests"] == 0
    issues = {(f["source"], f["path"], f["code"]) for f in result["introduced"]}
    assert ("public", "README.md", "cluster-detail") in issues
    for code in ("path-root", "suffix", "orphan-file"):
        assert ("public", "audit/steps.py", code) in issues
    assert "synthetic-example" not in json.dumps(result)


def test_existing_findings_never_mask_new_ones(base, tmp_path, capsys):
    before = shutil.copytree(base, tmp_path / "before")
    candidate = shutil.copytree(base, tmp_path / "candidate")
    for root, name in [(before, "old"), (candidate, "new")]:
        (root / "inherited.md").write_text("test")
        (root / f"{name}.md").write_text("test")
    result = run(before, candidate, capsys)
    assert not result["ok"]
    assert {i["path"] for i in result["inherited"]} == {"inherited.md"}
    assert {i["path"] for i in result["introduced"]} == {"new.md"}
    assert {i["path"] for i in result["resolved"]} == {"old.md"}


def test_missing_catalog_is_distinct_from_zero_manifests(base, tmp_path, capsys):
    result = run(base, tmp_path, capsys)
    assert not result["ok"]
    assert not result["candidate"]["catalog_checked"]
    assert any(issue["code"] == "catalog-unchecked" for issue in result["introduced"])


@pytest.mark.parametrize("unsafe", ["symlink", "json-too-large"])
def test_stop_before_additional_readers(base, tmp_path, capsys, unsafe):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    path = candidate / "manifest.json"
    if unsafe == "symlink":
        path.symlink_to(base / "catalog/dataset.json")
    else:
        with path.open("wb") as stream:
            stream.truncate(CandidatePolicy().max_json_bytes + 1)
    result = run(base, candidate, capsys)
    assert not result["ok"]
    assert not result["comparison_complete"]
    assert result["resolved"] is None
    assert "incomplete-public-check" in result["candidate"]["warnings"]
    assert result["candidate"]["local_manifests"] is None
    assert any(f["code"] == unsafe for f in result["introduced"])


def test_fpm_bad_reference_reports_each_layer(base, tmp_path, capsys):
    candidate = shutil.copytree(base, tmp_path / "candidate")
    path = candidate / "catalog/dataset.json"
    catalog = json.loads(path.read_text())
    catalog["categories"]["fpm"] = {
        "root": "data/fpm",
        "layout": "category",
        "index": {
            "artifact_id": "index",
            "path": "catalog/fpm.json",
            "schema": "aisim-category-index/v1",
            "sha256": "0" * 64,
            "bytes": 10,
            "role": "index",
            "format": "json",
        },
    }
    path.write_text(json.dumps(catalog))
    result = run(base, candidate, capsys)
    assert not result["ok"]
    assert result["candidate"]["fpm_measurements"] == "failed"
    assert {f["source"] for f in result["introduced"]} == {"local", "public", "fpm"}


def test_inherited_errors_do_not_count_as_a_pass(base, tmp_path, capsys):
    before = shutil.copytree(base, tmp_path / "before")
    (before / "extra.py").write_text("pass")
    candidate = shutil.copytree(before, tmp_path / "candidate")
    result = run(before, candidate, capsys)
    assert not result["ok"]
    assert result["comparison_complete"]
    assert result["inherited"] and not result["introduced"]


def test_validator_error_returns_json_without_echoing_data(monkeypatch, capsys):
    def broken(*args):
        raise RuntimeError("sensitive-example")

    monkeypatch.setattr(preflight, "compare", broken)
    assert preflight.main(["--base", "a", "--candidate", "b"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report == {"ok": False, "error": "validation-incomplete", "exception": "RuntimeError"}


def test_inherited_oversize_still_reports_new_script(base, tmp_path, capsys):
    before = shutil.copytree(base, tmp_path / "before")
    with (before / "oversized.json").open("wb") as stream:
        stream.truncate(CandidatePolicy().max_json_bytes + 1)
    candidate = shutil.copytree(before, tmp_path / "candidate")
    (candidate / "audit").mkdir()
    (candidate / "audit/steps.py").write_text("pass")
    result = run(before, candidate, capsys)
    assert not result["ok"]
    assert not result["comparison_complete"]
    assert result["candidate"]["listing_only_files"] == result["base"]["listing_only_files"] + 1
    assert any(f["code"] == "json-too-large" for f in result["inherited"])
    assert {(f["code"], f["path"]) for f in result["introduced"]} == {
        ("suffix", "audit/steps.py"),
        ("path-root", "audit/steps.py"),
    }
