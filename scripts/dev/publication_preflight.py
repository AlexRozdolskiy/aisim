#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two complete local AISim dataset roots before proposing a public change.

Use the checkout's validators. Write JSON to stdout. No downloads, edits or uploads.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/aisim/src"))

DEFAULT_REPO = "ai-dynamo/aisim-data"


@dataclass(frozen=True, order=True)
class Issue:
    source: str
    code: str
    path: str
    severity: str
    detail: str


def _inspect(root: Path, repo: str) -> tuple[dict, Counter[Issue]]:
    from aisim.data_validate import validate_local
    from aisim_core.data import DatasetIndex
    from aisim_core.data.hygiene import check_listing
    from aisim_core.data.mirror import REPOSITORY_FILES, _tree_policy, list_tree, validate_tree

    root = root.absolute()
    issues: Counter[Issue] = Counter()
    coverage = {
        "public_payload_files": None,
        "indexed_configurations": None,
        "eval_records": None,
        "local_manifests": None,
        "catalog_checked": False,
        "fpm_measurements": "skipped",
        "warnings": [],
    }

    def add(source: str, code: str, path: str | None, detail: str, severity: str = "error") -> None:
        # Local diagnostics may include the absolute staging directory. Compare relative identities.
        prefix = str(root) + "/"
        issues[Issue(source, code, (path or "").removeprefix(prefix), severity, detail.replace(prefix, ""))] += 1

    # Let the public validator reject unsafe input before any additional readers run.
    report = validate_tree(root, repo=repo, profile="public")
    coverage["validator_fingerprint"] = report.fingerprint
    for finding in report.findings:
        add("public", finding.code, finding.path, finding.message, finding.severity)
    errors = {f.code for f in report.errors}
    if errors & {"root-missing", "symlink", "json-too-large", "yaml-too-large"}:
        if not errors & {"root-missing", "symlink"}:
            # Oversized documents stop validate_tree before it checks the listing. Use its exact public
            # policy on names and sizes only, so an inherited blocker cannot hide newly added scripts.
            listing = [file for file in list_tree(root) if file.path not in REPOSITORY_FILES]
            coverage["listing_only_files"] = len(listing)
            for f in check_listing(_tree_policy(()), listing):
                add("public", f.code, f.path, f.message, f.severity)
        coverage["warnings"].append("incomplete-public-check")
        return coverage, issues

    coverage.update(
        public_payload_files=report.files,
        indexed_configurations=report.configurations,
        eval_records=report.eval_records,
    )
    local = validate_local(root)
    coverage.update(
        local_manifests=local["manifests"],
        catalog_checked=local["dataset_catalog_checked"],
        categories_without_offline_checker=local["categories_without_offline_checker"],
    )
    for item in local["findings"]:
        add("local", item["check"], item["path"], item["message"])
    if not local["manifests"]:
        # A tree with only evaluation records can legitimately have no configuration manifests.
        coverage["warnings"].append("zero-local-manifests")
    if not local["dataset_catalog_checked"]:
        add("coverage", "catalog-unchecked", "catalog/dataset.json", "Supply the complete dataset root")
        return coverage, issues

    try:
        index = DatasetIndex.model_validate_json((root / "catalog/dataset.json").read_bytes())
    except (OSError, ValueError) as exc:
        add("coverage", "catalog-unreadable", "catalog/dataset.json", type(exc).__name__)
        return coverage, issues

    if "fpm" in index.categories:
        from aisim_core.data.fpm_checks import check_fpm_dataset

        findings = check_fpm_dataset(root, include_measurements=True)
        coverage["fpm_measurements"] = "failed" if findings else "passed"
        for f in findings:
            add("fpm", f.code, f.path, f.message)
        if not any(m.category == "fpm" for m in report.manifests.values()):
            coverage["warnings"].append("zero-indexed-fpm-manifests")
    else:
        coverage["fpm_measurements"] = "not-applicable"
    return coverage, issues


def _summarize(issues: Counter[Issue]) -> list[dict]:
    # Do not echo arbitrary input values from validation messages. Compare the full details internally.
    counts: Counter = Counter()
    for issue, count in issues.items():
        counts[issue.source, issue.code, issue.path, issue.severity] += count
    return [
        {"source": source, "code": code, "path": path, "severity": severity, "count": n}
        for (source, code, path, severity), n in sorted(counts.items())
    ]


def compare(base: Path, candidate: Path, repo: str = DEFAULT_REPO) -> dict:
    base_coverage, before = _inspect(base, repo)
    candidate_coverage, after = _inspect(candidate, repo)
    # Inherited findings remain visible and cannot make a partial or invalid candidate look clean.
    complete = all(
        c["catalog_checked"] and c["fpm_measurements"] != "skipped" for c in (base_coverage, candidate_coverage)
    )
    return {
        "ok": complete and not any(issue.severity == "error" for issue in after),
        "repo": repo,
        "profile": "public",
        "comparison_complete": complete,
        "base": base_coverage,
        "candidate": candidate_coverage,
        "introduced": _summarize(after - before),
        "inherited": _summarize(before & after),
        "resolved": _summarize(before - after) if complete else None,
        "manual_review": [
            "Inspect changes for private identifiers and redistribution rights.",
            "Check measurement provenance, numerical reproduction and category-specific requirements.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Complete local base dataset")
    parser.add_argument("--candidate", type=Path, required=True, help="Complete proposed dataset")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Expected public dataset ID")
    args = parser.parse_args(argv)
    try:
        report = compare(args.base, args.candidate, args.repo)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": "validation-incomplete", "exception": type(exc).__name__}))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
