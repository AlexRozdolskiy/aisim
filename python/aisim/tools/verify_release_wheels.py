# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify that one ``aisim`` wheel owns every Python runtime payload."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import zipfile
from email import message_from_bytes
from email.message import Message
from pathlib import Path

PAYLOAD_SUFFIXES = {
    ".css",
    ".csv",
    ".j2",
    ".js",
    ".json",
    ".md",
    ".parquet",
    ".py",
    ".pyi",
    ".rule",
    ".txt",
    ".typed",
    ".yaml",
}
LEGAL_FILES = ("LICENSE", "THIRD_PARTY_NOTICES.md")
OP_LATENCY_PIN = "aisim_core/data/op_latency_pin.json"
OP_DATA_PREFIX = "aisim_core/systems/data/"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RETIRED_AIC_FILES = {
    "aisim/generator/module_bridge.py",
    "aisim/sdk/inference_session.py",
    "aisim/sdk/moe_comm_resolver.py",
    "aisim/sdk/pareto_analysis.py",
    "aisim/sdk/picking.py",
    "aisim/sdk/predict.py",
    "aisim/sdk/predictor.py",
    "aisim/sdk/speculative.py",
    "aisim/sdk/sweep.py",
    "aisim/sdk/task_v1_compat.py",
    "aisim/sdk/task_v2.py",
}


def _wheel_files(wheel: Path) -> tuple[set[str], Message]:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        metadata_paths = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise RuntimeError(f"{wheel.name}: expected one METADATA file, found {metadata_paths}")
        metadata = message_from_bytes(archive.read(metadata_paths[0]))
    return names, metadata


def _payload_files(names: set[str]) -> set[str]:
    return {name for name in names if ".dist-info/" not in name and not name.endswith("/")}


def _spica_entries(names: set[str]) -> list[str]:
    """Return every stale Spica archive member, regardless of type or suffix."""
    return sorted(name for name in names if name.startswith("spica/"))


def _infra_entries(names: set[str]) -> list[str]:
    """Return gap-analysis, skill, tool, dataset, report, and web payloads."""
    forbidden_roots = (".agents/", "tools/", "datasets/", "reports/", "web/", "webapp/")
    forbidden_package_roots = (
        "aiconfigurator/datasets/",
        "aiconfigurator/gap_analysis/",
        "aiconfigurator/reports/",
        "aiconfigurator/skills/",
        "aiconfigurator/tools/",
        "aiconfigurator/web/",
        "aiconfigurator/webapp/",
    )
    return sorted(
        name
        for name in names
        if name.startswith(forbidden_roots + forbidden_package_roots)
        or any(
            segment in name
            for segment in (
                "/datasets/",
                "/gap_analysis/",
                "/reports/",
                "/skills/",
                "/tools/",
                "/web/",
                "/webapp/",
            )
        )
        or "auto_gap_analysis" in name
        or "auto-gap-analysis" in name
    )


def _one_wheel(dist_dir: Path, pattern: str) -> Path:
    matches = sorted(dist_dir.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"expected one wheel matching {pattern!r}, found {[path.name for path in matches]}")
    return matches[0]


def _is_operation_data(name: str) -> bool:
    return (name.startswith(OP_DATA_PREFIX) and not name.endswith("/")) or (
        name.startswith("aisim_core/systems/") and name.endswith(".parquet")
    )


def _verify_op_latency_contract(wheel: Path, names: set[str]) -> None:
    """Operation tables come from the pinned dataset: the wheel carries the pin and none of the tables."""
    packaged = sorted(name for name in names if _is_operation_data(name))
    if packaged:
        raise RuntimeError(
            f"{wheel.name}: operation data must come from the pinned dataset, not the wheel: {packaged[:5]}"
        )
    if OP_LATENCY_PIN not in names:
        raise RuntimeError(f"{wheel.name}: missing the op-latency dataset pin {OP_LATENCY_PIN}")
    with zipfile.ZipFile(wheel) as archive:
        try:
            pin = json.loads(archive.read(OP_LATENCY_PIN))
            repo, revision = pin["repo_id"], pin["revision"]
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"{wheel.name}: {OP_LATENCY_PIN} must name repo_id and revision") from exc
    if not isinstance(repo, str) or not repo or not re.fullmatch(r"[0-9a-f]{40}", str(revision)):
        raise RuntimeError(f"{wheel.name}: {OP_LATENCY_PIN} must pin a repository and a full commit SHA")


def _verify_legal_files(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for legal_file in LEGAL_FILES:
            matches = [name for name in names if name.endswith(f".dist-info/licenses/{legal_file}")]
            if len(matches) != 1:
                raise RuntimeError(f"{wheel.name}: expected one packaged {legal_file}, found {matches}")
            expected = (PACKAGE_ROOT / legal_file).read_bytes()
            if archive.read(matches[0]) != expected:
                raise RuntimeError(f"{wheel.name}: packaged {legal_file} differs from the project copy")


def _add_source_tree(expected: set[str], source_root: Path, package_root: str) -> None:
    for path in source_root.rglob("*"):
        if path.is_file() and path.suffix in PAYLOAD_SUFFIXES:
            expected.add((Path(package_root) / path.relative_to(source_root)).as_posix())


def _source_payloads() -> set[str]:
    """Return package payloads that the sole wheel must own."""
    source_root = PACKAGE_ROOT / "src"
    expected: set[str] = set()
    for package in ("aisim", "aisim_core", "aisimulate", "aisimulate_core"):
        _add_source_tree(expected, source_root / package, package)
    # A checkout can contain local model configs and operation data that the wheel must omit.
    expected = {name for name in expected if "/model_configs/" not in name and not _is_operation_data(name)}
    collector_root = PACKAGE_ROOT / "collector"
    expected.update({"collector/__init__.py", "collector/model_cases.py", "collector/skips.py"})
    for pattern in ("cases/**/*.yaml", "fpm_forward/**/*.py", "fpm_forward/runtime/fpm_exec.sh"):
        expected.update(
            (Path("collector") / path.relative_to(collector_root)).as_posix()
            for path in collector_root.glob(pattern)
            if path.is_file()
        )
    return expected


def _verify_rust_crate_package() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    manifest = repository_root / "crates" / "core" / "Cargo.toml"
    result = subprocess.run(
        ["cargo", "package", "--list", "--allow-dirty", "--manifest-path", str(manifest)],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    )
    entries = tuple(line.strip() for line in result.stdout.splitlines() if line.strip())
    forbidden = sorted(
        entry
        for entry in entries
        if entry.startswith((".agents/", "aiconfigurator/", "datasets/", "reports/", "tools/", "web/", "webapp/"))
        or "config_adapter" in entry
        or "gap_analysis" in entry
        or "auto-gap-analysis" in entry
    )
    if forbidden:
        raise RuntimeError(f"Rust crate contains Python application or infra payload: {forbidden}")
    if not any(entry.startswith("src/") for entry in entries):
        raise RuntimeError("Rust crate package list contains no core source files")


def _requirement_name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9_.-]+", requirement)
    if match is None:
        return ""
    return re.sub(r"[-_.]+", "-", match.group(0)).lower()


def _verify_wheel(wheel: Path, expected_payload: set[str]) -> set[str]:
    names, metadata = _wheel_files(wheel)
    payload = _payload_files(names)
    # Checked before the alias package, so a retired AIC file is reported as one.
    retired = sorted(
        name for name in names if name in RETIRED_AIC_FILES or name.startswith("aisim/sdk/config_adapter/")
    )
    if retired:
        raise RuntimeError(f"{wheel.name}: retired AIC payload is still present: {retired}")
    # AISim 0.15.0 is the last release that ships ``aisim/sdk/``, the aliases of the core SDK.
    legacy = sorted(
        name for name in names if name.startswith(("aiconfigurator/", "aiconfigurator_core/", "aisim/sdk/"))
    )
    if legacy:
        raise RuntimeError(f"{wheel.name}: removed legacy import packages are still present: {legacy}")
    removed = _spica_entries(names)
    if removed:
        raise RuntimeError(f"{wheel.name}: removed Spica payload is still present: {removed}")
    infra = _infra_entries(names)
    if infra:
        raise RuntimeError(f"{wheel.name}: infra-only payload must not be packaged: {infra}")

    # AISim distributes no model configuration. A file restored into a checkout for the tests must never be packaged.
    configs = sorted(name for name in names if "/model_configs/" in name)
    if configs:
        raise RuntimeError(f"{wheel.name}: model configuration files must not be packaged: {configs}")

    required = {
        "aisim/__init__.py",
        "aisim_core/__init__.py",
        "aisim/generator/api.py",
        "aisim_core/_native.py",
        "aisim_core/_native.pyi",
        "aisim_core/sdk/engine.py",
        "aisim_core/systems/h100_sxm.yaml",
    }
    missing = sorted(required - payload)
    if missing:
        raise RuntimeError(f"{wheel.name}: missing unified package payload: {missing}")

    missing_source = sorted(expected_payload - payload)
    if missing_source:
        raise RuntimeError(f"{wheel.name}: missing source-tree payload: {missing_source}")

    checks = {
        "unified native extension": any(
            name.startswith("aisim/_runtime.") and name.endswith((".so", ".pyd")) for name in payload
        ),
        "Rust SBOM": any(".dist-info/sboms/" in name and name.endswith(".json") for name in names),
    }
    failed = [label for label, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"{wheel.name}: missing {', '.join(failed)}")

    _verify_op_latency_contract(wheel, names)
    _verify_legal_files(wheel)

    requirements = metadata.get_all("Requires-Dist", [])
    split_dependencies = sorted(
        requirement
        for requirement in requirements
        if _requirement_name(requirement) in {"aisim-core", "aisimulate-core", "aiconfigurator-core"}
    )
    if split_dependencies:
        raise RuntimeError(f"{wheel.name}: split Python core dependency remains: {split_dependencies}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dist_dir", type=Path)
    args = parser.parse_args()

    wheel = _one_wheel(args.dist_dir, "aisim-*.whl")
    payload = _verify_wheel(wheel, _source_payloads())
    _verify_rust_crate_package()
    print(f"Verified unified {wheel.name}: {len(payload)} application, SDK, dataset-pin, and native payload files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
