# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only, offline readiness checks for developing AISim from a checkout."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts/ci"))
import private_test_configs as fixtures

sys.path.pop(0)

SOURCE = ROOT / "python/aisim/src"
PIN = SOURCE / "aisim_core/data/op_latency_pin.json"
SYNC = "uv sync --project python/aisim --extra dev"
COMPOSE = 'export AICONFIGURATOR_SYSTEMS_PATH="$(python scripts/ci/compose_systems_root.py)"'
FIXTURES = "See DEVELOPMENT.md for the test payload instructions. Inspect skipped tests with pytest -rs."


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    action: str = ""
    counts: dict[str, int] | None = None


def tool(name: str, action: str) -> Check:
    """Bound each probe. Raw stdout and stderr can contain local paths."""
    try:
        result = subprocess.run(
            [name, "--version"],
            env={**os.environ, "RUSTUP_AUTO_INSTALL": "0", "UV_OFFLINE": "1"},
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return Check(name, "fail", "unavailable or timed out", action)
    match = re.search(rb"\b\d+\.\d+(?:\.\d+)?", result.stdout)
    if result.returncode or not match:
        return Check(name, "fail", "version probe failed", action)
    return Check(name, "pass", match[0].decode("ascii"))


def pytest_check() -> Check:
    try:
        installed = version("pytest")
    except PackageNotFoundError:
        return Check("pytest", "fail", "missing in this interpreter", SYNC)
    # Match the dev extra. Newer pytest can break compatibility-module patch restoration.
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", installed)
    if not match or not (9, 0, 3) <= tuple(map(int, match.groups())) < (9, 2, 0):
        return Check("pytest", "fail", "expected pytest>=9.0.3,<9.2 in the dev environment", SYNC)
    return Check("pytest", "pass", installed)


# Keep a broken native import (including an ABI crash) out of the reporting process.
NATIVE_PROBE = """
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from aisim import _runtime
from aisim_core import _native

root = Path(sys.argv[1])
for name, module in [('aisim', _runtime), ('aisim_core', _native)]:
    if Path(module.__file__).resolve().parent != (root / name).resolve():
        sys.exit(3)
if not _runtime.__file__.endswith(tuple(EXTENSION_SUFFIXES)):
    sys.exit(4)
"""


def native_check() -> Check:
    action = "Activate this checkout's dev environment and rebuild with " + SYNC + " --reinstall-package aisim"
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", NATIVE_PROBE, str(SOURCE)],
            env={**os.environ, "AISIM_DATA_OFFLINE": "1", "HF_HUB_OFFLINE": "1"},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return Check("native", "fail", "runtime probe failed or timed out", action)
    if result.returncode == 3:
        return Check("native", "fail", "interpreter loaded a different installation", action)
    if result.returncode == 4:
        return Check("native", "fail", "aisim._runtime is not a compiled extension", action)
    if result.returncode:
        return Check("native", "fail", "cannot import aisim._runtime and aisim_core._native", action)
    return Check("native", "pass", "extension and SDK wrapper load from this checkout")


def fixture_check(required: bool) -> Check:
    directory = Path(os.environ.get(fixtures.CONFIG_DIRECTORY_ENV) or fixtures.CONFIG_DIRECTORY)
    try:
        entries = fixtures.load_manifest()
        missing = invalid = 0
        for name, entry in entries.items():
            try:
                fixtures.check_file(name, (directory / name).read_bytes(), entry)
            except FileNotFoundError:
                missing += 1
            except (OSError, fixtures.PrivateConfigError):
                invalid += 1
    except (OSError, ValueError, KeyError, TypeError):
        return Check(
            "fixtures", "fail", "unreadable test configuration manifest", "Check scripts/ci/private_test_configs.json"
        )
    counts = {"total": len(entries), "missing": missing, "invalid": invalid}
    detail = f"{len(entries) - missing - invalid}/{len(entries)} verified, {missing} missing, {invalid} invalid"
    if missing:
        detail += ". Dependent tests may skip"
    if missing or invalid:
        return Check("fixtures", "fail" if required or invalid else "warn", detail, FIXTURES, counts)
    return Check("fixtures", "pass", detail, counts=counts)


def systems_check(required: bool) -> Check:
    """Check the active Rust test root. A cached dataset alone does not set that root."""
    try:
        pin = json.loads(PIN.read_text(encoding="utf-8"))
        revision = pin["revision"]
        if not isinstance(pin["repo_id"], str) or not pin["repo_id"] or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        return Check("systems", "fail", "invalid operation data pin", "Check op_latency_pin.json")
    optional = "fail" if required else "warn"
    if os.getenv("AISIM_OP_LATENCY_LOCAL") or os.getenv("AISIM_OP_LATENCY_DATASET"):
        return Check(
            "systems",
            optional,
            "Python operation data override is active. The checkout pin is unverified",
            "To use the pin, unset AISIM_OP_LATENCY_LOCAL and AISIM_OP_LATENCY_DATASET, then run " + COMPOSE,
        )
    detail = f"expected operation data revision {revision}"
    path = os.environ.get("AICONFIGURATOR_SYSTEMS_PATH")
    if not path:
        return Check("systems", optional, f"Rust test root unset, {detail}", COMPOSE)
    root = Path(path)
    marker = root / ".aisim-default-systems.json"
    try:
        if not any(p.is_file() for p in (root / "data").rglob("*.parquet")):
            return Check("systems", "fail", "no operation tables in the selected root", COMPOSE)
        if not marker.exists():
            return Check("systems", optional, f"custom root has no composition marker, {detail}", COMPOSE)
        data = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError
    except (OSError, ValueError):
        return Check("systems", "fail", "unreadable systems root or composition marker", COMPOSE)
    if data.get("source") != "hf" or data.get("repo") != pin["repo_id"] or data.get("revision") != revision:
        return Check("systems", optional, f"composition marker differs from pin, {detail}", COMPOSE)
    return Check("systems", "pass", f"marker matches pinned operation data {revision}")


def checks(require_fixtures: bool, require_systems: bool) -> list[Check]:
    supported = (3, 11) <= sys.version_info[:2] < (3, 15)
    return [
        Check(
            "python",
            "pass" if supported else "fail",
            sys.version.split()[0],
            "" if supported else "Use Python 3.11 through 3.14",
        ),
        tool("uv", "Install uv and check PATH"),
        tool("rustc", "Install the Rust toolchain and check PATH"),
        tool("cargo", "Install the Rust toolchain and check PATH"),
        pytest_check(),
        native_check(),
        systems_check(require_systems),
        fixture_check(require_fixtures),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit one JSON report")
    parser.add_argument("--require-fixtures", action="store_true", help="fail if any reviewed model config is missing")
    parser.add_argument("--require-systems", action="store_true", help="require the pinned Rust operation data root")
    args = parser.parse_args(argv)
    results = checks(args.require_fixtures, args.require_systems)
    ok = all(check.status != "fail" for check in results)
    if args.json:
        print(json.dumps({"schema_version": 1, "ok": ok, "checks": [asdict(check) for check in results]}))
    else:
        for check in results:
            print(f"[{check.status.upper()}] {check.name}  {check.detail}")
            if check.action:
                print(f"       {check.action}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
