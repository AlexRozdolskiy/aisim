#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect the wheel's Rust license texts from Cargo.lock-verified source archives."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import tarfile
import tomllib
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"
START = "<!-- BEGIN native wheel notices -->"
END = "<!-- END native wheel notices -->"
TARGETS = ("aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu")

# Prefer the Apache option when available. The project already supplies that
# license. Preserve upstream NOTICE files independently of license selection.
LICENSE_PATHS = {
    "arrow-array": "LICENSE-MIT",
    "bincode": "LICENSE.md",
    "libm": "LICENSE.txt",
    "memchr": "LICENSE-MIT",
    "quick_cache": "LICENCE.md",
    "simd-adler32": "LICENSE.md",
    "snap": "COPYING",
    "twox-hash": "LICENSE.txt",
    "unsafe-libyaml": "LICENSE-MIT",
    "zmij": "LICENSE-MIT",
}
# Vendored code has terms in addition to the crate's own license.
EXTRA = {
    "tracing-core": [("src/spin/LICENSE", "MIT")],
    "zstd-sys": [("LICENSE.BSD-3-Clause", "BSD-3-Clause"), ("zstd/LICENSE", "BSD-3-Clause")],
}


def dependencies() -> Iterator[tuple[str, str, str]]:
    command = [
        "cargo",
        "tree",
        "--locked",
        "-p",
        "aisim-core",
        "--features",
        "extension-module,jemalloc",
        "--edges",
        "normal,no-proc-macro",
        "--prefix",
        "none",
        "--format",
        "{p} {l}",
    ]
    for target in TARGETS:
        command.extend(["--target", target])
    rows = subprocess.check_output(command, cwd=ROOT, text=True)
    for row in sorted({line.removesuffix(" (*)") for line in rows.splitlines() if line.strip()}):
        name, version, license_expression = row.split(" ", 2)
        if name != "aisim-core":
            yield name, version.removeprefix("v"), license_expression


def render() -> str:
    packages = tomllib.loads((ROOT / "Cargo.lock").read_text())["package"]
    checksums = {(p["name"], p["version"]): p["checksum"] for p in packages if "checksum" in p}
    cache = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry" / "cache"
    groups: dict[str, list[str]] = {}
    for name, version, expression in dependencies():
        package = f"{name}-{version}"
        archive = next(cache.glob(f"*/{package}.crate"), None)
        if archive is None or hashlib.sha256(archive.read_bytes()).hexdigest() != checksums[name, version]:
            raise ValueError(f"Missing or mismatched archive for {package}. Run cargo fetch --locked.")
        with tarfile.open(archive, "r:gz") as crate:

            def read(path: str) -> str:
                with crate.extractfile(f"{package}/{path}") as stream:
                    return stream.read().decode("utf-8").replace("\r\n", "\n").strip()

            metadata = tomllib.loads(read("Cargo.toml"))["package"]
            files = list(EXTRA.get(name, []))
            if expression in {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Zlib", "BSL-1.0"}:
                files.append((LICENSE_PATHS.get(name, "LICENSE"), expression))
            elif expression in {"Apache-2.0 AND MIT", "Unlicense OR MIT"}:
                files.append((LICENSE_PATHS[name], "MIT"))
            elif "Apache-2.0" not in expression.replace("/", " OR ").split(" OR ") or " AND " in expression:
                raise ValueError(f"Review the license of {package}: {expression}")
            for path in ("NOTICE", "NOTICE.txt", "NOTICE.md"):
                if f"{package}/{path}" in crate.getnames():
                    files.append((path, "Apache-2.0"))
            for path, license_id in files:
                source = f"https://docs.rs/crate/{name}/{version}/source/{path}"
                reference = f"- [{name} {version}]({metadata['repository']}) ({license_id}), [`{path}`]({source})"
                groups.setdefault(read(path), []).append(reference)

    lines = [
        START,
        "## Native wheel dependencies",
        "",
        "The AISim Python wheel builds its native extension from unmodified Rust dependencies. "
        "The list covers the release platforms together. Individual builds can use a subset.",
        "",
        "The package LICENSE supplies Apache 2.0 terms. The jemalloc section above covers the allocator. "
        "The following notices come from the listed crate releases.",
        "",
        "<!-- Refresh with python3 scripts/ci/update_rust_notices.py after changing Cargo.lock. -->",
        "",
    ]
    for body, references in groups.items():
        lines.extend([*references, "", "```text", body, "```", ""])
    return "\n".join([*lines, END])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on stale notices without changing files.")
    args = parser.parse_args()
    before, block = NOTICES.read_text().split(START)
    _, after = block.split(END)
    updated = (before + render() + after).encode()
    for path in (NOTICES, ROOT / "python/aisim" / NOTICES.name):
        if args.check:
            if path.read_bytes() != updated:
                raise SystemExit(f"{path} is stale. Run python3 scripts/ci/update_rust_notices.py.")
        else:
            path.write_bytes(updated)


if __name__ == "__main__":
    main()
