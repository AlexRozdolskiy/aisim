#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the original commits of a Hugging Face dataset PR before a squash merge."""

import argparse
import re
import subprocess
from pathlib import Path


def check_commits(repo: Path, base: str, head: str) -> int:
    """Return the number of commits checked or reject the range with a reason."""

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "--no-replace-objects", "-C", str(repo), *args], text=True)

    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (base, head)) or base == head:
        raise ValueError("Provide distinct full base and head commit IDs.")
    if git("rev-parse", "--is-shallow-repository").strip() != "false":
        raise ValueError("Fetch the complete history before checking sign-offs.")
    if git("merge-base", base, head).strip() != base:
        raise ValueError("Update the candidate to include the current base and request a new review.")

    # Use Git's trailer parser, not a substring in the title, body or quoted patch.
    fmt = "%H%x00%an <%ae>%x00%(trailers:key=Signed-off-by,valueonly,unfold)"
    log = git("log", "-z", f"--format={fmt}", f"{base}..{head}")
    fields = log.removesuffix("\0").split("\0")
    if not log or len(fields) % 3:
        raise ValueError("Cannot read the full candidate commit range.")
    missing = []
    for i in range(0, len(fields), 3):
        sha, author, trailers = fields[i : i + 3]
        if not re.fullmatch(r".+ <[^<>\s@]+@[^<>\s@]+>", author) or author not in trailers.splitlines():
            missing.append(sha)
    if missing:
        raise ValueError("Missing author Signed-off-by trailer on " + ", ".join(missing))
    return len(fields) // 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Local dataset clone")
    parser.add_argument("--base", required=True, help="Current main SHA from the trusted remote")
    parser.add_argument("--head", required=True, help="Exact candidate SHA under review")
    args = parser.parse_args()
    try:
        count = check_commits(args.repo, args.base, args.head)
    except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Dataset sign-off check failed: {exc}\n")
    print(f"Author sign-offs present on {count} commit(s) in {args.base}..{args.head}")


if __name__ == "__main__":
    main()
