#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Require a standalone Fast CI run for this exact Full CI branch and commit."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from email.parser import HeaderParser
from pathlib import Path
from urllib.parse import urlencode

WORKFLOW = ".github/workflows/fast-ci.yml"
REQUIRED_JOBS = {"codeowners", "Python Static Checks", "Rust Format", "Fast CI Success"}
# With --include, gh emits one HTTP header block and JSON document per page.
PAGE_BOUNDARY = re.compile(r"\n(?=HTTP/)")


class GateError(RuntimeError):
    """The prerequisite has failed or cannot be verified."""


class PendingJobs(GateError):
    """The run has finished but its job completion metadata is still pending."""


class TransientApiError(GateError):
    """The read failed before GitHub could provide evidence."""

    def __init__(self, message: str, *, minimum_wait: float = 0):
        super().__init__(message)
        self.minimum_wait = minimum_wait


def github_api(endpoint: str, *, timeout: float = 60) -> list[dict]:
    """Read every page, classifying failures without printing raw gh output."""
    try:
        result = subprocess.run(
            ["gh", "api", "--paginate", "--include", endpoint],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        pages = []
        for block in PAGE_BOUNDARY.split(result.stdout):
            header_block, _, body = block.partition("\n\n")
            if not header_block.startswith("HTTP/"):
                raise ValueError("missing HTTP response headers")
            page = json.loads(body)
            if not isinstance(page, dict):
                raise ValueError("expected a JSON object per page")
            pages.append(page)
        return pages
    except subprocess.TimeoutExpired as error:
        raise TransientApiError(f"GitHub API request timed out for {endpoint}") from error
    except subprocess.CalledProcessError as error:
        stderr = (error.stderr or "").lower()
        status = re.search(r"\bhttp (\d{3})\b", stderr)
        if status:
            code = int(status[1])
            message = f"GitHub API returned HTTP {code} for {endpoint}"
            last_page = PAGE_BOUNDARY.split(error.stdout or "")[-1]
            header_block = last_page.partition("\n\n")[0]
            headers = HeaderParser().parsestr(header_block.partition("\n")[2])
            retry_after = headers.get("retry-after", "")
            wait = int(retry_after) if retry_after.isdecimal() else 0
            exhausted = headers.get("x-ratelimit-remaining") == "0"
            rate_limited = exhausted or "rate limit exceeded" in stderr or "secondary rate limit" in stderr
            if code == 429 or (code == 403 and rate_limited):
                reset = headers.get("x-ratelimit-reset", "")
                if exhausted and reset.isdecimal():
                    wait = max(wait, int(reset) - time.time())
                raise TransientApiError(message, minimum_wait=wait or 60) from error
            if code in {408, 500, 502, 503, 504}:
                raise TransientApiError(message, minimum_wait=wait) from error
            raise GateError(message) from error
        if re.search(
            r"\beof\b|connection (?:reset|refused)|error connecting to|i/o timeout|"
            r"tls handshake timeout|context deadline exceeded|temporary failure in name resolution",
            stderr,
        ):
            raise TransientApiError(f"GitHub API connection error for {endpoint}") from error
        raise GateError(f"GitHub API request failed for {endpoint} (gh exit {error.returncode})") from error
    except (OSError, ValueError) as error:
        raise GateError(f"Cannot read GitHub API response for {endpoint} ({type(error).__name__})") from error


def latest_run(pages: list[dict], sha: str, branch: str, event: str, repository: str) -> dict | None:
    # A lifecycle push must use its own push validation. Manual Full CI may reuse
    # a push on the same branch, or an explicitly dispatched standalone Fast run.
    events = {"push"} if event == "push" else {"push", "workflow_dispatch"}
    candidates = []
    for page in pages:
        for run in page["workflow_runs"]:
            if (
                run.get("path") == WORKFLOW
                and run.get("head_sha") == sha
                and run.get("head_branch") == branch
                and run.get("event") in events
                and (run.get("head_repository") or {}).get("full_name") == repository
            ):
                candidates.append(run)
    return max(candidates, key=lambda run: run["id"], default=None)


def verify_jobs(pages: list[dict], sha: str) -> None:
    jobs = [job for page in pages for job in page["jobs"]]
    counts = Counter(job["name"] for job in jobs)
    if any(counts[name] != 1 for name in REQUIRED_JOBS):
        raise GateError("Fast CI did not execute exactly one of every required job")
    if any(job.get("head_sha") != sha or job.get("conclusion") not in {None, "success"} for job in jobs):
        raise GateError("Fast CI contains a failed, cancelled, skipped, incomplete, or wrong-commit job")
    if any(job.get("status") != "completed" or job.get("conclusion") != "success" for job in jobs):
        raise PendingJobs("Fast CI contains a failed, cancelled, skipped, incomplete, or wrong-commit job")


def require_fast_ci(
    repository: str,
    sha: str,
    ref: str,
    event: str,
    *,
    api: Callable | None = None,
    timeout: float = 600,
    interval: float = 15,
    clock: Callable = time.monotonic,
    sleep: Callable = time.sleep,
) -> dict:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise GateError("Expected a repository owner/name and full lowercase commit SHA")
    if event not in {"push", "workflow_dispatch"} or not ref.startswith("refs/heads/"):
        raise GateError("Fast CI prerequisites are supported only for branch pushes and manual runs")
    if not math.isfinite(timeout) or not math.isfinite(interval) or timeout < 0 or interval <= 0:
        raise GateError("Invalid prerequisite wait settings")
    branch = ref.removeprefix("refs/heads/")
    query = urlencode({"head_sha": sha, "per_page": 100})
    runs_endpoint = f"repos/{repository}/actions/workflows/fast-ci.yml/runs?{query}"
    deadline = clock() + timeout
    timeout_message = f"No complete Fast CI evidence for {branch}@{sha} within {timeout:g}s."

    def read(endpoint: str) -> list[dict]:
        if api is not None:
            return api(endpoint)
        # A zero wait requests one inspection, including jobs and the final run recheck.
        budget = min(60, deadline - clock()) if timeout else 60
        if budget <= 0:
            raise GateError(timeout_message)
        return github_api(endpoint, timeout=budget)

    def latest() -> dict | None:
        return latest_run(read(runs_endpoint), sha, branch, event, repository)

    previous = None
    retry_delay = interval
    while True:
        last_error = None
        wait = interval
        try:
            run = latest()
            state = (run["id"], run["status"], run.get("conclusion")) if run else None
            if state != previous or run is None:
                print(f"Waiting for standalone Fast CI on {branch}@{sha}: {state or 'not found'}", flush=True)
                previous = state
            if run and run["status"] == "completed":
                if run.get("conclusion") != "success":
                    raise GateError(f"Latest Fast CI run {run['id']} finished with {run.get('conclusion')}")
                attempt = run["run_attempt"]
                jobs_endpoint = f"repos/{repository}/actions/runs/{run['id']}/attempts/{attempt}/jobs?per_page=100"
                verify_jobs(read(jobs_endpoint), sha)
                # A new run or attempt may have started while its jobs were being checked.
                current = latest()
                if current and (
                    current["id"],
                    current["run_attempt"],
                    current["status"],
                    current.get("conclusion"),
                ) == (
                    run["id"],
                    attempt,
                    "completed",
                    "success",
                ):
                    return run
        except PendingJobs:
            print(f"Waiting for Fast CI job completion metadata for {branch}@{sha}", flush=True)
        except TransientApiError as error:
            last_error = error
            wait = max(retry_delay, error.minimum_wait)
            print(f"Fast CI evidence unavailable: {error}", flush=True)

        remaining = deadline - clock()
        if remaining <= 0:
            break
        sleep(min(wait, remaining))
        if clock() >= deadline:
            break
        retry_delay = max(interval, min(60, wait * 2)) if last_error else interval

    if last_error:
        raise GateError(f"{timeout_message} Last request failed: {last_error}") from last_error
    raise GateError(f"{timeout_message} Run standalone Fast CI on this branch and commit, then rerun Full CI.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--sha", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    parser.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    try:
        run = require_fast_ci(args.repository, args.sha, args.ref, args.event, timeout=args.timeout)
    except (GateError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"::error::{error}") from error
    summary = (
        f"### Standalone Fast CI verified\n\nCommit: `{args.sha}`\n\n"
        f"Run: {run['html_url']} (attempt {run['run_attempt']})\n\n"
        "All Fast CI jobs completed successfully. No Fast CI tests were rerun in Full CI.\n"
    )
    print(summary)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a", encoding="utf-8") as handle:
            handle.write(summary)


if __name__ == "__main__":
    main()
