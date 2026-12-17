# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private subprocess entrypoint; imports simulator code only inside supervision."""

from __future__ import annotations

import json
import multiprocessing.spawn
import os
import pickle
import sys
from pathlib import Path

from .resources import ResourceLimitError
from .supervision import mark_shutdown, runtime_budget


def _exception_message(exc: Exception) -> str:
    lines = [f"{type(exc).__name__}: {exc}"]
    lines.extend(getattr(exc, "__notes__", ()))
    return "\n".join(lines)


def main() -> int:
    budget = runtime_budget()
    if budget is None:
        raise RuntimeError("resource worker requires a supervisor budget")
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))[: budget["cpu_limit"]]
        os.sched_setaffinity(0, allowed)
    if hasattr(os, "nice"):
        os.nice(5)
    command = sys.argv[1]
    if command in {"cli", "cli-prepared"}:
        from .main import main as _main

        if command == "cli-prepared":
            with Path(sys.argv[2]).open("rb") as source:
                prepared_config = pickle.load(source)
            return _main(sys.argv[3:], _prepared_config=prepared_config)
        return _main(sys.argv[2:])
    if command == "warmup-support":
        from .stack import StackLoadError, resolve_runner_factory

        try:
            capabilities = resolve_runner_factory(sys.argv[3]).capabilities()
        except (ResourceLimitError, StackLoadError) as exc:
            # Stack discovery wraps entry-point import and constructor failures.
            refusal = exc if isinstance(exc, ResourceLimitError) else exc.__cause__
            if isinstance(refusal, ResourceLimitError):
                sys.stderr.write(f"aisim: {refusal}\n")
                return 3
            return 1
        except Exception:
            return 1  # The execution process reports stack errors in their usual order.
        try:
            capabilities.require_agentic_warmup_policy(sys.argv[4])
            capabilities.require_session_affinity("session_affinity" in sys.argv[5:])
        except ValueError as exc:
            try:
                Path(sys.argv[2]).write_text(str(exc), encoding="utf-8")
            except OSError:
                pass  # The exit code carries the refusal even without a diagnostic file.
            return 2
        return 0
    if command != "recommend":
        raise ValueError("invalid private execution command")
    root = Path(sys.argv[2])
    try:
        with (root / "input.pickle").open("rb") as source:
            preparation = pickle.load(source)
            process = multiprocessing.current_process()
            process._inheriting = True
            try:
                multiprocessing.spawn.prepare(preparation)
            finally:
                del process._inheriting
            raw_config, kwargs, unset = pickle.load(source)
        from .recommend import _run_recommendation, recommendation_from_payload

        config = recommendation_from_payload(raw_config, unset)

        result = _run_recommendation(config, **kwargs)
        (root / "result.json").write_text(result.to_json(), encoding="utf-8")
        return 0
    except Exception as exc:
        (root / "error.json").write_text(json.dumps({"message": _exception_message(exc)}))
        return 3 if isinstance(exc, ResourceLimitError) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        mark_shutdown()
