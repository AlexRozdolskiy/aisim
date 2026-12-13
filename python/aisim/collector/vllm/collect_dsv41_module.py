# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native vLLM V4.1 component collection (attention, mHC, Engram, Dsv41Linear).

One worker owns the whole TP4 engine and runs ``collector.vllm.dsv41_native_runner``, which
times each component on real requests under the serving recipe of the SM (H200 or B300). The
rows share the SGLang table's schema and strict physical-key aggregation, so the same reader
consumes both. Collects the ``full`` and ``decoder_bounded`` profiles into separate tables
(``--case-filter dsv41_<profile>_``); the bounded profile needs Model Runner V2 and the
bounded-replay log line is the witness that it ran.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from collector.helper import TRACE_CHILD_DIR_ENV, get_sm_version
from collector.op_plans import plan_cases
from collector.sglang.collect_dsv41_module import bind_output_profile
from collector.sglang.dsv41_contract import build_manifest
from collector.vllm.dsv41_aggregate import accounting_line, aggregate_rank_records

# Same range as the other vLLM modules of this release family; the installed-version gate cannot
# take a per-SKU version (H200 runs v0.33.0, B300 the pinned nightly).
__compat__ = "vllm>=0.32.0,<=0.33.0"

MODEL_PATH = "deepseek-ai/DeepSeek-V4.1-Flash"
BOUNDED_REPLAY_LOG = "Decoder SWA bounded replay: in eager prefill steps"
BOUNDED_REPLAY_OFF_LOG = "Decoder SWA bounded replay is off"
REQUIRED_ENV = ("DSV41_CHECKPOINT", "DSV41_RUNTIME_DIGEST", "DSV41_PROMPT_FILE")


def get_dsv41_module_test_cases() -> list[dict]:
    return plan_cases("dsv41_module", "vllm", get_sm_version())


def runner_command(
    manifest_path: Path,
    output: Path,
    tp_size: int,
    sweep: dict,
    *,
    checkpoint: str,
    runtime_digest: str,
    prompt_file: str,
    sm_version: int,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "collector.vllm.dsv41_native_runner",
        "--manifest", str(manifest_path),
        "--runtime-digest", runtime_digest,
        "--prompt-file", prompt_file,
        "--output", str(output),
        "--model-path", checkpoint,
        "--tp-size", str(tp_size),
        "--sm-version", str(sm_version),
        "--lengths", *map(str, sweep["query_lengths"]),
        "--prefixes", *map(str, sweep["prefix_lengths"]),
        "--batches", *map(str, sweep["batch_sizes"]),
        "--decode-steps", str(sweep["decode_steps"]),
    ]  # fmt: skip


def runner_environment(execution_profile: str) -> dict[str, str]:
    """Model Runner V2 is what makes bounded replay real; the full profile runs the engine default."""
    env = dict(os.environ)
    env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH")]))
    if execution_profile == "decoder_bounded":
        env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    return env


def check_bounded_replay_log(log_text: str, execution_profile: str) -> None:
    """The run must show what the profile label claims: replay on for decoder_bounded, absent for full."""
    on, off = BOUNDED_REPLAY_LOG in log_text, BOUNDED_REPLAY_OFF_LOG in log_text
    if execution_profile == "decoder_bounded" and (not on or off):
        raise RuntimeError("decoder_bounded run did not log active decoder SWA bounded replay")
    if execution_profile == "full" and on:
        raise RuntimeError("full run logged active decoder SWA bounded replay")


def run_dsv41_module_worker(
    model_path: str, tp_size: int, execution_profile: str, sweep: dict, *, perf_filename: str, device: str = "cuda:0"
) -> None:
    from vllm.version import __version__ as version  # the string the runtime gate and the provenance use

    from collector.helper import log_perf

    del device  # The engine owns every TP rank of this invocation.
    if model_path != MODEL_PATH:
        raise ValueError("no unverified checkpoint alias is permitted")
    if os.environ.get(TRACE_CHILD_DIR_ENV):
        raise RuntimeError("probe.trace_case cannot trace the V4.1 native runner: its TP ranks are spawned processes")
    missing = [key for key in REQUIRED_ENV if not os.environ.get(key)]
    if missing:
        raise RuntimeError(f"native V4.1 collection requires {', '.join(missing)}")
    output = Path(perf_filename).parent / f"dsv41-tp{tp_size}-{execution_profile}" / uuid.uuid4().hex
    output.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(tp_size, execution_profile == "decoder_bounded", "vllm")
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    command = runner_command(
        manifest_path, output, tp_size, sweep,
        checkpoint=os.environ["DSV41_CHECKPOINT"], runtime_digest=os.environ["DSV41_RUNTIME_DIGEST"],
        prompt_file=os.environ["DSV41_PROMPT_FILE"], sm_version=get_sm_version(),
    )  # fmt: skip
    with (Path(perf_filename).parent / ".dsv41-native-gpus.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bind_output_profile(perf_filename, execution_profile)
        with (output / "native.log").open("w") as log:
            subprocess.run(
                command, check=True, stdout=log, stderr=subprocess.STDOUT, env=runner_environment(execution_profile)
            )
    if not (output / "COMPLETE").is_file():
        raise RuntimeError("fresh native attempt did not produce completion receipt")
    check_bounded_replay_log((output / "native.log").read_text(), execution_profile)
    accounting: dict = {}
    rows = aggregate_rank_records(
        sorted(output.glob("rank-*.jsonl")),
        tp_size,
        accounting,
        sweep["decode_steps"],
        sorted(output.glob("schedule-rank-*.jsonl")),
    )
    print(accounting_line(accounting), flush=True)
    (output / "aggregation.json").write_text(json.dumps(accounting, sort_keys=True))
    for row in rows:
        log_perf(
            [{k: v for k, v in row.items() if k != "kernel_source"}],
            "vllm", version, "cuda", "dsv41_module", row["kernel_source"], perf_filename,
        )  # fmt: skip
