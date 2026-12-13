# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Aggregation of the vLLM V4.1 native runner's raw rank records, with a full accounting.

The table key is the physical key the AISim reader uses: (component, geometry, batch_size, prefix, x). The
reader rejects two rows with that key, so every raw record either contributes to the one row of its key or is
excluded here by a named reason and counted. Nothing is merged across incompatible runtime, source, config,
profile or CUDA-graph identities, and nothing is dropped silently.

Two properties of the runner's records shape the rules:

* One request runs one prefill and several decode steps. A non-attention component has the same key in every
  decode step (x is the token count, batch and prefix are fixed), and in a prefill of the same token count.
  Each execution of the key inside one request is an independent sample: records are identified by
  (sample, invocation, repeat), where repeat is the occurrence index of the key inside the request on that
  rank (the runner writes a request's records in step order, so the order is the same on every rank).
* An Engram event is the composition of its lookup, its key/value projection and its gating kernel. The
  lookup runs before the decoder layers of a step. Records written before the runner attributed it to the
  step that follows carry the lookup of one step in the row of the previous one, so a key can hold rows
  whose dispatch witness is a strict part of the full composition. Those partial rows are excluded under a
  named reason (``engram_partial_witness``) when one witness set contains all the others.
* A request is planned as one prefill and ``decode_steps`` decode steps. The engine may schedule extra steps
  (a split prefill, a re-run), and the runner numbers steps by counting, so every key of such a request would
  carry the wrong coordinates. When ``decode_steps`` is given, a request whose attention records show another
  number of steps is excluded as a whole under ``unexpected_step_count`` (every record of it, all ranks).
  When the runner also wrote its per-step scheduler log (``schedule-rank-N.jsonl``), each excluded request
  is explained from it: which request was first scheduled in which step, and how many tokens each step held.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

from collector.sglang.dsv41_contract import validate_row

KEY_FIELDS = ("component", "geometry", "batch_size", "prefix", "x")
SIGNATURE_FIELDS = (
    "source_sha256",
    "config_sha256",
    "runtime_digest",
    "used_cuda_graph",
    "execution_profile",
    "kernel_source",
)
IDENTITY_FIELDS = tuple(f for f in SIGNATURE_FIELDS if f != "kernel_source")
EXCLUDE_ENGRAM_PARTIAL = "engram_partial_witness"
EXCLUDE_STEP_COUNT = "unexpected_step_count"
DIAGNOSIS_NO_LOG = "no_schedule_log"
DIAGNOSIS_STAGGER = "arrival_stagger"
DIAGNOSIS_REPREFILL = "request_prefilled_again"
DIAGNOSIS_CHUNKED = "prefill_in_several_steps"
DIAGNOSIS_OTHER = "other"


def _witness_parts(row: dict) -> frozenset:
    return frozenset(row["kernel_source"].split("+"))


def aggregate_rank_records(
    paths: list[Path],
    tp_size: int,
    accounting: dict | None = None,
    decode_steps: int | None = None,
    schedule_paths: list[Path] | None = None,
) -> list[dict]:
    """Reduce repeated executions to the median over samples of the maximum over TP ranks.

    ``accounting`` (a dict, filled in place) receives ``raw`` (records read), ``used`` (records that
    contributed), ``excluded`` ({reason: records}) and ``rows`` (rows produced); used + excluded == raw.
    With ``schedule_paths`` (the runner's per-step scheduler logs) it also receives ``stagger``: one diagnosis
    per request excluded for its step count, and ``schedule_log`` ("present" or "absent").
    """
    if {path.name for path in paths} != {f"rank-{rank}.jsonl" for rank in range(tp_size)}:
        raise ValueError("missing or unexpected TP rank files")
    groups: dict = defaultdict(list)
    raw = 0
    steps: dict = defaultdict(int)  # (sample, invocation, rank, geometry) -> attention records
    for path in paths:
        for order, line in enumerate(path.read_text().splitlines()):
            row = json.loads(line)
            validate_row(row)
            raw += 1
            if row["component"] == "attention":
                steps[(row["sample"], row["invocation"], row["tp_rank"], row["geometry"])] += 1
            groups[tuple(row[k] for k in KEY_FIELDS)].append((order, row))
    excluded: dict = defaultdict(int)
    bad_requests = _requests_with_other_step_counts(steps, decode_steps) if decode_steps is not None else set()
    if accounting is not None and decode_steps is not None:
        accounting["schedule_log"] = "present" if schedule_paths else "absent"
        accounting["stagger"] = diagnose_excluded_requests(schedule_paths, bad_requests, decode_steps)
    if bad_requests:
        for key in list(groups):
            kept_members = [m for m in groups[key] if (m[1]["sample"], m[1]["invocation"]) not in bad_requests]
            excluded[EXCLUDE_STEP_COUNT] += len(groups[key]) - len(kept_members)
            groups[key] = kept_members
    output = []
    used = 0
    for key, members in groups.items():
        if not members:
            continue
        for field in IDENTITY_FIELDS:  # every record of the key, excluded or not, shares one identity
            if len({row[field] for _, row in members}) != 1:
                raise ValueError(f"incompatible invocations share a physical V4.1 key ({field} differs)")
        kept = members
        if key[0] == "engram":
            kept = _drop_partial_engram(members, excluded)
        if not kept:
            continue
        rows = [row for _, row in kept]
        if len({row["kernel_source"] for row in rows}) != 1:
            raise ValueError("incompatible dispatch witnesses share a physical V4.1 key")
        seen: dict = defaultdict(int)
        samples: dict = defaultdict(dict)
        for _order, row in sorted(kept, key=lambda item: item[0]):
            request = (row["sample"], row["invocation"], row["tp_rank"])
            repeat = seen[request]
            seen[request] += 1
            sample = samples[(row["sample"], row["invocation"], repeat)]
            if row["tp_rank"] in sample:
                raise ValueError("duplicate TP rank within one physical execution")
            sample[row["tp_rank"]] = row["latency"]
        if any(set(sample) != set(range(tp_size)) for sample in samples.values()):
            raise ValueError("incomplete TP rank set within a physical execution")
        result = {k: v for k, v in rows[0].items() if k not in ("sample", "invocation", "tp_rank")}
        result["latency"] = statistics.median(max(values.values()) for values in samples.values())
        result["sample_count"] = len(samples)
        output.append(result)
        used += len(rows)
    if used + sum(excluded.values()) != raw:
        raise RuntimeError(f"aggregation accounting does not close: {used} + {dict(excluded)} != {raw}")
    if accounting is not None:
        accounting.update(raw=raw, used=used, excluded=dict(excluded), rows=len(output))
    return output


def _requests_with_other_step_counts(steps: dict, decode_steps: int) -> set:
    """Requests whose attention records of some geometry are neither 1 (prefill) nor ``decode_steps`` (decode)."""
    bad = set()
    for (sample, invocation, _rank, geometry), count in steps.items():
        is_context = json.loads(geometry)["is_context"]
        if count != (1 if is_context else decode_steps):
            bad.add((sample, invocation))
    return bad


def diagnose_excluded_requests(schedule_paths: list[Path] | None, bad_requests: set, decode_steps: int) -> list[dict]:
    """Explain each excluded request from the scheduler log of the first rank that wrote one.

    Per request: the number of engine steps, the tokens per step, the step in which each request of the
    batch was first scheduled (an arrival stagger shows a request first scheduled after step 0), and a
    ``diagnosis``. A request whose scheduler log shows another step count than planned but that the
    attention records did not flag is reported under ``schedule_only`` (it would be a gap in detection).
    """
    logs: dict = {}
    for path in sorted(schedule_paths or []):
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            logs.setdefault((entry["sample"], entry["invocation"]), entry["forwards"])
    out = []
    for request in sorted(bad_requests, key=lambda r: (r[1], r[0])):
        item: dict = {"sample": request[0], "invocation": request[1]}
        forwards = logs.get(request)
        if forwards is None:
            item["diagnosis"] = DIAGNOSIS_NO_LOG
            out.append(item)
            continue
        first: dict = {}
        prefill_steps: dict = defaultdict(int)
        chunked = False
        for step, forward in enumerate(forwards):
            for rid, _tokens, kind in forward["requests"]:
                first.setdefault(rid, step)
                prefill_steps[rid] += kind == "prefill"
                chunked = chunked or kind == "continue"
        item["steps"] = len(forwards)
        item["tokens_per_step"] = [forward["tokens"] for forward in forwards]
        item["requests_per_step"] = [len(forward["requests"]) for forward in forwards]
        item["first_step_of_each_request"] = sorted(first.values())
        if any(count > 1 for count in prefill_steps.values()):
            item["diagnosis"] = DIAGNOSIS_REPREFILL
        elif chunked:
            item["diagnosis"] = DIAGNOSIS_CHUNKED
        elif any(step > 0 for step in first.values()):
            item["diagnosis"] = DIAGNOSIS_STAGGER
        else:
            item["diagnosis"] = DIAGNOSIS_OTHER
        out.append(item)
    unflagged = sorted(
        (r for r, forwards in logs.items() if r not in bad_requests and len(forwards) != 1 + decode_steps),
        key=lambda r: (r[1], r[0]),
    )
    if unflagged:
        out.append({"schedule_only": [{"sample": r[0], "invocation": r[1]} for r in unflagged]})
    return out


def _drop_partial_engram(members: list, excluded: dict) -> list:
    """Keep the rows whose witness set contains every other witness set of the key; count the others."""
    parts = {_witness_parts(row) for _, row in members}
    if len(parts) == 1:
        return members
    full = max(parts, key=len)
    if not all(p <= full for p in parts):
        return members  # no single full composition: the strict checks decide
    kept = [m for m in members if _witness_parts(m[1]) == full]
    excluded[EXCLUDE_ENGRAM_PARTIAL] += len(members) - len(kept)
    return kept


def accounting_line(accounting: dict) -> str:
    reasons = ", ".join(f"{reason}={count}" for reason, count in sorted(accounting["excluded"].items())) or "none"
    return (
        f"dsv41 aggregation: raw={accounting['raw']} used={accounting['used']} "
        f"excluded={sum(accounting['excluded'].values())} ({reasons}) rows={accounting['rows']}"
    )
