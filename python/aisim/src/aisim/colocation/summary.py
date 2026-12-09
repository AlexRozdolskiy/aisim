# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The text summaries ``aisim colocate`` prints.

Everything here restates a report of ``api.report``: it formats numbers the
Rust core computed and decides nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

_GIB = 1 << 30
_NONE = "-"


def format_summary(report: Mapping[str, Any]) -> str:
    """The summary of a ``plan``, ``admit`` or ``evaluate`` report, without a trailing newline."""
    return "\n".join(_FORMATTERS[report["command"]](report))


# --- Numbers ---------------------------------------------------------------------------------


def _gib(value: float) -> str:
    return f"{value / _GIB:.2f} GiB"


def _share(share: float) -> str:
    return f"{share:.3f}"


def _per_mille(per_mille: int) -> str:
    return _share(per_mille / 1000)


def _optional(value: Any, form: Callable[[Any], str] = str) -> str:
    return _NONE if value is None else form(value)


def _duration(seconds: float | None) -> str:
    # The core writes an unbounded time, a violation that is effectively never expected, as null.
    if seconds is None:
        return "never"
    for limit, scale, unit in ((60, 1, "s"), (3600, 60, "min"), (172800, 3600, "h")):
        if seconds < limit:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds / 86400:.3g} d"


def _columns(rows: Sequence[Sequence[str]]) -> list[str]:
    """Rows as left-aligned columns; the last column is not padded."""
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]) - 1)]
    return [
        "  ".join([*(cell.ljust(width) for cell, width in zip(row, widths, strict=False)), row[-1]]) for row in rows
    ]


# --- One worker at every measured share ------------------------------------------------------


def _reliability(queue: Mapping[str, Any]) -> str:
    evaluation = queue.get("reliability")
    if evaluation is None:
        return _NONE
    measure = evaluation["measure"]
    if measure["criterion"] == "mean_time_to_violation":
        value, target = _duration(measure["mean_time_to_violation_s"]), _duration(measure["tau_min_s"])
        return f"mean time to violation {value} (target {target})"
    return f"P_SLA {measure['p_sla']:.9g} over {measure['window_ticks']} ticks (target {measure['p_tol']:.9g})"


def _queue_ceiling(queue: Mapping[str, Any]) -> str:
    return f"{queue['ceiling']} (capped)" if queue["capped"] else str(queue["ceiling"])


def _worker_label(sizing: Mapping[str, Any]) -> str:
    handoff = sizing.get("handoff")
    if handoff is None:
        return sizing["worker"]
    return f"{sizing['worker']} (handoff {handoff['rate_rps']:.4g} rps)"


def _chosen(sizing: Mapping[str, Any]) -> float | None:
    """The share admission chooses: the smallest admissible one."""
    options = sizing["options"]
    return options[0] if options else None


def _worker_lines(
    title: str,
    sizings: Sequence[tuple[str, Mapping[str, Any]]],
    warnings: Sequence[str],
    *,
    by_model: bool,
    with_sm_count: bool,
) -> list[str]:
    """Workers at every measured share, then why a share is not admitted, the notes and the curve warnings.

    ``sizings`` pairs each sizing with its model's name, which is shown when ``by_model``.
    """
    rows = [
        [
            *(["model"] if by_model else []),
            "worker",
            "share",
            "SM %",
            *(["SMs"] if with_sm_count else []),
            "b_p",
            "b_d",
            "utilization",
            "l_max",
            "reliability",
            "memory",
            "verdict",
        ]
    ]
    blocked, notes = [], []
    for name, sizing in sizings:
        chosen, worker = _chosen(sizing), _worker_label(sizing)
        for share in sizing["shares"]:
            at = f"  {f'{name} ' if by_model else ''}{worker} at {_share(share['share'])}: "
            if not share["verdict"]["admissible"]:
                verdict = f"blocked by {share['verdict']['blocking_check']}"
                blocked.append(at + _blocking_reason(share["verdict"]))
            else:
                verdict = "chosen" if share["share"] == chosen else "admissible"
            notes.extend(at + note for note in share.get("notes", ()))
            rows.append(
                [
                    *([name] if by_model else []),
                    worker,
                    _share(share["share"]),
                    f"{round(share['share'] * 1000) / 10:.1f}",
                    *([_optional(share.get("sm_count"))] if with_sm_count else []),
                    _optional(share.get("prefill_batch")),
                    _optional(share.get("decode_batch")),
                    _optional(share.get("utilization"), "{:.3f}".format),
                    _optional(share.get("queue"), _queue_ceiling),
                    _optional(share.get("queue"), _reliability),
                    _optional(share.get("memory", {}).get("total_bytes"), _gib),
                    verdict,
                ]
            )
    return [
        "",
        title,
        *_columns(rows),
        *_section("Shares that are not admitted", blocked),
        *_section("Notes", notes),
        *_section("Curve warnings", warnings),
    ]


# How a failed check reads: the relation that holds instead of the required one, and what the limit is.
_FAILED = {
    "at_least": "{value} < required {limit}",
    "at_most": "{value} > allowed {limit}",
    "less_than": "{value} is not below {limit}",
}


def _figure(name: str, value: float | None) -> str:
    """A figure of the check ``name``. A name that ends in ``_s`` is a time in seconds."""
    if name.endswith("_s"):
        return _duration(value)
    # The core writes an unbounded figure as null.
    return "unbounded" if value is None else f"{value:.4g}"


def _blocking_reason(verdict: Mapping[str, Any]) -> str:
    """Why a share is not admitted.

    A failed comparison is restated from the figures of the check that
    blocked the share: the name, the value and the limit, with a time in
    readable units. Any other block, such as a measurement the curve file
    lacks, is the core's sentence, and so is a sentence that says more than
    the figures of its check (a refusal under a capped queue ceiling goes on
    after the comparison).
    """
    name, reason = verdict["blocking_check"], verdict["blocking_reason"]
    check = next((check for check in verdict["checks"] if check["name"] == name and not check["passed"]), None)
    form = None if check is None else _FAILED.get(check["comparison"])
    if form is None or not (reason.startswith(f"{name} failed: ") and reason.endswith(" does not hold")):
        return reason
    figures = form.format(value=_figure(name, check["value"]), limit=_figure(name, check["limit"]))
    return f"{name} failed: {figures}"


def _section(title: str, lines: Sequence[str]) -> list[str]:
    return ["", title, *lines] if lines else []


def _table(title: str, header: list[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return _section(title, _columns([header, *rows]) if rows else [])


# --- Inputs ----------------------------------------------------------------------------------


def _kv_source(record: Mapping[str, Any]) -> str:
    if record["source"] == "analytic":
        return (
            f"kv_bytes_per_token {record['value']}, derived analytically by {record['estimator']} "
            f"for {record['model']} on {record['backend']} (not supplied by the curve file)"
        )
    return f"kv_bytes_per_token {record['value']}, from the curve file"


def _curve_lines(inputs: Mapping[str, Any]) -> list[str]:
    lines = ["Curves"]
    for record in inputs["curves"]:
        name = record.get("model", record["field"])
        where = record.get("path", "inline")
        lines.append(f"  {name}: {where}; {_kv_source(record['kv_bytes_per_token'])}")
    return lines


def _gpu_line(gpu: Mapping[str, Any], inputs: Mapping[str, Any]) -> str:
    source = inputs["hbm_bytes"]
    origin = (
        f"gpu.mem_capacity of system spec {source['system']}" if source["source"] == "system_spec" else "gpu.hbm_bytes"
    )
    sms = f", {gpu['sm_count']} SMs" if gpu.get("sm_count") is not None else ""
    return f"GPU: {_gib(gpu['hbm_bytes'])} of memory ({origin}){sms}"


# --- plan ------------------------------------------------------------------------------------


def _comparison_lines(models: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = []
    for model in models:
        comparison = model.get("comparison")
        if comparison is not None:
            fewer = "aggregated" if comparison["aggregation_needs_less_memory"] else "disaggregated"
            lines.append(
                f"  {model['name']}: aggregated {_gib(comparison['aggregated_bytes'])} at share "
                f"{comparison['aggregated_share']:.3f}; disaggregated {_gib(comparison['disaggregated_bytes'])} "
                f"(prefill {_gib(comparison['prefill_bytes'])} at {comparison['prefill_share']:.3f}, "
                f"decode {_gib(comparison['decode_bytes'])} at {comparison['decode_share']:.3f}); "
                f"{fewer} needs less memory"
            )
        elif model.get("comparison_unavailable") is not None:
            lines.append(f"  {model['name']}: not compared: {model['comparison_unavailable']}")
    return lines


def _placed(gpu: Mapping[str, Any]) -> str:
    """What a GPU holds: its residents, then the placed workers grouped by model, worker and share."""
    groups: dict[tuple[str, str, float, bool], int] = {}
    for worker in gpu["workers"]:
        key = (worker["model"], worker["worker"], worker["share"], worker["moved_up_curve"])
        groups[key] = groups.get(key, 0) + 1
    parts = []
    residents = len(gpu.get("residents", ()))
    if residents:
        parts.append(f"{residents} resident{'s' if residents != 1 else ''}")
    for (model, worker, share, moved), count in groups.items():
        moved_up = " (moved up the curve)" if moved else ""
        parts.append(f"{count} x {model} {worker} at {_share(share)}{moved_up}")
    return "; ".join(parts) if parts else "nothing"


def _packing_lines(packing: Mapping[str, Any]) -> list[str]:
    compared = packing.get("compare_models_as")
    title = "Packing" if compared is None else f"Packing with the compared models {compared}"
    placed = "every model placed" if packing["all_placed"] else f"{len(packing['unplaced'])} not placed"
    lines = [
        "",
        f"{title}: {packing['gpu_count']} GPU{'s' if packing['gpu_count'] != 1 else ''} "
        f"({packing['new_gpu_count']} new), lower bound {packing['gpu_count_lower_bound']}; {placed}",
    ]
    gpus = [
        [
            pool["pool"],
            f"{gpu.get('name') or gpu['index']}{' (existing)' if gpu['existing'] else ''}",
            _per_mille(gpu["occupancy"]["share_per_mille_free"]),
            _gib(gpu["occupancy"]["memory_free_bytes"]),
            _placed(gpu),
        ]
        for pool in packing["pools"]
        for gpu in pool["gpus"]
    ]
    if gpus:
        lines.extend(_columns([["pool", "gpu", "free share", "free memory", "placed"], *gpus]))
    unplaced = [
        [entry["model"], entry["deployment"], entry["worker"], _optional(entry.get("blocking_check")), entry["reason"]]
        for entry in packing.get("unplaced", ())
    ]
    return [*lines, *_table("Not placed", ["model", "deployment", "worker", "blocking check", "reason"], unplaced)]


def _format_plan(report: Mapping[str, Any]) -> list[str]:
    result, inputs = report["result"], report["inputs"]
    with_sm_count = result["gpu"].get("sm_count") is not None
    models = result["models"]
    sizings = [
        (model["name"], sizing)
        for model in models
        for sizing in (model.get("aggregated"), model.get("prefill"), *model.get("decode", ()))
        if sizing is not None
    ]
    warnings = [f"  {model['name']}: {warning}" for model in models for warning in model.get("curve_warnings", ())]
    lines = [
        f"{_gpu_line(result['gpu'], inputs)}; pools {result['pools']}",
        *_curve_lines(inputs),
        *_worker_lines(
            "Models, at every measured share", sizings, warnings, by_model=True, with_sm_count=with_sm_count
        ),
    ]
    lines.extend(_section("Memory of one replica, aggregated against disaggregated", _comparison_lines(models)))
    for packing in result["packings"]:
        lines.extend(_packing_lines(packing))
    return lines


# --- admit and evaluate ----------------------------------------------------------------------


def _evaluation_lines(evaluation: Mapping[str, Any], gpu: Mapping[str, Any]) -> list[str]:
    """The one worker of ``admit`` and ``evaluate``; ``gpu`` holds the request's ``sm_count``."""
    warnings = [f"  {warning}" for warning in evaluation.get("curve_warnings", ())]
    return _worker_lines(
        "The worker at every measured share",
        [("", evaluation)],
        warnings,
        by_model=False,
        with_sm_count=gpu.get("sm_count") is not None,
    )


def _format_admit(report: Mapping[str, Any]) -> list[str]:
    result, inputs, gpu = report["result"], report["inputs"], report["request"]["gpu"]
    occupancy = result["gpu"]
    memory = {share["share"]: share.get("memory", {}).get("total_bytes") for share in result["evaluation"]["shares"]}
    if result["admitted"]:
        placement = result["placement"]
        verdict = (
            f"Admitted at share {_share(placement)} "
            f"({round(placement * 1000) / 10:.1f}% of the SMs), memory {_gib(memory[placement])}"
        )
    else:
        rejection = result["rejection"]
        verdict = f"Not admitted, blocked by the {rejection['test']} test: {rejection['reason']}"
    lines = [
        verdict,
        _gpu_line(gpu, inputs),
        f"Residents: share {_per_mille(occupancy['share_per_mille_used'])} used, "
        f"{_per_mille(occupancy['share_per_mille_free'])} free; memory {_gib(occupancy['memory_used_bytes'])} used, "
        f"{_gib(occupancy['memory_free_bytes'])} free",
        *_curve_lines(inputs),
    ]
    candidates = [
        [
            _share(candidate["share"]),
            _gib(memory[candidate["share"]]),
            f"{_per_mille(candidate['compute']['value'])} of {_per_mille(candidate['compute']['limit'])}",
            f"{_gib(candidate['memory']['value'])} of {_gib(candidate['memory']['limit'])}",
            "yes" if candidate["fits"] else "no",
        ]
        for candidate in result["candidates"]
    ]
    header = ["share", "memory", "sum of shares", "sum of memory", "fits"]
    lines.extend(_table("Admissible shares with the residents on the GPU", header, candidates))
    return [*lines, *_evaluation_lines(result["evaluation"], gpu)]


def _format_evaluate(report: Mapping[str, Any]) -> list[str]:
    result = report["result"]
    chosen = _chosen(result)
    if chosen is None:
        verdict = f"No admissible share: {result['blocking_reason']}"
    else:
        verdict = f"Smallest admissible share: {_share(chosen)}"
    return [verdict, *_curve_lines(report["inputs"]), *_evaluation_lines(result, report["request"])]


_FORMATTERS = {"plan": _format_plan, "admit": _format_admit, "evaluate": _format_evaluate}
