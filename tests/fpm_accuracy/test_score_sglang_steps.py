# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SGLang step scoring: phases, outcomes, pooled errors, gates, shard reading and splitting."""

import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

import scripts.fpm_accuracy.build_sglang_step_shards as builder
import scripts.fpm_accuracy.score_sglang_steps as scorer


def fpm(*, prefill=0, decode=0, wall_ms=10.0, tokens=0, kv=0, decode_kv=0, **extra):
    """A recorded step; a prefill carries its per-request cached prefixes (``past_kv_lengths``) like a hook capture."""
    if prefill and "past_kv_lengths" not in extra:
        extra["past_kv_lengths"] = [0] * prefill
    scheduled = {
        "num_prefill_requests": prefill,
        "sum_prefill_tokens": tokens,
        "var_prefill_length": 0.0,
        "sum_prefill_kv_tokens": kv,
        "num_decode_requests": decode,
        "sum_decode_kv_tokens": decode_kv,
        "var_decode_kv_tokens": 0.0,
        **extra,
    }
    return {"wall_time": wall_ms / 1e3, "scheduled_requests": scheduled}


class Ratio:
    """Predicts ``ratio * 10 ms`` and remembers every query it was asked."""

    def __init__(self, ratio=1.0, refuse=None):
        self.ratio, self.refuse, self.queries = ratio, refuse, []

    def estimate_forward_pass_time_ms(self, metrics):
        (query,) = metrics
        self.queries.append(query)
        if self.refuse and self.refuse(query):
            raise ValueError("no silicon data")
        return self.ratio * 10.0


def rounds(rows):
    """The step rows, without the verify, draft and draft-extend parts of speculative rounds."""
    return [r for r in rows if "iteration_phase" not in r]


def test_classify_names_each_phase_and_skips_idle():
    assert scorer.classify(fpm(prefill=1)) == "prefill"
    assert scorer.classify(fpm(decode=3)) == "decode"
    assert scorer.classify(fpm(prefill=1, decode=3)) == "mixed"
    assert scorer.classify(fpm()) is None


def test_decode_packs_the_verification_width_but_a_mixed_step_keeps_its_one_token_decode():
    decode = scorer.query(fpm(decode=2, decode_kv=100), 4)["scheduled_requests"]
    assert (decode["num_decode_requests"], decode["sum_decode_kv_tokens"]) == (8, 400)
    mixed = fpm(
        prefill=2,
        decode=3,
        tokens=500,
        kv=900,
        decode_kv=60,
        past_kv_lengths=[10, 20, 5, 5, 5],
    )
    unpacked = scorer.query(mixed, 4)["scheduled_requests"]
    assert (unpacked["num_decode_requests"], unpacked["sum_decode_kv_tokens"]) == (
        3,
        60,
    )
    assert unpacked["sum_prefill_kv_tokens"] == 30
    assert not any(isinstance(value, list) for value in unpacked.values())


def test_every_outcome_is_counted_and_none_becomes_a_zero():
    records = [
        fpm(decode=1, decode_kv=10),
        fpm(),
        fpm(decode=1, decode_kv=10, wall_ms=0.0),
        fpm(prefill=1, tokens=100),
    ]
    estimator = Ratio(1.2, refuse=lambda q: q["scheduled_requests"]["num_prefill_requests"] > 0)
    rows = scorer.score_window(estimator, records, 1, drop_shifted=False)
    assert [(r["phase"], r["status"]) for r in rows] == [
        ("decode", "scored"),
        ("decode", "invalid"),
        ("prefill", "unavailable"),
    ]
    assert rows[0]["predicted_ms"] == pytest.approx(12.0)
    assert rows[2]["reason"].startswith("ValueError")
    zero = scorer.score_window(Ratio(0.0), [fpm(decode=1, decode_kv=1)], 1, drop_shifted=False)
    assert zero[0]["status"] == "unavailable"


def test_a_decode_step_recorded_at_another_verify_width_is_invalid_not_repriced():
    records = [
        fpm(decode=2, decode_kv=8, spec_num_draft_tokens=4),
        fpm(decode=2, decode_kv=8, spec_num_draft_tokens=6),
        fpm(prefill=1, tokens=64, spec_num_draft_tokens=6),
    ]
    rows = rounds(scorer.score_window(Ratio(), records, 4, drop_shifted=False))
    assert [r["status"] for r in rows] == ["scored", "invalid", "scored"]
    assert "verify width 6" in rows[1]["reason"]
    plain = scorer.score_window(
        Ratio(),
        [fpm(decode=2, decode_kv=8, spec_num_draft_tokens=4)],
        1,
        drop_shifted=False,
    )
    assert plain[0]["status"] == "invalid"


def test_shifted_steps_are_dropped_by_the_target_category_of_their_own_mode():
    speculative = [
        fpm(decode=1, decode_kv=5, device_time_s_by_category={"target_verify": 0.01}),
        fpm(decode=1, decode_kv=5, device_time_s_by_category={"eagle_draft": 0.002}),
        fpm(decode=1, decode_kv=5, device_time_s_by_category={"target_verify": 0.01}),
    ]
    rows = rounds(scorer.score_window(Ratio(), speculative, 4, drop_shifted=True))
    assert [r["status"] for r in rows] == ["dropped", "dropped", "scored"]
    unfiltered = rounds(scorer.score_window(Ratio(), speculative, 4, drop_shifted=False))
    assert [r["status"] for r in unfiltered] == ["scored"] * 3
    # A plain decode times under "decode" and a prefill under "extend": neither is a shifted step.
    plain = [
        fpm(decode=1, decode_kv=5, device_time_s_by_category={"decode": 0.01}),
        fpm(prefill=1, tokens=64, device_time_s_by_category={"extend": 0.01}),
    ]
    assert [r["status"] for r in scorer.score_window(Ratio(), plain, 1, drop_shifted=True)] == ["scored", "scored"]
    misplaced = [
        *plain,
        fpm(prefill=1, tokens=64, device_time_s_by_category={"decode": 0.01}),
    ]
    assert scorer.shifted(misplaced, speculative=False) == [False, True, True]


class WithParts(Ratio):
    """An estimator that also breaks a decode query into named operations."""

    def estimate_forward_pass_detailed(self, metrics):
        decode = {
            "generation_qsa": 6.0,
            "generation_moe": 2.0,
            "draft_mtp_decode_qsa": 1.5,
            "draft_mtp_extend_qsa": 0.5,
        }
        prefill = {"context_qsa": 40.0, "context_moe": 8.0, "draft_mtp_prefill_qsa": 2.0}
        names = prefill if metrics[0]["scheduled_requests"]["num_prefill_requests"] else decode
        operations = [{"name": n, "latency_ms": v, "source": "silicon"} for n, v in names.items()]
        return {"max_rank": 0, "ranks": [{"operations": operations}]}


def test_a_scored_speculative_round_adds_verify_draft_and_draft_extend_parts():
    categories = {
        "target_verify": 0.008,
        "eagle_draft": 0.002,
        "eagle_draft_extend": 0.0004,
    }
    record = fpm(
        decode=2,
        decode_kv=40,
        spec_num_draft_tokens=4,
        device_time_s_by_category=categories,
    )
    rows = scorer.score_window(WithParts(), [record], 4, drop_shifted=False)
    assert [(r["level"], r["phase"]) for r in rows if "iteration_phase" not in r] == [("iteration", "decode")]
    parts = {r["phase"]: r for r in rows if "iteration_phase" in r}
    assert {p: parts[p]["status"] for p in parts} == {
        "verify": "scored",
        "draft": "scored",
        "draft_extend": "scored",
    }
    assert (parts["verify"]["measured_ms"], parts["verify"]["predicted_ms"]) == (
        pytest.approx(8.0),
        8.0,
    )
    assert (parts["draft"]["measured_ms"], parts["draft"]["predicted_ms"]) == (
        pytest.approx(2.0),
        1.5,
    )
    assert parts["draft_extend"]["predicted_ms"] == 0.5
    # No breakdown from the estimator, or no recorded category: the part is reported, not scored.
    plain = {
        r["phase"]: r for r in scorer.score_window(Ratio(), [record], 4, drop_shifted=False) if "iteration_phase" in r
    }
    assert plain["verify"]["status"] == "unavailable"
    assert plain["verify"]["reason"] == "prediction_unsupported:mtp_phase_breakdown"
    bare = fpm(decode=2, decode_kv=40, spec_num_draft_tokens=4)
    missing = [r for r in scorer.score_window(WithParts(), [bare], 4, drop_shifted=False) if "iteration_phase" in r]
    assert {r["status"] for r in missing} == {"invalid"}
    # A plain decode has no parts.
    assert not [r for r in scorer.score_window(WithParts(), [record], 1, drop_shifted=False) if "iteration_phase" in r]
    override = scorer.score_window(
        WithParts(),
        [record],
        4,
        drop_shifted=False,
        phase_ops={"decode:verify": "generation_qsa", "decode:draft": "(generation_moe|draft_.*_decode_)"},
    )
    moved = {r["phase"]: r["predicted_ms"] for r in override if "iteration_phase" in r}
    assert (moved["verify"], moved["draft"]) == (6.0, 3.5)  # generation_moe moved from verify to draft
    # An override that leaves an operation (the draft decode here) without a phase is refused, not under-priced; one
    # that gives an operation to two phases is refused, not counted twice.
    leaving = scorer.score_window(
        WithParts(), [record], 4, drop_shifted=False, phase_ops={"decode:draft": "generation_moe"}
    )
    assert {r["reason"] for r in leaving if "iteration_phase" in r} == {"prediction_unsupported:ambiguous_operations"}
    gap = scorer.score_window(WithParts(), [record], 4, drop_shifted=False, phase_ops={"decode:draft": "nothing_"})
    gap_rows = [r for r in gap if "iteration_phase" in r]
    assert sorted((r["phase"], r["status"]) for r in gap_rows) == [  # every forward pass is reported, none omitted
        ("draft", "unavailable"),
        ("draft_extend", "unavailable"),
        ("verify", "unavailable"),
    ]
    assert {r["reason"] for r in gap_rows} <= {
        "prediction_unsupported:unassigned_operations",
        "prediction_unsupported:mtp_phase_breakdown",
    }
    assert scorer.parse_phase_ops(["decode:draft=x_.*"]) == {"decode:draft": "x_.*"}
    with pytest.raises(ValueError):
        scorer.parse_phase_ops(["draft=x"])


def test_a_speculative_prefill_forward_is_the_extend_category_priced_with_the_draft_prefill_ops():
    record = fpm(prefill=1, tokens=64, spec_num_draft_tokens=4, device_time_s_by_category={"extend": 0.05})
    rows = scorer.score_window(WithParts(), [record], 4, drop_shifted=False)
    iteration = [r for r in rows if "iteration_phase" not in r]
    assert [(r["level"], r["phase"], r["status"]) for r in iteration] == [("iteration", "prefill", "scored")]
    (forward,) = [r for r in rows if "iteration_phase" in r]
    assert (forward["level"], forward["phase"], forward["iteration_phase"]) == ("forward", "prefill", "prefill")
    # context_ (40 + 8) plus draft_mtp_prefill_ (2): the draft extend runs on the target's timer.
    assert (forward["measured_ms"], forward["predicted_ms"]) == (pytest.approx(50.0), 50.0)
    assert forward["num_tokens"] == 64
    # Without speculation one iteration is one forward pass.
    (plain,) = scorer.score_window(WithParts(), [fpm(prefill=1, tokens=64)], 1, drop_shifted=False)
    assert (plain["level"], plain["phase"]) == ("forward", "prefill")


def test_the_forward_passes_of_an_unscored_iteration_are_reported_not_omitted():
    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004}
    good = fpm(decode=2, decode_kv=40, spec_num_draft_tokens=4, device_time_s_by_category=categories)
    wrong_width = fpm(decode=2, decode_kv=40, spec_num_draft_tokens=6, device_time_s_by_category=categories)

    class Refusing(WithParts):
        def estimate_forward_pass_time_ms(self, metrics):
            raise ValueError("no silicon data")

    rows = scorer.score_window(Refusing(), [good], 4, drop_shifted=False)
    forward = [r for r in rows if "iteration_phase" in r]
    assert [(r["phase"], r["status"]) for r in forward] == [
        ("verify", "unavailable"),
        ("draft", "unavailable"),
        ("draft_extend", "unavailable"),
    ]
    assert forward[0]["measured_ms"] == pytest.approx(8.0) and forward[0]["reason"].startswith("ValueError")
    invalid = [
        r for r in scorer.score_window(WithParts(), [wrong_width], 4, drop_shifted=False) if "iteration_phase" in r
    ]
    assert {r["status"] for r in invalid} == {"invalid"} and len(invalid) == 3
    assert [r["num_tokens"] for r in invalid] == [8, 4, 8]  # verify 2x4, draft 2x(4-2), draft extend 2x4


def test_a_decode_gate_is_refused_with_speculation_and_a_gated_phase_without_steps_is_pending(tmp_path, monkeypatch):
    write_shard(tmp_path, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 40)
    config = tmp_path / "timing.json"
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: Ratio())
    base = ["score", "--shards", str(tmp_path), "--timing-config", str(config), "--cell", "a"]
    config.write_text(json.dumps({"nextn": 3, "fallback_policy": "deny", "estimation_mode": "op_level"}))
    with pytest.raises(ValueError, match="decode gate"):
        scorer.main([*base, "--gate", "decode=5", "--out", str(tmp_path / "r.json")])
    config.write_text(json.dumps({"nextn": 0, "fallback_policy": "deny", "estimation_mode": "op_level"}))
    out = tmp_path / "r.json"
    scorer.main([*base, "--gate", "decode=5", "--gate", "mixed=10", "--out", str(out)])
    phases = json.loads(out.read_text())["phases"]
    assert phases["decode"]["verdict"] in ("pass", "fail")
    assert phases["mixed"]["verdict"] == "pending evidence" and phases["mixed"]["eligible"] == 0


def test_merge_refuses_results_of_another_schema(tmp_path):
    old = tmp_path / "old.json"
    old.write_text(
        json.dumps({"schema": "aisim.sglang-step-accuracy/v1", "label": "a", "seeds": [7], "window": "profiling"})
    )
    with pytest.raises(ValueError, match="schema"):
        scorer.main(["merge", "--result", str(old), "--label", "x", "--out", str(tmp_path / "m.json")])


def test_records_received_inside_an_event_interval_are_dropped_with_their_reason(tmp_path):
    path = write_shard(tmp_path, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 4)  # received at 100 .. 103
    intervals = [{"start": 100.5, "end": 102.5, "reason": "late kernel load"}]
    skip = scorer.skip_reasons(scorer.read_shard_times(path), intervals)
    assert skip == [None, "late kernel load", "late kernel load", None]
    rows = scorer.score_window(Ratio(), scorer.read_shard(path), 1, drop_shifted=False, skip=skip)
    assert [(r["status"], r.get("reason")) for r in rows] == [
        ("scored", None),
        ("dropped", "late kernel load"),
        ("dropped", "late kernel load"),
        ("scored", None),
    ]
    # In a speculative iteration the forward passes inherit the drop.
    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004}
    record = fpm(decode=2, decode_kv=40, spec_num_draft_tokens=4, device_time_s_by_category=categories)
    forward = [
        r
        for r in scorer.score_window(WithParts(), [record], 4, drop_shifted=False, skip=["late kernel load"])
        if "iteration_phase" in r
    ]
    assert {r["status"] for r in forward} == {"dropped"} and len(forward) == 3


def test_summary_is_mape_with_standard_error_and_pools_exactly():
    rows = [
        {"status": "scored", "measured_ms": 10.0, "predicted_ms": p, "accept_length": a}
        for p, a in ((11.0, 2.0), (8.0, 3.0), (10.0, None), (13.0, 2.5))
    ]
    one = scorer.summarize(rows + [{"status": "unavailable", "measured_ms": 1.0, "predicted_ms": None}])
    errors = [10.0, 20.0, 0.0, 30.0]
    mape = sum(errors) / 4
    se = math.sqrt(sum((e - mape) ** 2 for e in errors) / 3 / 4)
    assert (one["scored"], one["eligible"], one["unavailable"]) == (4, 5, 1)
    assert one["mape"] == pytest.approx(mape) and one["se"] == pytest.approx(se)
    assert one["signed_bias"] == pytest.approx((10 - 20 + 0 + 30) / 4)
    assert one["mean_accept_length"] == pytest.approx(2.5)
    first, second = scorer.summarize(rows[:2]), scorer.summarize(rows[2:])
    pooled = scorer.pool([first, second])
    assert pooled["mape"] == pytest.approx(mape) and pooled["se"] == pytest.approx(se)


def test_a_phase_passes_up_to_its_gate_plus_one_point_and_reports_the_nominal_gate():
    ok = {"mape": 5.9, "scored": 40, "unavailable": 0, "coverage": 1.0}
    assert scorer.verdict(ok, 5.0, 30) == "pass"
    assert scorer.verdict({**ok, "mape": 6.1}, 5.0, 30) == "fail"
    assert scorer.verdict({**ok, "mape": 1.0, "scored": 5}, 5.0, 30) == "pending evidence"
    assert scorer.verdict({**ok, "mape": None, "scored": 0, "coverage": None}, 5.0, 1) == "pending evidence"
    assert scorer.verdict(ok, None, 30) == "measured, no threshold"
    assert scorer.gate_fields(ok, 5.0) == {
        "gate_percent": 5.0,
        "pass_line_percent": 6.0,
        "within_nominal_gate": False,
    }
    assert scorer.gate_fields({"mape": 4.0}, 5.0)["within_nominal_gate"] is True
    assert scorer.gate_fields(ok, None)["pass_line_percent"] is None
    assert scorer.parse_gates(["decode=5", "prefill=10"]) == {
        "decode": 5.0,
        "prefill": 10.0,
    }
    with pytest.raises(ValueError):
        scorer.parse_gates(["warm=1"])


def write_shard(root, seed, conc, window, records):
    path = root / "step-capture" / f"seed{seed}" / f"c{conc}" / f"{window}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    # no time in the gzip header: two writes of the same rows are the same bytes, whichever second they happen in
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        for index, record in enumerate(records):
            line = json.dumps({"sequence": index, "received_unix_s": 100.0 + index, "fpm": record}) + "\n"
            stream.write(line.encode())
    return path


def test_shards_filter_seed_and_window_and_verify_every_listed_hash(tmp_path):
    held = write_shard(tmp_path, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)])
    write_shard(tmp_path, 42, 8, "profiling", [fpm(decode=1, decode_kv=3)])
    write_shard(tmp_path, 7, 8, "warmup", [fpm(decode=1, decode_kv=3)])
    assert [(s, c, p.name) for s, c, p in scorer.shards(tmp_path, {7}, "profiling")] == [(7, 8, "profiling.jsonl.gz")]
    manifest_path = tmp_path / "step-capture" / "manifest-run.json"
    relative = "step-capture/seed7/c8/profiling.jsonl.gz"
    manifest_path.write_text(json.dumps({"shards": [{"path": relative, "sha256": "0" * 64}]}))
    with pytest.raises(ValueError, match="checksum mismatch"):
        scorer.shards(tmp_path, {7}, "profiling")
    manifest_path.write_text(json.dumps({"shards": [{"path": relative, "sha256": scorer.sha256_file(held)}]}))
    assert len(scorer.shards(tmp_path, {7}, "profiling")) == 1
    # An envelope manifest names shards under the configuration root; the tail identifies them.
    envelope = {
        "artifacts": [
            {
                "artifact_id": relative,
                "path": "data/fpm/m/" + relative,
                "sha256": "1" * 64,
            }
        ]
    }
    (tmp_path / "aisim-manifest.json").write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="Manifests disagree"):
        scorer.shards(tmp_path, {7}, "profiling")
    (tmp_path / "aisim-manifest.json").unlink()
    write_shard(tmp_path, 7, 16, "profiling", [fpm(decode=1, decode_kv=3)])
    with pytest.raises(ValueError, match="not listed in any manifest"):
        scorer.shards(tmp_path, {7}, "profiling")
    with pytest.raises(ValueError, match="No profiling shards"):
        scorer.shards(tmp_path, {99}, "profiling")


def test_score_command_reports_phases_bins_gates_and_guards_merging(tmp_path, monkeypatch):
    records = (
        [fpm(decode=2, decode_kv=50, wall_ms=10.0)] * 40
        + [fpm(prefill=1, tokens=2000, kv=0, wall_ms=10.0)] * 31
        + [fpm()]
    )
    write_shard(tmp_path, 7, 8, "profiling", records)
    write_shard(tmp_path, 42, 8, "profiling", [fpm(decode=2, decode_kv=50, wall_ms=100.0)])
    config = tmp_path / "timing.json"
    config.write_text(json.dumps({"nextn": 0, "estimation_mode": "op_level", "fallback_policy": "deny"}))
    estimator = Ratio(1.08)
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: estimator)
    out = tmp_path / "result.json"
    base = ["score", "--shards", str(tmp_path), "--timing-config", str(config)]
    gates = ["--gate", "decode=5", "--gate", "prefill=10"]
    assert (
        scorer.main(
            [
                *base,
                *gates,
                "--cell",
                "cell-a",
                "--out",
                str(out),
                "--pairs-out",
                str(tmp_path / "p.gz"),
            ]
        )
        == 0
    )
    result = json.loads(out.read_text())
    assert result["seeds"] == [7] and {"prefill", "decode"} <= set(result["phases"])
    assert result["phases"]["decode"]["verdict"] == "fail" and result["phases"]["decode"]["mape"] == pytest.approx(8.0)
    assert result["phases"]["prefill"]["verdict"] == "pass"
    assert {b["bin"] for b in result["bins"]} == {
        "decode_requests <=2",
        "prefill_tokens <=4096",
    }
    assert estimator.queries[0]["scheduled_requests"]["num_decode_requests"] == 2  # width 1: not packed
    with gzip.open(tmp_path / "p.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 71 and {r["window"] for r in rows} == {"profiling"}
    # The result names the pairs file it wrote, byte for byte.
    assert result["outputs"] == {"pairs_sha256": scorer.sha256_file(tmp_path / "p.gz"), "pairs_rows": 71}

    second, diagnostic, merged = (
        tmp_path / "second.json",
        tmp_path / "diagnostic.json",
        tmp_path / "merged.json",
    )
    other = tmp_path / "other"
    write_shard(other, 7, 8, "profiling", [fpm(decode=2, decode_kv=50, wall_ms=10.0)] * 40)
    scorer.main(
        ["score", "--shards", str(other), "--timing-config", str(config), "--cell", "cell-b", "--out", str(second)]
    )
    scorer.main([*base, "--cell", "cell-c", "--seeds", "42", "--out", str(diagnostic)])
    scorer.main(
        [
            "merge",
            "--result",
            str(out),
            "--result",
            str(second),
            "--label",
            "sku",
            "--out",
            str(merged),
        ]
    )
    pooled = json.loads(merged.read_text())
    assert pooled["seeds"] == [7] and pooled["phases"]["decode"]["scored"] == 80
    assert pooled["phases"]["decode"]["mape"] == pytest.approx(8.0)
    # A gated phase that no input has is pending, as in `score`; an earlier merge is not an input.
    gated = tmp_path / "gated.json"
    scorer.main(
        [
            "merge",
            "--result",
            str(out),
            "--result",
            str(second),
            "--label",
            "g",
            "--gate",
            "mixed=10",
            "--out",
            str(gated),
        ]
    )
    assert json.loads(gated.read_text())["phases"]["mixed"]["verdict"] == "pending evidence"
    with pytest.raises(ValueError, match="not an earlier merge"):
        scorer.main(["merge", "--result", str(merged), "--label", "y", "--out", str(tmp_path / "y.json")])
    # The same shard scored under two labels would be pooled twice.
    same = tmp_path / "same.json"
    scorer.main([*base, "--cell", "cell-d", "--out", str(same)])
    with pytest.raises(ValueError, match="count it twice"):
        scorer.main(["merge", "--result", str(out), "--result", str(same), "--label", "z", "--out", str(merged)])
    with pytest.raises(ValueError, match="Duplicate cell labels"):
        scorer.main(
            [
                "merge",
                "--result",
                str(out),
                "--result",
                str(out),
                "--label",
                "x",
                "--out",
                str(merged),
            ]
        )
    with pytest.raises(ValueError, match="different seeds"):
        scorer.main(
            [
                "merge",
                "--result",
                str(out),
                "--result",
                str(diagnostic),
                "--label",
                "x",
                "--out",
                str(merged),
            ]
        )
    with pytest.raises(ValueError, match="not held-out"):
        scorer.main(["merge", "--result", str(diagnostic), "--label", "x", "--out", str(merged)])
    scorer.main(
        [
            "merge",
            "--result",
            str(diagnostic),
            "--label",
            "x",
            "--allow-diagnostic",
            "--out",
            str(merged),
        ]
    )


def test_attention_data_parallel_configs_are_rejected_until_ranks_are_joined(tmp_path, monkeypatch):
    write_shard(tmp_path, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)])
    config = tmp_path / "timing.json"
    config.write_text(
        json.dumps({"nextn": 0, "attention_dp": 2, "fallback_policy": "deny", "estimation_mode": "op_level"})
    )
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: Ratio())
    command = [
        "score",
        "--shards",
        str(tmp_path),
        "--timing-config",
        str(config),
        "--cell",
        "a",
    ]
    with pytest.raises(ValueError, match="attention_dp"):
        scorer.main([*command, "--out", str(tmp_path / "r.json")])


CLIENT_LOG = """\
10:00:00.000 INFO Credit phase start: warmup
10:20:00.000 INFO Credit phase start: profiling
10:50:00.000 INFO PhaseRecordsStats(phase_name='profiling', start_ns=1200000000000, requests_end_ns=3000000000000)
"""


def make_run(tmp_path, times):
    run = tmp_path / "run"
    (run / "s7").mkdir(parents=True)
    (run / "s7" / "benchmark.log").write_text(CLIENT_LOG)
    (run / "point.sh").write_text("POINT_ID=447794\nSKU=h200\nTP=2\nEP=2\nGPUS=2\nCONC=8\n")
    with (run / "fpm.jsonl").open("w") as stream:
        for index, (t, wall, busy) in enumerate(times):
            record = fpm(decode=1 if busy else 0, decode_kv=2 if busy else 0) | {"wall_time": wall}
            stream.write(json.dumps({"sequence": index, "received_unix_s": t, "fpm": record}) + "\n")
    return run


def test_builder_splits_windows_and_counts_what_it_does_not_keep(tmp_path):
    # before the warm-up, warm-up, profiling, busy with no wall time, idle heartbeat, after the end
    times = [
        (-5.0, 1.0, True),
        (10.0, 1.0, True),
        (1500.0, 1.0, True),
        (2000.0, 0.0, True),
        (2100.0, 0.0, False),
    ]
    run = make_run(tmp_path, [*times, (3001.0, 1.0, True)])
    assert builder.client_windows(run / "s7" / "benchmark.log") == (0.0, 1200.0, 3000.0)
    summary = builder.build(run, tmp_path / "out")
    assert {(s["window"], s["records"]) for s in summary["shards"]} == {
        ("warmup", 1),
        ("profiling", 2),
    }
    assert summary["idle_records_dropped"] == 1 and summary["busy_records_outside_windows"] == 2
    assert summary["conc"] == "8"
    shard = tmp_path / "out" / "step-capture" / "seed7" / "c8" / "profiling.jsonl.gz"
    rows = scorer.score_window(Ratio(), scorer.read_shard(shard), 1, drop_shifted=False)
    assert [r["status"] for r in rows] == [
        "scored",
        "invalid",
    ]  # the zero wall time is reported, not hidden
    with pytest.raises(FileExistsError):
        builder.build(run, tmp_path / "out")


def test_builder_splits_several_tiers_of_one_server_by_concurrency_and_seed(tmp_path):
    run = tmp_path / "run"
    logs = {
        "c8-s7": CLIENT_LOG,  # windows 0 / 1200 / 3000
        "c1-s7": (
            "11:00:00.000 INFO Credit phase start: warmup\n11:05:00.000 INFO Credit phase start: profiling\n"
            "11:30:00.000 INFO PhaseRecordsStats(phase_name='profiling', start_ns=4000000000000, "
            "requests_end_ns=5000000000000)\n"
        ),  # windows 3700 / 4000 / 5000
    }
    for name, text in logs.items():
        (run / name).mkdir(parents=True)
        (run / name / "benchmark.log").write_text(text)
    (run / "point.sh").write_text("POINT_ID=447794\nSKU=h200\nTP=2\nEP=2\nGPUS=2\nCONC=8\n")
    with (run / "fpm.jsonl").open("w") as stream:
        for index, t in enumerate([10.0, 1500.0, 3800.0, 4500.0, 4600.0, 6000.0]):
            record = fpm(decode=1, decode_kv=2)
            stream.write(json.dumps({"sequence": index, "received_unix_s": t, "fpm": record}) + "\n")
    summary = builder.build(run, tmp_path / "out")
    shards = {(x["concurrency"], x["seed"], x["window"]): x["records"] for x in summary["shards"]}
    assert shards == {(8, 7, "warmup"): 1, (8, 7, "profiling"): 1, (1, 7, "warmup"): 1, (1, 7, "profiling"): 2}
    assert summary["busy_records_outside_windows"] == 1
    assert (tmp_path / "out" / "step-capture" / "seed7" / "c1" / "profiling.jsonl.gz").is_file()


def test_builder_refuses_overlapping_tiers_and_repeated_tier_directories(tmp_path):
    run = tmp_path / "overlap"
    for name in ("c8-s7", "c1-s7"):
        (run / name).mkdir(parents=True)
        (run / name / "benchmark.log").write_text(CLIENT_LOG)  # the same windows twice
    (run / "point.sh").write_text("POINT_ID=1\nCONC=8\n")
    (run / "fpm.jsonl").write_text("")
    with pytest.raises(ValueError, match="Tier windows overlap"):
        builder.build(run, tmp_path / "out1")
    legacy = tmp_path / "legacy"
    for name in ("c8-s7", "s7"):
        (legacy / name).mkdir(parents=True)
        (legacy / name / "benchmark.log").write_text(CLIENT_LOG)
    (legacy / "point.sh").write_text("POINT_ID=1\nCONC=8\n")
    (legacy / "fpm.jsonl").write_text("")
    with pytest.raises(ValueError, match="two tier directories"):
        builder.build(legacy, tmp_path / "out2")


def test_builder_rejects_unusable_runs_with_clear_errors(tmp_path):
    (tmp_path / "s7").mkdir()
    (tmp_path / "s7" / "benchmark.log").write_text("10:00:00.000 INFO Credit phase start: warmup\n")
    (tmp_path / "fpm.jsonl").write_text("")
    (tmp_path / "point.sh").write_text("CONC=1\n")
    with pytest.raises(ValueError, match="No finished AgentX profiling window"):
        builder.build(tmp_path, tmp_path / "out")
    (tmp_path / "point.sh").write_text("SKU=h200\n")
    with pytest.raises(ValueError, match="does not define CONC"):
        builder.build(tmp_path, tmp_path / "out")
    log = tmp_path / "bad.log"
    log.write_text(
        "Credit phase start: warmup\nCredit phase start: profiling\n"
        "PhaseRecordsStats(phase_name='profiling', start_ns=1, requests_end_ns=2)\n"
    )
    with pytest.raises(ValueError, match="HH:MM:SS"):
        builder.client_windows(log)


def test_a_phase_the_predictor_cannot_price_is_not_judged_on_the_few_steps_it_could():
    def counts(scored, unavailable, mape=1.0):
        summary = {"scored": scored, "unavailable": unavailable, "mape": mape}
        return {**summary, "coverage": scorer.coverage(summary)}

    assert scorer.coverage({"scored": 0, "unavailable": 0}) is None
    assert scorer.verdict(counts(0, 10000, None), 5.0, 30) == "unsupported"  # nothing priced of 10000
    assert scorer.verdict(counts(10, 10, 1.0), 5.0, 30) == "pending evidence"  # too few of either
    assert scorer.verdict(counts(40, 9960, 1.0), 5.0, 30) == "incomplete"  # 0.4 % priced would otherwise pass
    assert scorer.verdict(counts(950, 50, 1.0), 5.0, 30) == "pass"  # 95 % priced
    assert scorer.verdict(counts(949, 51, 9.0), 5.0, 30) == "incomplete"
    rows = [{"status": s, "predicted_ms": 1.0, "measured_ms": 1.0} for s in ("scored", "unavailable", "dropped")]
    summary = scorer.summarize(rows)
    assert summary["coverage"] == 0.5  # dropped and invalid steps are not predictor failures
    assert scorer.pool([summary, summary])["coverage"] == 0.5


def test_operations_that_match_no_phase_make_the_forward_passes_unavailable():
    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004}
    record = fpm(decode=2, decode_kv=40, spec_num_draft_tokens=4, device_time_s_by_category=categories)

    class Extra(WithParts):
        def __init__(self, extra_ms):
            super().__init__()
            self.extra_ms = extra_ms

        def estimate_forward_pass_detailed(self, metrics):
            detail = super().estimate_forward_pass_detailed(metrics)
            detail["ranks"][0]["operations"].append({"name": "new_op_gemm", "latency_ms": self.extra_ms})
            return detail

    parts = lambda est: {
        r["phase"]: r for r in scorer.score_window(est, [record], 4, drop_shifted=False) if "iteration_phase" in r
    }
    unmatched = parts(Extra(5.0))  # 5 of 15 ms belong to no forward pass
    assert {r["status"] for r in unmatched.values()} == {"unavailable"}
    assert unmatched["verify"]["reason"] == "prediction_unsupported:unassigned_operations"
    # Any operation without a phase counts, however small: 0.05 of 10.05 ms would under-price draft_extend by 10 %.
    small = parts(Extra(0.05))
    assert {r["status"] for r in small.values()} == {"unavailable"}
    assert {r["status"] for r in parts(Extra(0.0)).values()} == {"scored"}


def test_iteration_operations_count_toward_the_iteration_and_no_forward_pass():
    """``iteration_*`` operations price a decode iteration's work between the forwards' device timers: the iteration
    row holds them, every forward pass is priced as without them, and none becomes unassigned."""
    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004}
    record = fpm(decode=2, decode_kv=40, spec_num_draft_tokens=4, device_time_s_by_category=categories)

    class Between(WithParts):
        def __init__(self, names):
            super().__init__()
            self.names = names

        def estimate_forward_pass_time_ms(self, metrics):
            return super().estimate_forward_pass_time_ms(metrics) + 0.5 * len(self.names)

        def estimate_forward_pass_detailed(self, metrics):
            detail = super().estimate_forward_pass_detailed(metrics)
            detail["ranks"][0]["operations"] += [{"name": name, "latency_ms": 0.5} for name in self.names]
            return detail

    def score(estimator, **kwargs):
        rows = scorer.score_window(estimator, [record], 4, drop_shifted=False, **kwargs)
        return {r["phase"]: r for r in rows}

    base = score(WithParts())
    between = score(Between(["iteration_verify_post_sampling", "iteration_host_idle"]))
    for phase in ("verify", "draft", "draft_extend"):
        assert between[phase]["status"] == "scored"
        assert between[phase]["predicted_ms"] == base[phase]["predicted_ms"]
    assert between["decode"]["predicted_ms"] == base["decode"]["predicted_ms"] + 1.0
    # Only a decode iteration has them; a forward pass pattern that also takes one makes it ambiguous.
    taken = score(Between(["iteration_host_idle"]), phase_ops={"decode:verify": "(generation_|iteration_)"})
    assert {taken[p]["reason"] for p in ("verify", "draft", "draft_extend")} == {
        "prediction_unsupported:ambiguous_operations"
    }
    assert scorer.ITERATION_ONLY == {"decode": r"iteration_"}


def test_a_non_positive_estimate_of_one_forward_pass_is_unavailable_not_invalid():
    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004}
    record = fpm(decode=2, decode_kv=40, spec_num_draft_tokens=4, device_time_s_by_category=categories)

    class Zero(WithParts):
        def estimate_forward_pass_detailed(self, metrics):
            detail = super().estimate_forward_pass_detailed(metrics)
            for op in detail["ranks"][0]["operations"]:
                if op["name"].startswith("draft_mtp_decode"):
                    op["latency_ms"] = 0.0
            return detail

    parts = {
        r["phase"]: r for r in scorer.score_window(Zero(), [record], 4, drop_shifted=False) if "iteration_phase" in r
    }
    assert (parts["draft"]["status"], parts["draft"]["reason"]) == ("unavailable", "estimate is not positive")
    assert parts["verify"]["status"] == "scored"
    with pytest.raises(SystemExit):
        scorer.main(["merge", "--result", "x", "--label", "y", "--min-steps", "0", "--out", "z"])  # needs >= 1


def test_a_missing_wall_time_is_an_invalid_step_not_a_crash():
    record = fpm(decode=1, decode_kv=3)
    del record["wall_time"]
    nulled = fpm(decode=1, decode_kv=3) | {"wall_time": None}
    rows = scorer.score_window(Ratio(), [record, nulled], 1, drop_shifted=False)
    assert [(r["status"], r["measured_ms"]) for r in rows] == [("invalid", None), ("invalid", None)]
    assert "wall_time" in rows[0]["reason"]


def test_event_intervals_are_validated_and_categories_are_read_from_either_place(tmp_path):
    path = tmp_path / "events.json"
    for bad in (
        {"start": 2, "end": 1, "reason": "x"},  # reversed
        {"start": 1, "end": 2, "reason": ""},  # no reason
        {"start": "1", "end": 2, "reason": "x"},  # not a number
        {"end": 2, "reason": "x"},
    ):
        path.write_text(json.dumps([bad]))
        with pytest.raises(ValueError, match="start <= end"):
            scorer.load_intervals(path)
    path.write_text(json.dumps({"start": 1}))
    with pytest.raises(ValueError, match="JSON list"):
        scorer.load_intervals(path)
    path.write_text(json.dumps([{"start": 1, "end": 2, "reason": "x"}]))
    assert scorer.load_intervals(path) == [{"start": 1, "end": 2, "reason": "x"}]
    nested = fpm(decode=1, device_time_s_by_category={"decode": 0.1})
    top = fpm(decode=1) | {"device_time_s_by_category": {"decode": 0.1}}
    assert scorer.categories_of(nested) == scorer.categories_of(top) == {"decode": 0.1}


def test_a_manifest_must_list_the_shards_and_every_listed_shard_must_exist(tmp_path):
    write_shard(tmp_path, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)])
    relative = "step-capture/seed7/c8/profiling.jsonl.gz"
    manifest = tmp_path / "aisim-manifest.json"
    # A manifest that lists other artifacts only would leave every shard unverified.
    manifest.write_text(json.dumps({"artifacts": [{"artifact_id": "collection/summary.json", "sha256": "0" * 64}]}))
    with pytest.raises(ValueError, match="lists no step-capture shard"):
        scorer.shards(tmp_path, {7}, "profiling")
    digest = scorer.sha256_file(tmp_path / relative)
    absent = relative.replace("c8", "c16")
    manifest.write_text(
        json.dumps(
            {"artifacts": [{"artifact_id": relative, "sha256": digest}, {"artifact_id": absent, "sha256": digest}]}
        )
    )
    with pytest.raises(ValueError, match="not on disk"):
        scorer.shards(tmp_path, {7}, "profiling")
    manifest.write_text(json.dumps({"artifacts": [{"artifact_id": relative, "sha256": digest}]}))
    assert len(scorer.shards(tmp_path, {7}, "profiling")) == 1


def test_the_client_window_survives_midnight_between_the_phase_lines(tmp_path):
    log = tmp_path / "benchmark.log"
    log.write_text(
        CLIENT_LOG.replace(
            "10:00:00.000 INFO Credit phase start: warmup", "23:50:00.000 INFO Credit phase start: warmup"
        ).replace("10:20:00.000 INFO Credit phase start: profiling", "00:10:00.000 INFO Credit phase start: profiling")
    )
    warmup_start, start, end = builder.client_windows(log)
    assert (start - warmup_start, end - start) == (1200.0, 1800.0)  # 23:50 -> 00:10 is 20 minutes, not -23 h 40


def score_cell(tmp_path, monkeypatch, name, records, config, *extra, estimator=None):
    """Score ``records`` as one held-out cell under ``tmp_path / name``; returns the result path."""
    root = tmp_path / name
    write_shard(root, 7, 8, "profiling", records)
    timing = root / "timing.json"
    timing.write_text(json.dumps({"fallback_policy": "deny", "estimation_mode": "op_level", **config}))
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: estimator or Ratio())
    out = root / "result.json"
    scorer.main(
        ["score", "--shards", str(root), "--timing-config", str(timing), "--cell", name, *extra, "--out", str(out)]
    )
    return out


def test_a_prefill_without_its_cached_prefixes_is_invalid_and_never_priced():
    no_prefixes = fpm(prefill=1, tokens=64, kv=64, past_kv_lengths=None)
    mixed = fpm(prefill=1, decode=2, tokens=64, kv=64, decode_kv=20, past_kv_lengths=None)
    short = fpm(prefill=2, tokens=64, kv=64, past_kv_lengths=[0])  # one prefix for two requests
    ok = [fpm(decode=1, decode_kv=3), fpm(prefill=1, tokens=64, kv=64)]
    estimator = Ratio()
    rows = scorer.score_window(estimator, [no_prefixes, mixed, short, *ok], 1, drop_shifted=False)
    assert [r["status"] for r in rows] == ["invalid", "invalid", "invalid", "scored", "scored"]
    assert "past_kv_lengths" in rows[0]["reason"]
    assert len(estimator.queries) == 2  # the three steps without prefixes never reached the estimator
    # a pure prefill holds exactly one prefix per request; a mixed step lists its prefill requests first
    over = fpm(prefill=1, tokens=64, kv=70, past_kv_lengths=[6, 100])
    listed = fpm(prefill=1, decode=2, tokens=64, kv=70, decode_kv=20, past_kv_lengths=[6, 50, 60])
    rows = scorer.score_window(Ratio(), [over, listed], 1, drop_shifted=False)
    assert [r["status"] for r in rows] == ["invalid", "scored"]
    # an estimator that reads the capture as recorded (the learned FPM) gets it unchanged
    learned = Ratio()
    (row,) = scorer.score_window(learned, [no_prefixes], 1, drop_shifted=False, op_level=False)
    assert row["status"] == "scored" and learned.queries == [no_prefixes]


def test_a_learned_estimator_is_asked_with_the_capture_as_recorded(tmp_path, monkeypatch):
    estimator = Ratio()
    records = [fpm(prefill=1, tokens=64, kv=70, past_kv_lengths=[6])] * 3
    config = {"nextn": 0, "estimation_mode": "fpm_learned"}
    score_cell(tmp_path, monkeypatch, "learned", records, config, estimator=estimator)
    assert estimator.queries[0]["scheduled_requests"]["past_kv_lengths"] == [6]
    assert estimator.queries[0]["scheduled_requests"]["sum_prefill_kv_tokens"] == 70
    operation = Ratio()
    score_cell(tmp_path, monkeypatch, "operation", records, {"nextn": 0}, estimator=operation)
    assert "past_kv_lengths" not in operation.queries[0]["scheduled_requests"]
    assert operation.queries[0]["scheduled_requests"]["sum_prefill_kv_tokens"] == 6  # the cached prefix only


@pytest.mark.parametrize("key", ["attention_dp", "attention_dp_size"])
def test_attention_data_parallel_is_rejected_under_either_spelling(tmp_path, monkeypatch, key):
    with pytest.raises(ValueError, match="attention_dp"):
        score_cell(tmp_path, monkeypatch, "dp", [fpm(decode=1, decode_kv=3)], {"nextn": 0, key: 2})
    score_cell(tmp_path, monkeypatch, "dp1", [fpm(decode=1, decode_kv=3)], {"nextn": 0, key: 1})


def test_a_gate_on_a_phase_the_configuration_cannot_produce_is_refused(tmp_path, monkeypatch):
    records = [fpm(decode=1, decode_kv=3)]
    with pytest.raises(ValueError, match="mixed gate"):
        score_cell(tmp_path, monkeypatch, "spec", records, {"nextn": 3}, "--gate", "mixed=10")
    with pytest.raises(ValueError, match="draft gate and a verify gate"):
        score_cell(tmp_path, monkeypatch, "plain", records, {"nextn": 0}, "--gate", "verify=5", "--gate", "draft=5")
    out = score_cell(tmp_path, monkeypatch, "ok", records, {"nextn": 3}, "--gate", "verify=5", "--gate", "prefill=10")
    assert set(json.loads(out.read_text())["gates_percent"]) == {"verify", "prefill"}


def test_cells_that_define_phases_or_drop_steps_differently_are_not_pooled(tmp_path, monkeypatch):
    def result(name, wall_ms, *extra):
        records = [fpm(decode=1, decode_kv=3, wall_ms=wall_ms)] * 40
        return score_cell(tmp_path, monkeypatch, name, records, {"nextn": 0}, *extra)

    a, b = result("a", 10.0), result("b", 11.0)
    shifted_off = result("c", 12.0, "--drop-shifted", "off")
    shifted_on = result("d", 13.0, "--drop-shifted", "on")
    patterned = result("e", 14.0, "--mtp-phase-ops", "decode:draft=draft_x_")
    assert set(json.loads(a.read_text())["inputs"]["drop_shifted"].values()) == {False}
    merged = tmp_path / "merged.json"

    def merge(*results, allow=False):
        args = [arg for r in results for arg in ("--result", str(r))]
        scorer.main(["merge", *args, "--label", "m", "--out", str(merged), *(["--allow-diagnostic"] if allow else [])])

    merge(a, b)  # the same settings pool
    for other in (shifted_on, patterned):
        with pytest.raises(ValueError, match="differently"):
            merge(a, other)
        merge(a, other, allow=True)
    with pytest.raises(ValueError, match="differently"):
        merge(shifted_off, shifted_on)
    merge(a, shifted_off)  # without step categories 'auto' also resolves to off


def forward_round(**extra):
    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004, **extra}
    return fpm(decode=2, decode_kv=40, spec_num_draft_tokens=4, device_time_s_by_category=categories)


def test_a_failing_breakdown_is_an_error_with_its_message_and_a_bug_in_its_shape_propagates():
    class Failing(WithParts):
        def estimate_forward_pass_detailed(self, metrics):
            raise RuntimeError("no silicon data for the draft")

    rows = scorer.score_window(Failing(), [forward_round()], 4, drop_shifted=False)
    parts = [r for r in rows if "iteration_phase" in r]
    assert {r["status"] for r in parts} == {"unavailable"}
    assert all(r["reason"] == "RuntimeError: no silicon data for the draft" for r in parts)

    class Reshaped(WithParts):
        def estimate_forward_pass_detailed(self, metrics):
            return {"max_rank": self.rank, "ranks": [{"operations": []}]}  # an index outside the ranks: a bug

        rank = 3

    for rank in (3, -1, True, "0", 1.0):  # a negative index would select the last rank
        Reshaped.rank = rank
        with pytest.raises(IndexError, match="not an index"):
            scorer.score_window(Reshaped(), [forward_round()], 4, drop_shifted=False)


def test_a_forward_pass_without_a_usable_measurement_is_invalid_whatever_the_iteration_outcome():
    class Refusing(WithParts):
        def estimate_forward_pass_time_ms(self, metrics):
            raise ValueError("no silicon data")

    record = forward_round(eagle_draft=0.0)
    del record["scheduled_requests"]["device_time_s_by_category"]["eagle_draft_extend"]
    for estimator in (WithParts(), Refusing()):  # the iteration is scored or unavailable
        rows = scorer.score_window(estimator, [record], 4, drop_shifted=False)
        parts = {r["phase"]: r for r in rows if "iteration_phase" in r}
        assert (parts["draft"]["status"], parts["draft"]["reason"]) == ("invalid", "non-positive forward time")
        assert parts["draft_extend"]["status"] == "invalid" and parts["verify"]["status"] != "invalid"
    # a record dropped as shifted or event-perturbed stays dropped
    dropped = scorer.score_window(WithParts(), [record], 4, drop_shifted=False, skip=["late kernel load"])
    assert {r["status"] for r in dropped if "iteration_phase" in r} == {"dropped"}


def test_the_builder_refuses_a_tier_without_a_finished_window_and_duplicate_tier_directories(tmp_path):
    finished, unfinished = CLIENT_LOG, "10:00:00.000 INFO Credit phase start: warmup\n"
    for layout, logs, match in (
        ("crashed", {"c8-s7": finished, "c16-s7": unfinished}, "No finished AgentX profiling window .*c16-s7"),
        ("legacy", {"c8-s7": finished, "s9": unfinished}, "No finished AgentX profiling window .*s9"),
        ("zeros", {"c08-s7": finished, "c8-s7": finished}, "two tier directories for seed 7 at concurrency 8"),
    ):
        run = tmp_path / layout
        for name, text in logs.items():
            (run / name).mkdir(parents=True)
            (run / name / "benchmark.log").write_text(text)
        (run / "point.sh").write_text("POINT_ID=1\nCONC=8\n")
        (run / "fpm.jsonl").write_text("")
        with pytest.raises(ValueError, match=match):
            builder.build(run, tmp_path / f"out-{layout}")


def test_the_builder_lists_every_window_and_refuses_an_empty_profiling_window(tmp_path):
    run = make_run(tmp_path, [(1500.0, 1.0, True)])  # profiling only: the warm-up window holds no record
    with pytest.raises(ValueError, match="profiling window of seed 7 at concurrency 8 holds no busy record"):
        builder.build(make_run(tmp_path / "empty", [(10.0, 1.0, True)]), tmp_path / "out-empty")
    summary = builder.build(run, tmp_path / "out")
    assert summary["windows"] == [
        {"seed": 7, "concurrency": 8, "window": "warmup", "records": 0},
        {"seed": 7, "concurrency": 8, "window": "profiling", "records": 1},
    ]
    assert [s["window"] for s in summary["shards"]] == ["profiling"]


def test_the_builder_refuses_a_tier_directory_without_a_client_log(tmp_path):
    for layout, missing in (("modern", "c16-s7"), ("legacy", "s9")):
        run = tmp_path / layout
        (run / "c8-s7").mkdir(parents=True)
        (run / "c8-s7" / "benchmark.log").write_text(CLIENT_LOG)
        (run / missing).mkdir()  # the tier started but logged nothing
        (run / "tiers-extra").mkdir()  # not a tier directory
        (run / "point.sh").write_text("POINT_ID=1\nCONC=8\n")
        (run / "fpm.jsonl").write_text("")
        with pytest.raises(ValueError, match=f"Tier directory .*{missing} has no benchmark.log"):
            builder.build(run, tmp_path / f"out-{layout}")


def test_a_rejected_build_leaves_no_discoverable_shard_and_the_output_can_be_reused(tmp_path):
    run = tmp_path / "run"
    logs = {
        "c8-s7": CLIENT_LOG,  # windows 0 / 1200 / 3000
        "c1-s7": (
            "11:00:00.000 INFO Credit phase start: warmup\n11:05:00.000 INFO Credit phase start: profiling\n"
            "11:30:00.000 INFO PhaseRecordsStats(phase_name='profiling', start_ns=4000000000000, "
            "requests_end_ns=5000000000000)\n"
        ),  # windows 3700 / 4000 / 5000
    }
    for name, text in logs.items():
        (run / name).mkdir(parents=True)
        (run / name / "benchmark.log").write_text(text)
    (run / "point.sh").write_text("POINT_ID=1\nCONC=8\n")

    def record(times):
        with (run / "fpm.jsonl").open("w") as stream:
            for index, t in enumerate(times):
                stream.write(
                    json.dumps({"sequence": index, "received_unix_s": t, "fpm": fpm(decode=1, decode_kv=2)}) + "\n"
                )

    out = tmp_path / "out"
    record([10.0, 1500.0, 3800.0])  # the c1 profiling window holds no busy record
    with pytest.raises(ValueError, match="holds no busy record"):
        builder.build(run, out)
    assert not list(out.rglob("*.jsonl.gz")) and not list((out / "step-capture").glob(".staging*"))
    record([10.0, 1500.0, 3800.0, 4500.0])  # a corrected run reuses the same output path
    assert len(builder.build(run, out)["shards"]) == 4
    assert len(list(out.rglob("*.jsonl.gz"))) == 4
    with pytest.raises(FileExistsError):
        builder.build(run, out)  # shards are still never overwritten
    assert not list((out / "step-capture").glob(".staging*"))


def test_shards_of_one_tier_under_two_spellings_are_refused(tmp_path):
    # each alias gets its own fixture, so neither assertion can pass through the other
    seed_alias, conc_alias = tmp_path / "seed", tmp_path / "conc"
    write_shard(seed_alias, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)])
    write_shard(seed_alias, "07", 8, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=11.0)])
    with pytest.raises(ValueError, match="same seed and concurrency"):
        scorer.shards(seed_alias, {7}, "profiling")
    write_shard(conc_alias, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)])
    write_shard(conc_alias, 7, "08", "profiling", [fpm(decode=1, decode_kv=3, wall_ms=11.0)])
    with pytest.raises(ValueError, match="same seed and concurrency"):
        scorer.shards(conc_alias, {7}, "profiling")
    single = tmp_path / "single"
    write_shard(single, "07", "08", "profiling", [fpm(decode=1, decode_kv=3)])
    assert [(s, c) for s, c, _ in scorer.shards(single, {7}, "profiling")] == [(7, 8)]  # one spelling still scores


def test_every_manifest_must_list_a_step_shard_on_its_own(tmp_path):
    shard = write_shard(tmp_path, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)])
    relative = "step-capture/seed7/c8/profiling.jsonl.gz"
    (tmp_path / "step-capture" / "manifest-run.json").write_text(
        json.dumps({"shards": [{"path": relative, "sha256": scorer.sha256_file(shard)}]})
    )
    assert len(scorer.shards(tmp_path, {7}, "profiling")) == 1
    (tmp_path / "aisim-manifest.json").write_text(
        json.dumps({"artifacts": [{"artifact_id": "summary.json", "sha256": "0" * 64}]})
    )
    with pytest.raises(ValueError, match="aisim-manifest.json lists no step-capture shard"):
        scorer.shards(tmp_path, {7}, "profiling")  # the builder manifest must not vouch for it


def test_a_shard_is_parsed_and_hashed_from_one_read_as_utf_8(tmp_path):
    record = fpm(decode=1, decode_kv=3, note="\u0410")  # a Cyrillic capital A in a record
    path = tmp_path / "step-capture" / "seed7" / "c8" / "profiling.jsonl.gz"
    path.parent.mkdir(parents=True)
    line = json.dumps({"sequence": 0, "received_unix_s": 100.0, "fpm": record}, ensure_ascii=False) + "\n"
    path.write_bytes(gzip.compress(line.encode("utf-8")))  # literal UTF-8 bytes, no \\u escape
    assert b"\xd0\x90" in gzip.decompress(path.read_bytes())
    records, times, digest, content = scorer.parse_shard(path.read_bytes())
    assert (
        digest == scorer.sha256_file(path) and times == [100.0] and records[0]["scheduled_requests"]["note"] == "\u0410"
    )
    assert scorer.read_shard(path) == records and scorer.read_shard_times(path) == times


def test_a_record_of_another_fpm_version_is_refused_before_pricing(tmp_path):
    for index, (version, ok) in enumerate(
        [("omitted", True), (1, True), (None, False), (2, False), (True, False), ("1", False)]
    ):
        record = fpm(decode=1, decode_kv=3)
        if version != "omitted":
            record["version"] = version
        path = write_shard(tmp_path / f"v{index}", 7, 8, "profiling", [record])
        if ok:
            assert len(scorer.read_shard(path)) == 1
        else:
            with pytest.raises(ValueError, match="version"):
                scorer.read_shard(path)


def test_non_finite_gates_and_measurements_do_not_break_scoring(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="finite"):
        scorer.parse_gates(["decode=nan"])
    with pytest.raises(ValueError, match="finite"):
        scorer.parse_gates(["decode=inf"])
    assert scorer.parse_gates(["decode=5"]) == {"decode": 5.0}
    records = [fpm(decode=1, decode_kv=3, wall_ms=math.nan), fpm(decode=1, decode_kv=3, wall_ms=math.inf)]
    rows = scorer.score_window(Ratio(), records, 1, drop_shifted=False)
    assert [(r["status"], r["measured_ms"]) for r in rows] == [("invalid", None), ("invalid", None)]
    null_category = forward_round(eagle_draft=None, eagle_draft_extend=math.nan)
    parts = {
        r["phase"]: r
        for r in scorer.score_window(WithParts(), [null_category], 4, drop_shifted=False)
        if "iteration_phase" in r
    }
    assert (parts["draft"]["status"], parts["draft"]["measured_ms"]) == ("invalid", None)
    assert parts["draft_extend"]["status"] == "invalid" and parts["verify"]["status"] == "scored"
    dropped = scorer.score_window(WithParts(), [null_category], 4, drop_shifted=False, skip=["late kernel load"])
    assert {r["status"] for r in dropped if "iteration_phase" in r} == {"dropped"}
    out = score_cell(
        tmp_path,
        monkeypatch,
        "nan",
        [*records, fpm(decode=1, decode_kv=3)],
        {"nextn": 0},
        "--pairs-out",
        str(tmp_path / "p.gz"),
    )
    assert json.loads(out.read_text())["phases"]["decode"]["invalid"] == 2  # the pairs file was written too


def test_cells_that_measure_a_phase_differently_are_not_pooled(tmp_path, monkeypatch):
    plain = score_cell(tmp_path, monkeypatch, "plain", [fpm(decode=1, decode_kv=3, wall_ms=10.0)] * 40, {"nextn": 0})
    speculative = score_cell(
        tmp_path, monkeypatch, "spec", [fpm(decode=1, decode_kv=3, wall_ms=11.0)] * 40, {"nextn": 3}
    )
    merged = tmp_path / "m.json"
    args = ["merge", "--result", str(plain), "--result", str(speculative), "--label", "m", "--out", str(merged)]
    with pytest.raises(ValueError, match="plain and speculative"):
        scorer.main(args)
    scorer.main([*args, "--allow-diagnostic"])


def test_the_model_config_digest_is_recorded_when_the_estimator_is_built(tmp_path, monkeypatch):
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"architectures": ["X"]}')
    out = score_cell(
        tmp_path, monkeypatch, "local", [fpm(decode=1, decode_kv=3)], {"nextn": 0, "model": str(checkpoint)}
    )
    assert json.loads(out.read_text())["inputs"]["model_config_sha256"] == scorer.sha256_file(
        checkpoint / "config.json"
    )
    hub = score_cell(tmp_path, monkeypatch, "hub", [fpm(decode=1, decode_kv=3)], {"nextn": 0, "model": "org/name"})
    assert json.loads(hub.read_text())["inputs"]["model_config_sha256"] is None


def test_a_response_without_rank_or_operation_evidence_is_unsupported_not_a_crash():
    class Evidence(WithParts):
        def __init__(self, detail):
            super().__init__()
            self.detail = detail

        def estimate_forward_pass_detailed(self, metrics):
            return self.detail

    # learned and regression estimators return no ranks and a null max_rank; whole-model FPM ranks omit operations
    for detail in (
        {"ranks": [], "max_rank": None},
        {"max_rank": 0, "ranks": [{}]},
        {"max_rank": 0, "ranks": [{"operations": []}]},
    ):
        rows = scorer.score_window(Evidence(detail), [forward_round()], 4, drop_shifted=False)
        iteration = next(r for r in rows if "iteration_phase" not in r)
        parts = [r for r in rows if "iteration_phase" in r]
        assert iteration["status"] == "scored"  # the iteration's own estimate is kept
        assert {(r["status"], r["reason"]) for r in parts} == {
            ("unavailable", "prediction_unsupported:mtp_phase_breakdown")
        }


def test_the_correction_factor_of_the_estimate_scales_the_forward_passes():
    class Corrected(WithParts):
        def __init__(self, factor):
            super().__init__()
            self.factor = factor

        def estimate_forward_pass_detailed(self, metrics):
            detail = super().estimate_forward_pass_detailed(metrics)
            return {**detail, "correction_factor": self.factor}

    def predicted(estimator):
        rows = scorer.score_window(estimator, [forward_round()], 4, drop_shifted=False)
        return {r["phase"]: r["predicted_ms"] for r in rows if "iteration_phase" in r}, rows

    plain, _ = predicted(WithParts())
    assert plain == {"verify": 8.0, "draft": 1.5, "draft_extend": 0.5}
    assert predicted(Corrected(None))[0] == plain  # an estimate without a factor is uncorrected
    assert predicted(Corrected(1.0))[0] == plain
    assert predicted(Corrected(2.0))[0] == {"verify": 16.0, "draft": 3.0, "draft_extend": 1.0}
    for bad in (0, -1.0, math.nan, math.inf, "2", True):
        values, rows = predicted(Corrected(bad))
        assert set(values.values()) == {None}
        assert {r["reason"] for r in rows if "iteration_phase" in r} == {f"invalid correction_factor {bad!r}"}


def test_unusable_measurements_become_null_in_the_exported_rows(tmp_path, monkeypatch):
    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004}
    spec = {"spec_num_draft_tokens": 4}
    good = fpm(decode=2, decode_kv=40, device_time_s_by_category=categories, spec_accept_lengths=[2.0, 3.0], **spec)
    bad = {
        "wall_time": math.inf,
        "scheduled_requests": {
            **fpm(decode=2, decode_kv=40, **spec)["scheduled_requests"],
            "device_time_s_by_category": {
                "target_verify": math.nan,
                "eagle_draft": None,
                "eagle_draft_extend": math.inf,
            },
            "spec_accept_lengths": [2.0, math.nan],
        },
    }
    nothing = fpm(decode=2, decode_kv=40, device_time_s_by_category={"target_verify": "x"}, **spec)  # not a number
    pairs = tmp_path / "pairs.jsonl.gz"
    out = score_cell(
        tmp_path,
        monkeypatch,
        "bad",
        [good, bad, nothing],
        {"nextn": 3},
        "--pairs-out",
        str(pairs),
        estimator=WithParts(),
    )
    result = json.loads(out.read_text())  # the run completed: strict JSON accepted every row
    with gzip.open(pairs, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    by_index = {}
    for row in rows:
        by_index.setdefault(row["index"], []).append(row)
    assert {r["status"] for r in by_index[0]} == {"scored"} and by_index[0][0]["accept_length"] == 2.5
    assert {r["status"] for r in by_index[1]} == {"invalid"}  # the iteration and all three forward passes
    assert {r["measured_ms"] for r in by_index[1]} == {None}
    assert {r["accept_length"] for r in by_index[1]} == {None}
    assert set(by_index[1][0]["categories"].values()) == {None}
    assert {r["status"] for r in by_index[2]} == {"scored", "invalid"} and result["phases"]["verify"]["invalid"] == 2


def test_the_builder_refuses_a_busy_record_without_a_finite_receive_time(tmp_path):
    for bad in (math.nan, math.inf, None, "1500"):
        run = make_run(tmp_path / f"run-{bad}", [(1500.0, 1.0, True)])
        lines = (run / "fpm.jsonl").read_text().splitlines()
        record = json.loads(lines[0])
        record["received_unix_s"] = bad
        (run / "fpm.jsonl").write_text(json.dumps(record) + "\n")
        with pytest.raises(ValueError, match="no finite receive time"):
            builder.build(run, tmp_path / f"out-{bad}")


def test_a_shard_that_appears_while_a_build_runs_is_never_overwritten(tmp_path, monkeypatch):
    run = make_run(tmp_path, [(10.0, 1.0, True), (1500.0, 1.0, True)])
    real_link = builder.os.link

    def raced(source, target):  # another builder created the shard after the early check
        if Path(target).name.startswith("manifest"):
            return real_link(source, target)  # this build's manifest goes in first
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_bytes(b"theirs")
        return real_link(source, target)

    monkeypatch.setattr(builder.os, "link", raced)
    with pytest.raises(FileExistsError, match="own --out"):
        builder.build(run, tmp_path / "out")
    assert (tmp_path / "out/step-capture/seed7/c8/warmup.jsonl.gz").read_bytes() == b"theirs"
    assert not list((tmp_path / "out/step-capture").glob("manifest*"))  # this attempt's manifest was rolled back
    assert not list((tmp_path / "out/step-capture").glob(".staging*"))

    # a file system without hard links cannot publish atomically: it is an error, and nothing is left behind
    def no_hard_links(*args):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(builder.os, "link", no_hard_links)
    with pytest.raises(OSError, match="needs hard links"):
        builder.build(make_run(tmp_path / "two", [(10.0, 1.0, True), (1500.0, 1.0, True)]), tmp_path / "out2")
    assert not list((tmp_path / "out2").rglob("*.jsonl.gz"))
    assert not list((tmp_path / "out2/step-capture").glob(".staging*"))


def test_the_speculation_depth_follows_the_canonical_identity_and_the_legacy_field():
    mtp = {"kind": "mtp", "params": {"depth": 3}}
    assert scorer.speculation_depth({}) == 0 and scorer.speculation_depth({"nextn": 3}) == 3
    assert scorer.speculation_depth({"speculation": mtp}) == 3
    assert scorer.speculation_depth({"speculation": {"kind": "none"}}) == 0
    assert scorer.speculation_depth({"speculation": None, "nextn": None}) == 0
    for nextn in (2, 3):  # the native configuration refuses a speculation with a nonzero nextn, equal or not
        for speculation in (mtp, {"kind": "none"}):
            with pytest.raises(ValueError, match="cannot be combined with nextn"):
                scorer.speculation_depth({"nextn": nextn, "speculation": speculation})
    assert scorer.speculation_depth({"nextn": 0, "speculation": mtp}) == 3  # a zero nextn is no nextn
    with pytest.raises(ValueError, match="only MTP"):
        scorer.speculation_depth({"speculation": {"kind": "ngram", "params": {"depth": 3}}})
    for depth in (0, -1, 2.5, "3", None, True):
        with pytest.raises(ValueError, match="integer depth"):
            scorer.speculation_depth({"speculation": {"kind": "mtp", "params": {"depth": depth}}})


def test_a_canonical_mtp_configuration_scores_the_speculative_phases(tmp_path, monkeypatch):
    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004}
    records = [fpm(decode=2, decode_kv=40, spec_num_draft_tokens=4, device_time_s_by_category=categories)] * 3
    canonical = {"kind": "mtp", "params": {"depth": 3}}
    results = {}
    for name, config in (("legacy", {"nextn": 3}), ("canonical", {"speculation": canonical})):
        out = score_cell(tmp_path, monkeypatch, name, records, config, "--gate", "verify=5", estimator=WithParts())
        results[name] = json.loads(out.read_text())["phases"]
    assert set(results["canonical"]) == {"verify", "draft", "draft_extend"}  # the width is 4, not 1
    assert results["canonical"]["verify"]["scored"] == 3 and results["canonical"] == results["legacy"]
    merged = tmp_path / "m.json"
    plain = score_cell(tmp_path, monkeypatch, "plain", [fpm(decode=1, decode_kv=3)] * 40, {"nextn": 0})
    spec = tmp_path / "canonical" / "result.json"
    with pytest.raises(ValueError, match="plain and speculative"):
        scorer.main(["merge", "--result", str(plain), "--result", str(spec), "--label", "m", "--out", str(merged)])


def test_a_failed_publication_removes_what_it_installed_and_the_output_can_be_reused(tmp_path, monkeypatch):
    times = [10.0, 1500.0, 3800.0, 4500.0]
    run = tmp_path / "run"
    for name, text in {
        "c8-s7": CLIENT_LOG,
        "c1-s7": (
            "11:00:00.000 INFO Credit phase start: warmup\n11:05:00.000 INFO Credit phase start: profiling\n"
            "11:30:00.000 INFO PhaseRecordsStats(phase_name='profiling', start_ns=4000000000000, "
            "requests_end_ns=5000000000000)\n"
        ),
    }.items():
        (run / name).mkdir(parents=True)
        (run / name / "benchmark.log").write_text(text)
    (run / "point.sh").write_text("POINT_ID=1\nCONC=8\n")
    with (run / "fpm.jsonl").open("w") as stream:
        for index, t in enumerate(times):
            stream.write(
                json.dumps({"sequence": index, "received_unix_s": t, "fpm": fpm(decode=1, decode_kv=2)}) + "\n"
            )

    out = tmp_path / "out"
    real_link, calls = builder.os.link, []

    def second_fails(source, target):  # another builder installed the second shard first
        calls.append(target)
        if len(calls) == 2:
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            Path(target).write_bytes(b"theirs")
        return real_link(source, target)

    monkeypatch.setattr(builder.os, "link", second_fails)
    manifest = out / "step-capture" / "manifest-run.json"
    with pytest.raises(FileExistsError):
        builder.build(run, out, manifest)
    left = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert len(calls) == 2 and left == [calls[1].relative_to(out).as_posix()]  # only the other builder's file remains
    assert Path(calls[1]).read_bytes() == b"theirs"
    assert not list((out / "step-capture").glob(".staging*"))
    monkeypatch.setattr(builder.os, "link", real_link)

    # a manifest that cannot be installed takes the shards of this attempt with it
    fresh = tmp_path / "fresh"
    (fresh / "step-capture").mkdir(parents=True)
    (fresh / "step-capture" / "manifest-run.json").write_text("existing")
    with pytest.raises(FileExistsError):
        builder.build(run, fresh, fresh / "step-capture" / "manifest-run.json")
    assert [p.name for p in fresh.rglob("*") if p.is_file()] == ["manifest-run.json"]
    assert (fresh / "step-capture" / "manifest-run.json").read_text() == "existing"

    # the control: an identical build into an output nobody touched succeeds, manifest included
    control = tmp_path / "control"
    summary = builder.build(run, control, control / "step-capture" / "manifest-run.json")
    assert len(summary["shards"]) == 4 and (control / "step-capture" / "manifest-run.json").is_file()
    assert json.loads((control / "step-capture" / "manifest-run.json").read_text())["shards"] == summary["shards"]
    assert builder.main([str(run), "--out", str(tmp_path / "cli")]) == 0  # the command installs its manifest too
    assert (tmp_path / "cli" / "step-capture" / "manifest-run.json").is_file()


def test_a_rebuild_of_one_capture_is_byte_identical(tmp_path):
    run = make_run(tmp_path, [(10.0, 1.0, True), (1500.0, 1.0, True)])
    first = builder.build(run, tmp_path / "a")
    time.sleep(1.1)  # the gzip header would hold another time
    second = builder.build(run, tmp_path / "b")
    assert [s["sha256"] for s in first["shards"]] == [s["sha256"] for s in second["shards"]]
    for entry in first["shards"]:
        assert (tmp_path / "a" / entry["path"]).read_bytes() == (tmp_path / "b" / entry["path"]).read_bytes()


def test_a_shard_replaced_after_the_manifest_check_is_refused_before_pricing(tmp_path, monkeypatch):
    shard = write_shard(tmp_path, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 40)
    relative = "step-capture/seed7/c8/profiling.jsonl.gz"
    listed = scorer.sha256_file(shard)
    (tmp_path / "step-capture" / "manifest-run.json").write_text(
        json.dumps({"shards": [{"path": relative, "sha256": listed}]})
    )
    config = tmp_path / "timing.json"
    config.write_text(json.dumps({"nextn": 0, "fallback_policy": "deny", "estimation_mode": "op_level"}))
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: Ratio())
    command = [
        "score",
        "--shards",
        str(tmp_path),
        "--timing-config",
        str(config),
        "--cell",
        "a",
        "--out",
        str(tmp_path / "r.json"),
    ]
    scorer.main(command)  # unchanged: scored
    write_shard(
        tmp_path, 7, 8, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=99.0)] * 40
    )  # replaced after the check
    monkeypatch.setattr(scorer, "sha256_file", lambda path: listed)  # the first read still saw the listed bytes
    with pytest.raises(ValueError, match="checksum mismatch"):
        scorer.main(command)


def gzip_with_header_time(path, records, mtime):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=mtime) as stream:
        for index, record in enumerate(records):
            stream.write(
                (json.dumps({"sequence": index, "received_unix_s": 100.0 + index, "fpm": record}) + "\n").encode()
            )


def test_one_capture_built_twice_is_not_pooled_twice(tmp_path, monkeypatch):
    records = [fpm(decode=1, decode_kv=3, wall_ms=10.0 + i) for i in range(40)]
    results = []
    for name, mtime in (("first", 1), ("second", 2)):  # the same rows under different gzip headers
        gzip_with_header_time(tmp_path / name / "step-capture/seed7/c8/profiling.jsonl.gz", records, mtime)
        timing = tmp_path / f"{name}.json"
        timing.write_text(json.dumps({"nextn": 0, "fallback_policy": "deny", "estimation_mode": "op_level"}))
        monkeypatch.setattr(scorer, "build_estimator", lambda cfg: Ratio())
        out = tmp_path / f"{name}-result.json"
        scorer.main(
            [
                "score",
                "--shards",
                str(tmp_path / name),
                "--timing-config",
                str(timing),
                "--cell",
                name,
                "--out",
                str(out),
            ]
        )
        results.append(out)
    one, two = (json.loads(r.read_text())["inputs"] for r in results)
    assert one["shards"] != two["shards"] and one["shard_content_sha256"] == two["shard_content_sha256"]
    merged = tmp_path / "m.json"
    with pytest.raises(ValueError, match="count it twice"):
        scorer.main(
            ["merge", "--result", str(results[0]), "--result", str(results[1]), "--label", "m", "--out", str(merged)]
        )
    other = tmp_path / "other"  # genuinely distinct rows pool
    gzip_with_header_time(
        other / "step-capture/seed7/c8/profiling.jsonl.gz", [fpm(decode=1, decode_kv=3, wall_ms=50.0)] * 40, 3
    )
    timing = tmp_path / "other.json"
    timing.write_text(json.dumps({"nextn": 0, "fallback_policy": "deny", "estimation_mode": "op_level"}))
    distinct = tmp_path / "other-result.json"
    scorer.main(
        ["score", "--shards", str(other), "--timing-config", str(timing), "--cell", "other", "--out", str(distinct)]
    )
    scorer.main(["merge", "--result", str(results[0]), "--result", str(distinct), "--label", "m", "--out", str(merged)])


def test_a_malformed_recorded_width_is_an_invalid_step_and_the_pairs_are_still_written(tmp_path, monkeypatch):
    bad = [
        fpm(prefill=1, tokens=64, spec_num_draft_tokens=math.nan),
        fpm(decode=1, decode_kv=3, spec_num_draft_tokens=math.inf),
    ]
    good = fpm(decode=1, decode_kv=3)  # a record without a width keeps scoring
    pairs = tmp_path / "pairs.jsonl.gz"
    out = score_cell(tmp_path, monkeypatch, "width", [*bad, good], {"nextn": 0}, "--pairs-out", str(pairs))
    with gzip.open(pairs, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert [r["status"] for r in rows] == ["invalid", "invalid", "scored"]
    assert all("not a finite number" in r["reason"] for r in rows[:2]) and {r["verify_width"] for r in rows} == {None}
    assert json.loads(out.read_text())["phases"]["decode"]["invalid"] == 1


def test_the_system_spec_digest_is_named_only_when_every_root_agrees(tmp_path, monkeypatch):
    systems = pytest.importorskip("aisim_core.data.systems")
    first, second, same = tmp_path / "first", tmp_path / "second", tmp_path / "same"
    for root, text in (
        (first, "data_dir: data/h200_sxm\ngpu: {}\nnote: first\n"),
        (second, "data_dir: data/h200_sxm\ngpu: {}\nnote: second\n"),
        (same, "data_dir: data/h200_sxm\ngpu: {}\nnote: first\n"),
    ):
        root.mkdir()
        (root / "h200_sxm.yaml").write_text(text)
    digest = systems.spec_file_sha256(first / "h200_sxm.yaml")
    assert digest != systems.spec_file_sha256(second / "h200_sxm.yaml")
    assert digest == systems.spec_file_sha256(same / "h200_sxm.yaml")

    def spec(*roots):
        return scorer.system_spec_sha256({"system": "h200_sxm", "systems_paths": [str(r) for r in roots]})

    assert spec(first) == digest and spec(first, same) == digest  # one spec, whichever root built the estimator
    assert spec(first, second) is None and spec(second, first) is None  # the native constructor may skip a root
    assert spec(tmp_path / "none", first) == digest and spec(tmp_path / "none") is None
    # roots the SDK resolves itself (omitted, the ``default`` token, an environment override) are not visible: None
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(second))
    assert scorer.system_spec_sha256({"system": "h200_sxm"}) is None
    assert scorer.system_spec_sha256({"system": "h200_sxm", "systems_paths": []}) is None
    assert scorer.system_spec_sha256({"system": "h200_sxm", "systems_paths": ["default", str(first)]}) is None
    assert scorer.system_spec_sha256({"system": "nope", "systems_paths": [str(first)]}) is None
    assert scorer.system_spec_sha256({"systems_paths": [str(first)]}) is None


def test_a_data_pin_that_replaced_the_roots_leaves_no_spec_digest(tmp_path, monkeypatch):
    pytest.importorskip("aisim_core.data.systems")
    root = tmp_path / "roots"
    root.mkdir()
    (root / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\ngpu: {}\n")
    config = {"nextn": 0, "system": "h200_sxm", "systems_paths": [str(root)]}

    class Pinned(Ratio):
        def __init__(self):
            super().__init__()
            self.dataset_revisions = {"op-latency": "ab" * 20}  # reported by the estimator that a data pin was used

    pinned = score_cell(tmp_path, monkeypatch, "pinned", [fpm(decode=1, decode_kv=3)], config, estimator=Pinned())
    plain = score_cell(tmp_path, monkeypatch, "plain", [fpm(decode=1, decode_kv=3)], config, estimator=Ratio())
    assert json.loads(pinned.read_text())["inputs"]["system_spec_sha256"] is None
    assert json.loads(plain.read_text())["inputs"]["system_spec_sha256"] is not None


def test_only_an_explicit_op_level_or_learned_mode_is_scored(tmp_path, monkeypatch):
    records = [fpm(decode=1, decode_kv=3)] * 3
    built = []

    def attempt(name, config):
        root = tmp_path / name
        write_shard(root, 7, 8, "profiling", records)
        timing = root / "timing.json"
        timing.write_text(json.dumps(config))
        monkeypatch.setattr(scorer, "build_estimator", lambda cfg: built.append(cfg) or Ratio())
        scorer.main(
            [
                "score",
                "--shards",
                str(root),
                "--timing-config",
                str(timing),
                "--cell",
                name,
                "--out",
                str(root / "r.json"),
            ]
        )

    for mode in ("auto", "fpm_interpolation", "fpm_regression", None):  # the runtime may select or fall back to these
        config = {"nextn": 0, "fallback_policy": "deny", **({} if mode is None else {"estimation_mode": mode})}
        with pytest.raises(ValueError, match="estimation_mode must be"):
            attempt(f"mode-{mode}", config)
    assert not built  # refused before an estimator is built
    attempt("op", {"nextn": 0, "fallback_policy": "deny", "estimation_mode": "op_level"})
    attempt("learned", {"nextn": 0, "fallback_policy": "deny", "estimation_mode": "fpm_learned"})


def two_tier_run(tmp_path):
    run = tmp_path / "run"
    for name, text in {
        "c8-s7": CLIENT_LOG,
        "c1-s7": (
            "11:00:00.000 INFO Credit phase start: warmup\n11:05:00.000 INFO Credit phase start: profiling\n"
            "11:30:00.000 INFO PhaseRecordsStats(phase_name='profiling', start_ns=4000000000000, "
            "requests_end_ns=5000000000000)\n"
        ),
    }.items():
        (run / name).mkdir(parents=True)
        (run / name / "benchmark.log").write_text(text)
    (run / "point.sh").write_text("POINT_ID=1\nCONC=8\n")
    with (run / "fpm.jsonl").open("w") as stream:
        for index, t in enumerate([10.0, 1500.0, 3800.0, 4500.0]):
            stream.write(
                json.dumps({"sequence": index, "received_unix_s": t, "fpm": fpm(decode=1, decode_kv=2)}) + "\n"
            )
    return run


def test_a_failed_publication_removes_the_shards_before_the_manifest(tmp_path, monkeypatch):
    run = two_tier_run(tmp_path)
    out = tmp_path / "out"
    manifest = out / "step-capture" / "manifest-run.json"
    real_link, linked, unlinked = builder.os.link, [], []

    def third_fails(source, target):
        linked.append(Path(target).name)
        if len(linked) == 3:  # the manifest and the first shard are in; the second shard cannot be installed
            raise FileExistsError("another builder")
        return real_link(source, target)

    real_unlink = Path.unlink

    def recording(self, *args, **kwargs):
        if "step-capture" in str(self) and ".staging" not in str(self):
            unlinked.append(self.name)
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(builder.os, "link", third_fails)
    monkeypatch.setattr(Path, "unlink", recording)
    with pytest.raises(FileExistsError):
        builder.build(run, out, manifest)
    assert unlinked[-1] == manifest.name and len(unlinked) == 2  # the shard first, the manifest last
    assert not list(out.rglob("*.jsonl.gz")) and not manifest.exists()
    monkeypatch.undo()
    summary = builder.build(run, out, manifest)  # an identical build into the same output scores
    assert len(summary["shards"]) == 4 and len(scorer.shards(out, {7}, "profiling")) == 2
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    result = json.loads(score_root(out, monkeypatch, config).read_text())
    assert len(result["cells"]) == 2 and all(cell["scored"] >= 1 for cell in result["cells"])  # both tiers contribute


def test_an_interrupt_after_a_link_leaves_no_shard_without_its_manifest_or_staging_marker(tmp_path, monkeypatch):
    run = two_tier_run(tmp_path)
    out = tmp_path / "out"
    manifest = out / "step-capture" / "manifest-run.json"
    real_link, links = builder.os.link, []

    def interrupted_after_the_first_shard(source, target):
        real_link(source, target)  # the link is made ...
        links.append(Path(target).name)
        if len(links) == 2:  # ... the manifest and the first shard are linked
            raise KeyboardInterrupt  # ... and the interrupt lands before the build records the shard as installed
        return None

    monkeypatch.setattr(builder.os, "link", interrupted_after_the_first_shard)
    with pytest.raises(KeyboardInterrupt):
        builder.build(run, out, manifest)
    assert len(links) == 2
    assert not list(out.rglob("*.jsonl.gz")) and not manifest.exists()  # nothing a scorer could read as a capture
    assert not list((out / "step-capture").glob(".staging*"))  # the rollback removed every link, so no marker is left
    monkeypatch.undo()
    assert len(builder.build(run, out, manifest)["shards"]) == 4  # the same output directory builds again


def test_a_link_that_cannot_be_removed_keeps_the_staging_marker_and_a_foreign_file_is_left_alone(tmp_path, monkeypatch):
    run = two_tier_run(tmp_path)
    out = tmp_path / "out"
    manifest = out / "step-capture" / "manifest-run.json"
    foreign = out / "step-capture" / "seed7" / "c8" / "profiling.jsonl.gz"
    foreign.parent.mkdir(parents=True)
    foreign.write_bytes(b"another builder's shard")  # exists before this build: the install of it fails
    with pytest.raises(FileExistsError):
        builder.build(run, out, manifest)
    assert foreign.read_bytes() == b"another builder's shard"  # not this attempt's link: never removed
    assert not manifest.exists() and not list((out / "step-capture").glob(".staging*"))
    real_unlink = Path.unlink

    def refuses_a_shard(self, *args, **kwargs):
        if self.name.endswith(".jsonl.gz") and ".staging" not in str(self):
            raise PermissionError("read-only")
        return real_unlink(self, *args, **kwargs)

    foreign.unlink()
    foreign.parent.rmdir()
    real_link, links = builder.os.link, []

    def third_fails(source, target):
        links.append(target)
        if len(links) == 3:
            raise FileExistsError("another builder")
        return real_link(source, target)

    monkeypatch.setattr(builder.os, "link", third_fails)
    monkeypatch.setattr(Path, "unlink", refuses_a_shard)
    with pytest.raises(FileExistsError) as raised:
        builder.build(run, out, manifest)
    assert list((out / "step-capture").glob(".staging*"))  # a shard stayed: a scorer must refuse the tree
    assert any("rollback could not remove" in note for note in raised.value.__notes__)


def test_the_result_records_the_system_spec_digest_and_composed_revision(tmp_path, monkeypatch):
    systems = pytest.importorskip("aisim_core.data.systems")
    root = tmp_path / "roots"
    root.mkdir()
    (root / "h200_sxm.yaml").write_text("data_dir: data/h200_sxm\ngpu: {}\n")
    (root / ".aisim-default-systems.json").write_text(json.dumps({"source": "hf", "revision": "c" * 40}))
    estimator = Ratio()
    estimator.diagnostics = lambda: {"provenance": {"selected_systems_root": str(root)}}
    out = score_cell(
        tmp_path,
        monkeypatch,
        "spec",
        [fpm(decode=1, decode_kv=3)],
        {"nextn": 0, "system": "h200_sxm", "systems_paths": [str(root)]},
        estimator=estimator,
    )
    result = json.loads(out.read_text())
    assert result["inputs"]["system_spec_sha256"] == systems.spec_file_sha256(root / "h200_sxm.yaml")
    assert result["runtime"]["dataset_revisions"] == {"op-latency": "c" * 40}


def test_a_time_that_overflows_to_infinity_in_milliseconds_is_an_invalid_measurement(tmp_path, monkeypatch):
    spec = {"spec_num_draft_tokens": 4}
    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004}
    huge_wall = fpm(decode=2, decode_kv=40, device_time_s_by_category=categories, **spec)
    huge_wall["wall_time"] = 1e308  # finite seconds, infinite milliseconds
    huge_category = fpm(
        decode=2, decode_kv=40, device_time_s_by_category={**categories, "target_verify": 1e308}, **spec
    )
    pairs = tmp_path / "pairs.jsonl.gz"
    out = score_cell(
        tmp_path,
        monkeypatch,
        "huge",
        [huge_wall, huge_category],
        {"nextn": 3},
        "--pairs-out",
        str(pairs),
        estimator=WithParts(),
    )
    with gzip.open(pairs, "rt") as stream:
        rows = [json.loads(line) for line in stream]  # strict JSON: no Infinity
    by_step = {(r["index"], r["level"], r["phase"]): r for r in rows}
    wall = by_step[(0, "iteration", "decode")]
    assert (wall["measured_ms"], wall["status"]) == (None, "invalid")
    # the iteration's wall_time is its own measurement: its forward passes keep their own device timers
    assert {by_step[(0, "forward", p)]["status"] for p in ("verify", "draft", "draft_extend")} == {"scored"}
    category = by_step[(1, "forward", "verify")]
    assert (category["measured_ms"], category["status"]) == (None, "invalid")
    assert by_step[(1, "forward", "draft")]["status"] == "scored"  # the other categories are unaffected
    assert by_step[(1, "iteration", "decode")]["status"] == "scored"
    assert json.loads(out.read_text())["phases"]["verify"]["invalid"] == 1  # only the overflowing device time


def test_a_scorer_that_looks_during_publication_stops(tmp_path, monkeypatch):
    run = make_run(tmp_path, [(10.0, 1.0, True), (1500.0, 1.0, True)])
    out = tmp_path / "out"
    manifest = out / "step-capture" / "manifest-run.json"
    real_link, seen = builder.os.link, []

    def watching(source, target):
        real_link(source, target)
        try:
            scorer.shards(out, {7}, "profiling")
            seen.append("scoreable")
        except ValueError as error:
            seen.append(str(error))

    monkeypatch.setattr(builder.os, "link", watching)
    builder.build(run, out, manifest)
    # after the manifest, the warm-up shard and the last shard the staging directory still marks the build as running
    assert len(seen) == 3 and all("in progress" in message for message in seen), seen
    assert len(scorer.shards(out, {7}, "profiling")) == 1  # once the build has finished the capture scores


def test_a_scorer_never_scores_a_part_of_a_build_it_raced_with(tmp_path, monkeypatch):
    first = write_shard(tmp_path, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 40)
    late = tmp_path / "step-capture" / "seed7" / "c16" / "profiling.jsonl.gz"
    manifest = tmp_path / "step-capture" / "manifest-run.json"
    late_lines = (
        json.dumps({"sequence": i, "received_unix_s": 100.0 + i, "fpm": fpm(decode=1, decode_kv=5)}) + "\n"
        for i in range(40)
    )  # a scoreable shard of its own: a valid FPM row that differs from the first shard's
    late_bytes = gzip.compress("".join(late_lines).encode(), mtime=0)
    late_digest = hashlib.sha256(late_bytes).hexdigest()
    shards = [
        {"path": "step-capture/seed7/c8/profiling.jsonl.gz", "sha256": scorer.sha256_file(first)},
        {"path": "step-capture/seed7/c16/profiling.jsonl.gz", "sha256": late_digest},
    ]
    manifest.write_text(json.dumps({"shards": shards}))
    with pytest.raises(ValueError, match="not on disk"):
        scorer.shards(tmp_path, {7}, "profiling")
    # a shard that a build installs after the directory was listed but before the existence check
    real_sha, calls = scorer.sha256_file, []

    def installing(path):
        if not calls:
            late.parent.mkdir(parents=True, exist_ok=True)
            late.write_bytes(late_bytes)
        calls.append(path)
        return real_sha(path)

    monkeypatch.setattr(scorer, "sha256_file", installing)
    with pytest.raises(ValueError, match="appeared after enumeration"):
        scorer.shards(tmp_path, {7}, "profiling")
    monkeypatch.setattr(scorer, "sha256_file", real_sha)
    assert len(scorer.shards(tmp_path, {7}, "profiling")) == 2  # the finished build is read whole
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    result = json.loads(score_root(tmp_path, monkeypatch, config).read_text())
    assert sorted(cell["conc"] for cell in result["cells"]) == [8, 16]
    assert all(cell["scored"] >= 1 for cell in result["cells"])  # both tiers contribute
    # a manifest that appears after the scorer looked for one: the tree was not manifest-free
    late_manifest = tmp_path / "other"
    write_shard(late_manifest, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 40)
    real_paths, looked = scorer._manifest_paths, []

    def appearing(root):
        found = real_paths(root)
        if not looked:
            (root / "step-capture" / "manifest-run.json").write_text(
                json.dumps({"shards": [{"path": "step-capture/seed7/c8/profiling.jsonl.gz", "sha256": "0" * 64}]})
            )
        looked.append(found)
        return found

    monkeypatch.setattr(scorer, "_manifest_paths", appearing)
    with pytest.raises(ValueError, match="changed while they were read"):
        scorer.shards(late_manifest, {7}, "profiling")
    # an interrupted build leaves its staging directory, and a capture beside it is not scored
    (late_manifest / "step-capture" / ".staging-abc").mkdir()
    monkeypatch.setattr(scorer, "_manifest_paths", real_paths)
    with pytest.raises(ValueError, match="in progress or was interrupted"):
        scorer.shards(late_manifest, {7}, "profiling")


def test_a_negative_recorded_width_is_invalid_and_zero_is_a_valid_sentinel():
    estimator = Ratio()
    records = [fpm(decode=1, decode_kv=3, spec_num_draft_tokens=width) for width in (-1, 0, -4)]
    rows = scorer.score_window(estimator, records, 1, drop_shifted=False)
    assert [r["status"] for r in rows] == ["invalid", "scored", "invalid"]
    assert "negative" in rows[0]["reason"] and len(estimator.queries) == 1


def test_a_prediction_beyond_the_supported_range_is_unavailable_and_keeps_its_measurement(tmp_path, monkeypatch):
    tiny = fpm(decode=1, decode_kv=3)
    tiny["wall_time"] = 1e-160  # seconds: 1e-157 ms, so a 10 ms prediction is an error of 1e160 percent
    out = score_cell(tmp_path, monkeypatch, "tiny", [tiny, fpm(decode=1, decode_kv=3)], {"nextn": 0})
    result = json.loads(out.read_text())  # strict JSON: the accumulator did not overflow
    decode = result["phases"]["decode"]
    # the measurement is usable, so the step counts against coverage instead of disappearing as an invalid one
    assert (decode["unavailable"], decode["invalid"], decode["scored"], decode["coverage"]) == (1, 0, 1, 0.5)
    rows = scorer.score_window(Ratio(), [tiny], 1, drop_shifted=False)
    assert rows[0]["status"] == "unavailable" and "supported range" in rows[0]["reason"]
    assert rows[0]["measured_ms"] == pytest.approx(1e-157, abs=0) and rows[0]["predicted_ms"] is None
    assert scorer.within_error_range(11.0, 10.0) and not scorer.within_error_range(10.0, 1e-157)
    # at the forward level too: the finite part estimate is out of range, the device time stays in truth
    forward = scorer.score_window(Ratio(), [forward_round()], 4, drop_shifted=False)
    assert not {r["status"] for r in forward if "iteration_phase" in r} & {"invalid"}


def test_a_predictor_with_out_of_range_estimates_is_judged_incomplete_not_complete(tmp_path, monkeypatch):
    tiny = fpm(decode=1, decode_kv=3)
    tiny["wall_time"] = 1e-160
    records = [fpm(decode=1, decode_kv=3)] * 30 + [tiny] * 2
    out = score_cell(tmp_path, monkeypatch, "range", records, {"nextn": 0}, "--gate", "decode=5")
    decode = json.loads(out.read_text())["phases"]["decode"]
    assert (decode["scored"], decode["unavailable"], decode["eligible"]) == (30, 2, 32)  # 30 of 32, not 30 of 30
    assert decode["verdict"] == "incomplete"  # below MIN_COVERAGE of the priceable steps: not judged as a pass


def test_a_corrected_estimate_that_overflows_is_unavailable_not_scored():
    class Corrected(WithParts):
        def estimate_forward_pass_detailed(self, metrics):
            return {**super().estimate_forward_pass_detailed(metrics), "correction_factor": 1e308}

    rows = scorer.score_window(Corrected(), [forward_round()], 4, drop_shifted=False)
    parts = {r["phase"]: r for r in rows if "iteration_phase" in r}
    assert (parts["verify"]["status"], parts["verify"]["reason"]) == (
        "unavailable",
        "corrected estimate is not positive and finite",  # 8 ms times 1e308 is infinite
    )
    assert "scored" not in {r["status"] for r in parts.values()}  # the finite ones are out of the error range


def test_a_diagnostic_pool_says_what_it_accepted(tmp_path, monkeypatch):
    plain = score_cell(tmp_path, monkeypatch, "plain", [fpm(decode=1, decode_kv=3)] * 40, {"nextn": 0})
    spec = score_cell(tmp_path, monkeypatch, "spec", [fpm(decode=1, decode_kv=3, wall_ms=11.0)] * 40, {"nextn": 3})
    other = score_cell(tmp_path, monkeypatch, "other", [fpm(decode=1, decode_kv=3, wall_ms=12.0)] * 40, {"nextn": 0})
    merged = tmp_path / "m.json"
    scorer.main(["merge", "--result", str(plain), "--result", str(other), "--label", "m", "--out", str(merged)])
    assert json.loads(merged.read_text())["pooling"] == {
        "diagnostic_allowed": False,
        "mixed": {"phase_ops": False, "drop_shifted": False, "speculation": False, "estimation_mode": False},
        "estimation_modes": ["op_level"],
        "held_out": True,
    }
    args = ["merge", "--result", str(plain), "--result", str(spec), "--label", "m", "--out", str(merged)]
    scorer.main([*args, "--allow-diagnostic"])
    pooling = json.loads(merged.read_text())["pooling"]
    assert pooling["diagnostic_allowed"] is True and pooling["mixed"]["speculation"] is True


def test_merge_counts_a_shard_twice_across_old_and_new_results(tmp_path, monkeypatch):
    records = [fpm(decode=1, decode_kv=3, wall_ms=10.0 + i) for i in range(40)]
    results = []
    for name in ("first", "second"):
        root = tmp_path / name
        write_shard(root, 7, 8, "profiling", records)  # identical bytes: the file digests are equal too
        results.append(score_cell(tmp_path, monkeypatch, name, records, {"nextn": 0}))
    old, new = (json.loads(r.read_text()) for r in results)
    assert old["inputs"]["shards"] == new["inputs"]["shards"]  # identical compressed bytes, so the file digests match
    del old["inputs"]["shard_content_sha256"]  # a result scored before the content digest existed
    (tmp_path / "old.json").write_text(json.dumps(old))
    merged = tmp_path / "m.json"
    with pytest.raises(ValueError, match="count it twice"):
        scorer.main(
            [
                "merge",
                "--result",
                str(tmp_path / "old.json"),
                "--result",
                str(results[1]),
                "--label",
                "m",
                "--out",
                str(merged),
            ]
        )
    other = score_cell(tmp_path, monkeypatch, "other", [fpm(decode=1, decode_kv=3, wall_ms=77.0)] * 40, {"nextn": 0})
    scorer.main(
        ["merge", "--result", str(tmp_path / "old.json"), "--result", str(other), "--label", "m", "--out", str(merged)]
    )


def test_an_unusable_cached_prefix_is_an_invalid_step_not_an_aborted_run():
    def step(**extra):
        return fpm(prefill=1, tokens=64, kv=64, **extra)

    bad = [
        step(past_kv_lengths=[None]),
        step(past_kv_lengths=[-3]),
        step(past_kv_lengths=[True]),
        step(past_kv_lengths=[2.5]),
        step(past_kv_lengths=["4"]),
        fpm(prefill=1, decode=2, tokens=64, kv=64, decode_kv=20, past_kv_lengths=[None, 5, 6]),
    ]
    ok = [
        step(past_kv_lengths=[0]),  # a zero-length prefix is valid
        step(past_kv_lengths=[48]),
        fpm(prefill=1, decode=2, tokens=64, kv=64, decode_kv=20, past_kv_lengths=[6, None, None]),  # decode part unused
    ]
    estimator = Ratio()
    rows = scorer.score_window(estimator, [*bad, *ok], 1, drop_shifted=False)
    assert [r["status"] for r in rows] == ["invalid"] * 6 + ["scored"] * 3
    assert all("past_kv_lengths" in r["reason"] for r in rows[:6]) and len(estimator.queries) == 3


def test_op_level_scoring_needs_a_configuration_that_denies_fallback(tmp_path, monkeypatch):
    records = [fpm(decode=1, decode_kv=3)] * 3

    built = []

    def score_unchecked(name, config):
        root = tmp_path / name
        write_shard(root, 7, 8, "profiling", records)
        timing = root / "timing.json"
        timing.write_text(json.dumps(config))  # written as given: no default policy is added
        monkeypatch.setattr(scorer, "build_estimator", lambda cfg: built.append(cfg) or Ratio())
        scorer.main(
            [
                "score",
                "--shards",
                str(root),
                "--timing-config",
                str(timing),
                "--cell",
                name,
                "--out",
                str(root / "r.json"),
            ]
        )

    for name, config in (("allow", {"fallback_policy": "allow"}), ("warn", {"fallback_policy": "warn"}), ("unset", {})):
        with pytest.raises(ValueError, match="fallback_policy 'deny'"):
            score_unchecked(name, {"nextn": 0, "estimation_mode": "op_level", **config})
    assert not built  # refused before an estimator is built
    score_unchecked("denied", {"nextn": 0, "fallback_policy": "deny", "estimation_mode": "op_level"})
    # a learned estimator reads the capture as recorded, but the native configuration accepts it only with fallback
    # denied, so a configuration that allows fallback is refused before an estimator is built as well
    built.clear()
    for name, config in (("learned-allow", {"fallback_policy": "allow"}), ("learned-unset", {})):
        with pytest.raises(ValueError, match="fpm_learned.*fallback_policy 'deny'"):
            score_unchecked(name, {"nextn": 0, "estimation_mode": "fpm_learned", **config})
    assert not built
    score_unchecked("learned", {"nextn": 0, "estimation_mode": "fpm_learned", "fallback_policy": "deny"})


def test_the_phase_ops_option_documents_its_iteration_prefix(capsys):
    with pytest.raises(SystemExit):
        scorer.main(["score", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "<prefill|decode>:<phase>=regex" in help_text and "decode:draft=draft_.*_decode_" in help_text


def test_a_retry_that_began_after_the_last_stats_is_not_a_finished_window(tmp_path):
    log = tmp_path / "benchmark.log"
    first = CLIENT_LOG  # warm-up, profiling, then the profiling stats
    log.write_text(first)
    assert builder.client_windows(log) == (0.0, 1200.0, 3000.0)
    retry = "10:55:00.000 INFO Credit phase start: warmup\n10:57:00.000 INFO Credit phase start: profiling\n"
    log.write_text(first + retry)  # a retry began but logged no stats: the old stats are not its own
    assert builder.client_windows(log) is None
    finished = (
        first + retry + "11:20:00.000 INFO PhaseRecordsStats(phase_name='profiling', start_ns=9000000000000, "
        "requests_end_ns=9500000000000)\n"
    )
    log.write_text(finished)
    start, begin, end = builder.client_windows(log)
    assert (begin, end) == (9000.0, 9500.0) and start < begin  # the finished retry is the window
    run = tmp_path / "run"
    (run / "c8-s7").mkdir(parents=True)
    (run / "c8-s7" / "benchmark.log").write_text(first + retry)
    (run / "point.sh").write_text("POINT_ID=1\nCONC=8\n")
    (run / "fpm.jsonl").write_text("")
    with pytest.raises(ValueError, match="No finished AgentX profiling window"):
        builder.build(run, tmp_path / "out")


def test_a_custom_manifest_must_be_where_the_scorer_looks(tmp_path):
    run = make_run(tmp_path, [(10.0, 1.0, True), (1500.0, 1.0, True)])
    out = tmp_path / "out"
    for bad in (
        tmp_path / "audit" / "run.json",
        out / "step-capture" / "notes.json",
        out / "other" / "manifest-run.json",
    ):
        with pytest.raises(SystemExit):
            builder.main([str(run), "--out", str(out), "--manifest", str(bad)])
        assert not out.exists() or not list(out.rglob("*.jsonl.gz"))
    assert (
        builder.main([str(run), "--out", str(out), "--manifest", str(out / "step-capture" / "manifest-audit.json")])
        == 0
    )
    assert len(scorer.shards(out, {7}, "profiling")) == 1  # the scorer finds it and verifies the shard


def test_a_malformed_device_time_map_is_a_lack_of_timers_not_an_aborted_run():
    spec = {"spec_num_draft_tokens": 4}
    malformed = [
        fpm(decode=2, decode_kv=40, device_time_s_by_category=["target_verify"], **spec),
        fpm(decode=2, decode_kv=40, device_time_s_by_category="target_verify", **spec),
        fpm(decode=2, decode_kv=40, device_time_s_by_category=7, **spec),
    ]
    good = forward_round()
    for drop in (False, True):
        rows = scorer.score_window(WithParts(), [*malformed, good], 4, drop_shifted=drop)
        parts = [r for r in rows if "iteration_phase" in r]
        assert {(r["index"], r["status"]) for r in parts[:9]} == {(0, "invalid"), (1, "invalid"), (2, "invalid")}
        assert {r["status"] for r in parts[9:]} == {"scored"}  # the valid record after them still scores
    # a malformed record inside an exclusion interval keeps its drop reason
    skipped = scorer.score_window(WithParts(), malformed, 4, drop_shifted=False, skip=["late kernel load"] * 3)
    assert {r["status"] for r in skipped if "iteration_phase" in r} == {"dropped"}
    assert (
        scorer.categories_of(malformed[0]) is None
        and scorer.categories_of(good) == good["scheduled_requests"]["device_time_s_by_category"]
    )


def test_a_timing_configuration_with_a_repeated_key_is_refused(tmp_path, monkeypatch):
    records = [fpm(decode=1, decode_kv=3)] * 3
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: Ratio())
    base = '"estimation_mode": "op_level", "fallback_policy": "deny"'
    cases = {
        "top": '{"nextn": 3, "nextn": 0, ' + base + "}",
        "nested": '{"nextn": 0, ' + base + ', "estimator_config": {"a": {"x": 1, "x": 2}}}',
    }
    for name, text in cases.items():
        root = tmp_path / name
        write_shard(root, 7, 8, "profiling", records)
        (root / "timing.json").write_text(text)
        with pytest.raises(ValueError, match="more than once"):
            scorer.main(
                [
                    "score",
                    "--shards",
                    str(root),
                    "--timing-config",
                    str(root / "timing.json"),
                    "--cell",
                    name,
                    "--out",
                    str(root / "r.json"),
                ]
            )
    root = tmp_path / "single"
    write_shard(root, 7, 8, "profiling", records)
    (root / "timing.json").write_text('{"nextn": 0, ' + base + ', "estimator_config": {"a": {"x": 1}, "b": {"x": 2}}}')
    scorer.main(
        [
            "score",
            "--shards",
            str(root),
            "--timing-config",
            str(root / "timing.json"),
            "--cell",
            "single",
            "--out",
            str(root / "r.json"),
        ]
    )  # same key in two objects is fine


def test_a_direct_build_publishes_a_manifest_the_scorer_verifies(tmp_path):
    run = make_run(tmp_path, [(10.0, 1.0, True), (1500.0, 1.0, True)])
    out = tmp_path / "out"
    builder.build(run, out)  # no manifest argument: the default one is installed
    manifest = out / "step-capture" / "manifest-run.json"
    assert manifest.is_file() and len(scorer.shards(out, {7}, "profiling")) == 1
    shard = out / "step-capture" / "seed7" / "c8" / "profiling.jsonl.gz"
    shard.write_bytes(gzip.compress(b"{}\n"))  # a shard changed after the build is caught by the manifest
    with pytest.raises(ValueError, match="checksum mismatch"):
        scorer.shards(out, {7}, "profiling")


def score_root(root, monkeypatch, config, *extra, estimator=None, out=None):
    """Score the shards already written under ``root`` with exactly ``config`` (no defaults added)."""
    timing = root / "timing.json"
    timing.write_text(json.dumps(config))
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: estimator or Ratio())
    out = out or root / "result.json"
    scorer.main(
        ["score", "--shards", str(root), "--timing-config", str(timing), "--cell", "cell", *extra, "--out", str(out)]
    )
    return out


@pytest.mark.parametrize("spelling", ["estimation_mode", "forward_model"])
def test_both_spellings_of_the_estimation_mode_select_the_same_query_convention(tmp_path, monkeypatch, spelling):
    records = [fpm(prefill=1, tokens=64, kv=70, past_kv_lengths=[6])] * 3
    learned = Ratio()  # the native configuration accepts fpm_learned only with fallback_policy deny
    root = tmp_path / "learned-deny"
    write_shard(root, 7, 8, "profiling", records)
    config = {spelling: scorer.LEARNED, "fallback_policy": "deny", "nextn": 0}
    score_root(root, monkeypatch, config, estimator=learned)
    assert learned.queries[0]["scheduled_requests"]["past_kv_lengths"] == [6]  # the capture as recorded
    packed = Ratio()
    root = tmp_path / "op-level"
    write_shard(root, 7, 8, "profiling", records)
    score_root(root, monkeypatch, {spelling: "op_level", "fallback_policy": "deny", "nextn": 0}, estimator=packed)
    assert "past_kv_lengths" not in packed.queries[0]["scheduled_requests"]  # the replay convention
    with pytest.raises(ValueError, match="fallback_policy 'deny'"):
        score_root(root, monkeypatch, {spelling: "op_level", "fallback_policy": "allow", "nextn": 0})


def test_a_configuration_that_sets_both_spellings_of_the_estimation_mode_is_refused(tmp_path, monkeypatch):
    root = tmp_path / "both"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)])
    config = {"estimation_mode": "op_level", "forward_model": "op_level", "fallback_policy": "deny", "nextn": 0}
    with pytest.raises(ValueError, match="both estimation_mode and forward_model"):
        score_root(root, monkeypatch, config)
    assert scorer.estimation_mode({}) is None and scorer.estimation_mode({"forward_model": "x"}) == "x"


def test_a_merge_of_estimator_modes_is_not_an_ordinary_verdict(tmp_path, monkeypatch):
    operation = score_cell(tmp_path, monkeypatch, "operation", [fpm(decode=1, decode_kv=3)] * 40, {"nextn": 0})
    learned = score_cell(
        tmp_path,
        monkeypatch,
        "learned",
        [fpm(decode=1, decode_kv=3, wall_ms=11.0)] * 40,
        {"estimation_mode": scorer.LEARNED},
    )
    merged = tmp_path / "m.json"
    args = ["merge", "--result", str(operation), "--result", str(learned), "--label", "m", "--out", str(merged)]
    with pytest.raises(ValueError, match="mix estimation modes"):
        scorer.main(args)
    scorer.main([*args, "--allow-diagnostic"])
    pooling = json.loads(merged.read_text())["pooling"]
    assert pooling["mixed"]["estimation_mode"] is True and pooling["estimation_modes"] == ["fpm_learned", "op_level"]


def test_the_same_capture_under_two_tiers_is_not_scored_twice(tmp_path, monkeypatch):
    records = [fpm(decode=1, decode_kv=3, wall_ms=10.0 + i) for i in range(40)]
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    same = tmp_path / "same"
    write_shard(same, 7, 8, "profiling", records)
    write_shard(same, 7, 16, "profiling", records)  # the same rows copied under another concurrency
    with pytest.raises(ValueError, match="holds the same capture content as step-capture/seed7/c"):
        score_root(same, monkeypatch, config)
    distinct = tmp_path / "distinct"
    write_shard(distinct, 7, 8, "profiling", records)
    write_shard(distinct, 7, 16, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=20.0 + i) for i in range(40)])
    result = json.loads(score_root(distinct, monkeypatch, config).read_text())
    assert result["phases"]["decode"]["scored"] == 80  # distinct captures at those tiers still count


def test_the_final_check_sees_a_manifest_rewritten_under_the_same_name(tmp_path, monkeypatch):
    records = [fpm(decode=1, decode_kv=3)] * 3
    shard = write_shard(tmp_path, 7, 8, "profiling", records)
    digest = hashlib.sha256(shard.read_bytes()).hexdigest()
    manifest = tmp_path / "step-capture" / "manifest-run.json"
    entry = {"path": "step-capture/seed7/c8/profiling.jsonl.gz", "sha256": digest}
    manifest.write_text(json.dumps({"shards": [entry]}))
    assert len(scorer.shards(tmp_path, {7}, "profiling")) == 1  # a manifest that lists what is on disk reads fine
    real_sha, rewritten = scorer.sha256_file, []

    def retry_installs_its_manifest(path):
        if not rewritten:  # a retry of the build puts a longer manifest under the same name while the scorer reads
            rewritten.append(path)
            later = {"path": "step-capture/seed7/c16/profiling.jsonl.gz", "sha256": "0" * 64}
            manifest.write_text(json.dumps({"shards": [entry, later]}))
        return real_sha(path)

    monkeypatch.setattr(scorer, "sha256_file", retry_installs_its_manifest)
    with pytest.raises(ValueError, match="changed while they were read"):
        scorer.shards(tmp_path, {7}, "profiling")


def test_the_result_never_overwrites_the_pairs_file_it_hashes(tmp_path, monkeypatch):
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    shared = root / "shared.json"
    with pytest.raises(ValueError, match="same file"):
        score_root(root, monkeypatch, config, "--pairs-out", str(shared), out=shared)
    assert not shared.exists()  # neither artifact was written
    alias = root / "alias.json"
    alias.symlink_to(root / "out.json")
    (root / "out.json").write_text("{}")
    with pytest.raises(ValueError, match="same file"):
        score_root(root, monkeypatch, config, "--pairs-out", str(alias), out=root / "out.json")
    score_root(root, monkeypatch, config, "--pairs-out", str(root / "pairs.jsonl.gz"), out=root / "result.json")


def test_an_output_never_overwrites_a_file_the_score_was_computed_from(tmp_path, monkeypatch):
    root = tmp_path / "root"
    records = [fpm(decode=1, decode_kv=3)] * 3
    profiling = write_shard(root, 7, 8, "profiling", records)
    warmup = write_shard(root, 7, 8, "warmup", [fpm(decode=1, decode_kv=5)] * 3)  # a shard that is not selected
    manifest = root / "step-capture" / "manifest-run.json"
    manifest.write_text(
        json.dumps(
            {
                "shards": [
                    {"path": path.relative_to(root).as_posix(), "sha256": scorer.sha256_file(path)}
                    for path in (profiling, warmup)
                ]
            }
        )
    )
    intervals = root / "intervals.json"
    intervals.write_text(json.dumps([{"start": 0.0, "end": 1.0, "reason": "test"}]))
    hard = root / "hard.jsonl.gz"
    os.link(profiling, hard)  # one file under two names
    soft = root / "soft.json"
    soft.symlink_to(manifest)
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    timing = root / "timing.json"
    guarded = [profiling, warmup, manifest, intervals, hard, soft]
    before = {path: path.read_bytes() for path in guarded}
    for destination in [*guarded, timing]:
        for option in ("out", "pairs-out"):
            command = ["--exclude-intervals", str(intervals)]
            kwargs = {}
            if option == "out":
                kwargs["out"] = destination
            else:
                command += ["--pairs-out", str(destination)]
            with pytest.raises(ValueError, match="is one of the inputs"):
                score_root(root, monkeypatch, config, *command, **kwargs)
    assert {path: path.read_bytes() for path in guarded} == before  # every input is as it was
    assert json.loads(timing.read_text()) == config
    result = score_root(
        root, monkeypatch, config, "--exclude-intervals", str(intervals), "--pairs-out", str(root / "pairs.jsonl.gz")
    )
    assert json.loads(result.read_text())["cells"]  # distinct destinations score


def test_a_merged_result_never_overwrites_one_of_the_results_it_pools(tmp_path):
    results = []
    for index in range(2):
        path = tmp_path / f"cell{index}.json"
        path.write_text(json.dumps({"label": f"cell{index}", "schema": scorer.SCHEMA}))
        results.append(path)
    with pytest.raises(ValueError, match="is one of the inputs"):
        scorer.main(
            [
                "merge",
                "--result",
                str(results[0]),
                "--result",
                str(results[1]),
                "--label",
                "all",
                "--out",
                str(results[1]),
            ]
        )
    assert json.loads(results[1].read_text())["label"] == "cell1"


def test_an_overflowing_accept_length_mean_is_exported_as_null(tmp_path, monkeypatch):
    huge = [fpm(decode=1, decode_kv=3, spec_accept_lengths=[1e308, 1e308]) for _ in range(3)]
    assert scorer.spec_fields(huge[0])["accept_length"] is None  # each value is finite, their sum is not
    ordinary = scorer.spec_fields(fpm(decode=1, decode_kv=3, spec_accept_lengths=[2.0, 3.0]))
    assert ordinary["accept_length"] == 2.5
    rows = [{"accept_length": 1e308, "status": "scored", "predicted_ms": 1.0, "measured_ms": 1.0}] * 2
    assert scorer.summarize(rows)["mean_accept_length"] is None  # the mean of finite rows can overflow too
    root = tmp_path / "huge"
    write_shard(root, 7, 8, "profiling", huge)
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    result = json.loads(score_root(root, monkeypatch, config).read_text())  # strict JSON: nothing aborted the run
    assert [c["mean_accept_length"] for c in result["cells"]] == [None]


def test_a_requested_seed_without_a_shard_is_not_scored_as_evidence(tmp_path, monkeypatch):
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    with pytest.raises(ValueError, match=r"requested seeds \[42\]"):
        score_root(root, monkeypatch, config, "--seeds", "7", "42")
    result = json.loads(score_root(root, monkeypatch, config, "--seeds", "7").read_text())
    assert result["seeds"] == [7]


def test_a_relative_checkpoint_directory_is_pinned_by_its_config_json(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"architectures": ["X"]}')
    monkeypatch.chdir(tmp_path)  # the SDK tests ``os.path.isdir`` from the working directory
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    base = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    inputs = json.loads(score_root(root, monkeypatch, {**base, "model": "./checkpoint"}).read_text())["inputs"]
    assert inputs["model_local"] is True
    assert inputs["model_config_sha256"] == hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest()
    hub = json.loads(score_root(root, monkeypatch, {**base, "model": "org/not-a-directory"}).read_text())["inputs"]
    assert (hub["model_local"], hub["model_config_sha256"]) == (False, None)


def test_a_busy_record_without_a_receive_time_cannot_be_placed_in_an_excluded_interval(tmp_path, monkeypatch):
    root = tmp_path / "root"
    shard = write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    lines = gzip.decompress(shard.read_bytes()).decode().splitlines()
    untimed = json.loads(lines[1])
    del untimed["received_unix_s"]
    lines[1] = json.dumps(untimed)
    idle = {"sequence": 9, "fpm": fpm()}  # an idle heartbeat needs no time
    shard.write_bytes(gzip.compress(("\n".join([*lines, json.dumps(idle)]) + "\n").encode(), mtime=0))
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    intervals = tmp_path / "intervals.json"
    intervals.write_text(json.dumps([{"start": 0.0, "end": 1.0, "reason": "kernel load"}]))
    with pytest.raises(
        ValueError, match=r"step-capture/seed7/c8/profiling.jsonl.gz: record 1 has no finite received_unix_s"
    ):
        score_root(root, monkeypatch, config, "--exclude-intervals", str(intervals))
    score_root(root, monkeypatch, config)  # without intervals nothing needs the time


def test_the_result_names_the_scorer_and_the_evaluated_distribution(tmp_path, monkeypatch):
    out = score_cell(tmp_path, monkeypatch, "evidence", [fpm(decode=1, decode_kv=3)] * 3, {"nextn": 0})
    runtime = json.loads(out.read_text())["runtime"]
    assert runtime["scorer"]["sha256"] == scorer.sha256_file(scorer.__file__)
    revision = runtime["scorer"]["git_revision"]
    assert revision is None or len(revision) == 40  # a checkout names its commit; a copied script has only the digest
    assert (runtime["scorer"]["file_modified"] is None) == (revision is None)
    assert runtime["distribution"] is None or set(runtime["distribution"]) == {"name", "version"}


def test_build_refuses_a_manifest_the_scorer_would_not_find(tmp_path):
    run = make_run(tmp_path, [(10.0, 1.0, True), (1500.0, 1.0, True)])
    out = tmp_path / "out"
    nested = out / "step-capture" / "nested" / "manifest-run.json"
    for undiscoverable in (out / "audit.json", out / "step-capture" / "audit.json", nested):
        with pytest.raises(ValueError, match="where the scorer looks"):
            builder.build(run, out, undiscoverable)
    assert not out.exists()  # nothing was published, no staging directory either
    builder.build(run, out, out / "step-capture" / "manifest-audit.json")
    assert [s[:2] for s in scorer.shards(out, {7}, "profiling", verify=True)] == [(7, 8)]  # verified by that manifest


def test_a_rollback_that_cannot_remove_a_shard_keeps_the_staging_marker(tmp_path, monkeypatch):
    run = make_run(tmp_path, [(10.0, 1.0, True), (1500.0, 1.0, True)])
    out = tmp_path / "out"
    real_link, real_unlink, links = builder.os.link, Path.unlink, []

    def fails_on_the_last_shard(source, target):
        links.append(target)
        if len(links) == 3:  # the manifest and the warm-up shard are in, the profiling shard is not
            raise OSError(5, "Input/output error")
        return real_link(source, target)

    def cannot_unlink_the_warmup_shard(self, missing_ok=False):
        if self.name == "warmup.jsonl.gz" and ".staging" not in str(self):
            raise OSError(5, "Input/output error")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(builder.os, "link", fails_on_the_last_shard)
    monkeypatch.setattr(Path, "unlink", cannot_unlink_the_warmup_shard)
    with pytest.raises(OSError, match="Cannot publish") as failure:  # the install error stays the error
        builder.build(run, out)
    notes = " ".join(failure.value.__notes__)  # with the recovery steps attached to it
    assert "warmup.jsonl.gz" in notes and "fresh --out" in notes and isinstance(failure.value.__cause__, OSError)
    assert list((out / "step-capture").glob(".staging*"))  # the marker stays: the scorer refuses what is left
    monkeypatch.setattr(Path, "unlink", real_unlink)
    with pytest.raises(ValueError, match="in progress"):
        scorer.shards(out, {7}, "profiling")
    # a rebuild into a fresh --out publishes whole and scores
    monkeypatch.setattr(builder.os, "link", real_link)
    builder.build(run, tmp_path / "fresh")
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    result = json.loads(score_root(tmp_path / "fresh", monkeypatch, config).read_text())
    assert result["phases"]["decode"]["scored"] == 1


def test_the_profiling_markers_are_those_of_a_real_agentx_log(tmp_path):
    # Three unedited lines from a completed AgentX run (B300 TP1 c1, seed 7).
    log = tmp_path / "benchmark.log"
    log.write_text(
        "23:09:23.031 INFO     Credit phase start: warmup (records_manager.py:1171)\n"
        "23:09:30.579 INFO     Credit phase start: profiling (records_manager.py:1171)\n"
        "23:29:39.001 INFO     Received CREDIT_PHASE_COMPLETE message, "
        "Phase complete: PhaseRecordsStats(phase=CreditPhase.PROFILING, phase_index=0, profiling_index=0, "
        "phase_name='profiling', phase_kind='profiling', start_ns=1796108970578412466, "
        "sent_end_ns=1796110170579358639, requests_end_ns=1796110179000257934, "
        "baseline_start_ns=1796108970578391961, baseline_end_ns=1796110179000271460, "
        "total_expected_requests=None, expected_duration_sec=None, expected_num_sessions=None, "
        "expected_grace_period_sec=None, final_requests_sent=None, final_requests_completed=187, "
        "final_requests_cancelled=0, final_request_errors=0, final_sent_sessions=None, "
        "final_completed_sessions=None, final_cancelled_sessions=None, timeout_triggered=True, "
        "grace_period_timeout_triggered=False, was_cancelled=False, records_end_ns=None, success_records=186, "
        "error_records=0) (records_manager.py:1216)\n",
        encoding="utf-8",
    )
    warm, start, end = builder.client_windows(log)
    assert start == pytest.approx(1796108970.578412466, abs=1e-6)  # the default relative tolerance is ~1800 s here
    assert end == pytest.approx(1796110179.000257934, abs=1e-6)
    assert start - warm == pytest.approx(7.548, abs=1e-6)  # 23:09:30.579 - 23:09:23.031 on the log's own clock


def test_a_retry_without_a_warm_up_marker_of_its_own_has_no_finished_window(tmp_path):
    first = [
        "10:00:00.000 INFO Credit phase start: warmup",
        "10:20:00.000 INFO Credit phase start: profiling",
        f"10:50:00.000 INFO PhaseRecordsStats(phase_name='profiling', start_ns={1200 * 10**9}, "
        f"requests_end_ns={3000 * 10**9})",
    ]
    retry = [
        "11:00:00.000 INFO Credit phase start: profiling",
        f"11:30:00.000 INFO PhaseRecordsStats(phase_name='profiling', start_ns={5000 * 10**9}, "
        f"requests_end_ns={6000 * 10**9})",
    ]
    log = tmp_path / "benchmark.log"
    log.write_text("\n".join([*first, *retry]) + "\n")
    assert builder.client_windows(log) is None  # the last warm-up marker belongs to the first attempt
    log.write_text("\n".join([*first, "10:55:00.000 INFO Credit phase start: warmup", *retry]) + "\n")
    assert builder.client_windows(log) == (4700.0, 5000.0, 6000.0)  # a complete retry is accepted
    log.write_text("\n".join(first) + "\n")
    assert builder.client_windows(log) == (0.0, 1200.0, 3000.0)  # and so is a single attempt
    # an interrupted attempt's profiling marker and its retry's, with one stats line and one warm-up marker between them
    log.write_text("\n".join([first[0], first[1], *retry]) + "\n")
    assert builder.client_windows(log) is None


def test_a_speculative_iteration_with_an_invalid_wall_time_keeps_its_forward_passes():
    record = forward_round()
    record["wall_time"] = 0.0
    rows = scorer.score_window(WithParts(), [record], 4, drop_shifted=False)
    iteration = next(r for r in rows if "iteration_phase" not in r)
    parts = {r["phase"]: r for r in rows if "iteration_phase" in r}
    assert (iteration["status"], iteration["reason"]) == ("invalid", scorer.WALL_TIME_INVALID)
    assert {part["status"] for part in parts.values()} == {"scored"}  # their own device timers are usable
    # every other reason still takes the forward passes with it
    wrong = forward_round()
    wrong["wall_time"] = 0.0
    wrong["scheduled_requests"]["spec_num_draft_tokens"] = 6
    rows = scorer.score_window(WithParts(), [wrong], 4, drop_shifted=False)
    assert {r["status"] for r in rows if "iteration_phase" in r} == {"invalid"}
    rows = scorer.score_window(WithParts(), [record], 4, drop_shifted=False, skip=["kernel load"])
    assert {r["status"] for r in rows} == {"dropped"}


def test_a_forward_estimate_beyond_the_error_range_is_unavailable_with_its_measurement_kept():
    tiny = forward_round(target_verify=1e-160)  # seconds: the 8 ms estimate is an error of 1e160 percent
    rows = scorer.score_window(WithParts(), [tiny], 4, drop_shifted=False)
    verify = next(r for r in rows if "iteration_phase" in r and r["phase"] == "verify")
    assert (verify["status"], verify["reason"]) == ("unavailable", scorer.OUT_OF_RANGE)
    assert verify["measured_ms"] == pytest.approx(1e-157, abs=0) and verify["predicted_ms"] is None
    draft = next(r for r in rows if "iteration_phase" in r and r["phase"] == "draft")
    assert draft["status"] == "scored"  # the other forward passes are judged on their own


def test_the_scorer_file_is_a_committed_revision_only_when_the_checkout_tracks_it(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    repo.mkdir()

    def run(*args):
        return subprocess.run([git, "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()

    run("init", "-q")
    run("config", "user.email", "test@example.com")
    run("config", "user.name", "test")
    (repo / ".gitignore").write_text("ignored/\n")
    tracked, ignored = repo / "scorer.py", repo / "ignored" / "scorer.py"
    ignored.parent.mkdir()
    for copy in (tracked, ignored):
        shutil.copy(scorer.__file__, copy)
    run("add", ".gitignore", "scorer.py")
    run("-c", "commit.gpgsign=false", "commit", "-q", "-m", "scorer")
    head = run("rev-parse", "HEAD")
    identity = scorer.scorer_identity(tracked)
    assert (identity["git_revision"], identity["file_modified"]) == (head, False)
    tracked.write_text(tracked.read_text() + "\n# edited\n")
    assert scorer.scorer_identity(tracked)["file_modified"] is True
    copied = scorer.scorer_identity(ignored)  # an ignored copy is not in the commit that HEAD names
    assert (copied["git_revision"], copied["file_modified"]) == (None, None)
    assert copied["sha256"] == scorer.sha256_file(ignored)
    outside = tmp_path / "outside.py"
    shutil.copy(scorer.__file__, outside)
    assert scorer.scorer_identity(outside)["git_revision"] is None  # not in a checkout at all


def test_a_shard_line_without_an_fpm_record_is_an_error_naming_the_line():
    good = json.dumps({"received_unix_s": 1.0, "fpm": fpm(decode=1, decode_kv=3)})
    other = json.dumps({"received_unix_s": 2.0, "note": "not a step"})
    data = gzip.compress(f"{good}\n{other}\n".encode(), mtime=0)
    with pytest.raises(ValueError, match=r"shard\.jsonl\.gz: line 2 holds no FPM record with scheduled_requests"):
        scorer.parse_shard(data, "shard.jsonl.gz")
    assert len(scorer.parse_shard(gzip.compress(f"{good}\n".encode(), mtime=0))[0]) == 1


def test_the_command_drops_the_records_of_an_excluded_interval_and_records_the_file(tmp_path, monkeypatch):
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3) for _ in range(6)])  # received at 100.0 .. 105.0
    intervals = [{"start": 101.5, "end": 103.5, "reason": "kernel load"}]
    path = tmp_path / "intervals.json"
    path.write_text(json.dumps(intervals))
    pairs = tmp_path / "pairs.jsonl.gz"
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    result = json.loads(
        score_root(root, monkeypatch, config, "--exclude-intervals", str(path), "--pairs-out", str(pairs)).read_text()
    )
    assert result["inputs"]["exclude_intervals"] == intervals  # what the file says, recorded
    (cell,) = result["cells"]
    assert (cell["dropped"], cell["scored"]) == (2, 4)
    with gzip.open(pairs, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert [r["status"] for r in rows] == ["scored", "scored", "dropped", "dropped", "scored", "scored"]
    assert {r["reason"] for r in rows if r["status"] == "dropped"} == {"kernel load"}


def test_the_command_reads_the_window_and_the_shifted_step_mode_it_is_given(tmp_path, monkeypatch):
    shifted = [
        fpm(decode=1, decode_kv=5, device_time_s_by_category={"target_verify": 0.01}),
        fpm(decode=1, decode_kv=5, device_time_s_by_category={"eagle_draft": 0.002}),
        fpm(decode=1, decode_kv=5, device_time_s_by_category={"target_verify": 0.01}),
    ]
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", shifted)
    write_shard(root, 7, 8, "warmup", shifted[:1])
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 3}
    by_mode = {}
    for mode in ("auto", "on", "off"):
        result = json.loads(score_root(root, monkeypatch, config, "--drop-shifted", mode).read_text())
        assert result["schema"] == "aisim.sglang-step-accuracy/v2"
        (setting,) = result["inputs"]["drop_shifted"].values()
        by_mode[mode] = (setting, result["iterations"]["decode"]["dropped"])
    # auto drops when the capture carries device times; the shifted steps are the ones whose category is another mode's
    assert by_mode == {"auto": (True, 2), "on": (True, 2), "off": (False, 0)}
    warm = json.loads(score_root(root, monkeypatch, config, "--window", "warmup").read_text())
    assert warm["window"] == "warmup" and list(warm["inputs"]["shards"]) == ["step-capture/seed7/c8/warmup.jsonl.gz"]


def test_a_configuration_without_explicit_roots_needs_no_runtime_to_name_no_system_spec(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}")  # the hosted Pages job installs no AISim package

    monkeypatch.setattr(scorer, "runtime_module", missing)
    for config in (
        {},
        {"system": "h200_sxm"},
        {"system": "h200_sxm", "systems_paths": ["default"]},
        {"systems_paths": ["/x"]},
    ):
        assert scorer.system_spec_sha256(config) is None
    with pytest.raises(ModuleNotFoundError):  # explicit roots do need it, to hash the spec they hold
        scorer.system_spec_sha256({"system": "h200_sxm", "systems_paths": ["/x"]})


def test_a_tree_that_changes_while_its_shards_are_scored_is_refused(tmp_path, monkeypatch):
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=10.0 + i) for i in range(5)])
    real_parse = scorer.parse_shard

    def installs_a_peer(data, name="the shard"):
        parsed = real_parse(data, name)  # a build publishes a second shard while the first is being scored
        write_shard(root, 7, 16, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=30.0)])
        return parsed

    monkeypatch.setattr(scorer, "parse_shard", installs_a_peer)
    with pytest.raises(ValueError, match="changed while they were scored"):
        score_root(root, monkeypatch, config)
    (root / "step-capture/seed7/c16/profiling.jsonl.gz").unlink()
    (root / "step-capture/seed7/c16").rmdir()

    def replaces_it(data, name="the shard"):
        parsed = real_parse(data, name)  # a failed attempt rolled back and a retry put other bytes at the same path
        write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=99.0)])
        return parsed

    monkeypatch.setattr(scorer, "parse_shard", replaces_it)
    with pytest.raises(ValueError, match="changed while they were scored"):
        score_root(root, monkeypatch, config)

    def removes_it(data, name="the shard"):
        parsed = real_parse(data, name)
        (root / "step-capture/seed7/c8/profiling.jsonl.gz").unlink()
        return parsed

    monkeypatch.setattr(scorer, "parse_shard", removes_it)
    with pytest.raises(ValueError, match="changed while they were scored"):
        score_root(root, monkeypatch, config)
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=10.0 + i) for i in range(5)])
    monkeypatch.setattr(scorer, "parse_shard", real_parse)
    assert json.loads(score_root(root, monkeypatch, config).read_text())["phases"]["decode"]["scored"] == 5


def test_a_shard_replaced_before_it_is_read_is_refused_in_a_tree_without_a_manifest(tmp_path, monkeypatch):
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    root = tmp_path / "root"
    first = write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=10.0 + i) for i in range(5)])
    second = write_shard(root, 7, 16, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=20.0 + i) for i in range(5)])
    assert not list((root / "step-capture").glob("manifest*.json"))  # nothing vouches for either shard
    # the digest of each file as enumerated
    assert {conc: digest for _, conc, _, digest in scorer.shards(root, {7}, "profiling", digests=True)} == {
        8: scorer.sha256_file(first),
        16: scorer.sha256_file(second),
    }
    real_parse, calls = scorer.parse_shard, []

    def replaces_the_shard_read_next(data, name="the shard"):
        parsed = real_parse(data, name)
        if not calls:  # after one shard was read, before the other is: other bytes at the same path
            unread = 16 if "/c8/" in name else 8
            write_shard(root, 7, unread, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=99.0 + i) for i in range(5)])
        calls.append(name)
        return parsed

    monkeypatch.setattr(scorer, "parse_shard", replaces_the_shard_read_next)
    with pytest.raises(ValueError, match=r"checksum mismatch: step-capture/seed7/c(8|16)/profiling\.jsonl\.gz"):
        score_root(root, monkeypatch, config)
    monkeypatch.setattr(scorer, "parse_shard", real_parse)
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=10.0 + i) for i in range(5)])
    write_shard(root, 7, 16, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=20.0 + i) for i in range(5)])
    assert json.loads(score_root(root, monkeypatch, config).read_text())["phases"]["decode"]["scored"] == 10


def test_the_result_records_the_directory_each_systems_root_named_when_it_was_scored(tmp_path, monkeypatch):
    real = tmp_path / "aisim-data-a"
    real.mkdir()
    link = tmp_path / "systems"
    link.symlink_to(real)  # a root that is a link: the directory behind it is what the estimator reads
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    base = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}

    def recorded(**extra):
        return json.loads(score_root(root, monkeypatch, {**base, **extra}).read_text())["inputs"]["systems_roots"]

    assert recorded(systems_paths=[str(link)]) == [str(real.resolve())]
    assert recorded(systems_paths=[str(link), str(real)]) == [str(real.resolve())] * 2
    assert scorer.resolved_roots({"systems_paths": ["~/no-such-aisim-data-root"]}) == [None]  # ``~`` is expanded
    for roots in ([], ["default"], ["DEFAULT ", str(real)], "text", [3]):  # the SDK resolves those, not the scorer
        assert recorded(systems_paths=roots) is None
    assert recorded() is None  # no systems_paths at all


def test_a_systems_root_that_resolves_differently_while_scoring_is_refused(tmp_path, monkeypatch):
    first, second = tmp_path / "aisim-data-a", tmp_path / "aisim-data-b"
    first.mkdir()
    second.mkdir()
    link = tmp_path / "systems"
    link.symlink_to(first)
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0, "systems_paths": [str(link)]}
    real_parse = scorer.parse_shard

    def retargets_the_link(data, name="the shard"):
        parsed = real_parse(data, name)
        link.unlink()
        link.symlink_to(second)  # after the estimator was built: which data priced the steps is no longer known
        return parsed

    monkeypatch.setattr(scorer, "parse_shard", retargets_the_link)
    with pytest.raises(ValueError, match="resolved differently while scoring"):
        score_root(root, monkeypatch, config)
    monkeypatch.setattr(scorer, "parse_shard", real_parse)
    assert json.loads(score_root(root, monkeypatch, config).read_text())["inputs"]["systems_roots"] == [
        str(second.resolve())
    ]  # a link that stays put scores


def test_the_spec_digest_the_roots_and_the_estimator_come_from_one_resolution_of_the_links(tmp_path, monkeypatch):
    systems = pytest.importorskip("aisim_core.data.systems")
    first, second = tmp_path / "aisim-data-a", tmp_path / "aisim-data-b"
    for directory, name in ((first, "a"), (second, "b")):
        directory.mkdir()
        (directory / "h200_sxm.yaml").write_text(f"data_dir: data/h200_sxm\ngpu: {{name: {name}}}\n")
    link = tmp_path / "systems"
    link.symlink_to(first)
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    config = {
        "fallback_policy": "deny",
        "estimation_mode": "op_level",
        "nextn": 0,
        "system": "h200_sxm",
        "systems_paths": [str(link)],
    }
    timing = root / "timing.json"
    timing.write_text(json.dumps(config))
    real_resolved, calls, opened = scorer.resolved_roots, [], []

    def retarget(directory):
        link.unlink()
        link.symlink_to(directory)

    def moves_right_after_the_resolution(cfg):
        calls.append(1)
        if len(calls) > 1:
            retarget(first)  # back at A when the run looks again, so the final check alone would pass
        found = real_resolved(cfg)
        if len(calls) == 1:
            retarget(second)  # A -> B right after the links were resolved
        return found

    def build(cfg):
        opened.append(cfg["systems_paths"])
        retarget(second)  # moves during construction, and returns to A before the end
        retarget(first)
        return Ratio()

    monkeypatch.setattr(scorer, "resolved_roots", moves_right_after_the_resolution)
    monkeypatch.setattr(scorer, "build_estimator", build)
    out = root / "result.json"
    scorer.main(["score", "--shards", str(root), "--timing-config", str(timing), "--cell", "cell", "--out", str(out)])
    inputs = json.loads(out.read_text())["inputs"]
    assert inputs["systems_roots"] == [str(first.resolve())]
    assert inputs["system_spec_sha256"] == systems.spec_file_sha256(first / "h200_sxm.yaml")  # A's, not B's
    assert opened == [[str(first.resolve())]]  # the estimator opens the directory the two fields name
    assert inputs["timing_config"]["systems_paths"] == [str(link)]  # the record keeps the configuration as given


def test_an_estimator_is_bound_to_the_resolved_roots():
    config = {"nextn": 0, "systems_paths": ["/links/a", "/links/b"]}
    bound = scorer.bound_to_roots(config, ["/data/a", "/data/b"])
    assert bound["systems_paths"] == ["/data/a", "/data/b"] and config["systems_paths"][0] == "/links/a"
    assert scorer.bound_to_roots({"nextn": 0}, None) == {"nextn": 0}  # roots that are not explicit are left alone


def test_a_systems_root_that_does_not_exist_is_refused_before_an_estimator_is_built(tmp_path, monkeypatch):
    real = tmp_path / "aisim-data-a"
    real.mkdir()
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    base = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    built = []
    for roots in ([str(tmp_path / "missing")], [str(tmp_path / "missing"), str(real)], [str(real), "~/no-such-root"]):
        timing = root / "timing.json"
        timing.write_text(json.dumps({**base, "systems_paths": roots}))
        monkeypatch.setattr(scorer, "build_estimator", lambda cfg: built.append(cfg) or Ratio())
        with pytest.raises(ValueError, match="systems_paths roots that do not exist"):
            scorer.main(
                [
                    "score",
                    "--shards",
                    str(root),
                    "--timing-config",
                    str(timing),
                    "--cell",
                    "c",
                    "--out",
                    str(root / "r"),
                ]
            )
    assert not built and not (root / "r").exists()  # nothing was built or written
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: Ratio())
    assert json.loads(score_root(root, monkeypatch, {**base, "systems_paths": [str(real)]}).read_text())


def test_a_scorer_that_changes_while_scoring_is_not_attributed_to_a_commit(tmp_path, monkeypatch):
    calls = []

    def moving():
        calls.append(1)
        return {"sha256": "a" * 64, "git_revision": "b" * 40 if len(calls) == 1 else "c" * 40, "file_modified": False}

    monkeypatch.setattr(scorer, "scorer_identity", moving)
    out = score_cell(tmp_path, monkeypatch, "moving", [fpm(decode=1, decode_kv=3)] * 3, {"nextn": 0})
    identity = json.loads(out.read_text())["runtime"]["scorer"]
    assert (identity["git_revision"], identity["file_modified"], identity["changed_during_scoring"]) == (
        None,
        None,
        True,
    )
    assert identity["sha256"] == "a" * 64  # what the run started with
    steady = {"sha256": "a" * 64, "git_revision": "b" * 40, "file_modified": False}
    monkeypatch.setattr(scorer, "scorer_identity", lambda: steady)
    out = score_cell(tmp_path, monkeypatch, "steady", [fpm(decode=1, decode_kv=3)] * 3, {"nextn": 0})
    assert json.loads(out.read_text())["runtime"]["scorer"] == steady


def test_the_pairs_digest_is_that_of_the_bytes_this_run_wrote(tmp_path, monkeypatch):
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3, wall_ms=10.0 + i) for i in range(5)])
    pairs, expected = root / "pairs.jsonl.gz", root / "expected.jsonl.gz"
    first = json.loads(
        score_root(root, monkeypatch, config, "--pairs-out", str(expected), out=root / "a.json").read_text()
    )
    real_write = Path.write_bytes

    def replaced_afterwards(self, data):
        written = real_write(self, data)
        if self.name == "pairs.jsonl.gz":
            real_write(self, b"the pairs of another run")  # another run replaces the file once this run has written it
        return written

    monkeypatch.setattr(Path, "write_bytes", replaced_afterwards)
    second = json.loads(
        score_root(root, monkeypatch, config, "--pairs-out", str(pairs), out=root / "b.json").read_text()
    )
    assert second["outputs"] == first["outputs"]  # the digest of what this run wrote
    assert scorer.sha256_file(pairs) != second["outputs"]["pairs_sha256"]  # so a replaced file no longer matches it


def test_an_idle_heartbeat_without_a_usable_time_is_not_compared_with_the_intervals(tmp_path, monkeypatch):
    root = tmp_path / "root"
    shard = write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    lines = gzip.decompress(shard.read_bytes()).decode().splitlines()
    idle = json.dumps({"sequence": 9, "received_unix_s": "unknown", "fpm": fpm()})
    shard.write_bytes(gzip.compress(("\n".join([*lines, idle]) + "\n").encode(), mtime=0))
    intervals = tmp_path / "intervals.json"
    intervals.write_text(json.dumps([{"start": 0.0, "end": 1.0, "reason": "kernel load"}]))
    config = {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0}
    result = json.loads(score_root(root, monkeypatch, config, "--exclude-intervals", str(intervals)).read_text())
    assert result["phases"]["decode"]["scored"] == 3  # the busy records keep their reasons, the heartbeat is no step


def test_an_aggregate_that_overflows_is_computed_on_a_common_scale_or_left_null():
    rows = [
        {"status": "scored", "predicted_ms": 1e308, "measured_ms": 1e308}
    ] * 2  # each row is exact, their sum is not finite
    assert scorer.total_error_percent(rows) == 0.0
    ordinary = [
        {"status": "scored", "predicted_ms": 11.0, "measured_ms": 10.0},
        {"status": "scored", "predicted_ms": 9.0, "measured_ms": 10.0},
    ]
    assert scorer.total_error_percent(ordinary) == (20.0 / 20.0 - 1) * 100
    assert scorer.total_error_percent([{"status": "scored", "predicted_ms": 1e308, "measured_ms": 1e-300}]) is None


def test_a_fractional_verify_width_is_not_a_plain_decode():
    estimator = Ratio()
    rows = scorer.score_window(
        estimator, [fpm(decode=1, decode_kv=3, spec_num_draft_tokens=0.5)], 1, drop_shifted=False
    )
    assert rows[0]["status"] == "invalid" and "differs from the configured 1" in rows[0]["reason"]
    assert estimator.queries == []  # never reached the estimator
    plain = [fpm(decode=1, decode_kv=3, spec_num_draft_tokens=width) for width in (0, 1)] + [fpm(decode=1, decode_kv=3)]
    assert [r["status"] for r in scorer.score_window(Ratio(), plain, 1, drop_shifted=False)] == ["scored"] * 3


def test_an_iteration_wall_time_beyond_the_error_range_keeps_its_forward_passes():
    record = forward_round()
    record["wall_time"] = 1e-160  # seconds: the 10 ms iteration estimate misses it by 1e160 percent
    rows = scorer.score_window(WithParts(), [record], 4, drop_shifted=False)
    iteration = next(r for r in rows if "iteration_phase" not in r)
    assert (iteration["status"], iteration["reason"]) == ("unavailable", scorer.OUT_OF_RANGE)
    assert {r["status"] for r in rows if "iteration_phase" in r} == {"scored"}  # their device timers are fine


def test_a_staging_directory_that_cannot_be_removed_is_reported(tmp_path, monkeypatch):
    real_rmtree = shutil.rmtree

    def busy(path, *args, **kwargs):
        if ".staging" in str(path):
            raise OSError(16, "Device or resource busy")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(builder.shutil, "rmtree", busy)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="published, but the staging directory"):
        builder.build(make_run(tmp_path, [(10.0, 1.0, True), (1500.0, 1.0, True)]), out)
    with pytest.raises(ValueError, match="in progress"):  # what was published is not ready to score
        scorer.shards(out, {7}, "profiling")
    # an install error that is already propagating stays the error and carries the cleanup failure
    real_link, linked = builder.os.link, []

    def second_fails(source, target):
        linked.append(target)
        if len(linked) == 2:
            raise FileExistsError("another builder")
        return real_link(source, target)

    monkeypatch.setattr(builder.os, "link", second_fails)
    with pytest.raises(FileExistsError) as failure:
        builder.build(make_run(tmp_path / "two", [(10.0, 1.0, True), (1500.0, 1.0, True)]), tmp_path / "out2")
    assert "could not be removed" in " ".join(failure.value.__notes__)


def test_a_record_without_its_schedule_is_not_counted_as_an_idle_heartbeat(tmp_path):
    run = make_run(tmp_path, [(10.0, 1.0, True), (1500.0, 1.0, True)])
    lines = (run / "fpm.jsonl").read_text().splitlines()
    schedule = {"num_prefill_requests": 0, "num_decode_requests": 0}
    for malformed in (
        {"sequence": 9, "received_unix_s": 1600.0, "fpm": {}},
        {"sequence": 9, "received_unix_s": 1600.0, "fpm": {"scheduled_requests": {}}},
        {"sequence": 9, "received_unix_s": 1600.0, "fpm": {"scheduled_requests": {"num_prefill_requests": 0}}},
        {
            "sequence": 9,
            "received_unix_s": 1600.0,
            "fpm": {"scheduled_requests": {**schedule, "num_decode_requests": -1}},
        },
        {"sequence": 9, "received_unix_s": 1600.0},
    ):
        (run / "fpm.jsonl").write_text("\n".join([*lines, json.dumps(malformed)]) + "\n")
        with pytest.raises(ValueError, match="Line 3 of .*fpm.jsonl has no valid scheduled_requests counts"):
            builder.build(run, tmp_path / "out")
        assert not (tmp_path / "out" / "step-capture" / "seed7").exists()
    idle = {"sequence": 9, "received_unix_s": 1600.0, "fpm": {"scheduled_requests": schedule}}
    (run / "fpm.jsonl").write_text("\n".join([*lines, json.dumps(idle)]) + "\n")
    assert builder.build(run, tmp_path / "out")["idle_records_dropped"] == 1  # a valid heartbeat is still dropped


def test_request_counts_that_are_not_non_negative_integers_are_refused_not_read_as_no_work(tmp_path, monkeypatch):
    good = fpm(decode=1, decode_kv=3)
    schedule = good["scheduled_requests"]
    for name, bad in {
        "negative": {**schedule, "num_prefill_requests": 0, "num_decode_requests": -1},
        "fractional": {**schedule, "num_decode_requests": 1.5},
        "boolean": {**schedule, "num_decode_requests": True},
        "text": {**schedule, "num_decode_requests": "2"},
        "missing": {k: v for k, v in schedule.items() if k != "num_decode_requests"},
        "null": {**schedule, "num_prefill_requests": None},
    }.items():
        root = tmp_path / name
        write_shard(root, 7, 8, "profiling", [good, {**good, "scheduled_requests": bad}])
        with pytest.raises(ValueError, match=r"line 2: scheduled_requests\.num_(prefill|decode)_requests must be"):
            scorer.parse_shard((root / "step-capture/seed7/c8/profiling.jsonl.gz").read_bytes(), "profiling")
        with pytest.raises(ValueError, match="non-negative integer"):
            scorer.classify({**good, "scheduled_requests": bad})
        with pytest.raises(ValueError, match="non-negative integer"):
            score_root(root, monkeypatch, {"fallback_policy": "deny", "estimation_mode": "op_level", "nextn": 0})
    idle = {**good, "scheduled_requests": {**schedule, "num_prefill_requests": 0, "num_decode_requests": 0}}
    assert scorer.classify(idle) is None  # two zero counts stay an idle heartbeat


def test_a_learned_configuration_needs_the_fallback_policy_the_native_configuration_requires(tmp_path, monkeypatch):
    root = tmp_path / "root"
    write_shard(root, 7, 8, "profiling", [fpm(decode=1, decode_kv=3)] * 3)
    built = []
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: built.append(cfg) or Ratio())
    command = ["score", "--shards", str(root), "--timing-config", str(root / "timing.json"), "--cell", "c"]
    for policy in ("allow", "regression", None):
        config = {
            "estimation_mode": scorer.LEARNED,
            "nextn": 0,
            **({} if policy is None else {"fallback_policy": policy}),
        }
        (root / "timing.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match="fallback_policy 'deny'"):
            scorer.main([*command, "--out", str(root / "r.json")])
    assert built == []  # refused before an estimator was built
    config = {"estimation_mode": scorer.LEARNED, "fallback_policy": "deny", "nextn": 0}
    assert score_root(root, monkeypatch, config).is_file()
