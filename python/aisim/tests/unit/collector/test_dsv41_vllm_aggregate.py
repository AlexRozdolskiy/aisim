# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregation of the vLLM V4.1 native runner's rank records, on records cut from a real run."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from collector.sglang import collect_dsv41_module as sglang_collector
from collector.vllm import dsv41_aggregate as aggregate
from collector.vllm import dsv41_native_runner as runner

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).parent / "fixtures" / "dsv41_vllm_rank_records.json"
PLACEHOLDERS = {
    "source_sha256": "1" * 64,
    "config_sha256": "2" * 64,
    "runtime_digest": "sha256:" + "3" * 64,
}


def _write(directory: Path, rows: list[dict]) -> list[Path]:
    paths = []
    for rank in range(4):
        path = directory / f"rank-{rank}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows if r["tp_rank"] == rank))
        paths.append(path)
    return paths


def _fixture_rows() -> list[dict]:
    data = json.loads(FIXTURE.read_text())
    rows = []
    for values in data["rows"]:
        row = dict(zip(data["fields"], values, strict=True))
        row["geometry"] = data["geometry"][row["geometry"]]
        row["kernel_source"] = data["kernel_source"][row["kernel_source"]]
        rows.append({**data["common"], **PLACEHOLDERS, "sample_count": 1, "measurement_scope": "local_compute", **row})
    return rows


def test_the_strict_sglang_aggregation_rejects_the_real_records(tmp_path):
    paths = _write(tmp_path, _fixture_rows())
    with pytest.raises(ValueError, match="incompatible invocations share a physical V4.1 key"):
        sglang_collector.aggregate_rank_records(paths, 4)


def test_every_record_is_used_or_excluded_by_a_named_reason(tmp_path):
    accounting: dict = {}
    rows = aggregate.aggregate_rank_records(_write(tmp_path, _fixture_rows()), 4, accounting)
    assert accounting["raw"] == 120
    assert accounting["used"] + sum(accounting["excluded"].values()) == accounting["raw"]
    assert set(accounting["excluded"]) == {aggregate.EXCLUDE_ENGRAM_PARTIAL}
    assert accounting["rows"] == len(rows)
    keys = [(r["component"], r["geometry"], r["batch_size"], r["prefix"], r["x"]) for r in rows]
    assert len(keys) == len(set(keys)), "the reader rejects two rows with one physical key"
    assert {r["component"] for r in rows} == {"engram", "linear", "mhc"}
    full = max((r["kernel_source"] for r in rows if r["component"] == "engram"), key=len)
    assert all(r["kernel_source"] == full for r in rows if r["component"] == "engram")
    assert "excluded=" in aggregate.accounting_line(accounting)


def test_repeated_executions_of_one_key_in_a_request_are_separate_samples(tmp_path):
    rows = _fixture_rows()
    accounting: dict = {}
    out = aggregate.aggregate_rank_records(_write(tmp_path, rows), 4, accounting)
    mhc = [r for r in out if r["component"] == "mhc"]
    # three requests, each running the decode key twice (two decode steps)
    assert {r["sample_count"] for r in mhc if r["x"] == 1} == {6}


def test_incompatible_identities_are_never_merged(tmp_path):
    rows = _fixture_rows()
    rows[0]["runtime_digest"] = "sha256:" + "4" * 64
    with pytest.raises(ValueError, match="runtime_digest differs"):
        aggregate.aggregate_rank_records(_write(tmp_path, rows), 4)


def test_unrelated_dispatch_witnesses_are_not_collapsed(tmp_path):
    rows = _fixture_rows()
    for row in rows:
        if row["component"] == "linear" and row["tp_rank"] == 0 and row["invocation"] == 2:
            row["kernel_source"] = "another.dispatch"
    with pytest.raises(ValueError, match="dispatch witnesses"):
        aggregate.aggregate_rank_records(_write(tmp_path, rows), 4)


def test_an_incomplete_rank_set_is_rejected(tmp_path):
    rows = [r for r in _fixture_rows() if not (r["tp_rank"] == 3 and r["invocation"] == 8)]
    with pytest.raises(ValueError, match="incomplete TP rank set"):
        aggregate.aggregate_rank_records(_write(tmp_path, rows), 4)


class _Event:
    def __init__(self):
        self.t = None

    def record(self):
        pass

    def elapsed_time(self, other):
        return 1.0


def _recorder():
    """A recorder without a model: the step bookkeeping of ``timed`` is what the lookup attribution needs."""
    recorder = object.__new__(runner.ComponentRecorder)
    recorder.torch = SimpleNamespace(cuda=SimpleNamespace(Event=lambda enable_timing=True: _Event()))
    recorder.active, recorder.forward, recorder.events = True, -1, []
    recorder.manifest = {
        "phases": {
            phase: [{"component": "engram", "geometry": "g", "layer": 1, "name": "n"}]
            for phase in ("context", "generation")
        }
    }
    recorder.selected = {phase: {("engram", "g"): 1} for phase in ("context", "generation")}
    return recorder


def test_an_ahead_event_belongs_to_the_step_that_follows():
    recorder = _recorder()
    for step in range(3):
        # the lookup of step n runs before layer 0 of step n, while forward still counts step n - 1
        recorder.timed(1, "engram", "lookup", lambda: None, (), {}, ahead=True)
        recorder.forward += 1  # layer 0 enters
        recorder.timed(1, "engram", "kernel", lambda: None, (), {})
    by_step = {}
    for forward, _entry, _start, _end, witness in recorder.events:
        by_step.setdefault(forward, set()).add(witness)
    assert by_step == {0: {"lookup", "kernel"}, 1: {"lookup", "kernel"}, 2: {"lookup", "kernel"}}


def _attention_rows(invocation: int, decode_steps: int) -> list[dict]:
    geometry = json.dumps(
        {"bounded_prefill": False, "is_context": False, "role": "swa"}, sort_keys=True, separators=(",", ":")
    )
    rows = []
    for rank in range(4):
        for step in range(decode_steps):
            rows.append(
                {
                    **PLACEHOLDERS,
                    "component": "attention",
                    "geometry": geometry,
                    "batch_size": 1,
                    "prefix": 0,
                    "x": 100 + step,
                    "latency": 0.5 + rank / 100,
                    "kernel_source": "attention.dispatch",
                    "measurement_scope": "local_compute",
                    "used_cuda_graph": False,
                    "execution_profile": "full",
                    "kv_seed_regime": "real_kv",
                    "sample_count": 1,
                    "sample": 1,
                    "invocation": invocation,
                    "tp_rank": rank,
                }
            )
    return rows


def test_a_request_with_an_unplanned_number_of_steps_is_excluded_whole_and_counted(tmp_path):
    rows = _attention_rows(1, 2) + _attention_rows(2, 2) + _attention_rows(3, 4)  # the third ran two extra steps
    accounting: dict = {}
    out = aggregate.aggregate_rank_records(_write(tmp_path, rows), 4, accounting, decode_steps=2)
    assert accounting["excluded"] == {aggregate.EXCLUDE_STEP_COUNT: 16}
    assert accounting["used"] + 16 == accounting["raw"] == 32
    assert sorted(r["x"] for r in out) == [100, 101]  # the extra steps' coordinates never reach the table
    assert {r["sample_count"] for r in out} == {2}


def test_without_a_planned_step_count_nothing_is_excluded_for_it(tmp_path):
    rows = _attention_rows(1, 2) + _attention_rows(3, 4)
    accounting: dict = {}
    aggregate.aggregate_rank_records(_write(tmp_path, rows), 4, accounting)
    assert accounting["excluded"] == {}
