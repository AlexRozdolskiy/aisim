# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AISIM-1973 V1: published FPM power reconciles with operation energy.

Synthetic contract tests, not measured accuracy. Each test writes a
schema-6/7/8 pair from the documented ``aic_fpm_forward_perf`` schema and
checks that the public outputs agree with the per-operation energy and
latency the engine returned:

- the static path publishes ``power_w = sum(energy) / sum(latency)`` at full
  coverage;
- latency-only (v7, all-null v8) pairs publish ``None`` with latency unchanged;
- unpowered low-KV decode rows (D2/D8) reduce coverage by the latency of
  the queries that touch them;
- static and aggregate draft-scheme runs withhold watts even when coverage passes the gate;
- Replay and unified ``aisim predict``/``recommend`` publish schema-8 FPM
  power for one attention-DP rank and for several, while a fitted
  regression role restored from a snapshot remains latency-only.

The SDK publication gates are tested in ``test_fpm_forward.py``
(``TestFPMPowerPublication``, ``TestFPMStaticPowerCoverage``); this module
reaches them from public inputs: static runs configured by name, and the
unified entry points.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from aisim.main import main

from . import test_fpm_forward
from .test_fpm_forward import (
    _POWER_VERSION,
    BACKEND,
    SYSTEM,
    _agg_rows,
    _full_power,
    _power_rows,
    _qwen_fpm,
    _run_static,
    _trajectory_rows,
    _write_pair,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _keep_default_data_roots_from_leaking():
    """The estimator's default setup writes these variables once per process, from the first systems root it
    sees. A sweep against a temporary root would leave that root set for every later test in the worker."""
    names = ("AICONFIGURATOR_SYSTEMS_PATH", "AICONFIGURATOR_MODEL_CONFIGS_PATH")
    saved = {name: os.environ.get(name) for name in names}
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


# The shared ``write(model, power_w, rows=None) -> PerfDatabase`` fixture.
fpm_power_root = test_fpm_forward.fpm_power_root
_EAGLE3 = {
    "method": "eagle3",
    "params": {"num_speculative_tokens": 3},
    "draft_config": test_fpm_forward.TestForwardModelRewrite._EAGLE3_CONFIG,
    "accepted_tokens": 1.8,
}

_PREFILL_MS, _PREFILL_W = 40.0, 300.0  # the ``_trajectory_rows`` prefill anchor
# Static decode with isl 512 and the default stride 32 visits s = 513, 545,
# 577 (osl 66): repeats 32, 32 and 1. Each step queries total KV 2 * s at batch 2.
_ISL, _OSL, _STRIDE = 512, 66, 32
_STEPS = ((513, 32), (545, 32), (577, 1))


def _decode_pair(model, decode: dict[int, tuple[float, float | None]]):
    """``_trajectory_rows`` with decode rows at ``{total_kv: (latency_ms, watts)}``.

    Returns ``(rows, power_w)`` for ``fpm_power_root``.
    """
    rows, watts = _trajectory_rows(model, [(kv // 2, ms, w) for kv, (ms, w) in decode.items()])
    return rows, lambda row: watts[row["workload_kind"], row["total_kv_read_tokens"]]


def _static(model, database, mode: str = "static", *, isl: int = _ISL, osl: int = _OSL):
    return _run_static(model, database, mode=mode, isl=isl, osl=osl)


def _static_by_name(database, *, osl: int = _OSL, speculation=None):
    """A static run that a caller configures by name, on ``database``'s systems root.

    ``_static`` runs the model and the database that a test built. This run names the
    model, the system and the backend, gives quantization strings and the root, and
    loads the model and the database from them.
    """
    from aisim_core.sdk.config import RuntimeConfig

    from .estimate_support import core_worker

    model, named_database, backend = core_worker(
        "Qwen/Qwen3-0.6B",
        SYSTEM,
        BACKEND,
        _POWER_VERSION,
        forward_model="fpm",
        gemm_quant_mode="bfloat16",
        kvcache_quant_mode="bfloat16",
        speculation=speculation,
        systems_paths=database.systems_root,
    )
    runtime = RuntimeConfig(batch_size=2, isl=_ISL, osl=osl)
    return backend.run_static(model, named_database, runtime, "static", _STRIDE)


def _energy_and_latency(summary) -> tuple[float, float]:
    energy = sum(summary.get_context_energy_wms_dict().values()) + sum(
        summary.get_generation_energy_wms_dict().values()
    )
    latency = sum(summary.get_context_latency_dict().values()) + sum(summary.get_generation_latency_dict().values())
    return energy, latency


# Exact decode anchors at each visited step, with different latency and power.
_EXACT = {1026: (6.0, 450.0), 1090: (7.0, 500.0), 1154: (8.0, 550.0)}


def test_static_watts_equal_operation_energy_over_latency(fpm_power_root):
    """At full coverage the published watts are summed energy over summed latency."""
    model = _qwen_fpm()
    rows, power_w = _decode_pair(model, _EXACT)
    database = fpm_power_root(model, power_w, rows=rows)
    summary = _static(model, database)

    # Hand-derived: decode = 32 x 6 + 32 x 7 + 1 x 8 = 424 ms and
    # 32 x 6 x 450 + 32 x 7 x 500 + 1 x 8 x 550 = 202,800 W-ms; prefill is
    # 40 ms at 300 W = 12,000 W-ms.
    assert summary.get_generation_latency_dict()["fpm_forward_decode"] == pytest.approx(424.0)
    assert summary.get_generation_energy_wms_dict()["fpm_forward_decode"] == pytest.approx(202_800.0)
    assert summary.get_context_energy_wms_dict()["fpm_forward_prefill"] == pytest.approx(12_000.0)
    expected = (12_000.0 + 202_800.0) / (40.0 + 424.0)
    energy, latency = _energy_and_latency(summary)
    assert summary.get_power_data_coverage() == 1.0
    assert summary.get_result_dict()["power_w"] == pytest.approx(energy / latency)
    assert summary.get_result_dict()["power_w"] == pytest.approx(expected)
    assert summary.get_e2e_power_avg() == pytest.approx(expected)
    assert summary.get_context_power_avg() == pytest.approx(_PREFILL_W)
    assert summary.get_generation_power_avg() == pytest.approx(202_800.0 / 424.0)
    # The same run configured by name publishes the same value.
    assert _static_by_name(database).get_result_dict()["power_w"] == pytest.approx(expected)


def test_static_coverage_binding_and_adapter_scale_only_powered_query_latencies(fpm_power_root):
    """Covered latency survives the native binding and a non-unit Python correction.

    The first decode query is unpowered, while the last two are powered.
    All three fold into one positive-energy entry, so coverage must be
    counted before that fold: 32 * 7 + 8 = 232 ms of 424 decode ms.
    """
    from aisim_core.sdk.config import RuntimeConfig
    from aisim_core.sdk.rust_engine_step import (
        _cached_engine_handle,
        _static_engine_kwargs,
        estimate_static_breakdown_with_power_coverage_with_rust,
    )

    model = _qwen_fpm()
    rows, watts = _decode_pair(model, {**_EXACT, 1026: (6.0, None)})
    database = fpm_power_root(model, watts, rows=rows)
    runtime = RuntimeConfig(batch_size=2, beam_width=1, isl=_ISL, osl=_OSL)
    handle = _cached_engine_handle(model, database)
    context, generation, ctx_covered, gen_covered = handle._run_static_per_op_with_coverage(
        **_static_engine_kwargs(runtime, "static", _STRIDE)
    )
    assert ctx_covered == pytest.approx(40.0)
    assert gen_covered == pytest.approx(232.0)
    assert sum(entry[1] for entry in context if entry[2] > 0) == pytest.approx(ctx_covered)
    assert sum(entry[1] for entry in generation) == pytest.approx(424.0)
    assert sum(entry[2] for entry in generation) == pytest.approx(32 * 7 * 500 + 8 * 550)
    covered_queries = 0.0
    for s, repeats in _STEPS:
        step = RuntimeConfig(batch_size=2, beam_width=1, isl=s - 1, osl=2)
        _, queries, _, _ = handle._run_static_per_op_with_coverage(**_static_engine_kwargs(step, "static_gen", _STRIDE))
        covered_queries += repeats * sum(entry[1] for entry in queries if entry[2] > 0)
    assert gen_covered == pytest.approx(covered_queries)

    scale = 2.5
    breakdown, covered = estimate_static_breakdown_with_power_coverage_with_rust(
        model, database, runtime, "static", _STRIDE, scale
    )
    ctx_latency, gen_latency, ctx_energy, gen_energy, *_ = breakdown
    assert covered == pytest.approx((40.0 * scale, covered_queries * scale))
    assert sum(ctx_latency.values()) == pytest.approx(40.0 * scale)
    assert sum(gen_latency.values()) == pytest.approx(424.0 * scale)
    assert sum(ctx_energy.values()) == pytest.approx(12_000.0 * scale)
    assert sum(gen_energy.values()) == pytest.approx((32 * 7 * 500 + 8 * 550) * scale)


def test_draft_scheme_static_cli_estimate_withholds_watts_at_full_coverage(fpm_power_root):
    """Step 5b for a run configured by name, where coverage alone would publish watts.

    Aggregate runs also exercise the draft-scheme gate, as covered below.
    """
    from aisim_core.sdk.speculation import SpeculationConfig

    rows = _power_rows(_qwen_fpm())
    rows[1]["batch_size"] = 8  # two requests verify four queries each
    database = fpm_power_root(_qwen_fpm(), _full_power, rows=rows)
    speculation = SpeculationConfig(
        kind=_EAGLE3["method"], params=_EAGLE3["params"], draft_config=_EAGLE3["draft_config"]
    )
    with pytest.warns(FutureWarning, match="Hybrid FPM/OP"):
        summary = _static_by_name(database, osl=2, speculation=speculation)

    assert summary.get_power_data_coverage() >= 0.9
    energy = {**summary.get_context_energy_wms_dict(), **summary.get_generation_energy_wms_dict()}
    assert any(name.startswith("draft_") and value > 0 for name, value in energy.items())
    assert energy["fpm_forward_prefill"] == pytest.approx(40.0 * 300.0)
    assert energy["fpm_forward_decode"] == pytest.approx(6.0 * 450.0)
    result = summary.get_result_dict()
    assert result["power_w"] is None
    assert result["ttft"] > 0 and result["tpot"] > 0


def test_aggregate_draft_scheme_withholds_watts_above_coverage_gate(fpm_power_root):
    """A powered target publishes 450 W; adding EAGLE-3 withholds watts despite sufficient coverage."""
    from aisim_core.sdk.backends.factory import get_backend
    from aisim_core.sdk.config import RuntimeConfig
    from aisim_core.sdk.speculation import SpeculationConfig

    plain = _qwen_fpm()
    rows = _agg_rows(plain)
    decode = next(row for row in rows if row["workload_kind"] == "decode")
    # Extend the target grid to cover ordinary decode and one- or
    # two-request EAGLE-3 batches (four verification tokens per request).
    rows += [
        dict(
            decode,
            cell_id=f"fpm-aggregate-draft-{batch}-{kv}",
            batch_size=batch,
            total_kv_read_tokens=kv,
            latency_ms=5.0 + kv / 1024,
        )
        for batch in (4, 8)
        for kv in (2, 512, 1024, 2048, 4096)
    ]
    database = fpm_power_root(plain, lambda row: 450.0, rows=rows)
    speculation = SpeculationConfig(
        kind=_EAGLE3["method"], params=_EAGLE3["params"], draft_config=_EAGLE3["draft_config"]
    )
    with pytest.warns(FutureWarning, match="Hybrid FPM/OP"):
        draft = _qwen_fpm(speculation=speculation)

    def run(model):
        # The deleted sweep's selected row used batch 1. Its EAGLE-3
        # coverage clears 0.9, isolating the draft gate from the coverage gate.
        runtime = RuntimeConfig(batch_size=1, beam_width=1, isl=512, osl=64)
        return get_backend(BACKEND).run_agg(model, database, runtime, ctx_tokens=512)

    published = run(plain)
    assert published.get_power_data_coverage() == pytest.approx(1.0)
    assert published.get_result_dict()["power_w"] == pytest.approx(450.0)
    assert published.get_e2e_power_avg() == pytest.approx(450.0)

    withheld = run(draft)
    assert 0.9 <= withheld.get_power_data_coverage() < 1.0
    assert withheld.has_sufficient_power_data()
    assert any(
        name.startswith("draft_") and energy > 0
        for group in withheld.get_aggregate_energy_breakdown().values()
        for name, energy in group.per_op_energy_wms.items()
    )
    assert withheld.get_result_dict()["power_w"] is None
    assert withheld.get_e2e_power_avg() is None
    assert withheld.get_result_dict()["ttft"] > 0
    assert withheld.get_result_dict()["tpot"] > 0


def _rewrite_as_schema(database, rows: list[dict], schema_version: int) -> None:
    """Replace the pair under ``database``'s root before any query loads it."""
    from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY
    from aisim_core.sdk.rust_engine_step import _engine_handle_cache_clear

    data_dir = Path(database.systems_root) / "data" / SYSTEM / BACKEND / _POWER_VERSION
    execution = dict(zip(EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY, strict=True))
    _write_pair(
        str(data_dir),
        [dict(row, **execution) for row in rows],
        sidecar_overrides={"schema_version": schema_version, "backend_version": _POWER_VERSION},
    )
    _engine_handle_cache_clear()


@pytest.mark.parametrize("schema", ["v7", "v8_all_null"])
def test_latency_only_pair_publishes_null_power_with_bit_identical_latency(fpm_power_root, schema):
    """v7 and all-null v8 pairs (v6 is in ``TestFPMPowerPublication``), also for a run configured by name."""
    model = _qwen_fpm()
    rows, power_w = _decode_pair(model, _EXACT)
    powered = _static(model, fpm_power_root(model, power_w, rows=rows))
    if schema == "v8_all_null":
        database = fpm_power_root(model, lambda row: None, rows=rows)
    else:
        database = fpm_power_root(model, None, rows=rows)
        _rewrite_as_schema(database, rows, 7)
    summary = _static(model, database)

    result = summary.get_result_dict()
    assert result["power_w"] is None
    assert summary.get_e2e_power_avg() is None
    assert summary.get_power_data_coverage() == 0.0
    assert _energy_and_latency(summary)[0] == 0.0
    # Power never feeds latency: every latency output is bit-identical
    # to the fully powered v8 pair with the same rows.
    for getter in ("get_context_latency_dict", "get_generation_latency_dict"):
        assert getattr(summary, getter)() == getattr(powered, getter)()
    for key in ("ttft", "tpot", "seq/s", "tokens/s/gpu"):
        assert result[key] == powered.get_result_dict()[key], key
    named = _static_by_name(database)
    assert (named.get_result_dict()["power_w"], named.get_power_data_coverage()) == (None, 0.0)
    assert (named.get_result_dict()["ttft"], named.get_result_dict()["tpot"]) == (result["ttft"], result["tpot"])


# D2/D8: decode windows that would drift more than 10% of their KV read keep
# latency and publish no power, so the low-KV end of every decode curve,
# down to its floor of about 2 tokens per request, is unpowered.
_LOW_KV = {4: (5.0, None), 1000: (6.0, None), 1060: (6.5, 450.0), 1120: (7.0, 460.0), 1200: (7.5, 470.0)}


def _one_step(model, database, s: int):
    """A static decode of one step at sequence length ``s`` (total KV ``2 * s``)."""
    summary = _static(model, database, mode="static_gen", isl=s - 1, osl=2)
    return (
        summary.get_generation_latency_dict()["fpm_forward_decode"],
        summary.get_generation_energy_wms_dict()["fpm_forward_decode"],
    )


def test_low_kv_queries_that_touch_unpowered_rows_have_no_energy(fpm_power_root):
    """Per query (D8): any unpowered row in the interpolation zeroes energy, never latency."""
    model = _qwen_fpm()
    rows, power_w = _decode_pair(model, _LOW_KV)
    partial = fpm_power_root(model, power_w, rows=rows)
    all_powered = _decode_pair(model, {kv: (ms, 450.0) for kv, (ms, _) in _LOW_KV.items()})[1]
    full = fpm_power_root(model, all_powered, rows=rows)
    for s, _ in _STEPS:
        latency, energy = _one_step(model, partial, s)
        assert latency == _one_step(model, full, s)[0]
        if 2 * s < 1060:
            # 1026 interpolates between the unpowered 1000 row and the powered 1060 row.
            assert energy == 0.0
        else:
            # Both neighbours carry power; power follows the latency weights.
            assert 450.0 * latency < energy < 470.0 * latency


def test_low_kv_unpowered_rows_reduce_coverage_by_their_query_latency(fpm_power_root):
    """Coverage is the latency share of the queries that touch only powered rows.

    ``TestFPMStaticPowerCoverage`` uses exact anchors; here queries
    interpolate next to unpowered low-KV rows and the gate is also read
    from a run configured by name. The decode steps query total KV
    1026, 1090 and 1154. 1026 lies between
    the unpowered 1000 row and the powered 1060 row, so its interpolation
    touches an unpowered row and the query is uncovered. 1090 (1060-1120)
    and 1154 (1120-1200) touch only powered rows. With per-step latencies
    L1, L2, L3 and repeats 32, 32, 1:

        coverage = (40 + 32 * L2 + L3) / (40 + 32 * (L1 + L2) + L3)

    Each L is the latency of a one-step static run at the same step, so the
    expected value follows from the rows alone, not from the folded total.
    """
    model = _qwen_fpm()
    rows, power_w = _decode_pair(model, _LOW_KV)
    database = fpm_power_root(model, power_w, rows=rows)

    l1, l2, l3 = (_one_step(model, database, s)[0] for s, _ in _STEPS)
    covered = _PREFILL_MS + 32 * l2 + l3
    total = _PREFILL_MS + 32 * (l1 + l2) + l3
    coverage = covered / total
    assert coverage < 0.9

    summary = _static(model, database)
    assert summary.get_generation_latency_dict()["fpm_forward_decode"] == pytest.approx(total - _PREFILL_MS)
    assert summary.get_power_data_coverage() == pytest.approx(coverage)
    # SDK gate (step 5c): watts withheld, energy and latency kept.
    assert summary.get_result_dict()["power_w"] is None
    assert summary.get_generation_power_avg() is None
    assert summary.get_generation_energy_wms_dict()["fpm_forward_decode"] > 0
    # The same run configured by name: latency kept, watts withheld with the true coverage.
    named = _static_by_name(database)
    assert named.get_result_dict()["power_w"] is None
    assert not named.has_sufficient_power_data()
    assert named.get_power_data_coverage() == pytest.approx(coverage)
    assert named.get_result_dict()["ttft"] == summary.get_result_dict()["ttft"]
    assert named.get_result_dict()["tpot"] == summary.get_result_dict()["tpot"]


# ---------------------------------------------------------------------------
# Replay and unified CLI: schema-8 FPM power, with fitted roles unsupported
# ---------------------------------------------------------------------------

_UNSUPPORTED_REASON = "timing provider does not expose typed operation energy evidence"


@pytest.fixture
def powered_engine_config(fpm_power_root, monkeypatch):
    """Unified ``engine``/``traffic`` mapping over a fully powered v8 pair.

    The pair holds one powered grid per attention-DP size. Returns
    ``build(attention_data=1) -> dict``.
    """

    def build(attention_data: int = 1) -> dict:
        rows = []
        for dp in (1, 2):
            grid = _agg_rows(_qwen_fpm(attention_dp_size=dp))
            rows += [dict(row, cell_id=f"{row['cell_id']}-dp{dp}") for row in grid]
        model = _qwen_fpm()
        database = fpm_power_root(model, lambda row: 450.0, rows=rows)
        root = Path(database.systems_root)
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(root))
        monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")
        parquet = root / "data" / SYSTEM / BACKEND / _POWER_VERSION / "fpm_forward_perf.parquet"
        table = pq.read_table(parquet)
        assert json.loads(parquet.with_suffix(".metadata.json").read_text())["schema_version"] == 8
        assert table["power_w"].null_count == 0
        return {
            "engine": {
                "mode": "aggregated",
                "model": "Qwen/Qwen3-0.6B",
                "hardware": SYSTEM,
                "backend": BACKEND,
                "backend_version": _POWER_VERSION,
                "context_length": 1024,
                "workers": {
                    "aggregated": {
                        "parallelism": {"replicas": 1, "attention_data": attention_data},
                        "kv_cache": {"prefix_caching": False, "capacity": {"type": "fixed", "blocks": 128}},
                        "timing": {
                            "estimation_mode": "fpm_interpolation",
                            "estimator_config": {"fpm_interpolation": {"fpm_parquet_path": str(parquet)}},
                        },
                    }
                },
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 512, "output_tokens": 3},
                "load": {"type": "concurrency", "concurrency": 2},
                "stop": {"requests": 2},
            },
        }

    return build


def _assert_replay_power_unsupported(diagnostics: dict) -> None:
    assert diagnostics["publication_status"] == "unsupported"
    assert diagnostics["power_w"] is None
    assert diagnostics["power_coverage"] is None
    assert _UNSUPPORTED_REASON in diagnostics["unavailable_reason"]


@pytest.mark.parametrize("attention_data", [1, 2], ids=["dp1", "attention_dp2"])
def test_unified_predict_publishes_powered_fpm(powered_engine_config, tmp_path, capsys, attention_data):
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(powered_engine_config(attention_data)))
    out = tmp_path / "out"
    assert main(["predict", "-c", str(path), "--detail", "energy", "--format", "json", "--output-dir", str(out)]) == 0
    payload = json.loads(capsys.readouterr().out)
    summary = payload["summary"]
    assert summary["completed_requests"] == 2
    assert summary["mean_ttft_ms"] > 0 and summary["mean_tpot_ms"] > 0
    # Every anchor is 450 W, so E = 450 * L for each component, including
    # positive mixed decode marginals: E_target - E_floor = 450 * L_marginal.
    # Summing working ranks preserves 450 W and complete coverage at either DP.
    assert summary["power_w"] == pytest.approx(450.0)
    assert summary["power_coverage"] == pytest.approx(1.0)
    energy = payload["details"]["sections"]["energy"]
    assert energy["status"] == "available"
    diagnostics = energy["diagnostics"]
    assert diagnostics["publication_status"] == "available"
    assert diagnostics["power_w"] == pytest.approx(450.0)
    assert diagnostics["power_coverage"] == pytest.approx(1.0)
    assert diagnostics["latency_ms"] > 0
    assert diagnostics["energy_wms"] == pytest.approx(450.0 * diagnostics["latency_ms"])
    assert diagnostics["covered_latency_ms"] == pytest.approx(diagnostics["latency_ms"])
    [saved] = out.rglob("prediction.json")
    report = json.loads(saved.read_text())
    assert report["power_w"] == pytest.approx(450.0)
    assert report["power_coverage"] == pytest.approx(1.0)
    assert report["power_diagnostics"] == diagnostics


def test_unified_recommend_publishes_powered_fpm(powered_engine_config):
    from aisim.config import CoreRecommendationConfig
    from aisim.recommend import run_recommendation
    from aisim.runner import EngineReplayRunnerFactory

    raw = powered_engine_config()
    worker = raw["engine"]["workers"]["aggregated"]
    worker["parallelism"] = {"preset": False, "replicas": 1, "tensor": 1, "pipeline": 1, "attention_data": 1}
    raw["optimization"] = {"target": "throughput", "constraints": {"max_candidate_gpus": 1}}
    raw["optimizer"] = {"algorithm": "random", "max_trials": 1, "parallelism": 1}
    result = run_recommendation(
        CoreRecommendationConfig.model_validate(raw),
        stack="engine",
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
    )
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["forward_pass_estimators"]["agg"]["config"]["estimation_mode"] == "fpm_interpolation"
    assert candidate.metrics["mean_tpot_ms"] > 0
    assert candidate.metrics["power_w"] == pytest.approx(450.0)
    assert candidate.metrics["power_coverage"] == pytest.approx(1.0)
    [record] = result.candidates
    power = record.provenance.power
    assert power["power_w"] == pytest.approx(450.0)
    assert power["power_coverage"] == pytest.approx(1.0)
    assert power["publication_status"] == "available"


def test_replay_of_restored_regression_role_keeps_power_unsupported(tmp_path):
    from dataclasses import replace

    from aisim import _runtime
    from aisim_core.sdk import RustForwardPassPerfModel

    from .test_fpm_state_snapshot import _regression_config, _stream

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    model = RustForwardPassPerfModel.best_available(replace(_regression_config(), model=str(checkpoint)))
    model.tune_with_fpms(_stream(7, 400))
    saved = model.save_state_snapshot(tmp_path / "regression")
    restored = RustForwardPassPerfModel.best_available(state_snapshot=tmp_path / "regression")
    assert restored.diagnostics()["provenance"]["selected_estimation_mode"] == "fpm_regression"
    model.close()
    restored.close()

    payload = {
        "spec": {
            "version": 1,
            "topology": {"kind": "aggregated", "workers": {"initial_workers": 1}},
            "engine": {
                "rank": {
                    "backend": "vllm",
                    "block_size": 64,
                    "num_gpu_blocks": 4096,
                    "timing_model": {"type": "external", "provider": "aic", "config": saved},
                }
            },
            "requests": [{"id": "r0", "arrival_time_ms": 0.0, "input_tokens": 512, "output_tokens": 3}],
        },
    }
    report = json.loads(_runtime.run_replay_json(json.dumps(payload)))
    assert report["completed_requests"] == 1
    assert report["mean_ttft_ms"] > 0
    assert report["power_w"] is None
    assert report["power_coverage"] is None
    _assert_replay_power_unsupported(report["power_diagnostics"])
