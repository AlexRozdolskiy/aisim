# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Includes changes adapted from:
# https://github.com/ai-dynamo/aiconfigurator/blob/6290c161a354da5250c391bd43372b2e9c6f4a51/tests/unit/sdk/test_fpm_forward.py

"""Unit tests for forward_model="fpm": FPMForwardOp construction, the
centralized model rewrite, and static/mixed-step routing through the compiled
Rust engine (``Op::FpmForward``; the loader/query machinery lives in
``perf_database/fpm_forward.rs`` with its own tests).

Synthetic parquet/metadata pairs are written directly from the documented
``aic_fpm_forward_perf`` schema — deliberately NOT via collector code, so
this suite doubles as the producer/consumer contract test on the modeling
side of the module boundary.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
import shutil
from pathlib import Path
from typing import ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from aisim.compiler import prediction_to_replay_spec
from aisim.config import CorePredictionConfig
from aisim.main import main
from aisim.runner import EngineReplayRunnerFactory
from aisim.sweeper.replay import ReplayOutputRequirements
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel, common, models
from aisim_core.sdk import config as sdk_config
from aisim_core.sdk.backends.factory import get_backend
from aisim_core.sdk.engine import EngineHandle, compile_engine
from aisim_core.sdk.errors import PerfDataNotAvailableError
from aisim_core.sdk.fpm_config import FpmCompileConfig
from aisim_core.sdk.operations import FPMForwardOp
from aisim_core.sdk.operations.fpm_forward import _CELL_MATCH_COLUMNS
from aisim_core.sdk.perf_database import PerfDatabase

pytestmark = pytest.mark.unit

SYSTEM = "h200_sxm"
BACKEND = "vllm"
VERSION = "test-fpm-version"
MODEL_PATH = "test-org/test-model"

import aisim_core

_CORE_SYSTEMS = os.path.join(os.path.dirname(aisim_core.__file__), "systems")


def test_fpm_compile_context_uses_rust_defaults_without_python_fallbacks(monkeypatch):
    resolved = {"text_only": True, "unrecorded_quant_modes": ["fmha"], "fpm_parquet_path": "/profile.parquet"}
    calls = []

    class RustOptions:
        @staticmethod
        def _normalize_fpm_options(payload, fmha, comm, has_profile):
            calls.append((json.loads(payload), fmha, comm, has_profile))
            return json.dumps(resolved)

    monkeypatch.setattr(aisim_core, "RustForwardPassPerfModel", RustOptions)
    context = FpmCompileConfig(attention_backend="FLASHINFER_MLA")
    assert calls == [({}, None, None, False)]
    assert context.options == resolved
    assert context.cache_identity() == {"options": resolved, "attention_backend": "FLASHINFER_MLA"}


def test_fpm_compile_context_survives_model_copy_and_cannot_be_mutated():
    import copy
    import pickle
    from dataclasses import FrozenInstanceError, replace

    context = FpmCompileConfig({"text_only": True, "unrecorded_quant_modes": ["fmha", "comm"]})
    model_config = _model_config(forward_model="fpm", fpm_config=context)
    expected = context.cache_identity()
    context.options["unrecorded_quant_modes"].clear()
    with pytest.raises(FrozenInstanceError):
        context.attention_backend = "other"
    for copied in (copy.deepcopy(model_config), pickle.loads(pickle.dumps(model_config)), replace(model_config)):
        assert copied.fpm_config.cache_identity() == expected


def test_fpm_execution_identity_and_dcp_are_independent_fields():
    from aisim_core.sdk.engine import _fpm_spec_dict
    from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS

    execution = ("checkpoint-digest", "decoder_bounded", "hbm_tp_sharded", "text")
    op = FPMForwardOp("prefill", _model_config(tp_size=4, dcp_size=4), MODEL_PATH, sol_ops=[], execution=execution)
    identity = dict(zip(_CELL_MATCH_COLUMNS, op._match_identity, strict=True))
    assert tuple(identity[field] for field in EXECUTION_COLUMNS) == execution
    assert "dcp" not in identity
    assert _fpm_spec_dict(op)["FpmForward"]["dcp_size"] == 4


def _row(
    workload_kind: str,
    batch_size: int,
    total_prefill_tokens: int,
    total_kv_read_tokens: int,
    latency_ms: float,
    *,
    model_path: str = MODEL_PATH,
    identity: dict | None = None,
) -> dict:
    base_identity = {
        "gemm_quant_mode": "bfloat16",
        "moe_quant_mode": "",
        "fmha_quant_mode": "",
        "comm_quant_mode": "half",
        "kv_cache_dtype": "bfloat16",
        "tp": "1",
        "pp": "1",
        "dp": "1",
        "moe_tp": "1",
        "moe_ep": "1",
        "cp": "1",
        "moe_backend": "auto",
        "attention_backend": "auto",
        "enable_wideep": False,
        "enable_eplb": False,
    }
    if identity:
        base_identity.update(identity)
    # Identity dicts built from an op's _match_identity carry str(bool)
    # ("True"/"False"); the parquet columns are REAL booleans.
    for knob in ("enable_wideep", "enable_eplb"):
        if isinstance(base_identity[knob], str):
            base_identity[knob] = base_identity[knob] == "True"
    return {
        "cell_id": f"fpm-test-{workload_kind}",
        "model_path": model_path,
        "system": SYSTEM,
        "backend": BACKEND,
        "backend_version": VERSION,
        "weight_quantization": base_identity["gemm_quant_mode"],
        "gemm_quant_mode": base_identity["gemm_quant_mode"],
        "moe_quant_mode": base_identity["moe_quant_mode"] or None,
        "fmha_quant_mode": base_identity["fmha_quant_mode"] or None,
        "comm_quant_mode": base_identity["comm_quant_mode"] or None,
        "kv_cache_dtype": base_identity["kv_cache_dtype"],
        "tp": int(base_identity["tp"]),
        "pp": int(base_identity["pp"]),
        "dp": int(base_identity["dp"]),
        "moe_tp": int(base_identity["moe_tp"]),
        "moe_ep": int(base_identity["moe_ep"]),
        "cp": int(base_identity["cp"]),
        "moe_backend": base_identity["moe_backend"],
        "attention_backend": base_identity["attention_backend"],
        "enable_wideep": base_identity["enable_wideep"],
        "enable_eplb": base_identity["enable_eplb"],
        "workload_kind": workload_kind,
        "batch_size": batch_size,
        "total_prefill_tokens": total_prefill_tokens,
        "total_kv_read_tokens": total_kv_read_tokens,
        "partition_policy": "balanced_v1",
        "latency_ms": latency_ms,
    }


def _write_pair(data_dir: str, rows: list[dict], *, sidecar_overrides: dict | None = None) -> str:
    os.makedirs(data_dir, exist_ok=True)
    parquet_path = os.path.join(data_dir, "fpm_forward_perf.parquet")
    table = pa.Table.from_pylist(rows)
    if "power_w" in table.column_names:
        # Schema 8 requires a DOUBLE column, even when every value is null.
        index = table.column_names.index("power_w")
        table = table.set_column(index, "power_w", table["power_w"].cast(pa.float64()))
    pq.write_table(table, parquet_path)
    with open(parquet_path, "rb") as handle:
        parquet_sha = hashlib.sha256(handle.read()).hexdigest()
    metadata = {
        "schema_name": "aic_fpm_forward_perf",
        "schema_version": 6,
        "coordinate_system": "iteration_totals_balanced_v1",
        "measurement_policy": "dynamo_native_single_sample_v1",
        "row_count": len(rows),
        "parquet_sha256": parquet_sha,
        "system": SYSTEM,
        "backend": BACKEND,
        "backend_version": VERSION,
    }
    metadata.update(sidecar_overrides or {})
    with open(os.path.join(data_dir, "fpm_forward_perf.metadata.json"), "w") as handle:
        json.dump(metadata, handle)
    return parquet_path


def _model_config(**overrides) -> sdk_config.ModelConfig:
    defaults = dict(
        tp_size=1,
        pp_size=1,
        gemm_quant_mode=common.GEMMQuantMode.bfloat16,
        kvcache_quant_mode=common.KVCacheQuantMode.bfloat16,
    )
    defaults.update(overrides)
    return sdk_config.ModelConfig(**defaults)


def test_fpm_request_identity_asks_for_cells_collected_without_wideep():
    """The tables keep the ``enable_wideep`` column and the collector records only False in it.
    No ``ModelConfig`` field feeds it, so nothing on the config can move a request off those cells."""
    config = _model_config()
    config.enable_wideep = True  # a stray attribute, not a field
    op = FPMForwardOp("decode", config, MODEL_PATH, sol_ops=[])
    identity = dict(zip(_CELL_MATCH_COLUMNS, op._match_identity, strict=True))
    assert (identity["enable_wideep"], identity["enable_eplb"]) == ("False", "False")


@pytest.fixture
def fpm_database_probe(tmp_path, request):
    """Invented K3 timings with real loader identity, not measured GPU data."""
    from aisim_core.sdk.engine import _fpm_spec_dict
    from aisim_core.sdk.fpm_identity import (
        EXECUTION_COLUMNS,
        LEGACY_EXECUTION_IDENTITY,
        speculative_execution_identity,
    )

    speculative = getattr(request, "param", True)
    execution = speculative_execution_identity(
        "1" * 40,
        {
            "kind": "speculative_round",
            "method": "eagle3",
            "num_draft_tokens": 3,
            "draft_model": "test/draft",
            "draft_revision": "2" * 40,
            "timing_scope": "model_step_cuda",
        },
    )
    if not speculative:
        execution = LEGACY_EXECUTION_IDENTITY
    shutil.copy(Path(_CORE_SYSTEMS) / f"{SYSTEM}.yaml", tmp_path / f"{SYSTEM}.yaml")
    policy = "vllm_native_fpm_model_step_cuda_v1" if speculative else "dynamo_native_single_sample_v1"
    rows, ops = [], {}
    for phase, tokens, kv, latency in [("prefill", 32, 0, 11.0), ("decode", 0, 128, 7.0)]:
        op = FPMForwardOp(phase, _model_config(), MODEL_PATH, sol_ops=[], execution=execution)
        identity = dict(zip(_CELL_MATCH_COLUMNS, op._match_identity, strict=True))
        row = _row(phase, 1, tokens, kv, latency if speculative else 2.0, identity=identity)
        row.update(dict(zip(EXECUTION_COLUMNS, execution, strict=True)))
        if speculative:
            row.update(
                kv_seed_regime="real_kv",
                measurement_policy=policy,
                timing_scope="model_step_cuda",
                measurement_reduction="single_sample",
                source_sample_count=1,
            )
        rows.append(row)
        ops[phase] = _fpm_spec_dict(op)
        ops[phase]["FpmForward"]["interpolation"] = "direct"
    _write_pair(
        str(tmp_path / "data" / SYSTEM / BACKEND / VERSION),
        rows,
        sidecar_overrides={
            "schema_version": 7,
            "measurement_policy": policy,
            **({"timing_scope": "model_step_cuda"} if speculative else {}),
        },
    )
    database = PerfDatabase(SYSTEM, BACKEND, VERSION, systems_root=str(tmp_path))
    return EngineHandle.for_database(database, systems_path=str(tmp_path)), ops


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("entry", ["evaluate_ops_json", "evaluate_ops_sol_json"])
@pytest.mark.parametrize("shape", ["direct", "nested", "sol_ops"])
def test_database_probe_rejects_ad_hoc_sd_rounds(fpm_database_probe, phase, entry, shape):
    handle, ops = fpm_database_probe
    op = ops[phase]
    if shape == "nested":
        op = {"TokenScale": {"op": op, "numerator": 1, "denominator": 1}}
        op = {"Overlap": {"name": "nested_overlap", "group_a": [], "group_b": [op]}}
        op = {"Fallback": {"name": "nested_fallback", "primary": op, "fallback": []}}
        op = {
            "Dsv41Stage": {
                "name": "nested_stage",
                "is_context": phase == "prefill",
                "decoder_replay": False,
                "bounded": False,
                "window_size": 128,
                "children": [op],
            }
        }
    elif shape == "sol_ops":
        outer = dict(op["FpmForward"], sol_ops=[op])
        outer["match_identity"] = list(outer["match_identity"])
        outer["match_identity"][16] = "full"
        op = {"FpmForward": outer}
    with pytest.raises(ValueError, match="SD-round"):
        getattr(handle, entry)(
            json.dumps([op]), is_context=phase == "prefill", batch_size=1, s=32 if phase == "prefill" else 128
        )


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("fpm_database_probe", [False], indirect=True)
def test_database_probe_keeps_ad_hoc_ar_queries(fpm_database_probe, phase):
    handle, ops = fpm_database_probe
    result = handle.evaluate_ops_json(
        json.dumps([ops[phase]]), is_context=phase == "prefill", batch_size=1, s=32 if phase == "prefill" else 128
    )
    assert result[0][1] == 2.0  # Synthetic AR row, not the 7/11 ms full K3 round.


_NATIVE_FPM_CONTRACTS = {
    "vllm": (
        "vllm_native_fpm_prefix_seed_median_v1",
        "glm53flash_prefix_cache_real_seed_v1",
        "dynamo_vllm_instrumented_scheduler_fpm_wall_time",
    ),
    "sglang": (
        "sglang_native_fpm_radix_seed_median_v1",
        "glm53flash_sglang_radix_real_seed_v1",
        "sglang_native_fpm_rank0_device_timer_wall_time",
    ),
}


def _median_pair_request(tmp_path, backend, *, model_path="zai-org/GLM-5.3-Flash", version=None, tp=2, points=None):
    """Synthetic measured medians, independent of the production writer.

    There are no operator tables, so the public SILICON query must use these
    exact already-reduced millisecond values, without SOL or per-sample scaling.
    """
    system = "gb300"
    version = version or ("0.31.0" if backend == "vllm" else "0.5.20")
    systems_root = tmp_path / "systems"
    systems_root.mkdir()
    shutil.copy(Path(_CORE_SYSTEMS) / f"{system}.yaml", systems_root / f"{system}.yaml")
    model = models.get_model(
        model_path, sdk_config.ModelConfig(tp_size=tp, moe_tp_size=tp, moe_ep_size=1, forward_model="fpm"), backend
    )
    identity = dict(zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True))
    policy, protocol, boundary = _NATIVE_FPM_CONTRACTS[backend]
    rows = [
        _row(phase, batch, q, kv, latency, model_path=model_path, identity=identity)
        | {key: identity[key] for key in _CELL_MATCH_COLUMNS[-4:]}
        | dict(
            system=system,
            backend=backend,
            backend_version=version,
            measurement_policy=policy,
            global_warmup_iterations=0,
            warmup_repeats=5,
            measurement_repeats=10,
            state_protocol=protocol,
            timing_boundary=boundary,
            kv_seed_regime="n/a" if phase == "prefill" and kv == 0 else "real_kv",
        )
        for phase, batch, q, kv, latency in (
            points
            if points is not None
            else [
                ("prefill", 1, 512, 0, 13.25),
                ("prefill", 1, 1024, 0, 26.5),
                ("decode", 1, 0, 512, 7.125),
                ("decode", 1, 0, 1024, 14.25),
            ]
        )
    ]
    metadata = dict(
        schema_version=7,
        system=system,
        backend=backend,
        backend_version=version,
        measurement_policy=policy,
        warmup_repeats=5,
        measurement_repeats=10,
    )
    path = _write_pair(str(tmp_path / "measured"), rows, sidecar_overrides=metadata)
    config = ForwardPassPerfModelConfig(
        model=model_path,
        system=system,
        backend=backend,
        backend_version=version,
        worker_type="aggregated",
        tp=tp,
        moe_tp_size=tp,
        moe_ep_size=1,
        database_mode="SILICON",
        strict_provenance=True,
        estimation_mode="fpm_interpolation",
        fallback_policy="deny",
        systems_paths=(str(systems_root),),
        estimator_config={"fpm_interpolation": {"fpm_parquet_path": path}},
    )
    return config, rows, metadata


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize("model_path", ["Qwen/Qwen3-0.6B", "zai-org/GLM-5.3-Flash"])
def test_speculative_fpm_query_scales_widened_stp_once(tmp_path, backend, model_path):
    import copy

    # TEST_ONLY anchors: latency = B + K_total/1024 ms. Different batch and
    # KV coordinates distinguish the intended mapping from B-only scaling,
    # double widening and accidental multiplication of total KV.
    points = [("prefill", 1, 512, 0, 13.0)] + [
        ("decode", batch, 0, kv, batch + kv / 1024) for batch in range(1, 11) for kv in (1024, 2048)
    ]
    config, _, _ = _median_pair_request(tmp_path, backend, model_path=model_path, points=points)
    model = RustForwardPassPerfModel.best_available(config)
    ranks = [
        {"scheduled_requests": {"num_decode_requests": 1, "sum_decode_kv_tokens": 1024}},
        {"scheduled_requests": {"num_decode_requests": 2, "sum_decode_kv_tokens": 2048}},
    ]
    original = copy.deepcopy(ranks)
    try:
        assert model.estimate_forward_pass_time_ms(ranks) == 4.0
        for depth, factor in [(1, 1.33), (2, 1.41), (3, 1.49), (4, 1.57)]:
            # The second rank has the largest STP latency: 2*(d+1) + 2 ms.
            baseline = 2 * (depth + 1) + 2
            expected = baseline * factor
            assert model.estimate_forward_pass_time_ms(ranks, draft_length=depth) == pytest.approx(expected)
            detail = model.estimate_forward_pass_detailed(ranks, draft_length=depth)
            assert detail["latency_ms"] == pytest.approx(expected)
            assert detail["scaling_factor"] == pytest.approx(factor)
            assert detail["draft_length"] == depth
            assert detail["stp_reference"]["latency_ms"] == baseline
            assert detail["stp_reference"]["max_rank"] == 1
        assert ranks == original
        # A fully prefix-cached prefill schedules no fresh token: decode-only.
        cached = copy.deepcopy(ranks)
        cached[1]["scheduled_requests"].update(num_prefill_requests=1, sum_prefill_kv_tokens=4096)
        assert model.estimate_forward_pass_time_ms(cached, draft_length=2) == pytest.approx(8 * 1.41)
        assert model.estimate_forward_pass_time_ms(ranks) == 4.0
        assert "stp_reference" not in model.estimate_forward_pass_detailed(ranks)
        assert model.estimate_forward_pass_time_ms({}, draft_length=2) == 0.0
    finally:
        model.close()


@pytest.mark.parametrize("invalid", [0, -1, True, False, 1.5, 2.0, "3", 2**32 - 1, 2**32])
def test_speculative_fpm_rejects_invalid_draft_length(invalid):
    model = RustForwardPassPerfModel.best_available(
        {
            "model": "test/model",
            "system": "test",
            "backend": "vllm",
            "worker_type": "decode",
            "estimation_mode": "fpm_regression",
        }
    )
    try:
        for query in [model.estimate_forward_pass_time_ms, model.estimate_forward_pass_detailed]:
            with pytest.raises(ValueError, match="draft_length must be a positive integer"):
                query({}, draft_length=invalid)
    finally:
        model.close()


@pytest.mark.parametrize("decode_requests", [0, 2])
def test_speculative_fpm_rejects_prefill_and_mixed_work(decode_requests):
    model = RustForwardPassPerfModel.best_available(
        {
            "model": "test/model",
            "system": "test",
            "backend": "vllm",
            "worker_type": "aggregated",
            "estimation_mode": "fpm_regression",
        }
    )
    try:
        with pytest.raises(ValueError, match="pure decode"):
            model.estimate_forward_pass_time_ms(
                {
                    "scheduled_requests": {
                        "num_prefill_requests": 1,
                        "sum_prefill_tokens": 8,
                        "num_decode_requests": decode_requests,
                    }
                },
                draft_length=2,
            )
    finally:
        model.close()


# TEST_ONLY invented values on and off the 4-token grid; never measured data.
_UNALIGNED_PREFIXES = (122, 125, 131, 134, 4346, 4349, 4355, 4358)


def _prefix_metrics(batch, query, prefix):
    metrics = _median_metrics("prefill", batch * query)
    metrics["scheduled_requests"].update(num_prefill_requests=batch, sum_prefill_kv_tokens=batch * prefix)
    return metrics


def test_public_glm_fpm_predicts_unaligned_prefixes(tmp_path):
    # Align-4 is a collection rule; predictions for any prefix are never refused.
    points = [("prefill", 1, 32, p, 15.0) for p in _UNALIGNED_PREFIXES]
    config, _, _ = _median_pair_request(tmp_path, "vllm", points=points)
    predictor = RustForwardPassPerfModel.best_available(config)
    try:
        for prefix in _UNALIGNED_PREFIXES:
            assert predictor.estimate_forward_pass_time_ms(_prefix_metrics(1, 32, prefix)) == 15.0
    finally:
        predictor.close()


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_public_glm_fpm_refuses_expert_parallel_without_an_ep_cell(tmp_path, backend):
    # Only a pure-TP4 cell exists. EP4 with TP4 attention has the same
    # attention TP but a different MoE identity: it must find no cell instead
    # of borrowing the TP4 measurements.
    config, _, _ = _median_pair_request(tmp_path, backend, tp=4)
    tp4 = RustForwardPassPerfModel.best_available(config)
    try:
        assert tp4.estimate_forward_pass_time_ms(_median_metrics("decode", 512)) == 7.125
    finally:
        tp4.close()
    ep4 = ForwardPassPerfModelConfig(**(config.to_dict() | {"moe_tp_size": 1, "moe_ep_size": 4}))
    with pytest.raises(PerfDataNotAvailableError, match=r'No FPM cell matches .*moe_tp="1", moe_ep="4"'):
        RustForwardPassPerfModel.best_available(ep4)


def _median_metrics(phase, tokens):
    return dict(
        version=1,
        wall_time=1.0,
        scheduled_requests=dict(
            num_prefill_requests=int(phase == "prefill"),
            num_decode_requests=int(phase == "decode"),
            sum_prefill_tokens=tokens if phase == "prefill" else 0,
            sum_prefill_kv_tokens=0,
            sum_decode_kv_tokens=tokens if phase == "decode" else 0,
            var_prefill_length=0.0,
            var_decode_kv_tokens=0.0,
        ),
    )


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize("model_path", ["zai-org/GLM-5.3-Flash", "nvidia/GLM-5.3-Flash-NVFP4"])
def test_public_median_fpm_preserves_ms_interpolation_and_saved_identity(tmp_path, backend, model_path):
    config, rows, metadata = _median_pair_request(tmp_path, backend, model_path=model_path)
    median = RustForwardPassPerfModel.best_available(config)
    resolved = median.diagnostics()["provenance"]["config"]
    restored = RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**resolved))
    # The legacy table has the identical numerical data. Only its measurement
    # contract differs; this anchors unchanged interpolation without copying math.
    legacy_rows = [
        {
            k: v
            for k, v in row.items()
            if k
            not in {
                "measurement_policy",
                "global_warmup_iterations",
                "warmup_repeats",
                "measurement_repeats",
                "state_protocol",
                "timing_boundary",
            }
        }
        for row in rows
    ]
    legacy_path = _write_pair(
        str(tmp_path / "legacy"),
        legacy_rows,
        sidecar_overrides=metadata | {"measurement_policy": "dynamo_native_single_sample_v1"},
    )
    legacy_config = config.to_dict() | {"estimator_config": {"fpm_interpolation": {"fpm_parquet_path": legacy_path}}}
    legacy = RustForwardPassPerfModel.best_available(legacy_config)
    try:
        assert restored.diagnostics()["provenance"]["config"] == resolved
        for phase, endpoints in [("prefill", (13.25, 26.5)), ("decode", (7.125, 14.25))]:
            for tokens, expected in [(512, endpoints[0]), (1024, endpoints[1]), (768, None)]:
                metrics = _median_metrics(phase, tokens)
                value = median.estimate_forward_pass_time_ms(metrics)
                assert value == restored.estimate_forward_pass_time_ms(metrics)
                assert value == legacy.estimate_forward_pass_time_ms(metrics)
                if expected is not None:
                    assert value == expected
                else:
                    assert endpoints[0] < value < endpoints[1]
    finally:
        median.close()
        restored.close()
        legacy.close()


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize(
    "key,value",
    [
        ("measurement_policy", "dynamo_native_single_sample_v1"),
        ("measurement_policy", None),
        ("measurement_policy", "MISSING"),
        ("global_warmup_iterations", 1),
        ("warmup_repeats", 4),
        ("measurement_repeats", 1),
        ("measurement_repeats", 10.0),
        ("measurement_repeats", "10"),
        ("measurement_repeats", True),
        ("measurement_repeats", None),
        ("measurement_repeats", "MISSING"),
        ("state_protocol", "wrong"),
        ("state_protocol", None),
        ("state_protocol", "MISSING"),
        ("timing_boundary", "wrong"),
        ("timing_boundary", None),
        ("timing_boundary", "MISSING"),
        ("kv_seed_regime", "fake_fallback"),
    ],
)
def test_public_median_fpm_rejects_row_contract_before_prediction(tmp_path, backend, key, value):
    config, rows, metadata = _median_pair_request(tmp_path, backend)
    # A whole-column type change is valid parquet but invalid protocol. A
    # single contradictory row tests that valid siblings cannot hide a mix.
    changed = rows if value == "MISSING" or type(value) in (float, bool) or value == "10" else [rows[1]]
    for row in changed:
        if value == "MISSING":
            row.pop(key)
        else:
            row[key] = value
    _write_pair(str(tmp_path / "measured"), rows, sidecar_overrides=metadata)
    with pytest.raises((ValueError, RuntimeError), match="fake_fallback" if key == "kv_seed_regime" else key):
        model = RustForwardPassPerfModel.best_available(config)
        try:
            model.estimate_forward_pass_time_ms(_median_metrics("prefill", 512))
        finally:
            model.close()


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize(
    "key,value",
    [
        ("schema_version", 6),
        ("measurement_policy", "per_row"),
        ("measurement_policy", "OTHER_BACKEND"),
        ("warmup_repeats", 4),
        ("warmup_repeats", None),
        ("warmup_repeats", "MISSING"),
        ("measurement_repeats", 1),
        ("measurement_repeats", 10.0),
        ("measurement_repeats", "10"),
        ("measurement_repeats", True),
        ("measurement_repeats", None),
        ("measurement_repeats", "MISSING"),
    ],
)
def test_public_median_fpm_rejects_sidecar_contract(tmp_path, backend, key, value):
    config, rows, metadata = _median_pair_request(tmp_path, backend)
    if value == "OTHER_BACKEND":
        value = _NATIVE_FPM_CONTRACTS["sglang" if backend == "vllm" else "vllm"][0]
    if value == "MISSING":
        metadata.pop(key)
    else:
        metadata[key] = value
    _write_pair(str(tmp_path / "measured"), rows, sidecar_overrides=metadata)
    with pytest.raises((ValueError, RuntimeError), match="measurement_policy|median sidecar"):
        model = RustForwardPassPerfModel.best_available(config)
        try:
            model.estimate_forward_pass_time_ms(_median_metrics("prefill", 512))
        finally:
            model.close()


@pytest.mark.parametrize("optional_policy", [None, "historical-label"])
def test_legacy_single_sample_optional_row_policy_retains_prior_behavior(tmp_path, optional_policy):
    config, rows, metadata = _median_pair_request(tmp_path, "vllm")
    for row in rows:
        row["measurement_policy"] = optional_policy
        for key in (
            "state_protocol",
            "timing_boundary",
            "global_warmup_iterations",
            "warmup_repeats",
            "measurement_repeats",
        ):
            row.pop(key)
    _write_pair(
        str(tmp_path / "measured"),
        rows,
        sidecar_overrides=metadata | {"measurement_policy": "dynamo_native_single_sample_v1"},
    )
    model = RustForwardPassPerfModel.best_available(config)
    try:
        assert model.estimate_forward_pass_time_ms(_median_metrics("prefill", 512)) == 13.25
    finally:
        model.close()


# ---------------------------------------------------------------------------
# Centralized model rewrite
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("error:Hybrid FPM/OP:FutureWarning")
class TestForwardModelRewrite:
    def test_default_keeps_op_level_lists(self):
        model = models.get_model("Qwen/Qwen3-0.6B", _model_config(), "vllm")
        assert model.forward_model == "op_level"
        assert len(model.context_ops) > 1
        assert not any(isinstance(op, FPMForwardOp) for op in model.context_ops)

    def test_fpm_rewrite_yields_exactly_one_op_per_phase(self):
        baseline = models.get_model("Qwen/Qwen3-0.6B", _model_config(), "vllm")
        expected_weights = float(sum(op.get_weights() for op in baseline.context_ops))

        model = models.get_model("Qwen/Qwen3-0.6B", _model_config(forward_model="fpm"), "vllm")
        assert model.forward_model == "fpm"
        assert [op._name for op in model.context_ops] == ["fpm_forward_prefill"]
        assert [op._name for op in model.generation_ops] == ["fpm_forward_decode"]
        assert all(isinstance(op, FPMForwardOp) for op in (*model.context_ops, *model.generation_ops))
        # Weight bytes captured from the original lists keep memory estimation intact.
        assert model.context_ops[0].get_weights() == pytest.approx(expected_weights)

    @pytest.mark.usefixtures("raw_data_coordinates")
    def test_fpm_spec_preserves_explicit_attention_backend_for_nested_ops(self):
        from aisim_core.sdk.engine import build_engine_spec_json
        from aisim_core.sdk.perf_database import get_database

        attention_backend = "trtllm_mha"
        model = models.get_model(
            "Qwen/Qwen3-0.6B",
            _model_config(forward_model="fpm", attention_backend=attention_backend),
            "sglang",
        )
        database = get_database("b200_sxm", "sglang", "0.5.14")

        spec = json.loads(
            build_engine_spec_json(
                model,
                model_path="Qwen/Qwen3-0.6B",
                system="b200_sxm",
                backend="sglang",
                backend_version="0.5.14",
                kv_block_size=None,
                systems_path=None,
                nextn=0,
                database=database,
            )
        )
        context_lane_order = next(
            op["ContextAttention"]["lane_order"]
            for op in spec["context_ops"][0]["FpmForward"]["sol_ops"]
            if "ContextAttention" in op
        )
        generation_lane_order = next(
            op["GenerationAttention"]["lane_order"]
            for op in spec["generation_ops"][0]["FpmForward"]["sol_ops"]
            if "GenerationAttention" in op
        )

        assert context_lane_order[0] == attention_backend
        assert generation_lane_order[0] == attention_backend

    @pytest.mark.usefixtures("raw_data_coordinates")
    def test_fpm_spec_carries_external_parquet_path(self):
        from aisim_core.sdk.engine import build_engine_spec_json

        model = models.get_model(
            "Qwen/Qwen3-0.6B",
            _model_config(forward_model="fpm"),
            "sglang",
        )
        external_path = "/artifacts/reviewed-fpm.parquet"

        spec = json.loads(
            build_engine_spec_json(
                model,
                model_path="Qwen/Qwen3-0.6B",
                system="b200_sxm",
                backend="sglang",
                backend_version="0.5.14",
                kv_block_size=None,
                systems_path=None,
                nextn=0,
                fpm_parquet_path=external_path,
            )
        )

        assert spec["engine"]["fpm_parquet_path"] == external_path

    def test_fpm_rejects_construction_without_sol_ops(self):
        # Legacy "exactly one of sol_fn/sol_ops" contract, minus the retired
        # half: omitting sol_ops keeps raising (main's ValueError), with the
        # message pointing at the surviving parameter.
        with pytest.raises(ValueError, match="provide sol_ops"):
            FPMForwardOp("prefill", _model_config(), MODEL_PATH, weight_bytes=1.0)

    def test_fpm_sol_fn_raises_targeted_migration_error(self):
        # The legacy sol_fn slot stays in the signature (so positional
        # weight_bytes/sol_ops callers keep their meaning) but a callback
        # cannot cross the compiled boundary: passing one must fail with
        # migration guidance, not silently rebind or get ignored.
        with pytest.raises(TypeError, match="sol_ops"):
            FPMForwardOp("prefill", _model_config(), MODEL_PATH, lambda **kwargs: 1.0)

    def test_fpm_legacy_positional_layout_preserved(self):
        # main exposed (phase, model_config, model_path, sol_fn=None,
        # weight_bytes=0.0, sol_ops=None): the 5th positional is
        # weight_bytes and the 6th is sol_ops.
        op = FPMForwardOp("prefill", _model_config(), MODEL_PATH, None, 123.0, [])
        assert op.get_weights() == 123.0
        assert op._sol_ops == []

    def test_fpm_rejects_unknown_phase(self):
        with pytest.raises(ValueError, match="unknown FPM phase"):
            FPMForwardOp("mixed", _model_config(), MODEL_PATH, weight_bytes=1.0, sol_ops=[])

    def test_unknown_forward_model_rejected(self):
        with pytest.raises(ValueError, match="Unknown forward_model"):
            models.get_model("Qwen/Qwen3-0.6B", _model_config(forward_model="banana"), "vllm")

    def test_encoder_model_rejected(self):
        cfg = _model_config(forward_model="fpm")
        with pytest.raises(NotImplementedError, match="encoder"):
            models.get_model("Qwen/Qwen3-VL-2B-Instruct", cfg, "vllm")

    def test_mtp_rejected(self):
        cfg = _model_config(forward_model="fpm", nextn=1)
        with pytest.raises(NotImplementedError, match="MTP"):
            models.get_model("Qwen/Qwen3-0.6B", cfg, "vllm")

    # -- Hybrid speculative shape (verify-on-FPM) --

    _EAGLE3_CONFIG: ClassVar[dict] = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "draft_vocab_size": 32000,
        "sliding_window": None,
        "use_sliding_window": False,
    }

    def test_fpm_hybrid_ngram_sets_verify_width_without_draft_ops(self):
        from aisim_core.sdk.speculation import SpeculationConfig

        cfg = _model_config(
            forward_model="fpm",
            speculation=SpeculationConfig(kind="ngram", params={"num_speculative_tokens": 3}),
        )
        model = models.get_model("Qwen/Qwen3-0.6B", cfg, "vllm")
        # ngram drafts on the host: no draft ops, pure verify-width change.
        assert [op._name for op in model.generation_ops] == ["fpm_forward_decode"]
        assert model.generation_ops[0]._verify_width == 4
        assert model.context_ops[0]._verify_width == 1  # prefill untouched
        assert model._nextn == 3  # engine widening channel stays consistent

    def test_fpm_standalone_draft_keeps_native_ops(self):
        from aisim_core.sdk.speculation import SpeculationConfig

        cfg = _model_config(
            forward_model="fpm",
            speculation=SpeculationConfig(
                kind="draft_model", params={"num_speculative_tokens": 3}, draft_model_path="Qwen/Qwen3-0.6B"
            ),
        )
        with pytest.warns(FutureWarning, match="Hybrid FPM/OP.*OP-based draft estimation") as caught:
            model = models.get_model("Qwen/Qwen3-8B", cfg, "vllm")
        assert len(caught) == 1
        assert model.generation_ops[0]._verify_width == 4
        assert model.generation_ops[1:]
        assert all(not isinstance(op, FPMForwardOp) for op in model.generation_ops[1:])
        assert all(not isinstance(op, FPMForwardOp) for op in model.context_ops[1:])
        draft = model.spec_scheme._draft_model
        assert draft.config.forward_model == "op_level"
        assert draft._nextn == 0

    def test_fpm_hybrid_eagle3_keeps_draft_ops_op_level(self):
        from aisim_core.sdk.engine import _fpm_spec_dict
        from aisim_core.sdk.speculation import SpeculationConfig

        cfg = _model_config(
            forward_model="fpm",
            speculation=SpeculationConfig(
                kind="eagle3",
                params={"num_speculative_tokens": 3},
                draft_config=self._EAGLE3_CONFIG,
            ),
        )
        baseline = models.get_model("Qwen/Qwen3-0.6B", _model_config(), "vllm")
        target_weights = float(sum(op.get_weights() for op in baseline.context_ops))
        with pytest.warns(FutureWarning, match="Hybrid FPM/OP.*OP-based draft estimation") as caught:
            model = models.get_model("Qwen/Qwen3-0.6B", cfg, "vllm")
        assert len(caught) == 1
        assert caught[0].filename == __file__
        guidance = str(caught[0].message)
        assert "Option 1" in guidance and "draft_length" in guidance
        assert "Option 2" in guidance and "measured SD-round" in guidance
        assert "Pure OP-based SD remains supported" in guidance
        assert "no removal release is set" in guidance

        # Phase lists LEAD with the whole-model op; draft ops follow op-level.
        assert isinstance(model.generation_ops[0], FPMForwardOp)
        gen_tail = model.generation_ops[1:]
        assert gen_tail and all(op._name.startswith("draft_") for op in gen_tail)
        assert model.generation_ops[0]._verify_width == model.verify_width == 4

        # The whole-model fold covers the TARGET only: sol_ops and the weight
        # inventory exclude draft ops (draft memory rides the scheme hooks).
        assert not any(op._name.startswith("draft_") for op in model.generation_ops[0]._sol_ops)
        assert model.context_ops[0].get_weights() == pytest.approx(target_weights)

        # Wire: verify_width rides the FpmForward opspec.
        spec = _fpm_spec_dict(model.generation_ops[0])
        assert spec["FpmForward"]["verify_width"] == 4


# ---------------------------------------------------------------------------
# Static + mixed-step integration through a real PerfDatabase/backend
# ---------------------------------------------------------------------------


@pytest.fixture()
def fpm_session(tmp_path):
    """A real PerfDatabase over a temp systems root holding ONLY fpm data,
    plus an fpm-mode model whose identity the rows are written to match."""
    systems_root = tmp_path / "systems"
    os.makedirs(systems_root, exist_ok=True)
    shutil.copy(os.path.join(_CORE_SYSTEMS, f"{SYSTEM}.yaml"), systems_root / f"{SYSTEM}.yaml")

    model = models.get_model("Qwen/Qwen3-0.6B", _model_config(forward_model="fpm"), BACKEND)
    identity = dict(zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True))

    isl, osl = 512, 2
    rows = [
        # static_ctx: batch=2 x isl new tokens, and the mixed ctx component (batch=1 x isl)
        _row("prefill", 2, 2 * isl, 0, 40.0, model_path=model.model_path, identity=identity),
        _row("prefill", 1, isl, 0, 22.0, model_path=model.model_path, identity=identity),
        # static_gen with osl=2 runs one decode step at s = isl+1.
        _row("decode", 2, 0, 2 * (isl + 1), 6.0, model_path=model.model_path, identity=identity),
        # mixed/genonly route through run_static(isl=isl+osl//2, osl=2), whose
        # decode step lands at s = isl + osl//2 + 1.
        _row("decode", 2, 0, 2 * (isl + osl // 2 + 1), 7.0, model_path=model.model_path, identity=identity),
        # Totals-coordinate rows for the mixed-step composition: the prefill
        # component queries (batch, chunk + gen_tokens, past_kv).
        _row("prefill", 1, isl + 2, 0, 23.0, model_path=model.model_path, identity=identity),
        _row("prefill", 1, 258, 0, 11.0, model_path=model.model_path, identity=identity),
        _row("prefill", 1, 258, 256, 13.0, model_path=model.model_path, identity=identity),
        # Prefill-only chunk averages used by the hybrid attribution probe.
        _row("prefill", 1, 256, 0, 10.0, model_path=model.model_path, identity=identity),
        _row("prefill", 1, 256, 256, 12.0, model_path=model.model_path, identity=identity),
        # CUDA-graph cliff pair at capture=2048 plus the eager plateau: the
        # regime is encoded in the data, the formula only addresses it.
        _row("prefill", 1, 2048, 0, 47.0, model_path=model.model_path, identity=identity),
        _row("prefill", 1, 2049, 0, 99.0, model_path=model.model_path, identity=identity),
        _row("prefill", 1, 4096, 0, 99.0, model_path=model.model_path, identity=identity),
        # Decode coverage for the cliff test (gen=8 at isl=2048, osl=2).
        _row("decode", 8, 0, 1026, 6.5, model_path=model.model_path, identity=identity),
        _row("decode", 8, 0, 16400, 9.5, model_path=model.model_path, identity=identity),
    ]
    # Separate selector lane makes swapped warning values observable.
    rows += [
        dict(row, fmha_quant_mode="fp8", cell_id=row["cell_id"] + "-fp8", latency_ms=row["latency_ms"] + 1.0)
        for row in rows
    ]
    # data_dir comes from the system yaml ("data/h200_sxm").
    data_dir = os.path.join(systems_root, "data", SYSTEM, BACKEND, VERSION)
    _write_pair(data_dir, rows)

    database = PerfDatabase(SYSTEM, BACKEND, VERSION, systems_root=str(systems_root))
    backend = get_backend(BACKEND)
    return model, database, backend, isl, osl


class TestFPMStaticAndMixed:
    @pytest.mark.parametrize("ctx_tokens", [256, 512])
    @pytest.mark.parametrize("gen_requests", [0, 2])
    def test_public_mixed_hybrid_keeps_native_component_sources(self, fpm_session, ctx_tokens, gen_requests):
        from aisim_core.sdk.config import RuntimeConfig
        from aisim_core.sdk.operations.elementwise import ElementWise
        from aisim_core.sdk.rust_engine_step import _cached_engine_handle
        from aisim_core.sdk.speculation import SpeculationConfig
        from aisim_core.sdk.speculation.materialize import _fold_width
        from aisim_core.sdk.step_estimate import MixedStepInput

        baseline, database, backend, isl, osl = fpm_session
        model = models.get_model(
            baseline.model_path,
            _model_config(
                forward_model="fpm",
                speculation=SpeculationConfig(kind="ngram", params={"num_speculative_tokens": 3}),
            ),
            BACKEND,
        )
        # A synthetic materialized draft graph runs real native empirical ops
        # alongside the fixture's silicon-tagged FPM table components.
        model.context_ops.append(ElementWise("draft_context", 1.0, 4096, 4096, 0.8))
        generation = ElementWise("draft_generation", 1.0, 4096, 4096, 0.8)
        _fold_width(generation, 1, 4)
        model.generation_ops.append(generation)
        handle = _cached_engine_handle(model, database)
        native, _ = handle._mixed_step_breakdown_per_op_with_metadata(ctx_tokens, gen_requests, isl, osl, 0)
        estimate = backend.run_mixed(
            model, database, RuntimeConfig(isl=isl, osl=osl), MixedStepInput(ctx_tokens, gen_requests)
        )
        shared, context, decode = native
        assert {row[0] for row in shared} == {"fpm_forward_prefill", "draft_context"}
        assert {row[0] for row in decode} == ({"fpm_forward_decode", "draft_generation"} if gen_requests else set())
        rows = {row[0]: row for group in native for row in group}
        # Independent phase queries establish draft values, energy and source;
        # the reporting path must not absorb these into target FPM rows.
        expected_context = handle.evaluate_context_ops([1], batch_size=1, s=ctx_tokens)[0]
        assert rows["draft_context"][1:3] == pytest.approx(expected_context[1:3])
        assert rows["draft_context"][3] == expected_context[3] == "empirical"
        if gen_requests:
            expected_generation = handle.evaluate_generation_ops(
                [1], batch_size=gen_requests * 4, s=isl + osl // 2 + 1
            )[0]
            assert rows["draft_generation"][1:3] == pytest.approx(expected_generation[1:3])
            assert rows["draft_generation"][3] == expected_generation[3] == "empirical"
        assert rows["fpm_forward_prefill"][3] == "silicon"
        public_rows = {
            "generation_attention" if name == "fpm_forward_decode" else name: row for name, row in rows.items()
        }
        expected_latency = {name: pytest.approx(row[1]) for name, row in public_rows.items()}
        expected_latency.setdefault("generation_attention", 0.0)
        expected_latency["context_attention (scaled)"] = 0.0
        assert estimate.per_op_latency_ms == expected_latency
        expected_source = {name: row[3] for name, row in public_rows.items()}
        expected_source.setdefault("generation_attention", "silicon")
        expected_source["context_attention (scaled)"] = "silicon"
        assert estimate.per_op_source == expected_source
        for name, group in zip(("shared_non_attention", "context_attention", "decode_attention"), native, strict=True):
            assert estimate.component_latency_ms[name] == pytest.approx(sum(row[1] for row in group))
            assert estimate.component_energy_wms[name] == pytest.approx(sum(row[2] for row in group))
        assert estimate.latency_ms == pytest.approx(handle.mixed_step_latency(ctx_tokens, gen_requests, isl, osl, 0))
        assert estimate.latency_ms == pytest.approx(sum(row[1] for row in rows.values()))
        assert estimate.energy_wms == pytest.approx(sum(row[2] for row in rows.values()))

    def test_ngram_verify_width_reaches_native_fpm_query(self, fpm_session):
        from aisim_core.sdk.config import RuntimeConfig
        from aisim_core.sdk.speculation import SpeculationConfig

        baseline, database, backend, isl, osl = fpm_session
        model = models.get_model(
            baseline.model_path,
            _model_config(
                forward_model="fpm",
                speculation=SpeculationConfig(kind="ngram", params={"num_speculative_tokens": 3}),
            ),
            BACKEND,
        )
        summary = backend.run_static(
            model, database, RuntimeConfig(batch_size=2, beam_width=1, isl=isl, osl=osl), "static_gen"
        )
        # Two requests verify four queries each; shared KV remains 2 * 513.
        # The synthetic fixture has an exact (batch=8, KV=1026) row at 6.5 ms.
        assert summary.get_generation_latency_dict() == {"fpm_forward_decode": pytest.approx(6.5)}

    def test_static_ctx_uses_fpm_row(self, fpm_session):
        from aisim_core.sdk.config import RuntimeConfig

        model, database, backend, isl, osl = fpm_session
        summary = backend.run_static(
            model, database, RuntimeConfig(batch_size=2, beam_width=1, isl=isl, osl=osl), "static_ctx"
        )
        latency_dict = summary.get_context_latency_dict()
        assert list(latency_dict) == ["fpm_forward_prefill"]
        assert latency_dict["fpm_forward_prefill"] == pytest.approx(40.0)

    def test_static_gen_uses_fpm_row(self, fpm_session):
        from aisim_core.sdk.config import RuntimeConfig

        model, database, backend, isl, osl = fpm_session
        summary = backend.run_static(
            model, database, RuntimeConfig(batch_size=2, beam_width=1, isl=isl, osl=osl), "static_gen"
        )
        latency_dict = summary.get_generation_latency_dict()
        assert list(latency_dict) == ["fpm_forward_decode"]
        # osl=2 -> one decode step at s=isl+1, repeat_count 1.
        assert latency_dict["fpm_forward_decode"] == pytest.approx(6.0)

    def test_mixed_step_is_prefill_plus_marginal_decode(self, fpm_session):
        from aisim_core.sdk.config import RuntimeConfig

        model, database, backend, isl, osl = fpm_session
        runtime_config = RuntimeConfig(batch_size=2, beam_width=1, isl=isl, osl=osl)
        total, energy, per_op, per_src = backend._get_mix_step_latency(
            model, database, runtime_config, ctx_tokens=isl, gen_tokens=2, isl=isl, osl=osl, prefix=0
        )
        # ctx component prices the step's SCHEDULED TOTAL: one whole prefill
        # (isl tokens) plus 2 decode riders -> totals (1, isl+2, 0) = 23.0.
        # gen component rides the prefill pass, so only its marginal counts:
        # full decode at s=isl+osl//2+1 (7.0) minus the pass baseline at the
        # KV-domain floor (the 2*(isl+1)=1026 row, 6.0) -> 1.0. The compiled
        # engine reports the decode marginal under the mixed breakdown's
        # uniform "generation_attention" component key.
        assert per_op["fpm_forward_prefill"] == pytest.approx(23.0)
        assert per_op["generation_attention"] == pytest.approx(1.0)
        assert total == pytest.approx(24.0)
        assert energy == 0.0
        assert set(per_src.values()) == {"silicon"}

    def test_mixed_step_total_crosses_the_graph_cliff(self, fpm_session):
        # Spec tests 1+2: the engine picks its regime from the step's TOTAL
        # scheduled tokens. ctx=2048 alone sits ON the capture boundary
        # (graph side, 47 ms); the same chunk with 8 decode riders crosses
        # it and must price on the eager plateau (99 ms).
        from aisim_core.sdk.config import RuntimeConfig

        model, database, backend, isl, osl = fpm_session
        runtime_config = RuntimeConfig(batch_size=2, beam_width=1, isl=2048, osl=osl)
        _, _, graph_ops, _ = backend._get_mix_step_latency(
            model, database, runtime_config, ctx_tokens=2048, gen_tokens=0, isl=2048, osl=osl, prefix=0
        )
        assert graph_ops["fpm_forward_prefill"] == pytest.approx(47.0)
        _, _, eager_ops, _ = backend._get_mix_step_latency(
            model, database, runtime_config, ctx_tokens=2048, gen_tokens=8, isl=2048, osl=osl, prefix=0
        )
        assert eager_ops["fpm_forward_prefill"] == pytest.approx(99.0)
        assert eager_ops["fpm_forward_prefill"] > 2 * graph_ops["fpm_forward_prefill"]

    def test_mixed_step_chunks_average_exact_coordinates(self, fpm_session):
        # Spec tests 3+4: a chunked request prices each chunk at its own
        # (chunk + gen, past_kv) coordinates — the exact rows (1, 258, 0)=11.0
        # and (1, 258, 256)=13.0 for ctx=256 of isl=512 — and the component is
        # their per-iteration average, identical to pricing the chunks
        # independently (no double billing, no averaging artifacts).
        from aisim_core.sdk.config import RuntimeConfig

        model, database, backend, isl, osl = fpm_session
        runtime_config = RuntimeConfig(batch_size=2, beam_width=1, isl=isl, osl=osl)
        total, _, per_op, _ = backend._get_mix_step_latency(
            model, database, runtime_config, ctx_tokens=256, gen_tokens=2, isl=isl, osl=osl, prefix=0
        )
        assert per_op["fpm_forward_prefill"] == pytest.approx((11.0 + 13.0) / 2) == pytest.approx(12.0)
        assert total == pytest.approx(12.0 + 1.0)

    def test_mixed_step_gen_zero_prices_pure_chunk(self, fpm_session):
        # Spec test 5 (gen=0 degenerate): a pure-prefill step prices its own
        # totals with no decode marginal term.
        from aisim_core.sdk.config import RuntimeConfig

        model, database, backend, isl, osl = fpm_session
        runtime_config = RuntimeConfig(batch_size=2, beam_width=1, isl=isl, osl=osl)
        total, _, per_op, _ = backend._get_mix_step_latency(
            model, database, runtime_config, ctx_tokens=isl, gen_tokens=0, isl=isl, osl=osl, prefix=0
        )
        assert per_op == {
            "fpm_forward_prefill": pytest.approx(22.0),
            # The mixed breakdown's uniform component keys are always present
            # (zero when the pass contributed nothing).
            "context_attention (scaled)": 0,
            "generation_attention": 0,
        }
        assert total == pytest.approx(22.0)

    def test_genonly_step_keeps_full_decode_pass(self, fpm_session):
        # With no prefill work in the step there is no pass to ride on: the
        # decode component must keep its full standalone latency. A step
        # without prefill work is a GENONLY step now — `MixedStepInput`
        # requires context_tokens > 0, so the gen-only contract lives behind
        # `_get_genonly_step_latency` (the mixed entry raises instead of
        # silently rerouting).
        from aisim_core.sdk.config import RuntimeConfig

        model, database, backend, isl, osl = fpm_session
        runtime_config = RuntimeConfig(batch_size=2, beam_width=1, isl=isl, osl=osl)
        total, _energy, per_op, _src, _fallbacks = backend._get_genonly_step_latency(
            model, database, runtime_config, gen_tokens=2, isl=isl, osl=osl
        )
        assert per_op["fpm_forward_decode"] == pytest.approx(7.0)
        assert total == pytest.approx(7.0)
        with pytest.raises(ValueError, match="context_tokens must be positive"):
            backend._get_mix_step_latency(
                model, database, runtime_config, ctx_tokens=0, gen_tokens=2, isl=isl, osl=osl, prefix=0
            )

    def test_genonly_step_works_with_single_op(self, fpm_session):
        from aisim_core.sdk.config import RuntimeConfig

        model, database, backend, isl, osl = fpm_session
        runtime_config = RuntimeConfig(batch_size=2, beam_width=1, isl=isl, osl=osl)
        total, energy, per_op, _, _fallbacks = backend._get_genonly_step_latency(
            model, database, runtime_config, gen_tokens=2, isl=isl, osl=osl
        )
        assert per_op["fpm_forward_decode"] == pytest.approx(7.0)
        assert total == pytest.approx(7.0)


def test_text_only_kimi_profile_preserves_encoder_weights_and_dcp_identity():
    cfg = _model_config(
        forward_model="fpm",
        tp_size=8,
        moe_tp_size=8,
        moe_ep_size=1,
        dcp_size=8,
        fpm_config=FpmCompileConfig(
            {"text_only": True, "unrecorded_quant_modes": ["fmha", "comm"]}, attention_backend="FLASHINFER_MLA"
        ),
    )
    model = models.get_model("moonshotai/Kimi-K3", cfg, "vllm")
    assert model.encoder_ops
    assert sum(op.get_weights() for op in model.encoder_ops) > 0
    assert all(isinstance(op, FPMForwardOp) for op in (*model.context_ops, *model.generation_ops))
    identity = model.context_ops[0]._match_identity
    assert identity[2:4] == ("", "")
    assert identity[12] == "FLASHINFER_MLA"
    assert len(identity) == len(_CELL_MATCH_COLUMNS)
    assert model.context_ops[0]._dcp_size == 8
    assert cfg.total_gpus_per_worker == 8
    from aisim_core.sdk.engine import _fpm_spec_dict

    prefill = model.context_ops[0]
    assert _fpm_spec_dict(prefill)["FpmForward"]["dcp_size"] == 8
    resident = _fpm_spec_dict(prefill)["FpmForward"]["weight_bytes"]
    assert resident == prefill.get_weights() + sum(op.get_weights() for op in model.encoder_ops)


@pytest.mark.parametrize("attention_backend", ["flashmla", "trtllm_mla"])
@pytest.mark.parametrize(
    "state_dtype,conv_dtype",
    [
        ("float32", "bfloat16"),
        ("auto", "bfloat16"),
        ("unaudited_auto", "bfloat16"),
        ("bfloat16", "bfloat16"),
        (None, "bfloat16"),
        ("float32", "float32"),
    ],
)
@pytest.mark.parametrize("provenance_kind", ["probe", "collection", "finalized", "finalized_references"])
@pytest.mark.parametrize("model_location", ["local", "hub"])
def test_canonical_k31_fpm_profile_roundtrip_preserves_explicit_attention(
    tmp_path, monkeypatch, attention_backend, state_dtype, conv_dtype, provenance_kind, model_location
):
    # Extend the repository's K3 fixture with independently declared sparse
    # geometry. Neither this config nor the synthetic timing anchors are a
    # redistributed K3.1 checkpoint or a measurement/qualification claim.
    from copy import deepcopy

    from aisim_core.sdk.utils import get_model_config_from_model_path

    raw = deepcopy(get_model_config_from_model_path("moonshotai/Kimi-K3")["raw_config"])
    raw["architectures"] = ["KimiK31ForConditionalGeneration"]
    raw["text_config"]["dsa_config"] = {
        "dsa_layers": list(raw["text_config"]["linear_attn_config"]["full_attn_layers"]),
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_num_heads": 32,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    }
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(raw))
    if model_location == "hub":
        from aisimulate_core.sdk import fpm_profile, utils

        checkpoint = "test/pinned-k31"
        fpm_profile._load_pinned_checkpoint_config.cache_clear()
        utils._load_model_config_from_model_path.cache_clear()
        utils.get_model_config_from_model_path.cache_clear()

        def pinned_download(model, filename, *, revision="main", raise_on_404=True):
            assert model == checkpoint
            assert revision == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", (
                "graph construction read an unpinned/default revision"
            )
            if filename == "config.json":
                return deepcopy(raw)
            if filename == "preprocessor_config.json":
                return {"patch_limit_on_one_side": 384}
            return None

        monkeypatch.setattr(utils, "_download_hf_json", pinned_download)
        # Processor loading has its own assertion; the timing fixture below
        # remains language-only and does not depend on encoder execution.
        parsed = get_model_config_from_model_path(checkpoint, model_revision="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        assert parsed["extra_params"].vision_config.max_patches_per_side == 384
    systems = tmp_path / "systems"
    systems.mkdir()
    shutil.copyfile(Path(_CORE_SYSTEMS) / f"{SYSTEM}.yaml", systems / f"{SYSTEM}.yaml")
    identity = {
        "tp": "8",
        "moe_tp": "8",
        "moe_ep": "1",
        "fmha_quant_mode": "bfloat16",
        "moe_quant_mode": "w4a16_mxfp4",
        "kv_cache_dtype": "fp8",
        "attention_backend": attention_backend,
    }
    rows = [
        _row("prefill", 1, 128, 0, 7.0, model_path=str(checkpoint), identity=identity),
        _row("decode", 1, 0, 128, 3.0, model_path=str(checkpoint), identity=identity),
        _row("decode", 1, 0, 512, 5.0, model_path=str(checkpoint), identity=identity),
        _row("decode", 1, 0, 4096, 9.0, model_path=str(checkpoint), identity=identity),
        _row("decode", 4, 0, 512, 10.0, model_path=str(checkpoint), identity=identity),
        _row("decode", 4, 0, 4096, 18.0, model_path=str(checkpoint), identity=identity),
    ]
    parquet = _write_pair(str(tmp_path / "measured"), rows)
    # Same envelope as the native probe and the final collection importer;
    # values are synthetic declarations, not hardware observations.
    state_provenance = {
        "runtime": json.loads(
            (Path(__file__).parents[3] / "collector/fpm_forward/runtime/vllm-kimi-k31.example.json").read_text()
        )["runtime"],
        "runtime_settings": {"cache_config": {"mamba_cache_dtype": conv_dtype, "mamba_ssm_cache_dtype": state_dtype}},
    }
    if state_dtype == "unaudited_auto":
        state_provenance["runtime_settings"]["cache_config"]["mamba_ssm_cache_dtype"] = "auto"
        # Keep the reported version, but alter the actual runtime's source map.
        state_provenance["runtime"]["source_files"]["vllm/model_executor/models/config.py"] = "0" * 64
    if provenance_kind == "collection":
        state_provenance = {
            "source": "bound_collection_phases",
            "phases": {"prefill": state_provenance, "decode": state_provenance},
        }
    profile = {
        "schema_version": 1,
        "model": str(checkpoint),
        "model_revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "architecture": "KimiLinearForCausalLM",
        "context_length": 4096,
        "num_experts": 896,
        "provenance": "Synthetic backend-identity fixture; timing and memory are not hardware evidence.",
        "deployments": [
            {
                "system": SYSTEM,
                "backend": BACKEND,
                "backend_version": VERSION,
                "tp": 8,
                "dp": 1,
                "moe_tp": 8,
                "moe_ep": 1,
                "gemm_quant_mode": "bfloat16",
                "moe_quant_mode": "w4a16_mxfp4",
                "fmha_quant_mode": "bfloat16",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "fp8",
                "attention_backend": attention_backend,
                "resources": {
                    "cache_layout": "linear",
                    "kv_bytes_per_token": 1,
                    "max_num_tokens": 128,
                    "max_batch_size": 4,
                    # Synthetic runtime settings, not native measurement or
                    # a live-state accuracy claim. Memory is not queried here.
                    "runtime_memory": {
                        "kv_cache_bytes": 1024,
                        "gpu_memory_utilization": 0.8,
                        "max_model_len": 4096,
                        "provenance": json.dumps(state_provenance),
                    },
                    "provenance": "Synthetic timing and dtype fixture; memory is not queried.",
                },
            }
        ],
    }
    if provenance_kind.startswith("finalized"):
        from aisimulate.support.finalization import _merge_resources

        # Exercise the real finalizer's output, including its source-reference
        # form, rather than constructing a lookalike provenance envelope.
        observation = deepcopy(profile["deployments"][0]["resources"])
        observation.pop("kv_bytes_per_token")
        group = {
            "name": "synthetic-state",
            "kind": "state",
            "num_layers": 1,
            "block_size_tokens": 4096,
            "page_size_bytes": 1024,
            "blocks_per_request": 1,
        }
        observation.update(cache_layout="grouped", cache_groups=[group])
        evidence = {
            **state_provenance,
            "observations_index": {"path": "synthetic-observations-index.json", "sha256": "b" * 64},
            "artifacts": [
                {
                    "path": "synthetic-worker.json",
                    "sha256": "a" * 64,
                    "evidence": {"kind": "worker", "cache": {"groups": [group]}},
                }
            ],
        }
        observations = []
        for phase in ("prefill", "decode"):
            cell = deepcopy(observation)
            cell["runtime_memory"]["provenance"] = json.dumps(
                {**evidence, "rank_capacities": [{"phase": phase, "dp_rank": 0, "tp_rank": 0}]}
            )
            observations.append(cell)
        profile["deployments"][0]["resources"] = _merge_resources(
            observations, {}, source_references=provenance_kind == "finalized_references"
        )
    config = ForwardPassPerfModelConfig(
        model=str(checkpoint),
        system=SYSTEM,
        backend=BACKEND,
        backend_version=VERSION,
        worker_type="aggregated",
        tp=8,
        moe_tp_size=8,
        moe_ep_size=1,
        estimation_mode="fpm_interpolation",
        fallback_policy="deny",
        fpm_profile=profile,
        systems_paths=(str(systems),),
        estimator_config={"fpm_interpolation": {"method": "sol", "text_only": True, "fpm_parquet_path": parquet}},
    )
    if conv_dtype == "float32" or state_dtype == "unaudited_auto":
        diagnostic = (
            "FP32 convolution state; .*'direct' or 'auto'" if conv_dtype == "float32" else "SOL interpolation requires"
        )
        with pytest.raises(ValueError, match=diagnostic):
            RustForwardPassPerfModel.best_available(config)
        from dataclasses import replace

        config = replace(
            config,
            estimator_config={"fpm_interpolation": {"method": "auto", "text_only": True, "fpm_parquet_path": parquet}},
        )
    model = RustForwardPassPerfModel.best_available(config)
    try:
        resolved = model.diagnostics()["provenance"]["config"]
        assert resolved["attention_backend"] == attention_backend
        assert resolved["estimator_config"]["fpm_interpolation"]["text_only"] is True
        restored = RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**resolved))
        try:
            for predictor in (model, restored):
                assert predictor.estimate_forward_pass_time_ms(
                    {
                        "scheduled_requests": {
                            "num_prefill_requests": 1,
                            "sum_prefill_tokens": 128,
                        }
                    }
                ) == pytest.approx(7.0)
                assert predictor.estimate_forward_pass_time_ms(
                    {
                        "scheduled_requests": {
                            "num_decode_requests": 1,
                            "sum_decode_kv_tokens": 128,
                        }
                    }
                ) == pytest.approx(3.0)
                # Same-batch interpolation stays on the measured curve.
                estimate = predictor.estimate_forward_pass_time_ms(
                    {
                        "scheduled_requests": {
                            "num_decode_requests": 1,
                            "sum_decode_kv_tokens": 256,
                        }
                    }
                )
                assert 3.0 < estimate < 5.0
                # Batch 3 has no measured curve or adjacent capture-rung pair.
                # Transfer utilization from batches 1 and 4 at total KV=4096:
                # their per-request contexts (4096 and 1024) straddle top-k.
                # This requires KDA SOL and distinguishes native DSA layouts.
                transfer_metrics = [{"scheduled_requests": {"num_decode_requests": 3, "sum_decode_kv_tokens": 4096}}]
                if conv_dtype == "float32" or state_dtype == "unaudited_auto":
                    assert resolved["estimator_config"]["fpm_interpolation"]["method"] == "direct"
                    # Linear interpolation between measured B1=9ms and B4=18ms.
                    assert predictor.estimate_forward_pass_time_ms(transfer_metrics) == pytest.approx(15.0)
                    continue
                if state_dtype not in {"float32", "auto"}:
                    with pytest.raises(PerfDataNotAvailableError, match="KDA SOL requires observed float32"):
                        predictor.estimate_forward_pass_time_ms(transfer_metrics)
                    continue
                transferred = predictor.estimate_forward_pass_time_ms(transfer_metrics)
                # Independent hand ledger, in ms on H200 (HBM=4.8e12 B/s,
                # link=450e9 B/s), summed from this fixture's graph geometry:
                # batch        other ops          KDA       DSA FlashMLA / TRT
                #   1       5.233475826666667    .02362560    .50655744 / .50573824
                #   3       6.535682093333333    .07087680    .51336310 / .51172510
                #   4       7.186785226666665    .09450240    .51341312 / .51177472
                # Other ops sum memory-bound GEMMs (2*(b*n+b*k+n*k) bytes),
                # routed MoE (0.5*(16*b*3584*2+16*b*3072*3/8
                # +3584*3072*3/8*16*b) bytes per MoE layer), embedding/norm
                # byte counts and ring allreduces (4*b*hidden*7/8/link seconds),
                # with the model's layer multiplicities; PP1 costs zero.
                # The attention output already pays for its all-reduce. The
                # 92 MoE layers exclude the pre-dispatch proxy at hidden=3584.
                # KDA: 69 layers * b*(10*1536+2*12*128*128*4+3*1536*6*2) bytes / HBM.
                # The last term is the fused four-tap BF16 convolution update.
                # DSA: 24*(96272384+3145728+132*b*s+entry*b*min(s,2048)+9216*b)
                # bytes / HBM, including 3,145,728 absorbed-BMM weight bytes.
                # s=floor(4096/b), entry=656 (FlashMLA) or 576
                # (TRT). This extends the independent projection/cache ledger
                # in perf_database/dsa.rs::kimi_k31_fp8_sol_uses_executed_cache_layout.
                # All terms above convert seconds to ms with *1000.
                # Let S_b be the row sum. Transfer utilization, not latency:
                # w_i=1/((log2(i)-log2(3))**2+1e-12), i in {1,4};
                # result=S_3*(w_1+w_4)/(w_1*S_1/9+w_4*S_4/18).
                # The 9/18 ms anchors are synthetic input, separate from SOL.
                # A plain latency interpolation, omitted KDA roofline, or a
                # shared DSA cache layout cannot satisfy these values.
                expected_transfer = {
                    "flashmla": 15.951584378851997,
                    "trtllm_mla": 15.951167461500372,
                }
                assert transferred == pytest.approx(expected_transfer[attention_backend], rel=1e-10)
            # Direct interpolation never asks for a KDA roofline, even with
            # explicit BF16 or absent runtime dtype evidence.
            resolved["estimator_config"]["fpm_interpolation"]["method"] = "direct"
            direct = RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**resolved))
            try:
                assert direct.estimate_forward_pass_time_ms(
                    [{"scheduled_requests": {"num_decode_requests": 1, "sum_decode_kv_tokens": 256}}]
                ) == pytest.approx(3.0 + 2.0 / 3.0)
            finally:
                direct.close()
            resolved["estimator_config"]["fpm_interpolation"]["method"] = "auto"
            automatic = RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**resolved))
            try:
                expected_method = "sol" if state_dtype in {"float32", "auto"} and conv_dtype == "bfloat16" else "direct"
                auto_config = automatic.diagnostics()["provenance"]["config"]
                assert auto_config["estimator_config"]["fpm_interpolation"]["method"] == expected_method
                # Missing/BF16 state still admits an unmeasured query through
                # direct interpolation, without invoking the KDA roofline.
                if expected_method == "direct":
                    # Linear interpolation between measured B1=9ms and B4=18ms.
                    assert automatic.estimate_forward_pass_time_ms(transfer_metrics) == pytest.approx(15.0)
            finally:
                automatic.close()
        finally:
            restored.close()
    finally:
        model.close()


@pytest.mark.parametrize("dtype", [None, "float32", "bfloat16"])
def test_kda_recurrent_dtype_survives_native_pickle_and_spec_roundtrip(dtype):
    import pickle

    import aisimulate_core
    from aisimulate_core.sdk.operations import KDAKernel

    op = KDAKernel("kda", 1, "flashkda_fwd", "context", 4096, 16, 128, 16, 128, 4, recurrent_state_dtype=dtype)
    for restored in (pickle.loads(pickle.dumps(op)), aisimulate_core.op_from_spec_json(op._spec_json())):
        assert restored._recurrent_state_dtype == dtype
        assert json.loads(restored._spec_json())["Kda"]["recurrent_state_dtype"] == dtype


@pytest.fixture
def kimi_fpm_profile(tmp_path, request):
    from aisim_core.sdk import ForwardPassPerfModelConfig

    recorded_dcp = getattr(request, "param", 8)

    systems = tmp_path / "systems"
    systems.mkdir()
    shutil.copyfile(os.path.join(_CORE_SYSTEMS, "h200_sxm.yaml"), systems / "h200_sxm.yaml")
    data = systems / "data" / SYSTEM / BACKEND / VERSION
    identity = {
        "tp": "8",
        "moe_tp": "8",
        "moe_ep": "1",
        "fmha_quant_mode": "",
        "comm_quant_mode": "",
        "moe_quant_mode": "w4a16_mxfp4",
        "kv_cache_dtype": "fp8",
        "attention_backend": "FLASHINFER_MLA",
    }
    rows = [
        _row("prefill", 1, 128, 0, 7.0, model_path="moonshotai/Kimi-K3", identity=identity),
        _row("decode", 1, 0, 128, 3.0, model_path="moonshotai/Kimi-K3", identity=identity),
    ]
    for row in rows:
        row.update(measurement_policy="kvwarm_median_of_3", measurement_repeats=3)
        if recorded_dcp is not None:
            row["dcp"] = recorded_dcp
    # Independent oracle: the synthetic measured records above define 7 ms
    # prefill and 3 ms decode, irrespective of the model's operator estimates.
    _write_pair(
        str(data),
        rows,
        sidecar_overrides={
            "measurement_policy": "per_row_single_sample_or_median_of_3",
            "configuration_selector": {"dcp": recorded_dcp} if recorded_dcp is not None else {},
        },
    )
    return ForwardPassPerfModelConfig(
        model="moonshotai/Kimi-K3",
        system=SYSTEM,
        backend=BACKEND,
        backend_version=VERSION,
        worker_type="aggregated",
        tp=8,
        moe_tp_size=8,
        moe_ep_size=1,
        dcp=recorded_dcp,
        kvcache_quant_mode="fp8",
        attention_backend="FLASHINFER_MLA",
        estimation_mode="fpm_interpolation",
        systems_paths=(str(systems),),
        estimator_config={
            "fpm_interpolation": {"text_only": True, "unrecorded_quant_modes": ["fmha", "comm"]},
            "correction": {"enabled": False},
        },
    )


def test_kimi_k3_unmeasured_batch_uses_direct_interpolation(tmp_path):
    from aisim_core.sdk.utils import get_model_config_from_model_path

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(get_model_config_from_model_path("moonshotai/Kimi-K3")["raw_config"])
    )
    identity = {
        "tp": "8",
        "moe_tp": "8",
        "moe_ep": "1",
        "fmha_quant_mode": "bfloat16",
        "moe_quant_mode": "w4a16_mxfp4",
        "kv_cache_dtype": "fp8",
        "attention_backend": "FLASHINFER_MLA",
    }
    parquet = _write_pair(
        str(tmp_path / "systems" / "data" / SYSTEM / BACKEND / VERSION),
        [_row("prefill", 1, 128, 0, 7.0, model_path=str(checkpoint), identity=identity)]
        + [
            _row("decode", batch, 0, 128, latency, model_path=str(checkpoint), identity=identity)
            for batch, latency in [(1, 3.0), (4, 9.0)]
        ],
    )
    profile = {
        "schema_version": 1,
        "model": str(checkpoint),
        "model_revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "architecture": "KimiLinearForCausalLM",
        "context_length": 4096,
        "num_experts": 896,
        "provenance": "Synthetic K3 interpolation fixture; no hardware qualification.",
        "deployments": [
            {
                "system": SYSTEM,
                "backend": BACKEND,
                "backend_version": VERSION,
                "tp": 8,
                "dp": 1,
                "moe_tp": 8,
                "moe_ep": 1,
                "gemm_quant_mode": "bfloat16",
                "moe_quant_mode": "w4a16_mxfp4",
                "fmha_quant_mode": "bfloat16",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "fp8",
                "attention_backend": "FLASHINFER_MLA",
                "resources": {
                    "cache_layout": "linear",
                    "kv_bytes_per_token": 1,
                    "max_num_tokens": 128,
                    "max_batch_size": 4,
                    "provenance": "Synthetic timing-only fixture; memory unresolved and not queried.",
                },
            }
        ],
    }
    systems = tmp_path / "systems"
    systems.mkdir(exist_ok=True)
    shutil.copyfile(Path(_CORE_SYSTEMS) / f"{SYSTEM}.yaml", systems / f"{SYSTEM}.yaml")
    config = ForwardPassPerfModelConfig(
        model=str(checkpoint),
        system=SYSTEM,
        backend=BACKEND,
        backend_version=VERSION,
        systems_paths=(str(systems),),
        worker_type="aggregated",
        tp=8,
        moe_tp_size=8,
        moe_ep_size=1,
        estimation_mode="fpm_interpolation",
        fallback_policy="deny",
        fpm_profile=profile,
        estimator_config={"fpm_interpolation": {"text_only": True, "fpm_parquet_path": parquet}},
    )
    model = RustForwardPassPerfModel.best_available(config)
    try:
        method = model.diagnostics()["provenance"]["config"]["estimator_config"]["fpm_interpolation"]["method"]
        assert method == "direct"
        # Synthetic measured batches 1=3 ms and 4=9 ms: direct linear
        # interpolation at batch 3 gives 3 + (3-1)/(4-1)*(9-3) = 7 ms.
        assert model.estimate_forward_pass_time_ms(
            [{"scheduled_requests": {"num_decode_requests": 3, "sum_decode_kv_tokens": 128}}]
        ) == pytest.approx(7.0)
    finally:
        model.close()


@pytest.mark.parametrize("kimi_fpm_profile", [None, 1, 8], indirect=True)
def test_canonical_kimi_dcp_profile_queries_measured_points(kimi_fpm_profile):
    from aisim_core.sdk import RustForwardPassPerfModel

    config = kimi_fpm_profile
    model = RustForwardPassPerfModel.best_available(config)
    try:
        assert model.estimate_forward_pass_time_ms(
            {
                "version": 1,
                "scheduled_requests": {
                    "num_prefill_requests": 1,
                    "sum_prefill_tokens": 128,
                },
            }
        ) == pytest.approx(7.0)
        assert model.estimate_forward_pass_time_ms(
            {
                "version": 1,
                "scheduled_requests": {
                    "num_decode_requests": 1,
                    "sum_decode_kv_tokens": 128,
                },
            }
        ) == pytest.approx(3.0)
        assert model.diagnostics()["provenance"]["config"]["dcp"] == config.dcp
    finally:
        model.close()
    from dataclasses import replace

    from aisim_core.sdk.errors import PerfDataNotAvailableError

    for dcp in (None, 1, 8):
        if dcp == config.dcp:
            continue
        with pytest.raises(PerfDataNotAvailableError, match="No FPM cell matches"):
            RustForwardPassPerfModel.best_available(replace(config, dcp=dcp))
    automatic = RustForwardPassPerfModel.best_available(replace(config, estimation_mode="auto"))
    try:
        provenance = automatic.diagnostics()["provenance"]
        assert provenance["selected_estimation_mode"] == "fpm_interpolation"
        assert provenance["config"]["dcp"] == config.dcp
    finally:
        automatic.close()


def test_session_cache_preserves_fpm_identity(kimi_fpm_profile):
    from dataclasses import replace

    from aisim_core.sdk.config import RuntimeConfig
    from aisim_core.sdk.errors import PerfDataNotAvailableError
    from aisim_core.sdk.rust_engine_step import _engine_handle_cache_clear

    config = _model_config(
        tp_size=8,
        moe_tp_size=8,
        moe_ep_size=1,
        dcp_size=8,
        forward_model="fpm",
        fpm_config=FpmCompileConfig(
            {"text_only": True, "unrecorded_quant_modes": ["fmha", "comm"]}, attention_backend="FLASHINFER_MLA"
        ),
        kvcache_quant_mode=common.KVCacheQuantMode.fp8,
        moe_quant_mode=common.MoEQuantMode.w4a16_mxfp4,
    )
    database = PerfDatabase(SYSTEM, BACKEND, VERSION, systems_root=kimi_fpm_profile.systems_paths[0])
    runtime = RuntimeConfig(batch_size=1, isl=128, osl=2)

    def prefill(model_config):
        model = models.get_model(kimi_fpm_profile.model, model_config, BACKEND)
        return get_backend(BACKEND).run_static_latency_only(model, database, runtime, "static_ctx")

    _engine_handle_cache_clear()
    try:
        assert prefill(config) == pytest.approx(7.0)  # synthetic measured prefill row
        for different in (
            replace(config, dcp_size=1),
            replace(config, fpm_config=FpmCompileConfig({"text_only": True}, attention_backend="FLASHINFER_MLA")),
            replace(config, fpm_config=FpmCompileConfig(config.fpm_config.options, attention_backend="auto")),
        ):
            with pytest.raises(PerfDataNotAvailableError, match="No FPM cell matches"):
                prefill(different)
        with pytest.raises(NotImplementedError, match="encoder/multimodal"):
            prefill(replace(config, fpm_config=FpmCompileConfig()))
        assert prefill(config) == pytest.approx(7.0)
    finally:
        _engine_handle_cache_clear()


def test_session_cache_separates_text_only_mode(fpm_session):
    from dataclasses import replace

    from aisim_core.sdk.rust_engine_step import _cached_engine_handle, _engine_handle_cache_clear

    plain, database, _, isl, _ = fpm_session
    text_only = models.get_model(
        plain.model_path, replace(plain.config, fpm_config=FpmCompileConfig({"text_only": True})), BACKEND
    )
    _engine_handle_cache_clear()
    try:
        plain_handle = _cached_engine_handle(plain, database)
        text_handle = _cached_engine_handle(text_only, database)
        assert text_handle is not plain_handle
        # Both valid modes query the fixture's measured 40 ms prefill row.
        for handle in (plain_handle, text_handle):
            assert handle.predict_prefill_latency(bs=2, isl=isl, prefix=0) == pytest.approx(40.0)
        assert _cached_engine_handle(plain, database) is plain_handle
    finally:
        _engine_handle_cache_clear()


def test_dcp_cannot_select_regression_without_a_profile(kimi_fpm_profile):
    from dataclasses import replace
    from pathlib import Path

    from aisim_core.sdk import RustForwardPassPerfModel

    config = kimi_fpm_profile
    data = Path(config.systems_paths[0]) / "data" / SYSTEM / BACKEND / VERSION
    for name in ("fpm_forward_perf.parquet", "fpm_forward_perf.metadata.json"):
        (data / name).unlink()
    for mode, fallback in (("fpm_regression", "deny"), ("auto", "deny"), ("fpm_interpolation", "allow")):
        with pytest.raises(ValueError, match="DCP timing requires measured vLLM FPM interpolation"):
            RustForwardPassPerfModel.best_available(replace(config, estimation_mode=mode, fallback_policy=fallback))


@pytest.mark.parametrize(
    "options,overrides,error",
    [
        ({"unrecorded_quant_modes": ["fmha"]}, {"fmha_quant_mode": "bfloat16"}, "explicit quantization override"),
        ({"unrecorded_quant_modes": ["fmha"]}, {"fpm_fmha_quant_mode": "fp8"}, "explicit quantization override"),
        ({"unrecorded_quant_modes": ["comm"]}, {"comm_quant_mode": "half"}, "explicit quantization override"),
        ({"unrecorded_quant_modes": ["unknown_mode"]}, {}, "unknown variant"),
        (False, {}, "invalid FPM interpolation options"),
    ],
)
def test_direct_compile_validates_fpm_options(options, overrides, error, monkeypatch):
    from aisim_core.sdk import compile_engine

    def unexpected_model_build(*args, **kwargs):
        pytest.fail("invalid options must be rejected before model construction")

    monkeypatch.setattr("aisim_core.sdk.engine.get_model", unexpected_model_build)
    with pytest.raises(ValueError, match=error):
        compile_engine(MODEL_PATH, SYSTEM, BACKEND, forward_model="fpm", fpm_options=options, **overrides)


def test_explicit_selector_emits_matched_cell_warning_once(fpm_session, capfd):
    from aisim_core.sdk.rust_engine_step import _cached_engine_handle

    baseline, database, _backend, _isl, _osl = fpm_session
    selected = models.get_model(
        baseline.model_path,
        _model_config(forward_model="fpm", fpm_fmha_quant_mode=common.FMHAQuantMode.fp8),
        BACKEND,
    )
    original = baseline.config.fmha_quant_mode.name
    selector = common.FMHAQuantMode.fp8.name
    assert original != selector
    capfd.readouterr()
    handle = _cached_engine_handle(selected, database)
    first = handle.evaluate_context_ops([0], batch_size=1, s=512)
    warning = capfd.readouterr().err
    assert first[0][1] == 23.0
    assert "WARNING: FPM table FMHA selector" in warning
    assert f'original_model_mode="{original}"' in warning
    assert f'selector="{selector}"' in warning
    assert "matched_cell_ids=" in warning
    assert "fpm-test-prefill-fp8" in warning and "fpm-test-decode-fp8" in warning
    assert "does not independently verify runtime attention precision" in warning
    assert handle.evaluate_context_ops([0], batch_size=1, s=512) == first
    assert "FPM table FMHA selector" not in capfd.readouterr().err


@pytest.mark.parametrize(
    "forward_model,path", [(None, "/missing/fpm.parquet"), ("op_level", "/missing/fpm.parquet"), ("fpm", "")]
)
@pytest.mark.parametrize("compile_fn", [compile_engine, EngineHandle.compile])
def test_compile_rejects_invalid_external_fpm_path(compile_fn, forward_model, path):
    with pytest.raises(ValueError, match="fpm_parquet_path"):
        compile_fn(
            "Qwen/Qwen3-0.6B",
            SYSTEM,
            BACKEND,
            backend_version=VERSION,
            forward_model=forward_model,
            fpm_parquet_path=path,
        )


@pytest.fixture
def external_fpm_config(tmp_path, monkeypatch):
    # Synthetic exact anchors: one 512-token prefill costs 22 ms, and the
    # decode anchors around that prompt cost 6 ms. No SOL/op data exists.
    systems_root = tmp_path / "systems"
    systems_root.mkdir()
    shutil.copy(Path(_CORE_SYSTEMS) / f"{SYSTEM}.yaml", systems_root / f"{SYSTEM}.yaml")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(systems_root))
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")
    model = models.get_model("Qwen/Qwen3-0.6B", _model_config(forward_model="fpm"), BACKEND)
    identity = dict(zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True))
    rows = [
        _row("prefill", 1, 512, 0, 22.0, model_path=model.model_path, identity=identity),
        *[
            _row("decode", 1, 0, kv, 6.0, model_path=model.model_path, identity=identity)
            for kv in (511, 512, 513, 1024)
        ],
    ]
    parquet = Path(_write_pair(str(tmp_path / "external"), rows))
    external = parquet.with_name("reviewed-fpm.parquet")
    parquet.rename(external)
    parquet.with_suffix(".metadata.json").rename(external.with_suffix(".metadata.json"))
    config = CorePredictionConfig.model_validate(
        yaml.safe_load(f"""
engine:
  model: Qwen/Qwen3-0.6B
  hardware: {SYSTEM}
  backend: {BACKEND}
  backend_version: {VERSION}
  context_length: 1024
  workers:
    aggregated:
      kv_cache:
        prefix_caching: false
        capacity: {{type: fixed, blocks: 128}}
      timing:
        type: default
        forward_model: fpm
        fpm_parquet_path: {external}
traffic:
  source: {{type: synthetic, input_tokens: 512, output_tokens: 2}}
  load: {{type: concurrency, concurrency: 1}}
  stop: {{requests: 1}}
""")
    )
    return config, systems_root


@pytest.mark.parametrize("canonical", [False, True])
def test_external_fpm_pair_drives_yaml_replay_without_backend_data(external_fpm_config, canonical):
    config, systems_root = external_fpm_config
    if canonical:
        raw = config.model_dump(mode="json", exclude_none=True)
        timing = raw["engine"]["workers"]["aggregated"]["timing"]
        timing["estimator_config"] = {"fpm_interpolation": {"fpm_parquet_path": timing.pop("fpm_parquet_path")}}
        config = CorePredictionConfig.model_validate(yaml.safe_load(yaml.safe_dump(raw)))
    report = (
        EngineReplayRunnerFactory()
        .create(0)
        .run(
            prediction_to_replay_spec(config),
            output_requirements=ReplayOutputRequirements(include_raw_report=True, capture_per_request=True),
        )
    )
    assert not (systems_root / "data").exists()
    assert report.metrics["completed_requests"] == 1
    for result in (report.metrics, report.metadata["native_report"]):
        assert result["power_w"] is None
        assert result["power_coverage"] is None
    record = report.metadata["native_report"]["per_request"][0]
    # The final prefill forward produces the first token; only later tokens decode.
    assert record["first_token_ms"] - record["arrival_time_ms"] == pytest.approx(22.0)
    assert record["last_token_ms"] - record["first_token_ms"] == pytest.approx(6.0)


@pytest.mark.parametrize("query_before_chdir", [False, True], ids=["lazy_load", "live_cache"])
@pytest.mark.parametrize("api", ["legacy", "canonical", "sweeper"])
def test_external_fpm_relative_path_is_bound_at_engine_construction(
    external_fpm_config, tmp_path, monkeypatch, query_before_chdir, api
):
    config, systems_root = external_fpm_config
    original = Path(config.engine.workers.aggregated.timing.fpm_parquet_path)
    rows = pq.read_table(original).to_pylist()
    first_pair = Path(_write_pair(str(tmp_path / "first"), rows))
    for row in rows:
        if row["workload_kind"] == "prefill":
            row["latency_ms"] = 99.0
    second_pair = Path(_write_pair(str(tmp_path / "second"), rows))
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver

    resolver = ForwardPassEstimatorResolver(SearchSpace(model_name="Qwen/Qwen3-0.6B", hardware_sku=SYSTEM))

    def compile_relative():
        if api != "legacy":
            request = ForwardPassPerfModelConfig(
                model="Qwen/Qwen3-0.6B",
                system=SYSTEM,
                backend=BACKEND,
                backend_version=VERSION,
                worker_type="aggregated",
                estimation_mode="fpm_interpolation",
                estimator_config={"fpm_interpolation": {"fpm_parquet_path": first_pair.name}},
                systems_paths=(str(systems_root),),
            )
            if api == "sweeper":
                request = resolver._resolve(request, "agg").config
            return RustForwardPassPerfModel.best_available(request)
        return EngineHandle.compile(
            "Qwen/Qwen3-0.6B",
            SYSTEM,
            BACKEND,
            backend_version=VERSION,
            forward_model="fpm",
            fpm_parquet_path=first_pair.name,
            systems_path=str(systems_root),
        )

    def prefill(engine):
        if api != "legacy":
            return engine.static_phase_latency(batch_size=1, input_tokens=512, output_tokens=4, prefill=True)
        return engine.predict_prefill_latency(1, 512)

    monkeypatch.chdir(first_pair.parent)
    first = compile_relative()
    if query_before_chdir:
        assert prefill(first) == pytest.approx(22.0)
    monkeypatch.chdir(second_pair.parent)
    second = compile_relative()
    assert prefill(first) == pytest.approx(22.0)
    assert prefill(second) == pytest.approx(99.0)
    if api != "legacy":
        resolved = first.diagnostics()["provenance"]["config"]
        assert resolved["estimator_config"]["fpm_interpolation"]["fpm_parquet_path"] == str(first_pair)
        assert first.static_phase_latency(
            batch_size=1, input_tokens=512, output_tokens=4, prefill=False
        ) == pytest.approx(18.0)
        first.close()
        second.close()


def test_canonical_external_fpm_rejects_empty_path_before_fallback():
    with pytest.raises(ValueError, match="fpm_parquet_path cannot be empty"):
        RustForwardPassPerfModel.best_available(
            ForwardPassPerfModelConfig(
                model="Qwen/Qwen3-0.6B",
                system=SYSTEM,
                backend=BACKEND,
                worker_type="aggregated",
                fallback_policy="allow",
                estimator_config={"fpm_interpolation": {"fpm_parquet_path": ""}},
            )
        )


def test_canonical_config_retains_inactive_fpm_controls_when_reloaded(tmp_path):
    path = str(tmp_path / "unselected.parquet")
    model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model="Qwen/Qwen3-0.6B",
            system=SYSTEM,
            backend=BACKEND,
            worker_type="aggregated",
            estimation_mode="fpm_regression",
            estimator_config={"fpm_interpolation": {"fpm_parquet_path": path}},
        )
    )
    resolved = model.diagnostics()["provenance"]["config"]
    reloaded = RustForwardPassPerfModel.best_available(resolved)
    assert reloaded.diagnostics()["provenance"]["config"] == resolved
    assert resolved["estimator_config"]["fpm_interpolation"]["fpm_parquet_path"] == path
    model.close()
    reloaded.close()


def test_fpm_detail_distinguishes_memory_budget_from_runtime_capacity(external_fpm_config, tmp_path, capsys):
    config, _systems_root = external_fpm_config
    path = tmp_path / "fpm.yaml"
    raw = config.model_dump(mode="json", exclude_none=True)
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["capacity"] = {"type": "default"}
    path.write_text(yaml.safe_dump(raw))
    assert (
        main(["predict", "-c", str(path), "--detail", "all", "--format", "json", "--output-dir", str(tmp_path / "out")])
        == 0
    )
    sections = json.loads(capsys.readouterr().out)["details"]["sections"]
    memory = sections["memory"]["roles"]["aggregated"]
    assert memory["scope"] == "capacity_estimate_per_rank"
    assert memory["stage"] == "before_native_capacity_adjustments"
    assert memory["estimated_num_gpu_blocks"] > 0
    assert "num_gpu_blocks" not in memory
    assert set(sections) == {"summary", "memory", "time", "energy", "source"}
    assert sections["time"]["diagnostics"]["status"] == "available"
    assert sections["source"]["status"] == "available"
    operations = [op for phase in sections["source"]["phases"] for op in phase["operations"]]
    assert operations and all(op["fpm_estimates"] for op in operations)
    assert sections["energy"]["status"] == "unsupported"
    assert sections["energy"]["diagnostics"]["power_w"] is None
    assert sections["energy"]["diagnostics"]["power_coverage"] is None
    assert sections["time"]["serving_metrics"]["mean_ttft_ms"] > 0


@pytest.fixture
def schema8_fpm_config(external_fpm_config, tmp_path, request):
    config, systems_root = external_fpm_config
    unpowered_phase = getattr(request, "param", None)
    original = Path(config.engine.workers.aggregated.timing.fpm_parquet_path)
    rows = pq.read_table(original).to_pylist()
    # Exact representative agg decode lengths: isl + osl // 2 + 1 for
    # 2 and 64 output tokens. Keep the synthetic 6 ms latency.
    rows.extend({**rows[1], "total_kv_read_tokens": kv} for kv in (514, 545))
    policy = "dynamo_native_single_sample_power_window_v1"
    for row in rows:
        row.update(
            model_config_sha256="",
            execution_profile="full",
            engram_residency="none",
            input_modality="text",
            measurement_policy=policy,
            measurement_repeats=1,
            power_w=None if row["workload_kind"] == unpowered_phase else 500.0,
        )
    powered = _write_pair(
        str(tmp_path / "powered"), rows, sidecar_overrides={"schema_version": 8, "measurement_policy": policy}
    )
    raw = config.model_dump(mode="json", exclude_none=True)
    raw["engine"]["workers"]["aggregated"]["timing"]["fpm_parquet_path"] = powered
    config = CorePredictionConfig.model_validate(raw)
    return config, systems_root


@pytest.fixture
def schema8_fpm_database(schema8_fpm_config):
    from aisim_core.sdk.perf_database import get_systems_paths, set_systems_paths

    config, systems_root = schema8_fpm_config
    # SDK and legacy CLI sessions discover the same pair through PerfDatabase.
    parquet = Path(config.engine.workers.aggregated.timing.fpm_parquet_path)
    data_dir = systems_root / "data" / SYSTEM / BACKEND / VERSION
    data_dir.mkdir(parents=True)
    shutil.copy(parquet, data_dir)
    shutil.copy(parquet.with_suffix(".metadata.json"), data_dir)
    previous_paths = get_systems_paths()
    set_systems_paths([str(systems_root)])
    try:
        yield PerfDatabase(SYSTEM, BACKEND, VERSION, systems_root=str(systems_root))
    finally:
        set_systems_paths(previous_paths)


@pytest.mark.parametrize(
    "schema8_fpm_config,context_energy,generation_energy",
    [(None, 11000.0, 3000.0), ("prefill", 0.0, 3000.0), ("decode", 11000.0, 0.0)],
    indirect=["schema8_fpm_config"],
    ids=["powered", "unpowered-prefill", "unpowered-decode"],
)
def test_schema8_fpm_static_summary_energy(schema8_fpm_database, context_energy, generation_energy):
    model = models.get_model("Qwen/Qwen3-0.6B", _model_config(forward_model="fpm"), BACKEND)
    summary = get_backend(BACKEND).run_static(
        model, schema8_fpm_database, sdk_config.RuntimeConfig(batch_size=1, isl=512, osl=2), "static"
    )
    # Synthetic 22/6 ms anchors at 500 W yield 11000/3000 W*ms. Missing
    # selected power keeps the latency and operation key, with zero energy.
    assert summary.get_context_latency_dict() == {"fpm_forward_prefill": pytest.approx(22.0)}
    assert summary.get_generation_latency_dict() == {"fpm_forward_decode": pytest.approx(6.0)}
    assert summary.get_context_energy_wms_dict() == {"fpm_forward_prefill": pytest.approx(context_energy)}
    assert summary.get_generation_energy_wms_dict() == {"fpm_forward_decode": pytest.approx(generation_energy)}
    covered_ms = (22.0 if context_energy else 0.0) + (6.0 if generation_energy else 0.0)
    assert summary.get_power_data_coverage() == pytest.approx(covered_ms / 28.0)
    # The SDK publication gate withholds watts below 90% coverage, while
    # retaining the exact operation energy and latency above for diagnostics.
    if covered_ms / 28.0 < 0.9:
        assert summary.get_result_dict()["power_w"] is None
        assert summary.get_e2e_power_avg() is None
    else:
        watts = (context_energy + generation_energy) / 28.0
        assert summary.get_result_dict()["power_w"] == pytest.approx(watts)
        assert summary.get_e2e_power_avg() == pytest.approx(watts)


@pytest.mark.parametrize(
    "schema8_fpm_config,osl,energy_wms,coverage",
    [
        (None, 2, 14000.0, 1.0),
        ("prefill", 2, 3000.0, 6 / 28),
        ("decode", 2, 11000.0, 22 / 28),
        (None, 64, 11000.0 + 63 * 3000.0, 1.0),
    ],
    indirect=["schema8_fpm_config"],
    ids=["powered", "unpowered-prefill", "unpowered-decode", "sufficient-coverage"],
)
def test_schema8_fpm_sdk_agg_power(schema8_fpm_database, osl, energy_wms, coverage):
    model = models.get_model("Qwen/Qwen3-0.6B", _model_config(forward_model="fpm"), BACKEND)
    summary = get_backend(BACKEND).run_agg(
        model, schema8_fpm_database, sdk_config.RuntimeConfig(batch_size=1, isl=512, osl=osl), ctx_tokens=512
    )
    # The 22 ms prefill and (osl - 1) 6 ms decode passes cost 500 W
    # where powered. The constant-latency fixture has no marginal decode time.
    expected = energy_wms / (22 + (osl - 1) * 6) if coverage >= 0.9 else None
    assert summary.get_result_dict()["power_w"] == (expected if expected is None else pytest.approx(expected))
    assert summary.get_power_data_coverage() == pytest.approx(coverage)


@pytest.mark.parametrize(
    "schema8_fpm_config,mode,osl,power_w,coverage",
    [
        (None, "static", 2, 500.0, 1.0),
        ("prefill", "static", 2, None, 6 / 28),
        ("decode", "static", 2, None, 22 / 28),
        (None, "agg", 2, 500.0, 1.0),
        ("prefill", "agg", 2, None, 6 / 28),
        ("decode", "agg", 2, None, 22 / 28),
        (None, "agg", 64, 500.0, 1.0),
    ],
    indirect=["schema8_fpm_config"],
    ids=[
        "static-powered",
        "static-unpowered-prefill",
        "static-unpowered-decode",
        "agg-powered",
        "agg-unpowered-prefill",
        "agg-unpowered-decode",
        "agg-sufficient-coverage",
    ],
)
def test_schema8_fpm_legacy_estimate_power(schema8_fpm_database, mode, osl, power_w, coverage):
    from .estimate_support import core_worker

    # The worker is configured by name, so the pair is found through the systems roots of the fixture.
    model, database, backend = core_worker(
        "Qwen/Qwen3-0.6B",
        SYSTEM,
        BACKEND,
        VERSION,
        forward_model="fpm",
        gemm_quant_mode="bfloat16",
        kvcache_quant_mode="bfloat16",
    )
    runtime = sdk_config.RuntimeConfig(batch_size=1, isl=512, osl=osl)
    if mode == "static":
        summary = backend.run_static(model, database, runtime, mode)
    else:
        summary = backend.run_agg(model, database, runtime, ctx_tokens=512)
    assert summary.get_power_data_coverage() == pytest.approx(coverage)
    assert bool(summary.has_sufficient_power_data()) is (power_w is not None)
    published = summary.get_result_dict()["power_w"]
    if power_w is None:
        assert published is None
    else:
        assert published == pytest.approx(power_w)


def test_powered_fpm_pair_publishes_replay_and_prediction_power(schema8_fpm_config, tmp_path, capsys):
    config, systems_root = schema8_fpm_config
    powered = config.engine.workers.aggregated.timing.fpm_parquet_path
    raw = config.model_dump(mode="json", exclude_none=True)

    # Prove that the same pair supplies real native operation energy:
    # the synthetic anchors cost 22/6 ms at 500 W, or 11000/3000 W*ms.
    handle = EngineHandle.compile(
        "Qwen/Qwen3-0.6B",
        SYSTEM,
        BACKEND,
        backend_version=VERSION,
        forward_model="fpm",
        fpm_parquet_path=powered,
        systems_path=str(systems_root),
    )
    assert handle.evaluate_context_ops([0], batch_size=1, s=512)[0][1:3] == pytest.approx((22.0, 11000.0))
    assert handle.evaluate_generation_ops([0], batch_size=1, s=513)[0][1:3] == pytest.approx((6.0, 3000.0))

    runner = EngineReplayRunnerFactory().create(0)
    try:
        report = runner.run(
            prediction_to_replay_spec(config),
            output_requirements=ReplayOutputRequirements(include_raw_report=True),
        )
    finally:
        runner.close()
    assert report.metrics["completed_requests"] == 1
    for result in (report.metrics, report.metadata["native_report"]):
        assert result["power_w"] == pytest.approx(500.0)
        assert result["power_coverage"] == pytest.approx(1.0)

    path = tmp_path / "powered.yaml"
    path.write_text(yaml.safe_dump(raw))
    output_dir = tmp_path / "out"
    assert (
        main(
            [
                "predict",
                "-c",
                str(path),
                "--detail",
                "energy,time,source",
                "--format",
                "json",
                "--output-dir",
                str(output_dir),
            ]
        )
        == 0
    )
    prediction = json.loads(capsys.readouterr().out)
    assert prediction["summary"]["power_w"] == pytest.approx(500.0)
    assert prediction["summary"]["power_coverage"] == pytest.approx(1.0)
    energy = prediction["details"]["sections"]["energy"]
    assert energy["diagnostics"]["power_w"] == pytest.approx(500.0)
    assert energy["diagnostics"]["power_coverage"] == pytest.approx(1.0)
    assert energy["diagnostics"]["energy_wms"] == pytest.approx(14_000.0)
    assert all(op["energy_wms"] > 0 for phase in energy["diagnostics"]["phases"] for op in phase["operations"])
    assert prediction["details"]["sections"]["source"]["status"] == "available"


def test_powered_fpm_replay_rejects_generic_speculation(schema8_fpm_config):
    from aisim import _runtime
    from aisim.runner import _materialize_engine_execution_spec

    config, _ = schema8_fpm_config
    spec = prediction_to_replay_spec(config)
    execution = _materialize_engine_execution_spec(spec, trace_block_size=512, record_per_request=False)
    rank = execution.get("spec", execution)["engine"]["rank"]
    rank["timing_model"]["config"]["speculation"] = {"kind": "ngram", "params": {"num_speculative_tokens": 1}}
    with pytest.raises((ValueError, RuntimeError), match="ngram speculation requires op_level timing"):
        _runtime.run_replay_json(json.dumps(execution))


def test_materialize_runtime_traffic_keeps_native_fields_and_defaults_the_block_size(schema8_fpm_config):
    from aisim.runner import materialize_runtime_traffic

    config, _ = schema8_fpm_config
    spec = prediction_to_replay_spec(config)
    traffic = materialize_runtime_traffic(spec, trace_block_size=512)
    assert traffic["source_type"] == spec.workload["source_type"]
    assert traffic["trace_block_size"] == 512
    assert set(traffic) <= set(spec.workload) | {"trace_block_size"}


def test_materialize_runtime_traffic_carries_a_spec_level_concurrency(schema8_fpm_config):
    from aisim.runner import materialize_runtime_traffic

    config, _ = schema8_fpm_config
    spec = prediction_to_replay_spec(config)
    workload = {key: value for key, value in spec.workload.items() if key != "concurrency"}
    capped = dataclasses.replace(spec, workload=workload, concurrency=3)
    assert materialize_runtime_traffic(capped, trace_block_size=512)["concurrency"] == 3
    workload["concurrency"] = 5
    assert materialize_runtime_traffic(capped, trace_block_size=512)["concurrency"] == 5
    # An open-loop load keeps its arrival process: the cap stays out of the traffic.
    del workload["concurrency"]
    workload["load_type"] = "poisson"
    assert "concurrency" not in materialize_runtime_traffic(capped, trace_block_size=512)


def test_schema7_fpm_replay_stays_latency_only(schema8_fpm_config, tmp_path):
    config, _ = schema8_fpm_config
    raw = config.model_dump(mode="json", exclude_none=True)
    timing = raw["engine"]["workers"]["aggregated"]["timing"]
    rows = pq.read_table(timing["fpm_parquet_path"]).to_pylist()
    for row in rows:
        for key in ("power_w", "measurement_policy", "measurement_repeats"):
            row.pop(key)
    timing["fpm_parquet_path"] = _write_pair(str(tmp_path / "schema7"), rows, sidecar_overrides={"schema_version": 7})
    config = CorePredictionConfig.model_validate(raw)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        report = runner.run(
            prediction_to_replay_spec(config),
            output_requirements=ReplayOutputRequirements(include_raw_report=True, capture_per_request=True),
        )
    finally:
        runner.close()
    assert report.metrics["completed_requests"] == 1
    native = report.metadata["native_report"]
    assert native["power_w"] is None
    assert native["power_coverage"] is None
    record = native["per_request"][0]
    assert record["first_token_ms"] - record["arrival_time_ms"] == pytest.approx(22.0)
    assert record["last_token_ms"] - record["first_token_ms"] == pytest.approx(6.0)


def test_fpm_selector_allows_fallback_to_untrained_regression(tmp_path):
    systems = tmp_path / "systems"
    systems.mkdir()
    shutil.copy(Path(_CORE_SYSTEMS) / f"{SYSTEM}.yaml", systems / f"{SYSTEM}.yaml")
    model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model="Qwen/Qwen3-0.6B",
            system=SYSTEM,
            backend=BACKEND,
            backend_version=VERSION,
            worker_type="aggregated",
            systems_paths=(str(systems),),
            estimation_mode="fpm_interpolation",
            fallback_policy="allow",
            fpm_fmha_quant_mode="fp8",
        )
    )
    diagnostics = model.diagnostics()
    assert diagnostics["provenance"]["selected_estimation_mode"] == "fpm_regression"
    model.close()


def test_canonical_config_preserves_positional_quantization_fields():
    config = ForwardPassPerfModelConfig(
        "model",
        "system",
        "sglang",
        "aggregated",
        "version",
        4,
        1,
        1,
        4,
        1,
        "fp8",
        "fp8",
        "bfloat16",
        "fp8",
        "bfloat16",
        0,
        fpm_fmha_quant_mode="fp8",
        moe_kernel_source="sglang_flashinfer_trtllm_moe",
    )
    assert config.kvcache_quant_mode == "fp8"
    assert config.comm_quant_mode == "bfloat16"
    assert config.nextn == 0
    assert config.fpm_fmha_quant_mode == "fp8"
    assert config.moe_kernel_source == "sglang_flashinfer_trtllm_moe"


# ---------------------------------------------------------------------------
# AISIM-1973 V1 power publication gates (synthetic schema-8 pairs)
# ---------------------------------------------------------------------------

_POWER_VERSION = "0.24.0"  # packaged h200 vLLM op data prices draft and encoder ops


_POWER_POLICY = "dynamo_native_single_sample_power_window_v1"


def _write_power_pair(data_dir: str, rows: list[dict], power_w: list[float | None]) -> str:
    """Write ``rows`` as a schema-8 pair with one ``power_w`` (W or None) per row."""
    from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY

    execution = dict(zip(EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY, strict=True))
    # Schema 8 binds every row to the sidecar policy.
    policy = {"measurement_policy": _POWER_POLICY, "measurement_repeats": 1}
    rows = [dict(row, **execution, **policy, power_w=watts) for row, watts in zip(rows, power_w, strict=True)]
    return _write_pair(
        data_dir,
        rows,
        sidecar_overrides={
            "schema_version": 8,
            "measurement_policy": _POWER_POLICY,
            "backend_version": _POWER_VERSION,
        },
    )


@pytest.fixture
def fpm_power_root(tmp_path):
    """Systems roots with the packaged h200 vLLM op data plus one written FPM pair.

    Returns ``write(model, power_w, rows=None)``. It writes ``rows`` (default
    :func:`_power_rows`) as schema 8 with ``power_w(row)`` watts, or as
    latency-only schema 6 or 7 when ``power_w`` is None, into a fresh systems root (the native
    loader caches pairs by path) and returns its ``PerfDatabase``.
    """
    from aisim_core.data.default_systems import default_systems_path
    from aisim_core.sdk.rust_engine_step import _engine_handle_cache_clear

    template = tmp_path / "template"
    # Operation tables are not packaged: copy them from the root composed from the pinned dataset.
    packaged = Path(default_systems_path()) / "data" / SYSTEM
    for family in packaged.iterdir():
        source = family / BACKEND / _POWER_VERSION
        if source.is_dir():
            shutil.copytree(source, template / "data" / SYSTEM / family.name / BACKEND / _POWER_VERSION)
    # The packaged vLLM op tables carry no power; give the copies a synthetic
    # 400 W so op-level draft and encoder ops report energy.
    for path in (template / "data").rglob("*.parquet"):
        table = pq.read_table(path)
        if "power" not in table.column_names:
            pq.write_table(table.append_column("power", pa.array([400.0] * table.num_rows, pa.float64())), path)
    shutil.copy(Path(_CORE_SYSTEMS) / f"{SYSTEM}.yaml", template / f"{SYSTEM}.yaml")
    roots = itertools.count()

    def write(model, power_w, *, rows=None, schema_version=6):
        rows = _power_rows(model) if rows is None else rows
        root = shutil.copytree(template, tmp_path / f"systems{next(roots)}")
        data_dir = str(root / "data" / SYSTEM / BACKEND / _POWER_VERSION)
        if power_w is None:
            if schema_version == 7:
                from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY

                execution = dict(zip(EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY, strict=True))
                rows = [dict(row, **execution) for row in rows]
            _write_pair(
                data_dir,
                rows,
                sidecar_overrides={"backend_version": _POWER_VERSION, "schema_version": schema_version},
            )
        else:
            _write_power_pair(data_dir, rows, [power_w(row) for row in rows])
        _engine_handle_cache_clear()
        return PerfDatabase(SYSTEM, BACKEND, _POWER_VERSION, systems_root=str(root))

    yield write
    _engine_handle_cache_clear()


def _power_rows(model, *, visual_tokens: int = 0) -> list[dict]:
    """Exact anchors for batch 2, isl 512 (+ visual tokens), osl 2."""
    identity = dict(zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True))
    tokens = 512 + visual_tokens
    rows = [
        _row("prefill", 2, 2 * tokens, 0, 40.0, model_path=model.model_path, identity=identity),
        # osl=2 runs one decode step at s = tokens + 1.
        _row("decode", 2, 0, 2 * (tokens + 1), 6.0, model_path=model.model_path, identity=identity),
    ]
    return [dict(row, backend_version=_POWER_VERSION) for row in rows]


def _full_power(row: dict) -> float:
    return 300.0 if row["workload_kind"] == "prefill" else 450.0


def _unpowered_decode(row: dict) -> float | None:
    return 300.0 if row["workload_kind"] == "prefill" else None


def _assert_power_withheld(summary) -> None:
    assert summary.get_result_dict()["power_w"] is None
    assert summary.get_summary_df()["power_w"].iloc[0] is None
    assert summary.get_e2e_power_avg() is None
    assert summary.get_context_power_avg() is None
    assert summary.get_generation_power_avg() is None


def _qwen_fpm(**overrides):
    return models.get_model("Qwen/Qwen3-0.6B", _model_config(forward_model="fpm", **overrides), BACKEND)


def _run_static(model, database, mode="static", **runtime):
    from aisim_core.sdk.config import RuntimeConfig

    rc = RuntimeConfig(**{"batch_size": 2, "beam_width": 1, "isl": 512, "osl": 2, **runtime})
    return get_backend(BACKEND).run_static(model, database, rc, mode)


def _run_disagg_workers(database, model_config, *, osl=2):
    """The two workers of one disaggregated point: the prefill and the decode static estimates."""
    model_path = "Qwen/Qwen3-0.6B"
    prefill = models.get_model(model_path, model_config(), BACKEND, database=database)
    decode = models.get_model(model_path, model_config(), BACKEND, database=database)
    return (
        _run_static(prefill, database, "static_ctx", osl=osl),
        _run_static(decode, database, "static_gen", osl=osl),
    )


class TestFPMPowerPublication:
    """Public SDK watts for FPM models are published only where V1 supports them."""

    def test_aggregate_cache_separates_op_level_and_fpm_models(self, fpm_power_root):
        fpm_model = _qwen_fpm()
        op_model = models.get_model("Qwen/Qwen3-0.6B", _model_config(), BACKEND)
        database = fpm_power_root(fpm_model, _full_power, rows=_agg_rows(fpm_model))
        backend = get_backend(BACKEND)
        runtime = sdk_config.RuntimeConfig(batch_size=2, beam_width=1, isl=512, osl=512)

        def run(model):
            return backend.run_agg(model, database, runtime, ctx_tokens=512)

        op_summary = run(op_model)
        assert op_summary.get_result_dict()["power_w"] > 0
        fpm_summary = run(fpm_model)
        assert fpm_summary is not op_summary
        assert fpm_summary.get_result_dict()["power_w"] > 0
        assert fpm_summary.get_power_data_coverage() > 0.9
        assert run(op_model) is op_summary
        assert run(fpm_model) is fpm_summary

    @pytest.mark.parametrize("schema_version", [6, 7])
    @pytest.mark.parametrize("mode", ["static", "agg", "disagg"])
    def test_legacy_schema_power_migration(self, fpm_power_root, schema_version, mode):
        """Pin the SDK power migration in docs/aic-backward-compatibility/migration.md."""
        model = _qwen_fpm()
        database = fpm_power_root(
            model, None, rows=_agg_rows(model) if mode == "agg" else None, schema_version=schema_version
        )
        if mode == "agg":
            from aisim_core.sdk.config import RuntimeConfig

            summary = get_backend(BACKEND).run_agg(
                model, database, RuntimeConfig(batch_size=2, beam_width=1, isl=512, osl=512), ctx_tokens=512
            )
            assert summary.get_result_dict()["power_w"] is None
            groups = summary.get_aggregate_energy_breakdown().values()
            assert sum(group.latency_ms for group in groups) > 0.0
            assert sum(group.energy_wms for group in groups) == 0.0
            summaries = [summary]
        elif mode == "static":
            summaries = [_run_static(model, database)]
        else:
            # Each worker of a disaggregated point migrates like a static run.
            summaries = _run_disagg_workers(database, lambda: _model_config(forward_model="fpm"))
        for summary in summaries:
            assert summary.get_summary_df()["power_w"].iloc[0] is None
            assert summary.get_e2e_power_avg() is None
            if mode != "agg":
                assert summary.get_context_power_avg() is None
                assert summary.get_generation_power_avg() is None
            assert summary.get_power_data_coverage() == 0.0

    @pytest.mark.parametrize("mode", ["agg", "disagg"])
    def test_op_level_e2e_accessor_migration(self, fpm_power_root, mode):
        from aisim_core.sdk.config import RuntimeConfig

        database = fpm_power_root(_qwen_fpm(), _full_power)
        if mode == "agg":
            model = models.get_model("Qwen/Qwen3-0.6B", _model_config(), BACKEND)
            summaries = [
                get_backend(BACKEND).run_agg(
                    model, database, RuntimeConfig(batch_size=2, beam_width=1, isl=512, osl=2), ctx_tokens=512
                )
            ]
        else:
            summaries = _run_disagg_workers(database, _model_config)
        for summary in summaries:
            assert summary.get_e2e_power_avg() > 0.0
            assert summary.get_e2e_power_avg() == pytest.approx(summary.get_summary_df()["power_w"].iloc[0], abs=1e-3)

    def test_fully_powered_static_run_keeps_numeric_watts(self, fpm_power_root):
        model = _qwen_fpm()
        summary = _run_static(model, fpm_power_root(model, _full_power))
        # Independent oracle: 40 ms prefill at 300 W and 6 ms decode at 450 W.
        expected = (40.0 * 300.0 + 6.0 * 450.0) / 46.0
        assert summary.get_power_data_coverage() == 1.0
        assert summary.get_result_dict()["power_w"] == pytest.approx(expected)
        assert summary.get_e2e_power_avg() == pytest.approx(expected)
        assert summary.get_context_power_avg() == pytest.approx(300.0)
        assert summary.get_generation_power_avg() == pytest.approx(450.0)

    @pytest.mark.parametrize(
        "power_w, coverage",
        [(_unpowered_decode, 40.0 / 46.0), (None, 0.0)],
        ids=["v8_partial_below_0.9", "v6_latency_only"],
    )
    def test_static_run_below_coverage_threshold_withholds_watts(self, fpm_power_root, power_w, coverage):
        model = _qwen_fpm()
        powered = _run_static(model, fpm_power_root(model, _full_power)).get_result_dict()
        summary = _run_static(model, fpm_power_root(model, power_w))
        _assert_power_withheld(summary)
        # The true coverage and the measured energy stay available internally.
        assert summary.get_power_data_coverage() == pytest.approx(coverage)
        context_energy = 40.0 * 300.0 if power_w is not None else 0.0
        assert summary.get_context_energy_wms_dict()["fpm_forward_prefill"] == pytest.approx(context_energy)
        assert summary.get_generation_energy_wms_dict()["fpm_forward_decode"] == 0.0
        result = summary.get_result_dict()
        assert (result["ttft"], result["tpot"]) == (powered["ttft"], powered["tpot"])

    def test_op_level_run_below_coverage_threshold_keeps_raw_watts(self, fpm_power_root, monkeypatch):
        from aisim_core.sdk.inference_summary import InferenceSummary

        model = models.get_model("Qwen/Qwen3-0.6B", _model_config(), BACKEND)
        database = fpm_power_root(_qwen_fpm(), _full_power)
        # Scope guard: the FPM gate never applies to op-level models, even
        # when their latency-weighted energy coverage is below 0.9.
        monkeypatch.setattr(InferenceSummary, "has_sufficient_power_data", lambda self, threshold=0.9: False)
        summary = _run_static(model, database)
        energy = sum(summary.get_context_energy_wms_dict().values()) + sum(
            summary.get_generation_energy_wms_dict().values()
        )
        latency = sum(summary.get_context_latency_dict().values()) + sum(summary.get_generation_latency_dict().values())
        assert energy > 0
        assert summary.get_result_dict()["power_w"] == pytest.approx(energy / latency)
        assert summary.get_e2e_power_avg() == pytest.approx(energy / latency)
        assert summary.get_context_power_avg() is not None
        assert summary.get_generation_power_avg() is not None

    def test_disagg_workers_withhold_power_independently(self, fpm_power_root):
        model = _qwen_fpm()

        def plain():
            return _model_config(forward_model="fpm")

        prefill, decode = _run_disagg_workers(fpm_power_root(model, _full_power), plain)
        assert prefill.get_context_power_avg() == pytest.approx(300.0)
        assert decode.get_generation_power_avg() == pytest.approx(450.0)
        # Unpowered decode rows withhold the decode worker only.
        withheld_prefill, withheld_decode = _run_disagg_workers(fpm_power_root(model, _unpowered_decode), plain)
        assert withheld_decode.get_summary_df()["power_w"].iloc[0] is None
        assert withheld_decode.get_e2e_power_avg() is None
        assert withheld_prefill.get_context_power_avg() == pytest.approx(300.0)
        assert withheld_decode.get_generation_power_avg() is None
        assert withheld_prefill.get_summary_df()["ttft"].iloc[0] == prefill.get_summary_df()["ttft"].iloc[0]

    @pytest.mark.parametrize("mode", ["static", "disagg"])
    def test_draft_scheme_withholds_every_power_output(self, fpm_power_root, mode):
        from aisim_core.sdk.speculation import SpeculationConfig

        def draft_config():
            speculation = SpeculationConfig(
                kind="eagle3",
                params={"num_speculative_tokens": 3},
                draft_config=TestForwardModelRewrite._EAGLE3_CONFIG,
            )
            return _model_config(forward_model="fpm", speculation=speculation)

        with pytest.warns(FutureWarning, match="Hybrid FPM/OP"):
            model = models.get_model("Qwen/Qwen3-0.6B", draft_config(), BACKEND)
        # Two requests verify four queries each: the decode row sits at batch 8.
        rows = _power_rows(_qwen_fpm())
        rows[1]["batch_size"] = 8
        database = fpm_power_root(model, _full_power, rows=rows)
        if mode == "static":
            prefill = decode = _run_static(model, database)
            _assert_power_withheld(prefill)
        else:
            with pytest.warns(FutureWarning, match="Hybrid FPM/OP"):
                prefill, decode = _run_disagg_workers(database, draft_config)
            for summary in (prefill, decode):
                assert summary.get_summary_df()["power_w"].iloc[0] is None
                assert summary.get_e2e_power_avg() is None
                assert summary.get_context_power_avg() is None
                assert summary.get_generation_power_avg() is None
        # Coverage passes 0.9, so the draft-scheme rule alone withholds the
        # watts; op-level draft energy survives next to the FPM target energy.
        assert prefill.has_sufficient_power_data() and decode.has_sufficient_power_data()
        energy = {**prefill.get_context_energy_wms_dict(), **decode.get_generation_energy_wms_dict()}
        assert any(name.startswith("draft_") and value > 0 for name, value in energy.items())
        assert energy["fpm_forward_prefill"] == pytest.approx(40.0 * 300.0)
        assert energy["fpm_forward_decode"] == pytest.approx(6.0 * 450.0)

    def test_text_only_multimodal_run_withholds_watts(self, fpm_power_root):
        visual_tokens = 256
        model = models.get_model(
            "Qwen/Qwen3-VL-2B-Instruct",
            _model_config(forward_model="fpm", fpm_config=FpmCompileConfig({"text_only": True})),
            BACKEND,
        )
        assert model.encoder_ops
        database = fpm_power_root(model, _full_power, rows=_power_rows(model, visual_tokens=visual_tokens))
        summary = _run_static(model, database, num_image_tokens=visual_tokens, num_images_per_request=1)
        _assert_power_withheld(summary)
        # Encoder (op-level) and FPM energy, and the true coverage, are kept.
        assert sum(summary.get_encoder_energy_wms_dict().values()) > 0
        assert summary.get_context_energy_wms_dict()["fpm_forward_prefill"] == pytest.approx(40.0 * 300.0)
        assert summary.get_power_data_coverage() > 0.9

    def test_aggregate_run_gates_watts_on_coverage(self, fpm_power_root):
        from aisim_core.sdk.config import RuntimeConfig

        model = _qwen_fpm()

        def run(power_w, osl):
            database = fpm_power_root(model, power_w, rows=_agg_rows(model))
            rc = RuntimeConfig(batch_size=2, beam_width=1, isl=512, osl=osl)
            return get_backend(BACKEND).run_agg(model, database, rc, ctx_tokens=512)

        # With both input queries powered, mixed and pure decode steps
        # contribute energy. Published watts use all active latency.
        summary = run(_full_power, osl=512)
        result = summary.get_result_dict()
        groups = summary.get_aggregate_energy_breakdown().values()
        assert summary.get_power_data_coverage() >= 0.9
        expected = sum(group.energy_wms for group in groups) / sum(group.latency_ms for group in groups)
        assert expected > 0
        assert result["power_w"] == pytest.approx(expected)
        assert summary.get_e2e_power_avg() == pytest.approx(expected)
        # Both groups have measured energy, over all of their latency.
        for name in ("mix_step", "genonly_step"):
            group = summary.get_aggregate_energy_breakdown()[name]
            assert group.latency_ms > 0 and group.energy_wms > 0
            assert group.covered_latency_ms == pytest.approx(group.latency_ms)
        latency_only = run(None, osl=512).get_result_dict()
        assert (result["ttft"], result["tpot"]) == (latency_only["ttft"], latency_only["tpot"])

        # A short output with unpowered prefill falls below the gate.
        short = run(lambda row: None if row["workload_kind"] == "prefill" else 450.0, osl=2)
        assert short.get_power_data_coverage() < 0.9
        assert short.get_result_dict()["power_w"] is None
        assert short.get_e2e_power_avg() is None
        assert short.get_power_data_coverage() > 0.0

    def test_chunked_aggregate_counts_only_powered_prefill_chunks(self, fpm_power_root):
        from aisim_core.sdk.config import RuntimeConfig
        from aisim_core.sdk.step_estimate import MixedStepInput

        model = _qwen_fpm()
        rows = _agg_rows(model)
        identity = dict(zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True))
        for kv in (0, 256):
            row = _row("prefill", 1, 257, kv, 10.0, model_path=model.model_path, identity=identity)
            rows.append(dict(row, backend_version=_POWER_VERSION, cell_id=f"fpm-chunk-{kv}"))

        def power(row):
            if row["workload_kind"] == "prefill" and row["total_kv_read_tokens"] == 0:
                return 500.0
            return None

        database = fpm_power_root(model, power, rows=rows)
        runtime = RuntimeConfig(batch_size=2, beam_width=1, isl=512, osl=2)
        backend = get_backend(BACKEND)
        step = backend.run_mixed(model, database, runtime, MixedStepInput(256, 1))
        assert step.latency_ms == pytest.approx(10.5)
        assert step.energy_wms == pytest.approx(2500.0)
        assert step.covered_latency_ms == pytest.approx(5.0)

        summary = backend.run_agg(model, database, runtime, ctx_tokens=256)
        assert summary.get_power_data_coverage() == pytest.approx(5.0 / 10.5)
        assert summary.get_result_dict()["power_w"] is None

    def test_epd_language_worker_withholds_watts(self, fpm_power_root):
        # Decision P3: an EPD row would mix op-level encoder watts with FPM
        # watts, so a language worker publishes none, although its true
        # coverage passes the 0.9 gate. It keeps its FPM energy internally.
        database, model = _epd_database(fpm_power_root)
        summary = _run_static(model, database, **_EPD_IMAGE)
        _assert_power_withheld(summary)
        assert summary.has_sufficient_power_data()
        assert summary.get_context_energy_wms_dict()["fpm_forward_prefill"] == pytest.approx(40.0 * 300.0)
        assert summary.get_generation_energy_wms_dict()["fpm_forward_decode"] == pytest.approx(6.0 * 450.0)


_EPD_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
_EPD_IMAGE = {"image_height": 448, "image_width": 448, "num_images_per_request": 1}


def _epd_database(fpm_power_root):
    """A v8 pair (300 W prefill, 450 W decode) over the EPD language-only identity."""
    from aisim_core.sdk.backends.base_backend import BaseBackend
    from aisim_core.sdk.config import RuntimeConfig

    model = models.get_model(_EPD_MODEL, _model_config(forward_model="fpm", language_only=True), BACKEND)
    assert not model.encoder_ops
    visual_tokens = BaseBackend.effective_prefill_isl(_EPD_MODEL, RuntimeConfig(isl=512, **_EPD_IMAGE)) - 512
    assert visual_tokens > 0
    rows = _power_rows(model, visual_tokens=visual_tokens)
    return fpm_power_root(model, _full_power, rows=rows), model


def _trajectory_rows(model, decode_steps) -> tuple[list[dict], dict[tuple[str, int], float | None]]:
    """A powered batch-2, isl-512 prefill row plus one exact decode row per step.

    ``decode_steps`` is ``[(s, latency_ms, watts), ...]``; a batch-2 decode step
    at ``s = isl + i + 1`` reads ``2 * s`` KV tokens. Returns the rows and a
    ``(workload_kind, kv) -> watts`` map for :func:`_write_power_pair`.
    """
    identity = dict(zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True))
    rows = [_row("prefill", 2, 1024, 0, 40.0, model_path=model.model_path, identity=identity)]
    watts = {("prefill", 0): 300.0}
    for s, latency_ms, step_watts in decode_steps:
        rows.append(_row("decode", 2, 0, 2 * s, latency_ms, model_path=model.model_path, identity=identity))
        watts["decode", 2 * s] = step_watts
    rows = [dict(row, backend_version=_POWER_VERSION, cell_id=f"fpm-traj-{i}") for i, row in enumerate(rows)]
    return rows, watts


class TestFPMStaticPowerCoverage:
    """Coverage of a multi-step static decode trajectory follows each query's power.

    Stride 32 visits ``s = 513, 545, ...``: osl 65 runs two steps of 32
    repeats, osl 66 adds a final step of 1. Every step folds into the one
    ``fpm_forward_decode`` entry, so an entry with any energy cannot show how
    much of its latency had power; the coverage must come from the engine's
    per-query covered latency instead.
    """

    @staticmethod
    def _run(fpm_power_root, decode_steps, *, osl, mode="static_gen"):
        model = _qwen_fpm()
        rows, watts = _trajectory_rows(model, decode_steps)
        database = fpm_power_root(
            model, lambda row: watts[row["workload_kind"], row["total_kv_read_tokens"]], rows=rows
        )
        return _run_static(model, database, mode=mode, osl=osl)

    def test_half_unpowered_decode_trajectory_withholds_watts(self, fpm_power_root):
        summary = self._run(fpm_power_root, [(513, 6.0, None), (545, 6.0, 450.0)], osl=65)
        # 32 x 6 ms unpowered + 32 x 6 ms powered: coverage 192 / 384.
        assert summary.get_generation_latency_dict()["fpm_forward_decode"] == pytest.approx(384.0)
        assert summary.get_generation_energy_wms_dict()["fpm_forward_decode"] == pytest.approx(192.0 * 450.0)
        assert summary.get_power_data_coverage() == pytest.approx(0.5)
        _assert_power_withheld(summary)

    @pytest.mark.parametrize(
        "powered_ms, unpowered_ms, coverage, published",
        [(8.9, 1.1, 0.89, False), (9.0, 1.0, 0.9, True)],
        ids=["0.89_withheld", "0.90_published"],
    )
    def test_decode_coverage_threshold(self, fpm_power_root, powered_ms, unpowered_ms, coverage, published):
        summary = self._run(fpm_power_root, [(513, powered_ms, 450.0), (545, unpowered_ms, None)], osl=65)
        # 32 repeats of each step: coverage = powered / (powered + unpowered).
        assert summary.get_power_data_coverage() == pytest.approx(coverage)
        assert summary.has_sufficient_power_data() is published
        if published:
            # Watts are the trajectory's energy over all of its latency.
            expected = 450.0 * powered_ms / (powered_ms + unpowered_ms)
            assert summary.get_result_dict()["power_w"] == pytest.approx(expected)
            assert summary.get_generation_power_avg() == pytest.approx(expected)
        else:
            _assert_power_withheld(summary)

    def test_unequal_steps_and_partial_final_stride_weight_coverage_by_latency(self, fpm_power_root):
        steps = [(513, 6.0, None), (545, 8.0, 450.0), (577, 10.0, 450.0)]
        summary = self._run(fpm_power_root, steps, osl=66)
        # Repeats 32, 32 and 1: (32 x 8 + 1 x 10) / (32 x 6 + 32 x 8 + 1 x 10).
        assert summary.get_generation_latency_dict()["fpm_forward_decode"] == pytest.approx(458.0)
        assert summary.get_power_data_coverage() == pytest.approx(266.0 / 458.0)
        _assert_power_withheld(summary)
        # An unpowered final step of one repeat is weighted by that repeat only.
        steps = [(513, 6.0, 450.0), (545, 8.0, 450.0), (577, 10.0, None)]
        summary = self._run(fpm_power_root, steps, osl=66)
        assert summary.get_power_data_coverage() == pytest.approx(448.0 / 458.0)
        assert summary.get_result_dict()["power_w"] == pytest.approx(450.0 * 448.0 / 458.0)

    @pytest.mark.parametrize("watts, coverage", [(450.0, 1.0), (None, 0.0)], ids=["powered", "unpowered"])
    def test_uniform_trajectory_coverage_is_exact(self, fpm_power_root, watts, coverage):
        summary = self._run(fpm_power_root, [(513, 6.0, watts), (545, 7.0, watts)], osl=65)
        assert summary.get_power_data_coverage() == coverage
        assert (summary.get_result_dict()["power_w"] is None) is (watts is None)

    def test_static_coverage_includes_the_unpowered_decode_share(self, fpm_power_root):
        steps = [(513, 6.0, None), (545, 6.0, 450.0)]
        summary = self._run(fpm_power_root, steps, osl=65, mode="static")
        # 40 ms powered prefill, 192 ms unpowered and 192 ms powered decode.
        assert summary.get_power_data_coverage() == pytest.approx((40.0 + 192.0) / (40.0 + 384.0))
        _assert_power_withheld(summary)
        assert not summary.has_sufficient_power_data()

    def test_disagg_workers_keep_the_unpowered_decode_share(self, fpm_power_root):
        model = _qwen_fpm()
        rows, watts = _trajectory_rows(model, [(513, 6.0, None), (545, 6.0, 450.0)])
        database = fpm_power_root(
            model, lambda row: watts[row["workload_kind"], row["total_kv_read_tokens"]], rows=rows
        )
        prefill_summary, decode_summary = _run_disagg_workers(
            database, lambda: _model_config(forward_model="fpm"), osl=65
        )
        assert decode_summary.get_summary_df()["power_w"].iloc[0] is None
        assert prefill_summary.get_context_power_avg() == pytest.approx(300.0)
        assert decode_summary.get_generation_power_avg() is None
        # The decode worker keeps its per-query coverage: with the whole
        # prefill, half of the decode trajectory has power.
        prefill = prefill_summary.get_context_latency_dict()["fpm_forward_prefill"]
        decode = decode_summary.get_generation_latency_dict()["fpm_forward_decode"]
        covered = prefill_summary.get_context_covered_latency_ms() + decode_summary.get_generation_covered_latency_ms()
        assert covered / (prefill + decode) == pytest.approx((prefill + decode / 2) / (prefill + decode))
        assert decode_summary.get_result_dict()["power_w"] is None
        assert not decode_summary.has_sufficient_power_data()


def _agg_rows(model) -> list[dict]:
    """A powered grid around a batch-2, isl-512, osl-512 aggregate run."""
    identity = dict(zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True))
    rows = [
        _row("prefill", batch, tokens, kv, 20.0 + tokens / 64, model_path=model.model_path, identity=identity)
        for batch in (1, 2)
        for tokens in (1, 2, 256, 512, 514, 1024)
        for kv in (0, 512, 1024)
    ]
    rows += [
        _row("decode", batch, 0, kv, 5.0 + kv / 1024, model_path=model.model_path, identity=identity)
        for batch in (1, 2)
        for kv in (2, 512, 1024, 2048)
    ]
    return [dict(row, backend_version=_POWER_VERSION, cell_id=f"fpm-agg-{index}") for index, row in enumerate(rows)]
