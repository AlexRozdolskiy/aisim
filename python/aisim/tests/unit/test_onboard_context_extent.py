# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured context extent for FPM validation."""

from __future__ import annotations

import pytest

from aisim.support.schema import SupportRequest

pytestmark = pytest.mark.unit

_IDENTITY = {
    "model": "example/decoder",
    "model_revision": "a" * 40,
    "model_kind": "dense",
    "framework_version": "0.24.0",
    "gpu": "gb200",
    "interconnect": "nvlink",
}


def _profile() -> dict:
    return {
        "schema_version": 1,
        "model": _IDENTITY["model"],
        "model_revision": _IDENTITY["model_revision"],
        "architecture": "UnregisteredDecoderForCausalLM",
        "context_length": 1048576,
        "num_experts": 0,
        "provenance": "Synthetic context fixture.",
        "deployments": [
            {
                "system": "gb200",
                "backend": "vllm",
                "backend_version": "0.24.0",
                "tp": 2,
                "dp": 1,
                "moe_tp": 1,
                "moe_ep": 1,
                "gemm_quant_mode": "nvfp4",
                "moe_quant_mode": "nvfp4",
                "fmha_quant_mode": "fp8",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "fp8",
                "resources": {
                    "weights_bytes": 100,
                    "activations_bytes": 20,
                    "runtime_overhead_bytes": 30,
                    "comm_overhead_bytes": 50,
                    "kv_bytes_per_token": 10,
                    "cache_layout": "linear",
                    "max_num_tokens": 8192,
                    "max_batch_size": 256,
                    "provenance": "Declared per-rank arithmetic fixture.",
                },
            }
        ],
    }


def _request(*, with_profile: bool = True, context_length: int = 1048576) -> SupportRequest:
    return SupportRequest.model_validate(
        {
            "identity": _IDENTITY,
            "search": {"tensor_parallel": 2, "context_length": context_length},
            "fpm_profile": _profile() if with_profile else None,
        }
    )


def _extent_rows(tmp_path, request):
    """Return a writer for timing rows that match the selected deployment."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.fpm_profile import FPM_PROFILE_MATCH_COLUMNS

    deployment = request.profile_deployment()
    replayed = {name: getattr(deployment, name) for name in FPM_PROFILE_MATCH_COLUMNS}

    def write(phase, batch, new, kv, *, system="gb200", **identity):
        row = {
            **replayed,
            "model_config_sha256": "",
            "execution_profile": "full",
            "engram_residency": "none",
            "input_modality": "text",
            "dcp": None,
            "kv_seed_regime": None,
            "latency_ms": 1.0,
            **identity,
            "model_path": _IDENTITY["model"],
            "workload_kind": phase,
            "batch_size": batch,
            "total_prefill_tokens": new,
            "total_kv_read_tokens": kv,
        }
        path = tmp_path / f"systems/data/{system}/vllm/0.24.0/fpm_forward_perf.parquet"
        rows = pq.read_table(path).to_pylist() if path.exists() else []
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist([*rows, row]), path)

    return write


def test_validate_fpm_reports_the_measured_context_extent(tmp_path):
    from aisim.support.validation import _context_extent, _mark_extent

    request = _request()
    write = _extent_rows(tmp_path, request)
    write("prefill", 1, 4096, 1040384)
    write("prefill", 4, 8192, 2097152)
    write("decode", 1, 0, 262144)

    extent = _context_extent(request, tmp_path)
    notes = _mark_extent(request, extent)

    assert extent["prefill"] == {
        "max_request_context_tokens": 1044480,
        "max_total_kv_read_tokens": 2097152,
        "reaches_context": None,
    }
    assert extent["decode"] == {
        "max_request_context_tokens": 262144,
        "max_total_kv_read_tokens": 262144,
        "reaches_context": False,
    }
    assert notes == [
        "The prefill context threshold is unknown because the profile does not record the hash block size.",
        "decode rows reach a one-request context of 262144 tokens, short of the reviewed 1048576-token context. "
        "Longer one-request contexts cannot be interpolated.",
    ]


@pytest.mark.parametrize(("measured", "reaches_context"), [(128, False), (4094, False), (4095, True)])
def test_validate_fpm_compares_decode_extent_to_target_context(tmp_path, measured, reaches_context):
    from aisim.support.validation import _context_extent, _mark_extent

    request = _request(context_length=4096)
    assert request.scheduler_limits()["max_batched_tokens"] == 8192
    _extent_rows(tmp_path, request)("decode", 1, 0, measured)

    extent = _context_extent(request, tmp_path)
    notes = _mark_extent(request, extent)

    assert extent["decode"]["reaches_context"] is reaches_context
    assert any(note.startswith("decode rows") for note in notes) is not reaches_context


def test_validate_fpm_leaves_context_unknown_without_a_one_request_measurement(tmp_path):
    from aisim.support.validation import _context_extent, _mark_extent

    request = _request(context_length=4096)
    write = _extent_rows(tmp_path, request)
    write("prefill", 1, 15, 4080)
    write("decode", 2, 0, 512)

    extent = _context_extent(request, tmp_path)
    notes = _mark_extent(request, extent)

    assert extent["prefill"]["reaches_context"] is True
    assert extent["decode"] == {
        "max_request_context_tokens": None,
        "max_total_kv_read_tokens": 512,
        "reaches_context": None,
    }
    assert notes == ["No one-request context was measured for decode."]


@pytest.mark.parametrize(("new_tokens", "reaches_context"), [(15, False), (16, True)])
def test_validate_fpm_compares_prefill_extent_to_aligned_target(tmp_path, new_tokens, reaches_context):
    from aisim.support.validation import _context_extent, _mark_extent

    data = _request(context_length=4096).model_dump()
    resources = data["fpm_profile"]["deployments"][0]["resources"]
    for name in ("weights_bytes", "activations_bytes", "runtime_overhead_bytes", "comm_overhead_bytes"):
        resources.pop(name)
    resources["runtime_memory"] = {
        "kv_cache_bytes": 65536,
        "gpu_memory_utilization": 0.9,
        "max_model_len": 4096,
        "hash_block_size_tokens": 16,
        "provenance": "Synthetic runtime memory fixture.",
    }
    request = SupportRequest.model_validate(data)
    _extent_rows(tmp_path, request)("prefill", 1, new_tokens, 4064)

    extent = _context_extent(request, tmp_path)
    notes = _mark_extent(request, extent)

    assert extent["prefill"]["max_request_context_tokens"] == 4064 + new_tokens
    assert extent["prefill"]["reaches_context"] is reaches_context
    assert any(note.startswith("prefill rows") for note in notes) is not reaches_context


def test_validate_fpm_context_extent_counts_only_the_replayed_cell(tmp_path):
    from aisim.support.validation import _context_extent, _mark_extent

    request = _request()
    write = _extent_rows(tmp_path, request)
    write("decode", 1, 0, 262144)
    # Same model and 15 profile fields, but another cell that replay never selects: other precision, recorded DCP,
    # a non-legacy execution suffix, or another hardware directory.
    write("decode", 1, 0, 1048574, kv_cache_dtype="bfloat16")
    write("decode", 1, 0, 1048574, dcp=2)
    write("decode", 1, 0, 1048574, dcp=1)
    write("decode", 1, 0, 1048574, model_config_sha256="c" * 64)
    write("decode", 1, 0, 1048574, system="gb300")
    # A fabricated-KV row of the replayed cell: direct replay never reads it.
    write("decode", 1, 0, 1048574, kv_seed_regime="fake_fallback")
    write("prefill", 1, 4096, 1040384, kv_seed_regime="fake_fallback")
    write("prefill", 1, 4096, 131072, kv_seed_regime="real_kv")

    extent = _context_extent(request, tmp_path)
    _mark_extent(request, extent)

    assert extent["decode"]["max_request_context_tokens"] == 262144
    assert extent["decode"]["reaches_context"] is False
    assert extent["decode"]["max_total_kv_read_tokens"] == 262144
    assert extent["prefill"]["max_request_context_tokens"] == 135168
    assert extent["prefill"]["max_total_kv_read_tokens"] == 131072


def test_validate_fpm_context_extent_reads_legacy_rows_without_execution_columns(tmp_path):
    import pyarrow.parquet as pq

    from aisim.support.validation import _context_extent

    request = _request()
    write = _extent_rows(tmp_path, request)
    write("decode", 1, 0, 524288)
    path = tmp_path / "systems/data/gb200/vllm/0.24.0/fpm_forward_perf.parquet"
    legacy = ("model_config_sha256", "execution_profile", "engram_residency", "input_modality", "dcp", "kv_seed_regime")
    pq.write_table(pq.read_table(path).drop(list(legacy)), path)

    assert _context_extent(request, tmp_path)["decode"]["max_request_context_tokens"] == 524288


def test_validate_fpm_context_extent_is_unavailable_without_a_profile_deployment(tmp_path):
    from aisim.support.validation import _context_extent, _mark_extent

    request = _request(with_profile=False)

    extent = _context_extent(request, tmp_path)

    assert extent["unavailable"] == "no FPM profile deployment identifies the replayed cell"
    assert extent["decode"]["max_request_context_tokens"] is None
    assert _mark_extent(request, extent) == [
        "the context extent is unavailable: no FPM profile deployment identifies the replayed cell"
    ]


@pytest.mark.parametrize(
    ("problem", "reason"),
    [
        ("missing", "the published FPM timing table is missing"),
        ("missing_column", "the published FPM timing table has an invalid model_path column"),
        ("missing_latency", "the published FPM timing table has an invalid latency_ms column"),
        ("invalid_type", "the published FPM timing table has an invalid total_kv_read_tokens column"),
        ("null_coordinate", "the published FPM timing table has an invalid batch_size column"),
        ("invalid_phase", "the published FPM timing table has an invalid workload_kind column"),
    ],
)
def test_validate_fpm_marks_unusable_timing_tables_unavailable(tmp_path, problem, reason):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.support.validation import _context_extent, _mark_extent

    request = _request()
    write = _extent_rows(tmp_path, request)
    if problem != "missing":
        write("decode", 1, 0, 262144)
        path = tmp_path / "systems/data/gb200/vllm/0.24.0/fpm_forward_perf.parquet"
        table = pq.read_table(path)
        if problem == "missing_column":
            table = table.drop(["model_path"])
        elif problem == "missing_latency":
            table = table.drop(["latency_ms"])
        elif problem == "invalid_type":
            index = table.schema.get_field_index("total_kv_read_tokens")
            table = table.set_column(index, "total_kv_read_tokens", pa.array(["262144"]))
        elif problem == "null_coordinate":
            index = table.schema.get_field_index("batch_size")
            table = table.set_column(index, "batch_size", pa.array([None], type=pa.int64()))
        else:
            index = table.schema.get_field_index("workload_kind")
            table = table.set_column(index, "workload_kind", pa.array(["context_length"]))
        pq.write_table(table, path)

    extent = _context_extent(request, tmp_path)

    assert extent["decode"]["max_request_context_tokens"] is None
    assert _mark_extent(request, extent) == [f"the context extent is unavailable: {reason}"]


@pytest.mark.parametrize(
    ("latency_ms", "usable"),
    [(1.0, True), (0.0, False), (-1.0, False), (float("nan"), False), (float("inf"), False)],
)
def test_validate_fpm_requires_positive_finite_latency_for_context_extent(tmp_path, latency_ms, usable):
    from aisim.support.validation import _context_extent, _mark_extent

    request = _request(context_length=4096)
    _extent_rows(tmp_path, request)("decode", 1, 0, 4095, latency_ms=latency_ms)

    extent = _context_extent(request, tmp_path)
    notes = _mark_extent(request, extent)

    if usable:
        assert extent["decode"]["max_request_context_tokens"] == 4095
        assert extent["decode"]["reaches_context"] is True
    else:
        assert extent["decode"]["max_request_context_tokens"] is None
        assert notes == ["the context extent is unavailable: latency_ms must contain finite values greater than 0"]


@pytest.mark.parametrize(
    ("phase", "batch", "new", "kv"),
    [
        ("prefill", 1, 1048592, -16),
        ("decode", 0, 0, 1024),
        ("decode", 1, 1, 1024),
        ("prefill", 1, 0, 1024),
        ("prefill", 1, 512, 2**32),
    ],
)
def test_validate_fpm_rejects_invalid_timing_coordinates(tmp_path, phase, batch, new, kv):
    from aisim.support.validation import _context_extent, _mark_extent

    request = _request()
    write = _extent_rows(tmp_path, request)
    write("prefill", 1, 512, 262144)
    write(phase, batch, new, kv)

    extent = _context_extent(request, tmp_path)

    assert extent["prefill"]["max_request_context_tokens"] is None
    assert _mark_extent(request, extent) == [
        "the context extent is unavailable: the published FPM timing table has invalid workload coordinates"
    ]
