# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EPD single-point evaluation against a real packaged perf database.

Synthetic databases route the engine step to the Python path, so only a
real database exercises the default compiled-engine path where the encode
worker's ``EncoderOnlyModel`` must satisfy the full-engine spec contract.

An EPD point is made of language-only workers plus one encode worker. The
aggregated point joins the encode stage through the Sweeper's overlay; the
disaggregated point is checked worker by worker.
"""

import json

import pytest

from aisim.sweeper.encoder_candidates import _get_encoder_worker_candidates, _overlay_encoder_stage
from aisim_core.sdk import common, config, perf_database
from aisim_core.sdk.backends.base_backend import BaseBackend
from aisim_core.sdk.backends.factory import get_backend
from aisim_core.sdk.models import get_model

pytestmark = pytest.mark.unit

_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
_SYSTEM = "h200_sxm"
_BACKEND = "sglang"
_WORKLOAD = dict(
    isl=2048,
    osl=256,
    image_height=768,
    image_width=768,
    num_images_per_request=2,
)

_KIMI = dict(
    model_path="moonshotai/Kimi-K3",
    system="b200_sxm",
    backend="trtllm",
    database_mode="SOL",
    tp=16,
    moe_tp=16,
    moe_quant_mode=common.MoEQuantMode.w4a16_mxfp4,
)

# Latency corrections of a disaggregated single point: prefill, then decode.
_PREFILL_LATENCY_CORRECTION = 1.1
_DECODE_LATENCY_CORRECTION = 1.08


def _database(system, backend, database_mode):
    version = perf_database.get_latest_database_version(system=system, backend=backend)
    return perf_database.get_database_view(
        system,
        backend,
        version,
        allow_missing_data=database_mode not in (None, "SILICON"),
        database_mode=database_mode,
    )


def _language_worker(model_path, system, backend, database, *, tp, moe_tp, moe_quant_mode):
    """One language worker of an EPD point: the vision tower is hosted by the encode worker.

    EPD also turns the colocated encoder data parallelism off, so a worker that still hosted the tower
    would have to shard it over its own tensor parallelism.
    """
    model_config = config.ModelConfig(
        tp_size=tp,
        moe_tp_size=moe_tp,
        moe_ep_size=1,
        gemm_quant_mode=common.GEMMQuantMode.bfloat16,
        moe_quant_mode=moe_quant_mode,
        kvcache_quant_mode=common.KVCacheQuantMode.bfloat16,
        fmha_quant_mode=common.FMHAQuantMode.bfloat16,
        system=system,
        num_gpus_per_node=8,
        language_only=True,
        enable_encoder_dp=False,
        _gemm_quant_mode_is_explicit=False,
    )
    return get_model(model_path, model_config, backend, database=database)


def _encode_worker(model_path, backend, database, runtime_config, *, tp, batch_size):
    (worker,) = _get_encoder_worker_candidates(
        model_path=model_path,
        tp_list=[tp],
        b_list=[batch_size],
        runtime_config=runtime_config,
        database=database,
        backend_name=backend,
        latency_correction=1.0,
    )
    return worker


def _agg_epd_row(
    workload,
    *,
    model_path=_MODEL,
    system=_SYSTEM,
    backend=_BACKEND,
    database_mode=None,
    tp=1,
    moe_tp=1,
    moe_quant_mode=common.MoEQuantMode.bfloat16,
    encoder_tp=1,
    engine_step_backend=None,
):
    """One aggregated EPD point: a language-only worker with one encode worker overlaid on it."""
    database = _database(system, backend, database_mode)
    runtime_config = config.RuntimeConfig(batch_size=1, engine_step_backend=engine_step_backend, **workload)
    model = _language_worker(model_path, system, backend, database, tp=tp, moe_tp=moe_tp, moe_quant_mode=moe_quant_mode)
    summary = get_backend(backend, system, system_spec=database.system_spec).run_agg(
        model,
        database,
        runtime_config,
        ctx_tokens=BaseBackend.effective_prefill_isl(model_path, runtime_config),
    )
    assert not summary.check_oom()
    row = summary.get_result_dict()
    row["power_coverage"] = summary.get_power_data_coverage()
    row["(a)workers"] = 1
    encoder = _encode_worker(model_path, backend, database, runtime_config, tp=encoder_tp, batch_size=1)
    # One aggregated worker serves both language phases, so its watts weigh both of them.
    return _overlay_encoder_stage(row, encoder, 1, prefill_power=row.get("power_w"), decode_power=row.get("power_w"))


def _disagg_epd_workers(
    workload,
    *,
    model_path=_MODEL,
    system=_SYSTEM,
    backend=_BACKEND,
    database_mode=None,
    tp=1,
    moe_tp=1,
    moe_quant_mode=common.MoEQuantMode.bfloat16,
    decode_batch_size,
    encoder_tp=1,
    encoder_batch_size=1,
    engine_step_backend=None,
):
    """The prefill, decode and encode worker rows of one disaggregated EPD point."""
    database = _database(system, backend, database_mode)
    engine = get_backend(backend)
    rows = []
    for mode, batch_size, latency_correction in (
        ("static_ctx", 1, _PREFILL_LATENCY_CORRECTION),
        ("static_gen", decode_batch_size, _DECODE_LATENCY_CORRECTION),
    ):
        runtime_config = config.RuntimeConfig(
            batch_size=batch_size, engine_step_backend=engine_step_backend, **workload
        )
        model = _language_worker(
            model_path, system, backend, database, tp=tp, moe_tp=moe_tp, moe_quant_mode=moe_quant_mode
        )
        summary = engine.run_static(model, database, runtime_config, mode, latency_correction_scale=latency_correction)
        assert not summary.check_oom()
        assert not summary.check_kv_cache_oom()
        rows.append(summary.get_summary_df().iloc[0].to_dict())
    encoder = _encode_worker(
        model_path, backend, database, runtime_config, tp=encoder_tp, batch_size=encoder_batch_size
    )
    return rows[0], rows[1], encoder


def test_encoder_only_model_satisfies_engine_spec_contract():
    from aisim_core.sdk.engine import build_engine_spec_json
    from aisim_core.sdk.models.vit_ops import EncoderOnlyModel

    model = EncoderOnlyModel(
        encoder_ops=[],
        encoder_config=None,
        config=config.ModelConfig(tp_size=2, enable_encoder_dp=False),
    )
    spec = json.loads(
        build_engine_spec_json(
            model,
            model_path="epd-encoder-only",
            system=_SYSTEM,
            backend=_BACKEND,
            backend_version=None,
            kv_block_size=None,
            systems_path=None,
            nextn=0,
        )
    )
    assert spec["context_ops"] == []
    assert spec["generation_ops"] == []


@pytest.mark.parametrize("engine_step_backend", [None, "rust"])
def test_agg_epd_point_real_database(engine_step_backend):
    row = _agg_epd_row(_WORKLOAD, engine_step_backend=engine_step_backend)
    assert row["(e)workers"] == 1
    assert row["encoder_latency"] > 0
    assert row["ttft"] > row["encoder_latency"]


def test_agg_epd_point_with_nested_kimi_k3_vision_config():
    row = _agg_epd_row(
        dict(isl=128, osl=2, image_height=224, image_width=224, num_images_per_request=1),
        **_KIMI,
        engine_step_backend="rust",
    )

    assert (row["(e)workers"], row["(a)workers"]) == (1, 1)
    assert (row["(e)tp"], row["(e)bs"]) == (1, 1)
    assert row["num_total_gpus"] == 17
    assert row["encoder_latency"] > 0
    assert row["ttft"] > row["encoder_latency"]
    assert row["encoder_memory"] == 0  # The language worker no longer hosts the encoder.


@pytest.mark.parametrize("engine_step_backend", [None, "rust"])
def test_disagg_epd_workers_real_database(engine_step_backend):
    prefill, _decode, encoder = _disagg_epd_workers(
        _WORKLOAD, decode_batch_size=8, engine_step_backend=engine_step_backend
    )
    assert encoder["encoder_latency"] > 0
    # The encode stage runs before prefill, so the point's TTFT exceeds the encode latency by this much.
    assert prefill["ttft"] > 0


@pytest.mark.parametrize("video", [False, True])
def test_disagg_epd_kimi_k3_keeps_vision_off_language_workers(video):
    visual_fields = (
        dict(num_images_per_request=0, num_videos_per_request=1, video_frames=4, video_height=224, video_width=224)
        if video
        else dict(image_height=224, image_width=224, num_images_per_request=1)
    )
    # The language model supports TP16; the 12-head vision tower does not.
    # Both language workers must omit that separately hosted tower.
    prefill, decode, encoder = _disagg_epd_workers(
        dict(isl=128, osl=2, **visual_fields),
        **_KIMI,
        decode_batch_size=2,
        encoder_tp=4,
        encoder_batch_size=2,
        engine_step_backend="rust",
    )

    assert (encoder["tp"], prefill["tp"], decode["tp"]) == (4, 16, 16)
    assert encoder["bs"] == 2
    assert encoder["num_total_gpus"] + prefill["num_total_gpus"] + decode["num_total_gpus"] == 36
    assert encoder["encoder_latency"] > 0
    assert prefill["ttft"] > 0
    assert decode["tpot"] > 0
    assert min(prefill["seq/s"], decode["seq/s"], encoder["seq/s"]) > 0
    assert encoder["memory"] > 0
