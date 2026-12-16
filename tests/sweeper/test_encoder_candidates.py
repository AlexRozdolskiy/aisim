# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Encode-worker candidates and the encode-stage overlay of the analytical encoder-pool model."""

from unittest.mock import MagicMock

import pytest

from aisim.sweeper import encoder_candidates
from aisim_core.sdk import common, config
from aisim_core.sdk.errors import NoFeasibleConfigError
from aisim_core.sdk.perf_database import get_database_view

pytestmark = pytest.mark.unit


def _tiny_vision_config() -> common.VisionEncoderConfig:
    return common.VisionEncoderConfig(
        depth=2,
        hidden_size=64,
        num_heads=4,
        intermediate_size=128,
        patch_size=16,
        temporal_patch_size=1,
        spatial_merge_size=2,
        out_hidden_size=64,
        projector_dims=((64, 64),),
        projector_n_instances=1,
        partial_rotary_factor=0.0,
    )


def test_encoder_worker_candidates_gated_by_gpu_memory(monkeypatch):
    """_get_encoder_worker_candidates drops (tp, batch) points that exceed the
    encoder system's GPU memory."""
    enc_cfg = _tiny_vision_config()
    monkeypatch.setattr(encoder_candidates, "get_model_config_from_model_path", lambda _path: {"extra_params": enc_cfg})
    backend = MagicMock()
    backend.OTHERS_OVERHEAD_FRAC = 0.0
    memory_by_batch = {1: 10.0, 2: 15.0, 4: 25.0}
    backend.run_encoder_static.side_effect = lambda model, database, rc, b, latency_correction_scale=1.0: (
        50.0,
        100.0,
        {"total": memory_by_batch[b]},
        1.0,
    )
    monkeypatch.setattr(encoder_candidates, "get_backend", lambda _name, *_, **_kw: backend)

    database = MagicMock()
    database.system_spec = {
        "gpu": {"mem_capacity": 20 * (1 << 30)},
        "misc": {"nccl_mem": {1: 0}, "other_mem": 5 * (1 << 30)},
    }
    rows = encoder_candidates._get_encoder_worker_candidates(
        model_path="m",
        tp_list=[1],
        b_list=None,
        runtime_config=config.RuntimeConfig(
            isl=1000, osl=100, ttft=200.0, tpot=10.0, image_height=256, image_width=256, num_images_per_request=1
        ),
        database=database,
        backend_name="sglang",
        latency_correction=1.0,
    )
    # The gate charges the framework overhead too: batch 2 (15 + 5 other_mem
    # >= 20 GiB) stops the schedule; only batch 1 survives.
    assert [r["bs"] for r in rows] == [1]


@pytest.mark.parametrize("model_path", ["moonshotai/Kimi-K3", "Qwen/Qwen3-VL-8B-Instruct"])
def test_encoder_worker_candidates_with_real_vision_config(model_path):
    database = get_database_view("b200_sxm", "trtllm", "current", database_mode="SOL", allow_missing_data=True)
    rows = encoder_candidates._get_encoder_worker_candidates(
        model_path=model_path,
        tp_list=[1, 2, 4],
        b_list=[1],
        runtime_config=config.RuntimeConfig(
            batch_size=1, isl=128, osl=2, image_height=224, image_width=224, engine_step_backend="rust"
        ),
        database=database,
        backend_name="trtllm",
        latency_correction=1.0,
    )

    assert [row["tp"] for row in rows] == [1, 2, 4]
    for row in rows:
        assert row["num_total_gpus"] == row["tp"]
        assert row["bs"] == 1
        assert row["encoder_latency"] > 0
        assert row["seq/s"] > 0
        assert 0 < row["memory"] < database.system_spec["gpu"]["mem_capacity"] / (1 << 30)


def test_encoder_worker_candidates_keep_llama4_specialized_tower_unsupported():
    database = get_database_view("b200_sxm", "trtllm", "current", database_mode="SOL", allow_missing_data=True)
    with pytest.raises(ValueError, match="encoder pools price Qwen3-VL and Kimi K3 vision towers"):
        encoder_candidates._get_encoder_worker_candidates(
            model_path="meta-llama/Llama-4-Scout-17B-16E-Instruct",
            tp_list=[1],
            b_list=[1],
            runtime_config=config.RuntimeConfig(
                batch_size=1, isl=128, osl=2, image_height=224, image_width=224, engine_step_backend="rust"
            ),
            database=database,
            backend_name="trtllm",
            latency_correction=1.0,
        )


def _encoder_candidates_env(monkeypatch, *, latency: float = 50.0):
    """Fixture env for _get_encoder_worker_candidates: real encoder ops,
    mocked perf query, nccl_mem table with keys {1, 2} only."""
    enc_cfg = _tiny_vision_config()
    monkeypatch.setattr(encoder_candidates, "get_model_config_from_model_path", lambda _path: {"extra_params": enc_cfg})
    backend = MagicMock()
    backend.OTHERS_OVERHEAD_FRAC = 0.0
    backend.run_encoder_static.side_effect = lambda model, database, rc, b, latency_correction_scale=1.0: (
        latency,
        100.0,
        {"total": 1.0},
        1.0,
    )
    monkeypatch.setattr(encoder_candidates, "get_backend", lambda _name, *_, **_kw: backend)
    database = MagicMock()
    database.system_spec = {
        "gpu": {"mem_capacity": 20 * (1 << 30)},
        "misc": {"nccl_mem": {1: 0, 2: 0}, "other_mem": 0},
    }
    return database


_ENC_RC = config.RuntimeConfig(
    isl=1000, osl=100, ttft=200.0, tpot=10.0, image_height=256, image_width=256, num_images_per_request=1
)


def test_encoder_tp_without_comm_data_is_skipped_not_crashed(monkeypatch):
    """tp values absent from the system's nccl_mem table are skipped with a
    warning instead of raising a raw KeyError; all-skipped fails loud."""
    database = _encoder_candidates_env(monkeypatch)
    rows = encoder_candidates._get_encoder_worker_candidates(
        model_path="m",
        tp_list=[2, 3],
        b_list=[1],
        runtime_config=_ENC_RC,
        database=database,
        backend_name="sglang",
        latency_correction=1.0,
    )
    assert [r["tp"] for r in rows] == [2]
    with pytest.raises(NoFeasibleConfigError):
        encoder_candidates._get_encoder_worker_candidates(
            model_path="m",
            tp_list=[3],
            b_list=[1],
            runtime_config=_ENC_RC,
            database=database,
            backend_name="sglang",
            latency_correction=1.0,
        )


def test_encoder_zero_latency_fails_loud(monkeypatch):
    """A non-positive batch latency (corrupt perf data or zero correction)
    raises instead of ZeroDivisionError / silently skewing the search."""
    database = _encoder_candidates_env(monkeypatch, latency=0.0)
    with pytest.raises(ValueError, match="invalid batch latency"):
        encoder_candidates._get_encoder_worker_candidates(
            model_path="m",
            tp_list=[1],
            b_list=[1],
            runtime_config=_ENC_RC,
            database=database,
            backend_name="sglang",
            latency_correction=1.0,
        )


def test_encoder_batch_candidates_capped_at_sglang_max(monkeypatch):
    """The batch cap (8) holds for explicit candidates at the helper."""
    database = _encoder_candidates_env(monkeypatch)
    rows = encoder_candidates._get_encoder_worker_candidates(
        model_path="m",
        tp_list=[1],
        b_list=[1, 8],
        runtime_config=_ENC_RC,
        database=database,
        backend_name="sglang",
        latency_correction=1.0,
    )
    assert max(r["bs"] for r in rows) == 8
    with pytest.raises(ValueError, match="exceed the supported maximum"):
        encoder_candidates._get_encoder_worker_candidates(
            model_path="m",
            tp_list=[1],
            b_list=[9, 16],
            runtime_config=_ENC_RC,
            database=database,
            backend_name="sglang",
            latency_correction=1.0,
        )


def test_overlay_encoder_stage_degradation_knob_and_coverage_blend():
    """The overlay honors a custom encoder degradation and re-weights
    power_coverage with the same time weights as power_w; rows without a
    coverage key must not gain one, and withhold watts for partial encoder data."""
    overlay = encoder_candidates._overlay_encoder_stage
    row = {
        "ttft": 100.0,
        "tpot": 10.0,
        "osl": 11,
        "request_latency": 200.0,
        "seq/s": 10.0,
        "tokens/s": 1000.0,
        "request_rate": 10.0,
        "num_total_gpus": 4,
        "power_w": 0.0,
        "power_coverage": 1.0,
    }
    enc = {
        "encoder_latency": 50.0,
        "seq/s": 8.0,
        "num_total_gpus": 1,
        "tp": 1,
        "bs": 2,
        "memory": 1.0,
        "power_w": 0.0,
        "power_coverage": 0.0,
    }
    powers = {"prefill_power": 100.0, "decode_power": 200.0}
    out = overlay(row, enc, 1, encoder_degradation=0.5, **powers)
    assert out["seq/s"] == pytest.approx(4.0)  # 8.0 x 0.5 x 1 caps the row's 10.0
    # decode_time = 10 x (11 - 1); coverage = (0 x 50 + 1.0 x 200) / 250.
    assert out["power_coverage"] == pytest.approx(0.8)
    # Rows without a coverage channel: anything short of full encoder
    # energy data withholds the blended power instead of understating it.
    bare = {k: v for k, v in row.items() if k != "power_coverage"}
    for partial in (0.99, float("nan")):
        withheld = overlay(bare, dict(enc, power_coverage=partial), 1, **powers)
        assert "power_coverage" not in withheld
        assert withheld["power_w"] is None
    covered = overlay(bare, dict(enc, power_coverage=1.0), 1, **powers)
    assert covered["power_w"] > 0.0
    # A withheld or omitted prefill or decode watt value stays withheld, with or
    # without a coverage channel, instead of being zero-filled or diluted.
    for source in (row, bare):
        reference = overlay(source, dict(enc, power_coverage=1.0), 1, **powers)
        for missing_role in ("prefill_power", "decode_power", "both"):
            for missing_value in ("absent", None, float("nan")):
                partial_powers = dict(powers)
                for role in powers:
                    if missing_role in (role, "both"):
                        if missing_value == "absent":
                            del partial_powers[role]
                        else:
                            partial_powers[role] = missing_value
                withheld = overlay(source, dict(enc, power_coverage=1.0), 1, **partial_powers)
                assert withheld["power_w"] is None
                assert {k: v for k, v in withheld.items() if k != "power_w"} == {
                    k: v for k, v in reference.items() if k != "power_w"
                }
    zero = overlay(bare, dict(enc, power_coverage=1.0), 1, prefill_power=0.0, decode_power=0.0)
    assert zero["power_w"] == 0.0
