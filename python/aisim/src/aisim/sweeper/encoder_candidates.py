# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analytical encoder-pool (EPD) model: encode-worker candidates and the encode-stage overlay.

One model prices an encoder pool for the Sweeper (:mod:`aisim.sweeper.epd`). It
depends on the performance-model core only.
"""

from __future__ import annotations

import logging
import math

import pandas as pd

from aisim_core.sdk import common, config
from aisim_core.sdk.backends.base_backend import BaseBackend
from aisim_core.sdk.backends.factory import get_backend
from aisim_core.sdk.errors import InsufficientMemoryError, NoFeasibleConfigError
from aisim_core.sdk.models.vit_ops import EncoderOnlyModel, build_encoder_ops
from aisim_core.sdk.perf_database import PerfDatabase
from aisim_core.sdk.utils import get_model_config_from_model_path, get_vision_encoder_config_from_model_info

logger = logging.getLogger(__name__)

# Empirical rate-matching degradation of the encode pool: the same class of loss
# as prefill.
_RATE_MATCH_ENCODER_DEGRADATION = 0.9

# Default EPD encode-worker search space; batches are capped at SGLang's
# default (SGLANG_ENCODER_MAX_BATCH_SIZE = 8) — explicit candidates above
# the cap would claim throughput the reference deployment cannot form.
_DEFAULT_ENCODER_TP_LIST: list[int] = [1, 2, 4, 8]
_DEFAULT_ENCODER_BATCH_SCHEDULE: list[int] = [1, 2, 4, 8]
_MAX_ENCODER_BATCH = 8


def _get_encoder_worker_candidates(
    *,
    model_path: str,
    tp_list: list[int] | None,
    b_list: list[int] | None,
    runtime_config: config.RuntimeConfig,
    database: PerfDatabase,
    backend_name: str,
    latency_correction: float,
) -> list[dict]:
    """Enumerate (tp, batch) encode-worker candidates for EPD.

    An encode (E) worker runs only the vision encoder (ViT + projector),
    mirroring an encoder-only instance that loads no LLM weights (e.g.
    SGLang ``--encoder-only``), so only ViT-side rules constrain its tp.
    The ViT is weight-sharded over the worker's tp (encoder DP off, the
    engines' encoder-instance default); the DP layout's benefit is expressed
    by sweeping multiple small-tp workers instead.  A worker encodes one
    batch of ``b`` requests in ``encoder_latency`` ms (throughput
    ``b / encoder_latency``); batch points that do not improve throughput
    or exceed the encoder system's GPU memory are dropped.

    Returns row dicts with keys
    ``encoder_latency / seq/s / num_total_gpus / tp / bs / memory /
    power_w / power_coverage``.
    """
    backend = get_backend(backend_name)
    enc_cfg = _vision_encoder_config(model_path)
    if BaseBackend._visual_context_tokens_from_encoder_config(enc_cfg, runtime_config) <= 0:
        raise ValueError(
            "EPD (encoder disaggregation) requested but the workload has no image input; "
            "set image_height/image_width (or num_image_tokens) and num_images_per_request."
        )
    rows: list[dict] = []
    saw_oom = False
    # Same OOM gate as the P/D candidates (set_memory_and_check_oom), charging
    # the same framework overhead as _get_memory_usage (nccl_mem + other_mem).
    mem_capacity_gib = database.system_spec["gpu"]["mem_capacity"] / (1 << 30)
    misc_spec = database.system_spec["misc"]
    other_mem = misc_spec["other_mem"] * (1.0 + backend.OTHERS_OVERHEAD_FRAC)
    # The dominance filter below relies on ascending batch order.
    b_schedule = sorted(set(b_list or _DEFAULT_ENCODER_BATCH_SCHEDULE))
    if b_schedule[-1] > _MAX_ENCODER_BATCH:
        raise ValueError(
            f"encoder batch candidates {[b for b in b_schedule if b > _MAX_ENCODER_BATCH]} exceed "
            f"the supported maximum {_MAX_ENCODER_BATCH} (SGLang's SGLANG_ENCODER_MAX_BATCH_SIZE "
            "default); modeling a raised deployment cap needs an explicit knob."
        )
    for etp in sorted(set(tp_list or _DEFAULT_ENCODER_TP_LIST)):
        if min(etp, 8) not in misc_spec["nccl_mem"]:
            logger.warning(
                "EPD encoder: tp=%s skipped: no comm data for this world size on this system (supported: %s)",
                etp,
                sorted(misc_spec["nccl_mem"]),
            )
            continue
        overhead_gib = (misc_spec["nccl_mem"][min(etp, 8)] + other_mem) / (1 << 30)
        try:
            encoder_ops = build_encoder_ops(enc_cfg, etp, enable_encoder_dp=False)
        except ValueError as e:
            # ViT-side constraint: heads / FFN width not divisible by this tp.
            logger.debug("EPD encoder: tp=%s rejected: %s", etp, e)
            continue
        model = EncoderOnlyModel(
            encoder_ops=encoder_ops,
            encoder_config=enc_cfg,
            # The ModelConfig slice the encoder phase reads (DP off).
            config=config.ModelConfig(tp_size=etp, enable_encoder_dp=False),
        )
        best_seq_s = 0.0
        for b in b_schedule:
            latency, power_w, memory, power_coverage = backend.run_encoder_static(
                model, database, runtime_config, b, latency_correction_scale=latency_correction
            )
            if memory.get("total", 0.0) + overhead_gib >= mem_capacity_gib:
                # Memory grows with batch: larger batches also OOM.
                saw_oom = True
                break
            if not (latency > 0 and math.isfinite(latency)):
                raise ValueError(
                    f"EPD encoder: invalid batch latency ({latency}) at tp={etp} bs={b}; "
                    "the encoder perf data or latency correction is invalid."
                )
            seq_s = b * 1000.0 / latency
            if seq_s <= best_seq_s:
                continue
            best_seq_s = seq_s
            rows.append(
                {
                    "encoder_latency": round(latency, 3),
                    "seq/s": seq_s,
                    "num_total_gpus": etp,
                    "tp": etp,
                    "bs": b,
                    "memory": round(memory.get("total", 0.0), 3),
                    "power_w": power_w,
                    "power_coverage": power_coverage,
                }
            )
    if not rows:
        if saw_oom:
            raise InsufficientMemoryError(
                "EPD encoder: the encode worker does not fit in GPU memory for any (tp, batch)."
            )
        raise NoFeasibleConfigError(
            "EPD encoder: no encode-worker candidate for any encoder tp "
            "(tp must divide the ViT geometry and have comm data on this system; see warnings)."
        )
    return rows


def _vision_encoder_config(model_path: str) -> common.VisionEncoderConfig:
    model_info = get_model_config_from_model_path(model_path)
    enc_cfg = model_info.get("extra_params")
    if isinstance(enc_cfg, common.KimiK3Config):
        # K3 nests its generic ViT config alongside the language geometry.
        # Other nested families may need specialized encoder builders.
        enc_cfg = get_vision_encoder_config_from_model_info(model_info)
    if not isinstance(enc_cfg, common.VisionEncoderConfig):
        if get_vision_encoder_config_from_model_info(model_info) is not None:
            # A tower nested under another family's geometry (Llama 4 tiles, Qwen3.5)
            # needs its own encoder builder.
            raise ValueError(f"encoder pools price Qwen3-VL and Kimi K3 vision towers; {model_path!r} is not supported")
        # Not a VL model -> EPD cannot apply (config error, not a type bug).
        raise ValueError(f"EPD (encoder disaggregation) requested but model {model_path!r} has no vision encoder.")
    return enc_cfg


def _degraded_encoder_capacity(seq_s: float, degradation: float, e_num: int = 1) -> float:
    """Degraded encode-pool capacity.  Keeps the ((seq/s x deg) x workers)
    association order shared by the matchers and the overlay cap, so the
    capped value is bit-identical to the capacity the argmax used."""
    return seq_s * degradation * e_num


def _overlay_encoder_stage(
    disagg_dict: dict,
    encoder_worker: dict,
    encoder_num_worker: int,
    prefill_power: float | None = None,
    decode_power: float | None = None,
    ttft_scale: float = 1.0,
    encoder_degradation: float = _RATE_MATCH_ENCODER_DEGRADATION,
) -> dict:
    """Overlay the encode stage onto a rate-matched P/D or agg row (EPD).

    Encode -> prefill is sequential per request, so the encode batch latency
    adds to TTFT and request latency.  ``ttft_scale`` mirrors each baseline:
    disagg corrects the encode stage like its prefill ttft (x1.8), agg adds
    it raw (run_agg adds the inline encoder outside its queueing factor).
    When the degraded encode pool capacity is below the row throughput,
    ``seq/s`` is capped and the rate-derived columns rescale with it;
    ``power_w`` (and ``power_coverage``, when the row carries it) is
    re-weighted over the encode + prefill + decode timeline. A withheld
    (omitted/``None``/NaN) prefill or decode power keeps ``power_w`` ``None``.
    Rows without a coverage channel also withhold watts when encoder
    coverage is below 1.0 or unavailable.
    """
    row = dict(disagg_dict)
    encoder_latency = encoder_worker["encoder_latency"]
    encoder_ttft_share = encoder_latency * ttft_scale
    prefill_ttft = row["ttft"]
    decode_time = row["tpot"] * max(row["osl"] - 1, 0)
    total_time = encoder_ttft_share + prefill_ttft + decode_time
    lm_power_withheld = pd.isna(prefill_power) or pd.isna(decode_power)
    if total_time > 0:
        row["power_w"] = (
            None
            if lm_power_withheld
            else (
                encoder_worker.get("power_w", 0.0) * encoder_ttft_share
                + prefill_power * prefill_ttft
                + decode_power * decode_time
            )
            / total_time
        )
        if "power_coverage" in row:
            row["power_coverage"] = (
                encoder_worker.get("power_coverage", 0.0) * encoder_ttft_share
                + row["power_coverage"] * (prefill_ttft + decode_time)
            ) / total_time
        elif not lm_power_withheld and not encoder_worker.get("power_coverage", 0.0) >= 1.0:
            # A row without a coverage channel cannot express a partially
            # covered encoder, so anything short of full encoder energy data
            # withholds the blended power instead of understating it.
            row["power_w"] = None
    row["encoder_latency"] = encoder_latency
    row["ttft"] = prefill_ttft + encoder_ttft_share
    row["request_latency"] = row["request_latency"] + encoder_ttft_share
    encoder_capacity = _degraded_encoder_capacity(encoder_worker["seq/s"], encoder_degradation, encoder_num_worker)
    if 0 < encoder_capacity < row["seq/s"]:
        row["tokens/s"] = row["tokens/s"] * (encoder_capacity / row["seq/s"])
        row["seq/s"] = encoder_capacity
        row["request_rate"] = encoder_capacity
    num_total_gpus = row["num_total_gpus"] + encoder_worker["num_total_gpus"] * encoder_num_worker
    row["seq/s/gpu"] = row["seq/s"] / num_total_gpus
    row["tokens/s/gpu"] = row["tokens/s"] / num_total_gpus
    row["num_total_gpus"] = num_total_gpus
    row["(e)workers"] = encoder_num_worker
    row["(e)tp"] = encoder_worker["tp"]
    row["(e)pp"] = 1
    row["(e)bs"] = encoder_worker["bs"]
    row["(e)parallel"] = f"tp{encoder_worker['tp']}"
    row["(e)memory"] = encoder_worker["memory"]
    return row
