# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 on vLLM: recipe flags of one InferenceX operating point to replay controls.

The InferenceX adapter calls ``map_dsv41_vllm_point`` for a ``dsv41`` record. InferenceX records
hold topology and metrics only, so the launch flags are an explicit input
(``InferenceXSource.recipe``, or a JSON/YAML file through ``load_dsv41_recipe``): per-point values
keyed by ``c<concurrency>``, and the ``speculative_config`` the deployment launched with. Only flags that change
serving behavior in the replay model are mapped; anything else is left to the recipe.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# The golden acceptance length counts the bonus token (vLLM v0.33.0 4ba787ec,
# config/speculative.py: synthetic_acceptance_length is in [1, num_speculative_tokens + 1] and
# _acceptance_length_to_rates uses drafts = length - 1). AISim's expected accepted tokens
# excludes it, so the replay input is the length minus one.
DSPARK_DEFAULT_DRAFT_LAYERS = 3


def load_dsv41_recipe(path: str | Path) -> dict[str, Any]:
    """Read the explicit launch recipe from a JSON or YAML file."""
    text = Path(path).read_text()
    if Path(path).suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("recipe file must hold a mapping")
    return data


def effective_max_active_seqs(
    configured: int | None,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    num_speculative_tokens: int,
    *,
    sample_from_anchor: bool = True,
) -> int | None:
    """The ``max_num_active_seqs`` vLLM runs with under DSpark, or None if it is unbounded.

    vLLM clamps it so the draft pass fits the token budget: with
    ``max_draft_seqs = max_num_batched_tokens // num_lookahead_tokens``, a larger
    ``max_num_active_seqs or max_num_seqs`` is replaced by ``max_draft_seqs``
    (v0.33.0 vllm/config/vllm.py:2379-2397; a2bcb565 vllm/config/vllm.py:2511-2538 through
    ``DFlashSpeculatorConfig.max_num_draft_seqs``). ``num_lookahead_tokens`` is
    ``num_speculative_tokens`` for DSpark's default anchor sampling and one more for the fill-in
    layout (v0.33.0 vllm/config/vllm.py:626-648; a2bcb565 dspark/config.py:120-127).
    """
    lookahead = num_speculative_tokens + (0 if sample_from_anchor else 1)
    draft_limit = max_num_batched_tokens // lookahead
    if draft_limit < (configured or max_num_seqs):
        return draft_limit
    return configured


def map_dsv41_vllm_point(recipe: Mapping[str, Any], concurrency: int, model_path: str) -> dict[str, Any]:
    """Replay controls for one point; raises ValueError on a missing or inconsistent flag."""
    flags = (recipe.get("per_point") or {}).get(f"c{concurrency}")
    if flags is None:
        raise ValueError(f"recipe has no per-point flags for concurrency {concurrency}")
    try:
        max_num_seqs = int(flags["max-num-seqs"])
        max_num_batched_tokens = int(flags["max-num-batched-tokens"])
    except KeyError as error:
        raise ValueError(f"recipe point c{concurrency} lacks {error.args[0]}") from None
    controls: dict[str, Any] = {
        "scheduler": {"max_sequences": max_num_seqs, "max_batched_tokens": max_num_batched_tokens}
    }
    speculative = recipe.get("speculative_config")
    active = flags.get("max-num-active-seqs")
    interval = flags.get("prefill-schedule-interval")
    if speculative:
        if speculative.get("method") != "dspark":
            raise ValueError(f"unsupported speculative method {speculative.get('method')!r} for DeepSeek-V4.1")
        k = int(speculative["num_speculative_tokens"])
        if speculative.get("rejection_sample_method") != "synthetic":
            raise ValueError("DeepSeek-V4.1 replay needs the synthetic rejection sampler's acceptance length")
        length = float(speculative["synthetic_acceptance_length"])
        if not 1.0 <= length <= k + 1:
            raise ValueError(f"synthetic_acceptance_length {length} must be within [1, {k + 1}]")
        active = effective_max_active_seqs(active, max_num_seqs, max_num_batched_tokens, k)
        controls["speculation"] = {
            "kind": "dspark",
            "draft_model_path": model_path,  # the V4.1 checkpoint carries the draft config
            "params": {"num_draft_tokens": k, "num_draft_layers": DSPARK_DEFAULT_DRAFT_LAYERS},
            "expected_accepted_tokens": round(length - 1.0, 12),
        }
    if active is not None:
        if active > max_num_seqs:
            raise ValueError("max-num-active-seqs cannot exceed max-num-seqs")
        controls["scheduler"]["max_active_sequences"] = active
    if interval is not None and int(interval) > 1:
        controls["scheduler"]["prefill_schedule_interval"] = int(interval)
        controls["scheduler"]["local_prefill_cadence"] = True
    engram = recipe.get("engram_config") or {}
    controls["engram_cpu_offload"] = bool(engram.get("cpu_offload", True))  # vLLM EngramConfig default
    block_size = recipe.get("kv_block_size")
    if block_size is not None:
        controls["kv_cache"] = {"block_size": int(block_size)}
    return controls
