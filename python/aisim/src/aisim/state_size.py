# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve CLI state-cache policy around the shared memory estimation API."""

from typing import Any

from aisim_core.sdk.hf_model_files import HuggingFaceDownloadError
from aisim_core.sdk.utils import _load_model_config_from_model_path

from .capacity import estimate_state_cache
from .config.engine import (
    _PD_CONNECTOR_ERROR,
    EnginePredictionConfig,
    StateCacheConfig,
    WorkerPredictionConfig,
    _require_block_drop_off,
    _validate_hybrid_host_offload,
    recorded_state_pool,
    sizes_pool_from_gpu_memory,
)

# Checkpoint architectures whose request state the automatic estimate sizes for a worker that configures no
# state cache.
DEFAULT_STATE_ESTIMATE_ARCHITECTURES = frozenset({"KimiK3ForConditionalGeneration"})
# Checkpoint architectures that native Replay refuses without state geometry. Keep this set equal to
# ``architecture_requires_state_cache`` in crates/core/src/python.rs.
STATE_CACHE_ARCHITECTURES = frozenset(
    {"KimiK31ForConditionalGeneration", "KimiK3ForConditionalGeneration", "KimiLinearForCausalLM"}
)


def checkpoint_architecture(model: str) -> str | None:
    """The first architecture a checkpoint declares, or ``None`` when it declares none or cannot be read."""
    try:
        raw = _load_model_config_from_model_path(model, include_processor=False)
    except (OSError, ValueError, KeyError, HuggingFaceDownloadError):
        return None
    architectures = raw.get("architectures")
    if isinstance(architectures, list) and architectures and isinstance(architectures[0], str):
        return architectures[0]
    return None


def estimates_request_state(model: str, backend: str) -> bool:
    """Whether a worker of ``model`` that configures no state cache gets the automatic state estimate."""
    return backend == "vllm" and checkpoint_architecture(model) in DEFAULT_STATE_ESTIMATE_ARCHITECTURES


def request_state_capacity_tokens(pool_bytes: int, state: dict[str, Any], *, copies: int = 1) -> int:
    """Tokens one request can cache per rank beside ``copies`` of its own state in a pool of ``pool_bytes``.

    vLLM takes the request state from the shared block pool as a request runs, so what a request needs is its
    own state plus its tokens, not a state for every scheduler slot.
    """
    block_size, bytes_per_token = state["block_size"], state["kv_bytes_per_token"]
    state_blocks = StateCacheConfig(bytes_per_request=state["bytes_per_request"]).state_blocks(
        block_size, bytes_per_token
    )
    return max(0, pool_bytes // (block_size * bytes_per_token) - state_blocks * copies) * block_size


def resolve_state_size(
    engine: EnginePredictionConfig,
    worker: WorkerPredictionConfig,
    role: str,
    *,
    kvcache_quant_mode: str | None,
) -> dict[str, Any]:
    """Resolve state geometry with the role's authored or snapshot-restored KV dtype."""
    cache = worker.kv_cache
    sizing = cache.state_cache
    if sizing is None:
        return {"source": "disabled", "bytes_per_request": None}
    if sizing.bytes_per_request is not None:
        result = {
            "source": "overridden",
            "bytes_per_request": sizing.bytes_per_request,
            "block_size": cache.block_size,
            "kv_bytes_per_token": cache.bytes_per_token,
        }
        if sizing.sliding_window_lookahead_tokens is not None:
            # A resolved DeepSeek V4 state keeps the window it was resolved with.
            result["sliding_window_lookahead_tokens"] = sizing.sliding_window_lookahead_tokens
    else:
        if sizing.sliding_window_lookahead_tokens is not None:
            raise ValueError("state_cache.sliding_window_lookahead_tokens requires bytes_per_request")
        result = estimate_state_cache(
            engine.model,
            backend=engine.backend,
            tp_size=worker.parallelism.tensor,
            pp_size=worker.parallelism.pipeline,
            block_size=cache.block_size,
            kv_bytes_per_token=None if cache.bytes_per_token == "auto" else cache.bytes_per_token,
            kvcache_quant_mode=kvcache_quant_mode,
            mamba_cache_dtype=sizing.mamba_cache_dtype,
            indexer_cache_dtype=sizing.indexer_cache_dtype,
            num_speculative_tokens=engine.speculation.num_speculative_tokens if engine.speculation else engine.nextn,
            # Decode CP divides the automatic token rate; an authored bytes_per_token is already per rank.
            dcp_size=worker.parallelism.decode_context or 1,
        )
    if sizing.retention_interval is not None:
        if "sliding_window_lookahead_tokens" not in result:
            raise ValueError("state_cache.retention_interval requires inferred DeepSeek V4 geometry")
        if sizing.retention_interval % result["block_size"]:
            raise ValueError("state_cache.retention_interval must be a multiple of the resolved block_size")
    if "sliding_window_lookahead_tokens" in result and cache.prefix_match_unit is not None:
        raise ValueError("DeepSeek V4 state resumes at block boundaries; leave prefix_match_unit unset")
    block_size = result["block_size"]
    bytes_per_token = result["kv_bytes_per_token"]
    if cache.prefix_match_unit is not None and block_size % cache.prefix_match_unit:
        raise ValueError("prefix_match_unit must be a positive divisor of resolved block_size")
    if sizing.prefill_checkpoint and cache.prefix_match_unit != block_size:
        raise ValueError("state_cache.prefill_checkpoint requires prefix_match_unit equal to block_size")
    if cache.host_offload is not None:
        # The state's family is known here, also for an inferred geometry.
        window = "sliding_window_lookahead_tokens" in result
        _validate_hybrid_host_offload(
            cache.host_offload.connector,
            cache.prefix_match_unit,
            block_size,
            window=window,
            kvcr=cache.kvcr is not None,
        )
        if engine.speculation is not None and not window:
            _require_block_drop_off(engine.speculation)
        if not window and role != "aggregated" and cache.host_offload.connector != "offloading_v0_24":
            raise ValueError(_PD_CONNECTOR_ERROR)
    size = StateCacheConfig(bytes_per_request=result["bytes_per_request"])
    blocks = size.state_blocks(block_size, bytes_per_token)
    block_bytes = block_size * bytes_per_token
    if sizes_pool_from_gpu_memory(engine, worker):
        # The compiler sizes this pool, and checks that it fits, once the worker's timing identity is known.
        return {
            **result,
            "state_blocks": blocks,
            "allocated_bytes_per_request": blocks * block_bytes,
            "capacity_source": "gpu_memory_estimate",
        }
    if cache.capacity.type != "fixed":
        capacity = runtime_memory_blocks(engine, worker, role, block_bytes)
    elif (capacity := cache.capacity.blocks) is None:
        capacity = cache.capacity.bytes // block_bytes
    if not 0 < capacity <= (1 << 64) - 1:
        raise ValueError("fixed KV capacity must fit at least one block within u64")
    if capacity < blocks + 1:
        raise ValueError("state_cache capacity must fit one token block and one request state")
    return {**result, "state_blocks": blocks, "allocated_bytes_per_request": blocks * block_bytes}


def runtime_memory_blocks(
    engine: EnginePredictionConfig, worker: WorkerPredictionConfig, role: str, block_bytes: int
) -> int:
    """Whole blocks of the cache pool the FPM profile recorded for this worker (``resources.runtime_memory``)."""
    return recorded_state_pool(engine, worker, role).kv_cache_bytes // block_bytes
