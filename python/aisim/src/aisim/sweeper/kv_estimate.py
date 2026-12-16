# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KV-cache feasibility for a parallel shape, via AIConfigurator's
``estimate_kv_cache`` (aiconfigurator#1159).

A parallel shape is *feasible* for a workload iff its per-rank KV-cache capacity
(in tokens, AFTER the quantized weights + the backend's activation reservations
are subtracted from VRAM) can hold at least one longest sequence::

    total_kv_size_tokens > max_seq_len

This replaces the coarse BF16 weight floor with the backend's real memory model:
it uses the model's actual (often FP8) weights and it distinguishes MoE sharding
strategies the weight floor cannot — at the *same* GPU count a DEP shape can OOM
while TEP / pure-TP fit, because the experts are sharded differently across ranks
(e.g. DeepSeek-V3 on gb200 at 4 GPUs: DEP has no KV budget, TEP holds ~350k tokens).

Native only: the estimate reads the perf database for ``(hardware_sku, backend)``
(:func:`get_latest_database_version` resolves the version). SKUs without a perf
DB raise :class:`NoPerfDatabase`; the naive fallback is intentionally disabled
because it mis-models MoE expert sharding.

An explicit FPM profile instead supplies per-deployment resource bounds. That
memory path requires a hardware specification and literal profile version,
but no timing database or analytical model.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Collection, Iterable
from typing import Any, ParamSpec

from aisim_core.sdk.errors import ModelBuildRefusal, UnsupportedTensorParallelMemoryError
from aisim_core.sdk.memory import estimate_kv_cache
from aisim_core.sdk.perf_database import get_latest_database_version

from .forward_pass_estimator import resolve_systems_paths
from .parallel_enum import ParallelShape

# One immutable role's raw sizing outcomes, shared only across its budget probes.
# Feasibility and authored/automatic refusal policy are reapplied on every call.
ShapeTokenEstimates = dict[ParallelShape, int | None | ValueError]

# Runtime knobs the estimate needs; defaults mirror AIC's memory-estimation tests.
DEFAULT_MAX_NUM_TOKENS = 8192
DEFAULT_MAX_BATCH_SIZE = 256
DEFAULT_MEMORY_FRACTION = 0.9


logger = logging.getLogger(__name__)

# Model builders reject a tensor-parallel size that does not evenly split a
# tensor-parallel dimension (attention heads, linear-attention heads, or another
# sharded size such as intermediate_size). That is a property of the shape, not
# of the model, so enumeration skips the shape instead of aborting.
_TP_DIVISIBILITY = re.compile(r"divisible by (tp_size|tensor parallel size)")


class NoPerfDatabase(RuntimeError):
    """No perf database for this ``(hardware_sku, backend)`` — cannot estimate KV cache."""


class NoGroupedKVCapacity(ValueError):
    """The grouped memory estimator found no bytes available for KV."""


class IllegalParallelShape(ValueError):
    """The model cannot be split or memory-sized at this parallel shape."""


class QuantizedShardRejection(IllegalParallelShape):
    """A quantized MoE shard is illegal; single-shape load sizing has no capacity."""


def _shape_label(shape: ParallelShape) -> str:
    label = f"tp={shape.tp} dp={shape.dp} moe_tp={shape.moe_tp} moe_ep={shape.moe_ep}"
    return label if shape.pp == 1 else f"{label} pp={shape.pp}"


def _model_build_failure(exc: ValueError) -> str | None:
    """The builder's explicit refusal, excluding other native construction failures."""
    if not isinstance(exc, ModelBuildRefusal) or exc.__cause__ is None:
        return None
    return str(exc.__cause__).strip()


def memory_fraction_kind(backend: str) -> str:
    """TRT-LLM budgets KV from *free* memory; vLLM / SGLang from *total*."""
    return "of_free" if backend == "trtllm" else "of_total"


def estimate_grouped_cache_budget(
    shape: ParallelShape,
    *,
    model_name: str,
    hardware_sku: str,
    backend: str,
    backend_version: str,
    fpm_profile: dict[str, Any],
    worker_type: str = "aggregated",
    context_length: int | None,
    max_num_tokens: int,
    max_batch_size: int,
    memory_fraction: float,
    systems_paths: list[str] | None = None,
    model_controls: dict[str, str | int | bool] | None = None,
    nextn: int = 0,
    request_occupancy_tokens: int | None = None,
) -> dict[str, Any]:
    """Use the canonical Rust grouped budget, including transient prefill pages."""
    try:
        return estimate_kv_cache(
            model_name,
            hardware_sku,
            backend,
            backend_version=backend_version,
            max_num_tokens=max_num_tokens,
            max_batch_size=max_batch_size,
            context_length=context_length,
            request_occupancy_tokens=request_occupancy_tokens,
            memory_fraction_kind=memory_fraction_kind(backend),
            memory_fraction_value=memory_fraction,
            tp_size=shape.tp,
            pp_size=shape.pp,
            attention_dp_size=shape.dp,
            moe_tp_size=shape.moe_tp,
            moe_ep_size=shape.moe_ep,
            nextn=nextn,
            **(model_controls or {}),
            systems_path=list(resolve_systems_paths(systems_paths)) if systems_paths is not None else None,
            fpm_profile=fpm_profile,
            worker_type=worker_type,
        )
    except ValueError as exc:
        # The native grouped resource estimator reports capacity exhaustion through ValueError.
        if exc.args == ("invalid engine config: no KV budget after non-KV resources and CUDA graphs",):
            raise NoGroupedKVCapacity(str(exc)) from exc
        raise


_BudgetParameters = ParamSpec("_BudgetParameters")


def _request_fits(
    estimator: Callable[_BudgetParameters, dict[str, Any]],
) -> Callable[_BudgetParameters, bool]:
    def fits(*args: _BudgetParameters.args, **kwargs: _BudgetParameters.kwargs) -> bool:
        try:
            budget = estimator(*args, **kwargs)
        except NoGroupedKVCapacity:
            return False
        return budget["total_kv_size_bytes"] >= budget["request_peak_cache_bytes"]

    return fits


grouped_request_fits = _request_fits(estimate_grouped_cache_budget)


def resolve_backend_version(
    hardware_sku: str,
    backend: str,
    *,
    requested_version: str | None = None,
    systems_paths: list[str] | None = None,
) -> str:
    """Pinned or latest perf-DB version for the native memory estimate."""

    resolved_paths = list(resolve_systems_paths(systems_paths)) if systems_paths is not None else None
    if requested_version is not None:
        from aisim_core.sdk.perf_database import get_supported_databases

        available = get_supported_databases(**({"systems_paths": resolved_paths} if resolved_paths is not None else {}))
        versions = available.get(hardware_sku, {}).get(backend, [])
        if requested_version not in versions:
            raise NoPerfDatabase(
                f"backend_version={requested_version!r} is unavailable for "
                f"hardware_sku={hardware_sku!r}, backend={backend!r}; "
                f"available versions: {versions}"
            )
        return requested_version
    version = get_latest_database_version(
        hardware_sku, backend, **({"systems_paths": resolved_paths} if resolved_paths is not None else {})
    )
    if version is None:
        raise NoPerfDatabase(
            f"no perf database for hardware_sku={hardware_sku!r}, backend={backend!r}; "
            f"KV-cache estimation needs one (pick a supported SKU)"
        )
    return version


def estimate_kv_tokens(
    shape: ParallelShape,
    *,
    model_name: str,
    hardware_sku: str,
    backend: str,
    backend_version: str,
    systems_paths: list[str] | None = None,
    max_num_tokens: int = DEFAULT_MAX_NUM_TOKENS,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    memory_fraction: float = DEFAULT_MEMORY_FRACTION,
    nextn: int = 0,
    fpm_profile: dict[str, Any] | None = None,
    worker_type: str = "aggregated",
    model_controls: dict[str, str | int | bool] | None = None,
    context_length: int | None = None,
    request_state: bool = False,
) -> int | None:
    """Per-rank KV-cache capacity (in tokens) for ``shape``, or ``None`` when the
    shape leaves no KV budget (weights + activations already fill VRAM -> OOM).

    ``request_state`` sizes a recurrent-state model the way its replay does: the
    capacity is what one request can cache beside its own state in the byte
    budget, with the state geometry of :func:`aisim.capacity.estimate_state_cache`.
    The plain token count of such a model reserves a state for every scheduler
    slot instead, which no single sequence needs.

    Raises :class:`IllegalParallelShape` when the model cannot be split or the
    backend cannot size activation memory at ``shape``. Other estimation errors
    (bad inputs, unsupported model) propagate.
    """
    try:
        est = estimate_kv_cache(
            model_name,
            hardware_sku,
            backend,
            backend_version=backend_version,
            max_num_tokens=max_num_tokens,
            max_batch_size=max_batch_size,
            memory_fraction_kind=memory_fraction_kind(backend),
            memory_fraction_value=memory_fraction,
            tp_size=shape.tp,
            pp_size=shape.pp,
            attention_dp_size=shape.dp,
            moe_tp_size=shape.moe_tp,
            moe_ep_size=shape.moe_ep,
            nextn=nextn,
            **(model_controls or {}),
            systems_path=(list(resolve_systems_paths(systems_paths)) if systems_paths is not None else None),
            allow_naive_fallback=False,
            **({"fpm_profile": fpm_profile, "worker_type": worker_type} if fpm_profile is not None else {}),
            **({"context_length": context_length} if context_length is not None else {}),
        )
    except ValueError as exc:
        msg = str(exc)
        if isinstance(exc.__cause__, UnsupportedTensorParallelMemoryError):
            raise IllegalParallelShape(str(exc.__cause__)) from exc
        # Only a successful build with no remaining KV space counts as an
        # estimate. A rejected quantized shard never reached memory sizing.
        if "no KV budget" in msg:
            return None
        if "Invalid quantized MoE configuration" in msg:
            raise QuantizedShardRejection(str(exc.__cause__ or exc).strip()) from exc
        if _TP_DIVISIBILITY.search(msg):
            raise IllegalParallelShape(str(exc.__cause__ or exc).strip()) from exc
        raise
    if request_state:
        from ..capacity import estimate_state_cache
        from ..state_size import request_state_capacity_tokens

        try:
            state = estimate_state_cache(
                model_name,
                backend=backend,
                tp_size=shape.tp,
                pp_size=shape.pp,
                kvcache_quant_mode=(model_controls or {}).get("kvcache_quant_mode"),
                num_speculative_tokens=nextn,
            )
        except ValueError as exc:
            # The state estimate covers fewer shapes than the memory estimate, for example no pipeline stages.
            raise IllegalParallelShape(str(exc)) from exc
        return request_state_capacity_tokens(int(est["total_kv_size_bytes"]), state)
    return int(est["total_kv_size_tokens"])


def feasible_shape_tokens(
    shapes: Iterable[ParallelShape],
    *,
    pinned_shapes: Collection[ParallelShape] = (),
    model_name: str,
    hardware_sku: str,
    backend: str,
    max_seq_len: int,
    backend_version: str | None = None,
    systems_paths: list[str] | None = None,
    max_num_tokens: int = DEFAULT_MAX_NUM_TOKENS,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    memory_fraction: float = DEFAULT_MEMORY_FRACTION,
    fpm_profile: dict[str, Any] | None = None,
    worker_type: str = "aggregated",
    model_controls: dict[str, str | int | bool] | None = None,
    nextn: int = 0,
    shape_estimates: ShapeTokenEstimates | None = None,
    estimate_request_state: bool = False,
) -> dict[ParallelShape, int]:
    """Map each *feasible* shape to its KV-cache token capacity.

    A shape is feasible iff ``estimate_kv_tokens(shape) > max_seq_len``. Shapes
    that OOM (no KV budget), fall short, or that the model cannot be split into
    are omitted; the last two are logged with the reason. Estimates are computed
    once per distinct shape, so repeated shapes across replica counts are free.

    ``estimate_request_state`` says that the search gives a recurrent-state
    model the estimated request state
    (:func:`aisim.state_size.estimates_request_state`). Such a shape counts the
    tokens one request can cache beside its own state. A search that does not
    estimate the state, and an FPM profile, keep the plain token count.

    ``shape_estimates`` may share raw results across probe groups for one fixed
    role configuration. The caller must keep model, hardware, backend/version,
    data roots, runtime, context, profile and model controls unchanged throughout
    its lifetime. Refusals are cached too, but each group applies its own policy.

    A model builder can also refuse a shape outright, for example a model with no
    data-parallel attention contract. That is a property of the shape only when the
    model can be estimated in another shape of the same enumeration: the refused
    shapes are then skipped and logged like the ones above. Explicitly pinned
    shapes in ``pinned_shapes`` propagate their builder refusal. When no shape
    can be estimated, the first refusal is raised unchanged, because it may
    equally be a property of the request (an unsupported backend or option).

    TP-divisibility failures (:class:`IllegalParallelShape`) and quantized MoE
    shards that the serving release cannot split (:class:`QuantizedShardRejection`)
    are skipped and logged even for pinned shapes, as they were before builder
    refusals were skipped. The latter is a property of the backend and its
    release: another configured backend can serve the same pin. A sibling
    preset or another backend can still yield candidates.
    Widths without a backend activation-memory coefficient are likewise skipped
    and logged as :class:`IllegalParallelShape`, without inventing a coefficient.
    """
    if backend_version is None:
        backend_version = resolve_backend_version(hardware_sku, backend, systems_paths=systems_paths)
    feasible: dict[ParallelShape, int] = {}
    illegal: dict[ParallelShape, str] = {}
    short: list[ParallelShape] = []
    build_failures: list[ValueError] = []
    estimated = False
    request_state = False
    if estimate_request_state and fpm_profile is None:
        from ..state_size import estimates_request_state

        request_state = estimates_request_state(model_name, backend)
    for shape in dict.fromkeys(shapes):  # dedup, preserve first-seen order
        try:
            if shape_estimates is not None and shape in shape_estimates:
                tokens = shape_estimates[shape]
                if isinstance(tokens, ValueError):
                    # Reusing an exception must not accumulate one traceback
                    # per replica group. Preserve its identity and cause.
                    raise tokens.with_traceback(None)
            else:
                tokens = estimate_kv_tokens(
                    shape,
                    model_name=model_name,
                    hardware_sku=hardware_sku,
                    backend=backend,
                    backend_version=backend_version,
                    systems_paths=systems_paths,
                    max_num_tokens=max_num_tokens,
                    max_batch_size=max_batch_size,
                    memory_fraction=memory_fraction,
                    **({"fpm_profile": fpm_profile, "worker_type": worker_type} if fpm_profile is not None else {}),
                    **({"context_length": max_seq_len} if fpm_profile is not None else {}),
                    **({"model_controls": model_controls} if model_controls else {}),
                    **({"nextn": nextn} if nextn else {}),
                    **({"request_state": True} if request_state else {}),
                )
                if shape_estimates is not None:
                    shape_estimates[shape] = tokens
        except IllegalParallelShape as exc:
            if shape_estimates is not None:
                shape_estimates[shape] = exc
            # Includes pinned TP-divisibility failures and quantized MoE shards:
            # one backend's release cannot split a shard, another can.
            # Raising here would abort a search that another backend or a
            # sibling preset completes.
            illegal[shape] = str(exc)
            continue
        except ValueError as exc:
            reason = _model_build_failure(exc)
            if reason is not None and shape_estimates is not None:
                shape_estimates[shape] = exc
            if reason is None or shape in pinned_shapes:
                raise
            illegal[shape] = reason
            build_failures.append(exc)
            continue
        estimated = True
        if tokens is not None and tokens > max_seq_len:
            feasible[shape] = tokens
        elif tokens is not None:
            short.append(shape)
    if build_failures and not estimated:
        raise build_failures[0]
    if illegal:
        # One refusal usually covers many shapes, so list the shapes once per reason.
        shapes_by_reason: dict[str, list[str]] = {}
        for shape, reason in illegal.items():
            shapes_by_reason.setdefault(reason, []).append(_shape_label(shape))
        logger.warning(
            "Skipped %d parallel shape(s) that %s cannot be split into (backend=%s): %s",
            len(illegal),
            model_name,
            backend,
            "; ".join(f"{', '.join(labels)}: {reason}" for reason, labels in shapes_by_reason.items()),
        )
    if short:
        logger.warning(
            "Excluded %d parallel shape(s) whose KV cache cannot hold one %d-token sequence "
            "(context length; backend=%s): %s",
            len(short),
            max_seq_len,
            backend,
            ", ".join(_shape_label(shape) for shape in short),
        )
    return feasible
