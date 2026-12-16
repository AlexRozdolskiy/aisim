# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-point estimates from public names, for tests.

Tests use these where they need a static or aggregated summary from the inputs a
caller types: model and system names, a backend version and quantization strings.
Every function uses ``aisim_core`` only.
"""

from __future__ import annotations

from typing import Any

from aisim_core.sdk.backends.base_backend import BaseBackend
from aisim_core.sdk.backends.factory import get_backend
from aisim_core.sdk.config import RuntimeConfig
from aisim_core.sdk.config_builders import apply_nextn, build_model_config
from aisim_core.sdk.inference_summary import InferenceSummary
from aisim_core.sdk.models import (
    BaseModel,
    get_model,
    resolve_context_fmha_by_data,
    resolve_dsv4_moe_arch,
    resolve_nvfp4_for_system,
)
from aisim_core.sdk.perf_database import PerfDatabase, get_database_view
from aisim_core.sdk.speculation import SpeculationConfig
from aisim_core.sdk.speculation.base import resolve_speculation_config


def core_worker(
    model_path: str,
    system_name: str,
    backend_name: str,
    backend_version: str,
    *,
    context_role: bool = True,
    gemm_quant_mode: str | None = None,
    kvcache_quant_mode: str | None = None,
    fmha_quant_mode: str | None = None,
    forward_model: str | None = None,
    speculation: Any = None,
    nextn: int = 0,
    systems_paths: str | list[str] | None = None,
) -> tuple[BaseModel, PerfDatabase, BaseBackend]:
    """Return the model, database and backend of one tp=1, pp=1 worker of a dense model.

    The steps and their order are those of the estimate path in ``aisim_core.sdk``: build
    the model configuration, load the database view, resolve the quantization against the
    data, then build the model and the backend. The caller runs ``backend.run_static`` or
    ``backend.run_agg`` itself.

    ``context_role`` is False for a generation-only run (``static_gen``), which keeps its
    attention quantization. ``systems_paths`` names the systems roots to load the database
    from; None uses the roots of the process.
    """
    model_config = build_model_config(
        tp_size=1,
        pp_size=1,
        attention_dp_size=1,
        moe_tp_size=None,
        moe_ep_size=None,
        gemm_quant_mode=gemm_quant_mode,
        kvcache_quant_mode=kvcache_quant_mode,
        fmha_quant_mode=fmha_quant_mode,
        forward_model=forward_model,
        speculation=speculation,
    )
    apply_nextn(model_config, nextn)
    roots = {} if systems_paths is None else {"systems_paths": systems_paths}
    database = get_database_view(system_name, backend_name, backend_version, **roots)
    resolve_context_fmha_by_data(model_config, model_path, database, backend_name, is_context_role=context_role)
    resolve_dsv4_moe_arch(model_config, model_path, system_name=system_name, backend_name=backend_name)
    resolve_nvfp4_for_system(model_config, system_name, model_path, backend_name=backend_name)
    model = get_model(model_path, model_config, backend_name, database=database)
    backend = get_backend(backend_name, system_name, system_spec=database.system_spec)
    return model, database, backend


def speculative_estimate(
    mode: str,
    *,
    model_path: str,
    system_name: str,
    backend_name: str,
    backend_version: str,
    isl: int,
    osl: int,
    batch_size: int,
    ctx_tokens: int | None = None,
    speculation: SpeculationConfig | None = None,
    accepted_tokens: float = 0.0,
    **worker: Any,
) -> InferenceSummary:
    """Return the summary of one ``agg``, ``static_ctx`` or ``static_gen`` estimate.

    ``speculation`` is the speculative-decoding scheme of the worker and
    ``accepted_tokens`` the measured number of draft tokens accepted per iteration.
    An aggregated run schedules the expected tokens of one decode iteration, which
    the scheme derives from ``accepted_tokens``. A static run prices one iteration
    and ignores ``accepted_tokens``. ``ctx_tokens`` defaults to ``isl``. ``worker``
    passes quantization strings, ``forward_model`` and ``systems_paths`` to
    :func:`core_worker`.
    """
    if speculation is not None:
        speculation = resolve_speculation_config(speculation)
    model, database, backend = core_worker(
        model_path,
        system_name,
        backend_name,
        backend_version,
        context_role=mode != "static_gen",
        speculation=speculation,
        **worker,
    )
    runtime_config = RuntimeConfig(batch_size=batch_size, isl=isl, osl=osl)
    if mode == "agg":
        return backend.run_agg(
            model,
            database,
            runtime_config,
            ctx_tokens=isl if ctx_tokens is None else ctx_tokens,
            decode_tokens_per_iteration=model.spec_scheme.expected_progress(accepted_tokens),
        )
    return backend.run_static(model, database, runtime_config, mode)
