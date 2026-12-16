# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One static run over the collected data: per-operation source tags and the memory context."""

import pytest

from aisim_core.sdk.backends.factory import get_backend
from aisim_core.sdk.config import RuntimeConfig
from aisim_core.sdk.config_builders import apply_nextn, build_model_config
from aisim_core.sdk.inference_summary import InferenceSummary
from aisim_core.sdk.models import (
    get_model,
    resolve_context_fmha_by_data,
    resolve_dsv4_moe_arch,
    resolve_nvfp4_for_system,
)
from aisim_core.sdk.perf_database import get_database_view, get_latest_database_version
from aisim_core.sdk.utils import get_model_config_from_model_path

pytestmark = pytest.mark.unit

_MODEL = "Qwen/Qwen3-32B"
_SYSTEM = "h100_sxm"
_BACKEND = "trtllm"


def test_static_run_model_metadata_available_offline(monkeypatch):
    """The static-run fixture must resolve its model from the bundled metadata."""
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    assert get_model_config_from_model_path(_MODEL)["raw_config"]["model_type"] == "qwen3"


@pytest.fixture(scope="module")
def static_summary() -> InferenceSummary:
    """One ``static`` pass of a tp=2 worker at batch 4, 2048 input and 512 output tokens, from measured rows."""
    model_config = build_model_config(tp_size=2, pp_size=1, attention_dp_size=1, moe_tp_size=None, moe_ep_size=None)
    apply_nextn(model_config, 0)
    version = get_latest_database_version(system=_SYSTEM, backend=_BACKEND)
    assert version is not None
    database = get_database_view(_SYSTEM, _BACKEND, version, database_mode="SILICON")
    assert database is not None
    resolve_context_fmha_by_data(model_config, _MODEL, database, _BACKEND, is_context_role=True)
    resolve_dsv4_moe_arch(model_config, _MODEL, system_name=_SYSTEM, backend_name=_BACKEND)
    resolve_nvfp4_for_system(model_config, _SYSTEM, _MODEL, backend_name=_BACKEND)
    model = get_model(_MODEL, model_config, _BACKEND, database=database)
    backend = get_backend(_BACKEND, _SYSTEM, system_spec=database.system_spec)
    return backend.run_static(model, database, RuntimeConfig(batch_size=4, isl=2048, osl=512), "static")


def test_static_run_memory_capacity_context(static_summary):
    """A static run records the GPU memory capacity and the KV cache footprint of one sequence."""
    assert static_summary.get_mem_capacity_bytes() is not None
    kv_per_seq, seq_len_used = static_summary.get_kv_per_seq()
    assert kv_per_seq is not None
    assert kv_per_seq > 0
    assert seq_len_used == 2048 + 1 * 512  # isl + beam_width * osl


def test_static_run_source_tag_silicon_default(static_summary):
    """SILICON mode answers this collected point from measured rows, so they are tagged ``silicon``."""
    sources = [
        *(static_summary.get_context_source_dict() or {}).values(),
        *(static_summary.get_generation_source_dict() or {}).values(),
    ]

    assert sources, "expected per-op source tags to be populated"
    assert any(s == "silicon" for s in sources), (
        f"expected at least one 'silicon' tag in SILICON mode, got: {set(sources)}"
    )
