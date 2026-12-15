# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coverage-driven large-EP candidate participation (spec sections 4.4.3 / 4.5 / 4.6).

Large EP is no longer a flag: the planner (``MatrixTask``) probes the perf database's
coverage API for the model's MoE shape and lets every parallel tuple whose ``moe_ep`` is
covered (with ``moe_tp == 1``) participate, resolving the per-phase comm
backend for it. These tests drive that resolution against a SYNTHETIC systems
root (parquets written here, parsed by the real PR 1 loaders) so the covered /
uncovered split is controlled rather than inherited from shipped data, plus
shipped-data checks for SGLang DeepEP, trtllm nvlink, and the no-coverage control.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from tools.support_matrix.support_matrix import MatrixTask

import aisim_core
from aisim.sdk.moe_comm_resolver import a2a_covers_parallel, resolve_model_config_moe_comm
from aisim_core.sdk import common
from aisim_core.sdk.config import ModelConfig
from aisim_core.sdk.models import get_model
from aisim_core.sdk.perf_database import (
    PerfDataNotAvailableError,
    databases_cache,
    get_database_view,
    get_latest_database_version,
    load_system_spec,
    set_systems_paths,
)

pytestmark = pytest.mark.unit

# Qwen3-235B-A22B: the synthetic tables are written for this shape so the
# resolution runs against a real checkpoint parse (MOE family, large-EP-ready).
SYNTH_MODEL = "Qwen/Qwen3-235B-A22B"
SYNTH_HIDDEN, SYNTH_INTER, SYNTH_TOPK, SYNTH_EXPERTS = 4096, 1536, 8, 128

SYNTH_SYSTEM = "synth_h8"
SYNTH_BACKEND = "sglang"
SYNTH_VERSION = "9.9.9"

# Context (deepep_ht) is collected one EP step further than generation
# (deepep_ll) — the asymmetry every per-phase assertion below keys on.
_HT_PAIRS = ((8, 1), (16, 2), (32, 4))
_LL_PAIRS = ((8, 1), (16, 2))
# Expert-compute rows exist for bfloat16 only: a task on another MoE quant has
# comm coverage but no compute coverage, so it stays fused.
_EP_QUANT = "bfloat16"


def _a2a_rows(backends=(("deepep_ht", _HT_PAIRS), ("deepep_ll", _LL_PAIRS))) -> list[dict]:
    rows = []
    for backend, pairs in backends:
        for ep_size, node_num in pairs:
            for phase in ("dispatch", "combine"):
                for num_tokens in (128, 1024):
                    rows.append(
                        {
                            "comm_backend": backend,
                            "phase": phase,
                            "comm_dtype": "default",
                            "ep_size": ep_size,
                            "node_num": node_num,
                            "hidden_size": SYNTH_HIDDEN,
                            "topk": SYNTH_TOPK,
                            "num_experts": SYNTH_EXPERTS,
                            "sms": 0 if backend == "deepep_ll" else 20,
                            "num_tokens": num_tokens,
                            # Positive slope plus finite intercept: DeepEP-LL
                            # coverage now validates the same OLS viability
                            # contract that runtime calibration enforces.
                            "latency": 10.0 + num_tokens * 0.1,
                            "power": 300.0,
                        }
                    )
    return rows


def _ep_rows(phases=(("context", _HT_PAIRS), ("generation", _LL_PAIRS))) -> list[dict]:
    rows = []
    for phase, pairs in phases:
        for ep_size, _node in pairs:
            for num_tokens in (128, 1024):
                rows.append(
                    {
                        "kernel_source": "deepep_moe",
                        "moe_dtype": _EP_QUANT,
                        "distribution": "power_law_1.2",
                        "inference_phase": phase,
                        "topk": SYNTH_TOPK,
                        "num_experts": SYNTH_EXPERTS,
                        "num_slots": SYNTH_EXPERTS,
                        "hidden_size": SYNTH_HIDDEN,
                        "inter_size": SYNTH_INTER,
                        "moe_tp_size": 1,
                        "moe_ep_size": ep_size,
                        "num_tokens": num_tokens,
                        "latency": 1.5,
                        "power": 400.0,
                    }
                )
    return rows


def _write_version_dir(root: str, family: str, filename: str, rows: list[dict]) -> None:
    version_dir = os.path.join(root, "data", family, SYNTH_BACKEND, SYNTH_VERSION)
    os.makedirs(version_dir, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), os.path.join(version_dir, filename))
    # Legacy compatibility sidecar: these synthetic rows do not model the
    # runtime and collection-event history required by Collector V3 schema v2.
    stem = filename.split(".")[0]
    meta_path = os.path.join(version_dir, "collection_meta.yaml")
    meta = {"status": "complete", "schema_version": 2, "tables": {}}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = yaml.safe_load(f) or meta
    meta.setdefault("tables", {})[stem] = {"status": "complete"}
    with open(meta_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f)


def _build_synth_root(tmp_path, a2a_rows, ep_rows) -> str:
    """A synthetic systems root (8 GPUs/node, SM 90) holding ONLY the two
    large-EP tables, mounted alongside the shipped default systems path."""
    root = str(tmp_path / "systems")
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, f"{SYNTH_SYSTEM}.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "data_dir": "data",
                "misc": {"nccl_version": "v1"},
                "gpu": {
                    "sm_version": 90,
                    "bfloat16_tc_flops": 1000.0,
                    "mem_bw": 100.0,
                    "mem_empirical_constant_latency": 1.0,
                },
                "node": {
                    "num_gpus_per_node": 8,
                    "inter_node_bw": 100.0,
                    "intra_node_bw": 100.0,
                    "p2p_latency": 0.000001,
                },
            },
            f,
        )
    _write_version_dir(root, "comm", "moe_a2a_perf.parquet", a2a_rows)
    _write_version_dir(root, "moe", "moe_expert_compute_perf.parquet", ep_rows)
    return root


@pytest.fixture
def synth_systems(tmp_path):
    """Both phases collected (context via deepep_ht, generation via deepep_ll)."""
    root = _build_synth_root(tmp_path, _a2a_rows(), _ep_rows())
    databases_cache.clear()
    set_systems_paths(["default", root])
    try:
        yield root
    finally:
        set_systems_paths(None)
        databases_cache.clear()


@pytest.fixture
def synth_systems_generation_only(tmp_path):
    """GENERATION rows only: the day a collection lands one phase ahead of the
    other. No context comm/compute rows at all."""
    root = _build_synth_root(
        tmp_path,
        _a2a_rows((("deepep_ll", _LL_PAIRS),)),
        _ep_rows((("generation", _LL_PAIRS),)),
    )
    databases_cache.clear()
    set_systems_paths(["default", root])
    try:
        yield root
    finally:
        set_systems_paths(None)
        databases_cache.clear()


@pytest.fixture
def synth_systems_node1_fallback(tmp_path):
    """Only node-1 DeepEP comm is measured; compute covers a wider EP."""
    node1 = ((8, 1),)
    compute = ((8, 1), (32, 4))
    root = _build_synth_root(
        tmp_path,
        _a2a_rows((("deepep_ht", node1), ("deepep_ll", node1))),
        _ep_rows((("context", compute), ("generation", compute))),
    )
    databases_cache.clear()
    set_systems_paths(["default", root])
    try:
        yield root
    finally:
        set_systems_paths(None)
        databases_cache.clear()


# A GPU budget that clamps nothing.
NO_GPU_BUDGET = 10**6


def _synth_task(mode="agg", *, total_gpus=NO_GPU_BUDGET, **overrides) -> MatrixTask:
    identity = {
        "model_path": SYNTH_MODEL,
        "system_name": SYNTH_SYSTEM,
        "backend_name": SYNTH_BACKEND,
        "backend_version": SYNTH_VERSION,
    }
    identity.update(overrides)
    if mode == "disagg":
        identity = {f"{role}_{name}": value for role in ("prefill", "decode") for name, value in identity.items()}
    return MatrixTask(
        serving_mode=mode, total_gpus=total_gpus, database_mode="SILICON", transfer_policy=None, **identity
    )


def _tuple(tp=1, pp=1, dp=8, moe_tp=1, moe_ep=8, cp=1):
    return (tp, pp, dp, moe_tp, moe_ep, cp)


def _resolves(task, role, parallel):
    """The per-phase comm backends of a topology the planner prices as large EP; None when it stays fused."""
    if not task._is_large_ep(role, parallel):
        return None
    return task.build_model_config(role=role, parallel=parallel).moe_comm_backend


# ---------------------------------------------------------------------------
# (a) coverage present -> wideep-shaped ladders + per-tuple resolution
# ---------------------------------------------------------------------------


def test_covered_model_gets_union_of_wideep_and_fused_ladders(synth_systems):
    """Coverage replaces the enable_wideep flag: the agg ladders become the
    union of today's wideep lists and today's fused defaults, so ONE task
    explores both regimes."""
    lists = _synth_task()._lists["agg"]
    assert lists["num_gpu_list"] == [1, 2, 4, 8, 16, 32, 64]
    assert lists["tp_list"] == [1, 2, 4, 8, 16]
    assert lists["pp_list"] == [1]
    assert lists["dp_list"] == [1, 2, 4, 8, 16, 32, 64]
    assert lists["moe_tp_list"] == [1, 2, 4, 8, 16]
    assert lists["moe_ep_list"] == [1, 2, 4, 8, 16, 32, 64]


def test_covered_tuple_resolves_per_phase_deepep_backends(synth_systems):
    t = _synth_task()
    assert _resolves(t, "agg", _tuple(dp=8, moe_ep=8)) == {
        "context": "deepep_ht",
        "generation": "deepep_ll",
    }
    assert _resolves(t, "agg", _tuple(dp=16, moe_ep=16)) == {
        "context": "deepep_ht",
        "generation": "deepep_ll",
    }


def test_sglang_node1_deepep_coverage_represents_multi_node_ep(synth_systems_node1_fallback):
    t = _synth_task()
    point = _tuple(dp=32, moe_ep=32)
    both = {"context": "deepep_ht", "generation": "deepep_ll"}
    assert _resolves(t, "agg", point) == both
    assert t.build_model_config(role="agg", parallel=point).moe_comm_backend == both


@pytest.mark.parametrize("noncanonical_pair", [{(2, 1)}, {(4, 1)}, {(32, 2)}])
def test_sglang_node1_fallback_requires_legacy_ep8_coordinate(noncanonical_pair):
    assert not a2a_covers_parallel(
        noncanonical_pair,
        framework="sglang",
        comm_backend="deepep_ht",
        moe_ep_size=32,
        expected_nodes=8,
        gpus_per_node=4,
    )


@pytest.mark.parametrize(
    ("framework", "comm_backend", "donor_ep"),
    [
        ("sglang", "deepep_ht", 8),
        ("vllm", "deepep_ll", 4),
        ("trtllm", "trtllm_deepep_ht", 4),
        ("trtllm", "trtllm_deepep_ll", 4),
    ],
)
def test_deepep_node1_fallback_is_shared_by_serving_frameworks(framework, comm_backend, donor_ep):
    assert a2a_covers_parallel(
        {(donor_ep, 1)},
        framework=framework,
        comm_backend=comm_backend,
        moe_ep_size=64,
        expected_nodes=16,
        gpus_per_node=4,
    )


@pytest.mark.parametrize(
    ("gpus_per_node", "moe_ep_size", "generation_donor_ep"),
    [
        pytest.param(8, 128, 8, id="eight-gpu-node"),
        pytest.param(4, 32, 4, id="gb200-ep32-asymmetric-donors"),
    ],
)
def test_exact_resolver_accepts_sglang_node1_deepep_substitution(gpus_per_node, moe_ep_size, generation_donor_ep):
    database = SimpleNamespace(
        system="synthetic",
        version="1.0",
        system_spec={"node": {"num_gpus_per_node": gpus_per_node}, "gpu": {"sm_version": 100}},
        # SGLang HT retains its legacy EP8 coordinate even on four-GPU nodes;
        # LL prefers the physical node width (EP4 for this GB200 fixture),
        # trying other compatible node-1 curves if that donor is missing or unusable.
        moe_a2a_coverage=lambda *_args: {"deepep_ht": {(8, 1)}, "deepep_ll": {(generation_donor_ep, 1)}},
        moe_expert_compute_coverage=lambda *_args: {moe_ep_size},
    )
    model_config = ModelConfig(attention_dp_size=moe_ep_size, moe_tp_size=1, moe_ep_size=moe_ep_size)

    resolved = resolve_model_config_moe_comm(
        model_config,
        model_path=SYNTH_MODEL,
        backend_name="sglang",
        database=database,
        required_phases=("context", "generation"),
    )

    assert resolved == {"context": "deepep_ht", "generation": "deepep_ll"}
    assert model_config.num_gpus_per_node == gpus_per_node


@pytest.mark.usefixtures("raw_data_coordinates")
def test_exact_resolver_uses_shipped_gb200_sglang_ep32_coverage():
    """Resolve the asymmetric HT/LL donors through the shipped database lookup."""
    from aisim_core.sdk.perf_database import get_database

    database = get_database("gb200", "sglang", "0.5.16")
    model_config = ModelConfig(
        attention_dp_size=32,
        moe_tp_size=1,
        moe_ep_size=32,
        gemm_quant_mode=common.GEMMQuantMode.fp8_block,
        moe_quant_mode=common.MoEQuantMode.fp8_block,
    )

    resolved = resolve_model_config_moe_comm(
        model_config,
        model_path="deepseek-ai/DeepSeek-R1",
        backend_name="sglang",
        database=database,
        required_phases=("context", "generation"),
    )

    both = {"context": "deepep_ht", "generation": "deepep_ll"}
    assert resolved == both
    assert model_config.moe_comm_backend == both
    assert model_config.num_gpus_per_node == 4


@pytest.mark.parametrize(
    ("framework", "expected"),
    [
        ("vllm", {"context": "deepep_ht", "generation": "deepep_ll"}),
        (
            "trtllm",
            {"context": "trtllm_deepep_ht", "generation": "trtllm_deepep_ll"},
        ),
    ],
)
def test_exact_resolver_accepts_node1_deepep_substitution_for_other_frameworks(framework, expected):
    database = SimpleNamespace(
        system="synthetic",
        version="1.0",
        system_spec={"node": {"num_gpus_per_node": 4}, "gpu": {"sm_version": 100}},
        moe_a2a_coverage=lambda *_args: {
            "deepep_ht": {(4, 1)},
            "deepep_ll": {(4, 1)},
            "trtllm_deepep_ht": {(4, 1)},
            "trtllm_deepep_ll": {(4, 1)},
        },
        moe_expert_compute_coverage=lambda *_args: set(),
        legacy_moe_compute_coverage=lambda *_args: {64},
    )
    model_config = ModelConfig(attention_dp_size=64, moe_tp_size=1, moe_ep_size=64)

    resolved = resolve_model_config_moe_comm(
        model_config,
        model_path=SYNTH_MODEL,
        backend_name=framework,
        database=database,
        required_phases=("context", "generation"),
    )

    assert resolved == expected


def test_sglang_deepseek_node1_substitution_restores_wideep_mla_defaults():
    database = SimpleNamespace(
        system="synthetic",
        version="1.0",
        system_spec={"node": {"num_gpus_per_node": 8}, "gpu": {"sm_version": 100}},
        moe_a2a_coverage=lambda *_args: {"deepep_ht": {(8, 1)}},
        moe_expert_compute_coverage=lambda *_args: {128},
    )
    model_config = ModelConfig(attention_dp_size=128, moe_tp_size=1, moe_ep_size=128)

    resolve_model_config_moe_comm(
        model_config,
        model_path="deepseek-ai/DeepSeek-R1",
        backend_name="sglang",
        database=database,
        required_phases=("context",),
    )

    assert model_config.fmha_quant_mode == common.FMHAQuantMode.fp8_block
    assert model_config.kvcache_quant_mode == common.KVCacheQuantMode.fp8


def test_sglang_deepseek_node1_substitution_keeps_declared_nvfp4_kv(tmp_path):
    # The WideEP FP8 KV default must not hide a checkpoint's nvfp4 declaration.
    bundled = Path(aisim_core.__file__).parent / "model_configs" / "deepseek-ai--DeepSeek-R1_config.json"
    raw = json.loads(bundled.read_text())
    raw["quantization_config"]["kv_cache_quant_algo"] = "NVFP4"
    (tmp_path / "config.json").write_text(json.dumps(raw))
    database = SimpleNamespace(
        system="synthetic",
        version="1.0",
        system_spec={"node": {"num_gpus_per_node": 8}, "gpu": {"sm_version": 100}},
        moe_a2a_coverage=lambda *_args: {"deepep_ht": {(8, 1)}},
        moe_expert_compute_coverage=lambda *_args: {128},
    )
    model_config = ModelConfig(attention_dp_size=128, moe_tp_size=1, moe_ep_size=128)

    resolve_model_config_moe_comm(
        model_config,
        model_path=str(tmp_path),
        backend_name="sglang",
        database=database,
        required_phases=("context",),
    )

    assert model_config.kvcache_quant_mode == common.KVCacheQuantMode.nvfp4
    with pytest.raises(ValueError, match="nvfp4 KV cache is modeled only for standard K/V attention"):
        get_model(str(tmp_path), model_config, "sglang")


def test_agg_requires_both_phases_covered(synth_systems):
    """ep=32 is collected for deepep_ht (context) only; an agg worker runs both
    phases, so the capability probe does not resolve a backend. The exact
    model-config build then rejects the cross-node fused fallback."""
    t = _synth_task()
    point = _tuple(dp=32, moe_ep=32)
    assert _resolves(t, "agg", point) is None
    with pytest.raises(PerfDataNotAvailableError, match=r"Cross-node EP.*DeepEP A2A.*moe_ep=32"):
        t.build_model_config(role="agg", parallel=point)


@pytest.mark.parametrize(
    ("system", "gpus_per_node"),
    [
        ("gb200", 4),
        ("gb300", 4),
        ("b200_sxm", 8),
        ("b300_sxm", 8),
        ("h100_sxm", 8),
        ("h200_sxm", 8),
    ],
)
def test_cross_node_boundary_comes_from_system_topology(system, gpus_per_node):
    assert load_system_spec(system)["node"]["num_gpus_per_node"] == gpus_per_node


@pytest.mark.parametrize(("gpus_per_node", "local_ep", "cross_node_ep"), [(4, 4, 8), (8, 8, 16)])
def test_exact_config_allows_intra_node_fused_but_requires_deepep_cross_node(
    synth_systems, monkeypatch, gpus_per_node, local_ep, cross_node_ep
):
    t = _synth_task()
    monkeypatch.setattr(t, "_gpus_per_node", lambda: gpus_per_node)
    monkeypatch.setattr(t, "_coverage", {})
    database = SimpleNamespace(
        system=SYNTH_SYSTEM,
        version=SYNTH_VERSION,
        system_spec={"node": {"num_gpus_per_node": gpus_per_node}, "gpu": {"sm_version": 90}},
    )
    monkeypatch.setattr(t, "_database", lambda: database)

    local = t.build_model_config(role="agg", parallel=_tuple(dp=local_ep, moe_ep=local_ep))
    assert local.moe_comm_backend is None
    with pytest.raises(PerfDataNotAvailableError, match=rf"Cross-node EP.*moe_ep={cross_node_ep}"):
        t.build_model_config(role="agg", parallel=_tuple(dp=cross_node_ep, moe_ep=cross_node_ep))


def test_trtllm_attention_dp_gate_falls_through_to_cross_node_data_error():
    database = SimpleNamespace(
        system="synthetic",
        version="1.0",
        system_spec={"node": {"num_gpus_per_node": 8}, "gpu": {"sm_version": 100}},
        moe_a2a_coverage=lambda *_args: {"nvlink_two_sided": {(16, 2)}},
        moe_expert_compute_coverage=lambda *_args: {16},
    )
    model_config = ModelConfig(attention_dp_size=1, moe_tp_size=1, moe_ep_size=16)

    with pytest.raises(PerfDataNotAvailableError, match=r"Cross-node EP.*moe_ep=16"):
        resolve_model_config_moe_comm(
            model_config,
            model_path=SYNTH_MODEL,
            backend_name="trtllm",
            database=database,
            required_phases=("context", "generation"),
        )


def test_trtllm_attention_dp_gate_keeps_intra_node_ep_fused():
    database = SimpleNamespace(
        system="synthetic",
        version="1.0",
        system_spec={"node": {"num_gpus_per_node": 8}, "gpu": {"sm_version": 100}},
    )
    model_config = ModelConfig(attention_dp_size=1, moe_tp_size=1, moe_ep_size=8)

    assert (
        resolve_model_config_moe_comm(
            model_config,
            model_path=SYNTH_MODEL,
            backend_name="trtllm",
            database=database,
            required_phases=("context", "generation"),
        )
        is None
    )


def test_uncovered_ep_and_moe_tp_gt_1_stay_fused(synth_systems):
    t = _synth_task()
    assert _resolves(t, "agg", _tuple(dp=4, moe_ep=4)) is None  # ep not collected
    assert _resolves(t, "agg", _tuple(tp=2, dp=8, moe_tp=2, moe_ep=8)) is None
    assert _resolves(t, "agg", _tuple(dp=1, moe_ep=1)) is None  # ep == 1 is fused


def test_compute_coverage_is_quant_specific(synth_systems, monkeypatch):
    """Comm coverage alone is not enough: the EP expert-compute table is keyed
    by the run's MoE quant mode, so another quant gets no large-EP tuples."""
    checkpoint_modes = MatrixTask._checkpoint_quant_modes
    monkeypatch.setattr(
        MatrixTask,
        "_checkpoint_quant_modes",
        lambda self: {**checkpoint_modes(self), "moe_quant_mode": common.MoEQuantMode.fp8_block},
    )
    t = _synth_task()
    assert _resolves(t, "agg", _tuple(dp=8, moe_ep=8)) is None
    assert t._lists["agg"]["moe_ep_list"] == [1, 2, 4, 8, 16]  # fused defaults


def test_eplb_prunes_deepep_ll_before_model_build(synth_systems):
    """Stage 1 must not generate a candidate that the LL op will reject."""
    database = get_database_view(SYNTH_SYSTEM, SYNTH_BACKEND, SYNTH_VERSION)

    def resolve(enable_eplb):
        return resolve_model_config_moe_comm(
            ModelConfig(attention_dp_size=16, moe_tp_size=1, moe_ep_size=16, enable_eplb=enable_eplb),
            model_path=SYNTH_MODEL,
            backend_name=SYNTH_BACKEND,
            database=database,
            required_phases=("context", "generation"),
        )

    assert resolve(False) == {"context": "deepep_ht", "generation": "deepep_ll"}
    # With EPLB the generation phase has no backend left, so the two-node EP cannot be priced.
    with pytest.raises(PerfDataNotAvailableError, match=r"Cross-node EP.*moe_ep=16.*phase\(s\)=generation"):
        resolve(True)


def test_unready_family_never_resolves_a_backend(synth_systems, monkeypatch):
    """Gate on the families whose model classes are wired for large-EP
    emission; an unlisted family keeps the fused path even with full data."""
    t = _synth_task()
    monkeypatch.setattr(t, "_family", "HYBRIDMOE")
    monkeypatch.setattr(t, "_coverage", t._large_ep_coverage(common.MoEQuantMode.bfloat16))
    assert _resolves(t, "agg", _tuple(dp=8, moe_ep=8)) is None


def test_build_model_config_sets_backend_and_node_width(synth_systems):
    t = _synth_task()
    mc = t.build_model_config(role="agg", parallel=_tuple(dp=8, moe_ep=8))
    assert mc.moe_comm_backend == {"context": "deepep_ht", "generation": "deepep_ll"}
    assert mc.num_gpus_per_node == 8
    fused = t.build_model_config(role="agg", parallel=_tuple(dp=4, moe_ep=4))
    assert fused.moe_comm_backend is None
    assert fused.num_gpus_per_node == 8  # always injected; only large EP reads it


def test_build_model_config_reuses_task_coverage_snapshot(synth_systems, monkeypatch):
    t = _synth_task()
    expected = t._coverage
    database = t._database()

    def unexpected_probe(*_args, **_kwargs):
        raise AssertionError("build_model_config must reuse the task coverage snapshot")

    monkeypatch.setattr(database, "moe_a2a_coverage", unexpected_probe)
    monkeypatch.setattr(database, "moe_expert_compute_coverage", unexpected_probe)
    monkeypatch.setattr(t, "_database", lambda: database)

    point = _tuple(dp=16, moe_ep=16)
    model_config = t.build_model_config(role="agg", parallel=point)
    assert expected
    assert model_config.moe_comm_backend == {"context": "deepep_ht", "generation": "deepep_ll"}


# ---------------------------------------------------------------------------
# (e) disagg: per-role phases, asymmetric coverage
# ---------------------------------------------------------------------------


def test_disagg_roles_gate_on_their_own_phase(synth_systems):
    """The phase a role RUNS gates the tuple (prefill->context,
    decode->generation) and the context phase is required on top for every
    role, because the role's model object holds one whole graph and its
    context ops size the memory model even on a decode worker."""
    t = _synth_task("disagg")
    # ep=32: prefill has context coverage, but decode must reject the
    # cross-node topology without generation data.
    assert _resolves(t, "prefill", _tuple(dp=32, moe_ep=32)) == {"context": "deepep_ht"}
    with pytest.raises(PerfDataNotAvailableError, match=r"Cross-node EP.*moe_ep=32.*phase\(s\)=generation"):
        t.build_model_config(role="decode", parallel=_tuple(dp=32, moe_ep=32))
    # ep=16: both phases covered -> both roles carry the full per-phase dict.
    both = {"context": "deepep_ht", "generation": "deepep_ll"}
    assert _resolves(t, "decode", _tuple(dp=16, moe_ep=16)) == both
    assert _resolves(t, "prefill", _tuple(dp=16, moe_ep=16)) == both


def test_generation_only_coverage_rejects_cross_node_decode(synth_systems_generation_only):
    """Generation collected ahead of context: a decode tuple must NOT resolve a
    generation-only comm backend. Its model would emit a FUSED context span
    whose (÷tp shared experts, router GEMM) weights are what
    base_backend._get_memory_usage sizes the worker from -- the same
    mis-pricing class the disagg-decode capture caught, in the other
    direction."""
    t = _synth_task("disagg")
    local = t.build_model_config(role="decode", parallel=_tuple(dp=8, moe_ep=8))
    assert local.moe_comm_backend is None
    with pytest.raises(PerfDataNotAvailableError, match=r"Cross-node EP.*moe_ep=16.*phase\(s\)=context"):
        t.build_model_config(role="decode", parallel=_tuple(dp=16, moe_ep=16))
    assert _resolves(t, "prefill", _tuple(dp=8, moe_ep=8)) is None
    # The search retains the default ladders, but the exact builder still
    # rejects unsupported cross-node tuples in those ladders.
    assert t._lists["decode"]["moe_ep_list"] == [1, 2, 4, 8, 16]
    assert all(_resolves(t, "decode", tup) is None for tup in t.iter_parallel("decode"))


# ---------------------------------------------------------------------------
# (b) no coverage -> fused defaults everywhere
# ---------------------------------------------------------------------------


def test_uncovered_model_keeps_fused_defaults():
    """Shipped h200_sxm/sglang carries no moe_a2a rows for the Qwen3 shape, so
    the task keeps the fused ladders."""
    t = _synth_task(
        system_name="h200_sxm",
        backend_version=get_latest_database_version(system="h200_sxm", backend="sglang"),
        total_gpus=8,
    )
    assert t._lists["agg"]["moe_ep_list"] == [1, 2, 4, 8, 16]
    assert t._lists["agg"]["num_gpu_list"] == [1, 2, 4, 8]  # capped to total_gpus=8
    assert all(_resolves(t, "agg", tup) is None for tup in t.iter_parallel("agg"))


# ---------------------------------------------------------------------------
# (c) shipped trtllm data -> nvlink_two_sided on both phases
# ---------------------------------------------------------------------------


def test_shipped_trtllm_nvfp4_resolves_nvlink_two_sided_both_phases():
    """gb200 ships both NVLink kernels; the two-sided spec wins by registry
    order where both cover an EP, and is the only one collected at ep=64."""
    database = get_database_view("gb200", "trtllm", "1.3.0rc10")
    both = {"context": "nvlink_two_sided", "generation": "nvlink_two_sided"}
    for moe_ep in (8, 64):
        mc = ModelConfig(
            attention_dp_size=moe_ep,
            moe_tp_size=1,
            moe_ep_size=moe_ep,
            moe_quant_mode=common.MoEQuantMode.nvfp4,
            gemm_quant_mode=common.GEMMQuantMode.nvfp4,
        )
        resolved = resolve_model_config_moe_comm(
            mc,
            model_path="deepseek-ai/DeepSeek-R1",
            backend_name="trtllm",
            database=database,
            required_phases=("context", "generation"),
        )
        assert resolved == both
        assert mc.num_gpus_per_node == 4  # GB200 NVL4 — not the 8-GPU HGX default


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
