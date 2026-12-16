# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import re
from collections import Counter
from pathlib import Path

import pytest
import yaml
from collector.case_generator import get_gemm_case_specs
from collector.framework_manifest import require_collector_runtime, resolve_op_runtime
from collector.op_plans import plan
from collector.trtllm.registry import REGISTRY
from collector.version_resolver import build_collections, resolve_module

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
MODEL = "nvidia/nemotron4-super-nvfp4-aggressive-nvsa-20261118"
OPS = ("gdp", "nvsa_context_module", "nvsa_generation_module", "nemotron_shortcut_moe")


@pytest.fixture(autouse=True)
def _model(monkeypatch):
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", MODEL)


@pytest.mark.parametrize("sm", [100, 103])
def test_model_plans(sm):
    gdp, context, generation, moe = (plan(op, "trtllm", sm) for op in OPS)
    assert [len(p.cases) for p in (gdp, context, generation, moe)] == [300, 1890, 1188, 6786]
    assert not any(p.removed for p in (gdp, context, generation, moe))
    assert {case.write_intermediate_state for case in gdp.cases if case.phase == "verify"} == {True}
    assert {case.write_intermediate_state for case in gdp.cases if case.phase != "verify"} == {False}
    assert {case.seq_len for case in context.cases} >= {2048, 2049}
    assert {case.seq_len for case in generation.cases} >= {2048, 2049}
    assert {case.verify_width for case in context.cases} == {1}
    assert {case.verify_width for case in generation.cases} == {1, 3}
    assert {(case.moe_tp_size, case.moe_ep_size) for case in moe.cases} >= {(1, 1), (1, 256), (32, 8)}
    assert Counter(runner for runs in moe.dispatches for runner in runs) == {
        "flashinfer_masked_nvfp4_eager": 3393,
        "flashinfer_masked_nvfp4_graph": 3393,
        "torch_grouped_mm_bf16": 3393,
    }
    assert len(moe.rows) == 351
    assert sum(len(row[1]) for row in moe.rows) == 10179


@pytest.mark.parametrize(("backend", "sm"), [("trtllm", 90), ("trtllm", 120), ("vllm", 100), ("sglang", 103)])
@pytest.mark.parametrize("op", OPS)
def test_native_cases_are_skipped_elsewhere(op, backend, sm):
    result = plan(op, backend, sm)
    assert not result.cases
    assert sum(region.cases for region in result.removed) > 0


def test_only_native_ops_activated_and_gemm_shapes_join_stock_plan():
    path = ROOT / "collector/cases/models/Nemotron4ForConditionalGeneration_cases.yaml"
    model = yaml.safe_load(path.read_text())
    assert model["include_base"] is False
    assert set(model["framework_specific_op_cases"]["trtllm"]) == set(OPS)
    shapes = {(case.n, case.k) for case in get_gemm_case_specs()}
    expected = {
        *((n, 5632) for n in (30880, 15440, 7720, 22528, 11264, 5632, 7168, 3584, 1792)),
        *((5632, k) for k in (2560, 1280, 640, 22528, 11264, 5632, 7168, 3584, 1792)),
        *((n, 5632) for n in (8192, 4096, 2048, 256, 128, 1536, 262272, 131136, 65568, 512)),
        *((5632, k) for k in (8192, 4096, 2048, 1536, 11264)),
        *((n, 2048) for n in (6144, 2048, 12288, 5632)),
        *((2048, k) for k in (6144, 8192)),
    }
    assert expected <= shapes


def test_model_runtime_and_stock_runtime_are_isolated():
    version = "1.4.0rc7.dev202612120007"
    runtime = require_collector_runtime("trtllm", version, requested_ops=set(OPS), model_path=MODEL)
    assert runtime.version == version
    assert runtime.source_commit is None
    assert runtime.image() == (
        "nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc7.dev202612120007"
        "@sha256:f490dbcd3693e407050f15045bab1f93c558617a823396f2db0fae6882687358"
    )
    assert resolve_op_runtime("trtllm", "gdp").version == "1.4.0rc2"
    native = [entry for entry in REGISTRY if entry.op in OPS]
    assert all(not entry.unverified and entry.unverified_sms == (100,) for entry in native)
    assert all(resolve_module(entry, "1.4.0rc2") is None for entry in native)
    assert all(resolve_module(entry, version) for entry in native)
    assert {entry["type"] for entry in build_collections(REGISTRY, "trtllm", version, list(OPS))} == set(OPS)
    with pytest.raises(RuntimeError, match="Nemotron Shortcut requires"):
        build_collections(REGISTRY, "trtllm", "1.4.0rc7", list(OPS))
    collections = build_collections(REGISTRY, "trtllm", "1.4.0rc2")
    assert not ({collection["type"] for collection in collections} & set(OPS))


@pytest.mark.parametrize(
    ("module", "required"),
    [
        (
            "collect_gdp",
            {
                "phase",
                "batch_size",
                "seq_len",
                "verify_width",
                "write_intermediate_state",
                "d_model",
                "d_conv",
                "num_heads",
                "num_groups",
                "head_v_dim",
                "head_k_dim",
                "num_householder",
                "latency",
                "model_name",
            },
        ),
        (
            "collect_nvsa_module",
            {
                "architecture",
                "kv_cache_dtype",
                "fmha_quant_mode",
                "num_heads",
                "num_kv_heads",
                "head_dim",
                "index_n_heads",
                "index_kv_heads",
                "index_head_dim",
                "verify_width",
                "index_topk",
                "batch_size",
                "seq_len",
                "prefix",
                "latency",
            },
        ),
        (
            "collect_nemotron_shortcut_moe",
            {
                "moe_dtype",
                "num_tokens",
                "hidden_size",
                "inter_size",
                "topk",
                "num_experts",
                "moe_tp_size",
                "moe_ep_size",
                "distribution",
                "default_eligible",
                "latency",
            },
        ),
    ],
)
def test_persisted_row_columns(module, required):
    source = (ROOT / f"collector/trtllm/{module}.py").read_text()
    tree = ast.parse(source)
    rows = [
        {key.value for key in node.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)}
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
    ]
    assert [row for row in rows if "latency" in row] == [required]
    calls = [
        node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "log_perf"
    ]
    assert len(calls) == 1
    assert {"kernel_source", "power_stats"} <= {kw.arg for kw in calls[0].keywords}
    rust_root = ROOT.parents[1] / "crates/core/src/perfmodel/perf_database"
    filename, start, end = {
        "collect_gdp": ("state_space.rs", "fn load_gdp_parquet(", "fn load_kda_parquet("),
        "collect_nvsa_module": ("nvsa.rs", "fn load(", "#[cfg(test)]"),
        "collect_nemotron_shortcut_moe": ("moe.rs", "fn load_moe_parquet(", "#[cfg(test)]"),
    }[module]
    rust = (rust_root / filename).read_text().split(start, 1)[1].split(end, 1)[0]
    read_columns = set(re.findall(r'reader\.col(?:_optional)?\("([^"]+)"\)', rust))
    supplied = required | {"framework", "version", "device", "op_name", "kernel_source", "power", "power_limit"}
    assert read_columns <= supplied
