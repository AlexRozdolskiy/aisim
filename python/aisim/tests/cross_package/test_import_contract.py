# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Includes changes adapted from:
# https://github.com/ai-dynamo/aiconfigurator/blob/6290c161a354da5250c391bd43372b2e9c6f4a51/tests/cross_package/test_import_contract.py

"""Module map, shared types and public surface of the estimator SDK."""

from __future__ import annotations

import ast
import importlib
import importlib.resources
import inspect
import json
import pickle
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "name",
    [
        "validate_afd_attention_tp",
        "resolve_afd_parallelism",
        "validate_afd_model_shape",
        "resolve_execution_quantization",
    ],
)
def test_native_afd_stub_matches_runtime_signature(name):
    from aisim_core import _native

    declarations = ast.parse(Path(_native.__file__).with_suffix(".pyi").read_text())
    declaration = next(node for node in declarations.body if isinstance(node, ast.FunctionDef) and node.name == name)
    positional = declaration.args.posonlyargs + declaration.args.args
    defaults = [inspect.Parameter.empty] * (len(positional) - len(declaration.args.defaults)) + [
        ast.literal_eval(default) for default in declaration.args.defaults
    ]
    expected = [
        inspect.Parameter(
            arg.arg,
            inspect.Parameter.POSITIONAL_ONLY
            if index < len(declaration.args.posonlyargs)
            else inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=default,
        )
        for index, (arg, default) in enumerate(zip(positional, defaults, strict=True))
    ]
    expected.extend(
        inspect.Parameter(
            arg.arg,
            inspect.Parameter.KEYWORD_ONLY,
            default=inspect.Parameter.empty if default is None else ast.literal_eval(default),
        )
        for arg, default in zip(declaration.args.kwonlyargs, declaration.args.kw_defaults, strict=True)
    )
    assert inspect.signature(getattr(_native, name)) == inspect.Signature(expected)


CORE_SDK_LEAF_MODULES = [
    "attention_lanes",
    "backends.base_backend",
    "backends.factory",
    "backends.sglang_backend",
    "backends.trtllm_backend",
    "backends.vllm_backend",
    "backends.vllm_backend_xpu",
    "common",
    "deepseek_v41",
    "config",
    "config_builders",
    "engine",
    "engine_table_view",
    "errors",
    "fpm_profile",
    "fpm_config",
    "fpm_dataset",
    "fpm_identity",
    "fpm_learned",
    "fpm_model_metadata",
    "glm53flash",
    "hf_model_files",
    "inference_summary",
    "memory.deepseek_v4",
    "memory.kimi_k3",
    "memory.kv_cache",
    "memory.nemotron_shortcut",
    "memory.state",
    "memory.vllm_registry",
    "models.afd",
    "models.base",
    "models.blocks.moe",
    "models.blocks.vit",
    "models.deepseek",
    "models.deepseek_v32",
    "models.deepseek_v4",
    "models.deepseek_v41",
    "models.gemma4",
    "models.glm53flash",
    "models.gpt",
    "models.helpers",
    "models.hybrid_moe",
    "models.kimi_k3",
    "models.kimi_k31_allreduce",
    "models.kimi_k31_moe",
    "models.llama",
    "models.minimax_m3",
    "models.mistral3",
    "models.moe",
    "models.muse_glimmer",
    "models.nemotron_h",
    "models.nemotron_nas",
    "models.nemotron_shortcut",
    "models.qwen35",
    "models.qwen3vl",
    "models.qwen4_exp",
    "models.step3p7",
    "models.vit_ops",
    "nemotron_shortcut",
    "operations.attention",
    "operations.base",
    "operations.communication",
    "operations.dsa",
    "operations.dsv4",
    "operations.elementwise",
    "operations.embedding",
    "operations.fpm_forward",
    "operations.gemm",
    "operations.mamba",
    "operations.mla",
    "operations.moe",
    "operations.moe_comm",
    "operations.msa",
    "operations.nvsa",
    "operations.overlap",
    "operations.util_empirical",
    "parallel_lists",
    "perf_database",
    # perf_interp.* retired with the Python per-call query stack (#1357 PR-5):
    # per-op interpolation lives in the compiled engine.
    "performance_result",
    "rust_engine_step",
    "speculation.base",
    "speculation.dense_draft",
    "speculation.dflash",
    "speculation.draft_model",
    "speculation.dspark",
    "speculation.eagle",
    "speculation.materialize",
    "speculation.mtp",
    "speculation.ngram",
    "step_estimate",
    "system_spec",
    "utils",
    "version_policy",
    "work_delta.field",
    "work_delta.planner",
    "work_delta.solver",
]


def _discover_python_leaves(root: object, prefix: str = "") -> set[str]:
    """Return import suffixes for every non-package Python module below root."""
    modules: set[str] = set()
    for child in root.iterdir():
        if child.name == "__pycache__":
            continue
        if child.is_dir():
            modules.update(_discover_python_leaves(child, f"{prefix}{child.name}."))
        elif child.name.endswith(".py") and child.name != "__init__.py":
            modules.add(f"{prefix}{child.name.removesuffix('.py')}")
    return modules


def test_import_contract_covers_every_core_sdk_leaf() -> None:
    """A new core SDK module must be added to the frozen module map above."""
    core_sdk_root = importlib.resources.files("aisim_core.sdk")

    assert set(CORE_SDK_LEAF_MODULES) == _discover_python_leaves(core_sdk_root)


@pytest.mark.parametrize("module_suffix", CORE_SDK_LEAF_MODULES)
def test_core_sdk_leaf_module_imports(module_suffix: str) -> None:
    """Every module of the frozen map imports by its ``aisim_core.sdk`` path."""
    name = f"aisim_core.sdk.{module_suffix}"

    assert importlib.import_module(name).__name__ == name


def test_fpm_profile_imports_share_types_and_pickles() -> None:
    """All public profile imports must share the canonical classes and state."""
    canonical = importlib.import_module("aisim_core.sdk.fpm_profile")
    lightweight = importlib.import_module("aisim.fpm_profile")
    core_types = importlib.import_module("aisim_core.fpm_profile")

    for name in ("FpmModelProfile", "FpmDeploymentProfile", "FpmResourceProfile"):
        assert getattr(canonical, name) is getattr(lightweight, name)
        assert getattr(canonical, name) is getattr(core_types, name)
        sdk_global = f"caisim_core.sdk.fpm_profile\n{name}\n.".encode()
        assert pickle.loads(sdk_global) is getattr(lightweight, name)
        assert pickle.loads(f"caisim.fpm_profile\n{name}\n.".encode()) is getattr(core_types, name)
    assert canonical.load_fpm_profile is lightweight.load_fpm_profile


@pytest.mark.parametrize(
    "name", ["GEMMQuantMode", "MoEQuantMode", "FMHAQuantMode", "KVCacheQuantMode", "CommQuantMode", "QuantMapping"]
)
def test_quantization_exports_preserve_shared_types_and_pickles(name: str) -> None:
    from aisim import quantization
    from aisim_core import quantization as core_quantization
    from aisim_core.sdk import common

    shared = getattr(quantization, name)
    assert getattr(common, name) is shared
    assert getattr(core_quantization, name) is shared
    # Pickle GLOBAL references resolve through the SDK re-exports.
    assert pickle.loads(f"caisim_core.sdk.common\n{name}\n.".encode()) is shared
    assert pickle.loads(f"caisim.quantization\n{name}\n.".encode()) is shared
    if name != "QuantMapping":
        for member in shared:
            assert pickle.loads(pickle.dumps(member)) is member
            value = pickle.loads(pickle.dumps(member.value))
            assert type(value) is quantization.QuantMapping
            assert value == member.value


def test_fpm_profile_instances_load_and_compile(tmp_path: Path) -> None:
    """Profiles created through the SDK module must reach native compilation."""
    from aisim_core.sdk import engine
    from aisim_core.sdk.fpm_profile import FpmModelProfile, load_fpm_profile

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"architectures": ["ImportContractDecoderForCausalLM"]}))
    profile = FpmModelProfile.model_validate(
        {
            "schema_version": 1,
            "model": str(checkpoint),
            "model_revision": "import-contract-fixture-v1",
            "architecture": "ImportContractDecoderForCausalLM",
            "context_length": 4096,
            "num_experts": 0,
            "provenance": "Synthetic metadata for import compatibility; not a GPU measurement.",
            "deployments": [
                {
                    "system": "test_gpu",
                    "backend": "vllm",
                    "backend_version": "0.25.1",
                    "tp": 1,
                    "dp": 1,
                    "moe_tp": 1,
                    "moe_ep": 1,
                    "gemm_quant_mode": "fp8",
                    "moe_quant_mode": "fp8",
                    "fmha_quant_mode": "fp8",
                    "comm_quant_mode": "half",
                    "kv_cache_dtype": "fp8",
                    "resources": {
                        "weights_bytes": 100,
                        "activations_bytes": 20,
                        "runtime_overhead_bytes": 30,
                        "comm_overhead_bytes": 50,
                        "kv_bytes_per_token": 10,
                        "cache_layout": "linear",
                        "max_num_tokens": 8192,
                        "max_batch_size": 256,
                        "provenance": "Synthetic rank-local resource bounds; excludes CUDA graphs.",
                    },
                }
            ],
        }
    )

    loaded = load_fpm_profile(profile)
    assert type(loaded) is FpmModelProfile
    assert loaded.model_dump() == profile.model_dump()

    canonical = json.loads(
        engine.aisim_core.RustForwardPassPerfModel.normalize_config(
            json.dumps(
                {
                    "model": profile.model,
                    "system": "test_gpu",
                    "backend": "vllm",
                    "backend_version": "0.25.1",
                    "worker_type": "aggregated",
                    "estimation_mode": "fpm_interpolation",
                    "fpm_profile": profile.model_dump(mode="json"),
                }
            )
        )
    )
    assert canonical["fpm_profile"] == loaded.model_dump(mode="json")
    assert canonical["estimator_config"]["fpm_interpolation"]["method"] == "direct"
    compiled = engine.compile_engine(
        profile.model,
        "test_gpu",
        "vllm",
        "0.25.1",
        systems_path=str(tmp_path),
        forward_model="fpm",
        fpm_profile=profile,
        fpm_interpolation=canonical["estimator_config"]["fpm_interpolation"]["method"],
    )
    assert isinstance(compiled, bytes)
    assert compiled


def test_memory_package_patch_reaches_kv_cache() -> None:
    """Patching a KV-capacity name on the package must reach kv_cache's callers."""
    kv_cache = importlib.import_module("aisim_core.sdk.memory.kv_cache")

    with patch("aisim_core.sdk.memory.get_model") as mocked:
        assert kv_cache.get_model is mocked

    assert kv_cache.get_model is not mocked


def test_operations_baseline_exports_survive() -> None:
    """Frozen baseline of the public ``operations`` surface.

    This literal list pins the surface as of the Python engine-step
    retirement (#1521): removing a name from it is a public-SDK break and
    must be a deliberate, reviewed edit here — after a deprecation window —
    never a side effect.
    """
    baseline = {
        # (Mamba2 removed deliberately: the deprecated composite's window
        #  closed with the deprecation-cleanup PR.)
        # (AFDTransfer/AFDCombine excluded: the AFD comm ops are native Rust
        #  `Op` variants — schema 22 — not Python ops.)
        "FPMForwardOp",
        "Mamba2Kernel",
        "GDNKernel",
        "KDAKernel",
        "GEMM",
        "MoE",
        "ContextAttention",
        "GenerationAttention",
        "ContextMLA",
        "GenerationMLA",
        "CustomAllReduce",
        "MoEAllToAll",
        "Embedding",
        "ElementWise",
        "P2P",
    }
    operations = importlib.import_module("aisim_core.sdk.operations")
    exported = set(operations.__all__)
    missing = baseline - exported
    assert not missing, f"public operations exports removed without a deprecation window: {sorted(missing)}"
    for name in sorted(baseline):
        assert getattr(operations, name) is not None


def test_fpm_forward_op_keeps_legacy_constructor_layout() -> None:
    """Baseline signature pin for the exported ``FPMForwardOp``.

    The legacy layout is ``(phase, model_config, model_path, sol_fn=None,
    weight_bytes=0.0, sol_ops=None)``. The ``sol_fn`` slot is retired but
    keeps its position so positional ``weight_bytes``/``sol_ops`` callers
    keep their meaning; passing a callback raises a targeted migration
    error instead of silently rebinding parameters.
    """
    import inspect

    from aisim_core.sdk.operations import FPMForwardOp

    signature = inspect.signature(FPMForwardOp.__init__)
    positional = [name for name, param in signature.parameters.items() if param.kind != inspect.Parameter.KEYWORD_ONLY]
    assert positional == ["self", "phase", "model_config", "model_path", "sol_fn", "weight_bytes", "sol_ops"]
    assert signature.parameters["execution"].kind == inspect.Parameter.KEYWORD_ONLY


def test_speculation_package_resolves_the_scheme_class_of_its_leaf_module() -> None:
    speculation = importlib.import_module("aisim_core.sdk.speculation")
    mtp = importlib.import_module("aisim_core.sdk.speculation.mtp")

    assert speculation.get_spec_scheme_cls("mtp") is mtp.MTPScheme
