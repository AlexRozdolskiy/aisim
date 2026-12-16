# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import importlib.metadata
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

APPLICATION_ROOT = Path(__file__).resolve().parents[2]


def test_core_metadata_is_cold_and_lazy_native_exports_retain_identity() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import aisim_core as core
from aisim_core import fpm_profile, quantization
blocked = ('aisim._runtime', 'aisim_core._native', 'aisim_core.sdk')
assert not any(name in sys.modules for name in blocked)
assert set(core.__all__) <= set(dir(core))
try:
    core.unknown_export
except AttributeError:
    pass
else:
    raise AssertionError('unknown native export must fail')
assert 'aisim._runtime' not in sys.modules
core.AicEngine
from aisim import _runtime
namespace = {}
exec('from aisim_core import *', namespace)
for name in core.__all__:
    assert namespace[name] is getattr(core, name)
    if name != '__version__':
        assert getattr(core, name) is getattr(_runtime, name)
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_canonical_core_exports_the_unified_native_types() -> None:
    core = importlib.import_module("aisim_core")
    runtime = importlib.import_module("aisim._runtime")

    for name in (
        "AicEngine",
        "RustForwardPassPerfModel",
        "engine_spec_schema_version",
        "gemm_quant_util_levels",
        "moe_quant_util_levels",
        "op_from_spec_json",
        "ops_json_from_ops",
        "resolve_op_sources_report_json",
        "table_view_attributes",
        "weights_ops_json",
    ):
        assert getattr(core, name) is getattr(runtime, name)
    assert core.__version__ == importlib.metadata.version("aisim")


def test_public_sdk_facade_and_explicit_modules_share_identity() -> None:
    sdk = importlib.import_module("aisim_core.sdk")
    engine = importlib.import_module("aisim_core.sdk.engine")

    assert sdk.compile_engine is engine.compile_engine


def test_aisim_owns_core_without_split_dependencies() -> None:
    aisim_core = importlib.import_module("aisim_core")
    requirements = importlib.metadata.requires("aisim") or []
    dependency_names = {Requirement(requirement).name for requirement in requirements}

    assert importlib.metadata.version("aisim") == aisim_core.__version__
    assert "aisim-core" not in dependency_names
    assert "aisimulate-core" not in dependency_names
    assert "aiconfigurator-core" not in dependency_names
    assert "dynamo" not in dependency_names
    assert "ai-dynamo" not in dependency_names


def test_native_binding_module_forwards_to_the_unified_runtime() -> None:
    runtime = importlib.import_module("aisim._runtime")
    compatibility_runtime = importlib.import_module("aisim_core._native")

    assert compatibility_runtime.AicEngine is runtime.AicEngine
    assert compatibility_runtime.RustForwardPassPerfModel is runtime.RustForwardPassPerfModel


def test_native_binding_wildcard_import_preserves_runtime_identity() -> None:
    runtime = importlib.import_module("aisim._runtime")
    compatibility_runtime = importlib.import_module("aisim_core._native")
    namespace: dict[str, object] = {}

    exec("from aisim_core._native import *", {}, namespace)

    assert set(namespace) == set(compatibility_runtime.__all__)
    for name in compatibility_runtime.__all__:
        assert namespace[name] is getattr(runtime, name)


def test_only_canonical_source_packages_remain() -> None:
    source = APPLICATION_ROOT / "src"
    # A checkout that ran an older revision may keep directories that hold only bytecode caches.
    packages = {
        path.name
        for path in source.iterdir()
        if path.is_dir() and any(child.name != "__pycache__" for child in path.iterdir())
    }
    assert packages == {"aisim", "aisim_core"}
    assert not (APPLICATION_ROOT / "aic-core").exists()


def test_legacy_import_namespaces_are_not_installed() -> None:
    # Run this in the clean wheel environment too: source-only absence is insufficient.
    assert importlib.util.find_spec("aiconfigurator") is None
    assert importlib.util.find_spec("aiconfigurator_core") is None


def test_removed_aisimulate_import_aliases_do_not_import() -> None:
    # AISim 0.15.0 is the last release that ships the `aisimulate` and `aisimulate_core` import aliases.
    # Run this in the clean wheel environment too. Modules are probed for the reason given below.
    for name in ("aisimulate.runner", "aisimulate.config", "aisimulate_core.sdk", "aisimulate_core._native"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)


def test_removed_sdk_alias_package_does_not_import() -> None:
    # AISim 0.15.0 is the last release that ships these aliases of the core SDK. Probe modules,
    # not packages: a source checkout that ran an older revision may keep directories that hold
    # only bytecode caches, and Python imports such a directory as an empty namespace package.
    for name in ("common", "perf_database", "models.base", "operations.gemm"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"aisim.sdk.{name}")


def test_resource_paths_belong_to_the_canonical_core() -> None:
    from importlib.resources import files

    core = files("aisim_core")
    assert (core / "systems" / "h200_sxm.yaml").is_file()
    # AISim distributes no model configuration: the list of what to download is the packaged resource.
    assert (core / "data" / "hf_model_manifest.json").is_file()
    assert (files("aisim") / "generator" / "config" / "deployment_config.yaml").is_file()
