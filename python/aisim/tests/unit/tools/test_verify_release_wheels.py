# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

VERIFY_RELEASE_WHEELS = Path(__file__).resolve().parents[3] / "tools" / "verify_release_wheels.py"


@pytest.fixture
def verifier():
    spec = importlib.util.spec_from_file_location("verify_release_wheels", VERIFY_RELEASE_WHEELS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_spica_scan_covers_all_archive_member_types(verifier):
    names = {
        "spica/",
        "spica/native.so",
        "spica/data/model.bin",
    }

    assert verifier._spica_entries(names) == [
        "spica/",
        "spica/data/model.bin",
        "spica/native.so",
    ]


def test_release_verifier_rejects_stale_spica_archive_member(verifier, monkeypatch, tmp_path):
    wheel = tmp_path / "aisim-1.2.0-py3-none-any.whl"
    required = {
        "aisim/generator/api.py",
        "aisim/logging_utils.py",
        "aisim_core/sdk/engine.py",
    }
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in required:
            archive.writestr(name, "")
        archive.writestr(
            "aisim-1.2.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: aisim\nVersion: 1.2.0\n",
        )
        archive.writestr("spica/data/model.bin", b"stale")

    monkeypatch.setattr(verifier, "_source_payloads", set)
    monkeypatch.setattr(sys, "argv", ["verify_release_wheels.py", str(tmp_path)])

    with pytest.raises(RuntimeError, match=r"removed Spica payload.*spica/data/model\.bin"):
        verifier.main()


def test_infra_scan_rejects_gap_skill_tool_dataset_report_and_web_payloads(verifier):
    names = {
        ".agents/skills/aisim-dev-replay-parity/SKILL.md",
        "aiconfigurator/datasets/private.json",
        "aiconfigurator/gap_analysis/pipeline.py",
        "aiconfigurator/reports/gap.html",
        "aiconfigurator/skills/helper.py",
        "aiconfigurator/tools/import.py",
        "datasets/source.csv",
        "reports/generated.json",
        "tools/private_helper.py",
        "vendor/datasets/source.csv",
        "vendor/reports/generated.json",
        "vendor/web/dashboard.js",
        "vendor/webapp/dashboard.js",
        "webapp/dashboard.js",
    }

    assert verifier._infra_entries(names) == sorted(names)


def test_source_payloads_hold_collector_files_and_no_released_config_adapter(verifier):
    payload = verifier._source_payloads()

    # The estimate-request adapter that wheels up to 0.15.0 shipped is a test fixture now.
    assert not any("sdk/config_adapter/" in name or "released_config_adapter" in name for name in payload)
    assert "collector/cases/base_ops/mla_module.yaml" in payload
    assert "collector/fpm_forward/runtime/fpm_exec.sh" in payload


def test_release_verifier_checks_packaged_legal_files(verifier, monkeypatch, tmp_path):
    wheel = tmp_path / "aisim-1.2.0-py3-none-any.whl"
    for name in verifier.LEGAL_FILES:
        (tmp_path / name).write_text(f"canonical {name}\n")
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in verifier.LEGAL_FILES:
            archive.writestr(
                f"aisim-1.2.0.dist-info/licenses/{name}",
                (tmp_path / name).read_bytes(),
            )

    monkeypatch.setattr(verifier, "PACKAGE_ROOT", tmp_path)
    verifier._verify_legal_files(wheel)


def test_release_verifier_rejects_missing_legal_file(verifier, monkeypatch, tmp_path):
    wheel = tmp_path / "aisim-1.2.0-py3-none-any.whl"
    (tmp_path / "LICENSE").write_text("canonical license\n")
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "aisim-1.2.0.dist-info/licenses/LICENSE",
            (tmp_path / "LICENSE").read_bytes(),
        )

    monkeypatch.setattr(verifier, "PACKAGE_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="expected one packaged THIRD_PARTY_NOTICES.md"):
        verifier._verify_legal_files(wheel)


def test_rust_crate_package_rejects_upper_payload(verifier, monkeypatch):
    result = subprocess.CompletedProcess(
        args=["cargo"],
        returncode=0,
        stdout="Cargo.toml\nsrc/lib.rs\naiconfigurator/sdk/config_adapter/api.py\n",
        stderr="",
    )
    monkeypatch.setattr(verifier.subprocess, "run", lambda *args, **kwargs: result)

    with pytest.raises(RuntimeError, match="config_adapter"):
        verifier._verify_rust_crate_package()


@pytest.mark.parametrize("root", ["datasets", "reports"])
def test_rust_crate_package_rejects_infra_roots(verifier, monkeypatch, root):
    result = subprocess.CompletedProcess(
        args=["cargo"],
        returncode=0,
        stdout=f"Cargo.toml\nsrc/lib.rs\n{root}/private.json\n",
        stderr="",
    )
    monkeypatch.setattr(verifier.subprocess, "run", lambda *args, **kwargs: result)

    with pytest.raises(RuntimeError, match=root):
        verifier._verify_rust_crate_package()


@pytest.mark.parametrize("package", ["aiconfigurator", "aiconfigurator_core", "aisim/sdk"])
def test_release_verifier_rejects_removed_import_packages(verifier, tmp_path, package):
    wheel = tmp_path / "aisim-1.2.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{package}/__init__.py", "")
        archive.writestr(
            "aisim-1.2.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: aisim\nVersion: 1.2.0\n",
        )
    with pytest.raises(RuntimeError, match="removed legacy import packages"):
        verifier._verify_wheel(wheel, set())


PIN = '{"repo_id": "ai-dynamo/aisim-data", "revision": "' + "a" * 40 + '"}'


def _release_wheel(tmp_path, verifier, *, pin=PIN, extra=()):
    """A wheel with the whole required payload, legal files, native marker and SBOM; operation data only as asked."""
    wheel = tmp_path / "aisim-1.2.0-py3-none-any.whl"
    for name in verifier.LEGAL_FILES:
        (tmp_path / name).write_text(f"canonical {name}\n")
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in (
            "aisim/__init__.py",
            "aisim_core/__init__.py",
            "aisim/generator/api.py",
            "aisim_core/_native.py",
            "aisim_core/_native.pyi",
            "aisim_core/sdk/engine.py",
            "aisim_core/systems/h100_sxm.yaml",
            "aisim/_runtime.abi3.so",
            "aisim-1.2.0.dist-info/sboms/core.cdx.json",
            *extra,
        ):
            archive.writestr(name, "")
        if pin is not None:
            archive.writestr("aisim_core/data/op_latency_pin.json", pin)
        archive.writestr("aisim-1.2.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: aisim\nVersion: 1.2.0\n")
        for name in verifier.LEGAL_FILES:
            archive.writestr(f"aisim-1.2.0.dist-info/licenses/{name}", (tmp_path / name).read_bytes())
    return wheel


def test_release_verifier_accepts_a_wheel_with_the_pin_and_no_operation_data(verifier, monkeypatch, tmp_path):
    wheel = _release_wheel(
        tmp_path,
        verifier,
        extra=["aisim/config_adapter.py", "aisim/config_adapter/config/server_knob_groups.yaml"],
    )
    monkeypatch.setattr(verifier, "PACKAGE_ROOT", tmp_path)
    assert "aisim_core/data/op_latency_pin.json" in verifier._verify_wheel(wheel, set())


@pytest.mark.parametrize(
    "retired",
    [
        "aisim/sdk/config_adapter/",
        "aisim/sdk/config_adapter/schemas/estimate-request-v1.schema.json",
        "aisim/sdk/config_adapter/native.so",
        "aisim/sdk/inference_session.py",
        "aisim/sdk/moe_comm_resolver.py",
        "aisim/sdk/pareto_analysis.py",
        "aisim/sdk/picking.py",
        "aisim/sdk/predict.py",
        "aisim/sdk/predictor.py",
        "aisim/sdk/speculative.py",
        "aisim/sdk/sweep.py",
        "aisim/sdk/task_v1_compat.py",
        "aisim/sdk/task_v2.py",
        "aisim/generator/module_bridge.py",
        "aisim/generator/enumerate.py",
    ],
)
def test_release_verifier_rejects_retired_aic_archive_members(verifier, monkeypatch, tmp_path, retired):
    wheel = _release_wheel(tmp_path, verifier, extra=[retired])
    monkeypatch.setattr(verifier, "PACKAGE_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="retired AIC payload") as exc:
        verifier._verify_wheel(wheel, set())
    assert retired in str(exc.value)


def test_release_verifier_rejects_packaged_operation_data(verifier, monkeypatch, tmp_path):
    wheel = _release_wheel(tmp_path, verifier, extra=["aisim_core/systems/data/h200_sxm/gemm/vllm/1/gemm_perf.parquet"])
    monkeypatch.setattr(verifier, "PACKAGE_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="must come from the pinned dataset"):
        verifier._verify_wheel(wheel, set())


def test_release_verifier_rejects_a_packaged_model_configuration(verifier, monkeypatch, tmp_path):
    # A file restored into a checkout for the tests (scripts/ci/private_test_configs.py) must never reach a wheel.
    wheel = _release_wheel(tmp_path, verifier, extra=["aisim_core/model_configs/org--model_config.json"])
    monkeypatch.setattr(verifier, "PACKAGE_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="model configuration files must not be packaged"):
        verifier._verify_wheel(wheel, set())


def test_release_verifier_requires_the_op_latency_pin(verifier, monkeypatch, tmp_path):
    wheel = _release_wheel(tmp_path, verifier, pin=None)
    monkeypatch.setattr(verifier, "PACKAGE_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="missing the op-latency dataset pin"):
        verifier._verify_wheel(wheel, set())


@pytest.mark.parametrize(
    "pin",
    [
        "not json",
        "[]",
        '{"repo_id": "o/n"}',
        '{"repo_id": "o/n", "revision": "main"}',
        '{"repo_id": "", "revision": "' + "a" * 40 + '"}',
    ],
)
def test_release_verifier_rejects_a_pin_that_is_not_a_repository_and_full_sha(verifier, monkeypatch, tmp_path, pin):
    wheel = _release_wheel(tmp_path, verifier, pin=pin)
    monkeypatch.setattr(verifier, "PACKAGE_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="op_latency_pin.json must"):
        verifier._verify_wheel(wheel, set())
