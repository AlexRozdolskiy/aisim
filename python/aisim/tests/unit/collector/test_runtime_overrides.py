# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checked-in hash-bound vLLM runtime overrides resolve exactly and gate the collector modules."""

import hashlib
import re
from pathlib import Path

import pytest

from collector.framework_manifest import (
    RUNTIME_MANIFEST_ENV,
    RUNTIME_MANIFEST_SHA256_ENV,
    require_collector_runtime,
)
from collector.version_resolver import _check_compat

pytestmark = pytest.mark.unit

COLLECTOR = Path(__file__).resolve().parents[3] / "collector"
OVERRIDES = COLLECTOR / "runtime_overrides"

# (file, exact installed version the override pins, image tag prefix)
CASES = [
    ("vllm_0.33.0_hopper.yaml", "0.33.0", "vllm/vllm-openai:v0.33.0@sha256:"),
    (
        "vllm_0.33.0rc1_nightly_blackwell.yaml",
        "0.33.0rc1.dev806+ga2bcb5657.d20261105",
        "vllm/vllm-openai:cu134-nightly-a2bcb5657a881a002e79d0adab3c6b5e39436121@sha256:",
    ),
]
# Collector modules the DeepSeek-V4.1 cells collect with, which declare the ported versions.
PORTED_MODULES = ("collect_moe", "collect_gemm", "collect_mhc_module", "collect_dsv4_attn")


def _use(monkeypatch, name):
    path = OVERRIDES / name
    monkeypatch.setenv(RUNTIME_MANIFEST_ENV, str(path))
    monkeypatch.setenv(RUNTIME_MANIFEST_SHA256_ENV, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize(("name", "version", "image"), CASES)
def test_override_resolves_the_exact_runtime(monkeypatch, name, version, image):
    _use(monkeypatch, name)
    runtime = require_collector_runtime("vllm", version, requested_ops={"moe"})
    assert runtime.version == version
    assert runtime.image().startswith(image)
    assert re.fullmatch(r"[0-9a-f]{40}", runtime.source_commit)


@pytest.mark.parametrize(("name", "version", "image"), CASES)
def test_override_refuses_any_other_installed_build(monkeypatch, name, version, image):
    _use(monkeypatch, name)
    with pytest.raises(RuntimeError, match="collector requires exactly"):
        require_collector_runtime("vllm", "0.32.0", requested_ops={"moe"})


def test_nightly_override_pins_the_local_build(monkeypatch):
    _use(monkeypatch, CASES[1][0])
    with pytest.raises(RuntimeError, match="collector requires exactly"):
        require_collector_runtime("vllm", "0.33.0rc1.dev806+gdeadbeef0", requested_ops={"moe"})
    # The same commit without the build-date suffix is a different local build.
    with pytest.raises(RuntimeError, match="collector requires exactly"):
        require_collector_runtime("vllm", "0.33.0rc1.dev806+ga2bcb5657", requested_ops={"moe"})


def test_override_with_a_wrong_digest_is_refused(monkeypatch):
    monkeypatch.setenv(RUNTIME_MANIFEST_ENV, str(OVERRIDES / CASES[0][0]))
    monkeypatch.setenv(RUNTIME_MANIFEST_SHA256_ENV, "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 differs"):
        require_collector_runtime("vllm", "0.33.0", requested_ops={"moe"})


@pytest.mark.parametrize("module", PORTED_MODULES)
def test_ported_modules_accept_both_runtimes_and_still_reject_older_ones(module):
    declared = re.search(r'^__compat__ = "([^"]+)"', (COLLECTOR / "vllm" / f"{module}.py").read_text(), re.M)
    assert declared is not None
    for _, version, _ in CASES:
        assert _check_compat(declared.group(1), version)
    assert _check_compat(declared.group(1), "0.32.0")
    assert not _check_compat(declared.group(1), "0.31.0")
