# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware lookup must stay offline and independent of earlier operation queries."""

import os

import pytest

from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
from aisim_core.sdk import perf_database

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def no_default_dataset(monkeypatch):
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: pytest.fail("opened the operation dataset"))


def test_hardware_roots_do_not_depend_on_an_earlier_default_lookup(monkeypatch, tmp_path):
    packaged = [os.fspath(PACKAGED_SYSTEMS_DIR)]
    assert perf_database.hardware_systems_paths() == packaged
    with monkeypatch.context() as patch:
        patch.setattr(perf_database, "_default_systems_path", lambda: str(tmp_path))
        assert perf_database.get_systems_paths() == [str(tmp_path)]
    assert perf_database.explicit_systems_paths() is None
    assert perf_database.hardware_systems_paths() == packaged


def test_hardware_roots_keep_sdk_precedence_and_packaged_fallback(tmp_path, monkeypatch):
    sdk, env = tmp_path / "sdk", tmp_path / "env"
    sdk.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(env))
    assert perf_database.hardware_systems_paths() == [str(env), os.fspath(PACKAGED_SYSTEMS_DIR)]
    perf_database.set_systems_paths([str(sdk), str(sdk / "."), os.fspath(PACKAGED_SYSTEMS_DIR)])
    assert perf_database.hardware_systems_paths() == [str(sdk), os.fspath(PACKAGED_SYSTEMS_DIR)]
    perf_database.restore_systems_paths(None)
    assert perf_database.hardware_systems_paths() == [str(env), os.fspath(PACKAGED_SYSTEMS_DIR)]


def test_empty_environment_root_is_rejected(monkeypatch):
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", "")
    with pytest.raises(ValueError, match="nonempty strings"):
        perf_database.hardware_systems_paths()


@pytest.mark.parametrize("sdk_default", [False, True])
def test_environment_default_names_a_literal_hardware_directory(tmp_path, monkeypatch, sdk_default):
    monkeypatch.chdir(tmp_path)
    hardware = tmp_path / "default"
    hardware.mkdir()
    # Half the packaged H200 memory: choosing the packaged spec would expose
    # twice the physical memory to capacity inference.
    memory_bytes = 141 * 1024**3 // 2
    (hardware / "h200_sxm.yaml").write_text(f"gpu: {{mem_capacity: {memory_bytes}}}\nnode: {{num_gpus_per_node: 8}}\n")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", "default")
    if sdk_default:
        monkeypatch.setattr(
            "aisim_core.data.default_systems.is_resolved_default_systems_path",
            lambda root: root == str(PACKAGED_SYSTEMS_DIR),
        )
        with monkeypatch.context() as patch:
            patch.setattr(perf_database, "_default_systems_path", lambda: str(PACKAGED_SYSTEMS_DIR))
            perf_database.set_systems_paths("default")
    assert perf_database.hardware_systems_paths() == [str(hardware), os.fspath(PACKAGED_SYSTEMS_DIR)]
    assert perf_database.load_hardware_spec("h200_sxm")["gpu"]["mem_capacity"] == memory_bytes


def test_sdk_reset_restores_environment_without_resolving_default(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path / "environment"))
    perf_database.set_systems_paths([str(sdk)])
    perf_database.set_systems_paths(None)
    assert perf_database.explicit_systems_paths() is None
    assert perf_database.hardware_systems_paths() == [str(tmp_path / "environment"), os.fspath(PACKAGED_SYSTEMS_DIR)]

    # The SDK default marker follows the current environment even when its
    # earlier expansion came from another cache. A concrete path stays pinned.
    with monkeypatch.context() as patch:
        patch.setattr(perf_database, "_default_systems_path", lambda: str(tmp_path))
        perf_database.set_systems_paths("default")
    assert perf_database.explicit_systems_paths() == [str(tmp_path)]
    assert perf_database.hardware_systems_paths() == [str(tmp_path / "environment"), os.fspath(PACKAGED_SYSTEMS_DIR)]
    perf_database.set_systems_paths([str(tmp_path)])
    assert perf_database.hardware_systems_paths() == [str(tmp_path), os.fspath(PACKAGED_SYSTEMS_DIR)]


def test_fresh_hardware_read_preserves_prediction_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    path = tmp_path / "b200_sxm.yaml"
    path.write_text("gpu: {mem_capacity: 200000000000}\nnode: {num_gpus_per_node: 8}\n")
    prediction_spec = perf_database.load_system_spec("b200_sxm", [str(tmp_path)])
    path.write_text("gpu: {mem_capacity: 200000000000}\nnode: {num_gpus_per_node: 4}\n")
    assert perf_database.load_hardware_spec("b200_sxm")["node"]["num_gpus_per_node"] == 4
    assert perf_database.load_system_spec("b200_sxm", [str(tmp_path)]) is prediction_spec
    assert prediction_spec["node"]["num_gpus_per_node"] == 8


@pytest.mark.parametrize("configured", ["default", "default,", ", default, ,", ["default", None]])
def test_default_tokens_preserve_environment_hardware_precedence(tmp_path, monkeypatch, configured):
    default = tmp_path / "default"
    default.mkdir()
    environment = tmp_path / "environment"
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(environment))
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: str(default))
    monkeypatch.setattr(
        "aisim_core.data.default_systems.is_resolved_default_systems_path", lambda root: root == str(default)
    )
    perf_database.set_systems_paths(configured)
    assert perf_database.get_systems_paths() == [str(default)]
    assert perf_database.hardware_systems_paths() == [str(environment), os.fspath(PACKAGED_SYSTEMS_DIR)]
