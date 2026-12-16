# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the skip of a test whose model configuration AISim does not distribute and nobody supplied."""

import contextlib

import pytest

from aisim_core.sdk import hf_model_files, utils
from aisim_core.sdk.common import DefaultHFModels
from tests import private_configs

pytestmark = pytest.mark.unit

MODEL = "moonshotai/Kimi-K3"
NAME = "moonshotai--Kimi-K3_config.json"
UNLISTED = "org/unknown"


@pytest.fixture
def directory(tmp_path, monkeypatch):
    """An empty model configuration directory, as a local checkout has for the configurations not distributed."""
    monkeypatch.setenv("AICONFIGURATOR_MODEL_CONFIGS_PATH", str(tmp_path))
    return tmp_path


def test_the_reviewed_files_are_the_configurations_of_every_supported_model():
    configs = {name for name in private_configs.PRIVATE_CONFIG_NAMES if not name.endswith("_hf_quant_config.json")}
    models = {name.removesuffix("_config.json").replace("--", "/") for name in configs}
    assert DefaultHFModels <= models
    # These files had no default-model entry; the collector still reads them.
    assert models - DefaultHFModels == {
        "Qwen/Qwen3.5-122B-A10B",
        "mistralai/Mixtral-8x22B-v0.1",
        "mistralai/Mixtral-8x7B-v0.1",
        "moonshotai/Kimi-K2-Instruct",
    }


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(2, "No such file or directory", f"/checkout/model_configs/{NAME}"),
        ValueError(f"HuggingFace model {MODEL} is not cached in model_configs directory."),
        RuntimeError(f"compile_engine: ModelFileMissingError: offline (AISIM_DATA_OFFLINE=1): {MODEL}'s config.json"),
        SystemExit(f"error: no HF config for '{MODEL}'"),
        RuntimeError(f"worker failed: FileNotFoundError: [Errno 2] No such file or directory: '{NAME}'"),
        # pytest shortens the text of a failed assertion on a child process's output.
        AssertionError(f"assert 'expected' in 'Traceback (most recent call...model_configs/{NAME}\\n'"),
        AssertionError(f"assert 'expected' in 'predict failed: ModelFileMissingError: offline (...): moo...{MODEL}`'"),
        # A child process may download; a gated repository or a dead network refuses it.
        AssertionError(f"assert 'x' in 'HuggingFaceHTTPError: Failed to download {MODEL}'s config...uth login`'"),
    ],
    ids=[
        "missing-file",
        "not-pre-downloaded",
        "offline-cache",
        "no-local-config",
        "child-process",
        "shortened-traceback",
        "shortened-loader-message",
        "child-process-download-refused",
    ],
)
def test_an_error_about_a_configuration_that_is_not_supplied_is_recognized(directory, error):
    assert private_configs.missing_private_config(error) == NAME
    try:
        raise KeyError("outer") from error
    except KeyError as outer:
        assert private_configs.missing_private_config(outer) == NAME
    (directory / NAME).write_text("{}")
    assert private_configs.missing_private_config(error) is None  # supplied: the failure is the test's own


@pytest.mark.parametrize(
    "error",
    [
        AssertionError(f"{MODEL} predicts 3 ms"),
        ValueError(f"HuggingFace model {UNLISTED} is not cached in model_configs directory."),
        FileNotFoundError(2, "No such file or directory", "/checkout/model_configs/org--unknown_config.json"),
        ValueError(f"HuggingFace model {MODEL}-Finetune is not cached in model_configs directory."),
    ],
    ids=["other-failure", "unlisted-model", "unlisted-file", "longer-name"],
)
def test_any_other_error_is_left_alone(directory, error):
    assert private_configs.missing_private_config(error) is None


def test_a_test_can_require_a_configuration(directory):
    private_configs.require_model_config(UNLISTED)  # not a configuration the tests read from the directory
    with pytest.raises(pytest.skip.Exception, match=f"needs {NAME}"):
        private_configs.require_model_config(MODEL)
    (directory / NAME).write_text("{}")
    private_configs.require_model_config(MODEL)


def test_a_failure_after_a_swallowed_skip_is_that_missing_configuration(directory):
    hook = private_configs._skip_when_a_private_config_is_missing()
    next(hook)
    try:
        with contextlib.suppress(pytest.skip.Exception):  # as the engine does when it may fall back
            private_configs.require_model_config(MODEL)
        with pytest.raises(pytest.skip.Exception, match=f"needs {NAME}"):
            hook.throw(AssertionError("another estimator answered"))
    finally:
        private_configs._ASKED_AND_ABSENT.clear()  # this test's own outcome is not a missing configuration


def test_a_failure_without_a_missing_configuration_stays_a_failure(directory):
    hook = private_configs._skip_when_a_private_config_is_missing()
    next(hook)
    with pytest.raises(AssertionError, match="another estimator answered"):
        hook.throw(AssertionError("another estimator answered"))


def test_the_loader_skips_before_it_downloads_a_configuration_that_is_not_supplied(directory):
    with pytest.raises(pytest.skip.Exception, match=f"needs {NAME}"):
        utils._read_model_config_sources(MODEL, None)


@pytest.fixture(scope="module")
def transport_factory_of_a_module_fixture():
    return hf_model_files.make_transport


def test_a_module_fixture_downloads_no_configuration_either(transport_factory_of_a_module_fixture):
    # A module fixture that compiles an engine loads its configuration before any fixture of one test runs.
    assert isinstance(transport_factory_of_a_module_fixture(), private_configs._NoPrivateConfigDownload)
