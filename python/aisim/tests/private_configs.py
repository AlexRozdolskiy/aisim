# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skip a test that needs a model configuration when the file is not supplied.

AISim distributes no model configuration, so the repository holds no configuration file. Full CI restores
reviewed copies from Actions secrets (``scripts/ci/private_test_configs.py``); a local run or a fork usually has
none. A test that reads one then fails on the missing file, or downloads it from Hugging Face once per test. The
hooks and the fixture here turn exactly those outcomes into a skip that names the file, so the test process
downloads none and reports what it could not check, while Full CI runs every test. Any other failure is left
alone. A child process that a test starts is outside the fixture: it may download a public configuration.

The package and repository ``conftest.py`` files register these names.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Generator, Iterable
from pathlib import Path

import pytest

from aisim_core.sdk import hf_model_files, utils
from aisim_core.sdk.common import DefaultHFModels

_MANIFEST = Path(__file__).resolve().parents[3] / "scripts/ci/private_test_configs.json"
# Longest first: a name never hides a longer one that contains it.
PRIVATE_CONFIG_NAMES = tuple(
    sorted((entry["name"] for entry in json.loads(_MANIFEST.read_text())["files"]), key=len, reverse=True)
)
# What the loader says when it finds no configuration for a model, wherever the message ends up.
_NO_CONFIG_FOR_A_MODEL = (
    "is not cached in model_configs directory",
    "ModelFileMissingError",
    "offline (",
    "no HF config for",
    "No config.json for",  # the collector, which reads the checkout and the download but never the network
    "Failed to download",  # a child process that may download, for a repository that refuses the request
)
# Every model the tests read from a file: the supported ones, and the few whose file the reviewed copies hold
# although the roster does not list the model.
_FILE_MODELS = {
    name.removesuffix("_config.json").replace("--", "/", 1)
    for name in PRIVATE_CONFIG_NAMES
    if not name.endswith("_hf_quant_config.json")
}
# Longest first and not followed by more of a name: zai-org/GLM-5.3 is not zai-org/GLM-5.3-Flash.
_MODELS = tuple(
    (model, re.compile(re.escape(model) + r"(?![\w-]|\.\w)"))
    for model in sorted(DefaultHFModels | _FILE_MODELS, key=len, reverse=True)
)


def _config_name(model: str) -> str:
    return f"{model.replace('/', '--')}_config.json"


def _supplied(name: str) -> bool:
    return (utils._get_model_config_path() / name).is_file()


def _missing_private_config(text: str) -> str | None:
    """The absent private configuration that an error message reports.

    A missing file names the configuration, and the loader names the model. The engine, a command-line exit, a
    child process and the text pytest writes for a failed assertion pass either on inside another error, often
    shortened, so the text counts whatever the class of the error that carries it.
    """
    for name in PRIVATE_CONFIG_NAMES:
        if name in text and not _supplied(name):
            return name
    if any(marker in text for marker in _NO_CONFIG_FOR_A_MODEL):
        for model, named in _MODELS:
            if named.search(text) and not _supplied(_config_name(model)):
                return _config_name(model)
    return None


def missing_private_config(error: BaseException | None) -> str | None:
    """The absent private configuration behind ``error`` or one of the errors it was raised from."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if name := _missing_private_config(str(error)):
            return name
        error = error.__cause__ or error.__context__
    return None


def skip_reason(name: str) -> str:
    return (
        f"needs {name}, a model configuration AISim does not distribute; "
        "scripts/ci/private_test_configs.py restores it where it is available"
    )


# The configurations the running test asked for and did not get. A caller between the loader and the test, such
# as the engine when it may fall back to another estimator, can swallow the skip. The test then fails on what
# came instead, and that failure is the same missing file.
_ASKED_AND_ABSENT: list[str] = []


def _skip_for(name: str) -> None:
    _ASKED_AND_ABSENT.append(name)
    pytest.skip(skip_reason(name))


def _absent(model: str) -> bool:
    """Whether the configuration of ``model`` is one the tests read from the directory and nobody supplied."""
    return _config_name(model) in PRIVATE_CONFIG_NAMES and not _supplied(_config_name(model))


def require_model_config(model: str) -> None:
    """Skip the calling test unless the configuration of ``model`` was restored.

    For a test that reads the configuration in a way the hooks cannot see, such as one that fails on purpose when
    the loader reaches the network.
    """
    if _absent(model):
        _skip_for(_config_name(model))


def require_private_configs() -> None:
    """Skip the calling test unless every configuration the tests read was restored.

    For a test that counts or lists what the model configuration directory holds.
    """
    for name in sorted(PRIVATE_CONFIG_NAMES):
        if not _supplied(name):
            pytest.skip(skip_reason(name))


def available_models(models: Iterable[str]) -> set[str]:
    """The models among ``models`` whose configuration was restored, and those the tests never read from a file.

    For a test that checks a list of models against the model configuration directory.
    """
    return {model for model in models if not _absent(model)}


@pytest.fixture
def needs_model_config() -> Callable[[str], None]:
    """``require_model_config`` for a test outside the package tests, which cannot import this module."""
    return require_model_config


def _skip_when_a_private_config_is_missing() -> Generator[None, object, object]:
    try:
        return (yield)
    # A command-line entry point exits on the error it reports, and pytest.raises fails when nothing was raised.
    except (Exception, SystemExit, pytest.fail.Exception) as error:
        if name := missing_private_config(error) or next(iter(_ASKED_AND_ABSENT), None):
            pytest.skip(skip_reason(name))
        raise


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, object, object]:
    _ASKED_AND_ABSENT.clear()
    return (yield from _skip_when_a_private_config_is_missing())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    return (yield from _skip_when_a_private_config_is_missing())


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Generator[None, pytest.CollectReport, object]:
    """A test module that reads a private configuration while it is imported is skipped as a whole."""
    report = yield
    if report.failed and (name := _missing_private_config(str(report.longrepr))):
        report.outcome = "skipped"
        report.longrepr = (str(collector.path), 0, f"Skipped: {skip_reason(name)}")
    return report


class _NoPrivateConfigDownload:
    """A Hugging Face transport that skips the test before it downloads a supported model's configuration."""

    def __init__(self, make_transport: Callable[[], hf_model_files.ModelFileTransport]):
        self._make_transport = make_transport
        self._transport: hf_model_files.ModelFileTransport | None = None

    def _for(self, repo: str) -> hf_model_files.ModelFileTransport:
        if repo in DefaultHFModels and not _supplied(_config_name(repo)):
            _skip_for(_config_name(repo))
        if self._transport is None:
            self._transport = self._make_transport()
        return self._transport

    def resolve_revision(self, repo: str, revision: str) -> str:
        return self._for(repo).resolve_revision(repo, revision)

    def read_file(self, repo: str, sha: str, filename: str) -> bytes | None:
        return self._for(repo).read_file(repo, sha, filename)


@pytest.fixture(autouse=True, scope="session")
def _private_configs_are_not_downloaded() -> Generator[None]:
    """Skip a test at the point where the loader would download a configuration that the files would have supplied.

    For the whole session, so that a fixture of a wider scope than one test is covered too. A test that injects its
    own transport, or patches the transport factory, means to take the Hugging Face path and is not affected.
    """
    make_transport = hf_model_files.make_transport

    def guarded_transport() -> _NoPrivateConfigDownload:
        return _NoPrivateConfigDownload(make_transport)

    read_sources = utils._read_model_config_sources

    def read_sources_or_skip(model_path: str, model_revision: str | None):
        # Before the download, so that a test's own check against network use does not report a failure instead.
        if model_revision is None and hf_model_files.make_transport is guarded_transport:
            require_model_config(model_path)
        return read_sources(model_path, model_revision)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(hf_model_files, "make_transport", guarded_transport)
        monkeypatch.setattr(utils, "_read_model_config_sources", read_sources_or_skip)
        yield
