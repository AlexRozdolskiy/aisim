# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``AISIM_SYSTEMS_PATH`` and the deprecated ``AICONFIGURATOR_SYSTEMS_PATH``: one rule in every reader.

The same data root must be chosen, and the same numbers predicted, whether the root is named by the new variable,
by the old one, by both, or by neither. Two names that disagree are an error when the environment is consulted.
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import pytest

from aisim_core.data.default_systems import default_systems_path
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel, perf_database, systems_env
from aisim_core.sdk import rust_engine_step as res
from aisim_core.sdk.engine import EngineHandle, compile_engine
from aisim_core.sdk.systems_env import (
    DEPRECATED_SYSTEMS_PATH_ENV,
    SYSTEMS_PATH_ENV,
    ConflictingSystemsPathError,
    set_systems_path,
    systems_path_from_env,
)

pytestmark = pytest.mark.unit

MODEL, SYSTEM, BACKEND = "Qwen/Qwen3-32B", "h200_sxm", "vllm"
# How the environment names a root, and how many warnings a process that reads it may issue.
NAMINGS = {
    "new name": ((SYSTEMS_PATH_ENV,), 0),
    "old name": ((DEPRECATED_SYSTEMS_PATH_ENV,), 1),
    "both names": ((SYSTEMS_PATH_ENV, DEPRECATED_SYSTEMS_PATH_ENV), 0),
}


@pytest.fixture(autouse=True)
def _fresh_process(monkeypatch):
    """Neither name set, no warning issued yet and no roots held by the SDK, as in a new process."""
    monkeypatch.delenv(SYSTEMS_PATH_ENV, raising=False)
    monkeypatch.delenv(DEPRECATED_SYSTEMS_PATH_ENV, raising=False)
    monkeypatch.setattr(systems_env, "_warned", False)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)


@contextmanager
def _warnings():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


def _name(monkeypatch, naming: str, root: object) -> int:
    """Name ``root`` in the environment the way ``naming`` says; return the number of warnings allowed."""
    names, allowed = NAMINGS[naming]
    for name in names:
        monkeypatch.setenv(name, str(root))
    return allowed


def _disagree(monkeypatch, tmp_path: Path) -> tuple[str, str]:
    new, old = str(tmp_path / "new-root"), str(tmp_path / "old-root")
    monkeypatch.setenv(SYSTEMS_PATH_ENV, new)
    monkeypatch.setenv(DEPRECATED_SYSTEMS_PATH_ENV, old)
    return new, old


def _refuses(new: str, old: str):
    """The error of two names that disagree: it names both variables and both values, whoever raises it."""
    parts = (SYSTEMS_PATH_ENV, new, DEPRECATED_SYSTEMS_PATH_ENV, old)
    return pytest.raises(ValueError, match=".*".join(re.escape(part) for part in parts))


# ---- the helper ----


def test_the_names_are_the_documented_ones():
    assert SYSTEMS_PATH_ENV == "AISIM_SYSTEMS_PATH"
    assert DEPRECATED_SYSTEMS_PATH_ENV == "AICONFIGURATOR_SYSTEMS_PATH"


def test_neither_name_gives_no_root():
    with _warnings() as caught:
        assert systems_path_from_env() is None
    assert not caught


@pytest.mark.parametrize("naming", NAMINGS)
def test_a_named_root_is_returned_as_written(monkeypatch, naming):
    allowed = _name(monkeypatch, naming, "relative/root")
    with _warnings() as caught:
        assert systems_path_from_env() == "relative/root"
        assert systems_path_from_env() == "relative/root"
    assert len(caught) == allowed


def test_the_old_name_alone_warns_once_per_process_and_names_the_new_variable(monkeypatch):
    monkeypatch.setenv(DEPRECATED_SYSTEMS_PATH_ENV, "/old")
    with _warnings() as caught:
        for _ in range(3):
            assert systems_path_from_env() == "/old"
    (warning,) = caught
    assert warning.category is FutureWarning
    message = str(warning.message)
    assert DEPRECATED_SYSTEMS_PATH_ENV in message and SYSTEMS_PATH_ENV in message
    assert "AISim 0.16 is the last release that reads it" in message


def test_a_filter_that_makes_the_warning_an_error_fails_every_read(monkeypatch):
    monkeypatch.setenv(DEPRECATED_SYSTEMS_PATH_ENV, "/old")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            with pytest.raises(FutureWarning, match=SYSTEMS_PATH_ENV):
                systems_path_from_env()


def test_two_names_that_disagree_are_an_error_that_names_both(monkeypatch, tmp_path):
    new, old = _disagree(monkeypatch, tmp_path)
    with _warnings() as caught, _refuses(new, old) as error:
        systems_path_from_env()
    assert isinstance(error.value, ConflictingSystemsPathError)
    assert not caught


@pytest.mark.parametrize(("new", "old"), [("", "/old"), ("/new", "")])
def test_an_empty_value_is_a_set_value_and_never_yields_to_the_other_name(monkeypatch, new, old):
    monkeypatch.setenv(SYSTEMS_PATH_ENV, new)
    monkeypatch.setenv(DEPRECATED_SYSTEMS_PATH_ENV, old)
    with pytest.raises(ConflictingSystemsPathError):
        systems_path_from_env()
    monkeypatch.delenv(DEPRECATED_SYSTEMS_PATH_ENV)
    assert systems_path_from_env() == new


def test_naming_a_root_for_a_child_drops_the_deprecated_name(tmp_path):
    environment = {DEPRECATED_SYSTEMS_PATH_ENV: "/inherited", "OTHER": "kept"}
    set_systems_path(environment, tmp_path)
    assert environment == {SYSTEMS_PATH_ENV: str(tmp_path), "OTHER": "kept"}


# ---- every Python reader resolves real roots by the same rule ----


def _tool_systems_root() -> list[str]:
    tools = str(Path(__file__).resolve().parents[3] / "tools" / "perf_database")
    sys.path.insert(0, tools)
    try:
        from op_data_root import systems_root
    finally:
        sys.path.remove(tools)
    return [str(systems_root())]


READERS = {
    "forward-pass roots": lambda: res._resolve_forward_pass_systems_paths(()),
    "deployment roots": lambda: perf_database.resolve_deployment_systems_paths(None),
    "hardware roots": lambda: perf_database.hardware_systems_paths()[:1],
    "request roots": lambda: list(_request_systems_paths()),
    "data tools": _tool_systems_root,
}


def _request_systems_paths() -> tuple[str, ...]:
    from aisim.sweeper.forward_pass_estimator import request_systems_paths

    return request_systems_paths(None)


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("naming", NAMINGS)
def test_each_reader_uses_the_named_root(monkeypatch, tmp_path, reader, naming):
    root = tmp_path / "custom"
    root.mkdir()
    allowed = _name(monkeypatch, naming, root)
    with _warnings() as caught:
        assert READERS[reader]() == [str(root)]
    assert len(caught) == allowed
    assert res._names_systems_paths({}) is True  # a root from either name is the caller's own choice


@pytest.mark.parametrize("reader", READERS)
def test_each_reader_refuses_two_names_that_disagree(monkeypatch, tmp_path, reader):
    new, old = _disagree(monkeypatch, tmp_path)
    with _refuses(new, old):
        READERS[reader]()
    with _refuses(new, old):
        res._names_systems_paths({})


@pytest.mark.parametrize("conflict", [False, True])
def test_explicit_roots_bypass_environment_validation(monkeypatch, tmp_path, conflict):
    from aisim.sweeper.forward_pass_estimator import request_systems_paths

    if conflict:
        _disagree(monkeypatch, tmp_path)
    else:
        monkeypatch.setenv(DEPRECATED_SYSTEMS_PATH_ENV, "/old")
    root = str(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert res._names_systems_paths({"systems_paths": [root]})
        assert res._resolve_forward_pass_systems_paths((root,)) == [root]
        assert perf_database.resolve_deployment_systems_paths(root) == [root]
        assert request_systems_paths([root]) == (root,)
        perf_database.set_systems_paths([root])
        assert res._names_systems_paths({})
        assert res._resolve_forward_pass_systems_paths(()) == [root]
        assert perf_database.hardware_systems_paths()[0] == root


def test_expanded_default_consults_environment_but_literal_default_does_not(monkeypatch, tmp_path):
    from aisim_core.data import default_systems

    root = str(tmp_path)
    monkeypatch.setattr(default_systems, "resolved_default_systems_path", lambda: root)
    monkeypatch.setattr(default_systems, "default_systems_path", lambda: root)
    new, old = _disagree(monkeypatch, tmp_path)
    assert res._resolve_forward_pass_systems_paths(("default",)) == [root]
    with _refuses(new, old):
        res._resolve_forward_pass_systems_paths((root,))


@pytest.mark.parametrize("reader", ["forward-pass roots", "deployment roots", "data tools"])
def test_without_either_name_each_reader_uses_the_default_root(reader):
    with _warnings() as caught:
        assert READERS[reader]() == [default_systems_path()]
    assert not caught
    assert res._names_systems_paths({}) is False


def test_an_engine_handle_falls_back_to_either_name(monkeypatch, tmp_path):
    """A database without a root of its own takes the environment's, read once for the probe engine's key."""
    from aisim_core.sdk import engine

    database = perf_database.get_database(SYSTEM, BACKEND, perf_database.get_latest_database_version(SYSTEM, BACKEND))
    own = database.systems_root
    assert engine._probe_spec_key(database, None)[1] == own  # the database's own root outranks the environment
    for naming in NAMINGS:
        with monkeypatch.context() as patch, _warnings() as caught:
            patch.setattr(systems_env, "_warned", False)
            allowed = _name(patch, naming, tmp_path)
            assert engine._probe_spec_key(database, None)[1] == own
            assert not caught  # a root that is not consulted is not warned about either
            patch.setattr(database, "systems_root", None)
            assert engine._probe_spec_key(database, None)[1] == str(tmp_path)
        assert len(caught) == allowed, naming
    with monkeypatch.context() as patch:
        new, old = _disagree(patch, tmp_path)
        assert engine._probe_spec_key(database, None)[1] == own  # the environment is not consulted, so not judged
        patch.setattr(database, "systems_root", None)
        with _refuses(new, old):
            engine._probe_spec_key(database, None)


# ---- real predictions: the numbers do not move ----


@pytest.fixture(scope="module")
def default_root() -> str:
    return default_systems_path()


@pytest.fixture
def linked_root(default_root, tmp_path) -> str:
    """The default data under another path: a root of the caller's own that must price exactly like the default."""
    link = tmp_path / "linked-systems"
    link.symlink_to(default_root, target_is_directory=True)
    return str(link)


def _forward_pass_prices() -> tuple[list[str], tuple[float, ...]]:
    """The roots a role-bound model resolves, and what it then predicts."""
    config = ForwardPassPerfModelConfig(model=MODEL, system=SYSTEM, backend=BACKEND, worker_type="decode")
    roots = RustForwardPassPerfModel.normalize_config(config)["systems_paths"]
    model = RustForwardPassPerfModel.best_available(config)
    try:
        decode = {
            "version": 1,
            "worker_id": "w0",
            "dp_rank": 0,
            "counter_id": 0,
            "wall_time": 0.0,
            "scheduled_requests": {
                "num_decode_requests": 4,
                "sum_decode_kv_tokens": 4096,
                "var_decode_kv_tokens": 0.0,
            },
            "queued_requests": {},
        }
        prices = (
            model.estimate_forward_pass_time_ms([decode]),
            model.predict_prefill_latency(1, 1024),
            model.predict_decode_latency_total(4, 4096),
        )
    finally:
        model.close()
    return roots, prices


def test_predictions_are_the_same_under_either_name_and_under_neither(monkeypatch, default_root, linked_root):
    roots, expected = _forward_pass_prices()
    assert roots == [default_root]
    assert all(price > 0 for price in expected)
    for naming in NAMINGS:
        with monkeypatch.context() as patch, _warnings() as caught:
            patch.setattr(systems_env, "_warned", False)
            patch.setattr(perf_database, "_SYSTEMS_PATHS", None)
            allowed = _name(patch, naming, linked_root)
            roots, prices = _forward_pass_prices()
        assert roots == [linked_root], naming
        assert prices == expected, naming
        assert len([w for w in caught if DEPRECATED_SYSTEMS_PATH_ENV in str(w.message)]) == allowed, naming


def test_a_model_is_not_built_from_two_names_that_disagree(monkeypatch, tmp_path):
    new, old = _disagree(monkeypatch, tmp_path)
    with _refuses(new, old):
        _forward_pass_prices()


# ---- the native reader (``resolve_systems_root`` in the extension) ----


@pytest.fixture(scope="module")
def engine_spec(default_root) -> bytes:
    """One compiled engine. ``EngineHandle(spec)`` without a ``systems_path`` leaves the root to the extension."""
    return compile_engine(MODEL, SYSTEM, BACKEND)


def _engine_prices(spec: bytes) -> tuple[float, ...]:
    handle = EngineHandle(spec)
    return (
        handle.predict_prefill_latency(1, 1024),
        handle.predict_decode_latency(4, 1024),
        *handle.run_static(batch_size=2, isl=512, osl=64),
    )


def test_the_extension_prices_the_same_under_either_name_and_under_neither(
    monkeypatch, engine_spec, default_root, linked_root
):
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [default_root])
    expected = _engine_prices(engine_spec)
    assert all(price > 0 for price in expected)
    for naming in NAMINGS:
        with monkeypatch.context() as patch, _warnings() as caught:
            patch.setattr(systems_env, "_warned", False)
            allowed = _name(patch, naming, linked_root)
            assert _engine_prices(engine_spec) == expected, naming
        assert len(caught) == allowed, naming


@pytest.mark.parametrize("naming", NAMINGS)
def test_the_extension_reads_the_named_root_not_the_default(monkeypatch, tmp_path, engine_spec, default_root, naming):
    """A root without the system's spec fails at that root: the extension did not fall back to the SDK's roots."""
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [default_root])
    empty = tmp_path / "empty-root"
    empty.mkdir()
    allowed = _name(monkeypatch, naming, empty)
    with _warnings() as caught, pytest.raises(Exception, match=re.escape(str(empty / f"{SYSTEM}.yaml"))):
        EngineHandle(engine_spec)
    assert len(caught) == allowed


def test_the_extension_refuses_two_names_that_disagree(monkeypatch, tmp_path, engine_spec):
    new, old = _disagree(monkeypatch, tmp_path)
    with _refuses(new, old) as error:
        EngineHandle(engine_spec)
    assert isinstance(error.value, ConflictingSystemsPathError)


def test_native_probe_only_checks_for_conflicts_without_an_explicit_root(monkeypatch, tmp_path):
    database = perf_database.get_database(SYSTEM, BACKEND, perf_database.get_latest_database_version(SYSTEM, BACKEND))
    new, old = _disagree(monkeypatch, tmp_path)
    EngineHandle.for_database(database, systems_path=database.systems_root)
    with _refuses(new, old):
        EngineHandle.for_database(database)


def test_the_extension_and_python_share_one_warning(monkeypatch, engine_spec, linked_root):
    monkeypatch.setenv(DEPRECATED_SYSTEMS_PATH_ENV, linked_root)
    with _warnings() as caught:
        EngineHandle(engine_spec)
        assert res._resolve_forward_pass_systems_paths(()) == [linked_root]
        EngineHandle(engine_spec)
    (warning,) = caught
    assert warning.category is FutureWarning and SYSTEMS_PATH_ENV in str(warning.message)


def test_default_setup_writes_neither_name(engine_spec):
    """A root persisted in the environment would be mistaken for the caller's choice by the next reader."""
    res._configure_default_data_roots()
    EngineHandle(engine_spec)
    assert SYSTEMS_PATH_ENV not in os.environ and DEPRECATED_SYSTEMS_PATH_ENV not in os.environ
