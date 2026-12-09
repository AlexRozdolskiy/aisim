# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adversarial tests of ``aisim colocate`` and ``aisim.colocation``.

Each test states a requirement a correct implementation meets: a rejected config
is a usage error that names the file and the field the user wrote, nothing is
silently accepted with a wrong meaning, nulls mean "absent" outside curve
documents, curve paths resolve the way the file system does, and the summary
restates the JSON of the same run without crashing.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from aisim import colocation

from .test_colocate import (
    CURVES,
    ENGINE,
    GIB,
    SLA,
    UNREACHABLE,
    _admit,
    _evaluate,
    _files,
    _one_line,
    _plan,
    _run,
    _write,
)

pytestmark = pytest.mark.unit

_ACTIONS = ("plan", "admit", "evaluate")


def _base(command: str) -> dict[str, Any]:
    return {"plan": _plan(), "admit": _admit(1), "evaluate": _evaluate()}[command]


def _argv(command: str, config: Path, output: Path) -> list[Any]:
    return [command, "-c", config, *(["--output-dir", output] if command == "plan" else [])]


def _assert_usage_error(capsys, command: str, config: Path, output: Path, *, overwrite: bool = False) -> str:
    """Run the command on ``config`` and check a rejection: exit 2, no stdout, nothing written, one message."""
    if command == "plan" and overwrite:
        output.mkdir(exist_ok=True)
        (output / "colocation.json").write_text("earlier", encoding="utf-8")
    argv = _argv(command, config, output) + (["--overwrite"] if command == "plan" and overwrite else [])
    code = _run(*argv)
    captured = capsys.readouterr()
    assert code == 2, captured
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert f"aisim: error: {config}" in captured.err
    if overwrite and command == "plan":
        assert (output / "colocation.json").read_text(encoding="utf-8") == "earlier"
    else:
        assert not output.exists()
    return _one_line(captured.err)


# --- Rejections through the command -----------------------------------------------------------


def _text(command: str, edit: Any) -> str:
    """The config text: ``edit`` is a mapping merged into the base, a callable on a copy, or raw text."""
    if isinstance(edit, str):
        return edit
    config = copy.deepcopy(_base(command))
    if callable(edit):
        edit(config)
    else:
        config.update(edit)
    return yaml.safe_dump(config, sort_keys=False)


def _model(**fields: Any):
    def edit(config):
        config["models"][0].update(fields)

    return edit


def _gpu(**fields: Any):
    def edit(config):
        config["gpu"] = fields

    return edit


def _sla(**fields: Any):
    def edit(config):
        target = config["models"][0] if "models" in config else config.get("candidate", config)
        target["sla"] = {**SLA, **fields}

    return edit


def _candidate(**fields: Any):
    def edit(config):
        config["candidate"].update(fields)

    return edit


REJECTED = [
    # A misspelled key anywhere.
    ("plan", {"pool": "shared"}, "pool"),
    ("plan", {"Models": []}, "Models"),
    ("plan", _gpu(hbm_byte=96 * GIB), "gpu"),
    ("plan", _gpu(hbm_bytes=96 * GIB, sm_counts=188), "gpu.sm_counts"),
    ("plan", _model(replica=2), "models[0].replica"),
    ("plan", _model(Replicas=2), "models[0].Replicas"),
    ("plan", _model(**{"replicas ": 2}), "models[0].replicas "),
    ("plan", _model(sla={**SLA, "ttft_s": 20}), "models[0].sla.ttft_s"),
    ("plan", _model(reliability={"tau_min": 3600}), "models[0].reliability.tau_min"),
    ("plan", {"existing_gpus": [{"pool": "aggregated", "resident": []}]}, "existing_gpus[0].resident"),
    (
        "plan",
        {"existing_gpus": [{"pool": "aggregated", "residents": [{"share": 0.2, "memory": 1}]}]},
        "existing_gpus[0].residents[0].memory",
    ),
    ("admit", _candidate(sizng="nominal"), "candidate.sizng"),
    ("admit", {"residents": [{"share": 0.2, "memory_byte": 1}]}, "residents[0].memory_byte"),
    ("admit", {"resident": []}, "resident"),
    # A string where a number is expected.
    ("plan", _gpu(hbm_bytes="96G"), "gpu.hbm_bytes"),
    ("plan", _sla(rate_rps="1e3"), "models[0].sla.rate_rps"),
    ("plan", _gpu(hbm_bytes=96 * GIB, sm_count="0x10"), "gpu.sm_count"),
    ("plan", _model(replicas="5"), "models[0].replicas"),
    ("admit", {"residents": [{"share": "0.2", "memory_bytes": 1}]}, "residents[0].share"),
    # A bool for a number.
    ("plan", _sla(rate_rps=True), "models[0].sla.rate_rps"),
    ("plan", _gpu(hbm_bytes=96 * GIB, sm_count=True), "gpu.sm_count"),
    ("plan", _model(replicas=False), "models[0].replicas"),
    # A float for an integer count, and a count out of range.
    ("plan", _model(replicas=1.0), "models[0].replicas"),
    ("plan", _gpu(hbm_bytes=96 * GIB, sm_count=188.0), "gpu.sm_count"),
    ("plan", _model(replicas=0), "replicas"),
    ("plan", _model(replicas=-1), "models[0].replicas"),
    ("plan", _model(replicas=2**40), "models[0].replicas"),
    ("plan", _model(replicas=10**40), "models[0].replicas"),
    ("plan", _gpu(hbm_bytes=96 * GIB, sm_count=0), "gpu.sm_count"),
    ("plan", _gpu(hbm_bytes=0), "gpu.hbm_bytes"),
    ("plan", _gpu(hbm_bytes=-1), "gpu.hbm_bytes"),
    ("plan", _gpu(hbm_bytes=10**400), "gpu.hbm_bytes"),
    ("plan", {"models": []}, "models"),
    ("plan", _sla(rate_rps=0), "rate_rps"),
    ("admit", {"residents": [{"share": 2, "memory_bytes": 1}]}, "residents[0].share"),
    # YAML oddities.
    ("plan", "", None),
    ("plan", "- gpu: {hbm_bytes: 1}\n", None),
    ("plan", "gpu: {hbm_bytes: 1}\n---\nmodels: []\n", None),
    ("plan", "gpu:\n\thbm_bytes: 1\n", None),
    ("plan", "on: 1\n", "True"),
    ("plan", "gpu: {hbm_bytes: 1, hbm_bytes: 2}\n", "hbm_bytes"),
    ("plan", "gpu: {hbm_bytes: 1}\n'gpu': {hbm_bytes: 2}\n", "gpu"),
    ("plan", "gpu: {hbm_bytes: .nan}\n", "gpu.hbm_bytes"),
    ("plan", "gpu: {hbm_bytes: 1, sm_count: 2026-12-08}\n", "gpu.sm_count"),
    ("plan", "gpu: {hbm_bytes: 1, sm_count: !!binary aGVsbG8=}\n", "gpu.sm_count"),
    ("plan", "gpu: {hbm_bytes: 1, sm_count: !!set {a, b}}\n", "gpu.sm_count"),
    ("plan", "? [a, b]\n: 1\n", None),
    ("plan", "schema: aisim-colocation-plan-request/v1\n", "schema"),
    # gpu.system.
    ("plan", _gpu(system="h200"), "gpu.system"),
    ("plan", _gpu(system=7), "gpu.system"),
    ("plan", _gpu(system=["h200_sxm"]), "gpu.system"),
    ("plan", _gpu(system="../systems/h200_sxm"), "gpu.system"),
    ("plan", _gpu(sm_count=188), "gpu"),
    ("plan", _gpu(), "gpu"),
    ("admit", _gpu(system="nope"), "gpu.system"),
    # Curve paths.
    ("plan", _model(curves=""), "models[0].curves"),
    ("plan", _model(curves="absent.yaml"), "absent.yaml"),
    ("plan", _model(curves="."), None),
    ("plan", _model(curves="config.yaml"), None),
    ("evaluate", {"curves": "absent.yaml"}, "absent.yaml"),
    ("evaluate", {"curves": 7}, "curves"),
    ("evaluate", {"curves": ["curves.yaml"]}, "curves"),
]


@pytest.mark.parametrize(("command", "edit", "fragment"), REJECTED)
def test_a_rejected_config_exits_2_with_one_message_and_writes_nothing(tmp_path, capsys, command, edit, fragment):
    """A rejected config: exit 2, empty stdout, the output directory untouched, a message naming file and field."""
    _write(tmp_path / "curves.yaml", CURVES)
    config = tmp_path / "config.yaml"
    config.write_text(_text(command, edit), encoding="utf-8")

    message = _assert_usage_error(capsys, command, config, tmp_path / "out")

    if fragment is not None:
        assert fragment in message


@pytest.mark.parametrize("command", _ACTIONS)
def test_a_rejected_config_does_not_clear_the_output_directory_with_overwrite(tmp_path, capsys, command):
    """--overwrite must not touch the output directory when the config is rejected."""
    config = _files(tmp_path, {**_base(command), "unknown_key": 1})

    _assert_usage_error(capsys, command, config, tmp_path / "out", overwrite=True)


def test_a_config_that_is_not_utf8_or_a_directory_or_a_link_loop_is_a_usage_error(tmp_path, capsys):
    """A config file that cannot be read is exit 2 with its path, never a traceback."""
    binary = tmp_path / "binary.yaml"
    binary.write_bytes(b"gpu: {hbm_bytes: \xff\xfe}\n")
    folder = tmp_path / "folder.yaml"
    folder.mkdir()
    loop = tmp_path / "loop.yaml"
    loop.symlink_to(loop)
    for config in (binary, folder, loop):
        _assert_usage_error(capsys, "evaluate", config, tmp_path / "out")


@pytest.mark.parametrize("name", ["curves_dir", "loop.yaml", "locked.yaml", "binary.yaml"])
def test_a_curve_path_that_cannot_be_read_is_a_value_error_naming_it(tmp_path, capsys, name):
    """A curve path to a directory, a link loop, an unreadable or non-UTF-8 file: ValueError naming the path."""
    (tmp_path / "curves_dir").mkdir()
    (tmp_path / "loop.yaml").symlink_to(tmp_path / "loop.yaml")
    _write(tmp_path / "locked.yaml", CURVES).chmod(0)
    (tmp_path / "binary.yaml").write_bytes(b"schema: \xff\n")
    if name == "locked.yaml" and os.access(tmp_path / "locked.yaml", os.R_OK):
        pytest.skip("running as a user that can read a file without permissions")
    config = _write(tmp_path / "config.yaml", _evaluate(curves=name))

    with pytest.raises(ValueError) as refused:
        colocation.load_config("evaluate", config)
    assert str(tmp_path / name) in str(refused.value)

    message = _assert_usage_error(capsys, "evaluate", config, tmp_path / "out")
    assert str(tmp_path / name) in message


# --- The message names what the user wrote ----------------------------------------------------


@pytest.mark.parametrize(
    ("edit", "user_field"),
    [
        ({"sizng": "nominal"}, "sizng"),
        ({"sla": {**SLA, "rate_rps": "1e3"}}, "sla.rate_rps"),
        ({"reliability": {"tau_min": 3600}}, "reliability.tau_min"),
        ({"worker": "both"}, "worker"),
        ({"candidate": {"worker": "aggregated"}}, "candidate"),
        ({"curves": {**CURVES, "kv_byte_per_token": 1}}, "curves.kv_byte_per_token"),
    ],
)
def test_an_evaluate_refusal_names_the_field_as_the_flat_file_writes_it(edit, user_field):
    """An evaluate config is flat: the error must not name a ``candidate.`` path the file does not have."""
    with pytest.raises(ValueError) as refused:
        colocation.execute(colocation.prepare("evaluate", {**_evaluate(curves=CURVES), **edit}))
    message = str(refused.value)
    assert user_field in message
    assert f"candidate.{user_field}" not in message
    assert "candidate." not in message.replace(f"candidate.{user_field}", "")


def test_an_evaluate_missing_key_is_not_reported_under_candidate():
    """A missing ``sla`` in a flat evaluate file is not ``candidate: missing field``."""
    config = {key: value for key, value in _evaluate(curves=CURVES).items() if key != "sla"}
    with pytest.raises(ValueError) as refused:
        colocation.execute(colocation.prepare("evaluate", config))
    assert "missing field `sla`" in str(refused.value)
    assert "candidate:" not in str(refused.value)


@pytest.mark.parametrize(
    ("command", "edit"),
    [
        ("plan", {"pool": "shared"}),
        ("plan", _sla(rate_rps="fast")),
        ("admit", {"residents": [{"share": 0.2, "memory_byte": 1}]}),
        ("evaluate", {"sizng": "nominal"}),
    ],
)
def test_a_refusal_does_not_cite_a_line_and_column_of_the_generated_request(tmp_path, capsys, command, edit):
    """'at line 1 column N' points into the JSON aisim built, not into the YAML file the user wrote."""
    config = tmp_path / "config.yaml"
    _write(tmp_path / "curves.yaml", CURVES)
    config.write_text(_text(command, edit), encoding="utf-8")

    message = _assert_usage_error(capsys, command, config, tmp_path / "out")

    assert "at line 1 column" not in message


# --- No silent acceptance ---------------------------------------------------------------------


# Manager's adjudication: not a defect; this is PyYAML's documented YAML 1.1 reading, as before.
@pytest.mark.xfail(strict=True, reason="PyYAML reads YAML 1.1 integers; documented, unchanged")
@pytest.mark.parametrize(
    ("literal", "written_as"),
    [
        ("010", "an octal-looking integer YAML 1.1 reads as 8 and YAML 1.2 as 10"),
        ("1:30", "a sexagesimal YAML 1.1 reads as 90"),
        ("0b1011", "a binary YAML 1.1 reads as 11"),
        ("1_88", "an underscored YAML 1.1 reads as 188"),
    ],
)
def test_a_yaml_11_only_integer_is_not_silently_given_another_meaning(tmp_path, literal, written_as):
    """A count written in a form whose value depends on the YAML version must not be read as some integer."""
    config = tmp_path / "config.yaml"
    _write(tmp_path / "curves.yaml", CURVES)
    config.write_text(yaml.safe_dump(_evaluate()) + f"sm_count: {literal}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sm_count"):
        colocation.execute(colocation.load_config("evaluate", config))


# Manager's adjudication: not a defect; gpu.system is documented as unused when hbm_bytes is given.
@pytest.mark.xfail(strict=True, reason="gpu.system is not read when hbm_bytes is given (documented)")
def test_an_unknown_system_is_refused_even_when_hbm_bytes_is_given():
    """A misspelled ``gpu.system`` next to ``hbm_bytes`` is not silently ignored (it is never read or recorded)."""
    with pytest.raises(ValueError, match="gpu.system"):
        colocation.prepare("plan", {**_plan(curves=CURVES), "gpu": {"hbm_bytes": 96 * GIB, "system": "h200_sxmm"}})


def test_two_models_with_the_same_name_are_refused():
    """The docs require a model name unique in the file; a repeat must not be accepted."""
    config = _plan(curves=CURVES)
    config["models"].append(dict(config["models"][0]))
    with pytest.raises(ValueError, match="qwen3-4b"):
        colocation.plan(config)


@pytest.mark.parametrize("command", _ACTIONS)
@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        "gpu: 1",
        42,
        b"gpu: {}",
        {1: 2},
        {"gpu": {(1, 2): 3}},
        {"gpu": {"hbm_bytes": 1j}},
        {"gpu": {"hbm_bytes": object()}},
        {"gpu": {"hbm_bytes": float("inf")}},
        {"gpu": {"system": {"name": "h200_sxm"}}},
        {"models": [{"curves": {"identity": "x"}}], "candidate": {"curves": {"identity": "x"}}, "curves": {}},
        {"models": [{"curves": 0}], "candidate": {"curves": None}, "curves": []},
    ],
)
def test_the_api_refuses_any_config_with_a_value_error(command, value):
    """Through the API a malformed config is a ValueError, never TypeError, KeyError or AttributeError."""
    with pytest.raises(ValueError):
        getattr(colocation, command)(value)


# --- A hang ------------------------------------------------------------------------------------


# Manager's adjudication: not a defect; a config is a local file its author controls, read as before.
@pytest.mark.skip(reason="a config is a local file its author controls; skipped to save 45 s")
def test_a_yaml_alias_bomb_is_refused_quickly_and_not_expanded(tmp_path):
    """Aliases that expand to 10^7 values must be refused (or read) in seconds, not copied one by one."""
    config = tmp_path / "config.yaml"
    _write(tmp_path / "curves.yaml", CURVES)
    lines = ["a0: &a0 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]"]
    lines += [f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 10)}]" for i in range(1, 8)]
    config.write_text(yaml.safe_dump(_evaluate()) + "\n".join(lines) + "\n", encoding="utf-8")
    script = (
        "import sys\nfrom aisim import colocation\n"
        "try:\n    colocation.execute(colocation.load_config('evaluate', sys.argv[1]))\n"
        "except ValueError:\n    sys.exit(2)\n"
    )
    try:
        done = subprocess.run([sys.executable, "-c", script, str(config)], timeout=15, capture_output=True)
    except subprocess.TimeoutExpired:
        pytest.fail("a config of 10^7 aliased values was still being read after 15 s")
    assert done.returncode == 2


# --- Nulls -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "absent", "null"),
    [
        ("plan", _plan(curves=CURVES), {**_plan(curves=CURVES), "pools": None, "existing_gpus": None}),
        ("plan", _plan(curves=CURVES), _plan(curves=CURVES, sizing=None, itl_policy=None)),
        (
            "plan",
            {**_plan(curves=CURVES), "gpu": {"hbm_bytes": 96 * GIB}},
            {**_plan(curves=CURVES), "gpu": {"hbm_bytes": 96 * GIB, "sm_count": None, "system": None}},
        ),
        ("admit", {**_admit(0, curves=CURVES)}, {**_admit(0, curves=CURVES), "residents": None}),
        (
            "evaluate",
            _evaluate(curves=CURVES),
            _evaluate(curves=CURVES, sm_count=None, handoff_rate_rps=None, prefill_share=None),
        ),
        (
            "evaluate",
            _evaluate(curves=CURVES, worker="prefill", sla={"rate_rps": 0.1, "ttft_max_s": 20}),
            _evaluate(curves=CURVES, worker="prefill", sla={"rate_rps": 0.1, "ttft_max_s": 20, "itl_max_s": None}),
        ),
    ],
)
def test_a_null_key_is_the_same_request_as_an_absent_one(command, absent, null):
    """``key: null`` outside a curve document means the key is absent, wherever that is the documented default."""
    absent_request = colocation.prepare(command, absent)
    null_request = colocation.prepare(command, null)
    if command == "admit":
        absent_request.request.pop("residents", None)
    assert null_request.request == absent_request.request
    assert colocation.execute(null_request) == colocation.execute(colocation.prepare(command, absent))


def test_a_null_system_with_a_null_hbm_bytes_is_the_missing_capacity_error():
    with pytest.raises(ValueError, match="gpu: give hbm_bytes, or system"):
        colocation.prepare("plan", {**_plan(curves=CURVES), "gpu": {"hbm_bytes": None, "system": None}})


def test_a_null_hbm_bytes_falls_back_to_the_system():
    request = colocation.prepare(
        "plan", {**_plan(curves=CURVES), "gpu": {"hbm_bytes": None, "system": "h200_sxm", "sm_count": 132}}
    )
    assert request.inputs["hbm_bytes"]["source"] == "system_spec"
    assert request.request["gpu"]["hbm_bytes"] > 0


def test_a_null_inside_a_curve_document_is_kept_inline_and_from_a_file(tmp_path):
    """A null in a curve document is the curve file's, sent as written, never deleted."""
    curves = copy.deepcopy(CURVES)
    curves["identity"]["backend"] = None
    curves["shares"][0]["prefill_chunk_s"] = None
    for command, config in [
        ("evaluate", _evaluate(curves=curves)),
        ("admit", _admit(0, curves=curves)),
        ("plan", _plan(curves=curves)),
    ]:
        request = colocation.prepare(command, config).request
        sent = request["models"][0]["curves"] if command == "plan" else request["candidate"]["curves"]
        assert sent["identity"]["backend"] is None
        assert sent["shares"][0]["prefill_chunk_s"] is None
    _files(tmp_path, _evaluate(), curves)
    sent = colocation.load_config("evaluate", tmp_path / "config.yaml").request["candidate"]["curves"]
    assert sent == curves


def test_a_null_in_a_list_is_not_dropped():
    """``residents: [null]`` is refused, not read as an empty list."""
    with pytest.raises(ValueError, match="residents"):
        colocation.admit({**_admit(0, curves=CURVES), "residents": [None]})


@pytest.mark.parametrize("command", ["plan", "evaluate"])
def test_a_null_curves_is_a_missing_curves(command):
    config = _plan(curves=None) if command == "plan" else _evaluate(curves=None)
    with pytest.raises(ValueError, match="missing field `curves`"):
        getattr(colocation, command)(config)


# --- Curve paths --------------------------------------------------------------------------------


def test_a_curve_path_through_a_linked_folder_and_dotdot_reads_the_file_the_os_opens(tmp_path):
    """``link/../curves.yaml`` names the parent of the link's target, as ``open`` does, not a lexical shortcut."""
    _write(tmp_path / "real/curves.yaml", {**CURVES, "kv_bytes_per_token": 11})
    (tmp_path / "real/inner").mkdir()
    _write(tmp_path / "configs/curves.yaml", {**CURVES, "kv_bytes_per_token": 22})
    (tmp_path / "configs/link").symlink_to(tmp_path / "real/inner", target_is_directory=True)
    config = _write(tmp_path / "configs/config.yaml", _evaluate(curves="link/../curves.yaml"))
    opened = yaml.safe_load((tmp_path / "configs/link/../curves.yaml").read_text(encoding="utf-8"))

    request = colocation.load_config("evaluate", config)

    assert request.request["candidate"]["curves"]["kv_bytes_per_token"] == opened["kv_bytes_per_token"] == 11


def test_relative_absolute_and_dotdot_curve_paths_name_the_same_file(tmp_path):
    curves = _write(tmp_path / "data/curves.yaml", CURVES)
    requests = []
    for written in (
        "../data/curves.yaml",
        str(curves),
        "./../data/./curves.yaml",
        str(tmp_path / "x/../data/curves.yaml"),
    ):
        config = _write(tmp_path / "configs/config.yaml", _evaluate(curves=written))
        requests.append(colocation.load_config("evaluate", config))
    assert {request.inputs["curves"][0]["path"] for request in requests} == {str(curves)}
    assert all(request.request == requests[0].request for request in requests)


def test_an_inline_document_and_a_path_to_the_same_document_send_the_same_request(tmp_path):
    _write(tmp_path / "curves.yaml", CURVES)
    by_path = colocation.prepare("evaluate", _evaluate(), base_dir=tmp_path)
    inline = colocation.prepare("evaluate", _evaluate(curves=CURVES))
    assert by_path.request == inline.request
    assert colocation.execute(by_path) == colocation.execute(inline)


# Manager's adjudication: not a defect; the prepared request is never mutated.
@pytest.mark.xfail(strict=True, reason="models share one curve dict; the request is never mutated")
def test_one_curve_file_for_two_models_gives_each_model_its_own_copy(tmp_path):
    """Two models naming one file: changing one model's request must not change the other's."""
    config = _plan()
    config["models"].append({**config["models"][0], "name": "second"})
    request = colocation.load_config("plan", _files(tmp_path, config))
    first, second = (model["curves"] for model in request.request["models"])
    assert first == second
    first["shares"][0]["phi"] = 0.5
    assert second["shares"][0]["phi"] == CURVES["shares"][0]["phi"]


def test_an_inline_curve_document_is_not_mutated_by_prepare():
    curves = copy.deepcopy(CURVES)
    del curves["kv_bytes_per_token"]
    config = _evaluate(curves=curves)
    before = copy.deepcopy(config)
    try:
        colocation.prepare("evaluate", config)
    except ValueError:
        pass
    assert config == before


# --- The summary restates the JSON ------------------------------------------------------------


def _wide_curves() -> dict[str, Any]:
    wide = copy.deepcopy(CURVES)
    for share in wide["shares"]:
        share["batch"] = [1, 64]
        for series in ("mixed_s", "decode_gpu_s", "decode_real_s"):
            share[series] = share[series] * 2
    return wide


def _mixed_block_curves() -> dict[str, Any]:
    """Three shares, each blocked for a different reason under UNREACHABLE: a missing measurement, reliability."""
    curves = _wide_curves()
    lacking = copy.deepcopy(curves["shares"][0])
    lacking["phi"] = 0.1
    del lacking["prefill_chunk_s"]
    curves["shares"].insert(0, lacking)
    return curves


SCENARIOS = {
    "evaluate admissible": ("evaluate", _evaluate(), CURVES),
    "evaluate no sm_count": ("evaluate", _evaluate(), CURVES),
    "evaluate with sm_count": ("evaluate", _evaluate(sm_count=188), CURVES),
    "evaluate none admissible": ("evaluate", _evaluate(reliability=UNREACHABLE, sm_count=7), _mixed_block_curves()),
    "evaluate deterministic": (
        "evaluate",
        {k: v for k, v in _evaluate(arrivals="deterministic").items() if k != "reliability"},
        CURVES,
    ),
    "evaluate prefill": ("evaluate", _evaluate(worker="prefill"), CURVES),
    "evaluate decode": ("evaluate", _evaluate(worker="decode", handoff_rate_rps=0.5), _wide_curves()),
    "evaluate tiny rate": ("evaluate", _evaluate(sla={**SLA, "rate_rps": 1e-9}), CURVES),
    "admit admitted": ("admit", _admit(4), CURVES),
    "admit full": ("admit", _admit(5), CURVES),
    "admit no share": ("admit", _admit(0, reliability=UNREACHABLE), CURVES),
    "admit memory": ("admit", {**_admit(0), "gpu": {"hbm_bytes": 8 * GIB}}, CURVES),
    "plan placed": ("plan", _plan(), CURVES),
    "plan unplaced": ("plan", _plan(reliability=UNREACHABLE), _mixed_block_curves()),
    "plan compare": ("plan", _plan(deployment="compare", replicas=1), CURVES),
    "plan compare wide": ("plan", _plan(deployment="compare", replicas=2), _wide_curves()),
    "plan disaggregated": ("plan", _plan(deployment="disaggregated", replicas=2), _wide_curves()),
    "plan shared pools with existing": (
        "plan",
        {
            **_plan(deployment="disaggregated", replicas=3),
            "pools": "shared",
            "existing_gpus": [
                {"name": "", "pool": "shared", "residents": [ENGINE, ENGINE]},
                {"pool": "shared"},
                {"name": "full", "pool": "shared", "residents": [{"share": 1.0, "memory_bytes": 1}]},
            ],
        },
        _wide_curves(),
    ),
    "plan no sm_count": ("plan", {**_plan(replicas=7), "gpu": {"hbm_bytes": 96 * GIB}}, CURVES),
    "plan tiny memory": ("plan", {**_plan(), "gpu": {"hbm_bytes": 1}}, CURVES),
}


def _cli(tmp_path: Path, capsys, command: str, config: Path, form: str, out: str) -> tuple[int, str]:
    argv = _argv(command, config, tmp_path / out) + ["--format", form]
    code = _run(*argv)
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    return code, captured.out


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_the_table_never_crashes_and_agrees_with_the_json_of_the_same_run(tmp_path, capsys, name):
    """The table restates the JSON: exit code, chosen share, each share's verdict, memory and SM count."""
    command, config, curves = SCENARIOS[name]
    path = _files(tmp_path, config, curves)

    code_json, text = _cli(tmp_path, capsys, command, path, "json", "out-json")
    code_table, table = _cli(tmp_path, capsys, command, path, "table", "out-table")

    assert code_json == code_table
    assert code_json in (0, 1)
    document = json.loads(text)
    result = document["result"]
    lines = table.splitlines()

    if command == "plan":
        sizings = [
            (model["name"], sizing)
            for model in result["models"]
            for sizing in (model.get("aggregated"), model.get("prefill"), *model.get("decode", ()))
            if sizing is not None
        ]
        with_sm = result["gpu"].get("sm_count") is not None
        assert code_json == (0 if all(p["all_placed"] for p in result["packings"]) else 1)
        for packing in result["packings"]:
            assert any(f": {packing['gpu_count']} GPU" in line for line in lines)
    elif command == "admit":
        sizings = [("", result["evaluation"])]
        with_sm = document["request"]["gpu"].get("sm_count") is not None
        assert code_json == (0 if result["admitted"] else 1)
        if result["admitted"]:
            assert lines[0].startswith(f"Admitted at share {result['placement']:.3f} ")
        else:
            assert lines[0].startswith(f"Not admitted, blocked by the {result['rejection']['test']} test")
    else:
        sizings = [("", result)]
        with_sm = document["request"].get("sm_count") is not None
        assert code_json == (0 if result["options"] else 1)
        if result["options"]:
            assert lines[0] == f"Smallest admissible share: {result['options'][0]:.3f}"
        else:
            assert lines[0].startswith("No admissible share: ")

    start = next(
        index
        for index, line in enumerate(lines)
        if line.split()[:3] in (["model", "worker", "share"], ["worker", "share", "SM"])
    )
    assert ("SMs" in lines[start].split()) == with_sm
    end = lines.index("", start) if "" in lines[start:] else len(lines)
    rows = iter(lines[start + 1 : end])
    expected = sum(len(sizing["shares"]) for _, sizing in sizings)
    assert end - start - 1 == expected
    for model, sizing in sizings:
        chosen = sizing["options"][0] if sizing["options"] else None
        label = sizing["worker"] if sizing.get("handoff") is None else f"{sizing['worker']} (handoff"
        for share in sizing["shares"]:
            row = next(rows)
            assert row.startswith(f"{model}  " if model else label), row
            assert label in row and f" {share['share']:.3f} " in row, (share["share"], row)
            if share["verdict"]["admissible"]:
                assert row.endswith("chosen" if share["share"] == chosen else "admissible")
            else:
                assert row.endswith(f"blocked by {share['verdict']['blocking_check']}")
            memory = share.get("memory", {}).get("total_bytes")
            if memory is not None:
                assert f"{memory / GIB:.2f} GiB" in row
            if with_sm and share.get("sm_count") is not None:
                assert f" {share['sm_count']} " in row


@pytest.mark.parametrize(
    "name", ["evaluate none admissible", "plan unplaced", "plan shared pools with existing", "admit full"]
)
def test_the_same_input_twice_gives_identical_output(tmp_path, capsys, name):
    """Determinism: two runs of one config print the same bytes and write the same report."""
    command, config, curves = SCENARIOS[name]
    path = _files(tmp_path, config, curves)
    outputs = []
    for form in ("json", "table"):
        first = _cli(tmp_path, capsys, command, path, form, f"a-{form}")
        second = _cli(tmp_path, capsys, command, path, form, f"b-{form}")
        assert first[0] == second[0]
        outputs.append((first[1], second[1]))
        if command == "plan":
            a = (tmp_path / f"a-{form}/colocation.json").read_bytes()
            b = (tmp_path / f"b-{form}/colocation.json").read_bytes()
            assert a == b
    for first, second in outputs:
        assert first.replace("a-table", "X").replace("a-json", "X") == second.replace("b-table", "X").replace(
            "b-json", "X"
        )


# --- The output directory ----------------------------------------------------------------------


def test_an_output_path_that_is_a_file_is_a_usage_error_and_the_file_is_kept(tmp_path, capsys):
    config = _files(tmp_path, _plan())
    (tmp_path / "out").write_text("mine", encoding="utf-8")
    assert _run("plan", "-c", config, "--output-dir", tmp_path / "out") == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "Traceback" not in captured.err
    assert (tmp_path / "out").read_text(encoding="utf-8") == "mine"


def test_a_non_empty_output_directory_without_overwrite_is_a_usage_error_and_kept(tmp_path, capsys):
    config = _files(tmp_path, _plan())
    (tmp_path / "out").mkdir()
    (tmp_path / "out/notes.txt").write_text("mine", encoding="utf-8")
    assert _run("plan", "-c", config, "--output-dir", tmp_path / "out") == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "Traceback" not in captured.err
    assert sorted(os.listdir(tmp_path / "out")) == ["notes.txt"]


def test_an_unwritable_output_directory_is_a_usage_error(tmp_path, capsys):
    config = _files(tmp_path, _plan())
    parent = tmp_path / "locked"
    parent.mkdir()
    parent.chmod(0o500)
    try:
        if os.access(parent, os.W_OK):
            pytest.skip("running as a user that can write a read-only folder")
        assert _run("plan", "-c", config, "--output-dir", parent / "out") == 2
        captured = capsys.readouterr()
        assert captured.out == "" and "Traceback" not in captured.err
        assert str(parent / "out") in captured.err
    finally:
        parent.chmod(0o700)
