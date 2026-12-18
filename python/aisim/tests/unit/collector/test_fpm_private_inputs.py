# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
import subprocess

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["X", "ENABLE_AUTH"])
def test_short_private_value_preserves_numbers_in_worker_log(name):
    from collector.fpm_forward.private_inputs import redact

    log = f"2026-12-17 11:11:11 rank=1 batch=111 {name}=1\n"
    assert redact(log, {name: "1"}) == f"2026-12-17 11:11:11 rank=1 batch=111 {name}=<redacted>\n"


def test_short_bash_assignment_masks_quoted_export_and_ansi_c_assignment():
    from collector.fpm_forward.private_inputs import redact

    trace = r"""+ export 'LABEL=a b'
+ LABEL='a b'
+ export $'MODE=x\001'
+ MODE=$'x\001'
"""
    assert redact(trace, {"LABEL": "a b", "MODE": "x\x01"}) == (
        "+ export 'LABEL=<redacted>'\n+ LABEL='<redacted>'\n+ export $'MODE=<redacted>'\n+ MODE=<redacted>\n"
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("+ bash -c 'export X=1'", "+ bash -c 'export X=<redacted>'"),
        ('args: ["bash", "-c", "export X=1"]', 'args: ["bash", "-c", "export X=<redacted>"]'),
        (r'{"stdout":"X=1\nnext"}', r'{"stdout":"X=<redacted>\nnext"}'),
        (r'{"command":"export X=\"1\" && run"}', r'{"command":"export X=\"<redacted>\" && run"}'),
        ('export X=1"1"', 'export X=1"1"'),
    ],
)
def test_short_private_value_in_quoted_command(text, expected):
    from collector.fpm_forward.private_inputs import redact

    assert redact(text, {"X": "1"}) == expected


@pytest.mark.parametrize("value", ["1", "4294967296", "False", "enabled", "fp.8", 'a"b', "x'y", "é\x01"])
def test_short_private_value_requires_its_environment_name(value):
    import shlex

    from collector.fpm_forward.private_inputs import redact

    values = {"PRIVATE_SETTING": value}
    encoded = json.dumps(value)
    shell_value = shlex.quote(value)
    masked = "'<redacted>'" if shell_value == f"'{value}'" else "<redacted>"
    assert redact(f"export PRIVATE_SETTING={shell_value}", values) == f"export PRIVATE_SETTING={masked}"
    assert redact(f'{{"PRIVATE_SETTING": {encoded}}}', values) == '{"PRIVATE_SETTING": "<redacted>"}'
    assert redact(f'{{"name": "PRIVATE_SETTING", "value": {encoded}}}', values) == (
        '{"name": "PRIVATE_SETTING", "value": "<redacted>"}'
    )
    assert redact(f'{{"value": {encoded}, "name": "PRIVATE_SETTING"}}', values) == (
        '{"value": "<redacted>", "name": "PRIVATE_SETTING"}'
    )
    unrelated = (
        f"seen {value} OTHER_PRIVATE_SETTING={encoded} PRIVATE_SETTING={value}suffix\n"
        f'{{"value": {encoded}, "name": "PRIVATE_SETTING_OTHER"}}'
    )
    assert redact(unrelated, values) == unrelated


def test_short_private_value_in_yaml_and_embedded_shell_command():
    from collector.fpm_forward.private_inputs import redact

    values = {"X": "1"}
    assert redact("env:\n- name: X\n  value: 1\n- name: XY\n  value: 1\n", values) == (
        "env:\n- name: X\n  value: <redacted>\n- name: XY\n  value: 1\n"
    )
    assert redact("{value: 1, name: X}", values) == "{value: <redacted>, name: X}"
    assert json.loads(redact('{"command": "X=1 run"}', values)) == {"command": "X=<redacted> run"}


@pytest.mark.parametrize(
    "name,value",
    [
        ("HF_TOKEN", "1"),
        ("PGPASSWORD", "sample"),
        ("SECRET_KEY", "4294967296"),
        ("BASIC_AUTH", "a:b"),
        ("PROXY_AUTH", "abc123"),
        ("PRIVATE_SETTING", "abcdefgh"),
    ],
)
def test_credentials_and_long_values_are_masked_without_environment_names(name, value):
    from collector.fpm_forward.private_inputs import redact

    assert redact(f"value {value}", {name: value}) == "value <redacted>"


def test_retained_worker_diagnostics_preserve_unrelated_short_values(tmp_path):
    from collector.fpm_forward.private_inputs import redact_diagnostics

    path = tmp_path / "logs" / "worker.log"
    path.parent.mkdir()
    path.write_text("2026-12-17 11:11:11 VLLM_USE_FASTOKENS=1 batch=111\n")
    config = path.with_suffix(".json")
    config.write_text(
        '{"VLLM_USE_FASTOKENS": 1, "env": [{"value": true, "name": "PRIVATE_SWITCH"}], '
        '"ratio": 0.9, "PRIVATE_RATIO": 0.9, "rank": 1, "ready": true}'
    )
    redact_diagnostics(tmp_path, {"VLLM_USE_FASTOKENS": "1", "PRIVATE_SWITCH": "True", "PRIVATE_RATIO": "0.9"})
    assert path.read_text() == "2026-12-17 11:11:11 VLLM_USE_FASTOKENS=<redacted> batch=111\n"
    assert json.loads(config.read_text()) == {
        "VLLM_USE_FASTOKENS": "<redacted>",
        "env": [{"value": "<redacted>", "name": "PRIVATE_SWITCH"}],
        "PRIVATE_RATIO": "<redacted>",
        "ratio": 0.9,
        "rank": 1,
        "ready": True,
    }


@pytest.mark.parametrize(
    "suffix,expected_suffix",
    [('"}', '"}\n'), ("", ""), ("\n", "\n"), ('\n{"rank": 1}\n', '\n{"rank": 1}\n')],
)
def test_retained_diagnostics_mask_complete_values_in_truncated_json(tmp_path, suffix, expected_suffix):
    from collector.fpm_forward.private_inputs import redact_diagnostics

    path = tmp_path / "logs" / "worker.json"
    path.parent.mkdir()
    path.write_text('{"PRIVATE_SETTING": "sample' + suffix)

    redact_diagnostics(tmp_path, {"PRIVATE_SETTING": "sample"})

    assert path.read_text() == '{"PRIVATE_SETTING": "<redacted>' + expected_suffix


@pytest.mark.parametrize(
    "trace,expected",
    [
        ("+ MODE=$'x\\001", "+ MODE=<redacted>"),
        ("+ export $'MODE=x\\001\n", "+ export $'MODE=<redacted>\n"),
        ("+ MODE=$'x\\001 more'", "+ MODE=$'x\\001 more'"),
    ],
)
def test_short_ansi_c_value_in_truncated_assignment(trace, expected):
    from collector.fpm_forward.private_inputs import redact

    assert redact(trace, {"MODE": "x\x01"}) == expected


@pytest.mark.parametrize(
    "broad_value,expected",
    [
        ("PRIVATE_SETTING", "<redacted>=<redacted> kept\n"),
        ("PRIVATE_SETTING=sample", "<redacted> kept\n"),
        ("PRIVATE_SETTING=sam", "<redacted> kept\n"),
        ("sample kept", "PRIVATE_SETTING=<redacted>\n"),
    ],
)
def test_retained_diagnostics_mask_overlapping_private_values(tmp_path, broad_value, expected):
    from collector.fpm_forward.private_inputs import redact_diagnostics

    path = tmp_path / "logs" / "worker.log"
    path.parent.mkdir()
    path.write_text("PRIVATE_SETTING=sample kept\n")

    redact_diagnostics(tmp_path, {"PRIVATE_SETTING": "sample", "OTHER_PRIVATE_INPUT": broad_value})

    assert path.read_text() == expected


@pytest.mark.parametrize("suffix", ['"', ""])
def test_private_assignment_quotes_can_also_be_credentials(suffix):
    from collector.fpm_forward.private_inputs import redact

    assert redact(f'PRIVATE_SETTING="sample{suffix}', {"PRIVATE_SETTING": "sample", "HF_TOKEN": '"'}) == (
        "PRIVATE_SETTING=" + "<redacted>" * (2 + len(suffix))
    )


def test_private_json_scalar_does_not_restore_redacted_quotes():
    from collector.fpm_forward.private_inputs import redact

    assert redact('{"PRIVATE_SETTING": 1}', {"PRIVATE_SETTING": "1", "HF_TOKEN": '"'}) == (
        "{<redacted>PRIVATE_SETTING<redacted>: <redacted>}"
    )


@pytest.mark.parametrize("locale", ["C", "C.UTF-8"])
@pytest.mark.parametrize("value", ["x'y", 'sample\' with "quotes" and $sign', "xy", "é", "é\x01", "\x1b"])
def test_bash_trace_redacts_private_arguments_and_embedded_values(value, locale):
    from collector.fpm_forward.private_inputs import redact

    trace = subprocess.run(
        ["bash", "-xc", ': "$SAMPLE_TOKEN"; : "before $SAMPLE_TOKEN after"'],
        env={"SAMPLE_TOKEN": value, "LC_ALL": locale},
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    sanitized = redact(trace, {"SAMPLE_TOKEN": value})
    assert sanitized.count("<redacted>") == 2
    assert "before <redacted> after" in sanitized


@pytest.mark.parametrize("locale", ["C", "C.UTF-8"])
@pytest.mark.parametrize("value", ["\x1b", "é\x01", "sample'quote", r"sample\path"])
def test_bash_ansi_c_argument_redacts_its_escaped_private_value(locale, value):
    from collector.fpm_forward.private_inputs import redact

    def quote(word):
        return subprocess.run(
            ["bash", "-c", 'printf %q "$SAMPLE_WORD"'],
            env={"LC_ALL": locale, "SAMPLE_WORD": word},
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    whole = quote(value)
    # Another control byte forces one ANSI-C word even when the private
    # substring itself is printable. No separate argument or quoting segment.
    embedded = quote("before" + value + "after" + "\x1b")
    assert re.fullmatch(r"\$'before(?:\\.|[^'\\])*after\\E'", embedded)
    standalone_ansi = value in {"\x1b", "é\x01"}
    if standalone_ansi:
        assert re.fullmatch(r"\$'(?:\\.|[^'\\])*'", whole)

    def sanitize(text):
        return redact(text, {"SAMPLE_TOKEN": value})

    if standalone_ansi:
        assert sanitize(whole) == "<redacted>"
    expected_tail = "<redacted>" if value == "\x1b" else r"\E"
    assert sanitize(embedded) == f"$'before<redacted>after{expected_tail}'"
    if value == "\x1b":
        assert sanitize(r"unquoted example: \Example") == r"unquoted example: \Example"
