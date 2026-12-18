# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
import subprocess

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["VLLM_USE_FASTOKENS", "HF_HUB_OFFLINE"])
def test_private_control_preserves_numbers_in_worker_log(name):
    from collector.fpm_forward.private_inputs import redact

    log = f"2026-12-17 11:11:11 rank=1 batch=111 {name}=1\n"
    assert redact(log, {name: "1"}) == f"2026-12-17 11:11:11 rank=1 batch=111 {name}=<redacted>\n"


def test_bash_control_assignment_masks_quoted_export_and_ansi_c_assignment():
    from collector.fpm_forward.private_inputs import redact

    trace = """+ export 'VLLM_USE_FASTOKENS=1'
+ VLLM_USE_FASTOKENS='1'
+ export $'HF_HUB_OFFLINE=true'
+ HF_HUB_OFFLINE=$'true'
"""
    assert redact(trace, {"VLLM_USE_FASTOKENS": "1", "HF_HUB_OFFLINE": "true"}) == (
        "+ export 'VLLM_USE_FASTOKENS=<redacted>'\n+ VLLM_USE_FASTOKENS='<redacted>'\n"
        "+ export $'HF_HUB_OFFLINE=<redacted>'\n+ HF_HUB_OFFLINE=<redacted>\n"
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("+ bash -c 'export VLLM_USE_FASTOKENS=1'", "+ bash -c 'export VLLM_USE_FASTOKENS=<redacted>'"),
        (
            'args: ["bash", "-c", "export VLLM_USE_FASTOKENS=1"]',
            'args: ["bash", "-c", "export VLLM_USE_FASTOKENS=<redacted>"]',
        ),
        (r'{"stdout":"VLLM_USE_FASTOKENS=1\nnext"}', r'{"stdout":"VLLM_USE_FASTOKENS=<redacted>\nnext"}'),
        (
            r'{"command":"export VLLM_USE_FASTOKENS=\"1\" && run"}',
            r'{"command":"export VLLM_USE_FASTOKENS=\"<redacted>\" && run"}',
        ),
        (
            """{"command":"bash -c 'export VLLM_USE_FASTOKENS=1'"}""",
            """{"command":"bash -c 'export VLLM_USE_FASTOKENS=<redacted>'"}""",
        ),
        (
            r"""{"command":"bash -c 'export VLLM_USE_FASTOKENS=\"1\"'"}""",
            r"""{"command":"bash -c 'export VLLM_USE_FASTOKENS=\"<redacted>\"'"}""",
        ),
        (
            """{"command":"bash -c 'export VLLM_USE_FASTOKENS=1''2'"}""",
            """{"command":"bash -c 'export VLLM_USE_FASTOKENS=1''2'"}""",
        ),
        ('export VLLM_USE_FASTOKENS=1"1"', 'export VLLM_USE_FASTOKENS=1"1"'),
    ],
)
def test_private_control_in_quoted_command(text, expected):
    from collector.fpm_forward.private_inputs import redact

    assert redact(text, {"VLLM_USE_FASTOKENS": "1"}) == expected


@pytest.mark.parametrize(
    "name,value",
    [
        ("VLLM_USE_FASTOKENS", "1"),
        ("CUDA_CACHE_MAXSIZE", "4294967296"),
        ("HF_HUB_OFFLINE", "False"),
        ("TRANSFORMERS_OFFLINE", "YES"),
    ],
)
def test_private_control_requires_its_environment_name(name, value):
    from collector.fpm_forward.private_inputs import redact

    values = {name: value}
    encoded = json.dumps(value)
    assert redact(f"export {name}={value}", values) == f"export {name}=<redacted>"
    assert json.loads(redact(f'{{"{name}": {encoded}}}', values)) == {name: "<redacted>"}
    assert json.loads(redact(f'{{"name": "{name}", "value": {encoded}}}', values)) == {
        "name": name,
        "value": "<redacted>",
    }
    assert json.loads(redact(f'{{"value": {encoded}, "name": "{name}"}}', values)) == {
        "value": "<redacted>",
        "name": name,
    }
    unrelated = (
        f'seen {value} OTHER_{name}={encoded} {name}={value}suffix\n{{"value": {encoded}, "name": "{name}_OTHER"}}'
    )
    assert redact(unrelated, values) == unrelated


def test_private_control_in_yaml_and_embedded_shell_command():
    from collector.fpm_forward.private_inputs import redact

    name = "VLLM_USE_FASTOKENS"
    values = {name: "1"}
    assert redact(f"env:\n- name: {name}\n  value: 1\n- name: {name}_OTHER\n  value: 1\n", values) == (
        f"env:\n- name: {name}\n  value: <redacted>\n- name: {name}_OTHER\n  value: 1\n"
    )
    assert redact(f"{{value: 1, name: {name}}}", values) == f"{{value: <redacted>, name: {name}}}"
    assert json.loads(redact(f'{{"command": "{name}=1 run"}}', values)) == {"command": f"{name}=<redacted> run"}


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


@pytest.mark.parametrize(
    "name,value",
    [
        ("HTTP_AUTHORIZATION", "12345678901234567890"),
        ("API_KEY_PRIMARY", "demo42"),
        ("X", "1"),
        ("VLLM_USE_FASTOKENS", "demo42"),
        ("VLLM_USE_FASTOKENS", "true"),
        ("CUDA_CACHE_MAXSIZE", "4294967297"),
        ("CUDA_CACHE_MAXSIZE", "\uff14"),
    ],
)
def test_retained_diagnostics_mask_private_inputs_without_names(tmp_path, name, value):
    from collector.fpm_forward.config import archive_generator_overrides
    from collector.fpm_forward.private_inputs import private_values, redact_diagnostics

    deployment = archive_generator_overrides({"K8sConfig": {"extra_env": [{"name": name, "value": value}]}})
    values = private_values(deployment, verify=True, environment={name: value})
    path = tmp_path / "logs" / "worker.log"
    path.parent.mkdir()
    path.write_text(f"{name}={value}\nrejected {value}\n")

    redact_diagnostics(tmp_path, values)

    assert path.read_text() == f"{name}=<redacted>\nrejected <redacted>\n"


def test_retained_worker_diagnostics_preserve_unrelated_short_values(tmp_path):
    from collector.fpm_forward.private_inputs import redact_diagnostics

    path = tmp_path / "logs" / "worker.log"
    path.parent.mkdir()
    path.write_text("2026-12-17 11:11:11 VLLM_USE_FASTOKENS=1 batch=111 cache_bytes=4294967296\n")
    config = path.with_suffix(".json")
    config.write_text(
        '{"VLLM_USE_FASTOKENS": 1, "env": [{"value": true, "name": "HF_HUB_OFFLINE"}], '
        '"CUDA_CACHE_MAXSIZE": 4294967296, "ratio": 0.9, "rank": 1, "ready": true}'
    )
    redact_diagnostics(
        tmp_path, {"VLLM_USE_FASTOKENS": "1", "HF_HUB_OFFLINE": "True", "CUDA_CACHE_MAXSIZE": "4294967296"}
    )
    assert path.read_text() == "2026-12-17 11:11:11 VLLM_USE_FASTOKENS=<redacted> batch=111 cache_bytes=4294967296\n"
    assert json.loads(config.read_text()) == {
        "VLLM_USE_FASTOKENS": "<redacted>",
        "env": [{"value": "<redacted>", "name": "HF_HUB_OFFLINE"}],
        "CUDA_CACHE_MAXSIZE": "<redacted>",
        "ratio": 0.9,
        "rank": 1,
        "ready": True,
    }


@pytest.mark.parametrize(
    "entry,key",
    [
        ({"VLLM_USE_FASTOKENS": "1"}, "VLLM_USE_FASTOKENS"),
        ({"name": "VLLM_USE_FASTOKENS", "value": 1}, "value"),
        ({"value": "1", "name": "VLLM_USE_FASTOKENS"}, "value"),
    ],
)
def test_retained_log_masks_controls_in_nested_json(tmp_path, entry, key):
    from collector.fpm_forward.private_inputs import redact_diagnostics

    path = tmp_path / "logs" / "worker.log"
    path.parent.mkdir()
    path.write_text(json.dumps({"message": json.dumps(entry), "rank": 1}) + "\n")

    redact_diagnostics(tmp_path, {"VLLM_USE_FASTOKENS": "1"})

    assert json.loads(path.read_text()) == {"message": json.dumps({**entry, key: "<redacted>"}), "rank": 1}


@pytest.mark.parametrize(
    "suffix,expected_suffix",
    [('"}', '"}\n'), ("", ""), ("\n", "\n"), ('\n{"rank": 1}\n', '\n{"rank": 1}\n')],
)
def test_retained_diagnostics_mask_complete_values_in_truncated_json(tmp_path, suffix, expected_suffix):
    from collector.fpm_forward.private_inputs import redact_diagnostics

    path = tmp_path / "logs" / "worker.json"
    path.parent.mkdir()
    path.write_text('{"VLLM_USE_FASTOKENS": "1' + suffix)

    redact_diagnostics(tmp_path, {"VLLM_USE_FASTOKENS": "1"})

    assert path.read_text() == '{"VLLM_USE_FASTOKENS": "<redacted>' + expected_suffix


@pytest.mark.parametrize(
    "trace,expected",
    [
        ("+ HF_HUB_OFFLINE=$'true", "+ HF_HUB_OFFLINE=<redacted>"),
        ("+ export $'HF_HUB_OFFLINE=true\n", "+ export $'HF_HUB_OFFLINE=<redacted>\n"),
        ("+ HF_HUB_OFFLINE=$'true more'", "+ HF_HUB_OFFLINE=$'true more'"),
    ],
)
def test_private_control_in_truncated_ansi_c_assignment(trace, expected):
    from collector.fpm_forward.private_inputs import redact

    assert redact(trace, {"HF_HUB_OFFLINE": "true"}) == expected


@pytest.mark.parametrize(
    "broad_value,expected",
    [
        ("CUDA_CACHE_MAXSIZE", "<redacted>=<redacted> kept\n"),
        ("CUDA_CACHE_MAXSIZE=4294967296", "<redacted> kept\n"),
        ("CUDA_CACHE_MAXSIZE=429", "<redacted> kept\n"),
        ("4294967296 kept", "CUDA_CACHE_MAXSIZE=<redacted>\n"),
    ],
)
def test_retained_diagnostics_mask_overlapping_private_values(tmp_path, broad_value, expected):
    from collector.fpm_forward.private_inputs import redact_diagnostics

    path = tmp_path / "logs" / "worker.log"
    path.parent.mkdir()
    path.write_text("CUDA_CACHE_MAXSIZE=4294967296 kept\n")

    redact_diagnostics(tmp_path, {"CUDA_CACHE_MAXSIZE": "4294967296", "OTHER_PRIVATE_INPUT": broad_value})

    assert path.read_text() == expected


@pytest.mark.parametrize("suffix", ['"', ""])
def test_private_assignment_quotes_can_also_be_credentials(suffix):
    from collector.fpm_forward.private_inputs import redact

    assert redact(f'VLLM_USE_FASTOKENS="1{suffix}', {"VLLM_USE_FASTOKENS": "1", "HF_TOKEN": '"'}) == (
        "VLLM_USE_FASTOKENS=" + "<redacted>" * (2 + len(suffix))
    )


def test_private_json_scalar_does_not_restore_redacted_quotes():
    from collector.fpm_forward.private_inputs import redact

    assert redact('{"VLLM_USE_FASTOKENS": 1}', {"VLLM_USE_FASTOKENS": "1", "HF_TOKEN": '"'}) == (
        "{<redacted>VLLM_USE_FASTOKENS<redacted>: <redacted>}"
    )


def test_nested_json_scalar_does_not_restore_redacted_escaped_quotes():
    from collector.fpm_forward.private_inputs import redact

    log = json.dumps({"message": json.dumps({"VLLM_USE_FASTOKENS": 1})})
    assert json.loads(redact(log, {"VLLM_USE_FASTOKENS": "1", "HF_TOKEN": r"\""})) == {
        "message": "{<redacted>VLLM_USE_FASTOKENS<redacted>: <redacted>}"
    }


@pytest.mark.parametrize("nested", [False, True])
def test_json_scalar_redaction_does_not_recreate_private_value_at_boundary(nested):
    from collector.fpm_forward.private_inputs import diagnostic_value_forms, redact

    private_value = '"}'
    entry = json.dumps({"VLLM_USE_FASTOKENS": 1})
    log = json.dumps({"message": entry}) if nested else entry
    result = redact(log, {"VLLM_USE_FASTOKENS": "1", "HF_TOKEN": private_value})

    assert ": <redacted>}" in result
    assert all(form not in result for form in diagnostic_value_forms(private_value))


@pytest.mark.parametrize("locale", ["C", "C.UTF-8"])
@pytest.mark.parametrize("value", ["x'y", 'sample\' with "quotes" and $sign', "xy", "é", "é\x01", "\x1b"])
def test_bash_trace_redacts_private_arguments_and_embedded_values(value, locale):
    from collector.fpm_forward.private_inputs import redact

    trace = subprocess.run(
        ["bash", "-xc", ': "$SAMPLE_LABEL"; : "before $SAMPLE_LABEL after"'],
        env={"SAMPLE_LABEL": value, "LC_ALL": locale},
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    sanitized = redact(trace, {"SAMPLE_LABEL": value})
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
        return redact(text, {"SAMPLE_LABEL": value})

    if standalone_ansi:
        assert sanitize(whole) == "<redacted>"
        assert sanitize(whole[:-1]) == "<redacted>"
    expected_tail = "<redacted>" if value == "\x1b" else r"\E"
    assert sanitize(embedded) == f"$'before<redacted>after{expected_tail}'"
    if value == "\x1b":
        assert sanitize(r"unquoted example: \Example") == r"unquoted example: \Example"
