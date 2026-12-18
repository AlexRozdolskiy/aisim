# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deployment startup inputs survive the public collection command."""

import argparse
import hashlib
import json
import re
import subprocess
import traceback

import pytest
from aisimulate.support.fpm import fpm_cli_args
from aisimulate.support.schema import FPMDeployment, SupportRequest

pytestmark = pytest.mark.unit


def test_environment_reaches_formal_generator_arguments(tmp_path):
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": "fixture/model",
                "model_revision": "a" * 40,
                "model_kind": "moe",
                "framework": "vllm",
                "framework_version": "0.28.0",
                "gpu": "gb300",
                "interconnect": "nvlink",
            },
        }
    )
    env = [{"name": "PYTHONPATH", "value": "/runtime/dynamo:/runtime/wheel"}]
    deployment = FPMDeployment(executor="slurm", image="fixture.sqsh", extra_env=env)
    command = fpm_cli_args(request, output_dir=tmp_path, plan_only=True, deployment=deployment)
    assert "K8sConfig.extra_env=" + json.dumps(env) in command
    assert "--extra-env" not in command
    assert "extra_env" not in FPMDeployment().model_dump(exclude_none=True)


@pytest.mark.parametrize(
    "env",
    [
        [{"name": "BAD-NAME", "value": "x"}],
        [{"name": "PYTHONPATH", "value": "x"}, {"name": "PYTHONPATH", "value": "y"}],
        [{"name": "PYTHONPATH", "value": "x", "unknown": "x"}],
        [{"name": "PYTHONPATH", "value": "x\x00y"}],
        [{"name": "PYTHONHOME", "value": "/alternate/python"}],
    ],
)
def test_deployment_rejects_ambiguous_environment(env):
    with pytest.raises(ValueError, match="extra_env"):
        FPMDeployment(extra_env=env)


def test_deployment_names_both_supported_environment_forms():
    with pytest.raises(ValueError, match=r"\{name, value\} or \{name, value_from_env, value_sha256\}"):
        FPMDeployment(extra_env=[{"name": "EXAMPLE", "value_from_env": "EXAMPLE"}])


def test_preview_redacts_environment_credentials_and_keeps_execution_arguments(tmp_path, capsys):
    from aisimulate.support.fpm import run_fpm

    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": "fixture/model",
                "model_revision": "a" * 40,
                "model_kind": "moe",
                "framework": "vllm",
                "framework_version": "0.28.0",
                "gpu": "gb300",
                "interconnect": "nvlink",
            }
        }
    )
    token = "dummy-private-token-746"
    env = [{"name": "HF_TOKEN", "value": token}, {"name": "CUSTOM_AUTH", "value": token}]
    deployment = FPMDeployment(image="fixture:image", extra_env=env)
    assert run_fpm(request, output_dir=tmp_path / "preview", deployment=deployment) == 0
    output = capsys.readouterr().out
    assert token not in output
    assert "<redacted>" in output
    assert "K8sConfig.extra_env=" + json.dumps(env) in fpm_cli_args(
        request, output_dir=tmp_path, plan_only=False, deployment=deployment
    )


@pytest.mark.parametrize("executor", ["slurm", "kubernetes"])
@pytest.mark.parametrize("failure", ["timeout", "stderr", "bytes_stderr", "oserror"])
@pytest.mark.parametrize("token", ["dummy-private-token-746", 'private-"quoted"-\\path\n$secret'])
def test_runtime_probe_failures_redact_environment_and_exception_chain(monkeypatch, executor, failure, token):
    from aisimulate.support import versioning

    deployment = FPMDeployment(
        executor=executor,
        image="fixture:image",
        extra_env=[{"name": "HF_TOKEN", "value": token}, {"name": "EMPTY", "value": ""}],
    )
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic-allocation")

    def fail(command, **kwargs):
        if executor == "slurm":
            assert "HF_TOKEN=" + token not in command
            diagnostic = str(command) + token
        elif "create" in command:
            manifest = json.loads(kwargs["input"])
            assert "env" not in manifest["spec"]["containers"][0]
            assert token not in kwargs["input"]
            return subprocess.CompletedProcess(command, 0, "", "")
        elif "exec" in command:
            assert token not in str(command)
            assert json.loads(kwargs["input"]) == {"HF_TOKEN": token, "EMPTY": ""}
            diagnostic = kwargs["input"]
        else:
            return subprocess.CompletedProcess(command, 0, "", "")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 300, stderr=b"")
        if failure == "oserror":
            raise OSError("probe unavailable: " + token)
        if failure == "bytes_stderr":
            diagnostic = diagnostic.encode()
        raise subprocess.CalledProcessError(1, command, stderr=diagnostic)

    monkeypatch.setattr(versioning.subprocess, "run", fail)
    with pytest.raises(ValueError, match="runtime version detection failed") as error:
        versioning.detect_runtime_versions(deployment)
    rendered = "".join(traceback.format_exception(error.value))
    for value in (token, token.replace("$", "$$")):
        for encoded in (value, repr(value)[1:-1], json.dumps(value)[1:-1]):
            assert encoded not in rendered
    assert error.value.__cause__ is None and error.value.__context__ is None


def test_probe_delivers_archived_private_value_only_over_exec_stdin(monkeypatch):
    from aisimulate.support import versioning

    token = "synthetic-private-probe-value"
    monkeypatch.setenv("HF_TOKEN", token)
    deployment = FPMDeployment(
        image="fixture:image",
        extra_env=[
            {
                "name": "HF_TOKEN",
                "value_from_env": "HF_TOKEN",
                "value_sha256": hashlib.sha256(token.encode()).hexdigest(),
            },
            {"name": "FPM_READINESS_TIMEOUT_SECONDS", "value": "120"},
        ],
    )
    phases = []

    def run(command, *, payload=None, **kwargs):
        assert all(token not in arg for arg in command)
        if "create" in command:
            phases.append("create")
            assert token not in payload
            assert json.loads(payload)["spec"]["containers"][0]["env"] == [
                {"name": "FPM_READINESS_TIMEOUT_SECONDS", "value": "120"}
            ]
        elif "exec" in command:
            phases.append("exec")
            assert json.loads(payload) == {"HF_TOKEN": token}
            return 'AISIM_RUNTIME_VERSION={"backend_version":"0.28.0"}'
        elif "delete" in command:
            phases.append("delete")
        return ""

    monkeypatch.setattr(versioning, "_run", run)
    assert versioning.detect_runtime_versions(deployment) == {"backend_version": "0.28.0"}
    assert phases == ["create", "exec", "delete"]


def test_short_environment_values_preserve_diagnostic_numbers():
    from aisimulate.support.versioning import _redact_diagnostic

    diagnostic = "HF_HUB_OFFLINE=1 --nodes=1 exit status 1 node1 version 0.1.1"
    assert _redact_diagnostic(diagnostic, ("1",), ("HF_HUB_OFFLINE",)) == (
        "HF_HUB_OFFLINE=<redacted> --nodes=1 exit status 1 node1 version 0.1.1"
    )


def test_short_private_value_is_redacted_outside_environment_assignments():
    from aisimulate.support.versioning import _redact_diagnostic

    assert _redact_diagnostic("HF_TOKEN: xyz; rejected xyz", ("xyz",), ("HF_TOKEN",)) == (
        "HF_TOKEN: <redacted>; rejected <redacted>"
    )


def test_retained_worker_log_redacts_normalized_crlf_input(tmp_path):
    from collector.fpm_forward.private_inputs import redact_diagnostics

    path = tmp_path / "logs" / "worker.log"
    path.parent.mkdir()
    value = "fixture-alpha\r\nfixture-beta"
    path.write_bytes(("before " + value + " after\r\n").encode())
    redact_diagnostics(tmp_path, {"TEST_INPUT": value})
    assert path.read_text() == "before <redacted> after\n"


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


def test_shell_quoted_private_value_is_redacted():
    import shlex

    from aisimulate.support.versioning import _redact_diagnostic

    value = "synthetic'quote"
    assert _redact_diagnostic(shlex.quote(value), (value,), ("CUSTOM_AUTH",)) == "<redacted>"


@pytest.mark.parametrize("locale", ["C", "C.UTF-8"])
@pytest.mark.parametrize("value", ["x'y", 'sample\' with "quotes" and $sign', "xy", "é", "é\x01", "\x1b"])
def test_bash_trace_redacts_private_arguments_and_embedded_values(value, locale):
    from aisimulate.support.versioning import _redact_diagnostic
    from collector.fpm_forward.private_inputs import redact

    trace = subprocess.run(
        ["bash", "-xc", ': "$SAMPLE_TOKEN"; : "before $SAMPLE_TOKEN after"'],
        env={"SAMPLE_TOKEN": value, "LC_ALL": locale},
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    for sanitized in (_redact_diagnostic(trace, (value,), ("SAMPLE_TOKEN",)), redact(trace, {"SAMPLE_TOKEN": value})):
        assert sanitized.count("<redacted>") == 2
        assert "before <redacted> after" in sanitized


@pytest.mark.parametrize("locale", ["C", "C.UTF-8"])
@pytest.mark.parametrize("value", ["\x1b", "é\x01", "sample'quote", r"sample\path"])
def test_bash_ansi_c_argument_redacts_its_escaped_private_value(locale, value):
    from aisimulate.support.versioning import _redact_diagnostic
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
    for sanitize in (
        lambda text: _redact_diagnostic(text, (value,), ("SAMPLE_TOKEN",)),
        lambda text: redact(text, {"SAMPLE_TOKEN": value}),
    ):
        if standalone_ansi:
            assert sanitize(whole) == "<redacted>"
        expected_tail = "<redacted>" if value == "\x1b" else r"\E"
        assert sanitize(embedded) == f"$'before<redacted>after{expected_tail}'"
        if value == "\x1b":
            assert sanitize(r"unquoted example: \Example") == r"unquoted example: \Example"


@pytest.mark.parametrize("separator", [":", ": ", ":  "])
def test_short_credentials_redacted_in_json_diagnostics(separator):
    from aisimulate.support.versioning import _redact_diagnostic

    diagnostic = '{"name":"CUSTOM_AUTH","value"' + separator + '"s3cr3t","exit_code":1}'
    redacted = _redact_diagnostic(diagnostic, ("s3cr3t",), ("CUSTOM_AUTH",))
    assert json.loads(redacted) == {"name": "CUSTOM_AUTH", "value": "<redacted>", "exit_code": 1}


@pytest.mark.parametrize("failure", ["timeout", "oserror", "returncode"])
def test_probe_fallback_does_not_format_exception_command(monkeypatch, failure):
    from aisimulate.support.versioning import _run

    def fail(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(["HF_TOKEN=short"], 300)
        if failure == "returncode":
            raise subprocess.CalledProcessError(1, ["HF_TOKEN=short"])
        raise OSError("HF_TOKEN=short")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(ValueError) as error:
        _run(["HF_TOKEN=short"])
    assert "short" not in str(error.value)
    if failure == "returncode":
        assert "CalledProcessError (returncode=1)" in str(error.value)


@pytest.mark.parametrize("key", ["name", "value"])
def test_duplicate_extra_env_fields_are_rejected_without_disclosing_values(key):
    from aisimulate.support.cli import _extra_env_argument

    value = '[{"name":"HF_HOME","value":"original","' + key + '":"sensitive-input"}]'
    with pytest.raises(argparse.ArgumentTypeError, match="duplicate object key") as error:
        _extra_env_argument(value)
    assert "sensitive-input" not in str(error.value)


@pytest.mark.parametrize(
    "value",
    [
        "/cache/ascii",
        "/cache/\u007f",
        "/cache/\u0080",
        "/cache/\ufffe\uffff",
        "/cache/😀",
        "/cache/𠮷",
        "/cache/\u0085separator",
        "/cache/\u2028separator\u2029",
    ],
)
def test_public_collection_environment_roundtrips_yaml_unicode(tmp_path, value):
    from collector.fpm_forward.entry import _inline_overrides

    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": "fixture/model",
                "model_revision": "a" * 40,
                "model_kind": "moe",
                "framework": "vllm",
                "framework_version": "0.28.0",
                "gpu": "gb300",
                "interconnect": "nvlink",
            }
        }
    )
    env = [{"name": "HF_HOME", "value": value}]
    command = fpm_cli_args(request, output_dir=tmp_path, plan_only=True, deployment=FPMDeployment(extra_env=env))
    overrides = [command[index + 1] for index, item in enumerate(command) if item == "--generator-set"]
    parsed = _inline_overrides(overrides)
    assert parsed["K8sConfig"]["extra_env"] == env
    assert parsed["K8sConfig"]["extra_env"][0]["value"].encode() == value.encode()


@pytest.mark.parametrize(
    "raw",
    [
        '[{"name":"DYN_BENCH_PREFILL_CONTENT","value":"zeroes","value":"random"}]',
        '[{"name":"FOO","name":"BAR","value":"private-input"}]',
        "[{name: DYN_BENCH_PREFILL_CONTENT, value: zeroes, value: random}]",
        "[{name: FOO, name: BAR, value: private-input}]",
    ],
)
def test_inline_environment_rejects_duplicate_fields(raw):
    from collector.fpm_forward.entry import _inline_overrides

    with pytest.raises(ValueError, match="duplicate object key") as error:
        _inline_overrides(["K8sConfig.extra_env=" + raw])
    assert "private-input" not in str(error.value)


@pytest.mark.parametrize("unquoted", ["1e3", "1.25e3", "NaN", "Infinity"])
def test_inline_environment_preserves_file_yaml_scalar_types(tmp_path, unquoted):
    from collector.fpm_forward.cli import _parser
    from collector.fpm_forward.entry import _load_generator_overrides

    raw = '[{"name":"EXPERIMENT_TAG","value":' + unquoted + "}]"
    config = tmp_path / "overrides.yaml"
    config.write_text("K8sConfig: {extra_env: " + raw + "}")
    flags = (["--generator-config", str(config)], ["--generator-set", "K8sConfig.extra_env=" + raw])
    for inputs in flags:
        parsed = _load_generator_overrides(_parser().parse_args(inputs))
        assert parsed["K8sConfig"]["extra_env"] == [{"name": "EXPERIMENT_TAG", "value": unquoted}]


def test_inline_environment_preserves_yaml_merge_semantics():
    from collector.fpm_forward.entry import _inline_overrides

    raw = "[{<<: {name: DYN_BENCH_PREFILL_CONTENT, value: random}, value: sharegpt}]"
    assert _inline_overrides(["K8sConfig.extra_env=" + raw])["K8sConfig"]["extra_env"] == [
        {"name": "DYN_BENCH_PREFILL_CONTENT", "value": "sharegpt"}
    ]

    shared = "[&first {<<: {name: FIRST, value: old}, value: new}, {<<: *first, name: SECOND}]"
    assert _inline_overrides(["K8sConfig.extra_env=" + shared])["K8sConfig"]["extra_env"] == [
        {"name": "FIRST", "value": "new"},
        {"name": "SECOND", "value": "new"},
    ]


def test_environment_yaml_uses_constructed_key_identity():
    from collector.fpm_forward.entry import _inline_overrides

    assert _inline_overrides(["K8sConfig={<<: {one: 1}, '<<': literal}"])["K8sConfig"] == {"one": 1, "<<": "literal"}
    with pytest.raises(ValueError, match="duplicate object key"):
        _inline_overrides(["K8sConfig={true: first, 1: second}"])


@pytest.mark.parametrize("via_file", [False, True])
def test_complete_generator_mapping_rejects_ambiguous_input(tmp_path, via_file):
    from collector.fpm_forward.cli import _parser
    from collector.fpm_forward.entry import _load_generator_overrides

    value = "{extra_env: [{name: FPM_READINESS_TIMEOUT_SECONDS, value: '900', value: '1'}]}"
    config = tmp_path / "input.yaml"
    config.write_text("K8sConfig: " + value)
    flags = ["--generator-config", str(config)] if via_file else ["--generator-set", "K8sConfig=" + value]
    with pytest.raises(ValueError, match="duplicate object key"):
        _load_generator_overrides(_parser().parse_args(flags))
    config.write_text("K8sConfig: {extra_env: [{name: FPM_READINESS_TIMEOUT_SECONDS, value: '900'}]}")
    merged = _load_generator_overrides(
        _parser().parse_args(
            [
                "--generator-config",
                str(config),
                "--generator-set",
                "K8sConfig.extra_env=[{name: FPM_READINESS_TIMEOUT_SECONDS, value: '1'}]",
            ]
        )
    )
    assert merged["K8sConfig"]["extra_env"] == [{"name": "FPM_READINESS_TIMEOUT_SECONDS", "value": "1"}]


def test_literal_environment_timeout_is_validated_at_deployment_boundary():
    with pytest.raises(ValueError, match="integer from 1 through 3600"):
        FPMDeployment(extra_env=[{"name": "FPM_READINESS_TIMEOUT_SECONDS", "value": "0"}])


@pytest.mark.parametrize("value", [None, "1", "900", "3600", "0", "3601", "reference"])
def test_readiness_preview_requires_a_public_timeout_literal(monkeypatch, value):
    from collector.fpm_forward.cli import _parser
    from collector.fpm_forward.entry import _load_generator_overrides

    def reference(name, literal):
        return {"name": name, "value_from_env": name, "value_sha256": hashlib.sha256(literal.encode()).hexdigest()}

    name = "FPM_READINESS_TIMEOUT_SECONDS"
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv(name, raising=False)
    entries = [reference("HF_HOME", "/private/hf-home")]
    if value is not None:
        entries.append(reference(name, "900") if value == "reference" else {"name": name, "value": value})
    args = _parser().parse_args(["--generator-set", "K8sConfig.extra_env=" + json.dumps(entries)])
    if value in {"reference", "0", "3601"}:
        with pytest.raises(ValueError, match=name + " must be an integer from 1 through 3600, supplied as a literal"):
            _load_generator_overrides(args)
    else:
        assert _load_generator_overrides(args)["K8sConfig"]["extra_env"] == entries


@pytest.mark.parametrize("credential", ["matching", "missing", "changed"])
def test_probe_backed_collection_delivers_caller_literals_privately(tmp_path, monkeypatch, capsys, credential):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from aisimulate.support import collection_readiness, fpm, plan, runtime
    from collector.fpm_forward import entry
    from collector.fpm_forward.cli import _parser
    from collector.fpm_forward.config import archive_generator_overrides, resolve_archived_generator_overrides
    from collector.fpm_forward.private_inputs import private_values

    token = "/synthetic/private-hf-cache"
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": "fixture/model",
                "model_kind": "moe",
                "model_revision": "a" * 40,
                "framework": "vllm",
                "framework_version": "0.28.0",
                "gpu": "gb300",
                "interconnect": "nvlink",
            }
        }
    )
    environment = [{"name": "HF_HOME", "value": token}]
    archived = archive_generator_overrides({"K8sConfig": {"extra_env": environment}})["K8sConfig"]["extra_env"]
    saved = {"executor": "kubernetes", "image": "synthetic:image", "extra_env": archived}
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(
        runtime,
        "runtime_probe_manifest",
        lambda _: {"observations_index": str(tmp_path / "probe/observations.json"), "configuration": "tp1"},
    )
    monkeypatch.setattr(
        runtime,
        "verify_runtime_profile",
        lambda _: {
            "provenance": {
                "launch": {"deployment": saved},
                "instrumentation": {"manifest": "instrumentation/manifest.json"},
            }
        },
    )
    monkeypatch.setattr(runtime, "verify_runtime_acceptance", lambda _: None)
    monkeypatch.setattr(plan, "check_plan", lambda *a, **kw: None)
    monkeypatch.setattr(plan, "plan_lock", lambda *a: nullcontext())
    monkeypatch.setattr(collection_readiness, "assess_readiness", lambda *a, **kw: {"ready_for_full_collection": True})
    commands = []

    def resolve(command):
        commands.append(command)
        args = _parser().parse_args(command[3:])
        options = entry.FPMCollectionOptions.from_args(args)
        return args, (SimpleNamespace(options=options), entry._load_generator_overrides(args))

    monkeypatch.setattr(fpm, "_resolve_execution", resolve)
    deliveries = []

    def execute(args, resolved):
        deliveries.append(resolved[1])
        assert resolved[1]["K8sConfig"]["extra_env"] == archived
        delivered = resolve_archived_generator_overrides(resolved[1])
        assert {"name": "HF_HOME", "value": token} in delivered["K8sConfig"]["extra_env"]
        assert private_values(resolved[1])["HF_HOME"] == token
        return []

    if credential == "matching":
        monkeypatch.setattr(entry, "run_resolved", execute)
    else:
        from collector.fpm_forward import runner

        def unexpected_launch(*args, **kwargs):
            pytest.fail("invalid deployment credentials reached the worker launcher")

        monkeypatch.setattr(runner, "_cell_runner", unexpected_launch)
    supplied = environment if credential == "matching" else None
    deployment = FPMDeployment(image="synthetic:image", extra_env=supplied) if supplied else None
    if credential == "changed":
        monkeypatch.setenv("HF_HOME", "changed-private-cache")
    status = fpm.run_fpm(request, output_dir=tmp_path / "collection", execute=True, smoke=True, deployment=deployment)
    assert status == (0 if credential == "matching" else 1)
    assert bool(deliveries) == (credential == "matching")
    output = capsys.readouterr()
    assert token not in output.out + output.err
    if credential != "matching":
        assert "requires the original value" in output.err
    assert all(token not in " ".join(command) for command in commands)
    for artifact in (tmp_path / "collection").rglob("*"):
        if artifact.is_file():
            assert token not in artifact.read_text()
