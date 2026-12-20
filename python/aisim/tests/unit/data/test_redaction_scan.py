# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit checks for the disclosure scanner's credential, name and URL rules."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aisim_core.data.redaction import DEFAULT_POLICY, _check_table_text, check_disclosure, scan_json_file, scan_value

pytestmark = pytest.mark.unit


_REPORT_URL = "https://www.nvidia.com/en-us/support/submit-security-vulnerability/"
_PGP_URL = "https://www.nvidia.com/en-us/security/pgp-key/"


@pytest.mark.parametrize("url", [_REPORT_URL, _PGP_URL, _REPORT_URL.rstrip("/"), _PGP_URL.rstrip("/")])
def test_public_security_endpoints_are_allowed(url):
    assert not scan_value(url, DEFAULT_POLICY, "README.md", "metadata")


@pytest.mark.parametrize("wrapper", ["<{}>", "'{}'", '"{}"', "`{}`"])
def test_public_security_endpoint_accepts_paired_delimiters(wrapper):
    assert not scan_value(wrapper.format(_REPORT_URL), DEFAULT_POLICY, "README.md", "metadata")


@pytest.mark.parametrize(
    "url",
    [
        "www.nvidia.com",
        "https://www.nvidia.com/",
        "https://www.nvidia.com/en-us/security/private/",
        _REPORT_URL.replace("https:", "http:"),
        _REPORT_URL.replace("www.", "internal."),
        _REPORT_URL.replace(".com/", ".com.example.org/"),
        _REPORT_URL.replace(".com/", ".com:8443/"),
        _REPORT_URL.replace("www.", "user@www."),
        _REPORT_URL.replace("support", "Support"),
        _REPORT_URL + "private",
        _REPORT_URL + "?token=value",
        _REPORT_URL + "#fragment",
        "https://example.org/?next=" + _REPORT_URL,
    ],
)
def test_public_security_endpoint_requires_a_complete_url(url):
    findings = scan_value(f"[Report]({url})", DEFAULT_POLICY, "README.md", "metadata")
    assert "internal-host" in {f.code for f in findings}


@pytest.mark.parametrize("url", [_REPORT_URL, _PGP_URL])
@pytest.mark.parametrize("suffix", [")private", "'private"])
def test_public_security_endpoint_rejects_delimiters_inside_a_path(url, suffix):
    findings = scan_value({"note": url + suffix}, DEFAULT_POLICY, "README.md", "metadata")
    assert "internal-host" in {f.code for f in findings}


def test_public_security_endpoint_does_not_exempt_other_checks():
    note = f"[Report]({_REPORT_URL}) on node7.corp.nvidia.com with Bearer " + "a" * 24
    findings = scan_value({"note": note, "run_url": _PGP_URL}, DEFAULT_POLICY, "README.md", "metadata")
    assert {f.code for f in findings} == {"internal-host", "secret", "run-url"}


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("value", ["synthetic public note", "hf_" + "a" * 24])
def test_unstamped_native_fpm_is_hash_checked_and_fully_scanned(tmp_path, version, value):
    from aisim_core.data import Artifact, Identity, Manifest, configuration_id
    from aisim_core.data.redaction import _check_manifest

    path = tmp_path / "native.parquet"
    pq.write_table(pa.table({"note": [value]}), path)
    original = path.read_bytes()
    identity = Identity(
        hardware="gb300",
        framework="vllm",
        framework_version="synthetic",
        operation_family=None,
        model="synthetic/model",
        effective_settings={},
        unresolved_identity=None,
    )
    artifact = Artifact(
        artifact_id="native",
        path=path.name,
        role="fpm-library",
        format="parquet",
        schema=f"aic_fpm_forward_perf/v{version}",
        sha256=hashlib.sha256(original).hexdigest(),
        bytes=len(original),
        rows=1,
    )
    manifest = Manifest(
        schema_version="aisim-artifact-manifest/v1",
        category="fpm",
        purpose="execution-profile",
        configuration_id=configuration_id("fpm", "execution-profile", identity),
        identity=identity,
        requested_settings=None,
        artifacts=[artifact],
        provenance={},
        evidence_gaps=[],
    )
    findings = _check_manifest(tmp_path, "manifest.json", manifest, DEFAULT_POLICY, set())
    assert ("secret" in {f.code for f in findings}) is value.startswith("hf_")
    assert path.read_bytes() == original
    path.write_bytes(original + b"tampered")
    findings = _check_manifest(tmp_path, "manifest.json", manifest, DEFAULT_POLICY, set())
    assert any(f.code == "hash-mismatch" and "integrity" in f.message for f in findings)
    assert "secret" not in {f.code for f in findings}


@pytest.mark.parametrize("key", ["AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "DOCKER_AUTH_CONFIG"])
def test_cloud_and_registry_credential_fields_are_refused(key):
    assert {f.code for f in scan_value({key: "abc123"}, DEFAULT_POLICY, "p", "w")} == {"secret"}
    assert not scan_value({key: "[REDACTED]"}, DEFAULT_POLICY, "p", "w")


def test_aggregate_text_rejects_urls_but_keeps_plain_status():
    row = {"n_scored": 5, "status": "complete"}
    assert not check_disclosure([row])
    row["status"] = "See https://benchmark.example/report"
    assert "not-aggregate" in {f.code for f in check_disclosure([row])}


def test_scan_json_file_explicit_limit_keeps_snapshot_bound(tmp_path):
    from aisim_core.data.e2e import SNAPSHOT_SCHEMA
    from aisim_core.data.hygiene import CandidatePolicy

    path = tmp_path / "custom.json"
    limit = CandidatePolicy().max_json_bytes + 1
    path.write_bytes(b"{}".ljust(limit))
    assert not scan_json_file(path, DEFAULT_POLICY, path.name, "sidecar", limit=limit)
    with pytest.raises(ValueError, match="byte limit"):
        scan_json_file(path, DEFAULT_POLICY, path.name, "sidecar", limit=limit - 1)
    path.write_bytes(json.dumps({"schema_version": SNAPSHOT_SCHEMA}).encode().ljust(limit))
    findings = scan_json_file(path, DEFAULT_POLICY, path.name, "sidecar", limit=limit)
    assert {f.code for f in findings} == {"json-too-large"}


def test_repeated_key_sidecar_is_refused_not_scanned_as_last_value(tmp_path):
    path = tmp_path / "s.json"
    path.write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        scan_json_file(path, DEFAULT_POLICY, "s.json", "JSON sidecar")


@pytest.mark.parametrize("nested", [False, True])
def test_field_names_are_scanned_without_rows_or_values(tmp_path, nested):
    name = "token_hf_" + "a" * 24
    dtype = pa.struct([pa.field(name, pa.string())]) if nested else pa.string()
    top = "col" if nested else name
    table = pa.table({top: pa.array([], type=dtype)})
    path = tmp_path / "t.parquet"
    pq.write_table(table, path)
    codes = {f.code for f in _check_table_text(table, "t.parquet", DEFAULT_POLICY, "column", path=path)}
    assert "secret" in codes
    clean = pa.table({"col": pa.array([], type=pa.string())})
    pq.write_table(clean, path)
    assert not _check_table_text(clean, "t.parquet", DEFAULT_POLICY, "column", path=path)


@pytest.mark.parametrize("context", ["note", "image"])
def test_aliased_scalars_are_scanned_once_per_field_context(monkeypatch, context):
    from aisim_core.data import redaction
    from aisim_core.data.hygiene import yaml_sidecar_value

    parsed = []
    real = redaction._json_text
    monkeypatch.setattr(redaction, "_json_text", lambda text: parsed.append(text) or real(text))
    scalar = '{"payload": [' + ",".join(['"private-worker:v1"'] * 1000) + "]}"
    # Every list item is one scalar object (an alias); only the field context differs between the two runs.
    document = f"scalar: &big '{scalar}'\n{context}: [{', '.join(['*big'] * 200)}]\n"
    findings = scan_value(yaml_sidecar_value(document.encode()), DEFAULT_POLICY, "p", "w")
    assert len(parsed) == 2  # once under the anchor's own key, once for the aliases' shared context
    # An alias under ``image`` still gets the image-field check; the same scalar under another field does not.
    assert ("image-name" in {f.code for f in findings}) is (context == "image")


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ({"hostname": "gpu-node-17"}, "cluster-detail"),
        ({"host": {"slurm_job_id": "2744440"}}, "cluster-detail"),
        ({"host": {"hostnames": ["gpu-node-17"]}}, "cluster-detail"),
        ({"source": {"job_ids": "2744440,2744442"}}, "cluster-detail"),
        ({"load_average_1m": [15.5, 23.4]}, "cluster-detail"),
        ({"note": "ran on nsc-svg-slurm-1-gpu-50"}, "internal-host"),
        ({"model": "/workspace/tokenization-cost/tokenizers/deepseek"}, "local-path"),
        ({"path": "/lustre/fsw/models/qwen"}, "local-path"),
    ],
)
def test_cluster_hosts_job_ids_and_local_paths_are_refused(value, code):
    assert code in {f.code for f in scan_value(value, DEFAULT_POLICY, "p", "w")}


@pytest.mark.parametrize(
    "value",
    [
        {"model": "deepseek-ai/DeepSeek-V3", "source": "slurm", "cpu_model": "INTEL(R) XEON(R) PLATINUM 8568Y+"},
        {"path": "data/host-cost/vllm/0.31.0/b200_sxm/qwen2/requests.parquet"},
        {"slurm_topology_verified": "true"},
    ],
)
def test_public_identifiers_and_dataset_paths_pass(value):
    assert not scan_value(value, DEFAULT_POLICY, "p", "w")
