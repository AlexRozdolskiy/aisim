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


def _indexed_provenance(root, *, logical, size=2, sensitive=False):
    from aisim_core.data import Artifact, Identity, Manifest, configuration_id
    from aisim_core.data.promote import register_manifests

    physical = "data/fpm/launch.json"
    path = root / physical
    path.parent.mkdir(parents=True)
    data = b"{}" + b" " * (size - 2)
    path.write_bytes(data)
    identity = Identity(
        hardware="h200_sxm", framework="vllm", framework_version="synthetic", model="synthetic/model",
        operation_family=None, effective_settings={}, unresolved_identity=None,
    )  # fmt: skip
    stored = physical.replace("data/fpm/", "data/", 1) if logical else physical
    owner = Manifest(
        schema_version="aisim-artifact-manifest/v1", category="fpm", purpose="execution-profile",
        configuration_id=configuration_id("fpm", "execution-profile", identity), identity=identity,
        requested_settings=None,
        artifacts=[Artifact(
            artifact_id="launch", path=stored, role="fpm-provenance", format="json", schema="unversioned",
            sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
        )],
        provenance={"password": "synthetic-value"} if sensitive else {}, evidence_gaps=[],
    )  # fmt: skip
    manifest_path = "data/fpm/custom-name.json"
    (root / manifest_path).write_text(owner.model_dump_json(by_alias=True))
    register_manifests(root, [manifest_path], "org/dataset")
    return manifest_path, physical, stored


@pytest.mark.parametrize("unrelated_large", [False, True])
@pytest.mark.parametrize("logical", [False, True])
def test_standalone_selected_custom_owner_does_not_depend_on_size(tmp_path, unrelated_large, logical):
    from aisim_core.data.hygiene import CandidatePolicy
    from aisim_core.data.redaction import check_publishable

    manifest, _, _ = _indexed_provenance(tmp_path, logical=logical, sensitive=True)
    if unrelated_large:
        (tmp_path / "data/fpm/unrelated.json").write_bytes(b" " * (CandidatePolicy().max_json_bytes + 1))
    selected = manifest.replace("data/fpm/", "data/", 1) if logical else manifest
    findings = check_publishable(tmp_path, [selected])
    assert [(f.code, f.path) for f in findings] == [("secret", manifest)]


@pytest.mark.parametrize("changed", [None, "replaced", "truncated"])
@pytest.mark.parametrize("logical", [False, True])
def test_standalone_small_artifact_selection_discovers_indexed_owner(tmp_path, changed, logical):
    from aisim_core.data.hygiene import CandidatePolicy
    from aisim_core.data.redaction import check_publishable

    limit = CandidatePolicy().max_json_bytes
    _, physical, stored = _indexed_provenance(tmp_path, logical=logical, size=limit + (changed == "truncated"))
    if changed:
        # Both mutations leave valid JSON exactly at the ordinary limit; verify size and digest pins.
        value = b"[]" if changed == "replaced" else b"{}"
        (tmp_path / physical).write_bytes(value + b" " * (limit - 2))
    for selected in {physical, stored}:
        findings = check_publishable(tmp_path, [selected])
        assert [(f.code, f.path) for f in findings] == ([("hash-mismatch", stored)] if changed else [])


@pytest.mark.parametrize("logical", [False, True])
@pytest.mark.parametrize("invalid_source", [False, True])
def test_stale_preload_cannot_hide_newly_selected_artifact(tmp_path, logical, invalid_source):
    from aisim_core.data import Manifest
    from aisim_core.data.promote import register_manifests
    from aisim_core.data.redaction import check_publishable

    manifest, _, _ = _indexed_provenance(tmp_path, logical=logical)
    old = Manifest.model_validate_json((tmp_path / manifest).read_bytes())
    physical = "data/fpm/new.json"
    stored = "data/new.json" if logical else physical
    data = b'{"password":"synthetic-value"}'
    (tmp_path / physical).write_bytes(data)
    artifact = old.artifacts[0].model_copy(
        update={"artifact_id": "new", "path": stored, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    )
    current = old.model_copy(update={"artifacts": [*old.artifacts, artifact]})
    document = current.model_dump_json(by_alias=True)
    if invalid_source:
        document = '{"artifacts":[],' + document[1:]
    (tmp_path / manifest).write_text(document)
    register_manifests(tmp_path, [manifest], "org/dataset")
    key = "data/custom-name.json" if logical else manifest
    for selected in {physical, stored}:
        for supplied in (None, {key: current}):
            expected = "document-invalid" if invalid_source else "secret"
            assert [f.code for f in check_publishable(tmp_path, [selected], manifests=supplied)] == [expected]
        findings = check_publishable(tmp_path, [selected], manifests={key: old})
        assert [(f.code, f.path) for f in findings] == [("document-invalid", key)]


@pytest.mark.parametrize("logical", [False, True])
@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
def test_selected_indexed_manifest_discovers_its_other_owner(tmp_path, logical, changed, indexed):
    from aisim_core.data import Manifest, configuration_id
    from aisim_core.data.promote import register_manifests
    from aisim_core.data.redaction import check_publishable

    manifest, _, _ = _indexed_provenance(tmp_path, logical=logical)
    path = tmp_path / manifest
    document = path.read_bytes()
    owner = Manifest.model_validate_json(document)
    stored = manifest.replace("data/fpm/", "data/", 1) if logical else manifest
    identity = owner.identity.model_copy(update={"model": "synthetic/other-owner"})
    other = owner.model_copy(update={
        "identity": identity, "configuration_id": configuration_id("fpm", owner.purpose, identity),
        "artifacts": [owner.artifacts[0].model_copy(update={
            "path": stored, "bytes": len(document), "sha256": hashlib.sha256(document).hexdigest(),
            "artifact_schema": "aisim-artifact-manifest/v1",
        })],
    })  # fmt: skip
    other_path = "data/fpm/other-owner.json" if indexed else "data/fpm/other/manifest.json"
    (tmp_path / other_path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / other_path).write_text(other.model_dump_json(by_alias=True))
    if indexed:
        register_manifests(tmp_path, [other_path], "org/dataset")
    if changed:
        path.write_bytes(document + b" ")
        register_manifests(tmp_path, [manifest], "org/dataset")
    for selected in {manifest, stored}:
        for supplied in (None, {stored: owner}, {stored: owner, other_path: other}):
            findings = check_publishable(tmp_path, [selected], manifests=supplied)
            assert [(f.code, f.path) for f in findings] == ([("hash-mismatch", stored)] if changed else [])


def test_small_artifact_discovery_does_not_verify_unselected_large_owners(tmp_path):
    from aisim_core.data import Manifest, configuration_id
    from aisim_core.data.hygiene import CandidatePolicy
    from aisim_core.data.promote import register_manifests
    from aisim_core.data.redaction import check_publishable

    manifest, selected, _ = _indexed_provenance(tmp_path, logical=False)
    owner = Manifest.model_validate_json((tmp_path / manifest).read_bytes())
    data = b"{}" + b" " * CandidatePolicy().max_json_bytes
    large = "data/fpm/unselected.json"
    (tmp_path / large).write_bytes(data)
    artifact = owner.artifacts[0].model_copy(
        update={"path": large, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    )
    identity = owner.identity.model_copy(update={"model": "synthetic/unselected"})
    other = owner.model_copy(update={
        "identity": identity, "configuration_id": configuration_id("fpm", owner.purpose, identity),
        "artifacts": [artifact],
    })  # fmt: skip
    other_path = tmp_path / "data/fpm/other-owner.json"
    other_path.write_text(other.model_dump_json(by_alias=True))
    register_manifests(tmp_path, [other_path.relative_to(tmp_path).as_posix()], "org/dataset")
    other_path.write_text(other.model_dump_json(by_alias=True) + " ")  # pending catalog refresh

    assert check_publishable(tmp_path, [selected]) == []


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


@pytest.mark.parametrize("source", ["missing", None, "", "  ", b"inferencex", 23, "developer", "inferencex"])
def test_observation_disclosure_requires_a_text_source(tmp_path, source):
    from aisim_core.data.e2e import OBSERVATIONS_SCHEMA
    from aisim_core.data.parquet import write_parquet
    from aisim_core.data.redaction import RedactionPolicy, _check_observations

    columns = {"observation_id": ["synthetic"]}
    if source != "missing":
        columns["source_kind"] = [source]
    rel = "observations.parquet"
    path = write_parquet(pa.table(columns), tmp_path / rel, OBSERVATIONS_SCHEMA)
    findings = _check_observations(path, rel, RedactionPolicy())
    if source == "developer":
        assert not findings
    elif source == "inferencex":
        assert [(f.code, f.path) for f in findings] == [("infx-aggregates-only", rel)]
        assert not _check_observations(path, rel, RedactionPolicy(inferencex_disclosure="point-level"))
    else:
        assert [(f.code, f.path) for f in findings] == [("document-invalid", rel)]
        assert "source_kind" in findings[0].message
