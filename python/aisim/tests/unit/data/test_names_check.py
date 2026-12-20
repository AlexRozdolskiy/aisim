# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``check_names``, the library behind ``aisim data validate``: non-canonical names, with the name to use."""

import json

import pytest

from aisim.data_validate import validate_local
from aisim_core.data import Identity, Manifest, configuration_id
from aisim_core.data.e2e import E2eConfigurationData, E2eManifestBody, ObservationRow, make_metric, write_configuration
from aisim_core.data.names_check import check_names

pytestmark = pytest.mark.unit


def _e2e(root, prefix="", **body_over):
    fields = dict(
        origin="self-collected",
        model_id="Qwen/Qwen3.5-397B-A17B",
        deployment="aggregated",
        hardware="b300_sxm",
        framework="vllm",
        framework_version="0.31.0",
        parallelism={"aggregated": {"tp": 8}},
        parallelism_complete=True,
        precision={"weights": "bfloat16"},
        source_kind="developer",
    )
    fields.update(body_over)
    body = E2eManifestBody(**fields)
    obs = ObservationRow(
        observation_id="o1",
        configuration_id=body.configuration_id(),
        record_sha256="0" * 64,
        source_kind="developer",
        outcome="complete",
    )
    metric = make_metric("o1", "ttft", "median", 1.0, "ms")
    return write_configuration(root, E2eConfigurationData(body, [obs], [metric]), prefix=prefix)


def _fpm_manifest(root, hardware, precision):
    identity = Identity(
        hardware=hardware,
        framework="sglang",
        framework_version="0.5.20",
        operation_family=None,
        model="m/x",
        effective_settings={},
        unresolved_identity=None,
        precision={"weights": precision},
    )
    manifest = Manifest(
        schema_version="aisim-artifact-manifest/v1",
        category="fpm",
        purpose="execution-profile",
        configuration_id=configuration_id("fpm", "execution-profile", identity),
        identity=identity,
        requested_settings=None,
        artifacts=[
            {
                "artifact_id": "a",
                "path": "a.json",
                "role": "profile",
                "format": "json",
                "schema": "s/v1",
                "sha256": "0" * 64,
                "bytes": 1,
            }
        ],
        provenance={},
        evidence_gaps=[],
    )
    (root / "aisim-manifest.json").write_text(manifest.model_dump_json(by_alias=True))


def test_canonical_e2e_and_fpm_are_clean(tmp_path):
    _e2e(tmp_path)
    fpm = tmp_path / "fpm"
    fpm.mkdir()
    _fpm_manifest(fpm, "b300_sxm", "nvfp4")
    assert check_names(tmp_path) == ([], [])


def test_non_canonical_names_are_reported_with_the_canonical_spelling(tmp_path):
    _e2e(tmp_path, hardware="B300", precision={"weights": "bf16"})
    fpm = tmp_path / "fpm"
    fpm.mkdir()
    _fpm_manifest(fpm, "h200", "fp16")
    findings, errors = check_names(tmp_path)
    assert errors == []
    by = {(f.finding.kind, f.finding.value): f.finding.canonical for f in findings}
    assert by[("hardware", "B300")] == "b300_sxm"
    assert by[("precision", "bf16")] == "bfloat16"
    assert by[("hardware", "h200")] == "h200_sxm"
    assert by[("precision", "fp16")] == "float16"


@pytest.mark.parametrize("scope", ["root", "category-directory", "manifest-file"])
def test_e2e_artifacts_resolve_from_the_dataset_root_whatever_is_checked(tmp_path, scope):
    manifest = _e2e(tmp_path, prefix="data", hardware="B300")  # artifact paths are dataset-root relative
    target = {
        "root": tmp_path,
        "category-directory": tmp_path / "data" / "e2e",
        "manifest-file": tmp_path / manifest,
    }[scope]
    findings, errors = check_names(target)
    assert errors == []
    assert {(f.finding.kind, f.finding.value) for f in findings} == {("hardware", "B300")}


@pytest.mark.parametrize("logical", [False, True])
@pytest.mark.parametrize("scope", ["root", "category-directory", "manifest-file"])
def test_moved_e2e_artifacts_use_catalog_resolution(tmp_path, logical, scope):
    from aisim_core.data.catalog import build_catalog
    from aisim_core.data.e2e import load_e2e
    from aisim_core.data.mirror import validate_tree
    from aisim_core.data.promote import register_manifests
    from aisim_core.data.schemas import write_snapshots
    from tests.unit.data.test_fetch import _artifact_json

    relative = _e2e(tmp_path, prefix="data")
    path = tmp_path / relative
    manifest = json.loads(path.read_text())
    for artifact in manifest["artifacts"]:
        source = tmp_path / artifact["path"]
        physical = "data/fpm/" + source.name
        (tmp_path / physical).parent.mkdir(parents=True, exist_ok=True)
        source.rename(tmp_path / physical)
        artifact["path"] = physical.replace("data/fpm/", "data/", 1) if logical else physical
    path.write_text(json.dumps(manifest))
    register_manifests(tmp_path, [relative], "org/dataset")
    dataset_path = tmp_path / "catalog/dataset.json"
    dataset = json.loads(dataset_path.read_text())
    index = json.dumps({"schema_version": "aisim-category-index/v1", "category": "fpm", "entries": []}).encode()
    (tmp_path / "catalog/fpm.json").write_bytes(index)
    dataset["categories"]["fpm"] = {
        "root": "data/fpm", "layout": "category",
        "index": _artifact_json("index", "catalog/fpm.json", index, format="json", schema="aisim-category-index/v1"),
    }  # fmt: skip
    dataset_path.write_text(json.dumps(dataset))
    build_catalog(tmp_path)
    write_snapshots(tmp_path / "catalog/schemas")

    report = validate_tree(tmp_path, repo="org/dataset", profile="public")
    assert report.ok, report.errors
    assert len(load_e2e(tmp_path, relative).observations) == 1
    target = {"root": tmp_path, "category-directory": path.parent, "manifest-file": path}[scope]
    assert check_names(target) == ([], [])
    local = validate_local(target)
    assert local["ok"], local


def test_a_truncated_manifest_in_a_directory_is_an_error_like_the_file_checked_directly(tmp_path):
    manifest = _e2e(tmp_path)
    path = tmp_path / manifest
    path.write_text(path.read_text()[:40])  # truncated
    findings, errors = check_names(tmp_path)
    assert findings == [] and len(errors) == 1 and errors[0].startswith(manifest)
    assert check_names(path)[1], "checking the file directly reports an error too"
    assert validate_local(tmp_path)["ok"] is False  # the documented directory precheck (`aisim data validate`) fails
