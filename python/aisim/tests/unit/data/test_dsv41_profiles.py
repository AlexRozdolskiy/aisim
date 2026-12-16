# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import shutil

import pytest
import yaml

from aisim_core.data import dsv41
from aisim_core.data.ensure import MissingDataError

pytestmark = pytest.mark.unit


def _profile_cache(tmp_path, monkeypatch, tp, profile, *, override_family=None):
    monkeypatch.setattr(dsv41, "default_systems_path", lambda: str(tmp_path))
    root = tmp_path / "op-profiles/dsv41" / profile
    root.mkdir(parents=True)
    for system in ["b300_sxm", "gb300"] if tp == 4 else ["b300_sxm"]:
        spec = dsv41.PACKAGED_SYSTEMS_DIR / "profiles/dsv41" / profile / f"{system}.yaml"
        shutil.copyfile(spec, root / spec.name)
        for family, name in dsv41._TABLES.items():
            version = "2.29.7" if family == "comm/nccl" else dsv41._SGLANG_VERSIONS[tp, system]
            if family == override_family:
                version = "2.29.8" if family == "comm/nccl" else "dev-other"
            folder = root / "data" / system / family / version
            folder.mkdir(parents=True)
            content = f"{profile}/{system}/{name}".encode()
            (folder / f"{name}.parquet").write_bytes(content)
            metadata = {"tables": {name: {"data_sha256": hashlib.sha256(content).hexdigest()}}}
            (folder / "collection_meta.yaml").write_text(yaml.safe_dump(metadata))
    hashes = {
        path.relative_to(tmp_path).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (root / "data").rglob("*")
        if path.is_file()
    }
    (tmp_path / dsv41.MARKER).write_text(json.dumps({"profile_sha256": hashes}))
    return root


@pytest.mark.parametrize(
    "tp,replay,profile",
    [(4, False, "full"), (4, True, "decoder_bounded"), (2, False, "tp2/full"), (2, True, "tp2/decoder_bounded")],
)
def test_selects_only_matching_complete_profile(tmp_path, monkeypatch, tp, replay, profile):
    root = _profile_cache(tmp_path, monkeypatch, tp, profile)
    assert dsv41.dsv41_systems_path(tp_size=tp, decoder_replay=replay) == root
    with pytest.raises(MissingDataError, match="Missing"):
        dsv41.dsv41_systems_path(tp_size=tp, decoder_replay=not replay)
    cached = root / "b300_sxm.yaml"
    original = cached.read_bytes()
    cached.write_bytes(original.replace(b"data/b300_sxm", b"data/other"))
    with pytest.raises(MissingDataError, match="hardware spec mismatch"):
        dsv41.dsv41_systems_path(tp_size=tp, decoder_replay=replay)
    cached.write_bytes(original)
    table = root / "data/b300_sxm/dsv41/sglang" / dsv41._SGLANG_VERSIONS[tp, "b300_sxm"] / "dsv41_module_perf.parquet"
    table.write_bytes(b"corrupt")
    with pytest.raises(MissingDataError, match="checksum mismatch"):
        dsv41.dsv41_systems_path(tp_size=tp, decoder_replay=replay)
    table.unlink()
    with pytest.raises(MissingDataError, match="Expected one"):
        dsv41.dsv41_systems_path(tp_size=tp, decoder_replay=replay)


@pytest.mark.parametrize("family", ["comm/nccl", "dsv41/sglang", "gemm/sglang", "moe/sglang"])
def test_rejects_override_with_verified_files_under_an_incompatible_version(tmp_path, monkeypatch, family):
    # The marker records the override's actual paths and hashes, including the wrong version.
    _profile_cache(tmp_path, monkeypatch, 2, "tp2/full", override_family=family)
    with pytest.raises(MissingDataError, match=r"version (2\.29\.7|dev-c4ca651192e5-tp267c0e788b4b2)"):
        dsv41.dsv41_systems_path(tp_size=2)


@pytest.mark.parametrize("change", ["wrong_version", "other_profile", "edited_sidecar"])
def test_rejects_consistent_table_and_sidecar_outside_their_manifest(tmp_path, monkeypatch, change):
    root = _profile_cache(tmp_path, monkeypatch, 4, "full")
    assert dsv41.dsv41_systems_path() == root
    directory = root / "data/b300_sxm/dsv41/sglang/dev-c4ca651192e5"
    sidecar = directory / "collection_meta.yaml"
    if change == "wrong_version":
        directory.rename(directory.with_name("v2"))
    elif change == "other_profile":
        content = b"decoder_bounded/b300_sxm/dsv41_module_perf"
        (directory / "dsv41_module_perf.parquet").write_bytes(content)
        metadata = {"tables": {"dsv41_module_perf": {"data_sha256": hashlib.sha256(content).hexdigest()}}}
        sidecar.write_text(yaml.safe_dump(metadata))
    else:
        sidecar.write_text(sidecar.read_text() + "source: changed\n")
    with pytest.raises(MissingDataError, match="version dev-" if change == "wrong_version" else "checksum mismatch"):
        dsv41.dsv41_systems_path()


@pytest.mark.parametrize(
    "extra_path",
    [
        "other/sglang/dev-c4ca651192e5/dsv41_module_perf.parquet",
        "gemm/sglang/dev-c4ca651192e5/dsv41_module_perf.parquet",
        "sglang/dev-c4ca651192e5/dsv41_module_perf.parquet",
    ],
)
def test_rejects_unexpected_tables_in_native_lookup_directories(tmp_path, monkeypatch, extra_path):
    root = _profile_cache(tmp_path, monkeypatch, 4, "full")
    assert dsv41.dsv41_systems_path() == root
    source = root / "data/b300_sxm/dsv41/sglang/dev-c4ca651192e5"
    table = root / "data/b300_sxm" / extra_path
    table.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / table.name, table)
    sidecar = table.with_name("collection_meta.yaml")
    if not sidecar.exists():
        shutil.copyfile(source / "collection_meta.yaml", sidecar)
    with pytest.raises(MissingDataError, match="Unexpected DeepSeek-V4.1 table"):
        dsv41.dsv41_systems_path()
    table.unlink()
    assert dsv41.dsv41_systems_path() == root


def test_rejects_extra_regular_file_beside_verified_table(tmp_path, monkeypatch):
    root = _profile_cache(tmp_path, monkeypatch, 4, "full")
    extra = root / "data/b300_sxm/dsv41/sglang/dev-c4ca651192e5/README.txt"
    extra.write_text("local note")
    with pytest.raises(MissingDataError, match=r"README\.txt"):
        dsv41.dsv41_systems_path()
    extra.unlink()
    assert dsv41.dsv41_systems_path() == root


@pytest.mark.parametrize("target", ["data", "profile", "sibling"])
def test_rejects_symlinked_profile_paths(tmp_path, monkeypatch, target):
    root = _profile_cache(tmp_path, monkeypatch, 4, "full")
    if target == "sibling":
        link = root / "data/b300_sxm/extra"
        destination = link.with_name("gemm")
    else:
        link = root / "data" if target == "data" else root
        destination = link.rename(tmp_path / "original")
    try:
        link.symlink_to(destination, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Creating symlinks requires Windows developer mode or symlink privileges")
        raise
    with pytest.raises(MissingDataError, match="symlink"):
        dsv41.dsv41_systems_path()
    link.unlink()
    if target != "sibling":
        destination.rename(link)
    assert dsv41.dsv41_systems_path() == root


@pytest.mark.parametrize("marker", ["{}", "invalid", '{"profile_sha256": null}'])
def test_rejects_missing_or_invalid_profile_digests(tmp_path, monkeypatch, marker):
    _profile_cache(tmp_path, monkeypatch, 4, "full")
    (tmp_path / dsv41.MARKER).write_text(marker)
    with pytest.raises(MissingDataError, match="profile digests"):
        dsv41.dsv41_systems_path()


def test_invalid_tp_does_not_download(monkeypatch):
    monkeypatch.setattr(dsv41, "default_systems_path", lambda: pytest.fail("unexpected download"))
    with pytest.raises(ValueError, match="TP2 and TP4"):
        dsv41.dsv41_systems_path(tp_size=8)
