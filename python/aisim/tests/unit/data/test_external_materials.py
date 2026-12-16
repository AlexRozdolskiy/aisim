# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The first external request must follow the user notice, including outside the CLI."""

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from aisim_core.data import _external_materials as notice
from aisim_core.data.fetch import HfTransport
from aisim_core.sdk import hf_model_files, utils

pytestmark = pytest.mark.unit
SHA = "a" * 40


def _capture_stderr(monkeypatch):
    monkeypatch.setattr(notice, "_shown", False)
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    return stream


def test_notice_matches_the_repository_and_package_readmes():
    package = Path(__file__).resolve().parents[3]
    for root in (package, package.parents[1]):
        assert f"**{notice.NOTICE}**" in (root / "README.md").read_text()


@pytest.mark.parametrize("revision", ["main", SHA])
def test_python_model_lookup_warns_before_first_request_and_stays_silent_on_cache_hit(monkeypatch, revision):
    stderr = _capture_stderr(monkeypatch)
    requests = []

    def download(request, **kwargs):
        assert stderr.getvalue() == notice.NOTICE + "\n"
        requests.append(request.full_url)
        return io.BytesIO(
            json.dumps({"sha": SHA} if "/revision/" in request.full_url else {"model_type": "test"}).encode()
        )

    transport = hf_model_files.UrllibTransport(urlopen=download, headers=dict)
    args = ("acme/example", "config.json")
    assert hf_model_files.load_model_json(*args, revision=revision, transport=transport, offline=False) == {
        "model_type": "test"
    }
    assert len(requests) == (2 if revision == "main" else 1)
    monkeypatch.setattr(notice, "_shown", False)
    assert hf_model_files.load_model_json(*args, revision=revision, offline=True) == {"model_type": "test"}
    assert stderr.getvalue() == notice.NOTICE + "\n"


def test_explicit_model_alias_resolution_warns_before_request(monkeypatch):
    stderr = _capture_stderr(monkeypatch)

    def download(request, **kwargs):
        assert stderr.getvalue() == notice.NOTICE + "\n"
        return io.BytesIO(json.dumps({"sha": SHA}).encode())

    monkeypatch.delenv("AISIM_DATA_OFFLINE", raising=False)
    monkeypatch.setattr(utils, "_get_hf_auth_headers", dict)
    monkeypatch.setattr(utils.urllib.request, "urlopen", download)
    assert utils._resolve_hf_revision("acme/example", SHA) == SHA
    assert not stderr.getvalue()
    assert utils._resolve_hf_revision("acme/example", "main") == SHA


def test_concurrent_dataset_downloads_share_one_notice(monkeypatch, tmp_path):
    import huggingface_hub

    stderr = _capture_stderr(monkeypatch)
    data = tmp_path / "data"
    data.write_bytes(b"data")

    def download(**kwargs):
        assert stderr.getvalue() == notice.NOTICE + "\n"
        return data

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    transport = HfTransport(token=False)

    def read(index):
        return b"".join(transport.open_file("acme/dataset", SHA, str(index)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(read, range(8))) == [b"data"] * 8
    assert stderr.getvalue() == notice.NOTICE + "\n"
