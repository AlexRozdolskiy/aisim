# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face model metadata: on-disk cache, commit pinning, offline mode, retry and prefetch (no network)."""

from __future__ import annotations

import argparse
import copy
import email.utils
import errno
import functools
import io
import json
import os
import shlex
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from aisim_core.sdk import hf_model_files as hf
from aisim_core.sdk import utils
from aisim_core.sdk.common import DefaultHFModels
from aisim_core.sdk.hf_model_files import default_cache_root as real_default_cache_root
from tests.private_configs import PRIVATE_CONFIG_NAMES

pytestmark = pytest.mark.unit

MODEL = "acme/Fake-Model"
SHA_A, SHA_B = "a" * 40, "b" * 40
CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "intermediate_size": 14336,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
    "num_experts_per_tok": 0,
}


def _bundled_config(name):
    from aisim_core.sdk.utils import _get_model_config_path

    return json.loads((_get_model_config_path() / f"{name}_config.json").read_text())


# Real checkpoint metadata, so validation runs the model parser on what a run would read.
QWEN_VL = _bundled_config("Qwen--Qwen3-VL-2B-Instruct")


# AISim does not distribute the Llama 4 and Kimi configurations, so they may be absent. They are read on first use:
# only the tests that need one are then skipped (tests/private_configs.py).
@functools.cache
def _llama4_documents():
    config = _bundled_config("meta-llama--Llama-4-Scout-17B-16E-Instruct")
    processor = config.pop("image_processor_config")  # served as the separate preprocessor_config.json
    return config, processor


def llama4_config():
    return _llama4_documents()[0]


def llama4_processor():
    return _llama4_documents()[1]


@functools.cache
def kimi_config():
    return _bundled_config("moonshotai--Kimi-K2.5")


def blob(data) -> bytes:
    return json.dumps(data).encode()


class FakeTransport:
    """A Hugging Face that serves ``files[(repo, sha, name)]`` and resolves ``refs[(repo, revision)]``."""

    def __init__(self, files=None, refs=None, errors=None):
        self.files = {(MODEL, SHA_A, "config.json"): blob(CONFIG), **(files or {})}
        self.refs = {(MODEL, "main"): SHA_A, **(refs or {})}
        self.errors = errors or {}  # (repo, name or "@revision") -> exception to raise
        self.calls: list[tuple[str, ...]] = []

    def resolve_revision(self, repo, revision):
        self.calls.append(("resolve", repo, revision))
        if (repo, f"@{revision}") in self.errors:
            raise self.errors[(repo, f"@{revision}")]
        if (repo, revision) not in self.refs:
            raise hf.HuggingFaceHTTPError(f"{repo}@{revision} not found", 404, "RepoNotFound")
        return self.refs[(repo, revision)]

    def read_file(self, repo, sha, filename):
        self.calls.append(("read", repo, sha, filename))
        if (repo, filename) in self.errors:
            raise self.errors[(repo, filename)]
        return self.files.get((repo, sha, filename))

    @property
    def reads(self):
        return [c[3] for c in self.calls if c[0] == "read"]


@pytest.fixture
def cache(tmp_path):
    return hf.ModelFileCache(tmp_path / "models")


@pytest.fixture(autouse=True)
def _online_by_default(monkeypatch):
    """An ambient AISIM_DATA_OFFLINE must not change this module's cold-cache tests; offline tests set it."""
    monkeypatch.delenv("AISIM_DATA_OFFLINE", raising=False)


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """Nothing in this module reaches Hugging Face: a test injects a transport or none may be built."""

    def refuse():
        raise AssertionError("the test built a real Hugging Face transport")

    monkeypatch.setattr(hf, "make_transport", refuse)


@pytest.fixture
def transport(monkeypatch):
    fake = FakeTransport()
    monkeypatch.setattr(hf, "make_transport", lambda: fake)
    return fake


# ------------------------------------------------------------------ cache and pin


def test_a_download_is_cached_and_read_before_any_network_call(cache):
    first = FakeTransport()
    assert hf.load_model_json(MODEL, "config.json", transport=first, cache=cache) == CONFIG
    assert first.calls == [("resolve", MODEL, "main"), ("read", MODEL, SHA_A, "config.json")]
    assert (cache.root / "acme" / "Fake-Model" / SHA_A / "config.json").is_file()

    second = FakeTransport()  # a new process: nothing in memory, only the disk
    assert hf.load_model_json(MODEL, "config.json", transport=second, cache=cache) == CONFIG
    assert second.calls == []


def test_a_branch_is_pinned_to_the_commit_it_resolved_to(cache):
    first = FakeTransport()
    hf.load_model_json(MODEL, "config.json", transport=first, cache=cache)
    moved = FakeTransport(
        files={(MODEL, SHA_B, "config.json"): blob({**CONFIG, "hidden_size": 8192})}, refs={(MODEL, "main"): SHA_B}
    )
    # main moved upstream; the pin keeps every later run on the commit it was first resolved to.
    assert hf.load_model_json(MODEL, "config.json", transport=moved, cache=cache) == CONFIG
    assert moved.calls == []
    assert cache.pinned(MODEL, "main") == SHA_A


def test_a_corrupt_pin_fails_instead_of_resolving_the_branch_again(cache):
    hf.load_model_json(MODEL, "config.json", transport=FakeTransport(), cache=cache)
    (cache.root / "acme" / "Fake-Model" / "refs" / "main").write_text("not-a-sha")
    moved = FakeTransport(refs={(MODEL, "main"): SHA_B})
    with pytest.raises(hf.HuggingFaceDownloadError, match="does not hold a full commit SHA"):
        hf.load_model_json(MODEL, "config.json", transport=moved, cache=cache)
    assert moved.calls == []
    # --refresh replaces the corrupt pin.
    assert (
        hf.load_model_json(MODEL, "hf_quant_config.json", required=False, transport=moved, cache=cache, refresh=True)
        is None
    )
    assert cache.pinned(MODEL, "main") == SHA_B


def test_offline_recovery_command_names_a_non_default_revision(cache, monkeypatch):
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with pytest.raises(hf.ModelFileMissingError, match=r"--model acme/Fake-Model --revision release/v1`"):
        hf.load_model_json(MODEL, "config.json", revision="release/v1", cache=cache)


def test_refresh_resolves_the_branch_again_and_keeps_the_old_commit_cached(cache):
    hf.load_model_json(MODEL, "config.json", transport=FakeTransport(), cache=cache)
    newer = {**CONFIG, "hidden_size": 8192}
    moved = FakeTransport(files={(MODEL, SHA_B, "config.json"): blob(newer)}, refs={(MODEL, "main"): SHA_B})
    assert hf.load_model_json(MODEL, "config.json", transport=moved, cache=cache, refresh=True) == newer
    assert cache.pinned(MODEL, "main") == SHA_B
    assert (cache.root / "acme" / "Fake-Model" / SHA_A / "config.json").is_file()
    assert hf.load_model_json(MODEL, "config.json", transport=FakeTransport(), cache=cache) == newer


def test_refresh_persists_a_new_pin_even_when_the_commit_is_already_cached(cache):
    hf.load_model_json(MODEL, "config.json", transport=FakeTransport(), cache=cache)
    newer = {**CONFIG, "hidden_size": 8192}
    moved = FakeTransport(files={(MODEL, SHA_B, "config.json"): blob(newer)}, refs={(MODEL, "main"): SHA_B})
    hf.load_model_json(MODEL, "config.json", revision=SHA_B, transport=moved, cache=cache)
    moved.calls.clear()
    assert hf.load_model_json(MODEL, "config.json", transport=moved, cache=cache, refresh=True) == newer
    assert moved.calls == [("resolve", MODEL, "main")]
    assert cache.pinned(MODEL, "main") == SHA_B
    assert hf.load_model_json(MODEL, "config.json", cache=cache, offline=True) == newer


@pytest.mark.parametrize("revision", ["main", SHA_A])
def test_reading_a_pinned_or_explicit_commit_does_not_rewrite_refs(cache, monkeypatch, revision):
    hf.load_model_json(MODEL, "config.json", transport=FakeTransport(), cache=cache)
    monkeypatch.setattr(cache, "pin", lambda *args: pytest.fail("unexpected ref write"))
    assert hf.load_model_json(MODEL, "config.json", revision=revision, cache=cache, offline=True) == CONFIG


def test_a_full_sha_needs_no_resolution_and_is_not_recorded_as_a_ref(cache):
    fake = FakeTransport()
    assert hf.load_model_json(MODEL, "config.json", revision=SHA_A, transport=fake, cache=cache) == CONFIG
    assert fake.calls == [("read", MODEL, SHA_A, "config.json")]
    assert not (cache.root / "acme" / "Fake-Model" / "refs").exists()


def test_other_revisions_resolve_and_pin_independently(cache):
    fake = FakeTransport(
        files={(MODEL, SHA_B, "config.json"): blob({"architectures": ["Other"]})}, refs={(MODEL, "release/v1"): SHA_B}
    )
    assert hf.load_model_json(MODEL, "config.json", revision="release/v1", transport=fake, cache=cache) == {
        "architectures": ["Other"]
    }
    assert cache.pinned(MODEL, "release/v1") == SHA_B and cache.pinned(MODEL, "main") is None
    assert (cache.root / "acme" / "Fake-Model" / "refs" / "release%2Fv1").is_file()


def test_the_cache_is_keyed_by_repository_and_commit(cache):
    other = "acme/Other-Model"
    fake = FakeTransport(
        files={(other, SHA_A, "config.json"): blob({"architectures": ["Other"]})}, refs={(other, "main"): SHA_A}
    )
    assert hf.load_model_json(MODEL, "config.json", transport=fake, cache=cache) == CONFIG
    assert hf.load_model_json(other, "config.json", transport=fake, cache=cache) == {"architectures": ["Other"]}
    assert cache.repos() == [MODEL, other]


def test_a_repository_without_an_owner_has_its_own_directory(cache):
    fake = FakeTransport(files={("gpt2", SHA_A, "config.json"): blob(CONFIG)}, refs={("gpt2", "main"): SHA_A})
    hf.load_model_json("gpt2", "config.json", transport=fake, cache=cache)
    assert (cache.root / "_" / "gpt2" / SHA_A / "config.json").is_file() and cache.repos() == ["gpt2"]


def test_a_file_the_repository_lacks_is_recorded_and_not_asked_for_again(cache):
    first = FakeTransport()
    assert hf.load_model_json(MODEL, "hf_quant_config.json", required=False, transport=first, cache=cache) is None
    assert (cache.root / "acme" / "Fake-Model" / SHA_A / "hf_quant_config.json.absent").is_file()
    second = FakeTransport()
    assert hf.load_model_json(MODEL, "hf_quant_config.json", required=False, transport=second, cache=cache) is None
    assert second.calls == []


def test_a_required_file_the_repository_lacks_raises_a_404(cache):
    fake = FakeTransport()
    del fake.files[(MODEL, SHA_A, "config.json")]
    with pytest.raises(hf.HuggingFaceHTTPError, match="no config.json") as caught:
        hf.load_model_json(MODEL, "config.json", transport=fake, cache=cache)
    assert caught.value.status == 404
    assert cache.pinned(MODEL, "main") is None
    assert cache.read(MODEL, SHA_A, "config.json") == ("absent", None)
    fake.calls.clear()
    with pytest.raises(hf.HuggingFaceHTTPError):  # resolve again, but reuse this commit's cached absence
        hf.load_model_json(MODEL, "config.json", transport=fake, cache=cache)
    assert fake.calls == [("resolve", MODEL, "main")]
    assert cache.pinned(MODEL, "main") is None
    fake.refs[(MODEL, "main")] = SHA_B
    fake.files[(MODEL, SHA_B, "config.json")] = blob(CONFIG)
    assert hf.load_model_json(MODEL, "config.json", transport=fake, cache=cache) == CONFIG
    assert cache.pinned(MODEL, "main") == SHA_B


def test_a_corrupt_cache_entry_is_downloaded_again(cache, caplog):
    hf.load_model_json(MODEL, "config.json", transport=FakeTransport(), cache=cache)
    (cache.root / "acme" / "Fake-Model" / SHA_A / "config.json").write_text("{not json")
    fake = FakeTransport()
    assert hf.load_model_json(MODEL, "config.json", transport=fake, cache=cache) == CONFIG
    assert fake.reads == ["config.json"] and "unreadable cached" in caplog.text


def test_an_answer_that_is_not_json_is_an_error_and_is_not_cached(cache):
    fake = FakeTransport(files={(MODEL, SHA_A, "config.json"): b"<html>rate limited</html>"})
    with pytest.raises(hf.HuggingFaceDownloadError, match="not valid JSON"):
        hf.load_model_json(MODEL, "config.json", transport=fake, cache=cache)
    assert not (cache.root / "acme" / "Fake-Model" / SHA_A / "config.json").exists()


@pytest.mark.parametrize("value", [None, [], "metadata", 1, True])
@pytest.mark.parametrize("filename", ["config.json", "hf_quant_config.json", "preprocessor_config.json"])
@pytest.mark.parametrize("cached", [False, True])
def test_non_object_metadata_is_rejected_even_for_optional_files(cache, value, filename, cached):
    raw = blob(value)
    if cached:
        cache.write(MODEL, SHA_A, filename, raw)
    fake = FakeTransport(files={(MODEL, SHA_A, filename): raw})
    with pytest.raises(hf.HuggingFaceDownloadError, match=f"{filename}.*JSON object"):
        hf.load_model_json(MODEL, filename, required=False, transport=fake, cache=cache)
    assert cache.pinned(MODEL, "main") is None
    if cached:
        assert fake.reads == []
    else:
        assert cache.read(MODEL, SHA_A, filename) == ("miss", None)


@pytest.mark.parametrize("repo", ["../evil", "a/b/c", "/abs/path", "", "a/..", "has space/x"])
def test_only_hugging_face_model_ids_reach_the_cache(cache, repo):
    with pytest.raises(hf.HuggingFaceDownloadError, match="Hugging Face model ID"):
        hf.load_model_json(repo, "config.json", transport=FakeTransport(), cache=cache)


@pytest.mark.parametrize("name", ["../config.json", "config.txt", "a/config.json", ".hidden.json"])
def test_only_json_file_names_reach_the_cache(cache, name):
    with pytest.raises(hf.HuggingFaceDownloadError, match="JSON file name"):
        hf.load_model_json(MODEL, name, transport=FakeTransport(), cache=cache)


def test_default_cache_root_is_inside_the_data_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "data"))
    assert real_default_cache_root() == tmp_path / "data" / "model-configs"
    monkeypatch.delenv("AISIM_DATA_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert real_default_cache_root() == tmp_path / "xdg" / "aisim" / "data" / "model-configs"


# ------------------------------------------------------------------ offline


@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_offline_reads_the_cache_and_never_builds_a_transport(cache, monkeypatch, value):
    hf.load_model_json(MODEL, "config.json", transport=FakeTransport(), cache=cache)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", value)
    assert hf.offline_requested()
    assert hf.load_model_json(MODEL, "config.json", cache=cache) == CONFIG  # a built transport would fail the test


def test_offline_with_a_cold_cache_names_the_model_and_the_command_that_fetches_it(cache, monkeypatch):
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with pytest.raises(hf.ModelFileMissingError) as caught:
        hf.load_model_json(MODEL, "config.json", cache=cache)
    message = str(caught.value)
    assert MODEL in message and "AISIM_DATA_OFFLINE" in message and str(cache.root) in message
    assert f"aisim data fetch --category model-config --model {MODEL}" in message
    assert isinstance(caught.value, hf.HuggingFaceDownloadError) and caught.value.code == "missing-data"


def test_offline_names_the_file_that_is_not_cached_under_a_known_pin(cache, monkeypatch):
    hf.load_model_json(MODEL, "config.json", transport=FakeTransport(), cache=cache)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    assert hf.load_model_json(MODEL, "config.json", cache=cache) == CONFIG
    with pytest.raises(hf.ModelFileMissingError, match="hf_quant_config.json at revision 'main' is not cached"):
        hf.load_model_json(MODEL, "hf_quant_config.json", required=False, cache=cache)


def test_offline_answers_an_optional_file_the_cache_knows_is_absent(cache, monkeypatch):
    hf.load_model_json(MODEL, "hf_quant_config.json", required=False, transport=FakeTransport(), cache=cache)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    assert hf.load_model_json(MODEL, "hf_quant_config.json", required=False, cache=cache) is None


def test_offline_does_not_resolve_a_branch_it_has_no_pin_for(cache, monkeypatch):
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with pytest.raises(hf.ModelFileMissingError, match="no pinned commit"):
        hf.load_model_json(MODEL, "config.json", revision="release/v1", cache=cache)


def test_offline_with_a_full_sha_reads_the_cache(cache, monkeypatch):
    hf.load_model_json(MODEL, "config.json", revision=SHA_A, transport=FakeTransport(), cache=cache)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    assert hf.load_model_json(MODEL, "config.json", revision=SHA_A, cache=cache) == CONFIG


def test_an_explicit_offline_flag_beats_the_environment(cache, monkeypatch):
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    fake = FakeTransport()
    assert hf.load_model_json(MODEL, "config.json", transport=fake, cache=cache, offline=False) == CONFIG


# ------------------------------------------------------------------ the loader in utils


@pytest.fixture(autouse=True)
def _fresh_loader_caches():
    utils._load_model_config_from_model_path.cache_clear()
    utils.get_model_config_from_model_path.cache_clear()
    yield
    utils._load_model_config_from_model_path.cache_clear()
    utils.get_model_config_from_model_path.cache_clear()


def test_download_hf_json_goes_through_the_cache(transport):
    assert utils._download_hf_json(MODEL, "config.json") == CONFIG
    assert utils._download_hf_json(MODEL, "config.json") == CONFIG
    assert transport.reads == ["config.json"]
    assert utils._download_hf_json(MODEL, "hf_quant_config.json", raise_on_404=False) is None
    with pytest.raises(utils.HuggingFaceDownloadError):
        utils._download_hf_json(MODEL, "hf_quant_config.json")  # a required file the repository lacks
    assert transport.reads == ["config.json", "hf_quant_config.json"]


def test_download_hf_json_honors_an_explicit_revision(transport):
    transport.files[(MODEL, SHA_B, "config.json")] = blob({"architectures": ["Pinned"]})
    assert utils._download_hf_json(MODEL, "config.json", revision=SHA_B) == {"architectures": ["Pinned"]}
    assert ("resolve", MODEL, SHA_B) not in transport.calls


def test_a_non_bundled_model_loads_offline_after_one_online_load(transport, monkeypatch):
    transport.files[(MODEL, SHA_A, "hf_quant_config.json")] = blob(
        {"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"}}
    )
    online = utils.get_model_config_from_model_path(MODEL)
    assert online["architecture"] == "LlamaForCausalLM"
    assert online["raw_config"]["quant_algo"] == "nvfp4"

    utils._load_model_config_from_model_path.cache_clear()
    utils.get_model_config_from_model_path.cache_clear()
    transport.calls.clear()
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    offline = utils.get_model_config_from_model_path(MODEL)
    assert offline["raw_config"] == online["raw_config"] and transport.calls == []


@pytest.mark.parametrize("include_processor", [True, False], ids=["full load", "text-only load"])
def test_a_load_does_not_pin_a_commit_without_the_required_llama4_processor(
    transport, monkeypatch, tmp_path, include_processor
):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    llama4 = {**llama4_config(), "model_type": "llama4"}
    transport.files[(MODEL, SHA_A, "config.json")] = blob(llama4)  # main at A lacks the processor
    try:
        utils._load_model_config_documents(MODEL, include_processor=include_processor)
    except (TypeError, ValueError):
        assert include_processor  # only the full load reads the processor, and rejects its absence
    assert hf.ModelFileCache().pinned(MODEL, "main") is None

    # The repository adds the processor at B; a fresh process resolves main again and pins B.
    utils._load_model_config_from_model_path.cache_clear()
    transport.refs[(MODEL, "main")] = SHA_B
    transport.files[(MODEL, SHA_B, "config.json")] = blob(llama4)
    transport.files[(MODEL, SHA_B, "preprocessor_config.json")] = blob(llama4_processor())
    config, _ = utils._load_model_config_documents(MODEL)
    assert config["image_processor_config"]["max_patches"] == 16
    assert hf.ModelFileCache().pinned(MODEL, "main") == SHA_B


def test_a_text_only_load_pins_a_model_without_required_processor_files(transport, monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    utils._load_model_config_documents(MODEL, include_processor=False)
    assert hf.ModelFileCache().pinned(MODEL, "main") == SHA_A


@pytest.mark.parametrize(("max_patches", "pinned"), [(0, False), (16, True)], ids=["invalid inline", "valid inline"])
def test_a_text_only_load_pins_only_valid_inline_llama4_processor_metadata(
    transport, monkeypatch, tmp_path, max_patches, pinned
):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    inline = {**llama4_config(), "image_processor_config": {**llama4_processor(), "max_patches": max_patches}}
    transport.files[(MODEL, SHA_A, "config.json")] = blob(inline)
    utils._load_model_config_documents(MODEL, include_processor=False)  # text geometry loads either way
    assert hf.ModelFileCache().pinned(MODEL, "main") == (SHA_A if pinned else None)


# An architecture the timing parser does not model; raw-config consumers such as NaiveKVCacheEstimator read it.
RAW_ONLY = {"architectures": ["GPTNeoXForCausalLM"], "hidden_size": 512, "num_hidden_layers": 6}


def test_a_load_pins_an_architecture_read_only_by_raw_config_consumers(transport, monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    transport.files[(MODEL, SHA_A, "config.json")] = blob(RAW_ONLY)
    utils._load_model_config_documents(MODEL)
    assert hf.ModelFileCache().pinned(MODEL, "main") == SHA_A


def test_a_reused_session_follows_the_current_offline_setting(transport, monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    transport.files[(MODEL, SHA_A, "config.json")] = blob(QWEN_VL)
    utils._load_model_config_documents(MODEL, include_processor=False)  # online, reads no processor file
    transport.calls.clear()
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with pytest.raises(hf.ModelFileMissingError, match="preprocessor_config.json"):
        utils.get_model_config_from_model_path(MODEL)  # same process and SDK caches
    assert transport.calls == []


def test_a_rejected_unpublished_commit_is_resolved_again_on_the_next_load(transport, monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    transport.files[(MODEL, SHA_A, "config.json")] = blob(QWEN_VL)
    transport.files[(MODEL, SHA_A, "preprocessor_config.json")] = blob({"size": []})
    with pytest.raises(ValueError):
        utils.get_model_config_from_model_path(MODEL)
    assert hf.ModelFileCache().pinned(MODEL, "main") is None
    # main moves to a corrected commit; no cache is cleared.
    transport.refs[(MODEL, "main")] = SHA_B
    transport.files[(MODEL, SHA_B, "config.json")] = blob(QWEN_VL)
    transport.files[(MODEL, SHA_B, "preprocessor_config.json")] = blob({"min_pixels": 3136, "max_pixels": 12845056})
    parsed = utils.get_model_config_from_model_path(MODEL)
    assert parsed["raw_config"]["preprocessor_config"]["max_pixels"] == 12845056
    assert hf.ModelFileCache().pinned(MODEL, "main") == SHA_B


def test_a_commit_whose_processor_attachment_fails_is_resolved_again(transport, monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    transport.files[(MODEL, SHA_A, "config.json")] = blob({**QWEN_VL, "preprocessor_config": []})
    with pytest.raises(ValueError, match="preprocessor_config must be an object"):
        utils.get_model_config_from_model_path(MODEL)
    # main moves to a corrected commit; no cache is cleared.
    transport.refs[(MODEL, "main")] = SHA_B
    transport.files[(MODEL, SHA_B, "config.json")] = blob(QWEN_VL)
    assert utils.get_model_config_from_model_path(MODEL)["architecture"] == QWEN_VL["architectures"][0]
    assert hf.ModelFileCache().pinned(MODEL, "main") == SHA_B


@pytest.mark.parametrize("include_processor", [True, False], ids=["full load", "text-only load"])
def test_a_commit_whose_quantization_assembly_fails_is_resolved_again(
    transport, monkeypatch, tmp_path, include_processor
):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    transport.files[(MODEL, SHA_A, "config.json")] = blob(QWEN_VL)
    transport.files[(MODEL, SHA_A, "hf_quant_config.json")] = blob(
        {"quantization": {"quant_algo": "FP8", "exclude_modules": ["visual*"]}}  # no producer.name=modelopt
    )
    with pytest.raises(ValueError, match="producer.name=modelopt"):
        utils._load_model_config_documents(MODEL, include_processor=include_processor)
    transport.refs[(MODEL, "main")] = SHA_B
    transport.files[(MODEL, SHA_B, "config.json")] = blob(QWEN_VL)
    config, _ = utils._load_model_config_documents(MODEL, include_processor=include_processor)
    assert "quantization_config" not in config
    assert ("read", MODEL, SHA_B, "hf_quant_config.json") in transport.calls


def test_naive_sizing_does_not_depend_on_kimi_or_qwen_vl_processor_files(transport, monkeypatch, tmp_path):
    from aisim.generator.naive import _estimate_model_weight_bytes

    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    transport.files[(MODEL, SHA_A, "config.json")] = blob(QWEN_VL)
    transport.errors[(MODEL, "preprocessor_config.json")] = hf.HuggingFaceHTTPError("HTTP 503", 503)
    sized = _estimate_model_weight_bytes(MODEL)
    assert "preprocessor_config.json" not in transport.reads

    utils._load_model_config_from_model_path.cache_clear()
    transport.errors.clear()
    transport.files[(MODEL, SHA_A, "preprocessor_config.json")] = blob({"min_pixels": 3136, "max_pixels": 12845056})
    assert utils.get_model_config_from_model_path(MODEL)["architecture"] == QWEN_VL["architectures"][0]
    utils._load_model_config_from_model_path.cache_clear()
    assert sized > 0 and _estimate_model_weight_bytes(MODEL) == sized  # the processor never changes the size
    # The same metadata as a local checkpoint, a path this cache does not change, gives the same size.
    local = tmp_path / "checkpoint"
    local.mkdir()
    (local / "config.json").write_text(json.dumps(QWEN_VL))
    assert _estimate_model_weight_bytes(str(local)) == sized


@pytest.mark.parametrize(("quantization", "accepted"), [([], False), (None, True)], ids=["malformed", "absent"])
def test_an_explicit_revision_checks_the_quantization_sidecar(transport, monkeypatch, tmp_path, quantization, accepted):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    transport.files[(MODEL, SHA_B, "config.json")] = blob(CONFIG)
    if quantization is not None:
        transport.files[(MODEL, SHA_B, "hf_quant_config.json")] = blob({"quantization": quantization})
    if accepted:
        assert utils.get_model_config_from_model_path(MODEL, model_revision=SHA_B)["architecture"] == "LlamaForCausalLM"
    else:
        with pytest.raises(ValueError, match="'quantization' must be an object"):
            utils.get_model_config_from_model_path(MODEL, model_revision=SHA_B)


def test_offline_resolves_a_prefetched_alias_from_its_pin_without_a_request(transport, monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    transport.refs[(MODEL, "release/v1")] = SHA_B
    transport.files[(MODEL, SHA_B, "config.json")] = blob(CONFIG)
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files}
    assert hf.prefetch_model(MODEL, revision="release/v1", **options).status == "fetched"
    transport.calls.clear()
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr(utils.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("offline opened a connection"))
    parsed = utils.get_model_config_from_model_path(MODEL, model_revision="release/v1")
    assert parsed["architecture"] == "LlamaForCausalLM" and transport.calls == []
    with pytest.raises(hf.ModelFileMissingError, match="--revision release/v2"):
        utils.get_model_config_from_model_path(MODEL, model_revision="release/v2")


@pytest.mark.parametrize(
    ("inline_patches", "file_patches", "status"),
    [(16, 16, "fetched"), (16, 0, "failed"), (0, 16, "fetched")],
    ids=["both valid", "file rejected", "inline replaced"],
)
def test_an_explicit_revision_prefetch_caches_and_checks_the_llama4_processor_file_it_reads(
    transport, monkeypatch, tmp_path, inline_patches, file_patches, status
):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    inline = {**llama4_processor(), "max_patches": inline_patches}
    transport.files[(MODEL, SHA_B, "config.json")] = blob({**llama4_config(), "image_processor_config": inline})
    transport.files[(MODEL, SHA_B, "preprocessor_config.json")] = blob(
        {**llama4_processor(), "max_patches": file_patches}
    )
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files}
    entry = hf.prefetch_model(MODEL, revision=SHA_B, **options)
    assert entry.status == status  # a pinned-revision load reads the separate file ahead of the inline metadata
    if status == "fetched":
        assert entry.files["preprocessor_config.json"] == "fetched"
        transport.calls.clear()
        monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
        utils.get_model_config_from_model_path(MODEL, model_revision=SHA_B)  # reads the separate file, from the cache
        assert transport.calls == []


def test_config_only_loads_never_request_kimi_or_qwen_vl_processor_files(transport, monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    transport.files[(MODEL, SHA_A, "config.json")] = blob(QWEN_VL)
    transport.errors[(MODEL, "preprocessor_config.json")] = hf.HuggingFaceHTTPError("HTTP 503", 503)
    raw = utils._load_model_config_from_model_path(MODEL)  # config-only sizing, as the naive generator does
    assert raw["architectures"] == QWEN_VL["architectures"]
    assert "preprocessor_config.json" not in transport.reads
    with pytest.raises(utils.HuggingFaceDownloadError, match="503"):
        utils.get_model_config_from_model_path(MODEL)  # a full model load still reports the download failure


def test_offline_without_a_cache_is_a_clear_missing_data_error(monkeypatch):
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with pytest.raises(hf.ModelFileMissingError, match="aisim data fetch --category model-config"):
        utils.get_model_config_from_model_path("acme/Uncached-Model")


@pytest.mark.parametrize("status", [429, 500, 503, 401, 403])
def test_a_failed_quant_file_download_stops_the_run_instead_of_dropping_the_metadata(transport, status):
    transport.errors[(MODEL, "hf_quant_config.json")] = hf.HuggingFaceHTTPError(f"HTTP {status}", status)
    with pytest.raises(hf.HuggingFaceHTTPError) as caught:
        utils.get_model_config_from_model_path(MODEL)
    assert caught.value.status == status


def test_a_timeout_on_the_quant_file_also_stops_the_run(transport):
    transport.errors[(MODEL, "hf_quant_config.json")] = hf.HuggingFaceDownloadError("timed out")
    with pytest.raises(utils.HuggingFaceDownloadError, match="timed out"):
        utils.get_model_config_from_model_path(MODEL)


def test_a_missing_quant_file_is_tolerated(transport):
    info = utils.get_model_config_from_model_path(MODEL)
    assert (
        "hf_quant_config" not in info["raw_config"]
        and ("read", MODEL, SHA_A, "hf_quant_config.json") in transport.calls
    )


def test_null_quantization_metadata_stops_the_runtime_loader(transport):
    transport.files[(MODEL, SHA_A, "hf_quant_config.json")] = b"null"
    with pytest.raises(hf.HuggingFaceDownloadError, match="hf_quant_config.json.*JSON object"):
        utils.get_model_config_from_model_path(MODEL)


@pytest.mark.parametrize("warm_raw_cache", [False, True])
@pytest.mark.parametrize(
    "bundled_model",
    [
        "nvidia/Llama-3.1-70B-Instruct-FP8",
        "meta-llama/Llama-4-Scout-17B-16E-Instruct",
        "nvidia/Kimi-K2.5-NVFP4",
        "Qwen/Qwen3-VL-8B-Instruct",
    ],
)
def test_runtime_uses_one_commit_when_a_concurrent_prefetch_moves_the_pin(
    cache, monkeypatch, bundled_model, warm_raw_cache
):
    raw = copy.deepcopy(utils._load_pre_downloaded_hf_config(bundled_model))
    processor = raw.pop("image_processor_config", {})
    model = "acme/Consistent-" + bundled_model.split("/")[1]
    fake = FakeTransport(refs={(model, "main"): SHA_A})
    for sha, quant in [(SHA_A, "NVFP4"), (SHA_B, "FP8")]:
        fake.files.update(
            {
                (model, sha, "config.json"): blob(raw),
                (model, sha, "hf_quant_config.json"): blob({"quantization": {"quant_algo": quant}}),
                (model, sha, "preprocessor_config.json"): blob(
                    processor if sha == SHA_A else {**processor, "max_patches": 64, "max_pixels": 65536}
                ),
                (model, sha, "video_preprocessor_config.json"): blob({} if sha == SHA_A else {"max_patches": 64}),
            }
        )
        assert (
            hf.prefetch_model(
                model, revision=sha, transport=fake, cache=cache, extra_files=utils.model_files_to_cache
            ).status
            == "fetched"
        )
    cache.pin(model, "main", SHA_A)
    monkeypatch.setattr(hf, "default_cache_root", lambda: cache.root)
    expected = copy.deepcopy(utils.get_model_config_from_model_path(model))
    utils.get_model_config_from_model_path.cache_clear()
    if warm_raw_cache:
        cache.pin(model, "main", SHA_B)
    else:
        utils._load_model_config_from_model_path.cache_clear()
        read = hf.ModelFileCache.read

        def move_pin_after_config_read(self, repo, sha, filename):
            answer = read(self, repo, sha, filename)
            if filename == "config.json":
                self.pin(repo, "main", SHA_B)
            return answer

        monkeypatch.setattr(hf.ModelFileCache, "read", move_pin_after_config_read)
    actual = utils.get_model_config_from_model_path(model)
    assert actual == expected
    assert actual["raw_config"]["hf_quant_config"]["quantization"]["quant_algo"] == "NVFP4"
    assert cache.pinned(model, "main") == SHA_B


@pytest.mark.parametrize(
    ("bundled_model", "extra"),
    [
        ("meta-llama/Llama-4-Scout-17B-16E-Instruct", {"preprocessor_config.json"}),
        ("moonshotai/Kimi-K3", {"preprocessor_config.json", "video_preprocessor_config.json"}),
        ("Qwen/Qwen3-VL-8B-Instruct", {"preprocessor_config.json"}),
        ("nvidia/Llama-3.1-70B-Instruct-FP8", set()),
    ],
)
def test_prefetch_caches_exactly_the_files_the_loader_reads(monkeypatch, bundled_model, extra):
    """``model_files_to_cache`` and the loader must name the same files, or an offline run finds a gap."""
    raw = copy.deepcopy(utils._load_pre_downloaded_hf_config(bundled_model))
    processor = raw.pop("image_processor_config", {})  # the bundled Llama 4 copy inlines it; a remote repo ships a file
    model = "acme/Clone-Of-" + bundled_model.split("/")[1]
    fake = FakeTransport(
        files={(model, SHA_A, "config.json"): blob(raw), (model, SHA_A, "preprocessor_config.json"): blob(processor)},
        refs={(model, "main"): SHA_A},
    )
    monkeypatch.setattr(hf, "make_transport", lambda: fake)
    utils.get_model_config_from_model_path(model)
    loaded = {name for name in fake.reads if name != "config.json"}
    assert loaded == extra | {"hf_quant_config.json"}
    assert set(utils.model_files_to_cache(raw)) == loaded


def test_a_model_with_a_complete_cache_runs_offline_after_prefetch(cache, monkeypatch):
    fake = FakeTransport()
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache, extra_files=utils.model_files_to_cache)
    assert entry.status == "fetched" and entry.files == {"config.json": "fetched", "hf_quant_config.json": "absent"}
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr(hf, "default_cache_root", lambda: cache.root)
    assert utils.get_model_config_from_model_path(MODEL)["architecture"] == "LlamaForCausalLM"


# ------------------------------------------------------------------ prefetch


def test_prefetch_reports_each_outcome(cache):
    gated, gone, limited = "acme/Gated", "acme/Gone", "acme/Limited"
    fake = FakeTransport(
        refs={(gated, "main"): SHA_A, (limited, "main"): SHA_A},
        errors={
            (gated, "config.json"): hf.HuggingFaceHTTPError("HTTP 403", 403),
            (limited, "config.json"): hf.HuggingFaceHTTPError("HTTP 429 after retries", 429),
        },
    )
    entries = {
        m: hf.prefetch_model(m, bundled={"acme/Bundled"}, transport=fake, cache=cache)
        for m in (MODEL, "acme/Bundled", gated, gone, limited)
    }
    assert entries[MODEL].status == "fetched" and entries[MODEL].revision == SHA_A
    assert entries["acme/Bundled"].status == "bundled"
    assert entries[gated].status == "skipped" and "gated or private" in entries[gated].reason
    assert "aisim init" in entries[gated].reason
    assert entries[gone].status == "skipped" and "not found" in entries[gone].reason
    assert entries[limited].status == "failed" and "429" in entries[limited].reason
    assert not any(c[1] == "acme/Bundled" for c in fake.calls)
    assert hf.prefetch_model(MODEL, transport=FakeTransport(), cache=cache).status == "cached"


def test_prefetch_of_a_bundled_model_with_an_explicit_revision_still_caches_it(cache):
    bundled = next(iter(DefaultHFModels))
    fake = FakeTransport(files={(bundled, SHA_A, "config.json"): blob(CONFIG)})
    entry = hf.prefetch_model(bundled, revision=SHA_A, bundled=DefaultHFModels, transport=fake, cache=cache)
    assert entry.status == "fetched" and entry.revision == SHA_A


def test_prefetch_offline_reports_missing_and_makes_no_calls(cache):
    fake = FakeTransport()
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache, offline=True)
    assert entry.status == "missing" and "aisim data fetch" in entry.reason and fake.calls == []


def test_prefetch_with_a_failing_optional_file_is_failed_not_cached_as_complete(cache):
    fake = FakeTransport(errors={(MODEL, "hf_quant_config.json"): hf.HuggingFaceHTTPError("HTTP 503", 503)})
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache)
    assert entry.status == "failed" and "503" in entry.reason
    retry = hf.prefetch_model(MODEL, transport=FakeTransport(), cache=cache)
    assert retry.status == "fetched" and retry.files == {"config.json": "cached", "hf_quant_config.json": "absent"}


def test_prefetch_reports_a_missing_required_llama4_processor_as_incomplete(cache):
    raw = {"architectures": ["Llama4ForConditionalGeneration"]}
    fake = FakeTransport(files={(MODEL, SHA_A, "config.json"): blob(raw)})
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache, extra_files=utils.model_files_to_cache)
    assert entry.status == "failed"
    assert entry.files["preprocessor_config.json"] == "absent"
    assert "Incomplete" in entry.reason and "preprocessor_config.json" in entry.reason
    # The failed fetch pins nothing, so an offline retry has no commit to read rather than a cached incomplete one.
    assert cache.pinned(MODEL, "main") is None
    offline = hf.prefetch_model(
        MODEL, transport=fake, cache=cache, offline=True, extra_files=utils.model_files_to_cache
    )
    assert offline.status == "missing" and "no pinned commit" in offline.reason


def test_a_failed_cold_prefetch_does_not_pin_the_commit_it_could_not_complete(cache):
    # main is at A, which lacks Llama 4's required processor; the repository then fixes it at B.
    first = FakeTransport(files={(MODEL, SHA_A, "config.json"): blob(llama4_config())})
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files, "cache": cache}
    assert hf.prefetch_model(MODEL, transport=first, **options).status == "failed"
    assert cache.pinned(MODEL, "main") is None
    fixed = FakeTransport(
        files={
            (MODEL, SHA_B, "config.json"): blob(llama4_config()),
            (MODEL, SHA_B, "preprocessor_config.json"): blob(llama4_processor()),
        },
        refs={(MODEL, "main"): SHA_B},
    )
    retry = hf.prefetch_model(MODEL, transport=fixed, **options)  # no --refresh
    assert retry.status == "fetched" and retry.revision == SHA_B and cache.pinned(MODEL, "main") == SHA_B


@pytest.mark.parametrize("status", [401, 403])
def test_an_access_error_after_config_json_is_a_failed_fetch(cache, status):
    fake = FakeTransport(errors={(MODEL, "hf_quant_config.json"): hf.HuggingFaceHTTPError(f"HTTP {status}", status)})
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache)
    assert entry.status == "failed" and "hf_quant_config.json" in entry.reason


@pytest.mark.parametrize(
    ("processor", "accepted"),
    [
        ({"min_pixels": 3136}, False),  # a partial pixel budget the Qwen parser rejects
        ({"min_pixels": 3136, "max_pixels": 12845056}, True),
        (None, True),  # confirmed absence of the optional file
    ],
)
def test_a_refresh_keeps_the_pin_unless_the_qwen_vl_processor_parses(cache, processor, accepted):
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files, "cache": cache}
    first = FakeTransport(files={(MODEL, SHA_A, "config.json"): blob(QWEN_VL)})
    assert hf.prefetch_model(MODEL, transport=first, **options).status == "fetched"
    files = {(MODEL, SHA_B, "config.json"): blob(QWEN_VL)}
    if processor is not None:
        files[(MODEL, SHA_B, "preprocessor_config.json")] = blob(processor)
    moved = FakeTransport(files=files, refs={(MODEL, "main"): SHA_B})
    entry = hf.prefetch_model(MODEL, transport=moved, refresh=True, **options)
    assert (entry.status, cache.pinned(MODEL, "main")) == (("fetched", SHA_B) if accepted else ("failed", SHA_A))


@pytest.mark.parametrize(
    "raw",
    [
        {
            "architectures": ["Llama4ForConditionalGeneration"],
            "vision_config": {"image_size": 336},
            "image_processor_config": {"max_patches": 16, "resize_to_max_canvas": False, "add_global_tile": True},
        },
        {"architectures": ["KimiK3ForConditionalGeneration"]},
        {"architectures": ["Qwen3VLForConditionalGeneration"]},
    ],
)
def test_prefetch_preserves_supported_processor_absence(cache, raw):
    fake = FakeTransport(files={(MODEL, SHA_A, "config.json"): blob(raw)})
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache, extra_files=utils.model_files_to_cache)
    assert entry.status == "fetched" and entry.files["hf_quant_config.json"] == "absent"


def test_prefetch_reports_an_unconfirmed_404_on_metadata_as_failed(cache):
    # A 404 without the Hub's EntryNotFound answer (an intermediary) after config.json was found is not absence.
    fake = FakeTransport(errors={(MODEL, "hf_quant_config.json"): hf.HuggingFaceHTTPError("HTTP 404", 404)})
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache)
    assert entry.status == "failed" and "hf_quant_config.json" in entry.reason


@pytest.mark.parametrize("max_patches", [0, 16])
def test_a_refresh_moves_the_pin_only_to_a_separate_llama4_processor_the_loader_accepts(cache, max_patches):
    first = FakeTransport(
        files={
            (MODEL, SHA_A, "config.json"): blob(llama4_config()),
            (MODEL, SHA_A, "preprocessor_config.json"): blob(llama4_processor()),
        }
    )
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files, "cache": cache}
    assert hf.prefetch_model(MODEL, transport=first, **options).status == "fetched"
    moved = FakeTransport(
        files={
            (MODEL, SHA_B, "config.json"): blob(llama4_config()),
            (MODEL, SHA_B, "preprocessor_config.json"): blob({**llama4_processor(), "max_patches": max_patches}),
        },
        refs={(MODEL, "main"): SHA_B},
    )
    entry = hf.prefetch_model(MODEL, transport=moved, refresh=True, **options)
    if max_patches:
        assert entry.status == "fetched" and cache.pinned(MODEL, "main") == SHA_B
    else:
        assert entry.status == "failed" and "max_patches" in entry.reason
        assert cache.pinned(MODEL, "main") == SHA_A  # the previous, usable commit stays active


@pytest.mark.parametrize("token", ["hf_secret\nInjected: 1", "hf_se cret", "hf_secr\u00e9t"])
def test_a_malformed_token_is_refused_without_echoing_it(monkeypatch, token):
    import traceback

    monkeypatch.setenv("HF_TOKEN", token)
    with pytest.raises(hf.HuggingFaceDownloadError) as excinfo:
        hf.hf_auth_headers()
    assert "secr" not in "".join(traceback.format_exception(excinfo.value))


def test_surrounding_whitespace_is_dropped_from_the_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", " hf_secret\n")
    assert hf.hf_auth_headers() == {"Authorization": "Bearer hf_secret"}


@pytest.mark.parametrize(
    ("video_side", "accepted"),
    [(256, False), (512, True), (None, True)],
    ids=["unequal image and video limits", "matching limits", "no video processor file"],
)
def test_a_refresh_keeps_the_pin_unless_the_kimi_processors_parse_together(cache, video_side, accepted):
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files, "cache": cache}
    first = FakeTransport(files={(MODEL, SHA_A, "config.json"): blob(kimi_config())})
    assert hf.prefetch_model(MODEL, transport=first, **options).status == "fetched"
    files = {
        (MODEL, SHA_B, "config.json"): blob(kimi_config()),
        (MODEL, SHA_B, "preprocessor_config.json"): blob({"size": {"max_height": 512, "max_width": 512}}),
    }
    if video_side is not None:
        files[(MODEL, SHA_B, "video_preprocessor_config.json")] = blob(
            {"size": {"max_height": video_side, "max_width": video_side}}
        )
    moved = FakeTransport(files=files, refs={(MODEL, "main"): SHA_B})
    entry = hf.prefetch_model(MODEL, transport=moved, refresh=True, **options)
    assert (entry.status, cache.pinned(MODEL, "main")) == (("fetched", SHA_B) if accepted else ("failed", SHA_A))


@pytest.mark.parametrize(("config", "accepted"), [({}, False), (CONFIG, True)], ids=["no architecture", "text model"])
def test_a_refresh_keeps_the_pin_unless_the_config_parses(cache, config, accepted):
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files, "cache": cache}
    assert hf.prefetch_model(MODEL, transport=FakeTransport(), **options).status == "fetched"
    moved = FakeTransport(files={(MODEL, SHA_B, "config.json"): blob(config)}, refs={(MODEL, "main"): SHA_B})
    entry = hf.prefetch_model(MODEL, transport=moved, refresh=True, **options)  # no quantization sidecar
    assert (entry.status, cache.pinned(MODEL, "main")) == (("fetched", SHA_B) if accepted else ("failed", SHA_A))


@pytest.mark.parametrize(
    ("error_code", "status"), [(None, "failed"), ("EntryNotFound", "skipped")], ids=["unconfirmed", "confirmed"]
)
def test_only_a_confirmed_config_json_404_is_a_skipped_model(cache, error_code, status):
    fake = FakeTransport(errors={(MODEL, "config.json"): hf.HuggingFaceHTTPError("HTTP 404", 404, error_code)})
    if error_code == "EntryNotFound":
        fake = FakeTransport()
        fake.files.clear()  # the Hub answers EntryNotFound, which the transport reports as no file
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache)
    assert entry.status == status and ("config.json" in entry.reason or "not found" in entry.reason)
    assert cache.pinned(MODEL, "main") is None


@pytest.mark.parametrize(("processor", "accepted"), [({"size": []}, False), (None, True)], ids=["bad size", "absent"])
def test_a_refresh_keeps_the_pin_when_the_qwen_vl_processor_size_is_not_an_object(cache, processor, accepted):
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files, "cache": cache}
    first = FakeTransport(files={(MODEL, SHA_A, "config.json"): blob(QWEN_VL)})
    assert hf.prefetch_model(MODEL, transport=first, **options).status == "fetched"
    files = {(MODEL, SHA_B, "config.json"): blob(QWEN_VL)}
    if processor is not None:
        files[(MODEL, SHA_B, "preprocessor_config.json")] = blob(processor)
    moved = FakeTransport(files=files, refs={(MODEL, "main"): SHA_B})
    entry = hf.prefetch_model(MODEL, transport=moved, refresh=True, **options)
    assert (entry.status, cache.pinned(MODEL, "main")) == (("fetched", SHA_B) if accepted else ("failed", SHA_A))


def test_prefetch_pins_an_architecture_read_only_by_raw_config_consumers(cache):
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files, "cache": cache}
    fake = FakeTransport(files={(MODEL, SHA_A, "config.json"): blob(RAW_ONLY)})
    entry = hf.prefetch_model(MODEL, transport=fake, **options)
    assert entry.status == "fetched" and cache.pinned(MODEL, "main") == SHA_A


@pytest.mark.parametrize(("error_code", "status"), [(None, "failed"), ("RepoNotFound", "skipped")])
def test_only_a_confirmed_revision_lookup_404_is_a_skipped_model(cache, error_code, status):
    fake = FakeTransport(errors={(MODEL, "@main"): hf.HuggingFaceHTTPError("HTTP 404", 404, error_code)})
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache)
    assert entry.status == status


@pytest.mark.parametrize(("max_patches", "status"), [(16, "fetched"), (0, "failed")])
def test_an_explicit_revision_validates_the_bundled_models_own_processor(cache, max_patches, status):
    bundled = "meta-llama/Llama-4-Scout-17B-16E-Instruct"
    fake = FakeTransport(
        files={
            (bundled, SHA_B, "config.json"): blob(llama4_config()),
            (bundled, SHA_B, "preprocessor_config.json"): blob({**llama4_processor(), "max_patches": max_patches}),
        }
    )
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files, "cache": cache}
    entry = hf.prefetch_model(bundled, revision=SHA_B, bundled={bundled}, transport=fake, **options)
    assert entry.status == status  # the commit's processor is checked, not the bundled one


@pytest.mark.parametrize(("quantization", "accepted"), [([], False), ({"quant_algo": "FP8"}, True)])
def test_a_refresh_keeps_the_pin_when_the_quantization_sidecar_is_malformed(cache, quantization, accepted):
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files, "cache": cache}
    assert hf.prefetch_model(MODEL, transport=FakeTransport(), **options).status == "fetched"
    moved = FakeTransport(
        files={
            (MODEL, SHA_B, "config.json"): blob(CONFIG),
            (MODEL, SHA_B, "hf_quant_config.json"): blob({"quantization": quantization}),
        },
        refs={(MODEL, "main"): SHA_B},
    )
    entry = hf.prefetch_model(MODEL, transport=moved, refresh=True, **options)
    assert (entry.status, cache.pinned(MODEL, "main")) == (("fetched", SHA_B) if accepted else ("failed", SHA_A))


@pytest.mark.parametrize(("other_config", "status"), [(CONFIG, "fetched"), ({"hidden_size": 1}, "failed")])
def test_prefetch_reports_the_commit_another_runs_pin_kept(cache, other_config, status):
    """A one-file load pinned A while this prefetch validated B: offline loads read A, so A is completed and
    checked before the prefetch reports success."""
    fake = FakeTransport(
        files={(MODEL, SHA_A, "config.json"): blob(other_config), (MODEL, SHA_B, "config.json"): blob(CONFIG)},
        refs={(MODEL, "main"): SHA_B},
    )
    cache.write(MODEL, SHA_A, "config.json", blob(other_config))

    def check_then_lose_the_race(model, files):
        utils.validate_model_files(model, files)
        if files.sha == SHA_B:
            cache.pin(MODEL, "main", SHA_A)  # the competing run publishes first

    options = {"extra_files": utils.model_files_to_cache, "check_model": check_then_lose_the_race, "cache": cache}
    entry = hf.prefetch_model(MODEL, transport=fake, **options)
    assert (entry.status, cache.pinned(MODEL, "main")) == (status, SHA_A)
    if status == "fetched":
        assert entry.revision == SHA_A and entry.files == {"config.json": "cached", "hf_quant_config.json": "absent"}
        assert cache.read(MODEL, SHA_A, "hf_quant_config.json")[0] == "absent"


def test_prefetch_never_raises_for_one_model(cache):
    class Broken(FakeTransport):
        def read_file(self, repo, sha, filename):
            raise RuntimeError("boom")

    entry = hf.prefetch_model(MODEL, transport=Broken(), cache=cache)
    assert entry.status == "failed" and entry.reason == "RuntimeError: boom"


# ------------------------------------------------------------------ manifest


def test_the_shipped_manifest_lists_only_model_ids():
    document = json.loads(hf.MANIFEST_PATH.read_text())
    assert set(document) == {"version", "description", "models"}
    models = hf.load_manifest()
    assert len(models) == len(set(models)) and list(models) == sorted(models, key=str.lower)
    assert all("/" in m and not m.endswith(".json") for m in models)


# Supported models that Hugging Face does not serve: there is nothing to prefetch for them.
NOT_ON_HUGGING_FACE = {"Qwen/Qwen3-32B-FP8-Static-PerTensor", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-FP8"}


def test_the_manifest_covers_every_supported_model_that_hugging_face_serves():
    # `aisim init --all` is how an offline run gets a configuration: AISim distributes none.
    models = set(hf.load_manifest())
    assert set(DefaultHFModels) - models == NOT_ON_HUGGING_FACE
    assert not NOT_ON_HUGGING_FACE & models


def test_the_model_configuration_directory_holds_only_restored_files():
    # A file found here is one that scripts/ci/private_test_configs.py restored for the tests; Git ignores it.
    configs = Path(utils.__file__).resolve().parents[1] / "model_configs"
    present = {path.name for path in configs.glob("*")} if configs.is_dir() else set()
    assert present <= set(PRIVATE_CONFIG_NAMES)


def test_a_supported_model_keeps_the_default_processor_at_main(cache):
    """Reading a supported model from Hugging Face must predict what its bundled config did: the main pin ignores
    the repository's processor files, and an explicit revision still reads them."""
    model = "moonshotai/Kimi-K3"
    assert model in DefaultHFModels
    raw = {"architectures": ["KimiK3ForConditionalGeneration"]}
    processor = {"media_proc_cfg": {"in_patch_limit": 8192}}  # invented values
    transport = FakeTransport(
        files={(model, SHA_A, "preprocessor_config.json"): blob(processor)}, refs={(model, "main"): SHA_A}
    )
    at_main = hf.ModelFiles(model, transport=transport, cache=cache)
    assert utils._attach_processor_config(raw, model, files=at_main) == raw
    assert transport.reads == []

    at_revision = hf.ModelFiles(model, SHA_A, transport=transport, cache=cache)
    attached = utils._attach_processor_config(raw, model, files=at_revision)
    assert attached["preprocessor_config"]["media_proc_cfg"] == processor["media_proc_cfg"]

    other = "acme/Kimi-Finetune"  # not a model AISim lists: its processor files apply at main too
    transport.refs[(other, "main")] = SHA_A
    transport.files[(other, SHA_A, "preprocessor_config.json")] = blob(processor)
    attached = utils._attach_processor_config(raw, other, files=hf.ModelFiles(other, transport=transport, cache=cache))
    assert attached["preprocessor_config"]["media_proc_cfg"] == processor["media_proc_cfg"]


@pytest.mark.parametrize("body", ["{", '{"models": "x"}', '{"models": ["../x"]}', '{"models": [1]}', "[]"])
def test_a_malformed_manifest_is_refused(tmp_path, body):
    path = tmp_path / "manifest.json"
    path.write_text(body)
    with pytest.raises(hf.HuggingFaceDownloadError, match="manifest|model IDs"):
        hf.load_manifest(path)


# ------------------------------------------------------------------ retry and the HTTP transport


class Sleeps(list):
    def __call__(self, seconds):
        self.append(seconds)


def http_error(status, retry_after=None, url="https://huggingface.co/x", error_code=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    if error_code is not None:
        headers["X-Error-Code"] = error_code
    return urllib.error.HTTPError(url, status, "Too Many Requests" if status == 429 else "Error", headers, io.BytesIO())


class FakeNetwork:
    """``urlopen`` that plays back ``script``: an exception is raised, bytes are returned as a response."""

    def __init__(self, *script):
        self.script, self.requests = list(script), []

    def __call__(self, request, *, timeout):
        self.requests.append((request.full_url, dict(request.header_items()), timeout))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return io.BytesIO(step)


def http(network, sleeps=None, **kwargs):
    return hf.UrllibTransport(
        urlopen=network, sleep=sleeps if sleeps is not None else Sleeps(), headers=lambda: {}, **kwargs
    )


def test_a_rate_limit_is_retried_after_the_time_the_server_asks_for():
    sleeps = Sleeps()
    network = FakeNetwork(http_error(429, retry_after=3), b'{"a": 1}')
    assert json.loads(http(network, sleeps).read_file(MODEL, SHA_A, "config.json")) == {"a": 1}
    assert sleeps == [3.0] and len(network.requests) == 2


def test_a_rate_limit_without_retry_after_backs_off_exponentially_up_to_the_cap(caplog):
    sleeps = Sleeps()
    network = FakeNetwork(*[http_error(429) for _ in range(4)], b"{}")
    transport = http(network, sleeps, retry=hf.RetryPolicy(attempts=5, base_delay_s=1, max_delay_s=3))
    assert transport.read_file(MODEL, SHA_A, "config.json") == b"{}"
    assert sleeps == [1.0, 2.0, 3.0, 3.0]
    assert "retrying in 1 s" in caplog.text and "aisim init" in caplog.text


def test_a_rate_limit_that_persists_fails_naming_the_ways_to_authenticate():
    network = FakeNetwork(*[http_error(429, retry_after=1) for _ in range(5)])
    sleeps = Sleeps()
    with pytest.raises(hf.HuggingFaceHTTPError) as caught:
        http(network, sleeps).read_file(MODEL, SHA_A, "config.json")
    message = str(caught.value)
    assert caught.value.status == 429 and len(network.requests) == 5 and len(sleeps) == 4
    assert "rate limiting" in message and "HF_TOKEN" in message and "`aisim init`" in message
    assert "`hf auth login`" in message and "huggingface-cli" not in message


def test_a_retry_after_longer_than_the_limit_is_reported_instead_of_slept():
    network = FakeNetwork(http_error(429, retry_after=3600), b"{}")
    sleeps = Sleeps()
    with pytest.raises(hf.HuggingFaceHTTPError, match="asked to wait 3600 s"):
        http(network, sleeps).read_file(MODEL, SHA_A, "config.json")
    assert sleeps == [] and len(network.requests) == 1


def test_retry_after_may_be_an_http_date():
    when = email.utils.formatdate(1_000_000_030, usegmt=True)
    assert hf.parse_retry_after(when, now=lambda: 1_000_000_000.0) == pytest.approx(30.0)
    assert hf.parse_retry_after("7") == 7.0 and hf.parse_retry_after(" 2.5 ") == 2.5


@pytest.mark.parametrize("value", [None, "", "soon", "inf", "nan", "Wed, nonsense"])
def test_an_unusable_retry_after_is_ignored(value):
    assert hf.parse_retry_after(value) is None


def test_a_past_retry_after_date_means_no_wait():
    assert hf.parse_retry_after(email.utils.formatdate(1_000, usegmt=True), now=lambda: 2_000.0) == 0.0
    assert hf.parse_retry_after("-5") == 0.0


def test_transient_server_errors_are_retried():
    sleeps = Sleeps()
    network = FakeNetwork(http_error(503), http_error(502), b"{}")
    assert http(network, sleeps).read_file(MODEL, SHA_A, "config.json") == b"{}" and sleeps == [1.0, 2.0]


@pytest.mark.parametrize("status", [400, 401, 403, 410])
def test_client_errors_are_not_retried(status):
    network = FakeNetwork(http_error(status), b"{}")
    with pytest.raises(hf.HuggingFaceHTTPError) as caught:
        http(network).read_file(MODEL, SHA_A, "config.json")
    assert caught.value.status == status and len(network.requests) == 1


def test_a_gated_model_error_explains_how_to_get_access():
    with pytest.raises(hf.HuggingFaceHTTPError, match="gated or private model") as caught:
        http(FakeNetwork(http_error(403))).read_file(MODEL, SHA_A, "config.json")
    assert "accept its terms" in str(caught.value) and "`hf auth login`" in str(caught.value)


@pytest.mark.parametrize(
    "model", ["Qwen/Qwen3-32B-FP8-Static-PerTensor", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-FP8"]
)
@pytest.mark.parametrize("status", [401, 403, 404])
def test_an_unavailable_model_error_names_the_local_checkpoint_option(model, status, monkeypatch, cache):
    network = FakeNetwork(http_error(status))
    monkeypatch.setattr(hf, "make_transport", lambda: http(network))
    with pytest.raises(hf.HuggingFaceHTTPError) as caught:
        hf.load_model_json(model, "config.json", cache=cache)
    message = str(caught.value)
    assert caught.value.status == status
    assert model in message and "local directory" in message
    assert "config.json" in message and "hf_quant_config.json" in message
    assert len(network.requests) == 1


def test_a_missing_file_is_none_but_a_missing_repository_is_an_error():
    network = FakeNetwork(http_error(404, error_code="EntryNotFound"), http_error(404))
    transport = http(network)
    assert transport.read_file(MODEL, SHA_A, "hf_quant_config.json") is None
    with pytest.raises(hf.HuggingFaceHTTPError) as caught:
        transport.resolve_revision(MODEL, "main")
    assert caught.value.status == 404 and len(network.requests) == 2


@pytest.mark.parametrize("revision", ["main", "release/v1", SHA_A])
@pytest.mark.parametrize("stage", ["resolve", "file"])
def test_a_connection_failure_is_a_download_error_without_retry(cache, revision, stage):
    network = FakeNetwork(urllib.error.URLError("no route to host"), b"{}")
    if stage == "file":
        cache.pin(MODEL, revision, SHA_A)
    with pytest.raises(hf.HuggingFaceDownloadError, match="no route to host") as caught:
        hf.load_model_json(MODEL, "config.json", revision=revision, transport=http(network), cache=cache)
    message = str(caught.value)
    assert f"aisim data fetch --category model-config --model {MODEL}" in message
    if revision != "main":
        assert f"--revision {revision}" in message
    else:
        assert "--revision" not in message
    assert "AISIM_DATA_OFFLINE=1" in message
    assert len(network.requests) == 1


@pytest.mark.parametrize("revision", ["main", "release/v1", SHA_A])
def test_a_cold_file_failure_recovery_command_makes_the_requested_revision_available_offline(
    tmp_path, monkeypatch, revision
):
    from aisim import data_cli
    from aisim.data_parser import add_data_parser

    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    cache = hf.ModelFileCache(tmp_path / "model-configs")
    resolve = [] if revision == SHA_A else [blob({"sha": SHA_A})]
    network = FakeNetwork(*resolve, urllib.error.URLError("connection dropped"))
    with pytest.raises(hf.HuggingFaceDownloadError, match="connection dropped") as caught:
        hf.load_model_json(MODEL, "config.json", revision=revision, transport=http(network), cache=cache)
    assert cache.pinned(MODEL, revision) is None

    command = str(caught.value).split("While online, run `", 1)[1].split("`", 1)[0]
    # Follow the actual printed command through the CLI parser and fetch handler, including pin publication.
    online = FakeTransport(refs={(MODEL, revision): SHA_A})
    monkeypatch.setattr(hf, "make_transport", lambda: online)
    parser = argparse.ArgumentParser()
    add_data_parser(parser.add_subparsers(dest="command", required=True))
    assert data_cli.run_data_command(parser.parse_args(shlex.split(command)[1:])) == 0

    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    requests = len(online.calls)
    assert hf.load_model_json(MODEL, "config.json", revision=revision, cache=cache) == CONFIG
    assert len(online.calls) == requests


def test_urls_revisions_and_the_token_header():
    network = FakeNetwork(blob({"sha": SHA_A}), b"{}")
    transport = hf.UrllibTransport(
        urlopen=network, sleep=Sleeps(), headers=lambda: {"Authorization": "Bearer hf_secret"}
    )
    assert transport.resolve_revision(MODEL, "release/v1") == SHA_A
    transport.read_file(MODEL, SHA_A, "config.json")
    (resolve, headers, timeout), (read, _, _) = network.requests
    assert resolve == f"https://huggingface.co/api/models/{MODEL}/revision/release%2Fv1" and timeout == 30
    assert read == f"https://huggingface.co/{MODEL}/raw/{SHA_A}/config.json"
    assert headers["Authorization"] == "Bearer hf_secret"


@pytest.mark.parametrize("body", [b"not json", b"[]", blob({"sha": "main"}), blob({})])
def test_an_unusable_resolution_answer_is_an_error(body):
    with pytest.raises(hf.HuggingFaceDownloadError):
        http(FakeNetwork(body)).resolve_revision(MODEL, "main")


def test_the_token_never_appears_in_an_error(monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    network = FakeNetwork(http_error(401, url="https://huggingface.co/acme/Fake-Model/raw/x/config.json"))
    transport = hf.UrllibTransport(urlopen=network, sleep=Sleeps())
    with pytest.raises(hf.HuggingFaceHTTPError) as caught:
        transport.read_file(MODEL, SHA_A, "config.json")
    assert "hf_secret" not in str(caught.value)
    assert network.requests[0][1]["Authorization"] == "Bearer hf_secret"


def test_the_token_location_in_errors_follows_hf_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    with pytest.raises(hf.HuggingFaceHTTPError, match=str(tmp_path / "hf" / "token")):
        http(FakeNetwork(http_error(401))).read_file(MODEL, SHA_A, "config.json")


def test_a_repository_that_cannot_be_read_leaves_no_pin_behind(cache):
    gated = "acme/Gated"
    fake = FakeTransport(
        refs={(gated, "main"): SHA_A}, errors={(gated, "config.json"): hf.HuggingFaceHTTPError("HTTP 403", 403)}
    )
    with pytest.raises(hf.HuggingFaceHTTPError):
        hf.load_model_json(gated, "config.json", transport=fake, cache=cache)
    assert cache.pinned(gated, "main") is None and cache.repos() == []
    # Once access is granted the branch resolves afresh and is pinned with its first file.
    del fake.errors[(gated, "config.json")]
    fake.files[(gated, SHA_B, "config.json")] = blob(CONFIG)
    fake.refs[(gated, "main")] = SHA_B
    assert hf.load_model_json(gated, "config.json", transport=fake, cache=cache) == CONFIG
    assert cache.pinned(gated, "main") == SHA_B


@pytest.mark.parametrize("inline", [{}, {"max_patches": 0, "resize_to_max_canvas": False, "add_global_tile": True}])
def test_prefetch_rejects_inline_llama4_processor_metadata_the_runtime_rejects(cache, inline):
    raw = {**llama4_config(), "image_processor_config": inline}
    fake = FakeTransport(
        # A valid separate file is not read at the main pin, where the inline metadata wins.
        files={
            (MODEL, SHA_A, "config.json"): blob(raw),
            (MODEL, SHA_A, "preprocessor_config.json"): blob(llama4_processor()),
        }
    )
    options = {"extra_files": utils.model_files_to_cache, "check_model": utils.validate_model_files}
    entry = hf.prefetch_model(MODEL, transport=fake, cache=cache, **options)
    assert entry.status == "failed" and "image_processor_config" in entry.reason
    assert cache.pinned(MODEL, "main") is None
    with pytest.raises(ValueError, match="image_processor_config"):
        utils._normalize_llama4_image_processor(inline, 336)


def test_an_unreadable_cached_file_is_downloaded_again_despite_a_stale_absence_marker(cache):
    quant = {"quantization": {"quant_algo": "NVFP4"}}
    fake = FakeTransport(files={(MODEL, SHA_A, "hf_quant_config.json"): blob(quant)})
    hf.load_model_json(MODEL, "config.json", transport=fake, cache=cache)
    directory = cache.root / "acme" / "Fake-Model" / SHA_A
    (directory / "hf_quant_config.json").write_text("{truncated")
    (directory / "hf_quant_config.json.absent").write_bytes(b"")
    assert hf.load_model_json(MODEL, "hf_quant_config.json", required=False, transport=fake, cache=cache) == quant


def test_a_failed_pin_write_is_retried_by_the_same_session(cache, monkeypatch):
    files = hf.ModelFiles(MODEL, transport=FakeTransport(), cache=cache)
    real_pin = cache.pin

    def failing(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cache, "pin", failing)
    with pytest.raises(OSError):
        files.get("config.json")
    monkeypatch.setattr(cache, "pin", real_pin)
    assert files.get("config.json")[1] == "cached"
    assert cache.pinned(MODEL, "main") == SHA_A


def test_an_ordinary_run_never_overwrites_a_pin_published_after_it_resolved(cache):
    files = hf.ModelFiles(MODEL, transport=FakeTransport(), cache=cache)
    assert files.sha == SHA_A  # resolved, not yet published
    cache.pin(MODEL, "main", SHA_B)  # a concurrent refresh publishes B
    files.get("config.json")
    assert cache.pinned(MODEL, "main") == SHA_B


def test_a_failed_refresh_prefetch_keeps_the_previous_complete_pin(cache):
    hf.prefetch_model(MODEL, transport=FakeTransport(), cache=cache)
    assert cache.pinned(MODEL, "main") == SHA_A
    moved = FakeTransport(
        files={(MODEL, SHA_B, "config.json"): blob(CONFIG)},
        refs={(MODEL, "main"): SHA_B},
        errors={(MODEL, "hf_quant_config.json"): hf.HuggingFaceHTTPError("HTTP 503", 503)},
    )
    entry = hf.prefetch_model(MODEL, transport=moved, cache=cache, refresh=True)
    assert entry.status == "failed" and cache.pinned(MODEL, "main") == SHA_A
    assert (cache.root / "acme" / "Fake-Model" / SHA_B / "config.json").is_file()  # kept for a retry
    moved.errors.clear()
    assert hf.prefetch_model(MODEL, transport=moved, cache=cache, refresh=True).status == "fetched"
    assert cache.pinned(MODEL, "main") == SHA_B


@pytest.mark.parametrize("error_code", ["RevisionNotFound", "RepoNotFound", None])
def test_only_a_missing_entry_404_counts_as_an_absent_file(error_code):
    # A 404 without the Hub's header (an intermediary, an unexpected answer) is an error, never absent metadata.
    with pytest.raises(hf.HuggingFaceHTTPError) as caught:
        http(FakeNetwork(http_error(404, error_code=error_code))).read_file(MODEL, SHA_A, "hf_quant_config.json")
    assert caught.value.status == 404 and caught.value.error_code == error_code
    missing = http_error(404, error_code="EntryNotFound")
    assert http(FakeNetwork(missing)).read_file(MODEL, SHA_A, "hf_quant_config.json") is None


def test_pinning_works_on_a_file_system_without_hard_links(cache, monkeypatch):
    def no_links(*args, **kwargs):
        raise OSError(errno.EPERM, "hard links not supported")

    monkeypatch.setattr(os, "link", no_links)
    files = hf.ModelFiles(MODEL, transport=FakeTransport(), cache=cache)
    assert files.get("config.json")[0] == CONFIG
    assert cache.pinned(MODEL, "main") == SHA_A
