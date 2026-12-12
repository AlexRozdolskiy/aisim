# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


class TestResolveDsparkNextn:
    """Unit tests for resolve_dspark_nextn in config_builders."""

    def test_non_dspark_returns_none(self, monkeypatch):
        from aisim_core.sdk.config_builders import resolve_dspark_nextn

        monkeypatch.setattr(
            "aisim_core.sdk.utils.get_model_config_from_model_path",
            lambda _: {"architecture": "LlamaForCausalLM"},
        )
        assert resolve_dspark_nextn("meta-llama/Llama-3.1-8B-Instruct") is None

    def test_kimi_k3_returns_block_size(self, monkeypatch):
        from aisim_core.sdk.config_builders import resolve_dspark_nextn

        monkeypatch.setattr(
            "aisim_core.sdk.utils.get_model_config_from_model_path",
            lambda _: {"architecture": "KimiK3ForConditionalGeneration"},
        )
        assert resolve_dspark_nextn("moonshotai/Kimi-K3") == 7

    def test_empty_model_path_raises(self):
        from aisim_core.sdk.config_builders import resolve_dspark_nextn

        with pytest.raises(ValueError, match="requires a model path"):
            resolve_dspark_nextn("")

    def test_expected_fetch_failure_warns_and_returns_none(self, monkeypatch, caplog):
        from aisim_core.sdk.config_builders import resolve_dspark_nextn
        from aisim_core.sdk.utils import HuggingFaceDownloadError

        monkeypatch.setattr(
            "aisim_core.sdk.utils.get_model_config_from_model_path",
            lambda _: (_ for _ in ()).throw(HuggingFaceDownloadError("network error")),
        )
        with caplog.at_level("WARNING", logger="aisim_core.sdk.config_builders"):
            assert resolve_dspark_nextn("some/model") is None
        assert "some/model" in caplog.text
        assert "network error" in caplog.text

    def test_unexpected_failure_propagates(self, monkeypatch):
        from aisim_core.sdk.config_builders import resolve_dspark_nextn

        monkeypatch.setattr(
            "aisim_core.sdk.utils.get_model_config_from_model_path",
            lambda _: (_ for _ in ()).throw(RuntimeError("programming error")),
        )
        with pytest.raises(RuntimeError, match="programming error"):
            resolve_dspark_nextn("some/model")

    def test_malformed_metadata_propagates(self, monkeypatch):
        from aisim_core.sdk.config_builders import resolve_dspark_nextn

        monkeypatch.setattr(
            "aisim_core.sdk.utils.get_model_config_from_model_path",
            lambda _: {},
        )
        with pytest.raises(KeyError, match="architecture"):
            resolve_dspark_nextn("some/model")
