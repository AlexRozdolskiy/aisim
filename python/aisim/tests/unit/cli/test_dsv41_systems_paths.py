# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The prediction YAML passes the selected DeepSeek-V4.1 calibration to the engine."""

import pytest
import yaml

from aisim.compiler import _worker_performance_model_metadata
from aisim.config.engine import EnginePredictionConfig
from aisim.sweeper.forward_pass_estimator import resolve_systems_paths
from aisim_core.data.dsv41 import dsv41_systems_path
from aisim_core.sdk.deepseek_v41 import MODEL_PATH

from ..data.test_dsv41_profiles import _profile_cache

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("field", ["systems_paths", "systems_path"])
@pytest.mark.parametrize("tp,version", [(2, "dev-c4ca651192e5-tp267c0e788b4b2"), (4, "dev-c4ca651192e5")])
@pytest.mark.parametrize("replay", [False, True])
def test_prediction_yaml_preserves_selected_silicon_root(field, tp, version, replay, tmp_path, monkeypatch):
    profile = ("tp2/" if tp == 2 else "") + ("decoder_bounded" if replay else "full")
    expected = _profile_cache(tmp_path, monkeypatch, tp, profile)
    root = str(dsv41_systems_path(tp_size=tp, decoder_replay=replay))
    settings = {
        "model": MODEL_PATH,
        "hardware": "b300_sxm",
        "backend": "sglang",
        "backend_version": version,
        "database_mode": "SILICON",
        "decoder_replay": replay,
        "workers": {"aggregated": {"parallelism": {"tensor": tp, "moe_tensor": tp}}},
        field: [root] if field == "systems_paths" else root,
    }
    document = yaml.safe_load(yaml.safe_dump({"engine": settings}))
    engine = EnginePredictionConfig.model_validate(document["engine"])
    metadata = _worker_performance_model_metadata(engine, engine.workers.aggregated)["config"]
    assert metadata["database_mode"] == "SILICON"
    assert metadata["tp_size"] == tp
    assert metadata.get("decoder_replay", False) is replay
    assert resolve_systems_paths(metadata["systems_paths"]) == (str(expected),)
