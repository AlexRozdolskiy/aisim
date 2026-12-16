# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the original collection's coverage through every shipped profile."""

import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from aisim_core.data.dsv41 import dsv41_systems_path

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("system,tp", [("b300_sxm", 2), ("b300_sxm", 4), ("gb300", 4)])
@pytest.mark.parametrize("profile", ["full", "decoder_bounded"])
def test_shipped_dsv41_measurements(system, tp, profile, monkeypatch):
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    root = dsv41_systems_path(tp_size=tp, decoder_replay=profile == "decoder_bounded")
    baseline = json.loads(Path(__file__).with_name("dsv41_migration.json").read_bytes())
    files = list((root / "data" / system).rglob("*.parquet"))
    assert sorted(path.stem for path in files) == sorted(baseline["tables"])
    for path in files:
        expected = baseline["tables"][path.stem]
        table = pq.read_table(path)
        assert table.shape == (expected["rows"][f"{system}_tp{tp}"][profile], expected["columns"]), path
        assert set(expected["keys"]) <= set(table.column_names), path
        for latency in table["latency"].to_pylist():
            assert latency is not None and math.isfinite(latency) and latency > 0, path
