# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from aisim_core.data.fpm_library import stage_fpm_library
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel
from aisim_core.sdk.fpm_dataset import materialize_fpm_profile

parser = argparse.ArgumentParser(description="Fetch, stage and verify the nine packaged measured-power profiles.")
parser.add_argument("--cache-dir", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]
manifest = root / "python/aisim/src/aisim_core/systems/profiles/qwen3_32b_fpm/hf_dataset.json"
pin = json.loads(manifest.read_text())
records = []
scratch = TemporaryDirectory(prefix="fpm-power-readback-")
for key in pin["profiles"]:
    folder = Path(materialize_fpm_profile(manifest, key, cache_dir=args.cache_dir, allow_unqualified=True))
    parquet = next(folder.glob("data/*/*/*/fpm_forward_perf.parquet"))
    hw, backend, version = parquet.parts[-4:-1]
    records.append(dict(hardware=hw, backend=backend, version=version, source=str(parquet.parent.resolve())))
assert len(records) == 9
reports = []
for rec in records:
    hw, backend, version = rec["hardware"], rec["backend"], rec["version"]
    source = Path(rec["source"])
    p = source / "fpm_forward_perf.parquet"
    m = p.with_suffix(".metadata.json")
    staged = stage_fpm_library(
        p,
        m,
        system=hw,
        backend=backend,
        backend_version=version,
        output_dir=Path(scratch.name) / f"{hw}-{backend}",
        systems_paths=[root / "python/aisim/src/aisim_core/systems"],
        include_active_roots=False,
    )
    rows = pq.read_table(p).to_pylist()
    r = rows[0]
    cfg = ForwardPassPerfModelConfig(
        model=r["model_path"],
        system=hw,
        backend=backend,
        backend_version=version,
        worker_type="aggregated",
        tp=r["tp"],
        moe_tp_size=r["moe_tp"],
        moe_ep_size=r["moe_ep"],
        attention_backend=None if r["attention_backend"] == "auto" else r["attention_backend"],
        kvcache_quant_mode=r["kv_cache_dtype"],
        systems_paths=(str(staged.systems_root),),
        estimation_mode="fpm_interpolation",
        fallback_policy="deny",
        estimator_config={
            "correction": {"enabled": False},
            "fpm_interpolation": {"fpm_parquet_path": str(staged.parquet_path)},
        },
        **{k: r[k] for k in ["gemm_quant_mode", "moe_quant_mode", "fmha_quant_mode", "comm_quant_mode"]},
    )
    model = RustForwardPassPerfModel.best_available(cfg)
    checked = 0
    try:
        for r in rows:
            phase = r["workload_kind"]
            scheduled = (
                {
                    "num_prefill_requests": r["batch_size"],
                    "sum_prefill_tokens": r["total_prefill_tokens"],
                    "sum_prefill_kv_tokens": r["total_kv_read_tokens"],
                }
                if phase == "prefill"
                else {"num_decode_requests": r["batch_size"], "sum_decode_kv_tokens": r["total_kv_read_tokens"]}
            )
            detail = model.estimate_forward_pass_detailed([{"version": 1, "scheduled_requests": scheduled}])
            rank = detail["ranks"][0]
            latency = rank[phase + "_ms"]
            energy = rank.get(phase + "_energy_wms")
            # The native reader heals historical fake-KV rows to real anchors.
            # Compare measured powers only where the stored coordinate remains unchanged.
            if r.get("kv_seed_regime") == "fake_fallback":
                continue
            if r["power_w"] is not None:
                assert energy is not None and math.isclose(energy / latency, r["power_w"], rel_tol=1e-8), (
                    hw,
                    backend,
                    r,
                    detail,
                )
                checked += 1
    finally:
        model.close()
    assert checked > 0, f"{hw}/{backend}: no measured-power comparisons performed"
    reports.append(dict(hardware=hw, backend=backend, rows=len(rows), exact_power_queries=checked, passed=True))
    print(reports[-1], flush=True)
args.output.write_text(json.dumps(reports, indent=2) + "\n")

scratch.cleanup()
