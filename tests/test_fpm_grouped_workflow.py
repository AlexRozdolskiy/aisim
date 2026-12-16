# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public grouped-cache workflows with fictional resources and synthetic timings."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import pickle
import random
import re
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from aisim import main as cli
from aisim.capacity import materialize_aic_num_gpu_blocks
from aisim.compiler import prediction_to_replay_spec
from aisim.config import CorePredictionConfig, CoreRecommendationConfig
from aisim.support.plan import create_plan
from aisim.support.schema import SupportRequest
from aisim.sweeper.config import Workload
from aisim.sweeper.kv_load import resolve_kv_load
from aisim.sweeper.model_hw import parallel_configs_for
from aisim_core.ais_perf_model import AisPerfModelDeprecationWarning
from aisim_core.sdk.utils import _get_model_config_path

pytestmark = pytest.mark.unit

# AISim still writes the old estimator fields into the configs it saves, so reading one back warns.
reads_saved_config = pytest.mark.filterwarnings("ignore::aisim_core.ais_perf_model.AisPerfModelDeprecationWarning")


@pytest.fixture
def grouped_case(tmp_path, monkeypatch):
    import aisim_core
    from aisim_core.sdk import engine, memory

    def no_graph(*_args, **_kwargs):
        pytest.fail("grouped FPM workflow constructed an analytical model")

    monkeypatch.setattr(engine, "get_model", no_graph)
    monkeypatch.setattr(engine, "build_model_config", no_graph)
    monkeypatch.setattr(memory.KVCacheEstimator, "from_request", no_graph)
    monkeypatch.setattr(memory.NaiveKVCacheEstimator, "from_model_path", no_graph)
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")
    resources = {
        "weights_bytes": 100,
        "activations_bytes": 20,
        "runtime_overhead_bytes": 30,
        "comm_overhead_bytes": 50,
        "cache_layout": "grouped",
        "cache_groups": [
            {
                "name": "full",
                "kind": "attention",
                "num_layers": 1,
                "block_size_tokens": 64,
                "page_size_bytes": 64,
            },
            {
                "name": "window",
                "kind": "attention",
                "num_layers": 2,
                "block_size_tokens": 16,
                "page_size_bytes": 16,
                "sliding_window": 512,
            },
            {
                "name": "conv",
                "kind": "convolution",
                "num_layers": 3,
                "block_size_tokens": 4,
                "page_size_bytes": 8,
                "sliding_window": 4,
            },
        ],
        "max_num_tokens": 128,
        "max_batch_size": 8,
        "provenance": "Hand-sized fake cache pages including aggregate group layers; not measured GPU resources.",
    }
    deployment = {
        "system": "h200_sxm",
        "backend": "vllm",
        "backend_version": "0.25.1",
        "gemm_quant_mode": "fp8",
        "moe_quant_mode": "fp8",
        "fmha_quant_mode": "bfloat16",
        "comm_quant_mode": "half",
        "kv_cache_dtype": "fp8",
        "resources": resources,
    }
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"architectures": ["UnregisteredWindowMoeForCausalLM"]}))
    profile = {
        "schema_version": 1,
        "model": str(checkpoint),
        "model_revision": "synthetic-v1",
        "architecture": "UnregisteredWindowMoeForCausalLM",
        "context_length": 2048,
        "num_experts": 4,
        "provenance": "Fictional model and timings; functional coverage only, no silicon accuracy claim.",
        "deployments": [
            {**deepcopy(deployment), "tp": 2, "dp": 1, "moe_tp": 2, "moe_ep": 1},
            {**deepcopy(deployment), "tp": 1, "dp": 2, "moe_tp": 1, "moe_ep": 2},
        ],
    }
    root = tmp_path / "systems"
    root.mkdir()
    system = yaml.safe_load((Path(aisim_core.__file__).parent / "systems/h200_sxm.yaml").read_text())
    # A deliberately tiny fake GPU creates meaningful byte pressure in CPU tests.
    system["gpu"]["mem_capacity"] = 4096
    (root / "h200_sxm.yaml").write_text(yaml.safe_dump(system))
    _write_timings(root, profile)
    return profile, root


def _write_timings(
    root,
    profile,
    *,
    decode_ceiling=8192,
    decode_only=False,
    version="0.25.1",
    prefill_tokens=(128, 256, 512, 1024),
    prefill_kvs=(0, 1, 512, 1024, 2048, 8192),
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.sdk.fpm_profile import load_fpm_profile

    rows = []
    for index, deployment in enumerate(load_fpm_profile(profile).deployments):
        identity = deployment.model_dump(mode="json", exclude={"resources"})
        for batch in (1, 2, 4, 8):
            for phase, tokens, kvs in (
                ("prefill", (batch, *prefill_tokens), prefill_kvs),
                ("decode", (0,), (0, 1, 512, decode_ceiling)),
            ):
                if decode_only and phase == "prefill":
                    continue
                for new_tokens in sorted(set(tokens)):
                    for kv in sorted(set(kvs)):
                        rows.append(
                            {
                                **identity,
                                "cell_id": f"synthetic-{index}-{phase}-{batch}-{new_tokens}-{kv}",
                                "model_path": profile["model"],
                                "weight_quantization": "synthetic",
                                "workload_kind": phase,
                                "partition_policy": "balanced_v1",
                                "batch_size": batch,
                                "total_prefill_tokens": new_tokens,
                                "total_kv_read_tokens": kv,
                                "latency_ms": 1 + batch + new_tokens / 128 + kv / 1024,
                                "kv_seed_regime": "real_kv",
                            }
                        )
    path = root / f"data/h200_sxm/vllm/{version}/fpm_forward_perf.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    path.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "schema_name": "aic_fpm_forward_perf",
                "schema_version": 6,
                "coordinate_system": "iteration_totals_balanced_v1",
                "measurement_policy": "dynamo_native_single_sample_v1",
                "system": "h200_sxm",
                "backend": "vllm",
                "backend_version": version,
                "row_count": len(rows),
                "parquet_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    )


def _prediction(profile, root, *, dep=False):
    return {
        "engine": {
            "mode": "aggregated",
            "model": profile["model"],
            "fpm_profile": profile,
            "hardware": "h200_sxm",
            "backend": "vllm",
            "backend_version": "0.25.1",
            "context_length": 2048,
            "systems_paths": [str(root)],
            "workers": {
                "aggregated": {
                    "parallelism": {
                        "tensor": 1 if dep else 2,
                        "attention_data": 2 if dep else 1,
                        "moe_tensor": 1 if dep else 2,
                        "moe_expert": 2 if dep else 1,
                    },
                    "scheduler": {"max_batched_tokens": 128, "max_sequences": 4},
                    "kv_cache": {"prefix_caching": False},
                    "timing": {
                        "estimation_mode": "fpm_interpolation",
                        "fallback_policy": "deny",
                        "estimator_config": {
                            "fpm_interpolation": {
                                "method": "direct",
                                "collect_coverage": True,
                            }
                        },
                    },
                }
            },
        },
        "traffic": {
            "source": {"type": "synthetic", "input_tokens": 1152, "output_tokens": 4},
            "load": {"type": "concurrency", "concurrency": 2},
            "stop": {"requests": 2},
        },
    }


@pytest.mark.parametrize("include_default", [False, True])
def test_packed_grouped_snapshot_capacity_uses_requested_hardware(grouped_case, tmp_path, monkeypatch, include_default):
    from aisim.runner import EngineReplayRunnerFactory, _materialize_engine_execution_spec
    from aisim_core.sdk import RustForwardPassPerfModel, memory

    profile, root = grouped_case
    raw = _prediction(profile, root)
    raw["engine"]["transfer_policy"] = []  # Synthetic direct rows need no empirical transfers.
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    config = {
        key: value
        for key, value in spec.backend_deployment.agg_engine_args["timing_model"]["config"].items()
        if key not in {"gpu_memory_utilization", "cuda_graph_reserved_bytes"}
    }
    perf = RustForwardPassPerfModel.best_available(config)
    try:
        saved = perf.save_state_snapshot(tmp_path / "packed", include_perf_db=True)
    finally:
        perf.close()
    hardware = tmp_path / "hardware"
    hardware.mkdir()
    system = yaml.safe_load((root / "h200_sxm.yaml").read_text())
    system["gpu"]["mem_capacity"] = 8192
    (hardware / "h200_sxm.yaml").write_text(yaml.safe_dump(system))
    # This root supplies hardware, not the already agreed deployment release.
    (hardware / "query_versions.yaml").write_text("defaults:\n  vllm:\n    current: 0.35.0\n")
    roots = [str(hardware), *(["default"] if include_default else [])]
    raw["engine"]["systems_paths"] = roots
    raw["engine"]["workers"]["aggregated"]["timing"]["estimator_config"] = saved["estimator_config"]
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    assert spec.backend_deployment.agg_engine_args["timing_model"]["config"]["systems_paths"] == roots
    capacities = []
    estimate = memory.estimate_kv_cache

    def record(*args, **kwargs):
        value = estimate(*args, **kwargs)
        capacities.append((kwargs["systems_path"], kwargs["backend_version"], value["total_kv_size_bytes"]))
        return value

    monkeypatch.setattr(memory, "estimate_kv_cache", record)
    wire = _materialize_engine_execution_spec(spec, trace_block_size=64, record_per_request=True)
    rank = wire["spec"]["engine"]["rank"]
    # Hand-sized fixture: floor(8192 * .9) - (100 + 20 + 30 + 50).
    # Packed hardware would instead leave 3486 bytes.
    assert rank["kv_cache_capacity_bytes"] == 7172
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 2
    finally:
        runner.close()
    assert len(capacities) >= 2
    expected_roots = [str(hardware), *([str(tmp_path / "packed/perf_db/systems")] if include_default else [])]
    assert all(item == (expected_roots, "0.25.1", 7172) for item in capacities)


def _mixed_profile(profile):
    profile = deepcopy(profile)
    resources = profile["deployments"][0]["resources"]
    resources["cache_layout"] = "linear"
    resources["kv_bytes_per_token"] = 1
    resources.pop("cache_groups")
    # A full-only grouped deployment is valid beside a linear deployment.
    profile["deployments"][1]["resources"]["cache_groups"] = profile["deployments"][1]["resources"]["cache_groups"][:1]
    return profile


# Two pool blocks of 64 bytes for every running request, whatever its length.
_STATE_GROUP = {
    "name": "state",
    "kind": "state",
    "num_layers": 2,
    "block_size_tokens": 64,
    "page_size_bytes": 64,
    "blocks_per_request": 2,
}


def _with_state_group(profile, *, blocks_per_request=2):
    profile = deepcopy(profile)
    for deployment in profile["deployments"]:
        deployment["resources"]["cache_groups"].append({**_STATE_GROUP, "blocks_per_request": blocks_per_request})
    return profile


# A convolution group as the probe import writes one for Inkling: a 4-token window, marked cacheable. Its block and
# page fit _with_prefix_evidence.
_CONVOLUTION_GROUP = {
    "name": "conv",
    "kind": "convolution",
    "num_layers": 3,
    "block_size_tokens": 64,
    "page_size_bytes": 64,
    "sliding_window": 4,
    "prefix_cacheable": True,
}


def _with_prefix_evidence(profile, *, hash_block=64, version="0.31.0"):
    """Runtime memory of a hand-made profile with prefix caching on, and every group marked cacheable.

    The Rust gate needs one page size, a hash block that divides every cacheable block and one running block
    per state group, so every page is 64 bytes and every block is one hash block. The fictional convolution group
    goes; a case that needs one adds _CONVOLUTION_GROUP.
    """
    profile = deepcopy(profile)
    for deployment in profile["deployments"]:
        deployment["backend_version"] = version
        resources = deployment["resources"]
        resources["cache_groups"] = [group for group in resources["cache_groups"] if group["kind"] != "convolution"]
        for name in (
            "weights_bytes",
            "activations_bytes",
            "runtime_overhead_bytes",
            "comm_overhead_bytes",
        ):
            resources.pop(name)
        # Runtime memory requires the exact recorded scheduler envelope of _prediction.
        resources["max_batch_size"] = 4
        resources["runtime_memory"] = {
            "kv_cache_bytes": 3456,
            "gpu_memory_utilization": 0.9,
            # The Rust gate admits this pool at 1024 tokens, as vLLM's startup check would.
            "max_model_len": 1024,
            "provenance": "Synthetic pool of 54 blocks of 64 bytes from a fictional probe. No GPU qualification.",
            "enable_prefix_caching": True,
            "mamba_cache_mode": "align",
            "hash_block_size_tokens": hash_block,
        }
        for group in resources["cache_groups"]:
            group.update(block_size_tokens=hash_block, page_size_bytes=64, prefix_cacheable=True)
            if group["kind"] == "state":
                group["blocks_per_request"] = 1
                if version in ("0.32.0", "0.33.0"):
                    group["prefill_checkpoint_blocks"] = 0
    return profile


def _prefix_caching_prediction(profile, root, version):
    """Two identical 520-token requests in sequence on a grouped rank with prefix caching."""
    raw = _prediction(profile, root)
    raw["engine"]["backend_version"] = version
    # The rank runs at the probe's max_model_len. The Rust gate needs a pool for one prompt of max_model_len plus
    # the state blocks of one request: 16 + 13 + 2 = 31 of the 54 blocks at 1024 tokens.
    raw["engine"]["context_length"] = profile["deployments"][0]["resources"]["runtime_memory"]["max_model_len"]
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"] = True
    raw["traffic"] = {
        "source": {
            "type": "synthetic",
            "input_tokens": 520,
            "output_tokens": 4,
            "cached_prefix_tokens": 520,
        },
        "load": {"type": "concurrency", "concurrency": 1},
        "stop": {"requests": 2},
    }
    return raw


_PD_PAIRING = (
    "grouped FPM cache P/D requires prefill and decode deployments with equal tensor parallelism and identical "
    "cache groups"
)
_PD_MARKERS = (
    "grouped FPM cache P/D requires every cache group to declare prefix_cacheable and transfer_bytes_per_block; "
    "set both on each cache group of the profile, with the transfer_bytes_per_block from evidence for each group, "
    "for the deployment's vLLM version"
)
_PD_VERSION = "grouped FPM cache P/D is modeled for vLLM 0.31.0, 0.32.0 and 0.33.0 only"
_PD_INTERVAL = (
    "grouped FPM cache P/D on vLLM 0.33.0 requires prefill_schedule_interval=1; vLLM 0.33.0 holds prefills at "
    "attention DP size 1 too, and replay does not model that"
)
_PD_TRANSFER = "grouped FPM cache derives kv_transfer.bytes_per_token from its cache groups; set it to auto"
_PD_REPLAY_WINDOW = (
    "kv_cache_groups with worker_type=prefill or decode do not model a sliding-window attention group with "
    "prefix_cacheable=false; describe a ring buffer as a state group with blocks_per_request: 1 and "
    "prefix_cacheable: false, and replay a bounded replay window on an aggregated rank with prefix caching off"
)


@pytest.mark.parametrize("compact", [False, True])
def test_packed_mla_handoff_compares_observed_member_pages(compact):
    from aisim import _runtime
    from aisim.support.runtime import _worker_observations

    def role(
        phase,
        offset,
        version="0.33.0",
        pp=1,
        size=64,
        incomplete=False,
        layout="BLHNC",
        compression=1,
        names=("a", "b"),
        connector="NixlConnector",
        separate_groups=False,
        projection="current",
    ):
        spec = {
            "spec_type": "vllm.v1.kv_cache_interface.MLAAttentionSpec",
            "num_kv_heads": 1,
            "tokens_per_state": compression,
            "page_size_bytes": 64,
        }
        group = {
            **spec,
            "kind": "attention",
            "block_size_tokens": 16,
            "layer_names": list(names),
            "layer_specs": {
                name: {**spec, "page_size_bytes": size if index else 64} for index, name in enumerate(names)
            },
        }
        views = {
            name: [
                {
                    "storage_id": "s0",
                    "storage_offset_bytes": start,
                    "stride_bytes": [256, 4 * compression, 1],
                    "shape": [4, 16 // compression, 4 * compression],
                    "element_size_bytes": 1,
                    "block_axis": 0,
                    "kernel_block_stride": 0,
                    "kernel_block_size_tokens": 16,
                }
            ]
            for name, start in zip(names, (0, offset), strict=False)
        }
        if incomplete:
            del views["b"][0]["kernel_block_stride"]
        rank = {
            "kind": "worker",
            "phase": phase,
            "tp_rank": 0,
            "dp_rank": 0,
            "runtime": {"version": version},
            "resolved_config": {
                "model_config": {"use_mla": True},
                "parallel_config": {"pipeline_parallel_size": pp},
                "kv_transfer_config": {
                    "kv_connector": connector,
                    "kv_buffer_device": "cuda",
                },
            },
            "cache": {
                "groups": [group],
                "num_blocks": 4,
                "model_runner": {"kernel_block_sizes": [16]},
                "storages": [{"storage_id": "s0", "size_bytes": 1024, "device": "cuda:0"}],
                "layer_tensors": views,
            },
        }
        if separate_groups:
            rank["cache"]["groups"] = [
                {
                    **group,
                    "layer_names": [name],
                    "layer_specs": {name: group["layer_specs"][name]},
                }
                for name in names
            ]
            rank["cache"]["model_runner"]["kernel_block_sizes"] = [16] * len(names)
            # Two different compression specs can share one physical row.
            if separate_groups == "compressed":
                name = names[1]
                rank["cache"]["groups"][1]["tokens_per_state"] = 4
                rank["cache"]["groups"][1]["layer_specs"][name] = {
                    **group["layer_specs"][name],
                    "tokens_per_state": 4,
                }
                views[name][0].update(shape=[4, 4, 16], stride_bytes=[256, 16, 1])
        if layout is not None:
            rank["cache"]["kv_cache_layout"] = layout
        evidence = {"artifacts": [{"evidence": rank}]}
        if compact:
            workers = _worker_observations(
                evidence,
                include_page_or_query_geometry=projection == "current",
                include_packed_group_count=projection != "members",
            )
            if not incomplete and pp == 1 and version == "0.33.0" and layout in ("BLHNC", None):
                assert workers[0]["packed_mla_members"] == dict(zip(names, ([0, 64], [offset, size]), strict=False))
            elif pp == 1 and version == "0.33.0" and layout == "LBNHC":
                assert workers[0]["packed_mla_members"] == {}
            else:
                assert "packed_mla_members" not in workers[0]
            if projection != "current":
                assert "gpu_mla_pages" not in workers[0]
                if projection == "group_count":
                    assert workers[0]["packed_mla_group_count"] == len(rank["cache"]["groups"])
                else:
                    assert "packed_mla_group_count" not in workers[0]
            evidence = {"worker_observations": workers}
        return _runtime.GroupedPdObservation(phase, (json.dumps(evidence), None, "auto"))

    sender = role("prefill", 64)
    assert sender.requirement(role("decode", 64)) is None
    compressed = role("prefill", 64, compression=4)
    assert compressed.requirement(role("decode", 64, compression=4)) is None
    assert "packed MLA member pages" in compressed.requirement(role("decode", 128, compression=4))
    assert "packed MLA member pages" in sender.requirement(role("decode", 128))
    assert "packed MLA member pages" in sender.requirement(role("decode", 64, size=48))
    assert sender.requirement(role("decode", 128, incomplete=True)) is None
    for uncertain in (None, "LBNHC"):
        assert role("prefill", 64, layout=uncertain).requirement(role("decode", 128, layout=uncertain)) is None
    assert "packed MLA member pages" in role("prefill", 64, names=("a",)).requirement(role("decode", 64, names=("b",)))
    assert "packed MLA member pages" in role("prefill", 64, layout="LBNHC").requirement(role("decode", 64))
    assert sender.requirement(role("decode", 64, layout="LBNHC")) is None
    # The two contiguous 64-byte pages fit the split row. A single observed
    # 48-byte page conflicts even when the receiver registers each layer separately.
    narrow = role("prefill", 64, size=48)
    assert "packed MLA member pages" in narrow.requirement(role("decode", 64, layout="LBNHC"))
    layer_first = role("decode", 64, layout="LBNHC")
    for grouped in (True, "compressed"):
        assert "packed MLA member pages" in role("prefill", 64, separate_groups=grouped).requirement(layer_first)
    other_name = role("decode", 64, names=("a", "c"), layout="LBNHC")
    assert "packed MLA member pages" in sender.requirement(other_name)
    if compact:
        assert role("prefill", 64, separate_groups=True, projection="members").requirement(layer_first) is None
        counted = role("prefill", 64, separate_groups=True, projection="group_count")
        assert "packed MLA member pages" in counted.requirement(layer_first)
        assert role("prefill", 64, projection="group_count").requirement(layer_first) is None
        assert sender.requirement(role("decode", 64, names=("a", "c"), layout="LBNHC", projection="members")) is None
    for prefill_layout, decode_layout in (("LBNHC", "BLHNC"), ("BLHNC", "LBNHC")):
        prefill = role("prefill", 64, layout=prefill_layout, connector="NixlPushConnector")
        decode = role("decode", 64, layout=decode_layout, connector="NixlPushConnector")
        assert prefill.requirement(decode)
    assert role("prefill", 64, layout=None).requirement(role("decode", 64)) is None
    ambiguous = role("prefill", 64, layout=None, names=("a", "c"))
    assert "packed MLA member pages" in ambiguous.requirement(role("decode", 64))
    # Complete region names also rule out the layer-first interpretation when
    # neither worker records its physical layout.
    assert "packed MLA member pages" in ambiguous.requirement(role("decode", 64, layout=None))
    for older in ("0.31.0", "0.32.0"):
        assert role("prefill", 64, older).requirement(role("decode", 128, older)) is None
    assert role("prefill", 64, pp=2).requirement(role("decode", 128, pp=2)) is None


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("connector", ["NixlConnector", "NixlPushConnector"])
def test_layer_first_mla_handoff_compares_known_registered_region_names(compact, connector):
    from aisim import _runtime

    def role(phase, second_name, *, historical=False):
        widths = {"a": 64, second_name: 32}
        spec = {
            "spec_type": "vllm.v1.kv_cache_interface.MLAAttentionSpec",
            "num_kv_heads": 1,
            "tokens_per_state": 1,
        }
        cache = {
            "kv_cache_layout": "LBNHC",
            "num_blocks": 4,
            "model_runner": {"kernel_block_sizes": [16]},
            "groups": [
                {
                    **spec,
                    "kind": "attention",
                    "block_size_tokens": 16,
                    "layer_names": list(widths),
                    "layer_specs": {name: {**spec, "page_size_bytes": width} for name, width in widths.items()},
                }
            ],
            "storages": [
                {"storage_id": name, "size_bytes": 4 * width, "device": "cuda:0"} for name, width in widths.items()
            ],
            "layer_tensors": {
                name: [
                    {
                        "storage_id": name,
                        "storage_offset_bytes": 0,
                        "shape": [4, 16, width // 16],
                        "stride_bytes": [width, width // 16, 1],
                        "element_size_bytes": 1,
                        "block_axis": 0,
                        "kernel_block_size_tokens": 16,
                        "kernel_block_stride": 0,
                    }
                ]
                for name, width in widths.items()
            },
        }
        if historical:
            # Older captures omit tensor views and cannot establish region names.
            del cache["layer_tensors"]
        rank = {
            "kind": "worker",
            "phase": phase,
            "runtime": {"version": "0.33.0"},
            "resolved_config": {
                "model_config": {"use_mla": True},
                "parallel_config": {"pipeline_parallel_size": 1},
                "kv_transfer_config": {"kv_connector": connector, "kv_buffer_device": "cuda"},
            },
            "cache": cache,
        }
        evidence = {"artifacts": [{"evidence": rank}]}
        if compact:
            workers = json.loads(_runtime.nixl_worker_observations(json.dumps(evidence)))
            assert workers[0]["packed_mla_members"] == {}
            if historical:
                assert "gpu_mla_pages" not in workers[0]
            else:
                assert workers[0]["gpu_mla_pages"]["region_names"] == sorted(widths)
                assert workers[0]["gpu_mla_pages"]["region_widths"] == widths
            evidence = {"worker_observations": workers}
        return _runtime.GroupedPdObservation(phase, (json.dumps(evidence), None, "auto"))

    sender = role("prefill", "b")
    assert sender.requirement(role("decode", "b")) is None
    assert "packed MLA member pages" in sender.requirement(role("decode", "c"))
    assert "packed MLA member pages" in role("prefill", "c").requirement(role("decode", "b"))
    assert sender.requirement(role("decode", "c", historical=True)) is None
    assert role("prefill", "c", historical=True).requirement(role("decode", "b")) is None


def _packed_mla_archive(phase, placements, *, dp_ranks=None, complete=True, markers=(), compact=False):
    from aisim import _runtime

    if dp_ranks is None:
        dp_ranks = [0] * len(placements)
    workers = [
        {
            "phase": phase,
            "tp_rank": rank,
            "dp_rank": dp,
            "backends": [name.lower()] if name else [],
            "recorded_backend_sets": [[name]] if name else [],
            "backend_name_source": "declared" if name else None,
            "host_buffer": False,
            "permit_permute": None,
            "requires_hma": False,
            "use_mla": True,
            "single_head_mla": True,
            "kv_cache_layout": layout,
            "gpu_cache_layout": layout,
            "transfer_mode": "pull",
            "runtime_version": "0.33.0",
            "packed_mla_members": {"a": [0, 64], "b": [offset, 64]} if offset is not None else None,
        }
        for dp, (rank, name, layout, offset) in zip(dp_ranks, placements, strict=True)
    ]
    archive = {
        "source": "runtime_observations",
        "rank_capacities": [{"phase": phase} for _ in workers],
        "worker_observations": workers,
    }
    if not complete:
        archive = {"worker_observations": workers}
    if markers:
        rows = [
            {"kind": "worker", "phase": phase, "dp_rank": dp, "tp_rank": rank, "cache": {"kv_cache_layout": layout}}
            for dp, rank, layout in markers
        ]
        supplemental = (
            {"worker_observations": json.loads(_runtime.nixl_worker_observations(json.dumps(rows)))}
            if compact
            else {"artifacts": [{"evidence": row} for row in rows]}
        )
        archive = {**supplemental, "phases": {phase: archive}}
    return archive


def _packed_mla_worker_role(phase, placements, *, tp=2, complete=True, **kwargs):
    from aisim import _runtime

    archive = _packed_mla_archive(phase, placements, complete=complete, **kwargs)
    return _runtime.GroupedPdObservation(
        phase,
        (json.dumps(archive), None, "auto"),
        ("bfloat16", "0.33.0", None, len(placements) if complete else tp),
        tp,
    )


def test_packed_mla_worker_pairing_uses_the_same_layout_and_backend_on_each_tp_rank():
    packed = "BLHNC"
    anonymous = _packed_mla_worker_role("prefill", [(None, "A", packed, 64), (None, "B", packed, 128)])
    assert anonymous.requirement(_packed_mla_worker_role("decode", [(None, "A", packed, 128), (None, "B", packed, 64)]))
    assert (
        anonymous.requirement(_packed_mla_worker_role("decode", [(None, "B", packed, 128), (None, "A", packed, 64)]))
        is None
    )
    ranked = _packed_mla_worker_role("prefill", [(0, "A", packed, 64), (1, "A", packed, 128)])
    assert ranked.requirement(_packed_mla_worker_role("decode", [(0, "A", None, 128), (1, "A", packed, 128)]))
    assert ranked.requirement(_packed_mla_worker_role("decode", [(0, "A", None, 128), (1, "A", None, 128)])) is None
    assert ranked.requirement(_packed_mla_worker_role("decode", [(0, "A", None, 64), (1, "A", packed, 128)])) is None

    # The only unknown rank must match under the decoder's one established engine layout.
    uniform = _packed_mla_worker_role("prefill", [(None, "A", packed, 64), (None, "A", packed, 128)])
    assert uniform.requirement(_packed_mla_worker_role("decode", [(0, "A", None, 128), (1, "A", packed, 128)]))
    assert uniform.requirement(_packed_mla_worker_role("decode", [(0, "A", None, 128), (1, "A", None, 128)])) is None


def test_packed_mla_keeps_distinct_workers_in_each_complete_capture():
    from aisim import _runtime

    def cell(backend, offset, complete=True):
        rows = [(None, backend, "BLHNC", None), (None, None, "BLHNC", offset)]
        archive = _packed_mla_archive("decode", rows, complete=complete)
        return {"runtime_memory": {"provenance": json.dumps(archive)}}

    def decode(*cells):
        return _runtime.GroupedPdObservation(
            "decode", (json.dumps({"cell_observations": cells}), None, "auto"), ("bfloat16", "0.33.0", None, 2), 2
        )

    source = _packed_mla_worker_role("prefill", [(None, None, "BLHNC", 64), (None, None, "BLHNC", 128)])
    first, second = cell("FLASHMLA", 64), cell("TRITON_MLA", 64)
    # Each complete capture puts its backend on the worker with the other map.
    for cells in ((first, second), (second, first)):
        assert "packed MLA member pages" in source.requirement(decode(*cells))
    assert source.requirement(decode(first, first)) is None
    assert source.requirement(decode(first, cell("TRITON_MLA", 128))) is None
    # Rows in a partial capture can refer to the same physical worker.
    assert source.requirement(decode(first, cell("TRITON_MLA", 64, complete=False))) is None


def test_complete_captures_keep_ordinary_kv_registrations_with_their_backends():
    from aisim import _runtime

    def role(phase, *captures):
        cells = []
        for rows in captures:
            artifacts = []
            for backend, host in rows:
                transfer = {"kv_connector": "NixlConnector"}
                if host is not None:
                    transfer.update(kv_buffer_device="cpu" if host else "cuda", enable_permute_local_kv=host)
                worker = {
                    "kind": "worker",
                    "phase": phase,
                    "dp_rank": 0,
                    "attention_backend": backend,
                    "runtime": {"name": "vllm", "version": "0.33.0"},
                    "raw_cache_config": {"kv_cache_layout": "NHD"},
                    "resolved_config": {"model_config": {"use_mla": False}, "kv_transfer_config": transfer},
                }
                artifacts.append({"evidence": worker})
            capture = {
                "source": "runtime_observations",
                "rank_capacities": [{"phase": phase}] * 2,
                "artifacts": artifacts,
            }
            cells.append({"runtime_memory": {"provenance": json.dumps(capture)}})
        return _runtime.GroupedPdObservation(
            phase, (json.dumps({"cell_observations": cells}), None, "auto"), ("bfloat16", "0.33.0", None, 2), 2
        )

    cuda, host = (None, False), (None, True)
    source = role("prefill", [cuda, host])
    first, second = [("FLASH_ATTN", None), host], [("FLASHINFER", None), host]
    # The two host workers register LBHNC. Each distinct backend in the
    # decoder captures would have to occupy the only remaining LBNHC rank.
    assert "kv_cache_layout" in source.requirement(role("decode", first, second))
    assert source.requirement(role("decode", first, first)) is None
    assert source.requirement(role("decode", first, [("FLASHINFER", None), cuda])) is None
    assert role("prefill", [host, host]).requirement(role("decode", first, second)) is None


@pytest.mark.parametrize(
    ("p_rank", "d_rank", "compatible"), [(None, None, True), (None, 0, True), (0, 1, True), (0, 0, False)]
)
def test_partial_packed_mla_captures_reject_only_a_known_same_rank_conflict(p_rank, d_rank, compatible):
    source = _packed_mla_worker_role("prefill", [(p_rank, "A", "BLHNC", 64)], complete=False)
    dest = _packed_mla_worker_role("decode", [(d_rank, "A", "BLHNC", 128)], complete=False)
    assert (source.requirement(dest) is None) == compatible


def test_partial_tp_backends_require_a_conflict_on_every_possible_rank():
    def role(phase, names):
        return _packed_mla_worker_role(phase, [(rank, name, "BLHNC", 64) for rank, name in names], complete=False)

    source = role("prefill", [(None, "FLASHMLA")])
    assert source.requirement(role("decode", [(0, "TRITON_MLA")])) is None
    assert source.requirement(role("decode", [(0, "TRITON_MLA"), (1, "FLASHMLA")])) is None
    assert "attention_backend" in source.requirement(role("decode", [(0, "TRITON_MLA"), (1, "TRITON_MLA")]))
    known = role("prefill", [(0, "FLASHMLA")])
    assert "attention_backend" in known.requirement(role("decode", [(0, "TRITON_MLA")]))
    assert known.requirement(role("decode", [(1, "TRITON_MLA")])) is None


def test_partial_tp_transfer_layouts_check_only_guaranteed_peers():
    from aisim import _runtime

    def role(phase, observations, gpu="LBNHC"):
        rows = []
        for rank, host in observations:
            row = _packed_mla_archive(phase, [(rank, "FLASH_ATTN", gpu, 64)])["worker_observations"][0]
            del row["packed_mla_members"]
            row.update(
                use_mla=False,
                single_head_mla=False,
                host_buffer=host,
                permit_permute=host,
                kv_cache_layout="LBHNC" if host and gpu == "LBNHC" else gpu,
            )
            rows.append(row)
        return _runtime.GroupedPdObservation(
            phase, (json.dumps({"worker_observations": rows}), None, "auto"), ("bfloat16", "0.33.0", None, 2), 2
        )

    # GPU layout is LBNHC on both ranks. Rank 0 registers permuted host buffers on
    # both workers, and rank 1 registers the native GPU buffer at both ends.
    full = [(0, True), (1, False)]
    assert role("prefill", full).requirement(role("decode", full)) is None
    assert role("prefill", [(None, True)]).requirement(role("decode", [(0, False)])) is None
    assert role("prefill", [(0, True)]).requirement(role("decode", [(1, False)])) is None
    assert "kv_cache_layout" in role("prefill", [(0, True)]).requirement(role("decode", [(0, False)]))

    # An unmeasured sender can advertise LBHNC from a physical LBNHC order using
    # the host permutation. A physical BLHNC sender cannot advertise LBHNC.
    for rank in (None, 0):
        receiver = role("decode", [(rank, False)], "LBHNC")
        assert role("prefill", [(None, False)], "LBNHC").requirement(receiver) is None
        assert "kv_cache_layout" in role("prefill", [(None, False)], "BLHNC").requirement(receiver)


@pytest.mark.parametrize(("dp", "tp"), [(0, 0), (0, None), (None, 0), (None, None)])
@pytest.mark.parametrize("compact", [False, True])
def test_uniform_packed_mla_respects_supplemental_worker_layouts(dp, tp, compact):
    source = _packed_mla_worker_role("prefill", [(None, "A", "BLHNC", 64)] * 2, dp_ranks=[None] * 2)
    for offset, layout, compatible in ((128, "BLHNC", False), (128, "LBHNC", True), (64, "BLHNC", True)):
        dest = _packed_mla_worker_role(
            "decode", [(None, "A", None, offset)] * 4, dp_ranks=[None] * 4, markers=[(dp, tp, layout)], compact=compact
        )
        assert (source.requirement(dest) is None) == compatible


@pytest.mark.parametrize("compact", [False, True])
def test_supplemental_packed_mla_observations_share_a_single_placement(compact):
    source = _packed_mla_worker_role("prefill", [(0, "A", "BLHNC", 64)], tp=1)

    # Only DP1 has the sender's map and may therefore use block-first.
    def matches(markers):
        dest = _packed_mla_worker_role(
            "decode", [(0, "A", None, 128), (0, "A", None, 64)], tp=1, dp_ranks=[0, 1], markers=markers, compact=compact
        )
        return source.requirement(dest) is None

    block = (None, None, "BLHNC")
    assert matches([block])
    assert matches([(1, None, "LBHNC")])
    assert not matches([block, (1, None, "LBHNC")])
    assert matches([block, (0, None, "LBHNC")])
    assert matches([block, (1, 0, "BLHNC")])


def test_engine_layout_markers_can_share_equivalent_tp_slots():
    tp, dp = 8, 8
    source = _packed_mla_worker_role("prefill", [(rank, "A", "BLHNC", 64) for rank in range(tp)], tp=tp)
    # Seven decode engines require layer-first. Every rank must find a block-first
    # witness in the remaining engine, which can serve the sender only with its map.
    markers = [(engine, None, "LBHNC") for engine in range(1, dp)] + [(None, rank, "BLHNC") for rank in range(tp)]
    for first, compatible in ((64, True), (128, False)):
        rows = [(rank, "A", None, first if engine == 0 else 128) for engine in range(dp) for rank in range(tp)]
        dest = _packed_mla_worker_role(
            "decode", rows, tp=tp, dp_ranks=[i // tp for i in range(tp * dp)], markers=markers
        )
        assert (source.requirement(dest) is None) == compatible


@pytest.mark.parametrize("second_offset", [64, 128])
def test_saved_compact_packed_mla_marker_constrains_smart_search(grouped_case, tmp_path, second_offset):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.sampler import RandomBranchSampler
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    version = "0.33.0"
    profile = _with_transfer_markers(_with_prefix_evidence(original, hash_block=16, version=version), version=version)
    base = profile["deployments"][0]
    base["resources"]["cache_groups"] = [
        dict(
            name="full",
            kind="attention",
            num_layers=2,
            block_size_tokens=16,
            page_size_bytes=128,
            prefix_cacheable=True,
            transfer_bytes_per_block=128,
        )
    ]
    base["resources"]["runtime_memory"].update(max_model_len=128, kv_cache_bytes=3456)
    tables = [dict(deepcopy(base), tp=1, dp=dp, moe_tp=1, moe_ep=dp) for dp in (1, 2)]
    _write_timings(root, {**profile, "deployments": tables}, version=version)
    evidence = (
        _packed_mla_archive("prefill", [(0, "A", "BLHNC", 64)]),
        _packed_mla_archive(
            "decode",
            [(None, "A", None, 128), (None, "A", None, second_offset)],
            dp_ranks=[None, None],
            markers=[(None, 0, "BLHNC")],
            compact=True,
        ),
    )
    for role, dep, observed in zip(("prefill", "decode"), tables, evidence, strict=True):
        dep["worker_type"] = role
        dep["resources"]["runtime_memory"]["provenance"] = json.dumps(observed)
    profile["deployments"] = tables
    saved = tmp_path / "grouped.json"
    saved.write_text(json.dumps(profile))
    search = {**_pd_search(json.loads(saved.read_bytes()), root), "context_length": 128, "gpu_budget": 3}
    config = SmartSearchConfig(search_space=search, workload=Workload(isl=33, osl=2, concurrency=1, request_count=2))
    if second_offset == 128:
        with pytest.raises(ValueError, match="matching packed MLA member pages"):
            enumerate_branches(config, max_seq_len=128)
    else:
        (branch,) = enumerate_branches(config, max_seq_len=128)
        (sample,) = RandomBranchSampler(branch, seed=11).suggest(1)
        engines = _materialize_grouped_suggestion(config.search_space, sample)
        assert engines.prefill_engine_args and engines.decode_engine_args


@pytest.mark.parametrize("reverse", [False, True])
def test_packed_mla_maps_must_match_every_dp_replica_at_the_same_tp_rank(reverse):
    def compare(a, b, tp, recorded_dp):
        def role(phase, maps):
            placements = [(None, "A", "BLHNC", 64 if name == "X" else 128) for name in maps]
            ranks = [i // tp if recorded_dp else None for i in range(len(maps))]
            return _packed_mla_worker_role(phase, placements, tp=tp, dp_ranks=ranks)

        p, d = (b, a) if reverse else (a, b)
        return role("prefill", p).requirement(role("decode", d))

    for known in (False, True):
        assert compare("XXXY", "XY", 2, known)
        assert compare("XYYX", "XY", 2, known) is None
    assert compare("X" * 25 + "Y" * 23, "X" * 16 + "Y" * 16, 16, False)
    assert compare("X" * 24 + "Y" * 24, "X" * 16 + "Y" * 16, 16, False) is None
    assert compare("X" * 64, "X" * 32, 16, False) is None


@pytest.mark.parametrize("compact", [False, True])
def test_packed_mla_handoff_compares_physical_pages_after_manager_blocks_split(compact):
    from aisim import _runtime

    def role(phase, name, kernel=128, recorded_kernel=True):
        # A CUTLASS MLA worker splits its 256-token manager blocks into 128-token pages.
        # A FlashAttention MLA worker can register the same BF16 layer in 256-token pages.
        logical_width = 256 * 576 * 2
        physical_width = kernel * 576 * 2
        spec = {
            "spec_type": "vllm.v1.kv_cache_interface.MLAAttentionSpec",
            "num_kv_heads": 1,
            "tokens_per_state": 1,
            "page_size_bytes": logical_width,
        }
        group = {
            **spec,
            "kind": "attention",
            "block_size_tokens": 256,
            "layer_names": [name],
            "layer_specs": {name: spec},
        }
        view = {
            "storage_id": "s0",
            "storage_offset_bytes": 0,
            "stride_bytes": [physical_width, physical_width, 1152, 2],
            "shape": [4 * 256 // kernel, 1, kernel, 576],
            "element_size_bytes": 2,
            "block_axis": 0,
            "kernel_block_size_tokens": kernel,
            "kernel_block_stride": 0,
        }
        rank = {
            "kind": "worker",
            "phase": phase,
            "runtime": {"version": "0.33.0"},
            "resolved_config": {
                "model_config": {"use_mla": True},
                "parallel_config": {"pipeline_parallel_size": 1},
                "kv_transfer_config": {
                    "kv_connector": "NixlConnector",
                    "kv_buffer_device": "cuda",
                    "kv_connector_extra_config": {"enforce_handshake_compat": False},
                },
            },
            "cache": {
                "kv_cache_layout": "BLHNC",
                "num_blocks": 4,
                "groups": [group],
                "layer_tensors": {name: [view]},
                "storages": [{"storage_id": "s0", "size_bytes": 4 * logical_width, "device": "cuda:0"}],
            },
        }
        if recorded_kernel:
            rank["cache"]["model_runner"] = {"kernel_block_sizes": [kernel]}
        evidence = {"artifacts": [{"evidence": rank}]}
        if compact:
            workers = json.loads(_runtime.nixl_worker_observations(json.dumps(evidence)))
            assert workers[0].get("packed_mla_members") == ({name: [0, physical_width]} if recorded_kernel else None)
            evidence = {"worker_observations": workers}
        return _runtime.GroupedPdObservation(phase, (json.dumps(evidence), None, "auto"))

    sender = role("prefill", "a")
    assert sender.requirement(role("decode", "a")) is None
    assert "packed MLA member pages" in sender.requirement(role("decode", "b"))
    assert "packed MLA member pages" in sender.requirement(role("decode", "a", kernel=256))
    assert "packed MLA member pages" in role("prefill", "a", kernel=256).requirement(role("decode", "a"))
    assert sender.requirement(role("decode", "b", recorded_kernel=False)) is None


def _with_transfer_markers(profile, *, version="0.31.0"):
    """The P/D markers of a hand-made profile on every grouped deployment, with the page as the transfer bytes."""
    profile = deepcopy(profile)
    for deployment in profile["deployments"]:
        deployment["backend_version"] = version
        for group in deployment["resources"].get("cache_groups", []):
            group.setdefault("prefix_cacheable", True)
            group["transfer_bytes_per_block"] = group["page_size_bytes"]
    return profile


def _pd_prediction(profile, root, *, bandwidth=None):
    """A prefill and a decode worker of tensor 2 on the profile's vLLM version, with a KV transfer at a bandwidth."""
    raw = _prediction(profile, root)
    engine = raw["engine"]
    engine["mode"] = "disaggregated"
    engine["backend_version"] = profile["deployments"][0]["backend_version"]
    worker = engine["workers"].pop("aggregated")
    engine["workers"] = {"prefill": deepcopy(worker), "decode": worker}
    if bandwidth is not None:
        engine["kv_transfer"] = {"bytes_per_token": "auto", "bandwidth_gb_per_second": bandwidth}
    return raw


@pytest.mark.parametrize(
    "warm,context,state,needs_prefill",
    [
        (True, 256, "mamba", True),
        (False, 256, "mamba", False),
        (True, 64, "mamba", False),
        (
            True,
            65,
            "mamba",
            False,
        ),  # Admission leaves one position and lookup excludes the last prompt token.
        (True, 66, "mamba", True),
        (True, 256, "ring", False),
        (True, 256, None, False),
    ],
)
def test_grouped_decode_destination_prefill_timing(grouped_case, tmp_path, warm, context, state, needs_prefill):
    from aisim import _runtime
    from aisim.runner import _materialize_engine_execution_spec

    profile, root = grouped_case
    if state is not None:
        profile = _with_state_group(profile)
    profile = _with_transfer_markers(_with_prefix_evidence(profile))
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        resources["runtime_memory"]["max_model_len"] = context
        if state == "ring":
            next(g for g in resources["cache_groups"] if g["kind"] == "state")["prefix_cacheable"] = False
    _write_timings(root, profile, version="0.31.0")
    limited = tmp_path / "decode-only"
    limited.mkdir()
    (limited / "h200_sxm.yaml").write_bytes((root / "h200_sxm.yaml").read_bytes())
    _write_timings(limited, profile, version="0.31.0", decode_only=True)
    raw = _pd_prediction(profile, root, bandwidth=100)
    raw["engine"]["context_length"] = context
    decode = raw["engine"]["workers"]["decode"]
    decode["kv_cache"]["prefix_caching"] = warm
    raw["traffic"]["source"].update(input_tokens=62, output_tokens=2)
    raw["traffic"]["load"]["concurrency"] = 1

    def materialize():
        spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
        return _materialize_engine_execution_spec(spec, trace_block_size=1, record_per_request=True)

    # Both phases measured on this destination can serve the same worker.
    wire = materialize()
    assert json.loads(_runtime.run_replay_json(json.dumps(wire)))["completed_requests"] == 2
    decode["timing"]["systems_paths"] = [str(limited)]
    if needs_prefill:
        # This trace does not even reach a hash boundary. The provider is
        # qualified at construction, including for callers of the native wire.
        message = "warm grouped decode.*prefill and decode timing on the destination.*no genuine measurements"
        with pytest.raises(ValueError, match=message):
            materialize()
        wire["spec"]["engine"]["decode"]["rank"]["timing_model"]["config"]["systems_paths"] = [str(limited)]
        with pytest.raises(RuntimeError, match=message):
            _runtime.run_replay_json(json.dumps(wire))

        from aisim.recommend import recommendation_to_sweeper
        from aisim.sweeper.forward_pass_estimator import (
            ForwardPassEstimatorResolutionError,
            ForwardPassEstimatorResolver,
        )
        from aisim.sweeper.sample import unroll_sample
        from aisim.sweeper.search_space import enumerate_branches
        from aisim_core.sdk import RustForwardPassPerfModel

        for worker in raw["engine"]["workers"].values():
            worker["parallelism"] = {"preset": "default"}
        raw["optimization"] = {"constraints": {"max_candidate_gpus": 4}}
        search = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        branch = enumerate_branches(search)[0]
        sample = unroll_sample(
            search_space=search.search_space,
            selection={
                "deployment_mode": "disagg",
                "backend": "vllm",
                "prefill_max_num_batched_tokens": 128,
                "prefill_max_num_seqs": 4,
                "decode_max_num_batched_tokens": 128,
                "decode_max_num_seqs": 4,
            },
            parallel_config=branch.parallel_configs[0],
        )
        sample["backend_version"] = "0.31.0"
        resolver = ForwardPassEstimatorResolver(search.search_space)
        cold = resolver.resolve_candidate({**sample, "decode_enable_prefix_caching": False})
        model = RustForwardPassPerfModel.best_available(cold["decode"].config)
        groups = wire["spec"]["engine"]["decode"]["rank"]["kv_cache_groups"]
        try:
            with pytest.raises(ValueError, match="positive layers/block/page/window"):
                model.validate_warm_decode_timing([dict(g, block_size_tokens=0) for g in groups])
        finally:
            model.close()
        with pytest.raises(ForwardPassEstimatorResolutionError, match=message):
            resolver.resolve_candidate(sample)

        # Standalone sweeps can omit both context overrides. Deployment then uses
        # the profile context, which can be shorter than its measured memory envelope.
        from aisim.sweeper.config import SmartSearchConfig

        standalone = search.model_dump(mode="json")
        space = standalone["search_space"]
        for field in (
            "context_length",
            "prefill_context_length",
            "decode_context_length",
        ):
            space.pop(field, None)
        space["fpm_profile"]["context_length"] = 64
        cfg = SmartSearchConfig.model_validate(standalone)
        candidate = {k: v for k, v in sample.items() if k not in ("context_length", "decode_context_length")}
        assert "decode" in ForwardPassEstimatorResolver(cfg.search_space).resolve_candidate(candidate)
    else:
        assert json.loads(_runtime.run_replay_json(json.dumps(materialize())))["completed_requests"] == 2


def _pd_search(profile, root):
    """The search of _pd_prediction: disaggregated workers without prefix caching."""
    return {
        "deployment_mode": ["disagg"],
        "backend": ["vllm"],
        "backend_version": profile["deployments"][0]["backend_version"],
        "model_name": profile["model"],
        "hardware_sku": "h200_sxm",
        "fpm_profile": profile,
        "systems_paths": [str(root)],
        "gpu_budget": 4,
        "prefill_max_num_batched_tokens": [128],
        "prefill_max_num_seqs": [4],
        "prefill_enable_prefix_caching": False,
        "decode_max_num_batched_tokens": [128],
        "decode_max_num_seqs": [4],
    }


@pytest.mark.parametrize("unrelated", ["topology", "hardware", "version"])
def test_mixed_profile_predict_preserves_selected_linear_prefix_cache(grouped_case, tmp_path, unrelated):
    profile, root = grouped_case
    profile = _mixed_profile(profile)
    if unrelated != "topology":
        profile["deployments"][1].update(tp=2, dp=1, moe_tp=2, moe_ep=1)
        profile["deployments"][1].update(
            {"system": "h100_sxm"} if unrelated == "hardware" else {"backend_version": "0.25.2"}
        )
    raw = _prediction(profile, root)
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"] = True
    CorePredictionConfig.model_validate(raw)
    path = tmp_path / "linear.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "linear-prediction"
    assert (
        cli.main(
            [
                "predict",
                "-c",
                str(path),
                "--output-dir",
                str(output),
                "--detail",
                "memory",
            ]
        )
        == 0
    )
    report = json.loads((output / "prediction.json").read_text())
    assert report["completed_requests"] == 2
    assert report["details"]["sections"]["memory"]["roles"]["aggregated"]["total_kv_size_tokens"] > 0


@pytest.mark.parametrize("preset", [False, True])
def test_mixed_profile_recommendation_preserves_pinned_linear_prefix_cache(grouped_case, tmp_path, monkeypatch, preset):
    from aisim.recommend import _run_recommendation, recommendation_to_sweeper
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    raw = _prediction(_mixed_profile(profile), root)
    worker = raw["engine"]["workers"]["aggregated"]
    worker["kv_cache"]["prefix_caching"] = True
    worker["parallelism"]["preset"] = False
    if preset:
        worker["parallelism"] = {"preset": [{**worker["parallelism"], "replicas": 1, "pipeline": 1}]}
        worker["parallelism"]["preset"][0].pop("preset")
    raw["optimization"] = {"constraints": {"max_candidate_gpus": 2}}
    raw["optimizer"] = {"algorithm": "random", "max_trials": 1, "parallelism": 1}
    smart = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    branches = enumerate_branches(smart)
    assert len(branches) == 1
    assert {candidate.shape.tp for candidate in branches[0].parallel_configs} == {2}
    monkeypatch.setattr("aisim.recommend.run_recommendation", _run_recommendation)
    path = tmp_path / "linear-recommend.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "linear-recommendation"
    assert cli.main(["recommend", "-c", str(path), "--output-dir", str(output)]) == 0
    with pytest.warns(AisPerfModelDeprecationWarning):
        exported = CorePredictionConfig.from_yaml(output / "recommendations/0001.yaml")
    assert exported.engine.workers.aggregated.parallelism.tensor == 2
    assert exported.engine.workers.aggregated.kv_cache.prefix_caching is True


def _mixed_search(profile, root):
    return {
        "deployment_mode": ["agg"],
        "backend": ["vllm"],
        "backend_version": "0.25.1",
        "model_name": profile["model"],
        "hardware_sku": "h200_sxm",
        "fpm_profile": _mixed_profile(profile),
        "systems_paths": [str(root)],
        "gpu_budget": 2,
        "agg_max_num_batched_tokens": [128],
        "agg_max_num_seqs": [4],
        "agg_enable_prefix_caching": True,
    }


@pytest.mark.parametrize(
    "filter_by",
    ["hardware", "version", "budget", "pin", "mode_pin", "choices", "log_range"],
)
def test_mixed_search_ignores_unreachable_grouped_deployments(grouped_case, filter_by):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    raw = _mixed_search(profile, root)
    grouped = raw["fpm_profile"]["deployments"][1]
    if filter_by == "hardware":
        grouped["system"] = "h100_sxm"
    elif filter_by == "version":
        grouped["backend_version"] = "0.25.2"
        raw["backend_version"] = {"vllm": " 0.25.1 "}
    elif filter_by == "budget":
        grouped.update(tp=4, dp=1, moe_tp=1, moe_ep=4)
    elif filter_by in {"pin", "mode_pin"}:
        pinned = [{"tp": 2, "moe_tp": 2}]
        raw["parallel_configs" if filter_by == "pin" else "parallel_configs_by_mode"] = (
            pinned if filter_by == "pin" else {"agg": pinned}
        )
    elif filter_by == "choices":
        raw["parallel_independent_by_mode"] = {"agg": {"tp": [2]}}
    else:
        raw["parallel_independent_by_mode"] = {"agg": {"tp": None}}
        raw["parallel_independent_log_ranges_by_mode"] = {"agg": {"tp": [2, 4]}}
    config = SmartSearchConfig(
        search_space=raw,
        workload=Workload(isl=1152, osl=4, concurrency=2, request_count=2),
    )
    branches = enumerate_branches(config)
    assert len(branches) == 1
    assert {candidate.shape.tp for candidate in branches[0].parallel_configs} == {2}


@pytest.mark.parametrize("placement", ["aggregated", "disaggregated", "heterogeneous"])
def test_mixed_recommendation_linear_fixed_capacity_and_disaggregation(grouped_case, placement):
    from aisim.recommend import recommendation_to_sweeper
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    raw = _prediction(_mixed_profile(profile), root)
    # Unselected deployments must not reach resource-envelope validation either.
    raw["engine"]["fpm_profile"]["deployments"][1]["resources"]["max_num_tokens"] = 64
    worker = raw["engine"]["workers"]["aggregated"]
    worker["kv_cache"].update(prefix_caching=True, capacity={"type": "fixed", "blocks": 64})
    disaggregated = placement != "aggregated"
    if disaggregated:
        raw["engine"]["mode"] = "disaggregated"
        raw["engine"]["workers"] = {
            "prefill": deepcopy(worker),
            "decode": deepcopy(worker),
        }
    if placement == "heterogeneous":
        linear = deepcopy(raw["engine"]["fpm_profile"]["deployments"][0])
        linear["system"] = "h100_sxm"
        raw["engine"]["fpm_profile"]["deployments"].append(linear)
        raw["engine"]["workers"]["decode"]["hardware"] = "h100_sxm"
        (root / "h100_sxm.yaml").write_bytes((root / "h200_sxm.yaml").read_bytes())
    CorePredictionConfig.model_validate(raw)
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"]["preset"] = False
        worker["parallelism"]["replicas"] = 1
    if placement == "heterogeneous":
        parallel = raw["engine"]["workers"]["prefill"]["parallelism"]
        parallel.pop("preset")
        raw["engine"]["workers"]["prefill"]["parallelism"] = {"preset": [{**parallel, "pipeline": 1}]}
    raw["optimization"] = {"constraints": {"max_candidate_gpus": 4 if disaggregated else 2}}
    branches = enumerate_branches(recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw)))
    assert len(branches) == 1
    assert len(branches[0].parallel_configs) == 1
    candidate = branches[0].parallel_configs[0]
    assert (candidate.prefill.shape.tp if disaggregated else candidate.shape.tp) == 2


def test_mixed_search_keeps_both_layouts_when_grouped_settings_are_supported(
    grouped_case,
):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    raw = _mixed_search(profile, root)
    raw["agg_enable_prefix_caching"] = False
    config = SmartSearchConfig(
        search_space=raw,
        workload=Workload(isl=1152, osl=4, concurrency=2, request_count=2),
    )
    assert {candidate.shape.tp for candidate in enumerate_branches(config)[0].parallel_configs} == {1, 2}


@pytest.mark.parametrize(
    "update,error",
    [
        ({}, "prefix_caching=false"),
        ({"agg_enable_prefix_caching": False, "agg_native_host_offload": {"num_host_blocks": 64}}, "only HBM"),
        ({"agg_enable_prefix_caching": False, "agg_num_gpu_blocks": 64}, "not scalar capacity"),
        ({"agg_enable_prefix_caching": False, "agg_kv_bytes_per_token": 1}, "not scalar capacity"),
        (
            {
                "agg_enable_prefix_caching": False,
                "speculation": {"kind": "ngram", "num_speculative_tokens": 1, "acceptance_rates": [0.5]},
            },
            "grouped FPM cache requires vLLM without speculative decoding",
        ),
        # The fixture's vLLM 0.25.1 is no P/D version. A prefill or decode rank with prefix caching on gets that text
        # first, as with prefix caching off below, and not the remedy of turning prefix caching off.
        ({"deployment_mode": ["disagg"], "gpu_budget": 4}, _PD_VERSION),
        (
            {
                "deployment_mode": ["disagg"],
                "gpu_budget": 4,
                "prefill_enable_prefix_caching": False,
                "decode_native_host_offload": {"num_host_blocks": 64},
            },
            "only HBM",
        ),
        (
            {
                "deployment_mode": ["disagg"],
                "gpu_budget": 4,
                "prefill_enable_prefix_caching": False,
                "decode_num_gpu_blocks": 64,
            },
            "not scalar capacity",
        ),
        ({"deployment_mode": ["disagg"], "gpu_budget": 4, "prefill_enable_prefix_caching": False}, _PD_VERSION),
    ],
)
def test_mixed_search_rejects_reachable_grouped_unsupported_settings(grouped_case, update, error):
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    raw = _mixed_search(profile, root)
    raw.update(update)
    with pytest.raises(ValidationError, match=error):
        SearchSpace.model_validate(raw)


def test_public_recommendation_rejects_reachable_grouped_before_estimating(grouped_case, tmp_path, monkeypatch, capsys):
    from aisim.recommend import _run_recommendation
    from aisim_core.sdk import RustForwardPassPerfModel

    def no_estimator(*_args, **_kwargs):
        pytest.fail("unsupported grouped recommendation reached estimator construction")

    profile, root = grouped_case
    raw = _prediction(_mixed_profile(profile), root)
    raw["engine"]["workers"]["aggregated"]["parallelism"] = {"preset": "default"}
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"] = True
    raw["optimization"] = {"constraints": {"max_candidate_gpus": 2}}
    raw["optimizer"] = {"algorithm": "random", "max_trials": 1, "parallelism": 1}
    CoreRecommendationConfig.model_validate(raw)
    monkeypatch.setattr("aisim.recommend.run_recommendation", _run_recommendation)
    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", no_estimator)
    path = tmp_path / "unsupported-recommend.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "recommend",
                "-c",
                str(path),
                "--output-dir",
                str(tmp_path / "unsupported"),
            ]
        )
    assert error.value.code == 2
    output = capsys.readouterr()
    assert "grouped FPM cache requires agg_enable_prefix_caching=false" in output.out + output.err


@pytest.mark.parametrize("dep", [False, True])
@pytest.mark.parametrize("layout", ["mixed", "window_only", "full_only"])
def test_public_predict_uses_group_bytes_with_tp_and_dep(grouped_case, tmp_path, dep, layout):
    profile, root = grouped_case
    if layout != "mixed":
        for deployment in profile["deployments"]:
            groups = deployment["resources"]["cache_groups"]
            deployment["resources"]["cache_groups"] = groups[:1] if layout == "full_only" else groups[1:]
    raw = _prediction(profile, root, dep=dep)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    diagnostics = {}
    lowered = materialize_aic_num_gpu_blocks(spec.backend_deployment.agg_engine_args, memory_diagnostics=diagnostics)
    assert "num_gpu_blocks" not in lowered
    assert lowered["kv_cache_capacity_bytes"] == 3486  # floor(4096 * .9 - 200)
    assert lowered["kv_cache_groups"] == diagnostics["cache_groups"]
    assert diagnostics["total_kv_size_tokens"] is None
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "prediction"
    assert (
        cli.main(
            [
                "predict",
                "-c",
                str(path),
                "--output-dir",
                str(output),
                "--detail",
                "memory",
                "--capture-per-request",
            ]
        )
        == 0
    )
    report = json.loads((output / "prediction.json").read_text())
    assert report["completed_requests"] == 2
    assert all(row["output_length"] == 4 for row in report["per_request"])
    assert report["fpm_query_coverage"]["status"] == "covered"
    memory = report["details"]["sections"]["memory"]["roles"]["aggregated"]
    assert memory["total_kv_size_bytes"] == 3486
    assert memory["total_kv_size_tokens"] is None
    assert "estimated_num_gpu_blocks" not in memory


@pytest.mark.parametrize("dep", [False, True])
def test_public_predict_runs_with_a_state_group(grouped_case, tmp_path, dep):
    profile, root = grouped_case
    profile = _with_state_group(profile)
    for deployment in profile["deployments"]:
        deployment["resources"]["comm_overhead_bytes"] = 48
    raw = _prediction(profile, root, dep=dep)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    diagnostics = {}
    lowered = materialize_aic_num_gpu_blocks(spec.backend_deployment.agg_engine_args, memory_diagnostics=diagnostics)
    # The state group reaches the engine configuration with its block count. No other group has the key.
    assert lowered["kv_cache_groups"] == diagnostics["cache_groups"]
    groups = {group["name"]: group for group in lowered["kv_cache_groups"]}
    assert groups["state"] == {**_STATE_GROUP, "sliding_window": None}
    assert all("blocks_per_request" not in group for name, group in groups.items() if name != "state")
    assert lowered["kv_cache_capacity_bytes"] == 3488
    # 2048 full-history + 784 sliding-window (cdiv(511 + 256, 16) + 1 = 49 pages of 16 bytes) + 528 convolution
    # (cdiv(3 + 256, 4) + 1 = 66 pages of 8 bytes) + 128 state bytes (2 blocks of 64). Each window term counts vLLM's
    # startup count with two batches of 128 tokens in flight.
    assert diagnostics["request_peak_cache_bytes"] == 3488
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "prediction"
    arguments = [
        "predict",
        "-c",
        str(path),
        "--output-dir",
        str(output),
        "--detail",
        "memory",
        "--capture-per-request",
    ]
    assert cli.main(arguments) == 0
    report = json.loads((output / "prediction.json").read_text())
    assert report["completed_requests"] == 2
    assert all(row["output_length"] == 4 for row in report["per_request"])
    assert report["fpm_query_coverage"]["status"] == "covered"
    memory = report["details"]["sections"]["memory"]["roles"]["aggregated"]
    assert memory["total_kv_size_bytes"] == 3488
    assert memory["total_kv_size_tokens"] is None


@pytest.mark.parametrize(
    "architecture, wrapper",
    [
        ("KimiK31ForConditionalGeneration", "KimiK31ForConditionalGeneration"),
        ("KimiLinearForCausalLM", "KimiK31ForConditionalGeneration"),
        ("KimiLinearForCausalLM", "UnregisteredWrapper"),
    ],
)
@pytest.mark.parametrize("has_state", [False, True], ids=["attention-only", "with-state"])
@pytest.mark.parametrize("dep", [False, True], ids=["tp", "attention-dp"])
def test_kimi_fpm_alias_native_replay_requires_state_group(grouped_case, architecture, wrapper, has_state, dep):
    from aisim import _runtime
    from aisim.runner import _materialize_engine_execution_spec

    profile, root = grouped_case
    profile = deepcopy(profile)
    profile["architecture"] = architecture
    # Both spellings are legitimate collector identities: a decoder without
    # its own architecture inherits the multimodal wrapper's declaration.
    decoder = {"num_hidden_layers": 93}
    if architecture != "KimiK31ForConditionalGeneration":
        decoder["architectures"] = [architecture]
    (Path(profile["model"]) / "config.json").write_text(
        json.dumps(
            {
                "architectures": [wrapper],
                "text_config": decoder,
            }
        )
    )
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        resources["cache_groups"] = [group for group in resources["cache_groups"] if group["kind"] == "attention"]
        if has_state:
            resources["cache_groups"].append(dict(_STATE_GROUP))
        resources["provenance"] = (
            "Synthetic attention/state pages for Kimi alias guard coverage; no physical qualification."
        )

    public = CorePredictionConfig.model_validate(_prediction(profile, root, dep=dep))
    reloaded = CorePredictionConfig.model_validate_json(public.model_dump_json())
    spec = prediction_to_replay_spec(reloaded)
    execution = _materialize_engine_execution_spec(spec, trace_block_size=64, record_per_request=True)
    rank = execution["spec"]["engine"]["rank"]
    config = rank["timing_model"]["config"]
    assert config["fpm_profile"]["architecture"] == architecture
    assert config["estimator_config"]["fpm_interpolation"]["method"] == "direct"
    assert rank.get("state_cache") is None
    assert any(group["kind"] == "state" for group in rank["kv_cache_groups"]) is has_state

    # Execute the serialized wire in Rust: direct FPM has no KDA op graph,
    # so architecture validation must still prevent attention-only admission.
    wire = json.dumps(execution)
    if not has_state:
        with pytest.raises(RuntimeError, match="requires explicit state_cache geometry"):
            _runtime.run_replay_json(wire)
        return

    report = json.loads(_runtime.run_replay_json(wire))
    assert report["completed_requests"] == 2
    assert len(report["per_request"]) == 2
    assert all(row["output_length"] == 4 for row in report["per_request"])
    assert report["fpm_query_coverage"]["status"] == "covered"


def test_public_predict_does_not_clamp_logical_context_to_window(grouped_case, tmp_path):
    profile, root = grouped_case
    # Window-only allocation is bounded, but the first decode after the
    # prefill-emitted token must read all 1152 prompt KV tokens. A table ending
    # at 512 must fail, not shrink the logical context or physical byte budget.
    for deployment in profile["deployments"]:
        deployment["resources"]["cache_groups"] = deployment["resources"]["cache_groups"][1:]
    _write_timings(root, profile, decode_ceiling=512)
    raw = _prediction(profile, root)
    raw["traffic"]["load"]["concurrency"] = 1
    raw["traffic"]["stop"]["requests"] = 1
    path = tmp_path / "uncovered.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "uncovered"
    assert cli.main(["predict", "-c", str(path), "--output-dir", str(output)]) != 0
    coverage = json.loads((output / "fpm-coverage.json").read_text())
    gaps = coverage["roles"][0]["coverage"]["gaps"]
    assert any(gap["coordinates"]["total_kv_read_tokens"] == 1152 for gap in gaps)


@reads_saved_config
@pytest.mark.parametrize("relative_load", [False, True])
@pytest.mark.parametrize("observed_memory", [False, True])
def test_grouped_recommendation_exports_a_runnable_prediction(
    grouped_case, tmp_path, monkeypatch, relative_load, observed_memory
):
    from aisim.recommend import _run_recommendation

    monkeypatch.setattr("aisim.recommend.run_recommendation", _run_recommendation)
    profile, root = grouped_case
    if observed_memory:
        for deployment in profile["deployments"]:
            resources = deployment["resources"]
            for name in (
                "weights_bytes",
                "activations_bytes",
                "runtime_overhead_bytes",
                "comm_overhead_bytes",
            ):
                resources.pop(name)
            resources["max_batch_size"] = 4
            resources["runtime_memory"] = {
                "kv_cache_bytes": 3486,
                "max_model_len": 2048,
                "gpu_memory_utilization": 0.9,
                "provenance": "Synthetic initialized cache pool; no GPU qualification.",
            }
    raw = _prediction(profile, root)
    raw["engine"]["workers"]["aggregated"]["parallelism"] = {"preset": "default"}
    raw["optimization"] = {"constraints": {"max_candidate_gpus": 2}}
    raw["optimizer"] = {"algorithm": "random", "max_trials": 2, "parallelism": 1}
    if relative_load:
        raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 1.0}
    CoreRecommendationConfig.model_validate(raw)
    path = tmp_path / "recommend.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "recommendation"
    assert cli.main(["recommend", "-c", str(path), "--output-dir", str(output)]) == 0
    exported_path = output / "recommendations/0001.yaml"
    exported = CorePredictionConfig.from_yaml(exported_path)
    assert exported.engine.fpm_profile.deployments[0].resources.cache_layout == "grouped"
    assert exported.engine.workers.aggregated.kv_cache.prefix_caching is False
    assert (
        cli.main(
            [
                "predict",
                "-c",
                str(exported_path),
                "--output-dir",
                str(tmp_path / "exported-prediction"),
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("kv_cache_capacity_bytes", 9999, "byte capacity conflicts"),
        ("kv_cache_groups", None, "cache groups conflict"),
        ("tensor_parallel_size", 4, "tensor_parallel_size|topology"),
        ("dp_size", 2, "dp_size|topology"),
    ],
)
def test_native_grouped_rematerialization_checks_identity_and_budget(grouped_case, field, value, error):
    from aisim import _runtime
    from aisim.runner import EngineReplayRunnerFactory

    profile, root = grouped_case
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(_prediction(profile, root)))

    class ChangedNativeInput:
        def run_replay_json(self, serialized):
            payload = json.loads(serialized)
            engine = payload.get("spec", payload)["engine"]
            if field in {"tensor_parallel_size", "dp_size"}:
                engine[field] = value
            elif field == "kv_cache_groups":
                # Wrong but internally valid physical page geometry must not
                # replace the canonical profile after Python materialization.
                engine["rank"][field][0]["page_size_bytes"] += 1
            else:
                engine["rank"][field] = value
            return _runtime.run_replay_json(json.dumps(payload))

    with pytest.raises(RuntimeError, match=error):
        EngineReplayRunnerFactory(runtime=ChangedNativeInput()).create(0).run(spec)


@pytest.mark.parametrize(
    "field,timing_field,value",
    [("kv_cache_dtype", "kvcache_quant_mode", "int8"), ("attention_backend", "attention_backend", "fa3")],
)
def test_native_grouped_pd_checks_resolved_nixl_identity(grouped_case, field, timing_field, value):
    from aisim import _runtime
    from aisim.runner import EngineReplayRunnerFactory

    profile, root = grouped_case
    shared = _with_transfer_markers(profile, version="0.32.0")["deployments"][0]
    profile["deployments"] = [{**shared, "attention_backend": "flashinfer"}]
    _write_timings(root, profile, version="0.32.0")
    config = CorePredictionConfig.model_validate(_pd_prediction(profile, root))
    spec = prediction_to_replay_spec(config)

    class ChangedDecodeProfile:
        def run_replay_json(self, serialized):
            # The persisted native input identifies a different decode deployment with its own matching timing rows.
            payload = json.loads(serialized)
            engine = payload["spec"]["engine"]
            decode_timing = engine["decode"]["rank"]["timing_model"]["config"]
            decode_timing[timing_field] = value
            measured = decode_timing["fpm_profile"]
            deployment = measured["deployments"][0]
            measured["deployments"] = [
                {**deployment, "worker_type": "prefill"},
                {**deployment, "worker_type": "decode", field: value},
            ]
            engine["prefill"]["rank"]["timing_model"]["config"]["fpm_profile"] = measured
            _write_timings(root, measured, version="0.32.0")
            return _runtime.run_replay_json(json.dumps(payload))

    with pytest.raises(RuntimeError, match=f"require matching {field}"):
        EngineReplayRunnerFactory(runtime=ChangedDecodeProfile()).create(0).run(spec)


@pytest.mark.parametrize(
    "field,error",
    [
        ("model", "require matching model"),
        ("backend_version", "vllm_version .* must match timing backend_version"),
        ("runtime_framework_version", "runtime_memory.runtime_framework_version .* to equal the deployment's"),
        ("model_dtype", "require matching model_dtype"),
    ],
)
def test_native_grouped_pd_binds_timing_model_and_version_to_the_handoff(grouped_case, field, error):
    from aisim import _runtime
    from aisim.runner import EngineReplayRunnerFactory

    profile, root = grouped_case
    if field in {"runtime_framework_version", "model_dtype"}:
        profile = _with_prefix_evidence(_with_state_group(profile), version="0.32.0")
    if field == "model_dtype":
        for deployment in profile["deployments"]:
            deployment["fmha_quant_mode"] = deployment["kv_cache_dtype"] = "fp8"
            deployment["resources"]["runtime_memory"]["model_dtype"] = "torch.bfloat16"
    profile = _with_transfer_markers(profile, version="0.32.0")
    profile["deployments"] = [profile["deployments"][0]]
    _write_timings(root, profile, version="0.32.0")
    raw = _pd_prediction(profile, root)
    if field in {"runtime_framework_version", "model_dtype"}:
        raw["engine"]["context_length"] = 1024
        raw["traffic"]["source"]["input_tokens"] = 256
    config = CorePredictionConfig.model_validate(raw)
    spec = prediction_to_replay_spec(config)

    class OtherDecodeTiming:
        def run_replay_json(self, serialized):
            payload = json.loads(serialized)
            timing = payload["spec"]["engine"]["decode"]["rank"]["timing_model"]["config"]
            measured = timing["fpm_profile"]
            version = "0.32.0"
            systems = root
            if field == "model":
                original = Path(measured["model"])
                other = original.with_name("other-checkpoint")
                other.mkdir()
                (other / "config.json").write_bytes((original / "config.json").read_bytes())
                timing["model"] = measured["model"] = str(other)
                timing["fpm_checkpoint_source"] = str(other)
                systems = root.with_name("decode-systems")
                systems.mkdir()
                (systems / "h200_sxm.yaml").write_bytes((root / "h200_sxm.yaml").read_bytes())
                timing["systems_paths"] = [str(systems)]
            elif field == "backend_version":
                version = "0.33.0"
                timing["backend_version"] = measured["deployments"][0]["backend_version"] = version
            else:
                measured["deployments"][0]["resources"]["runtime_memory"][field] = (
                    "torch.float16" if field == "model_dtype" else "0.33.0"
                )
            _write_timings(systems, measured, version=version)
            return _runtime.run_replay_json(json.dumps(payload))

    with pytest.raises(RuntimeError, match=error):
        EngineReplayRunnerFactory(runtime=OtherDecodeTiming()).create(0).run(spec)


def test_grouped_capacity_preserves_graph_reservation_and_rejects_fixed_blocks(grouped_case):
    profile, root = grouped_case
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(_prediction(profile, root)))
    args = deepcopy(spec.backend_deployment.agg_engine_args)
    args["cuda_graph_reserved_bytes"] = 1000
    args["timing_model"]["config"]["cuda_graph_reserved_bytes"] = 1000
    budget = materialize_aic_num_gpu_blocks(args)
    assert budget["kv_cache_capacity_bytes"] == 2486
    args["num_gpu_blocks"] = 1
    with pytest.raises(ValueError, match="fixed num_gpu_blocks"):
        materialize_aic_num_gpu_blocks(args)


def test_grouped_topology_admission_uses_each_rank_byte_budget_before_collection(grouped_case, monkeypatch):
    from aisim_core.sdk import RustForwardPassPerfModel

    profile, root = grouped_case
    # DEP has an explicitly larger rank-local weight reservation. It leaves
    # 1086 bytes, insufficient for even the 2048-byte full-history group.
    profile["deployments"][1]["resources"]["weights_bytes"] = 2500

    def no_timing(*_args, **_kwargs):
        pytest.fail("candidate fit constructed a timing estimator before collection")

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", no_timing)
    candidates = parallel_configs_for(
        profile["model"],
        "h200_sxm",
        backend="vllm",
        backend_version="0.25.1",
        deployment_mode="agg",
        gpu_budget=2,
        max_num_tokens=128,
        max_batch_size=4,
        fpm_profile=profile,
        systems_paths=[str(root)],
    )
    assert [candidate.shape.strategy for candidate in candidates] == ["tp"]


def test_grouped_kv_load_uses_bytes_without_inventing_token_capacity(grouped_case):
    profile, root = grouped_case
    candidates = parallel_configs_for(
        profile["model"],
        "h200_sxm",
        backend="vllm",
        backend_version="0.25.1",
        deployment_mode="agg",
        gpu_budget=2,
        max_num_tokens=128,
        max_batch_size=4,
        fpm_profile=profile,
        systems_paths=[str(root)],
    )
    assert len(candidates) == 2
    for candidate in candidates:
        sample = {
            "model_name": profile["model"],
            "hardware_sku": "h200_sxm",
            "backend": "vllm",
            "fpm_profile": profile,
            "systems_paths": [str(root)],
            "agg_block_size": 64,
            "agg_max_num_batched_tokens": 128,
            "agg_max_num_seqs": 4,
            "agg_gpu_memory_utilization": 0.9,
        }
        result = resolve_kv_load(
            sample,
            workload=Workload(isl=1152, osl=4, kv_load_ratio=1.0, request_count=2),
            parallel_config=candidate,
            ratio=1.0,
            backend_version="0.25.1",
        )
        # 1216 full-history + 528 sliding-window + 16 convolution bytes.
        assert result.role_request_cache_bytes == {"agg": 1760}
        assert result.role_capacity_bytes == {"agg": 3486 * candidate.shape.dp}
        assert result.concurrency_capacity == candidate.shape.dp
        assert result.role_capacity_tokens == {}


def test_grouped_kv_load_sizes_each_pd_role_by_its_bytes(grouped_case):
    profile, root = grouped_case
    profile = _with_transfer_markers(profile)
    search = {
        "backend": "vllm",
        "backend_version": "0.31.0",
        "deployment_mode": "disagg",
        "prefill_enable_prefix_caching": False,
        "gpu_budget": 4,
        "max_num_tokens": 128,
        "max_batch_size": 4,
        "fpm_profile": profile,
        "systems_paths": [str(root)],
    }
    candidates = parallel_configs_for(profile["model"], "h200_sxm", **search)
    # The shared deployments pair only with their own shape.
    assert {(candidate.prefill.shape.tp, candidate.decode.shape.tp) for candidate in candidates} == {(2, 2), (1, 1)}
    sample = {
        "model_name": profile["model"],
        "hardware_sku": "h200_sxm",
        "backend": "vllm",
        "fpm_profile": profile,
        "systems_paths": [str(root)],
        **{
            f"{role}_{name}": value
            for role in ("prefill", "decode")
            for name, value in (
                ("block_size", 64),
                ("max_num_batched_tokens", 128),
                ("max_num_seqs", 4),
                ("gpu_memory_utilization", 0.9),
            )
        },
    }
    workload = Workload(isl=1152, osl=4, kv_load_ratio=1.0, request_count=2)
    for candidate in candidates:
        result = resolve_kv_load(
            sample, workload=workload, parallel_config=candidate, ratio=1.0, backend_version="0.31.0"
        )
        # Prefill holds the 1,152 input tokens. Decode has two more tokens on average.
        # Prefill's 128-token chunk holds up to 41 window pages of 16 bytes and 34 convolution pages of 8.
        # Decode holds 19 full pages, 33 window pages and two convolution pages for its one-token step.
        assert result.role_request_cache_bytes == {"prefill": 1152 + 41 * 16 + 34 * 8, "decode": 1760}
        assert result.role_capacity_bytes == {
            "prefill": 3486 * candidate.prefill.shape.dp,
            "decode": 3486 * candidate.decode.shape.dp,
        }
        assert result.concurrency_capacity == candidate.decode.shape.dp
        assert result.role_capacity_tokens == {}
    # A P/D role refuses its own fixed blocks, and the topology budget refuses speculation.
    with pytest.raises(ValueError, match="^grouped FPM cache requires replay without fixed scalar blocks$"):
        resolve_kv_load(
            {**sample, "decode_num_gpu_blocks": 64},
            workload=workload,
            parallel_config=candidates[0],
            ratio=1.0,
            backend_version="0.31.0",
        )
    with pytest.raises(ValueError, match="^grouped FPM cache requires replay without speculation$"):
        parallel_configs_for(profile["model"], "h200_sxm", nextn=1, **search)


def test_grouped_kv_load_sizes_each_pd_role_with_its_own_context_length(grouped_case, monkeypatch):
    profile, root = grouped_case
    profile = _with_transfer_markers(profile)
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        for name in ("weights_bytes", "activations_bytes", "runtime_overhead_bytes", "comm_overhead_bytes"):
            resources.pop(name)
        next(group for group in resources["cache_groups"] if group["name"] == "window")["sliding_window"] = 128
        resources["max_batch_size"] = 4
        resources["runtime_memory"] = {
            "kv_cache_bytes": 3486,
            "max_model_len": 1024,
            "gpu_memory_utilization": 0.9,
            "provenance": "Synthetic initialized cache pool; no GPU qualification.",
        }
    role_context = {"prefill": 257, "decode": 512}
    candidates = parallel_configs_for(
        profile["model"],
        "h200_sxm",
        backend="vllm",
        backend_version="0.31.0",
        deployment_mode="disagg",
        prefill_enable_prefix_caching=False,
        gpu_budget=4,
        max_num_tokens=128,
        max_batch_size=4,
        fpm_profile=profile,
        systems_paths=[str(root)],
        max_seq_len=2048,
        role_max_seq_len=role_context,
    )
    # The global context is above the probe's max_model_len, and each role sets its own context within it, as a
    # role deployment reads it. The two roles differ, so one role's context cannot size both.
    sample = {
        "model_name": profile["model"],
        "hardware_sku": "h200_sxm",
        "backend": "vllm",
        "fpm_profile": profile,
        "systems_paths": [str(root)],
        "context_length": 2048,
        **{
            f"{role}_{name}": value
            for role in ("prefill", "decode")
            for name, value in (
                ("block_size", 64),
                ("max_num_batched_tokens", 128),
                ("max_num_seqs", 4),
                ("gpu_memory_utilization", 0.9),
                ("context_length", role_context[role]),
            )
        },
    }
    from aisim.sweeper import kv_load

    sized = {}
    estimate = kv_load.estimate_grouped_cache_budget

    def record(*args, **kwargs):
        sized[kwargs["worker_type"]] = (kwargs["context_length"], kwargs["request_occupancy_tokens"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(kv_load, "estimate_grouped_cache_budget", record)
    result = resolve_kv_load(
        sample,
        workload=Workload(isl=256, osl=128, kv_load_ratio=1.0, request_count=2),
        parallel_config=candidates[0],
        ratio=1.0,
        backend_version="0.31.0",
    )
    assert sized == {"prefill": (257, 256), "decode": (512, 320)}
    # A 128-token window with 16-token pages takes 16 pages for a 128-token prefill chunk
    # at 256 tokens, and 9 pages for decode's one-token step at 320 tokens.
    assert result.role_request_cache_bytes == {"prefill": 4 * 64 + 16 * 16 + 34 * 8, "decode": 5 * 64 + 9 * 16 + 2 * 8}


@pytest.mark.parametrize(
    "shared,prefill,decode,valid",
    [(4096, 1024, 2048, True), (4096, None, 2048, False), (4096, 1024, None, False), (1024, 2049, 1024, False)],
)
def test_grouped_pd_checks_each_active_context_against_the_profile(grouped_case, shared, prefill, decode, valid):
    profile, root = grouped_case
    profile = _with_transfer_markers(profile)
    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = shared
    raw["traffic"]["source"]["input_tokens"] = 256
    contexts = {"prefill": prefill, "decode": decode}
    for role, value in contexts.items():
        if value is not None:
            raw["engine"]["workers"][role]["context_length"] = value

    def candidates():
        return parallel_configs_for(
            profile["model"],
            "h200_sxm",
            backend="vllm",
            backend_version="0.31.0",
            deployment_mode="disagg",
            prefill_enable_prefix_caching=False,
            gpu_budget=4,
            max_num_tokens=128,
            max_batch_size=4,
            fpm_profile=profile,
            systems_paths=[str(root)],
            max_seq_len=shared,
            role_max_seq_len=contexts,
        )

    if valid:
        deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment
        assert deployment.prefill_engine_args["max_model_len"] == prefill
        assert deployment.decode_engine_args["max_model_len"] == decode
        assert candidates()
    else:
        with pytest.raises(ValueError, match="FPM profile context_length"):
            CorePredictionConfig.model_validate(raw)
        with pytest.raises(ValueError, match="FPM profile context_length"):
            candidates()


def test_grouped_state_group_adds_fixed_bytes_per_request(grouped_case):
    profile, root = grouped_case
    profile = _with_state_group(profile)
    # The peak bound at the 2,048-token context is 3,488 bytes: 2,048 full-history, 784 sliding-window and 528
    # convolution bytes with two batches of 128 tokens in flight, and 128 state bytes. Two bytes less communication
    # overhead give a pool of floor(4096 * 0.9 - 198) = 3,488 bytes, equal to the peak, which the gate admits.
    for deployment in profile["deployments"]:
        deployment["resources"]["comm_overhead_bytes"] = 48
    candidates = parallel_configs_for(
        profile["model"],
        "h200_sxm",
        backend="vllm",
        backend_version="0.25.1",
        deployment_mode="agg",
        gpu_budget=2,
        max_num_tokens=128,
        max_batch_size=4,
        fpm_profile=profile,
        systems_paths=[str(root)],
    )
    assert len(candidates) == 2
    for candidate in candidates:
        sample = {
            "model_name": profile["model"],
            "hardware_sku": "h200_sxm",
            "backend": "vllm",
            "fpm_profile": profile,
            "systems_paths": [str(root)],
            "agg_block_size": 64,
            "agg_max_num_batched_tokens": 128,
            "agg_max_num_seqs": 4,
            "agg_gpu_memory_utilization": 0.9,
        }
        result = resolve_kv_load(
            sample,
            workload=Workload(isl=1152, osl=4, kv_load_ratio=1.0, request_count=2),
            parallel_config=candidate,
            ratio=1.0,
            backend_version="0.25.1",
        )
        # The 1760 bytes of the other groups plus 2 state blocks of 64 bytes. The capacity does not change.
        assert result.role_request_cache_bytes == {"agg": 1888}
        assert result.role_capacity_bytes == {"agg": 3488 * candidate.shape.dp}
        assert result.concurrency_capacity == candidate.shape.dp
        assert result.role_capacity_tokens == {}


@pytest.mark.parametrize(
    "update,error",
    [
        ({"prefix_caching": True}, "prefix_caching=false"),
        ({"capacity": {"type": "fixed", "blocks": 1024}}, "byte budget"),
        ({"bytes_per_token": 8}, "byte budget"),
        ({"host_offload": {"num_host_blocks": 64}}, "only HBM"),
    ],
)
def test_grouped_incompatible_cache_settings_fail_before_replay(grouped_case, update, error):
    profile, root = grouped_case
    raw = _prediction(profile, root)
    raw["engine"]["workers"]["aggregated"]["kv_cache"].update(update)
    with pytest.raises(ValidationError, match=error):
        CorePredictionConfig.model_validate(raw)


@pytest.mark.parametrize(
    "changes",
    [
        {"nextn": 1, "nextn_accepted": 1.0},
        {
            "speculation": {
                "kind": "ngram",
                "num_speculative_tokens": 1,
                "acceptance_rates": [0.5],
            }
        },
    ],
)
def test_grouped_unsupported_execution_modes_fail_before_replay(grouped_case, changes):
    profile, root = grouped_case
    raw = _prediction(profile, root)
    raw["engine"].update(changes)
    with pytest.raises(ValidationError, match="grouped FPM cache supports only vLLM without speculative decoding"):
        CorePredictionConfig.model_validate(raw)


@pytest.mark.parametrize(
    "case,error",
    [
        ("vllm_0310", None),
        ("vllm_0320", None),
        ("vllm_0330", None),
        ("no_markers", _PD_MARKERS),
        ("vllm_0300", _PD_VERSION),
        ("unequal_tp", _PD_PAIRING),
        ("other_groups", _PD_PAIRING),
        ("linear_decode", _PD_PAIRING),
        ("transfer_bytes", _PD_TRANSFER),
        ("non_cacheable_window", _PD_REPLAY_WINDOW),
        ("ring_state", None),
        ("multi_block_ring", "requires blocks_per_request=1 for every state group"),
        ("multi_block_state", "requires blocks_per_request=1 for every state group"),
        ("kv_dtype", "matching kv_cache_dtype"),
        ("known_backend", "matching attention_backend when both backends are known"),
        ("auto_backend", None),
        ("matching_backend", None),
    ],
)
def test_grouped_pd_requires_equal_tp_identical_groups_and_markers(grouped_case, case, error):
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    version = {"vllm_0320": "0.32.0", "vllm_0330": "0.33.0", "vllm_0300": "0.30.0"}.get(case, "0.31.0")
    profile = _with_transfer_markers(profile, version=version)
    if case == "linear_decode":
        prefill = {**profile["deployments"][0], "worker_type": "prefill"}
        decode = {**deepcopy(prefill), "worker_type": "decode"}
        decode["resources"].update(cache_layout="linear", kv_bytes_per_token=1)
        decode["resources"].pop("cache_groups")
        profile["deployments"] = [prefill, decode]
    dep = {"tensor": 1, "attention_data": 2, "moe_tensor": 1, "moe_expert": 2}
    if case == "no_markers":
        for deployment in profile["deployments"]:
            for group in deployment["resources"]["cache_groups"]:
                del group["prefix_cacheable"], group["transfer_bytes_per_block"]
    elif case == "non_cacheable_window":
        # The window group of the fixture as a bounded replay window, which the transfer rules do not model. The
        # window group that takes part in prefix caching passes in the other cases.
        for deployment in profile["deployments"]:
            deployment["resources"]["cache_groups"][1]["prefix_cacheable"] = False
    elif case in {"ring_state", "multi_block_ring", "multi_block_state"}:
        for deployment in profile["deployments"]:
            state = {
                **_STATE_GROUP,
                "blocks_per_request": 1 if case == "ring_state" else 2,
                "prefix_cacheable": case == "multi_block_state",
            }
            deployment["resources"]["cache_groups"].append(
                {**state, "transfer_bytes_per_block": state["page_size_bytes"]}
            )
    elif case in {"kv_dtype", "known_backend", "auto_backend", "matching_backend"}:
        prefill = {**profile["deployments"][0], "worker_type": "prefill", "attention_backend": "flashinfer"}
        decode = {**deepcopy(prefill), "worker_type": "decode"}
        if case == "kv_dtype":
            decode["kv_cache_dtype"] = "int8"
        elif case != "matching_backend":
            decode["attention_backend"] = "fa3" if case == "known_backend" else "auto"
        profile["deployments"] = [prefill, decode]
    elif case == "other_groups":
        # Role-tagged deployments of one shape: the decode deployment lacks the convolution group.
        prefill = profile["deployments"][0]
        decode = {**deepcopy(prefill), "worker_type": "decode"}
        decode["resources"]["cache_groups"] = decode["resources"]["cache_groups"][:-1]
        profile["deployments"][:1] = [{**prefill, "worker_type": "prefill"}, decode]
    raw = _pd_prediction(profile, root)
    search = _pd_search(profile, root)
    workers = raw["engine"]["workers"]
    # A search drops the enumerated pairs that fail the pairing rule, so it names such a pair with a pin.
    tensor_pin, dep_pin = {"tp": 2, "moe_tp": 2}, {"tp": 1, "attention_dp": 2, "moe_ep": 2}
    if case == "unequal_tp":
        workers["decode"]["parallelism"] = dep
        search["parallel_configs_by_mode"] = {"disagg": [{"prefill": tensor_pin, "decode": dep_pin}]}
    elif case in {"linear_decode", "other_groups", "kv_dtype", "known_backend", "auto_backend", "matching_backend"}:
        search["parallel_configs_by_mode"] = {"disagg": [{"prefill": tensor_pin, "decode": tensor_pin}]}
    elif case == "transfer_bytes":
        raw["engine"]["kv_transfer"] = {"bytes_per_token": 7}
        search["kv_transfer_bytes_per_token"] = 7
    if case in {"kv_dtype", "known_backend", "auto_backend", "matching_backend"}:
        from aisim.recommend import recommendation_to_sweeper

        recommendation = deepcopy(raw)
        for worker in recommendation["engine"]["workers"].values():
            worker["parallelism"] = {"preset": [{**worker["parallelism"], "replicas": 1, "pipeline": 1}]}
        recommendation["optimization"] = {"constraints": {"max_candidate_gpus": 4}}
        config = CoreRecommendationConfig.model_validate(recommendation)
        if error is None:
            recommendation_to_sweeper(config)
        else:
            with pytest.raises(ValidationError, match=re.escape(error)):
                recommendation_to_sweeper(config)
    if error is None:
        CorePredictionConfig.model_validate(raw)
        SearchSpace.model_validate(search)
        return
    with pytest.raises(ValidationError, match=re.escape(error)):
        CorePredictionConfig.model_validate(raw)
    with pytest.raises(ValidationError, match=re.escape(error)):
        SearchSpace.model_validate(search)


@pytest.mark.parametrize("second_full_block", [64, 16])
def test_grouped_pd_full_attention_transfer_unit(grouped_case, second_full_block):
    from aisim.recommend import recommendation_to_sweeper
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_transfer_markers(profile)
    for deployment in profile["deployments"]:
        groups = deployment["resources"]["cache_groups"]
        # Both ranks have identical groups. Only full-attention groups share the
        # transfer unit. The window's 16-token blocks are valid beside a 64-token unit.
        groups.append({**groups[0], "name": "full2", "block_size_tokens": second_full_block})
    prediction = _pd_prediction(profile, root)
    search = _pd_search(profile, root)
    recommendation = deepcopy(prediction)
    for worker in recommendation["engine"]["workers"].values():
        worker["parallelism"] = {"preset": "default"}
    recommendation["optimization"] = {"constraints": {"max_candidate_gpus": 4}}
    config = CoreRecommendationConfig.model_validate(recommendation)
    if second_full_block == 64:
        CorePredictionConfig.model_validate(prediction)
        SearchSpace.model_validate(search)
        recommendation_to_sweeper(config)
    else:
        error = "require one block_size_tokens across full-attention groups"
        with pytest.raises(ValidationError, match=error):
            CorePredictionConfig.model_validate(prediction)
        with pytest.raises(ValidationError, match=error):
            SearchSpace.model_validate(search)
        with pytest.raises(ValidationError, match=error):
            recommendation_to_sweeper(config)


def test_grouped_pd_of_a_probe_profile_gets_the_markers_text(grouped_case):
    # A profile as the import of a vLLM 0.33.0 runtime probe writes it for a cache outside the measured shape:
    # prefix_cacheable on every group, the recorded version 0.33.0 and no transfer bytes. Replay models P/D for vLLM
    # 0.33.0, so the profile gets the text of the markers.
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["runtime_framework_version"] = "0.33.0"
    with pytest.raises(ValidationError, match=re.escape(_PD_MARKERS)):
        CorePredictionConfig.model_validate(_pd_prediction(profile, root))
    with pytest.raises(ValidationError, match=re.escape(_PD_MARKERS)):
        SearchSpace.model_validate(_pd_search(profile, root))


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_grouped_pd_accepts_vllm_0330_with_prefix_caching_on_and_off(grouped_case, prefix_caching):
    # Replay has grouped prefix-caching rules and P/D transfer rules for vLLM 0.33.0. A profile of vLLM 0.33.0 with
    # prefix evidence and both P/D markers passes the prediction and the search, with prefix caching on or off.
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    profile = _with_transfer_markers(profile, version="0.33.0")
    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = profile["deployments"][0]["resources"]["runtime_memory"]["max_model_len"]
    for worker in raw["engine"]["workers"].values():
        worker["kv_cache"]["prefix_caching"] = prefix_caching
    search = _pd_search(profile, root)
    search["prefill_enable_prefix_caching"] = prefix_caching
    CorePredictionConfig.model_validate(raw)
    SearchSpace.model_validate(search)


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_native_grouped_pd_checks_the_entire_build_when_prefix_caching_is_enabled(grouped_case, prefix_caching):
    from aisim import _runtime
    from aisim.runner import EngineReplayRunnerFactory

    profile, root = grouped_case
    profile = _with_transfer_markers(
        _with_prefix_evidence(_with_state_group(profile), version="0.33.0"), version="0.33.0"
    )
    _write_timings(root, profile, version="0.33.0")
    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = 1024
    raw["traffic"]["source"]["input_tokens"] = 128
    for worker in raw["engine"]["workers"].values():
        worker["kv_cache"]["prefix_caching"] = prefix_caching
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))

    class LocalBuild:
        def run_replay_json(self, serialized):
            wire = json.loads(serialized)
            for role in ("prefill", "decode"):
                timing = wire["spec"]["engine"][role]["rank"]["timing_model"]["config"]
                for row in timing["fpm_profile"]["deployments"]:
                    row["resources"]["runtime_memory"]["runtime_framework_version"] = "0.33.0+cu130"
            return _runtime.run_replay_json(json.dumps(wire))

    runner = EngineReplayRunnerFactory(runtime=LocalBuild()).create(0)
    if prefix_caching:
        with pytest.raises(RuntimeError, match="runtime_framework_version"):
            runner.run(spec)
    else:
        assert runner.run(spec).metrics["completed_requests"] == 2


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_grouped_pd_rank_on_vllm_0330_refuses_a_prefill_schedule_interval_above_one(grouped_case, prefix_caching):
    # vLLM 0.33.0 applies the interval without data parallelism, with prefix caching on or off, and replay does not
    # model that. A prefill or decode rank gets the P/D text first, whose remedy holds with prefix caching off too.
    profile, root = grouped_case

    def prediction(version, role, interval):
        versioned = _with_prefix_evidence(_with_state_group(profile), version=version)
        versioned = _with_transfer_markers(versioned, version=version)
        raw = _pd_prediction(versioned, root)
        raw["engine"]["context_length"] = versioned["deployments"][0]["resources"]["runtime_memory"]["max_model_len"]
        for worker in raw["engine"]["workers"].values():
            worker["kv_cache"]["prefix_caching"] = prefix_caching
        raw["engine"]["workers"][role]["scheduler"]["prefill_schedule_interval"] = interval
        return raw

    for role in ("prefill", "decode"):
        with pytest.raises(ValidationError, match=re.escape(_PD_INTERVAL)):
            CorePredictionConfig.model_validate(prediction("0.33.0", role, 2))
        CorePredictionConfig.model_validate(prediction("0.33.0", role, 1))
        # The interval comes before the markers.
        unmarked = prediction("0.33.0", role, 2)
        for deployment in unmarked["engine"]["fpm_profile"]["deployments"]:
            for group in deployment["resources"]["cache_groups"]:
                del group["transfer_bytes_per_block"]
        with pytest.raises(ValidationError, match=re.escape(_PD_INTERVAL)):
            CorePredictionConfig.model_validate(unmarked)
        # The rows of 0.31.0 and 0.32.0 keep the interval.
        for version in ("0.31.0", "0.32.0"):
            CorePredictionConfig.model_validate(prediction(version, role, 2))
    if not prefix_caching:
        # A prefill worker beside the aggregated worker of an aggregated prediction is no P/D rank. It fails on its
        # role, not on the P/D text.
        raw = _prediction(_with_prefix_evidence(_with_state_group(profile), version="0.33.0"), root)
        raw["engine"].update(mode="aggregated", backend_version="0.33.0")
        workers = raw["engine"]["workers"]
        workers["prefill"] = deepcopy(workers["aggregated"])
        workers["prefill"]["kv_cache"]["prefix_caching"] = False
        workers["prefill"]["scheduler"]["prefill_schedule_interval"] = 2
        with pytest.raises(ValidationError, match="aggregated mode rejects prefill/decode workers") as refused:
            CorePredictionConfig.model_validate(raw)
        assert _PD_INTERVAL not in str(refused.value)


def test_grouped_pd_refuses_roles_whose_evidence_records_two_vllm_versions(grouped_case):
    # A prefill deployment with vLLM 0.32.0 evidence beside a decode deployment with vLLM 0.33.0 evidence, under the
    # label 0.33.0. Replay follows the rules of one version for a handoff, so the pair is refused.
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    profile = _with_transfer_markers(profile, version="0.33.0")
    prefill = profile["deployments"][0]
    decode = {**deepcopy(prefill), "worker_type": "decode"}
    prefill["resources"]["runtime_memory"]["runtime_framework_version"] = "0.32.0"
    decode["resources"]["runtime_memory"]["runtime_framework_version"] = "0.33.0"
    profile["deployments"][:1] = [{**prefill, "worker_type": "prefill"}, decode]
    search = _pd_search(profile, root)
    pin = {"tp": 2, "moe_tp": 2}
    search["parallel_configs_by_mode"] = {"disagg": [{"prefill": pin, "decode": pin}]}
    error = (
        "grouped FPM cache P/D requires runtime_memory.runtime_framework_version (0.32.0) to equal the deployment's "
        "backend_version (0.33.0)"
    )
    with pytest.raises(ValidationError, match=re.escape(error)):
        CorePredictionConfig.model_validate(_pd_prediction(profile, root))
    with pytest.raises(ValidationError, match=re.escape(error)):
        SearchSpace.model_validate(search)


def test_grouped_pd_materializes_a_matching_local_vllm_build(grouped_case):
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.search_space import _fpm_parallel_configs

    original, root = grouped_case
    version = "0.33.0"
    profile = _with_transfer_markers(_with_prefix_evidence(original, version=version), version=version)
    shared = profile["deployments"][0]
    profile["deployments"] = [shared]
    _write_timings(root, profile, version=version)
    profile["deployments"] = [{**deepcopy(shared), "worker_type": role} for role in ("prefill", "decode")]
    for measured in profile["deployments"]:
        measured["resources"]["runtime_memory"]["runtime_framework_version"] = version + "+cu130"

    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = 1024
    raw["traffic"]["source"]["input_tokens"] = 128
    search = _pd_search(profile, root)
    assert _fpm_parallel_configs(SearchSpace.model_validate(search), "disagg")
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    assert EngineReplayRunnerFactory().create(0).run(spec).metrics["completed_requests"] == 2

    profile["deployments"][1]["resources"]["runtime_memory"]["runtime_framework_version"] = version + "+cu131"
    with pytest.raises(ValueError, match="matching vllm_version"):
        CorePredictionConfig.model_validate(raw)


def test_grouped_pd_reports_the_supported_versions_for_a_row_without_one(grouped_case):
    from aisim.sweeper.config import SearchSpace

    original, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(original))
    search = _pd_search(profile, root)
    del search["backend_version"]
    for row in profile["deployments"]:
        del row["backend_version"]
    with pytest.raises(ValueError, match=re.escape(_PD_VERSION)):
        SearchSpace.model_validate(search)
    with pytest.raises(ValueError, match=re.escape(_PD_VERSION)):
        parallel_configs_for(
            profile["model"],
            "h200_sxm",
            gpu_budget=4,
            deployment_mode="disagg",
            backend="vllm",
            systems_paths=[str(root)],
            max_seq_len=1024,
            max_num_tokens=128,
            max_batch_size=4,
            fpm_profile=profile,
        )


@pytest.mark.parametrize(("case", "error"), [("non_cacheable_window", _PD_REPLAY_WINDOW), ("vllm_0300", _PD_VERSION)])
def test_grouped_pd_with_prefix_caching_gives_the_texts_whose_remedies_hold_on_a_pd_rank(grouped_case, case, error):
    # With prefix caching on, the prefix-caching rule runs before the P/D rule. A bounded replay window and a version
    # that P/D does not model fail on a prefill or decode rank with prefix caching off too. So the window text of the
    # prefix-caching rule ("turn prefix caching off") would point to a setting that is refused again, and its version
    # text would name prefix caching for a rank that fails on its P/D version. A prefill or decode rank checks them
    # first and gets the P/D texts, as the Rust gate does.
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    version = "0.30.0" if case == "vllm_0300" else "0.31.0"
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    profile = _with_transfer_markers(profile, version=version)
    if case == "non_cacheable_window":
        for deployment in profile["deployments"]:
            deployment["resources"]["cache_groups"][1]["prefix_cacheable"] = False
    raw = _pd_prediction(profile, root)
    for worker in raw["engine"]["workers"].values():
        worker["kv_cache"]["prefix_caching"] = True
    search = _pd_search(profile, root)
    search["prefill_enable_prefix_caching"] = True
    search["decode_enable_prefix_caching"] = True
    with pytest.raises(ValidationError, match=re.escape(error)):
        CorePredictionConfig.model_validate(raw)
    with pytest.raises(ValidationError, match=re.escape(error)):
        SearchSpace.model_validate(search)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("case", "error"),
    [("non_cacheable_window", _PD_REPLAY_WINDOW), ("vllm_0300", _PD_VERSION)],
)
def test_direct_deployment_build_gives_a_pd_rank_with_prefix_caching_the_pd_texts(grouped_case, role, case, error):
    # The search gate refuses these profiles first, with the same texts. A direct call of the public
    # build_backend_deployment with a sample whose profile did not pass the gate must give a prefill or decode rank
    # with prefix caching on the P/D text too, not the text of the prefix-caching rule.
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.parallel_enum import (
        DisaggParallelConfig,
        ParallelShape,
        ReplicaParallelConfig,
    )
    from aisim.sweeper.sample import unroll_sample

    profile, root = grouped_case
    passing = _with_transfer_markers(_with_prefix_evidence(_with_state_group(profile)))
    version = "0.30.0" if case == "vllm_0300" else "0.31.0"
    refused = _with_prefix_evidence(_with_state_group(profile), version=version)
    refused = _with_transfer_markers(refused, version=version)
    if case == "non_cacheable_window":
        for deployment in refused["deployments"]:
            deployment["resources"]["cache_groups"][1]["prefix_cacheable"] = False
    search = {
        **_pd_search(passing, root),
        "prefill_enable_prefix_caching": role == "prefill",
        "decode_enable_prefix_caching": role == "decode",
    }
    with pytest.raises(ValidationError, match=re.escape(error)):
        SearchSpace.model_validate({**search, "fpm_profile": refused, "backend_version": version})
    worker = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), replicas=1)
    sample = unroll_sample(
        search_space=SearchSpace.model_validate(search),
        selection={
            "deployment_mode": "disagg",
            "backend": "vllm",
            "prefill_max_num_batched_tokens": 128,
            "prefill_max_num_seqs": 4,
            "decode_max_num_batched_tokens": 128,
            "decode_max_num_seqs": 4,
        },
        parallel_config=DisaggParallelConfig(prefill=worker, decode=worker),
    )
    sample["fpm_profile"] = refused
    with pytest.raises(ValueError, match=re.escape(error)):
        build_backend_deployment(sample, backend_version=version)


def test_grouped_pd_of_a_probe_profile_under_another_label_gets_the_recorded_version_text(grouped_case):
    # A profile from the vLLM 0.33.0 runtime probe under the label 0.32.0, for a cache outside the measured shape:
    # prefix_cacheable on every group, the recorded version 0.33.0 and no transfer bytes. The rule on the recorded
    # version comes before the markers.
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.32.0")
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["runtime_framework_version"] = "0.33.0"
    error = (
        "grouped FPM cache P/D requires runtime_memory.runtime_framework_version (0.33.0) to equal the deployment's "
        "backend_version (0.32.0)"
    )
    with pytest.raises(ValidationError, match=re.escape(error)):
        CorePredictionConfig.model_validate(_pd_prediction(profile, root))
    with pytest.raises(ValidationError, match=re.escape(error)):
        SearchSpace.model_validate(_pd_search(profile, root))


def test_grouped_pd_refuses_evidence_of_another_vllm_version(grouped_case):
    # A profile that records vLLM 0.33.0 evidence under the label 0.32.0 cannot replay P/D with the rules of the label.
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_transfer_markers(
        _with_prefix_evidence(_with_state_group(profile), version="0.32.0"), version="0.32.0"
    )
    # A profile without the field, or with the label's own version, passes.
    for recorded in (None, "0.32.0"):
        for deployment in profile["deployments"]:
            deployment["resources"]["runtime_memory"]["runtime_framework_version"] = recorded
        CorePredictionConfig.model_validate(_pd_prediction(profile, root))
        SearchSpace.model_validate(_pd_search(profile, root))
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["runtime_framework_version"] = "0.33.0"
    error = (
        "grouped FPM cache P/D requires runtime_memory.runtime_framework_version (0.33.0) to equal the deployment's "
        "backend_version (0.32.0)"
    )
    with pytest.raises(ValidationError, match=re.escape(error)):
        CorePredictionConfig.model_validate(_pd_prediction(profile, root))
    with pytest.raises(ValidationError, match=re.escape(error)):
        SearchSpace.model_validate(_pd_search(profile, root))


def test_grouped_pd_recommendation_with_fixed_unequal_tp_gives_the_pairing_text(grouped_case):
    from aisim.recommend import recommendation_to_sweeper

    profile, root = grouped_case
    raw = _pd_prediction(_with_transfer_markers(profile), root)
    workers = raw["engine"]["workers"]
    workers["decode"]["parallelism"] = {"tensor": 1, "attention_data": 2, "moe_tensor": 1, "moe_expert": 2}
    # A preset list for each role lowers to the pinned pairs of the two lists.
    for worker in workers.values():
        worker["parallelism"] = {"preset": [{**worker["parallelism"], "replicas": 1, "pipeline": 1}]}
    raw["optimization"] = {"constraints": {"max_candidate_gpus": 4}}
    config = CoreRecommendationConfig.model_validate(raw)
    with pytest.raises(ValidationError, match=re.escape(_PD_PAIRING)):
        recommendation_to_sweeper(config)


def test_disaggregated_prediction_with_a_grouped_aggregated_worker_keeps_the_role_error(grouped_case):
    # Only the prefill and the decode deployment decide the P/D rule. Here both are linear, so the grouped aggregated
    # worker fails on its role, not on a P/D text.
    profile, root = grouped_case
    raw = _pd_prediction(_mixed_profile(profile), root)
    workers = raw["engine"]["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    workers["aggregated"]["parallelism"] = {"tensor": 1, "attention_data": 2, "moe_tensor": 1, "moe_expert": 2}
    with pytest.raises(ValidationError, match="disaggregated mode rejects aggregated workers"):
        CorePredictionConfig.model_validate(raw)


def test_grouped_prediction_whose_roles_do_not_fit_its_mode_keeps_the_role_error(grouped_case):
    # A prefill or decode worker of a vLLM 0.33.0 profile with prefix caching on, in a prediction that is no P/D pair:
    # beside the aggregated worker of an aggregated prediction, or as the only worker of a disaggregated prediction.
    # The P/D rule does not run there, so the worker fails on its role, not on the P/D version text.
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    profile = _with_transfer_markers(profile, version="0.33.0")
    for mode, error in (
        ("aggregated", "aggregated mode rejects prefill/decode workers"),
        ("disaggregated", "disaggregated mode requires prefill and decode workers"),
    ):
        for role in ("prefill", "decode"):
            raw = _prediction(profile, root)
            engine = raw["engine"]
            engine["mode"] = mode
            engine["backend_version"] = "0.33.0"
            workers = engine["workers"]
            stray = deepcopy(workers["aggregated"])
            stray["kv_cache"]["prefix_caching"] = True
            if mode == "disaggregated":
                workers.clear()
            workers[role] = stray
            with pytest.raises(ValidationError, match=re.escape(error)) as refused:
                CorePredictionConfig.model_validate(raw)
            assert _PD_VERSION not in str(refused.value), (mode, role)
    # The same stray worker with a bounded replay window, in both shapes, gets the window text of the prefix-caching
    # rule, not the one of the P/D rule.
    windowed = deepcopy(profile)
    for deployment in windowed["deployments"]:
        deployment["resources"]["cache_groups"][1]["prefix_cacheable"] = False
    prefix_window = "kv_cache_groups with enable_prefix_caching=true do not model a sliding-window attention group"
    for mode, role in (("aggregated", "prefill"), ("disaggregated", "prefill"), ("disaggregated", "decode")):
        raw = _prediction(windowed, root)
        raw["engine"].update(mode=mode, backend_version="0.33.0")
        raw["engine"]["context_length"] = windowed["deployments"][0]["resources"]["runtime_memory"]["max_model_len"]
        workers = raw["engine"]["workers"]
        stray = deepcopy(workers["aggregated"])
        stray["kv_cache"]["prefix_caching"] = True
        if mode == "disaggregated":
            workers.clear()
        workers[role] = stray
        with pytest.raises(ValidationError, match=re.escape(prefix_window)) as refused:
            CorePredictionConfig.model_validate(raw)
        assert _PD_REPLAY_WINDOW not in str(refused.value), (mode, role)


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_grouped_pd_prediction_replays_one_p_one_d(grouped_case, tmp_path, version):
    profile, root = grouped_case
    profile = _with_transfer_markers(_with_state_group(profile, blocks_per_request=1), version=version)
    _write_timings(root, profile, version=version)
    raw = _pd_prediction(profile, root, bandwidth=1.0)
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment
    prefill, decode = deployment.prefill_engine_args, deployment.decode_engine_args
    for args in (prefill, decode):
        # A grouped rank derives the transfer payload from its groups, so it has no scalar bytes per token.
        assert "kv_transfer_bytes_per_token" not in args
        assert (args["kv_transfer_bandwidth"], args["kv_transfer_timing_mode"]) == (1.0, "destination_missing")
        # The Rust gate refuses a grouped prefill or decode rank without vLLM 0.31.0, 0.32.0 or 0.33.0, also with
        # prefix caching off.
        assert (args["enable_prefix_caching"], args["vllm_version"]) == (False, version)
        assert "prefix_match_unit" not in args
    groups = materialize_aic_num_gpu_blocks(prefill)["kv_cache_groups"]
    assert [group["name"] for group in groups] == ["full", "window", "conv", "state"]
    assert materialize_aic_num_gpu_blocks(decode)["kv_cache_groups"] == groups
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "prediction"
    assert cli.main(["predict", "-c", str(path), "--output-dir", str(output)]) == 0
    assert json.loads((output / "prediction.json").read_text())["completed_requests"] == 2


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_grouped_pd_prediction_with_prefix_caching_on_both_ranks(grouped_case, tmp_path, version):
    # Planning writes prefix_caching: true into an accepted role's worker.yaml, so a composed P/D prediction of two
    # planned roles runs both ranks in block mode.
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    profile = _with_transfer_markers(profile, version=version)
    _write_timings(root, profile, version=version)
    raw = _pd_prediction(profile, root, bandwidth=1.0)
    aggregated = _prefix_caching_prediction(profile, root, version)
    raw["engine"]["context_length"] = aggregated["engine"]["context_length"]
    raw["traffic"] = aggregated["traffic"]
    for worker in raw["engine"]["workers"].values():
        worker["kv_cache"]["prefix_caching"] = True
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment
    for args in (deployment.prefill_engine_args, deployment.decode_engine_args):
        assert (args["enable_prefix_caching"], args["prefix_match_unit"], args["vllm_version"]) == (True, 64, version)
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "prediction"
    assert cli.main(["predict", "-c", str(path), "--output-dir", str(output), "--capture-per-request"]) == 0
    report = json.loads((output / "prediction.json").read_text())
    assert report["completed_requests"] == 2
    rows = report["per_request"]
    # The prefill rank computes 519 tokens and keeps the state at 512, so the identical second request reuses 512.
    assert [row["reused_input_tokens"] for row in rows] == [0, 512]
    assert [row["decode_reused_input_tokens"] for row in rows] == [0, 512]
    # The first transfer moves 9 full-attention blocks, 9 window blocks and 1 state block, 64 bytes each: 1,216
    # bytes. The 512-token window skips 519 - 512 + 1 = 8 of the 519 tokens, less than a block, so all 9 window
    # blocks lie inside it. The decode rank retains 8 full and 8 window blocks from the first load. The second
    # moves one full block, one window block and the state block, totaling 192 bytes. At 1 GB/s a byte takes 1e-6 ms.
    delays = [row["destination_activated_ms"] - row["destination_reserved_ms"] for row in rows]
    assert delays == [pytest.approx(1216e-6, abs=1e-9), pytest.approx(192e-6, abs=1e-9)]


@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("incompatible", ["missing_prefill", "fake_prefill"])
def test_grouped_decode_qualifies_suffix_prefill_before_replay(grouped_case, tmp_path, prefix_caching, incompatible):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.runner import EngineReplayRunnerFactory
    from aisim_core.sdk import RustForwardPassPerfModel

    profile, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(_with_state_group(profile)))
    _write_timings(root, profile, version="0.31.0")
    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = 1024
    raw["traffic"] = _prefix_caching_prediction(profile, root, "0.31.0")["traffic"]
    for worker in raw["engine"]["workers"].values():
        worker["kv_cache"]["prefix_caching"] = prefix_caching
    # The source retains genuine prefill data. The destination has its own
    # complete, checksummed dataset, with absent or unqualified prefill rows.
    decode_root = tmp_path / "decode-systems"
    decode_root.mkdir()
    (decode_root / "h200_sxm.yaml").write_bytes((root / "h200_sxm.yaml").read_bytes())
    _write_timings(decode_root, profile, version="0.31.0")
    raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [str(decode_root)]
    path = decode_root / "data/h200_sxm/vllm/0.31.0/fpm_forward_perf.parquet"
    rows = pq.read_table(path).to_pylist()
    if incompatible == "missing_prefill":
        rows = [row for row in rows if row["workload_kind"] == "decode"]
    else:
        for row in rows:
            if row["workload_kind"] == "prefill":
                row["kv_seed_regime"] = "fake_fallback"
    pq.write_table(pa.Table.from_pylist(rows), path)
    metadata_path = path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    metadata.update(row_count=len(rows), parquet_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    metadata_path.write_text(json.dumps(metadata))

    # Ordinary decode qualification succeeds. The warm destination can also
    # receive a partial prefix and needs genuine prefill measurements.
    model = RustForwardPassPerfModel.best_available(_grouped_decode_timing_request(profile, decode_root))
    try:
        assert (
            model.estimate_forward_pass_time_ms(
                {"scheduled_requests": {"num_decode_requests": 1, "sum_decode_kv_tokens": 512}}
            )
            > 0
        )
    finally:
        model.close()
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    runner = EngineReplayRunnerFactory().create(0)
    if prefix_caching:
        with pytest.raises(
            ValueError, match="requires prefill and decode timing on the destination.*no genuine measurements"
        ):
            runner.run(spec)
    else:
        assert runner.run(spec).metrics["completed_requests"] == 2


def _grouped_decode_timing_request(profile, root):
    return {
        "model": profile["model"],
        "system": "h200_sxm",
        "backend": "vllm",
        "backend_version": "0.31.0",
        "worker_type": "decode",
        "kv_block_size": 64,
        "tp": 2,
        "attention_dp": 1,
        "moe_tp_size": 2,
        "moe_ep_size": 1,
        "gemm_quant_mode": "fp8",
        "moe_quant_mode": "fp8",
        "fmha_quant_mode": "bfloat16",
        "comm_quant_mode": "half",
        "kvcache_quant_mode": "fp8",
        "fpm_profile": profile,
        "systems_paths": [str(root)],
        "estimation_mode": "fpm_interpolation",
        "fallback_policy": "deny",
        "estimator_config": {"fpm_interpolation": {"method": "direct"}},
    }


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_grouped_decode_rejects_calibrated_decode_regression_before_replay(grouped_case, tmp_path, prefix_caching):
    from aisim.runner import EngineReplayRunnerFactory
    from aisim_core.sdk import RustForwardPassPerfModel

    profile, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(_with_state_group(profile)))
    _write_timings(root, profile, version="0.31.0")
    request = _grouped_decode_timing_request(profile, root)
    request.update(estimation_mode="fpm_regression", estimator_config={})
    model = RustForwardPassPerfModel.best_available(request)
    try:
        model.tune_with_fpms(
            [
                [
                    {
                        "version": 1,
                        "wall_time": (2 + batch / 10 + kv / 1000) / 1000,
                        "scheduled_requests": {"num_decode_requests": batch, "sum_decode_kv_tokens": kv},
                    }
                ]
                for batch in range(1, 5)
                for kv in range(64, 1025, 64)
            ]
        )
        assert model.readiness_report()["ready"]
        assert (
            model.estimate_forward_pass_time_ms(
                {"scheduled_requests": {"num_decode_requests": 1, "sum_decode_kv_tokens": 512}}
            )
            > 0
        )
        saved = model.save_state_snapshot(tmp_path / "decode-snapshot")
    finally:
        model.close()
    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = 1024
    raw["traffic"] = _prefix_caching_prediction(profile, root, "0.31.0")["traffic"]
    for worker in raw["engine"]["workers"].values():
        worker["kv_cache"]["prefix_caching"] = prefix_caching
    raw["engine"]["workers"]["decode"]["timing"] = {
        "estimation_mode": "fpm_regression",
        "fallback_policy": "deny",
        "estimator_config": saved["estimator_config"],
    }
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    runner = EngineReplayRunnerFactory().create(0)
    if prefix_caching:
        with pytest.raises(ValueError, match="fitted decode-role estimators accept only decode work"):
            runner.run(spec)
    else:
        assert runner.run(spec).metrics["completed_requests"] == 2


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_grouped_pd_prediction_with_prefix_caching_on_the_prefill_rank_only(grouped_case, tmp_path, version):
    # A search with prefix evidence defaults to prefix caching on prefill workers and off on decode workers.
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    profile = _with_transfer_markers(profile, version=version)
    _write_timings(root, profile, version=version)
    raw = _pd_prediction(profile, root, bandwidth=1.0)
    aggregated = _prefix_caching_prediction(profile, root, version)
    raw["engine"]["context_length"] = aggregated["engine"]["context_length"]
    raw["traffic"] = aggregated["traffic"]
    raw["engine"]["workers"]["prefill"]["kv_cache"]["prefix_caching"] = True
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment
    prefill, decode = deployment.prefill_engine_args, deployment.decode_engine_args
    assert (prefill["enable_prefix_caching"], prefill["prefix_match_unit"]) == (True, 64)
    assert (decode["enable_prefix_caching"], "prefix_match_unit" in decode) == (False, False)
    assert prefill["vllm_version"] == decode["vllm_version"] == version
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "prediction"
    assert cli.main(["predict", "-c", str(path), "--output-dir", str(output), "--capture-per-request"]) == 0
    report = json.loads((output / "prediction.json").read_text())
    assert report["completed_requests"] == 2
    rows = report["per_request"]
    # The prefill rank reuses 512 tokens as with prefix caching on both ranks. The cold decode rank keeps no blocks,
    # so both transfers move the full 1,216 bytes.
    assert [row["reused_input_tokens"] for row in rows] == [0, 512]
    assert [row["decode_reused_input_tokens"] for row in rows] == [0, 0]
    delays = [row["destination_activated_ms"] - row["destination_reserved_ms"] for row in rows]
    assert delays == [pytest.approx(1216e-6, abs=1e-9), pytest.approx(1216e-6, abs=1e-9)]


def test_grouped_onboarding_profile_reaches_real_collector_preview_and_render(
    grouped_case, tmp_path, monkeypatch, capsys
):
    from collector.fpm_forward import cli as collector_cli
    from collector.fpm_forward import runner as collector_runner

    profile, _root = grouped_case
    profile = deepcopy(profile)
    for deployment in profile["deployments"]:
        deployment["gemm_quant_mode"] = "fp8_static"
        deployment["fmha_quant_mode"] = "fp8"
    local_config = tmp_path / "config.json"
    local_config.write_text(
        json.dumps(
            {
                "architectures": [profile["architecture"]],
                "model_type": "example_moe",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 1024,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
                "max_position_embeddings": 2048,
                "torch_dtype": "bfloat16",
                "quantization_config": {
                    "quant_method": "fp8",
                    "kv_cache_scheme": "FP8",
                },
                "sliding_window": 512,
                "layer_types": [
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                ],
            }
        )
    )
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": profile["model"],
                "model_revision": profile["model_revision"],
                "model_kind": "moe",
                "framework_version": "0.25.1",
                "gpu": "h200_sxm",
                "interconnect": "nvswitch",
            },
            "search": {
                "tensor_parallel": 2,
                "attention_data_parallel": 1,
                "moe_tensor_parallel": 2,
                "moe_expert_parallel": 1,
                "context_length": 2048,
            },
            "collection": {"max_num_tokens": 128, "max_batch_size": 4},
            "fpm_profile": profile,
        }
    )
    plan_dir = tmp_path / "collection"
    create_plan(request, plan_dir)
    command = json.loads((plan_dir / "commands.json").read_text())["fpm_plan_local"][3:]
    command += ["--fpm-model-config", str(local_config)]
    monkeypatch.delenv("COLLECTOR_MODEL_PATH", raising=False)
    assert collector_cli.main(command) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["fpm_profile"] == request.fpm_profile.model_dump(mode="json")
    assert preview["point_generation"]["method"] == "native_self_benchmark"
    assert preview["point_generation"]["planned_point_count"] is None
    assert {cell["parallel_strategy"] for cell in preview["cells"]} == {"pure_tp"}
    assert (
        preview["topology_memory_admission"][0]["estimates"][0]["provenance"]
        == (profile["deployments"][0]["resources"]["provenance"])
    )

    def render_without_launch(_args, resolved):
        plan, overrides = resolved
        assert plan.to_dict()["fpm_profile"] == preview["fpm_profile"]
        for cell in plan.cells:
            target = tmp_path / f"render-{cell.workload_kind}"
            target.mkdir()
            collector_runner._render_cell(plan, cell, target, overrides)
            script = (target / "run.sh").read_text()
            assert f"--model {profile['model']}" in script
            assert "--max-num-batched-tokens 128" in script
            assert "--max-num-seqs 4" in script
        return []

    monkeypatch.setattr(collector_cli, "run_resolved", render_without_launch)
    assert collector_cli.main([arg for arg in command if arg != "--plan-only"]) == 0


def _plan_and_validate_weka(profile, tmp_path, monkeypatch, *, dep=False, version="0.25.1", context_length=2048):
    """Plan the onboarding of a grouped profile and replay a windowed Weka trace with validate-fpm.

    A shorter context, such as a probe's max_model_len, gets a workload and a second request that fit in it. The
    second request still crosses the 512-token window.
    """
    from aisim import supervision

    # The default workload of 1,024 input and 128 output tokens needs a context of 1,152 tokens.
    workload = {} if context_length >= 1152 else {"workload": {"input_tokens": 512, "output_tokens": 4}}
    second = min(1152, context_length - 64)
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": profile["model"],
                "model_revision": profile["model_revision"],
                "model_kind": "moe",
                "framework_version": version,
                "gpu": "h200_sxm",
                "interconnect": "nvswitch",
            },
            "search": {
                "tensor_parallel": 1 if dep else 2,
                "attention_data_parallel": 2 if dep else 1,
                "moe_tensor_parallel": 1 if dep else 2,
                "moe_expert_parallel": 2 if dep else 1,
                "context_length": context_length,
            },
            **workload,
            "collection": {"max_num_tokens": 128, "max_batch_size": 4},
            "fpm_profile": profile,
        }
    )
    plan = tmp_path / "collection"
    create_plan(request, plan)
    _write_timings(plan / "systems", profile, version=version)
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps(
            {
                "id": "window-boundary-play",
                "models": ["trace/source-model"],
                "block_size": 64,
                "hash_id_scope": "local",
                "requests": [
                    {
                        "t": 0.0,
                        "type": "s",
                        "model": "trace/source-model",
                        "in": 512,
                        "out": 3,
                        "hash_ids": list(range(8)),
                    },
                    {
                        "t": 0.1,
                        "type": "s",
                        "model": "trace/source-model",
                        "in": second,
                        "out": 4,
                        "hash_ids": list(range(second // 64)),
                    },
                ],
            }
        )
        + "\n"
    )
    monkeypatch.setattr(supervision, "main", cli.main)
    output = tmp_path / "validation"
    assert (
        cli.main(
            [
                "onboard",
                "validate-fpm",
                "--config",
                str(plan / "request.yaml"),
                "--output-dir",
                str(plan),
                "--trace",
                str(trace),
                "--validation-output-dir",
                str(output),
            ]
        )
        == 0
    )
    return plan, output


@reads_saved_config
@pytest.mark.parametrize("dep", [False, True])
def test_onboard_validation_replays_windowed_weka_with_full_context(grouped_case, tmp_path, monkeypatch, dep):
    profile, _root = grouped_case
    _plan, output = _plan_and_validate_weka(profile, tmp_path, monkeypatch, dep=dep)
    validation = json.loads((output / "validation.json").read_text())
    assert validation["status"] == "covered"
    assert validation["accuracy"] == "not_assessed"
    report = json.loads((output / "prediction/prediction.json").read_text())
    assert report["completed_requests"] == 2
    assert report["agentic_model_projection"]["target_model"] == profile["model"]
    saved = CorePredictionConfig.from_yaml(output / "predict.yaml")
    assert saved.engine.workers.aggregated.kv_cache.prefix_caching is False
    assert saved.engine.fpm_profile.deployments[0].resources.cache_layout == "grouped"


@pytest.mark.parametrize("profile_field", ["aic_fpm_profile", "fpm_profile"])
def test_grouped_runner_capability_rejects_unsupported_stack(grouped_case, profile_field):
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.replay import RunnerCapabilities

    profile, root = grouped_case
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(_prediction(profile, root)))
    with pytest.raises(ValueError, match="grouped FPM caches; use --stack engine"):
        RunnerCapabilities(supported_backend_topologies=(("vllm", "agg"),)).require_compatible(spec)
    EngineReplayRunnerFactory().capabilities().require_compatible(spec)
    linear_spec = prediction_to_replay_spec(
        CorePredictionConfig.model_validate(_prediction(_mixed_profile(profile), root))
    )
    RunnerCapabilities(supported_backend_topologies=(("vllm", "agg"),)).require_compatible(linear_spec)

    from dataclasses import replace

    for profile_variant, grouped in ((profile, True), (_mixed_profile(profile), False)):
        selected = profile_variant["deployments"][0]
        flat = {
            "aic_model_path": profile_variant["model"],
            "aic_system": selected["system"],
            profile_field: profile_variant,
            "aic_tp_size": selected["tp"],
            "aic_attention_dp_size": selected["dp"],
            "aic_moe_tp_size": selected["moe_tp"],
            "aic_moe_ep_size": selected["moe_ep"],
        }
        flat_spec = replace(
            spec,
            backend_deployment=replace(spec.backend_deployment, agg_engine_args=flat),
        )
        capabilities = RunnerCapabilities(supported_backend_topologies=(("vllm", "agg"),))
        if grouped:
            with pytest.raises(ValueError, match="grouped FPM caches"):
                capabilities.require_compatible(flat_spec)
        else:
            capabilities.require_compatible(flat_spec)


def test_aggregated_only_grouped_profile_skips_unavailable_disagg(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    for deployment in profile["deployments"]:
        deployment["worker_type"] = "aggregated"
    raw = _mixed_search(profile, root)
    raw.update(fpm_profile=profile, agg_enable_prefix_caching=False)
    raw.pop("deployment_mode")
    config = SmartSearchConfig(
        search_space=raw,
        workload=Workload(isl=1152, osl=4, concurrency=1, request_count=2),
    )
    with pytest.warns(UserWarning, match="disagg.*skipped"):
        branches = enumerate_branches(config, max_seq_len=2048)
    assert [branch.deployment_mode for branch in branches] == ["agg"]


def test_grouped_profile_without_a_valid_pair_skips_disagg(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    profile = _with_transfer_markers(profile)
    tensor, dep = profile["deployments"]
    # Prefill workers run only at tensor 2 and decode workers only at DEP, so no pair has equal tensor parallelism.
    profile["deployments"] = [
        {**deepcopy(tensor), "worker_type": "aggregated"},
        {**tensor, "worker_type": "prefill"},
        {**dep, "worker_type": "decode"},
    ]
    raw = {
        **_pd_search(profile, root),
        "deployment_mode": ["disagg", "agg"],
        "agg_max_num_batched_tokens": [128],
        "agg_max_num_seqs": [4],
        "agg_enable_prefix_caching": False,
    }
    # Validation warns about nothing. The root configuration turns any warning outside pytest.warns into an error.
    config = SmartSearchConfig(search_space=raw, workload=Workload(isl=1152, osl=4, concurrency=1, request_count=2))
    reason = "no prefill/decode deployment pair with equal tensor parallelism and identical cache groups"
    with pytest.warns(UserWarning, match=f"^smart-sweep: deployment_mode='disagg' skipped — {reason}$") as warnings:
        branches = enumerate_branches(config, max_seq_len=2048)
    assert len(warnings) == 1
    assert [branch.deployment_mode for branch in branches] == ["agg"]
    raw["deployment_mode"] = ["disagg"]
    only_disagg = SmartSearchConfig(search_space=raw, workload=config.workload)
    with pytest.raises(ValueError, match=reason):
        enumerate_branches(only_disagg, max_seq_len=2048)


def test_unpinned_search_keeps_aggregate_without_grouped_transfer_sizes(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(original)
    for deployment in profile["deployments"]:
        for group in deployment["resources"]["cache_groups"]:
            del group["transfer_bytes_per_block"]
    raw = {
        **_pd_search(profile, root),
        "deployment_mode": ["disagg", "agg"],
        "agg_max_num_batched_tokens": [128],
        "agg_max_num_seqs": [4],
        "agg_enable_prefix_caching": False,
    }
    workload = Workload(isl=1152, osl=4, concurrency=1, request_count=2)
    config = SmartSearchConfig(search_space=raw, workload=workload)
    with pytest.warns(UserWarning, match="disagg.*transfer_bytes_per_block"):
        branches = enumerate_branches(config, max_seq_len=2048)
    assert [branch.deployment_mode for branch in branches] == ["agg"]
    pin = {"tp": 1, "attention_dp": 2, "moe_ep": 2}
    with pytest.raises(ValueError, match="transfer_bytes_per_block"):
        SmartSearchConfig(
            search_space={**raw, "parallel_configs_by_mode": {"disagg": [{"prefill": pin, "decode": pin}]}},
            workload=workload,
        )
    malformed = _with_prefix_evidence(original)
    for deployment in malformed["deployments"]:
        deployment["resources"]["runtime_memory"]["provenance"] = json.dumps(
            {"schema_version": "aisimulate-onboarding-runtime-probe/v99"}
        )
    with pytest.raises(ValueError, match="unsupported onboarding runtime probe version"):
        SmartSearchConfig(search_space={**raw, "fpm_profile": malformed}, workload=workload)
    raw["deployment_mode"] = ["disagg"]
    with pytest.raises(ValueError, match="transfer_bytes_per_block"):
        enumerate_branches(SmartSearchConfig(search_space=raw, workload=workload), max_seq_len=2048)


def test_mixed_search_rejects_a_malformed_reachable_worker_even_with_unequal_tp(
    grouped_case,
):
    from aisim.sweeper.config import SmartSearchConfig

    original, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(original))
    prefill, decode = profile["deployments"]
    aggregate = {**deepcopy(prefill), "worker_type": "aggregated"}
    profile["deployments"] = [
        {**prefill, "worker_type": "prefill"},
        {**decode, "worker_type": "decode"},
        aggregate,
    ]
    prefill["resources"]["runtime_memory"].update(
        model_dtype="half",
        provenance=json.dumps({"runtime_settings": {"model_config": {"dtype": "bfloat16"}}}),
    )
    raw = {
        **_pd_search(profile, root),
        "deployment_mode": ["agg", "disagg"],
        "agg_max_num_batched_tokens": [128],
        "agg_max_num_seqs": [4],
        "agg_enable_prefix_caching": False,
        "decode_enable_prefix_caching": False,
        "context_length": 128,
    }
    with pytest.raises(ValueError, match="model_dtype"):
        SmartSearchConfig(search_space=raw, workload=Workload(isl=32, osl=1, concurrency=1, request_count=1))


def test_full_worker_roster_requires_every_tp_rank_of_an_observed_dp_pool():
    from aisim import _runtime

    config = {"parallel_config": {"tensor_parallel_size": 2}}
    entry = {
        "source": "vllm_initialized_cache",
        "plan_sha256": "plan",
        "runtime_settings": config,
        "artifacts": [],
    }
    for kind, rank in [("scheduler", 0), ("worker", 0), ("worker", 1)]:
        row = {"kind": kind, "phase": "prefill", "dp_rank": 0, "resolved_config": config}
        if kind == "worker":
            row["tp_rank"] = rank
        entry["artifacts"].append({"evidence": row})
    assert len(json.loads(_runtime.nixl_worker_observations(json.dumps(entry)))) == 2
    entry["artifacts"].pop()
    with pytest.raises(ValueError, match="worker roster"):
        _runtime.nixl_worker_observations(json.dumps(entry))


def test_grouped_worker_observations_accepts_omission_and_requires_an_array_when_present():
    from aisim import _runtime

    def read(doc):
        return _runtime.GroupedPdObservation("prefill", (json.dumps(doc), None, "auto"))

    assert read({}) and read({"worker_observations": []})
    for invalid in ({}, 3, None):
        with pytest.raises(ValueError, match="worker_observations must be an array"):
            read({"worker_observations": invalid})


def test_unpinned_pd_search_keeps_pairs_with_observed_transfer_sizes(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    profile = _with_transfer_markers(profile)
    for row in profile["deployments"]:
        if row["tp"] == 1:
            del row["resources"]["cache_groups"][0]["transfer_bytes_per_block"]
    config = SmartSearchConfig(
        search_space=_pd_search(profile, root), workload=Workload(isl=32, osl=1, concurrency=1, request_count=1)
    )
    pairs = [p for branch in enumerate_branches(config) for p in branch.parallel_configs]
    assert {(p.prefill.shape.tp, p.decode.shape.tp) for p in pairs} == {(2, 2)}


def test_grouped_pd_recommendation_enumerates_equal_tp_pairs(grouped_case):
    from aisim.recommend import recommendation_to_sweeper
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    profile = _with_transfer_markers(profile)
    tensor, dep = profile["deployments"]
    # The role-tagged deployments at tensor 2 pair. The DEP deployment serves only decode workers and pairs with none.
    profile["deployments"] = [
        {**deepcopy(tensor), "worker_type": "prefill"},
        {**tensor, "worker_type": "decode"},
        {**dep, "worker_type": "decode"},
    ]
    raw = _pd_prediction(profile, root, bandwidth=1.0)
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = {"preset": "default"}
    raw["optimization"] = {"constraints": {"max_candidate_gpus": 4}}
    branches = enumerate_branches(recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw)))
    assert [branch.deployment_mode for branch in branches] == ["disagg"]
    candidates = branches[0].parallel_configs
    assert candidates
    assert all(candidate.prefill.shape.tp == candidate.decode.shape.tp == 2 for candidate in candidates)


def test_grouped_search_checks_incompatible_deployments_before_creating_replica_pairs(grouped_case, monkeypatch):
    from aisim.fpm_profile import load_fpm_profile
    from aisim.sweeper import model_hw

    profile, _ = grouped_case
    deployment = {**_with_transfer_markers(profile)["deployments"][0], "tp": 1, "moe_tp": 1}
    profile["deployments"] = [
        {**deployment, "worker_type": "prefill"},
        {**deployment, "worker_type": "decode", "kv_cache_dtype": "int8"},
    ]

    def unexpected_pair(**kwargs):
        pytest.fail("created a replica pair for incompatible cache dtypes")

    monkeypatch.setattr(model_hw, "DisaggParallelConfig", unexpected_pair)
    with pytest.raises(model_hw.NoViableParallelConfig, match="matching kv_cache_dtype"):
        model_hw._profile_parallel_configs(
            load_fpm_profile(profile),
            hardware_sku="h200_sxm",
            backend="vllm",
            backend_version="0.31.0",
            gpu_budget=512,
            min_gpu_budget=None,
            deployment_mode="disagg",
        )


def test_linear_pd_search_shares_decode_replicas_and_constructs_only_in_budget(grouped_case, monkeypatch):
    from aisim.fpm_profile import load_fpm_profile
    from aisim.sweeper import model_hw

    profile = _mixed_profile(grouped_case[0])
    profile["deployments"] = [{**profile["deployments"][0], "tp": 1, "moe_tp": 1}]
    options = dict(
        hardware_sku="h200_sxm",
        backend="vllm",
        backend_version="0.25.1",
        gpu_budget=512,
        deployment_mode="disagg",
    )
    profile = load_fpm_profile(profile)
    pairs = model_hw._profile_parallel_configs(profile, min_gpu_budget=None, **options)
    assert len(pairs) == 512 * 511 // 2
    assert len({id(pair.decode) for pair in pairs}) == 511
    constructor = model_hw.DisaggParallelConfig

    def in_budget(prefill, decode):
        assert prefill.total_gpus + decode.total_gpus == 512
        return constructor(prefill, decode)

    monkeypatch.setattr(model_hw, "DisaggParallelConfig", in_budget)
    pairs = model_hw._profile_parallel_configs(profile, min_gpu_budget=512, **options)
    assert [(pair.prefill.replicas, pair.decode.replicas) for pair in pairs] == [(p, 512 - p) for p in range(1, 512)]


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize(
    "case, error",
    [
        ("valid", None),
        ("tp", "equal tensor parallelism and identical cache groups"),
        ("dtype", "matching kv_cache_dtype"),
        ("backend", "matching attention_backend"),
        ("model_dtype", "matching model_dtype"),
        ("same_model_dtype", None),
        ("markers", "transfer_bytes_per_block"),
        ("version", "vLLM 0.31.0"),
        ("runtime_version", "runtime_memory.runtime_framework_version"),
        ("ring", "blocks_per_request=1"),
        ("window", "sliding-window attention group"),
        ("full", "one block_size_tokens"),
    ],
)
def test_direct_grouped_pd_parallel_configs(grouped_case, pinned, case, error):
    from aisim.sweeper.parallel_enum import (
        DisaggParallelConfig,
        ParallelShape,
        ReplicaParallelConfig,
    )

    profile, root = grouped_case
    version = "0.34.0" if case == "version" else "0.32.0"
    if case in {"runtime_version", "model_dtype", "same_model_dtype"}:
        profile = _with_prefix_evidence(profile, version=version)
    profile = _with_transfer_markers(profile, version=version)
    tensor, dep = profile["deployments"]
    prefill = {**tensor, "worker_type": "prefill", "attention_backend": "flashinfer"}
    decode = {**deepcopy(dep if case == "tp" else prefill), "worker_type": "decode"}
    if case == "dtype":
        decode["kv_cache_dtype"] = "int8"
    if case == "backend":
        decode["attention_backend"] = "fa3"
    if case in {"model_dtype", "same_model_dtype"}:
        for deployment in (prefill, decode):
            deployment["kv_cache_dtype"] = deployment["fmha_quant_mode"] = "fp8"
        prefill["resources"]["runtime_memory"]["model_dtype"] = "torch.bfloat16"
        measured_dtype = "torch.float16" if case == "model_dtype" else "bf16"
        observed = json.dumps({"runtime_settings": {"model_config": {"dtype": measured_dtype}}})
        decode["resources"]["runtime_memory"]["provenance"] = json.dumps(
            {"cell_observations": [{"runtime_memory": {"provenance": observed}}]}
        )
    if case == "runtime_version":
        decode["resources"]["runtime_memory"]["runtime_framework_version"] = "0.33.0"
    profile["deployments"] = [prefill, decode]
    for deployment in profile["deployments"]:
        groups = deployment["resources"]["cache_groups"]
        if case == "markers":
            del groups[0]["transfer_bytes_per_block"]
        elif case == "ring":
            groups.append(
                {
                    **_STATE_GROUP,
                    "prefix_cacheable": False,
                    "blocks_per_request": 4,
                    "transfer_bytes_per_block": 64,
                }
            )
        elif case == "window":
            groups[1]["prefix_cacheable"] = False
        elif case == "full":
            groups.append({**groups[0], "name": "other_full", "block_size_tokens": 16})
    tensor_rank = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), 1)
    dep_rank = ReplicaParallelConfig(ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2), 1)
    pair = DisaggParallelConfig(tensor_rank, dep_rank if case == "tp" else tensor_rank)
    kwargs = dict(
        gpu_budget=4,
        deployment_mode="disagg",
        prefill_enable_prefix_caching=False,
        backend="vllm",
        backend_version=version,
        fpm_profile=profile,
        systems_paths=[str(root)],
        max_seq_len=128,
        max_num_tokens=128,
        max_batch_size=4,
        candidate_configs=[pair] if pinned else None,
    )
    if error is None:
        assert parallel_configs_for(profile["model"], "h200_sxm", **kwargs) == [pair]
    else:
        with pytest.raises(ValueError, match=error):
            parallel_configs_for(profile["model"], "h200_sxm", **kwargs)


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize(
    "flags,cold_role,refused",
    [
        ({}, "prefill", "prefill"),
        ({"prefill": False, "decode": False}, "prefill", None),
        ({"prefill": True, "decode": False}, "prefill", "prefill"),
        ({"prefill": False, "decode": True}, "decode", "decode"),
        ({"prefill": True, "decode": True}, "decode", "decode"),
        ({"prefill": False, "decode": True}, "prefill", None),
        ({"prefill": True, "decode": False}, "decode", None),
        ({"prefill": True, "decode": True}, None, None),
    ],
)
def test_direct_grouped_pd_prefix_policy_checks_each_role(grouped_case, pinned, flags, cold_role, refused):
    from aisim.sweeper.parallel_enum import (
        DisaggParallelConfig,
        ParallelShape,
        ReplicaParallelConfig,
    )

    profile, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(profile))
    tensor = profile["deployments"][0]
    profile["deployments"] = [{**deepcopy(tensor), "worker_type": role} for role in ("prefill", "decode")]
    for row in profile["deployments"]:
        if row["worker_type"] == cold_role:
            memory = row["resources"]["runtime_memory"]
            memory.update(enable_prefix_caching=False, mamba_cache_mode="none")
            memory.pop("hash_block_size_tokens")
    rank = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), 1)
    pair = DisaggParallelConfig(rank, rank)

    def candidates(role=None):
        candidate = rank if role else pair
        return parallel_configs_for(
            profile["model"],
            "h200_sxm",
            deployment_mode="agg" if role else "disagg",
            worker_type=role or "aggregated",
            backend="vllm",
            backend_version="0.31.0",
            gpu_budget=candidate.total_gpus,
            max_seq_len=128,
            max_num_tokens=128,
            max_batch_size=4,
            fpm_profile=profile,
            systems_paths=[str(root)],
            candidate_configs=[candidate] if pinned else None,
            **{f"{role}_enable_prefix_caching": value for role, value in flags.items()},
        )

    if refused:
        for role in (None, refused):
            with pytest.raises(ValueError, match=f"{refused}_enable_prefix_caching=false for cold replay"):
                candidates(role)
    else:
        assert candidates() == [pair]
        assert candidates("prefill") == candidates("decode") == [rank]


def test_cold_prefill_does_not_hide_invalid_warm_decode_budget(grouped_case):
    profile, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(profile))
    profile["architecture"] = "Glm5NextForConditionalGeneration"
    shared = profile["deployments"][0]
    prefill, decode = ({**deepcopy(shared), "worker_type": role} for role in ("prefill", "decode"))
    profile["deployments"] = [prefill, decode]
    prefill_memory = prefill["resources"]["runtime_memory"]
    prefill_memory.update(enable_prefix_caching=False, mamba_cache_mode="none")
    prefill_memory.pop("hash_block_size_tokens")
    decode["resources"]["max_num_tokens"] = 130
    with pytest.raises(ValueError, match="max_batched_tokens.*multiples of 4") as error:
        parallel_configs_for(
            profile["model"],
            "h200_sxm",
            backend="vllm",
            backend_version="0.31.0",
            deployment_mode="disagg",
            gpu_budget=4,
            max_seq_len=128,
            max_num_tokens=128,
            max_batch_size=4,
            fpm_profile=profile,
            systems_paths=[str(root)],
            prefill_enable_prefix_caching=True,
            decode_enable_prefix_caching=True,
        )
    assert "cold replay" not in str(error.value)


@pytest.mark.parametrize("modes", [["agg", "disagg"], ["disagg", "agg"]])
@pytest.mark.parametrize("warm", ["agg", "prefill"])
def test_warm_exhaustion_leaves_feasible_modes(grouped_case, modes, warm):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    source, root = grouped_case
    profile = _with_transfer_markers(source)
    _write_timings(root, profile, version="0.31.0")
    search = {
        **_pd_search(profile, root),
        "deployment_mode": modes,
        "agg_enable_prefix_caching": warm == "agg",
        "agg_max_num_batched_tokens": [128],
        "agg_max_num_seqs": [4],
        "prefill_enable_prefix_caching": warm == "prefill",
    }
    smart = SmartSearchConfig(
        search_space=search,
        workload=Workload(isl=128, osl=2, concurrency=1, request_count=2),
    )
    with pytest.warns(UserWarning, match=f"{warm}_enable_prefix_caching=false"):
        branches = enumerate_branches(smart, max_seq_len=128)
    assert [branch.deployment_mode for branch in branches] == ["agg" if warm == "prefill" else "disagg"]


@pytest.mark.parametrize("modes", [["agg", "disagg"], ["disagg", "agg"]])
@pytest.mark.parametrize("window", [False, True])
def test_aggregate_group_without_warm_support_preserves_cold_pd(grouped_case, modes, window):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    source, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(source))
    row = profile["deployments"][0]
    profile["deployments"] = [{**deepcopy(row), "worker_type": role} for role in ("aggregated", "prefill", "decode")]
    agg_group = profile["deployments"][0]["resources"]["cache_groups"][0]
    if window:
        agg_group.update(sliding_window=128, prefix_cacheable=False)
    else:
        del agg_group["prefix_cacheable"]
    _write_timings(root, profile, version="0.31.0")
    search = {
        **_pd_search(profile, root),
        "deployment_mode": modes,
        "agg_enable_prefix_caching": True,
        "agg_max_num_batched_tokens": [128],
        "agg_max_num_seqs": [4],
    }
    smart = SmartSearchConfig(search_space=search, workload=Workload(isl=128, osl=2, concurrency=1, request_count=2))
    with pytest.warns(UserWarning, match="agg.*skipped"):
        branches = enumerate_branches(smart, max_seq_len=128)
    assert [branch.deployment_mode for branch in branches] == ["disagg"]


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_warm_pd_search_checks_transfer_evidence_before_warm_filter(grouped_case, role):
    from aisim.sweeper.config import SearchSpace

    source, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(source))
    cold = profile["deployments"][0]["resources"]
    del cold["runtime_memory"]["hash_block_size_tokens"]
    cold["runtime_memory"].update(enable_prefix_caching=False, mamba_cache_mode="none")
    del cold["cache_groups"][0]["transfer_bytes_per_block"]
    search = {**_pd_search(profile, root), f"{role}_enable_prefix_caching": True}
    with pytest.raises(ValueError, match="transfer_bytes_per_block"):
        SearchSpace.model_validate(search)
    pin = {"tp": 1, "attention_dp": 2, "moe_ep": 2}
    SearchSpace.model_validate(
        {
            **search,
            "parallel_configs_by_mode": {"disagg": [{"prefill": pin, "decode": pin}]},
        }
    )


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_single_role_checks_only_reachable_replica_counts(grouped_case, role):
    source, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(source, version="0.32.0"), version="0.32.0")
    row = profile["deployments"][0]
    row["tp"] = row["moe_tp"] = 4
    row["resources"]["runtime_memory"]["provenance"] = json.dumps({"runtime": {"version": "0.32.0+cu130"}})
    _write_timings(root, profile, version="0.32.0")

    def search(budget):
        return parallel_configs_for(
            profile["model"],
            "h200_sxm",
            deployment_mode="agg",
            worker_type=role,
            backend="vllm",
            backend_version="0.32.0",
            gpu_budget=budget,
            min_gpu_budget=budget,
            max_seq_len=128,
            max_num_tokens=128,
            max_batch_size=4,
            fpm_profile=profile,
            systems_paths=[str(root)],
            **{f"{role}_enable_prefix_caching": True},
        )

    (allowed,) = search(6)
    assert (allowed.shape.tp, allowed.shape.dp, allowed.replicas) == (1, 2, 3)
    with pytest.raises(ValueError, match="cu130"):
        search(4)
    del row["resources"]["cache_groups"][0]["transfer_bytes_per_block"]
    row["resources"]["runtime_memory"]["provenance"] = "operator capture"
    with pytest.raises(ValueError, match="transfer_bytes_per_block"):
        search(4)
    assert search(6) == [allowed]


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    "runtime_version,hash_block",
    [("0.31.0", None), ("0.31.0+cu130", None), ("0.31.0+cu130", 3), ("0.31.0+cu130", "unequal_pages")],
)
def test_warm_grouped_pd_search_keeps_the_supported_shape(grouped_case, role, runtime_version, hash_block):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(profile))
    cold, warm = profile["deployments"]
    memory = cold["resources"]["runtime_memory"]
    memory["runtime_framework_version"] = runtime_version
    if hash_block is None:
        memory.update(enable_prefix_caching=False, mamba_cache_mode="none")
        memory.pop("hash_block_size_tokens")
    elif hash_block == "unequal_pages":
        cold["resources"]["cache_groups"][1]["page_size_bytes"] *= 2
    else:
        memory["hash_block_size_tokens"] = hash_block
    _write_timings(root, profile, version="0.31.0")
    search = {
        **_pd_search(profile, root),
        "prefill_enable_prefix_caching": role == "prefill",
        "decode_enable_prefix_caching": role == "decode",
    }

    def recommend(*rows):
        choices = dict(search)
        if rows:
            pins = [
                {"tp": row["tp"], "attention_dp": row["dp"], "moe_tp": row["moe_tp"], "moe_ep": row["moe_ep"]}
                for row in rows
            ]
            choices["parallel_configs_by_mode"] = {"disagg": [{"prefill": p, "decode": p} for p in pins]}
        smart = SmartSearchConfig(
            search_space=choices, workload=Workload(isl=128, osl=2, concurrency=1, request_count=2)
        )
        (branch,) = enumerate_branches(smart, max_seq_len=128)
        return branch.parallel_configs

    (pair,) = recommend()
    assert pair.prefill.shape.tp == pair.decode.shape.tp == warm["tp"]
    assert recommend(warm) == (pair,)
    with pytest.raises(
        NoViableParallelConfig, match="pinned parallel_configs are legal/KV-feasible for no configured backend"
    ):
        recommend(warm, cold)


@pytest.mark.parametrize("warm_role", ["prefill", "decode"])
@pytest.mark.parametrize(
    "version,field,peer",
    [
        ("0.31.0", "kv_cache_dtype", "bfloat16"),
        ("0.32.0", "attention_backend", "FLASHINFER"),
        ("0.33.0", "runtime_framework_version", "0.33.0+cu131"),
        ("0.32.0", "model_dtype", "half"),
    ],
)
def test_warm_grouped_pd_search_compares_transfer_peers_before_installed_build(
    grouped_case, warm_role, version, field, peer
):
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(original, version=version), version=version)
    _write_timings(root, profile, version=version)
    tensor, dep = profile["deployments"]
    sender, receiver = ({**deepcopy(tensor), "worker_type": role} for role in ("prefill", "decode"))
    profile["deployments"] = [sender, receiver, dep]
    for row in (sender, receiver):
        row["attention_backend"] = "FLASH_ATTN"
        row["resources"]["runtime_memory"].update(runtime_framework_version=version + "+cu130", model_dtype="bf16")
    settings = receiver if field in receiver else receiver["resources"]["runtime_memory"]
    matching = settings[field]
    settings[field] = peer
    flags = {f"{role}_enable_prefix_caching": role == warm_role for role in ("prefill", "decode")}
    cold = dict.fromkeys(flags, False)

    def recommendation(flags):
        search = {**_pd_search(profile, root), **flags}
        smart = SmartSearchConfig(
            search_space=search, workload=Workload(isl=128, osl=2, concurrency=1, request_count=2)
        )
        (branch,) = enumerate_branches(smart, max_seq_len=128)
        return branch.parallel_configs

    def standalone(flags):
        return parallel_configs_for(
            profile["model"],
            "h200_sxm",
            gpu_budget=4,
            deployment_mode="disagg",
            backend="vllm",
            backend_version=version,
            fpm_profile=profile,
            systems_paths=[str(root)],
            max_seq_len=128,
            max_num_tokens=128,
            max_batch_size=4,
            **flags,
        )

    for candidates in (recommendation, standalone):
        assert {(p.prefill.shape.tp, p.decode.shape.tp) for p in candidates(flags)} == {(1, 1)}
        assert {(p.prefill.shape.tp, p.decode.shape.tp) for p in candidates(cold)} == {(1, 1)}

    prediction = _pd_prediction(profile, root)
    prediction["engine"]["context_length"] = 1024
    prediction["traffic"]["source"]["input_tokens"] = 128
    for role, rank in prediction["engine"]["workers"].items():
        rank["parallelism"] = {"tensor": 1, "attention_data": 2, "moe_tensor": 1, "moe_expert": 2}
        rank["kv_cache"]["prefix_caching"] = role == warm_role
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    assert EngineReplayRunnerFactory().create(0).run(spec).metrics["completed_requests"] == 2

    # A contradiction inside the worker receipt is intrinsic even when another pair is eligible.
    if field == "kv_cache_dtype":
        memory = sender["resources"]["runtime_memory"]
        previous = memory["provenance"]
        memory["provenance"] = json.dumps(
            {
                "artifacts": [
                    {"evidence": {"kind": "worker", "phase": "prefill", "runtime": {"version": version + "+cu131"}}}
                ]
            }
        )
        for candidates in (recommendation, standalone):
            with pytest.raises(ValueError, match="vllm_version|runtime_framework_version"):
                candidates(flags)
        memory["provenance"] = previous

    # Matching local builds can transfer cold; enabling the modeled warm feature still requires the exact release.
    settings[field] = matching
    for candidates in (recommendation, standalone):
        assert {(p.prefill.shape.tp, p.decode.shape.tp) for p in candidates(cold)} == {(1, 1), (2, 2)}
        with pytest.raises(ValueError, match="runtime_framework_version.*cu130"):
            candidates(flags)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    "text, archived, error",
    [
        ('{"schema_version":"aisimulate-onboarding-runtime-probe/v2"', True, "structured runtime memory provenance"),
        ('{"schema_version":"aisimulate-onboarding-runtime-probe/v2"}', True, "missing its NIXL observation"),
        (" \ufeff[", False, "structured runtime memory provenance"),
        (' \ufeff{"runtime_settings":{"model_config":{"dtype":"torch.float16"}}}', False, "matching model_dtype"),
        ('\ufeff{"runtime_settings":{"model_config":{"dtype":"torch.bfloat16"}}}', True, None),
        ("historical worker memory log", True, None),
        ("[archived] operator note", True, None),
        ('[{"note":"archived"}]', True, "structured runtime memory provenance"),
    ],
)
def test_grouped_pd_runtime_provenance_reaches_predict_and_search(
    grouped_case, tmp_path, capsys, role, text, archived, error
):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(original))
    row = profile["deployments"][0]
    profile["deployments"] = [row]
    _write_timings(root, profile, version="0.31.0")
    profile["deployments"] = [dict(deepcopy(row), worker_type=phase) for phase in ("prefill", "decode")]
    for deployment in profile["deployments"]:
        provenance = json.dumps({"runtime_settings": {"model_config": {"dtype": "torch.bfloat16"}}})
        if deployment["worker_type"] == role:
            provenance = text
            if archived:
                provenance = json.dumps(
                    {
                        "schema_version": "aisimulate-onboarding-finalization/v1",
                        "cell_observations": [{"runtime_memory": {"provenance": text}}],
                    }
                )
        deployment["resources"]["runtime_memory"]["provenance"] = provenance
    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = 1024
    raw["traffic"]["source"]["input_tokens"] = 128
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "prediction"
    args = ["predict", "-c", str(path), "--output-dir", str(output)]

    def branches():
        search = SmartSearchConfig(
            search_space=_pd_search(profile, root), workload=Workload(isl=128, osl=2, request_count=2, concurrency=1)
        )
        return enumerate_branches(search, max_seq_len=1024)

    if error:
        with pytest.raises(SystemExit) as rejected:
            cli.main(args)
        assert rejected.value.code == 2
        assert error in capsys.readouterr().err
        with pytest.raises(ValueError, match=error):
            branches()
    else:
        assert cli.main(args) == 0
        assert json.loads((output / "prediction.json").read_text())["completed_requests"] == 2
        assert branches()[0].parallel_configs


@pytest.mark.parametrize("observed_role", ["prefill", "decode"])
@pytest.mark.parametrize("finalized", [False, True])
def test_grouped_pd_checks_dtype_when_only_one_role_has_runtime_memory(grouped_case, observed_role, finalized):
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.search_space import _fpm_parallel_configs

    original, root = grouped_case
    version = "0.32.0"
    profile = _with_transfer_markers(_with_prefix_evidence(original, version=version), version=version)
    measured = profile["deployments"][0]
    profile["deployments"] = [measured]
    _write_timings(root, profile, version=version)
    peer = deepcopy(measured)
    peer["worker_type"] = "decode" if observed_role == "prefill" else "prefill"
    del peer["resources"]["runtime_memory"]
    for field in ("weights_bytes", "activations_bytes", "runtime_overhead_bytes", "comm_overhead_bytes"):
        peer["resources"][field] = original["deployments"][0]["resources"][field]
    measured["worker_type"] = observed_role
    profile["deployments"].append(peer)
    observation = json.dumps({"runtime_settings": {"model_config": {"dtype": "torch.bfloat16"}}})
    if finalized:
        observation = json.dumps({"cell_observations": [{"runtime_memory": {"provenance": observation}}]})
    memory = measured["resources"]["runtime_memory"]
    memory.update(provenance=observation, model_dtype="bf16")
    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = 1024
    raw["traffic"]["source"]["input_tokens"] = 128
    search = _pd_search(profile, root)
    rank = {"tp": 2, "moe_tp": 2}
    pinned = {**search, "parallel_configs_by_mode": {"disagg": [{"prefill": rank, "decode": rank}]}}

    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    assert EngineReplayRunnerFactory().create(0).run(spec).metrics["completed_requests"] == 2
    for request in (search, pinned):
        assert len(_fpm_parallel_configs(SearchSpace.model_validate(request), "disagg")) == 1

    def single(warm=False):
        return parallel_configs_for(
            profile["model"],
            "h200_sxm",
            gpu_budget=2,
            deployment_mode="agg",
            worker_type=observed_role,
            backend="vllm",
            backend_version=version,
            fpm_profile=profile,
            systems_paths=[str(root)],
            max_seq_len=128,
            max_num_tokens=128,
            max_batch_size=4,
            **{f"{observed_role}_enable_prefix_caching": warm},
        )

    assert single()
    memory["model_dtype"] = "float16"
    with pytest.raises(ValueError, match="model_dtype conflicts with observed runtime settings"):
        CorePredictionConfig.model_validate(raw)
    for request in (search, pinned):
        with pytest.raises(ValueError, match="model_dtype conflicts with observed runtime settings"):
            _fpm_parallel_configs(SearchSpace.model_validate(request), "disagg")

    with pytest.raises(ValueError, match="model_dtype conflicts with observed runtime settings"):
        single()
    memory.update(model_dtype="bfloat16", provenance=json.dumps({"runtime": {"version": version + "+cu130"}}))
    memory.pop("runtime_framework_version", None)
    assert single()
    with pytest.raises(ValueError, match="observed vllm_version.*cu130"):
        single(warm=True)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    "identity",
    [
        "unbound_other",
        "bound_other",
        "mount",
        "snapshot",
        "legacy_named",
        "legacy_absolute",
    ],
)
def test_grouped_pd_binds_selected_model_to_either_worker(grouped_case, tmp_path, monkeypatch, role, identity):
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.search_space import _fpm_parallel_configs

    profile, root = grouped_case
    monkeypatch.chdir(tmp_path)
    model = str(tmp_path / "controller/model") if identity == "legacy_absolute" else "org/declared"
    checkpoint = tmp_path / model
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_bytes((Path(profile["model"]) / "config.json").read_bytes())
    profile["model"] = model
    version = "0.32.0"
    profile = _with_transfer_markers(_with_prefix_evidence(profile, version=version), version=version)
    measured = profile["deployments"][0]
    _write_timings(root, {**profile, "deployments": [measured]}, version=version)
    profile["deployments"] = [dict(deepcopy(measured), worker_type=phase) for phase in ("prefill", "decode")]
    worker = next(row for row in profile["deployments"] if row["worker_type"] == role)
    actual = "org/other"
    source = {}
    if identity in ("legacy_named", "legacy_absolute"):
        actual = "/old-worker-mount/model"
    elif identity in ("mount", "bound_other"):
        actual = "/cache/checkpoint"
        source["launch"] = {
            "identity": {"model": model if identity == "mount" else "org/other"},
            "deployment": {
                "executor": "kubernetes",
                "model_cache": "models:/cache:checkpoint",
            },
        }
    elif identity == "snapshot":
        revision = "a" * 40
        actual = f"/cache/models--org--declared/snapshots/{revision}"
        source["launch"] = {"identity": {"model": model, "model_revision": revision}}
    source["runtime_settings"] = {"model_config": {"model": actual}}
    worker["resources"]["runtime_memory"]["provenance"] = json.dumps(source)
    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = 1024
    raw["traffic"]["source"]["input_tokens"] = 128
    search = _pd_search(profile, root)
    if identity in ("mount", "snapshot", "legacy_named", "legacy_absolute"):
        spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
        assert EngineReplayRunnerFactory().create(0).run(spec).metrics["completed_requests"] == 2
        assert _fpm_parallel_configs(SearchSpace.model_validate(search), "disagg")
    else:
        with pytest.raises(ValueError, match="must match the observed model"):
            CorePredictionConfig.model_validate(raw)
        with pytest.raises(ValueError, match="must match the observed model"):
            _fpm_parallel_configs(SearchSpace.model_validate(search), "disagg")


@pytest.mark.parametrize("captured_role", ["prefill", "decode"])
def test_grouped_checkpoint_uses_initialized_geometry_after_file_replacement(tmp_path, captured_role):
    from aisim import _runtime

    path = tmp_path / "config.json"
    hf = {
        "model_type": "qwen2_vl",
        "auto_map": {},
        "architectures": ["Qwen2VLForConditionalGeneration"],
        "text_config": {"model_type": "qwen2", "num_attention_heads": 8, "hidden_size": 512, "num_key_value_heads": 8},
    }
    data = json.dumps(hf).encode()
    reference = {"model_config": {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}}
    resolved = {
        "model_type": "qwen2_vl",
        "architectures": hf["architectures"],
        "head_size": 64,
        "total_num_kv_heads": 8,
        "total_num_hidden_layers": 1,
    }

    def requirement(model, width):
        peer = {"model_arch_config": {"head_size": width}}
        p, d = [
            _runtime.GroupedPdObservation(
                phase,
                (
                    json.dumps(
                        {
                            "runtime_settings": {"model_config": model if phase == captured_role else peer},
                            "launch": reference if phase == captured_role else {},
                        }
                    ),
                    None,
                    "auto",
                ),
            )
            for phase in ("prefill", "decode")
        ]
        return p.requirement(d)

    for contents in (data, None, b"{}"):
        if contents is None:
            path.unlink()
        else:
            path.write_bytes(contents)
        for model in (
            {"hf_config": hf, "hf_overrides": {"model_type": "qwen2_vl"}, "trust_remote_code": False},
            {"hf_config": hf, "hf_overrides": {"auto_map": {}}, "trust_remote_code": False},
            {"hf_config": hf, "hf_overrides": {"auto_map": {}}},
        ):
            assert requirement(model, 64) is None
            assert "head_size" in requirement(model, 128)
        converter_only = {"model_arch_config": resolved, "hf_overrides": {}}
        if contents == b"{}":
            with pytest.raises(ValueError, match="checkpoint config digest"):
                requirement(converter_only, 64)
        else:
            assert requirement(converter_only, 64) is None
            assert "head_size" in requirement(converter_only, 128)
        if contents == b"{}":
            trusted = {**hf, "auto_map": {"AutoConfig": "custom.Config"}}
            with pytest.raises(ValueError, match="checkpoint config digest"):
                requirement(
                    {
                        "hf_config": trusted,
                        "hf_overrides": {"auto_map": trusted["auto_map"]},
                        "trust_remote_code": True,
                    },
                    64,
                )
        sparse = {"hf_overrides": {}}
        if contents == b"{}":
            with pytest.raises(ValueError, match="checkpoint config digest"):
                requirement(sparse, 64)
        else:
            assert requirement(sparse, 64) is None
            mismatch = requirement(sparse, 128)
            assert (mismatch is None) == (contents is None)


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
@pytest.mark.parametrize("packed_role", ["prefill", "decode"])
def test_grouped_push_compares_possible_backend_hashes(version, packed_role):
    from aisim import _runtime

    def requirement(peer_names, peer_layout=None, *, connector="NixlPushConnector", enforce=True):
        pair = []
        for phase in ("prefill", "decode"):
            packed = phase == packed_role
            transfer = {
                "kv_connector": connector,
                "kv_connector_extra_config": {"enforce_handshake_compat": enforce if phase == "prefill" else False},
            }
            worker = {
                "kind": "worker",
                "phase": phase,
                "runtime": {"name": "vllm", "version": version},
                "resolved_config": {"kv_transfer_config": transfer},
            }
            names = ["FLASHINFER", "FLASH_ATTN"] if packed else peer_names
            layout = "BLHNC" if packed else peer_layout
            if names is not None:
                worker["attention_backend"] = names
            if layout is not None:
                worker["cache"] = {"kv_cache_layout": layout}
            pair.append(
                _runtime.GroupedPdObservation(phase, (json.dumps({"artifacts": [{"evidence": worker}]}), None, "auto"))
            )
        return pair[0].requirement(pair[1])

    for different in (["FLASH_ATTN"], ["FLASH_ATTN", "TRITON_ATTN"]):
        assert "attention_backend" in requirement(different)
        assert requirement(different, enforce=False) is None
        assert requirement(different, connector="NixlPullConnector") is None
    assert requirement(["FLASH_ATTN", "FLASHINFER"]) is None
    assert requirement(None) is None


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0", "0.33.0+cu130"])
def test_grouped_push_uses_the_layout_broadcast_to_identified_tp_workers(version):
    from aisim import _runtime

    def requirement(change=None, *, layout="BLHNC", compact=False, runtime_version=version):
        pair = []
        for phase, extra in (("prefill", "FLASHINFER"), ("decode", "TRITON_ATTN")):
            common = {
                "kind": "worker",
                "configuration": "tp2",
                "attempt_id": phase,
                "bundle_sha256": "a" * 64,
                "phase": phase,
                "dp_rank": 0,
                "runtime": {"version": runtime_version},
                "resolved_config": {"kv_transfer_config": {"kv_connector": "NixlPushConnector"}},
            }
            sibling = {**common, "tp_rank": 0, "cache": {"kv_cache_layout": layout}}
            target = {
                **common,
                "tp_rank": 1,
                "attention_backend": ["FLASH_ATTN", extra],
            }
            if change:
                sibling.update(change)
            evidence = {"artifacts": [{"evidence": row} for row in (target, sibling)]}
            if compact:
                evidence = {"worker_observations": json.loads(_runtime.nixl_worker_observations(json.dumps(evidence)))}
            pair.append(_runtime.GroupedPdObservation(phase, (json.dumps(evidence), None, "auto")))
        return pair[0].requirement(pair[1])

    for other_version in ("0.33.1", version + ".different"):
        with pytest.raises(ValueError, match="vllm_version conflicts"):
            requirement({"runtime": {"version": other_version}, "tp_rank": None})
    for compact in (False, True):
        assert "attention_backend" in requirement(compact=compact)
        assert requirement(layout="LBNHC", compact=compact) is None
        assert "attention_backend" in requirement({"tp_rank": None}, compact=compact)
        assert requirement({"tp_rank": None}, compact=compact, runtime_version="0.30.0") is None
        for unrelated in (
            {"attempt_id": "other", "tp_rank": None},
            {"attempt_id": "other"},
            {"phase": None},
            {"dp_rank": None},
            {"runtime": {}, "attempt_id": "other"},
        ):
            assert requirement(unrelated, compact=compact) is None
        # The executor identity links this worker to the sibling's installed release.
        assert "attention_backend" in requirement({"runtime": {}}, compact=compact)
        assert requirement({"runtime": {}}, compact=compact, runtime_version=None) is None
        assert requirement({"runtime": {}}, compact=compact, runtime_version="0.30.0") is None


@pytest.mark.parametrize(
    ("release_source", "second_layout", "phased", "row_label", "conflict"),
    [
        ("cell", "NHD", False, None, True),
        ("cell", "NHD", True, None, True),
        ("raw", "NHD", False, None, True),
        ("cell", "HND", False, None, False),
        ("other_cell", "NHD", False, None, False),
        ("missing", "NHD", False, None, False),
        ("cell", "NHD", False, "unknown", True),
        ("cell", "NHD", False, "0.30.0", True),
        ("missing", "NHD", False, "0.33.0", False),
    ],
)
def test_grouped_pd_uses_the_release_of_the_cell_that_contains_the_workers(
    grouped_case, release_source, second_layout, phased, row_label, conflict
):
    original, root = grouped_case
    version = "0.33.0"
    profile = _with_transfer_markers(_with_prefix_evidence(original, version=version), version=version)
    template = profile["deployments"][0]
    profile["deployments"] = [dict(deepcopy(template), worker_type=role) for role in ("prefill", "decode")]
    common = {
        "kind": "worker",
        "configuration": "tp2",
        "attempt_id": "a",
        "bundle_sha256": "1" * 64,
        "phase": "prefill",
        "dp_rank": 0,
    }
    if row_label is not None:
        common["backend_version"] = row_label
    workers = [
        {**common, "cache": {"kv_cache_layout": "HND"}},
        {**common, "tp_rank": 1, "cache": {"kv_cache_layout": second_layout}},
    ]
    capture = {"artifacts": [{"evidence": worker} for worker in workers]}
    if release_source == "raw":
        capture["runtime"] = {"version": version}
    provenance = {"phases": {"prefill": capture}} if phased else capture
    cell_memory = {"provenance": json.dumps(provenance)}
    cells = [{"runtime_memory": cell_memory}]
    if release_source == "cell":
        cell_memory["runtime_framework_version"] = version
    elif release_source == "other_cell":
        cells.insert(0, {"runtime_memory": {"runtime_framework_version": version}})
    prefill = profile["deployments"][0]["resources"]["runtime_memory"]
    prefill["provenance"] = json.dumps(
        {"schema_version": "aisimulate-onboarding-finalization/v1", "cell_observations": cells}
    )
    config = _pd_prediction(profile, root)
    config["engine"]["context_length"] = 1024
    if conflict:
        with pytest.raises(ValueError, match="grouped kv_cache_layout conflicts"):
            CorePredictionConfig.model_validate(config)
    else:
        CorePredictionConfig.model_validate(config)


@pytest.mark.parametrize("form", ["raw", "compact", "historical"])
def test_grouped_push_every_dp_peer_at_a_tp_rank_needs_a_common_first_backend(form):
    from aisim import _runtime

    def observe(phase, backends):
        rows = [
            {
                "kind": "worker",
                "phase": phase,
                "tp_rank": 0,
                "dp_rank": dp,
                "attention_backend": names,
                "cache": {"kv_cache_layout": "LBHNC"},
                "resolved_config": {"kv_transfer_config": {"kv_connector": "NixlPushConnector"}},
            }
            for dp, names in enumerate(backends)
        ]
        data = {
            "source": "runtime_observations",
            "rank_capacities": [{"phase": phase} for _ in rows],
            "artifacts": [{"evidence": r} for r in rows],
        }
        if form != "raw":
            compact = json.loads(_runtime.nixl_worker_observations(json.dumps(data)))
            if form == "historical":
                for w in compact:
                    w.pop("recorded_backend_sets", None)
            del data["artifacts"]
            data["worker_observations"] = compact
        return _runtime.GroupedPdObservation(
            phase, (json.dumps(data), None, "auto"), ("bf16", None, None, len(rows)), 1
        )

    for names in (None, ["Fast", "FAST"]):
        d = observe("decode", [names])
        assert (observe("prefill", ["Fast", "FAST"]).requirement(d) is None) == (form == "historical")
        assert observe("prefill", ["Fast", "Fast"]).requirement(d) is None
        assert "attention_backend" in observe("prefill", ["Fast", "Foreign"]).requirement(d)


@pytest.mark.parametrize("missing", ["attempt_id", "bundle_sha256"])
def test_saved_worker_retains_its_own_installed_version_without_sibling_identity(missing):
    from aisim import _runtime

    shared = {
        "kind": "worker",
        "phase": "prefill",
        "configuration": "tp2",
        "attempt_id": "r1",
        "bundle_sha256": "1" * 64,
        "dp_rank": 0,
    }
    del shared[missing]
    workers = [{**shared, "tp_rank": 0, "runtime": {"name": "vllm", "version": "0.33.1"}}, {**shared, "tp_rank": 1}]
    rows = json.loads(_runtime.nixl_worker_observations(json.dumps({"artifacts": [{"evidence": w} for w in workers]})))
    assert {w["tp_rank"]: w.get("runtime_version") for w in rows} == {0: "0.33.1", 1: None}
    for row in rows:
        row.pop("runtime_version", None)
    old = json.loads(_runtime.nixl_worker_observations(json.dumps({"artifacts": [], "worker_observations": rows})))
    assert all("runtime_version" not in w for w in old)


@pytest.mark.parametrize("compact", [False, True])
def test_identified_dp_workers_need_a_common_backend_without_capacity_metadata(compact):
    from aisim import _runtime

    def observe(phase, backend_sets, *, record_tp=True, tp=1):
        workers = [
            {
                "kind": "worker",
                "phase": phase,
                "tp_rank": 0,
                "dp_rank": dp,
                "runtime": {"version": "0.33.0"},
                "attention_backend": names,
                "cache": {"kv_cache_layout": "LBHNC"},
                "resolved_config": {"kv_transfer_config": {"kv_connector": "NixlPushConnector"}},
            }
            for dp, names in enumerate(backend_sets)
        ]
        if not record_tp:
            for row in workers:
                del row["tp_rank"]
        entry = {"artifacts": [{"evidence": row} for row in workers]}
        if compact:
            entry = {"worker_observations": json.loads(_runtime.nixl_worker_observations(json.dumps(entry)))}
        return _runtime.GroupedPdObservation(
            phase, (json.dumps(entry), None, "auto"), ("bf16", None, None, len(workers)), tp
        )

    # Every pair shares a possible first name. All three must select the same one.
    prefill = observe("prefill", [["A", "B"], ["A", "C"]])
    assert "attention_backend" in prefill.requirement(observe("decode", [["B", "C"]]))
    assert prefill.requirement(observe("decode", [["A", "C"]])) is None
    for tp in (1, 2):
        p = observe("prefill", [["A", "B"], ["A", "C"]], record_tp=False, tp=tp)
        d = observe("decode", [["B", "C"]], record_tp=False, tp=tp)
        assert (p.requirement(d) is not None) == (tp == 1)


def test_grouped_packed_complete_worker_rosters_can_share_a_comma_key():
    from aisim import _runtime

    def measured(phase, names):
        worker = {
            "kind": "worker",
            "phase": phase,
            "tp_rank": 0,
            "dp_rank": 0,
            "attention_backend": names,
            "cache": {"kv_cache_layout": "BLHNC"},
            "resolved_config": {"kv_transfer_config": {"kv_connector": "NixlPushConnector"}},
        }
        evidence = {
            "source": "runtime_observations",
            "rank_capacities": [{"phase": phase}],
            "artifacts": [{"evidence": worker}],
        }
        return _runtime.GroupedPdObservation(phase, (json.dumps(evidence), None, "auto"), ("bf16", None, None, 1), 1)

    p = measured("prefill", ["Z", "a,b"])
    assert p.requirement(measured("decode", ["Z,a", "b"])) is None
    assert "attention_backend" in p.requirement(measured("decode", ["Z,a", "c"]))


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
@pytest.mark.parametrize("compact", [False, True])
def test_grouped_push_reconciles_physical_and_selected_names_across_workers_and_cells(version, compact):
    from aisim import _runtime

    def cell(phase, workers, layout, *, classes=None):
        artifacts = []
        for dp, (name, group_sizes) in enumerate(workers):
            config = {"kv_transfer_config": {"kv_connector": "NixlPushConnector"}}
            worker = {
                "kind": "worker",
                "phase": phase,
                "dp_rank": dp,
                "tp_rank": 0,
                "runtime": {"version": version},
                "resolved_config": config,
                "cache": {"kv_cache_layout": layout},
                "attention_backend": name,
            }
            if group_sizes:
                groups = [
                    {
                        "backend_class": classes[i] if classes else f"ext.Class{i}",
                        "kv_cache_group_id": 0,
                        "layer_names": [f"{i}.{j}" for j in range(n)],
                    }
                    for i, n in enumerate(group_sizes)
                ]
                worker["attention_groups"] = groups
                config["cache_config"] = {"kv_sharing_fast_prefill": False}
                config["compilation_config"] = {
                    "static_forward_context": {n: {} for g in groups for n in g["layer_names"]}
                }
            artifacts.append({"evidence": worker})
        entry = {"artifacts": artifacts}
        if compact:
            entry = {"worker_observations": json.loads(_runtime.nixl_worker_observations(json.dumps(entry)))}
        return {"runtime_memory": {"provenance": json.dumps(entry)}}

    def observe(phase, cells, width=1):
        return _runtime.GroupedPdObservation(
            phase, (json.dumps({"cell_observations": cells}), None, "auto"), ("bf16", version, version, width), 1
        )

    for layout in ("BLHNC", "LBHNC"):
        peer = observe("decode", [cell("decode", [("TRITON_ATTN", [])], layout)])
        physical = cell("prefill", [("FLASH_ATTN", [2])], layout)
        declared = cell("prefill", [("TRITON_ATTN", [])], layout)
        disagreeing = observe("decode", [cell("decode", [("FLASH_ATTN", [])], layout)])
        for cells in ([physical, declared], [declared, physical]):
            prefill = observe("prefill", cells)
            assert prefill.requirement(peer) is None
            assert "attention_backend" in prefill.requirement(disagreeing)
        if compact:
            saved = json.loads(physical["runtime_memory"]["provenance"])
            for field in (
                "recorded_backend_sets",
                "backend_name_source",
                "backend_class_groups",
                "backend_selected_names",
                "backend_class_count",
            ):
                saved["worker_observations"][0].pop(field, None)
            old = {"runtime_memory": {"provenance": json.dumps(saved)}}
            assert observe("prefill", [old, declared]).requirement(peer) is None
        for sizes in ([], [1]):
            with pytest.raises(ValueError, match="attention_backend"):
                observe("prefill", [cell("prefill", [("FLASH_ATTN", sizes)], layout), declared])

    # A repeated declaration resolves the names while the physical cells still bind the class count.
    physical = cell("prefill", [("FLASH_ATTN", [2, 2])], "BLHNC")
    declared = cell("prefill", [("TRITON_ATTN", [])], "BLHNC")
    peer = observe("decode", [cell("decode", [("TRITON_ATTN", [1])], "BLHNC")])
    assert (observe("prefill", [physical, declared]).requirement(peer) is None) == (version != "0.31.0")

    def fits(phase, cells, peer_phase, other):
        worker = observe(phase, cells)
        peer = observe(peer_phase, [other])
        return (worker.requirement(peer) if phase == "prefill" else peer.requirement(worker)) is None

    for phase, peer_phase in (("prefill", "decode"), ("decode", "prefill")):
        one = cell(phase, [("FLASH_ATTN", [2])], "BLHNC")
        selected = cell(phase, [("TRITON_ATTN", [])], "BLHNC")
        uncertain = cell(phase, [("FLASH_ATTN", [2, 2])], "BLHNC", classes=["ext.shared.Class"] * 2)
        for count in (1, 2, 3):
            other = cell(peer_phase, [("TRITON_ATTN", [1] * count)], "BLHNC")
            for cells in ([one, selected], [selected, one]):
                assert fits(phase, cells, peer_phase, other) == (count == 1 or version != "0.31.0")
            assert fits(phase, [selected, uncertain], peer_phase, other) == (count <= 2 or version != "0.31.0")

        # A repeated dotted path can denote one class (one name), or two
        # classes (both observed names). It cannot yield two copies of FLASH.
        names = ["FLASH_ATTN", "TRITON_ATTN"]
        same = cell(phase, [(names, [1, 1])], "BLHNC", classes=["ext.inner.Backend"] * 2)
        pair = cell(peer_phase, [("FLASH_ATTN", [1, 1])], "BLHNC")
        one_flash = cell(peer_phase, [("FLASH_ATTN", [1])], "BLHNC")
        two_names = cell(peer_phase, [(names, [1, 1])], "BLHNC")
        assert fits(phase, [same], peer_phase, pair) == (version != "0.31.0")
        assert fits(phase, [same], peer_phase, one_flash)
        assert fits(phase, [same], peer_phase, two_names)
        direct = cell(phase, [("FLASH_ATTN", [])], "BLHNC")
        for observations in ([same, direct], [direct, same]):
            assert fits(phase, observations, peer_phase, pair) == (version != "0.31.0")
            assert fits(phase, observations, peer_phase, one_flash)

        # A display name may itself contain a comma. Its components remain
        # together when that class is chosen as the registered representative.
        literal = "FLASH_ATTN,TRITON_ATTN"
        compound_physical = cell(phase, [([literal, "Z"], [1, 1])], "BLHNC", classes=["ext.inner.Backend"] * 2)
        compound_peer = cell(peer_phase, [(literal, [1, 1])], "BLHNC")
        assert fits(phase, [compound_physical], peer_phase, compound_peer) == (version != "0.31.0")

        # With only one dot the two GPU groups necessarily share one class.
        # Even the releases deduplicating names cannot select both displays.
        single = cell(phase, [(names, [1, 1])], "BLHNC", classes=["ext.Backend"] * 2)
        assert not fits(phase, [single], peer_phase, two_names)
        assert fits(phase, [single], peer_phase, one_flash)

        # On 0.31 every singleton selects FLASH_ATTN. Its repeated names must
        # occur together no matter what the multilayer classes select.
        compound = cell(peer_phase, [("FLASH_ATTN,TRITON_ATTN", [])], "BLHNC")
        split = cell(peer_phase, [(["FLASH_ATTN", "TRITON_ATTN"], [])], "BLHNC")
        for hidden in (1, 2, 3):
            for copies in (1, 2, 4):
                sizes = [2] * hidden + [1] * copies
                repeated = cell(phase, [("FLASH_ATTN", sizes)], "BLHNC")
                assert fits(phase, [repeated], peer_phase, compound) == (copies == 1 or version != "0.31.0")
                assert fits(phase, [repeated], peer_phase, split)
                # The dotted path can represent one registration for all these singleton groups.
                classes = [f"ext.Pair{i}" for i in range(hidden)] + ["ext.same.Class"] * copies
                possible_alias = cell(phase, [("FLASH_ATTN", sizes)], "BLHNC", classes=classes)
                assert fits(phase, [possible_alias], peer_phase, compound)

        # The GPU runner can split one class tuple by query head count or KV spec.
        # A multi-dot path might represent two tuples, but cannot hide either
        # independent singleton's selected name.
        for groups in (1, 2, 3, 4):
            sizes = [2] * groups + [1, 1]
            for hidden_path, singletons, possible in (
                ("ext.Hidden", ["ext.Left", "ext.Right"], False),
                ("ext.inner.Hidden", ["ext.Left", "ext.Right"], False),
                ("ext.inner.Hidden", ["ext.Left", "ext.Left"], True),
                ("ext.Hidden", ["ext.Left", None], True),
                ("ext.Hidden", ["ext.Hidden", "ext.Right"], True),
                (None, ["ext.Left", "ext.Right"], True),
            ):
                classes = [hidden_path] * groups + singletons
                physical = cell(phase, [("FLASH_ATTN", sizes)], "BLHNC", classes=classes)
                assert fits(phase, [physical], peer_phase, compound) == (possible or version != "0.31.0")
                assert fits(phase, [physical], peer_phase, split)
                if compact and groups == 2 and hidden_path == "ext.Hidden" and not possible:
                    # An older projection lost which GPU groups shared a class path.
                    saved = json.loads(physical["runtime_memory"]["provenance"])
                    del saved["worker_observations"][0]["backend_selected_names"]["class_bounds"]
                    old = {"runtime_memory": {"provenance": json.dumps(saved)}}
                    assert fits(phase, [old], peer_phase, compound)

        # Both declarations together fix the wire. Any three selected classes
        # must split it at both commas, in sorted order, including omitted names.
        for first, second, hidden, singletons, allowed in (
            ("B", "A", 2, ["ext.Z"], False),
            ("A", "B", 2, ["ext.Z"], True),
            ("B", "A", 1, ["ext.Z"], True),
            ("A", "B", 2, ["ext.Z", "ext.OtherZ"], False),
            ("A", "B", 2, ["ext.Z", "ext.Z"], True),
        ):
            part = f"{first},{second}"
            declarations = [(f"{part},Z", []), ([part, "Z"], [])]
            peers = observe(peer_phase, [cell(peer_phase, declarations, "BLHNC")], 2)
            # Two distinct tuples may share this one joined module and qualified name.
            sizes = [2] * hidden + [1] * len(singletons)
            classes = ["ext.inner.Hidden"] * hidden + singletons
            if singletons == ["ext.Z"]:
                classes[:hidden] = [f"ext.Multi{i}" for i in range(hidden)]
            worker = observe(phase, [cell(phase, [("Z", sizes)], "BLHNC", classes=classes)])
            result = worker.requirement(peers) if phase == "prefill" else peers.requirement(worker)
            assert (result is None) == (allowed or version != "0.31.0")

        # Two singletons select A. Only the multi-layer class can supply the declared A,A.
        physical = cell(phase, [("A", [2, 1, 1])], "BLHNC")
        selected = cell(phase, [(["A", "A,A"], [])], "BLHNC")
        if version == "0.31.0":
            for literal, allowed in (("A,A,A,A", True), ("A,A,A,A,A", False)):
                peer = cell(peer_phase, [(literal, [1])], "BLHNC")
                assert fits(phase, [selected, physical, selected], peer_phase, peer) == allowed

        for known, direct, allowed in (
            ("Z,B", "Z,B,A", False),
            ("Z,B", "Z,B,ZZ", True),
            ("ZZ", "ZZ,Z", False),
            ("ZZ", "ZZ,ZZZ", True),
            ("B,Z", "ZZ,B,Z", False),
            ("B,Z", "A,B,Z", True),
        ):
            partial = cell(phase, [([known, "M"], [2, 1])], "BLHNC")
            peer = cell(peer_phase, [(direct, [])], "BLHNC")
            assert fits(phase, [partial], peer_phase, peer) == allowed

        # A physical name can span repeated or successive direct names. The
        # entire name on its other side must still sort into that position.
        for known, direct, allowed in (
            ("M,Z", ["M", "Z,A"], False),
            ("M,Z", ["M", "Z,ZZ"], True),
            ("Z,A,Z", "Z,A", False),
            ("A,Z,A", "A,Z", version == "0.31.0"),
            ("A,Z,A", "Z,A", False),
            ("Z,A,Z", "A,Z", version == "0.31.0"),
        ):
            partial = cell(phase, [([known, "Q"], [2, 1])], "BLHNC")
            peer = cell(peer_phase, [(direct, [])], "BLHNC")
            assert fits(phase, [partial], peer_phase, peer) == allowed

        # These workers each record one end of a sorted two-class registration.
        for first, longer, last, allowed in (
            ("Z", "Z,A", "M", False),
            ("A", "A,Z", "M", True),
            ("B", "B,A", "B,B", False),
            ("B", "B,Z", "B,B", True),
        ):
            a = observe(phase, [cell(phase, [(first, [2, 1]), (longer, [2, 1])], "BLHNC")], 2)
            b = observe(peer_phase, [cell(peer_phase, [(last, [2, 1])], "BLHNC")])
            assert ((a.requirement(b) if phase == "prefill" else b.requirement(a)) is None) == allowed

        if version != "0.31.0":
            # Additional singleton classes with the same display name leave
            # each worker's packed registration unchanged after deduplication.
            for sizes in ([2, 1, 1], [2, 1, 1, 1, 1]):
                for second, allowed in (("B,A", False), ("B,Z", True)):
                    group = cell(phase, [("B", sizes), (second, [2, 1])], "BLHNC")
                    a = observe(phase, [group], 2)
                    b = observe(peer_phase, [cell(peer_phase, [("B,B", [2, 1])], "BLHNC")])
                    assert ((a.requirement(b) if phase == "prefill" else b.requirement(a)) is None) == allowed

    # Each singleton class supplies one end. No shared packed wire has three distinct ends.
    prefill = observe("prefill", [cell("prefill", [("FLASH_ATTN", [2, 1]), ("FLASHINFER", [2, 1])], "BLHNC")], 2)
    for name in ("FLASH_ATTN", "FLASHINFER", "TRITON_ATTN"):
        peer = observe("decode", [cell("decode", [(name, [2, 1])], "BLHNC")])
        assert (prefill.requirement(peer) is None) == (name != "TRITON_ATTN")
    if version == "0.31.0":
        peer = observe("decode", [cell("decode", [(["A", "B", "Z"], [])], "BLHNC")])
        # Repeating the first class permits A,A or A,B as a prefix. Both cannot start one wire ending in Z.
        for names, fits in [(["A,A"], True), (["A,B"], True), (["A,A", "A,B"], False)]:
            workers = [(name, [2, 1]) for name in names]
            prefill = observe("prefill", [cell("prefill", workers, "BLHNC")], len(workers))
            assert (prefill.requirement(peer) is None) == fits


@pytest.mark.parametrize("version", ["0.31.0", "0.31.0+local", "0.32.0", "0.33.0"])
@pytest.mark.parametrize("compact", [False, True])
def test_grouped_packed_push_counts_observed_backend_classes(version, compact):
    from aisim import _runtime

    def observe(
        phase,
        names,
        classes,
        *,
        fast=False,
        incomplete=False,
        static=True,
        cacheless=False,
        version_at="worker",
        old_count=None,
        source=None,
        projected_count_only=False,
        multilayer=False,
        legacy_group_sizes=False,
        nested=False,
        connector="NixlPushConnector",
        layout="BLHNC",
        selector="auto",
        enforce=True,
    ):
        worker = {
            "kind": "worker",
            "configuration": "tp1",
            "attempt_id": "r1",
            "bundle_sha256": "a" * 64,
            "phase": phase,
            "dp_rank": 0,
            "tp_rank": 0,
            "runtime": {"version": version},
            "attention_backend": names,
            "cache": {"kv_cache_layout": layout},
            "resolved_config": {
                "cache_config": {"kv_sharing_fast_prefill": fast},
                "kv_transfer_config": {
                    "kv_connector": connector,
                    "kv_connector_extra_config": {"enforce_handshake_compat": enforce},
                },
            },
        }
        if classes:
            worker["attention_groups"] = [
                {
                    "backend_class": f"example.{cls}" if cls is not None else None,
                    "kv_cache_group_id": 0,
                    "layer_names": [f"layer{i}"],
                }
                for i, cls in enumerate(classes)
            ]
        if incomplete:
            worker["raw_cache_config"] = {"groups": [{"layer_names": ["layer0", "layer1", "missing"]}]}
        if static:
            worker["resolved_config"]["compilation_config"] = {
                "static_forward_context": {f"layer{i}": {} for i in range(len(classes))}
            }
            if cacheless:
                worker["resolved_config"]["compilation_config"]["static_forward_context"]["encoder"] = {}
        if multilayer:
            worker["attention_groups"][0]["layer_names"].append("another_layer")
            worker["resolved_config"]["compilation_config"]["static_forward_context"]["another_layer"] = {}
        if nested:
            worker["cache"]["attention_groups"] = worker.pop("attention_groups")
            worker["cache"]["attention_backends"] = worker.pop("attention_backend")
        data = {"artifacts": [{"evidence": worker}]}
        if source is not None:
            data["source"] = source
        row = None
        if version_at == "entry":
            data["runtime"] = worker.pop("runtime")
        elif version_at in ("memory", "unmeasured"):
            del worker["runtime"]
            if version_at == "memory":
                row = ("bf16", version.split("+")[0], version, 1)
        if compact:
            rows = json.loads(_runtime.nixl_worker_observations(json.dumps(data)))
            if projected_count_only or legacy_group_sizes:
                rows[0].pop("backend_selected_names", None)
            if projected_count_only:
                rows[0]["backend_class_count"].pop("upper_bound")
                rows[0].pop("backend_name_source", None)
                rows[0].pop("backend_class_groups", None)
            if old_count is not None:
                rows[0]["backend_class_count"] = {"count": old_count, "complete": False}
                rows = json.loads(
                    _runtime.nixl_worker_observations(json.dumps({"artifacts": [], "worker_observations": rows}))
                )
                assert "backend_class_count" not in rows[0]
            data = {"worker_observations": rows}
        return _runtime.GroupedPdObservation(phase, (json.dumps(data), None, selector), row)

    prefill_args = ("prefill", ["INDEXER", "indexer"], ["A", "B"])
    distinct = ("decode", "INDEXER,indexer", ["C", "D"])
    # 0.31 hashes one name per static class. Later releases deduplicate the names.
    for version_at in ("worker", "entry", "memory", "unmeasured"):
        prefill = observe(*prefill_args, version_at=version_at)
        decode = observe(*distinct, version_at=version_at)
        assert (prefill.requirement(decode) is not None) == (version_at != "unmeasured" and version.startswith("0.31."))
        same = observe("decode", "INDEXER,indexer", ["C", "C"], version_at=version_at)
        assert prefill.requirement(same) is None

    # The GPU group and NIXL may retain different objects with the same class identity.
    for layout in ("BLHNC", "LBHNC"):
        other = observe("decode", "TRITON_ATTN", ["Peer"], layout=layout)
        assert observe("prefill", "FLASH_ATTN", ["Pair"], multilayer=True, layout=layout).requirement(other) is None
        assert "attention_backend" in observe("prefill", "FLASH_ATTN", ["Single"], layout=layout).requirement(other)
        if compact:
            assert (
                observe(
                    "prefill",
                    "FLASH_ATTN",
                    ["Single"],
                    legacy_group_sizes=True,
                    layout=layout,
                ).requirement(other)
                is None
            )
    mixed_group = observe("prefill", ["FLASH_ATTN", "FLASHINFER"], ["Pair", "Single"], multilayer=True)
    assert mixed_group.requirement(observe("decode", ["FLASH_ATTN", "TRITON_ATTN"], ["A", "B"])) is None
    assert "attention_backend" in mixed_group.requirement(observe("decode", "TRITON_ATTN", ["A"]))
    # A selected physical name in the middle forces two additional names on this wire.
    assert "attention_backend" in mixed_group.requirement(observe("decode", ["A", "FLASH_ATTN", "Z"], ["A", "B", "C"]))
    assert "attention_backend" in mixed_group.requirement(observe("decode", ["A", "FLASH_ATTN", "Z"], []))
    # A literal compound must occur intact even when the peer omits its 0.31 class count.
    peer = observe("decode", ["A", "B", "Z"], [])
    for literal, fits in [("A,Z", False), ("A,B", True), ("A,A,B", version.startswith("0.31."))]:
        physical = observe("prefill", [literal, "M"], ["Pair", "Single"], multilayer=True)
        assert (physical.requirement(peer) is None) == fits
    # One unidentified group cannot overwrite two independent single-layer classes.
    unnamed = observe("prefill", "FLASH_ATTN", [None, "First", "Second"], multilayer=True)
    assert "attention_backend" in unnamed.requirement(observe("decode", "TRITON_ATTN", ["A", "B", "C"]))

    # Hidden cacheless layers can yield an equal handshake for these exact physical groups.
    older = observe(*prefill_args, static=False)
    assert older.requirement(observe(*distinct, static=False)) is None
    if compact and version.startswith("0.31."):
        assert older.requirement(observe(*distinct, static=False, old_count=2)) is None
    prefill = observe(*prefill_args)
    for unknown in [
        observe(*distinct, fast=True),
        observe(*distinct, incomplete=True),
        observe(*distinct, cacheless=True),
        observe("decode", "INDEXER,indexer", []),
    ]:
        assert prefill.requirement(unknown) is None

    # A cacheless Triton layer can give both physical rosters the same selected names.
    visible = ("prefill", "FLASH_ATTN", ["Flash", "Flash"])
    mixed = ("decode", ["FLASH_ATTN", "TRITON_ATTN"], ["Flash", "Triton"])
    assert observe(*visible, static=False).requirement(observe(*mixed, static=False)) is None
    assert "attention_backend" in observe(*visible).requirement(observe(*mixed))
    assert observe(*visible, static=False, nested=True).requirement(observe(*mixed, static=False, nested=True)) is None
    assert "attention_backend" in observe(*visible, nested=True).requirement(observe(*mixed, nested=True))
    for connector in ("NixlPushConnector", "NixlPullConnector"):
        for nested in (False, True):
            # The same cacheless attention can register first on both workers.
            options = {"layout": "LBHNC", "connector": connector, "nested": nested}
            other = ("decode", "TRITON_ATTN", ["Triton"])
            assert (
                observe(*visible, static=False, **options).requirement(observe(*other, static=False, **options)) is None
            )
            assert "attention_backend" in observe(*visible, **options).requirement(observe(*other, **options))
            selected = observe(*visible, **options, selector="FLASH_ATTN")
            assert selected.requirement(observe(*other, static=False, **options)) is None
            assert "attention_backend" in selected.requirement(observe(*other, **options))
            assert "attention_backend" in selected.requirement(
                observe(*other, static=False, **options, selector="TRITON_ATTN")
            )
            with pytest.raises(ValueError, match="attention_backend"):
                observe(*visible, **options, selector="TRITON_ATTN")
            selected = observe(*visible, **options, selector="FLASH_ATTN", enforce=False)
            assert selected.requirement(observe(*other, static=False, **options, enforce=False)) is None
            unselected = observe(*visible, **options, enforce=False)
            assert unselected.requirement(observe(*other, static=False, **options, enforce=False)) is None
            assert "attention_backend" in unselected.requirement(observe(*other, **options, enforce=False))
            assert unselected.requirement(observe("decode", visible[1], visible[2], **options, enforce=False)) is None
    # A custom input can directly declare the NIXL names without a GPU group inventory.
    declared = observe("prefill", "FLASH_ATTN", [], static=False)
    assert "attention_backend" in declared.requirement(observe("decode", mixed[1], [], static=False))

    for source in ("runtime_observations", "vllm_initialized_cache"):
        # An unindexed physical observation can omit its groups but retain its origin.
        partial = observe("prefill", "FLASH_ATTN", [], static=False, source=source)
        assert partial.requirement(observe("decode", mixed[1], [], static=False, source=source)) is None
        assert "attention_backend" in observe(*visible, source=source).requirement(observe(*mixed, source=source))

    one = observe("prefill", "X", ["A"])
    two = observe("decode", "X", ["C", "D"])
    assert (one.requirement(two) is not None) == version.startswith("0.31.")
    assert observe("prefill", "X", []).requirement(two) is None
    # The exporter joins module and qualname with a dot. A repeated nested
    # path can identify two distinct classes, but cannot identify three here.
    ambiguous = observe("prefill", "X", ["variants.Flash", "variants.Flash"])
    assert ambiguous.requirement(two) is None
    assert (ambiguous.requirement(observe("decode", "X", ["A", "B", "C"])) is not None) == version.startswith("0.31.")
    # Registration by (module, qualname) retains the last object, so either stock display name can survive.
    aliases = observe("prefill", ["FLASH_ATTN", "TRITON_ATTN"], ["factory.Backend", "factory.Backend"])
    for name in ("FLASH_ATTN", "TRITON_ATTN"):
        assert aliases.requirement(observe("decode", name, ["Known"])) is None
    assert "attention_backend" in aliases.requirement(observe("decode", "OTHER", ["Known"]))
    mixed_aliases = observe("prefill", ["FLASH_ATTN", "TRITON_ATTN"], ["Wrapper", "Wrapper", "Triton"])
    assert mixed_aliases.requirement(observe("decode", "TRITON_ATTN", ["KernelA", "KernelB"])) is None
    assert (mixed_aliases.requirement(observe("decode", "TRITON_ATTN", ["KernelA"])) is not None) == version.startswith(
        "0.31."
    )
    if compact and version.startswith("0.31."):
        old = observe("prefill", "X", ["A"], projected_count_only=True)
        assert old.requirement(two) is None
        old = observe("prefill", ["A", "B"], ["P", "Q"], projected_count_only=True)
        assert "attention_backend" in old.requirement(observe("decode", "A", ["One"]))


@pytest.mark.parametrize("form", ["raw", "compact", "historical", "legacy-list"])
def test_grouped_push_preserves_recorded_backend_names_and_legacy_uncertainty(form):
    from aisim import _runtime

    def observed(
        phase, names, layout="BLHNC", *, selector="auto", enforce=True, form=form, connector="NixlPushConnector"
    ):
        transfer = {
            "kv_connector": connector,
            "kv_connector_extra_config": {"enforce_handshake_compat": enforce},
        }
        worker = {
            "kind": "worker",
            "phase": phase,
            "tp_rank": 0,
            "dp_rank": 0,
            "attention_backend": names,
            "cache": {"kv_cache_layout": layout},
            "resolved_config": {"kv_transfer_config": transfer},
        }
        data = {"artifacts": [{"evidence": worker}]}
        if form in ("compact", "historical"):
            rows = json.loads(_runtime.nixl_worker_observations(json.dumps(data)))
            assert rows[0]["recorded_backend_sets"] == [sorted(set(names))]
            if form == "historical":
                rows[0].pop("recorded_backend_sets")
                rows[0].pop("backend_name_source", None)
                # Reopening and projecting a former summary cannot restore its spelling.
                rows = json.loads(
                    _runtime.nixl_worker_observations(json.dumps({"worker_observations": rows, "artifacts": []}))
                )
                assert "recorded_backend_sets" not in rows[0]
            data = {"worker_observations": rows}
        if form == "legacy-list":
            data = {"worker_attention_backends": [names], "runtime_settings": {"kv_transfer_config": transfer}}
        return _runtime.GroupedPdObservation(phase, (json.dumps(data), None, selector))

    def requirement(left, right, **kwargs):
        return observed("prefill", left, **kwargs).requirement(observed("decode", right, **kwargs))

    historical = form == "historical"
    # The legacy-list format has no GPU layout of its own, so both peers may hash their first name.
    assert (requirement(["Fast", "INDEXER"], ["FAST", "INDEXER"]) is None) == (historical or form == "legacy-list")
    assert (requirement(["fast"], ["Fast"], selector="FAST") is None) == historical
    assert requirement(["Fast"], ["Fast"], selector="fast") is None
    assert requirement(["Fast"], ["FAST"], enforce=False) is None
    assert (requirement(["Fast"], ["FAST"], layout="LBHNC") is None) == historical
    assert requirement(["Z", "a,b"], ["Z,a", "b"]) is None
    assert "attention_backend" in requirement(["Z", "a,b"], ["Z,a", "c"])
    for layout in ("LBHNC", "BLHNC"):
        for sender_enabled, receiver_enabled in [(True, True), (False, True), (True, False)]:
            p = observed("prefill", ["Fast"], layout, connector="NixlPullConnector", enforce=sender_enabled)
            d = observed("decode", ["FAST"], layout, connector="NixlPullConnector", enforce=receiver_enabled)
            assert (p.requirement(d) is None) == (historical or not receiver_enabled)
            p = observed("prefill", ["Fast"], layout, enforce=sender_enabled)
            d = observed("decode", ["FAST"], layout, enforce=receiver_enabled)
            assert (p.requirement(d) is None) == historical
        # Pull always hashes its first backend, which may be the common one.
        assert requirement(["Fast", "common"], ["FAST", "common"], layout=layout, connector="NixlPullConnector") is None
    if historical:
        for left, right in [(["a"], ["a", "a,a"]), (["kv,index"], ["index", "kv,index"])]:
            for shared in ([], ["b"]):
                assert "attention_backend" in requirement([*left, *shared], [*right, *shared])
                assert "attention_backend" in requirement([*right, *shared], [*left, *shared])
        assert "attention_backend" in requirement(["a,b"], ["a,b", "b,a"])
        assert requirement(["a"], ["a,a"]) is None
        shared = ["Shared,Custom"]
        assert "attention_backend" in requirement([*shared, "Kv,Index"], [*shared, "Index,Kv"])
        assert requirement([*shared, "Kv,Index"], [*shared, "KV,index"]) is None
    # A known packed peer also tests the legacy list's original case and sort order.
    left = observed("prefill", ["Z", "a,b"], form="raw")
    assert left.requirement(observed("decode", ["Z,a", "b"])) is None
    assert "attention_backend" in left.requirement(observed("decode", ["Z,a", "c"]))
    mixed = observed("prefill", ["Fast", "INDEXER"], form="raw")
    assert (mixed.requirement(observed("decode", ["FAST", "INDEXER"])) is None) == historical


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_grouped_push_compares_possible_unphased_backend_sets_after_compaction(version):
    from aisim import _runtime

    def observed(phase, data, tp_size=None):
        return _runtime.GroupedPdObservation(phase, (json.dumps(data), None, "auto"), tp_size=tp_size)

    def requirement(names, peer, tp_size=None):
        worker = {
            "kind": "worker",
            "phase": "prefill",
            "runtime": {"version": version},
            "resolved_config": {"kv_transfer_config": {"kv_connector": "NixlPushConnector"}},
            "cache": {"kv_cache_layout": "BLHNC"},
            "attention_backend": names,
        }
        sender = observed("prefill", {"artifacts": [{"evidence": worker}]}, tp_size)
        return sender.requirement(observed("decode", peer, tp_size))

    raw = {"artifacts": [], "worker_attention_backends": [["A", "B"], ["A", "C"]]}
    compact = json.loads(_runtime.nixl_worker_observations(json.dumps(raw)))
    for peer in (raw, {"worker_observations": compact}):
        for names in (["A", "B"], ["A", "C"], ["A"]):
            assert requirement(names, peer) is None
        for names in (["A", "B", "C"], ["C", "D"]):
            assert "attention_backend" in requirement(names, peer)
    # The v1 physical capture wrote only these two fields, even for a model with cacheless attention.
    old = {"runtime_settings": {}, "worker_attention_backends": [["A"]]}
    old_rows = json.loads(_runtime.nixl_worker_observations(json.dumps({"artifacts": [], **old})))
    for peer in (old, {"worker_observations": old_rows}):
        assert requirement(["A", "B"], peer) is None
    # Older projections could flatten the two workers into one anonymous list. Their
    # bytes also represent one unlabelled worker that actually saw all three backends.
    historical = {
        key: value
        for key, value in compact[0].items()
        if key not in ("unphased_backend_sets", "recorded_backend_sets", "backend_name_source")
    }
    peer = {"worker_observations": [historical]}
    for names in (["A", "B"], ["A", "C"], ["A", "B", "C"], ["A,B", "C"]):
        assert requirement(names, peer) is None
    assert requirement(["A", "D"], peer) is None

    def historical_pair(left, right):
        def archive(names):
            return {"worker_observations": [{**historical, "backends": names}]}

        local = {
            **archive(left),
            "runtime_settings": {"kv_transfer_config": {"kv_connector": "NixlPushConnector"}},
        }
        return observed("prefill", local).requirement(observed("decode", archive(right)))

    # Joining any sorted subset was possible before the historical writer flattened workers.
    assert historical_pair(["a", "b,c", "x"], ["a,b", "c", "y"]) is None
    assert historical_pair(["a", "b,c", "x"], ["a,b", "d", "y"]) is not None
    assert historical_pair(["a", "x,b", "z"], ["a,x", "b,z"]) is None

    worker = {"kind": "worker", "attention_backend": ["A", "B", "C"]}
    captured = {"artifacts": [{"evidence": worker}]}
    saved = json.loads(_runtime.nixl_worker_observations(json.dumps(captured)))
    for peer in (captured, {"worker_observations": saved}):
        assert requirement(["A", "B", "C"], peer) is None
        assert "attention_backend" in requirement(["A", "B"], peer)
        assert "attention_backend" in requirement(["A"], peer, tp_size=1)
    legacy = {"artifacts": [], "worker_attention_backends": [["A", "B", "C"]]}
    old_rows = json.loads(_runtime.nixl_worker_observations(json.dumps(legacy)))
    assert old_rows == json.loads(_runtime.nixl_worker_observations(json.dumps(captured), previous_layouts=True))
    for peer in (legacy, {"worker_observations": old_rows}):
        assert requirement(["A"], peer, tp_size=1) is None
    compact[0]["unphased_backend_sets"].append(["unobserved"])
    with pytest.raises(ValueError):
        observed("decode", {"worker_observations": compact})


def test_selected_grouped_rows_accept_equivalent_physical_dtype_aliases():
    from aisim import _runtime

    def role(phase, dtype):
        return _runtime.GroupedPdObservation(phase, ("{}", None, "auto"), row=(dtype, None, "0.33.0", 1), tp_size=1)

    assert role("prefill", "bf16").requirement(role("decode", "bfloat16")) is None
    assert role("prefill", "bfloat16").requirement(role("decode", "bf16")) is None
    assert "kv_cache_dtype" in role("prefill", "fp8").requirement(role("decode", "bfloat16"))


def test_grouped_pd_compares_cache_dtype_aliases_only_on_an_observed_checked_connector():
    from aisim import _runtime

    def role(phase, dtype, checked):
        settings = {"model_config": {"dtype": "bfloat16"}, "cache_config": {"cache_dtype": dtype}}
        if checked is not None:
            settings["kv_transfer_config"] = {
                "kv_connector": "NixlConnector",
                "kv_connector_extra_config": {"enforce_handshake_compat": checked},
            }
        return _runtime.GroupedPdObservation(phase, (json.dumps({"runtime_settings": settings}), None, "auto"))

    for checked in (None, False, True):
        sender = role("prefill", "fp8", checked)
        receiver = role("decode", "fp8_e4m3", checked)
        assert (sender.requirement(receiver) is None) == (checked is not True)
        assert "kv_cache_dtype" in sender.requirement(role("decode", "fp8_e5m2", checked))


@pytest.mark.parametrize(
    "field,initial,changed",
    [
        ("model", "/source/M", "/other/M"),
        ("kv_cache_dtype", "fp8", "fp8_e4m3"),
        ("attention_backend", "FLASH_ATTN", "FLASHINFER"),
        ("attention_backend", ["GDN_ATTN", "FLASHINFER_MLA_SPARSE"], "FLASH_ATTN"),
        ("head_size", 128, 64),
        ("model_head_size", 64, 128),
    ],
)
@pytest.mark.parametrize("changed_role", ["prefill", "decode"])
def test_grouped_pd_compares_initialized_handoff_fields(grouped_case, field, initial, changed, changed_role):
    from aisim import _runtime
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.search_space import _fpm_parallel_configs

    profile, root = grouped_case
    version = "0.32.0"
    profile = _with_transfer_markers(_with_prefix_evidence(profile, version=version), version=version)
    shared = profile["deployments"][0]
    if field in ("head_size", "model_head_size"):
        profile.update(architecture="Qwen2ForCausalLM", num_experts=0)
        (Path(profile["model"]) / "config.json").write_text(json.dumps({"architectures": [profile["architecture"]]}))
        shared["resources"]["cache_groups"] = shared["resources"]["cache_groups"][:1]
    _write_timings(root, {**profile, "deployments": [shared]}, version=version)
    profile["deployments"] = [dict(deepcopy(shared), worker_type=role) for role in ("prefill", "decode")]

    def observed(
        model="/source/M",
        kv_cache_dtype="fp8",
        attention_backend="FLASH_ATTN",
        head_size=None,
        model_head_size=None,
        compact=False,
    ):
        if model_head_size is not None:
            # Qwen2's layer divides the checkpoint hidden size by its query heads. The
            # ordinary model converter uses the explicit head_dim in the connector hash.
            settings = {"model_config": {"use_mla": False, "hf_overrides": {"head_dim": model_head_size}}}
            if compact:
                return json.dumps({"runtime_settings": settings})
            return json.dumps({"artifacts": [{"evidence": {"kind": "worker", "resolved_config": settings}}]})
        if head_size is not None:
            if compact:
                model_config = {
                    "use_mla": False,
                    "hf_overrides": {
                        "hidden_size": head_size * 8,
                        "num_attention_heads": 8,
                    },
                }
                return json.dumps({"runtime_settings": {"model_config": model_config}})
            group = {
                "kind": "attention",
                "spec_type": "vllm.v1.kv_cache_interface.FullAttentionSpec",
                "layer_names": ["a"],
            }
            worker = {
                "schema_version": "aisimulate-runtime-observation/v1",
                "kind": "worker",
                "cache": {"groups": [group]},
                "raw_cache_config": {"groups": [{**group, "head_size": head_size}]},
            }
            return json.dumps({"artifacts": [{"evidence": worker}]})
        settings = {"model_config": {"model": model}, "cache_config": {"cache_dtype": kv_cache_dtype}}
        if field == "kv_cache_dtype":
            # CUDA fp8 aliases have identical storage. A checked NIXL handshake hashes their exact spelling.
            settings["kv_transfer_config"] = {"kv_connector": "NixlConnector"}
        worker = {"kind": "worker", "attention_backend": attention_backend}
        if field == "attention_backend":
            worker["tp_rank"] = 0
        return json.dumps({"runtime_settings": settings, "artifacts": [{"evidence": worker}]})

    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["provenance"] = observed(
            **{field: initial}, compact=deployment["worker_type"] != changed_role
        )
    raw = _pd_prediction(profile, root)
    raw["engine"]["context_length"] = 1024
    raw["traffic"]["source"]["input_tokens"] = 128
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    assert EngineReplayRunnerFactory().create(0).run(spec).metrics["completed_requests"] == 2

    changed_evidence = observed(**{field: changed})

    class ChangedWorker:
        def run_replay_json(self, serialized):
            payload = json.loads(serialized)
            rank = payload["spec"]["engine"][changed_role]["rank"]
            for deployment in rank["timing_model"]["config"]["fpm_profile"]["deployments"]:
                if deployment["worker_type"] == changed_role:
                    deployment["resources"]["runtime_memory"]["provenance"] = changed_evidence
            return _runtime.run_replay_json(json.dumps(payload))

    handshake_field = "head_size" if field == "model_head_size" else field
    with pytest.raises(RuntimeError, match=f"matching {handshake_field}"):
        EngineReplayRunnerFactory(runtime=ChangedWorker()).create(0).run(spec)
    row = next(item for item in profile["deployments"] if item["worker_type"] == changed_role)
    row["resources"]["runtime_memory"]["provenance"] = changed_evidence
    with pytest.raises(ValueError, match=f"matching {handshake_field}"):
        CorePredictionConfig.model_validate(raw)
    search = _pd_search(profile, root)
    rank = {"tp": 2, "moe_tp": 2}
    pinned = {
        **search,
        "parallel_configs_by_mode": {"disagg": [{"prefill": rank, "decode": rank}]},
    }
    for request in (search, pinned):
        with pytest.raises(ValueError, match=f"matching {handshake_field}"):
            _fpm_parallel_configs(SearchSpace.model_validate(request), "disagg")


def test_grouped_pd_surfaces_conflicting_evidence_only_for_reachable_shapes(grouped_case, monkeypatch):
    from aisim.sweeper import model_hw
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.search_space import _fpm_parallel_configs

    original, root = grouped_case
    version = "0.32.0"
    profile = _with_transfer_markers(_with_prefix_evidence(original, version=version), version=version)
    bad, good = profile["deployments"]
    memory = bad["resources"]["runtime_memory"]
    memory.update(
        model_dtype="half",
        provenance=json.dumps(
            {
                "schema_version": "aisimulate-onboarding-runtime-probe/v1",
                "configuration": "tp1",
                "checkpoint": "checkpoint",
                "observations_index": "observations.json",
                "source_artifacts": [
                    {"path": name, "sha256": "0" * 64}
                    for name in ("observations.json", "launch.json", "model-config.json")
                ],
                "model_metadata": {},
                "user_overrides": {},
                "observed_resources": {
                    "runtime_memory": {"model_dtype": "bf16", "kv_cache_bytes": memory["kv_cache_bytes"]},
                    "cache_groups": bad["resources"]["cache_groups"],
                },
            }
        ),
    )
    search = _pd_search(profile, root)
    bad_pin = {"tp": bad["tp"], "moe_tp": bad["moe_tp"]}
    good_pin = {"tp": good["tp"], "attention_dp": good["dp"], "moe_ep": good["moe_ep"]}
    for raw in (
        search,
        {**search, "parallel_configs_by_mode": {"disagg": [{"prefill": p, "decode": p} for p in (good_pin, bad_pin)]}},
    ):
        with pytest.raises(ValueError, match="model_dtype conflicts with observed runtime settings"):
            _fpm_parallel_configs(SearchSpace.model_validate(raw), "disagg")
    for raw in (
        {**search, "parallel_configs_by_mode": {"disagg": [{"prefill": good_pin, "decode": good_pin}]}},
        {**search, "parallel_independent_by_mode": {"disagg": {"prefill_tp": [1], "decode_tp": [1]}}},
    ):
        (candidate,) = _fpm_parallel_configs(SearchSpace.model_validate(raw), "disagg")
        assert candidate.prefill.shape.tp == candidate.decode.shape.tp == 1

    build = model_hw.DisaggParallelConfig
    constructed = []

    def count_pair(prefill, decode):
        constructed.append((prefill, decode))
        return build(prefill, decode)

    monkeypatch.setattr(model_hw, "DisaggParallelConfig", count_pair)
    constrained = {
        **search,
        "gpu_budget": 512,
        "parallel_independent_by_mode": {
            "disagg": {"prefill_tp": [1], "decode_tp": [1], "prefill_replicas": [1], "decode_replicas": [1]}
        },
    }
    (candidate,) = _fpm_parallel_configs(SearchSpace.model_validate(constrained), "disagg")
    assert constructed and all(pair == (candidate.prefill, candidate.decode) for pair in constructed)

    ranged = {
        **constrained,
        "gpu_budget": 6 * candidate.prefill.shape.gpus_per_worker,
        "parallel_independent_log_ranges_by_mode": {"disagg": {"prefill_replicas": (1, 4), "decode_replicas": (1, 4)}},
    }
    configs = _fpm_parallel_configs(SearchSpace.model_validate(ranged), "disagg")
    assert {(c.prefill.replicas, c.decode.replicas) for c in configs} == {
        (p, d) for p in range(1, 5) for d in range(1, 5) if p + d <= 6
    }

    # A pinned shape only needs a membership lookup in its independent replica domain.
    class PinnedChoices(list):
        def __iter__(self):
            pytest.fail("expanded the pinned replica domain")

    pinned = SearchSpace.model_validate(
        {**constrained, "parallel_configs_by_mode": {"disagg": [{"prefill": good_pin, "decode": good_pin}]}}
    )
    pinned.parallel_independent_by_mode["disagg"]["prefill_replicas"] = PinnedChoices(range(1, 8193))
    assert _fpm_parallel_configs(pinned, "disagg") == [candidate]


@pytest.mark.parametrize("heterogeneous", [False, True])
def test_grouped_search_intersects_each_captured_scheduler_domain(grouped_case, heterogeneous):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    shared = _with_transfer_markers(_with_prefix_evidence(profile))["deployments"][0]
    prefill, decode = ({**deepcopy(shared), "worker_type": role} for role in ("prefill", "decode"))
    decode["resources"].update(max_num_tokens=96, max_batch_size=8)
    if heterogeneous:
        decode["system"] = "h100_sxm"
        (root / "h100_sxm.yaml").write_bytes((root / "h200_sxm.yaml").read_bytes())
    profile["deployments"] = [prefill, decode]
    raw = {
        **_pd_search(profile, root),
        "prefill_max_num_batched_tokens": [128, 256],
        "prefill_gpu_memory_utilization": [0.8, 0.9],
        "decode_gpu_memory_utilization": 0.7,
        "engine_float_ranges": {"decode_gpu_memory_utilization": [0.7, 0.95]},
        "prefill_max_num_seqs": [2, 4],
        "decode_max_num_batched_tokens": [48, 96],
        "decode_max_num_seqs": [2, 4],
        "engine_integer_log_ranges": {"decode_max_num_seqs": [4, 16]},
        "decode_hardware_sku": decode["system"],
    }
    workload = Workload(isl=32, osl=4, concurrency=1, request_count=2)

    def branches():
        return enumerate_branches(SmartSearchConfig(search_space=raw, workload=workload), max_seq_len=512)

    (branch,) = branches()
    for field, expected in [
        ("prefill_max_num_batched_tokens", 128),
        ("prefill_max_num_seqs", 4),
        ("decode_max_num_batched_tokens", 96),
        ("decode_max_num_seqs", 8),
        ("prefill_gpu_memory_utilization", 0.9),
        ("decode_gpu_memory_utilization", 0.9),
    ]:
        assert branch.knob_choices[field] == [expected]
        assert field not in branch.integer_ranges
    assert "decode_gpu_memory_utilization" not in branch.float_ranges
    raw["prefill_gpu_memory_utilization"] = [0.8]
    with pytest.raises(ValueError, match="prefill_gpu_memory_utilization=0.9"):
        branches()
    raw["prefill_gpu_memory_utilization"] = 0.9
    raw["prefill_max_num_batched_tokens"] = [64, 256]
    with pytest.raises(ValueError, match="prefill_max_num_batched_tokens=128"):
        branches()


@pytest.mark.parametrize("linear", [False, True], ids=["declared-grouped", "measured-linear"])
def test_mixed_fpm_scheduler_domains_preserve_each_valid_shape(grouped_case, linear):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(original))
    if linear:
        profile = _mixed_profile(profile)
        profile["deployments"][0]["resources"]["max_num_tokens"] = 96
    else:
        declared = _with_transfer_markers(original)["deployments"][1]["resources"]
        declared["max_num_tokens"] = 96
        profile["deployments"][1]["resources"] = declared
    raw = _pd_search(profile, root)
    for role in ("prefill", "decode"):
        raw[f"{role}_max_num_batched_tokens"] = [64, 96, 128, 256]
    config = SmartSearchConfig(
        search_space=raw,
        workload=Workload(isl=32, osl=3, concurrency=1, request_count=2),
    )
    (branch,) = enumerate_branches(config, max_seq_len=512)
    assert {c.prefill.shape.tp for c in branch.parallel_configs} == {1, 2}
    for role in ("prefill", "decode"):
        assert branch.knob_choices[f"{role}_max_num_batched_tokens"] == ([96, 128] if linear else [64, 96, 128])


@pytest.mark.parametrize("integer_range", [False, True])
def test_declared_grouped_window_keeps_only_scheduler_chunks_that_fit(grouped_case, integer_range):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.sample import unroll_sample
    from aisim.sweeper.sampler import make_branch_sampler
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    profile = _with_transfer_markers(profile)
    profile["context_length"] = 1024
    shared = profile["deployments"][0]
    resources = shared["resources"]
    resources["cache_groups"] = [
        dict(resources["cache_groups"][0]),
        dict(resources["cache_groups"][0], name="window", sliding_window=128),
    ]
    profile["deployments"] = [dict(deepcopy(shared), worker_type=role) for role in ("prefill", "decode")]
    # floor(0.9 * 4,096) - 2,278 gives prefill 1,408 bytes. Decode has its own larger pool.
    profile["deployments"][0]["resources"]["weights_bytes"] = 2178
    # Both roles read the same timing table at this TP shape.
    _write_timings(root, {**profile, "deployments": [shared]}, version="0.31.0", prefill_tokens=(64, 128))
    search = {**_pd_search(profile, root), "prefill_max_num_batched_tokens": [64, 128]}
    if integer_range:
        search["engine_integer_log_ranges"] = {"prefill_max_num_batched_tokens": [64, 128]}
    config = SmartSearchConfig(search_space=search, workload=Workload(isl=32, osl=3, concurrency=1, request_count=2))
    (branch,) = enumerate_branches(config, max_seq_len=1024)
    knob = "prefill_max_num_batched_tokens"
    if integer_range:
        assert branch.integer_ranges[knob] == (64, 96)
    else:
        assert branch.knob_choices[knob] == [64]
    prediction = _pd_prediction(profile, root)
    prediction["engine"]["context_length"] = 1024
    prediction["engine"]["workers"]["prefill"]["scheduler"]["max_batched_tokens"] = 64
    prediction["traffic"]["source"]["input_tokens"] = 32
    native = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    rows = make_branch_sampler(branch, study_id="window-capacity", algorithm="random", seed=19).suggest(10)
    assert rows
    for row in rows:
        tokens = row.selection["prefill_max_num_batched_tokens"]
        assert 64 <= tokens < 128
        sample = unroll_sample(
            search_space=config.search_space, selection=row.selection, parallel_config=row.parallel_config
        )
        for role in ("prefill", "decode"):
            sample[f"{role}_timing_model"] = getattr(native, f"{role}_engine_args")["timing_model"]
        rank = build_backend_deployment(sample, backend_version="0.31.0").prefill_engine_args
        assert rank["max_num_batched_tokens"] == tokens
        assert rank["kv_cache_capacity_bytes"] == 1408


@pytest.mark.parametrize("relative_load", [False, True], ids=["fixed", "kv-relative"])
def test_selected_scheduler_envelope_precedes_kv_load_materialization(grouped_case, relative_load):
    from unittest.mock import Mock

    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver
    from aisim.sweeper.sampler import make_branch_sampler
    from aisim.sweeper.search import _materialize_one
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(profile))
    profile["deployments"][1]["resources"].update(max_num_tokens=96, max_batch_size=8)
    raw = {**_pd_search(profile, root), "context_length": 512}
    # Insertion order also controls a seeded random sampler's dimension order.
    ranges = {
        f"{role}_{field}": bounds
        for role in ("decode", "prefill")
        for field, bounds in (
            ("max_num_seqs", [2, 16]),
            ("max_num_batched_tokens", [64, 256]),
        )
    }
    raw["engine_integer_log_ranges"] = ranges
    workload = Workload(
        isl=32,
        osl=3,
        request_count=2,
        **({"kv_load_ratio": 0.5} if relative_load else {"concurrency": 1}),
    )
    config = SmartSearchConfig(search_space=raw, workload=workload)
    (branch,) = enumerate_branches(config, max_seq_len=512)
    # This synthetic profile supplies cache geometry without timing tables.
    resolver = Mock(spec=ForwardPassEstimatorResolver)
    resolver.resolve_candidate.return_value = {}

    sampler = make_branch_sampler(branch, study_id="measured-tuples", algorithm="random", seed=42)
    rows = sampler.suggest(16)
    assert {row.parallel_config.prefill.shape.tp for row in rows} == {1, 2}
    for row in rows:
        tokens, seqs = (96, 8) if row.parallel_config.prefill.shape.tp == 1 else (128, 4)
        for role in ("prefill", "decode"):
            assert (row.selection[f"{role}_max_num_batched_tokens"], row.selection[f"{role}_max_num_seqs"]) == (
                tokens,
                seqs,
            )

    assert [name for name in branch.knob_choices if name in ranges] == list(ranges)
    assert ranges.keys() <= branch.log_discrete_choices
    for row in {r.parallel_config.prefill.shape.tp: r for r in rows}.values():
        candidate = row.parallel_config
        tokens, seqs = (96, 8) if candidate.prefill.shape.tp == 1 else (128, 4)
        for compatible in [True, False]:
            selection = dict(row.selection)
            if not compatible:
                selection["decode_max_num_seqs"] = 12 - seqs
            candidate_result, failure = _materialize_one(
                selection,
                candidate,
                config=config,
                goal=config.goal,
                providers={},
                provider_plans={},
                runner_factory=EngineReplayRunnerFactory(),
                estimator_resolver=resolver,
            )
            if compatible:
                assert failure is None, failure
                assert candidate_result is not None
            else:
                assert candidate_result is None
                assert (failure.outcome, failure.reason_category.value) == (
                    "infeasible",
                    "kv_capacity",
                )


def test_mixed_scheduler_log_range_excludes_budgets_unsupported_on_every_shape(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.sampler import make_branch_sampler
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(original))
    # The measured linear TP2 topology requires 128. The declared grouped TP1 allows up to 65.
    declared = _with_transfer_markers(original)["deployments"][1]["resources"]
    declared["max_num_tokens"] = 65
    profile["deployments"][1]["resources"] = declared
    raw = _pd_search(_mixed_profile(profile), root)
    fields = ["prefill_max_num_batched_tokens", "decode_max_num_batched_tokens"]
    raw["engine_integer_log_ranges"] = {name: [64, 128] for name in fields}
    config = SmartSearchConfig(search_space=raw, workload=Workload(isl=32, osl=3, request_count=2, concurrency=1))
    (branch,) = enumerate_branches(config, max_seq_len=512)
    assert {pair.prefill.shape.tp for pair in branch.parallel_configs} == {1, 2}
    suggestions = make_branch_sampler(branch, study_id="mixed", algorithm="random", seed=42).suggest(64)
    for row in suggestions:
        allowed = {64, 65} if row.parallel_config.prefill.shape.tp == 1 else {128}
        assert all(row.selection[name] in allowed for name in fields)
    for name in fields:
        assert {row.selection[name] for row in suggestions} == {64, 65, 128}
        assert name in branch.log_integer_ranges

    both_declared = _with_transfer_markers(original)
    both_declared["deployments"][1]["resources"] = declared
    raw["fpm_profile"] = _mixed_profile(both_declared)
    config = SmartSearchConfig(search_space=raw, workload=config.workload)
    (dense,) = enumerate_branches(config, max_seq_len=512)
    assert all(dense.integer_ranges[name] == (64, 128) for name in fields)


def test_grouped_heterogeneous_pd_search_keeps_only_valid_pairs(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    profile = _with_transfer_markers(profile)
    profile["deployments"] += [{**deepcopy(deployment), "system": "h100_sxm"} for deployment in profile["deployments"]]
    (root / "h100_sxm.yaml").write_bytes((root / "h200_sxm.yaml").read_bytes())
    raw = {**_pd_search(profile, root), "decode_hardware_sku": "h100_sxm"}
    config = SmartSearchConfig(search_space=raw, workload=Workload(isl=1152, osl=4, concurrency=1, request_count=2))
    (branch,) = enumerate_branches(config, max_seq_len=2048)
    # Each role is enumerated on its own hardware, and the pairs keep equal tensor parallelism.
    assert {(candidate.prefill.shape, candidate.decode.shape) for candidate in branch.parallel_configs} == {
        (shape, shape) for shape in {candidate.prefill.shape for candidate in branch.parallel_configs}
    }
    assert {candidate.prefill.shape.tp for candidate in branch.parallel_configs} == {1, 2}


def test_direct_pd_checks_transfer_only_for_deployment_pairs_in_the_gpu_range(grouped_case):
    profile, root = grouped_case
    profile = _mixed_profile(profile)
    for deployment in profile["deployments"]:
        deployment["backend_version"] = "0.32.0"
    # Linear ranks use one GPU. The grouped ranks lack transfer markers and
    # use two GPUs each, so no grouped pair can use exactly five GPUs.
    profile["deployments"][0].update(tp=1, dp=1, moe_tp=1, moe_ep=1)
    configs = parallel_configs_for(
        profile["model"],
        "h200_sxm",
        gpu_budget=5,
        min_gpu_budget=5,
        deployment_mode="disagg",
        backend="vllm",
        backend_version="0.32.0",
        fpm_profile=profile,
        systems_paths=[str(root)],
        max_seq_len=128,
        max_num_tokens=128,
        max_batch_size=4,
    )
    assert [(c.prefill.replicas, c.decode.replicas) for c in configs] == [(1, 4), (2, 3), (3, 2), (4, 1)]


def test_grouped_heterogeneous_pins_validate_one_deployment_pair_before_replica_filtering(grouped_case, monkeypatch):
    from aisim.config import engine
    from aisim.sweeper import model_hw
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    profile, root = grouped_case
    tensor = _with_transfer_markers(profile)["deployments"][0]
    profile["deployments"] = [tensor, {**deepcopy(tensor), "system": "h100_sxm"}]
    (root / "h100_sxm.yaml").write_bytes((root / "h200_sxm.yaml").read_bytes())
    ranks = [{"tp": 2, "moe_tp": 2, "replicas": i} for i in range(256, 0, -1)]
    raw = {
        **_pd_search(profile, root),
        "gpu_budget": 1024,
        "decode_hardware_sku": "h100_sxm",
        "parallel_configs_by_mode": {"disagg": [{"prefill": rank, "decode": rank} for rank in ranks]},
    }
    checks = []
    check_transfer = engine.grouped_pd_transfer_requirements

    def checked(prefill, decode, **kwargs):
        checks.append((prefill.system, decode.system))
        check_transfer(prefill, decode, **kwargs)

    monkeypatch.setattr(engine, "grouped_pd_transfer_requirements", checked)
    monkeypatch.setattr(model_hw, "DisaggParallelConfig", lambda **kw: pytest.fail("expanded an authored replica pair"))
    config = SmartSearchConfig(search_space=raw, workload=Workload(isl=1152, osl=4, concurrency=1, request_count=2))
    (branch,) = enumerate_branches(config, max_seq_len=2048)
    assert checks == [("h200_sxm", "h100_sxm")]
    assert [(c.prefill.replicas, c.decode.replicas) for c in branch.parallel_configs] == [
        (i, i) for i in range(256, 0, -1)
    ]


@pytest.mark.parametrize(
    "prefix_caching",
    [{"prefill": False, "decode": False}, {"prefill": True, "decode": True}, {}],
    ids=["off", "on", "defaults"],
)
@pytest.mark.parametrize(
    "contexts",
    [
        {},
        {"context_length": 1024},
        {"context_length": 1024, "prefill_context_length": 512, "decode_context_length": 768},
    ],
    ids=["profile-context", "shared-context", "role-context"],
)
def test_grouped_sweeper_pd_candidate_ranks_take_the_vllm_version(grouped_case, prefix_caching, contexts):
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.sample import unroll_sample

    profile, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(_with_state_group(profile)))
    profile["context_length"] = 1024
    _write_timings(root, profile, version="0.31.0")
    raw = {
        **_pd_search(profile, root),
        # A recommendation with a KV transfer lowers bytes_per_token "auto" into the search.
        "kv_transfer_bytes_per_token": "auto",
        "kv_transfer_bandwidth": 1.0,
        **contexts,
    }
    # Without settings, the search keeps its defaults: prefix caching on prefill workers and off on decode workers.
    raw.pop("prefill_enable_prefix_caching")
    raw.update({f"{role}_enable_prefix_caching": value for role, value in prefix_caching.items()})
    worker = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), replicas=1)
    sample = unroll_sample(
        search_space=SearchSpace.model_validate(raw),
        selection={
            "deployment_mode": "disagg",
            "backend": "vllm",
            "prefill_max_num_batched_tokens": 128,
            "prefill_max_num_seqs": 4,
            "decode_max_num_batched_tokens": 128,
            "decode_max_num_seqs": 4,
        },
        parallel_config=DisaggParallelConfig(prefill=worker, decode=worker),
    )
    prediction = _pd_prediction(profile, root)
    prediction["engine"]["context_length"] = 1024
    prediction["traffic"]["source"]["input_tokens"] = 128
    native = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    for role in ("prefill", "decode"):
        sample[f"{role}_timing_model"] = getattr(native, f"{role}_engine_args")["timing_model"]
    deployment = build_backend_deployment(sample, backend_version="0.31.0")
    defaults = {"prefill": True, "decode": False}
    for role, args in (("prefill", deployment.prefill_engine_args), ("decode", deployment.decode_engine_args)):
        # Each grouped rank reads the transfer rules of its version and derives the payload from its groups.
        assert (args["vllm_version"], args["kv_transfer_bandwidth"]) == ("0.31.0", 1.0)
        assert "kv_transfer_bytes_per_token" not in args
        assert args["kv_transfer_timing_mode"] == "destination_missing"
        assert args["enable_prefix_caching"] is prefix_caching.get(role, defaults[role])
        # Cold and prefix-cached ranks keep explicit contexts or fall back to the profile's.
        assert args["max_model_len"] == contexts.get(f"{role}_context_length", contexts.get("context_length", 1024))
        assert args["kv_cache_groups"]
        if args["enable_prefix_caching"]:
            assert args["prefix_match_unit"] == 64
        else:
            assert "prefix_match_unit" not in args

    if not contexts:
        archived = deepcopy(sample)
        archived["fpm_profile"]["context_length"] = 2048
        for role in ("prefill", "decode"):
            archived[f"{role}_timing_model"]["config"]["fpm_profile"]["context_length"] = 2048
        with pytest.raises(ValueError, match="context_length|max_model_len"):
            build_backend_deployment(archived, backend_version="0.31.0")


@reads_saved_config
@pytest.mark.parametrize("version", ["0.31.0", "0.33.0"])
@pytest.mark.parametrize("prefill_cache,decode_cache", [(False, False), (True, True), (True, False)])
def test_grouped_pd_recommendation_replays_every_candidate(
    grouped_case, tmp_path, monkeypatch, prefill_cache, decode_cache, version
):
    from aisim.recommend import _run_recommendation
    from aisim.sweeper import SweepResult
    from aisim.sweeper.result import CandidateStatus

    monkeypatch.setattr("aisim.recommend.run_recommendation", _run_recommendation)
    profile, root = grouped_case
    if prefill_cache or decode_cache:
        profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    profile = _with_transfer_markers(profile, version=version)
    _write_timings(root, profile, version=version)
    raw = _pd_prediction(profile, root, bandwidth=1.0)
    if prefill_cache or decode_cache:
        aggregated = _prefix_caching_prediction(profile, root, version)
        raw["engine"]["context_length"] = aggregated["engine"]["context_length"]
        raw["traffic"] = aggregated["traffic"]
    for name, worker in raw["engine"]["workers"].items():
        worker["parallelism"] = {"preset": "default"}
        worker["kv_cache"]["prefix_caching"] = prefill_cache if name == "prefill" else decode_cache
    raw["optimization"] = {"constraints": {"max_candidate_gpus": 4}}
    raw["optimizer"] = {"algorithm": "random", "max_trials": 2, "parallelism": 1}
    path = tmp_path / "recommend.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "recommendation"
    assert cli.main(["recommend", "-c", str(path), "--output-dir", str(output)]) == 0
    result = SweepResult.from_json((output / "recommendation.json").read_text())
    assert sorted((c.config["prefill_tp"], c.config["decode_tp"]) for c in result.candidates) == [(1, 1), (2, 2)]
    assert all(candidate.status is CandidateStatus.FEASIBLE for candidate in result.candidates)
    exported_path = output / "recommendations/0001.yaml"
    exported = CorePredictionConfig.from_yaml(exported_path)
    assert exported.engine.kv_transfer.bandwidth_gb_per_second == 1.0
    assert exported.engine.workers.prefill.kv_cache.prefix_caching is prefill_cache
    assert exported.engine.workers.decode.kv_cache.prefix_caching is decode_cache
    if prefill_cache and not decode_cache:
        trial = tmp_path / "prediction"
        assert (
            cli.main(
                [
                    "predict",
                    "-c",
                    str(exported_path),
                    "--capture-per-request",
                    "--output-dir",
                    str(trial),
                ]
            )
            == 0
        )
        prediction = json.loads((trial / "prediction.json").read_text())
        assert prediction["completed_requests"] == 2
        assert [r["reused_input_tokens"] for r in prediction["per_request"]] == [0, 512]
        assert [r["decode_reused_input_tokens"] for r in prediction["per_request"]] == [
            0,
            0,
        ]


@reads_saved_config
@pytest.mark.parametrize(
    "cheap_first, pinned_tp, expected", [(False, None, 2), (True, None, 2), (False, 1, 2), (False, 2, 4)]
)
def test_grouped_min_gpus_recommendation_tries_the_smallest_measured_domain_first(
    grouped_case, tmp_path, monkeypatch, cheap_first, pinned_tp, expected
):
    from aisim.recommend import _run_recommendation

    monkeypatch.setattr("aisim.recommend.run_recommendation", _run_recommendation)
    original, root = grouped_case
    profile = _with_transfer_markers(original)
    profile["deployments"][1].update(dp=1, moe_ep=1)
    profile["deployments"][1]["resources"]["max_num_tokens"] = 256
    if cheap_first:
        profile["deployments"].reverse()
    _write_timings(root, profile, version="0.31.0", prefill_tokens=(16, 32, 64, 96, 128, 256))
    raw = _pd_prediction(profile, root, bandwidth=1.0)
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = (
            {"preset": "default"}
            if pinned_tp is None
            else {
                "preset": False,
                "replicas": 1,
                "tensor": pinned_tp,
                "pipeline": 1,
                "attention_data": 1,
                "moe_tensor": pinned_tp,
                "moe_expert": 1,
            }
        )
        worker["scheduler"] = {"max_sequences": 4, "max_batched_tokens": 128}
        worker["kv_cache"]["prefix_caching"] = False
    raw["engine"]["context_length"] = 512
    raw["evaluation"] = {"sla": {"e2e_ms": 100_000.0}}
    raw["optimization"] = {"target": "min_gpus", "constraints": {"max_candidate_gpus": 4}}
    raw["traffic"]["source"].update(input_tokens=32, output_tokens=2)
    raw["traffic"]["load"] = {"type": "concurrency", "concurrency": 1}
    raw["optimizer"] = {"algorithm": "random", "max_trials": 1, "parallelism": 1, "seed": 5}
    path = tmp_path / "min-gpus.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert cli.main(["recommend", "-c", str(path), "--output-dir", str(tmp_path / "out")]) == 0
    (candidate,) = json.loads((tmp_path / "out/recommendation.json").read_text())["candidates"]
    assert (candidate["status"], candidate["used_gpus"]) == ("feasible", expected)


def _prefix_search(profile, root, version):
    return {
        **_mixed_search(profile, root),
        "fpm_profile": profile,
        "backend_version": version,
    }


@pytest.mark.parametrize(
    "case,error",
    [
        ("no_evidence", "prefix_caching=false for cold replay"),
        ("probe_without_prefix_caching", "prefix_caching=false for cold replay"),
        ("probe_without_hash_block", "prefix_caching=false for cold replay"),
        (
            "unmarked_group",
            "every cache group to declare prefix_cacheable; "
            "set prefix_cacheable \\(true or false\\) on each cache group",
        ),
        ("convolution_group", None),
        (
            "non_cacheable_convolution",
            "kv_cache_groups with enable_prefix_caching=true do not model a convolution group with "
            "prefix_cacheable=false; turn prefix caching off to replay it cold",
        ),
        (
            "non_cacheable_window",
            "kv_cache_groups with enable_prefix_caching=true do not model a sliding-window attention group with "
            "prefix_cacheable=false; describe a ring buffer as a state group with blocks_per_request: 1 and "
            "prefix_cacheable: false, and turn prefix caching off for a bounded replay window, which replay does not "
            "model",
        ),
        ("non_cacheable_full_attention", None),
        (
            "state_without_align",
            "requires mamba_cache_mode=align for a prefix-cacheable state group",
        ),
        ("vllm_0320", None),
        ("vllm_0330", None),
        ("vllm_0300", "is modeled for vLLM 0.31.0, 0.32.0 and 0.33.0 only"),
        ("unequal_pages", "requires equal page_size_bytes across cache groups"),
        (
            "other_unit",
            "must equal the profile's hash_block_size_tokens for a grouped FPM cache",
        ),
    ],
)
def test_grouped_prefix_caching_needs_vllm_evidence_with_align_mode(grouped_case, case, error):
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    version = {
        "no_evidence": "0.25.1",
        "vllm_0320": "0.32.0",
        "vllm_0330": "0.33.0",
        "vllm_0300": "0.30.0",
    }.get(case, "0.31.0")
    profile = _with_state_group(profile)
    if case != "no_evidence":
        profile = _with_prefix_evidence(profile, version=version)
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        if case == "probe_without_prefix_caching":
            resources["runtime_memory"].update(enable_prefix_caching=False, mamba_cache_mode="none")
        elif case == "probe_without_hash_block":
            del resources["runtime_memory"]["hash_block_size_tokens"]
        elif case == "unmarked_group":
            del resources["cache_groups"][1]["prefix_cacheable"]
        elif case == "convolution_group":
            resources["cache_groups"].append(dict(_CONVOLUTION_GROUP))
        elif case == "non_cacheable_convolution":
            resources["cache_groups"].append({**_CONVOLUTION_GROUP, "prefix_cacheable": False})
        elif case == "non_cacheable_window":
            # The window group of the fixture, as the Rust rule table refuses it.
            resources["cache_groups"][1]["prefix_cacheable"] = False
        elif case == "non_cacheable_full_attention":
            # A full-attention group that opts out takes no part in hits, as in vLLM.
            resources["cache_groups"][0]["prefix_cacheable"] = False
        elif case == "state_without_align":
            resources["runtime_memory"]["mamba_cache_mode"] = "none"
        elif case == "unequal_pages":
            resources["cache_groups"][1]["page_size_bytes"] = 16
    raw = _prediction(profile, root)
    raw["engine"]["backend_version"] = version
    cache = raw["engine"]["workers"]["aggregated"]["kv_cache"]
    cache["prefix_caching"] = True
    if case == "other_unit":
        cache["prefix_match_unit"] = 32
    # The search space has no prefix_match_unit, so only the prediction can state another unit.
    search = None if case == "other_unit" else _prefix_search(profile, root, version)
    if error is None:
        CorePredictionConfig.model_validate(raw)
        SearchSpace.model_validate(search)
        return
    with pytest.raises(ValidationError, match=error):
        CorePredictionConfig.model_validate(raw)
    if search is not None:
        with pytest.raises(ValidationError, match=error):
            SearchSpace.model_validate(search)


def test_grouped_cold_replay_text_names_the_field_of_each_gate(grouped_case):
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_state_group(profile)  # no prefix-caching evidence
    raw = _prediction(profile, root)
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"] = True
    # pydantic puts "Value error, " before the text of a ValueError and " [type=" after it.
    text = "Value error, grouped FPM cache requires {}=false for cold replay [type="
    with pytest.raises(ValidationError, match=re.escape(text.format("kv_cache.prefix_caching"))):
        CorePredictionConfig.model_validate(raw)
    with pytest.raises(ValidationError, match=re.escape(text.format("agg_enable_prefix_caching"))):
        SearchSpace.model_validate(_prefix_search(profile, root, "0.25.1"))


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_grouped_prefix_caching_replays_with_reuse(grouped_case, tmp_path, version):
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    _write_timings(root, profile, version=version)
    raw = _prefix_caching_prediction(profile, root, version)
    args = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment.agg_engine_args
    assert (
        args["enable_prefix_caching"],
        args["prefix_match_unit"],
        args["vllm_version"],
    ) == (True, 64, version)
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "prediction"
    assert (
        cli.main(
            [
                "predict",
                "-c",
                str(path),
                "--output-dir",
                str(output),
                "--capture-per-request",
            ]
        )
        == 0
    )
    report = json.loads((output / "prediction.json").read_text())
    assert report["completed_requests"] == 2
    # Every version keeps the state at 512, the last 64-token boundary below the 520-token prompt, so the
    # identical second request reuses 512 tokens.
    assert [row["reused_input_tokens"] for row in report["per_request"]] == [0, 512]


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
@pytest.mark.parametrize(
    "host",
    [
        {"num_host_blocks": 64},
        {"num_host_blocks": 64, "connector": "offloading_v0_32"},
        {"num_host_blocks": 64, "scope": "cluster_shared"},
    ],
)
def test_grouped_prefix_caching_refuses_host_offload(grouped_case, version, host):
    profile, root = grouped_case
    raw = _prefix_caching_prediction(_with_prefix_evidence(profile, version=version), root, version)
    CorePredictionConfig.model_validate(raw)
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["host_offload"] = host
    with pytest.raises(ValidationError, match="only HBM"):
        CorePredictionConfig.model_validate(raw)


def test_grouped_prefix_caching_rank_takes_the_probe_hash_block(grouped_case):
    profile, root = grouped_case
    raw = _prefix_caching_prediction(_with_prefix_evidence(_with_state_group(profile)), root, "0.31.0")

    def engine_args():
        return prediction_to_replay_spec(CorePredictionConfig.model_validate(raw)).backend_deployment.agg_engine_args

    implicit = engine_args()
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_match_unit"] = 64
    assert engine_args() == implicit
    # The Rust gate also refuses a rank without max_model_len. The compiler writes it for every vLLM rank.
    assert (
        implicit["prefix_match_unit"],
        implicit["vllm_version"],
        implicit["max_model_len"],
    ) == (64, "0.31.0", 1024)
    raw["engine"]["workers"]["aggregated"]["kv_cache"] = {"prefix_caching": False}
    assert not {"prefix_match_unit", "vllm_version"} & engine_args().keys()


def test_grouped_rank_without_prefix_caching_refuses_prefix_match_unit(grouped_case):
    # Only prefix caching reads the unit of a grouped rank, and a grouped profile cannot use state_cache.
    profile, root = grouped_case
    raw = _prediction(profile, root)
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_match_unit"] = 64
    error = "kv_cache.prefix_match_unit on a grouped FPM cache requires kv_cache.prefix_caching=true"
    with pytest.raises(ValidationError, match=error):
        CorePredictionConfig.model_validate(raw)
    # A linear deployment keeps the text of a linear cache.
    raw = _prediction(_mixed_profile(profile), root)
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_match_unit"] = 64
    with pytest.raises(ValidationError, match="prefix_match_unit currently requires state_cache"):
        CorePredictionConfig.model_validate(raw)


@pytest.mark.parametrize(
    "hash_block,budget,refused",
    [(2176, 8190, True), (2176, 8192, False), (2174, 8192, True)],
)
def test_glm_grid_refuses_off_grid_units_and_budgets(grouped_case, hash_block, budget, refused):
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_prefix_evidence(profile, hash_block=hash_block)
    profile["architecture"] = "Glm5NextForConditionalGeneration"
    for deployment in profile["deployments"]:
        # Runtime memory requires the exact recorded budget.
        deployment["resources"]["max_num_tokens"] = budget
    raw = _prediction(profile, root)
    raw["engine"]["backend_version"] = "0.31.0"
    worker = raw["engine"]["workers"]["aggregated"]
    worker["kv_cache"]["prefix_caching"] = True
    worker["scheduler"]["max_batched_tokens"] = budget
    search = {
        **_prefix_search(profile, root, "0.31.0"),
        "agg_max_num_batched_tokens": [budget],
    }
    if not refused:
        CorePredictionConfig.model_validate(raw)
        SearchSpace.model_validate(search)
        return
    error = "GLM-5.3-Flash prefix caching requires prefix_match_unit and max_batched_tokens that are multiples of 4"
    with pytest.raises(ValidationError, match=error):
        CorePredictionConfig.model_validate(raw)
    with pytest.raises(ValidationError, match=error):
        SearchSpace.model_validate(search)


@reads_saved_config
def test_grouped_plan_keeps_prefix_caching_on_with_evidence_and_validation_cold(grouped_case, tmp_path, monkeypatch):
    profile, _root = grouped_case
    profile = _with_prefix_evidence(profile)
    # Onboarding keeps the context within the probe's max_model_len (support/cli.py:317-320).
    plan, output = _plan_and_validate_weka(profile, tmp_path, monkeypatch, version="0.31.0", context_length=1024)
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is True
    validation = json.loads((output / "validation.json").read_text())
    assert validation["status"] == "covered"
    # validate-fpm tests FPM timing, so its replay stays cold.
    saved = CorePredictionConfig.from_yaml(output / "predict.yaml")
    assert saved.engine.workers.aggregated.kv_cache.prefix_caching is False


def test_cold_validation_drops_the_unit_that_only_prefix_caching_reads(grouped_case, tmp_path, monkeypatch):
    from aisim.support.validation import _prediction_config

    profile, _root = grouped_case
    plan, _output = _plan_and_validate_weka(
        _with_prefix_evidence(profile),
        tmp_path,
        monkeypatch,
        version="0.31.0",
        context_length=1024,
    )
    # The profile's hash block is a valid prefix_match_unit for a grouped rank with prefix caching. The plan does not
    # write it, and validate-fpm refuses a changed pilot, so the test gives such a pilot to _prediction_config.
    pilot = yaml.safe_load((plan / "predict/pilot.yaml").read_text())
    cache = pilot["engine"]["workers"]["aggregated"]["kv_cache"]
    cache["prefix_match_unit"] = 64
    CorePredictionConfig.model_validate(pilot)
    edited = tmp_path / "edited"
    (edited / "predict").mkdir(parents=True)
    (edited / "predict/pilot.yaml").write_text(yaml.safe_dump(pilot))
    # On a grouped rank only prefix caching reads the unit, so the cold replay turns prefix caching off and drops it.
    cold = _prediction_config(
        SupportRequest.from_yaml(plan / "request.yaml"),
        edited,
        tmp_path / "trace.jsonl",
    )
    del cache["prefix_match_unit"]
    assert cold["engine"]["workers"]["aggregated"]["kv_cache"] == {
        **cache,
        "prefix_caching": False,
    }


def test_grouped_plan_without_the_probe_hash_block_stays_cold(grouped_case, tmp_path, monkeypatch):
    # Replay hashes prompts in blocks of the profile's hash block, so runtime memory without it is no evidence.
    profile, _root = grouped_case
    profile = _with_prefix_evidence(profile)
    for deployment in profile["deployments"]:
        del deployment["resources"]["runtime_memory"]["hash_block_size_tokens"]
    plan, _output = _plan_and_validate_weka(profile, tmp_path, monkeypatch, version="0.31.0", context_length=1024)
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False


@pytest.mark.parametrize("version", ["0.30.0", "0.25.1"])
def test_grouped_plan_on_an_unmodeled_vllm_version_stays_cold(grouped_case, tmp_path, monkeypatch, version):
    # Replay models grouped prefix caching for vLLM 0.31.0, 0.32.0 and 0.33.0 only, so a hand-made profile of another
    # version with evidence and markers plans the cold replay that it planned before.
    profile, _root = grouped_case
    profile = _with_prefix_evidence(profile, version=version)
    plan, output = _plan_and_validate_weka(profile, tmp_path, monkeypatch, version=version, context_length=1024)
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False
    assert json.loads((output / "validation.json").read_text())["status"] == "covered"


@pytest.mark.parametrize("unsupported", ["state_without_align", "non_cacheable_convolution"])
def test_grouped_plan_that_fails_a_prefix_caching_requirement_stays_cold(
    grouped_case, tmp_path, monkeypatch, unsupported
):
    # A hand-made profile with evidence and markers on a modeled version still plans the cold replay that it planned
    # before when the deployment fails another grouped prefix-caching requirement, and that replay runs.
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile))
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        if unsupported == "state_without_align":
            resources["runtime_memory"]["mamba_cache_mode"] = "none"
        else:
            resources["cache_groups"].append({**_CONVOLUTION_GROUP, "prefix_cacheable": False})
    plan, output = _plan_and_validate_weka(profile, tmp_path, monkeypatch, version="0.31.0", context_length=1024)
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False
    assert json.loads((output / "validation.json").read_text())["status"] == "covered"
    assert json.loads((output / "prediction/prediction.json").read_text())["completed_requests"] == 2


def test_grouped_plan_with_a_prefix_cacheable_convolution_group_keeps_prefix_caching_on(
    grouped_case, tmp_path, monkeypatch
):
    # The Rust rule table takes a prefix-cacheable convolution group as a sliding window, so a hand-made profile with
    # evidence and markers on a modeled version plans prefix caching on with such a group. validate-fpm tests FPM
    # timing, so its replay stays cold and runs.
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile))
    for deployment in profile["deployments"]:
        deployment["resources"]["cache_groups"].append(dict(_CONVOLUTION_GROUP))
    plan, output = _plan_and_validate_weka(profile, tmp_path, monkeypatch, version="0.31.0", context_length=1024)
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is True
    assert json.loads((output / "validation.json").read_text())["status"] == "covered"
    cold = json.loads((output / "prediction/prediction.json").read_text())
    assert cold["completed_requests"] == 2
    assert cold["prefix_cache_reused_ratio"] == 0

    # Two identical 520-token prompts at concurrency one can reuse the checkpoint at 512 tokens.
    warm = tmp_path / "warm"
    assert (
        cli.main(
            [
                "predict",
                "-c",
                str(plan / "predict/pilot.yaml"),
                "--set",
                "traffic.source.input_tokens=520",
                "--set",
                "traffic.source.cached_prefix_tokens=520",
                "--set",
                "traffic.stop.requests=2",
                "--output-dir",
                str(warm),
                "--detail",
                "memory",
                "--capture-per-request",
            ]
        )
        == 0
    )
    report = json.loads((warm / "prediction.json").read_text())
    assert report["completed_requests"] == 2
    memory = report["details"]["sections"]["memory"]["roles"]["aggregated"]
    assert _CONVOLUTION_GROUP in memory["cache_groups"]
    assert [row["reused_input_tokens"] for row in report["per_request"]] == [0, 512]


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_grouped_sweeper_candidate_rank_takes_the_probe_hash_block(grouped_case, prefix_caching):
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.sample import unroll_sample

    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile))
    raw = {
        **_prefix_search(profile, root, "0.31.0"),
        "agg_enable_prefix_caching": prefix_caching,
    }
    sample = unroll_sample(
        search_space=SearchSpace.model_validate(raw),
        selection={
            "deployment_mode": "agg",
            "backend": "vllm",
            "agg_max_num_batched_tokens": 128,
            "agg_max_num_seqs": 4,
        },
        parallel_config=ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), replicas=1),
    )
    args = build_backend_deployment(sample, backend_version="0.31.0").agg_engine_args
    if prefix_caching:
        # Without a search context length, the rank takes the profile's.
        assert (
            args["prefix_match_unit"],
            args["vllm_version"],
            args["max_model_len"],
        ) == (64, "0.31.0", 2048)
    else:
        assert not {"prefix_match_unit", "vllm_version", "max_model_len"} & args.keys()


@reads_saved_config
def test_grouped_prefix_caching_recommendation_replays_every_candidate(grouped_case, tmp_path, monkeypatch):
    from aisim.recommend import _run_recommendation
    from aisim.sweeper import SweepResult
    from aisim.sweeper.result import CandidateStatus

    monkeypatch.setattr("aisim.recommend.run_recommendation", _run_recommendation)
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile))
    _write_timings(root, profile, version="0.31.0")
    raw = _prefix_caching_prediction(profile, root, "0.31.0")
    raw["engine"]["workers"]["aggregated"]["parallelism"] = {"preset": "default"}
    raw["optimization"] = {"constraints": {"max_candidate_gpus": 2}}
    raw["optimizer"] = {"algorithm": "random", "max_trials": 2, "parallelism": 1}
    path = tmp_path / "recommend.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "recommendation"
    assert cli.main(["recommend", "-c", str(path), "--output-dir", str(output)]) == 0
    result = SweepResult.from_json((output / "recommendation.json").read_text())
    # Both topologies replay. A candidate that the Rust gate refused would be failed with "replay failed".
    assert len(result.candidates) == 2
    assert all(candidate.status is CandidateStatus.FEASIBLE for candidate in result.candidates)
    exported = CorePredictionConfig.from_yaml(output / "recommendations/0001.yaml")
    assert exported.engine.workers.aggregated.kv_cache.prefix_caching is True


def test_grouped_sweeper_checks_each_candidate_budget_before_replay(grouped_case):
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.sample import unroll_sample

    profile, root = grouped_case
    profile = _with_prefix_evidence(profile, hash_block=2176)
    profile["architecture"] = "Glm5NextForConditionalGeneration"
    # The search gate checks the largest budget, 8192. The 8190 candidate is refused when its rank is built.
    search = SearchSpace.model_validate(
        {
            **_prefix_search(profile, root, "0.31.0"),
            "agg_max_num_batched_tokens": [8190, 8192],
        }
    )
    sample = unroll_sample(
        search_space=search,
        selection={
            "deployment_mode": "agg",
            "backend": "vllm",
            "agg_max_num_batched_tokens": 8190,
            "agg_max_num_seqs": 4,
        },
        parallel_config=ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), replicas=1),
    )
    with pytest.raises(ValueError, match="max_batched_tokens that are multiples of 4"):
        build_backend_deployment(sample, backend_version="0.31.0")


@pytest.mark.parametrize("pages", [30, 31])
def test_grouped_sweeper_admits_an_align_pool_only_from_the_startup_count(grouped_case, pages):
    from aisim.sweeper.model_hw import NoViableParallelConfig

    # At the 1,024-token context and the 128-token chunk, one request needs 16 pages of the full group, 13 of the
    # 512-token window group (cdiv(min(511 + 2 * 128, 1024), 64) + 1, with two batches in flight; v0.33.0
    # kv_cache_interface.py:918-955) and 2 + c = 2 of the state group in align mode (v0.33.0
    # kv_cache_interface.py:1135-1141): 31 pages of 64 bytes. A pool of 30 pages admits no shape, and a pool of 31
    # admits both shapes of the fixture, which carry the same groups and pool.
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["kv_cache_bytes"] = pages * 64

    def shapes():
        candidates = parallel_configs_for(
            profile["model"],
            "h200_sxm",
            backend="vllm",
            backend_version="0.33.0",
            deployment_mode="agg",
            gpu_budget=2,
            max_num_tokens=128,
            max_batch_size=4,
            memory_fraction=0.9,
            max_seq_len=1024,
            fpm_profile=profile,
            systems_paths=[str(root)],
        )
        return sorted({candidate.shape.strategy for candidate in candidates})

    if pages == 30:
        with pytest.raises(NoViableParallelConfig):
            shapes()
    else:
        assert shapes() == ["dep", "tp"]


def _grouped_agg_sample(profile, root, budget):
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.sample import unroll_sample

    search = SearchSpace.model_validate(
        {**_prefix_search(profile, root, "0.31.0"), "agg_max_num_batched_tokens": [budget]}
    )
    return unroll_sample(
        search_space=search,
        selection={
            "deployment_mode": "agg",
            "backend": "vllm",
            "agg_max_num_batched_tokens": budget,
            "agg_max_num_seqs": 4,
        },
        parallel_config=ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), replicas=1),
    )


def test_grouped_sweeper_loads_the_profile_once_per_candidate(grouped_case, monkeypatch):
    from aisim.sweeper import deploy
    from aisim_core.fpm_profile import FpmModelProfile
    from aisim_core.sdk.fpm_profile import load_fpm_profile as load

    # Every name of the loader ends in this one validation, so the count sees a load through any of them.
    loads = []
    validate = FpmModelProfile.model_validate

    def counted(cls, value, **kwargs):
        loads.append(value)
        return validate(value, **kwargs)

    monkeypatch.setattr(FpmModelProfile, "model_validate", classmethod(counted))
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile))
    sample = _grouped_agg_sample(profile, root, 128)
    # The search validation that makes a sample loads the profile too, so the count starts after it.
    loads.clear()
    args = deploy.build_backend_deployment(sample, backend_version="0.31.0").agg_engine_args
    # An aggregated rank with prefix caching reads the profile once.
    assert len(loads) == 1
    # A profile given as JSON text or as a loaded model builds the same rank as the dict that the search stores.
    for value in (json.dumps(sample["fpm_profile"]), load(sample["fpm_profile"])):
        assert (
            deploy.build_backend_deployment({**sample, "fpm_profile": value}, backend_version="0.31.0").agg_engine_args
            == args
        )
    # An aggregated rank without prefix caching never reads the profile. So it does not load it, and a profile that
    # the loader refuses builds the same rank.
    loads.clear()
    off = {**sample, "agg_enable_prefix_caching": False}
    off_args = deploy.build_backend_deployment(off, backend_version="0.31.0").agg_engine_args
    refused = {**off, "fpm_profile": {**sample["fpm_profile"], "context_length": 0}}
    assert deploy.build_backend_deployment(refused, backend_version="0.31.0").agg_engine_args == off_args
    assert not loads


def test_a_build_error_outside_the_prefix_caching_rules_stays_failed(grouped_case):
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper import deploy
    from aisim.sweeper import search as search_module
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.replay import ForwardPassEstimatorSpec
    from aisim.sweeper.result import ReasonCategory

    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile))
    sample = _grouped_agg_sample(profile, root, 128)
    # The profile holds no deployment of vLLM 0.29.0. That is a fault of the inputs, not an engine setting.
    with pytest.raises(ValueError, match="no matching FPM deployment profile") as error:
        deploy.build_backend_deployment(sample, backend_version="0.29.0")
    assert not isinstance(error.value, deploy.InfeasibleEngineSetting)
    # A profile that the loader refuses is a fault of the inputs too.
    refused = {**sample, "fpm_profile": {**sample["fpm_profile"], "context_length": 0}}
    with pytest.raises(ValueError, match="context_length") as error:
        deploy.build_backend_deployment(refused, backend_version="0.31.0")
    assert not isinstance(error.value, deploy.InfeasibleEngineSetting)

    class OtherVersion:
        def resolve_candidate(self, sample):
            config = {
                "model": sample["model_name"],
                "system": "h200_sxm",
                "backend": "vllm",
                "backend_version": "0.29.0",
                "database_mode": "SILICON",
                "estimation_mode": "fpm_interpolation",
            }
            return {"agg": ForwardPassEstimatorSpec(config=config)}

    config = SmartSearchConfig(
        search_space=_prefix_search(profile, root, "0.31.0"),
        workload=Workload(isl=1152, osl=4, concurrency=1, request_count=2),
    )
    prepared, result = search_module._materialize_one(
        {"deployment_mode": "agg", "backend": "vllm", "agg_max_num_batched_tokens": 128, "agg_max_num_seqs": 4},
        ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), replicas=1),
        config=config,
        goal=config.goal,
        providers={},
        provider_plans={},
        runner_factory=EngineReplayRunnerFactory(),
        estimator_resolver=OtherVersion(),
    )
    assert prepared is None
    assert (result.outcome, result.reason_category) == ("failed", ReasonCategory.CANDIDATE_MATERIALIZATION)
    assert result.reason.startswith("candidate build failed: ValueError: no matching FPM deployment profile")


def test_grouped_sweeper_marks_an_off_grid_budget_infeasible_with_a_short_reason(grouped_case, caplog):
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper import search as search_module
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.result import ReasonCategory

    profile, root = grouped_case
    profile = _with_prefix_evidence(profile, hash_block=2176)
    profile["architecture"] = "Glm5NextForConditionalGeneration"
    # The search gate checks the largest budget, 8192. The 8190 candidate is refused when its rank is built.
    config = SmartSearchConfig(
        search_space={**_prefix_search(profile, root, "0.31.0"), "agg_max_num_batched_tokens": [8190, 8192]},
        workload=Workload(isl=1152, osl=4, concurrency=1, request_count=2),
    )

    class NoEstimators:
        # The synthetic checkpoint names another architecture, so the exact estimator cannot be built. The candidate
        # takes the search's backend version, as a candidate without estimators does.
        def resolve_candidate(self, sample):
            return {}

    prepared, result = search_module._materialize_one(
        {"deployment_mode": "agg", "backend": "vllm", "agg_max_num_batched_tokens": 8190, "agg_max_num_seqs": 4},
        ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), replicas=1),
        config=config,
        goal=config.goal,
        providers={},
        provider_plans={},
        runner_factory=EngineReplayRunnerFactory(),
        estimator_resolver=NoEstimators(),
    )
    assert prepared is None
    assert (result.outcome, result.reason_category) == ("infeasible", ReasonCategory.BACKEND_TOPOLOGY)
    assert result.reason == (
        "candidate engine settings infeasible: GLM-5.3-Flash prefix caching requires prefix_match_unit and "
        "max_batched_tokens that are multiples of 4"
    )
    assert "Sweeper candidate build failed" not in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def _onboarding_plan(
    profile,
    tmp_path,
    capsys,
    version,
    runtime_version=None,
    context_length=1024,
    *,
    worker_type=None,
    max_num_tokens=128,
    earlier_commands=False,
):
    """Run `aisim onboard plan` for one grouped profile and return its stderr and its files, with tmp_path removed.

    With ``earlier_commands`` the plan carries the commands of a planner before `--fpm-system-spec`, for a test that
    edits it into the plan that an earlier planner saved. The plan check itself then runs unpatched.
    """
    request = SupportRequest.model_validate(
        {
            **({} if worker_type is None else {"worker_type": worker_type}),
            "identity": {
                "model": profile["model"],
                "model_revision": profile["model_revision"],
                "model_kind": "moe",
                "framework_version": version,
                "runtime_framework_version": runtime_version,
                "gpu": "h200_sxm",
                "interconnect": "nvswitch",
            },
            "search": {
                "tensor_parallel": 2,
                "attention_data_parallel": 1,
                "moe_tensor_parallel": 2,
                "moe_expert_parallel": 1,
                "context_length": context_length,
            },
            "workload": {"input_tokens": 512, "output_tokens": 4},
            "collection": {"max_num_tokens": max_num_tokens, "max_batch_size": 4},
            "fpm_profile": profile,
        }
    )
    path = tmp_path / "request.yaml"
    path.write_text(yaml.safe_dump(request.model_dump(mode="json", exclude_none=True), sort_keys=False))
    plan = tmp_path / "collection"
    capsys.readouterr()
    with pytest.MonkeyPatch.context() as patch:
        if earlier_commands:
            _commands_like_an_earlier_planner(patch)
        assert cli.main(["onboard", "plan", "--config", str(path), "--output-dir", str(plan)]) == 0
    stderr = capsys.readouterr().err
    files = {
        str(item.relative_to(plan)): item.read_bytes().replace(str(tmp_path).encode(), b"<tmp>")
        for item in sorted(plan.rglob("*"))
        if item.is_file()
    }
    return stderr, files


def test_grouped_onboarding_plan_with_cold_offline_cache(grouped_case, tmp_path, monkeypatch, capsys):
    from aisim_core.sdk import perf_database

    profile, _ = grouped_case
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    _onboarding_plan(profile, tmp_path, capsys, "0.25.1")
    assert not (tmp_path / "empty-cache").exists()


def _not_modeled(version):
    return (
        f"Grouped prefix caching is not modeled for vLLM {version}, so the plan of this profile runs without prefix "
        "caching, although its runtime memory records prefix caching on."
    )


@reads_saved_config
def test_grouped_plan_of_a_version_without_rules_records_and_prints_that_prefix_caching_is_not_modeled(
    grouped_case, tmp_path, capsys
):
    # A hand-made profile of vLLM 0.30.0 records prefix caching on, but the rule table models vLLM 0.31.0, 0.32.0
    # and 0.33.0 only. The plan stays cold, and the plan file and the command output say why.
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.30.0")
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, "0.30.0")
    assert stderr.strip() == _not_modeled("0.30.0")
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load(files[name])["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False
    assert _plan_reason(files) == _not_modeled("0.30.0")
    # The other plan files hold no note.
    assert all(b"not modeled" not in content for name, content in files.items() if name != "support-plan.json")


@reads_saved_config
@pytest.mark.parametrize(
    "version,probe_prefix_caching",
    [("0.33.0", False), ("0.33.0", True), ("0.31.0", True), ("0.32.0", True)],
)
def test_grouped_plan_prints_no_prefix_caching_note_without_probe_prefix_caching_or_on_a_modeled_version(
    grouped_case, tmp_path, capsys, version, probe_prefix_caching
):
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    if not probe_prefix_caching:
        for deployment in profile["deployments"]:
            deployment["resources"]["runtime_memory"].update(enable_prefix_caching=False, mamba_cache_mode="none")
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, version)
    assert "prefix caching" not in stderr
    worker = yaml.safe_load(files["predict/pilot.yaml"])["engine"]["workers"]["aggregated"]
    assert worker["kv_cache"]["prefix_caching"] is probe_prefix_caching


@reads_saved_config
@pytest.mark.parametrize("label", ["0.31.0", "0.32.0", "custom-vllm"])
def test_grouped_plan_decides_prefix_caching_by_the_observed_vllm_version(grouped_case, tmp_path, capsys, label):
    # `onboard probe-runtime` keeps an explicit dataset label and records the vLLM version that it observed as
    # runtime_framework_version. The evidence is that of vLLM 0.33.0, which has grouped rules, but the label differs
    # and replay would take the rules of the label. The plan stays cold, and the note names both versions.
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=label)
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, label, runtime_version="0.33.0")
    assert stderr.strip() == _label_differs("0.33.0", label)
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load(files[name])["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False


def _label_differs(version, label):
    return (
        f"The evidence of this profile comes from vLLM {version}, but its label is {label}, and replay takes the "
        "grouped prefix-caching rules from the label, so the plan of this profile runs without prefix caching, "
        "although its runtime memory records prefix caching on."
    )


@reads_saved_config
def test_grouped_plan_of_evidence_without_rules_under_another_label_names_the_version_of_the_evidence(
    grouped_case, tmp_path, capsys
):
    # Both notes hold for evidence of vLLM 0.30.0 under the label 0.31.0. The version without rules comes first.
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.31.0")
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, "0.31.0", runtime_version="0.30.0")
    assert stderr.strip() == _plan_reason(files) == _not_modeled("0.30.0")


@reads_saved_config
@pytest.mark.parametrize("label", ["custom-vllm", "0.33.0", "0.30.0"])
def test_grouped_plan_with_modeled_evidence_under_another_label_is_cold(
    grouped_case, tmp_path, capsys, monkeypatch, label
):
    # The evidence is of vLLM 0.32.0, which has grouped rules, but replay would take the rules of the label. The plan
    # stays cold and says why, and so does the plan that the runtime resolution of collect-fpm writes.
    from aisim.support import versioning
    from aisim.support.schema import FPMDeployment

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=label)
    for name in ("observed", "label"):
        (tmp_path / name).mkdir()
    stderr, files = _onboarding_plan(profile, tmp_path / "observed", capsys, label, runtime_version="0.32.0")
    assert stderr.strip() == _label_differs("0.32.0", label)
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load(files[name])["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False
    # The request of the runtime resolution has no observed version yet; the step detects vLLM 0.32.0 on the image.
    stderr, _files = _onboarding_plan(profile, tmp_path / "label", capsys, label)
    request = SupportRequest.from_yaml(tmp_path / "label" / "request.yaml")

    def detect(deployment, *, gpu):
        assert gpu == request.identity.gpu
        return {"backend_version": "0.32.0"}

    monkeypatch.setattr(versioning, "detect_runtime_versions", detect)
    resolved, root = versioning.resolve_runtime_request(
        request,
        FPMDeployment(image="registry.example/image:1"),
        tmp_path / "label" / "collection",
    )
    assert resolved.identity.runtime_framework_version == "0.32.0"
    worker = yaml.safe_load((root / "predict/pilot.yaml").read_text())["engine"]["workers"]["aggregated"]
    assert worker["kv_cache"]["prefix_caching"] is False


@reads_saved_config
@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_grouped_plan_with_the_evidence_version_of_its_label_keeps_prefix_caching_on(
    grouped_case, tmp_path, capsys, version
):
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["runtime_framework_version"] = version
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, version)
    assert "prefix caching" not in stderr
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load(files[name])["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is True


def _refuse_prefix_caching(*_args, **_kwargs):
    raise ValueError("an earlier planner")


def _plan_cold_like_an_earlier_planner(monkeypatch):
    """Make `create_plan` of this module write the plan that AISim wrote before replay modeled grouped prefix caching.

    That planner gave every grouped profile `prefix_caching: false`. The planner plans cold when a deployment fails the
    grouped prefix-caching requirements, so refusing them and removing the recorded reason gives the same files.
    """
    import sys

    from aisim.support import plan as plan_module

    module = sys.modules[__name__]
    original = module.create_plan

    def cold(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(plan_module, "grouped_prefix_caching_requirements", _refuse_prefix_caching)
            # Full and window groups at context 1024 and chunk 128 used 16 + 11 pages.
            _peak_like_an_earlier_planner(patch, peak=27 * 64)
            result = original(*args, **kwargs)
        _drop_cold_reason(Path(args[1]))
        return result

    monkeypatch.setattr(module, "create_plan", cold)
    return original


def _prefix_caching_of(plan):
    return [
        yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"]
        for name in ("predict/pilot.yaml", "recommend/pilot.yaml")
    ]


@reads_saved_config
@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_grouped_plan_saved_cold_by_an_earlier_planner_still_verifies(
    grouped_case, tmp_path, monkeypatch, capsys, version
):
    import sys

    from aisim.support.plan import check_plan

    profile, _root = grouped_case
    profile = _with_prefix_evidence(profile, version=version)
    original = _plan_cold_like_an_earlier_planner(monkeypatch)
    # validate-fpm verifies the saved plan before its replay and after it, and returns 0 only when both pass.
    plan, _output = _plan_and_validate_weka(profile, tmp_path, monkeypatch, version=version, context_length=1024)
    assert _prefix_caching_of(plan) == [False, False]
    config = plan / "request.yaml"
    request = SupportRequest.from_yaml(config)
    check_plan(request, plan)
    # The other commands that verify the plan stop at their next step, which needs the collector or a collection.
    from aisim.support import collection_readiness, finalization, fpm

    def reached(*_args, **_kwargs):
        raise ValueError("reached the step after the plan check")

    monkeypatch.setattr(fpm, "_resolve_execution", reached)
    monkeypatch.setattr(collection_readiness, "assess_readiness", reached)
    monkeypatch.setattr(finalization, "_verify_collection", reached)
    capsys.readouterr()
    collect = [
        "onboard",
        "collect-fpm",
        "--config",
        str(config),
        "--output-dir",
        str(plan),
    ]
    finalize = [
        "onboard",
        "finalize",
        "--config",
        str(config),
        "--output-dir",
        str(plan),
    ]
    for command in (
        collect,
        [*collect, "--check-readiness"],
        [*finalize, "--resolved-output-dir", str(tmp_path / "r")],
    ):
        with pytest.raises(SystemExit):
            cli.main(command)
        assert "reached the step after the plan check" in capsys.readouterr().err
    # The saved plan decides until `onboard plan --overwrite` writes the plan of the planner, with prefix caching on.
    monkeypatch.setattr(sys.modules[__name__], "create_plan", original)
    assert (
        cli.main(
            [
                "onboard",
                "plan",
                "--config",
                str(config),
                "--output-dir",
                str(plan),
                "--overwrite",
            ]
        )
        == 0
    )
    assert _prefix_caching_of(plan) == [True, True]
    check_plan(request, plan)


@reads_saved_config
@pytest.mark.parametrize(
    "version,change,refused",
    [
        ("0.31.0", "requests", True),
        ("0.30.0", "prefix_caching", True),
        ("0.31.0", "prefix_caching", False),
        ("0.33.0", "prefix_caching", False),
    ],
)
def test_grouped_plan_saved_cold_refuses_any_other_change(
    grouped_case, tmp_path, capsys, monkeypatch, version, change, refused
):
    from aisim.support import plan as plan_module

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    monkeypatch.setattr(plan_module, "grouped_prefix_caching_requirements", _refuse_prefix_caching)
    _onboarding_plan(profile, tmp_path, capsys, version)
    monkeypatch.undo()
    plan = tmp_path / "collection"
    _drop_cold_reason(plan)
    saved = json.loads((plan / "support-plan.json").read_text())
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        pilot = yaml.safe_load((plan / name).read_text())
        if change == "requests":
            # A cold plan with one more change is neither the plan of the planner nor that of the earlier planner.
            pilot["traffic"]["stop"]["requests"] += 1
        else:
            # Prefix caching on in both pilots is the plan of the planner for a version with grouped rules. A vLLM
            # 0.30.0 profile has no grouped rules and plans cold under both planners, so there it is a rendering of
            # neither.
            pilot["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"] = True
        # The hashes of the plan are written again, so only the comparison with the renderings can refuse it.
        data = yaml.safe_dump(pilot, sort_keys=False).encode()
        (plan / name).write_bytes(data)
        saved["generated_files_sha256"][name] = hashlib.sha256(data).hexdigest()
    (plan / "support-plan.json").write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    request = SupportRequest.from_yaml(plan / "request.yaml")
    if not refused:
        plan_module.check_plan(request, plan)
        return
    with pytest.raises(
        ValueError,
        match="support-plan.json was modified; choose a new output directory",
    ):
        plan_module.check_plan(request, plan)


@reads_saved_config
def test_a_grouped_vllm_0330_plan_saved_cold_still_verifies(grouped_case, tmp_path, capsys, monkeypatch):
    # Before replay had grouped rules for vLLM 0.33.0, the planner wrote this profile's plan cold, the same bytes as
    # the earlier planner writes.
    from aisim.support import plan as plan_module

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    monkeypatch.setattr(plan_module, "grouped_prefix_caching_requirements", _refuse_prefix_caching)
    _peak_like_an_earlier_planner(monkeypatch)
    _onboarding_plan(profile, tmp_path, capsys, "0.33.0")
    monkeypatch.undo()
    plan = tmp_path / "collection"
    _drop_cold_reason(plan)
    request = SupportRequest.from_yaml(plan / "request.yaml")
    pilot = plan / "predict/pilot.yaml"
    before = pilot.read_bytes()
    assert _prefix_caching_of(plan) == [False, False]
    plan_module.check_plan(request, plan)
    assert pilot.read_bytes() == before
    # A changed file of the saved plan is still refused.
    pilot.write_bytes(before.replace(b"prefix_caching: false", b"prefix_caching: true"))
    with pytest.raises(ValueError, match="was modified or missing; choose a new output directory"):
        plan_module.check_plan(request, plan)
    pilot.write_bytes(before)
    # `onboard plan --overwrite` writes the plan of the planner, which turns prefix caching on.
    config = tmp_path / "request.yaml"
    assert (
        cli.main(
            [
                "onboard",
                "plan",
                "--config",
                str(config),
                "--output-dir",
                str(plan),
                "--overwrite",
            ]
        )
        == 0
    )
    assert _prefix_caching_of(plan) == [True, True]
    plan_module.check_plan(request, plan)


# The peak cache bound of _with_prefix_evidence(_with_state_group(profile)) at the 1,024-token context and the 128-token
# chunk of _onboarding_plan, in pages of 64 bytes. The full group holds cdiv(1,024, 64) = 16 pages. The planner before
# the bound counted vLLM's startup blocks gave the 512-token window group min(16, cdiv(511 + 128 + 63, 64)) = 11 pages
# and the state group its 1 page of blocks_per_request: 28 pages. vLLM's startup check counts the window group with two
# batches in flight, cdiv(min(511 + 256, 1,024), 64) + 1 = 13 pages (v0.33.0 kv_cache_interface.py:918-955), and
# 2 + c = 2 pages for the state group in align mode, with c = 0 (v0.33.0 kv_cache_interface.py:1135-1141): 31 pages.
_EARLIER_PEAK = 28 * 64
_STARTUP_PEAK = 31 * 64


def _commands_like_an_earlier_planner(monkeypatch):
    from aisim.support import plan as plan_module

    # These writers also predate --fpm-system-spec (see the pre-PR command
    # writer at 582e54b5f). Keep the whole simulated historical presentation
    # consistent, including commands.json and its generated-file hash.
    commands = plan_module._commands

    def earlier_commands(*args, **kwargs):
        return commands(*args, **{**kwargs, "bind_hardware": False})

    monkeypatch.setattr(plan_module, "_commands", earlier_commands)


def _peak_like_an_earlier_planner(monkeypatch, peak=_EARLIER_PEAK):
    """Make the estimate of the planner give the peak bound that AISim gave before it counted vLLM's startup blocks."""
    from aisim_core.sdk import memory

    original = memory.estimate_kv_cache

    def earlier(*args, **kwargs):
        return {**original(*args, **kwargs), "request_peak_cache_bytes": peak}

    monkeypatch.setattr(memory, "estimate_kv_cache", earlier)
    _commands_like_an_earlier_planner(monkeypatch)


def _set_saved_peak(plan, value):
    path = plan / "support-plan.json"
    saved = json.loads(path.read_text())
    saved["resources"]["request_peak_cache_bytes"] = value
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")


@reads_saved_config
@pytest.mark.parametrize(
    "case,version",
    [
        ("edited", "0.31.0"),
        ("edited", "0.33.0"),
        ("between", "0.33.0"),
        ("cold", "0.33.0"),
        ("legacy", "0.33.0"),
        ("legacy_cold", "0.33.0"),
    ],
)
def test_grouped_plan_saved_with_the_earlier_peak_bound_still_verifies(
    grouped_case, tmp_path, capsys, monkeypatch, case, version
):
    from aisim.support import plan as plan_module

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    if case == "between":
        # A pool of exactly the earlier bound: the earlier planner admitted it, and the planner of the checkout refuses
        # it, because vLLM does not start with it.
        for deployment in profile["deployments"]:
            deployment["resources"]["runtime_memory"]["kv_cache_bytes"] = _EARLIER_PEAK
        (tmp_path / "checkout").mkdir()
        with pytest.raises(SystemExit) as error:
            _onboarding_plan(profile, tmp_path / "checkout", capsys, version)
        assert error.value.code == 2
        assert (
            "observed FPM resources leave insufficient rank-local bytes for grouped cache peak allocation"
            in capsys.readouterr().err
        )
        _peak_like_an_earlier_planner(monkeypatch)
    else:
        _commands_like_an_earlier_planner(monkeypatch)
    if case.endswith("cold"):
        # A plan saved cold before replay modeled grouped prefix caching, and with the earlier bound.
        monkeypatch.setattr(plan_module, "grouped_prefix_caching_requirements", _refuse_prefix_caching)
    if case.startswith("legacy"):
        # Recreate the command names and branding independently of the validator's historical renderings.
        commands = plan_module._commands
        monkeypatch.setattr(plan_module, "_commands", lambda *args, **kwargs: commands(*args, legacy_cli=True))
    _onboarding_plan(profile, tmp_path, capsys, version)
    monkeypatch.undo()
    plan = tmp_path / "collection"
    manifest = plan / "support-plan.json"
    if case.startswith("legacy"):
        text = manifest.read_text().replace("AISim launches and manages", "AISimulate launches and manages")
        manifest.write_text(text)
    saved = json.loads(manifest.read_text())
    if case == "between":
        assert saved["resources"]["request_peak_cache_bytes"] == _EARLIER_PEAK
    else:
        assert saved["resources"]["request_peak_cache_bytes"] == _STARTUP_PEAK
        _set_saved_peak(plan, _EARLIER_PEAK)
    if case != "between":
        assert _prefix_caching_of(plan) == ([False, False] if case.endswith("cold") else [True, True])
    assert ('"aisimulate"' in (plan / "commands.json").read_text()) is case.startswith("legacy")
    request = SupportRequest.from_yaml(plan / "request.yaml")
    if case == "legacy":
        # Before the rename the planner kept every grouped pilot cold.
        with pytest.raises(ValueError, match="support-plan.json was modified"):
            plan_module.check_plan(request, plan)
        return
    plan_module.check_plan(request, plan)
    # Between the two startup changes the warm pilot counted one extra align state page,
    # while the window still used the earlier one-chunk bound.
    _set_saved_peak(plan, _EARLIER_PEAK + 64)
    if case.endswith("cold"):
        with pytest.raises(ValueError, match="support-plan.json was modified"):
            plan_module.check_plan(request, plan)
    elif case != "between":
        plan_module.check_plan(request, plan)
    if case.endswith("cold"):
        # Grouped prefix caching already existed when startup accounting changed.
        _set_saved_peak(plan, _STARTUP_PEAK)
        with pytest.raises(ValueError, match="support-plan.json was modified"):
            plan_module.check_plan(request, plan)
    # A saved bound of any other value is neither the bound of the planner nor the earlier one. A plan whose pool is
    # too small for the planner of the checkout gets the same text, because the earlier renderings complete.
    _set_saved_peak(plan, _STARTUP_PEAK + 64)
    with pytest.raises(ValueError, match="support-plan.json was modified; choose a new output directory"):
        plan_module.check_plan(request, plan)


@reads_saved_config
def test_convolution_plan_rejects_earlier_peak_with_a_warm_pilot(grouped_case, tmp_path, capsys, monkeypatch):
    from aisim.support import plan as plan_module

    profile, _ = grouped_case
    profile = _with_prefix_evidence(profile)
    for deployment in profile["deployments"]:
        groups = deployment["resources"]["cache_groups"]
        groups[:] = [groups[0], dict(_CONVOLUTION_GROUP)]
    # Both plans carry the commands of the earlier planner, so that only the pilot and its peak decide the check.
    _onboarding_plan(profile, tmp_path, capsys, "0.31.0", earlier_commands=True)
    plan = tmp_path / "collection"
    request = SupportRequest.from_yaml(plan / "request.yaml")
    assert _prefix_caching_of(plan) == [True, True]
    assert json.loads((plan / "support-plan.json").read_text())["resources"]["request_peak_cache_bytes"] == 1408
    _set_saved_peak(plan, 1280)
    with pytest.raises(ValueError, match="support-plan.json was modified"):
        plan_module.check_plan(request, plan)
    # Recreate the historical cold pilot and its generated-file hashes.
    with monkeypatch.context() as patch:
        patch.setattr(plan_module, "grouped_prefix_caching_requirements", _refuse_prefix_caching)
        parent = tmp_path / "historical"
        parent.mkdir()
        _onboarding_plan(profile, parent, capsys, "0.31.0", earlier_commands=True)
    old = parent / "collection"
    assert _prefix_caching_of(old) == [False, False]
    _set_saved_peak(old, 1280)
    plan_module.check_plan(SupportRequest.from_yaml(old / "request.yaml"), old)


@reads_saved_config
@pytest.mark.parametrize(
    "variant,earlier,startup",
    [
        # A 514-token window: earlier min(16, cdiv(513 + 128 + 63, 64)) = 11 pages, so 16 + 11 + 1 = 28 pages. At
        # startup cdiv(min(513 + 256, 1,024), 64) + 1 = 14 pages, so 16 + 14 + 2 = 32.
        ("window_514", 28 * 64, 32 * 64),
        # A 600-token context: the full group holds cdiv(600, 64) = 10 pages. The window group holds earlier
        # min(10, cdiv(511 + 128 + 63, 64)) = 10 pages, so 10 + 10 + 1 = 21 pages, and at startup
        # cdiv(min(511 + 256, 600), 64) + 1 = 11 pages, so 10 + 11 + 2 = 23.
        ("context_600", 21 * 64, 23 * 64),
        # The state group has pages of 128 bytes: 16 * 64 + 11 * 64 + 1 * 128 = 1,856 bytes earlier and
        # 16 * 64 + 13 * 64 + 2 * 128 = 2,112 bytes at startup.
        ("state_page_128", 1_856, 2_112),
        # The state group has 2 blocks per request, its running block and k = 1 more: earlier its 2 pages of
        # blocks_per_request, so 16 + 11 + 2 = 29 pages. At startup 2 + k + c = 3 pages, so 16 + 13 + 3 = 32.
        ("state_blocks_2", 29 * 64, 32 * 64),
    ],
)
def test_the_earlier_peak_of_a_saved_plan_counts_each_group_by_its_own_rule(
    grouped_case, tmp_path, capsys, variant, earlier, startup
):
    from aisim.support import plan as plan_module

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    for deployment in profile["deployments"]:
        for group in deployment["resources"]["cache_groups"]:
            if variant == "window_514" and group.get("sliding_window") is not None:
                group["sliding_window"] = 514
            if variant == "state_page_128" and group["kind"] == "state":
                group["page_size_bytes"] = 128
            if variant == "state_blocks_2" and group["kind"] == "state":
                group["blocks_per_request"] = 2
    context_length = 600 if variant == "context_600" else 1024
    _onboarding_plan(profile, tmp_path, capsys, "0.33.0", context_length=context_length, earlier_commands=True)
    plan = tmp_path / "collection"
    assert json.loads((plan / "support-plan.json").read_text())["resources"]["request_peak_cache_bytes"] == startup
    _set_saved_peak(plan, earlier)
    plan_module.check_plan(SupportRequest.from_yaml(plan / "request.yaml"), plan)


@reads_saved_config
def test_a_declared_window_plan_saved_with_the_earlier_peak_still_verifies(grouped_case, tmp_path, capsys):
    from aisim.support import plan as plan_module

    # The declared profile of grouped_case: declared memory, no runtime record, no state group, a window group and a
    # convolution group. At the 1,024-token context and the 128-token chunk of _onboarding_plan the full group holds
    # cdiv(1,024, 64) = 16 pages of 64 bytes = 1,024. The planner of the checkout counts vLLM's startup count of each
    # window group with two batches in flight: window cdiv(min(511 + 256, 1,024), 16) + 1 = 49 pages of 16 bytes = 784,
    # convolution cdiv(min(3 + 256, 1,024), 4) + 1 = 66 pages of 8 bytes = 528, so 2,336. The planner before it counted
    # one chunk: window min(64, cdiv(511 + 128 + 15, 16)) = 41 pages = 656, convolution min(256, cdiv(3 + 128 + 3, 4))
    # = 34 pages = 272, so 1,952.
    profile, _root = grouped_case
    _onboarding_plan(profile, tmp_path, capsys, "0.25.1", earlier_commands=True)
    plan = tmp_path / "collection"
    assert json.loads((plan / "support-plan.json").read_text())["resources"]["request_peak_cache_bytes"] == 2_336
    _set_saved_peak(plan, 1_952)
    request = SupportRequest.from_yaml(plan / "request.yaml")
    plan_module.check_plan(request, plan)
    # One convolution page more is neither bound.
    _set_saved_peak(plan, 1_952 + 8)
    with pytest.raises(ValueError, match="support-plan.json was modified; choose a new output directory"):
        plan_module.check_plan(request, plan)


@reads_saved_config
@pytest.mark.parametrize("case", ["below", "fault"])
def test_grouped_plan_check_keeps_every_refusal_but_that_of_the_earlier_peak(
    grouped_case, tmp_path, capsys, monkeypatch, case
):
    from aisim.support import finalization
    from aisim.support import plan as plan_module

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    # "fault": a pool of the earlier bound, 28 pages, saved with that bound. "below": a pool of 27 pages, below both
    # bounds, saved by a planner that stored no peak above it.
    pages = 27 if case == "below" else 28
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["kv_cache_bytes"] = pages * 64
    _peak_like_an_earlier_planner(monkeypatch, peak=pages * 64)
    _onboarding_plan(profile, tmp_path, capsys, "0.33.0")
    monkeypatch.undo()
    plan = tmp_path / "collection"
    request = SupportRequest.from_yaml(plan / "request.yaml")
    if case == "below":
        # Every rendering refuses the pool, so the check gives the refusal of the planner.
        with pytest.raises(ValueError, match="insufficient rank-local bytes for grouped cache peak allocation"):
            plan_module.check_plan(request, plan)
        return
    with pytest.raises(ValueError, match="insufficient rank-local bytes for grouped cache peak allocation"):
        plan_module.create_plan(request, tmp_path / "fresh-current-plan")
    plan_module.check_plan(request, plan)

    # A fault of a rendering after its pool test is not taken for the pool refusal.
    def fault(_request):
        raise ValueError("a fault after the pool test")

    monkeypatch.setattr(finalization, "finalization_manifest", fault)
    with pytest.raises(ValueError, match="a fault after the pool test"):
        plan_module.check_plan(request, plan)


@reads_saved_config
@pytest.mark.parametrize("version", ["0.30.0", "0.25.1"])
def test_a_version_without_rules_plans_the_files_of_the_earlier_planner_and_records_why(
    grouped_case, tmp_path, capsys, monkeypatch, version
):
    # A version without grouped rules plans cold, as the earlier planner did for every grouped profile. The two plans
    # differ only in the reason that the planner records, and the plan of the earlier planner still verifies. Both
    # carry the commands of the earlier planner, which did not name the hardware definition.
    from aisim.support import plan as plan_module

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, version, earlier_commands=True)
    assert stderr.strip() == _plan_reason(files) == _not_modeled(version)
    (tmp_path / "collection").rename(tmp_path / "planner")
    calls = []

    def earlier_planner(*args, raise_geometry_error=False):
        # The earlier planner planned every grouped profile cold and recorded no reason.
        assert not raise_geometry_error
        calls.append(args)
        return "an earlier planner"

    monkeypatch.setattr(plan_module, "_grouped_cold_reason", earlier_planner)
    _onboarding_plan(profile, tmp_path, capsys, version, earlier_commands=True)
    monkeypatch.undo()
    assert calls
    plan = tmp_path / "collection"
    _drop_cold_reason(plan)
    earlier = {
        str(item.relative_to(plan)): item.read_bytes().replace(str(tmp_path).encode(), b"<tmp>")
        for item in sorted(plan.rglob("*"))
        if item.is_file()
    }
    planner = json.loads(files.pop("support-plan.json"))
    assert planner["fpm"].pop("prefix_caching_reason") == _not_modeled(version)
    assert planner == json.loads(earlier.pop("support-plan.json"))
    assert files == earlier
    worker = yaml.safe_load(files["predict/pilot.yaml"])["engine"]["workers"]["aggregated"]
    assert worker["kv_cache"]["prefix_caching"] is False
    plan_module.check_plan(SupportRequest.from_yaml(plan / "request.yaml"), plan)


_COLD = "The plan of this profile runs without prefix caching: "


def _plan_reason(files):
    return json.loads(files["support-plan.json"])["fpm"].get("prefix_caching_reason")


@reads_saved_config
@pytest.mark.parametrize(
    "case,text",
    [
        (
            "unmarked_group",
            "grouped FPM cache prefix caching requires every cache group to declare prefix_cacheable; "
            "set prefix_cacheable (true or false) on each cache group of a hand-made profile, or import the runtime "
            "probe again for a profile that was imported before the import wrote this field",
        ),
        (
            "convolution_group",
            "kv_cache_groups with enable_prefix_caching=true do not model a convolution group with "
            "prefix_cacheable=false; turn prefix caching off to replay it cold",
        ),
        (
            "state_without_align",
            "grouped FPM cache prefix caching requires mamba_cache_mode=align for a prefix-cacheable state group",
        ),
    ],
)
def test_grouped_cold_plan_records_and_prints_its_reason(grouped_case, tmp_path, capsys, case, text):
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.31.0")
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        if case == "unmarked_group":
            del resources["cache_groups"][1]["prefix_cacheable"]
        elif case == "convolution_group":
            resources["cache_groups"].append(dict(_CONVOLUTION_GROUP, prefix_cacheable=False))
        else:
            resources["runtime_memory"]["mamba_cache_mode"] = "none"
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, "0.31.0")
    assert stderr.strip() == _plan_reason(files) == _COLD + text
    worker = yaml.safe_load(files["predict/pilot.yaml"])["engine"]["workers"]["aggregated"]
    assert worker["kv_cache"]["prefix_caching"] is False


@reads_saved_config
@pytest.mark.parametrize("version,runtime_version", [("0.33.0", None), ("0.30.0", None), ("0.31.0", "0.33.0")])
def test_grouped_plan_of_a_probe_without_prefix_caching_records_the_reason_and_prints_nothing(
    grouped_case, tmp_path, capsys, version, runtime_version
):
    # The notes on the vLLM version of the evidence hold only for a probe that ran with prefix caching, so a version
    # without rules and evidence under another label record the reason of the probe too.
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"].update(enable_prefix_caching=False, mamba_cache_mode="none")
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, version, runtime_version)
    assert "prefix caching" not in stderr
    assert _plan_reason(files) == _COLD + "grouped FPM cache requires kv_cache.prefix_caching=false for cold replay"


@reads_saved_config
def test_grouped_warm_plan_records_no_reason(grouped_case, tmp_path, capsys):
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.31.0")
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, "0.31.0")
    assert stderr.strip() == "" and _plan_reason(files) is None


def _drop_cold_reason(plan):
    """Give a saved plan the bytes that a planner wrote before plans recorded the reason of a cold replay."""
    path = plan / "support-plan.json"
    saved = json.loads(path.read_text())
    saved["fpm"].pop("prefix_caching_reason")
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")


@reads_saved_config
def test_grouped_plan_saved_before_the_reason_field_still_verifies(grouped_case, tmp_path, capsys, monkeypatch):
    from aisim.support import collection_readiness, finalization, fpm
    from aisim.support.plan import check_plan

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.31.0")
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["mamba_cache_mode"] = "none"
    _onboarding_plan(profile, tmp_path, capsys, "0.31.0", earlier_commands=True)
    plan, config = tmp_path / "collection", tmp_path / "request.yaml"
    _drop_cold_reason(plan)
    before = (plan / "support-plan.json").read_bytes()
    request = SupportRequest.from_yaml(plan / "request.yaml")
    check_plan(request, plan)

    def reached(*_args, **_kwargs):
        raise ValueError("reached the step after the plan check")

    monkeypatch.setattr(fpm, "_resolve_execution", reached)
    monkeypatch.setattr(collection_readiness, "assess_readiness", reached)
    monkeypatch.setattr(finalization, "_verify_collection", reached)
    capsys.readouterr()
    collect = ["onboard", "collect-fpm", "--config", str(config), "--output-dir", str(plan)]
    finalize = ["onboard", "finalize", "--config", str(config), "--output-dir", str(plan)]
    for command in (
        collect,
        [*collect, "--check-readiness"],
        [*finalize, "--resolved-output-dir", str(tmp_path / "r")],
    ):
        with pytest.raises(SystemExit):
            cli.main(command)
        assert "reached the step after the plan check" in capsys.readouterr().err
    assert (plan / "support-plan.json").read_bytes() == before
    # A saved plan with another change is still refused.
    (plan / "support-plan.json").write_bytes(before.replace(b'"status": "planned"', b'"status": "changed"'))
    with pytest.raises(ValueError, match="support-plan.json was modified; choose a new output directory"):
        check_plan(request, plan)
    (plan / "support-plan.json").write_bytes(before)
    # `onboard plan --overwrite` writes the reason.
    assert cli.main(["onboard", "plan", "--config", str(config), "--output-dir", str(plan), "--overwrite"]) == 0
    assert json.loads((plan / "support-plan.json").read_text())["fpm"]["prefix_caching_reason"].startswith(_COLD)


def _set_saved_reason(plan, value):
    """Write a saved plan whose recorded reason is ``value``; every other byte is that of the planner."""
    path = plan / "support-plan.json"
    saved = json.loads(path.read_text())
    saved["fpm"]["prefix_caching_reason"] = value
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")


def _unmarked_cold_plan(grouped_case, tmp_path, capsys):
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.31.0")
    for deployment in profile["deployments"]:
        del deployment["resources"]["cache_groups"][1]["prefix_cacheable"]
    _onboarding_plan(profile, tmp_path, capsys, "0.31.0")
    plan = tmp_path / "collection"
    return plan, SupportRequest.from_yaml(plan / "request.yaml")


@reads_saved_config
@pytest.mark.parametrize(
    "text",
    [
        # Two other wordings of this requirement, and any other text.
        _COLD + "grouped FPM cache prefix caching requires every cache group to declare prefix_cacheable; "
        "set prefix_cacheable (true or false) on each cache group of the profile",
        _COLD + "grouped FPM cache prefix caching requires every cache group to declare prefix_cacheable; "
        "set prefix_cacheable (true or false) on each cache group of a hand-made profile, or import the runtime "
        "probe again for a profile that the import wrote",
        "Another text.",
        "",
    ],
)
def test_grouped_cold_plan_verifies_with_the_reason_text_that_it_was_saved_with(
    grouped_case, tmp_path, capsys, monkeypatch, text
):
    # The recorded reason explains why the plan is cold. The plan check compares the decision, not these words, so a
    # later change of a requirement message does not refuse saved work.
    from aisim.support import collection_readiness, finalization
    from aisim.support.plan import check_plan

    plan, request = _unmarked_cold_plan(grouped_case, tmp_path, capsys)
    _set_saved_reason(plan, text)
    before = (plan / "support-plan.json").read_bytes()
    check_plan(request, plan)

    def reached(*_args, **_kwargs):
        raise ValueError("reached the step after the plan check")

    monkeypatch.setattr(collection_readiness, "assess_readiness", reached)
    monkeypatch.setattr(finalization, "_verify_collection", reached)
    config = tmp_path / "request.yaml"
    collect = ["onboard", "collect-fpm", "--config", str(config), "--output-dir", str(plan), "--check-readiness"]
    finalize = ["onboard", "finalize", "--config", str(config), "--output-dir", str(plan)]
    for command in (collect, [*finalize, "--resolved-output-dir", str(tmp_path / "r")]):
        capsys.readouterr()
        with pytest.raises(SystemExit):
            cli.main(command)
        assert "reached the step after the plan check" in capsys.readouterr().err
    assert (plan / "support-plan.json").read_bytes() == before
    # `onboard plan --overwrite` writes the text of the planner.
    assert cli.main(["onboard", "plan", "--config", str(config), "--output-dir", str(plan), "--overwrite"]) == 0
    saved = json.loads((plan / "support-plan.json").read_text())
    assert saved["fpm"]["prefix_caching_reason"] == _COLD + _REFUSAL_TEXT["unmarked_group"]


@reads_saved_config
@pytest.mark.parametrize("value", [None, 0, 1.5, True, False, ["text"], {"text": "text"}])
def test_grouped_cold_plan_with_a_recorded_reason_that_is_not_a_string_is_refused(
    grouped_case, tmp_path, capsys, value
):
    from aisim.support.plan import check_plan

    plan, request = _unmarked_cold_plan(grouped_case, tmp_path, capsys)
    _set_saved_reason(plan, value)
    with pytest.raises(ValueError, match="support-plan.json was modified; choose a new output directory"):
        check_plan(request, plan)


@reads_saved_config
@pytest.mark.parametrize("fpm", [["text"], "text", None])
def test_grouped_cold_plan_whose_fpm_block_is_not_an_object_is_refused(grouped_case, tmp_path, capsys, fpm):
    from aisim.support.plan import check_plan

    plan, request = _unmarked_cold_plan(grouped_case, tmp_path, capsys)
    path = plan / "support-plan.json"
    saved = json.loads(path.read_text())
    if fpm is None:
        del saved["fpm"]
    else:
        saved["fpm"] = fpm
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="support-plan.json was modified; choose a new output directory"):
        check_plan(request, plan)


@reads_saved_config
@pytest.mark.parametrize("worker_type", [None, "decode"])
def test_grouped_plan_saved_cold_with_its_reason_verifies_when_a_later_release_plans_it_warm(
    grouped_case, tmp_path, capsys, monkeypatch, worker_type
):
    # A later release that models one more vLLM version plans this profile warm. A plan that was saved cold, with
    # its reason or without it, keeps verifying until `onboard plan --overwrite` writes it again.
    from aisim import _runtime
    from aisim.config import engine
    from aisim.support import plan as plan_module

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.30.0")
    for deployment in profile["deployments"]:
        if worker_type is not None:
            deployment["worker_type"] = worker_type
    stderr, files = _onboarding_plan(
        profile, tmp_path, capsys, "0.30.0", worker_type=worker_type, earlier_commands=True
    )
    assert stderr.strip() == _plan_reason(files) == _not_modeled("0.30.0")
    plan = tmp_path / "collection"
    request = SupportRequest.from_yaml(plan / "request.yaml")
    with_reason = (plan / "support-plan.json").read_bytes()
    later = ("0.30.0", *engine.GROUPED_PREFIX_CACHING_VERSIONS)
    monkeypatch.setattr(engine, "GROUPED_PREFIX_CACHING_VERSIONS", later)
    monkeypatch.setattr(engine, "GROUPED_PD_VERSIONS", later)
    monkeypatch.setattr(plan_module, "GROUPED_PREFIX_CACHING_VERSIONS", later)
    validate_geometry = getattr(_runtime, "validate_grouped_prefix_geometry", None)

    if validate_geometry is not None:

        def validate_later_geometry(groups, hash_block, version):
            return validate_geometry(groups, hash_block, "0.31.0" if version == "0.30.0" else version)

        monkeypatch.setattr(_runtime, "validate_grouped_prefix_geometry", validate_later_geometry)
    # The stand-in for the later release plans the profile warm.
    current, documents = plan_module._plan_documents(request, plan)
    assert "prefix_caching_reason" not in current["fpm"]
    pilot = "worker.yaml" if worker_type else "predict/pilot.yaml"
    worker = yaml.safe_load(documents[Path(pilot)])["engine"]["workers"][worker_type or "aggregated"]
    assert worker["kv_cache"]["prefix_caching"] is True
    plan_module.check_plan(request, plan)
    _drop_cold_reason(plan)
    plan_module.check_plan(request, plan)
    # The pilots of the saved plan stay cold; a changed pilot is still refused.
    (plan / "support-plan.json").write_bytes(with_reason)
    pilot_bytes = (plan / pilot).read_bytes()
    assert b"prefix_caching: false" in pilot_bytes
    (plan / pilot).write_bytes(pilot_bytes.replace(b"prefix_caching: false", b"prefix_caching: true"))
    with pytest.raises(ValueError, match="was modified or missing; choose a new output directory"):
        plan_module.check_plan(request, plan)
    (plan / pilot).write_bytes(pilot_bytes)
    config = tmp_path / "request.yaml"
    assert cli.main(["onboard", "plan", "--config", str(config), "--output-dir", str(plan), "--overwrite"]) == 0
    assert "prefix_caching_reason" not in json.loads((plan / "support-plan.json").read_text())["fpm"]


@reads_saved_config
@pytest.mark.parametrize("reason", [None, "Another text."])
def test_a_plan_of_a_warm_profile_whose_pilots_were_saved_cold_verifies_with_or_without_a_reason(
    grouped_case, tmp_path, capsys, reason
):
    # Cold pilots for a profile that plans warm are the plan of an earlier planner, which the plan check accepts. Such
    # a plan verifies without a recorded reason as an earlier planner wrote it, and with one as a planner that records
    # its reason wrote it before replay modeled prefix caching for the profile; a reason on warm pilots is refused.
    from aisim.support.plan import _plan_documents, _PlannerVersion, check_plan

    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.31.0")
    _onboarding_plan(profile, tmp_path, capsys, "0.31.0", earlier_commands=True)
    plan = tmp_path / "collection"
    request = SupportRequest.from_yaml(plan / "request.yaml")
    path = plan / "support-plan.json"
    saved = json.loads(path.read_text())
    if reason is not None:
        saved["fpm"]["prefix_caching_reason"] = reason
        path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
        with pytest.raises(ValueError, match="support-plan.json was modified; choose a new output directory"):
            check_plan(request, plan)
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        pilot = yaml.safe_load((plan / name).read_text())
        pilot["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"] = False
        data = yaml.safe_dump(pilot, sort_keys=False).encode()
        (plan / name).write_bytes(data)
        saved["generated_files_sha256"][name] = hashlib.sha256(data).hexdigest()
    # The planner that always wrote cold pilots also used the earlier startup bound.
    earlier, _ = _plan_documents(request, plan, planner=_PlannerVersion.BEFORE_GROUPED_PREFIX_CACHING)
    saved["resources"]["request_peak_cache_bytes"] = earlier["resources"]["request_peak_cache_bytes"]
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    check_plan(request, plan)


def _leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, (*path, index))
    else:
        yield path, value


def _edited(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if value is None:
        return "edited"
    return value + " edited"


@reads_saved_config
def test_grouped_cold_plan_with_another_reason_text_still_compares_every_other_field(
    grouped_case, tmp_path, capsys, monkeypatch
):
    # Each edit of another field is refused with the same error whether the plan holds its own reason text or another.
    from aisim.support import plan as plan_module

    plan, request = _unmarked_cold_plan(grouped_case, tmp_path, capsys)
    path = plan / "support-plan.json"
    own = path.read_bytes()
    plan_module.check_plan(request, plan)
    _set_saved_reason(plan, "Another text.")
    plan_module.check_plan(request, plan)

    # Only support-plan.json changes below. Reuse each historical rendering while
    # check_plan still reads and verifies every edit. Include the request's field-set
    # metadata in the key since the planner distinguishes omitted and explicit defaults.
    render = plan_module._plan_documents
    renderings = {}

    def render_once(*args, **kwargs):
        key = pickle.dumps((args, kwargs))
        if key not in renderings:
            renderings[key] = render(*args, **kwargs)
        return deepcopy(renderings[key])

    monkeypatch.setattr(plan_module, "_plan_documents", render_once)
    edits = 0
    for location, value in _leaves(json.loads(own)):
        if location == ("fpm", "prefix_caching_reason"):
            continue
        errors = []
        for text in (None, "Another text."):
            saved = json.loads(own)
            if text is not None:
                saved["fpm"]["prefix_caching_reason"] = text
            parent = saved
            for key in location[:-1]:
                parent = parent[key]
            parent[location[-1]] = _edited(value)
            path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
            with pytest.raises(ValueError) as error:
                plan_module.check_plan(request, plan)
            errors.append(str(error.value))
        assert errors[0] == errors[1], location
        edits += 1
    path.write_bytes(own)
    assert edits > 30


@reads_saved_config
@pytest.mark.parametrize("kind", ["warm", "linear", "no_profile"])
def test_a_recorded_reason_on_a_plan_that_records_none_is_refused(grouped_case, tmp_path, capsys, kind):
    from aisim.support.plan import check_plan

    profile, _root = grouped_case
    if kind == "warm":
        _onboarding_plan(
            _with_prefix_evidence(_with_state_group(profile), version="0.31.0"), tmp_path, capsys, "0.31.0"
        )
    elif kind == "linear":
        _onboarding_plan(_mixed_profile(profile), tmp_path, capsys, "0.25.1")
    else:
        request = SupportRequest.model_validate(
            {
                "identity": {
                    "model": "fictional/no-profile-model",
                    "model_revision": "synthetic-v1",
                    "model_kind": "moe",
                    "framework_version": "0.31.0",
                    "gpu": "h200_sxm",
                    "interconnect": "nvswitch",
                },
                "search": {"tensor_parallel": 2, "moe_tensor_parallel": 2, "context_length": 1024},
                "workload": {"input_tokens": 512, "output_tokens": 4},
            }
        )
        create_plan(request, tmp_path / "collection")
    plan = tmp_path / "collection"
    request = SupportRequest.from_yaml(plan / "request.yaml")
    check_plan(request, plan)
    assert "prefix_caching_reason" not in json.loads((plan / "support-plan.json").read_text())["fpm"]
    _set_saved_reason(plan, _COLD + "Another text.")
    with pytest.raises(ValueError, match="support-plan.json was modified; choose a new output directory"):
        check_plan(request, plan)


# The texts of grouped_prefix_caching_requirements for the two refusals.
_REFUSAL_TEXT = {
    "unmarked_group": (
        "grouped FPM cache prefix caching requires every cache group to declare prefix_cacheable; "
        "set prefix_cacheable (true or false) on each cache group of a hand-made profile, or import the runtime probe "
        "again for a profile that was imported before the import wrote this field"
    ),
    "non_cacheable_window": (
        "kv_cache_groups with enable_prefix_caching=true do not model a sliding-window attention group with "
        "prefix_cacheable=false; describe a ring buffer as a state group with blocks_per_request: 1 and "
        "prefix_cacheable: false, and turn prefix caching off for a bounded replay window, which replay does not "
        "model"
    ),
}


@reads_saved_config
@pytest.mark.parametrize("case", ["unmarked_group", "non_cacheable_window"])
@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_the_marker_and_window_refusals_hold_on_each_version(grouped_case, tmp_path, capsys, case, version):
    from aisim.sweeper.config import SearchSpace

    error = {
        "unmarked_group": "every cache group to declare prefix_cacheable",
        "non_cacheable_window": "do not model a sliding-window attention group with prefix_cacheable=false",
    }[case]
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    for deployment in profile["deployments"]:
        groups = deployment["resources"]["cache_groups"]
        if case == "unmarked_group":
            del groups[1]["prefix_cacheable"]
        else:
            # The window group of the fixture, as the Rust rule table refuses it.
            assert groups[1]["kind"] == "attention" and groups[1]["sliding_window"]
            groups[1]["prefix_cacheable"] = False
    with pytest.raises(ValidationError, match=error):
        CorePredictionConfig.model_validate(_prefix_caching_prediction(profile, root, version))
    with pytest.raises(ValidationError, match=error):
        SearchSpace.model_validate(_prefix_search(profile, root, version))
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, version)
    assert stderr.strip() == _plan_reason(files) == _COLD + _REFUSAL_TEXT[case]
    assert _prefix_caching_of(tmp_path / "collection") == [False, False]


@reads_saved_config
@pytest.mark.parametrize(
    "role,case,text",
    [
        ("prefill", "unmarked_group", _REFUSAL_TEXT["unmarked_group"]),
        ("decode", "unmarked_group", _REFUSAL_TEXT["unmarked_group"]),
        ("prefill", "non_cacheable_window", _PD_REPLAY_WINDOW),
        ("decode", "non_cacheable_window", _PD_REPLAY_WINDOW),
        # An explicit aggregated worker keeps the texts of an aggregated rank.
        ("aggregated", "non_cacheable_window", _REFUSAL_TEXT["non_cacheable_window"]),
        # A role of a profile that passes every requirement keeps prefix caching on.
        ("prefill", "marked", None),
        ("decode", "marked", None),
    ],
)
def test_grouped_plan_of_one_worker_type_records_and_prints_its_reason_or_stays_warm(
    grouped_case, tmp_path, capsys, role, case, text
):
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.31.0")
    for deployment in profile["deployments"]:
        deployment["worker_type"] = role
        groups = deployment["resources"]["cache_groups"]
        if case == "unmarked_group":
            del groups[1]["prefix_cacheable"]
        elif case == "non_cacheable_window":
            groups[1]["prefix_cacheable"] = False
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, "0.31.0", worker_type=role)
    pilot = "predict/pilot.yaml" if role == "aggregated" else "worker.yaml"
    worker = yaml.safe_load(files[pilot])["engine"]["workers"][role]
    if text is None:
        assert stderr.strip() == "" and _plan_reason(files) is None
        assert worker["kv_cache"]["prefix_caching"] is True
        return
    assert stderr.strip() == _plan_reason(files) == _COLD + text
    assert worker["kv_cache"]["prefix_caching"] is False


@reads_saved_config
def test_grouped_glm_plan_with_a_token_budget_off_the_grid_records_and_prints_its_reason(
    grouped_case, tmp_path, capsys
):
    # The GLM-5.3-Flash requirement reads the token budget of the plan, so the note must use the same budget.
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    profile["architecture"] = "Glm5NextForConditionalGeneration"
    (Path(profile["model"]) / "config.json").write_text(json.dumps({"architectures": [profile["architecture"]]}))
    for deployment in profile["deployments"]:
        deployment["resources"]["max_num_tokens"] = 126
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, "0.33.0", max_num_tokens=126)
    assert (
        stderr.strip()
        == _plan_reason(files)
        == _COLD
        + ("GLM-5.3-Flash prefix caching requires prefix_match_unit and max_batched_tokens that are multiples of 4")
    )
    worker = yaml.safe_load(files["predict/pilot.yaml"])["engine"]["workers"]["aggregated"]
    assert worker["kv_cache"]["prefix_caching"] is False


@pytest.mark.parametrize("label,recorded", [("0.32.0", "0.33.0"), ("0.33.0", "0.32.0")])
def test_grouped_prefix_caching_refuses_evidence_of_another_vllm_version(grouped_case, label, recorded):
    # A profile that records the evidence of one vLLM version under the label of another cannot replay with the rules
    # of the label.
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=label)
    CorePredictionConfig.model_validate(_prefix_caching_prediction(profile, root, label))
    SearchSpace.model_validate(_prefix_search(profile, root, label))
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["runtime_framework_version"] = recorded
    error = (
        rf"grouped FPM cache prefix caching requires runtime_memory.runtime_framework_version \({recorded}\) to equal "
        rf"the deployment's backend_version \({label}\)"
    )
    with pytest.raises(ValidationError, match=error):
        CorePredictionConfig.model_validate(_prefix_caching_prediction(profile, root, label))
    with pytest.raises(ValidationError, match=error):
        SearchSpace.model_validate(_prefix_search(profile, root, label))
    # With prefix caching off, the profile replays cold as before.
    cold = _prefix_caching_prediction(profile, root, label)
    cold["engine"]["workers"]["aggregated"]["kv_cache"] = {"prefix_caching": False}
    CorePredictionConfig.model_validate(cold)


_INTERVAL_TEXT = (
    "grouped prefix caching on vLLM 0.33.0 requires prefill_schedule_interval=1; vLLM 0.33.0 holds prefills at "
    "attention DP size 1 too, and replay does not model that"
)


@pytest.mark.parametrize(
    "version,interval,refused",
    [("0.33.0", 1, False), ("0.33.0", 2, True), ("0.32.0", 2, False)],
)
def test_grouped_prefix_caching_on_vllm_0330_refuses_a_prefill_schedule_interval_above_one(
    grouped_case, version, interval, refused
):
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=version)
    raw = _prefix_caching_prediction(profile, root, version)
    raw["engine"]["workers"]["aggregated"]["scheduler"]["prefill_schedule_interval"] = interval
    if not refused:
        CorePredictionConfig.model_validate(raw)
        return
    with pytest.raises(ValidationError, match=_INTERVAL_TEXT):
        CorePredictionConfig.model_validate(raw)
    # With prefix caching off the rank does not read the version, so the cold replay keeps the interval.
    raw["engine"]["workers"]["aggregated"]["kv_cache"] = {"prefix_caching": False}
    CorePredictionConfig.model_validate(raw)


@reads_saved_config
@pytest.mark.parametrize("label,recorded", [("0.32.0", "0.33.0"), ("0.33.0", "0.32.0")])
def test_grouped_plan_with_recorded_evidence_of_another_version_is_cold(
    grouped_case, tmp_path, capsys, label, recorded
):
    profile, _root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version=label)
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["runtime_framework_version"] = recorded
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, label)
    assert stderr.strip() == _label_differs(recorded, label)
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load(files[name])["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False


@reads_saved_config
def test_grouped_vllm_0330_plan_with_an_unmarked_window_group_is_cold_and_prints_the_missing_marker(
    grouped_case, tmp_path, capsys
):
    # The probe import writes no prefix_cacheable for a group with a SlidingWindowMLASpec layer. The version has
    # rules and equals the label, so the note names the missing marker, not the version.
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    for deployment in profile["deployments"]:
        window = next(group for group in deployment["resources"]["cache_groups"] if group.get("sliding_window"))
        del window["prefix_cacheable"]
    stderr, files = _onboarding_plan(profile, tmp_path, capsys, "0.33.0")
    assert stderr.strip() == _plan_reason(files) == _COLD + _REFUSAL_TEXT["unmarked_group"]
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load(files[name])["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False
    with pytest.raises(ValidationError, match="every cache group to declare prefix_cacheable"):
        CorePredictionConfig.model_validate(_prefix_caching_prediction(profile, root, "0.33.0"))


def test_convolution_with_larger_checkpointed_state_plans_and_runs_cold(grouped_case, tmp_path, monkeypatch):
    profile, root = grouped_case
    version = "0.32.0"
    profile = _with_prefix_evidence(_with_state_group(profile), hash_block=4, version=version)
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        resources["runtime_memory"]["kv_cache_bytes"] = 32_768
        resources["cache_groups"] = [
            {**_CONVOLUTION_GROUP, "block_size_tokens": 4},
            {
                **resources["cache_groups"][-1],
                "block_size_tokens": 16,
                "prefill_checkpoint_blocks": 1,
                "prefill_checkpoint_alignment": 4,
            },
        ]
    with pytest.raises(ValidationError, match="smallest block_size_tokens"):
        CorePredictionConfig.model_validate(_prefix_caching_prediction(profile, root, version))
    plan, output = _plan_and_validate_weka(profile, tmp_path, monkeypatch, version=version, context_length=1024)
    for path in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load((plan / path).read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False
    assert json.loads((output / "validation.json").read_text())["status"] == "covered"


@pytest.mark.parametrize("case", ["unequal_pages", "noncacheable_convolution", "nonaligned_mamba"])
def test_saved_pilots_cannot_be_changed_to_warm_for_historically_cold_geometry(grouped_case, tmp_path, capsys, case):
    from aisim.support.plan import check_plan

    source = grouped_case[0]
    profile = _with_prefix_evidence(
        _with_state_group(source) if case == "nonaligned_mamba" else source,
        version="0.32.0",
    )
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        if case == "unequal_pages":
            resources["cache_groups"][0]["page_size_bytes"] *= 2
        elif case == "noncacheable_convolution":
            resources["cache_groups"][0] = {
                **_CONVOLUTION_GROUP,
                "prefix_cacheable": False,
            }
        else:
            resources["runtime_memory"]["mamba_cache_mode"] = "none"
    _onboarding_plan(profile, tmp_path, capsys, "0.32.0")
    saved = tmp_path / "collection"
    assert _prefix_caching_of(saved) == [False, False]
    request = SupportRequest.from_yaml(saved / "request.yaml")
    check_plan(request, saved)
    manifest_file = saved / "support-plan.json"
    manifest = json.loads(manifest_file.read_text())
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        pilot = saved / name
        changed = pilot.read_bytes().replace(b"prefix_caching: false", b"prefix_caching: true")
        pilot.write_bytes(changed)
        manifest["generated_files_sha256"][name] = hashlib.sha256(changed).hexdigest()
    manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="generated plan input .* modified"):
        check_plan(request, saved)


@reads_saved_config
@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("checkpoint_blocks", [None, 0])
def test_saved_single_role_warm_plan_keeps_its_original_cache_bound(
    grouped_case, tmp_path, capsys, role, checkpoint_blocks
):
    from aisim.support.plan import check_plan

    version = "0.32.0"
    profile = _with_prefix_evidence(_with_state_group(grouped_case[0]), version=version)
    for deployment in profile["deployments"]:
        deployment["worker_type"] = role
        if checkpoint_blocks is None:
            for group in deployment["resources"]["cache_groups"]:
                group.pop("prefill_checkpoint_blocks", None)
    _onboarding_plan(profile, tmp_path, capsys, version, worker_type=role, earlier_commands=True)
    root = tmp_path / "collection"
    request = SupportRequest.from_yaml(root / "request.yaml")
    manifest = root / "support-plan.json"
    worker = root / "worker.yaml"
    plan = json.loads(manifest.read_bytes())
    fragment = yaml.safe_load(worker.read_bytes())
    cache = fragment["engine"]["workers"][role]["kv_cache"]
    assert cache["prefix_caching"] is (checkpoint_blocks is not None)
    assert plan["resources"]["request_peak_cache_bytes"] == 1_984
    check_plan(request, root)

    # The earlier writer counted 16 full, 11 window and one state block of 64 bytes.
    # Both state profiles passed its prefix checks, including the one without the checkpoint field.
    cache["prefix_caching"] = True
    worker.write_text(yaml.safe_dump(fragment, sort_keys=False))
    plan["generated_files_sha256"]["worker.yaml"] = hashlib.sha256(worker.read_bytes()).hexdigest()
    plan["fpm"].pop("prefix_caching_reason", None)
    plan["resources"]["request_peak_cache_bytes"] = 1_792
    manifest.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    check_plan(request, root)

    plan["resources"]["request_peak_cache_bytes"] += 1
    manifest.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="support-plan.json was modified"):
        check_plan(request, root)


@reads_saved_config
def test_saved_warm_convolution_pilots_verify_with_their_original_geometry(grouped_case, tmp_path, capsys, monkeypatch):
    from aisim import _runtime
    from aisim.support import plan as plan_module

    profile = _with_prefix_evidence(_with_state_group(grouped_case[0]), hash_block=4, version="0.32.0")
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        resources["runtime_memory"]["kv_cache_bytes"] = 32_768
        resources["cache_groups"] = [
            {**_CONVOLUTION_GROUP, "block_size_tokens": 4},
            {
                **resources["cache_groups"][-1],
                "block_size_tokens": 16,
                "prefill_checkpoint_blocks": 1,
                "prefill_checkpoint_alignment": 4,
            },
        ]
    with monkeypatch.context() as patch:
        patch.setattr(_runtime, "validate_grouped_prefix_geometry", lambda *args: None)
        _onboarding_plan(profile, tmp_path, capsys, "0.32.0", earlier_commands=True)
    saved = tmp_path / "collection"
    assert _prefix_caching_of(saved) == [True, True]
    plan_module.check_plan(SupportRequest.from_yaml(saved / "request.yaml"), saved)


def test_grouped_vllm_0330_profile_without_checkpoint_fields_is_refused_by_native_replay(grouped_case):
    # The Python gates do not read the checkpoint fields, so the prediction validates. The rule table refuses the
    # rank with the text of its own row.
    from aisim.runner import EngineReplayRunnerFactory

    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile), version="0.33.0")
    for deployment in profile["deployments"]:
        for group in deployment["resources"]["cache_groups"]:
            group.pop("prefill_checkpoint_blocks", None)
    _write_timings(root, profile, version="0.33.0")
    config = CorePredictionConfig.model_validate(_prefix_caching_prediction(profile, root, "0.33.0"))
    error = "kv_cache_groups with vllm_version=0.33.0 require prefill_checkpoint_blocks on every prefix-cacheable state"
    with pytest.raises(RuntimeError, match=error):
        EngineReplayRunnerFactory().create(0).run(prediction_to_replay_spec(config))


_GLM_PAGE = 13_045_120


def _glm_shaped_profile(profile, version):
    """A hand-made profile of vLLM 0.31.0, 0.32.0 or 0.33.0 with six GLM-5.3-Flash TP 4 cache groups and 64 blocks.

    The kinds, blocks and layer counts of the groups are those that the vLLM 0.33.0 runtime probe records (fixture
    glm53flash_vllm_0330_probe): MLA and indexer attention of 22 layers and four KDA MambaSpec states of 9, 9, 8 and 8
    layers with 2,176-token blocks, and a CircularBufferSpec ring of 11 layers with 4-token blocks. The prefix-caching
    evidence equals the probe's: prefix caching on, align mode and a hash block of 2,176 tokens. The page size, the pool
    and the group order are hand-made. The state groups keep prefill_checkpoint_blocks 0, which every rule row accepts.
    The page is the sum of the pages of the attention layers, 13,045,120 bytes, the block row of vLLM 0.31.0.
    vLLM 0.32.0 rounds the row up to the least common multiple of the block-stride alignments of all layers (v0.32.0
    vllm/v1/core/kv_cache_utils.py:1533-1551): 13,516,800 bytes for this model at TP 4 on GB300, 25 times the least
    common multiple of the 16,384-byte alignment of the MLA layers and the 4,224-byte alignment of the indexer layers.
    The fixture keeps the page of the attention layers. The tests count blocks and tokens, which do not depend on the
    page.
    """
    profile = deepcopy(profile)
    profile["architecture"] = "Glm5NextForConditionalGeneration"
    profile["context_length"] = 32768
    groups = [
        {
            "name": "runtime_group_0",
            "kind": "attention",
            "num_layers": 22,
            "block_size_tokens": 2176,
            "page_size_bytes": _GLM_PAGE,
            "prefix_cacheable": True,
        },
        {
            "name": "runtime_group_1",
            "kind": "state",
            "num_layers": 11,
            "block_size_tokens": 4,
            "page_size_bytes": _GLM_PAGE,
            "blocks_per_request": 1,
            "prefix_cacheable": False,
        },
    ]
    for index, layers in ((2, 9), (3, 9), (4, 8), (5, 8)):
        groups.append(
            {
                "name": f"runtime_group_{index}",
                "kind": "state",
                "num_layers": layers,
                "block_size_tokens": 2176,
                "page_size_bytes": _GLM_PAGE,
                "blocks_per_request": 1,
                "prefix_cacheable": True,
                "prefill_checkpoint_blocks": 0,
            }
        )
    for deployment in profile["deployments"]:
        deployment["backend_version"] = version
        resources = deployment["resources"]
        for name in (
            "weights_bytes",
            "activations_bytes",
            "runtime_overhead_bytes",
            "comm_overhead_bytes",
        ):
            resources.pop(name)
        resources.update(cache_groups=deepcopy(groups), max_num_tokens=8192, max_batch_size=4)
        resources["runtime_memory"] = {
            "kv_cache_bytes": 64 * _GLM_PAGE,
            "gpu_memory_utilization": 0.9,
            "max_model_len": 32768,
            "provenance": "Synthetic pool of 64 GLM-5.3-Flash pages. Not a probe result.",
            "enable_prefix_caching": True,
            "mamba_cache_mode": "align",
            "hash_block_size_tokens": 2176,
        }
    return profile


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_glm_shaped_grouped_profile_replays_a_multi_turn_trace_with_hits(
    grouped_case, tmp_path, monkeypatch, supervised_child_budget, version
):
    # A trace has no known host memory peak, so the CLI replays it only in a supervised child. Model the
    # supervisor context of that child, as test_unified_cli.py does.
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    profile, root = grouped_case
    profile = _glm_shaped_profile(profile, version)
    (Path(profile["model"]) / "config.json").write_text(json.dumps({"architectures": [profile["architecture"]]}))
    import aisim_core

    # The real H200 memory holds the 64 GLM pages that the tiny fake GPU of grouped_case cannot.
    system = (Path(aisim_core.__file__).parent / "systems/h200_sxm.yaml").read_text()
    (root / "h200_sxm.yaml").write_text(system)
    _write_timings(
        root,
        profile,
        decode_ceiling=16384,
        version=version,
        prefill_tokens=(2048, 4096, 8192),
        prefill_kvs=(0, 1, 8192, 16384),
    )
    # One conversation of three turns, each resending the earlier prompt. A trace block of 2,176 tokens fills
    # block i with hash id i, so the turns share the blocks of the Rust test
    # grouped_glm_shaped_multi_turn_replay_reports_hit_tokens_and_block_counts. A fourth turn shares only the
    # first three blocks, so it branches below every state that the earlier turns keep.
    trace = tmp_path / "turns.jsonl"
    turns = [
        (9000, [1, 2, 3, 4, 5]),
        (13000, [1, 2, 3, 4, 5, 6]),
        (13100, [1, 2, 3, 4, 5, 6, 7]),
        (8704, [1, 2, 3, 8]),
    ]
    trace.write_text(
        "".join(
            json.dumps(
                {
                    "timestamp": 1000 * index,
                    "input_length": length,
                    "output_length": 4,
                    "hash_ids": hashes,
                }
            )
            + "\n"
            for index, (length, hashes) in enumerate(turns)
        )
    )
    raw = _prediction(profile, root)
    raw["engine"]["backend_version"] = version
    raw["engine"]["context_length"] = 32768
    worker = raw["engine"]["workers"]["aggregated"]
    worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 4}
    worker["kv_cache"]["prefix_caching"] = True
    raw["traffic"] = {
        "source": {
            "type": "trace",
            "paths": [str(trace)],
            "format": "mooncake",
            "block_size": 2176,
        },
        "load": {"type": "concurrency", "concurrency": 1},
    }
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "prediction"
    assert (
        cli.main(
            [
                "predict",
                "-c",
                str(path),
                "--output-dir",
                str(output),
                "--capture-per-request",
            ]
        )
        == 0
    )
    report = json.loads((output / "prediction.json").read_text())
    assert report["completed_requests"] == 4
    # Turn two hits the state that turn one keeps at (9000 - 1) / 2176 * 2176 = 8704, and turn three the one that
    # turn two keeps at (13000 - 1) / 2176 * 2176 = 10880. Every version reuses 19,584 tokens. Turn four finds
    # 6,528 tokens of cached full-attention blocks, which a linear pool would reuse. Under retention 0 no state is
    # kept at 6,528 or below, so the grouped path reuses nothing.
    assert [row["reused_input_tokens"] for row in report["per_request"]] == [
        0,
        8704,
        10880,
        0,
    ]
    assert report["prefix_cache_reused_ratio"] == pytest.approx((8704 + 10880) / (9000 + 13000 + 13100 + 8704))


# The bytes that vLLM's NIXL connector reads for one block of each GLM-5.3-Flash group at TP 4 on one rank: attention,
# ring and four KDA states. A live run measured the attention value and the sum of the other five groups
# (benchmarks/evidence/nixl-pd-transfer-bytes-20261115). The split of that sum among the groups is a reading of the
# connector code. On vLLM 0.33.0 a log of each group measured the six values
# https://github.com/ai-dynamo/aisim/blob/e347f817d4921f99010298cd9a0a63a4d395c092/benchmarks/evidence/nixl-pd-transfer-bytes-20261117/README.md
_GLM_TRANSFER_BYTES = {
    "0.31.0": (13_045_120, 13_045_120, 9_768_960, 9_768_960, 9_768_960, 9_768_960),
    "0.32.0": (21_978_496, 92_288, 9_768_960, 9_768_960, 9_768_960, 9_768_960),
    "0.33.0": (21_978_496, 92_288, 9_768_960, 9_768_960, 9_768_960, 9_768_960),
}


def _glm_pd_transfer_ms(profile, root, tmp_path, version, prompt=1000):
    """The mean TTFT of one P/D request with a transfer at 1 GB/s, less its TTFT without a bandwidth."""
    (Path(profile["model"]) / "config.json").write_text(json.dumps({"architectures": [profile["architecture"]]}))
    import aisim_core

    # The real H200 memory holds the 64 GLM pages that the tiny fake GPU of grouped_case cannot.
    system = (Path(aisim_core.__file__).parent / "systems/h200_sxm.yaml").read_text()
    (root / "h200_sxm.yaml").write_text(system)
    _write_timings(
        root,
        profile,
        decode_ceiling=16384,
        version=version,
        prefill_tokens=(2048, 4096, 8192),
        prefill_kvs=(0, 1, 8192, 16384),
    )
    mean_ttft = {}
    for bandwidth in (None, 1.0):
        raw = _pd_prediction(profile, root, bandwidth=bandwidth)
        raw["engine"]["context_length"] = 32768
        for worker in raw["engine"]["workers"].values():
            worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 4}
        raw["traffic"] = {
            "source": {"type": "synthetic", "input_tokens": prompt, "output_tokens": 2},
            "load": {"type": "concurrency", "concurrency": 1},
            "stop": {"requests": 1},
        }
        path = tmp_path / f"predict-{bandwidth}.yaml"
        path.write_text(yaml.safe_dump(raw))
        output = tmp_path / f"prediction-{prompt}-{bandwidth}"
        assert cli.main(["predict", "-c", str(path), "--output-dir", str(output)]) == 0
        mean_ttft[bandwidth] = json.loads((output / "prediction.json").read_text())["mean_ttft_ms"]
    return mean_ttft[1.0] - mean_ttft[None]


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_glm_shaped_grouped_pd_transfer_time_matches_the_oracle(grouped_case, tmp_path, version):
    profile, root = grouped_case
    profile = _glm_shaped_profile(profile, version)
    for deployment in profile["deployments"]:
        for group, transfer_bytes in zip(
            deployment["resources"]["cache_groups"], _GLM_TRANSFER_BYTES[version], strict=True
        ):
            group["transfer_bytes_per_block"] = transfer_bytes
    # The prefill computes 999 tokens, so one 2,176-token attention block moves with one block of each state group:
    # the measured row of 1,000 tokens, 65,166,080 bytes on vLLM 0.31.0 and 61,146,624 on vLLM 0.32.0 and 0.33.0, over
    # 1 GB/s.
    measured_bytes = {"0.31.0": 65_166_080, "0.32.0": 61_146_624, "0.33.0": 61_146_624}[version]
    assert _glm_pd_transfer_ms(profile, root, tmp_path, version) == pytest.approx(measured_bytes / 1e6, abs=1e-3)


_PROBE_FIXTURE = (
    Path(__file__).resolve().parents[1] / "python/aisim/tests/unit/collector/fixtures/glm53flash_vllm_0330_probe"
)


def test_grouped_pd_prediction_replays_measured_bytes_with_the_vllm_0330_probe_geometry(grouped_case, tmp_path):
    # The tracked probe supplies the GLM-5.3-Flash cache geometry and group order. Supply the six rank-local
    # byte counts from the independent November 17 NIXL group log for vLLM 0.33.0, checkpoint 04c4e9e, TP 4
    # and DS convolution state layout. The probe fixture does not record that layout.
    # The 64-page pool is hand-sized. The staged model configuration in the probe equals the bundled one.
    import shutil

    from collector.fpm_forward.runtime_observations import validate_observation_phase

    campaign = tmp_path / "probe"
    shutil.copytree(_PROBE_FIXTURE, campaign)
    index = campaign / "observations.json"
    ((label, saved),) = json.loads(index.read_text())["configurations"].items()
    bundled = _get_model_config_path() / "zai-org--GLM-5.3-Flash_config.json"
    for reference in saved["attempts"][0]["phases"]["prefill"]["artifacts"]:
        if Path(reference["path"]).name == "model-config.json":
            shutil.copyfile(bundled, index.parent / reference["path"])
    imported = validate_observation_phase(
        index,
        label,
        saved["launch"],
        phase="prefill",
        attempt_id=saved["active_attempt_id"],
    )
    groups = imported["resources"]["cache_groups"]
    assert [(group["kind"], group["prefix_cacheable"]) for group in groups] == [
        *[("state", True)] * 4,
        ("attention", True),
        ("state", False),
    ]
    for group, measured in zip(groups, [9_768_960] * 4 + [21_978_496, 92_288], strict=True):
        group["transfer_bytes_per_block"] = measured
    profile, root = grouped_case
    profile = _glm_shaped_profile(profile, "0.33.0")
    for deployment in profile["deployments"]:
        resources = deployment["resources"]
        resources["cache_groups"] = deepcopy(groups)
        resources["runtime_memory"].update(kv_cache_bytes=64 * 13_516_800, runtime_framework_version="0.33.0")
    # One attention block and one block of each state group move: the measured row of 1,000 tokens, 61,146,624 bytes.
    assert _glm_pd_transfer_ms(profile, root, tmp_path, "0.33.0") == pytest.approx(61_146_624 / 1e6, abs=1e-3)
    # A 2,178-token prompt moves two attention pages but still one page of each state group.
    assert _glm_pd_transfer_ms(profile, root, tmp_path, "0.33.0", prompt=2178) == pytest.approx(
        (61_146_624 + 21_978_496) / 1e6, abs=1e-3
    )


def test_grouped_pd_sweeper_loads_the_profile_once_per_candidate(grouped_case, monkeypatch):
    from aisim.sweeper import deploy
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.parallel_enum import (
        DisaggParallelConfig,
        ParallelShape,
        ReplicaParallelConfig,
    )
    from aisim.sweeper.sample import unroll_sample
    from aisim_core.fpm_profile import FpmModelProfile

    # Every name of the loader ends in this one validation, so the count sees a load through any of them.
    loads = []
    validate = FpmModelProfile.model_validate

    def counted(cls, value, **kwargs):
        loads.append(value)
        return validate(value, **kwargs)

    monkeypatch.setattr(FpmModelProfile, "model_validate", classmethod(counted))
    profile, root = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile))
    # A disaggregated candidate reads the profile for both roles and for the transfer size of each role, four times in
    # all, and loads it once.
    raw = {
        **_pd_search(_with_transfer_markers(profile), root),
        "prefill_enable_prefix_caching": True,
        "kv_transfer_bytes_per_token": "auto",
        "kv_transfer_bandwidth": 1.0,
    }
    worker = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1), replicas=1)
    sample = unroll_sample(
        search_space=SearchSpace.model_validate(raw),
        selection={
            "deployment_mode": "disagg",
            "backend": "vllm",
            "prefill_max_num_batched_tokens": 128,
            "prefill_max_num_seqs": 4,
            "decode_max_num_batched_tokens": 128,
            "decode_max_num_seqs": 4,
        },
        parallel_config=DisaggParallelConfig(prefill=worker, decode=worker),
    )
    loads.clear()
    deployment = deploy.build_backend_deployment(sample, backend_version="0.31.0")
    assert deployment.prefill_engine_args["prefix_match_unit"] == 64
    assert len(loads) == 1
    # A grouped ordinary prefill cannot supply the scalar geometry of an AFD decode worker.
    sample["afd_roles"] = {
        "decode": {
            "n_a_nodes": 1,
            "n_f_nodes": 1,
            "gpus_per_node": 1,
            "a_tp_size": 1,
            "batch_size_per_a_replica": 12,
            "is_moe": True,
            "num_experts": 8,
        }
    }
    with pytest.raises(ValueError, match="grouped FPM cache has no scalar bytes per token for AFD decode"):
        deploy.build_backend_deployment(sample, backend_version="0.31.0")


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_cold_grouped_search_names_the_pd_role(grouped_case, role):
    from aisim.sweeper.config import SearchSpace

    profile, root = grouped_case
    profile = _with_transfer_markers(_with_state_group(profile, blocks_per_request=1))
    field = f"{role}_enable_prefix_caching"
    with pytest.raises(
        ValidationError,
        match=re.escape(f"grouped FPM cache requires {field}=false for cold replay"),
    ):
        SearchSpace.model_validate({**_pd_search(profile, root), field: True})


@reads_saved_config
@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_single_worker_plan_checks_the_pd_role_before_enabling_prefix_caching(
    grouped_case, tmp_path, capsys, role, monkeypatch
):
    from aisim.config import engine

    profile, _ = grouped_case
    profile = _with_prefix_evidence(_with_state_group(profile))
    for deployment in profile["deployments"]:
        deployment["worker_type"] = role
    # A profile can have aggregate prefix rules for a version before its P/D
    # rules are available. The single-role collection plan must remain cold.
    monkeypatch.setattr(engine, "GROUPED_PD_VERSIONS", ("0.32.0", "0.33.0"))
    _, files = _onboarding_plan(profile, tmp_path, capsys, "0.31.0", worker_type=role)
    assert yaml.safe_load(files["worker.yaml"])["engine"]["workers"][role]["kv_cache"]["prefix_caching"] is False


_EVIDENCE = Path(__file__).resolve().parents[1] / "benchmarks/evidence"
_EVIDENCE_0320 = "nixl-pd-transfer-bytes-20261115"
_EVIDENCE_0330 = "nixl-pd-transfer-bytes-20261117"


def _evidence_versions(folder):
    data = json.loads((_EVIDENCE / folder / "measurements.json").read_text())
    assert data["schema"] == "nixl-pd-transfer-bytes/v2"
    assert set(data["marks"]) == {"measured", "derived", "unmarked"}
    return data["versions"]


def _evidence_rows(block):
    return block["rows"] if "rows" in block else [row for arm in block["arms"].values() for row in arm["rows"]]


@pytest.mark.parametrize(
    "folder,version,block_bytes,fixed_bytes",
    [
        (_EVIDENCE_0320, "0.31.0", 13_045_120, 52_120_960),
        (_EVIDENCE_0320, "0.32.0", 21_978_496, 39_168_128),
        (_EVIDENCE_0330, "0.33.0", 21_978_496, 39_168_128),
    ],
)
def test_nixl_transfer_evidence_marks_every_number_and_keeps_every_row_on_the_line(
    folder, version, block_bytes, fixed_bytes
):
    block = _evidence_versions(folder)[version]
    sources = block["sources"]
    assert set(sources) - {"region_sums"} == {"regions", "bytes_per_block", "formula", "rows"}
    assert set(sources["bytes_per_block"]) == set(block["bytes_per_block"])
    marks = [sources["regions"], sources["formula"], *sources["bytes_per_block"].values(), *sources["rows"].values()]
    assert set(marks) <= {"measured", "derived"}
    assert (block["bytes_per_block"]["attention"], sources["bytes_per_block"]["attention"]) == (block_bytes, "measured")
    rows = _evidence_rows(block)
    assert set().union(*rows) - {"prompt", "prompt_tokens"} == set(sources["rows"])
    for row in rows:
        assert row["bytes_per_rank"] == block_bytes * row["attention_blocks_moved"] + fixed_bytes


def test_nixl_transfer_evidence_of_vllm_0310_and_0320_marks_the_split_as_derived():
    split = {"attention": "measured", "ring": "derived", "kda_9_layers": "derived", "kda_8_layers": "derived"}
    for version, block in _evidence_versions(_EVIDENCE_0320).items():
        assert block["sources"]["bytes_per_block"] == split, version
        assert block["sources"]["region_sums"] == "derived", version
        rows = block["sources"]["rows"]
        assert (rows["transferred_tokens"], rows["prefill_attention_blocks"]) == ("measured", "measured"), version


def test_nixl_transfer_evidence_of_vllm_0330_measures_every_group():
    block = _evidence_versions(_EVIDENCE_0330)["0.33.0"]
    groups = {"attention": 21_978_496, "ring": 92_288, **{f"kda_group_{index}": 9_768_960 for index in range(4)}}
    assert block["bytes_per_block"] == groups
    assert set(block["sources"]["bytes_per_block"].values()) == {"measured"}
    assert block["sources"]["rows"]["group_bytes"] == "measured"
    rows = block["sources"]["rows"]
    assert (rows["transferred_tokens"], rows["prefill_attention_blocks"]) == ("measured", "measured")
    assert {name: len(arm["rows"]) for name, arm in block["arms"].items()} == {"A": 14, "B": 8, "C": 6}
    for row in block["arms"]["C"]["rows"]:
        assert row["group_bytes"] == {**groups, "attention": 21_978_496 * row["attention_blocks_moved"]}
        assert sum(row["group_bytes"].values()) == row["bytes_per_rank"]


def test_nixl_transfer_evidence_of_vllm_0330_repeats_the_rows_of_vllm_0320():
    def key(row):
        return (row["prompt_tokens"], row["attention_blocks_moved"], row["bytes_per_rank"], row["descriptors_per_rank"])

    old = _evidence_versions(_EVIDENCE_0320)["0.32.0"]["rows"]
    new = _evidence_versions(_EVIDENCE_0330)["0.33.0"]["arms"]["A"]["rows"]
    assert [key(row) for row in new] == [key(row) for row in old]


def test_nixl_transfer_evidence_of_vllm_0330_holds_the_region_table_of_the_live_connector():
    table = json.loads((_EVIDENCE / _EVIDENCE_0330 / "region-table.json").read_text())
    lengths, group_ids = table["block_len_per_layer"], table["region_group_ids"]
    assert table["num_regions"] == len(lengths) == len(group_ids) == len(table["region_names"]) == 40
    assert table["physical_blocks_per_logical"] == 1
    assert lengths == [71_808] + [1_114_112] * 8 + [71_808] * 10 + [1_114_112] * 11 + [2_048] * 10
    assert group_ids == [-1] * 9 + [4] * 21 + [5] * 10
    assert table["ssm_region_indices"] == list(range(9))
    assert table["scratch_region_indices"] == [0, *range(30, 40)]
    assert table["mamba_ssm_size"] == [36_864, 1_048_576]
    # The regions give the measured bytes of each group: an attention block reads every region, the ring its scratch
    # regions, and a Mamba group the state bytes in every state region.
    measured = _evidence_versions(_EVIDENCE_0330)["0.33.0"]["bytes_per_block"]
    assert sum(lengths) == measured["attention"]
    assert sum(lengths[index] for index in table["scratch_region_indices"]) == measured["ring"]
    assert len(table["ssm_region_indices"]) * sum(table["mamba_ssm_size"]) == measured["kda_group_0"]


def test_nixl_prompt_seeds_reproduce_each_recorded_token_prefix():
    captures = _EVIDENCE / _EVIDENCE_0330 / "captures"
    expected = {
        (arm, request["label"], request["usage_prompt_tokens"])
        for arm in "ABC"
        for request in map(json.loads, (captures / f"requests-{arm.lower()}.jsonl").read_text().splitlines())
    }
    with (captures / "prompt-plans.csv").open() as stream:
        for row in csv.DictReader(stream):
            kind, length, repetition = row["request"].split("-")
            assert int(length) == int(row["prompt_tokens"])
            expected.remove((row["arm"], row["request"], int(length)))
            assert (row["seed"], int(row["token_lo"]), int(row["token_hi"])) == ("18h", 1000, 150000)
            seed = f"18h-hit-{length}" if kind == "hit" else f"18h-fresh-{length}-{int(repetition) - 1}"
            rng = random.Random(seed)
            assert [rng.randrange(1000, 150000) for _ in range(8)] == list(map(int, row["first_ids"].split()))
    assert not expected


def test_nixl_captures_reproduce_the_28_request_deltas_and_allocated_gpu_seconds():
    captures = _EVIDENCE / _EVIDENCE_0330 / "captures"
    provenance = json.loads((captures / "provenance.json").read_text())
    for name, digest in provenance["files_sha256"].items():
        assert hashlib.sha256((captures / name).read_bytes()).hexdigest() == digest
    layout_lines = (captures / "ssm-conv-layout.txt").read_text().splitlines()
    assert len(layout_lines) == 6
    assert all(line.endswith("Setting SSM conv state layout to DS.") for line in layout_lines)
    with (captures / "counter-samples.csv").open() as stream:
        snapshots = {(row["arm"], row["request"], row["sample"]): row for row in csv.DictReader(stream)}
    assert len(snapshots) == 56
    accounting = provenance["gpu_accounting"]
    gpus = accounting["gpus_in_allocation"]
    assert gpus == 8
    for arm, results in _evidence_versions(_EVIDENCE_0330)["0.33.0"]["arms"].items():
        requests = [json.loads(line) for line in (captures / f"requests-{arm.lower()}.jsonl").read_text().splitlines()]
        usage = accounting["arms"][arm]
        assert usage["valid_requests"] == len(requests)
        assert usage["wall_seconds"] == sum(usage["phase_wall_seconds"].values())
        assert usage["allocated_gpu_seconds"] == usage["wall_seconds"] * gpus
        for request, row in zip(requests, results["rows"], strict=True):
            before, after = (snapshots.pop((arm, request["label"], stage)) for stage in ("before", "after"))
            assert before["source_sha256"] != after["source_sha256"]
            assert request["valid"] and request["usage_prompt_tokens"] == row["prompt_tokens"]
            assert request["remote_num_tokens"] == row["transferred_tokens"]
            assert request["remote_block_counts"][4] == row["prefill_attention_blocks"]
            deltas = {}
            for counter in ("nixl_bytes_transferred_count", "nixl_bytes_transferred_sum", "nixl_num_descriptors_sum"):
                deltas[counter] = Decimal(after[counter]) - Decimal(before[counter])
                assert deltas[counter] == request["decode_delta"][f"vllm:{counter}"]
            assert deltas["nixl_bytes_transferred_count"] == 4
            assert deltas["nixl_bytes_transferred_sum"] == 4 * row["bytes_per_rank"]
            assert deltas["nixl_num_descriptors_sum"] == 4 * row["descriptors_per_rank"]
    assert not snapshots
    job = accounting["capture"]
    assert job["state_at_capture"] == "RUNNING" and job["final_job_wall_seconds"] is None
    assert job["allocated_gpu_seconds_at_capture"] == job["elapsed_at_capture_seconds"] * gpus


def test_nixl_ds_connector_records_reproduce_every_group_on_the_four_decode_ranks():
    directory = _EVIDENCE / _EVIDENCE_0330
    captures = directory / "captures"
    records = [
        json.loads(line.split(" NIXL_BYTESPLIT ")[1])
        for line in (captures / "connector-ranks.txt").read_text().splitlines()
    ]
    table = json.loads((directory / "region-table.json").read_text())
    registrations = [record for record in records if record["kind"] == "registration"]
    assert sorted(record["tp_rank"] for record in registrations) == list(range(4))
    for registration in registrations:
        assert registration["conv_offsets"] == [[0, 12_288], [12_288, 12_288], [24_576, 12_288]]
        for key in table.keys() - {"source", "schema", "vllm_version"}:
            assert registration[key] == table[key]
    requests = [json.loads(line) for line in (captures / "requests-c.jsonl").read_text().splitlines()]
    rows = _evidence_versions(_EVIDENCE_0330)["0.33.0"]["arms"]["C"]["rows"]
    transfers = [record for record in records if record["kind"] == "transfer"]
    assert len(transfers) == 4 * len(requests) == 24
    for request, row in zip(requests, rows, strict=True):
        prefix = "cmpl-" + request["proxy"]["request_id"] + "-"
        ranks = [record for record in transfers if record["request_id"].startswith(prefix)]
        assert sorted(record["tp_rank"] for record in ranks) == list(range(4))
        for rank in ranks:
            assert rank["concat_equal_in_order"] and rank["lengths_from"] == "src_blocks_data"
            assert rank["bytes_total"] == row["bytes_per_rank"]
            assert rank["descs_total"] == row["descriptors_per_rank"]
            names = [*(f"kda_group_{i}" for i in range(4)), "attention", "ring"]
            assert [group["group"] for group in rank["groups"]] == list(range(6))
            for name, group in zip(names, rank["groups"], strict=True):
                measured = sum(int(length) * count for length, count in group["lengths"].items())
                assert sum(group["lengths"].values()) == group["descs"]
                assert measured == group["bytes"] == row["group_bytes"][name]


def test_missing_pd_transfer_evidence_preserves_cold_aggregate_search(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    source, root = grouped_case
    profile = _with_transfer_markers(source)
    for deployment in profile["deployments"]:
        for group in deployment["resources"]["cache_groups"]:
            group.pop("transfer_bytes_per_block")
    raw = {
        **_pd_search(profile, root),
        "deployment_mode": ["agg", "disagg"],
        "agg_enable_prefix_caching": False,
        "agg_max_num_batched_tokens": [128],
        "agg_max_num_seqs": [4],
    }
    config = SmartSearchConfig(search_space=raw, workload=Workload(isl=32, osl=2, concurrency=1, request_count=2))
    with pytest.warns(UserWarning, match="transfer_bytes_per_block"):
        branches = enumerate_branches(config, max_seq_len=128)
    assert [branch.deployment_mode for branch in branches] == ["agg"]
    config.search_space.deployment_mode = ["disagg"]
    with pytest.raises(ValueError, match="transfer_bytes_per_block"):
        enumerate_branches(config, max_seq_len=128)


@pytest.mark.parametrize("transfer_evidence", [False, True])
def test_decode_plain_error_survives_prefill_cold_evidence(grouped_case, transfer_evidence):
    from aisim.sweeper.config import SearchSpace

    source, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(source))
    if not transfer_evidence:
        for deployment in profile["deployments"]:
            for group in deployment["resources"]["cache_groups"]:
                group.pop("transfer_bytes_per_block")
    profile["architecture"] = "Glm5NextForConditionalGeneration"
    shared = profile["deployments"][0]
    profile["deployments"] = [{**deepcopy(shared), "worker_type": role} for role in ("prefill", "decode")]
    profile["deployments"][0]["resources"].pop("runtime_memory")
    profile["deployments"][1]["resources"]["max_num_tokens"] = 130
    raw = {**_pd_search(profile, root), "prefill_enable_prefix_caching": True, "decode_enable_prefix_caching": True}
    with pytest.raises(ValueError, match="multiples of 4"):
        SearchSpace.model_validate(raw)


@pytest.mark.parametrize("provenance", ['{"schema_version":"aisimulate-onboarding-runtime-probe/v2",', " [ "])
def test_grouped_pair_selection_rejects_truncated_structured_provenance(grouped_case, provenance):
    from aisim.sweeper.config import SearchSpace

    source, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(source))
    profile["deployments"][0]["resources"]["runtime_memory"]["provenance"] = provenance
    with pytest.raises(ValueError, match="structured runtime memory provenance"):
        SearchSpace.model_validate(_pd_search(profile, root))


def _materialize_grouped_suggestion(space, suggestion):
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.sample import unroll_sample

    return build_backend_deployment(
        unroll_sample(search_space=space, selection=suggestion.selection, parallel_config=suggestion.parallel_config),
        backend_version=space.requested_backend_version("vllm"),
    )


@pytest.mark.parametrize("layout", ["grouped", "linear"])
def test_grouped_search_materializes_only_topologies_that_cover_the_context(grouped_case, layout):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.sampler import RandomBranchSampler
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(original))
    for deployment in profile["deployments"]:
        deployment["resources"]["runtime_memory"]["max_model_len"] = 256 if deployment["tp"] == 2 else 512
        if layout == "linear":
            resources = deployment["resources"]
            resources["cache_layout"] = "linear"
            resources["kv_bytes_per_token"] = 1
            del resources["cache_groups"]
    raw = {**_pd_search(profile, root), "context_length": 512}
    workload = Workload(isl=32, osl=3, concurrency=1, request_count=2)
    config = SmartSearchConfig(search_space=raw, workload=workload)
    (branch,) = enumerate_branches(config, max_seq_len=512)
    assert {(candidate.prefill.shape.tp, candidate.decode.shape.tp) for candidate in branch.parallel_configs} == {
        (1, 1)
    }
    (suggestion,) = RandomBranchSampler(branch, seed=42).suggest(1)
    deployment = _materialize_grouped_suggestion(config.search_space, suggestion)
    assert deployment.prefill_engine_args["max_model_len"] == deployment.decode_engine_args["max_model_len"] == 512
    viable = {"tp": 1, "attention_dp": 2, "moe_tp": 1, "moe_ep": 2, "replicas": 1}
    for role in ("prefill", "decode"):
        partial = {
            **raw,
            "parallel_custom_configs_by_mode": {"disagg": {role: [viable]}},
        }
        (branch,) = enumerate_branches(SmartSearchConfig(search_space=partial, workload=workload), max_seq_len=512)
        assert {(c.prefill.shape.tp, c.decode.shape.tp) for c in branch.parallel_configs} == {(1, 1)}
    exact = {"parallel_configs_by_mode": {"disagg": [{"prefill": viable, "decode": viable}]}}
    (pinned,) = enumerate_branches(
        SmartSearchConfig(search_space={**raw, **exact}, workload=workload),
        max_seq_len=512,
    )
    assert {(c.prefill.shape.tp, c.decode.shape.tp) for c in pinned.parallel_configs} == {(1, 1)}
    shape = {"tp": 2, "attention_dp": 1, "moe_tp": 2, "moe_ep": 1}
    pair = {"prefill": shape, "decode": shape}
    for selection in (
        {"parallel_configs": [pair]},
        {"parallel_configs_by_mode": {"disagg": [pair]}},
    ):
        with pytest.raises(ValueError, match="context_length exceeds runtime memory max_model_len=256"):
            enumerate_branches(
                SmartSearchConfig(search_space={**raw, **selection}, workload=workload),
                max_seq_len=512,
            )
    with pytest.raises(ValueError, match="context_length exceeds runtime memory max_model_len"):
        enumerate_branches(
            SmartSearchConfig(search_space={**raw, "context_length": 513}, workload=workload),
            max_seq_len=513,
        )


def test_measured_scheduler_tuples_follow_the_sampled_topology(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.sampler import RandomBranchSampler, SeededBayesianBranchSampler, VizierBranchSampler
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(original))
    for deployment in profile["deployments"]:
        tokens, sequences = (128, 8) if deployment["tp"] == 2 else (256, 16)
        deployment["resources"].update(max_num_tokens=tokens, max_batch_size=sequences)
    raw = {**_pd_search(profile, root), "context_length": 512}
    for role in ("prefill", "decode"):
        raw[f"{role}_max_num_batched_tokens"] = [128, 256]
        raw[f"{role}_max_num_seqs"] = [8, 16]
    config = SmartSearchConfig(search_space=raw, workload=Workload(isl=32, osl=3, concurrency=1, request_count=2))
    (branch,) = enumerate_branches(config, max_seq_len=512)
    for sampler in (
        RandomBranchSampler(branch, seed=42),
        SeededBayesianBranchSampler(branch, objectives=None, seed=42),
        VizierBranchSampler(branch, study_id="measured-domains"),
    ):
        suggestions = sampler.suggest(32)
        assert suggestions
        if isinstance(sampler, RandomBranchSampler):
            assert {row.parallel_config.prefill.shape.tp for row in suggestions} == {1, 2}
        for suggestion in suggestions:
            tokens, sequences = (128, 8) if suggestion.parallel_config.prefill.shape.tp == 2 else (256, 16)
            for role in ("prefill", "decode"):
                assert suggestion.selection[f"{role}_max_num_batched_tokens"] == tokens
                assert suggestion.selection[f"{role}_max_num_seqs"] == sequences
            deployment = _materialize_grouped_suggestion(config.search_space, suggestion)
            for engine_args in (deployment.prefill_engine_args, deployment.decode_engine_args):
                assert engine_args["max_num_batched_tokens"] == tokens
                assert engine_args["max_num_seqs"] == sequences


@pytest.mark.parametrize("dtypes", [("bfloat16",), ("float16", "bfloat16"), ("bfloat16", "float16")])
def test_detached_prediction_and_sweep_reject_duplicate_runtime_dtype(grouped_case, tmp_path, capsys, dtypes):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(_with_prefix_evidence(original))
    shared = profile["deployments"][0]
    profile["deployments"] = [shared]
    _write_timings(root, profile, version="0.31.0")
    profile["deployments"] = [dict(deepcopy(shared), worker_type=role) for role in ("prefill", "decode")]
    for deployment in profile["deployments"]:
        recorded = dtypes if deployment["worker_type"] == "prefill" else ("bfloat16",)
        fields = ",".join(f'"dtype":"torch.{dtype}"' for dtype in recorded)
        deployment["resources"]["runtime_memory"]["provenance"] = (
            '{"runtime_settings":{"model_config":{' + fields + "}}}"
        )

    prediction = _pd_prediction(profile, root)
    prediction["engine"]["context_length"] = 1024
    prediction["traffic"]["source"]["input_tokens"] = 128
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(prediction))
    out = tmp_path / "prediction"
    predict = ["predict", "-c", str(path), "--output-dir", str(out)]
    search = dict(
        search_space=_pd_search(profile, root), workload=Workload(isl=128, osl=2, request_count=2, concurrency=1)
    )
    if len(dtypes) == 1:
        assert cli.main(predict) == 0
        assert json.loads((out / "prediction.json").read_bytes())["completed_requests"] == 2
        [branch] = enumerate_branches(SmartSearchConfig(**search), max_seq_len=1024)
        assert len(branch.parallel_configs) == 1
    else:
        with pytest.raises(SystemExit) as refused:
            cli.main(predict)
        assert refused.value.code == 2
        assert "duplicate" in capsys.readouterr().err
        with pytest.raises(ValueError, match="duplicate"):
            SmartSearchConfig(**search)


@pytest.mark.parametrize(
    "geometry,error",
    [
        ("window", "sliding-window"),
        ("full", "one block_size_tokens"),
        ("full_only", "one block_size_tokens"),
        ("state", "blocks_per_request=1"),
    ],
)
def test_mixed_search_keeps_aggregate_when_only_grouped_pd_geometry_is_unsupported(grouped_case, geometry, error):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(original)
    for deployment in profile["deployments"]:
        groups = deployment["resources"]["cache_groups"]
        if geometry == "window":
            for group in groups:
                if group.get("sliding_window"):
                    group["prefix_cacheable"] = False
        elif geometry in ("full", "full_only"):
            if geometry == "full_only":
                groups[:] = groups[:1]
            groups[0]["block_size_tokens"] = 16
            groups.append({**groups[0], "name": "other_full", "block_size_tokens": 32})
        else:
            groups.append(
                {**_STATE_GROUP, "prefix_cacheable": False, "transfer_bytes_per_block": 64, "blocks_per_request": 2}
            )
    raw = {
        **_pd_search(profile, root),
        "deployment_mode": ["agg", "disagg"],
        "agg_enable_prefix_caching": False,
        "agg_max_num_batched_tokens": [128],
        "agg_max_num_seqs": [4],
    }
    workload = Workload(isl=32, osl=2, request_count=1, concurrency=1)
    config = SmartSearchConfig(search_space=raw, workload=workload)
    with pytest.warns(UserWarning, match=f"disagg.*skipped.*{error}"):
        assert [b.deployment_mode for b in enumerate_branches(config, max_seq_len=128)] == ["agg"]
    with pytest.raises(ValueError, match=error):
        SmartSearchConfig(search_space={**raw, "deployment_mode": ["disagg"]}, workload=workload)
    for pin in ({"tp": 2, "moe_tp": 2}, {"tp": 2, "attention_dp": 1, "moe_tp": 2, "moe_ep": 1}):
        with pytest.raises(ValueError, match=error):
            SmartSearchConfig(
                search_space={**raw, "parallel_configs_by_mode": {"disagg": [{"prefill": pin, "decode": pin}]}},
                workload=workload,
            )
    with pytest.raises(ValueError, match=error):
        CorePredictionConfig.model_validate(_pd_prediction(profile, root))
    with pytest.raises(ValueError, match="set it to auto"):
        SmartSearchConfig(search_space={**raw, "kv_transfer_bytes_per_token": 8}, workload=workload)


@pytest.mark.parametrize("window,reverse", [(True, False), (False, False), (False, True)])
def test_declared_window_domains_use_the_largest_fraction_and_check_each_sample(
    grouped_case,
    window,
    reverse,
):
    from unittest.mock import Mock

    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver
    from aisim.sweeper.result import ReasonCategory
    from aisim.sweeper.sample import unroll_sample
    from aisim.sweeper.sampler import RandomBranchSampler
    from aisim.sweeper.search import _materialize_one
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(original)
    shared = profile["deployments"][0]
    shared["resources"].update(
        weights_bytes=0,
        activations_bytes=0,
        runtime_overhead_bytes=0,
        comm_overhead_bytes=0,
        max_num_tokens=128,
        max_batch_size=4,
        cache_groups=[
            {
                "name": "window",
                "kind": "attention",
                "num_layers": 1,
                "block_size_tokens": 16,
                "page_size_bytes": 160,
                "sliding_window": 32,
                "prefix_cacheable": True,
                "transfer_bytes_per_block": 160,
            }
        ],
    )
    context, high = (4096, 1.0) if window else (1024, 0.9)
    if not window:
        resources = shared["resources"]
        resources["weights_bytes"] = 1800
        group = resources["cache_groups"][0]
        del group["sliding_window"]
        group.update(name="full", block_size_tokens=64, page_size_bytes=64, transfer_bytes_per_block=64)
    profile.update(context_length=context, deployments=[shared])
    system = root / "h200_sxm.yaml"
    settings = yaml.safe_load(system.read_text())
    settings["gpu"]["mem_capacity"] = 4096
    system.write_text(yaml.safe_dump(settings))
    raw = {
        **_pd_search(profile, root),
        "context_length": context,
        "prefill_max_num_batched_tokens": [64, 128],
        "decode_max_num_batched_tokens": [16],
        "prefill_gpu_memory_utilization": [high, 0.5] if reverse else [0.5, high],
        "decode_gpu_memory_utilization": [high],
    }
    workload = Workload(isl=32, osl=2, request_count=1, concurrency=1)
    config = SmartSearchConfig(search_space=raw, workload=workload)
    (branch,) = enumerate_branches(config)
    resolver = Mock(spec=ForwardPassEstimatorResolver)
    resolver.resolve_candidate.return_value = {}
    seen = set()
    for row in RandomBranchSampler(branch, seed=42).suggest(32):
        sample = unroll_sample(
            search_space=config.search_space,
            selection=row.selection,
            parallel_config=row.parallel_config,
        )
        key = (
            sample["prefill_max_num_batched_tokens"],
            sample["prefill_gpu_memory_utilization"],
        )
        seen.add(key)
        prepared, failure = _materialize_one(
            row.selection,
            row.parallel_config,
            config=config,
            goal=config.goal,
            providers={},
            provider_plans={},
            runner_factory=EngineReplayRunnerFactory(),
            estimator_resolver=resolver,
        )
        if key[1] == 0.5 and (key[0] == 128 or not window):
            assert prepared is None
            assert (failure.outcome, failure.reason_category) == ("infeasible", ReasonCategory.KV_CAPACITY)
            assert "selected prefill chunk at its memory fraction" in failure.reason
        else:
            assert failure is None, failure
            assert prepared.replay_spec is not None
    assert seen == {(64, 0.5), (64, high), (128, 0.5), (128, high)}
    raw.update(
        prefill_gpu_memory_utilization=[0.5],
        engine_float_ranges={"prefill_gpu_memory_utilization": [0.5, high]},
    )
    (continuous,) = enumerate_branches(SmartSearchConfig(search_space=raw, workload=workload))
    assert continuous.knob_choices["prefill_max_num_batched_tokens"] == [64, 128]


def test_aggregate_scheduler_uses_the_selected_context_for_grouped_admission(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.kv_estimate import NoGroupedKVCapacity, estimate_grouped_cache_budget, grouped_request_fits
    from aisim.sweeper.parallel_enum import ParallelShape
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(original, version="0.33.0")
    deployment = profile["deployments"][0]
    deployment.update(tp=1, dp=1, moe_tp=1, moe_ep=1)
    resources = deployment["resources"]
    resources.update(
        weights_bytes=4096 - 5 * 64,
        activations_bytes=0,
        runtime_overhead_bytes=0,
        comm_overhead_bytes=0,
        max_num_tokens=256,
        max_batch_size=4,
        cache_groups=[
            {
                "name": "window",
                "kind": "attention",
                "num_layers": 1,
                "block_size_tokens": 64,
                "page_size_bytes": 64,
                "sliding_window": 128,
                "prefix_cacheable": True,
                "transfer_bytes_per_block": 64,
            }
        ],
    )
    profile.update(context_length=1024, deployments=[deployment])
    _write_timings(root, profile, version="0.33.0", prefill_tokens=(64, 256))
    raw = {
        "model_name": profile["model"],
        "hardware_sku": "h200_sxm",
        "systems_paths": [str(root)],
        "backend": ["vllm"],
        "backend_version": "0.33.0",
        "deployment_mode": ["agg"],
        "fpm_profile": profile,
        "gpu_budget": 1,
        "agg_max_num_batched_tokens": [64, 256],
        "agg_max_num_seqs": [4],
        "agg_gpu_memory_utilization": [1.0],
        "agg_enable_prefix_caching": False,
    }
    workload = Workload(isl=32, osl=3, concurrency=1, request_count=2)
    for context, override, expected in [
        (256, None, [64, 256]),
        (1024, 256, [64, 256]),
        (256, 1024, [64]),
        (None, None, [64]),
    ]:
        config = SmartSearchConfig(search_space={**raw, "context_length": context}, workload=workload)
        (branch,) = enumerate_branches(config, max_seq_len=override)
        assert branch.knob_choices["agg_max_num_batched_tokens"] == expected

    shape = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    settings = dict(
        model_name=profile["model"],
        hardware_sku="h200_sxm",
        backend="vllm",
        backend_version="0.33.0",
        fpm_profile=profile,
        context_length=256,
        max_num_tokens=64,
        max_batch_size=4,
        systems_paths=[str(root)],
        memory_fraction=0.5,
    )
    with pytest.raises(NoGroupedKVCapacity, match="no KV budget"):
        estimate_grouped_cache_budget(shape, **settings)
    assert not grouped_request_fits(shape, **settings)
    with pytest.raises(ValueError, match="FPM profile model identity mismatch") as mismatch:
        grouped_request_fits(shape, **{**settings, "model_name": "org/no KV budget"})
    assert not isinstance(mismatch.value, NoGroupedKVCapacity)
    with pytest.raises(ValueError, match="resource envelope"):
        grouped_request_fits(shape, **{**settings, "max_num_tokens": 512})


def test_cold_scheduler_domain_keeps_the_smaller_fitting_chunk(grouped_case):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.sampler import RandomBranchSampler
    from aisim.sweeper.search_space import enumerate_branches

    original, root = grouped_case
    profile = _with_transfer_markers(original, version="0.33.0")
    shared = profile["deployments"][0]
    shared.update(tp=1, dp=1, moe_tp=1, moe_ep=1)
    resources = shared["resources"]
    resources.update(
        weights_bytes=2688,
        activations_bytes=0,
        runtime_overhead_bytes=0,
        comm_overhead_bytes=0,
        max_num_tokens=128,
        max_batch_size=4,
    )
    resources["cache_groups"] = [
        dict(
            name=name,
            kind="attention",
            num_layers=1,
            block_size_tokens=64,
            page_size_bytes=64,
            prefix_cacheable=True,
            transfer_bytes_per_block=64,
            **({"sliding_window": 128} if name == "window" else {}),
        )
        for name in ("full", "window")
    ]
    profile.update(context_length=2048, deployments=[shared])
    raw = {**_pd_search(profile, root), "context_length": 1024}
    for role in ("prefill", "decode"):
        raw[f"{role}_max_num_batched_tokens"] = [64, 128]
        raw[f"{role}_gpu_memory_utilization"] = [1.0]
    config = SmartSearchConfig(search_space=raw, workload=Workload(isl=32, osl=3, concurrency=1, request_count=2))
    (branch,) = enumerate_branches(config)
    suggestions = RandomBranchSampler(branch, seed=42).suggest(16)
    assert suggestions
    for suggestion in suggestions:
        assert suggestion.selection["prefill_max_num_batched_tokens"] == 64
        assert suggestion.selection["decode_max_num_batched_tokens"] == 64
        deployment = _materialize_grouped_suggestion(config.search_space, suggestion)
        assert deployment.prefill_engine_args["max_num_batched_tokens"] == 64


def test_relocated_grouped_snapshot_falls_back_to_bundled_hardware(grouped_case, tmp_path):
    from aisim import _runtime
    from aisim.runner import EngineReplayRunnerFactory, _materialize_engine_execution_spec
    from aisim_core.sdk import RustForwardPassPerfModel

    profile, root = grouped_case
    raw = _prediction(profile, root)
    raw["engine"]["transfer_policy"] = []
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    config = {
        key: value
        for key, value in spec.backend_deployment.agg_engine_args["timing_model"]["config"].items()
        if key not in {"gpu_memory_utilization", "cuda_graph_reserved_bytes"}
    }
    perf = RustForwardPassPerfModel.best_available(config)
    try:
        saved = perf.save_state_snapshot(tmp_path / "packed", include_perf_db=True)
    finally:
        perf.close()
    root.rename(tmp_path / "old-host-files")
    assert not root.exists()
    raw["engine"]["systems_paths"] = [str(root)]
    raw["engine"]["workers"]["aggregated"]["timing"]["estimator_config"] = saved["estimator_config"]
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=64, record_per_request=True)
    rank = wire["spec"]["engine"]["rank"]
    # Bundled hardware: floor(4096 * .9) - the fixture's 200 reserved bytes.
    assert rank["kv_cache_capacity_bytes"] == 3486
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 2
    finally:
        runner.close()
    rank.pop("kv_cache_capacity_bytes")
    rank.pop("kv_cache_groups", None)
    rank["timing_model"]["config"]["systems_paths"] = [str(root)]
    assert json.loads(_runtime.run_replay_json(json.dumps(wire)))["completed_requests"] == 2
    invalid_root = tmp_path / "file-instead-of-directory"
    invalid_root.write_text("not a systems directory")
    rank["timing_model"]["config"]["systems_paths"] = [str(invalid_root)]
    with pytest.raises(RuntimeError, match="not a directory"):
        _runtime.run_replay_json(json.dumps(wire))
