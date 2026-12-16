# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend sample to runner-neutral deployment contract."""

import pytest

import aisim.sweeper.deploy as deploy_module
from aisim.sweeper.config import SearchSpace
from aisim.sweeper.deploy import build_backend_deployment
from aisim.sweeper.parallel_enum import (
    DisaggParallelConfig,
    ParallelShape,
    ReplicaParallelConfig,
)
from aisim.sweeper.sample import unroll_sample

BACKEND_VERSION = "1.3.0rc10"


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
def test_deployment_preserves_context_limit_for_all_backends(backend):
    deployment = _agg_deployment(space=_space(context_length=4096), selection=_agg_selection(backend=backend))
    assert deployment.agg_engine_args["max_model_len"] == 4096


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
def test_explicit_chunk_payload_is_local_to_sglang(backend):
    sample = unroll_sample(
        search_space=_space(),
        selection=_agg_selection(backend=backend),
        parallel_config=AGG_MOE,
    )
    # Exercise the lowering boundary independently of SearchSpace validation.
    sample["agg_chunked_prefill_size"] = 32768
    deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)

    if backend == "sglang":
        assert deployment.agg_engine_args["sglang"] == {
            "chunked_prefill_size": 32768,
            "max_prefill_tokens": 16384,
        }
    else:
        assert "sglang" not in deployment.agg_engine_args


def _space(**overrides) -> SearchSpace:
    values = {"model_name": "example/model", "hardware_sku": "example_sku"}
    values.update(overrides)
    return SearchSpace(**values)


def _agg_selection(**overrides) -> dict:
    values = {
        "deployment_mode": "agg",
        "backend": "trtllm",
        "agg_max_num_batched_tokens": 16384,
        "agg_max_num_seqs": 512,
    }
    values.update(overrides)
    return values


AGG_MOE = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), replicas=2)


def _agg_deployment(*, space=None, selection=None, parallel_config=AGG_MOE):
    sample = unroll_sample(
        search_space=space or _space(),
        selection=selection or _agg_selection(),
        parallel_config=parallel_config,
    )
    return build_backend_deployment(sample, backend_version=BACKEND_VERSION)


def test_zero_speculation_keeps_the_non_speculative_runtime():
    deployment = _agg_deployment(space=_space(aic_nextn=0))
    assert "aic_nextn" not in deployment.agg_engine_args
    assert "aic_nextn_accepted" not in deployment.agg_engine_args


def test_agg_backend_deployment_preserves_engine_payload():
    deployment = _agg_deployment()
    engine = deployment.agg_engine_args

    assert deployment.deployment_mode == "agg"
    assert deployment.backend == "trtllm"
    assert deployment.backend_version == BACKEND_VERSION
    assert deployment.num_workers == 2
    assert deployment.num_prefill_workers == 0
    assert deployment.num_decode_workers == 0
    assert deployment.prefill_engine_args is None
    assert deployment.decode_engine_args is None
    assert deployment.parallel_config == {
        "tp": 4,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp": 1,
        "moe_ep": 4,
        "strategy": "tep",
        "replicas": 2,
    }
    assert engine == {
        "worker_type": "aggregated",
        "engine_type": "trtllm",
        "aic_backend": "trtllm",
        "aic_backend_version": BACKEND_VERSION,
        "aic_system": "example_sku",
        "aic_model_path": "example/model",
        "aic_tp_size": 4,
        "aic_attention_dp_size": 1,
        "aic_moe_tp_size": 1,
        "aic_moe_ep_size": 4,
        "max_num_batched_tokens": 16384,
        "max_num_seqs": 512,
        "block_size": 64,
        "free_gpu_memory_fraction": 0.9,
        "enable_prefix_caching": True,
    }


def test_disagg_backend_deployment_preserves_both_roles():
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(ParallelShape(tp=8, dp=1, moe_tp=1, moe_ep=8), 1),
        decode=ReplicaParallelConfig(ParallelShape(tp=1, dp=8, moe_tp=1, moe_ep=8), 2),
    )
    selection = _agg_selection(
        deployment_mode="disagg",
        backend="sglang",
        prefill_max_num_batched_tokens=32768,
        prefill_max_num_seqs=4,
        decode_max_num_batched_tokens=8192,
        decode_max_num_seqs=1024,
    )
    sample = unroll_sample(search_space=_space(), selection=selection, parallel_config=parallel)

    deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)

    assert deployment.deployment_mode == "disagg"
    assert deployment.backend == "sglang"
    assert deployment.num_workers == 0
    assert deployment.num_prefill_workers == 1
    assert deployment.num_decode_workers == 2
    assert deployment.agg_engine_args is None
    assert deployment.prefill_engine_args["worker_type"] == "prefill"
    assert deployment.prefill_engine_args["aic_tp_size"] == 8
    assert deployment.prefill_engine_args["engine_type"] == "sglang"
    assert deployment.decode_engine_args["worker_type"] == "decode"
    assert deployment.decode_engine_args["aic_attention_dp_size"] == 8
    assert deployment.decode_engine_args["engine_type"] == "sglang"


@pytest.mark.parametrize(
    ("backend", "enabled", "prefix_caching", "nextn", "expected"),
    [
        ("sglang", False, False, 0, None),
        ("sglang", False, True, 0, None),
        ("sglang", True, True, 0, {"disaggregation_decode_enable_radix_cache": True}),
        ("sglang", True, False, 0, "decode_enable_prefix_caching=true"),
        ("sglang", True, True, 2, "incompatible with speculative decoding"),
        ("vllm", True, False, 0, None),
        ("vllm", True, False, 2, None),
    ],
)
def test_disagg_deployment_lowers_only_the_sglang_decode_radix_cache(backend, enabled, prefix_caching, nextn, expected):
    shape = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(shape, 1),
        decode=ReplicaParallelConfig(shape, 1),
    )
    selection = _agg_selection(
        deployment_mode="disagg",
        backend=backend,
        prefill_max_num_batched_tokens=8192,
        prefill_max_num_seqs=4,
        decode_max_num_batched_tokens=8192,
        decode_max_num_seqs=256,
    )
    sample = unroll_sample(
        search_space=_space(
            backend=["vllm", "sglang"],
            decode_enable_prefix_caching=True,
        ),
        selection=selection,
        parallel_config=parallel,
    )
    # Direct sample consumers still need validation when bypassing SearchSpace.
    sample.update(
        decode_radix_cache=enabled,
        decode_enable_prefix_caching=prefix_caching,
        aic_nextn=nextn,
        nextn_accepted=1.0 if nextn else None,
    )

    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            build_backend_deployment(sample, backend_version=BACKEND_VERSION)
        return

    deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)

    assert deployment.decode_engine_args.get("sglang") == expected
    assert deployment.decode_engine_args["enable_prefix_caching"] is prefix_caching
    assert "sglang" not in deployment.prefill_engine_args

    if backend == "sglang":
        # A prefill budget off the scheduler's default is its chunk, in whole pages.
        sample["prefill_max_num_batched_tokens"] = 2049
        sample["prefill_block_size"] = 16
        deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)
        assert deployment.prefill_engine_args["sglang"] == {"chunked_prefill_size": 2048}
        assert deployment.decode_engine_args.get("sglang") == expected


def test_disagg_backend_deployment_uses_role_hardware():
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1), 1),
        decode=ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), 2),
    )
    selection = _agg_selection(
        deployment_mode="disagg",
        backend="vllm",
        prefill_max_num_batched_tokens=8192,
        prefill_max_num_seqs=4,
        decode_max_num_batched_tokens=8192,
        decode_max_num_seqs=256,
    )
    sample = unroll_sample(
        search_space=_space(
            prefill_hardware_sku="h200_sxm",
            decode_hardware_sku="gb200",
        ),
        selection=selection,
        parallel_config=parallel,
    )

    deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)

    assert deployment.prefill_engine_args["aic_system"] == "h200_sxm"
    assert deployment.decode_engine_args["aic_system"] == "gb200"
    assert deployment.performance_model_metadata["prefill"]["config"]["system"] == "h200_sxm"
    assert deployment.performance_model_metadata["decode"]["config"]["system"] == "gb200"
    assert deployment.parallel_config["prefill_hardware_sku"] == "h200_sxm"
    assert deployment.parallel_config["decode_hardware_sku"] == "gb200"


def test_dense_shape_omits_moe_sizes():
    dense = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    engine = _agg_deployment(
        space=_space(model_name="example/dense"),
        parallel_config=dense,
    ).agg_engine_args

    assert engine["aic_tp_size"] == 2
    assert "aic_moe_tp_size" not in engine
    assert "aic_moe_ep_size" not in engine


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
def test_engine_type_tracks_swept_backend(backend):
    engine = _agg_deployment(selection=_agg_selection(backend=backend)).agg_engine_args

    assert engine["engine_type"] == backend
    assert engine["aic_backend"] == backend


@pytest.mark.parametrize(
    ("backend", "memory_field"),
    [
        ("vllm", "gpu_memory_utilization"),
        ("sglang", "mem_fraction_static"),
        ("trtllm", "free_gpu_memory_fraction"),
    ],
)
def test_memory_fraction_uses_the_backend_native_field(backend, memory_field):
    engine = _agg_deployment(selection=_agg_selection(backend=backend)).agg_engine_args

    assert engine[memory_field] == 0.9
    assert (
        len(
            {
                "gpu_memory_utilization",
                "mem_fraction_static",
                "free_gpu_memory_fraction",
            }
            & engine.keys()
        )
        == 1
    )


def test_optional_backend_runtime_values_are_forwarded():
    engine = _agg_deployment(space=_space(startup_time=45.0, aic_nextn=2, nextn_accepted=1.5)).agg_engine_args

    assert engine["startup_time"] == 45.0
    assert engine["aic_nextn"] == 2
    assert engine["aic_nextn_accepted"] == 1.5


def test_fixed_host_offload_descriptor_lowers_into_aggregated_engine_args():
    host_offload = {
        "num_host_blocks": 4096,
        "d2h_bandwidth_gbps": 7.0,
        "h2d_bandwidth_gbps": 38.0,
    }
    dense = ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1), replicas=1)

    engine = _agg_deployment(
        space=_space(
            agg_kv_bytes_per_token=131_072,
            agg_native_host_offload=host_offload,
        ),
        selection=_agg_selection(backend="vllm"),
        parallel_config=dense,
    ).agg_engine_args

    assert engine["kv_cache_bytes_per_token"] == 131_072
    assert engine["native_host_offload"] == host_offload


@pytest.mark.parametrize("attention", ["flashmla", "trtllm_mla", "unknown", None])
def test_afd_prefill_transfer_keeps_authored_attention_layout(monkeypatch, attention):
    class GeometryReached(Exception):
        pass

    def estimate(model, **shape):
        assert model == "moonshotai/Kimi-K3.1-Pro"
        assert shape["attention_backend"] == (None if attention == "unknown" else attention)
        assert shape["kvcache_quant_mode"] == "fp8"
        assert shape["tp_size"] == 2
        raise GeometryReached

    monkeypatch.setattr(deploy_module, "estimate_kv_bytes_per_token", estimate)
    sample = {
        "deployment_mode": "disagg",
        "model_name": "moonshotai/Kimi-K3.1-Pro",
        "backend": "sglang",
        "hardware_sku": "gb300",
        "afd_roles": {"prefill": {"a_tp_size": 2}},
        "kv_transfer_bytes_per_token": "auto",
        "attention_backend": attention,
        "kvcache_quant_mode": "fp8",
    }
    with pytest.raises(GeometryReached):
        deploy_module._build_afd_roles_deployment(sample, BACKEND_VERSION, {}, None)


def test_disagg_auto_transfer_geometry_uses_prefill_source_shape(monkeypatch):
    def estimate(_model, *, backend, **shape):
        assert backend == "sglang" and shape["backend_version"] == BACKEND_VERSION
        return 10_000 * shape["tp_size"] + shape["pp_size"]

    monkeypatch.setattr(deploy_module, "estimate_kv_bytes_per_token", estimate)
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1), 1),
        decode=ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), 1),
    )
    selection = _agg_selection(
        deployment_mode="disagg",
        backend="vllm",
        prefill_max_num_batched_tokens=8192,
        prefill_max_num_seqs=1,
        decode_max_num_batched_tokens=8192,
        decode_max_num_seqs=256,
    )
    sample = unroll_sample(
        search_space=_space(
            kv_transfer_bytes_per_token="auto",
            kv_transfer_bandwidth=400.0,
        ),
        selection=selection,
        parallel_config=parallel,
    )

    sample["backend"] = "sglang"
    deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)

    assert deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 20_001
    assert deployment.decode_engine_args["kv_transfer_bytes_per_token"] == 20_001


@pytest.mark.parametrize("feature", ["transfer", "afd_decode_transfer", "host_offload"])
@pytest.mark.parametrize("unknown_system", [False, True])
def test_auto_geometry_uses_resolved_source_identity(feature, monkeypatch, unknown_system):
    from aisim.sweeper.replay import ForwardPassEstimatorSpec

    host_offload = {
        "num_host_blocks": 4096,
        "d2h_bandwidth_gbps": 7.0,
        "h2d_bandwidth_gbps": 38.0,
    }
    settings = (
        {"kv_transfer_bytes_per_token": "auto", "kv_transfer_bandwidth": 400.0}
        if feature != "host_offload"
        else {
            "prefill_native_host_offload": host_offload,
            "decode_native_host_offload": host_offload,
            "prefill_kv_bytes_per_token": "auto",
            "decode_kv_bytes_per_token": "auto",
        }
    )
    prefill = ReplicaParallelConfig(ParallelShape(tp=8, dp=2, moe_tp=2, moe_ep=16), 1)
    decode = ReplicaParallelConfig(ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), 1)
    sample = unroll_sample(
        search_space=_space(**settings),
        selection=_agg_selection(
            deployment_mode="disagg",
            backend="sglang",
            prefill_max_num_batched_tokens=8192,
            prefill_max_num_seqs=1,
            decode_max_num_batched_tokens=8192,
            decode_max_num_seqs=256,
        ),
        parallel_config=DisaggParallelConfig(prefill=prefill, decode=decode),
    )
    if feature == "afd_decode_transfer":
        sample["afd_roles"] = {
            "decode": {
                "n_a_nodes": 1,
                "n_f_nodes": 1,
                "gpus_per_node": 1,
                "a_tp_size": 1,
                "batch_size_per_a_replica": 3,
                "is_moe": True,
                "num_experts": 8,
            }
        }
    sample.update(prefill_cp=2, prefill_dcp=2, decode_dcp=4)
    # The canonical estimator may resolve defaults absent from the sample.
    # Each role owns its cache layout; transfer always prices the source role.
    configs = {
        "prefill": {
            "model": "example/model",
            "system": "h200_sxm",
            "backend": "sglang",
            "backend_version": "0.5.14",
            "tp": 8,
            "pp": 1,
            "attention_dp": 2,
            "moe_tp_size": 2,
            "moe_ep_size": 16,
            "cp_size": 2,
            "dcp": 2,
            "attention_backend": "flashmla",
            "kvcache_quant_mode": "fp8",
        },
        "decode": {
            "model": "example/model",
            "system": "gb200",
            "backend": "sglang",
            "backend_version": "0.5.14",
            "tp": 4,
            "pp": 1,
            "attention_dp": 1,
            "moe_tp_size": 1,
            "moe_ep_size": 4,
            "cp_size": None,
            "dcp": 4,
            "attention_backend": "trtllm_mla",
            "kvcache_quant_mode": "bfloat16",
        },
    }
    if unknown_system:
        for config in configs.values():
            config["system"] = "unknown"
    calls = []

    def estimate(model, **identity):
        calls.append((model, identity))
        return 100 if identity["worker_type"] == "prefill" else 200

    monkeypatch.setattr(deploy_module, "estimate_kv_bytes_per_token", estimate)
    deployment = build_backend_deployment(
        sample,
        backend_version="0.5.14",
        forward_pass_estimators={role: ForwardPassEstimatorSpec(config=config) for role, config in configs.items()},
    )

    field = "kv_transfer_bytes_per_token" if feature != "host_offload" else "kv_cache_bytes_per_token"
    assert deployment.prefill_engine_args[field] == 100
    assert deployment.decode_engine_args[field] == (100 if feature != "host_offload" else 200)
    expected_roles = {
        "transfer": ["prefill", "prefill"],
        "afd_decode_transfer": ["prefill"],  # The AFD decoder reuses the resolved prefill payload.
        "host_offload": ["prefill", "decode"],
    }
    assert [identity["worker_type"] for _, identity in calls] == expected_roles[feature]
    for model, identity in calls:
        expected = configs[identity["worker_type"]]
        assert model == expected["model"]
        assert identity == {
            "tp_size": expected["tp"],
            "pp_size": expected["pp"],
            "moe_tp_size": expected["moe_tp_size"],
            "moe_ep_size": expected["moe_ep_size"],
            "attention_dp_size": expected["attention_dp"],
            "cp_size": expected["cp_size"] or 1,
            "dcp_size": expected["dcp"],
            "worker_type": identity["worker_type"],
            "system": sample["hardware_sku"] if unknown_system else expected["system"],
            "backend": expected["backend"],
            "backend_version": expected["backend_version"],
            "attention_backend": expected["attention_backend"],
            "kvcache_quant_mode": expected["kvcache_quant_mode"],
            "systems_paths": None,
        }


def _role_geometry_profile(roles):
    return {
        "schema_version": 1,
        "model": "example/role-geometry",
        "model_revision": "synthetic-v1",
        "architecture": "SyntheticDecoder",
        "context_length": 4096,
        "num_experts": 0,
        "provenance": "Synthetic role geometry; not measured.",
        "deployments": [
            {
                "system": "h200_sxm",
                "backend": "vllm",
                "backend_version": "0.25.1",
                "tp": 1,
                "dp": 1,
                "moe_tp": 1,
                "moe_ep": 1,
                "gemm_quant_mode": "bfloat16",
                "moe_quant_mode": "bfloat16",
                "fmha_quant_mode": "bfloat16",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "bfloat16",
                **({"worker_type": role} if role is not None else {}),
                "resources": {
                    "weights_bytes": 1024,
                    "activations_bytes": 128,
                    "runtime_overhead_bytes": 128,
                    "comm_overhead_bytes": 0,
                    "kv_bytes_per_token": {
                        None: 512,
                        "prefill": 512,
                        "decode": 1024,
                        "aggregated": 2048,
                    }[role],
                    "cache_layout": "linear",
                    "max_num_tokens": 8192,
                    "max_batch_size": 256,
                    "provenance": "Synthetic role geometry; not measured.",
                },
            }
            for role in roles
        ],
    }


@pytest.mark.parametrize("mismatch", ["grouped", "attention_backend", "dcp"])
def test_scalar_geometry_rejects_incompatible_profile_layout(mismatch):
    from aisim.capacity import estimate_kv_bytes_per_token

    profile = _role_geometry_profile(("aggregated",))
    overrides = {}
    if mismatch == "grouped":
        resources = profile["deployments"][0]["resources"]
        resources.pop("kv_bytes_per_token")
        resources.update(
            cache_layout="grouped",
            cache_groups=[
                {
                    "name": "attention",
                    "kind": "attention",
                    "num_layers": 2,
                    "block_size_tokens": 16,
                    "page_size_bytes": 8192,
                }
            ],
        )
        error = "no scalar bytes per token"
    elif mismatch == "attention_backend":
        profile["deployments"][0]["attention_backend"] = "flashmla"
        overrides["attention_backend"] = "trtllm_mla"
        error = "attention_backend"
    else:
        overrides["dcp_size"] = 2
        error = "decode context parallelism"
    with pytest.raises(ValueError, match=error):
        estimate_kv_bytes_per_token(
            profile["model"],
            tp_size=1,
            pp_size=1,
            fpm_profile=profile,
            system="h200_sxm",
            backend="vllm",
            backend_version="0.25.1",
            **overrides,
        )


@pytest.mark.parametrize("roles", [(None,), ("prefill", "decode"), ("prefill", "decode", "aggregated")])
@pytest.mark.parametrize("feature", ["transfer", "host_offload"])
def test_disagg_auto_geometry_selects_matching_profile_role(roles, feature):
    profile = _role_geometry_profile(roles)
    host_offload = {
        "num_host_blocks": 4096,
        "d2h_bandwidth_gbps": 7.0,
        "h2d_bandwidth_gbps": 38.0,
    }
    settings = (
        {"kv_transfer_bytes_per_token": "auto", "kv_transfer_bandwidth": 400.0}
        if feature == "transfer"
        else {
            "prefill_native_host_offload": host_offload,
            "decode_native_host_offload": host_offload,
            "prefill_kv_bytes_per_token": "auto",
            "decode_kv_bytes_per_token": "auto",
        }
    )
    parallel = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), 1)
    sample = unroll_sample(
        search_space=_space(
            model_name=profile["model"],
            hardware_sku="h200_sxm",
            fpm_profile=profile,
            **settings,
        ),
        selection=_agg_selection(
            deployment_mode="disagg",
            backend="vllm",
            prefill_max_num_batched_tokens=8192,
            prefill_max_num_seqs=1,
            decode_max_num_batched_tokens=8192,
            decode_max_num_seqs=256,
        ),
        parallel_config=DisaggParallelConfig(prefill=parallel, decode=parallel),
    )

    deployment = build_backend_deployment(sample, backend_version="0.25.1")

    field = "kv_transfer_bytes_per_token" if feature == "transfer" else "kv_cache_bytes_per_token"
    assert deployment.prefill_engine_args[field] == 512
    assert deployment.decode_engine_args[field] == (512 if feature == "transfer" or roles == (None,) else 1024)


@pytest.mark.parametrize("roles,expected", [((None,), 512), (("prefill", "decode", "aggregated"), 2048)])
def test_agg_auto_host_offload_geometry_selects_aggregated_profile_role(roles, expected):
    profile = _role_geometry_profile(roles)
    sample = unroll_sample(
        search_space=_space(
            model_name=profile["model"],
            hardware_sku="h200_sxm",
            fpm_profile=profile,
            agg_native_host_offload={
                "num_host_blocks": 4096,
                "d2h_bandwidth_gbps": 7.0,
                "h2d_bandwidth_gbps": 38.0,
            },
            agg_kv_bytes_per_token="auto",
        ),
        selection=_agg_selection(backend="vllm"),
        parallel_config=ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), 1),
    )

    deployment = build_backend_deployment(sample, backend_version="0.25.1")

    assert deployment.agg_engine_args["worker_type"] == "aggregated"
    assert deployment.agg_engine_args["kv_cache_bytes_per_token"] == expected


def test_serialized_search_space_transfer_geometry_enables_pd_transfer():
    legacy = _space(
        kv_transfer_bytes_per_token=333,
        kv_transfer_bandwidth=400.0,
    ).model_dump(mode="json")
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1), 1),
        decode=ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), 1),
    )
    sample = unroll_sample(
        search_space=SearchSpace.model_validate(legacy),
        selection=_agg_selection(
            deployment_mode="disagg",
            backend="vllm",
            prefill_max_num_batched_tokens=8192,
            prefill_max_num_seqs=1,
            decode_max_num_batched_tokens=8192,
            decode_max_num_seqs=256,
        ),
        parallel_config=parallel,
    )

    deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)

    assert deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 333
    assert deployment.decode_engine_args["kv_transfer_bytes_per_token"] == 333
    assert deployment.prefill_engine_args["kv_transfer_bandwidth"] == 400.0
    assert deployment.decode_engine_args["kv_transfer_bandwidth"] == 400.0


def test_backend_deployment_contains_no_dynamo_policy_fields():
    deployment = _agg_deployment()

    assert not hasattr(deployment, "planner_config")
    assert not hasattr(deployment, "router_config")
    assert not hasattr(deployment, "is_static")


def test_fixed_timing_preserves_aic_identity_for_stack_adapters(monkeypatch):
    monkeypatch.setattr(
        deploy_module,
        "materialize_aic_num_gpu_blocks",
        lambda payload, **kwargs: {**payload, "num_gpu_blocks": 321},
    )
    deployment = _agg_deployment(
        selection=_agg_selection(
            agg_timing_model={
                "type": "fixed",
                "prefill_ms": 1.0,
                "decode_ms": 1.0,
            }
        )
    )
    engine = deployment.agg_engine_args

    assert engine["timing_model"]["type"] == "fixed"
    assert engine["num_gpu_blocks"] == 321
    assert "aic_backend_version" not in engine
    assert "aic_system" not in engine
    assert "aic_model_path" not in engine
    assert deployment.performance_model_metadata == {
        "aggregated": {
            "provider": "aic",
            "config": {
                "backend": "trtllm",
                "backend_version": BACKEND_VERSION,
                "system": "example_sku",
                "model_path": "example/model",
                "tp_size": 4,
                "attention_dp_size": 1,
                "moe_tp_size": 1,
                "moe_ep_size": 4,
                "nextn": None,
                "forward_model": "op_level",
            },
        }
    }


def test_fpm_forward_model_lowers_onto_the_engine_payload():
    deployment = _agg_deployment(space=_space(agg_forward_model="fpm"))
    engine = deployment.agg_engine_args

    assert engine["aic_forward_model"] == "fpm"
    assert "timing_model" not in engine
    assert deployment.performance_model_metadata["aggregated"]["config"]["forward_model"] == "fpm"


def test_op_level_forward_model_adds_no_engine_field():
    deployment = _agg_deployment()

    assert "aic_forward_model" not in deployment.agg_engine_args
    assert deployment.performance_model_metadata["aggregated"]["config"]["forward_model"] == "op_level"


def test_disagg_forward_model_is_lowered_per_role():
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(ParallelShape(tp=8, dp=1, moe_tp=1, moe_ep=8), 1),
        decode=ReplicaParallelConfig(ParallelShape(tp=1, dp=8, moe_tp=1, moe_ep=8), 2),
    )
    selection = _agg_selection(
        deployment_mode="disagg",
        backend="vllm",
        prefill_max_num_batched_tokens=32768,
        prefill_max_num_seqs=4,
        decode_max_num_batched_tokens=8192,
        decode_max_num_seqs=1024,
    )
    sample = unroll_sample(
        search_space=_space(decode_forward_model="fpm"),
        selection=selection,
        parallel_config=parallel,
    )

    deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)

    assert "aic_forward_model" not in deployment.prefill_engine_args
    assert deployment.decode_engine_args["aic_forward_model"] == "fpm"
    assert deployment.performance_model_metadata["prefill"]["config"]["forward_model"] == "op_level"
    assert deployment.performance_model_metadata["decode"]["config"]["forward_model"] == "fpm"


def test_fixed_timing_drops_the_forward_model_field(monkeypatch):
    monkeypatch.setattr(
        deploy_module,
        "materialize_aic_num_gpu_blocks",
        lambda payload, **kwargs: {**payload, "num_gpu_blocks": 321},
    )
    deployment = _agg_deployment(
        space=_space(agg_forward_model="fpm"),
        selection=_agg_selection(agg_timing_model={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}),
    )

    assert "aic_forward_model" not in deployment.agg_engine_args
    assert deployment.agg_engine_args["timing_model"]["type"] == "fixed"
    assert deployment.performance_model_metadata["aggregated"]["config"]["forward_model"] == "op_level"


@pytest.mark.parametrize("dcp", [1, 2, 4])
def test_non_kimi_host_offload_auto_kv_respects_dcp_stripes(tmp_path, dcp):
    import json

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 1024,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "num_hidden_layers": 4,
                "intermediate_size": 2048,
                "vocab_size": 1000,
                "max_position_embeddings": 4096,
                "torch_dtype": "bfloat16",
            }
        )
    )
    sample = unroll_sample(
        search_space=_space(model_name=str(tmp_path), agg_native_host_offload={"num_host_blocks": 10}),
        selection=_agg_selection(backend="vllm"),
        parallel_config=ReplicaParallelConfig(ParallelShape(tp=8, dp=1, moe_tp=8, moe_ep=1), replicas=1),
    )
    sample["dcp"] = dcp
    deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)
    # TP8 replicates each of two KV heads on four ranks. A single rank
    # has K/V * 1 head * 128 dimensions * 4 layers * BF16 / DCP.
    assert deployment.agg_engine_args["kv_cache_bytes_per_token"] == 2048 // dcp


def test_auto_dcp_cannot_shard_distinct_kv_heads(tmp_path):
    import json

    from aisim.capacity import estimate_kv_bytes_per_token

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 1024,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "num_hidden_layers": 4,
                "intermediate_size": 2048,
                "vocab_size": 1000,
                "max_position_embeddings": 4096,
                "torch_dtype": "bfloat16",
            }
        )
    )
    with pytest.raises(ValueError, match="not exceed KV-head replication=1"):
        estimate_kv_bytes_per_token(str(tmp_path), tp_size=8, pp_size=1, dcp_size=2)


@pytest.mark.parametrize("mapped", ["0.32.0", "0.30.0"])
def test_standalone_learned_geometry_validates_alias_against_deployment(tmp_path, monkeypatch, mapped):
    from aisim.sweeper.replay import ForwardPassEstimatorSpec
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    (tmp_path / "h200_sxm.yaml").write_text((PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml").read_text())
    (tmp_path / "query_versions.yaml").write_text(f"defaults: {{vllm: {{current: '{mapped}'}}}}\n")
    sample = unroll_sample(
        search_space=_space(
            hardware_sku="h200_sxm", agg_native_host_offload={"num_host_blocks": 10}, agg_kv_bytes_per_token="auto"
        ),
        selection=_agg_selection(backend="vllm"),
        parallel_config=AGG_MOE,
    )
    identity = {
        "model": "example/model",
        "system": "h200_sxm",
        "backend": "vllm",
        "backend_version": "current",
        "worker_type": "aggregated",
        "estimation_mode": "fpm_learned",
        "systems_paths": [str(tmp_path)],
        "tp": 4,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp_size": 1,
        "moe_ep_size": 4,
    }
    versions = []

    def estimate(*args, **kwargs):
        versions.append(kwargs["backend_version"])
        return 100

    monkeypatch.setattr(deploy_module, "estimate_kv_bytes_per_token", estimate)
    kwargs = {
        "backend_version": "0.32.0",
        "forward_pass_estimators": {"agg": ForwardPassEstimatorSpec(config=identity)},
    }
    if mapped != "0.32.0":
        with pytest.raises(ValueError, match="conflicts with deployment"):
            build_backend_deployment(sample, **kwargs)
        assert not versions
    else:
        deployment = build_backend_deployment(sample, **kwargs)
        assert versions == ["0.32.0"]
        assert deployment.agg_engine_args["timing_model"]["config"]["backend_version"] == "current"
        assert deployment.backend_version == "0.32.0"


@pytest.mark.parametrize("unused_bytes", ["auto", 128])
def test_fixed_capacity_estimator_needs_no_unused_geometry_policy(tmp_path, unused_bytes):
    from aisim.sweeper.replay import ForwardPassEstimatorSpec

    (tmp_path / "query_versions.yaml").write_text("overrides: {a100_sxm: {sglang: {current: '0.5.23'}}}\n")
    sample = unroll_sample(
        search_space=_space(hardware_sku="a100_sxm", agg_kv_bytes_per_token=unused_bytes),
        selection=_agg_selection(backend="sglang"),
        parallel_config=AGG_MOE,
    )
    sample["agg_num_gpu_blocks"] = 1024
    identity = {
        "model": "example/model",
        "system": "a100_sxm",
        "backend": "sglang",
        "backend_version": "previous",
        "worker_type": "aggregated",
        "estimation_mode": "fpm_learned",
        "systems_paths": [str(tmp_path)],
        "tp": 4,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp_size": 1,
        "moe_ep_size": 4,
    }
    deployment = build_backend_deployment(
        sample, backend_version="previous", forward_pass_estimators={"agg": ForwardPassEstimatorSpec(config=identity)}
    )
    assert deployment.agg_engine_args["num_gpu_blocks"] == 1024
    assert deployment.agg_engine_args["timing_model"]["config"]["backend_version"] == "previous"


@pytest.mark.parametrize("authored", [None, "unknown", "current", BACKEND_VERSION])
def test_external_timing_defaults_only_an_absent_version(monkeypatch, authored):
    from copy import deepcopy

    from aisim.sweeper import forward_pass_estimator

    config = {
        "model": "example/model",
        "system": "example_sku",
        "backend": "trtllm",
        **({"backend_version": authored} if authored is not None else {}),
    }
    sample = unroll_sample(
        search_space=_space(agg_timing_model={"type": "external", "provider": "aic", "config": config}),
        selection=_agg_selection(),
        parallel_config=AGG_MOE,
    )
    original = deepcopy(sample)
    seen = []

    def resolve(policy, role):
        seen.append(policy["backend_version"])
        if policy["backend_version"] == "current":
            policy["backend_version"] = BACKEND_VERSION

    def capacity(payload, **kwargs):
        assert kwargs["deployment_backend_version"] == BACKEND_VERSION
        return {**payload, "num_gpu_blocks": 123}

    monkeypatch.setattr(forward_pass_estimator, "resolve_estimator_policy_alias", resolve)
    monkeypatch.setattr(deploy_module, "materialize_aic_num_gpu_blocks", capacity)
    deployment = build_backend_deployment(sample, backend_version=BACKEND_VERSION)
    assert seen[0] == (authored if authored is not None else BACKEND_VERSION)
    assert deployment.agg_engine_args["num_gpu_blocks"] == 123
    assert deployment.agg_engine_args["timing_model"]["config"] == config
    assert sample == original
