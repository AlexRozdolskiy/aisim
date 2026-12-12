# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A multinode worker's DGD GPU limit is per Pod, not the worker's total.

Dynamo runs one Pod per node for a worker with ``multinode.nodeCount`` and
gives each Pod the service's GPU limit, so a TP16 worker on 8-GPU nodes is
``nodeCount: 2`` with ``gpu: "8"`` (as in Dynamo's 16-GPU recipes). Emitting
the total (``gpu: "16"``) asks every Pod for 16 GPUs on an 8-GPU node.
"""

from __future__ import annotations

import copy

import pytest
import yaml

from aisim.generator.api import generate_backend_artifacts
from aisim.generator.builders.dgd_model import DGDService
from aisim.generator.builders.fpm_builder import _resolve_topology

_VERSIONS = {"vllm": "0.20.1", "sglang": "0.5.11", "trtllm": "1.3.0rc23"}


def _params(total_gpus: int, gpus_per_node: int = 8) -> dict:
    return {
        "ServiceConfig": {
            "model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_name": "Qwen3-32B-FP8",
            "include_frontend": True,
        },
        "K8sConfig": {"name_prefix": "test", "k8s_namespace": "default"},
        "DynConfig": {"mode": "agg"},
        "WorkerConfig": {
            "agg_workers": 1,
            "agg_gpus_per_worker": total_gpus,
            "prefill_workers": 0,
            "decode_workers": 0,
        },
        "NodeConfig": {"num_gpus_per_node": gpus_per_node},
        "SlaConfig": {"isl": 1024, "osl": 256},
        "ModelConfig": {"is_moe": False, "prefix": 0, "nextn": 0},
        "BenchConfig": {},
        "params": {
            "agg": {
                "tensor_parallel_size": total_gpus,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "gpus_per_worker": total_gpus,
                "max_batch_size": 64,
                "max_num_tokens": 4096,
                "max_seq_len": 4096,
            }
        },
    }


def _k8s_deploy(backend: str, params: dict) -> str:
    artifacts = generate_backend_artifacts(
        copy.deepcopy(params), backend, backend_version=_VERSIONS[backend], deployment_target="dynamo-j2"
    )
    return artifacts["k8s_deploy.yaml"]


def _worker(backend: str, params: dict) -> dict:
    dgd = next(
        doc
        for doc in yaml.safe_load_all(_k8s_deploy(backend, params))
        if isinstance(doc, dict) and doc.get("kind") == "DynamoGraphDeployment"
    )
    return next(svc for svc in dgd["spec"]["services"].values() if svc.get("componentType") == "worker")


@pytest.mark.parametrize("backend", sorted(_VERSIONS))
def test_multinode_worker_gpu_limit_is_per_node(backend):
    worker = _worker(backend, _params(total_gpus=16))

    assert worker["multinode"] == {"nodeCount": 2}
    assert worker["resources"]["limits"]["gpu"] == "8"


@pytest.mark.parametrize("backend", sorted(_VERSIONS))
def test_single_node_worker_keeps_its_gpu_limit(backend):
    worker = _worker(backend, _params(total_gpus=4))

    assert "multinode" not in worker
    assert worker["resources"]["limits"]["gpu"] == "4"


def test_multinode_worker_splits_unevenly_sized_nodes_evenly():
    # 12 GPUs on 8-GPU nodes: two Pods of 6, not two Pods of 12.
    worker = _worker("vllm", _params(total_gpus=12))

    assert worker["multinode"] == {"nodeCount": 2}
    assert worker["resources"]["limits"]["gpu"] == "6"


def test_multinode_worker_that_does_not_split_over_its_nodes_emits_no_dgd(caplog):
    # 9 GPUs on 8-GPU nodes cannot be two equal Pods; emit no DGD rather than
    # one that cannot schedule.
    artifacts = generate_backend_artifacts(
        _params(total_gpus=9), "vllm", backend_version=_VERSIONS["vllm"], deployment_target="dynamo-j2"
    )

    assert "k8s_deploy.yaml" not in artifacts
    assert "9 worker GPUs do not split evenly over 2 nodes of 8 GPUs" in caplog.text


@pytest.mark.parametrize("backend", sorted(_VERSIONS))
def test_multinode_worker_efa_resource_is_per_node(backend):
    # The EFA request follows the per-Pod GPU count, not the worker total.
    params = _params(total_gpus=16)
    params["K8sConfig"]["transport"] = "efa"
    params["NodeConfig"]["system_name"] = "b200_sxm"
    worker = _worker(backend, params)

    assert worker["multinode"] == {"nodeCount": 2}
    assert worker["resources"]["limits"]["gpu"] == "8"
    assert worker["resources"]["limits"]["custom"] == {"vpc.amazonaws.com/efa": "8"}


def test_fpm_topology_reads_the_dgd_gpu_limit_per_node():
    worker = DGDService(resources={"limits": {"gpu": "8"}}, multinode={"nodeCount": 2})
    context = {"NodeConfig": {"num_gpus_per_node": 8}}

    topology = _resolve_topology(context, worker, ["--tensor-parallel-size", "16"])

    assert topology["node_count"] == 2
    assert topology["gpus_per_node"] == 8
    assert topology["total_gpus"] == 16


def test_fpm_topology_rejects_a_per_node_limit_above_the_node_size():
    # A total-style limit (16 on 8-GPU nodes) is now read as 16 per node.
    worker = DGDService(resources={"limits": {"gpu": "16"}}, multinode={"nodeCount": 2})
    context = {"NodeConfig": {"num_gpus_per_node": 8}}

    with pytest.raises(ValueError, match="per-node GPU count exceeds"):
        _resolve_topology(context, worker, ["--tensor-parallel-size", "32"])
