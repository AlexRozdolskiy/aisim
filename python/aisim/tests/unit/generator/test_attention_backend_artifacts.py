# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rendering of a worker's ``attention_backend`` parameter into backend launch flags."""

from __future__ import annotations

import shlex

import pytest

from aisim.generator.api import generate_backend_artifacts

pytestmark = pytest.mark.unit


def _worker(attention_backend: str | None, *, max_batch_size: int = 64) -> dict:
    worker = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "moe_tensor_parallel_size": 1,
        "moe_expert_parallel_size": 1,
        "max_batch_size": max_batch_size,
        "gpus_per_worker": 1,
    }
    if attention_backend is not None:
        worker["attention_backend"] = attention_backend
    return worker


def _params(mode: str, **workers: dict) -> dict:
    """Generator parameters for single-GPU workers of a dense model."""
    return {
        "ServiceConfig": {
            "model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_name": "Qwen/Qwen3-32B-FP8",
            "include_frontend": True,
        },
        "K8sConfig": {"name_prefix": "test", "k8s_namespace": "default"},
        "DynConfig": {"mode": mode},
        "WorkerConfig": {
            **{f"{role}_workers": 1 for role in workers},
            **{f"{role}_gpus_per_worker": 1 for role in workers},
        },
        "NodeConfig": {"num_gpus_per_node": 4},
        "SlaConfig": {"isl": 1024, "osl": 256},
        "ModelConfig": {"is_moe": False, "prefix": 0, "nextn": 0},
        "BenchConfig": {},
        "params": dict(workers),
    }


def _flag_value(cli_args: str, flag: str) -> str:
    tokens = shlex.split(cli_args)
    assert tokens.count(flag) == 1
    return tokens[tokens.index(flag) + 1]


def test_sglang_artifact_renders_worker_attention_backend():
    artifacts = generate_backend_artifacts(
        _params("agg", agg=_worker("fa3")),
        "sglang",
        backend_version="0.5.14",
        deployment_target="dynamo-j2",
    )

    assert _flag_value(artifacts["cli_args_agg"], "--attention-backend") == "fa3"


def test_unset_attention_backend_is_omitted():
    artifacts = generate_backend_artifacts(
        _params("agg", agg=_worker(None)),
        "sglang",
        backend_version="0.5.14",
        deployment_target="dynamo-j2",
    )

    assert "--attention-backend" not in shlex.split(artifacts["cli_args_agg"])


def test_disaggregated_roles_render_their_own_attention_backend():
    artifacts = generate_backend_artifacts(
        _params("disagg", prefill=_worker(None, max_batch_size=8), decode=_worker("fa3")),
        "sglang",
        backend_version="0.5.14",
        deployment_target="dynamo-j2",
    )

    assert "--attention-backend" not in shlex.split(artifacts["cli_args_prefill"])
    assert _flag_value(artifacts["cli_args_decode"], "--attention-backend") == "fa3"


@pytest.mark.parametrize(
    ("backend", "backend_version"),
    [("vllm", "0.24.0"), ("trtllm", "1.3.0rc5")],
)
def test_non_sglang_artifact_omits_attention_backend(backend: str, backend_version: str):
    artifacts = generate_backend_artifacts(
        _params("agg", agg=_worker("fa3")),
        backend,
        backend_version=backend_version,
        deployment_target="dynamo-j2",
    )

    assert "--attention-backend" not in shlex.split(artifacts["cli_args_agg"])
