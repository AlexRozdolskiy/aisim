# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention TP x DP workers with MoE EP = TP * DP (TDEP) in guided onboarding."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

import aisim.main as cli
from aisim.support.checkpoint import save_checkpoint
from aisim.support.fpm import fpm_cli_args
from aisim.support.runtime import checkpoint_launch
from aisim.support.schema import FPMDeployment, SupportRequest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore::aisim_core.ais_perf_model.AisPerfModelDeprecationWarning"),
]

_IDENTITY = {
    "model": "example/hybrid-moe",
    "model_revision": "revision-123",
    "model_kind": "moe",
    "framework_version": "0.24.0",
    "gpu": "gb200",
    "interconnect": "nvlink",
}
_SHAPES = [(2, 2), (2, 4), (4, 2), (2, 8), (4, 4), (8, 2)]


def _request(**search) -> SupportRequest:
    return SupportRequest.model_validate({"identity": _IDENTITY, "search": search})


def _init(tmp_path, *flags: str) -> SupportRequest:
    output = tmp_path / "request.yaml"
    options = [f"--{name.replace('_', '-')}={value}" for name, value in _IDENTITY.items()]
    assert cli.main(["onboard", "init", "--output", str(output), *options, *flags]) == 0
    return SupportRequest.from_yaml(output)


@pytest.mark.parametrize(("tp", "dp"), _SHAPES)
def test_init_accepts_tdep_from_three_flags(tmp_path, tp, dp):
    request = _init(
        tmp_path,
        f"--tensor-parallel={tp}",
        f"--attention-data-parallel={dp}",
        f"--moe-expert-parallel={tp * dp}",
        "--context-length=32768",
    )

    assert request.parallelism() == {
        "replicas": 1,
        "tensor": tp,
        "pipeline": 1,
        "attention_data": dp,
        "moe_tensor": 1,
        "moe_expert": tp * dp,
    }
    assert request.parallel_preset == "tdep"
    assert request.worker_gpus == tp * dp
    assert request.search.context_length == 32768


def test_runtime_probe_uses_the_onboarded_tdep_split_without_explicit_moe_tp(tmp_path):
    request = _init(
        tmp_path,
        "--tensor-parallel=4",
        "--attention-data-parallel=2",
        "--moe-expert-parallel=8",
        "--context-length=32768",
    )
    config = tmp_path / "config.json"
    config.write_text('{"architectures": ["ExampleMoeForCausalLM"], "num_experts": 8}')
    checkpoint = tmp_path / "checkpoint.json"
    state, _ = save_checkpoint(
        checkpoint,
        patch={
            "configurations": {
                "tdep": {
                    "draft_request": request.model_dump(mode="json", exclude_none=True),
                    "inputs": {
                        "model_config": str(config),
                        "collection_deployment": {"image": "example/fpm:version"},
                        "precision": {
                            "gemm_quant_mode": "bfloat16",
                            "moe_quant_mode": "bfloat16",
                            "fmha_quant_mode": "bfloat16",
                            "kv_cache_dtype": "bfloat16",
                        },
                    },
                }
            }
        },
        expected_revision=None,
        accept=[],
    )

    _, launch, _ = checkpoint_launch(state, "tdep", checkpoint)

    assert launch["topology"] == {"tp": 4, "pp": 1, "dp": 2, "moe_tp": 1, "moe_ep": 8, "cp": 1}


@pytest.mark.parametrize(("tp", "dp"), _SHAPES)
def test_collector_command_pins_the_reviewed_attention_split(tmp_path, tp, dp):
    request = _request(tensor_parallel=tp, attention_data_parallel=dp, moe_expert_parallel=tp * dp)
    command = fpm_cli_args(request, output_dir=tmp_path, plan_only=True)

    def value(flag):
        return command[command.index(flag) + 1]

    assert value("--fpm-parallel-presets") == "tdep"
    assert value("--fpm-gpu-counts") == str(tp * dp)
    assert value("--fpm-tp-sizes") == str(tp)
    assert value("--fpm-dp-sizes") == str(dp)


def test_existing_presets_keep_their_collector_command(tmp_path):
    for search, preset in (
        ({"tensor_parallel": 1, "attention_data_parallel": 8, "moe_expert_parallel": 8}, "dep"),
        ({"tensor_parallel": 8, "moe_tensor_parallel": 1, "moe_expert_parallel": 8}, "tep"),
        ({"tensor_parallel": 4}, "pure_tp"),
    ):
        request = _request(**search)
        command = fpm_cli_args(request, output_dir=tmp_path, plan_only=True)
        assert command[command.index("--fpm-parallel-presets") + 1] == preset
        assert "--fpm-tp-sizes" not in command and "--fpm-dp-sizes" not in command


@pytest.mark.parametrize(
    "search",
    [
        # Attention DP with MoE TP, and MoE TP combined with EP, stay outside the guided route.
        {"tensor_parallel": 2, "attention_data_parallel": 2},
        {"tensor_parallel": 2, "attention_data_parallel": 2, "moe_tensor_parallel": 2, "moe_expert_parallel": 2},
        {"tensor_parallel": 4, "moe_tensor_parallel": 2, "moe_expert_parallel": 2},
        {"tensor_parallel": 2, "attention_data_parallel": 2, "moe_expert_parallel": 8},
    ],
)
def test_mixed_moe_layouts_remain_rejected(search):
    with pytest.raises(ValidationError, match="TDEP"):
        _request(**search)


def test_dense_models_reject_attention_data_parallel():
    with pytest.raises(ValidationError, match="TDEP"):
        SupportRequest.model_validate(
            {"identity": {**_IDENTITY, "model_kind": "dense"}, "search": {"attention_data_parallel": 2}}
        )


def test_compute_domain_claim_template_reaches_the_generator(tmp_path):
    request = _request(tensor_parallel=8, attention_data_parallel=2, moe_expert_parallel=16)
    command = fpm_cli_args(
        request,
        output_dir=tmp_path,
        plan_only=True,
        deployment=FPMDeployment(
            compute_domain_claim_template="nvl72-channel", nvlink_clique_label="nvidia.com/gpu.clique"
        ),
    )
    assert 'K8sConfig.fpm_compute_domain_claim_template="nvl72-channel"' in command
    assert 'K8sConfig.fpm_nvlink_clique_label="nvidia.com/gpu.clique"' in command
    with pytest.raises(ValidationError, match="Kubernetes options"):
        FPMDeployment(executor="slurm", image="image.sqsh", compute_domain_claim_template="nvl72-channel")
    with pytest.raises(ValidationError, match="Kubernetes options"):
        FPMDeployment(executor="slurm", image="image.sqsh", nvlink_clique_label="nvidia.com/gpu.clique")
    with pytest.raises(ValidationError, match="nvlink_clique_label"):
        FPMDeployment(nvlink_clique_label="bad label")


def test_plan_pins_the_tdep_worker_in_generated_configs(tmp_path):
    request = _init(
        tmp_path,
        "--tensor-parallel=4",
        "--attention-data-parallel=2",
        "--moe-expert-parallel=8",
        "--context-length=32768",
    )
    root = tmp_path / "plan"
    assert cli.main(["onboard", "plan", "--config", str(tmp_path / "request.yaml"), "--output-dir", str(root)]) == 0
    recommend = yaml.safe_load((root / "recommend/pilot.yaml").read_text())
    (preset,) = recommend["engine"]["workers"]["aggregated"]["parallelism"]["preset"]
    assert preset == request.parallelism()


def _profile(tp: int, dp: int, moe_tp: int, moe_ep: int) -> dict:
    return {
        "schema_version": 1,
        "model": "test/hybrid-moe",
        "model_revision": "a" * 40,
        "architecture": "UnregisteredDecoderForCausalLM",
        "context_length": 32768,
        "num_experts": 64,
        "provenance": "Synthetic topology fixture.",
        "deployments": [
            {
                "system": "gb200",
                "backend": "vllm",
                "backend_version": "0.24.0",
                "tp": tp,
                "dp": dp,
                "moe_tp": moe_tp,
                "moe_ep": moe_ep,
                "gemm_quant_mode": "nvfp4",
                "moe_quant_mode": "nvfp4",
                "fmha_quant_mode": "fp8",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "fp8",
                "resources": {
                    "weights_bytes": 100,
                    "activations_bytes": 20,
                    "runtime_overhead_bytes": 30,
                    "comm_overhead_bytes": 50,
                    "kv_bytes_per_token": 10,
                    "cache_layout": "linear",
                    "max_num_tokens": 8192,
                    "max_batch_size": 256,
                    "provenance": "Declared per-rank arithmetic fixture.",
                },
            }
        ],
    }


@pytest.mark.parametrize(
    ("tp", "dp", "moe_tp", "moe_ep", "valid"),
    [
        (4, 2, 1, 8, True),
        (8, 2, 1, 16, True),
        (1, 8, 1, 8, True),
        (8, 1, 1, 8, True),
        (2, 2, 4, 1, False),
        (2, 2, 2, 2, False),
    ],
)
def test_fpm_profile_accepts_tdep_deployments(tp, dp, moe_tp, moe_ep, valid):
    from aisim_core.sdk.fpm_profile import FpmModelProfile

    payload = _profile(tp, dp, moe_tp, moe_ep)
    if valid:
        assert FpmModelProfile.model_validate(payload).deployments[0].parallel_tuple[:5] == (tp, 1, dp, moe_tp, moe_ep)
    else:
        with pytest.raises(ValidationError, match="TDEP"):
            FpmModelProfile.model_validate(payload)


def test_sweeper_enumerates_tdep_workers_of_an_onboarded_profile():
    from aisim.sweeper.model_hw import parallel_configs_for

    profile = _profile(2, 4, 1, 8)
    profile["deployments"].append({**profile["deployments"][0], "tp": 8, "dp": 2, "moe_ep": 16})

    configs = parallel_configs_for(
        profile["model"],
        "gb200",
        gpu_budget=16,
        deployment_mode="agg",
        backend="vllm",
        backend_version="0.24.0",
        max_seq_len=4096,
        fpm_profile=profile,
    )

    shapes = {(c.shape.tp, c.shape.dp, c.shape.moe_tp, c.shape.moe_ep, c.replicas) for c in configs}
    assert {(2, 4, 1, 8, 1), (2, 4, 1, 8, 2), (8, 2, 1, 16, 1)} <= shapes
    assert {shape[:4] for shape in shapes} == {(2, 4, 1, 8), (8, 2, 1, 16)}
