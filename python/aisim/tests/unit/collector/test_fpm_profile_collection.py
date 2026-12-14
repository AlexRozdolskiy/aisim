# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import sys
from dataclasses import replace

import pytest
import yaml
from collector.fpm_forward import capabilities, cli, memory_admission, planner, runner
from collector.fpm_forward.config import FPMCollectionOptions, reject_fpm_arguments_without_fpm
from collector.fpm_forward.model_capability import load_model_config

pytestmark = pytest.mark.unit


def _profile():
    """Real GLM deployment identities with explicitly declared test-only bounds."""
    return {
        "schema_version": 1,
        "model": "nvidia/GLM-5.2-NVFP4",
        "model_revision": "collector-test-snapshot",
        "architecture": "GlmMoeDsaForCausalLM",
        "context_length": 8192,
        "num_experts": 256,
        "provenance": "Collector test declaration; not a measured memory qualification.",
        "deployments": [
            {
                "system": "b200_sxm",
                "backend": "vllm",
                "backend_version": "0.25.1",
                "tp": tp,
                "dp": dp,
                "moe_tp": 1,
                "moe_ep": 8,
                "gemm_quant_mode": "nvfp4",
                "moe_quant_mode": "nvfp4",
                "fmha_quant_mode": "fp8",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "fp8",
                "resources": {
                    "weights_bytes": 100_000_000_000,
                    "activations_bytes": 1_000_000_000,
                    "runtime_overhead_bytes": 1_000_000_000,
                    "comm_overhead_bytes": 1_000_000_000,
                    "kv_bytes_per_token": 60_216,
                    "cache_layout": "linear",
                    "max_num_tokens": 8192,
                    "max_batch_size": 1024,
                    "provenance": "Independent test envelope: 100 GB weights plus three 1 GB overhead bounds.",
                },
            }
            for tp, dp in ((1, 8), (8, 1))
        ],
    }


@pytest.fixture
def hardware_profile(tmp_path):
    """Independent synthetic metadata for hardware tests; no private model files."""
    model = tmp_path / "synthetic-hardware-model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GlmMoeDsaForCausalLM"],
                "torch_dtype": "bfloat16",
                "num_hidden_layers": 1,
                "hidden_size": 128,
                "intermediate_size": 256,
                "moe_intermediate_size": 256,
                "vocab_size": 1024,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "n_routed_experts": 256,
                "num_experts_per_tok": 2,
                "max_position_embeddings": 8192,
                "q_lora_rank": 64,
                "kv_lora_rank": 64,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 16,
                "v_head_dim": 16,
                "index_head_dim": 16,
                "index_n_heads": 8,
                "index_topk": 32,
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "NVFP4",
                    "kv_cache_quant_algo": "FP8",
                },
            }
        )
    )
    profile = _profile()
    profile["model"] = str(model)
    return profile


def _argv(profile):
    return [
        "--model-path",
        profile["model"],
        "--gpu",
        "b200_sxm",
        "--fpm-max-gpus",
        "8",
        "--fpm-gpu-counts",
        "8",
        "--fpm-parallel-presets",
        "dep",
        "tep",
        "--fpm-kv-cache-dtypes",
        "fp8",
    ]


def _plan(profile, **overrides):
    args = cli._parser().parse_args(_argv(profile))
    kwargs = {
        "backend": "vllm",
        "model_path": profile["model"],
        "system": "b200_sxm",
        "selected_ops": {"dsa_context_module", "dsa_generation_module"},
        "options": FPMCollectionOptions.from_args(args),
        "fpm_profile": profile,
    }
    kwargs.update(overrides)
    return planner.build_collection_plan(**kwargs)


@pytest.mark.parametrize("change", ["root", "add", "edit"])
def test_profile_plan_freezes_hardware_for_render_and_reload(tmp_path, monkeypatch, no_models_or_timing_data, change):
    from collector.fpm_forward.repeatability import load_repeatability_source
    from collector.fpm_forward.runtime_memory import validate_saved_plan

    profile = _profile()
    override = tmp_path / "override"
    override.mkdir()
    if change != "root":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(override))
    if change == "edit":
        (override / "b200_sxm.yaml").write_text("gpu: {mem_capacity: 193273528320}\nnode: {num_gpus_per_node: 8}\n")
    packaged = _plan(profile)
    spec = packaged.system_spec
    assert spec["node"]["num_gpus_per_node"] == 8
    spec["node"]["num_gpus_per_node"] = 4
    (override / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(override))
    four_gpu_nodes = _plan(profile)
    assert four_gpu_nodes.sha256 != packaged.sha256
    assert four_gpu_nodes.system_spec["node"]["num_gpus_per_node"] == 4
    saved = four_gpu_nodes.to_dict()
    validate_saved_plan(saved)
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "collection-plan.json").write_text(json.dumps(saved))
    reloaded = load_repeatability_source(archive)
    assert reloaded.to_dict() == saved
    tampered = copy.deepcopy(saved)
    tampered["system_spec"]["node"]["num_gpus_per_node"] = 8
    with pytest.raises(ValueError, match="SHA-256"):
        validate_saved_plan(tampered)

    # Render both frozen plans with an unusable current hardware root. The plan,
    # including its archived/reloaded form, owns the Pod versus multi-node layout.
    (override / "b200_sxm.yaml").write_text("gpu: [")
    for name, plan, kind in (("eight", packaged, "Pod"), ("four", reloaded, "LeaderWorkerSet")):
        cell_dir = tmp_path / name
        cell_dir.mkdir()
        runner._render_cell(plan, plan.cells[0], cell_dir, {})
        rendered = list(yaml.safe_load_all((cell_dir / "k8s_deploy.yaml").read_text()))
        assert kind in {item["kind"] for item in rendered if item}
    # A newly selected corrupt YAML must fail rather than reuse a cached spec.
    with pytest.raises(ValueError, match="invalid hardware YAML.*b200_sxm.yaml"):
        _plan(profile)


def test_explicit_hardware_requires_profile(no_models_or_timing_data):
    with pytest.raises(ValueError, match="--fpm-system-spec requires --fpm-model-profile"):
        _plan(_profile(), fpm_profile=None, system_spec={"gpu": {"mem_capacity": 180 << 30}})


def test_malformed_explicit_hardware_is_a_cli_input_error(tmp_path, monkeypatch, capsys, hardware_profile):
    hardware = tmp_path / "hardware.yaml"
    hardware.write_text("gpu: [")
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "")
    monkeypatch.setattr(cli, "run_resolved", lambda *_: pytest.fail("collection execution started"))
    with pytest.raises(SystemExit) as error:
        cli.main([*_argv(hardware_profile), "--fpm-system-spec", str(hardware), "--plan-only"])
    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "--fpm-system-spec" in diagnostic
    assert str(hardware) in diagnostic
    assert "YAML" in diagnostic


@pytest.mark.parametrize("source", ["sdk", "env"])
@pytest.mark.parametrize("content", ["gpu: [", "gpu:\n\tmem_capacity: 1\n"])
def test_malformed_selected_hardware_is_a_cli_input_error(
    tmp_path, monkeypatch, capsys, hardware_profile, source, content
):
    from aisim_core.sdk import perf_database

    empty = tmp_path / "empty"
    selected = tmp_path / "selected"
    empty.mkdir()
    selected.mkdir()
    hardware = selected / "b200_sxm.yaml"
    hardware.write_text(content)
    roots = [str(empty), str(selected)]
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", roots if source == "sdk" else None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    if source == "env":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(selected))
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(hardware_profile))
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "")
    monkeypatch.setattr(cli, "run_resolved", lambda *_: pytest.fail("collection execution started"))
    with pytest.raises(SystemExit) as error:
        cli.main([*_argv(hardware_profile), "--fpm-model-profile", str(profile), "--plan-only"])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert str(hardware) in output.err
    assert "YAML" in output.err
    assert "Traceback" not in output.err
    assert not output.out


def test_onboard_collection_uses_saved_hardware_despite_environment(
    tmp_path, monkeypatch, no_models_or_timing_data, capsys
):
    from aisim.support.fpm import _resolve_execution, fpm_cli_args, run_fpm
    from aisim.support.plan import create_plan
    from aisim.support.schema import SupportRequest

    profile = _profile()
    for deployment in profile["deployments"]:
        deployment["resources"]["weights_bytes"] = 165_000_000_000
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": profile["model"],
                "model_revision": profile["model_revision"],
                "model_kind": "moe",
                "framework_version": "0.25.1",
                "gpu": "b200_sxm",
                "interconnect": "NVLink",
            },
            "search": {
                "tensor_parallel": 8,
                "attention_data_parallel": 1,
                "moe_tensor_parallel": 1,
                "moe_expert_parallel": 8,
                "context_length": 8192,
            },
            "collection": {"gpu_memory_utilization": 0.9},
            "fpm_profile": profile,
        }
    )
    override = tmp_path / "override"
    override.mkdir()
    (override / "b200_sxm.yaml").write_text("gpu: {mem_capacity: 180000000000}\nnode: {num_gpus_per_node: 4}\n")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(override))
    campaign = tmp_path / "campaign"
    plan = create_plan(request, campaign)
    # Independent capacity/budget oracle: packaged B200 is 180 GiB; 168 GB of
    # declared non-KV bytes fit at 90%, but would exceed 90% of the 180 GB override.
    capacity = 180 << 30
    assert plan["resources"]["total_gpu_capacity_bytes"] == capacity
    command = fpm_cli_args(request, output_dir=campaign, plan_only=True)
    frozen, _ = _resolve_execution(command)[1]
    assert frozen.system_spec["gpu"]["mem_capacity"] == capacity
    assert frozen.system_spec["node"]["num_gpus_per_node"] == 8
    estimate = frozen.topology_memory_admission[0].estimates[0]
    assert estimate.gpu_capacity_bytes == capacity
    assert estimate.gpu_memory_budget_bytes == int(capacity * 0.9)
    assert estimate.estimated_non_kv_bytes == 168_000_000_000
    assert estimate.disposition == "admitted"
    assert run_fpm(request, output_dir=campaign) == 0
    assert "--plan-only" in capsys.readouterr().out
    cell_dir = tmp_path / "rendered"
    cell_dir.mkdir()
    runner._render_cell(frozen, frozen.cells[0], cell_dir, {})
    assert "kind: Pod" in (cell_dir / "k8s_deploy.yaml").read_text()
    execution = fpm_cli_args(request, output_dir=campaign, plan_only=False)
    with pytest.raises(SystemExit):
        _resolve_execution(execution, preview_request=request)
    assert "in-memory preview inputs require --plan-only" in capsys.readouterr().err
    hardware = campaign / "systems/b200_sxm.yaml"
    hardware.unlink()
    with pytest.raises(SystemExit):
        _resolve_execution(execution)
    assert str(hardware) in capsys.readouterr().err


@pytest.fixture
def no_models_or_timing_data(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("profile collection constructed a model or consulted timing data")

    from aisim_core.sdk import engine, memory, models, perf_database
    from aisim_core.sdk.models import base

    monkeypatch.setattr(models, "_MODEL_REGISTRY", {})
    monkeypatch.setattr(base, "_MODEL_REGISTRY", {})
    for module in (models, memory, engine):
        monkeypatch.setattr(module, "get_model", forbidden)
    monkeypatch.setattr(memory_admission.KVCacheEstimator, "from_request", forbidden)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(perf_database, "_default_systems_path", forbidden)
    for module in (capabilities, perf_database):
        monkeypatch.setattr(module, "get_database", forbidden)
        monkeypatch.setattr(module, "get_latest_database_version", forbidden)
    monkeypatch.setattr(capabilities, "context_fmha_supported_modes", forbidden)
    monkeypatch.setattr(planner, "_git_revision", lambda: "profile-collection-test")


@pytest.mark.parametrize("file_format", ["json", "yaml"])
def test_glm_cli_plans_without_model_classes_or_any_timing_data(
    tmp_path, monkeypatch, capsys, no_models_or_timing_data, file_format
):
    profile = _profile()
    path = tmp_path / f"profile.{file_format}"
    path.write_text(json.dumps(profile) if file_format == "json" else yaml.safe_dump(profile))
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "")

    assert cli.main([*_argv(profile), "--fpm-model-profile", str(path), "--plan-only"]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["counts"]["cells"] == 4
    assert output["schema_version"] == 11
    # Schema11 adds the explicit legacy execution/cache/input identity and the
    # native point source to cell IDs even for non-DeepSeek-V4.1 campaigns.
    assert {cell["cell_id"] for cell in output["cells"]} == {
        "fpm-340a2e34da72dc11",
        "fpm-cd10cc816446953a",
        "fpm-be0eb714954d0f58",
        "fpm-dd91802723ac733f",
    }
    assert {cell["parallel_strategy"] for cell in output["cells"]} == {"dep", "tep"}
    assert {cell["resolved_dtypes"]["fmha_quant_mode"] for cell in output["cells"]} == {"fp8"}
    assert {cell["resolved_dtypes"]["fmha_resolution"] for cell in output["cells"]} == {"checkpoint_native"}
    assert output["fpm_profile"]["model_revision"] == "collector-test-snapshot"
    assert {decision["source"] for decision in output["topology_memory_admission"]} == {"fpm_profile_declared"}
    for decision in output["topology_memory_admission"]:
        assert decision["estimates"][0]["estimated_non_kv_bytes"] == 103_000_000_000
        assert decision["estimates"][0]["provenance"] == profile["deployments"][0]["resources"]["provenance"]
        assert decision["activation_envelope"]["max_batch_size"] == 1024
        assert decision["activation_envelope"]["scope"] == "rank_local"


def test_unknown_architecture_gets_a_template_only_with_supported_layers(tmp_path, no_models_or_timing_data):
    profile = _profile()
    config = load_model_config(profile["model"]).payload
    config["architectures"] = ["UnregisteredMoeForCausalLM"]
    profile.update(model="private-org/new-model", architecture=config["architectures"][0])
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))

    # A renamed DSA checkpoint does not qualify an unknown architecture for a DSA template. Its sparse-attention
    # layers are a cache layout config.json cannot describe, so with the profile the native runtime measures it.
    native = _plan(profile, model_config_path=str(path), has_model_cases=False)
    assert native.capability.template_id == capabilities.GENERIC_RUNTIME_TEMPLATE_ID
    assert native.capability.attention_source == "native_runtime"
    layers = config["num_hidden_layers"]
    assert f"(layer_types deepseek_sparse_attention x{layers})" in native.capability.support_reason
    cell_dir = tmp_path / "native"
    cell_dir.mkdir()
    runner._render_cell(native, native.cells[0], cell_dir, {})
    assert "--model private-org/new-model" in (cell_dir / "run.sh").read_text()

    # Use an explicit full-attention layout for the generic MLA bootstrap control.
    config["layer_types"] = ["full_attention"] * config["num_hidden_layers"]
    path.write_text(json.dumps(config))
    plan = _plan(
        profile,
        model_config_path=str(path),
        has_model_cases=False,
        selected_ops={"context_mla", "generation_mla"},
    )
    assert plan.capability.support_level == "bootstrap_template"
    assert plan.capability.template_id == "generic:moe_mla"
    cell_dir = tmp_path / "rendered"
    cell_dir.mkdir()
    runner._render_cell(plan, plan.cells[0], cell_dir, {})

    script = (cell_dir / "run.sh").read_text()
    assert "--model private-org/new-model" in script
    assert "--max-num-batched-tokens 8192" in script
    assert "--max-num-seqs 1024" in script


def _multimodal_config():
    # Independently authored geometry; the wrapper is the checkpoint identity,
    # while the nested model type establishes the supported decoder layout.
    return {
        "architectures": ["ExampleMultimodalForConditionalGeneration"],
        "model_type": "example_multimodal",
        "text_config": {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 1024,
            "max_position_embeddings": 4096,
            "torch_dtype": "bfloat16",
        },
        "vision_config": {"hidden_size": 512, "num_hidden_layers": 8},
    }


@pytest.mark.parametrize("requested_kv_dtype", ["auto", "bfloat16"])
def test_explicit_none_kv_sidecar_preserves_unquantized_capability(
    tmp_path, no_models_or_timing_data, requested_kv_dtype
):
    # Original synthetic metadata exercises the sentinel found in this checkpoint:
    # https://huggingface.co/thinkingmachines/Inkling-NVFP4/blob/42a75a99a40eb2ba1e0717db6357a0bf15205044/hf_quant_config.json
    document = _multimodal_config()
    del document["text_config"]["architectures"]
    document["text_config"].update(n_routed_experts=8, num_experts_per_tok=2)
    quantization = {"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "none"}}
    config_path = tmp_path / "config.json"
    quant_path = tmp_path / "hf_quant_config.json"
    config_path.write_text(json.dumps(document))
    quant_path.write_text(json.dumps(quantization))
    source_bytes = (config_path.read_bytes(), quant_path.read_bytes())
    frozen = load_model_config("example/multimodal-checkpoint", explicit_config_path=str(config_path))

    capability = capabilities.resolve_model_capability(
        backend="vllm",
        model_path="example/multimodal-checkpoint",
        model_architecture=document["architectures"][0],
        selected_ops=set(),
        has_model_cases=False,
        system="gb300",
        requested_weight_quantizations=("nvfp4",),
        requested_kv_cache_dtypes=(requested_kv_dtype,),
        model_config_path=str(config_path),
        database_version="0.27.0",
        checkpoint_native_dtypes=True,
    )

    assert capability.support_level == "bootstrap_template"
    assert capability.is_moe is True
    assert capability.dtype.gemm_quant_mode == "nvfp4"
    assert capability.dtype.moe_quant_mode == "nvfp4"
    assert capability.dtype.native_kv_cache_dtype == "bfloat16"
    assert capability.dtype.kv_cache_dtypes == ("bfloat16",)
    assert capability.dtype.fmha_quant_mode == "bfloat16"
    assert capability.dtype.fmha_by_kv_dtype == {"bfloat16": "bfloat16"}
    assert capability.dtype.fmha_resolution == "checkpoint_native"
    assert capability.model_config.payload == frozen.payload
    assert capability.model_config.sha256 == frozen.sha256
    assert capability.model_config.payload["hf_quant_config"] == quantization
    assert (config_path.read_bytes(), quant_path.read_bytes()) == source_bytes

    profile = _profile()
    profile.update(model="example/multimodal-checkpoint", architecture=document["architectures"][0], num_experts=8)
    for deployment in profile["deployments"]:
        deployment.update(
            system="gb300", backend_version="0.27.0", kv_cache_dtype="bfloat16", fmha_quant_mode="bfloat16"
        )
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))),
        weight_quantizations=("nvfp4",),
        kv_cache_dtypes=(requested_kv_dtype,),
    )
    plan = _plan(
        profile,
        system="gb300",
        model_config_path=str(config_path),
        selected_ops=set(),
        has_model_cases=False,
        options=options,
    )
    serialized = json.loads(json.dumps(plan.to_dict()))
    assert serialized["dtype_profile"] == capability.dtype.to_dict()
    assert serialized["capability"]["model_config"] == frozen.to_dict()
    assert len(serialized["cells"]) == 4
    assert {cell["kv_cache_dtype"] for cell in serialized["cells"]} == {"bfloat16"}
    assert {cell["resolved_dtypes"]["fmha_quant_mode"] for cell in serialized["cells"]} == {"bfloat16"}
    assert (config_path.read_bytes(), quant_path.read_bytes()) == source_bytes


def _onboard_collection_plan(tmp_path, document, overrides=None):
    from aisim.support.config_profile import derive_profile
    from aisim.support.config_profile import load_model_config as load_onboarding_config
    from aisim.support.fpm import fpm_cli_args
    from aisim.support.schema import SupportRequest

    path = tmp_path / "config.json"
    path.write_text(json.dumps(document))
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": "example/multimodal-checkpoint",
                "model_revision": "collector-test-snapshot",
                "model_kind": "dense",
                "framework_version": "0.25.1",
                "gpu": "h200_sxm",
                "interconnect": "NVLink",
            },
            "search": {"context_length": 4096},
            "workload": {"input_tokens": 128, "concurrency": 8, "request_count": 8},
        }
    )
    draft = derive_profile(
        load_onboarding_config(path),
        request,
        {
            "fmha_quant_mode": "bfloat16",
            "comm_quant_mode": "half",
            "kv_cache_dtype": "bfloat16",
            **(overrides or {}),
        },
    )
    assert draft.profile is not None, draft.missing
    assert hashlib.sha256(path.read_bytes()).hexdigest() in draft.profile.provenance
    request = SupportRequest.model_validate({**request.model_dump(), "fpm_profile": draft.profile})
    command = fpm_cli_args(request, output_dir=tmp_path / "plan", plan_only=True)
    args = cli._parser().parse_args(command[3:])
    return planner.build_collection_plan(
        backend="vllm",
        model_path=request.identity.model,
        model_architecture=args.model_architecture,
        model_config_path=str(path),
        system="h200_sxm",
        selected_ops={"attention_context", "attention_generation"},
        options=FPMCollectionOptions.from_args(args),
        fpm_profile=draft.profile,
    )


@pytest.mark.parametrize("declare_text_architecture", [False, True])
@pytest.mark.parametrize(
    "wrapper_fields",
    [
        {},
        {"n_routed_experts": 32},
        {"kv_lora_rank": 64},
        {"q_lora_rank": 32, "num_experts": 16, "sliding_window": 64, "multi_query": True, "hidden_size": 1024},
    ],
)
def test_config_onboarding_architecture_matches_multimodal_collection(
    tmp_path, no_models_or_timing_data, declare_text_architecture, wrapper_fields
):
    document = {**_multimodal_config(), **wrapper_fields}
    if not declare_text_architecture:
        del document["text_config"]["architectures"]
    plan = _onboard_collection_plan(tmp_path, document)
    expected = "LlamaForCausalLM" if declare_text_architecture else "ExampleMultimodalForConditionalGeneration"
    assert plan.capability.architecture == plan.fpm_profile.architecture == expected
    assert plan.capability.is_moe is False
    assert plan.capability.attention_kind == "dense_gqa"
    assert len(plan.cells) == 2
    assert "Text decoder only" in plan.fpm_profile.provenance
    assert {decision["source"] for decision in plan.to_dict()["topology_memory_admission"]} == {"fpm_profile_pending"}
    assert all(decision.disposition == "unknown" for decision in plan.topology_memory_admission)
    parsed = plan.capability.model_config.parsed_payload()
    assert parsed["hidden_size"] == 128
    assert parsed["num_experts"] == 0
    assert all(key not in parsed["raw_config"] for key in wrapper_fields if key != "hidden_size")
    cell_dir = tmp_path / "rendered"
    cell_dir.mkdir()
    runner._render_cell(plan, plan.cells[0], cell_dir, {})
    assert "--model example/multimodal-checkpoint" in (cell_dir / "run.sh").read_text()


@pytest.mark.parametrize("outer_alias", ["quant_algo", "hf_quant_config"])
@pytest.mark.parametrize(
    "algorithm,expected_gemm,expected_moe", [("fp8", "fp8_static", "fp8"), ("nvfp4", "nvfp4", "nvfp4")]
)
@pytest.mark.parametrize("shared_precision", [False, True])
@pytest.mark.parametrize("dtype_key", ["dtype", "torch_dtype"])
def test_config_onboarding_precision_matches_multimodal_collection(
    tmp_path, no_models_or_timing_data, outer_alias, algorithm, expected_gemm, expected_moe, shared_precision, dtype_key
):
    document = _multimodal_config()
    text = document["text_config"]
    del text["torch_dtype"]
    selected = document if shared_precision else text
    selected[dtype_key] = "bfloat16"
    selected["quantization_config"] = {"quant_method": algorithm, "kv_cache_scheme": {"type": "float", "num_bits": 8}}
    other_dtype_key = "torch_dtype" if dtype_key == "dtype" else "dtype"
    outer_algorithm = algorithm if shared_precision else ("nvfp4" if algorithm == "fp8" else "fp8")
    document[outer_alias] = (
        outer_algorithm if outer_alias == "quant_algo" else {"quantization": {"quant_algo": outer_algorithm.upper()}}
    )
    if shared_precision:
        # Null aliases, like missing aliases, do not declare decoder precision.
        text[dtype_key] = None
        text["quantization_config"] = None
    else:
        document[other_dtype_key] = "float32"
        document.update(quant_dynamic=True, kv_cache_quant_algo="int8")
    plan = _onboard_collection_plan(
        tmp_path,
        document,
        {"fmha_quant_mode": "fp8", "kv_cache_dtype": "fp8", "weights_bytes": 1024, "activations_bytes": 1024},
    )
    assert len(plan.cells) == 2
    assert plan.dtype_profile.gemm_quant_mode == expected_gemm
    assert plan.dtype_profile.moe_quant_mode == expected_moe
    assert plan.dtype_profile.native_kv_cache_dtype == "fp8"
    evidence = plan.capability.model_config
    frozen = evidence.to_dict()
    assert frozen["payload"] == document
    assert (
        frozen["sha256"]
        == hashlib.sha256(
            json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
    )
    raw = evidence.parsed_payload()["raw_config"]
    assert raw["quant_algo"] == algorithm
    assert raw["kv_cache_quant_algo"] == "fp8"
    assert "quant_dynamic" not in raw
    assert raw[dtype_key] == "bfloat16"
    assert other_dtype_key not in raw
    if not shared_precision:
        assert "hf_quant_config" not in raw
    raw["quantization_config"]["quant_method"] = "mutated"
    detached = evidence.effective_payload
    detached["quantization_config"]["quant_method"] = "mutated"
    (tmp_path / "config.json").unlink()
    cell_dir = tmp_path / "rendered"
    cell_dir.mkdir()
    runner._render_cell(plan, plan.cells[0], cell_dir, {})
    assert "--model example/multimodal-checkpoint" in (cell_dir / "run.sh").read_text()
    assert evidence.parsed_payload()["raw_config"]["quant_algo"] == algorithm
    assert evidence.to_dict() == frozen


def test_registered_multimodal_parser_keeps_context_out_of_decoder_metadata(tmp_path, no_models_or_timing_data):
    document = _multimodal_config()
    document.update(
        architectures=["Llama4ForConditionalGeneration"],
        n_routed_experts=32,
        kv_lora_rank=64,
        hf_quant_config={"quantization": {"quant_algo": "NVFP4"}},
        quant_dynamic=True,
        vision_config={
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_channels": 3,
            "intermediate_size": 64,
            "image_size": 16,
            "patch_size": 4,
            "pixel_shuffle_ratio": 0.5,
            "projector_input_dim": 32,
            "projector_output_dim": 16,
            "vision_output_dim": 16,
        },
        image_processor_config={"max_patches": 1, "resize_to_max_canvas": False, "add_global_tile": False},
    )
    del document["text_config"]["architectures"]
    document["text_config"]["quantization_config"] = {"quant_method": "fp8", "kv_cache_scheme": "FP8"}
    plan = _onboard_collection_plan(
        tmp_path,
        document,
        {"fmha_quant_mode": "fp8", "kv_cache_dtype": "fp8", "weights_bytes": 1024, "activations_bytes": 1024},
    )
    assert plan.capability.architecture == "Llama4ForConditionalGeneration"
    assert plan.capability.is_moe is False
    assert plan.capability.attention_kind == "dense_gqa"
    assert plan.dtype_profile.gemm_quant_mode == "fp8_static"
    evidence = plan.capability.model_config
    frozen = evidence.to_dict()
    parsed = evidence.parsed_payload()
    assert parsed["hidden_size"] == 128
    assert parsed["num_experts"] == 0
    assert parsed["extra_params"].vision_config.hidden_size == 16
    assert parsed["extra_params"].vision_config.max_num_tiles == 1
    assert parsed["raw_config"]["quant_algo"] == "fp8"
    assert all(
        key not in parsed["raw_config"]
        for key in ("n_routed_experts", "kv_lora_rank", "vision_config", "image_processor_config", "hf_quant_config")
    )
    (tmp_path / "config.json").unlink()
    cell_dir = tmp_path / "rendered"
    cell_dir.mkdir()
    runner._render_cell(plan, plan.cells[0], cell_dir, {})
    assert "--model example/multimodal-checkpoint" in (cell_dir / "run.sh").read_text()
    assert evidence.to_dict() == frozen


def test_unknown_decoder_quantization_is_not_replaced_by_wrapper_precision(tmp_path, no_models_or_timing_data):
    document = _multimodal_config()
    document["quantization_config"] = {"quant_method": "fp8"}
    document["text_config"]["quant_algo"] = "unknown_decoder_quantization"
    with pytest.raises(ValueError, match="Unsupported quant algorithm: unknown_decoder_quantization"):
        _onboard_collection_plan(
            tmp_path,
            document,
            {"gemm_quant_mode": "fp8_static", "moe_quant_mode": "fp8", "weights_bytes": 1024},
        )


def test_frozen_profile_content_invalidates_resume_without_changing_cell_ids(tmp_path, no_models_or_timing_data):
    source = _profile()
    first = _plan(source)
    original = first.to_dict()
    source["model_revision"] = "different-test-snapshot"
    second = _plan(source)
    detached = first.fpm_profile
    detached.deployments[0].resources.weights_bytes += 10

    assert first.to_dict() == original
    assert first.sha256 != second.sha256
    assert [cell.cell_id for cell in first.cells] == [cell.cell_id for cell in second.cells]
    assert _plan(original["fpm_profile"]).sha256 == first.sha256
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps({"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": first.sha256, "cells": {}}))
    with pytest.raises(ValueError, match="checkpoint does not match the current frozen plan"):
        runner._load_checkpoint(checkpoint, second, resume=True)


@pytest.mark.parametrize("architecture", ["Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"])
@pytest.mark.parametrize("worker_type", ["decode", "aggregated"])
def test_qwen_profile_resume_preserves_role_cache_policy(
    tmp_path, request, no_models_or_timing_data, architecture, worker_type
):
    from collector.fpm_forward.config import collection_phases
    from collector.fpm_forward.runtime_memory import validate_saved_plan

    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    from .test_fpm_forward import _layer_config

    # Read hardware specs directly; profile-only collection needs no op-latency dataset.
    previous = perf_database.explicit_systems_paths()
    request.addfinalizer(lambda: perf_database.restore_systems_paths(previous))
    perf_database.set_systems_paths([str(PACKAGED_SYSTEMS_DIR)])
    config = _layer_config(
        tmp_path,
        {
            "architectures": [architecture],
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
        },
    )
    enabled = worker_type == "aggregated"
    # Synthetic accepted profile: these bounds test launch compatibility, not measured H200 capacity.
    profile = _profile()
    profile.update(model=str(config), architecture=architecture, num_experts=0, context_length=4096)
    deployment = profile["deployments"][0]
    deployment.update(
        system="h200_sxm",
        backend_version="0.33.0",
        worker_type=worker_type,
        tp=2,
        dp=1,
        moe_tp=1,
        moe_ep=1,
        gemm_quant_mode="bfloat16",
        moe_quant_mode="bfloat16",
        fmha_quant_mode="bfloat16",
        kv_cache_dtype="bfloat16",
        resources={
            "cache_layout": "grouped",
            "cache_groups": [
                dict(name="attention", kind="attention", num_layers=1, block_size_tokens=16, page_size_bytes=4096),
                dict(
                    name="gdn",
                    kind="state",
                    num_layers=1,
                    block_size_tokens=16 if enabled else 4096,
                    page_size_bytes=4096,
                    blocks_per_request=1,
                ),
            ],
            "max_num_tokens": 4096,
            "max_batch_size": 16,
            "provenance": "Synthetic role-specific hybrid cache geometry.",
            "runtime_memory": {
                "kv_cache_bytes": 1 << 24,
                "gpu_memory_utilization": 0.9,
                "max_model_len": 4096,
                "enable_prefix_caching": enabled,
                "mamba_cache_mode": "align" if enabled else "none",
                "runtime_framework_version": "0.33.0",
                "provenance": "Synthetic accepted probe settings.",
            },
        },
    )
    profile["deployments"] = [deployment]
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))),
        max_gpus=2,
        gpu_counts=(2,),
        parallel_presets=("tp",),
        kv_cache_dtypes=("bfloat16",),
        worker_type=worker_type,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        vllm_max_model_len=4096,
    )
    kwargs = dict(
        options=options,
        system="h200_sxm",
        selected_ops=set(),
        model_config_path=str(config),
        collector_config={"runtime_backend_version": "0.33.0"},
    )
    first = _plan(profile, **kwargs)
    saved = json.loads(json.dumps(first.to_dict()))
    validate_saved_plan(saved)
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps({"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": first.sha256, "cells": {}}))
    resumed = _plan(saved["fpm_profile"], **kwargs)
    assert runner._load_checkpoint(checkpoint, resumed, resume=True)["plan_sha256"] == first.sha256
    assert {cell.workload_kind for cell in resumed.cells} == set(collection_phases(worker_type))
    for cell in resumed.cells:
        target = tmp_path / cell.cell_id
        target.mkdir()
        runner._render_cell(resumed, cell, target, {})
        script = (target / "run.sh").read_text()
        accepted = resumed.deployment_profile(cell).resources.runtime_memory
        assert accepted.enable_prefix_caching is enabled
        assert accepted.mamba_cache_mode == ("align" if enabled else "none")
        assert ("--no-enable-prefix-caching" in script) is not enabled
        if cell.workload_kind == "decode":
            assert runner._configured_sampling_metadata(resumed, cell, smoke=False)["decode_prefix_caching"] == (
                "enabled" if enabled else "disabled"
            )


@pytest.mark.parametrize(
    "controls",
    [
        ["--fpm-prefill-cudagraph-policy", "runtime"],
        ["--fpm-gpu-memory-utilization", "0.9"],
    ],
)
def test_launch_policy_change_invalidates_frozen_campaign(tmp_path, no_models_or_timing_data, controls):
    profile = _profile()
    first = _plan(profile)
    options = FPMCollectionOptions.from_args(cli._parser().parse_args([*_argv(profile), *controls]))
    second = _plan(profile, options=options)
    assert first.sha256 != second.sha256
    assert [cell.cell_id for cell in first.cells] == [cell.cell_id for cell in second.cells]
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps({"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": first.sha256, "cells": {}}))
    with pytest.raises(ValueError, match="checkpoint does not match the current frozen plan"):
        runner._load_checkpoint(checkpoint, second, resume=True)


def test_runtime_graph_plan_defers_capture_axis_and_grid_counts(no_models_or_timing_data):
    profile = _profile()
    options = FPMCollectionOptions.from_args(
        cli._parser().parse_args([*_argv(profile), "--fpm-prefill-cudagraph-policy", "runtime"])
    )
    payload = _plan(profile, options=options).to_dict()
    assert payload["point_generation"]["prefill_sampling"]["cudagraph_policy"] == "runtime"
    assert payload["point_generation"]["planned_point_count"] is None
    assert payload["counts"]["prefill_cudagraph_capture_sizes"] is None
    assert payload["counts"]["prefill_new_token_axis_points"] is None
    assert payload["counts"]["points"] == "runtime-determined"


@pytest.mark.parametrize("root_source", ["sdk", "env", "packaged"])
@pytest.mark.parametrize("has_yaml", [True, False])
def test_profile_admission_reads_real_hardware_yaml(
    tmp_path, monkeypatch, no_models_or_timing_data, root_source, has_yaml
):
    from aisim_core.sdk import perf_database

    if root_source == "sdk":
        perf_database.set_systems_paths([str(tmp_path)])
    elif root_source == "env":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    if has_yaml:
        (tmp_path / "b200_sxm.yaml").write_text("gpu: {mem_capacity: 200000000000}\n")
    expected = 200_000_000_000 if has_yaml and root_source != "packaged" else 180 << 30
    plan = _plan(_profile())
    assert {e.gpu_capacity_bytes for d in plan.topology_memory_admission for e in d.estimates} == {expected}


def test_profile_admission_reports_a_missing_gpu_section(tmp_path, monkeypatch, no_models_or_timing_data):
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    (tmp_path / "b200_sxm.yaml").write_text("node: {num_gpus_per_node: 8}\n")
    with pytest.raises(ValueError, match=r"missing gpu.mem_capacity.*b200_sxm.*hardware roots"):
        _plan(_profile())


@pytest.mark.parametrize("plan_state", ["absent", "empty", "saved"])
def test_onboard_collect_fpm_preview_offline(tmp_path, monkeypatch, capsys, no_models_or_timing_data, plan_state):
    from aisim.main import main

    profile = _profile()
    profile["deployments"] = [profile["deployments"][1]]
    request = {
        "identity": {
            "model": profile["model"],
            "model_revision": profile["model_revision"],
            "model_kind": "moe",
            "framework_version": "0.25.1",
            "runtime_framework_version": "0.25.1",
            "gpu": "b200_sxm",
            "interconnect": "NVLink",
        },
        "search": {"tensor_parallel": 8, "moe_tensor_parallel": 1, "moe_expert_parallel": 8, "context_length": 8192},
        "fpm_profile": profile,
    }
    config = tmp_path / "request.json"
    config.write_text(json.dumps(request))
    cache = tmp_path / "empty-cache"
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(tmp_path / "fpm-only-dataset"))
    monkeypatch.setenv("AISIM_DATA_CATEGORIES", "fpm")
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(cache))
    root = tmp_path / "preview"
    if plan_state == "saved":
        assert main(["onboard", "plan", "-c", str(config), "--output-dir", str(root)]) == 0
    elif plan_state == "empty":
        root.mkdir()
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    capsys.readouterr()
    assert main(["onboard", "collect-fpm", "-c", str(config), "--output-dir", str(root)]) == 0
    assert "--plan-only" in capsys.readouterr().out
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert root.exists() == (plan_state != "absent")
    assert not cache.exists()  # collection preview uses hardware, not performance data


def test_profile_admission_honors_explicit_total_memory_fraction(tmp_path, monkeypatch, no_models_or_timing_data):
    profile = _profile()
    profile["deployments"][1]["resources"]["weights_bytes"] = 80_000_000_000
    (tmp_path / "b200_sxm.yaml").write_text("gpu: {mem_capacity: 200000000000}\n")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    options = FPMCollectionOptions.from_args(
        cli._parser().parse_args([*_argv(profile), "--fpm-gpu-memory-utilization", "0.5"])
    )
    plan = _plan(profile, options=options)
    assert {cell.parallel_strategy for cell in plan.cells} == {"tep"}
    assert [decision.disposition for decision in plan.topology_memory_admission] == ["rejected", "admitted"]
    estimates = [decision.estimates[0].to_dict() for decision in plan.topology_memory_admission]
    assert [estimate["gpu_capacity_bytes"] for estimate in estimates] == [200_000_000_000] * 2
    assert [estimate["gpu_memory_budget_bytes"] for estimate in estimates] == [100_000_000_000] * 2
    assert [estimate["headroom_bytes"] for estimate in estimates] == [-3_000_000_000, 17_000_000_000]

    legacy = _plan(profile)
    assert {cell.parallel_strategy for cell in legacy.cells} == {"dep", "tep"}
    assert all(
        "gpu_memory_budget_bytes" not in estimate.to_dict()
        for decision in legacy.topology_memory_admission
        for estimate in decision.estimates
    )


@pytest.mark.parametrize("field,value", [("fmha_quant_mode", "bfloat16"), ("moe_backend", "flashinfer_cutlass")])
def test_profile_cannot_override_resolved_precision_or_backend(field, value, no_models_or_timing_data):
    profile = _profile()
    profile["deployments"][0][field] = value
    with pytest.raises(ValueError, match="profile identity mismatch"):
        _plan(profile)


def _pure_tp_collection_profile():
    profile = _profile()
    profile.update(model="MiniMaxAI/MiniMax-M2.7", architecture="MiniMaxM2ForCausalLM", model_revision="1" * 40)
    deployment = profile["deployments"][0]
    deployment.update(
        system="h200_sxm",
        tp=4,
        dp=1,
        moe_tp=4,
        moe_ep=1,
        gemm_quant_mode="fp8_block",
        moe_quant_mode="fp8_block",
        fmha_quant_mode="fp8",
        kv_cache_dtype="fp8",
    )
    profile["deployments"] = [deployment]
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))),
        max_gpus=4,
        gpu_counts=(4,),
        parallel_presets=("pure_tp",),
    )
    execution = {
        "kind": "speculative_round",
        "method": "eagle3",
        "num_draft_tokens": 3,
        "draft_model": "test/draft",
        "draft_revision": "2" * 40,
        "timing_scope": "model_step_cuda",
    }
    return profile, options, execution


@pytest.mark.parametrize("worker_type", [None, "prefill", "decode", "aggregated"])
def test_selected_speculative_profile_is_rejected_before_collection_admission(
    monkeypatch, no_models_or_timing_data, worker_type
):
    profile, options, execution = _pure_tp_collection_profile()
    profile["deployments"][0].update(execution_profile=execution, worker_type=worker_type)
    options = replace(options, worker_type=worker_type)
    monkeypatch.setattr(
        planner,
        "filter_memory_infeasible_topologies",
        lambda **_kwargs: pytest.fail("unsupported speculative collection reached admission"),
    )
    with pytest.raises(ValueError, match="collection.*execution_profile"):
        _plan(
            profile,
            options=options,
            system="h200_sxm",
            selected_ops={"attention_context", "attention_generation"},
        )


@pytest.mark.parametrize("unselected_by", ["system", "worker_type"])
def test_unselected_speculative_deployment_does_not_block_ar_collection(no_models_or_timing_data, unselected_by):
    profile, options, execution = _pure_tp_collection_profile()
    selected = profile["deployments"][0]
    selected["worker_type"] = "prefill"
    options = replace(options, worker_type="prefill")
    unselected = copy.deepcopy(selected)
    unselected["execution_profile"] = execution
    unselected[unselected_by] = "b200_sxm" if unselected_by == "system" else "decode"
    profile["deployments"].append(unselected)
    plan = _plan(
        profile,
        options=options,
        system="h200_sxm",
        selected_ops={"attention_context", "attention_generation"},
    )
    assert plan.cells
    assert all(plan.deployment_profile(cell).execution_profile is None for cell in plan.cells)
    assert all(cell.execution_identity == ("", "full", "none", "text") for cell in plan.cells)


@pytest.mark.parametrize("kv_dtype", ["bfloat16", "fp8"])
def test_minimax_selected_kv_precision_reaches_plan_and_worker(tmp_path, no_models_or_timing_data, kv_dtype):
    profile = _profile()
    profile.update(model="MiniMaxAI/MiniMax-M2.7", architecture="MiniMaxM2ForCausalLM")
    deployment = profile["deployments"][0]
    deployment.update(
        system="h200_sxm",
        tp=4,
        dp=1,
        moe_tp=4,
        moe_ep=1,
        gemm_quant_mode="fp8_block",
        moe_quant_mode="fp8_block",
        fmha_quant_mode=kv_dtype,
        kv_cache_dtype=kv_dtype,
    )
    profile["deployments"] = [deployment]
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))),
        kv_cache_dtypes=(kv_dtype,),
        max_gpus=4,
        gpu_counts=(4,),
        parallel_presets=("pure_tp",),
    )
    plan = _plan(
        profile, options=options, system="h200_sxm", selected_ops={"attention_context", "attention_generation"}
    )
    assert plan.dtype_profile.native_kv_cache_dtype == "fp8"
    assert {cell.kv_cache_dtype for cell in plan.cells} == {kv_dtype}
    assert {cell.fmha_quant_mode for cell in plan.cells} == {kv_dtype}
    for cell in plan.cells:
        directory = tmp_path / cell.cell_id
        directory.mkdir()
        runner._render_cell(plan, cell, directory, {})
        script = (directory / "run.sh").read_text()
        assert f"--kv-cache-dtype {kv_dtype}" in script

    # A profile cannot relabel the other cache/attention precision as this run.
    deployment["fmha_quant_mode"] = "fp8" if kv_dtype == "bfloat16" else "bfloat16"
    with pytest.raises(ValueError, match="fmha_quant_mode: resolved="):
        _plan(profile, options=options, system="h200_sxm", selected_ops={"attention_context", "attention_generation"})


@pytest.mark.parametrize("field,value", [("model", "other/model"), ("architecture", "OtherArchitecture")])
def test_profile_model_identity_must_match_real_checkpoint(field, value, no_models_or_timing_data):
    profile = _profile()
    profile[field] = value
    with pytest.raises(ValueError, match="profile (model identity|architecture) mismatch"):
        _plan(profile, model_path="nvidia/GLM-5.2-NVFP4")


def test_missing_requested_topology_raises_before_memory_admission(monkeypatch, no_models_or_timing_data):
    profile = _profile()
    profile["deployments"] = profile["deployments"][:1]
    monkeypatch.setattr(memory_admission, "load_system_spec", lambda *_args: pytest.fail("admission ran"))
    with pytest.raises(ValueError, match="no matching FPM deployment profile"):
        _plan(profile)


def test_versioned_vllm_collection_rejects_invalid_int8_cache_token(no_models_or_timing_data):
    profile = _profile()
    with pytest.raises(ValueError, match="vLLM FPM collection does not support KV-cache dtype 'int8'"):
        capabilities.resolve_model_capability(
            backend="vllm",
            model_path=profile["model"],
            model_architecture=profile["architecture"],
            selected_ops={"dsa_context_module", "dsa_generation_module"},
            has_model_cases=False,
            system="b200_sxm",
            requested_weight_quantizations=(),
            requested_kv_cache_dtypes=("int8",),
            database_version="0.27.0",
            checkpoint_native_dtypes=True,
        )


def test_profile_collection_rejects_kv_dtype_missing_from_profile(no_models_or_timing_data):
    profile = _profile()
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))), kv_cache_dtypes=("bfloat16",)
    )
    with pytest.raises(ValueError, match="kv_cache_dtype: resolved='bfloat16', profile='fp8'"):
        _plan(profile, options=options)


@pytest.mark.parametrize("field,value", [("max_num_tokens", 4096), ("max_batch_size", 1)])
def test_resource_envelope_errors_do_not_fail_open(field, value, no_models_or_timing_data):
    profile = _profile()
    profile["deployments"][0]["resources"][field] = value
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))),
        max_prefill_isl=8192,
        max_prefill_batch_size=4,
    )
    with pytest.raises(ValueError, match="resource envelope exceeded"):
        _plan(profile, options=options)


def test_declared_size_capacity_filter_counts_rejected_topology(caplog, no_models_or_timing_data):
    profile = _profile()
    profile["deployments"][0]["resources"]["weights_bytes"] = 200_000_000_000
    plan = _plan(profile)
    assert {cell.parallel_strategy for cell in plan.cells} == {"tep"}
    assert [decision.disposition for decision in plan.topology_memory_admission] == ["rejected", "admitted"]
    assert "dropped 1/2 topologies" in caplog.text


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("smoke", [False, True])
def test_profile_bounds_native_scheduling_before_cases_are_queued(phase, smoke, no_models_or_timing_data):
    plan = _plan(_profile())
    cell = next(cell for cell in plan.cells if cell.workload_kind == phase)
    arguments = runner._cell_generator_overrides(plan, cell, {}, smoke=smoke)["params"]["agg"]["extra_cli_args"]
    assert arguments.count("--max-num-batched-tokens") == 1
    assert arguments[arguments.index("--max-num-batched-tokens") + 1] == "8192"
    assert arguments.count("--max-num-seqs") == 1
    assert arguments[arguments.index("--max-num-seqs") + 1] == "1024"
    # A profile's declared context is now authoritative; legacy profile
    # callers previously used -1 and could auto-fit beyond that contract.
    assert arguments[arguments.index("--max-model-len") + 1] == "8192"


def test_profile_preserves_explicit_prefill_envelope(no_models_or_timing_data):
    profile = _profile()
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))),
        max_prefill_isl=2048,
        max_prefill_batch_size=4,
    )
    plan = _plan(profile, options=options)
    for cell in plan.cells:
        arguments = runner._cell_generator_overrides(plan, cell, {})["params"]["agg"]["extra_cli_args"]
        expected_tokens, expected_batch = ("2048", "4") if cell.workload_kind == "prefill" else ("8192", "1024")
        assert arguments[arguments.index("--max-num-batched-tokens") + 1] == expected_tokens
        assert arguments[arguments.index("--max-num-seqs") + 1] == expected_batch


@pytest.mark.parametrize("with_profile", [False, True])
@pytest.mark.parametrize("narrow_prefill", [False, True])
@pytest.mark.parametrize("smoke", [False, True])
@pytest.mark.parametrize(
    "max_tokens,max_sequences,prefill_tokens,prefill_sequences", [(4096, 64, 1024, 4), (256, 256, 128, 128)]
)
def test_cli_runtime_limits_reach_both_rendered_workers(
    tmp_path,
    monkeypatch,
    with_profile,
    narrow_prefill,
    smoke,
    max_tokens,
    max_sequences,
    prefill_tokens,
    prefill_sequences,
):
    """Exercise parsing, plan resolution and real Generator output without launching GPUs."""
    profile = _profile()
    argv = [
        *_argv(profile),
        "--fpm-max-model-len",
        "4096",
        "--fpm-max-num-batched-tokens",
        str(max_tokens),
        "--fpm-max-num-seqs",
        str(max_sequences),
    ]
    if with_profile:
        path = tmp_path / "profile.json"
        path.write_text(json.dumps(profile))
        argv.extend(["--fpm-model-profile", str(path)])
    if narrow_prefill:
        argv.extend(
            ["--fpm-max-prefill-isl", str(prefill_tokens), "--fpm-max-prefill-batch-size", str(prefill_sequences)]
        )
    if smoke:
        argv.append("--smoke")

    def render_without_launch(_args, resolved):
        plan, overrides = resolved
        for phase in ("prefill", "decode"):
            cell = next(cell for cell in plan.cells if cell.workload_kind == phase)
            target = tmp_path / phase
            target.mkdir()
            runner._render_cell(plan, cell, target, overrides, smoke=_args.smoke)
        return []

    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "")
    monkeypatch.setattr(cli, "run_resolved", render_without_launch)
    assert cli.main(argv) == 0
    for phase in ("prefill", "decode"):
        script = (tmp_path / phase / "run.sh").read_text()
        tokens, sequences = (
            (prefill_tokens, prefill_sequences)
            if narrow_prefill and phase == "prefill"
            else (max_tokens, max_sequences)
        )
        for option, value in (
            ("--max-model-len", 4096),
            ("--max-num-batched-tokens", tokens),
            ("--max-num-seqs", sequences),
        ):
            assert script.count(option) == 1
            assert f"{option} {value}" in script


@pytest.mark.parametrize("smoke", [False, True])
@pytest.mark.parametrize("memory_fraction", [0.9, 1.0])
def test_cli_runtime_graph_policy_and_memory_fraction_reach_native_launch(
    tmp_path, monkeypatch, smoke, memory_fraction
):
    profile = _profile()
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    argv = [
        *_argv(profile),
        "--fpm-model-profile",
        str(path),
        "--fpm-prefill-cudagraph-policy",
        "runtime",
        "--fpm-gpu-memory-utilization",
        str(memory_fraction),
    ]
    if smoke:
        argv.append("--smoke")

    def render_without_launch(_args, resolved):
        plan, overrides = resolved
        for phase in ("prefill", "decode"):
            cell = next(cell for cell in plan.cells if cell.workload_kind == phase)
            target = tmp_path / phase
            target.mkdir()
            runner._render_cell(plan, cell, target, overrides, smoke=_args.smoke)
        return []

    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "")
    monkeypatch.setattr(cli, "run_resolved", render_without_launch)
    assert cli.main(argv) == 0
    for phase in ("prefill", "decode"):
        script = (tmp_path / phase / "run.sh").read_text()
        saved = json.loads((tmp_path / phase / "generator-request.json").read_text())
        assert saved["params"]["agg"]["kv_cache_free_gpu_memory_fraction"] == memory_fraction
        assert script.count("--gpu-memory-utilization") == 1
        assert f"--gpu-memory-utilization {memory_fraction}" in script
        assert "--compilation-config" not in script
        assert "--cudagraph-capture-sizes" not in script
        assert "--max-cudagraph-capture-size" not in script
        assert "--no-enable-prefix-caching" not in script  # DEP keeps real KV warm-up.
        if phase == "prefill":
            assert "--no-async-scheduling" in script
            assert "--prefill-max-kv-read-token-samples" in script
            if smoke:
                assert "--prefill-max-new-token-samples 2" in script
            else:
                assert "--prefill-max-new-token-samples" not in script
        else:
            assert "--no-async-scheduling" not in script


@pytest.mark.parametrize("policy,enforce_eager", [("explicit", False), ("runtime", False), ("explicit", True)])
def test_smoke_preserves_runtime_launch_and_bounds_sampling(tmp_path, no_models_or_timing_data, policy, enforce_eager):
    profile = _profile()
    if enforce_eager:
        # Eager collection is currently qualified only for V4.1.
        profile.update(model="deepseek-ai/DeepSeek-V4.1-Flash", architecture="DeepseekV41ForCausalLM")
        for deployment in profile["deployments"]:
            deployment.update(gemm_quant_mode="fp8_block", moe_quant_mode="w4a8_mxfp4_mxfp8")
    argv = [
        *_argv(profile),
        "--fpm-max-num-batched-tokens",
        "4096",
        "--fpm-max-num-seqs",
        "64",
        "--fpm-prefill-cudagraph-policy",
        policy,
    ]
    if policy == "explicit":
        argv.extend(["--fpm-max-prefill-cudagraph-size", "512"])
    if enforce_eager:
        argv.append("--fpm-enforce-eager")
    options = FPMCollectionOptions.from_args(cli._parser().parse_args(argv))
    plan = _plan(profile, options=options)
    for phase in ("prefill", "decode"):
        cell = next(cell for cell in plan.cells if cell.workload_kind == phase)
        capture_configs = {}
        for smoke in (False, True):
            target = tmp_path / f"{phase}-{'smoke' if smoke else 'full'}"
            target.mkdir()
            runner._render_cell(plan, cell, target, {}, smoke=smoke)
            saved = json.loads((target / "generator-request.json").read_text())
            arguments = saved["params"]["agg"]["extra_cli_args"]
            script = (target / "run.sh").read_text()
            assert arguments.count("--enforce-eager") == int(enforce_eager)
            assert ("--enforce-eager" in script) == enforce_eager
            for option, value in (
                ("--benchmark-mode", phase),
                ("--max-model-len", "8192"),
                ("--max-num-batched-tokens", "4096"),
                ("--max-num-seqs", "64"),
            ):
                assert arguments.count(option) == 1
                assert arguments[arguments.index(option) + 1] == value
                assert script.count(option) == 1
                assert f"{option} {value}" in script
            if phase == "prefill" and policy == "explicit" and not enforce_eager:
                assert arguments.count("--compilation-config") == 1
                compilation = arguments[arguments.index("--compilation-config") + 1]
                assert f"--compilation-config '{compilation}'" in script
                capture_configs[smoke] = json.loads(compilation)
                assert capture_configs[smoke]["max_cudagraph_capture_size"] == 512
                assert capture_configs[smoke]["cudagraph_capture_sizes"][-1] == 512
            else:
                assert "--compilation-config" not in arguments
                assert "--compilation-config" not in script
            if smoke:
                samples = (
                    {
                        "--prefill-max-new-token-samples": "2",
                        "--prefill-max-kv-read-token-samples": "2",
                        "--prefix-max-batch-size-samples": "1",
                    }
                    if phase == "prefill"
                    else {"--decode-max-kv-read-token-samples": "2", "--decode-max-batch-size-samples": "2"}
                )
                for option, value in samples.items():
                    assert arguments.count(option) == 1
                    assert arguments[arguments.index(option) + 1] == value
                    assert f"{option} {value}" in script
        if capture_configs:
            assert capture_configs[True] == capture_configs[False]


@pytest.mark.parametrize("smoke", [False, True])
def test_omitted_prefill_defaults_stay_within_selected_profile_bounds(no_models_or_timing_data, smoke):
    profile = _profile()
    for deployment in profile["deployments"]:
        deployment["resources"].update(max_num_tokens=4096, max_batch_size=32)
    plan = _plan(profile)
    assert plan.options.prefill_sampling.max_total_prefill_tokens == 4096
    for cell in plan.cells:
        arguments = runner._cell_generator_overrides(plan, cell, {}, smoke=smoke)["params"]["agg"]["extra_cli_args"]
        for option, value in (
            ("--max-model-len", "8192"),
            ("--max-num-batched-tokens", "4096"),
            ("--max-num-seqs", "32"),
        ):
            assert arguments.count(option) == 1
            assert arguments[arguments.index(option) + 1] == value


@pytest.mark.parametrize(
    "with_profile,resource_limits,limits",
    [
        (False, {}, ["--fpm-max-num-batched-tokens", "128", "--fpm-max-num-seqs", "256"]),
        (True, {}, ["--fpm-max-num-batched-tokens", "128", "--fpm-max-num-seqs", "256"]),
        (
            False,
            {},
            ["--fpm-max-num-batched-tokens", "4096", "--fpm-max-num-seqs", "256", "--fpm-max-prefill-isl", "128"],
        ),
        (False, {}, ["--fpm-max-num-seqs", "16384"]),
        (True, {}, ["--fpm-max-num-batched-tokens", "128"]),
        (True, {}, ["--fpm-max-prefill-isl", "128"]),
        (True, {"max_num_tokens": 128, "max_batch_size": 256}, []),
        (
            True,
            {"max_num_tokens": 128, "max_batch_size": 256},
            ["--fpm-max-prefill-batch-size", "8"],
        ),
    ],
)
@pytest.mark.parametrize("smoke", [False, True])
def test_cli_rejects_scheduler_tokens_below_sequences_before_execution(
    tmp_path, monkeypatch, capsys, with_profile, resource_limits, limits, smoke
):
    profile = _profile()
    for deployment in profile["deployments"]:
        deployment["resources"].update(resource_limits)
    argv = [*_argv(profile), *limits]
    if with_profile:
        path = tmp_path / "profile.json"
        path.write_text(json.dumps(profile))
        argv.extend(["--fpm-model-profile", str(path)])
    if smoke:
        argv.append("--smoke")
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "")
    monkeypatch.setattr(cli, "run_resolved", lambda *_args: pytest.fail("collection execution started"))

    with pytest.raises(SystemExit) as error:
        cli.main(argv)

    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "max_num_batched_tokens" in message
    assert "max_num_seqs" in message


@pytest.mark.parametrize(
    "limits, message",
    [
        (["--fpm-max-model-len", "8193"], "context"),
        (["--fpm-max-num-batched-tokens", "8192", "--fpm-max-prefill-isl", "1024"], "resource envelope exceeded"),
        (["--fpm-max-num-seqs", "128", "--fpm-max-prefill-batch-size", "4"], "resource envelope exceeded"),
        (["--fpm-max-prefill-isl", "8192"], "resource envelope exceeded"),
        (["--fpm-max-prefill-batch-size", "128"], "resource envelope exceeded"),
        (["--fpm-max-decode-batch-size", "128"], "resource envelope exceeded"),
    ],
)
def test_cli_rejects_profile_limit_overshoots_before_execution(tmp_path, monkeypatch, capsys, limits, message):
    profile = _profile()
    for deployment in profile["deployments"]:
        deployment["resources"].update(max_num_tokens=4096, max_batch_size=64)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "")
    monkeypatch.setattr(cli, "run_resolved", lambda *_args: pytest.fail("collection execution started"))
    with pytest.raises(SystemExit) as error:
        cli.main([*_argv(profile), "--fpm-model-profile", str(path), *limits])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("expected_version", "actual_version"),
    [
        ("private-patch-3", "0.28.0"),
        ("0.25.1", "0.25.1"),
        ("0.25.1+custom", "0.25.1+custom"),
        ("0.25.2.dev3", "0.25.2.dev3"),
        ("0.25.2.dev3+custom", "0.25.2.dev3+custom"),
        ("0.25.1", "0.24.0"),
        ("0.25.1", "0.25.1+custom"),
        ("0.25.1+custom", "0.25.1"),
        ("0.25.1+custom", "0.25.1+other"),
        ("0.25.2.dev3", "0.25.2.dev4"),
        ("0.25.2", "0.25.2.dev3"),
    ],
)
def test_profile_version_label_is_independent_of_observed_runtime(
    tmp_path, monkeypatch, expected_version, actual_version
):
    resource = object.__new__(runner.KubernetesCellRunner)
    monkeypatch.setattr(runner, "FPM_RESULTS_DIR", str(tmp_path))

    def package_version(name):
        if name == "vllm":
            return actual_version
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", package_version)

    def execute(_pod, command, timeout):
        if command[0] == "find":
            return
        # Preparation applies the same staged startup environment as the
        # benchmark before reading runtime metadata inside the keepalive Pod.
        assert command[:2] == ["bash", "-c"]
        assert f"source {runner.REMOTE_WORKDIR}/{runner.RUNTIME_ENV_FILENAME}" in command[2]
        assert 'exec "$@"' in command[2]
        assert command[3] == "fpm-attempt-provenance"
        command = command[4:]
        assert command[:2] == ["python3", "-c"]
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", ["-c", *command[3:]])
            exec(command[2], {})

    resource._exec_checked = execute
    arguments = dict(
        cell_id="cell", plan_sha256="plan", attempt_id="attempt", expected_backend_version=expected_version
    )
    resource.prepare_attempt(["pod-0"], **arguments)
    provenance = json.loads((tmp_path / "collector-provenance.json").read_text())
    assert provenance == {
        "schema_name": "aic_fpm_collector_provenance",
        "schema_version": 1,
        "cell_id": "cell",
        "plan_sha256": "plan",
        "attempt_id": "attempt",
        "backend_version": expected_version,
        "runtime": {"backend": "vllm", "backend_version": actual_version},
    }


@pytest.mark.parametrize("name", ["fpm_model_profile", "fpm_system_spec"])
def test_profile_input_is_not_valid_for_op_collection(name):
    from argparse import Namespace

    with pytest.raises(ValueError, match="--" + name.replace("_", "-")):
        reject_fpm_arguments_without_fpm(Namespace(ops=["gemm"], **{name: "profile.yaml"}))


def test_multiple_profile_runtime_versions_fail_explicitly(no_models_or_timing_data):
    profile = _profile()
    other = copy.deepcopy(profile["deployments"][0])
    other["backend_version"] = "0.24.0"
    profile["deployments"].append(other)
    with pytest.raises(ValueError, match="must identify one runtime version"):
        _plan(profile)


@pytest.mark.parametrize("decode_batch", [1024, 1025])
def test_decode_collection_respects_profile_scheduler_envelope(no_models_or_timing_data, decode_batch):
    profile = _profile()
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))),
        max_decode_batch_size=decode_batch,
    )
    if decode_batch > profile["deployments"][0]["resources"]["max_batch_size"]:
        with pytest.raises(ValueError, match="max_batch_size"):
            _plan(profile, options=options)
    else:
        assert _plan(profile, options=options).cells


def test_aggregated_profile_defaults_to_shared_token_limit(no_models_or_timing_data):
    profile = _profile()
    profile["context_length"] = 32768
    for deployment in profile["deployments"]:
        deployment["resources"]["max_num_tokens"] = 16384
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))), worker_type="aggregated"
    )
    plan = _plan(profile, options=options)
    assert plan.options.max_prefill_isl == 16384


def test_aggregated_profile_requires_shared_limit_for_different_bounds(no_models_or_timing_data):
    profile = _profile()
    profile["deployments"][0]["resources"]["max_num_tokens"] = 16384
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))), worker_type="aggregated"
    )
    with pytest.raises(ValueError, match="explicit shared --fpm-max-num-batched-tokens"):
        _plan(profile, options=options)


def test_custom_profile_label_preserves_actual_runtime_capabilities(no_models_or_timing_data):
    profile = _profile()
    for deployment in profile["deployments"]:
        deployment["backend_version"] = "my-vllm-patch-3"
    plan = _plan(profile, collector_config={"runtime_backend_version": "0.27.0"})
    assert plan.capability.aic_database_version == "my-vllm-patch-3"
    assert plan.runtime_backend_version == "0.27.0"
    assert plan.to_dict()["runtime_backend_version"] == "0.27.0"
    assert plan.deployment_profile(plan.cells[0]).backend_version == "my-vllm-patch-3"
    assert runner._observe_runtime_execution(plan, plan.cells[0])
    from collector.fpm_forward.runtime_memory import validate_saved_plan

    validate_saved_plan(plan.to_dict())
    changed = _plan(profile, collector_config={"runtime_backend_version": "0.28.0"})
    assert plan.sha256 != changed.sha256


def test_dynamo_version_provenance_does_not_change_collection_plan(no_models_or_timing_data):
    profile = _profile()
    plain = _plan(profile)
    arbitrary = _plan(profile, generator_overrides={"generator_dynamo_version": "my-unpublished-dynamo"})
    assert arbitrary.generator_config_sha256 == plain.generator_config_sha256
    assert arbitrary.sha256 == plain.sha256


def test_observed_runtime_drift_fails_after_recording_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "FPM_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.28.0" if name == "vllm" else "1.5.0")
    command = runner._attempt_provenance_command(
        cell_id="cell",
        plan_sha256="plan",
        attempt_id="attempt",
        expected_backend_version="custom-label",
        runtime_backend_version="0.27.0",
        dynamo_version="custom-dynamo",
    )
    monkeypatch.setattr(sys, "argv", ["-c", *command[3:]])
    with pytest.raises(RuntimeError, match="observed runtime changed"):
        exec(command[2], {})
    provenance = json.loads((tmp_path / "collector-provenance.json").read_text())
    assert provenance["backend_version"] == "custom-label"
    assert provenance["runtime"] == {"backend": "vllm", "backend_version": "0.28.0", "dynamo_version": "1.5.0"}
    assert provenance["dynamo_version"] == "custom-dynamo"


def test_checkpoint_quantization_is_inferred_once_for_a_plan(monkeypatch, no_models_or_timing_data):
    calls = []
    infer = capabilities._infer_quant_modes_from_raw_config

    def counted(*args, **kwargs):
        calls.append(args)
        return infer(*args, **kwargs)

    monkeypatch.setattr(capabilities, "_infer_quant_modes_from_raw_config", counted)
    plan = _plan(_profile())
    assert {cell.kv_cache_dtype for cell in plan.cells} == {"fp8"}
    assert len(calls) == 1


@pytest.mark.parametrize("kv_dtype", ["bfloat16", "fp8"])
def test_declared_fp8_kv_metadata_does_not_override_vllm_027_selection(tmp_path, no_models_or_timing_data, kv_dtype):
    profile = _profile()
    config = load_model_config(profile["model"]).payload
    assert config["quantization_config"]["kv_cache_scheme"] == {"dynamic": False, "num_bits": 8, "type": "float"}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    for deployment in profile["deployments"]:
        deployment.update(backend_version="0.27.0", kv_cache_dtype=kv_dtype, fmha_quant_mode=kv_dtype)
    options = replace(
        FPMCollectionOptions.from_args(cli._parser().parse_args(_argv(profile))), kv_cache_dtypes=(kv_dtype,)
    )
    plan = _plan(profile, model_config_path=str(config_path), options=options)
    assert plan.dtype_profile.native_kv_cache_dtype == "fp8"
    for cell in plan.cells:
        assert cell.kv_cache_dtype == kv_dtype
        assert cell.fmha_quant_mode == kv_dtype
        directory = tmp_path / cell.cell_id
        directory.mkdir()
        runner._render_cell(plan, cell, directory, {})
        assert f"--kv-cache-dtype {kv_dtype}" in (directory / "run.sh").read_text()


@pytest.mark.parametrize("changed", [False, True])
def test_pre_hardware_profile_checkpoint_keeps_completed_cells(
    tmp_path, monkeypatch, no_models_or_timing_data, changed
):
    from collector.fpm_forward.runtime_memory import saved_plan_sha256

    profile = _profile()
    current = _plan(profile)
    saved = current.to_dict()
    saved.pop("system_spec")
    saved["sha256"] = saved_plan_sha256(saved)
    artifacts = tmp_path / "artifacts"
    campaign = artifacts / saved["sha256"][:16]
    campaign.mkdir(parents=True)
    (campaign / "collection-plan.json").write_text(json.dumps(saved))
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "fpm_forward.json"
    completed = {cell.cell_id: {"status": "passed", "attempt_id": "historical"} for cell in current.cells}
    checkpoint.write_text(
        json.dumps({"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": saved["sha256"], "cells": completed})
    )
    for cell in current.cells:
        directory = campaign / "cells" / cell.cell_id
        directory.mkdir(parents=True)
        runner._render_cell(current, cell, directory, {})
    monkeypatch.setattr(runner, "_cell_runner", lambda *a: pytest.fail("recollected completed cells"))
    if changed:
        profile["model_revision"] = "different-snapshot"
        current = _plan(profile)
        with pytest.raises(ValueError, match="checkpoint does not match"):
            runner.run_collection(
                current,
                generator_overrides={},
                checkpoint_dir=str(checkpoint_dir),
                artifact_root=str(artifacts),
                resume=True,
                retry_failed=False,
                publish_database=False,
            )
    else:
        assert (
            runner.run_collection(
                current,
                generator_overrides={},
                checkpoint_dir=str(checkpoint_dir),
                artifact_root=str(artifacts),
                resume=True,
                retry_failed=False,
                publish_database=False,
            )
            == []
        )
        result = json.loads(checkpoint.read_text())
        assert result["plan_sha256"] == saved["sha256"]
        assert {key: value["attempt_id"] for key, value in result["cells"].items()} == dict.fromkeys(
            completed, "historical"
        )
        assert json.loads((campaign / "collection-plan.json").read_text()) == saved


@pytest.mark.parametrize("retained_nodes", [1, 2, None, "invalid"])
@pytest.mark.parametrize("pending_status", [None, "running", "interrupted", "failed"])
def test_legacy_resume_renders_pending_cells_with_verified_hardware(
    tmp_path, monkeypatch, no_models_or_timing_data, retained_nodes, pending_status
):
    from collector.fpm_forward.runtime_memory import saved_plan_sha256, validate_saved_plan

    original = _plan(_profile())
    spec = original.system_spec
    spec["node"]["num_gpus_per_node"] = 4
    override = tmp_path / "override"
    override.mkdir()
    (override / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(override))
    current = _plan(_profile())
    assert current.system_spec["node"]["num_gpus_per_node"] == 4
    saved = current.to_dict()
    saved.pop("system_spec")
    saved["sha256"] = saved_plan_sha256(saved)
    artifacts = tmp_path / "artifacts"
    campaign = artifacts / saved["sha256"][:16]
    campaign.mkdir(parents=True)
    plan_path = campaign / "collection-plan.json"
    plan_path.write_text(json.dumps(saved))
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "fpm_forward.json"
    completed = {"status": "passed", "attempt_id": "historical"}
    entries = {current.cells[0].cell_id: completed}
    if pending_status is not None:
        # Interrupted before _render_cell: the checkpoint exists, but the
        # attempt has no manifest or measurements that could be reused.
        entries[current.cells[1].cell_id] = {"status": pending_status, "attempt_id": "before-render"}
    checkpoint.write_text(
        json.dumps(
            {
                "schema": runner.CHECKPOINT_SCHEMA,
                "plan_sha256": saved["sha256"],
                "cells": entries,
            }
        )
    )
    retained = campaign / "cells" / current.cells[0].cell_id
    retained.mkdir(parents=True)
    if retained_nodes is not None:
        if retained_nodes == "invalid":
            (retained / runner.FPM_MANIFEST_FILENAME).write_text("not a workload\n")
        else:
            runner._render_cell(original if retained_nodes == 1 else current, current.cells[0], retained, {})
            assert runner._expected_nodes(retained / runner.FPM_MANIFEST_FILENAME) == retained_nodes
    if retained_nodes != 2:
        before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
        monkeypatch.setattr(runner, "_cell_runner", lambda *a: pytest.fail("launched incompatible legacy plan"))
        with pytest.raises(ValueError, match="retained.*node layout"):
            runner.run_collection(
                current,
                generator_overrides={},
                checkpoint_dir=str(checkpoint_dir),
                artifact_root=str(artifacts),
                resume=True,
                retry_failed=pending_status == "failed",
                publish_database=False,
            )
        assert before == {path: path.read_bytes() for path in before}
        return
    # Later ambient changes must not alter the hardware already verified by
    # the current plan or the matching two-node retained placement.
    (override / "b200_sxm.yaml").write_text(yaml.safe_dump(original.system_spec))
    rendered = []

    def stop_after_render(plan, cell, manifest, directory):
        rendered.append(cell.cell_id)
        assert plan.system_spec == current.system_spec
        assert runner._expected_nodes(manifest) == 2
        assert plan.to_dict() == saved
        raise RuntimeError("synthetic stop before external execution")

    monkeypatch.setattr(runner, "_cell_runner", stop_after_render)
    errors = runner.run_collection(
        current,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifacts),
        resume=True,
        retry_failed=pending_status == "failed",
        publish_database=False,
    )
    assert rendered == [cell.cell_id for cell in current.cells[1:]]
    assert len(errors) == len(rendered)
    assert all(error["error_message"] == "synthetic stop before external execution" for error in errors)
    result = json.loads(checkpoint.read_text())
    assert result["plan_sha256"] == saved["sha256"]
    assert result["cells"][current.cells[0].cell_id]["attempt_id"] == completed["attempt_id"]
    assert result["cells"][current.cells[0].cell_id]["status"] == "passed"
    assert result["cells"][current.cells[1].cell_id]["attempt_id"] != "before-render"
    assert json.loads(plan_path.read_text()) == saved
    validate_saved_plan(json.loads(plan_path.read_text()))


@pytest.mark.parametrize("entry_point", ["cli", "runner", "guided_all"])
@pytest.mark.parametrize("missing_cell", ["selected", "unselected"])
def test_legacy_smoke_resume_checks_only_selected_cell_placement(
    tmp_path, monkeypatch, hardware_profile, no_models_or_timing_data, entry_point, missing_cell
):
    from types import SimpleNamespace

    from collector.fpm_forward import entry
    from collector.fpm_forward.runtime_memory import saved_plan_sha256

    current = _plan(hardware_profile)
    saved = current.to_dict()
    saved.pop("system_spec")
    saved["sha256"] = saved_plan_sha256(saved)
    artifacts = tmp_path / "artifacts"
    campaign = artifacts / saved["sha256"][:16] / "smoke"
    campaign.mkdir(parents=True)
    (campaign / "collection-plan.json").write_text(json.dumps(saved))
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    entries = {cell.cell_id: {"status": "passed", "attempt_id": "retained"} for cell in current.cells[:2]}
    checkpoint = {"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": saved["sha256"], "cells": entries}
    path = checkpoint_dir / "fpm_forward_smoke.json"
    path.write_text(json.dumps(checkpoint))
    retained = current.cells[1] if missing_cell == "selected" else current.cells[0]
    directory = campaign / "cells" / retained.cell_id
    directory.mkdir(parents=True)
    runner._render_cell(current, retained, directory, {})
    monkeypatch.setattr(runner, "_cell_runner", lambda *a: pytest.fail("resume must not launch workers"))
    monkeypatch.setattr(entry, "resolve_inputs", lambda *_: (current, {}))
    args = SimpleNamespace(
        limit=None if entry_point == "guided_all" else 1,
        smoke=True,
        resume=True,
        checkpoint_dir=str(checkpoint_dir),
        fpm_artifact_root=str(artifacts),
    )

    def resume():
        if entry_point in {"cli", "guided_all"}:
            plan, _ = entry.resolve_run_inputs(args, None, smoke_all_cells=entry_point == "guided_all")
            assert plan.sha256 == saved["sha256"]
        else:
            assert (
                runner.run_collection(
                    current,
                    generator_overrides={},
                    checkpoint_dir=str(checkpoint_dir),
                    artifact_root=str(artifacts),
                    resume=True,
                    retry_failed=False,
                    smoke=True,
                    cell_limit=1,
                )
                == []
            )

    if missing_cell == "selected" or entry_point == "guided_all":
        with pytest.raises(ValueError, match="node layout cannot be verified"):
            resume()
    else:
        resume()
        assert json.loads(path.read_text())["cells"] == entries


def test_profile_plan_rejects_duplicate_hardware_capacities(
    tmp_path, monkeypatch, hardware_profile, no_models_or_timing_data
):
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    (tmp_path / "b200_sxm.yaml").write_text(
        "gpu:\n  mem_capacity: 180000000000\n  mem_capacity: 360000000000\n"
        "  sm_version: 100\nnode: {num_gpus_per_node: 8}\n"
    )
    with pytest.raises(ValueError, match="duplicate YAML key.*mem_capacity"):
        _plan(hardware_profile)


def test_explicit_hardware_rejects_duplicate_capacities_before_planning(tmp_path, hardware_profile):
    from collector.fpm_forward import entry

    hardware = tmp_path / "hardware.yaml"
    hardware.write_text("gpu:\n  mem_capacity: 180000000000\n  mem_capacity: 360000000000\n")
    args = cli._parser().parse_args([*_argv(hardware_profile), "--fpm-system-spec", str(hardware)])
    with pytest.raises(ValueError, match="--fpm-system-spec.*duplicate YAML key.*mem_capacity"):
        entry.resolve_inputs(args, None)


@pytest.mark.parametrize("retained_nodes", [1, 2, None])
def test_legacy_partial_publication_checks_unselected_passed_placement(
    tmp_path, monkeypatch, hardware_profile, no_models_or_timing_data, retained_nodes
):
    from collector.fpm_forward import database
    from collector.fpm_forward.runtime_memory import saved_plan_sha256

    current = _plan(hardware_profile)
    saved = current.to_dict()
    saved.pop("system_spec")
    saved["sha256"] = saved_plan_sha256(saved)
    artifacts = tmp_path / "artifacts"
    campaign = artifacts / saved["sha256"][:16]
    campaign.mkdir(parents=True)
    (campaign / "collection-plan.json").write_text(json.dumps(saved))
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "fpm_forward.json"
    entries = {cell.cell_id: {"status": "passed", "attempt_id": "retained"} for cell in current.cells[:2]}
    checkpoint.write_text(
        json.dumps({"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": saved["sha256"], "cells": entries})
    )
    previous_spec = current.system_spec
    previous_spec["node"]["num_gpus_per_node"] = 4
    previous_plan = replace(current, _system_spec_json=json.dumps(previous_spec))
    for index, cell in enumerate(current.cells[:2]):
        directory = campaign / "cells" / cell.cell_id
        directory.mkdir(parents=True)
        if index == 0 or retained_nodes is not None:
            runner._render_cell(previous_plan if index == 1 and retained_nodes == 2 else current, cell, directory, {})
            if index == 1 and retained_nodes == 2:
                manifest = directory / runner.FPM_MANIFEST_FILENAME
                assert runner._expected_nodes(manifest) == 2
    monkeypatch.setattr(runner, "_cell_runner", lambda *a: pytest.fail("must not execute unselected cells"))
    aggregated = []

    def aggregate(plan, cell, *args, **kwargs):
        aggregated.append(cell.cell_id)
        return []

    monkeypatch.setattr(database, "aggregate_cell", aggregate)
    monkeypatch.setattr(
        database, "write_formal_database", lambda *a, **k: (_ for _ in ()).throw(ValueError("test stop"))
    )
    before = checkpoint.read_bytes()
    if retained_nodes != 1:
        with pytest.raises(ValueError, match="retained.*node layout"):
            runner.run_collection(
                current,
                generator_overrides={},
                checkpoint_dir=str(checkpoint_dir),
                artifact_root=str(artifacts),
                resume=True,
                retry_failed=False,
                cell_limit=1,
                publish_partial=True,
            )
        assert aggregated == []
        assert checkpoint.read_bytes() == before
    else:
        runner.run_collection(
            current,
            generator_overrides={},
            checkpoint_dir=str(checkpoint_dir),
            artifact_root=str(artifacts),
            resume=True,
            retry_failed=False,
            cell_limit=1,
            publish_partial=True,
        )
        assert aggregated == [cell.cell_id for cell in current.cells[:2]]


@pytest.mark.parametrize("observed_nodes", [None, 1, 2])
def test_legacy_equal_capacity_hardware_uses_verified_probe_placement(
    tmp_path, monkeypatch, no_models_or_timing_data, observed_nodes
):
    from collector.fpm_forward import runtime_probe

    from aisim.support import plan, runtime
    from aisim.support.schema import SupportRequest
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    profile = _profile()
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": profile["model"],
                "model_revision": profile["model_revision"],
                "model_kind": "moe",
                "framework_version": "0.25.1",
                "gpu": "b200_sxm",
                "interconnect": "NVLink",
            },
            "search": {
                "tensor_parallel": 8,
                "attention_data_parallel": 1,
                "moe_tensor_parallel": 1,
                "moe_expert_parallel": 8,
                "context_length": 8192,
            },
            "collection": {"gpu_memory_utilization": 0.9},
            "fpm_profile": profile,
        }
    )
    override = tmp_path / "override"
    override.mkdir()
    spec = yaml.safe_load((PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml").read_text())
    spec["node"]["num_gpus_per_node"] = 4
    hardware = override / "b200_sxm.yaml"
    hardware.write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(override)])
    root = tmp_path / "campaign"
    root.mkdir()
    _, documents = plan._plan_documents(request, root, planner=plan._PlannerVersion.BEFORE_OFFLINE_HARDWARE)
    for relative, contents in documents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    monkeypatch.setattr(
        runtime,
        "runtime_probe_manifest",
        lambda _: None if observed_nodes is None else {"observations_index": str(tmp_path / "observations.json")},
    )
    monkeypatch.setattr(runtime, "verify_runtime_profile", lambda _: {"provenance": {"verified": True}})
    # The independently tested profile verifier supplies proof at this boundary;
    # this regression isolates ambiguous hardware selection from cache geometry.
    monkeypatch.setattr(plan, "_probe_observed_resources", lambda _: None)
    commands = plan._commands

    def render_commands(*args, **kwargs):
        # This unit test supplies probe proof only to the hardware selector;
        # command provenance is covered by the instrumented collection suite.
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "runtime_probe_manifest", lambda _: None)
            return commands(*args, **kwargs)

    monkeypatch.setattr(plan, "_commands", render_commands)
    monkeypatch.setattr(runtime, "runtime_collection_inputs", lambda request, deployment, **kwargs: ([], deployment))
    monkeypatch.setattr(
        runtime_probe,
        "probe_node_layout",
        lambda proof, path, total: {"nodes": observed_nodes, "gpus_per_node": 8 // observed_nodes},
    )
    # Read-only archive consumers need no accepted probe to validate intact inputs.
    assert plan.check_plan(request, root) is None
    if observed_nodes is None:
        with pytest.raises(ValueError, match="node layout is ambiguous"):
            plan.check_plan(request, root, for_collection=True)
    else:
        assert plan.check_plan(request, root, for_collection=True) == (
            hardware if observed_nodes == 2 else root / "systems/b200_sxm.yaml"
        )


@pytest.mark.parametrize("valid_database", [False, True, "lost-on-reread"])
@pytest.mark.parametrize("retained_placement", ["pruned", "matching", "mismatched"])
def test_legacy_terminal_publication_rechecks_placement_before_rebuild(
    tmp_path, monkeypatch, no_models_or_timing_data, hardware_profile, valid_database, retained_placement
):
    from types import SimpleNamespace

    from collector.fpm_forward import database, entry
    from collector.fpm_forward.runtime_memory import saved_plan_sha256

    current = _plan(hardware_profile)
    saved = current.to_dict()
    saved.pop("system_spec")
    saved["sha256"] = saved_plan_sha256(saved)
    artifacts = tmp_path / "fpm-artifacts"
    campaign = artifacts / saved["sha256"][:16]
    campaign.mkdir(parents=True)
    (campaign / "collection-plan.json").write_text(json.dumps(saved))
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    entries = {cell.cell_id: {"status": "passed", "attempt_id": "historical"} for cell in current.cells}
    parquet, metadata = tmp_path / "committed.parquet", tmp_path / "committed.metadata.json"
    checkpoint = {
        "schema": runner.CHECKPOINT_SCHEMA,
        "plan_sha256": saved["sha256"],
        "cells": entries,
        "database": {
            "status": "passed",
            "parquet": str(parquet),
            "metadata": str(metadata),
            "plan_cells": len(current.cells),
            "missing_cells": [],
        },
    }
    (checkpoints / "fpm_forward.json").write_text(json.dumps(checkpoint))
    smoke = campaign / "smoke"
    smoke.mkdir()
    (smoke / "collection-plan.json").write_text(json.dumps(saved))
    (checkpoints / "fpm_forward_smoke.json").write_text(
        json.dumps({key: value for key, value in checkpoint.items() if key != "database"})
    )
    if retained_placement != "pruned":
        spec = current.system_spec
        spec["node"]["num_gpus_per_node"] = 4
        mismatched = replace(current, _system_spec_json=json.dumps(spec))
        for cell in current.cells:
            directory = campaign / "cells" / cell.cell_id
            directory.mkdir(parents=True)
            differs = retained_placement == "mismatched" and cell == current.cells[-1]
            runner._render_cell(mismatched if differs else current, cell, directory, {})
    validated = []

    def validate(parquet_path, metadata_path, plan, **kwargs):
        assert (parquet_path, metadata_path) == (parquet, metadata)
        assert plan.to_dict() == saved
        assert kwargs["expected_attempt_ids"] == dict.fromkeys(entries, "historical")
        validated.append(plan.sha256)
        if not valid_database:
            raise ValueError("synthetic invalid publication")
        if valid_database == "lost-on-reread" and len(validated) > 1:
            raise OSError("synthetic database read failure after preflight")

    monkeypatch.setattr(database, "validate_formal_database_commit", validate)
    aggregated = []

    def aggregate(plan, cell, *args, **kwargs):
        aggregated.append(cell.cell_id)
        return []

    monkeypatch.setattr(database, "aggregate_cell", aggregate)
    monkeypatch.setattr(
        database, "write_formal_database", lambda *a, **k: (_ for _ in ()).throw(ValueError("synthetic write stop"))
    )
    monkeypatch.setattr(runner, "_render_cell", lambda *a, **kw: pytest.fail("terminal resume rendered workers"))
    monkeypatch.setattr(runner, "_cell_runner", lambda *a: pytest.fail("terminal resume started workers"))
    kwargs = dict(
        generator_overrides={},
        checkpoint_dir=str(checkpoints),
        artifact_root=str(artifacts),
        resume=True,
        retry_failed=False,
    )
    monkeypatch.setattr(entry, "resolve_inputs", lambda *a: (current, {}))
    args = SimpleNamespace(
        limit=None, smoke=False, resume=True, checkpoint_dir=str(checkpoints), fpm_artifact_root=str(artifacts)
    )
    if valid_database:
        resolved, _ = entry.resolve_run_inputs(args, None)
        errors = runner.run_collection(resolved, **kwargs)
        if valid_database == "lost-on-reread":
            assert len(errors) == 1
            assert errors[0]["classification"] == "formal_database_failed"
            if retained_placement == "matching":
                assert errors[0]["error_message"] == "synthetic write stop"
                assert aggregated == [cell.cell_id for cell in current.cells]
            else:
                assert "legacy retained cell" in errors[0]["error_message"]
                assert "node layout" in errors[0]["error_message"]
                assert aggregated == []
        else:
            assert errors == []
            assert aggregated == []
        assert len(validated) == 2
        assert json.loads((checkpoints / "fpm_forward.json").read_text())["cells"] == entries
        assert json.loads((campaign / "run-manifest.json").read_text())["attempts"] == []
    elif retained_placement != "matching":
        with pytest.raises(ValueError, match="retained.*node layout"):
            entry.resolve_run_inputs(args, None)
        assert len(validated) == 1
    else:
        resolved, _ = entry.resolve_run_inputs(args, None)
        assert resolved.sha256 == saved["sha256"]
        assert len(validated) == 1
    if retained_placement == "pruned":
        assert not (campaign / "cells").exists()
    if valid_database is True:
        from aisim.support.plan import _retained_collector_hardware_matches

        hardware = tmp_path / "b200_sxm.yaml"
        hardware.write_text(yaml.safe_dump(current.system_spec))
        # Guided collection selects hardware before reaching the runner. Smoke
        # and formal placement may both be pruned after the verified commit.
        assert _retained_collector_hardware_matches(tmp_path, hardware, checkpoints, system=current.system) is (
            retained_placement != "mismatched"
        )


@pytest.mark.parametrize("change", [None, "capacity", "placement", "bandwidth"])
@pytest.mark.parametrize("memory_ready", [False, True])
@pytest.mark.parametrize(
    "checkpoint_name,checkpoint_subdir,published",
    [
        ("fpm_forward.json", "", False),
        ("fpm_forward_smoke.json", "", False),
        ("fpm_forward.json", "selected/formal", False),
        ("fpm_forward_smoke.json", "selected/smoke", False),
        ("fpm_forward.json", "", True),
        ("fpm_forward.json", "selected/formal", True),
    ],
)
@pytest.mark.parametrize("spec_bound", [False, True])
def test_legacy_campaign_selects_retained_collector_hardware(
    tmp_path,
    monkeypatch,
    no_models_or_timing_data,
    hardware_profile,
    change,
    memory_ready,
    checkpoint_name,
    checkpoint_subdir,
    published,
    spec_bound,
):
    from collector.fpm_forward import database
    from collector.fpm_forward.repeatability import load_repeatability_source
    from collector.fpm_forward.runtime_memory import saved_plan_sha256

    from aisim.support import fpm, plan
    from aisim.support.schema import SupportRequest
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    profile = hardware_profile
    if not memory_ready:
        for deployment in profile["deployments"]:
            for key in ("weights_bytes", "activations_bytes", "runtime_overhead_bytes", "comm_overhead_bytes"):
                deployment["resources"].pop(key)
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": profile["model"],
                "model_revision": profile["model_revision"],
                "model_kind": "moe",
                "framework_version": "0.25.1",
                "gpu": "b200_sxm",
                "interconnect": "NVLink",
            },
            "search": {
                "tensor_parallel": 8,
                "attention_data_parallel": 1,
                "moe_tensor_parallel": 1,
                "moe_expert_parallel": 8,
                "context_length": 8192,
            },
            "collection": {"gpu_memory_utilization": 0.9},
            "fpm_profile": profile,
        }
    )
    assert request.profile_deployment().resources.memory_ready == memory_ready
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    spec = yaml.safe_load((PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml").read_text())
    if memory_ready:
        # Equal capacity leaves placement as the only way to distinguish the
        # retained two-node SDK hardware from the packaged single-node spec.
        if change != "bandwidth":
            spec["node"]["num_gpus_per_node"] = 4
    else:
        spec["gpu"]["mem_capacity"] *= 2
    hardware = sdk / "b200_sxm.yaml"
    hardware.write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(sdk)])
    root = tmp_path / "campaign"
    _, documents = plan._plan_documents(request, root, planner=plan._PlannerVersion.BEFORE_OFFLINE_HARDWARE)
    for relative, contents in documents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    command = fpm.fpm_cli_args(request, output_dir=root, plan_only=True, hardware_path=hardware)
    _, (current, overrides) = fpm._resolve_execution(command)
    saved = current.to_dict()
    if not spec_bound:
        saved.pop("system_spec")
    saved["sha256"] = saved_plan_sha256(saved)
    campaign = root / "fpm-artifacts" / saved["sha256"][:16]
    if checkpoint_name == "fpm_forward_smoke.json":
        campaign /= "smoke"
    campaign.mkdir(parents=True)
    (campaign / "collection-plan.json").write_text(json.dumps(saved))
    archived = load_repeatability_source(campaign)
    cell = archived.cells[0]
    rendered = campaign / "cells" / cell.cell_id
    rendered.mkdir(parents=True)
    runner._render_cell(archived, cell, rendered, overrides)
    checkpoints = root / "fpm-checkpoint" / checkpoint_subdir
    checkpoint = checkpoints / checkpoint_name
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(
        json.dumps(
            {
                "schema": runner.CHECKPOINT_SCHEMA,
                "plan_sha256": archived.sha256,
                "cells": {
                    value.cell_id: {"status": "passed", "attempt_id": "retained"}
                    for value in (archived.cells if published else (cell,))
                },
                **(
                    {"database": {"status": "passed", "plan_cells": len(archived.cells), "missing_cells": []}}
                    if published
                    else {}
                ),
            }
        )
    )
    monkeypatch.setattr(database, "validate_formal_database_commit", lambda *a, **k: None)
    retained = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    if change is None:
        refresh = request.model_copy(update={"search": request.search.model_copy(update={"seed": 42})})
        assert refresh == request
        # The generated packaged YAML and the retained SDK hardware may differ
        # in a valid historical campaign. An unchanged overwrite must verify
        # both bindings and preserve the original writer's complete output.
        original = json.loads((root / "support-plan.json").read_text())
        assert plan.create_plan(refresh, root, overwrite=True) == original
        assert retained == {p: p.read_bytes() for p in retained}
        if published and memory_ready and not spec_bound:
            # Formal publication can reclaim every placement manifest. Repair
            # still preserves the exact saved inputs; launching workers must
            # disambiguate the equal-capacity, different-layout candidates.
            manifest = rendered / runner.FPM_MANIFEST_FILENAME
            manifest.unlink()
            with pytest.raises(ValueError, match="hardware node layout is ambiguous"):
                plan.check_plan(request, root, for_collection=True, checkpoint_dir=checkpoints)
            assert plan.create_plan(refresh, root, overwrite=True) == original
            manifest.write_bytes(retained[manifest])
            assert retained == {p: p.read_bytes() for p in retained}
    if change == "capacity":
        spec["gpu"]["mem_capacity"] += 1
    elif change == "placement":
        spec["node"]["num_gpus_per_node"] = 2 if memory_ready else 4
    elif change == "bandwidth":
        spec["node"]["inter_node_bw"] = 1
    hardware.write_text(yaml.safe_dump(spec))
    if change is None or (change == "bandwidth" and not spec_bound):
        selected = plan.check_plan(request, root, for_collection=True, checkpoint_dir=checkpoints)
        if change == "bandwidth" and memory_ready:
            assert selected in (hardware.resolve(), root / "systems/b200_sxm.yaml")
        else:
            assert selected == hardware.resolve()
        recovered = runner.resume_legacy_profile_plan(
            current,
            checkpoint,
            root / "fpm-artifacts",
            smoke=checkpoint_name == "fpm_forward_smoke.json",
            generator_overrides=overrides,
            publish_database=published,
        )
        assert recovered.sha256 == archived.sha256
        assert recovered.system_spec == current.system_spec
    elif change == "bandwidth" and memory_ready:
        # Both candidates have identical capacity and layout. Only the entire
        # retained specification distinguishes the unchanged campaign YAML.
        assert (
            plan.check_plan(request, root, for_collection=True, checkpoint_dir=checkpoints)
            == root / "systems/b200_sxm.yaml"
        )
    else:
        with pytest.raises(ValueError, match="no hardware candidate matches"):
            plan.check_plan(request, root, for_collection=True, checkpoint_dir=checkpoints)
    assert retained == {p: p.read_bytes() for p in retained}


def test_legacy_hardware_selector_discards_an_infeasible_sdk_layout(tmp_path, monkeypatch, no_models_or_timing_data):
    from aisim.support import plan
    from aisim.support.schema import SupportRequest
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    profile = _profile()
    deployment = profile["deployments"][-1]
    deployment.update(tp=16, moe_ep=16)
    profile["deployments"] = [deployment]
    request = SupportRequest.model_validate(
        {
            "identity": {
                "model": profile["model"],
                "model_revision": profile["model_revision"],
                "model_kind": "moe",
                "framework_version": "0.25.1",
                "gpu": "b200_sxm",
                "interconnect": "NVLink",
            },
            "search": {
                "tensor_parallel": 16,
                "attention_data_parallel": 1,
                "moe_tensor_parallel": 1,
                "moe_expert_parallel": 16,
                "context_length": 8192,
            },
            "collection": {"gpu_memory_utilization": 0.9},
            "fpm_profile": profile,
        }
    )
    root = tmp_path / "campaign"
    _, documents = plan._plan_documents(request, root, planner=plan._PlannerVersion.BEFORE_OFFLINE_HARDWARE)
    for relative, contents in documents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    spec = yaml.safe_load((PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml").read_text())
    spec["node"]["num_gpus_per_node"] = 6  # ceil(16/6)=3 nodes cannot divide TP16.
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(sdk)])
    assert plan.check_plan(request, root, for_collection=True) == root / "systems/b200_sxm.yaml"
