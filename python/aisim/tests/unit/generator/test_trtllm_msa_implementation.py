# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3 x TRT-LLM SM100-family deployments must prescribe the msa
(fmha_sm100) sparse-attention implementation: rc23 serving defaults to the
Triton reference, while the shipped SM100/103 perf tables are collected with
implementation="msa" — the emitted engine config makes deployments run
exactly the configuration the data represents (PR #1507 review 4969690316).
Non-MSA models and non-SM100 systems must NOT carry the block."""

from __future__ import annotations

import pytest
import yaml

from aisim.generator.api import generate_backend_artifacts
from aisim.generator.utils import msa_sparse_algorithm, msa_sparse_implementation

pytestmark = pytest.mark.unit

_BACKEND_VERSION = "1.3.0rc23"


def _params(model_cfg: dict) -> dict:
    return {
        "ServiceConfig": {
            "model_path": "MiniMaxAI/MiniMax-M3",
            "served_model_path": "MiniMaxAI/MiniMax-M3",
            "served_model_name": "MiniMax-M3",
            "include_frontend": True,
        },
        "K8sConfig": {"name_prefix": "test", "k8s_namespace": "default"},
        "DynConfig": {"mode": "agg"},
        "WorkerConfig": {"agg_workers": 1, "agg_gpus_per_worker": 8},
        "NodeConfig": {"num_gpus_per_node": 8},
        "SlaConfig": {"isl": 1024, "osl": 256},
        "ModelConfig": {"is_moe": True, "prefix": 0, **model_cfg},
        "BenchConfig": {},
        "params": {
            "agg": {
                "tensor_parallel_size": 8,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "moe_tensor_parallel_size": 1,
                "moe_expert_parallel_size": 8,
                "max_batch_size": 32,
                "max_num_tokens": 4096,
                "max_seq_len": 4096,
            },
        },
    }


def _engine_yaml(artifacts) -> dict:
    for name, content in artifacts.items():
        if "extra_engine_args" in name and "agg" in name:
            return yaml.safe_load(content)
    raise AssertionError(f"no agg engine args artifact in {sorted(artifacts)}")


def test_msa_implementation_rendered_when_the_model_config_sets_it():
    artifacts = generate_backend_artifacts(
        backend="trtllm",
        backend_version=_BACKEND_VERSION,
        params=_params({"msa_sparse_implementation": "msa"}),
    )
    engine = _engine_yaml(artifacts)
    assert engine.get("sparse_attention_config") == {"implementation": "msa"}


def test_no_sparse_block_without_the_model_config_field():
    artifacts = generate_backend_artifacts(
        backend="trtllm",
        backend_version=_BACKEND_VERSION,
        params=_params({}),
    )
    engine = _engine_yaml(artifacts)
    assert "sparse_attention_config" not in engine


@pytest.mark.parametrize(
    ("backend", "model", "system", "expected"),
    [
        ("trtllm", "MiniMaxAI/MiniMax-M3", "b200_sxm", "msa"),
        # The NVFP4 bundle carries the raw hub VL-wrapper architecture; the
        # prescription must cover both artifact forms of the same model.
        ("trtllm", "nvidia/MiniMax-M3-NVFP4", "b200_sxm", "msa"),
        ("trtllm", "MiniMaxAI/MiniMax-M3", "gb300", "msa"),
        ("trtllm", "MiniMaxAI/MiniMax-M3", "h200_sxm", None),  # SM90: Triton default
        ("trtllm", "MiniMaxAI/MiniMax-M3", "rtx_pro_6000_server", None),  # SM120
        ("trtllm", "deepseek-ai/DeepSeek-V3", "b200_sxm", None),  # non-MSA arch
        ("vllm", "MiniMaxAI/MiniMax-M3", "b200_sxm", None),  # trtllm-only knob
    ],
)
def test_msa_is_prescribed_only_for_m3_on_the_sm100_family(backend, model, system, expected):
    assert msa_sparse_implementation(backend, model, system) == expected


def test_naive_generator_carries_the_msa_prescription():
    """The naive entry point (`cli generate` path) must emit the
    MiniMax-M3/SM100-family prescription — otherwise a naive deployment runs
    the TRT-LLM default the perf rows do not represent (review 4972622548
    item 1)."""
    from aisim.generator.naive import build_naive_generator_params

    params = build_naive_generator_params(
        model_name="MiniMaxAI/MiniMax-M3",
        total_gpus=8,
        system_name="b200_sxm",
        backend_name="trtllm",
        mode="agg",
    )
    assert params["ModelConfig"]["msa_sparse_implementation"] == "msa"

    off_family = build_naive_generator_params(
        model_name="MiniMaxAI/MiniMax-M3",
        total_gpus=8,
        system_name="h200_sxm",
        backend_name="trtllm",
        mode="agg",
    )
    assert "msa_sparse_implementation" not in off_family["ModelConfig"]


@pytest.mark.parametrize("source", ["packaged", "sdk", "env", "frozen"])
def test_naive_m3_explicit_version_renders_with_cold_offline_cache(tmp_path, monkeypatch, source):
    from aisim.generator.naive import build_naive_generator_params
    from aisim_core.sdk import perf_database

    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    spec = {"gpu": {"mem_capacity": 200_000_000_000, "sm_version": 90}, "node": {"num_gpus_per_node": 4}}
    (tmp_path / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
    if source == "sdk":
        monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(tmp_path)])
    elif source == "env":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    params = build_naive_generator_params(
        model_name="MiniMaxAI/MiniMax-M3",
        total_gpus=8,
        system_name="b200_sxm",
        backend_name="trtllm",
        backend_version=_RC29,
        **({"system_spec": spec} if source == "frozen" else {}),
    )
    artifacts = generate_backend_artifacts(backend="trtllm", backend_version=_RC29, params=params)
    expected = {"algorithm": "minimax_m3"}
    if source == "packaged":
        expected["implementation"] = "msa"
    assert _engine_yaml(artifacts)["sparse_attention_config"] == expected
    assert params["NodeConfig"]["num_gpus_per_node"] == (8 if source == "packaged" else 4)
    assert not (tmp_path / "empty-cache").exists()


@pytest.mark.parametrize("source", ["sdk", "env", "frozen"])
@pytest.mark.parametrize("sm_version", [None, 100])
def test_m3_sizing_override_requires_sm_for_kernel_selection(tmp_path, monkeypatch, source, sm_version):
    from aisim.generator.naive import build_naive_generator_params
    from aisim_core.sdk import perf_database

    spec = {"gpu": {"mem_capacity": 192 << 30}, "node": {"num_gpus_per_node": 8}}
    if sm_version is not None:
        spec["gpu"]["sm_version"] = sm_version
    (tmp_path / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(tmp_path)] if source == "sdk" else None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    if source == "env":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))

    def build():
        return build_naive_generator_params(
            "MiniMaxAI/MiniMax-M3",
            8,
            "b200_sxm",
            "trtllm",
            backend_version=_BACKEND_VERSION,
            **({"system_spec": spec} if source == "frozen" else {}),
        )

    if sm_version is None:
        with pytest.raises(ValueError, match="requires gpu.sm_version"):
            build()
    else:
        artifacts = generate_backend_artifacts(backend="trtllm", backend_version=_BACKEND_VERSION, params=build())
        assert _engine_yaml(artifacts)["sparse_attention_config"] == {"implementation": "msa"}


# --- rc29: sparse_attention_config.algorithm (required on every SM) ---------------------
_RC29 = "1.3.0rc29"


@pytest.mark.parametrize("sm_version", [90, 100, 103])
@pytest.mark.parametrize("cache_change", ["edited", "evicted"])
def test_saved_scored_m3_candidate_freezes_hardware_facts(tmp_path, monkeypatch, sm_version, cache_change):
    import json
    from dataclasses import asdict
    from types import SimpleNamespace

    from aisim.generator.api import generate_from_request
    from aisim.generator.request import ModelFacts, from_sweeper_candidate
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver
    from aisim_core.sdk import RustForwardPassPerfModel

    from .test_sweeper_request import _agg_candidate

    hardware = tmp_path / "b200_sxm.yaml"
    hardware.write_text(
        yaml.safe_dump(
            {"gpu": {"mem_capacity": 200000000000, "sm_version": sm_version}, "node": {"num_gpus_per_node": 8}}
        )
    )
    monkeypatch.setattr(
        "aisim_core.sdk.utils.get_model_config_from_model_path", lambda _: {"architecture": "MiniMaxM3ForCausalLM"}
    )
    candidate = _agg_candidate(
        model_name="example/synthetic-m3", backend="trtllm", backend_version=_RC29, hardware_sku="b200_sxm", adapters={}
    )
    resolver = ForwardPassEstimatorResolver(
        SearchSpace(
            model_name="example/synthetic-m3", hardware_sku="b200_sxm", backend=["trtllm"], backend_version=_RC29
        )
    )
    request = resolver._request(candidate["config"], "agg")
    normalized = RustForwardPassPerfModel.normalize_config(request)
    resolved = {**normalized, "systems_paths": [str(tmp_path)]}
    diagnostics = {"readiness": "ready", "provenance": {"config": resolved, "selected_systems_root": str(tmp_path)}}
    monkeypatch.setattr(
        RustForwardPassPerfModel,
        "best_available",
        lambda _: SimpleNamespace(
            diagnostics=lambda: diagnostics, gpu_sm_version=lambda: sm_version, close=lambda: None
        ),
    )
    estimator = resolver._resolve(request, "agg")
    assert estimator.hardware_facts == {"sm_version": sm_version}
    candidate["config"]["forward_pass_estimators"] = {"agg": asdict(estimator)}
    # A serialized candidate is rendered in a later process, after its scoring cache changes.
    candidate = json.loads(json.dumps(candidate))
    if cache_change == "evicted":
        hardware.unlink()
    else:
        hardware.write_text("gpu: {sm_version: 90}\n")
    from aisim_core.sdk import perf_database

    perf_database._load_system_spec_from_paths.cache_clear()
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 4000, "osl": 1000},
        model_facts=ModelFacts(is_moe=True, architecture="MiniMaxM3ForCausalLM"),
        generator_overrides={"K8sConfig": {"k8s_image": "example/trtllm:1.3.0rc29"}},
    )
    expected = {"algorithm": "minimax_m3", **({"implementation": "msa"} if sm_version in (100, 103) else {})}
    assert _engine_yaml(generate_from_request(request))["sparse_attention_config"] == expected


@pytest.mark.parametrize(("cached_sm", "selected_sm"), [(100, 90), (90, 100)])
def test_saved_m3_candidate_uses_native_sm_despite_older_python_cache(tmp_path, cached_sm, selected_sm):
    import json
    from dataclasses import asdict
    from pathlib import Path

    from aisim.generator.api import generate_from_request
    from aisim.generator.request import ModelFacts, from_sweeper_candidate
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    from .test_sweeper_request import _agg_candidate

    # Tiny synthetic geometry exercises native construction, not MiniMax accuracy.
    model = tmp_path / "synthetic-m3"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MiniMaxM3ForCausalLM"],
                "torch_dtype": "bfloat16",
                "num_hidden_layers": 1,
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "moe_intermediate_size": 256,
                "vocab_size": 1024,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_local_experts": 8,
                "num_experts_per_tok": 2,
                "max_position_embeddings": 8192,
            }
        )
    )
    hardware = tmp_path / "h100_sxm.yaml"
    spec = yaml.safe_load((Path(perf_database.__file__).parents[1] / "systems/h100_sxm.yaml").read_text())
    spec["gpu"]["sm_version"] = cached_sm
    hardware.write_text(yaml.safe_dump(spec))
    perf_database._load_system_spec_from_paths.cache_clear()
    assert perf_database.load_system_spec("h100_sxm", systems_paths=[str(tmp_path)])["gpu"]["sm_version"] == cached_sm
    spec["gpu"]["sm_version"] = selected_sm
    hardware.write_text(yaml.safe_dump(spec))

    space = SearchSpace(
        model_name=str(model),
        hardware_sku="h100_sxm",
        backend=["trtllm"],
        backend_version=_RC29,
        systems_paths=[str(tmp_path)],
        database_mode="SOL",
        estimation_mode="op_level",
    )
    candidate = _agg_candidate(
        model_name=str(model), backend="trtllm", backend_version=_RC29, hardware_sku="h100_sxm", moe_tp=2, adapters={}
    )
    resolver = ForwardPassEstimatorResolver(space)
    request = resolver._request(candidate["config"], "agg")
    native = RustForwardPassPerfModel.best_available(request)
    try:
        assert native.gpu_sm_version() == selected_sm
        # The model's owned hardware must also survive edits after construction.
        hardware.write_text("gpu: [")
        assert native.gpu_sm_version() == selected_sm
    finally:
        native.close()
    hardware.write_text(yaml.safe_dump(spec))
    estimator = resolver.resolve_candidate(candidate["config"])["agg"]
    assert estimator.hardware_facts == {"sm_version": selected_sm}
    candidate["config"]["forward_pass_estimators"] = {"agg": asdict(estimator)}
    candidate = json.loads(json.dumps(candidate))
    hardware.unlink()
    perf_database._load_system_spec_from_paths.cache_clear()
    rendered = from_sweeper_candidate(
        candidate,
        workload={"isl": 4000, "osl": 1000},
        model_facts=ModelFacts(is_moe=True, architecture="MiniMaxM3ForCausalLM"),
        generator_overrides={"K8sConfig": {"k8s_image": "example/trtllm:1.3.0rc29"}},
    )
    expected = {"algorithm": "minimax_m3"}
    if selected_sm == 100:
        expected["implementation"] = "msa"
    assert _engine_yaml(generate_from_request(rendered))["sparse_attention_config"] == expected


@pytest.mark.parametrize("ambient_sm", [None, 90])
def test_scored_m3_candidate_keeps_kernel_selection_with_ambient_hardware(tmp_path, monkeypatch, ambient_sm):
    from aisim.generator.api import generate_from_request
    from aisim.generator.request import ModelFacts, from_sweeper_candidate
    from aisim_core.sdk import perf_database

    from .test_sweeper_request import _agg_candidate

    selected = tmp_path / "scoring"
    selected.mkdir()
    (selected / "b200_sxm.yaml").write_text(
        "gpu: {mem_capacity: 200000000000, sm_version: 100}\nnode: {num_gpus_per_node: 8}\n"
    )
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    spec = {"gpu": {"mem_capacity": 80 * 1024**3}, "node": {"num_gpus_per_node": 4}}
    if ambient_sm is not None:
        spec["gpu"]["sm_version"] = ambient_sm
    (ambient / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(ambient))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(ambient)])
    # Kernel selection needs only the architecture; this test does not claim
    # checkpoint geometry or measure MiniMax performance.
    monkeypatch.setattr(
        "aisim_core.sdk.utils.get_model_config_from_model_path", lambda _: {"architecture": "MiniMaxM3ForCausalLM"}
    )
    candidate = _agg_candidate(
        model_name="example/synthetic-m3", backend="trtllm", backend_version=_RC29, hardware_sku="b200_sxm", adapters={}
    )
    candidate["config"]["forward_pass_estimators"] = {"agg": {"config": {"systems_paths": [str(selected)]}}}
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 4000, "osl": 1000},
        model_facts=ModelFacts(is_moe=True, architecture="MiniMaxM3ForCausalLM"),
        generator_overrides={"K8sConfig": {"k8s_image": "example/trtllm:1.3.0rc29"}},
    )
    assert _engine_yaml(generate_from_request(request))["sparse_attention_config"] == {
        "algorithm": "minimax_m3",
        "implementation": "msa",
    }


def test_rc29_template_renders_algorithm_for_m3_without_implementation():
    """SM90 M3 (no fmha_sm100 prescription) still needs algorithm=minimax_m3 at rc29."""
    artifacts = generate_backend_artifacts(
        backend="trtllm", backend_version=_RC29, params=_params({"msa_sparse_algorithm": "minimax_m3"})
    )
    assert _engine_yaml(artifacts).get("sparse_attention_config") == {"algorithm": "minimax_m3"}


def test_rc29_template_renders_both_keys_on_sm100():
    artifacts = generate_backend_artifacts(
        backend="trtllm",
        backend_version=_RC29,
        params=_params({"msa_sparse_algorithm": "minimax_m3", "msa_sparse_implementation": "msa"}),
    )
    assert _engine_yaml(artifacts).get("sparse_attention_config") == {
        "algorithm": "minimax_m3",
        "implementation": "msa",
    }


def test_rc23_template_ignores_the_algorithm_key():
    """Prior template untouched: rc23 never read `algorithm`, so it must not appear."""
    artifacts = generate_backend_artifacts(
        backend="trtllm", backend_version=_BACKEND_VERSION, params=_params({"msa_sparse_algorithm": "minimax_m3"})
    )
    assert "sparse_attention_config" not in _engine_yaml(artifacts)


@pytest.mark.parametrize(
    ("backend", "model", "expected"),
    [
        ("trtllm", "MiniMaxAI/MiniMax-M3", "minimax_m3"),
        ("trtllm", "nvidia/MiniMax-M3-NVFP4", "minimax_m3"),
        ("trtllm", "deepseek-ai/DeepSeek-V3", None),
        ("sglang", "MiniMaxAI/MiniMax-M3", None),
    ],
)
def test_algorithm_prescription_is_architecture_keyed_and_trtllm_only(backend, model, expected):
    assert msa_sparse_algorithm(backend, model) == expected


def test_naive_generator_carries_the_algorithm_on_every_system():
    from aisim.generator.naive import build_naive_generator_params

    for system in ("b200_sxm", "h200_sxm"):
        params = build_naive_generator_params(
            model_name="MiniMaxAI/MiniMax-M3", total_gpus=8, system_name=system, backend_name="trtllm", mode="agg"
        )
        assert params["ModelConfig"]["msa_sparse_algorithm"] == "minimax_m3"


@pytest.mark.parametrize("source", ["sdk", "env"])
@pytest.mark.parametrize("sm_version", [90, 100])
def test_optimized_m3_uses_the_same_selected_hardware_as_naive(tmp_path, monkeypatch, source, sm_version):
    from aisim.generator.api import generate_from_request
    from aisim.generator.naive import build_naive_generator_params
    from aisim.generator.request import ModelFacts, from_sweeper_candidate
    from aisim_core.sdk import perf_database

    from .test_sweeper_request import _agg_candidate

    spec = {"gpu": {"mem_capacity": 200_000_000_000, "sm_version": sm_version}, "node": {"num_gpus_per_node": 8}}
    (tmp_path / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(tmp_path)] if source == "sdk" else None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    if source == "env":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: pytest.fail("opened operation data"))
    expected = "msa" if sm_version == 100 else None
    naive = build_naive_generator_params("MiniMaxAI/MiniMax-M3", 8, "b200_sxm", "trtllm", backend_version=_RC29)
    assert naive["ModelConfig"].get("msa_sparse_implementation") == expected
    request = from_sweeper_candidate(
        _agg_candidate(
            model_name="MiniMaxAI/MiniMax-M3",
            backend="trtllm",
            backend_version=_RC29,
            hardware_sku="b200_sxm",
            moe_ep=2,
            adapters={},
        ),
        workload={"isl": 4000, "osl": 1000},
        model_facts=ModelFacts(is_moe=True, architecture="MiniMaxM3ForCausalLM"),
        generator_overrides={"K8sConfig": {"k8s_image": "example/trtllm:1.3.0rc29"}},
    )
    assert _engine_yaml(generate_from_request(request))["sparse_attention_config"] == {
        "algorithm": "minimax_m3",
        **({"implementation": expected} if expected else {}),
    }


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("roots_field", ["global", "role", "resolved", "resolved-default"])
@pytest.mark.parametrize("sm_version", [90, 100, 103])
def test_m3_candidate_render_uses_its_hardware_roots(tmp_path, monkeypatch, mode, roots_field, sm_version):
    from aisim.generator.api import generate_from_request
    from aisim.generator.request import ModelFacts, from_sweeper_candidate
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    from .test_sweeper_request import _agg_candidate, _disagg_candidate

    selected, ambient = tmp_path / "selected", tmp_path / "ambient"
    for directory, sm in ((selected, sm_version), (ambient, 100 if sm_version == 90 else 90)):
        directory.mkdir()
        spec = yaml.safe_load((PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml").read_text())
        spec["gpu"]["sm_version"] = sm
        (directory / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(ambient)])
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(ambient))
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: pytest.fail("opened operation data"))
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="MiniMaxAI/MiniMax-M3", backend="trtllm", backend_version=_RC29, hardware_sku="b200_sxm", adapters={}
    )
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    config = candidate["config"]
    config["systems_paths"] = [str(selected if roots_field == "global" else ambient)]
    if roots_field == "role":
        config.update({f"{role}_systems_paths": [str(selected)] for role in roles})
    elif roots_field.startswith("resolved"):
        config["forward_pass_estimators"] = {role: {"config": {"systems_paths": [str(selected)]}} for role in roles}
        if roots_field == "resolved-default":
            from aisim_core.data import default_systems

            monkeypatch.setattr(default_systems, "resolved_default_systems_path", lambda: str(selected))
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 4000, "osl": 1000},
        model_facts=ModelFacts(is_moe=True, architecture="MiniMaxM3ForCausalLM"),
        generator_overrides={"K8sConfig": {"k8s_image": "example/trtllm:1.3.0rc29"}},
    )
    engines = [
        yaml.safe_load(content)
        for name, content in generate_from_request(request).items()
        if "extra_engine_args" in name and name.endswith(".yaml")
    ]
    assert len(engines) == len(roles)
    for engine in engines:
        assert engine["sparse_attention_config"] == {
            "algorithm": "minimax_m3",
            **({"implementation": "msa"} if sm_version in (100, 103) else {}),
        }


def test_m3_candidate_refuses_conflicting_role_implementations(tmp_path):
    from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    from .test_sweeper_request import _disagg_candidate

    roots = {}
    for role, sm in (("prefill", 100), ("decode", 90)):
        directory = tmp_path / role
        directory.mkdir()
        spec = yaml.safe_load((PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml").read_text())
        spec["gpu"]["sm_version"] = sm
        (directory / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
        roots[f"{role}_systems_paths"] = [str(directory)]
    candidate = _disagg_candidate(
        model_name="MiniMaxAI/MiniMax-M3", backend_version=_RC29, hardware_sku="b200_sxm", **roots
    )
    with pytest.raises(SweeperCandidateError, match="different sparse-attention implementations"):
        from_sweeper_candidate(
            candidate,
            workload={"isl": 4000, "osl": 1000},
            model_facts=ModelFacts(is_moe=True, architecture="MiniMaxM3ForCausalLM"),
        )


@pytest.mark.parametrize(
    ("mode", "hardware"),
    [
        ("agg", "missing"),
        ("agg", "missing-no-override"),
        ("agg", "frozen"),
        ("agg", "invalid"),
        ("agg", "empty-file"),
        ("agg", "malformed-file"),
        ("disagg", "missing"),
        ("disagg", "missing-no-override"),
        ("disagg", "frozen"),
        ("disagg", "invalid"),
        ("disagg", "empty-file"),
        ("disagg", "malformed-file"),
        ("disagg", "conflicting"),
    ],
)
def test_legacy_m3_candidate_explicit_implementation_with_missing_hardware(tmp_path, monkeypatch, mode, hardware):
    from aisim.generator.api import generate_from_request
    from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate

    from .test_sweeper_request import _agg_candidate, _disagg_candidate

    # Kernel selection needs only the architecture, not a private checkpoint configuration.
    monkeypatch.setattr(
        "aisim_core.sdk.utils.get_model_config_from_model_path", lambda _: {"architecture": "MiniMaxM3ForCausalLM"}
    )
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="example/synthetic-m3",
        backend="trtllm",
        backend_version=_RC29,
        hardware_sku="b200_sxm",
        systems_paths=[str(tmp_path / "removed-scoring-root")],
        adapters={},
    )
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    if hardware.endswith("-file"):
        root = tmp_path / "removed-scoring-root"
        root.mkdir()
        (root / "b200_sxm.yaml").write_text("" if hardware == "empty-file" else "gpu: [")
    elif not hardware.startswith("missing"):
        candidate["config"]["forward_pass_estimators"] = {
            role: {"hardware_facts": {} if hardware == "invalid" else {"sm_version": 100}} for role in roles
        }
        if hardware == "conflicting":
            # A retained non-SM100 role conflicts with the override used for a missing role.
            candidate["config"]["forward_pass_estimators"][roles[0]]["hardware_facts"] = {"sm_version": 90}
            candidate["config"]["forward_pass_estimators"]["decode"].pop("hardware_facts")
    overrides = {
        "ModelConfig": {"msa_sparse_implementation": "msa"},
        "K8sConfig": {"k8s_image": "example/trtllm:1.3.0rc29"},
    }
    if hardware == "missing-no-override":
        overrides.pop("ModelConfig")

    def request():
        return from_sweeper_candidate(
            candidate,
            workload={"isl": 4000, "osl": 1000},
            model_facts=ModelFacts(is_moe=True, architecture="MiniMaxM3ForCausalLM"),
            generator_overrides=overrides,
        )

    if hardware in {"invalid", "missing-no-override", "empty-file"}:
        with pytest.raises(ValueError, match="requires gpu.sm_version"):
            request()
    elif hardware == "malformed-file":
        with pytest.raises(ValueError, match="invalid hardware YAML.*b200_sxm.yaml") as error:
            request()
        assert isinstance(error.value.__cause__, yaml.YAMLError)
    elif hardware == "conflicting":
        with pytest.raises(SweeperCandidateError, match="different sparse-attention implementations"):
            request()
    else:
        artifacts = generate_from_request(request())
        engines = [
            yaml.safe_load(content)
            for name, content in artifacts.items()
            if "extra_engine_args" in name and name.endswith(".yaml")
        ]
        assert len(engines) == len(roles)
        assert all(
            engine["sparse_attention_config"] == {"algorithm": "minimax_m3", "implementation": "msa"}
            for engine in engines
        )
