# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prefill CP / decode CP rendering through the generator.

Covers the single decision point (``generator/context_parallel.py``), the
rule + mapping + versioned-template chain from a Sweeper candidate and from
complete worker parameters, and the FPM world-size check.
"""

from __future__ import annotations

import copy
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import FileSystemLoader

from aisim.fpm_contract import FPM_RUN_SCRIPT_FILENAME
from aisim.generator.api import generate_backend_artifacts, generate_from_request
from aisim.generator.context_parallel import (
    ContextParallelUnsupportedError,
    context_parallel_params,
    cp_strategy_for,
)
from aisim.generator.jinja_env import text_environment
from aisim.generator.rendering.engine import render_backend_templates
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate

from .test_fpm_artifacts import _params as _fpm_params
from .test_sweeper_request import _agg_candidate, _cli_flag_value, _disagg_candidate

pytestmark = pytest.mark.unit

_TEMPLATE_ROOT = Path(__file__).resolve().parents[3] / "src" / "aisim" / "generator" / "config" / "backend_templates"
_WORKLOAD = {"isl": 4096, "osl": 512}


def _flags(cli_args: str) -> list[str]:
    return shlex.split(cli_args)


def _render_template(backend: str, name: str, **context) -> str:
    env = text_environment(loader=FileSystemLoader(str(_TEMPLATE_ROOT / backend)))
    return env.get_template(name).render(**context)


# --------------------------------------------------------------------------- #
# The decision point
# --------------------------------------------------------------------------- #


def test_both_knobs_at_one_render_nothing():
    assert context_parallel_params(backend="vllm", backend_version="0.20.1") == {}
    assert context_parallel_params(backend="trtllm", backend_version="1.3.0rc14") == {}


def test_decode_cp_alone_renders_only_its_own_knob():
    params = context_parallel_params(backend="vllm", backend_version="0.20.1", decode_context_parallel_size=8)
    assert params == {"decode_context_parallel_size": 8}


@pytest.mark.parametrize(
    ("backend", "version", "kwargs", "expected"),
    [
        # vLLM floors are the first cli_args template that renders the flags (0.14.1),
        # not the framework release that introduced them.
        ("vllm", "0.14.1", {"context_parallel_size": 2}, {"context_parallel_size": 2}),
        ("vllm", "0.14.1", {"decode_context_parallel_size": 4}, {"decode_context_parallel_size": 4}),
        (
            "vllm",
            "0.19.0",
            {"decode_context_parallel_size": 4, "dcp_comm_backend": "a2a"},
            {"decode_context_parallel_size": 4, "dcp_comm_backend": "a2a"},
        ),
        (
            "sglang",
            "0.5.15",
            {"context_parallel_size": 2, "architecture": "Qwen3ForCausalLM"},
            {"context_parallel_size": 2, "cp_strategy": "zigzag"},
        ),
        ("sglang", "0.5.15", {"decode_context_parallel_size": 2}, {"decode_context_parallel_size": 2}),
        (
            "sglang",
            "0.5.17",
            {"decode_context_parallel_size": 2, "dcp_comm_backend": "fi_a2a"},
            {"decode_context_parallel_size": 2, "dcp_comm_backend": "fi_a2a"},
        ),
    ],
)
def test_minimum_versions_are_inclusive(backend, version, kwargs, expected):
    assert context_parallel_params(backend=backend, backend_version=version, **kwargs) == expected


@pytest.mark.parametrize(
    ("backend", "version", "kwargs", "needle"),
    [
        ("vllm", "0.13.0", {"context_parallel_size": 2}, ">= 0.14.1"),
        ("vllm", "0.12.0", {"decode_context_parallel_size": 2}, ">= 0.14.1"),
        # 0.18.0 has the flag upstream but floor-matches the 0.16.0 template, which
        # does not render it; the floor is the first template that does.
        ("vllm", "0.18.0", {"decode_context_parallel_size": 2, "dcp_comm_backend": "a2a"}, ">= 0.19.0"),
        ("sglang", "0.5.14", {"context_parallel_size": 2}, ">= 0.5.15"),
        ("sglang", "0.5.11", {"decode_context_parallel_size": 2}, ">= 0.5.15"),
        ("sglang", "0.5.16", {"decode_context_parallel_size": 2, "dcp_comm_backend": "a2a"}, ">= 0.5.17"),
        ("trtllm", "1.3.0rc14", {"decode_context_parallel_size": 2}, "Helix"),
        ("trtllm", "1.3.0rc14", {"context_parallel_size": 2}, "no launch flag"),
        ("vllm", None, {"decode_context_parallel_size": 2}, "parseable"),
    ],
)
def test_unsupported_backend_or_version_fails_loudly(backend, version, kwargs, needle):
    with pytest.raises(ContextParallelUnsupportedError, match=needle):
        context_parallel_params(backend=backend, backend_version=version, **kwargs)


def test_dcp_comm_backend_is_validated_per_backend():
    with pytest.raises(ContextParallelUnsupportedError, match="not a vllm choice"):
        context_parallel_params(
            backend="vllm", backend_version="0.20.1", decode_context_parallel_size=2, dcp_comm_backend="fi_a2a"
        )
    with pytest.raises(ContextParallelUnsupportedError, match="needs decode_context_parallel_size > 1"):
        context_parallel_params(backend="vllm", backend_version="0.20.1", dcp_comm_backend="a2a")


@pytest.mark.parametrize("knob", ["context_parallel_size", "decode_context_parallel_size"])
@pytest.mark.parametrize("bad", ["invalid", 2.5, True, 0])
def test_malformed_sizes_are_rejected_not_coerced(knob, bad):
    # A malformed value is rejected, never coerced into another topology.
    with pytest.raises(ContextParallelUnsupportedError, match="must be a positive integer"):
        context_parallel_params(backend="sglang", backend_version="0.5.17", **{knob: bad})


@pytest.mark.parametrize(
    ("architecture", "family", "expected"),
    [
        ("Qwen3ForCausalLM", None, "zigzag"),
        ("DeepseekV3ForCausalLM", "DEEPSEEK", "zigzag"),
        ("DeepseekV32ForCausalLM", None, "interleave"),
        ("GlmMoeDsaForCausalLM", None, "interleave"),
        (None, "DEEPSEEKV32", "interleave"),
    ],
)
def test_sglang_cp_strategy_follows_dsa(architecture, family, expected):
    assert cp_strategy_for(architecture, family) == expected


# --------------------------------------------------------------------------- #
# Versioned templates
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("version", ["0.14.1", "0.16.0", "0.19.0", "0.20.1"])
def test_vllm_templates_render_both_cp_flags(version):
    out = _render_template(
        "vllm",
        f"cli_args.{version}.j2",
        vllm={"tensor-parallel-size": 8, "prefill-context-parallel-size": 2, "decode-context-parallel-size": 8},
        speculative_config={},
    )
    tokens = _flags(out)
    assert _cli_flag_value(out, "--prefill-context-parallel-size") == "2"
    assert _cli_flag_value(out, "--decode-context-parallel-size") == "8"
    assert "--dcp-comm-backend" not in tokens


@pytest.mark.parametrize(("version", "rendered"), [("0.16.0", False), ("0.19.0", True), ("0.20.1", True)])
def test_vllm_dcp_comm_backend_only_from_0_19_template(version, rendered):
    out = _render_template(
        "vllm",
        f"cli_args.{version}.j2",
        vllm={"decode-context-parallel-size": 8, "dcp-comm-backend": "a2a"},
        speculative_config={},
    )
    assert ("--dcp-comm-backend" in _flags(out)) is rendered


@pytest.mark.parametrize("version", ["0.5.15", "0.5.17"])
def test_sglang_templates_render_prefill_and_decode_cp(version):
    out = _render_template(
        "sglang",
        f"cli_args.{version}.j2",
        sglang={
            "tensor-parallel-size": 8,
            "attn-cp-size": 4,
            "cp-strategy": "zigzag",
            "dcp-size": 2,
            "dcp-comm-backend": "a2a",
        },
    )
    tokens = _flags(out)
    assert "--enable-prefill-cp" in tokens
    assert _cli_flag_value(out, "--attn-cp-size") == "4"
    assert _cli_flag_value(out, "--cp-strategy") == "zigzag"
    assert _cli_flag_value(out, "--dcp-size") == "2"
    assert ("--dcp-comm-backend" in tokens) is (version == "0.5.17")


# --------------------------------------------------------------------------- #
# Sweeper candidate path (rule + mapping + template, per backend)
# --------------------------------------------------------------------------- #


def test_vllm_agg_decode_cp_renders_flag_without_extra_gpus():
    candidate = _agg_candidate(tp=8, replicas=1, used_gpus=8, dcp=8)
    request = from_sweeper_candidate(
        candidate,
        workload=_WORKLOAD,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
    )
    assert request.topology.roles["agg"].extra["gpus_per_worker"] == 8
    assert request.topology.roles["agg"].extra["decode_context_parallel_size"] == 8

    cli = generate_from_request(request)["cli_args_agg"]
    assert _cli_flag_value(cli, "--tensor-parallel-size") == "8"
    assert _cli_flag_value(cli, "--decode-context-parallel-size") == "8"
    assert "--prefill-context-parallel-size" not in _flags(cli)


def test_vllm_agg_prefill_cp_multiplies_worker_gpus():
    candidate = _agg_candidate(tp=2, replicas=4, used_gpus=16, cp=2)
    request = from_sweeper_candidate(
        candidate,
        workload=_WORKLOAD,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
    )
    assert request.topology.roles["agg"].extra["gpus_per_worker"] == 4

    artifacts = generate_from_request(request)
    cli = artifacts["cli_args_agg"]
    # vLLM's PCP expands the world size; TP stays the weight shard.
    assert _cli_flag_value(cli, "--tensor-parallel-size") == "2"
    assert _cli_flag_value(cli, "--prefill-context-parallel-size") == "2"
    assert "--decode-context-parallel-size" not in _flags(cli)


def test_vllm_prefill_cp_gpu_mismatch_is_rejected():
    # used_gpus still counts tp*replicas only: the candidate is inconsistent.
    candidate = _agg_candidate(tp=2, replicas=4, used_gpus=8, cp=2)
    with pytest.raises(SweeperCandidateError):
        from_sweeper_candidate(candidate, workload=_WORKLOAD, model_facts=ModelFacts(is_moe=False))


def test_vllm_too_old_for_prefill_cp_is_rejected():
    candidate = _agg_candidate(backend_version="0.11.0", tp=2, replicas=4, used_gpus=16, cp=2)
    with pytest.raises(SweeperCandidateError, match=">= 0.14.1"):
        from_sweeper_candidate(candidate, workload=_WORKLOAD, model_facts=ModelFacts(is_moe=False))


def _sglang_dense_disagg(**overrides):
    base = {
        "model_name": "Qwen/Qwen3-32B-FP8",
        "backend": "sglang",
        "backend_version": "0.5.16",
        "prefill_tp": 2,
        "prefill_moe_tp": 1,
        "prefill_moe_ep": 1,
        "prefill_replicas": 1,
        "prefill_cp": 4,
        "decode_tp": 4,
        "decode_moe_tp": 1,
        "decode_moe_ep": 1,
        "decode_replicas": 1,
        "decode_dcp": 4,
        "used_gpus": 12,
        # The shared disagg fixture carries a TRT-LLM-only KVBM adapter.
        "adapters": {"dynamo.router": {"mode": "kv"}},
    }
    base.update(overrides)
    return _disagg_candidate(**base)


def test_sglang_disagg_folds_prefill_cp_into_tp_and_stripes_decode():
    request = from_sweeper_candidate(
        _sglang_dense_disagg(),
        workload=_WORKLOAD,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
    )
    prefill = request.topology.roles["prefill"].extra
    decode = request.topology.roles["decode"].extra
    assert prefill["gpus_per_worker"] == 8
    assert prefill["context_parallel_size"] == 4
    assert prefill["cp_strategy"] == "zigzag"
    assert decode["gpus_per_worker"] == 4
    assert decode["decode_context_parallel_size"] == 4

    artifacts = generate_from_request(request)
    p_cli = artifacts["cli_args_prefill"]
    d_cli = artifacts["cli_args_decode"]
    # SGLang's attention-CP ranks live inside --tp: tp(2) x cp(4) -> 8.
    assert _cli_flag_value(p_cli, "--tensor-parallel-size") == "8"
    assert "--enable-prefill-cp" in _flags(p_cli)
    assert _cli_flag_value(p_cli, "--attn-cp-size") == "4"
    assert _cli_flag_value(p_cli, "--cp-strategy") == "zigzag"
    assert "--dcp-size" not in _flags(p_cli)

    assert _cli_flag_value(d_cli, "--tensor-parallel-size") == "4"
    assert _cli_flag_value(d_cli, "--dcp-size") == "4"
    for flag in ("--enable-prefill-cp", "--attn-cp-size", "--cp-strategy"):
        assert flag not in _flags(d_cli)


def test_sglang_moe_prefill_cp_uses_moe_fold_and_interleave_for_dsa():
    candidate = _agg_candidate(
        model_name="deepseek-ai/DeepSeek-V3.2",
        backend="sglang",
        backend_version="0.5.16",
        hardware_sku="gb200",
        tp=1,
        moe_tp=1,
        moe_ep=8,
        cp=8,
        replicas=1,
        used_gpus=8,
    )
    request = from_sweeper_candidate(
        candidate,
        workload=_WORKLOAD,
        model_facts=ModelFacts(is_moe=True, architecture="DeepseekV32ForCausalLM"),
    )
    assert request.topology.roles["agg"].extra["cp_strategy"] == "interleave"

    cli = generate_from_request(request)["cli_args_agg"]
    # MoE: TP = moe_tp * moe_ep already equals the attention-group width; the
    # dense-only CP fold must not double it.
    assert _cli_flag_value(cli, "--tensor-parallel-size") == "8"
    assert _cli_flag_value(cli, "--attn-cp-size") == "8"
    assert _cli_flag_value(cli, "--cp-strategy") == "interleave"
    assert "--enable-prefill-cp" in _flags(cli)


def test_sglang_too_old_for_decode_cp_is_rejected():
    with pytest.raises(SweeperCandidateError, match=">= 0.5.15"):
        from_sweeper_candidate(
            _sglang_dense_disagg(backend_version="0.5.11"),
            workload=_WORKLOAD,
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        )


def test_trtllm_decode_cp_is_rejected():
    candidate = _disagg_candidate(decode_dcp=4)
    with pytest.raises(SweeperCandidateError, match="Helix"):
        from_sweeper_candidate(
            candidate,
            workload=_WORKLOAD,
            model_facts=ModelFacts(is_moe=True, architecture="DeepseekV3ForCausalLM"),
        )


def test_candidates_without_cp_columns_are_unchanged():
    request = from_sweeper_candidate(
        _agg_candidate(),
        workload=_WORKLOAD,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
    )
    extra = request.topology.roles["agg"].extra
    assert extra["gpus_per_worker"] == 2
    for key in ("context_parallel_size", "decode_context_parallel_size", "cp_strategy", "dcp_comm_backend"):
        assert key not in extra


# --------------------------------------------------------------------------- #
# SGLang GPU accounting under the MoE fold
# --------------------------------------------------------------------------- #


def _sglang_rule_params(*, is_moe: bool, rule: str | None = None, **agg) -> dict:
    params = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "moe_tensor_parallel_size": 1,
        "moe_expert_parallel_size": 1,
        "max_batch_size": 64,
    }
    params.update(agg)
    payload = {
        "params": {"agg": params},
        "ModelConfig": {"is_moe": is_moe, "prefix": 0, "nextn": 0},
        "SlaConfig": {"isl": 1024, "osl": 128},
        "DynConfig": {"mode": "agg"},
        "WorkerConfig": {"agg_workers": 1},
        "BenchConfig": {},
    }
    if rule is not None:
        payload["rule"] = rule
    return payload


def test_vllm_moe_fold_keeps_prefill_cp_ranks_out_of_tp():
    from aisim.generator.rendering.rule_engine import apply_rule_plugins

    # Sweeper candidate tp=8, dp=1, cp=2 with moe_tp=1 x moe_ep=16: the attention
    # width tp*dp*cp == moe_tp*moe_ep is 16 GPUs. vLLM's -pcp ranks are separate
    # from --tp, so the fold must yield --tp 8 and a 16-GPU worker, not --tp 16
    # with 32 GPUs.
    moe = apply_rule_plugins(
        _sglang_rule_params(
            is_moe=True,
            tensor_parallel_size=8,
            context_parallel_size=2,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=16,
        ),
        "vllm",
    )["params"]["agg"]
    assert moe["tensor_parallel_size"] == 8
    assert moe["gpus_per_worker"] == 16


@pytest.mark.parametrize("rule", [None, "benchmark"])
def test_sglang_moe_fold_does_not_count_attention_dp_twice(rule):
    from aisim.generator.rendering.rule_engine import apply_rule_plugins

    # DeepSeek-style DEP on SGLang: attention tp=1 x dp=8, experts moe_ep=8.
    # --tp is folded to moe_tp x moe_ep (8) and --dp partitions that --tp, so
    # the worker is 8 GPUs, not 8 x 8.
    moe = apply_rule_plugins(
        _sglang_rule_params(is_moe=True, rule=rule, data_parallel_size=8, moe_expert_parallel_size=8),
        "sglang",
    )["params"]["agg"]
    assert moe["tensor_parallel_size"] == 8
    assert moe["gpus_per_worker"] == 8

    # Dense attention-DP keeps the plain tp x pp x dp product.
    dense = apply_rule_plugins(
        _sglang_rule_params(is_moe=False, rule=rule, tensor_parallel_size=2, data_parallel_size=2),
        "sglang",
    )["params"]["agg"]
    assert dense["tensor_parallel_size"] == 2
    assert dense["gpus_per_worker"] == 4

    # MoE without moe_tp/moe_ep configured (no fold) behaves like dense.
    unfolded = apply_rule_plugins(
        _sglang_rule_params(
            is_moe=True,
            rule=rule,
            tensor_parallel_size=2,
            data_parallel_size=2,
            moe_tensor_parallel_size=None,
            moe_expert_parallel_size=None,
        ),
        "sglang",
    )["params"]["agg"]
    assert unfolded["gpus_per_worker"] == 4


@pytest.mark.parametrize("rule", [None, "benchmark"])
def test_trtllm_moe_fold_does_not_count_attention_dp_twice(rule):
    from aisim.generator.rendering.rule_engine import apply_rule_plugins

    # TRT-LLM attention DP: tp=1 x dp=2 with moe_tp=1 x moe_ep=2. The fold sets
    # --tp to moe_tp x moe_ep (2) and enable_attention_dp runs the two attention
    # ranks inside that --tp, so the worker is 2 GPUs, not 2 x 2.
    moe = apply_rule_plugins(
        _sglang_rule_params(is_moe=True, rule=rule, data_parallel_size=2, moe_expert_parallel_size=2),
        "trtllm",
    )["params"]["agg"]
    assert moe["tensor_parallel_size"] == 2
    assert moe["enable_attention_dp"] is True
    assert moe["gpus_per_worker"] == 2

    # DeepSeek-style DEP: attention dp=8, experts moe_ep=8 -> 8 GPUs; with pp=2 -> 16.
    dep = apply_rule_plugins(
        _sglang_rule_params(
            is_moe=True,
            rule=rule,
            data_parallel_size=8,
            pipeline_parallel_size=2,
            moe_expert_parallel_size=8,
        ),
        "trtllm",
    )["params"]["agg"]
    assert dep["tensor_parallel_size"] == 8
    assert dep["gpus_per_worker"] == 16

    # Dense models keep the plain tp x pp x dp product.
    dense = apply_rule_plugins(
        _sglang_rule_params(is_moe=False, rule=rule, tensor_parallel_size=2, data_parallel_size=2),
        "trtllm",
    )["params"]["agg"]
    assert dense["tensor_parallel_size"] == 2
    assert dense["enable_attention_dp"] is False
    assert dense["gpus_per_worker"] == 4

    # MoE without moe_tp/moe_ep configured (no fold) behaves like dense.
    unfolded = apply_rule_plugins(
        _sglang_rule_params(
            is_moe=True,
            rule=rule,
            tensor_parallel_size=2,
            data_parallel_size=2,
            moe_tensor_parallel_size=None,
            moe_expert_parallel_size=None,
        ),
        "trtllm",
    )["params"]["agg"]
    assert unfolded["gpus_per_worker"] == 4


# --------------------------------------------------------------------------- #
# Complete worker parameters (decision point + mapping + template)
# --------------------------------------------------------------------------- #


def _dense_agg_params(backend: str, backend_version: str, *, tp: int, **context_parallel) -> dict:
    """Generator parameters for one dense aggregated worker with validated CP knobs."""
    worker = {
        "tensor_parallel_size": tp,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "moe_tensor_parallel_size": 1,
        "moe_expert_parallel_size": 1,
        "max_batch_size": 64,
        "gpus_per_worker": tp,
    }
    worker.update(context_parallel_params(backend=backend, backend_version=backend_version, **context_parallel))
    return {
        "ServiceConfig": {
            "model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_name": "Qwen/Qwen3-32B-FP8",
            "include_frontend": True,
        },
        "K8sConfig": {"name_prefix": "test", "k8s_namespace": "default"},
        "DynConfig": {"mode": "agg"},
        "WorkerConfig": {"agg_workers": 1, "agg_gpus_per_worker": tp},
        "NodeConfig": {"num_gpus_per_node": 8},
        "SlaConfig": {"isl": 1024, "osl": 256},
        "ModelConfig": {"is_moe": False, "prefix": 0, "nextn": 0},
        "BenchConfig": {},
        "params": {"agg": worker},
    }


def test_sglang_decode_cp_comm_backend_renders_from_worker_params():
    # The Sweeper candidate carries no DCP communication backend, so the complete
    # path for that knob starts from worker parameters.
    params = _dense_agg_params(
        "sglang",
        "0.5.17",
        tp=4,
        decode_context_parallel_size=4,
        dcp_comm_backend="a2a",
        architecture="Qwen3ForCausalLM",
    )
    agg = params["params"]["agg"]
    assert agg["decode_context_parallel_size"] == 4
    assert agg["dcp_comm_backend"] == "a2a"
    assert "context_parallel_size" not in agg

    artifacts = generate_backend_artifacts(params, "sglang", backend_version="0.5.17", deployment_target="dynamo-j2")
    cli = artifacts["cli_args_agg"]
    assert _cli_flag_value(cli, "--tensor-parallel-size") == "4"
    assert _cli_flag_value(cli, "--dcp-size") == "4"
    assert _cli_flag_value(cli, "--dcp-comm-backend") == "a2a"


def test_vllm_renders_dcp_comm_backend_at_its_minimum_version():
    """Complete path at the floor: the accepted minimum for ``dcp_comm_backend``
    must select a template that renders it. 0.18.0 has the flag upstream but
    floor-matches cli_args.0.16.0.j2, which has no line for it, so the floor is
    0.19.0 and an 0.18.0 request is rejected rather than silently launched on
    the backend-default merge."""
    params = _dense_agg_params("vllm", "0.19.0", tp=8, decode_context_parallel_size=4, dcp_comm_backend="a2a")
    assert params["params"]["agg"]["dcp_comm_backend"] == "a2a"
    cli = generate_backend_artifacts(params, "vllm", backend_version="0.19.0", deployment_target="dynamo-j2")[
        "cli_args_agg"
    ]
    assert _cli_flag_value(cli, "--tensor-parallel-size") == "8"
    assert _cli_flag_value(cli, "--decode-context-parallel-size") == "4"
    assert _cli_flag_value(cli, "--dcp-comm-backend") == "a2a"

    with pytest.raises(ContextParallelUnsupportedError, match=">= 0.19.0"):
        _dense_agg_params("vllm", "0.18.0", tp=8, decode_context_parallel_size=4, dcp_comm_backend="a2a")


# --------------------------------------------------------------------------- #
# FPM target world-size check
# --------------------------------------------------------------------------- #


def _fpm_with(**agg_overrides) -> dict:
    params = copy.deepcopy(_fpm_params())
    params["params"]["agg"].update(agg_overrides)
    params["WorkerConfig"]["agg_gpus_per_worker"] = params["params"]["agg"]["gpus_per_worker"]
    return params


def _fpm_engine_command(run_sh: str) -> list[str]:
    line = next(line for line in run_sh.splitlines() if line.startswith("engine_command=("))
    return shlex.split(line[len("engine_command=(") : -1])


def test_fpm_counts_prefill_cp_in_world_size():
    params = _fpm_with(tensor_parallel_size=2, gpus_per_worker=4, context_parallel_size=2)
    artifacts = render_backend_templates(params, "vllm", version="0.20.1", deployment_target="fpm")
    command = _fpm_engine_command(artifacts[FPM_RUN_SCRIPT_FILENAME])
    assert command[command.index("--tensor-parallel-size") + 1] == "2"
    assert command[command.index("--prefill-context-parallel-size") + 1] == "2"


def test_fpm_decode_cp_adds_no_gpus():
    params = _fpm_with(tensor_parallel_size=4, gpus_per_worker=4, decode_context_parallel_size=4)
    artifacts = render_backend_templates(params, "vllm", version="0.20.1", deployment_target="fpm")
    command = _fpm_engine_command(artifacts[FPM_RUN_SCRIPT_FILENAME])
    assert command[command.index("--decode-context-parallel-size") + 1] == "4"
    assert "--prefill-context-parallel-size" not in command


def test_fpm_topology_check_multiplies_prefill_cp():
    from aisim.generator.builders.fpm_builder import _resolve_topology

    worker = SimpleNamespace(resources={"limits": {"gpu": "4"}}, multinode=None)
    context = {"NodeConfig": {"num_gpus_per_node": 8}}

    topology = _resolve_topology(
        context, worker, ["--tensor-parallel-size", "2", "--prefill-context-parallel-size", "2"]
    )
    assert topology["total_gpus"] == 4

    with pytest.raises(ValueError, match=r"pcp\(1\)"):
        _resolve_topology(context, worker, ["--tensor-parallel-size", "2"])

    # Decode CP reuses the TP ranks: it must not be counted.
    with pytest.raises(ValueError, match="does not match"):
        _resolve_topology(context, worker, ["--tensor-parallel-size", "2", "--decode-context-parallel-size", "2"])
