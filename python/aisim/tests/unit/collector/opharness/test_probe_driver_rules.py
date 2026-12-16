# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""probe_driver record rules: kernel-name normalization, the taxonomy
contract, and the orphan keep rule that framework-mode probes depend on."""

import importlib.util
import json
import shlex
import sys
from pathlib import Path

import pytest

from tests.private_configs import require_model_config

pytestmark = pytest.mark.unit

COMPONENTS = Path(__file__).resolve().parents[4] / "collector" / "opharness" / "components"


@pytest.fixture(scope="module")
def pd(tmp_path_factory):
    # the driver resolves its workspace from the env at import; point it at a
    # scratch dir so no archive/ is touched
    import os

    os.environ["AIS_PROBE_WORKSPACE"] = str(tmp_path_factory.mktemp("ws"))
    spec = importlib.util.spec_from_file_location("probe_driver", COMPONENTS / "probe_driver.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["probe_driver"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "raw, expected",
    [
        # Triton autotune tile suffix is not identity
        ("_matmul_ogs_NNT_bf16xbf16xmxfp4_16x256x128x1", "_matmul_ogs_NNT_bf16xbf16xmxfp4"),
        ("_matmul_ogs_NNT_bf16xbf16xmxfp4_128x256x128x1", "_matmul_ogs_NNT_bf16xbf16xmxfp4"),
        # cute-DSL instantiations bake shape params into the symbol
        (
            "kernel_cutlass_gdn_decode_bf16state_mtp_ilp4_kernel_tensorptrbf16gmemalign32o1291612812828",
            "kernel_cutlass_gdn_decode_bf16state_mtp_ilp4_kernel",
        ),
        # templated C++ kernels: the qualified name, not the template args
        ("void flash::FlashAttnFwdSm90<int, 128, true>(flash::Params)", "flash::FlashAttnFwdSm90"),
        ("void deep_gemm::sm90_fp8_mqa_logits<64u, 128u, false>(int)", "deep_gemm::sm90_fp8_mqa_logits"),
        # anonymous-namespace kernels: the kernel, not the namespace words (Kimi-K3 KDA decode)
        (
            "void (anonymous namespace)::kda_decode_fusion_many_heads_kernel<true, true, 96, 96>(int)",
            "kda_decode_fusion_many_heads_kernel",
        ),
        # plain symbol with a parameter-type tail (sglang DSA metadata scheduler)
        ("(anonymous namespace)::smxx_paged_mqa_logits_metadata(MetadataParams)", "smxx_paged_mqa_logits_metadata"),
    ],
)
def test_normalize_kernel(pd, raw, expected):
    assert pd.normalize_kernel(raw) == expected


def test_normalize_drops_denied_names(pd):
    assert pd.normalize_kernel("Memcpy DtoH (Device -> Pinned)") is None
    # raw CUDA runtime copies surface as lowercase kernels under graphs (sglang)
    assert pd.normalize_kernel("memcpy128") is None
    assert pd.normalize_kernel("memset32") is None


@pytest.mark.parametrize(
    "kernel, family",
    [
        ("flash::FlashAttnFwdSm90", "fa3"),
        ("kernel_unified_attention", "triton"),
        ("_fwd_grouped_kernel_stage1", "triton"),
        ("_topk_index_merge_kernel", "triton"),
        ("flash_fwd_splitkv_mla_fp8_sparse_kernel", "flashmla"),
        ("deep_gemm::sm90_fp8_paged_mqa_logits", "dsa_nsa"),
        ("deep_gemm::sm90_fp8_gemm_1d2d_impl", "deepgemm"),
        ("nvjet_sm90_tst_128x256_64x4_2x1_v_bz_coopA_TNN", "cublas"),
        ("fmha_v2_flash_attention_bf16_64_128_S_qkv_128_causal_tma_ws_sm90_kernel", "trtllm_mha"),
        ("fused_moe_kernel", "triton_fused_moe"),
        # triton_kernels' MoE matmul under its current name (SGLang triton_kernel runner,
        # TRT-LLM TritonFusedMoE), and the earlier _matmul_ogs_ one
        ("_matmul_NNT_bf16xbf16xmxfp4_swiglu", "triton_fused_moe"),
        ("_matmul_NNT_bf16xbf16xmxfp4", "triton_fused_moe"),
        ("_matmul_ogs_NNT_bf16xbf16xmxfp4", "triton_fused_moe"),
        ("chunk_kda_fwd_kernel_inter_solve_fused", "fla_triton"),
    ],
)
def test_taxonomy_labels_identity_kernels(pd, kernel, family):
    labels, unmatched = pd.label_kernels([kernel], "sm90")
    assert family in labels and not unmatched


@pytest.mark.parametrize("sm", ["sm89", "sm90", "sm100", "sm103", "sm120"])
@pytest.mark.parametrize(
    "kernel",
    [
        "moe_align_block_size_kernel",
        "moe_sum_reduce_kernel",
        # SGLang's Triton align (top-k numel <= 64) and sum-reduce
        "_moe_align_small_numel_kernel",
        "_moe_sum_reduce_kernel",
    ],
)
def test_taxonomy_labels_moe_align_and_sum_reduce_as_moe_infra(pd, kernel, sm):
    assert pd.kernel_role(kernel, sm) == ("sgl_kernel", "moe_infra")


@pytest.mark.parametrize(
    "kernel",
    [
        "triton_poi_fused_mul_silu_slice_1",  # torch.compile Inductor fusion
        "triton_red_fused_fused_add_rms_norm_0",
        "_fused_dsa_decode_metadata_kernel",  # sglang graph-mode metadata
        "compute_position_kernel",
        "_min_p_kernel",  # sampler
        "Compiled",  # profiler region label
    ],
)
def test_taxonomy_glue_carries_no_identity(pd, kernel):
    labels, unmatched = pd.label_kernels([kernel], "sm90")
    assert labels == set() and not unmatched, (labels, unmatched)


@pytest.mark.parametrize("sm", ["sm89", "sm90", "sm100", "sm103", "sm120"])
def test_only_attention_rules_emit_triton(pd, sm):
    # the one-vocabulary contract: `triton` names the Triton ATTENTION backend
    for rx, backend, role in pd.taxonomy(sm):
        if backend == "triton":
            assert role == "attention", rx.pattern


def test_sm_scoped_rules_label_only_on_their_sm(pd):
    # a record is labeled with the rules of the SM its raw ran on, not a configured box
    sm89_only = next(
        r
        for r in __import__("yaml").safe_load((COMPONENTS / "kernel_taxonomy.yaml").read_text())["rules"]
        if r.get("sms") == ["sm89"]
    )
    assert any(rx.pattern == sm89_only["match"] for rx, _, _ in pd.taxonomy("sm89"))
    assert not any(rx.pattern == sm89_only["match"] for rx, _, _ in pd.taxonomy("sm100"))


def test_orphans_keep_every_labeled_kernel_including_infra_families(pd):
    # framework-mode probes: no spans, GEMM/quant kernels arrive as orphans and
    # path_diff grades gemm-class ops on their names — they must survive
    noise = [
        {"kernel": f"void at::native::unrolled_elementwise_kernel_{i}<int>(int)", "us": 100 - i} for i in range(60)
    ]
    facts = {
        "decode_kernels": noise
        + [
            {"kernel": "nvjet_sm90_tst_128x256_64x4_2x1_v_bz_coopA_TNN", "us": 1.0},
            {"kernel": "void vllm::scaled_fp8_quant_kernel_strided<c10::BFloat16>(int)", "us": 0.5},
            {"kernel": "void flash::FlashAttnFwdSm90<int>(flash::Params)", "us": 0.1},
        ]
    }
    ops, orphans = pd.build_ops(facts, "sm90")
    assert ops == []
    assert "nvjet_sm90_tst_128x256_64x4_2x1_v_bz_coopA_TNN" in orphans
    assert "vllm::scaled_fp8_quant_kernel_strided" in orphans
    assert "flash::FlashAttnFwdSm90" in orphans
    # unlabeled remainder is capped by device time, never the labeled ones
    assert len(orphans) <= 3 + pd._ORPHAN_REST_CAP


def test_spans_and_launchers_are_not_orphans(pd):
    facts = {
        "prefill_kernels": [
            {"kernel": "AIC::attn::FlashAttentionImpl", "us": 5},
            {"kernel": "_vllm_fa3_C::fwd", "us": 5},
            {"kernel": "step 3", "us": 5},
            {"kernel": "void flash::FlashAttnFwdSm90<int>(flash::Params)", "us": 5},
        ]
    }
    _, orphans = pd.build_ops(facts, "sm90")
    assert orphans == ["flash::FlashAttnFwdSm90"]


def _dummy(ws: Path, family: str, repo: str, variant: str, owner: str | None = None) -> Path:
    """One dummy as dummies.py leaves it: ``<family>/<org>--<name>__<variant>`` and its manifest entry."""
    root = ws / "dummy_models"
    leaf = f"{repo.replace('/', '--')}__{variant}"
    (root / family / leaf).mkdir(parents=True, exist_ok=True)
    manifest = root / "variants_manifest.json"
    doc = json.loads(manifest.read_text()) if manifest.exists() else {"variants": []}
    doc["variants"].append({"variant": leaf, "repo": owner or repo, "family": family, "layer_kind": variant})
    manifest.write_text(json.dumps(doc))
    return root


def _targets_for(repo: str, variants: list[str], **extra) -> dict:
    return {
        "topologies": [{"tp": 1, "evidence": "real"}, {"tp": 2, "evidence": "real"}],
        "backends": {"vllm": {"default_version": "0.29.0", "versions": ["0.29.0"], "images": {"0.29.0": "img"}}},
        "families": {"fam": {"checkpoints": [{"repo": repo, "profile": "bfloat16", "variants": variants}]}},
        **extra,
    }


def test_a_campaign_renders_and_identifies_by_its_system(pd, tmp_path, monkeypatch):
    """The system names the render, the SM and the run id: the same case on h200 and on
    b200 is two runs, so two campaigns' raws never overwrite each other."""
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    _dummy(tmp_path, "generic", "org/M", "rep")
    targets = _targets_for("org/M", ["rep"])
    h200 = [r for r in pd.enumerate_runs(targets, "h200_sxm", False, ["vllm"]) if "skip" not in r]
    b200 = [r for r in pd.enumerate_runs(targets, "b200_sxm", False, ["vllm"]) if "skip" not in r]
    assert {(r["system"], r["sm"]) for r in h200} == {("h200_sxm", "sm90")}
    assert {(r["system"], r["sm"]) for r in b200} == {("b200_sxm", "sm100")}
    assert not {r["id"] for r in h200} & {r["id"] for r in b200}
    assert pd.system_sm("b300_sxm") == "sm103" and pd.system_sm("rtx_pro_6000_server") == "sm120"


def test_each_backend_is_probed_at_its_own_default_release(pd, tmp_path, monkeypatch):
    """Without --version every backend runs at its own default, not at the first backend's."""
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    _dummy(tmp_path, "generic", "org/M", "rep")
    targets = _targets_for("org/M", ["rep"])
    targets["backends"]["sglang"] = {"default_version": "0.5.9", "versions": ["0.5.9"], "images": {"0.5.9": "img"}}
    runs = [r for r in pd.enumerate_runs(targets, "h200_sxm", False, ["vllm", "sglang"]) if "skip" not in r]
    assert {(r["backend"], r["version"]) for r in runs} == {("vllm", "0.29.0"), ("sglang", "0.5.9")}


def test_the_representative_cut_is_the_first_variant_unless_overridden(pd, tmp_path, monkeypatch):
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    for v in ("depth8", "depth4"):
        _dummy(tmp_path, "generic", "org/Big", v)
    targets = _targets_for("org/Big", ["depth8", "depth4"])
    runs = [r for r in pd.enumerate_runs(targets, "h200_sxm", False, ["vllm"]) if "skip" not in r]
    assert {r["variant"] for r in runs} == {"depth8"} and {r["tp"] for r in runs} == {1}
    targets["families"]["fam"]["checkpoints"][0]["variant_overrides"] = {"vllm": "depth4"}
    runs = [r for r in pd.enumerate_runs(targets, "h200_sxm", False, ["vllm"]) if "skip" not in r]
    assert {r["variant"] for r in runs} == {"depth4"}


def test_tp_required_scoped_by_the_campaign_sm(pd, tmp_path, monkeypatch):
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    _dummy(tmp_path, "generic", "org/K", "rep")
    policy = {"tp_required": [{"repo": "org/K", "backend": "vllm", "tp": 2, "sms": [100]}]}
    targets = _targets_for("org/K", ["rep"], topology_policy=policy)
    tps = lambda system: {r["tp"] for r in pd.enumerate_runs(targets, system, False, ["vllm"]) if "skip" not in r}
    assert tps("b200_sxm") == {2} and tps("h200_sxm") == {1}


def test_customization_sms_scope(pd, monkeypatch):
    """`sms:` on a cli_extra_args entry limits it to those SMs (sm120 needs bf16 KV
    for NVFP4 MLA checkpoints; sm90/sm100 must not inherit it)."""
    entry = {"args": ["--generator-set", "x=1"], "fact": "f", "sms": ["sm120"]}
    assert pd._cea(entry, "sm120") == ["--generator-set", "x=1"]
    assert pd._cea(entry, "sm90") == []
    assert pd._cea({"args": ["-a"], "fact": "f"}, "sm90") == ["-a"]
    assert pd._cea(["-b"], "sm120") == ["-b"]


def test_the_marlin_rescue_of_nvfp4_deepseek_v4_holds_on_sm90_only(pd):
    """SGLang picks its NVFP4 runner for these checkpoints only while the runner is auto, on every
    SM; a forced marlin on SM100 would record weight-only kernels where serving runs NVFP4."""
    import yaml

    targets = yaml.safe_load((COMPONENTS.parent / "targets.yaml").read_text())
    entries = {}
    for fam in targets["families"].values():
        for ck in fam.get("checkpoints") or []:
            entries[ck["repo"]] = (ck.get("cli_extra_args") or {}).get("sglang")
        for repo, override in (fam.get("checkpoint_overrides") or {}).items():
            entries[repo] = ((override or {}).get("cli_extra_args") or {}).get("sglang")
    forced = {repo: v for repo, v in entries.items() if v and "marlin" in str(v)}
    assert set(forced) == {
        "nvidia/DeepSeek-V4-Pro-NVFP4",
        "nvidia/DeepSeek-V4-Flash-NVFP4",
        "nvidia/DeepSeek-V4.1-Flash-NVFP4",
    }
    for v in forced.values():
        assert pd._cea(v, "sm90") == ["--generator-set", "params.agg.moe_backend=marlin"]
        assert [pd._cea(v, sm) for sm in ("sm89", "sm100", "sm103", "sm120")] == [[], [], [], []]


def test_customization_list_scopes_each_entry(pd):
    """A list of entries applies each on its own SMs: DeepSeek-V4's page size holds on
    every SM, its fp8_ds_mla KV only on Hopper (rc2 takes it off Hopper only at 256)."""
    entries = [
        {"args": ["--generator-set", "params.agg.tokens_per_block=128"], "fact": "f"},
        {"args": ["--generator-set", "params.agg.kv_cache_dtype=fp8_ds_mla"], "fact": "f", "sms": ["sm90"]},
    ]
    assert pd._cea(entries, "sm90") == [
        "--generator-set",
        "params.agg.tokens_per_block=128",
        "--generator-set",
        "params.agg.kv_cache_dtype=fp8_ds_mla",
    ]
    assert pd._cea(entries, "sm100") == ["--generator-set", "params.agg.tokens_per_block=128"]


def test_run_id_carries_the_system_and_kv(pd):
    ck = {"repo": "org/m", "profile": "fp8"}
    ids = {
        pd._run_id(ck, "v", "vllm", "0.30.0", 1, kv, sys) for kv in (None, "fp8") for sys in ("h200_sxm", "b200_sxm")
    }
    assert len(ids) == 4 and all(len(i) == 12 for i in ids)


# --- golden render facts status + dummy adapter guard (sm120 V4.1 re-probe, 2026-10-01) ---


def test_golden_facts_status_flags_the_swallowed_resolution_failure(pd):
    log = (
        "WARNING pipeline.py:75 Fact resolution failed; continuing without facts.\n"
        'Traceback (most recent call last):\n  File "resolve.py", line 104\n'
        "KeyError: \"Unknown hardware profile 'rtx_pro_6000_server'. Available profiles: ['b200', 'h200']\"\n"
        "Generated 4 artifacts\n"
    )
    st = pd.golden_facts_status(log)
    assert st["applied"] is False and "rtx_pro_6000_server" in st["reason"]
    assert pd.golden_facts_status("Generated 4 artifacts\n") == {"applied": True}
    assert pd.golden_facts_status("") == {"applied": True}


# --- golden render: the generator's own naive path, no `aiconfigurator` executable ---


@pytest.mark.parametrize("backend,version", [("vllm", "0.30.0"), ("sglang", "0.5.21")])
@pytest.mark.parametrize("local_model_arg", [None, "--model-path", "--model"])
def test_golden_render_is_the_generators_naive_render_of_the_run(
    pd, monkeypatch, tmp_path, backend, version, local_model_arg
):
    """render_golden runs naive_render.py with the interpreter of the generator's environment. What
    lands under golden/ is what the generator's naive path gives for the run's model, GPU count,
    system, release, deployment target and cli_extra_args: every artifact, and the generator
    parameters the render started from. Both legacy model flags must override the driver's repo
    with the local config. The fpm target refuses to render without the
    --benchmark-mode override, so cli_extra_args that do not reach the generator fail here too."""
    require_model_config("Qwen/Qwen3-32B")  # a child process loads it
    import yaml

    import aisim
    from aisim.generator.api import generate_naive_config, load_generator_overrides
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database
    from aisim_core.sdk.utils import _get_model_config_path

    monkeypatch.setattr(pd, "GEN_PYTHON", Path(sys.executable))
    monkeypatch.setattr(pd, "AIS_SRC", str(Path(aisim.__file__).resolve().parents[1]))
    sets = ["params.agg.trust_remote_code=true"]
    if backend == "vllm":
        sets.append('params.agg.extra_cli_args=["--benchmark-mode","agg"]')
    run = {
        "repo": "Qwen/Qwen3-32B",
        "tp": 2,
        "system": "l40s",
        "backend": backend,
        "version": version,
        "cli_extra_args": ["--systems-paths", str(PACKAGED_SYSTEMS_DIR)]
        + [arg for s in sets for arg in ("--generator-set", s)]
        + ["--log-level", "DEBUG"],
    }
    model_path = run["repo"]
    if local_model_arg:
        config = tmp_path / "local-model" / "config.json"
        config.parent.mkdir()
        config.write_bytes((_get_model_config_path() / "Qwen--Qwen3-32B_config.json").read_bytes())
        run["cli_extra_args"] += [local_model_arg, str(config)]
        model_path = str(config.parent)
    art = pd.render_golden(run, pd.campaign_dir("naive"))
    assert art is not None, run.get("golden_error")
    assert run["golden_facts"] == {"applied": True}
    replay_command = (art.parent / "command.txt").read_text().splitlines()[0]
    command = shlex.split(replay_command)
    assert command[:3] == ["cd", str(pd.ROOT.absolute()), "&&"]
    command = command[3:]
    assert command[:3] == ["env", f"AIS_GENERATOR_SRC={pd.AIS_SRC}", f"PYTHONPATH={pd.AIS_SRC}"]
    assert command[3:5] == [sys.executable, str(COMPONENTS / "naive_render.py")]  # not the legacy executable
    assert command[command.index("--save-dir") + 1] == str(art.parent)
    replay = pd.subprocess.run(replay_command, shell=True, capture_output=True, text=True, cwd=tmp_path, timeout=30)
    assert replay.returncode == 0, replay.stderr
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(PACKAGED_SYSTEMS_DIR)])
    want = generate_naive_config(
        model_path,
        run["tp"],
        run["system"],
        run["backend"],
        output_dir=str(tmp_path / "expected"),
        generated_config_version=run["version"],
        generator_overrides=load_generator_overrides(None, sets),
        deployment_target=pd.GOLDEN_TARGET[backend],
    )
    # The existing sizing reserves 1.5 * 60.83 GiB, exceeding the L40S's
    # 44.99 GiB, and caps selected TP at the two available GPUs. The swallowed
    # lookup used 141 GiB instead and selected TP1.
    assert want["parallelism"]["tp"] == 2
    if backend == "vllm":
        assert {name: (art / name).read_text() for name in want["artifacts"]} == want["artifacts"]
    # The Dynamo target's writer consumes intermediate cli_args_agg into
    # run_0.sh; compare its emitted tree, which is what the serving probe reads.
    expected = Path(want["output_dir"])
    assert {p.relative_to(art): p.read_text() for p in art.rglob("*") if p.is_file()} == {
        p.relative_to(expected): p.read_text() for p in expected.rglob("*") if p.is_file()
    }
    assert yaml.safe_load((art / "generator_config.yaml").read_text()) == want["generator_params"]
    if backend == "sglang":
        cli = shlex.split(pd.extract_sglang_cli_from_run_sh(art / "run_0.sh"))
        assert cli[cli.index("--tensor-parallel-size") + 1] == "2"


def test_golden_render_refuses_a_cold_offline_cache(pd, monkeypatch, tmp_path):
    """Missing systems data must refuse the probe, never launch SGLang at a guessed TP1."""
    import aisim

    monkeypatch.setattr(pd, "GEN_PYTHON", Path(sys.executable))
    monkeypatch.setattr(pd, "AIS_SRC", str(Path(aisim.__file__).resolve().parents[1]))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.delenv("AISIM_OP_LATENCY_DATASET", raising=False)
    run = {"repo": "Qwen/Qwen3-32B", "tp": 2, "system": "l40s", "backend": "sglang", "version": "0.5.21"}
    cdir = pd.campaign_dir("offline")
    monkeypatch.setattr(pd, "_RENDERED", {})
    assert pd.render_golden(run, cdir) is None
    assert "offline: op-latency data" in run["golden_error"]
    assert not list((cdir / "golden").rglob("run_0.sh"))


@pytest.mark.parametrize(
    "flags",
    [
        ["--debug"],
        ["--no-color"],
        ["--top-n", "1"],
        ["--engine-step-backend", "rust"],
        ["--forward-model", "op_level"],
        ["--forward-model", "fpm"],
    ],
)
def test_golden_render_accepts_legacy_overlay_flags(pd, monkeypatch, flags):
    """Custom overlays with legacy no-op flags must still prepare a serving probe."""
    require_model_config("Qwen/Qwen3-32B")  # a child process loads it
    import aisim
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    monkeypatch.setattr(pd, "GEN_PYTHON", Path(sys.executable))
    monkeypatch.setattr(pd, "AIS_SRC", str(Path(aisim.__file__).resolve().parents[1]))
    run = {
        "repo": "Qwen/Qwen3-32B",
        "tp": 2,
        "system": "l40s",
        "backend": "sglang",
        "version": "0.5.21",
        "cli_extra_args": ["--systems-paths", str(PACKAGED_SYSTEMS_DIR), *flags],
    }
    art = pd.render_golden(run, pd.campaign_dir("logging-flags"))
    assert art is not None, run.get("golden_error")
    assert (art / "run_0.sh").is_file()
    if flags == ["--no-color"]:
        assert "\x1b[" not in (art.parent / "render.log").read_text()


@pytest.mark.parametrize("package", ["aisim", "aisimulate", "aiconfigurator"])
@pytest.mark.parametrize("slurm_capable", [False, True])
@pytest.mark.parametrize("target", ["dynamo-python", "slurm"])
def test_golden_render_uses_both_namespaces_from_the_source_pin(
    pd, monkeypatch, tmp_path, package, slurm_capable, target
):
    """Synthetic APIs expose the import contract across all released package names.

    The real subprocess must use the pinned generator AND SDK, even with a newer
    aisim installed in its interpreter. No installed default recognizes this model.
    """
    source = tmp_path / "pinned-src"
    targets = ["dynamo-python", "slurm"] if slurm_capable else ["dynamo-python"]
    modules = {
        f"{package}/__init__.py": "",
        f"{package}/generator/__init__.py": "",
        # Synthetic pins exercise the parser contract both before and after
        # Slurm support, without importing the pinned command or its dependencies.
        f"{package}/generator/main.py": (
            "import argparse\np = argparse.ArgumentParser()\n"
            f"p.add_argument('--deployment-target', choices={targets!r})\n"
            "raise AssertionError('the pinned parser must not be imported')\n"
        ),
        f"{package}/generator/api.py": """
from pathlib import Path
def generator_cli_helper(argv):
    return False
def add_generator_override_arguments(parser):
    parser.add_argument('--config-template-version', dest='generated_config_version')
    parser.add_argument('--generator-dynamo-version')
def load_generator_overrides_from_args(args):
    return {}
def generate_naive_config(**kwargs):
    output = Path(kwargs['output_dir']) / 'rendered'
    output.mkdir()
    (output / 'run_0.sh').write_text(':'.join([
        __name__, kwargs['model_path'], kwargs['backend'], kwargs['deployment_target']]))
    return {'output_dir': str(output)}
""",
        f"{package}_core/__init__.py": "",
        f"{package}_core/sdk/__init__.py": "",
        f"{package}_core/sdk/common.py": """
from enum import Enum
class BackendName(Enum):
    sglang = 'sglang'
    pinned = 'pinned-backend'
DefaultHFModels = {'pinned/model'}
""",
        f"{package}_core/sdk/utils.py": "def get_model_config_from_model_path(value):\n    raise ValueError(value)\n",
        f"{package}_core/sdk/perf_database.py": """
from pathlib import Path
def set_systems_paths(value):
    Path(value, 'sdk-pin.txt').write_text(__name__)
""",
    }
    for relative, content in modules.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    monkeypatch.setattr(pd, "GEN_PYTHON", Path(sys.executable))
    monkeypatch.setattr(pd, "AIS_SRC", str(source))
    # An inherited setting must not override the source actually used by the driver.
    monkeypatch.setenv("AIS_GENERATOR_SRC", str(tmp_path / "unrelated-source"))
    run = {
        "repo": "pinned/model",
        "tp": 2,
        "system": "h200_sxm",
        "backend": "sglang",
        "version": "0.5.20",
        "cli_extra_args": [
            "--systems-paths",
            str(tmp_path),
            "--backend",
            "pinned-backend",
            "--deployment-target",
            target,
        ],
    }
    art = pd.render_golden(run, pd.campaign_dir(f"pin-{package}"))
    if target == "slurm" and not slurm_capable:
        assert art is None
        assert "invalid choice: 'slurm'" in run["golden_error"]
        assert not (tmp_path / "sdk-pin.txt").exists(), "invalid targets must fail before SDK lookup or rendering"
        return
    assert art is not None, run.get("golden_error")
    assert (art / "run_0.sh").read_text() == f"{package}.generator.api:pinned/model:pinned-backend:{target}"
    assert (tmp_path / "sdk-pin.txt").read_text() == f"{package}_core.sdk.perf_database"
    # Replay the saved command without inherited pins, from another directory.
    # Only command.txt can select these synthetic generator and SDK modules.
    command = (art.parent / "command.txt").read_text().splitlines()[0]
    (art / "run_0.sh").unlink()
    art.rmdir()
    (tmp_path / "sdk-pin.txt").unlink()
    replay_env = {k: v for k, v in pd.os.environ.items() if k not in {"AIS_GENERATOR_SRC", "PYTHONPATH"}}
    replay = pd.subprocess.run(
        command, shell=True, capture_output=True, text=True, cwd=tmp_path, env=replay_env, timeout=30
    )
    assert replay.returncode == 0, replay.stderr
    assert (art / "run_0.sh").read_text() == f"{package}.generator.api:pinned/model:pinned-backend:{target}"
    assert (tmp_path / "sdk-pin.txt").read_text() == f"{package}_core.sdk.perf_database"


@pytest.fixture()
def naive_render(monkeypatch):
    from aisim_core.sdk import perf_database

    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    spec = importlib.util.spec_from_file_location("naive_render", COMPONENTS / "naive_render.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_naive_render_slurm_capable_pin_emits_slurm_artifacts(naive_render, tmp_path):
    """An accepted target must reach the current renderer without becoming Kubernetes."""
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    naive_render.main(
        [
            "--model-path",
            "Qwen/Qwen3-32B",
            "--total-gpus",
            "2",
            "--system",
            "l40s",
            "--backend",
            "sglang",
            "--deployment-target",
            "slurm",
            "--config-template-version",
            "0.5.23",
            "--systems-paths",
            str(PACKAGED_SYSTEMS_DIR),
            "--save-dir",
            str(tmp_path),
            "--generator-set",
            "SlurmConfig.account=test",
            "--generator-set",
            "SlurmConfig.partition=batch",
            "--generator-set",
            "SlurmConfig.container_image=/images/sglang.sqsh",
        ]
    )
    (deployment,) = tmp_path.rglob("deployment.json")
    spec = json.loads(deployment.read_text())
    assert spec["backend"] == "sglang" and spec["mode"] == "agg"
    assert (deployment.parent / "deploy.sbatch").is_file()
    assert not (deployment.parent / "k8s_deploy.yaml").exists()


@pytest.mark.parametrize(
    "flags,env_level,expected_level",
    [
        (["--log-level", "debug"], "ERROR", "DEBUG"),
        (["--debug"], None, "DEBUG"),
        (["--debug", "--log-level", "error"], None, "ERROR"),
        (["--debug"], "WARNING", "WARNING"),
        (["--debug"], "invalid", "DEBUG"),
        (["--no-color"], None, "INFO"),
    ],
)
def test_naive_render_makes_the_call_cli_generate_made(
    naive_render, monkeypatch, tmp_path, flags, env_level, expected_level
):
    """The run's inputs reach the generator's naive path as the legacy command passed them: the
    release as the template version, each --generator-set as a nested override."""
    seen = {}

    def naive_config(**kwargs):
        seen.update(kwargs)
        return {"output_dir": str(tmp_path / "rendered")}

    monkeypatch.setattr(naive_render, "generate_naive_config", naive_config)
    monkeypatch.delenv("AICONFIGURATOR_LOG_LEVEL", raising=False)
    if env_level is not None:
        monkeypatch.setenv("AICONFIGURATOR_LOG_LEVEL", env_level)
    argv = ["--model-path", "Qwen/Qwen3-32B", "--total-gpus", "2", "--system", "b200_sxm", "--backend", "trtllm"]
    argv += ["--deployment-target", "dynamo-python", "--config-template-version", "1.3.0rc29"]
    argv += ["--generator-set", "params.agg.tokens_per_block=128", "--generator-set", "params.agg.kv_cache_dtype=fp8"]
    argv += flags
    naive_render.main([*argv, "--save-dir", str(tmp_path), "--systems-paths", str(tmp_path)])
    assert naive_render.logging.getLogger().level == getattr(naive_render.logging, expected_level)
    assert seen == {
        "model_path": "Qwen/Qwen3-32B",
        "total_gpus": 2,
        "system": "b200_sxm",
        "backend": "trtllm",
        "output_dir": str(tmp_path),
        "generated_config_version": "1.3.0rc29",
        "generator_dynamo_version": None,
        "generator_overrides": {"params": {"agg": {"tokens_per_block": 128, "kv_cache_dtype": "fp8"}}},
        "deployment_target": "dynamo-python",
    }


@pytest.mark.parametrize(
    "help_args,heading",
    [
        (["--generator-help", "deploy"], "Deployment schema"),
        (["--generator-help", "backend", "--generator-help-backend", "sglang"], "Backend parameter mappings"),
    ],
)
def test_naive_render_generator_help_exits_before_rendering(
    naive_render, monkeypatch, tmp_path, capsys, help_args, heading
):
    def unexpected(*args, **kwargs):
        pytest.fail("help must exit before resolving systems or rendering artifacts")

    monkeypatch.setattr(naive_render, "generate_naive_config", unexpected)
    monkeypatch.setattr(naive_render.perf_database, "set_systems_paths", unexpected)
    argv = ["--model-path", "Qwen/Qwen3-32B", "--total-gpus", "2", "--system", "l40s", "--backend", "sglang"]
    argv += ["--deployment-target", "dynamo-python", "--save-dir", str(tmp_path / "rendered")]
    naive_render.main([*argv, *help_args])
    assert heading in capsys.readouterr().out
    assert not (tmp_path / "rendered").exists()
    # Help also works without required render arguments, as in the legacy CLI.
    naive_render.main(help_args)
    assert heading in capsys.readouterr().out


def test_naive_render_refuses_the_repos_the_legacy_command_refused(naive_render, monkeypatch, tmp_path):
    """`cli generate` rendered a Hub repo with no bundled config only when the performance model's
    parser read its config; the naive path alone sizes any architecture from the raw config. The
    refusal stays, so a campaign probes the runs it did before."""
    import argparse

    import aisim_core.sdk.utils as sdk_utils

    unmodeled = {"architectures": ["NoSuchForCausalLM"], "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 100}
    fetched = []

    def hub_json(hf_id, filename, **_kwargs):
        fetched.append((hf_id, filename))
        return dict(unmodeled) if filename == "config.json" else None

    monkeypatch.setattr(sdk_utils, "_download_hf_json", hub_json)
    try:
        with pytest.raises(argparse.ArgumentTypeError, match="NoSuchForCausalLM"):
            naive_render.model_path("opharness-test/unmodeled")
    finally:
        sdk_utils._load_model_config_from_model_path.cache_clear()
    assert ("opharness-test/unmodeled", "config.json") in fetched
    # a bundled config and a local directory are the generator's to read: no lookup here
    fetched.clear()
    assert naive_render.model_path("Qwen/Qwen3-32B") == "Qwen/Qwen3-32B"
    with pytest.raises(argparse.ArgumentTypeError, match="does not contain a config.json file"):
        naive_render.model_path(str(tmp_path))
    config = tmp_path / "config.json"
    config.write_text("{}")
    assert naive_render.model_path(str(tmp_path)) == str(tmp_path)
    assert naive_render.model_path(str(config)) == str(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert naive_render.model_path("config.json") == "."
    assert fetched == []


@pytest.mark.parametrize("config_is_directory", [False, True])
def test_naive_render_rejects_empty_model_directory_before_an_overlay(
    naive_render, monkeypatch, tmp_path, capsys, config_is_directory
):
    """An overlay must not mask an invalid earlier --model-path argument."""
    empty_model = tmp_path / "model"
    empty_model.mkdir()
    # A directory named config.json is not a configuration file either.
    if config_is_directory:
        (empty_model / "config.json").mkdir()
    output = tmp_path / "rendered"
    monkeypatch.setattr(
        naive_render, "generate_naive_config", lambda **_kwargs: pytest.fail("invalid model reached rendering")
    )
    monkeypatch.setattr(
        naive_render.perf_database, "set_systems_paths", lambda *_args: pytest.fail("invalid model reached lookup")
    )
    argv = ["--model-path", str(empty_model), "--model", "Qwen/Qwen3-32B", "--total-gpus", "2"]
    argv += ["--system", "l40s", "--backend", "sglang", "--deployment-target", "dynamo-python"]
    with pytest.raises(SystemExit) as caught:
        naive_render.main([*argv, "--save-dir", str(output)])
    assert caught.value.code == 2
    assert "does not contain a config.json file" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "flags,error",
    [
        (["--backend", "benchmark"], "invalid choice: 'benchmark'"),
        (["--deployment-target", "fmp"], "invalid choice: 'fmp'"),
        (["--engine-step-backend", "python"], "invalid choice: 'python'"),
        (["--forward-model", "unknown"], "invalid choice: 'unknown'"),
        (["--top-n", "one"], "invalid int value: 'one'"),
    ],
)
def test_golden_render_rejects_invalid_overlay_values(pd, monkeypatch, flags, error):
    """Retain legacy validation even for flags that have no effect on a naive render."""
    import aisim
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    monkeypatch.setattr(pd, "GEN_PYTHON", Path(sys.executable))
    monkeypatch.setattr(pd, "AIS_SRC", str(Path(aisim.__file__).resolve().parents[1]))
    run = {
        "id": "invalid-overlay",
        "repo": "Qwen/Qwen3-32B",
        "tp": 2,
        "system": "l40s",
        "backend": "sglang",
        "version": "0.5.21",
        "cli_extra_args": ["--systems-paths", str(PACKAGED_SYSTEMS_DIR), *flags],
    }
    cdir = pd.campaign_dir("invalid-target")
    pd.emit_shards([run], cdir, "https://example.invalid/probes", upload=False)
    (planned,) = json.loads((cdir / "plan.json").read_text())
    assert planned["skip"].startswith("golden render failed:")
    assert error in planned["golden_error"]
    assert error in run["golden_error"]
    assert not list((cdir / "golden").rglob("run_0.sh"))
    assert not list((cdir / "bundles").iterdir())


def test_emit_refuses_the_generator_cli_knob_it_no_longer_reads(pd, monkeypatch, tmp_path, capsys):
    """AIS_GENERATOR_CLI named the legacy console script. Ignoring it would render in another
    environment than the one it names, so an emit stops before it touches the campaign."""
    targets = tmp_path / "targets.yaml"
    targets.write_text("backends: {sglang: {}}\nfamilies: {}\ntopologies: []\n")
    argv = ["probe_driver.py", "--targets", str(targets), "--system", "b200_sxm"]
    monkeypatch.setattr(sys, "argv", [*argv, "--emit-shards", "--url-base", "http://share/c", "--no-upload"])
    monkeypatch.setattr(pd, "emit_shards", lambda *a, **k: pytest.fail("the emit ran"))
    monkeypatch.setenv("AIS_GENERATOR_CLI", "/venv/bin/aiconfigurator")
    with pytest.raises(SystemExit):
        pd.main()
    assert "AIS_GENERATOR_PYTHON" in capsys.readouterr().err


def test_select_dummy_dir_refuses_another_adapter_when_override_declared(pd, tmp_path):
    repo = "deepseek-ai/DeepSeek-V4.1-Flash"
    root = _dummy(tmp_path, "generic", repo, "rep")
    ck = {"dummy_overrides": {"family": "dsv41"}}
    vdir, why = pd.select_dummy_dir(root, repo, "rep", "roster", {}, ck)
    assert vdir is None and "generic" in why and "dsv41" in why and "dummies.py" in why
    _dummy(tmp_path, "dsv41", repo, "rep")
    vdir, why = pd.select_dummy_dir(root, repo, "rep", "roster", {}, ck)
    assert why is None and vdir.parent.name == "dsv41"


def test_select_dummy_dir_default_order_is_family_then_generic_then_any(pd, tmp_path):
    for family, repo in (("generic", "org/M"), ("glm", "org/M"), ("zzz", "org/N")):
        root = _dummy(tmp_path, family, repo, "rep")
    assert pd.select_dummy_dir(root, "org/M", "rep", "glm", {}, {})[0].parent.name == "glm"
    assert pd.select_dummy_dir(root, "org/M", "rep", "roster", {}, {})[0].parent.name == "generic"
    assert pd.select_dummy_dir(root, "org/N", "rep", "roster", {}, {})[0].parent.name == "zzz"
    vdir, why = pd.select_dummy_dir(root, "org/Q", "rep", "roster", {}, {})
    assert vdir is None and why.startswith("no dummy dir")


def test_a_dummy_directory_is_one_repos_by_name_and_by_manifest(pd, tmp_path):
    """Two orgs publish one basename (RadixArk/ and nvidia/ Qwen3.8-2.4T-A95B-NVFP4): each has
    its own directory, a repo with no directory of its own is not served the other's, and a
    directory the manifest records for another repo, or not at all, is refused."""
    name = "Qwen3.8-2.4T-A95B-NVFP4"
    root = _dummy(tmp_path, "generic", f"RadixArk/{name}", "depth8")
    vdir, why = pd.select_dummy_dir(root, f"nvidia/{name}", "depth8", "roster", {}, {})
    assert vdir is None and why.startswith("no dummy dir")
    _dummy(tmp_path, "generic", f"nvidia/{name}", "depth8")
    select = lambda org: pd.select_dummy_dir(root, f"{org}/{name}", "depth8", "roster", {}, {})[0]
    picked = {org: select(org) for org in ("RadixArk", "nvidia")}
    assert picked["RadixArk"] != picked["nvidia"] and all(org in picked[org].name for org in picked)
    # the directory exists but the manifest names another owner, or has no entry (an earlier generation)
    _dummy(tmp_path, "generic", "org/M", "rep", owner="other/M")
    vdir, why = pd.select_dummy_dir(root, "org/M", "rep", "roster", {}, {})
    assert vdir is None and "other/M" in why and "dummies.py" in why
    (root / "generic" / "org--N__rep").mkdir()
    vdir, why = pd.select_dummy_dir(root, "org/N", "rep", "roster", {}, {})
    assert vdir is None and "no entry" in why


def test_two_roster_repos_of_one_name_get_their_own_dummy_end_to_end(pd, tmp_path, monkeypatch):
    """RadixArk/ and nvidia/ Qwen3.8-2.4T-A95B-NVFP4 are both in the roster. The generator named a
    dummy by the basename, so the second config overwrote the first and every run of the NVIDIA
    checkpoint probed RadixArk's quantization. The two configs here have the shape of the public
    ones (one 4-bit group; an 8-bit and a 4-bit group) on the bundled Qwen3.8 base config."""
    import dummies

    name = "Qwen3.8-2.4T-A95B-NVFP4"
    bundled = pd.HARNESS.parents[1] / "src" / "aisim_core" / "model_configs" / "Qwen--Qwen3.8-2.4T-A95B_config.json"
    base = json.loads(bundled.read_text())
    group = lambda bits, targets: {"targets": targets, "weights": {"num_bits": bits, "type": "float"}}
    groups = {
        f"RadixArk/{name}": {"group_0": group(4, ["Linear"])},
        f"nvidia/{name}": {"group_0": group(8, ["re:.*self_attn.*"]), "group_1": group(4, ["re:.*mlp.experts.*"])},
    }
    configs, out = tmp_path / "configs", tmp_path / "dummy_models"
    for repo, config_groups in groups.items():
        stem = repo.replace("/", "_")
        quant = {"quant_method": "compressed-tensors", "config_groups": config_groups}
        (configs / "aux_files" / stem).mkdir(parents=True)
        (configs / "aux_files" / stem / "tokenizer_config.json").write_text(json.dumps({"repo": repo}))
        (configs / f"{stem}.json").write_text(json.dumps({**base, "quantization_config": quant}))
    monkeypatch.setattr(sys, "argv", ["dummies.py", "--configs", str(configs), "--out", str(out)])
    assert dummies.main() == 0
    manifest = json.loads((out / "variants_manifest.json").read_text())["variants"]
    assert len(manifest) == len(list(out.glob("*/*/config.json"))) == 4

    monkeypatch.setattr(pd, "ROOT", tmp_path)
    targets = pd.load_targets(pd.HARNESS / "targets.yaml")
    assert set(groups) <= set(pd.roster_repos(targets))
    runs = pd.enumerate_runs(targets, "b200_sxm", False, ["sglang", "vllm", "trtllm"], only=list(groups))
    runs = [r for r in runs if r.get("repo") in groups]
    assert len(runs) == 12 and all("skip" not in r for r in runs)
    dirs = {repo: {r["model_dir"] for r in runs if r["repo"] == repo} for repo in groups}
    assert all(len(d) == 1 for d in dirs.values()) and len(set.union(*dirs.values())) == 2
    bits = lambda config_groups: [g["weights"]["num_bits"] for g in config_groups.values()]
    for repo, (model_dir,) in dirs.items():
        vdir = Path(model_dir.replace(pd.WORK, str(tmp_path)))
        owner = [v["repo"] for v in manifest if v["variant"] == vdir.name and v["family"] == vdir.parent.name]
        assert owner == [repo]
        dummy = json.loads((vdir / "config.json").read_text())
        assert bits(dummy["quantization_config"]["config_groups"]) == bits(groups[repo])
        assert json.loads((vdir / "tokenizer_config.json").read_text()) == {"repo": repo}


def test_the_dummy_directory_name_is_one_to_one_with_the_repo(pd):
    import dummies

    assert pd.dummy_leaf is dummies.dummy_leaf  # the reader and the writer share the one helper
    assert dummies.dummy_leaf("nvidia/M", "rep") == "nvidia--M__rep"
    assert dummies.dummy_leaf("nvidia/M", "rep") != dummies.dummy_leaf("RadixArk/M", "rep")
    assert dummies.dummy_leaf("a_b/c", "rep") != dummies.dummy_leaf("a/b_c", "rep")


def test_the_roster_floor_is_every_model_path_the_case_yamls_declare(pd):
    repos = pd.collector_mentioned_repos()
    # orgs a fixed org list did not know, and a repo named only in a comment
    assert {"stepfun-ai/Step-3.7-Flash", "RadixArk/Qwen3.8-2.4T-A95B-NVFP4", "meta-models/Muse-Glimmer-30B"} <= repos
    assert "zai-org/GLM-5.3-FP8" not in repos


def test_a_roster_repo_without_a_dummy_needs_no_config(pd, tmp_path, monkeypatch):
    """--only DeepSeek-V3 also matches nvidia/DeepSeek-V3.1-NVFP4: a repo nobody built a dummy for
    is reported as skipped, not a stop for the whole campaign; a dummy without its config is."""
    monkeypatch.setattr(pd, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "dummy_models").mkdir()
    manifest = {"variants": [{"repo": "org/built", "variant": "org--built__rep", "layer_kind": "rep"}]}
    (tmp_path / "dummy_models" / "variants_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(pd, "derived_repos", lambda fam, targets: ["org/built", "org/unbuilt"])
    with pytest.raises(SystemExit, match="org/built has dummies but no fetched config"):
        pd.derive_roster_checkpoints({}, {})
    monkeypatch.setattr(pd, "derive_profile", lambda repo, configs: "bf16")
    cks = {ck["repo"]: ck for ck in pd.derive_roster_checkpoints({}, {})}
    assert cks["org/built"]["variants"] == ["rep"] and cks["org/unbuilt"]["variants"] == []


@pytest.mark.parametrize("raw_key", ["engine_cli_unknown_args", "engine_yaml_unknown_args"])
def test_a_record_names_the_rendered_arguments_the_release_did_not_accept(pd, raw_key):
    """SGLang's parser reports them and the TensorRT-LLM probe drops them to build the
    engine; either way the record of the run carries them."""
    run = {"id": "r1", "sm": "sm100", "backend": "trtllm", "version": "1.0", "repo": "org/m"}
    assert pd.build_record(run, {raw_key: ["kv_cache_tier"]}, 0.0)["runtime"]["unknown_args"] == ["kv_cache_tier"]
    assert pd.build_record(run, {raw_key: []}, 0.0)["runtime"]["unknown_args"] is None


def test_the_engine_cli_lifted_from_a_render_survives_a_second_split(pd, tmp_path):
    """The probe splits the engine CLI again, so a quoted JSON argument must keep its quoting."""
    import shlex

    run_sh = tmp_path / "run_0.sh"
    run_sh.write_text(
        "python3 -m dynamo.sglang --model-path $MODEL_PATH --host 0.0.0.0 \\\n"
        '  --tp-size 2 --json-model-override-args \'{"expert_dtype": "fp8"}\' --enable-metrics 2>&1 | tee log\n'
    )
    cli = pd.extract_sglang_cli_from_run_sh(run_sh)
    assert shlex.split(cli) == ["--tp-size", "2", "--json-model-override-args", '{"expert_dtype": "fp8"}']
