# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A serving-probe campaign end to end on the collection pipeline: emit (render, bundle,
spec, shard plan) -> the job's probe.serving shards -> --import-raws (only this emit's
fingerprint) -> records labeled with the SM the raw ran on."""

import importlib.util
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pytest
import yaml

from tests.private_configs import require_model_config

pytestmark = pytest.mark.unit

COMPONENTS = Path(__file__).resolve().parents[4] / "collector" / "opharness" / "components"


@pytest.fixture()
def pd(tmp_path, monkeypatch):
    monkeypatch.setenv("AIS_PROBE_WORKSPACE", str(tmp_path / "ws"))
    spec = importlib.util.spec_from_file_location("probe_driver_routes", COMPONENTS / "probe_driver.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["probe_driver_routes"] = mod
    spec.loader.exec_module(mod)
    golden = tmp_path / "golden"
    golden.mkdir()
    (golden / "run.sh").write_text("engine_command=(vllm serve /m --tp 1)\n")
    (golden / "run_0.sh").write_text("python -m sglang.launch_server --model /m --tp 1\n")
    (golden / "agg_config.yaml").write_text("kv_cache_config: {}\n")
    monkeypatch.setattr(mod, "render_golden", lambda run, cdir: golden)
    monkeypatch.setattr(mod, "extract_sglang_cli_from_run_sh", lambda p: "--attention-backend fa3")
    monkeypatch.setattr(mod, "_generator_src_commit", lambda: {"generator_commit": "abc"})
    dummy = tmp_path / "ws" / "dummy_models" / "m__rep"
    dummy.mkdir(parents=True)
    (dummy / "config.json").write_text("{}")
    return mod


def _run(pd, backend, tp=1, system="b200_sxm"):
    return {
        "id": f"{backend}_tp{tp}",
        "backend": backend,
        "tp": tp,
        "repo": "org/m",
        "variant": "rep",
        "version": "1",
        "system": system,
        "sm": pd.system_sm(system),
        "image": f"img/{backend}",
        "kv_dtype": None,
        "model_dir": f"{pd.WORK}/dummy_models/m__rep",
    }


@pytest.mark.parametrize(
    "backend, tp, script, expect",
    [
        ("vllm", 1, "probe_vllm.py", "--run-sh"),
        ("sglang", 1, "probe_sglang.py", "--trace"),
        ("sglang", 2, "probe_sglang_server.py", "--tp"),
        ("trtllm", 1, "probe_trtllm.py", "--engine-yaml"),
        ("trtllm", 2, "probe_trtllm_server.py", "--tp"),
    ],
)
def test_emit_writes_a_spec_per_run_with_bundle_and_out_paths(pd, backend, tp, script, expect):
    cdir = pd.campaign_dir("c")
    pd.emit_shards([_run(pd, backend, tp)], cdir, "http://share/c", upload=False)
    (shard,) = yaml.safe_load((cdir / "shards" / f"tp{tp}" / f"{backend}-1.yaml").read_text())["shards"]
    rid = f"{backend}_tp{tp}"
    assert shard["op"] == "probe.serving" and shard["case_filter"] == f"spec=http://share/c/{rid}.json"
    spec = json.loads((cdir / "bundles" / f"{rid}.json").read_text())
    assert spec["script"] == script and expect in spec["args"]
    assert "{BUNDLE}/dummy_models/m__rep" in spec["args"] and f"{{OUT}}/raw_{rid}.json" in spec["args"]
    assert (spec["env"] == {"TLLM_WORKER_USE_SINGLE_PROCESS": "1"}) == (backend == "trtllm" and tp == 1)
    with tarfile.open(cdir / "bundles" / f"{rid}.tgz") as tar:
        names = set(tar.getnames())
    assert "dummy_models/m__rep/config.json" in names
    assert all(not a.startswith("/") for a in names)
    plan = json.loads((cdir / "plan.json").read_text())
    assert plan[0]["exec_fingerprint"] == spec["fingerprint"]


@pytest.mark.parametrize(
    "relative_source,python_pin", [(True, "absolute"), (False, "relative"), (True, "relative"), (True, "PATH")]
)
def test_emit_anchors_generator_pins_before_entering_the_workspace(tmp_path, monkeypatch, relative_source, python_pin):
    """Render, bundle and replay a real SGLang probe with a workspace-relative overlay.

    The interpreter symlink must retain its virtualenv so the child can import
    the generator's dependencies and native runtime. No weights or GPU are used.
    """
    require_model_config("Qwen/Qwen3-32B")  # a child process loads it
    import aisim
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    # Give the pinned packages their own Git identity, even when pytest runs
    # against an installed wheel. Reuse its native runtime and dependencies.
    source = tmp_path / "generator checkout" / "src"
    source.mkdir(parents=True)
    packages = Path(aisim.__file__).resolve().parents[1]
    for package in ("aisim", "aisim_core"):
        (source / package).symlink_to(packages / package, target_is_directory=True)
    invoking = tmp_path / "invoking dir"
    invoking.mkdir()
    repositories = [source.parent]
    if relative_source and python_pin == "absolute":
        # A source symlink can live inside an unrelated repository too. Its
        # HEAD must never become the rendered campaign's generator commit.
        repositories.append(invoking)
    for repository in repositories:
        subprocess.run(["git", "init", str(repository)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repository), "add", "."], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repository), "commit", "--allow-empty", "-m", "test fixture", "--no-gpg-sign"],
            check=True,
            capture_output=True,
            env={
                **os.environ,
                "GIT_AUTHOR_NAME": "Test Fixture",
                "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                "GIT_COMMITTER_NAME": "Test Fixture",
                "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
            },
        )
    if not relative_source:
        (source / "uncommitted.py").touch()
    (invoking / "src").symlink_to(source, target_is_directory=True)
    (invoking / ".venv").symlink_to(sys.prefix, target_is_directory=True)
    interpreter = invoking / ".venv" / "bin" / "python"
    assert (invoking / ".venv").is_symlink()
    workspace = tmp_path / "separate workspace's inputs"
    monkeypatch.chdir(invoking)
    monkeypatch.setenv("AIS_PROBE_WORKSPACE", str(workspace))
    monkeypatch.setenv("AIS_GENERATOR_SRC", "src" if relative_source else str(invoking / "src"))
    if python_pin == "PATH":
        monkeypatch.setenv("PATH", str(interpreter.parent) + os.pathsep + os.environ["PATH"])
        generator_python = "python3"
    else:
        generator_python = ".venv/bin/python" if python_pin == "relative" else str(interpreter)
    monkeypatch.setenv("AIS_GENERATOR_PYTHON", generator_python)
    spec = importlib.util.spec_from_file_location("probe_driver_relative", COMPONENTS / "probe_driver.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    dummy = workspace / "dummy_models" / "m__rep"
    dummy.mkdir(parents=True)
    (dummy / "config.json").write_text("{}")
    overlay = Path("configs") / "probe's config.yaml"
    (workspace / overlay).parent.mkdir()
    (workspace / overlay).write_text("params: {agg: {trust_remote_code: true}}\n")
    run = dict(
        _run(mod, "sglang", tp=2, system="l40s"),
        repo="Qwen/Qwen3-32B",
        version="0.5.21",
        cli_extra_args=["--systems-paths", str(PACKAGED_SYSTEMS_DIR), "--generator-config", str(overlay)],
    )
    cdir = mod.campaign_dir("relative-pins")
    mod.emit_shards([run], cdir, "https://example.invalid/probes", upload=False)
    (planned,) = json.loads((cdir / "plan.json").read_text())
    assert "skip" not in planned, planned.get("skip")
    assert planned["golden_facts"] == {"applied": True}
    expected_commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(source), "status", "--porcelain", "--", "."],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert planned["generator_commit"] == expected_commit + ("+dirty" if dirty else "")
    assert planned["generator_src"] == str(source.parent)
    golden = Path(planned["golden_dir"])
    assert (golden / "run_0.sh").is_file()
    command = (golden.parent / "command.txt").read_text().splitlines()[0]
    tokens = shlex.split(command)
    (shard,) = yaml.safe_load((cdir / "shards" / "tp2" / "sglang-0.5.21.yaml").read_text())["shards"]
    assert shard["op"] == "probe.serving"
    bundle_spec = json.loads((cdir / "bundles" / f"{run['id']}.json").read_text())
    assert "--tensor-parallel-size 2" in bundle_spec["args"][bundle_spec["args"].index("--engine-cli") + 1]
    assert bundle_spec["fingerprint"] == planned["exec_fingerprint"]
    with tarfile.open(cdir / "bundles" / f"{run['id']}.tgz") as bundle:
        assert "dummy_models/m__rep/config.json" in bundle.getnames()
    expected = {p.relative_to(golden): p.read_bytes() for p in golden.rglob("*") if p.is_file()}
    shutil.rmtree(golden)
    replay_env = {k: v for k, v in os.environ.items() if k not in {"AIS_GENERATOR_SRC", "PYTHONPATH"}}
    if python_pin == "PATH":
        # Deactivating the generator environment must not select the system
        # interpreter when replaying the recorded command.
        replay_env["PATH"] = os.defpath
    replay = subprocess.run(
        command, shell=True, capture_output=True, text=True, cwd=invoking, env=replay_env, timeout=30
    )
    assert replay.returncode == 0, replay.stderr
    assert tokens[:3] == ["cd", str(workspace), "&&"]
    expected_interpreter = interpreter.with_name("python3") if python_pin == "PATH" else interpreter
    assert tokens[6] == str(expected_interpreter)  # retain the virtualenv symlink in the replay too
    (rendered,) = [p for p in golden.parent.iterdir() if p.is_dir()]
    assert {p.relative_to(rendered): p.read_bytes() for p in rendered.rglob("*") if p.is_file()} == expected


def _job_shard(job: Path, rid: str, fingerprint: str, raw: dict | None, tail: str = "") -> None:
    shard = job / f"probe.serving__{rid}"
    shard.mkdir(parents=True)
    result = {"run_id": rid, "fingerprint": fingerprint, "raw": f"raw_{rid}.json" if raw else None, "tail": tail}
    (shard / "probe_serving.json").write_text(json.dumps({"probe": "serving", "result": result}))
    if raw:
        (shard / f"raw_{rid}.json").write_text(json.dumps(raw))


RAW_SM100 = {
    "errors": {},
    "device_capability": "sm100",
    "probe_isl": 4096,
    "decode_kernels": [
        {"kernel": "fmhaSm100fKernel_QkvBfloat16OBfloat16H128PagedKvDenseP32VarSeqQ8Kv128StaticSwapsAbForGen", "us": 3}
    ],
}


def test_import_files_only_this_emit_and_records_label_by_the_raw_sm(pd, tmp_path, capsys):
    cdir = pd.campaign_dir("c")
    runs = [
        _run(pd, "vllm"),
        dict(_run(pd, "vllm"), id="vllm_fp8", kv_dtype="fp8"),
        dict(_run(pd, "vllm"), id="dead", repo="org/d"),
    ]
    pd.emit_shards(runs, cdir, "http://share/c", upload=False)
    fps = {r["id"]: r["exec_fingerprint"] for r in json.loads((cdir / "plan.json").read_text())}
    job = tmp_path / "job"
    _job_shard(job, "vllm_tp1", fps["vllm_tp1"], RAW_SM100)
    _job_shard(job, "vllm_fp8", "0" * 12, RAW_SM100)  # ran another emit of this run: not filed
    _job_shard(job, "dead", fps["dead"], None, tail="loading\nRuntimeError: CUDA error: no kernel image\n")
    pd.import_raws(job, cdir)
    assert (cdir / "raw" / "vllm_tp1.json").exists() and not (cdir / "raw" / "vllm_fp8.json").exists()
    assert "no kernel image" in (cdir / "raw" / "dead.tail").read_text()

    pd.build_records(cdir)
    out = capsys.readouterr().out
    (rec,) = pd.load_records(cdir).values()
    assert rec["runtime"]["sm"] == "sm100" and rec["runtime"]["system"] == "b200_sxm"
    # the Blackwell FMHA cubin is labeled by the sm100 rules (the sm90 rules leave it unlabeled)
    assert "trtllm_fmha" in pd.label_kernels(rec["orphan_kernels"], "sm100")[0]
    assert pd.label_kernels(rec["orphan_kernels"], "sm90")[0] == set()
    # every planned run says whether it is serving evidence; a probe that died before its raw
    # shows its own last line
    assert "vllm_tp1 vllm 1 org/m kv=auto: ok" in out
    assert "vllm_fp8 vllm 1 org/m kv=fp8: not run" in out
    assert "dead vllm 1 org/d kv=auto: no raw: RuntimeError: CUDA error: no kernel image" in out


def _one_run_campaign(pd):
    cdir = pd.campaign_dir("c")
    pd.emit_shards([_run(pd, "vllm")], cdir, "http://share/c", upload=False)
    return cdir, json.loads((cdir / "plan.json").read_text())[0]["exec_fingerprint"]


def _decode_gate(pd, tmp_path, monkeypatch) -> int:
    """Grade a capture of the raw's decode kernel against the campaign through path_diff.diff
    (0 aligned, 2 no serving record)."""
    sys.path.insert(0, str(COMPONENTS))
    import path_diff

    monkeypatch.setattr(path_diff.probe_driver, "ROOT", pd.ROOT)
    kernel = RAW_SM100["decode_kernels"][0]["kernel"]
    result = {"framework_version": "1", "error": None, "failed": False, "kernels": [kernel]}
    result["measured_kernels"] = [kernel]
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps({"probe": "trace_case", "result": result}))
    return path_diff.diff(capture, "org/m", "vllm", "1", "sm100", target_roles=("attention",), phase="decode")


def test_a_failed_retry_removes_the_earlier_success(pd, tmp_path, monkeypatch, capsys):
    """One emit, two attempts: the second died before its raw. The first attempt's raw stayed in
    the campaign, the record stayed ok and the gate aligned on it."""
    cdir, fingerprint = _one_run_campaign(pd)
    _job_shard(tmp_path / "job1", "vllm_tp1", fingerprint, RAW_SM100)
    pd.import_raws(tmp_path / "job1", cdir)
    pd.build_records(cdir)
    assert _decode_gate(pd, tmp_path, monkeypatch) == 0
    _job_shard(tmp_path / "job2", "vllm_tp1", fingerprint, None, tail="retry failed\n")
    pd.import_raws(tmp_path / "job2", cdir)
    capsys.readouterr()
    pd.build_records(cdir)
    assert not (cdir / "raw" / "vllm_tp1.json").exists() and pd.load_records(cdir) == {}
    assert "vllm_tp1 vllm 1 org/m kv=auto: no raw: retry failed" in capsys.readouterr().out
    assert _decode_gate(pd, tmp_path, monkeypatch) == 2


def test_a_successful_retry_removes_the_earlier_failure(pd, tmp_path, monkeypatch):
    cdir, fingerprint = _one_run_campaign(pd)
    _job_shard(tmp_path / "job1", "vllm_tp1", fingerprint, None, tail="first attempt failed\n")
    pd.import_raws(tmp_path / "job1", cdir)
    pd.build_records(cdir)
    assert (cdir / "raw" / "vllm_tp1.tail").exists() and _decode_gate(pd, tmp_path, monkeypatch) == 2
    _job_shard(tmp_path / "job2", "vllm_tp1", fingerprint, RAW_SM100)
    pd.import_raws(tmp_path / "job2", cdir)
    pd.build_records(cdir)
    assert not (cdir / "raw" / "vllm_tp1.tail").exists()
    (record,) = pd.load_records(cdir).values()
    assert record["outcome"] == {"status": "ok"} and _decode_gate(pd, tmp_path, monkeypatch) == 0


def test_two_attempts_in_one_import_have_no_order_and_neither_is_taken(pd, tmp_path, capsys):
    """Result directories carry no attempt order: a success and a failure of one run handed over
    together leave the run without a raw until one attempt is imported alone."""
    cdir, fingerprint = _one_run_campaign(pd)
    _job_shard(tmp_path / "job1", "vllm_tp1", fingerprint, RAW_SM100)
    pd.import_raws(tmp_path / "job1", cdir)
    both = tmp_path / "both"
    _job_shard(both / "a-old", "vllm_tp1", fingerprint, RAW_SM100)
    _job_shard(both / "z-retry", "vllm_tp1", fingerprint, None, tail="retry failed\n")
    pd.import_raws(both, cdir)
    assert "ambiguous vllm_tp1: 2 attempts" in capsys.readouterr().err
    assert not (cdir / "raw" / "vllm_tp1.json").exists()
    assert "ambiguous" in (cdir / "raw" / "vllm_tp1.tail").read_text()
    pd.import_raws(both / "a-old", cdir)
    assert (cdir / "raw" / "vllm_tp1.json").exists() and not (cdir / "raw" / "vllm_tp1.tail").exists()


def test_a_campaign_prompt_length_reaches_every_probe_and_the_run_id(pd):
    cdir = pd.campaign_dir("c")
    run = dict(_run(pd, "sglang", 2), isl=512)
    pd.emit_shards([run], cdir, "http://share/c", upload=False)
    spec = json.loads((cdir / "bundles" / "sglang_tp2.json").read_text())
    assert spec["args"][-2:] == ["--isl", "512"]
    ck = {"repo": "org/m", "profile": "fp8"}
    assert pd._run_id(ck, "v", "vllm", "1", 1, None, "h200_sxm", 512) != pd._run_id(
        ck, "v", "vllm", "1", 1, None, "h200_sxm"
    )


def test_reemitting_a_campaign_starts_it_over(pd, tmp_path):
    cdir = pd.campaign_dir("c")
    pd.emit_shards([_run(pd, "vllm")], cdir, "http://share/c", upload=False)
    (cdir / "raw").mkdir()
    (cdir / "raw" / "vllm_tp1.json").write_text("{}")
    pd.emit_shards([_run(pd, "vllm")], cdir, "http://share/c", upload=False)
    assert not (cdir / "raw").exists()


def test_the_serving_probe_runs_the_spec_script_on_the_unpacked_bundle(monkeypatch, tmp_path):
    sys.path.insert(0, str(COMPONENTS.parents[2]))
    from collector.probes import serving

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b"{}"
        info = tarfile.TarInfo("dummy_models/m__rep/config.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    spec = {"run_id": "r1", "backend": "vllm", "script": "probe_vllm.py", "env": {"X": "1"}, "bundle": "u/b.tgz"}
    spec["args"] = ["--model-override", "{BUNDLE}/dummy_models/m__rep", "--out", "{OUT}/raw_r1.json"]
    blobs = {"u/spec.json": json.dumps(spec).encode(), "u/b.tgz": buf.getvalue()}
    monkeypatch.setattr(serving, "_fetch", lambda url: blobs[url])
    seen = {}

    def fake_run(cmd, env, capture_output, text, timeout):
        seen.update(cmd=cmd, x=env.get("X"), offline=env.get("HF_HUB_OFFLINE"))
        model = Path(cmd[cmd.index("--model-override") + 1])
        seen["bundle"] = model.parents[1]
        assert (model / "config.json").read_text() == "{}"
        Path(cmd[cmd.index("--out") + 1]).write_text("{}")
        return types.SimpleNamespace(returncode=0, stdout="WROTE", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = serving.run({"spec": "u/spec.json"}, tmp_path)
    assert out["raw"] == "raw_r1.json" and out["failed"] is False
    assert seen["cmd"][1].endswith("opharness/components/probes/probe_vllm.py") and seen["x"] == "1"
    assert seen["offline"] == "1" and os.path.exists(tmp_path / "raw_r1.json")
    assert not seen["bundle"].exists()  # the unpacked bundle does not outlive the probe


def test_the_serving_probe_does_not_report_the_raw_of_an_earlier_attempt(monkeypatch, tmp_path):
    """A retry runs in the same shard dir: the raw an earlier attempt left there is not this run's result."""
    sys.path.insert(0, str(COMPONENTS.parents[2]))
    from collector.probes import serving

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz"):
        pass
    spec = {"run_id": "r1", "backend": "vllm", "script": "probe_vllm.py", "bundle": "u/b.tgz", "args": []}
    blobs = {"u/spec.json": json.dumps(spec).encode(), "u/b.tgz": buf.getvalue()}
    monkeypatch.setattr(serving, "_fetch", lambda url: blobs[url])
    (tmp_path / "raw_r1.json").write_text("{}")

    def timed_out(cmd, env, capture_output, text, timeout):
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(subprocess, "run", timed_out)
    out = serving.run({"spec": "u/spec.json"}, tmp_path)
    assert out["failed"] is True and out["raw"] is None and out["returncode"] is None


def test_a_gate_campaign_probes_what_each_gate_reads(pd, monkeypatch, capsys):
    """--gates: per gate, its repo at its kv class, prompt length and release. vLLM gemm is
    pinned to 0.31.0 apart from the 0.30.0 default; the DSA s512 gate reads a 512-token record;
    a no_serving floor needs no run; a repo the roster lacks is reported."""
    sys.path.insert(0, str(COMPONENTS))
    import gates

    def gate(name, op, repo, kv, **extra):
        return {"gate": name, "backend": "vllm", "op": op, "repo": repo, "kv": kv, "select": {}, **extra}

    rows = [
        gate("dsa_s512", "dsa_context_module", "org/m", "fp8", isl=512),
        gate("gemm", "gemm", "org/m", "auto"),
        gate("floor", "gemm", "org/m", "fp8", no_serving={"sm100": "cannot serve"}),
        gate("lost", "gemm", "org/x", "auto"),
    ]
    monkeypatch.setattr(gates, "gates_in_scope", lambda fw, sm, op=None, derive=False: rows)
    monkeypatch.setattr(gates, "gate_version", lambda g: "0.31.0" if g["op"] == "gemm" else "0.30.0")

    def roster(targets, system, full, backends, only, isl, version):
        return [
            dict(_run(pd, "vllm"), id=f"{kv}-{isl}-{version}", repo="org/m", kv_dtype=kv, isl=isl, version=version)
            for kv in (None, "fp8")
        ]

    monkeypatch.setattr(pd, "enumerate_runs", roster)
    runs = pd.gate_runs({}, "b200_sxm", ["vllm"])
    assert sorted(r["id"] for r in runs) == ["None-4096-0.31.0", "fp8-512-0.30.0"]
    assert "org/x kv=unquant (lost)" in capsys.readouterr().err
