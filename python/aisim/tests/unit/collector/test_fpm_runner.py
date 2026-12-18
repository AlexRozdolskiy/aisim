# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import collector.fpm_forward.runner as fpm_runner
import pytest
from collector.fpm_forward.config import FPMCollectionOptions, PrefillSamplingProfile, with_kv_warmup_defaults
from collector.fpm_forward.model_capability import ResolvedModelConfig, load_model_config
from collector.fpm_forward.native_artifact import COLLECTOR_PROVENANCE_FILENAME
from collector.fpm_forward.planner import BackendPolicy, FPMCell, build_collection_plan
from collector.fpm_forward.runner import (
    CHECKPOINT_SCHEMA,
    GLM_ARCHITECTURE,
    POINTS_FILENAME,
    POINTS_RECEIPT_FILENAME,
    REMOTE_EXIT_MARKER,
    REMOTE_WORKDIR,
    KubernetesCellRunner,
    _adapter_python_path,
    _cell_generator_overrides,
    _configured_sampling_metadata,
    _render_cell,
    _required_attempt_id,
    _runtime_collection_summary,
    _runtime_timing_summary,
    _validate_runtime_collection,
    run_collection,
)
from collector.fpm_forward.slurm import SlurmCellRunner
from collector.fpm_forward.types import ParallelTopology

from aisim.fpm_contract import FPM_CELL_LABEL

from . import test_fpm_profile_collection

pytestmark = pytest.mark.unit
hardware_profile = test_fpm_profile_collection.hardware_profile


def _runner(tmp_path) -> KubernetesCellRunner:
    runner = object.__new__(KubernetesCellRunner)
    runner.namespace = "test"
    runner.cell_dir = tmp_path
    runner.output_dir = tmp_path
    runner.expected_labels = {}
    return runner


def _multinode_manifest(path: Path) -> Path:
    path.write_text(
        """\
apiVersion: resource.nvidia.com/v1beta1
kind: ComputeDomain
metadata:
  name: cell-compute-domain
  namespace: test
spec:
  channel:
    resourceClaimTemplate:
      name: cell-compute-domain-channel
  numNodes: 0
---
apiVersion: leaderworkerset.x-k8s.io/v1
kind: LeaderWorkerSet
metadata:
  name: cell
  namespace: test
  labels:
    app.kubernetes.io/name: cell
    aiconfigurator.nvidia.com/cell: cell
spec:
  replicas: 1
  leaderWorkerTemplate:
    size: 2
"""
    )
    return path


def _podcliqueset_manifest(
    path: Path,
    *,
    spec: dict | None = None,
    include_compute_domain: bool = False,
) -> Path:
    workload = {
        "apiVersion": "grove.io/v1alpha1",
        "kind": "PodCliqueSet",
        "metadata": {
            "name": "cell",
            "namespace": "test",
            "labels": {
                "app.kubernetes.io/name": "cell",
                "aiconfigurator.nvidia.com/cell": "cell",
            },
        },
        "spec": spec
        or {
            "replicas": 1,
            "template": {
                "cliques": [
                    {"name": "leader", "spec": {"replicas": 1}},
                    {"name": "worker", "spec": {"replicas": 3}},
                ]
            },
        },
    }
    documents = [workload]
    if include_compute_domain:
        documents.insert(
            0,
            {
                "apiVersion": "resource.nvidia.com/v1beta1",
                "kind": "ComputeDomain",
                "metadata": {"name": "cell-compute-domain", "namespace": "test"},
                "spec": {
                    "channel": {
                        "resourceClaimTemplate": {
                            "name": "cell-compute-domain-channel",
                        }
                    },
                    "numNodes": 0,
                },
            },
        )
    path.write_text("\n---\n".join(json.dumps(document) for document in documents) + "\n")
    return path


def _write_provenance(path: Path, *, cell_id: str, plan_sha256: str = "plan-sha", attempt_id: str = "attempt"):
    path.write_text(
        json.dumps(
            {
                "schema_name": "aic_fpm_collector_provenance",
                "schema_version": 1,
                "cell_id": cell_id,
                "plan_sha256": plan_sha256,
                "attempt_id": attempt_id,
                "runtime": {"backend": "vllm", "backend_version": "0.24.0"},
            }
        )
    )


def _cell(*, phase: str = "prefill", dp: int = 1, strategy: str = "dep") -> FPMCell:
    return FPMCell(
        cell_id=f"cell-{phase}",
        workload_kind=phase,
        topology=ParallelTopology(tp=1, pp=1, dp=dp, moe_tp=1, moe_ep=dp, cp=1),
        weight_quantization="nvfp4",
        kv_cache_dtype="fp8",
        backend_policy=BackendPolicy("baseline", {}, {}),
        parallel_strategy=strategy,
        gemm_quant_mode="nvfp4",
        moe_quant_mode="nvfp4",
        fmha_quant_mode="fp8",
        comm_quant_mode="half",
    )


def _plan(cell: FPMCell, *, model_path="nvidia/GLM-5.2-NVFP4"):
    prefill_sampling = PrefillSamplingProfile.build(max_isl=8192, max_batch_size=None)
    return SimpleNamespace(
        sha256="plan-sha",
        model_path=model_path,
        system="b200_sxm",
        backend="vllm",
        cells=(cell,),
        options=SimpleNamespace(
            warmup_iterations=3,
            vllm_max_model_len=-1,
            prefill_sampling=prefill_sampling,
        ),
        capability=SimpleNamespace(
            architecture="GlmMoeDsaForCausalLM",
            model_config=load_model_config(model_path),
            support_level="native",
            template_id=None,
            template_version=None,
            aic_database_version="test",
        ),
        aic_revision="test-revision",
        to_dict=lambda: {"sha256": "plan-sha"},
    )


def _native_payload(*, phase: str, rank: int, dp: int, run_id: str = "run", prefill_history: int = 128) -> dict:
    point = {
        "point_type": phase,
        "benchmark_id": 1,
        "total_prefill_tokens": 257 if phase == "prefill" else 0,
        "total_kv_read_tokens": prefill_history if phase == "prefill" else 128,
        "batch_size": 4,
        "expected_cudagraph_mode": "PIECEWISE" if phase == "prefill" else "FULL",
        "expected_capture_size": 272 if phase == "prefill" else 4,
        "padding_tokens": 15 if phase == "prefill" else 0,
        "sample_reasons": ["post_capture"] if phase == "prefill" else ["capture"],
    }
    scheduled = {
        "num_prefill_requests": 4 if phase == "prefill" else 0,
        "sum_prefill_tokens": 257 if phase == "prefill" else 0,
        "sum_prefill_kv_tokens": prefill_history if phase == "prefill" else 0,
        "num_decode_requests": 0 if phase == "prefill" else 4,
        "sum_decode_kv_tokens": 0 if phase == "prefill" else 128,
    }
    rank_results = []
    for dp_rank in range(dp):
        rank_fpm = {
            "counter_id": 1,
            "dp_rank": dp_rank,
            "wall_time": 0.01 + dp_rank / 1000,
            "scheduled_requests": scheduled,
        }
        rank_results.append({"dp_rank": dp_rank, "fpms": [rank_fpm]})
    local_fpm = rank_results[rank]["fpms"][0]
    group_wall_time = max(item["fpms"][0]["wall_time"] for item in rank_results)
    payload = {
        "schema_version": 2,
        "artifact_type": "rank",
        "status": "complete",
        "valid": True,
        "usable": True,
        "timing_valid": True,
        "run_id": run_id,
        "grid_digest": "grid",
        "config": {"mode": phase},
        "coverage": {"expected_points": 1, "completed_points": 1, "skipped_points": 0},
        "dp": {"rank": rank, "size": dp},
        "results": [
            {
                "point": point,
                "fpms": [local_fpm],
            }
        ],
        "iteration_groups": [
            {
                "benchmark_id": 1,
                "point": point,
                "expected_dp_ranks": list(range(dp)),
                "complete": True,
                "wall_time": group_wall_time,
                "rank_results": rank_results,
            }
        ],
        "skipped_points": [],
        "missing_phases": [],
        "timing": {
            "benchmark_elapsed_seconds": 10.0 + rank,
            "measured_iteration_seconds": group_wall_time,
        },
    }
    if phase == "decode":
        payload["kvwarm"] = {"enabled": True, "warm_eligible": True, "skip_reason": None}
    return payload


def test_apply_skips_client_validation_and_verifies_created_object(tmp_path):
    runner = _runner(tmp_path)
    runner.manifest = tmp_path / "k8s_deploy.yaml"
    runner.manifest.write_text("apiVersion: v1\nkind: Pod\n")
    runner.kind = "Pod"
    runner.name = "pod-0"
    calls = []

    def kubectl(*args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(
            args,
            0,
            stdout=json.dumps({"kind": "Pod", "metadata": {"name": "pod-0", "labels": {}}}),
            stderr="",
        )

    runner._kubectl = kubectl
    runner.apply()

    assert calls[0][:2] == ("apply", "--validate=false")
    assert len(calls) == 2
    assert calls[1][:2] == ("get", "Pod/pod-0")


def test_multidoc_manifest_tracks_compute_domain_and_workload(monkeypatch, tmp_path):
    manifest = _multinode_manifest(tmp_path / "k8s_deploy.yaml")
    monkeypatch.setattr(fpm_runner, "_kubectl_command", lambda: ["kubectl"])

    runner = KubernetesCellRunner(manifest, tmp_path)

    assert runner.kind == "LeaderWorkerSet"
    assert runner.name == "cell"
    assert runner.namespace == "test"
    assert runner.resources == [
        ("ComputeDomain", "cell-compute-domain", "test"),
        ("LeaderWorkerSet", "cell", "test"),
    ]
    assert fpm_runner._expected_nodes(manifest) == 2


def test_podcliqueset_manifest_tracks_resource_and_uses_cell_label_selector(monkeypatch, tmp_path):
    manifest = _podcliqueset_manifest(tmp_path / "k8s_deploy.yaml")
    monkeypatch.setattr(fpm_runner, "_kubectl_command", lambda: ["kubectl"])

    documents = fpm_runner._manifest_documents(manifest)
    runner = KubernetesCellRunner(manifest, tmp_path)

    assert [document["kind"] for document in documents] == ["PodCliqueSet"]
    assert runner.kind == "PodCliqueSet"
    assert runner.name == "cell"
    assert runner.namespace == "test"
    assert runner.selector == f"{FPM_CELL_LABEL}=cell"
    assert runner.resources == [("PodCliqueSet", "cell", "test")]


def test_selector_uses_the_same_cell_label_for_every_workload_kind(monkeypatch, tmp_path):
    """Contract: pods are selected exclusively through FPM_CELL_LABEL with one
    spelling, whatever the workload kind."""

    monkeypatch.setattr(fpm_runner, "_kubectl_command", lambda: ["kubectl"])
    pod_manifest = tmp_path / "pod.yaml"
    pod_manifest.write_text(
        json.dumps(
            {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {
                    "name": "cell",
                    "namespace": "test",
                    "labels": {FPM_CELL_LABEL: "cell"},
                },
            }
        )
    )
    manifests = [
        pod_manifest,
        _multinode_manifest(tmp_path / "lws.yaml"),
        _podcliqueset_manifest(tmp_path / "pcs.yaml"),
    ]

    selectors = {KubernetesCellRunner(manifest, tmp_path).selector for manifest in manifests}

    assert selectors == {f"{FPM_CELL_LABEL}=cell"}


def test_workload_missing_the_cell_label_is_rejected_as_contract_violation(monkeypatch, tmp_path):
    monkeypatch.setattr(fpm_runner, "_kubectl_command", lambda: ["kubectl"])
    manifest = tmp_path / "pod.yaml"
    manifest.write_text(
        json.dumps(
            {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {
                    "name": "cell",
                    "namespace": "test",
                    "labels": {"app.kubernetes.io/name": "cell"},
                },
            }
        )
    )

    with pytest.raises(ValueError, match="does not carry the collector cell label"):
        KubernetesCellRunner(manifest, tmp_path)


def test_multidoc_manifest_tracks_compute_domain_and_podcliqueset(monkeypatch, tmp_path):
    manifest = _podcliqueset_manifest(
        tmp_path / "k8s_deploy.yaml",
        include_compute_domain=True,
    )
    monkeypatch.setattr(fpm_runner, "_kubectl_command", lambda: ["kubectl"])

    runner = KubernetesCellRunner(manifest, tmp_path)

    assert runner.kind == "PodCliqueSet"
    assert runner.resources == [
        ("ComputeDomain", "cell-compute-domain", "test"),
        ("PodCliqueSet", "cell", "test"),
    ]
    assert fpm_runner._expected_nodes(manifest) == 4


def test_expected_nodes_sums_podcliqueset_clique_replicas(tmp_path):
    manifest = _podcliqueset_manifest(
        tmp_path / "k8s_deploy.yaml",
        spec={
            "replicas": 1,
            "template": {
                "cliques": [
                    {"name": "leader", "spec": {"replicas": 1}},
                    {"name": "worker-a", "spec": {"replicas": 2}},
                    {"name": "worker-b", "spec": {"replicas": 4}},
                ]
            },
        },
    )

    assert fpm_runner._expected_nodes(manifest) == 7


@pytest.mark.parametrize(
    "replicas",
    [None, 0, 2, True],
    ids=["missing", "zero", "multiple", "boolean"],
)
def test_expected_nodes_rejects_podcliqueset_replicas_other_than_one(tmp_path, replicas):
    spec = {
        "template": {
            "cliques": [
                {"name": "leader", "spec": {"replicas": 1}},
            ]
        }
    }
    if replicas is not None:
        spec["replicas"] = replicas
    manifest = _podcliqueset_manifest(tmp_path / "k8s_deploy.yaml", spec=spec)

    with pytest.raises(ValueError, match=r"PodCliqueSet spec\.replicas must be 1"):
        fpm_runner._expected_nodes(manifest)


@pytest.mark.parametrize(
    "cliques",
    [[], {}, "leader"],
    ids=["empty", "mapping", "string"],
)
def test_expected_nodes_rejects_empty_or_non_list_podcliqueset_cliques(tmp_path, cliques):
    manifest = _podcliqueset_manifest(
        tmp_path / "k8s_deploy.yaml",
        spec={"replicas": 1, "template": {"cliques": cliques}},
    )

    with pytest.raises(ValueError, match="requires at least one clique"):
        fpm_runner._expected_nodes(manifest)


@pytest.mark.parametrize(
    ("clique", "error_type"),
    [
        (None, TypeError),
        ({}, TypeError),
        ({"name": "worker", "spec": {}}, ValueError),
        ({"name": "worker", "spec": {"replicas": 0}}, ValueError),
        ({"name": "worker", "spec": {"replicas": -1}}, ValueError),
        ({"name": "worker", "spec": {"replicas": True}}, ValueError),
        ({"name": "worker", "spec": {"replicas": "2"}}, ValueError),
        ("worker", TypeError),
    ],
    ids=[
        "null",
        "missing-spec",
        "missing-replicas",
        "zero",
        "negative",
        "boolean",
        "string-replicas",
        "non-mapping",
    ],
)
def test_expected_nodes_rejects_invalid_podcliqueset_clique(tmp_path, clique, error_type):
    manifest = _podcliqueset_manifest(
        tmp_path / "k8s_deploy.yaml",
        spec={"replicas": 1, "template": {"cliques": [clique]}},
    )

    with pytest.raises(
        error_type,
        match=r"(cliques must be mappings with spec|clique replicas must be positive integers)",
    ):
        fpm_runner._expected_nodes(manifest)


def test_apply_multidoc_manifest_verifies_every_resource(monkeypatch, tmp_path):
    manifest = _multinode_manifest(tmp_path / "k8s_deploy.yaml")
    monkeypatch.setattr(fpm_runner, "_kubectl_command", lambda: ["kubectl"])
    runner = KubernetesCellRunner(manifest, tmp_path)
    responses = iter(
        [
            subprocess.CompletedProcess([], 0, stdout="resources configured\n", stderr=""),
            subprocess.CompletedProcess(
                [],
                0,
                stdout=json.dumps(
                    {
                        "apiVersion": "resource.nvidia.com/v1beta1",
                        "kind": "ComputeDomain",
                        "metadata": {"name": "cell-compute-domain", "namespace": "test"},
                    }
                ),
                stderr="",
            ),
            subprocess.CompletedProcess(
                [],
                0,
                stdout=json.dumps(
                    {
                        "apiVersion": "leaderworkerset.x-k8s.io/v1",
                        "kind": "LeaderWorkerSet",
                        "metadata": {
                            "name": "cell",
                            "namespace": "test",
                            "labels": {
                                "app.kubernetes.io/name": "cell",
                                "aiconfigurator.nvidia.com/cell": "cell",
                            },
                        },
                    }
                ),
                stderr="",
            ),
        ]
    )
    calls = []

    def kubectl(*args, **kwargs):
        calls.append(args)
        return next(responses)

    runner._kubectl = kubectl
    runner.apply()

    assert calls[0][:2] == ("apply", "--validate=false")
    assert calls[1][:2] == ("get", "ComputeDomain/cell-compute-domain")
    assert calls[2][:2] == ("get", "LeaderWorkerSet/cell")


def test_apply_rejects_masked_failure_without_created_object(tmp_path):
    runner = _runner(tmp_path)
    runner.manifest = tmp_path / "k8s_deploy.yaml"
    runner.manifest.write_text("apiVersion: v1\nkind: Pod\n")
    runner.kind = "Pod"
    runner.name = "pod-0"
    runner._kubectl = lambda *args, **kwargs: subprocess.CompletedProcess(
        args,
        0,
        stdout="",
        stderr="error: context deadline exceeded\n",
    )

    with pytest.raises(RuntimeError, match="no verifiable object"):
        runner.apply()


def test_exec_checked_rejects_masked_remote_failure(tmp_path):
    runner = _runner(tmp_path)
    runner._kubectl = lambda *args, **kwargs: subprocess.CompletedProcess(
        args,
        0,
        stdout=f"{REMOTE_EXIT_MARKER}127\n",
        stderr="command terminated with exit code 127\n",
    )

    with pytest.raises(RuntimeError, match="remote_exit=127"):
        runner._exec_checked("pod-0", ["bash", f"{REMOTE_WORKDIR}/fpm_exec.sh"], timeout=10)


def test_prepare_attempt_clears_results_and_writes_runtime_provenance(tmp_path):
    runner = _runner(tmp_path)
    calls = []
    runner._exec_checked = lambda pod, command, timeout: calls.append((pod, command, timeout))

    runner.prepare_attempt(
        ["pod-0"],
        cell_id="cell-prefill",
        plan_sha256="plan-sha",
        attempt_id="attempt-1",
    )

    assert calls[0][1][:2] == ["find", "/results"]
    assert calls[1][1][:2] == ["bash", "-c"]
    assert "source /tmp/fpm-bench/collector-runtime-env.sh" in calls[1][1][2]
    command = calls[1][1][4:]
    assert command[:2] == ["python3", "-c"]
    payload = json.loads(command[3])
    assert payload == {
        "schema_name": "aic_fpm_collector_provenance",
        "schema_version": 1,
        "cell_id": "cell-prefill",
        "plan_sha256": "plan-sha",
        "attempt_id": "attempt-1",
    }
    assert command[4] == "collector-provenance.json"


@pytest.mark.parametrize("overlay_variable", ["PYTHONPATH", "PYTHONUSERBASE"])
@pytest.mark.parametrize("overlay,drift", [(False, False), (True, False), (True, True)])
def test_kubernetes_detection_and_preparation_use_same_runtime_environment(
    tmp_path, monkeypatch, overlay, drift, overlay_variable
):
    from aisim.support import versioning
    from aisim.support.schema import FPMDeployment

    image_site, overlay_site = tmp_path / "image-site", tmp_path / "overlay $(OVERLAY_ROOT) $$ site"
    for site, version in ((image_site, "0.28.0+image"), (overlay_site, "0.28.0+overlay")):
        package_site = (
            site
            if overlay_variable == "PYTHONPATH"
            else site / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
        )
        metadata = package_site / f"vllm-{version}.dist-info" / "METADATA"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(f"Name: vllm\nVersion: {version}\n")
    deployment = FPMDeployment(
        image="synthetic:image",
        extra_env=[
            {"name": "OVERLAY_ROOT", "value": "expanded-wrong-path"},
            {"name": overlay_variable, "value": str(overlay_site)},
        ]
        if overlay
        else None,
    )
    image_env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    image_env[overlay_variable] = str(image_site)
    image_env.pop("PYTHONNOUSERSITE", None)
    base_python = sys._base_executable
    probe_output = ""

    def probe_transport(command, *, payload=None, sensitive_values=(), sensitive_names=()):
        nonlocal probe_output
        if "create" in command:
            container = json.loads(payload)["spec"]["containers"][0]
            assert overlay_variable not in {item["name"] for item in container.get("env", [])}
            if not overlay:
                probe_output = subprocess.run(
                    [base_python, *container["command"][1:]], env=image_env, capture_output=True, text=True, check=True
                ).stdout
        if "exec" in command:
            assert overlay and json.loads(payload)[overlay_variable] == str(overlay_site)
            return subprocess.run(
                [base_python, *command[command.index("--") + 2 :]],
                input=payload,
                env={**image_env, "PATH": str(Path(base_python).parent) + os.pathsep + image_env["PATH"]},
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        if "logs" in command:
            return probe_output
        if "get" in command:
            return json.dumps({"status": {"containerStatuses": [{"state": {"terminated": {"exitCode": 0}}}]}})
        return ""

    monkeypatch.setattr(versioning, "_run", probe_transport)
    detected = versioning.detect_runtime_versions(deployment)
    expected = "0.28.0+overlay" if overlay else "0.28.0+image"
    assert detected["backend_version"] == expected

    cell_dir, results = tmp_path / "cell", tmp_path / "results"
    cell_dir.mkdir()
    results.mkdir()
    cell = _cell()
    worker_environment = {}
    _render_cell(
        _plan(cell),
        cell,
        cell_dir,
        {"K8sConfig": {"k8s_image": deployment.image, "extra_env": deployment.extra_env or []}},
        worker_environment=worker_environment,
    )
    workload = fpm_runner._workload_document(fpm_runner._manifest_documents(cell_dir / "k8s_deploy.yaml"))
    assert workload["kind"] == "Pod"
    assert "env" not in workload["spec"]["containers"][0]
    assert str(overlay_site) not in (cell_dir / fpm_runner.RUNTIME_ENV_FILENAME).read_text()
    monkeypatch.setattr(fpm_runner, "REMOTE_WORKDIR", str(cell_dir))
    monkeypatch.setattr(fpm_runner, "FPM_RESULTS_DIR", str(results))
    runner = _runner(cell_dir)
    runner._worker_environment = worker_environment
    if drift:
        runner._worker_environment[overlay_variable] = str(image_site)

    def kubectl(*args, timeout, check=True, stdin_text=None):
        assert args[0] == "exec" and ("-i" in args) == bool(stdin_text)
        program = list(args[args.index("--") + 1 :])
        # Run the emitted container command locally with our isolated image interpreter.
        program[-1] = program[-1].replace("python3", base_python)
        return subprocess.run(
            program, input=stdin_text, env=image_env, capture_output=True, text=True, timeout=timeout, check=check
        )

    runner._kubectl = kubectl
    if drift:
        with pytest.raises(RuntimeError, match="FPM observed runtime changed"):
            runner.prepare_attempt(
                ["pod-0"],
                cell_id=cell.cell_id,
                plan_sha256="plan-sha",
                attempt_id="attempt-1",
                runtime_backend_version=detected["backend_version"],
            )
        return
    runner.prepare_attempt(
        ["pod-0"],
        cell_id=cell.cell_id,
        plan_sha256="plan-sha",
        attempt_id="attempt-1",
        runtime_backend_version=detected["backend_version"],
    )
    provenance = json.loads((results / "collector-provenance.json").read_text())
    assert provenance["runtime"]["backend_version"] == expected


def test_passed_checkpoint_requires_attempt_identity():
    with pytest.raises(ValueError, match="has no attempt identity"):
        _required_attempt_id({"status": "passed"}, "cell-prefill")


def test_cleanup_verifies_workload_and_pods_are_deleted(tmp_path):
    runner = _runner(tmp_path)
    runner.manifest = tmp_path / "k8s_deploy.yaml"
    runner.kind = "Pod"
    runner.name = "pod-0"
    responses = iter(
        [
            subprocess.CompletedProcess([], 0, stdout="pod/pod-0 deleted\n", stderr=""),
            subprocess.CompletedProcess(
                [],
                1,
                stdout="",
                stderr='Error from server (NotFound): pods "pod-0" not found',
            ),
        ]
    )
    calls = []

    def kubectl(*args, **kwargs):
        calls.append(args)
        return next(responses)

    runner._kubectl = kubectl
    runner.pods = lambda **_kwargs: []

    runner.cleanup()

    assert "--cascade=foreground" in calls[0]


def test_cleanup_verifies_every_multidoc_resource_is_deleted(monkeypatch, tmp_path):
    manifest = _multinode_manifest(tmp_path / "k8s_deploy.yaml")
    monkeypatch.setattr(fpm_runner, "_kubectl_command", lambda: ["kubectl"])
    runner = KubernetesCellRunner(manifest, tmp_path)
    responses = iter(
        [
            subprocess.CompletedProcess([], 0, stdout="resources deleted\n", stderr=""),
            subprocess.CompletedProcess(
                [],
                1,
                stdout="",
                stderr='Error from server (NotFound): computedomains "cell-compute-domain" not found',
            ),
            subprocess.CompletedProcess(
                [],
                1,
                stdout="",
                stderr='Error from server (NotFound): leaderworkersets "cell" not found',
            ),
        ]
    )
    calls = []

    def kubectl(*args, **kwargs):
        calls.append(args)
        return next(responses)

    runner._kubectl = kubectl
    runner.pods = lambda **_kwargs: []
    runner.cleanup()

    assert calls[1][:2] == ("get", "ComputeDomain/cell-compute-domain")
    assert calls[2][:2] == ("get", "LeaderWorkerSet/cell")


def test_cleanup_escalates_stuck_foreground_delete_to_background(monkeypatch, tmp_path):
    """A controller that keeps reconciling children of a terminating parent can
    stall the foreground cascade forever (observed with LWS v0.6.0 while the
    workload was still unscheduled); cleanup must re-drive the stuck parent
    with a background delete and still verify NotFound before declaring the
    cell clean."""

    monkeypatch.setattr(fpm_runner, "CLEANUP_PROBE_INTERVAL_SECONDS", 0.0)
    runner = _runner(tmp_path)
    runner.manifest = tmp_path / "k8s_deploy.yaml"
    runner.kind = "LeaderWorkerSet"
    runner.name = "cell-agg"
    responses = iter(
        [
            subprocess.CompletedProcess([], 1, stdout="", stderr="error: timed out waiting for the condition\n"),
            subprocess.CompletedProcess([], 0, stdout=json.dumps({"metadata": {"name": "cell-agg"}}), stderr=""),
            subprocess.CompletedProcess([], 0, stdout="leaderworkerset.x-k8s.io/cell-agg deleted\n", stderr=""),
            subprocess.CompletedProcess(
                [],
                1,
                stdout="",
                stderr='Error from server (NotFound): leaderworkersets "cell-agg" not found',
            ),
        ]
    )
    calls = []

    def kubectl(*args, **kwargs):
        calls.append(args)
        return next(responses)

    runner._kubectl = kubectl
    runner.pods = lambda **_kwargs: []

    runner.cleanup()

    assert "--cascade=foreground" in calls[0]
    assert calls[2][:2] == ("delete", "LeaderWorkerSet/cell-agg")
    assert "--cascade=background" in calls[2]


def test_cleanup_fails_closed_when_background_escalation_cannot_converge(monkeypatch, tmp_path):
    monkeypatch.setattr(fpm_runner, "CLEANUP_PROBE_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(fpm_runner, "CLEANUP_ESCALATION_TIMEOUT_SECONDS", 0.0)
    runner = _runner(tmp_path)
    runner.manifest = tmp_path / "k8s_deploy.yaml"
    runner.kind = "LeaderWorkerSet"
    runner.name = "cell-agg"
    present = json.dumps({"metadata": {"name": "cell-agg"}})

    def kubectl(*args, **kwargs):
        if args[0] == "delete":
            failed = 1 if "--cascade=foreground" in args else 0
            return subprocess.CompletedProcess([], failed, stdout="", stderr="")
        return subprocess.CompletedProcess([], 0, stdout=present, stderr="")

    runner._kubectl = kubectl
    runner.pods = lambda **_kwargs: []

    with pytest.raises(RuntimeError, match="owned FPM resource remains after cleanup: LeaderWorkerSet/cell-agg"):
        runner.cleanup()


def test_cleanup_ignores_pods_already_terminating_after_foreground_delete(tmp_path):
    runner = _runner(tmp_path)
    runner.manifest = tmp_path / "k8s_deploy.yaml"
    runner.kind = "LeaderWorkerSet"
    runner.name = "cell"
    runner.selector = "app.kubernetes.io/name=cell"
    responses = iter(
        [
            subprocess.CompletedProcess([], 0, stdout="leaderworkerset/cell deleted\n", stderr=""),
            subprocess.CompletedProcess(
                [],
                1,
                stdout="",
                stderr='Error from server (NotFound): leaderworkersets "cell" not found',
            ),
            subprocess.CompletedProcess(
                [],
                0,
                stdout=json.dumps(
                    {
                        "items": [
                            {
                                "metadata": {
                                    "name": "cell-0",
                                    "deletionTimestamp": "2026-07-19T00:00:00Z",
                                }
                            }
                        ]
                    }
                ),
                stderr="",
            ),
        ]
    )
    runner._kubectl = lambda *args, **kwargs: next(responses)

    runner.cleanup()


def test_cleanup_rejects_nonterminating_pod_after_foreground_delete(monkeypatch, tmp_path):
    monkeypatch.setattr(fpm_runner, "CLEANUP_PROBE_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(fpm_runner, "CLEANUP_ESCALATION_TIMEOUT_SECONDS", 0.0)
    runner = _runner(tmp_path)
    runner.manifest = tmp_path / "k8s_deploy.yaml"
    runner.kind = "LeaderWorkerSet"
    runner.name = "cell"
    runner.selector = "app.kubernetes.io/name=cell"
    responses = iter(
        [
            subprocess.CompletedProcess([], 0, stdout="leaderworkerset/cell deleted\n", stderr=""),
            subprocess.CompletedProcess(
                [],
                1,
                stdout="",
                stderr='Error from server (NotFound): leaderworkersets "cell" not found',
            ),
            subprocess.CompletedProcess(
                [],
                0,
                stdout=json.dumps({"items": [{"metadata": {"name": "cell-0"}}]}),
                stderr="",
            ),
        ]
    )
    runner._kubectl = lambda *args, **kwargs: next(responses)

    with pytest.raises(RuntimeError, match="owned FPM pods remain"):
        runner.cleanup()


def test_cleanup_rejects_a_remaining_workload(monkeypatch, tmp_path):
    monkeypatch.setattr(fpm_runner, "CLEANUP_PROBE_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(fpm_runner, "CLEANUP_ESCALATION_TIMEOUT_SECONDS", 0.0)
    runner = _runner(tmp_path)
    runner.manifest = tmp_path / "k8s_deploy.yaml"
    runner.kind = "Pod"
    runner.name = "pod-0"
    present = subprocess.CompletedProcess(
        [],
        0,
        stdout=json.dumps({"kind": "Pod", "metadata": {"name": "pod-0"}}),
        stderr="",
    )
    responses = iter(
        [
            subprocess.CompletedProcess([], 0, stdout="pod/pod-0 deleted\n", stderr=""),
            present,
            subprocess.CompletedProcess([], 0, stdout="pod/pod-0 deleted\n", stderr=""),
            present,
        ]
    )
    runner._kubectl = lambda *args, **kwargs: next(responses)

    with pytest.raises(RuntimeError, match="resource remains"):
        runner.cleanup()


def test_collect_rejects_masked_copy_without_benchmark_files(tmp_path):
    runner = _runner(tmp_path)
    runner._exec_checked = lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout="", stderr="")
    runner._kubectl = lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="did not return a /results file manifest"):
        runner.collect(["pod-0"])


def test_stage_rejects_masked_truncated_copy(tmp_path):
    runner = _runner(tmp_path)
    source = tmp_path / "run.sh"
    source.write_text("#!/bin/sh\n")
    calls = []

    def exec_checked(pod, command, *, timeout):
        calls.append(command)
        if command[:2] == ["python3", "-c"]:
            raise RuntimeError("remote hash mismatch")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    runner._exec_checked = exec_checked
    runner._kubectl = lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout="", stderr="reset\n")

    with pytest.raises(RuntimeError, match="failed to stage an exact copy"):
        runner.stage(["pod-0"], [source])
    assert hashlib.sha256(source.read_bytes()).hexdigest() in calls[-1]


def test_collect_rejects_masked_partial_copy(tmp_path):
    # exercise the raw-copy path: these fixtures model uncompressed transfers
    runner = _runner(tmp_path)
    runner._exec_checked = lambda pod, command, timeout: (_ for _ in ()).throw(RuntimeError("remote_exit=127"))
    payloads = {
        "benchmark.json": b'{"status":"complete"}\n',
        "benchmark_dp1.json": b'{"status":"complete"}\n',
    }
    runner._remote_result_manifest = lambda pod: {
        name: {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        for name, payload in payloads.items()
    }

    def kubectl(*args, **kwargs):
        if args[0] == "cp":
            name = args[1].split(":/results/", 1)[1]
            destination = Path(args[2])
            if name == "benchmark.json":
                destination.write_bytes(payloads[name])
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="connection reset by peer\n")

    runner._kubectl = kubectl

    with pytest.raises(RuntimeError, match=r"failed to collect exact result file 'benchmark_dp1\.json'"):
        runner.collect(["pod-0"])


def test_collect_retries_one_file_without_recopying_verified_files(tmp_path):
    runner = _runner(tmp_path)
    payloads = {
        "benchmark.json": b'{"status":"complete"}\n',
        "engine.stderr.log": b"done\n",
    }
    runner._remote_result_manifest = lambda pod: {
        name: {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        for name, payload in payloads.items()
    }
    attempts: dict[str, int] = {}

    def kubectl(*args, **kwargs):
        if args[0] == "cp":
            name = args[1].split(":/results/", 1)[1]
            attempts[name] = attempts.get(name, 0) + 1
            payload = payloads[name]
            Path(args[2]).write_bytes(payload[:-1] if attempts[name] == 1 else payload)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="connection reset by peer\n")

    runner._kubectl = kubectl
    runner.collect(["pod-0"])

    assert attempts == {"benchmark.json": 2, "engine.stderr.log": 2}
    runner.collect(["pod-0"])
    assert attempts == {"benchmark.json": 2, "engine.stderr.log": 2}


def test_collect_accepts_exact_remote_manifest(tmp_path):
    # exercise the raw-copy path: these fixtures model uncompressed transfers
    runner = _runner(tmp_path)
    runner._exec_checked = lambda pod, command, timeout: (_ for _ in ()).throw(RuntimeError("remote_exit=127"))
    payloads = {"benchmark.json": b'{"status":"complete"}\n', "engine.stderr.log": b"done\n"}
    runner._remote_result_manifest = lambda pod: {
        name: {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        for name, payload in payloads.items()
    }

    def kubectl(*args, **kwargs):
        if args[0] == "cp":
            name = args[1].split(":/results/", 1)[1]
            destination = Path(args[2])
            destination.write_bytes(payloads[name])
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    runner._kubectl = kubectl
    runner.collect(["pod-0"])
    assert (tmp_path / "raw" / "pod-0" / "benchmark.json").read_bytes() == payloads["benchmark.json"]


@pytest.mark.parametrize("failure", ["interrupted_copy", "redaction", None])
def test_collect_only_publishes_sanitized_diagnostics(tmp_path, monkeypatch, failure):
    import tempfile

    runner = _runner(tmp_path)
    # A campaign-local TMPDIR must still keep private bytes out of the archive.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    # A short private value can also occur in the native measurement.
    runner._private_values = ("42",)
    payloads = {
        "benchmark.json": b'{"latency_ms": 42}\n',
        "benchmark.repetitions.jsonl": b'{"elapsed":42}\n',
        "nested/server-info.json": b'{"environment":"42"}',
        "resolved-config.json": b'{"worker":"42"}',
        "worker.log": b"debug 42",
        "worker.bin": b"\xff42",
        "third-party.json": b'{"schema_version":"aisimulate-runtime-observation/v1","value":"42"}',
    }
    raw = tmp_path / "raw" / "pod-0"
    runner._remote_result_manifest = lambda pod: {name: _expected_meta(data) for name, data in payloads.items()}

    def kubectl(*args, **kwargs):
        if args[0] == "cp":
            name = args[1].split(":/results/", 1)[1]
            destination = Path(args[2])
            destination.write_bytes(payloads[name])
            if not name.startswith("benchmark"):
                assert not destination.is_relative_to(tmp_path)
                assert not (raw / name).exists()
                if failure == "interrupted_copy":
                    raise KeyboardInterrupt
        return subprocess.CompletedProcess(args, 0, stdout="worker 42", stderr="")

    runner._kubectl = kubectl
    if failure == "redaction":

        def deny_redaction(*args, **kwargs):
            raise OSError("redaction failed")

        monkeypatch.setattr(fpm_runner, "redact_diagnostics", deny_redaction)

    if failure:
        with pytest.raises(KeyboardInterrupt if failure == "interrupted_copy" else OSError):
            runner.collect(["pod-0"])
        assert sorted(path.name for path in raw.rglob("*") if path.is_file()) == [
            "benchmark.json",
            "benchmark.repetitions.jsonl",
        ]
    else:
        runner.collect(["pod-0"])
        assert json.loads((raw / "nested/server-info.json").read_text()) == {"environment": "<redacted>"}
        assert json.loads((raw / "resolved-config.json").read_text()) == {"worker": "<redacted>"}
        assert (raw / "worker.log").read_text() == "debug <redacted>"
        assert (tmp_path / "logs/pod-0.container.log").read_text() == "worker <redacted>"
        assert not (raw / "worker.bin").exists()
        assert json.loads((raw / "third-party.json").read_text())["value"] == "<redacted>"
    for name in ("benchmark.json", "benchmark.repetitions.jsonl"):
        assert (raw / name).read_bytes() == payloads[name]


def test_collect_accepts_headless_worker_without_benchmark_artifact(tmp_path):
    runner = _runner(tmp_path)
    payloads = {
        "pod-0": {"benchmark.json": b'{"status":"complete"}\n', "engine.log": b"leader\n"},
        "pod-1": {"engine.log": b"headless\n"},
    }
    runner._remote_result_manifest = lambda pod: {
        name: {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        for name, payload in payloads[pod].items()
    }

    def kubectl(*args, **kwargs):
        if args[0] == "cp":
            pod = args[1].split("/", 1)[1].split(":", 1)[0]
            name = args[1].split(":/results/", 1)[1]
            destination = Path(args[2])
            destination.write_bytes(payloads[pod][name])
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    runner._kubectl = kubectl
    runner.collect(["pod-0", "pod-1"])

    assert (tmp_path / "raw" / "pod-0" / "benchmark.json").is_file()
    assert not (tmp_path / "raw" / "pod-1" / "benchmark.json").exists()


def test_formal_prefill_render_preserves_the_complete_collector_axis():
    cell = _cell()
    plan = _plan(cell)
    overrides = _cell_generator_overrides(plan, cell, {})
    args = overrides["params"]["agg"]["extra_cli_args"]

    assert args[args.index("--benchmark-mode") + 1] == "prefill"
    assert args[args.index("--benchmark-warmup-iterations") + 1] == "3"
    assert args[args.index("--max-model-len") + 1] == "-1"
    assert args[args.index("--max-num-batched-tokens") + 1] == "8192"
    assert args[args.index("--prefill-max-new-token-samples") + 1] == "199"
    assert "--prefix-max-batch-size-samples" not in args
    assert int(args[args.index("--prefill-max-kv-read-token-samples") + 1]) > 16
    assert "--scheduler-cls" not in args
    assert "--max-num-seqs" not in args
    assert "--gpu-memory-utilization" not in args
    compilation = json.loads(args[args.index("--compilation-config") + 1])
    assert compilation["max_cudagraph_capture_size"] == 2048
    assert len(compilation["cudagraph_capture_sizes"]) == 99
    env_names = {item["name"] for item in overrides["K8sConfig"]["extra_env"]}
    assert "DYN_FPM_CASE_CONFIG" not in env_names
    assert "PYTHONPATH" not in env_names


def test_cell_generator_overrides_preserve_explicit_scheduler_and_merge_resource_labels():
    cell = _cell()
    base = {
        "K8sConfig": {
            "fpm_resource_labels": {"kai.scheduler/queue": "team-a"},
            "worker_extra_pod_spec": {"schedulerName": "kai-scheduler"},
        }
    }

    overrides = _cell_generator_overrides(_plan(cell), cell, base)
    k8s = overrides["K8sConfig"]

    assert k8s["worker_extra_pod_spec"]["schedulerName"] == "kai-scheduler"
    assert k8s["fpm_resource_labels"] == {
        "kai.scheduler/queue": "team-a",
        "aiconfigurator.nvidia.com/owned-by": "fpm-forward-collector",
        "aiconfigurator.nvidia.com/plan": "plan-sha",
        "aiconfigurator.nvidia.com/cell": cell.cell_id,
    }


def test_policy_override_cannot_change_the_cell_identity_label():
    """Pod-selection isolation rests on FPM_CELL_LABEL equaling the cell id;
    a backend policy that remaps it after the merge must fail the render."""

    cell = _cell()
    hijacking_policy = BackendPolicy(
        "hijack",
        {"K8sConfig": {"fpm_resource_labels": {FPM_CELL_LABEL: "another-cell"}}},
        {},
    )
    cell = dataclasses.replace(cell, backend_policy=hijacking_policy)

    with pytest.raises(ValueError, match="must equal the cell id after overrides"):
        _cell_generator_overrides(_plan(cell), cell, {})


def test_decode_render_keeps_dynamo_runtime_limits_and_capture_axis():
    cell = _cell(phase="decode")
    args = _cell_generator_overrides(_plan(cell), cell, {})["params"]["agg"]["extra_cli_args"]

    assert args[args.index("--benchmark-mode") + 1] == "decode"
    assert args[args.index("--max-model-len") + 1] == "-1"
    assert "--max-num-batched-tokens" not in args
    assert "--max-num-seqs" not in args
    assert "--compilation-config" not in args
    assert "--prefill-max-new-token-samples" not in args


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [("tep", "enabled"), ("dep", "enabled"), ("pure_tp", "enabled"), ("tp", "disabled")],
)
def test_decode_checkpoint_records_rendered_prefix_caching_policy(strategy, expected):
    cell = _cell(phase="decode", strategy=strategy)

    assert _configured_sampling_metadata(_plan(cell), cell, smoke=False) == {"decode_prefix_caching": expected}


@pytest.mark.parametrize(
    ("strategy", "argument"),
    [("pure_tp", "--no-enable-prefix-caching"), ("tp", "--enable-prefix-caching")],
)
def test_decode_render_rejects_policy_prefix_caching_conflict(strategy, argument):
    cell = _cell(phase="decode", strategy=strategy)
    cell = dataclasses.replace(
        cell,
        backend_policy=BackendPolicy(
            "conflict",
            {"params": {"agg": {"extra_cli_args": [argument]}}},
            {},
        ),
    )

    with pytest.raises(ValueError, match="requires prefix caching"):
        _cell_generator_overrides(_plan(cell), cell, {})


def _glm53flash_probe_and_collection(root: Path, tp: int):
    """The guided GLM-5.3-Flash collection plan of a pure-TP deployment and the runtime probe of its launch."""
    from collector.fpm_forward.runtime_probe import build_runtime_probe_plan

    from .test_fpm_runtime_memory import _probe_backed_glm_plan

    root.mkdir()
    plan, _overrides = _probe_backed_glm_plan(root, tp=tp)
    return plan, build_runtime_probe_plan(f"gb300-tp{tp}", plan.runtime_launch, plan.runtime_instrumentation)


def test_single_gpu_decode_keeps_prefix_caching_only_for_glm53flash(tmp_path):
    # A dense model and a MoE model other than GLM-5.3-Flash keep their single-GPU decode launch: each point admits
    # synthetic full-context requests, so prefix caching stays off.
    for architecture in ("Qwen3ForCausalLM", "Qwen3MoeForCausalLM"):
        cell = _cell(phase="decode", strategy="single")
        plan = _plan(cell)
        plan.capability.architecture = architecture
        assert _cell_generator_overrides(plan, cell, {})["params"]["agg"]["extra_cli_args"] == [
            "--distributed-executor-backend",
            "mp",
            "--distributed-timeout-seconds",
            "1800",
            "--no-enable-log-requests",
            "--no-enable-prefix-caching",
            "--benchmark-timeout",
            "10800",
            "--benchmark-mode",
            "decode",
            "--benchmark-warmup-iterations",
            "3",
            "--max-model-len",
            "-1",
        ]
        assert _configured_sampling_metadata(plan, cell, smoke=False) == {"decode_prefix_caching": "disabled"}

    # GLM-5.3-Flash at TP 1 runs on one GPU too. Its producer seeds real KV through prefix caching, and the runtime
    # probe of the deployment keeps the same setting, so the decode evidence of probe and collection can match.
    collection, probe = _glm53flash_probe_and_collection(tmp_path / "tp1", 1)
    for plan, smokes in ((collection, (False, True)), (probe, (False,))):
        [cell] = [cell for cell in plan.cells if cell.workload_kind == "decode"]
        assert cell.parallel_strategy == "single"
        for smoke in smokes:
            args = _cell_generator_overrides(plan, cell, {}, smoke=smoke)["params"]["agg"]["extra_cli_args"]
            assert "--no-enable-prefix-caching" not in args
            assert _configured_sampling_metadata(plan, cell, smoke=smoke)["decode_prefix_caching"] == "enabled"


def test_glm53flash_tp1_renders_the_unchanged_tp4_launch(tmp_path):
    from .test_fpm_glm53flash_prefix_seed import LOADED_REVISION

    def launches(tp):
        rendered = {}
        collection, probe = _glm53flash_probe_and_collection(tmp_path / f"tp{tp}", tp)
        for name, plan, smokes in (("collection", collection, (False, True)), ("probe", probe, (False,))):
            for cell in plan.cells:
                for smoke in smokes:
                    args = _cell_generator_overrides(plan, cell, {}, smoke=smoke)["params"]["agg"]["extra_cli_args"]
                    metadata = _configured_sampling_metadata(plan, cell, smoke=smoke)
                    rendered[name, cell.workload_kind, smoke] = (args, metadata)
        return rendered

    # The engine arguments of the TP 4 probe and collection cells, as before.
    runtime = [
        "--distributed-executor-backend",
        "mp",
        "--distributed-timeout-seconds",
        "1800",
        "--no-enable-log-requests",
    ]
    observed = [
        "--worker-cls",
        "fpm_runtime_instrumentation.ObservedWorker",
        "--scheduler-cls",
        "fpm_runtime_instrumentation.ObservedInstrumentedScheduler",
    ]
    prefill = [*runtime, "--no-async-scheduling", "--language-model-only", "--revision", LOADED_REVISION, *observed]
    decode = [*runtime, "--language-model-only", "--revision", LOADED_REVISION, "--no-async-scheduling", *observed]
    points = ["--benchmark-points-file", "/tmp/fpm-bench/benchmark-points.json"]
    limits = ["--max-num-batched-tokens", "8192", "--max-num-seqs", "256"]

    def timing(phase):
        return [
            "--benchmark-timeout",
            "10800",
            "--benchmark-mode",
            phase,
            "--benchmark-warmup-iterations",
            "0",
            "--max-model-len",
            "1048576",
        ]

    smoke_prefill = ["--prefill-max-new-token-samples", "2", "--prefill-max-kv-read-token-samples", "2"]
    smoke_decode = ["--decode-max-kv-read-token-samples", "2", "--decode-max-batch-size-samples", "2"]
    expected = {
        ("collection", "prefill", False): [
            *prefill,
            "--cudagraph-metrics",
            *timing("prefill"),
            *points,
            "--prefill-max-kv-read-token-samples",
            "24",
            *limits,
        ],
        ("collection", "prefill", True): [
            *prefill,
            "--cudagraph-metrics",
            *timing("prefill"),
            *points,
            *smoke_prefill,
            "--prefix-max-batch-size-samples",
            "1",
            *limits,
        ],
        ("collection", "decode", False): [*decode, "--cudagraph-metrics", *timing("decode"), *points, *limits],
        ("collection", "decode", True): [
            *decode,
            "--cudagraph-metrics",
            *timing("decode"),
            *points,
            *smoke_decode,
            *limits,
        ],
        ("probe", "prefill", False): [
            *prefill,
            *timing("prefill"),
            "--prefill-max-kv-read-token-samples",
            "2",
            "--prefill-max-new-token-samples",
            "2",
            "--prefix-max-batch-size-samples",
            "2",
            *limits,
        ],
        ("probe", "decode", False): [*decode, *timing("decode"), *smoke_decode, *limits],
    }
    tp4 = launches(4)
    assert {key: args for key, (args, _metadata) in tp4.items()} == expected
    # A TP 1 deployment renders the same engine arguments and checkpoint metadata, so its decode keeps prefix caching.
    assert launches(1) == tp4


def test_glm53flash_decode_refuses_a_policy_without_prefix_caching(tmp_path):
    policy = BackendPolicy("conflict", {"params": {"agg": {"extra_cli_args": ["--no-enable-prefix-caching"]}}}, {})
    refusals = {
        1: "GLM-5.3-Flash decode requires prefix caching in every strategy. The producer seeds real KV through it",
        # A KV warm-up strategy keeps its own reason.
        4: "FPM decode strategy 'pure_tp' requires prefix caching for KV warm-up",
    }
    for tp, refusal in refusals.items():
        for plan in _glm53flash_probe_and_collection(tmp_path / f"tp{tp}", tp):
            [cell] = [cell for cell in plan.cells if cell.workload_kind == "decode"]
            with pytest.raises(ValueError) as error:
                _cell_generator_overrides(plan, dataclasses.replace(cell, backend_policy=policy), {})
            assert str(error.value) == refusal


def test_formal_prefill_metadata_records_candidate_axis_counts():
    cell = _cell()

    assert _configured_sampling_metadata(_plan(cell), cell, smoke=False) == {
        "prefill_cudagraph_capture_size_count": 99,
        "prefill_requested_new_token_axis_count": 199,
        "prefill_max_new_token_samples": 199,
    }


def test_runtime_graph_policy_metadata_does_not_invent_axis_counts():
    cell = _cell()
    plan = _plan(cell)
    plan.options.prefill_sampling = PrefillSamplingProfile.build(
        max_isl=8192, max_batch_size=256, cudagraph_policy="runtime"
    )
    assert _configured_sampling_metadata(plan, cell, smoke=False) == {
        "prefill_cudagraph_policy": "runtime",
        "prefill_cudagraph_capture_size_count": None,
        "prefill_requested_new_token_axis_count": None,
        "prefill_max_new_token_samples": None,
    }
    assert _configured_sampling_metadata(plan, cell, smoke=True) == {
        "prefill_cudagraph_policy": "runtime",
        "prefill_max_new_token_samples": 2,
    }


@pytest.mark.parametrize("argument", ["--compilation-config", "--cudagraph-capture-sizes=[1,2]"])
def test_runtime_graph_policy_rejects_backend_capture_overrides(argument):
    cell = dataclasses.replace(
        _cell(), backend_policy=BackendPolicy("conflict", {"params": {"agg": {"extra_cli_args": [argument]}}}, {})
    )
    plan = _plan(cell)
    plan.options.prefill_sampling = PrefillSamplingProfile.build(
        max_isl=8192, max_batch_size=256, cudagraph_policy="runtime"
    )
    with pytest.raises(ValueError, match="runtime prefill CUDA-graph policy cannot use backend capture overrides"):
        _cell_generator_overrides(plan, cell, {})


@pytest.mark.parametrize(
    "override",
    [
        {"kv_cache_free_gpu_memory_fraction": 0.8},
        {"extra_cli_args": ["--gpu-memory-utilization", "0.8"]},
        {"extra_cli_args": ["--gpu-memory-utilization=0.8"]},
        {"extra_cli_args": ["--gpu-memory-utilization 0.8"]},
    ],
)
def test_backend_policy_cannot_change_collector_memory_fraction(override):
    cell = dataclasses.replace(_cell(), backend_policy=BackendPolicy("conflict", {"params": {"agg": override}}, {}))
    plan = _plan(cell)
    plan.options.gpu_memory_utilization = 0.9
    with pytest.raises(ValueError, match="backend policy cannot .*--fpm-gpu-memory-utilization"):
        _cell_generator_overrides(plan, cell, {})


def test_cell_render_adds_one_collector_owned_benchmark_timeout():
    cell = _cell()
    plan = _plan(cell)
    plan.options.warmup_iterations = 2

    args = _cell_generator_overrides(plan, cell, {})["params"]["agg"]["extra_cli_args"]

    assert args.count("--benchmark-timeout") == 1
    assert args[args.index("--benchmark-timeout") + 1] == "10800"
    assert args[args.index("--benchmark-warmup-iterations") + 1] == "2"


def test_explicit_prefill_batch_limit_does_not_override_dynamo_sampling():
    cell = _cell()
    plan = _plan(cell)
    plan.options.prefill_sampling = PrefillSamplingProfile.build(max_isl=1000, max_batch_size=16)

    args = _cell_generator_overrides(plan, cell, {})["params"]["agg"]["extra_cli_args"]

    assert args[args.index("--max-num-seqs") + 1] == "16"
    assert "--prefix-max-batch-size-samples" not in args
    assert args[args.index("--prefill-max-new-token-samples") + 1] == "132"
    compilation = json.loads(args[args.index("--compilation-config") + 1])
    assert compilation["max_cudagraph_capture_size"] == 1000
    assert compilation["cudagraph_capture_sizes"][-1] == 1000


def test_smoke_uses_native_axis_limits_instead_of_explicit_cases():
    cell = _cell()
    args = _cell_generator_overrides(_plan(cell), cell, {}, smoke=True)["params"]["agg"]["extra_cli_args"]

    assert args[args.index("--max-model-len") + 1] == "-1"
    assert args[args.index("--prefill-max-new-token-samples") + 1] == "2"
    assert args[args.index("--prefill-max-kv-read-token-samples") + 1] == "2"
    assert args[args.index("--prefix-max-batch-size-samples") + 1] == "1"


def test_native_collection_validation_accepts_balanced_total_points(tmp_path):
    cell = _cell(dp=2)
    for rank in range(2):
        path = tmp_path / f"pod-{rank}" / ("benchmark.json" if rank == 0 else "benchmark_dp1.json")
        path.parent.mkdir()
        _write_provenance(path.parent / "collector-provenance.json", cell_id=cell.cell_id)
        path.write_text(json.dumps(_native_payload(phase="prefill", rank=rank, dp=2)))

    assert _validate_runtime_collection(cell, tmp_path) == 1
    assert _runtime_collection_summary(cell, tmp_path) == {
        "measured_point_count": 1,
        "measured_batch_size_axis_count": 1,
        "measured_kv_read_axis_count": 1,
        "measured_new_token_axis_count": 1,
        "native_kv_seed_regime_counts": {"unreported": 1},
    }

    second_rank = tmp_path / "pod-1" / "benchmark_dp1.json"
    payload = json.loads(second_rank.read_text())
    payload["grid_digest"] = "different"
    second_rank.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="different run identities"):
        _validate_runtime_collection(cell, tmp_path)


@pytest.mark.parametrize(
    ("phase", "regime", "stamp", "kv_tokens"),
    [
        ("prefill", "real_prefix", "prefill_real_seed", 128),
        ("prefill", "real_prefix", "prefill_real_seed", 0),
        ("prefill", "fake_prefix", "prefill_fake_prefix", 128),
        ("prefill", "not_applicable", None, 0),
        ("decode", "real_kv", "kvwarm_real_kv", 128),
        ("decode", "fake_fallback", "kvwarm_fake_fallback", 128),
        ("decode", "skip:dense_model", None, 128),
    ],
)
def test_native_seed_diagnostics_report_observed_regime(tmp_path, phase, regime, stamp, kv_tokens):
    cell = _cell(phase=phase, strategy="dense_tp")
    payload = _native_payload(phase=phase, rank=0, dp=1)
    row = payload["results"][0]
    row["kv_seed_regime"] = regime
    row["point"]["total_kv_read_tokens"] = kv_tokens
    if stamp:
        row["point"]["sample_reasons"].append(stamp)
    if phase == "prefill":
        row["fpms"][0]["scheduled_requests"]["sum_prefill_kv_tokens"] = kv_tokens
    if regime.startswith("skip:"):
        payload["kvwarm"] = {"enabled": True, "warm_eligible": False, "skip_reason": "dense_model"}
    pod = tmp_path / "pod-0"
    pod.mkdir()
    _write_provenance(pod / "collector-provenance.json", cell_id=cell.cell_id)
    (pod / "benchmark.json").write_text(json.dumps(payload))

    summary = _runtime_collection_summary(cell, tmp_path)
    assert summary["native_kv_seed_regime_counts"] == {regime: 1}
    if phase == "decode":
        assert summary["native_kvwarm"] == payload["kvwarm"]


@pytest.mark.parametrize("regime", ["real_prefix", "fake_prefix", "not_applicable"])
@pytest.mark.parametrize("kv_tokens", [0, 128])
def test_native_seed_diagnostics_reject_contradictory_injection_evidence(tmp_path, regime, kv_tokens):
    cell = _cell()
    payload = _native_payload(phase="prefill", rank=0, dp=1)
    payload["results"][0]["kv_seed_regime"] = regime
    payload["results"][0]["point"]["total_kv_read_tokens"] = kv_tokens
    payload["results"][0]["fpms"][0]["scheduled_requests"]["sum_prefill_kv_tokens"] = kv_tokens
    if regime != "real_prefix":
        payload["results"][0]["point"]["sample_reasons"].append("prefill_real_seed")
    pod = tmp_path / "pod-0"
    pod.mkdir()
    _write_provenance(pod / "collector-provenance.json", cell_id=cell.cell_id)
    (pod / "benchmark.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="kv_seed_regime disagrees"):
        _runtime_collection_summary(cell, tmp_path)


@pytest.mark.parametrize("kv_tokens", [0, 128])
def test_native_seed_diagnostics_reject_rank_evidence_disagreement(tmp_path, kv_tokens):
    cell = _cell(dp=2)
    for rank in range(2):
        path = tmp_path / f"pod-{rank}" / ("benchmark.json" if rank == 0 else "benchmark_dp1.json")
        path.parent.mkdir()
        payload = _native_payload(phase="prefill", rank=rank, dp=2)
        payload["results"][0]["point"]["sample_reasons"].append("prefill_real_seed")
        payload["results"][0]["point"]["total_kv_read_tokens"] = kv_tokens
        payload["results"][0]["fpms"][0]["scheduled_requests"]["sum_prefill_kv_tokens"] = kv_tokens
        if rank == 0:
            payload["results"][0]["kv_seed_regime"] = "real_prefix"
        _write_provenance(path.parent / "collector-provenance.json", cell_id=cell.cell_id)
        path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="DP ranks disagree on per-point KV seed regime"):
        _runtime_collection_summary(cell, tmp_path)


@pytest.mark.parametrize(
    ("phase", "regime", "stamp", "kv_tokens", "scheduled_kv_tokens", "error"),
    [
        ("decode", "real_prefix", "prefill_real_seed", 128, 128, "requires prefill"),
        ("decode", "fake_prefix", "prefill_fake_prefix", 128, 128, "requires prefill"),
        ("prefill", "fake_prefix", "prefill_fake_prefix", 0, 0, "requires cached prefill"),
        ("prefill", "real_prefix", "prefill_real_seed", -1, -1, "invalid totals"),
        ("prefill", "real_prefix", "prefill_real_seed", 0, 128, "workload mismatch"),
    ],
)
def test_native_prefix_seed_diagnostics_reject_invalid_workload(
    tmp_path, phase, regime, stamp, kv_tokens, scheduled_kv_tokens, error
):
    cell = _cell(phase=phase)
    payload = _native_payload(phase=phase, rank=0, dp=1)
    row = payload["results"][0]
    row["kv_seed_regime"] = regime
    row["point"]["sample_reasons"].append(stamp)
    row["point"]["total_kv_read_tokens"] = kv_tokens
    row["fpms"][0]["scheduled_requests"][f"sum_{phase}_kv_tokens"] = scheduled_kv_tokens
    pod = tmp_path / "pod-0"
    pod.mkdir()
    _write_provenance(pod / "collector-provenance.json", cell_id=cell.cell_id)
    (pod / "benchmark.json").write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=error):
        _runtime_collection_summary(cell, tmp_path)


def test_native_collection_validation_accepts_execution_order_decoupled_from_ids(tmp_path):
    """KV warm-up reorders execution (batch/kv-depth descending, fake points
    last) and the engine writes results in execution order, so file order is
    NOT benchmark_id order (engine contract: the two are decoupled). The
    validator must accept any permutation whose ID set is exactly 1..N and
    canonicalize by ID."""

    cell = _cell(phase="decode")
    execution_order = [3, 1, 4, 2]
    rows = []
    groups = []
    for benchmark_id in execution_order:
        point = {
            "point_type": "decode",
            "benchmark_id": benchmark_id,
            "total_prefill_tokens": 0,
            "total_kv_read_tokens": 128,
            "batch_size": 4,
            "expected_cudagraph_mode": "FULL",
            "expected_capture_size": 4,
            "padding_tokens": 0,
            "sample_reasons": ["capture"],
        }
        fpm = {
            "counter_id": benchmark_id,
            "dp_rank": 0,
            "wall_time": 0.01 * benchmark_id,
            "scheduled_requests": {
                "num_prefill_requests": 0,
                "sum_prefill_tokens": 0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 4,
                "sum_decode_kv_tokens": 128,
            },
        }
        rows.append({"point": point, "fpms": [fpm]})
        groups.append(
            {
                "benchmark_id": benchmark_id,
                "point": point,
                "expected_dp_ranks": [0],
                "complete": True,
                "wall_time": fpm["wall_time"],
                "rank_results": [{"dp_rank": 0, "fpms": [fpm]}],
            }
        )
    measured = sum(0.01 * benchmark_id for benchmark_id in execution_order)
    payload = {
        "schema_version": 2,
        "artifact_type": "rank",
        "status": "complete",
        "valid": True,
        "usable": True,
        "timing_valid": True,
        "stop_reason": None,
        "error": None,
        "run_id": "run",
        "grid_digest": "grid",
        "config": {"mode": "decode"},
        "coverage": {"expected_points": 4, "completed_points": 4, "skipped_points": 0},
        "dp": {"rank": 0, "size": 1},
        "results": rows,
        "iteration_groups": groups,
        "kvwarm": {"enabled": True, "warm_eligible": True, "skip_reason": None},
        "skipped_points": [],
        "missing_phases": [],
        "timing": {"benchmark_elapsed_seconds": measured + 1.0, "measured_iteration_seconds": measured},
    }
    path = tmp_path / "pod-0" / "benchmark.json"
    path.parent.mkdir()
    _write_provenance(path.parent / "collector-provenance.json", cell_id=cell.cell_id)
    path.write_text(json.dumps(payload))

    assert _validate_runtime_collection(cell, tmp_path) == 4

    # A permutation with a gap (1,2,4,5) must still fail as non-contiguous.
    # counter_id tracks benchmark_id by contract, so mutate both (the row and
    # its group share the fpm object, one update covers each).
    for row, group, wrong_id in zip(rows, groups, [5, 1, 4, 2], strict=True):
        row["point"]["benchmark_id"] = wrong_id
        row["fpms"][0]["counter_id"] = wrong_id
        group["benchmark_id"] = wrong_id
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="not contiguous"):
        _validate_runtime_collection(cell, tmp_path)


def test_native_collection_validation_rejects_group_local_divergence(tmp_path):
    cell = _cell(dp=2)
    for rank in range(2):
        payload = _native_payload(phase="prefill", rank=rank, dp=2)
        path = tmp_path / f"pod-{rank}" / ("benchmark.json" if rank == 0 else "benchmark_dp1.json")
        path.parent.mkdir()
        _write_provenance(path.parent / "collector-provenance.json", cell_id=cell.cell_id)
        path.write_text(json.dumps(payload))

    path = tmp_path / "pod-1" / "benchmark_dp1.json"
    payload = json.loads(path.read_text())
    payload["results"][0]["fpms"][0]["wall_time"] = 0.5
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="differs from synchronized group"):
        _validate_runtime_collection(cell, tmp_path)


def test_native_collection_validation_rejects_wrong_cell_provenance(tmp_path):
    cell = _cell()
    path = tmp_path / "pod-0" / "benchmark.json"
    path.parent.mkdir()
    _write_provenance(path.parent / "collector-provenance.json", cell_id="other-cell")
    path.write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))

    with pytest.raises(ValueError, match="provenance cell mismatch"):
        _validate_runtime_collection(cell, tmp_path)


def test_runtime_summaries_use_native_rank_artifacts_and_skip_merged(tmp_path):
    for rank in range(2):
        payload = _native_payload(phase="decode", rank=rank, dp=2)
        (tmp_path / f"benchmark_dp{rank}.json").write_text(json.dumps(payload))
    merged = _native_payload(phase="decode", rank=0, dp=2)
    merged["artifact_type"] = "merged"
    (tmp_path / "benchmark_merged.json").write_text(json.dumps(merged))

    assert _runtime_timing_summary(tmp_path) == {
        "runtime_rank_count": 2,
        "benchmark_elapsed_seconds": 11.0,
        "measured_iteration_seconds": 0.011,
    }


@pytest.mark.parametrize("pending_memory", [False, True])
@pytest.mark.parametrize("validation_only", [False, True])
def test_run_collection_stages_owned_runtime_files(monkeypatch, tmp_path, pending_memory, validation_only):
    cell = _cell()
    plan = _plan(cell)
    if pending_memory:
        plan.runtime_backend_version = "0.27.0"
        plan.fpm_profile = True
        plan.deployment_profile = lambda _cell: SimpleNamespace(
            backend_version="0.27.0", resources=SimpleNamespace(memory_source="pending")
        )
    events = []
    staged_names = []

    def render_cell(*args, **kwargs):
        cell_dir = args[2]
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        (cell_dir / "run.sh").write_text("#!/bin/sh\n")
        (cell_dir / "fpm_env.sh").write_text("#!/bin/sh\n")
        (cell_dir / "collector-runtime-env.sh").write_text("export FPM_READINESS_TIMEOUT_SECONDS=900\n")

    class FakeResource:
        def __init__(self, _manifest, _cell_dir):
            events.append("init")

        def apply(self):
            events.append("apply")

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, files):
            staged_names.extend(path.name for path in files)

        def prepare_attempt(self, _pods, **_kwargs):
            events.append("prepare_attempt")

        def execute(self, _pods):
            events.append("execute")

        def collect(self, _pods, *, require_benchmark=True):
            events.append("collect")

        def cleanup(self):
            events.append("cleanup")

    monkeypatch.setattr(fpm_runner, "_render_cell", render_cell)
    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", FakeResource)
    from collector.fpm_forward import database

    monkeypatch.setattr(
        database,
        "write_formal_database",
        lambda *_args, **_kwargs: pytest.fail("validation/smoke published formal data"),
    )
    monkeypatch.setattr(
        fpm_runner,
        "_runtime_collection_summary",
        lambda *_args, **_kwargs: {
            "measured_point_count": 7,
            "measured_batch_size_axis_count": 1,
            "measured_kv_read_axis_count": 2,
            "measured_new_token_axis_count": 2,
        },
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    errors = run_collection(
        plan,
        generator_overrides={
            "K8sConfig": {"extra_env": [{"name": "HF_TOKEN", "value": "synthetic-private-credential"}]}
        },
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(tmp_path / "artifacts"),
        resume=False,
        retry_failed=False,
        smoke=not validation_only,
        cell_limit=1,
        publish_database=not validation_only,
    )

    assert errors == []
    archived = next((tmp_path / "artifacts").rglob("generator-overrides.json")).read_text()
    assert "synthetic-private-credential" not in archived
    entry = json.loads(archived)["K8sConfig"]["extra_env"][0]
    assert entry == {
        "name": "HF_TOKEN",
        "value_from_env": "HF_TOKEN",
        "value_sha256": hashlib.sha256(b"synthetic-private-credential").hexdigest(),
    }
    assert events.count("execute") == 1
    # One verified delete BEFORE apply (workload names are deterministic, so a
    # fresh checkpoint proves nothing about the cluster) and one after.
    assert events.count("cleanup") == 2
    assert events.index("cleanup") < events.index("apply")
    # Contract: the staged set includes the rendered runtime artifacts
    # plus the collector's own in-pod runtime and preflight.
    expected_files = {"run.sh", "fpm_env.sh", "collector-runtime-env.sh", "fpm_exec.sh", "preflight.py"}
    if pending_memory:
        expected_files.update({"fpm_memory_observer.py", "fpm_memory_worker.py", "fpm_memory_scheduler.py"})
    assert set(staged_names) == expected_files
    assert "cases.json" not in staged_names
    assert "fpm_scheduler.py" not in staged_names
    assert "run_with_etcd.sh" not in staged_names
    name = "fpm_forward.json" if validation_only else "fpm_forward_smoke.json"
    checkpoint = json.loads((checkpoint_dir / name).read_text())
    if not validation_only:
        assert checkpoint["cells"][cell.cell_id]["prefill_max_new_token_samples"] == 2
        assert "prefill_requested_new_token_axis_count" not in checkpoint["cells"][cell.cell_id]
    assert checkpoint["cells"][cell.cell_id]["measured_new_token_axis_count"] == 2
    assert "database" not in checkpoint


def _staged_run(monkeypatch, root: Path, plan, *, smoke: bool, overrides=None, every_cell: bool = True):
    """Run the selected cells of ``plan`` on an in-process cluster.

    Return the names that each cell stages, the point-list receipt that each cell records after execution, and the
    checkpoint. The receipt comes from the collector's own in-container check of the staged list.
    """
    staged, receipts = {}, {}

    def render_cell(*args, **_kwargs):
        cell_dir = args[2]
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        for name in ("run.sh", "fpm_env.sh", "collector-runtime-env.sh"):
            (cell_dir / name).write_text("#!/bin/sh\n")
        # This receipt-only fixture allocates the single Pod above. Preserve
        # that synthetic placement in the launcher evidence too.
        (cell_dir / "fpm_env.sh").write_text("#!/bin/sh\nexport FPM_NODE_COUNT=1\n")

    class FakeResource:
        def __init__(self, _manifest, cell_dir):
            self.cell_dir = cell_dir
            self.results = root / "remote" / cell_dir.name

        def apply(self):
            pass

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, files):
            staged[self.cell_dir.name] = [path.name for path in files]

        def prepare_attempt(self, _pods, **_kwargs):
            self.results.mkdir(parents=True, exist_ok=True)

        def _exec_checked(self, _pod, command, *, timeout):
            local = [str(self.cell_dir / POINTS_FILENAME), str(self.results / POINTS_RECEIPT_FILENAME)]
            return subprocess.run(
                [sys.executable, *command[1:-2], *local], check=True, capture_output=True, text=True, timeout=timeout
            )

        def execute(self, _pods):
            pass

        def collect(self, _pods, *, require_benchmark=True):
            raw = self.cell_dir / "raw" / "pod-0"
            raw.mkdir(parents=True)
            (raw / COLLECTOR_PROVENANCE_FILENAME).write_text("{}")
            receipt = self.results / POINTS_RECEIPT_FILENAME
            if receipt.exists():
                shutil.copy2(receipt, raw / POINTS_RECEIPT_FILENAME)
                receipts[self.cell_dir.name] = json.loads(receipt.read_text())

        def cleanup(self):
            pass

    monkeypatch.setattr(fpm_runner, "_render_cell", render_cell)
    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", FakeResource)
    monkeypatch.setattr(
        fpm_runner, "_runtime_collection_summary", lambda *_args, **_kwargs: {"measured_point_count": 2}
    )
    errors = run_collection(
        plan,
        generator_overrides=overrides or {},
        checkpoint_dir=str(root / "checkpoints"),
        artifact_root=str(root / "artifacts"),
        resume=False,
        retry_failed=False,
        smoke=smoke,
        cell_limit=len(plan.cells) if every_cell else None,
        publish_database=False,
    )
    assert errors == []
    checkpoint = json.loads((root / "checkpoints" / f"fpm_forward{'_smoke' if smoke else ''}.json").read_text())
    return staged, receipts, checkpoint


def test_run_collection_stages_the_glm_adapter_files(monkeypatch, tmp_path):
    from collector.fpm_forward.glm53flash_points import glm_smoke_subset

    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    staged, receipts, checkpoint = _staged_run(monkeypatch, tmp_path / "run", plan, smoke=True)

    _, _, subset_sha256 = glm_smoke_subset(json.loads(plan.options.benchmark_points_json), 2176)
    assert set(staged) == {cell.cell_id for cell in plan.cells}
    # Smoke runs under the plan hash of formal collection.
    assert checkpoint["plan_sha256"] == plan.sha256
    for cell in plan.cells:
        names = staged[cell.cell_id]
        adapter = {"sitecustomize.py", "glm53flash_prefix_scheduler.py", "runtime-source-sha256.json", "LICENSE"}
        assert adapter | {"benchmark-points.json"} <= set(names)
        assert {"dsv41_scheduler.py", "fpm_text.txt"}.isdisjoint(names)
        entry = checkpoint["cells"][cell.cell_id]
        assert entry["status"] == "passed"
        assert receipts[cell.cell_id] == {
            "plan_sha256": plan.sha256,
            "cell_id": cell.cell_id,
            "attempt_id": entry["attempt_id"],
            "sha256": subset_sha256,
            "phase": "after",
        }
        assert (entry["benchmark_points_sha256"], entry["requested_point_count"], entry["smoke_manifest"]) == (
            subset_sha256,
            {"prefill": 2, "decode": 2}[cell.workload_kind],
            "glm53flash_grid_v1_smoke",
        )


def test_run_collection_stages_the_smoke_of_a_prefill_role_glm_plan(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _glm_short_request_plan

    # The list of this request holds the two smoke prefill points but only one decode context above one hash block.
    plan = _glm_short_request_plan(tmp_path, "prefill")
    staged, receipts, checkpoint = _staged_run(monkeypatch, tmp_path / "run", plan, smoke=True)

    [cell] = plan.cells
    assert set(staged) == {cell.cell_id}
    assert POINTS_FILENAME in staged[cell.cell_id]
    campaign = tmp_path / "run" / "artifacts" / plan.sha256[:16] / "smoke"
    listed = (campaign / "cells" / cell.cell_id / POINTS_FILENAME).read_bytes()
    assert json.loads(listed) == {
        "schema_version": 3,
        "prefill": [
            {"batch_size": 1, "total_prefill_tokens": 64, "total_kv_read_tokens": 0},
            {"batch_size": 1, "total_prefill_tokens": 64, "total_kv_read_tokens": 2176},
        ],
        "decode": [],
    }
    # The staged file, the receipt that the collector checks in the container and the checkpoint name one subset.
    subset_sha256 = hashlib.sha256(listed).hexdigest()
    entry = checkpoint["cells"][cell.cell_id]
    assert entry["status"] == "passed"
    assert receipts[cell.cell_id] == {
        "plan_sha256": plan.sha256,
        "cell_id": cell.cell_id,
        "attempt_id": entry["attempt_id"],
        "sha256": subset_sha256,
        "phase": "after",
    }
    assert (entry["benchmark_points_sha256"], entry["requested_point_count"], entry["smoke_manifest"]) == (
        subset_sha256,
        2,
        "glm53flash_grid_v1_smoke",
    )


def test_formal_glm_run_stages_the_full_point_list(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _probe_backed_glm_plan

    plan, overrides = _probe_backed_glm_plan(tmp_path)
    staged, receipts, checkpoint = _staged_run(monkeypatch, tmp_path / "run", plan, smoke=False, overrides=overrides)

    full = plan.options.benchmark_points_json.encode()
    full_sha256 = hashlib.sha256(full).hexdigest()
    assert full_sha256 == plan.options.benchmark_points_sha256
    assert checkpoint["plan_sha256"] == plan.sha256
    campaign = tmp_path / "run" / "artifacts" / plan.sha256[:16]
    for cell in plan.cells:
        # The cell stages the producer, the probe's instrumentation and the whole frozen list, not the smoke subset.
        adapter = {"sitecustomize.py", "glm53flash_prefix_scheduler.py", "runtime-source-sha256.json"}
        instrumentation = {
            "runtime-instrumentation.zip",
            "runtime-probe-context.json",
            "fpm_runtime_instrumentation.py",
        }
        assert adapter | instrumentation | {POINTS_FILENAME} <= set(staged[cell.cell_id])
        listed = (campaign / "cells" / cell.cell_id / POINTS_FILENAME).read_bytes()
        assert listed == full
        assert (len(json.loads(listed)["prefill"]), len(json.loads(listed)["decode"])) == (496, 81)
        entry = checkpoint["cells"][cell.cell_id]
        assert entry["status"] == "passed"
        # The collector's own check of the staged file records the digest of the full list.
        assert receipts[cell.cell_id] == {
            "plan_sha256": plan.sha256,
            "cell_id": cell.cell_id,
            "attempt_id": entry["attempt_id"],
            "sha256": full_sha256,
            "phase": "after",
        }
        assert (entry["benchmark_points_sha256"], entry["requested_point_count"], entry["benchmark_points_origin"]) == (
            full_sha256,
            {"prefill": 496, "decode": 81}[cell.workload_kind],
            "glm53flash_grid_v1",
        )
        assert "smoke_manifest" not in entry
    # Both phases archive their runtime observations under the one formal attempt of the probe's configuration.
    index = json.loads((campaign / "runtime-observations.json").read_text())
    assert index["configurations"][plan.runtime_configuration]["attempts"][0]["status"] == "captured"


def _expected_producer_receipt(plan, cell, attempt_id: str) -> dict:
    """The producer receipt of a passed GLM-5.3-Flash cell, with the digests of the producer files of this checkout."""
    producer = Path(fpm_runner.__file__).parent / "runtime/glm53flash"
    return {
        "attempt_id": attempt_id,
        "cell_id": cell.cell_id,
        "plan_sha256": plan.sha256,
        "producer": {
            "overlay_sha256": hashlib.sha256((producer / "glm53flash_prefix_scheduler.py").read_bytes()).hexdigest(),
            "runtime_source_manifest_sha256": hashlib.sha256(
                (producer / "runtime-source-sha256.json").read_bytes()
            ).hexdigest(),
        },
        "schema_name": "aic_fpm_producer_receipt",
        "schema_version": 1,
    }


def _rerun_smoke(root: Path, plan, *, retry_failed: bool, publish_database: bool = False) -> list:
    return run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(root / "checkpoints"),
        artifact_root=str(root / "artifacts"),
        resume=True,
        retry_failed=retry_failed,
        smoke=True,
        cell_limit=len(plan.cells),
        publish_database=publish_database,
    )


def _set_smoke_statuses(root: Path, status: str) -> None:
    path = root / "checkpoints" / "fpm_forward_smoke.json"
    checkpoint = json.loads(path.read_text())
    for entry in checkpoint["cells"].values():
        entry["status"] = status
    path.write_text(json.dumps(checkpoint))


def test_passed_glm_cell_keeps_a_producer_receipt(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    _staged, _receipts, checkpoint = _staged_run(monkeypatch, tmp_path / "run", plan, smoke=True)

    campaign = tmp_path / "run" / "artifacts" / plan.sha256[:16] / "smoke"
    for cell in plan.cells:
        attempt_id = checkpoint["cells"][cell.cell_id]["attempt_id"]
        receipt = json.loads((campaign / "cells" / cell.cell_id / "producer-receipt.json").read_text())
        assert receipt == _expected_producer_receipt(plan, cell, attempt_id)


def test_smoke_receipts_match_the_smoke_selection_only(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    _staged, _receipts, checkpoint = _staged_run(monkeypatch, tmp_path / "run", plan, smoke=True)

    campaign = tmp_path / "run" / "artifacts" / plan.sha256[:16] / "smoke"
    for cell in plan.cells:
        raw = campaign / "cells" / cell.cell_id / "raw"
        attempt_id = checkpoint["cells"][cell.cell_id]["attempt_id"]
        fpm_runner._validate_points_receipts(plan, cell, raw, attempt_id, smoke=True)
        with pytest.raises(ValueError) as error:
            fpm_runner._validate_points_receipts(plan, cell, raw, attempt_id, smoke=False)
        assert str(error.value).startswith("runtime benchmark-points receipt mismatch")
        # A receipt that names the full list is no receipt of the smoke selection.
        receipt = raw / "pod-0" / POINTS_RECEIPT_FILENAME
        full = {**json.loads(receipt.read_text()), "sha256": plan.options.benchmark_points_sha256}
        receipt.write_text(json.dumps(full))
        with pytest.raises(ValueError) as error:
            fpm_runner._validate_points_receipts(plan, cell, raw, attempt_id, smoke=True)
        assert str(error.value).startswith("runtime benchmark-points receipt mismatch")
        fpm_runner._validate_points_receipts(plan, cell, raw, attempt_id, smoke=False)


def test_cell_of_another_model_keeps_no_producer_receipt(monkeypatch, tmp_path):
    # The plans and runs of test_non_glm_cells_keep_their_launch_and_staging.
    for kind in ("default", "v41"):
        for phase in ("prefill", "decode"):
            cell = _cell(phase=phase)
            if kind == "v41":
                cell = dataclasses.replace(cell, execution_identity=("0" * 64, "full", "hbm_tp_sharded", "text"))
            plan = _plan(cell)
            if kind == "v41":
                plan.capability = SimpleNamespace(architecture="DeepseekV41ForCausalLM")
                plan.options.decoder_replay = False
            root = tmp_path / kind / phase
            _staged, _receipts, checkpoint = _staged_run(monkeypatch, root, plan, smoke=False)
            assert checkpoint["cells"][cell.cell_id]["status"] == "passed"
            assert list((root / "artifacts").rglob("producer-receipt.json")) == []


def test_rerun_removes_the_receipt_of_the_replaced_attempt(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    root = tmp_path / "run"
    _staged, _receipts, first = _staged_run(monkeypatch, root, plan, smoke=True)
    _set_smoke_statuses(root, "failed")

    def no_artifacts(*_args, **_kwargs):
        raise ValueError("no artifacts")

    monkeypatch.setattr(fpm_runner, "_runtime_collection_summary", no_artifacts)
    _rerun_smoke(root, plan, retry_failed=True)

    checkpoint = json.loads((root / "checkpoints" / "fpm_forward_smoke.json").read_text())
    campaign = root / "artifacts" / plan.sha256[:16] / "smoke"
    for cell in plan.cells:
        entry = checkpoint["cells"][cell.cell_id]
        assert entry["status"] == "failed"
        assert entry["attempt_id"] != first["cells"][cell.cell_id]["attempt_id"]
        assert not (campaign / "cells" / cell.cell_id / "producer-receipt.json").exists()


def test_recovered_glm_cell_gets_a_producer_receipt(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    root = tmp_path / "run"
    _staged, _receipts, first = _staged_run(monkeypatch, root, plan, smoke=True)
    campaign = root / "artifacts" / plan.sha256[:16] / "smoke"
    for cell in plan.cells:
        (campaign / "cells" / cell.cell_id / "producer-receipt.json").unlink()
    _set_smoke_statuses(root, "interrupted")
    monkeypatch.setattr(
        fpm_runner, "_render_cell", lambda *_args, **_kwargs: pytest.fail("a recovered cell was launched again")
    )
    _rerun_smoke(root, plan, retry_failed=False)

    checkpoint = json.loads((root / "checkpoints" / "fpm_forward_smoke.json").read_text())
    for cell in plan.cells:
        entry = checkpoint["cells"][cell.cell_id]
        attempt_id = first["cells"][cell.cell_id]["attempt_id"]
        assert (entry["status"], entry["attempt_id"]) == ("passed", attempt_id)
        receipt = json.loads((campaign / "cells" / cell.cell_id / "producer-receipt.json").read_text())
        assert receipt == _expected_producer_receipt(plan, cell, attempt_id)


def _stage_glm_smoke_artifact(tmp_path, monkeypatch, plan, payload):
    from . import test_fpm_glm53flash_native_collection as nc

    _, _, checkpoint = _staged_run(monkeypatch, tmp_path, plan, smoke=True)
    (cell,) = plan.cells
    attempt = checkpoint["cells"][cell.cell_id]["attempt_id"]
    cell_dir = tmp_path / "artifacts" / plan.sha256[:16] / "smoke" / "cells" / cell.cell_id
    pod = cell_dir / "raw/pod-0"
    provenance = pod / COLLECTOR_PROVENANCE_FILENAME
    _write_provenance(provenance, cell_id=cell.cell_id, plan_sha256=plan.sha256, attempt_id=attempt)
    record = json.loads(provenance.read_bytes())
    record["runtime"]["backend_version"] = "0.33.0"
    provenance.write_text(json.dumps(record))
    nc._glm_producer_shape(tmp_path)(cell.workload_kind, payload)
    artifact = nc.write_glm_rank(pod, payload)
    assert _runtime_collection_summary(cell, cell_dir / "raw", plan=plan)["measured_point_count"] == 2
    checkpoint_path = tmp_path / "checkpoints/fpm_forward_smoke.json"
    assert _rerun_smoke(tmp_path, plan, retry_failed=False, publish_database=True) == []
    passed = json.loads(checkpoint_path.read_bytes())
    return artifact, passed


@pytest.mark.parametrize("bad_hash", [False, True])
@pytest.mark.parametrize(
    ("phase", "field"), [("prefill", "wall_time"), ("prefill", "end_monotonic"), ("decode", "end_monotonic")]
)
def test_passed_glm_cell_with_oversized_warmup_can_start_a_new_attempt(tmp_path, monkeypatch, phase, field, bad_hash):
    from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS

    from . import test_fpm_glm53flash_native_collection as nc
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path, worker_type=phase)
    (cell,) = plan.cells
    points = [nc.PREFILL_COLD, nc.PREFILL_CACHED] if phase == "prefill" else nc.DECODE_POINTS
    payload = nc.glm_native_payload(phase, points=points)
    payload["execution_identity"] = dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))
    artifact, passed = _stage_glm_smoke_artifact(tmp_path, monkeypatch, plan, payload)
    assert passed["smoke"]["status"] == "passed"
    record = json.loads(artifact.read_bytes())
    if bad_hash:
        record["serving_config"].update(block_size=1088, hash_block_size=1088)
        nc.write_glm_rank(artifact.parent, record)
    nc._oversize_first_warmup_time(record, artifact, field)
    artifact.write_text(json.dumps(record))
    diagnostic = "missing or invalid forward for warmup 0"
    if field == "end_monotonic":
        diagnostic = "benchmark_sample contradicts its local timing interval"
        if bad_hash:
            diagnostic = f"expected 2176, found 1088: {artifact}. {diagnostic}"
    _check_glm_smoke_retry(tmp_path, monkeypatch, plan, passed, diagnostic)


def _glm_cell_to_recover(tmp_path: Path, *, status: str, attempt_id: str = "attempt-1", legacy_plan: bool = False):
    """A smoke campaign with one complete GLM-5.3-Flash prefill cell that the checkpoint does not list as passed.

    The rank artifact is in the shape that the producer writes and names the producer digests of this checkout, and the
    checkpoint holds ``status`` and the attempt of the Collector provenance. Return the plan, the cell, the cell folder
    and the two folders of the campaign.
    """
    from . import test_fpm_glm53flash_native_collection as nc

    cell = nc.glm_cell("prefill")
    if legacy_plan:
        cell = dataclasses.replace(cell, glm_producer_digests=None)
    plan = _plan(cell)
    artifact_root = tmp_path / "artifacts"
    cell_dir = artifact_root / plan.sha256[:16] / "smoke" / "cells" / cell.cell_id
    pod = cell_dir / "raw" / "node0000"
    pod.mkdir(parents=True)
    provenance = pod / COLLECTOR_PROVENANCE_FILENAME
    _write_provenance(provenance, cell_id=cell.cell_id, plan_sha256=plan.sha256, attempt_id=attempt_id)
    record = json.loads(provenance.read_text())
    record["runtime"]["backend_version"] = "0.33.0"
    provenance.write_text(json.dumps(record))
    # The artifact in the shape that the producer writes, so that publication reads its measurement record too.
    payload = nc.glm_native_payload("prefill", points=[nc.PREFILL_COLD, nc.PREFILL_CACHED])
    shape = tmp_path / "shape"
    shape.mkdir()
    nc._glm_producer_shape(shape)("prefill", payload)
    nc.write_glm_rank(pod, payload)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "fpm_forward_smoke.json").write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {cell.cell_id: {"status": status, "attempt_id": attempt_id}},
            }
        )
    )
    return plan, cell, cell_dir, artifact_root, checkpoint_dir


def _resume_one_cell(plan, artifact_root: Path, checkpoint_dir: Path) -> list:
    return run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=True,
        retry_failed=False,
        smoke=True,
        cell_limit=1,
        publish_database=False,
    )


def _later_producer_revision(tmp_path: Path, monkeypatch) -> None:
    """Make the reader see a producer file with one more line, as a later checkout of the collector holds."""
    from collector.fpm_forward import native_artifact

    later = tmp_path / "later"
    later.mkdir()
    producer = Path(fpm_runner.__file__).parent / "runtime/glm53flash"
    for name in ("glm53flash_prefix_scheduler.py", "runtime-source-sha256.json"):
        shutil.copyfile(producer / name, later / name)
    with (later / "glm53flash_prefix_scheduler.py").open("ab") as scheduler:
        scheduler.write(b"\n# a later revision\n")
    monkeypatch.setattr(native_artifact, "_GLM_RUNTIME", later)
    native_artifact._glm_producer_record.cache_clear()


@pytest.mark.parametrize("status", ["interrupted", "failed", "running"])
@pytest.mark.parametrize("legacy_plan", [False, True])
def test_recovery_keeps_the_receipt_that_its_validation_read(tmp_path, monkeypatch, status, legacy_plan):
    from collector.fpm_forward import database, native_artifact
    from collector.fpm_forward.native_artifact import validate_native_collection

    from . import test_fpm_glm53flash_native_collection as nc

    plan, cell, cell_dir, artifact_root, checkpoint_dir = _glm_cell_to_recover(
        tmp_path, status=status, legacy_plan=legacy_plan
    )
    if status == "running":
        # Recovery of a running entry first verifies the teardown of the abandoned workload.
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", lambda *_args: SimpleNamespace(cleanup=lambda: None))
    # The collecting run compared the artifacts with its own producer files and wrote the receipt, and it stopped
    # before the checkpoint listed the cell as passed.
    receipt = native_artifact.write_producer_receipt(cell, cell_dir, plan_sha256=plan.sha256, attempt_id="attempt-1")
    written = receipt.read_bytes()
    monkeypatch.setattr(
        fpm_runner, "_render_cell", lambda *_args, **_kwargs: pytest.fail("a recovered cell was launched again")
    )
    publication_plan = nc._glm_plan()
    publication_plan.sha256 = plan.sha256
    try:
        _later_producer_revision(tmp_path, monkeypatch)
        assert _resume_one_cell(plan, artifact_root, checkpoint_dir) == []
        entry = json.loads((checkpoint_dir / "fpm_forward_smoke.json").read_text())["cells"][cell.cell_id]
        assert (entry["status"], entry["attempt_id"], entry["artifact_recovery"]["original_status"]) == (
            "passed",
            "attempt-1",
            status,
        )
        assert receipt.read_bytes() == written
        collection = validate_native_collection(
            cell, cell_dir / "raw", expected_plan_sha256=plan.sha256, expected_attempt_id="attempt-1"
        )
        assert len(collection.points) == 2
        rows = database.aggregate_cell(publication_plan, cell, cell_dir, expected_attempt_id="attempt-1")
        assert len(rows) == 2
    finally:
        native_artifact._glm_producer_record.cache_clear()


@pytest.mark.parametrize("status", ["failed", "passed"])
def test_resume_refuses_a_glm_cell_with_an_unpublishable_median(tmp_path, status):
    from . import test_fpm_glm53flash_native_collection as nc

    plan, cell, cell_dir, artifacts, checkpoints = _glm_cell_to_recover(tmp_path, status=status)
    payload = nc.glm_native_payload("prefill", points=[nc.PREFILL_COLD, nc.PREFILL_CACHED])
    nc._glm_producer_shape(tmp_path, "median")("prefill", payload)
    nc.write_glm_rank(cell_dir / "raw/node0000", payload)
    with pytest.raises(ValueError, match="reduction disagrees with retained timing"):
        fpm_runner._runtime_collection_summary(cell, cell_dir / "raw", expected_attempt_id="attempt-1", plan=plan)
    errors = _resume_one_cell(plan, artifacts, checkpoints)
    assert [error["classification"] for error in errors] == ["campaign_incomplete"]
    entry = json.loads((checkpoints / "fpm_forward_smoke.json").read_bytes())["cells"][cell.cell_id]
    assert entry["status"] == "failed"
    assert not (cell_dir / "producer-receipt.json").exists()


@pytest.mark.parametrize(
    ("fault", "bad_hash", "diagnostic"),
    [
        ("samples", False, "expected 10 saved raw samples"),
        (None, True, "hash_block_size differs from the accepted deployment"),
        ("samples", True, "hash_block_size differs from the accepted deployment"),
        ("producer", True, "hash_block_size differs from the accepted deployment"),
    ],
)
def test_passed_glm_cell_with_invalid_measurement_can_start_a_new_attempt(
    tmp_path, monkeypatch, fault, bad_hash, diagnostic
):
    from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS

    from . import test_fpm_glm53flash_native_collection as nc
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path, worker_type="prefill")
    (cell,) = plan.cells
    payload = nc.glm_native_payload("prefill", points=[nc.PREFILL_COLD, nc.PREFILL_CACHED])
    payload["execution_identity"] = dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))
    artifact, passed = _stage_glm_smoke_artifact(tmp_path, monkeypatch, plan, payload)
    assert passed["smoke"]["status"] == "passed"
    record = json.loads(artifact.read_bytes())
    if fault == "samples":
        record["results"][0]["fpms"][0]["benchmark_measurement"]["raw_fpms"].pop()
    elif fault == "producer":
        del record["producer"]["runtime_source_manifest_sha256"]
    if bad_hash:
        record["serving_config"].update(block_size=1088, hash_block_size=1088)
    artifact.write_text(json.dumps(record))

    _check_glm_smoke_retry(tmp_path, monkeypatch, plan, passed, diagnostic)


def _check_glm_smoke_retry(tmp_path, monkeypatch, plan, passed, diagnostic):
    (cell,) = plan.cells
    attempt = passed["cells"][cell.cell_id]["attempt_id"]
    checkpoint_path = tmp_path / "checkpoints/fpm_forward_smoke.json"
    with monkeypatch.context() as retained:
        retained.setattr(fpm_runner, "_runtime_collection_summary", _runtime_collection_summary)
        errors = _rerun_smoke(tmp_path, plan, retry_failed=False, publish_database=True)
        assert [error["classification"] for error in errors] == ["campaign_incomplete"]
        failed = json.loads(checkpoint_path.read_bytes())
        entry = failed["cells"][cell.cell_id]
        assert (entry["status"], entry["attempt_id"]) == ("failed", attempt)
        assert diagnostic in entry["error"]
        assert "smoke" not in failed

        # Older checkpoints could already have a failed cell under a passed smoke summary.
        checkpoint_path.write_text(json.dumps({**failed, "smoke": passed["smoke"]}))
        errors = _rerun_smoke(tmp_path, plan, retry_failed=False)
        assert [error["classification"] for error in errors] == ["campaign_incomplete"]
        assert json.loads(checkpoint_path.read_bytes()) == failed

        def stop_at_render(*args, **kwargs):
            assert "smoke" not in json.loads(checkpoint_path.read_bytes())
            raise RuntimeError("Rendering replacement")

        checkpoint_path.write_text(json.dumps(passed))
        retained.setattr(fpm_runner, "_render_cell", stop_at_render)
        errors = _rerun_smoke(tmp_path, plan, retry_failed=True, publish_database=True)
        assert [error["error_message"] for error in errors] == ["Rendering replacement"]
        failed_retry = json.loads(checkpoint_path.read_bytes())
        assert failed_retry["cells"][cell.cell_id]["attempt_id"] != attempt
        assert "smoke" not in failed_retry

    assert _rerun_smoke(tmp_path, plan, retry_failed=True, publish_database=True) == []
    passed_retry = json.loads(checkpoint_path.read_bytes())
    assert passed_retry["cells"][cell.cell_id]["status"] == "passed"
    assert passed_retry["cells"][cell.cell_id]["attempt_id"] != failed_retry["cells"][cell.cell_id]["attempt_id"]
    assert passed_retry["smoke"] == passed["smoke"]


def test_recovery_of_a_cell_without_a_receipt_writes_the_digests_of_the_recovering_checkout(tmp_path, monkeypatch):
    from collector.fpm_forward.native_artifact import validate_native_collection

    plan, cell, cell_dir, artifact_root, checkpoint_dir = _glm_cell_to_recover(tmp_path, status="interrupted")
    monkeypatch.setattr(
        fpm_runner, "_render_cell", lambda *_args, **_kwargs: pytest.fail("a recovered cell was launched again")
    )
    assert _resume_one_cell(plan, artifact_root, checkpoint_dir) == []
    entry = json.loads((checkpoint_dir / "fpm_forward_smoke.json").read_text())["cells"][cell.cell_id]
    assert entry["status"] == "passed"
    receipt = cell_dir / "producer-receipt.json"
    assert json.loads(receipt.read_text()) == _expected_producer_receipt(plan, cell, "attempt-1")
    collection = validate_native_collection(
        cell, cell_dir / "raw", expected_plan_sha256=plan.sha256, expected_attempt_id="attempt-1"
    )
    assert len(collection.points) == 2


def _receipt_of_another_attempt(cell_dir: Path, plan, cell) -> str:
    from collector.fpm_forward import native_artifact

    native_artifact.write_producer_receipt(cell, cell_dir, plan_sha256=plan.sha256, attempt_id="attempt-0")
    return "producer receipt names another attempt"


def _receipt_of_another_plan(cell_dir: Path, _plan, cell) -> str:
    from collector.fpm_forward import native_artifact

    native_artifact.write_producer_receipt(cell, cell_dir, plan_sha256="0" * 64, attempt_id="attempt-1")
    return "producer receipt names another plan"


def _unverified_producer(cell_dir: Path, plan, cell) -> str:
    from collector.fpm_forward import native_artifact

    receipt = native_artifact.write_producer_receipt(cell, cell_dir, plan_sha256=plan.sha256, attempt_id="attempt-1")
    artifact = cell_dir / "raw" / "node0000" / "benchmark.json"
    for path in (receipt, artifact):
        record = json.loads(path.read_bytes())
        record["producer"]["overlay_sha256"] = "d" * 64
        path.write_text(json.dumps(record))
    return "invalid producer receipt: producer digests differ from the producer expected for this collection plan"


def _broken_receipt(cell_dir: Path, _plan, _cell) -> str:
    (cell_dir / "producer-receipt.json").write_text("{")
    return "invalid producer receipt"


@pytest.mark.parametrize(
    "plant",
    [_receipt_of_another_attempt, _receipt_of_another_plan, _broken_receipt, _unverified_producer],
    ids=["attempt", "plan", "broken", "unverified-producer"],
)
def test_recovery_leaves_a_cell_with_a_refused_receipt_unrecovered(tmp_path, monkeypatch, caplog, plant):
    plan, cell, cell_dir, artifact_root, checkpoint_dir = _glm_cell_to_recover(tmp_path, status="failed")
    refusal = plant(cell_dir, plan, cell)
    planted = (cell_dir / "producer-receipt.json").read_bytes()
    monkeypatch.setattr(
        fpm_runner, "_render_cell", lambda *_args, **_kwargs: pytest.fail("a failed cell ran without the retry flag")
    )
    with caplog.at_level("INFO"):
        errors = _resume_one_cell(plan, artifact_root, checkpoint_dir)
    assert [item["classification"] for item in errors] == ["campaign_incomplete"]
    entry = json.loads((checkpoint_dir / "fpm_forward_smoke.json").read_text())["cells"][cell.cell_id]
    assert (entry["status"], entry["attempt_id"]) == ("failed", "attempt-1")
    # Recovery neither accepts the receipt nor replaces it: the file stays as evidence until a new attempt removes it.
    assert (cell_dir / "producer-receipt.json").read_bytes() == planted
    assert f"FPM cell {cell.cell_id} (status=failed) is not recoverable from local artifacts: {refusal}" in caplog.text


def test_retry_preserves_raw_and_log_evidence_when_the_receipt_cannot_be_replaced(tmp_path):
    plan, cell, cell_dir, _, _ = _glm_cell_to_recover(tmp_path, status="failed")
    (cell_dir / "producer-receipt.json").mkdir()
    artifact = cell_dir / "raw/node0000/benchmark.json"
    prior = artifact.read_bytes()
    log = cell_dir / "logs/collector.log"
    log.parent.mkdir()
    log.write_text("previous attempt")
    with pytest.raises(OSError, match="move the stale receipt aside"):
        _rerun_smoke(tmp_path, plan, retry_failed=True)
    assert artifact.read_bytes() == prior
    assert log.read_text() == "previous attempt"


def _no_space(*_args, **_kwargs):
    raise OSError(28, "No space left on device")


def test_failed_receipt_write_fails_the_cell_and_a_resume_recovers_it(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    root = tmp_path / "run"
    write = fpm_runner.write_producer_receipt
    monkeypatch.setattr(fpm_runner, "write_producer_receipt", _no_space)
    with pytest.raises(AssertionError):
        # The helper asserts that the run reports no error, and each cell reports one.
        _staged_run(monkeypatch, root, plan, smoke=True)
    checkpoint = json.loads((root / "checkpoints" / "fpm_forward_smoke.json").read_text())
    campaign = root / "artifacts" / plan.sha256[:16] / "smoke"
    for cell in plan.cells:
        entry = checkpoint["cells"][cell.cell_id]
        assert (entry["status"], entry["error_type"]) == ("failed", "OSError")
        assert "No space left on device" in entry["error"]
        assert not (campaign / "cells" / cell.cell_id / "producer-receipt.json").exists()
        assert (campaign / "cells" / cell.cell_id / "raw").is_dir()

    # A resume without the retry flag recovers each cell from its artifacts, with no launch, once the write works.
    monkeypatch.setattr(fpm_runner, "write_producer_receipt", write)
    monkeypatch.setattr(
        fpm_runner, "_render_cell", lambda *_args, **_kwargs: pytest.fail("a recovered cell was launched again")
    )
    assert _rerun_smoke(tmp_path / "run", plan, retry_failed=False) == []
    recovered = json.loads((root / "checkpoints" / "fpm_forward_smoke.json").read_text())
    for cell in plan.cells:
        entry = recovered["cells"][cell.cell_id]
        assert (entry["status"], entry["artifact_recovery"]["original_status"]) == ("passed", "failed")
        assert entry["attempt_id"] == checkpoint["cells"][cell.cell_id]["attempt_id"]
        receipt = json.loads((campaign / "cells" / cell.cell_id / "producer-receipt.json").read_text())
        assert receipt == _expected_producer_receipt(plan, cell, entry["attempt_id"])


def test_failed_receipt_write_in_recovery_leaves_the_cell_unrecovered(tmp_path, monkeypatch, caplog):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    root = tmp_path / "run"
    _staged, _receipts, first = _staged_run(monkeypatch, root, plan, smoke=True)
    campaign = root / "artifacts" / plan.sha256[:16] / "smoke"
    for cell in plan.cells:
        (campaign / "cells" / cell.cell_id / "producer-receipt.json").unlink()
    _set_smoke_statuses(root, "failed")
    monkeypatch.setattr(fpm_runner, "write_producer_receipt", _no_space)
    monkeypatch.setattr(
        fpm_runner, "_render_cell", lambda *_args, **_kwargs: pytest.fail("a failed cell ran without the retry flag")
    )
    with caplog.at_level("INFO"):
        errors = _rerun_smoke(root, plan, retry_failed=False)
    assert [item["classification"] for item in errors] == ["campaign_incomplete"]
    checkpoint = json.loads((root / "checkpoints" / "fpm_forward_smoke.json").read_text())
    for cell in plan.cells:
        entry = checkpoint["cells"][cell.cell_id]
        assert (entry["status"], entry["attempt_id"]) == ("failed", first["cells"][cell.cell_id]["attempt_id"])
        assert not (campaign / "cells" / cell.cell_id / "producer-receipt.json").exists()
        assert (
            f"FPM cell {cell.cell_id} (status=failed) is not recoverable from local artifacts: "
            "[Errno 28] No space left on device"
        ) in caplog.text


def test_recovery_whose_validation_fails_writes_no_receipt(tmp_path, monkeypatch):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    root = tmp_path / "run"
    _staged_run(monkeypatch, root, plan, smoke=True)
    campaign = root / "artifacts" / plan.sha256[:16] / "smoke"
    for cell in plan.cells:
        (campaign / "cells" / cell.cell_id / "producer-receipt.json").unlink()
    _set_smoke_statuses(root, "failed")

    def no_artifacts(*_args, **_kwargs):
        raise ValueError("no artifacts")

    monkeypatch.setattr(fpm_runner, "_runtime_collection_summary", no_artifacts)
    monkeypatch.setattr(
        fpm_runner, "_render_cell", lambda *_args, **_kwargs: pytest.fail("a failed cell ran without the retry flag")
    )
    errors = _rerun_smoke(root, plan, retry_failed=False)
    assert [item["classification"] for item in errors] == ["campaign_incomplete"]
    checkpoint = json.loads((root / "checkpoints" / "fpm_forward_smoke.json").read_text())
    for cell in plan.cells:
        assert checkpoint["cells"][cell.cell_id]["status"] == "failed"
        assert not (campaign / "cells" / cell.cell_id / "producer-receipt.json").exists()


def _two_layout_plan(tmp_path):
    """A GLM-5.3-Flash plan with a second layout: two prefill cells, then two decode cells."""
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    prefill, decode = plan.cells
    cells = (
        prefill,
        dataclasses.replace(prefill, cell_id="fpm-second-prefill"),
        decode,
        dataclasses.replace(decode, cell_id="fpm-second-decode"),
    )
    return dataclasses.replace(plan, cells=cells)


def test_default_smoke_runs_one_cell_of_each_collected_phase(monkeypatch, tmp_path):
    plan = _two_layout_plan(tmp_path)
    prefill, _, decode, _ = plan.cells
    staged, _, checkpoint = _staged_run(monkeypatch, tmp_path / "run", plan, smoke=True, every_cell=False)
    # The cells run in the order of the plan. The checkpoint file sorts its keys.
    assert list(staged) == [prefill.cell_id, decode.cell_id]
    assert set(checkpoint["cells"]) == set(staged)


@pytest.mark.parametrize(("smoke", "every_cell"), [(True, True), (False, False)])
def test_limit_of_every_cell_and_run_without_smoke_run_every_cell(monkeypatch, tmp_path, smoke, every_cell):
    plan = _two_layout_plan(tmp_path)
    staged, _, checkpoint = _staged_run(monkeypatch, tmp_path / "run", plan, smoke=smoke, every_cell=every_cell)
    assert list(staged) == [cell.cell_id for cell in plan.cells]
    assert set(checkpoint["cells"]) == set(staged)


def test_smoke_with_a_limit_of_one_runs_the_first_cell(monkeypatch, tmp_path):
    plan = _two_layout_plan(tmp_path)
    root = tmp_path / "run"
    # The first run installs the in-process cluster.
    _staged_run(monkeypatch, root, plan, smoke=True, every_cell=False)
    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(root / "one" / "checkpoints"),
        artifact_root=str(root / "one" / "artifacts"),
        resume=False,
        retry_failed=False,
        smoke=True,
        cell_limit=1,
        publish_database=False,
    )
    assert errors == []
    checkpoint = json.loads((root / "one" / "checkpoints" / "fpm_forward_smoke.json").read_text())
    assert set(checkpoint["cells"]) == {plan.cells[0].cell_id}


@pytest.mark.parametrize("smoke", [True, False])
def test_limit_of_zero_is_no_limit(monkeypatch, tmp_path, smoke):
    plan = _two_layout_plan(tmp_path)
    prefill, _, decode, _ = plan.cells
    root = tmp_path / "run"
    # The first run installs the in-process cluster.
    staged, _, _ = _staged_run(monkeypatch, root, plan, smoke=smoke, every_cell=False)
    staged.clear()
    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(root / "zero" / "checkpoints"),
        artifact_root=str(root / "zero" / "artifacts"),
        resume=False,
        retry_failed=False,
        smoke=smoke,
        cell_limit=0,
        publish_database=smoke,
    )
    assert errors == []
    expected = [prefill.cell_id, decode.cell_id] if smoke else [cell.cell_id for cell in plan.cells]
    assert list(staged) == expected
    name = "fpm_forward_smoke.json" if smoke else "fpm_forward.json"
    checkpoint = json.loads((root / "zero" / "checkpoints" / name).read_text())
    assert set(checkpoint["cells"]) == set(expected)
    if smoke:
        assert (checkpoint["smoke"]["status"], checkpoint["smoke"]["cell_count"]) == ("passed", 2)


def test_default_smoke_of_a_prefill_role_runs_its_one_phase(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _glm_short_request_plan

    plan = _glm_short_request_plan(tmp_path, "prefill")
    staged, _, _ = _staged_run(monkeypatch, tmp_path / "run", plan, smoke=True, every_cell=False)
    assert set(staged) == {plan.cells[0].cell_id}


def test_resume_with_another_frozen_plan_writes_no_campaign_file(tmp_path):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    checkpoints, artifacts = tmp_path / "checkpoints", tmp_path / "artifacts"
    checkpoints.mkdir()
    (checkpoints / "fpm_forward.json").write_text(
        json.dumps({"schema": CHECKPOINT_SCHEMA, "plan_sha256": "0" * 64, "cells": {}})
    )
    with pytest.raises(ValueError) as error:
        run_collection(
            plan,
            generator_overrides={},
            checkpoint_dir=str(checkpoints),
            artifact_root=str(artifacts),
            resume=True,
            retry_failed=False,
        )
    assert str(error.value) == "FPM checkpoint does not match the current frozen plan"
    assert not artifacts.exists()


def _tree_state(root: Path) -> dict:
    """Each path under ``root`` with its inode, its modification time and, for a file, its bytes."""
    return {
        path: (path.stat().st_ino, path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
        for path in sorted(root.rglob("*"))
    }


def test_refused_resume_leaves_an_existing_campaign_folder_as_it_was(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    root = tmp_path / "run"
    _staged_run(monkeypatch, root, plan, smoke=True)
    path = root / "checkpoints" / "fpm_forward_smoke.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "plan_sha256": "0" * 64}))
    before = _tree_state(root)
    with pytest.raises(ValueError) as error:
        _rerun_smoke(root, plan, retry_failed=False)
    assert str(error.value) == "FPM checkpoint does not match the current frozen plan"
    assert _tree_state(root) == before


def test_fresh_run_and_accepted_resume_write_the_campaign_files(monkeypatch, tmp_path):
    from .test_fpm_runtime_memory import _glm_plan

    plan = _glm_plan(tmp_path)
    root = tmp_path / "run"
    _staged_run(monkeypatch, root, plan, smoke=True)
    campaign = root / "artifacts" / plan.sha256[:16] / "smoke"
    expected = {
        "collection-plan.json": json.loads(json.dumps(plan.to_dict())),
        "generator-overrides.json": json.loads(json.dumps(with_kv_warmup_defaults({}))),
    }
    for name, payload in expected.items():
        assert json.loads((campaign / name).read_text()) == payload
        (campaign / name).unlink()
    assert _rerun_smoke(root, plan, retry_failed=False) == []
    for name, payload in expected.items():
        assert json.loads((campaign / name).read_text()) == payload


def test_non_glm_cells_keep_their_launch_and_staging(monkeypatch, tmp_path):
    from aisim_core.sdk.deepseek_v41 import MODEL_REVISION

    # The launch and staging before the GLM-5.3-Flash adapter, for the default cells of this module and for DeepSeek
    # V4.1 cells.
    runtime = [
        "--distributed-executor-backend",
        "mp",
        "--distributed-timeout-seconds",
        "1800",
        "--no-enable-log-requests",
    ]
    graphs = {
        "cudagraph_capture_sizes": [1, 2, 4, *range(8, 256, 8), *range(256, 512, 16), *range(512, 2049, 32)],
        "max_cudagraph_capture_size": 2048,
    }
    timing = ["--benchmark-timeout", "10800", "--benchmark-mode"]
    limits = ["--benchmark-warmup-iterations", "3", "--max-model-len", "-1"]
    grid = {
        "prefill": [
            *timing,
            "prefill",
            *limits,
            "--compilation-config",
            json.dumps(graphs, separators=(",", ":")),
            "--prefill-max-new-token-samples",
            "199",
            "--prefill-max-kv-read-token-samples",
            "29",
            "--max-num-batched-tokens",
            "8192",
        ],
        "decode": [*timing, "decode", *limits],
    }
    model = {
        "default": ["--trust-remote-code", "--reasoning-parser=glm45"],
        "v41": ["--language-model-only", "--tokenizer-mode=deepseek_v41", '--engram-config={"cpu_offload":false}'],
    }
    adapter_env = {
        "default": [],
        "v41": [
            ("DYN_FPM_DSV41_REAL_KV", "1"),
            ("DYN_FPM_INPUT_TEXT", "/tmp/fpm-bench/fpm_text.txt"),
            ("DYN_FPM_TOKENIZER_REVISION", MODEL_REVISION),
            ("PYTHONPATH", "/tmp/fpm-bench:/opt/dsv41-dynamo/components/src"),
        ],
    }
    adapter_files = {
        "default": [],
        "v41": [
            "fpm_text.txt",
            "LICENSE",
            "README.md",
            "dsv41_scheduler.py",
            "runtime-paths.json",
            "runtime-source-sha256.json",
            "sitecustomize.py",
        ],
    }
    for kind in ("default", "v41"):
        for phase in ("prefill", "decode"):
            cell = _cell(phase=phase)
            if kind == "v41":
                cell = dataclasses.replace(cell, execution_identity=("0" * 64, "full", "hbm_tp_sharded", "text"))
            plan = _plan(cell)
            if kind == "v41":
                plan.capability = SimpleNamespace(architecture="DeepseekV41ForCausalLM")
                plan.options.decoder_replay = False
            overrides = _cell_generator_overrides(plan, cell, {})
            workload = ["--no-async-scheduling"] if phase == "prefill" else []
            # V4.1 decode keeps its own token budget for the engine.
            budget = ["--max-num-batched-tokens", "8192"] if (kind, phase) == ("v41", "decode") else []
            assert overrides["params"]["agg"]["extra_cli_args"] == [
                *runtime,
                *workload,
                *model[kind],
                *budget,
                *grid[phase],
            ]
            assert [(item["name"], item["value"]) for item in overrides["K8sConfig"]["extra_env"]] == [
                ("DYN_FPM_BENCHMARK_OUTPUT_PATH", "/results/benchmark.json"),
                ("FPM_RUN_ID", cell.cell_id),
                *adapter_env[kind],
                ("FPM_READINESS_TIMEOUT_SECONDS", "900"),
                ("DYN_BENCH_KV_WARMUP", "on"),
                ("DYN_BENCH_PREFILL_REAL_SEED", "on"),
            ]
            staged, receipts, _checkpoint = _staged_run(monkeypatch, tmp_path / kind / phase, plan, smoke=False)
            runtime_files = ["run.sh", "fpm_env.sh", "collector-runtime-env.sh", "fpm_exec.sh", "preflight.py"]
            assert staged == {cell.cell_id: [*runtime_files, *adapter_files[kind]]}
            assert receipts == {}


def test_partial_formal_run_is_campaign_incomplete_not_database_failure(monkeypatch, tmp_path):
    """A formal run limited below the frozen plan passes its targeted cells
    but cannot publish; it must report the honest campaign_incomplete
    classification and never record a failed database publication."""

    first = _cell()
    second = dataclasses.replace(first, cell_id="cell-prefill-second")
    plan = _plan(first)
    plan.cells = (first, second)

    def render_cell(*args, **_kwargs):
        cell_dir = args[2]
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        (cell_dir / "run.sh").write_text("#!/bin/sh\n")
        (cell_dir / "fpm_env.sh").write_text("#!/bin/sh\n")
        (cell_dir / "collector-runtime-env.sh").write_text("export FPM_READINESS_TIMEOUT_SECONDS=900\n")

    class FakeResource:
        def __init__(self, _manifest, _cell_dir):
            pass

        def apply(self):
            pass

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, _files):
            pass

        def prepare_attempt(self, _pods, **_kwargs):
            pass

        def execute(self, _pods):
            pass

        def collect(self, _pods, *, require_benchmark=True):
            pass

        def cleanup(self):
            pass

    monkeypatch.setattr(fpm_runner, "_render_cell", render_cell)
    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", FakeResource)
    monkeypatch.setattr(
        fpm_runner,
        "_runtime_collection_summary",
        lambda *_args, **_kwargs: {"measured_point_count": 1},
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(tmp_path / "artifacts"),
        resume=False,
        retry_failed=False,
        smoke=False,
        cell_limit=1,
    )

    assert [error["classification"] for error in errors] == ["campaign_incomplete"]
    checkpoint = json.loads((checkpoint_dir / "fpm_forward.json").read_text())
    assert checkpoint["cells"][first.cell_id]["status"] == "passed"
    assert second.cell_id not in checkpoint["cells"]
    assert "database" not in checkpoint


def test_resume_retry_recovers_complete_salvaged_attempt_without_rerun(monkeypatch, tmp_path):
    cell = _cell()
    plan = _plan(cell)
    artifact_root = tmp_path / "artifacts"
    raw = artifact_root / plan.sha256[:16] / "smoke" / "cells" / cell.cell_id / "raw" / "pod-0"
    raw.mkdir(parents=True)
    _write_provenance(
        raw / "collector-provenance.json",
        cell_id=cell.cell_id,
        plan_sha256=plan.sha256,
        attempt_id="attempt-1",
    )
    (raw / "benchmark.json").write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "fpm_forward_smoke.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {
                    cell.cell_id: {
                        "status": "failed",
                        "attempt_id": "attempt-1",
                        "error_type": "RuntimeError",
                        "error": "result copy was interrupted",
                    }
                },
            }
        )
    )

    def reject_rerun(*_args, **_kwargs):
        raise AssertionError("a complete salvaged attempt must not rerun on the cluster")

    monkeypatch.setattr(fpm_runner, "_render_cell", reject_rerun)

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=True,
        retry_failed=True,
        smoke=True,
        cell_limit=1,
    )

    assert errors == []
    checkpoint = json.loads(checkpoint_path.read_text())
    record = checkpoint["cells"][cell.cell_id]
    assert record["status"] == "passed"
    assert record["attempt_id"] == "attempt-1"
    assert record["measured_point_count"] == 1
    assert record["artifact_recovery"] == {
        "error": "result copy was interrupted",
        "error_type": "RuntimeError",
        "original_status": "failed",
        "recovered_at": record["artifact_recovery"]["recovered_at"],
        "validation": "native_collection_plan_and_attempt_identity",
    }
    assert checkpoint["smoke"]["status"] == "passed"


@pytest.mark.parametrize("missing_decode", [False, True])
def test_resume_publishes_saved_zero_kv_prefill_without_rerun(monkeypatch, tmp_path, missing_decode):
    """Synthetic saved native results exercise recovery and formal publication on CPU."""
    import pyarrow.parquet as pq

    cell = _cell()
    plan = _plan(cell)
    decode = _cell(phase="decode")
    if missing_decode:
        plan.cells = (cell, decode)
    artifact_root = tmp_path / "artifacts"
    root = artifact_root / plan.sha256[:16]
    raw = root / "cells" / cell.cell_id / "raw" / "pod-0"
    raw.mkdir(parents=True)
    _write_provenance(
        raw / "collector-provenance.json",
        cell_id=cell.cell_id,
        plan_sha256=plan.sha256,
        attempt_id="attempt-1",
    )
    payload = _native_payload(phase="prefill", rank=0, dp=1)
    row = payload["results"][0]
    row["kv_seed_regime"] = "real_prefix"
    row["point"]["sample_reasons"].append("prefill_real_seed")
    row["point"]["total_kv_read_tokens"] = 0
    row["fpms"][0]["scheduled_requests"]["sum_prefill_kv_tokens"] = 0
    native_path = raw / "benchmark.json"
    native_path.write_text(json.dumps(payload))
    native_bytes = native_path.read_bytes()

    records = {
        cell.cell_id: {
            "status": "failed",
            "attempt_id": "attempt-1",
            "error_type": "ValueError",
            "error": "native prefix seed regime requires cached prefill",
        }
    }
    if missing_decode:
        records[decode.cell_id] = {"status": "failed", "attempt_id": "attempt-decode"}
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "fpm_forward.json"
    checkpoint_path.write_text(
        json.dumps({"schema": fpm_runner.CHECKPOINT_SCHEMA, "plan_sha256": plan.sha256, "cells": records})
    )

    def reject_cluster_work(*_args, **_kwargs):
        raise AssertionError("saved prefill recovery must not launch GPU work")

    monkeypatch.setattr(fpm_runner, "_render_cell", reject_cluster_work)
    monkeypatch.setattr(fpm_runner, "_cell_runner", reject_cluster_work)
    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=True,
        retry_failed=False,
        database_root=str(tmp_path / "db"),
        publish_partial=missing_decode,
    )

    assert [error["classification"] for error in errors] == (["campaign_incomplete"] if missing_decode else [])
    checkpoint = json.loads(checkpoint_path.read_text())
    record = checkpoint["cells"][cell.cell_id]
    assert record["status"] == "passed"
    assert record["attempt_id"] == "attempt-1"
    assert record["native_kv_seed_regime_counts"] == {"real_prefix": 1}
    assert record["artifact_recovery"]["original_status"] == "failed"
    assert record["artifact_recovery"]["error"] == records[cell.cell_id]["error"]
    assert native_path.read_bytes() == native_bytes
    assert json.loads((root / "run-manifest.json").read_text())["attempts"] == []
    database = checkpoint["database"]
    assert database["status"] == "passed"
    assert database["missing_cells"] == ([decode.cell_id] if missing_decode else [])
    rows = pq.read_table(database["parquet"]).to_pylist()
    assert len(rows) == 1
    assert rows[0]["total_kv_read_tokens"] == 0
    assert rows[0]["kv_seed_regime"] == "n/a"
    assert rows[0]["latency_ms"] == pytest.approx(10.0)
    assert rows[0]["collector_attempt_id"] == "attempt-1"
    if missing_decode:
        assert checkpoint["cells"][decode.cell_id] == records[decode.cell_id]


@pytest.mark.parametrize("repeated_failure", [False, True])
@pytest.mark.parametrize("initial_cleanup_error", [False, True])
@pytest.mark.parametrize("failure_stage", ["teardown", "reclamation", "receipt_unlink"])
def test_slurm_resume_recovers_after_transient_private_sweep_failure(
    tmp_path, monkeypatch, repeated_failure, initial_cleanup_error, failure_stage
):
    from collector.fpm_forward.private_inputs import RECEIPT, SlurmDelivery

    cell = _cell()
    plan = _plan(cell)
    plan.options.executor = "slurm"
    plan.options.slurm_cpus_per_task = 8
    plan.options.slurm_cpu_bind = "cores"
    artifacts = tmp_path / "artifacts"
    directory = artifacts / plan.sha256[:16] / "smoke/cells" / cell.cell_id
    raw = directory / "raw/pod-0"
    raw.mkdir(parents=True)
    _write_provenance(raw / "collector-provenance.json", cell_id=cell.cell_id, plan_sha256=plan.sha256, attempt_id="a1")
    (raw / "benchmark.json").write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))
    checkpoint = tmp_path / "checkpoints"
    checkpoint.mkdir()
    path = checkpoint / "fpm_forward_smoke.json"
    path.write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {
                    cell.cell_id: {
                        "status": "cleanup_failed" if initial_cleanup_error else "interrupted",
                        "attempt_id": "a1",
                        **(
                            {"cleanup_error": "initial teardown failed", "diagnostic_error": "failed rewrite"}
                            if initial_cleanup_error
                            else {}
                        ),
                    }
                },
            }
        )
    )
    monkeypatch.setenv("AISIMULATE_PRIVATE_DELIVERY_ROOT", str(tmp_path / "private"))
    delivery = SlurmDelivery(artifacts, directory)
    calls = []

    def fail_once():
        calls.append(True)
        if len(calls) == 1 or repeated_failure:
            raise RuntimeError("transient verified-teardown failure")

    reclaim = fpm_runner.reclaim_delivery

    def cleanup():
        if failure_stage == "teardown":
            fail_once()

    def reclaim_after_teardown(directory):
        if failure_stage == "receipt_unlink":
            if Path(delivery.name).exists():
                shutil.rmtree(delivery.name)
            fail_once()
        elif failure_stage == "reclamation":
            fail_once()
        reclaim(directory)

    monkeypatch.setattr(fpm_runner, "reclaim_delivery", reclaim_after_teardown)
    monkeypatch.setattr(fpm_runner, "_cell_runner", lambda *args: SimpleNamespace(cleanup=cleanup))
    monkeypatch.setattr(fpm_runner, "_render_cell", lambda *a, **kw: pytest.fail("must reuse the completed attempt"))
    kwargs = dict(
        generator_overrides={},
        checkpoint_dir=str(checkpoint),
        artifact_root=str(artifacts),
        resume=True,
        retry_failed=False,
        smoke=True,
    )
    assert run_collection(plan, **kwargs)
    assert json.loads(path.read_text())["cells"][cell.cell_id]["status"] == "cleanup_failed"
    errors = run_collection(plan, **kwargs)
    entry = json.loads(path.read_text())["cells"][cell.cell_id]
    assert bool(errors) == repeated_failure
    assert entry["status"] == ("cleanup_failed" if repeated_failure else "passed")
    assert ("private_sweep_cleanup_error" in entry) == repeated_failure
    assert ("cleanup_error" in entry) == (initial_cleanup_error and repeated_failure)
    assert entry["attempt_id"] == "a1"
    assert Path(delivery.name).exists() == (repeated_failure and failure_stage != "receipt_unlink")
    assert (directory / RECEIPT).exists() == repeated_failure


@pytest.mark.parametrize("status", ["interrupted", "failed"])
def test_plain_resume_recovers_complete_attempt_without_rerun(monkeypatch, tmp_path, status):
    cell = _cell()
    plan = _plan(cell)
    artifact_root = tmp_path / "artifacts"
    raw = artifact_root / plan.sha256[:16] / "smoke" / "cells" / cell.cell_id / "raw" / "pod-0"
    raw.mkdir(parents=True)
    _write_provenance(
        raw / "collector-provenance.json",
        cell_id=cell.cell_id,
        plan_sha256=plan.sha256,
        attempt_id="attempt-1",
    )
    (raw / "benchmark.json").write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "fpm_forward_smoke.json"
    entry = {"status": status, "attempt_id": "attempt-1"}
    if status == "failed":
        entry.update(diagnostic_error="cannot sanitize", diagnostic_cleanup_error="cannot discard")
    checkpoint_path.write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {cell.cell_id: entry},
            }
        )
    )

    def reject_rerun(*_args, **_kwargs):
        raise AssertionError("a complete interrupted attempt must not rerun on the cluster")

    monkeypatch.setattr(fpm_runner, "_render_cell", reject_rerun)

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=True,
        retry_failed=False,
        smoke=True,
        cell_limit=1,
    )

    assert errors == []
    record = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert record["status"] == "passed"
    assert record["artifact_recovery"]["original_status"] == status
    assert "diagnostic_error" not in record and "diagnostic_cleanup_error" not in record


@pytest.mark.parametrize(
    "failure", ["cleanup_error", "private_cleanup_error", "private_sweep_cleanup_error", "redaction", "wrong_attempt"]
)
def test_recovery_requires_verified_cleanup_and_diagnostics(tmp_path, monkeypatch, failure):
    cell = _cell()
    plan = _plan(cell)
    root = tmp_path / "artifacts" / plan.sha256[:16] / "smoke"
    raw = root / "cells" / cell.cell_id / "raw" / "pod-0"
    raw.mkdir(parents=True)
    _write_provenance(
        raw / "collector-provenance.json",
        cell_id=cell.cell_id,
        plan_sha256=plan.sha256,
        attempt_id="attempt-1",
    )
    (raw / "benchmark.json").write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))
    entry = {
        "status": "failed",
        "attempt_id": "attempt-1",
        "error_type": "RuntimeError",
        "error": "result copy was interrupted",
        "diagnostic_error": "previous rewrite failed",
    }

    if failure.endswith("cleanup_error"):
        entry[failure] = "teardown failed"
    elif failure == "wrong_attempt":
        entry["attempt_id"] = "attempt-2"

    with monkeypatch.context() as scoped:
        if failure == "redaction":

            def deny_redaction(*args, **kwargs):
                raise OSError("diagnostic storage still unavailable")

            scoped.setattr(fpm_runner, "sanitize_recovered_diagnostics", deny_redaction)
        assert fpm_runner._recover_completed_attempt(plan, cell, root, entry) is None
    assert entry["diagnostic_error"] == "previous rewrite failed"
    entry.pop(failure, None)
    entry["attempt_id"] = "attempt-1"
    recovered = fpm_runner._recover_completed_attempt(plan, cell, root, entry)
    assert recovered is not None and recovered["status"] == "passed"


@pytest.mark.parametrize("status", ["failed", "interrupted"])
@pytest.mark.parametrize("placement", ["missing", "invalid", "mismatched", "matching"])
def test_legacy_recovery_requires_placement_for_reused_measurements(tmp_path, status, placement):
    cell = _cell()
    plan = _plan(cell)
    plan.system_spec = {"node": {"num_gpus_per_node": 8}}
    plan._execution_system_spec_json = json.dumps(plan.system_spec)
    cell_dir = tmp_path / "cells" / cell.cell_id
    raw = cell_dir / "raw" / "pod-0"
    raw.mkdir(parents=True)
    _write_provenance(raw / "collector-provenance.json", cell_id=cell.cell_id)
    (raw / "benchmark.json").write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))
    manifest = cell_dir / "k8s_deploy.yaml"
    if placement == "matching":
        manifest.write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
    elif placement == "mismatched":
        _multinode_manifest(manifest)
    elif placement == "invalid":
        manifest.write_text("not a workload\n")
    entry = {"status": status, "attempt_id": "attempt"}
    recovered = fpm_runner._recover_completed_attempt(plan, cell, tmp_path, entry)
    if placement == "matching":
        assert recovered is not None and recovered["status"] == "passed"
    else:
        assert recovered is None
    assert entry["status"] == status


@pytest.mark.parametrize("status", ["cleanup_failed", "running"])
def test_legacy_kubernetes_resume_scrubs_diagnostics_even_if_recovery_is_ineligible(tmp_path, status):
    cell = _cell()
    plan = _plan(cell)
    raw = tmp_path / "cells" / cell.cell_id / "raw/pod-0"
    raw.mkdir(parents=True)
    diagnostics = raw / "server-info.json"
    diagnostics.write_text('{"private": "old-secret"}')
    benchmark = raw / "benchmark.json"
    benchmark.write_bytes(b'{"latency": 42}\n')
    overrides = {"K8sConfig": {"extra_env": [{"name": "PRIVATE_TOKEN", "value": "old-secret"}]}}
    entry = {"status": status, "attempt_id": "attempt-1"}
    assert fpm_runner._recover_completed_attempt(plan, cell, tmp_path, entry, generator_overrides=overrides) is None
    assert json.loads(diagnostics.read_bytes()) == {"private": "<redacted>"}
    assert benchmark.read_bytes() == b'{"latency": 42}\n'


@pytest.mark.parametrize("private_cleanup", [False, True])
@pytest.mark.parametrize("diagnostic_failure", [False, True])
def test_cleanup_failure_marks_passed_cell_retryable(monkeypatch, tmp_path, private_cleanup, diagnostic_failure):
    cell = _cell()
    plan = _plan(cell)

    def render_cell(*args, **kwargs):
        cell_dir = args[2]
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        (cell_dir / "run.sh").write_text("#!/bin/sh\n")
        (cell_dir / "fpm_env.sh").write_text("#!/bin/sh\n")
        (cell_dir / "collector-runtime-env.sh").write_text("export FPM_READINESS_TIMEOUT_SECONDS=900\n")

    class FakeResource:
        def __init__(self, _manifest, _cell_dir):
            pass

        def apply(self):
            pass

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, _files):
            pass

        def prepare_attempt(self, _pods, **_kwargs):
            pass

        def execute(self, _pods):
            pass

        def collect(self, _pods, *, require_benchmark=True):
            pass

        cleanup_calls = 0

        def cleanup(self):
            # The pre-apply verified delete must succeed (a failure there
            # fails the cell before any work); only the post-run teardown
            # raises, which is the state this test pins.
            FakeResource.cleanup_calls += 1
            if FakeResource.cleanup_calls > 1 and not private_cleanup:
                raise RuntimeError("owned pod remains")

    monkeypatch.setattr(fpm_runner, "_render_cell", render_cell)
    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", FakeResource)
    monkeypatch.setattr(
        fpm_runner,
        "_runtime_collection_summary",
        lambda *_args, **_kwargs: {
            "measured_point_count": 1,
            "measured_batch_size_axis_count": 1,
            "measured_kv_read_axis_count": 1,
            "measured_new_token_axis_count": 1,
        },
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    delivery = tmp_path / "private-staging"
    if private_cleanup:
        delivery.mkdir()

        def cleanup():
            raise OSError("private staging deletion denied")

        monkeypatch.setattr(
            fpm_runner, "new_delivery_directory", lambda *a: SimpleNamespace(name=str(delivery), cleanup=cleanup)
        )

    if diagnostic_failure:
        calls = 0

        def sanitize(directory, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls > 1:
                logs = directory / "logs"
                logs.mkdir(exist_ok=True)
                (logs / "unsafe.log").write_text("synthetic private diagnostic")
                raise OSError("diagnostic rewrite denied")

        monkeypatch.setattr(fpm_runner, "redact_diagnostics", sanitize)

    errors = run_collection(
        plan,
        generator_overrides={"K8sConfig": {"extra_env": [{"name": "HF_TOKEN", "value": "synthetic-token"}]}}
        if private_cleanup
        else {},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(tmp_path / "artifacts"),
        resume=False,
        retry_failed=False,
        smoke=True,
        cell_limit=1,
    )

    assert [error["classification"] for error in errors] == [
        "private_cleanup_failed" if private_cleanup else "resource_cleanup_failed"
    ] + (["diagnostic_sanitization_failed"] if diagnostic_failure else [])
    checkpoint = json.loads((checkpoint_dir / "fpm_forward_smoke.json").read_text())
    record = checkpoint["cells"][cell.cell_id]
    assert record["status"] == "cleanup_failed"
    if diagnostic_failure:
        assert record["diagnostic_error"] == "diagnostic rewrite denied"
        assert not (Path(record["artifact_dir"]) / "logs" / "unsafe.log").exists()
    if private_cleanup:
        assert record["private_cleanup_error"] == "private staging deletion denied"
        assert record["completed_at"] and "duration_seconds" in record
        assert (tmp_path / "artifacts/plan-sha/smoke/run-manifest.json").exists()
    else:
        assert record["cleanup_error"] == "owned pod remains"
    assert "smoke" not in checkpoint


def test_typed_generator_render_uses_collector_prefill_axis(tmp_path):
    cell = _cell(dp=4)
    plan = _plan(cell)
    base = {
        "K8sConfig": {
            "k8s_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:test",
            "extra_env": [{"name": "FPM_READINESS_TIMEOUT_SECONDS", "value": "600"}],
            "k8s_pvc_mount_path": "/model-cache",
            "k8s_model_path_in_pvc": "models--nvidia--GLM-5.2-NVFP4",
        }
    }

    _render_cell(plan, cell, tmp_path, base)

    # The render call returns exactly the contract's three artifacts.
    for artifact in ("k8s_deploy.yaml", "fpm_env.sh", "run.sh"):
        assert (tmp_path / artifact).exists(), artifact

    startup = (tmp_path / "collector-runtime-env.sh").read_text()
    assert "export FPM_READINESS_TIMEOUT_SECONDS=600" in startup
    # The keepalive Pod intentionally has no engine environment. Staging
    # supplies the startup file before either transport launches preflight.
    script = (tmp_path / "run.sh").read_text()
    assert "export FPM_READINESS_TIMEOUT_SECONDS=600" in script
    assert "--benchmark-mode prefill" in script
    assert "--benchmark-warmup-iterations 3" in script
    assert "--scheduler-cls fpm_scheduler" not in script
    assert "DYN_FPM_CASE_CONFIG" not in script
    assert "--max-model-len -1" in script
    assert "--max-num-seqs" not in script
    assert "--max-num-batched-tokens 8192" in script
    assert "--gpu-memory-utilization" not in script
    assert "--compilation-config" in script
    assert "--prefill-max-new-token-samples 199" in script
    assert "--prefix-max-batch-size-samples" not in script
    assert "--cudagraph-capture-sizes" not in script
    assert "--enable-expert-parallel" in script
    assert "--model /model-cache/models--nvidia--GLM-5.2-NVFP4" in script

    # Thin run.sh contract face: no collection logic, ends with the setsid
    # foreground exec (the collector's fpm_exec.sh owns the checker and reads
    # the schema version from fpm_env.sh).
    assert "check_result_files" not in script
    assert 'value.get("schema_version")' not in script
    last_line = script.rstrip().splitlines()[-1]
    assert last_line.startswith("exec python3 -c")
    assert "os.setsid(); os.execvp" in last_line
    env_script = (tmp_path / "fpm_env.sh").read_text()
    assert "export FPM_RESULT_SCHEMA_VERSION=2,3\n" in env_script
    assert "export FPM_BENCHMARK_MODE=prefill" in env_script
    subprocess.run(["bash", "-n", str(tmp_path / "run.sh")], check=True)
    subprocess.run(["bash", "-n", str(tmp_path / "fpm_env.sh")], check=True)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("explicit", [None, "off", "0", "false", "TRUE"])
def test_rendered_kv_warmup_defaults_and_overrides_reach_startup_and_engine(tmp_path, phase, explicit):
    cell = _cell(phase=phase)
    base = {"K8sConfig": {"k8s_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:test"}}
    names = ("DYN_BENCH_KV_WARMUP", "DYN_BENCH_PREFILL_REAL_SEED")
    if explicit is not None:
        base["K8sConfig"]["extra_env"] = [{"name": name, "value": explicit} for name in names]
    _render_cell(_plan(cell), cell, tmp_path, base)

    expected = explicit if explicit is not None else "on"
    run_script = (tmp_path / "run.sh").read_text()
    for name in names:
        assert f"export {name}={expected}" in run_script
    # Both executors stage this exact startup file before preflight; Slurm
    # does not inherit Pod environment, and run.sh has not executed yet.
    actual = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1/fpm_env.sh"; source "$1/collector-runtime-env.sh"; '
            'printf "%s\\n%s\\n%s\\n" "$FPM_BENCHMARK_MODE" "$DYN_BENCH_KV_WARMUP" '
            '"$DYN_BENCH_PREFILL_REAL_SEED"',
            "bash",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert actual.stdout.splitlines() == [phase, expected, expected]


def test_backend_policy_kv_warmup_override_is_preserved():
    cell = dataclasses.replace(
        _cell(),
        backend_policy=BackendPolicy(
            "explicit-seeding",
            {"K8sConfig": {"extra_env": [{"name": "DYN_BENCH_PREFILL_REAL_SEED", "value": "off"}]}},
            {},
        ),
    )
    overrides = _cell_generator_overrides(_plan(cell), cell, {})
    environment = {item["name"]: item["value"] for item in overrides["K8sConfig"]["extra_env"]}
    assert environment["DYN_BENCH_PREFILL_REAL_SEED"] == "off"
    assert environment["DYN_BENCH_KV_WARMUP"] == "on"


@pytest.mark.parametrize("name", ["DYN_BENCH_KV_WARMUP", "DYN_BENCH_PREFILL_REAL_SEED"])
@pytest.mark.parametrize("value", [True, 1, "maybe", " on ", "${CHOICE}"])
def test_kv_warmup_switches_require_explicit_boolean_strings(name, value):
    cell = _cell()
    with pytest.raises(ValueError, match=f"{name} must be a literal"):
        _cell_generator_overrides(_plan(cell), cell, {"K8sConfig": {"extra_env": [{"name": name, "value": value}]}})


@pytest.mark.parametrize(
    ("model_path", "weight_quantization"),
    [
        ("nvidia/GLM-5.2-NVFP4", "nvfp4"),
        ("sgl-project/DeepSeek-V4-Flash-FP8", "fp8_block"),
    ],
)
def test_pure_tp_render_uses_shared_vllm_tp_without_expert_parallel(
    tmp_path,
    model_path,
    weight_quantization,
):
    cell = FPMCell(
        cell_id="pure-tp",
        workload_kind="prefill",
        topology=ParallelTopology(tp=4, pp=1, dp=1, moe_tp=4, moe_ep=1, cp=1),
        weight_quantization=weight_quantization,
        kv_cache_dtype="fp8",
        backend_policy=BackendPolicy("baseline", {}, {}),
        parallel_strategy="pure_tp",
        gemm_quant_mode=weight_quantization,
    )
    plan = _plan(cell)
    plan.model_path = model_path
    plan.capability = SimpleNamespace(
        architecture="GlmMoeDsaForCausalLM" if "GLM" in model_path else "DeepseekV4ForCausalLM",
        model_config=load_model_config(model_path),
    )

    _render_cell(plan, cell, tmp_path, {})

    script = (tmp_path / "run.sh").read_text()
    assert "--tensor-parallel-size 4" in script
    assert "--data-parallel-size 1" in script
    assert "--enable-expert-parallel" not in script


@pytest.mark.parametrize(
    ("workload_kind", "strategy", "topology", "flag_expected"),
    [
        # kvwarm regime (EP-sharded MoE): warm-depth reuse requires prefix
        # caching; disabling it collapses decode into the fake-KV fallback
        # (skip_reason="prefix_caching_disabled").
        pytest.param(
            "decode", "tep", ParallelTopology(tp=4, pp=1, dp=1, moe_tp=1, moe_ep=4, cp=1), False, id="decode-tep"
        ),
        pytest.param(
            "decode", "dep", ParallelTopology(tp=1, pp=1, dp=4, moe_tp=1, moe_ep=4, cp=1), False, id="decode-dep"
        ),
        # pure_tp joined the warm set (A2): expert-activation
        # dispersion is content-driven even with cross-GPU balance by
        # construction, so warm coverage applies (engine gc-warmtp+).
        pytest.param(
            "decode",
            "pure_tp",
            ParallelTopology(tp=4, pp=1, dp=1, moe_tp=4, moe_ep=1, cp=1),
            False,
            id="decode-pure-tp",
        ),
        # prefill never disables prefix caching regardless of strategy.
        pytest.param(
            "prefill",
            "pure_tp",
            ParallelTopology(tp=4, pp=1, dp=1, moe_tp=4, moe_ep=1, cp=1),
            False,
            id="prefill-pure-tp",
        ),
        pytest.param(
            "prefill", "tep", ParallelTopology(tp=4, pp=1, dp=1, moe_tp=1, moe_ep=4, cp=1), False, id="prefill-tep"
        ),
    ],
)
def test_decode_prefix_caching_follows_kvwarm_regime(tmp_path, workload_kind, strategy, topology, flag_expected):
    """Prefix caching is regime-conditional, mirroring the engine's KV
    warm-up eligibility (tep/dep/pure_tp warm; dense stays fake-KV): warm
    cells must keep it on, fake-KV decode must keep it off, prefill never
    disables it."""

    cell = FPMCell(
        cell_id=f"prefix-cache-{workload_kind}-{strategy}",
        workload_kind=workload_kind,
        topology=topology,
        weight_quantization="nvfp4",
        kv_cache_dtype="fp8",
        backend_policy=BackendPolicy("baseline", {}, {}),
        parallel_strategy=strategy,
        gemm_quant_mode="nvfp4",
    )
    plan = _plan(cell)
    plan.model_path = "nvidia/GLM-5.2-NVFP4"
    plan.capability = SimpleNamespace(
        architecture="GlmMoeDsaForCausalLM",
        model_config=load_model_config("nvidia/GLM-5.2-NVFP4"),
    )

    _render_cell(plan, cell, tmp_path, {})

    script = (tmp_path / "run.sh").read_text()
    if flag_expected:
        assert "--no-enable-prefix-caching" in script
    else:
        assert "--no-enable-prefix-caching" not in script


def test_render_uses_frozen_model_config_without_resolving_model_path(tmp_path, monkeypatch):
    """A --fpm-model-config campaign identifies a checkpoint that exists only
    inside the cluster: render must be a pure function of the frozen plan.
    Freeze a real config under a nonexistent model_path, poison every model
    resolution entry point, and require the three artifacts plus a
    generator-request whose ModelConfig agrees with the frozen capability."""

    from collector.fpm_forward import planner as planner_module

    import aisim_core.sdk.utils as sdk_utils
    from aisim.generator import naive as generator_naive

    monkeypatch.setattr(planner_module, "_git_revision", lambda: "test-revision")

    def estimator_unavailable(*_args, **_kwargs):
        raise RuntimeError("the checkpoint is accessible only inside the runtime Pod")

    monkeypatch.setattr(
        "collector.fpm_forward.memory_admission.KVCacheEstimator.from_request",
        estimator_unavailable,
    )

    cache_root = Path(fpm_runner.__file__).resolve().parents[2] / "src" / "aisim_core" / "model_configs"
    config_dir = tmp_path / "private-model-config"
    config_dir.mkdir()
    shutil.copyfile(cache_root / "nvidia--GLM-5.2-NVFP4_config.json", config_dir / "config.json")
    shutil.copyfile(cache_root / "nvidia--GLM-5.2-NVFP4_hf_quant_config.json", config_dir / "hf_quant_config.json")

    args = argparse.Namespace(
        fpm_max_gpus=4,
        fpm_gpu_counts=[4],
        fpm_parallel_presets=None,
        fpm_parallel_axes=None,
        fpm_moe_backend=None,
        fpm_attention_backend=None,
        fpm_enable_wideep=None,
        fpm_enable_eplb=None,
        fpm_weight_quantizations=None,
        fpm_kv_cache_dtypes=None,
        fpm_tp_sizes=None,
        fpm_pp_sizes=None,
        fpm_dp_sizes=None,
        fpm_moe_tp_sizes=None,
        fpm_moe_ep_sizes=None,
        fpm_cp_sizes=None,
        fpm_warmup_iterations=None,
        fpm_max_prefill_isl=None,
        fpm_max_prefill_batch_size=None,
    )
    plan = build_collection_plan(
        backend="vllm",
        model_path="private-org/pod-only-checkpoint",
        model_architecture="GlmMoeDsaForCausalLM",
        system="b200_sxm",
        selected_ops={"dsa_context_module", "dsa_generation_module"},
        options=FPMCollectionOptions.from_args(args),
        model_config_path=str(config_dir),
        # Pin the runtime as a cluster-only campaign would. Rendering frozen
        # metadata must not depend on downloading operation timing tables.
        collector_config={"aic_database_version": "0.27.0"},
    )
    assert plan.capability.model_config.source_kind == "explicit"

    def fail_resolution(*_args, **_kwargs):
        raise AssertionError("render must not re-resolve model metadata from plan.model_path")

    monkeypatch.setattr(sdk_utils, "get_model_config_from_model_path", fail_resolution)
    monkeypatch.setattr(generator_naive, "get_model_config_from_model_path", fail_resolution)

    cell = plan.cells[0]
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()
    _render_cell(plan, cell, cell_dir, {})

    for artifact in ("k8s_deploy.yaml", "fpm_env.sh", "run.sh"):
        assert (cell_dir / artifact).exists(), artifact
    request = json.loads((cell_dir / "generator-request.json").read_text())
    assert plan.capability.is_moe is True
    assert request["ModelConfig"]["is_moe"] is plan.capability.is_moe


@pytest.mark.parametrize(
    ("architecture", "config", "strategy", "topology", "is_moe"),
    [
        (
            "PrivateDenseForCausalLM",
            {
                "architectures": ["PrivateDenseForCausalLM"],
                "hidden_size": 3072,
                "intermediate_size": 8192,
                "num_hidden_layers": 32,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "vocab_size": 200064,
            },
            "tp",
            ParallelTopology(tp=1, pp=1, dp=1, moe_tp=1, moe_ep=1, cp=1),
            False,
        ),
        (
            "PrivateMoeForCausalLM",
            {
                "architectures": ["PrivateMoeForCausalLM"],
                "hidden_size": 4096,
                "intermediate_size": 8192,
                "moe_intermediate_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 32000,
                "n_routed_experts": 8,
            },
            "tep",
            ParallelTopology(tp=4, pp=1, dp=1, moe_tp=1, moe_ep=4, cp=1),
            True,
        ),
    ],
)
def test_bootstrap_unknown_architecture_renders_from_frozen_config(
    tmp_path,
    architecture,
    config,
    strategy,
    topology,
    is_moe,
):
    cell = FPMCell(
        cell_id=f"bootstrap-{strategy}",
        workload_kind="prefill",
        topology=topology,
        weight_quantization="fp8",
        kv_cache_dtype="fp8",
        backend_policy=BackendPolicy("baseline", {}, {}),
        parallel_strategy=strategy,
        gemm_quant_mode="fp8_static",
        moe_quant_mode="fp8",
        fmha_quant_mode="fp8",
        comm_quant_mode="half",
    )
    plan = _plan(cell)
    plan.model_path = "private-org/runtime-only-bootstrap"
    plan.capability = SimpleNamespace(
        architecture=architecture,
        model_config=ResolvedModelConfig(config, source_kind="explicit", source_reference="test"),
    )
    cell_dir = tmp_path / strategy
    cell_dir.mkdir()

    _render_cell(plan, cell, cell_dir, {})

    request = json.loads((cell_dir / "generator-request.json").read_text())
    assert request["ModelConfig"]["is_moe"] is is_moe
    assert (cell_dir / "k8s_deploy.yaml").is_file()
    assert (cell_dir / "fpm_env.sh").is_file()
    assert (cell_dir / "run.sh").is_file()


def _expected_meta(data: bytes) -> dict:
    import hashlib

    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def test_copy_result_file_uses_gzip_transfer(tmp_path):
    import gzip as _gzip

    runner = _runner(tmp_path)
    payload = b'{"results": [1, 2, 3]}' * 50000  # >1MiB engages compression
    exec_calls = []
    runner._exec_checked = lambda pod, command, timeout: exec_calls.append(command)

    def kubectl(*args, **kwargs):
        if args[0] == "cp":
            assert args[1].endswith(".__xfer.gz"), args[1]
            # The transfer temp must live outside the manifested /results tree.
            assert f":{REMOTE_WORKDIR}/" in args[1], args[1]
            Path(args[2]).write_bytes(_gzip.compress(payload))
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    runner._kubectl = kubectl
    runner._copy_result_file("pod-0", "benchmark.json", _expected_meta(payload), tmp_path / "raw")

    assert (tmp_path / "raw" / "benchmark.json").read_bytes() == payload
    assert any("gzip -cf" in " ".join(c) for c in exec_calls)
    assert any(c[:2] == ["rm", "-f"] for c in exec_calls), "transfer temp must be removed"


def test_copy_result_file_retries_truncated_gzip(tmp_path):
    import gzip as _gzip

    runner = _runner(tmp_path)
    payload = b"x" * (2 * 1024 * 1024)
    blob = _gzip.compress(payload)
    attempts = iter([blob[: len(blob) // 2], blob])
    runner._exec_checked = lambda pod, command, timeout: None

    def kubectl(*args, **kwargs):
        if args[0] == "cp":
            Path(args[2]).write_bytes(next(attempts))
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    runner._kubectl = kubectl
    runner._copy_result_file("pod-0", "benchmark.json", _expected_meta(payload), tmp_path / "raw")
    assert (tmp_path / "raw" / "benchmark.json").read_bytes() == payload


def test_copy_result_file_falls_back_to_raw_when_gzip_unavailable(tmp_path):
    runner = _runner(tmp_path)
    payload = b"raw-path-data" * 100000  # >1MiB so compression is attempted
    copies = []

    def exec_checked(pod, command, timeout):
        raise RuntimeError("remote_exit=127")

    runner._exec_checked = exec_checked

    def kubectl(*args, **kwargs):
        if args[0] == "cp":
            copies.append(args[1])
            Path(args[2]).write_bytes(payload)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    runner._kubectl = kubectl
    runner._copy_result_file("pod-0", "benchmark.json", _expected_meta(payload), tmp_path / "raw")
    assert copies and copies[0].endswith(":/results/benchmark.json")
    assert (tmp_path / "raw" / "benchmark.json").read_bytes() == payload


def test_copy_result_file_skips_compression_for_small_files(tmp_path):
    runner = _runner(tmp_path)
    payload = b"raw-path-data"
    exec_calls = []
    runner._exec_checked = lambda pod, command, timeout: exec_calls.append(command)

    def kubectl(*args, **kwargs):
        if args[0] == "cp":
            assert args[1].endswith(":/results/benchmark.json"), args[1]
            Path(args[2]).write_bytes(payload)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    runner._kubectl = kubectl
    runner._copy_result_file("pod-0", "benchmark.json", _expected_meta(payload), tmp_path / "raw")
    assert exec_calls == [], "small files must not pay the in-pod gzip round-trips"
    assert (tmp_path / "raw" / "benchmark.json").read_bytes() == payload


def _running_cell_fixture(tmp_path, plan, cell):
    artifact_root = tmp_path / "artifacts"
    cell_dir = artifact_root / plan.sha256[:16] / "smoke" / "cells" / cell.cell_id
    raw = cell_dir / "raw" / "pod-0"
    raw.mkdir(parents=True)
    _write_provenance(
        raw / "collector-provenance.json",
        cell_id=cell.cell_id,
        plan_sha256=plan.sha256,
        attempt_id="attempt-1",
    )
    (raw / "benchmark.json").write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))
    (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
    (cell_dir / "run.sh").write_text("#!/bin/sh\n")
    (cell_dir / "fpm_env.sh").write_text("#!/bin/sh\n")
    (cell_dir / "collector-runtime-env.sh").write_text("export FPM_READINESS_TIMEOUT_SECONDS=900\n")

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "fpm_forward_smoke.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {cell.cell_id: {"status": "running", "attempt_id": "attempt-1"}},
            }
        )
    )
    return artifact_root, checkpoint_dir, checkpoint_path


def test_running_recovery_verifies_teardown_of_the_abandoned_workload(monkeypatch, tmp_path):
    """A persistent status=running means the finally block never ran, so the
    workload may still be alive holding GPUs; recovery must drive a verified
    delete before the entry can flip to passed (after which the cell is
    skipped forever and nothing else would)."""

    cell = _cell()
    plan = _plan(cell)
    artifact_root, checkpoint_dir, checkpoint_path = _running_cell_fixture(tmp_path, plan, cell)

    cleanups = []

    class FakeResource:
        def __init__(self, manifest, _cell_dir):
            self.manifest = manifest

        def cleanup(self):
            cleanups.append(str(self.manifest))

    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", FakeResource)

    def reject_rerun(*_args, **_kwargs):
        raise AssertionError("a recovered running cell must not rerun on the cluster")

    monkeypatch.setattr(fpm_runner, "_render_cell", reject_rerun)

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=True,
        retry_failed=False,
        smoke=True,
        cell_limit=1,
    )

    assert errors == []
    assert len(cleanups) == 1
    record = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert record["status"] == "passed"
    assert record["artifact_recovery"]["original_status"] == "running"


def test_running_entry_with_failed_teardown_reruns_instead_of_passing(monkeypatch, tmp_path):
    cell = _cell()
    plan = _plan(cell)
    artifact_root, checkpoint_dir, checkpoint_path = _running_cell_fixture(tmp_path, plan, cell)

    class FakeResource:
        def __init__(self, _manifest, _cell_dir):
            pass

        def cleanup(self):
            raise RuntimeError("kubectl unreachable")

    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", FakeResource)
    render_calls = []
    monkeypatch.setattr(fpm_runner, "_render_cell", lambda *args, **kwargs: render_calls.append(args))

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=True,
        retry_failed=False,
        smoke=True,
        cell_limit=1,
    )

    # Recovery was refused, the cell reran (and failed on the same unreachable
    # cluster) — it must never silently become a passed entry.
    assert render_calls
    record = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert record["status"] == "failed"
    assert record["cleanup_error"] == "kubectl unreachable"
    assert [error["classification"] for error in errors] == [
        "campaign_cell_failed",
        "resource_cleanup_failed",
    ]


def test_sigterm_is_routed_through_the_interrupt_path():
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt), fpm_runner._sigterm_as_interrupt():
        os.kill(os.getpid(), signal.SIGTERM)
        for _ in range(10_000):
            time.sleep(0.001)
        raise AssertionError("SIGTERM was not converted to KeyboardInterrupt")
    assert signal.getsignal(signal.SIGTERM) is before


def test_terminate_active_commands_unblocks_run_command():
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fpm_runner._run_command, ["sleep", "30"], check=False)
        deadline = time.monotonic() + 10
        while fpm_runner.terminate_active_commands() == 0:
            if time.monotonic() > deadline:
                raise AssertionError("the command never registered as terminable")
            time.sleep(0.01)
        completed = future.result(timeout=10)
    assert completed.returncode != 0


def test_run_collection_fails_cell_when_a_rendered_artifact_is_missing(monkeypatch, tmp_path):
    """The render-existence check covers all three contract artifacts; a
    Generator that stops emitting fpm_env.sh must fail the cell up front."""

    cell = _cell()
    plan = _plan(cell)

    def render_cell(*args, **kwargs):
        cell_dir = args[2]
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        (cell_dir / "run.sh").write_text("#!/bin/sh\n")

    monkeypatch.setattr(fpm_runner, "_render_cell", render_cell)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(tmp_path / "artifacts"),
        resume=False,
        retry_failed=False,
        smoke=True,
        cell_limit=1,
    )

    assert errors
    record = json.loads((checkpoint_dir / "fpm_forward_smoke.json").read_text())["cells"][cell.cell_id]
    assert record["status"] == "failed"
    assert "did not emit" in record["error"]
    assert "fpm_env.sh" in record["error"]


def test_run_command_kills_child_on_interrupt():
    """A KeyboardInterrupt landing while the main thread is blocked in the
    child wait must kill the child (Popen.__exit__ would otherwise block
    forever on a hung kubectl that is no longer reachable via the registry)."""

    def _raise(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, _raise)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        start = time.monotonic()
        with pytest.raises(KeyboardInterrupt):
            fpm_runner._run_command(["bash", "-c", "sleep 30 & exec sleep 30"], check=False)
        assert time.monotonic() - start < 15
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def test_run_command_timeout_does_not_drain_orphaned_pipe_holders():
    """tsh kubectl re-execs a pipe-sharing grandchild that survives SIGKILL on
    the wrapper; the timeout path must not drain pipes it cannot close (the
    background sleep here plays the orphan holding stdout open)."""

    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        fpm_runner._run_command(["bash", "-c", "sleep 30 & exec sleep 30"], check=False, timeout=1)
    assert time.monotonic() - start < 15


def test_pre_apply_cleanup_failure_blocks_apply(monkeypatch, tmp_path):
    """The unconditional pre-apply verified delete must fail CLOSED: if the
    stale-workload delete cannot be verified, apply() must never run (applying
    would adopt the possibly-live workload)."""

    cell = _cell()
    plan = _plan(cell)

    def render_cell(*args, **kwargs):
        cell_dir = args[2]
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        (cell_dir / "run.sh").write_text("#!/bin/sh\n")
        (cell_dir / "fpm_env.sh").write_text("#!/bin/sh\n")
        (cell_dir / "collector-runtime-env.sh").write_text("export FPM_READINESS_TIMEOUT_SECONDS=900\n")

    applied = []

    class FakeResource:
        def __init__(self, _manifest, _cell_dir):
            pass

        def cleanup(self):
            raise RuntimeError("delete verification failed")

        def apply(self):
            applied.append(True)

    monkeypatch.setattr(fpm_runner, "_render_cell", render_cell)
    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", FakeResource)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(tmp_path / "artifacts"),
        resume=False,
        retry_failed=False,
        smoke=True,
        cell_limit=1,
    )

    assert applied == []
    record = json.loads((checkpoint_dir / "fpm_forward_smoke.json").read_text())["cells"][cell.cell_id]
    assert record["status"] == "failed"
    assert "delete verification failed" in record["error"]
    assert errors


def test_running_entry_without_manifest_reruns_instead_of_passing(monkeypatch, tmp_path):
    """No manifest means the abandoned workload's teardown cannot be verified;
    the running entry must fall through to a rerun, never flip to passed."""

    cell = _cell()
    plan = _plan(cell)
    artifact_root, checkpoint_dir, checkpoint_path = _running_cell_fixture(tmp_path, plan, cell)
    cell_dir = artifact_root / plan.sha256[:16] / "smoke" / "cells" / cell.cell_id
    (cell_dir / "k8s_deploy.yaml").unlink()
    (cell_dir / "run.sh").unlink()

    render_calls = []
    monkeypatch.setattr(fpm_runner, "_render_cell", lambda *args, **kwargs: render_calls.append(args))

    run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=True,
        retry_failed=False,
        smoke=True,
        cell_limit=1,
    )

    assert render_calls
    record = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert record["status"] == "failed"


def test_resume_survives_pruned_raw_artifacts_of_passed_cell(monkeypatch, tmp_path, caplog):
    # The passed-cell metadata refresh re-reads raw artifacts that operators
    # legitimately prune after publication; their absence must not abort the
    # resume or demote the cell.
    cell = _cell()
    plan = _plan(cell)
    artifact_root = tmp_path / "artifacts"

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "fpm_forward_smoke.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {cell.cell_id: {"status": "passed", "attempt_id": "attempt-1"}},
            }
        )
    )

    def reject_rerun(*_args, **_kwargs):
        raise AssertionError("a passed cell must not rerun when its raw artifacts were pruned")

    monkeypatch.setattr(fpm_runner, "_render_cell", reject_rerun)

    with caplog.at_level("WARNING", logger=fpm_runner.logger.name):
        errors = run_collection(
            plan,
            generator_overrides={},
            checkpoint_dir=str(checkpoint_dir),
            artifact_root=str(artifact_root),
            resume=True,
            retry_failed=False,
            smoke=True,
            cell_limit=1,
        )

    assert errors == []
    record = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert record["status"] == "passed"
    assert record["attempt_id"] == "attempt-1"
    assert any("Skipping metadata refresh" in message for message in caplog.messages)
    manifest = json.loads((artifact_root / plan.sha256[:16] / "smoke" / "run-manifest.json").read_text())
    assert manifest["schema_version"] == 2
    assert manifest["run_total_s"] == 0
    assert manifest["attempts"] == []
    assert manifest["cells"] == {}


@pytest.mark.parametrize("raw_survives", [True, False])
def test_completed_formal_database_is_terminal_after_commit_validation(monkeypatch, tmp_path, raw_survives):
    cell = _cell()
    plan = _plan(cell)
    plan.runtime_instrumentation = SimpleNamespace(sha256="bundle", manifest={})
    monkeypatch.setattr(
        "collector.fpm_forward.runtime_probe.prepare_collection_observations",
        lambda *args: plan.runtime_instrumentation,
    )
    artifact_root = tmp_path / "artifacts"
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    parquet = tmp_path / "db" / "fpm_forward_perf.parquet"
    metadata = tmp_path / "db" / "fpm_forward_perf.metadata.json"
    (checkpoint_dir / "fpm_forward.json").write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {cell.cell_id: {"status": "passed", "attempt_id": "attempt-1"}},
                "database": {
                    "status": "passed",
                    "parquet": str(parquet),
                    "metadata": str(metadata),
                    "plan_cells": 1,
                    "missing_cells": [],
                },
            }
        )
    )
    if raw_survives:
        (artifact_root / plan.sha256[:16] / "cells" / cell.cell_id / "raw").mkdir(parents=True)
    validated = []

    def validate(parquet_path, metadata_path, plan_arg, **_kwargs):
        validated.append((parquet_path, metadata_path, plan_arg.sha256))
        return {"schema_version": 6}

    def forbid_republication(*_args, **_kwargs):
        raise AssertionError("a validated completed database must not be reaggregated or republished")

    monkeypatch.setattr("collector.fpm_forward.database.validate_formal_database_commit", validate)
    monkeypatch.setattr("collector.fpm_forward.database.aggregate_cell", forbid_republication)
    monkeypatch.setattr("collector.fpm_forward.database.write_formal_database", forbid_republication)
    monkeypatch.setattr("collector.fpm_forward.runtime_probe.record_collection_observations", forbid_republication)

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=True,
        retry_failed=False,
        smoke=False,
        database_root=str(tmp_path / "db"),
    )

    assert errors == []
    assert validated == [(parquet, metadata, plan.sha256)]
    manifest = json.loads((artifact_root / plan.sha256[:16] / "run-manifest.json").read_text())
    assert manifest["attempts"] == []


@pytest.fixture
def completed_explicit_campaign(monkeypatch, tmp_path):
    """Complete real receipt validation, native aggregation and publication on CPU."""
    cell = _cell()
    plan = _plan(cell)
    points = {
        "schema_version": 3,
        "prefill": [{"batch_size": 4, "total_prefill_tokens": 257, "total_kv_read_tokens": 128}],
        "decode": [],
    }
    plan.options.benchmark_points_json = json.dumps(points, sort_keys=True, separators=(",", ":"))
    plan.options.benchmark_points_sha256 = hashlib.sha256(plan.options.benchmark_points_json.encode()).hexdigest()
    runs = []

    def render_cell(_plan, _cell, cell_dir, _overrides, **_kwargs):
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        for name in ("run.sh", "fpm_env.sh", "collector-runtime-env.sh"):
            (cell_dir / name).write_text("#!/bin/sh\n")

    class LocalResource:
        def __init__(self, _manifest, cell_dir):
            self.cell_dir = cell_dir
            self.raw = cell_dir / "raw" / "pod-0"

        def apply(self):
            self.raw.mkdir(parents=True)

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, _files):
            pass

        def prepare_attempt(self, _pods, **identity):
            _write_provenance(self.raw / "collector-provenance.json", **identity)

        def _exec(self, _pod, command, *, timeout):
            # Run the actual before/after receipt producer with local paths.
            return subprocess.run(
                [
                    sys.executable,
                    *command[1:-2],
                    str(self.cell_dir / fpm_runner.POINTS_FILENAME),
                    str(self.raw / fpm_runner.POINTS_RECEIPT_FILENAME),
                ],
                timeout=timeout,
                check=True,
                capture_output=True,
                text=True,
            )

        def execute(self, _pods):
            runs.append("execute")
            (self.raw / "benchmark.json").write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))

        def collect(self, _pods, *, require_benchmark=True):
            pass

        def cleanup(self):
            pass

    monkeypatch.setattr(fpm_runner, "_render_cell", render_cell)
    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", LocalResource)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    kwargs = {
        "generator_overrides": {},
        "checkpoint_dir": str(checkpoint_dir),
        "artifact_root": str(tmp_path / "artifacts"),
        "retry_failed": False,
        "database_root": str(tmp_path / "db"),
    }
    assert run_collection(plan, resume=False, **kwargs) == []
    checkpoint_path = checkpoint_dir / "fpm_forward.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    assert checkpoint["cells"][cell.cell_id]["status"] == "passed"
    assert checkpoint["database"]["status"] == "passed"
    from collector.fpm_forward.database import validate_formal_database_commit

    database = checkpoint["database"]
    parquet, metadata = Path(database["parquet"]), Path(database["metadata"])
    assert validate_formal_database_commit(parquet, metadata, plan)["row_count"] == 1
    return SimpleNamespace(
        plan=plan,
        cell=cell,
        kwargs=kwargs,
        checkpoint_path=checkpoint_path,
        parquet=parquet,
        metadata=metadata,
        runs=runs,
    )


@pytest.mark.parametrize("different_artifact_root", [False, True])
def test_explicit_terminal_database_resumes_after_raw_reclamation(completed_explicit_campaign, different_artifact_root):
    campaign = completed_explicit_campaign
    committed = (campaign.parquet.read_bytes(), campaign.metadata.read_bytes())
    original_checkpoint = campaign.checkpoint_path.read_bytes()
    root = Path(campaign.kwargs["artifact_root"])
    shutil.rmtree(root / campaign.plan.sha256[:16] / "cells" / campaign.cell.cell_id / "raw")
    if different_artifact_root:
        root = root.with_name("new-artifacts")
        campaign.kwargs["artifact_root"] = str(root)

    assert run_collection(campaign.plan, resume=True, **campaign.kwargs) == []

    assert campaign.runs == ["execute"]
    assert campaign.checkpoint_path.read_bytes() == original_checkpoint
    assert (campaign.parquet.read_bytes(), campaign.metadata.read_bytes()) == committed
    assert json.loads((root / campaign.plan.sha256[:16] / "run-manifest.json").read_text())["attempts"] == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cell_id", "different-cell"),
        ("source_plan_sha256", "different-plan"),
        ("collector_attempt_id", "different-attempt"),
        ("tp", 8),
        ("total_prefill_tokens", 258),
        ("latency_ms", 999.0),
    ],
)
def test_terminal_resume_rejects_resealed_foreign_rows(completed_explicit_campaign, field, value, caplog):
    import pyarrow as pa
    import pyarrow.parquet as pq

    campaign = completed_explicit_campaign
    rows = pq.read_table(campaign.parquet).to_pylist()
    rows[0][field] = value
    pq.write_table(pa.Table.from_pylist(rows), campaign.parquet)
    metadata = json.loads(campaign.metadata.read_text())
    metadata["parquet_sha256"] = hashlib.sha256(campaign.parquet.read_bytes()).hexdigest()
    campaign.metadata.write_text(json.dumps(metadata))
    raw = Path(campaign.kwargs["artifact_root"]) / campaign.plan.sha256[:16] / "cells" / campaign.cell.cell_id / "raw"
    shutil.rmtree(raw)

    with pytest.raises(ValueError, match="explicit benchmark points have no runtime receipt owners"):
        run_collection(campaign.plan, resume=True, **campaign.kwargs)
    assert "Completed FPM database checkpoint failed validation" in caplog.text
    assert campaign.runs == ["execute"]


def test_terminal_resume_preserves_complete_first_publisher_reuse(completed_explicit_campaign):
    campaign = completed_explicit_campaign
    committed = (campaign.parquet.read_bytes(), campaign.metadata.read_bytes())
    original = json.loads(campaign.checkpoint_path.read_text())
    campaign.plan.sha256 = "another-plan-sha"
    assert run_collection(campaign.plan, resume=False, **campaign.kwargs) == []
    repeated = json.loads(campaign.checkpoint_path.read_text())
    assert repeated["database"]["skipped_first_publisher_wins"] == [campaign.cell.cell_id]
    assert (
        repeated["cells"][campaign.cell.cell_id]["attempt_id"] != original["cells"][campaign.cell.cell_id]["attempt_id"]
    )
    raw = Path(campaign.kwargs["artifact_root"]) / campaign.plan.sha256[:16] / "cells" / campaign.cell.cell_id / "raw"
    shutil.rmtree(raw)

    assert run_collection(campaign.plan, resume=True, **campaign.kwargs) == []
    assert campaign.runs == ["execute", "execute"]
    assert (campaign.parquet.read_bytes(), campaign.metadata.read_bytes()) == committed


def test_legacy_terminal_explicit_checkpoint_checks_requested_coordinates(completed_explicit_campaign, caplog):
    import pyarrow as pa
    import pyarrow.parquet as pq

    campaign = completed_explicit_campaign
    checkpoint = json.loads(campaign.checkpoint_path.read_text())
    del checkpoint["database"]["cell_rows"]
    campaign.checkpoint_path.write_text(json.dumps(checkpoint))
    raw = Path(campaign.kwargs["artifact_root"]) / campaign.plan.sha256[:16] / "cells" / campaign.cell.cell_id / "raw"
    shutil.rmtree(raw)
    assert run_collection(campaign.plan, resume=True, **campaign.kwargs) == []

    rows = pq.read_table(campaign.parquet).to_pylist()
    rows[0]["total_prefill_tokens"] += 1
    pq.write_table(pa.Table.from_pylist(rows), campaign.parquet)
    metadata = json.loads(campaign.metadata.read_text())
    metadata["parquet_sha256"] = hashlib.sha256(campaign.parquet.read_bytes()).hexdigest()
    campaign.metadata.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="explicit benchmark points have no runtime receipt owners"):
        run_collection(campaign.plan, resume=True, **campaign.kwargs)
    assert "does not cover requested coordinates" in caplog.text


@pytest.mark.parametrize("database_status", ["unpublished", "invalid_commit"])
def test_explicit_resume_still_requires_raw_receipts_without_valid_commit(completed_explicit_campaign, database_status):
    campaign = completed_explicit_campaign
    if database_status == "unpublished":
        checkpoint = json.loads(campaign.checkpoint_path.read_text())
        del checkpoint["database"]
        campaign.checkpoint_path.write_text(json.dumps(checkpoint))
    else:
        metadata = json.loads(campaign.metadata.read_text())
        metadata["parquet_sha256"] = "invalid"
        campaign.metadata.write_text(json.dumps(metadata))
    raw = Path(campaign.kwargs["artifact_root"]) / campaign.plan.sha256[:16] / "cells" / campaign.cell.cell_id / "raw"
    shutil.rmtree(raw)

    with pytest.raises(ValueError, match="explicit benchmark points have no runtime receipt owners"):
        run_collection(campaign.plan, resume=True, **campaign.kwargs)
    assert campaign.runs == ["execute"]


@pytest.mark.parametrize("status", ["passed", "failed"])
def test_explicit_recovery_and_publication_reject_wrong_attempt_receipt(completed_explicit_campaign, status):
    campaign = completed_explicit_campaign
    checkpoint = json.loads(campaign.checkpoint_path.read_text())
    del checkpoint["database"]
    checkpoint["cells"][campaign.cell.cell_id]["status"] = status
    campaign.checkpoint_path.write_text(json.dumps(checkpoint))
    cell_dir = Path(campaign.kwargs["artifact_root"]) / campaign.plan.sha256[:16] / "cells" / campaign.cell.cell_id
    receipt_path = cell_dir / "raw" / "pod-0" / fpm_runner.POINTS_RECEIPT_FILENAME
    receipt = json.loads(receipt_path.read_text())
    receipt["attempt_id"] = "another-attempt"
    receipt_path.write_text(json.dumps(receipt))

    if status == "passed":
        with pytest.raises(ValueError, match="runtime benchmark-points receipt mismatch"):
            run_collection(campaign.plan, resume=True, **campaign.kwargs)
    else:
        errors = run_collection(campaign.plan, resume=True, **campaign.kwargs)
        assert [error["classification"] for error in errors] == ["campaign_incomplete"]
    resumed = json.loads(campaign.checkpoint_path.read_text())
    assert resumed["cells"][campaign.cell.cell_id]["status"] == status
    assert "artifact_recovery" not in resumed["cells"][campaign.cell.cell_id]
    assert resumed.get("database", {}).get("status") != "passed"
    assert campaign.runs == ["execute"]


def test_user_extra_env_reaches_the_render_request_alongside_collector_identities():
    cell = _cell()
    plan = _plan(cell)
    base = {"K8sConfig": {"extra_env": [{"name": "VLLM_FLASHINFER_ALLREDUCE_BACKEND", "value": "trtllm"}]}}

    merged = _cell_generator_overrides(plan, cell, base)

    resolved = {item["name"]: item["value"] for item in merged["K8sConfig"]["extra_env"]}
    assert resolved["VLLM_FLASHINFER_ALLREDUCE_BACKEND"] == "trtllm"
    assert resolved["FPM_RUN_ID"] == cell.cell_id


@pytest.mark.parametrize("name", ["FPM_NODE_RANK", "FPM_MASTER_ADDR", "FPM_LOCAL_GPU_COUNT"])
def test_slurm_launcher_owned_environment_is_reserved(name):
    cell = _cell()
    plan = _plan(cell)
    plan.options.executor = "slurm"
    with pytest.raises(ValueError, match=f"{name} is owned by the Slurm launcher"):
        _cell_generator_overrides(plan, cell, {"K8sConfig": {"extra_env": [{"name": name, "value": "1"}]}})


@pytest.mark.parametrize(
    ("name", "rejected"),
    [
        ("DYN_BENCH_PREFILL_CONTENT", "private-invalid-input"),
        ("DYN_BENCH_PREFILL_CONTENT", "zeros"),
        ("FPM_FINALIZATION_TIMEOUT_SECONDS", "private-invalid-input"),
    ],
)
def test_direct_delivery_rejects_invalid_collection_controls(name, rejected):
    from collector.fpm_forward.config import archive_generator_overrides, resolve_archived_generator_overrides

    overrides = {"K8sConfig": {"extra_env": [{"name": name, "value": rejected}]}}
    archived = archive_generator_overrides(overrides)
    for inputs in (overrides, archived):
        with pytest.raises(ValueError, match=name) as error:
            resolve_archived_generator_overrides(inputs, environment={name: rejected})
        assert rejected not in str(error.value)


def test_user_extra_env_conflicting_with_collector_identity_fails_closed():
    cell = _cell()
    plan = _plan(cell)
    base = {"K8sConfig": {"extra_env": [{"name": "FPM_RUN_ID", "value": "not-the-cell"}]}}

    with pytest.raises(ValueError, match="conflicting FPM environment value"):
        _cell_generator_overrides(plan, cell, base)


def test_publish_partial_ships_passed_cells_and_records_the_missing(tmp_path, monkeypatch):
    """--fpm-publish-partial: a plan with a legitimately-failed cell can still
    publish its passed cells; the checkpoint records exactly what is missing
    so coverage is auditable, and nothing is re-collected."""

    passed_cell = _cell()
    failed_cell = dataclasses.replace(passed_cell, cell_id="cell-prefill-failed")
    plan = _plan(passed_cell)
    plan.cells = (passed_cell, failed_cell)

    artifact_root = tmp_path / "artifacts"
    raw = artifact_root / plan.sha256[:16] / "cells" / passed_cell.cell_id / "raw" / "pod-0"
    raw.mkdir(parents=True)
    _write_provenance(
        raw / "collector-provenance.json",
        cell_id=passed_cell.cell_id,
        plan_sha256=plan.sha256,
        attempt_id="attempt-1",
    )
    (raw / "benchmark.json").write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "fpm_forward.json").write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {
                    passed_cell.cell_id: {"status": "passed", "attempt_id": "attempt-1"},
                    failed_cell.cell_id: {
                        "status": "failed",
                        "attempt_id": "attempt-2",
                        "error_type": "RuntimeError",
                        "error": "engine rejected the topology",
                    },
                },
            }
        )
    )

    # Keep the publication gate observable while exercising its sealed
    # per-cell checkpoint proof with the real database writer.
    from collector.fpm_forward.database import write_formal_database

    published = {}

    def fake_writer(plan_arg, rows, *, systems_root=None):
        published["rows"] = rows
        return write_formal_database(plan_arg, rows, systems_root=systems_root)

    monkeypatch.setattr("collector.fpm_forward.database.write_formal_database", fake_writer)

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=True,
        retry_failed=False,
        smoke=False,
        database_root=str(tmp_path / "db"),
        publish_partial=True,
    )

    assert not [e for e in errors if e["classification"] == "formal_database_failed"]
    # Partial publication must not hide the failure: the run records the
    # missing cells as an error so the exit code stays nonzero.
    incomplete = [e for e in errors if e["classification"] == "campaign_incomplete"]
    assert len(incomplete) == 1
    assert failed_cell.cell_id in incomplete[0]["error_message"]
    checkpoint = json.loads((checkpoint_dir / "fpm_forward.json").read_text())
    database = checkpoint["database"]
    assert database["status"] == "passed"
    assert database["published_cells"] == 1
    assert database["plan_cells"] == 2
    assert database["missing_cells"] == [failed_cell.cell_id]
    assert database["row_count"] == len(published["rows"]) > 0
    assert Path(database["parquet"]).exists()


def test_publish_partial_never_publishes_smoke_rows(tmp_path, monkeypatch):
    """--fpm-publish-partial is a formal-run escape hatch: combined with
    --smoke it must not open a path for smoke rows into the formal database.

    The failed cell is first so the smoke target set is not all-passed: that
    is exactly the state where the partial-publication arm would otherwise
    pick up the passed cell's smoke rows and publish them."""

    passed_cell = _cell()
    failed_cell = dataclasses.replace(passed_cell, cell_id="cell-prefill-failed")
    plan = _plan(passed_cell)
    plan.cells = (failed_cell, passed_cell)

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "fpm_forward_smoke.json").write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {
                    passed_cell.cell_id: {"status": "passed", "attempt_id": "attempt-1"},
                    failed_cell.cell_id: {"status": "failed", "attempt_id": "attempt-2"},
                },
            }
        )
    )

    def forbidden_writer(*_args, **_kwargs):
        raise AssertionError("smoke rows must never reach write_formal_database")

    monkeypatch.setattr("collector.fpm_forward.database.write_formal_database", forbidden_writer)

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(tmp_path / "artifacts"),
        resume=True,
        retry_failed=False,
        smoke=True,
        database_root=str(tmp_path / "db"),
        publish_partial=True,
    )

    assert [e["classification"] for e in errors] == ["campaign_incomplete"]
    checkpoint = json.loads((checkpoint_dir / "fpm_forward_smoke.json").read_text())
    assert "database" not in checkpoint


def test_partial_run_without_the_flag_still_refuses_to_publish(tmp_path):
    """Default stays all-or-nothing: same setup, no flag, no database."""

    passed_cell = _cell()
    failed_cell = dataclasses.replace(passed_cell, cell_id="cell-prefill-failed")
    plan = _plan(passed_cell)
    plan.cells = (passed_cell, failed_cell)

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "fpm_forward.json").write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {
                    passed_cell.cell_id: {"status": "passed", "attempt_id": "attempt-1"},
                    failed_cell.cell_id: {"status": "failed", "attempt_id": "attempt-2"},
                },
            }
        )
    )

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(tmp_path / "artifacts"),
        resume=True,
        retry_failed=False,
        smoke=False,
        database_root=str(tmp_path / "db"),
    )

    assert [e["classification"] for e in errors] == ["campaign_incomplete"]
    checkpoint = json.loads((checkpoint_dir / "fpm_forward.json").read_text())
    assert "database" not in checkpoint


def test_run_manifest_records_collector_phases_and_engine_interface(monkeypatch, tmp_path):
    """R16 §3: every run writes a machine-readable timing manifest - collector
    phase segments now, engine phase fields as a declared interface until
    dynamo-fpm phase instrumentation lands."""

    cell = _cell()
    plan = _plan(cell)

    def render_cell(*args, **_kwargs):
        cell_dir = args[2]
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        (cell_dir / "run.sh").write_text("#!/bin/sh\n")
        (cell_dir / "fpm_env.sh").write_text("#!/bin/sh\n")
        (cell_dir / "collector-runtime-env.sh").write_text("export FPM_READINESS_TIMEOUT_SECONDS=900\n")

    class FakeResource:
        def __init__(self, _manifest, _cell_dir):
            pass

        def apply(self):
            pass

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, _files):
            pass

        def prepare_attempt(self, _pods, **_kwargs):
            pass

        def execute(self, _pods):
            pass

        def collect(self, _pods, *, require_benchmark=True):
            pass

        def cleanup(self):
            pass

    monotonic_seconds = 0.0

    def advancing_monotonic():
        nonlocal monotonic_seconds
        monotonic_seconds += 0.01
        return monotonic_seconds

    monkeypatch.setattr(fpm_runner, "_render_cell", render_cell)
    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", FakeResource)
    monkeypatch.setattr(fpm_runner.time, "monotonic", advancing_monotonic)
    monkeypatch.setattr(
        fpm_runner,
        "_runtime_collection_summary",
        lambda *_args, **_kwargs: {"measured_point_count": 1},
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    artifact_root = tmp_path / "artifacts"

    run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=False,
        retry_failed=False,
        smoke=True,
    )

    manifest = json.loads((artifact_root / plan.sha256[:16] / "smoke" / "run-manifest.json").read_text())
    assert manifest["schema_name"] == "aic_fpm_run_manifest"
    assert manifest["schema_version"] == 2
    assert manifest["run_total_s"] > 0
    assert len(manifest["attempts"]) == 1
    entry = manifest["cells"][cell.cell_id]
    assert entry["attempt_id"]
    assert entry["started_at"]
    assert entry["completed_at"]
    assert entry["status"] == "passed"
    phases = entry["collector_phase_seconds"]
    assert set(phases) == {"render_s", "schedule_s", "stage_s", "execute_wall_s", "collect_s"}
    assert entry["engine_phase_seconds"]["kvwarm_warmup_s"] is None
    assert "pending dynamo-fpm" in entry["engine_phase_seconds"]["note"]


def test_failed_attempt_persists_partial_phase_timing_in_manifest(monkeypatch, tmp_path):
    cell = _cell()
    plan = _plan(cell)

    def render_cell(*args, **_kwargs):
        cell_dir = args[2]
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        (cell_dir / "run.sh").write_text("#!/bin/sh\n")
        (cell_dir / "fpm_env.sh").write_text("#!/bin/sh\n")
        (cell_dir / "collector-runtime-env.sh").write_text("export FPM_READINESS_TIMEOUT_SECONDS=900\n")

    class FakeResource:
        def __init__(self, _manifest, _cell_dir):
            pass

        def cleanup(self):
            pass

        def apply(self):
            pass

        def wait_ready(self, _expected_nodes):
            raise RuntimeError("scheduler rejected the pod")

    monkeypatch.setattr(fpm_runner, "_render_cell", render_cell)
    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", FakeResource)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    artifact_root = tmp_path / "artifacts"

    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(artifact_root),
        resume=False,
        retry_failed=False,
        smoke=True,
    )

    assert [error["classification"] for error in errors] == ["campaign_cell_failed"]
    manifest = json.loads((artifact_root / plan.sha256[:16] / "smoke" / "run-manifest.json").read_text())
    attempt = manifest["attempts"][0]
    assert attempt["status"] == "failed"
    assert attempt["collector_phase_seconds"].keys() == {"render_s"}
    checkpoint = json.loads((checkpoint_dir / "fpm_forward_smoke.json").read_text())
    assert checkpoint["cells"][cell.cell_id]["collector_phase_seconds"].keys() == {"render_s"}


@pytest.mark.parametrize("seconds", ["0", "-1", "1.5", "3601", "nan", True])
def test_runtime_readiness_configuration_rejects_invalid_budget(seconds):
    cell = _cell()
    with pytest.raises(ValueError, match="FPM_READINESS_TIMEOUT_SECONDS"):
        _cell_generator_overrides(
            _plan(cell),
            cell,
            {"K8sConfig": {"extra_env": [{"name": "FPM_READINESS_TIMEOUT_SECONDS", "value": seconds}]}},
        )


def test_runtime_environment_uses_configured_path_and_budget_before_engine(tmp_path):
    cell = _cell()
    plan = _plan(cell)
    plan.capability.architecture = "DeepseekV41ForCausalLM"
    plan.options.decoder_replay = False
    settings = {
        "K8sConfig": {
            "extra_env": [
                {"name": "PYTHONPATH", "value": "/custom/runtime components/src"},
                {"name": "FPM_READINESS_TIMEOUT_SECONDS", "value": "600"},
            ]
        }
    }
    worker = {}
    _render_cell(plan, cell, tmp_path, settings, worker_environment=worker)
    runtime_path = tmp_path / fpm_runner.RUNTIME_ENV_FILENAME
    assert "/custom/runtime components/src" not in runtime_path.read_text()
    assert "DYN_FPM_DSV41_REAL_KV=1" in runtime_path.read_text()
    program, delivery = fpm_runner._worker_command(
        [
            "bash",
            "-c",
            'source "$1"; printf "%s\\n%s\\n" "$PYTHONPATH" "$FPM_READINESS_TIMEOUT_SECONDS"',
            "bash",
            str(runtime_path),
        ],
        worker,
    )
    actual = subprocess.run(
        program,
        input=delivery["stdin_text"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert actual.stdout.splitlines() == ["/tmp/fpm-bench:/custom/runtime components/src", "600"]
    assert worker["PYTHONPATH"] == actual.stdout.splitlines()[0]


def test_runtime_default_path_is_adapter_owned():
    cell = _cell()
    plan = _plan(cell)
    plan.capability = SimpleNamespace(architecture="DeepseekV41ForCausalLM")
    plan.options.decoder_replay = False
    overrides = _cell_generator_overrides(plan, cell, {})
    env = {item["name"]: item["value"] for item in overrides["K8sConfig"]["extra_env"]}
    adapter = Path(fpm_runner.__file__).parent / "runtime/dsv41/runtime-paths.json"
    assert env["PYTHONPATH"] == "/tmp/fpm-bench:" + json.loads(adapter.read_text())["python_path"]
    assert env["FPM_READINESS_TIMEOUT_SECONDS"] == "900"


@pytest.mark.parametrize(
    ("architecture", "name"), [("DeepseekV41ForCausalLM", "V4.1"), (GLM_ARCHITECTURE, "GLM-5.3-Flash")]
)
@pytest.mark.parametrize("value", ["", None, "relative/overlay", "/opt/a::/opt/b", "/opt/a\n/opt/b", "/opt/a\r/opt/b"])
def test_adapter_python_path_must_name_absolute_paths(architecture, name, value):
    with pytest.raises(ValueError) as error:
        _adapter_python_path(architecture, {"PYTHONPATH": {"name": "PYTHONPATH", "value": value}})
    assert str(error.value) == f"{name} PYTHONPATH must name explicit absolute runtime paths"


def test_adapter_python_path_puts_the_staged_files_first():
    declared = {"PYTHONPATH": {"name": "PYTHONPATH", "value": "/opt/a:/opt/b"}}
    for architecture in ("DeepseekV41ForCausalLM", GLM_ARCHITECTURE):
        assert _adapter_python_path(architecture, declared) == {
            "name": "PYTHONPATH",
            "value": "/tmp/fpm-bench:/opt/a:/opt/b",
        }
    # A declared path that already holds the staged folder names it once, first.
    repeated = {"PYTHONPATH": {"name": "PYTHONPATH", "value": "/opt/a:/tmp/fpm-bench:/opt/b"}}
    assert _adapter_python_path(GLM_ARCHITECTURE, repeated)["value"] == "/tmp/fpm-bench:/opt/a:/opt/b"
    assert _adapter_python_path("LlamaForCausalLM", declared) is None


@pytest.mark.parametrize(
    ("producer", "phase", "measure_power", "smoke", "expected"),
    [
        ("generic", "prefill", True, False, True),
        ("generic", "decode", True, False, True),
        ("generic", "decode", False, False, False),
        # Smoke shares the formal plan but never measures power.
        ("generic", "decode", True, True, False),
        # Both Dynamo-subclass adapters run their pinned pre-power overlay.
        ("dsv41", "decode", True, False, False),
        ("glm53flash", "prefill", True, False, False),
    ],
)
def test_power_window_flag_renders_only_for_power_capable_producers(producer, phase, measure_power, smoke, expected):
    cell = _cell(phase=phase, strategy="tp")
    plan = _plan(cell)
    plan.options.measure_power = measure_power
    base = {}
    if producer == "dsv41":
        plan.capability = SimpleNamespace(architecture="DeepseekV41ForCausalLM")
        plan.options.decoder_replay = False
    elif producer == "glm53flash":
        base = {"K8sConfig": {"extra_env": [{"name": "DYN_FPM_GLM53FLASH_REAL_KV", "value": "1"}]}}

    args = _cell_generator_overrides(plan, cell, base, smoke=smoke)["params"]["agg"]["extra_cli_args"]

    if expected:
        assert args[args.index("--benchmark-power-window-s") + 1] == "2.0"
        assert args.count("--benchmark-power-window-s") == 1
    else:
        assert "--benchmark-power-window-s" not in args


@pytest.mark.parametrize(
    ("producer", "measure_power", "smoke", "expected"),
    [
        ("generic", True, False, True),
        # Smoke omits the window but must still reject an incapable image.
        ("generic", True, True, True),
        ("generic", False, False, False),
        ("dsv41", True, False, False),
        ("glm53flash", True, False, False),
    ],
)
def test_power_capable_runtime_is_required_in_every_pod_including_smoke(
    tmp_path, producer, measure_power, smoke, expected
):
    cell = _cell(phase="decode", strategy="tp")
    plan = _plan(cell)
    plan.options.measure_power = measure_power
    base = {}
    if producer == "dsv41":
        plan.capability = SimpleNamespace(architecture="DeepseekV41ForCausalLM")
        plan.options.decoder_replay = False
    elif producer == "glm53flash":
        base = {"K8sConfig": {"extra_env": [{"name": "DYN_FPM_GLM53FLASH_REAL_KV", "value": "1"}]}}

    overrides = _cell_generator_overrides(plan, cell, base, smoke=smoke)
    fpm_runner._write_runtime_environment(tmp_path, overrides)

    env = {item["name"]: item["value"] for item in overrides["K8sConfig"]["extra_env"]}
    assert (env.get("FPM_POWER_WINDOW_REQUIRED") == "1") is expected
    # The preflight reads it from the Collector startup file in Kubernetes and Slurm.
    startup = (tmp_path / fpm_runner.RUNTIME_ENV_FILENAME).read_text()
    assert ("export FPM_POWER_WINDOW_REQUIRED=1\n" in startup) is expected


@pytest.mark.parametrize("name", ["DYN_BENCHMARK_POWER_WINDOW_S", "FPM_POWER_WINDOW_REQUIRED"])
@pytest.mark.parametrize("source", ["deployment", "policy"])
def test_power_window_cannot_be_set_through_the_environment(name, source):
    # Dynamo maps DYN_BENCHMARK_POWER_WINDOW_S to the flag; only the plan decides.
    entry = {"K8sConfig": {"extra_env": [{"name": name, "value": "1.0"}]}}
    cell = _cell()
    base = {}
    if source == "deployment":
        base = entry
    else:
        cell = dataclasses.replace(cell, backend_policy=BackendPolicy("power-env", entry, {}))

    with pytest.raises(ValueError, match="--fpm-measure-power"):
        _cell_generator_overrides(_plan(cell), cell, base)


@pytest.mark.parametrize(
    "launch,value,refused",
    # vLLM reads the variable as bool(int(value)) (vllm/envs.py:638): "00", " 0" and the Arabic-Indic digit zero read
    # as off, "-1" as on, and a value that int() cannot read ("", "true", "0.0", "0x0") stops vLLM. None leaves the
    # variable unset.
    [
        *[("slurm_probe", value, True) for value in ("true", "", "0.0", "0x0")],
        *[("slurm_probe", value, False) for value in (None, "0", "00", " 0", "\u0660", "1", "2", "-1")],
        ("kubernetes_probe", "true", False),
        ("slurm_collection", "true", False),
    ],
)
def test_slurm_v033_probe_validates_the_inherited_batch_invariant_integer(
    tmp_path, monkeypatch, launch, value, refused
):
    from collector.fpm_forward.runtime_probe import build_runtime_probe_plan, probe_generator_overrides

    collection, probe = _glm53flash_probe_and_collection(tmp_path / "plan", 4)
    facts = copy.deepcopy(probe.launch)
    facts["deployment"]["executor"] = "slurm"
    plan = {
        "slurm_probe": build_runtime_probe_plan("gb300-tp4", facts, probe.runtime_instrumentation),
        "kubernetes_probe": probe,
        "slurm_collection": dataclasses.replace(
            collection,
            options=dataclasses.replace(
                collection.options, executor="slurm", slurm_container_image=facts["deployment"]["image"]
            ),
        ),
    }[launch]
    # A probe hands every cell the request of its launch facts (runtime_probe.py), which declares no environment.
    base = probe_generator_overrides(plan.launch) if launch != "slurm_collection" else {}
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    without = [_cell_generator_overrides(plan, cell, base) for cell in plan.cells]
    if value is not None:
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", value)

    if refused:
        text = f"vLLM 0.33.0 requires an integer VLLM_BATCH_INVARIANT; Slurm would pass {value!r}"
        for cell in plan.cells:
            with pytest.raises(ValueError, match=f"^{re.escape(text)}$"):
                _cell_generator_overrides(plan, cell, base)
        return
    # A Kubernetes probe does not get the environment of the collector, and a collection launch is outside this rule:
    # both are built as without the variable.
    assert [_cell_generator_overrides(plan, cell, base) for cell in plan.cells] == without


def test_slurm_batch_invariance_allows_cold_single_gpu_decode(monkeypatch):
    cell = _cell(phase="decode", strategy="single")
    plan = _plan(cell)
    plan.capability.architecture = "Qwen3ForCausalLM"
    plan.options.executor = "slurm"
    plan.probe_sampling = {"max_new_token_samples": 1, "max_kv_read_token_samples": 1, "max_batch_size_samples": 1}
    plan.runtime_backend_version = "0.33.0"
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    args = _cell_generator_overrides(plan, cell, {})["params"]["agg"]["extra_cli_args"]
    assert "--no-enable-prefix-caching" in args


def test_historical_plans_without_measure_power_render_no_power_window():
    cell = _cell()
    args = _cell_generator_overrides(_plan(cell), cell, {})["params"]["agg"]["extra_cli_args"]

    assert "--benchmark-power-window-s" not in args


def test_power_window_flag_cannot_come_from_a_backend_policy():
    cell = dataclasses.replace(
        _cell(),
        backend_policy=BackendPolicy(
            "power", {"params": {"agg": {"extra_cli_args": ["--benchmark-power-window-s=2.0"]}}}, {}
        ),
    )

    with pytest.raises(ValueError, match="--fpm-measure-power"):
        _cell_generator_overrides(_plan(cell), cell, {})


def test_startup_environment_activates_the_runtime_adapter_before_preflight(tmp_path):
    from aisim_core.sdk.deepseek_v41 import MODEL_REVISION

    from .test_fpm_runtime_memory import _GLM_REVISION, _glm_plan

    # fpm_exec.sh sources this file before preflight.py. Preflight checks that the source-checked GLM-5.3-Flash
    # scheduler replaced the native one only when it sees the activation flag, and the scheduler import in the
    # producer's sitecustomize.py requires the prefix-seed flag.
    adapter_lines = {
        "default": [],
        "v41": [
            "export DYN_FPM_DSV41_REAL_KV=1",
            "export DYN_FPM_INPUT_TEXT=/tmp/fpm-bench/fpm_text.txt",
            f"export DYN_FPM_TOKENIZER_REVISION={MODEL_REVISION}",
            "export PYTHONPATH=/tmp/fpm-bench:/opt/dsv41-dynamo/components/src",
        ],
        "glm": [
            "export DYN_FPM_GLM53FLASH_REAL_KV=1",
            "export DYN_FPM_GLM53FLASH_PREFIX_SEED=1",
            f"export DYN_FPM_TOKENIZER_REVISION={_GLM_REVISION}",
            "export PYTHONPATH=/tmp/fpm-bench:/opt/glm53flash-dynamo",
        ],
    }
    glm = _glm_plan(tmp_path)
    for kind, lines in adapter_lines.items():
        for phase in ("prefill", "decode"):
            if kind == "glm":
                plan, cell = glm, next(item for item in glm.cells if item.workload_kind == phase)
            else:
                cell = _cell(phase=phase)
                if kind == "v41":
                    cell = dataclasses.replace(cell, execution_identity=("0" * 64, "full", "hbm_tp_sharded", "text"))
                plan = _plan(cell)
                if kind == "v41":
                    plan.capability = SimpleNamespace(architecture="DeepseekV41ForCausalLM")
                    plan.options.decoder_replay = False
            directory = tmp_path / kind / phase
            directory.mkdir(parents=True)
            fpm_runner._write_runtime_environment(directory, _cell_generator_overrides(plan, cell, {}))
            startup = (directory / fpm_runner.RUNTIME_ENV_FILENAME).read_text().splitlines()
            assert set(lines) <= set(startup)
            assert f"export FPM_RUN_ID={cell.cell_id}" in startup
            assert "export DYN_FPM_BENCHMARK_OUTPUT_PATH=/results/benchmark.json" in startup
            assert "export FPM_READINESS_TIMEOUT_SECONDS=900" in startup
            assert "export DYN_BENCH_KV_WARMUP=on" in startup
            assert "export DYN_BENCH_PREFILL_REAL_SEED=on" in startup
            for other, other_lines in adapter_lines.items():
                if other != kind:
                    assert not set(other_lines).difference(lines).intersection(startup)


@pytest.mark.parametrize("transport", ["kubernetes", "slurm"])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("budget", "inherited"),
    [
        (None, None),
        (None, "600"),
        ("600", "45"),
        ("1", None),
        ("3600", None),
        ("", None),
        ("0", None),
        ("3601", None),
        ("invalid", None),
    ],
)
def test_generated_finalization_budget_reaches_staged_collector(
    tmp_path, monkeypatch, transport, phase, budget, inherited
):
    cell = _cell(phase=phase)
    base = {"K8sConfig": {"k8s_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:test"}}
    if budget is not None:
        base["K8sConfig"]["extra_env"] = [{"name": "FPM_FINALIZATION_TIMEOUT_SECONDS", "value": budget}]
    invalid_budget = budget in ("", "0", "3601", "invalid")
    if invalid_budget:
        with pytest.raises(ValueError, match="collection control FPM_FINALIZATION_TIMEOUT_SECONDS"):
            _render_cell(_plan(cell), cell, tmp_path, base)
        del base["K8sConfig"]["extra_env"]
        inherited = budget
    _render_cell(_plan(cell), cell, tmp_path, base)
    files = [tmp_path / name for name in ("fpm_env.sh", "collector-runtime-env.sh", "run.sh")]

    if transport == "kubernetes":
        runner = _runner(tmp_path)
        remote = tmp_path / "remote"
        remote.mkdir()

        def kubectl(*args, **kwargs):
            assert args[0] == "cp"
            shutil.copy2(args[1], remote / Path(args[1]).name)
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        def execute(pod, command, *, timeout):
            if command[0] == "mkdir":
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            rewritten = [arg.replace(REMOTE_WORKDIR, str(remote)) for arg in command]
            return subprocess.run(rewritten, check=True, capture_output=True, text=True, timeout=timeout)

        runner._kubectl = kubectl
        runner._exec_checked = execute
        runner.stage(["pod-0"], files)
    else:
        monkeypatch.setenv("SLURM_JOB_ID", "1234")
        runner = SlurmCellRunner(
            tmp_path / "k8s_deploy.yaml",
            tmp_path,
            image=base["K8sConfig"]["k8s_image"],
            mounts=(),
            total_gpus=cell.topology.total_gpus,
            cpus_per_task=16,
            cpu_bind="cores",
        )
        runner.stage(["node0000"], files)
        remote = tmp_path / "slurm-runtime"
    for source in files:
        assert (remote / source.name).read_bytes() == source.read_bytes()

    # Execute the production parent's startup and deadline parsing unchanged;
    # stop before etcd/preflight/engine startup. A child run.sh export cannot
    # satisfy this check, and neither transport inherits the configured value.
    runtime = Path(fpm_runner.__file__).parent / "runtime/fpm_exec.sh"
    prefix, marker, _ = runtime.read_text().partition('\nif [[ -f "${workdir}/fpm_memory_worker.py" ]]; then')
    assert marker
    assert prefix.count("workdir=/tmp/fpm-bench") == 1
    prefix = prefix.replace("workdir=/tmp/fpm-bench", 'workdir="$1"')
    script = tmp_path / "collector-startup.sh"
    script.write_text(prefix + '\nprintf "%s\\n" "$finalization_timeout_seconds"\n')
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith(("FPM_", "SLURM_", "LWS_", "GROVE_"))
    }
    if inherited is not None:
        environment["FPM_FINALIZATION_TIMEOUT_SECONDS"] = inherited
    completed = subprocess.run(
        ["bash", str(script), str(remote)],
        env=environment,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    if invalid_budget:
        assert completed.returncode == 2, completed.stderr
        assert "FPM_FINALIZATION_TIMEOUT_SECONDS must be an integer from 1 through 3600" in completed.stderr
        assert not completed.stdout
    else:
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == (inherited or "120" if budget is None else budget)


def test_nested_llm_config_checkpoint_reaches_the_parsed_metadata_and_the_rendered_cell(tmp_path, monkeypatch):
    """A checkpoint that wraps its decoder under llm_config must plan and render from that decoder.

    Every expected value below is read off the config literal, not off the collector.
    """
    from collector.fpm_forward import planner as planner_module

    monkeypatch.setattr(planner_module, "_git_revision", lambda: "test-revision")

    def estimator_unavailable(*_args, **_kwargs):
        raise RuntimeError("the checkpoint is accessible only inside the runtime Pod")

    monkeypatch.setattr(
        "collector.fpm_forward.memory_admission.KVCacheEstimator.from_request",
        estimator_unavailable,
    )
    document = {
        "architectures": ["PrivateOmniForConditionalGeneration"],
        "model_type": "private_omni",
        "vision_config": {"hidden_size": 1152, "num_hidden_layers": 27},
        "llm_config": {
            "architectures": ["PrivateMoeForCausalLM"],
            "hidden_size": 3072,
            "intermediate_size": 8192,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 8,
            "num_hidden_layers": 32,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "vocab_size": 200064,
        },
    }
    config_dir = tmp_path / "private-model-config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text(json.dumps(document))
    args = argparse.Namespace(
        fpm_max_gpus=1,
        fpm_gpu_counts=[1],
        fpm_parallel_presets=None,
        fpm_parallel_axes=None,
        fpm_moe_backend=None,
        fpm_attention_backend=None,
        fpm_enable_wideep=None,
        fpm_enable_eplb=None,
        fpm_weight_quantizations=None,
        fpm_kv_cache_dtypes=None,
        fpm_tp_sizes=None,
        fpm_pp_sizes=None,
        fpm_dp_sizes=None,
        fpm_moe_tp_sizes=None,
        fpm_moe_ep_sizes=None,
        fpm_cp_sizes=None,
        fpm_warmup_iterations=None,
        fpm_max_prefill_isl=None,
        fpm_max_prefill_batch_size=None,
    )
    plan = build_collection_plan(
        backend="vllm",
        model_path="private-org/pod-only-omni",
        model_architecture="PrivateMoeForCausalLM",
        system="b200_sxm",
        selected_ops={"attention_context", "attention_generation"},
        has_model_cases=False,
        options=FPMCollectionOptions.from_args(args),
        collector_config={"aic_database_version": "0.27.0"},
        model_config_path=str(config_dir),
    )
    assert plan.capability.architecture == "PrivateMoeForCausalLM"
    assert plan.capability.is_moe is True

    parsed = plan.capability.model_config.parsed_payload()
    assert parsed["architecture"] == "PrivateMoeForCausalLM"
    assert parsed["layers"] == 32
    assert parsed["hidden_size"] == 3072
    assert parsed["inter_size"] == 8192
    assert parsed["vocab"] == 200064
    assert parsed["num_experts"] == 8
    assert parsed["moe_inter_size"] == 2048
    assert parsed["raw_config"]["num_attention_heads"] == 24
    assert parsed["raw_config"]["num_key_value_heads"] == 8

    cell = plan.cells[0]
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()
    _render_cell(plan, cell, cell_dir, {})

    request = json.loads((cell_dir / "generator-request.json").read_text())
    # The cell carries no layer or width fields. It carries what the generator derives from them: the decoder's
    # experts make the cell MoE, which the outer wrapper config alone would not.
    assert request["ModelConfig"]["is_moe"] is True
    assert request["ModelConfig"]["required_tp"] == 1
    assert "--model private-org/pod-only-omni" in (cell_dir / "run.sh").read_text()


def test_checkpoint_metadata_uses_already_audited_bundle_without_reopening_source():
    from collector.fpm_forward import runtime_k31

    cell = _cell(phase="decode", strategy="tep")
    base = _plan(cell)
    base.capability.architecture = "KimiK31ForConditionalGeneration"
    runtime = json.loads((Path(runtime_k31.__file__).parent / "runtime/vllm-kimi-k31.example.json").read_text())[
        "runtime"
    ]

    class FrozenPlan:
        def __getattr__(self, name):
            if name == "runtime_instrumentation":
                raise AssertionError("metadata reopened the original source bundle")
            return getattr(base, name)

    assert _configured_sampling_metadata(
        FrozenPlan(), cell, smoke=False, bundle=SimpleNamespace(manifest={"runtime": runtime})
    ) == {"decode_prefix_caching": "disabled"}


@pytest.mark.parametrize("history", [0, 128])
def test_k31_prefill_acceptance_and_recovery_require_zero_history(tmp_path, history):
    cell = _cell(phase="prefill")
    plan = _plan(cell)
    plan.capability.architecture = "KimiK31ForConditionalGeneration"
    raw = tmp_path / "cells" / cell.cell_id / "raw" / "pod-0"
    raw.mkdir(parents=True)
    payload = _native_payload(phase="prefill", rank=0, dp=1, prefill_history=history)
    path = raw / "benchmark.json"
    path.write_text(json.dumps(payload))
    before = path.read_bytes()
    _write_provenance(
        raw / "collector-provenance.json", cell_id=cell.cell_id, plan_sha256=plan.sha256, attempt_id="attempt"
    )
    if history:
        from collector.fpm_forward.database import KdaSeedError

        with pytest.raises(KdaSeedError, match="zero historical KV"):
            _runtime_collection_summary(cell, raw.parent, plan=plan)
    else:
        assert _runtime_collection_summary(cell, raw.parent, plan=plan)["measured_point_count"] == 1
    recovered = fpm_runner._recover_completed_attempt(
        plan, cell, tmp_path, {"status": "failed", "attempt_id": "attempt"}
    )
    assert (recovered is None) == bool(history)
    if not history:
        assert recovered["status"] == "passed"
    assert path.read_bytes() == before  # rejection never rewrites retained truth


@pytest.mark.parametrize("status", ["passed", "failed"])
@pytest.mark.parametrize(
    "marker",
    [
        "kvwarm_fake_fallback",
        "kvwarm_real_kv",
        "disabled",
        "contradictory-row",
        "malformed-flag",
        "mixed-stamps",
        "explicit-real",
    ],
)
def test_kda_resume_retries_unpublishable_seed_and_keeps_real_state_passed(tmp_path, monkeypatch, status, marker):
    from .test_fpm_forward import _WARM_ELIGIBLE, _synthetic_decode_cell

    _, cell, source = _synthetic_decode_cell(
        tmp_path,
        kvwarm=_WARM_ELIGIBLE,
        markers=(marker if marker.startswith("kvwarm_") else "kvwarm_real_kv",),
        parallel_strategy="pure_tp" if marker == "disabled" else "tp",
    )
    plan = _plan(cell)
    plan.capability.model_config = ResolvedModelConfig(
        {"linear_attn_config": {"num_heads": 12, "head_dim": 128}},
        source_kind="test",
        source_reference="synthetic KDA state",
    )
    artifact_root = tmp_path / "campaign"
    cell_dir = artifact_root / plan.sha256[:16] / "smoke" / "cells" / cell.cell_id
    shutil.copytree(source, cell_dir)
    payload = json.loads((cell_dir / "raw/pod-0/benchmark.json").read_text())
    if marker in {"disabled", "contradictory-row", "malformed-flag"}:
        invalid = {**payload, "kvwarm": {**payload["kvwarm"], "enabled": False}}
        if marker == "malformed-flag":
            invalid["kvwarm"]["enabled"] = "true"
        if marker == "contradictory-row":
            invalid["results"] = [{**payload["results"][0], "kv_seed_regime": "real_kv"}]
        (cell_dir / "raw/pod-0/benchmark.json").write_text(json.dumps(invalid))
    elif marker in {"mixed-stamps", "explicit-real"}:
        recorded = json.loads(json.dumps(payload))
        row = recorded["results"][0]
        row["kv_seed_regime"] = "real_kv"
        if marker == "mixed-stamps":
            row["point"]["sample_reasons"].append("kvwarm_fake_fallback")
        (cell_dir / "raw/pod-0/benchmark.json").write_text(json.dumps(recorded))
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "fpm_forward_smoke.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {cell.cell_id: {"status": status, "attempt_id": "attempt"}},
            }
        )
    )
    attempts = []

    def render(*args, **kwargs):
        attempts.append(True)
        directory = args[2]
        (directory / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        for name in ("run.sh", "fpm_env.sh", "collector-runtime-env.sh"):
            (directory / name).write_text("#!/bin/sh\n")

    class Resource:
        def __init__(self, *_args):
            pass

        def cleanup(self):
            pass

        def apply(self):
            pass

        def wait_ready(self, *_args):
            return ["pod-0"]

        def stage(self, *_args):
            pass

        def prepare_attempt(self, _pods, **kwargs):
            self.identity = kwargs

        def execute(self, *_args):
            pass

        def collect(self, *_args, **kwargs):
            raw = cell_dir / "raw/pod-0"
            raw.mkdir(parents=True, exist_ok=True)
            # The fresh synthetic attempt supplies publishable state evidence.
            (raw / "benchmark.json").write_text(json.dumps(payload).replace("kvwarm_fake_fallback", "kvwarm_real_kv"))
            _write_provenance(
                raw / "collector-provenance.json",
                cell_id=cell.cell_id,
                plan_sha256=plan.sha256,
                attempt_id=self.identity["attempt_id"],
            )

    monkeypatch.setattr(fpm_runner, "_render_cell", render)
    monkeypatch.setattr(fpm_runner, "KubernetesCellRunner", Resource)
    assert (
        run_collection(
            plan,
            generator_overrides={},
            checkpoint_dir=str(checkpoint_dir),
            artifact_root=str(artifact_root),
            resume=True,
            retry_failed=True,
            smoke=True,
        )
        == []
    )
    record = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert record["status"] == "passed"
    reused = marker in {"kvwarm_real_kv", "explicit-real"}
    assert attempts == ([] if reused else [True])
    assert (record["attempt_id"] == "attempt") == reused


@pytest.mark.parametrize("original", ["retained-test-value", ""])
def test_replacement_verifies_original_credential_before_discarding_failed_attempt(tmp_path, monkeypatch, original):
    from collector.fpm_forward.config import archive_generator_overrides, resolve_archived_generator_overrides

    cell = _cell()
    plan = _plan(cell)
    name = "FPM_PRIVATE_FIXTURE"
    overrides = archive_generator_overrides({"K8sConfig": {"extra_env": [{"name": name, "value": original}]}})
    root = tmp_path / "campaign"
    directory = root / plan.sha256[:16] / "smoke" / "cells" / cell.cell_id
    evidence = directory / "raw" / "prior-attempt"
    evidence.parent.mkdir(parents=True)
    evidence.write_bytes(b"retained evidence")
    checkpoint_path = tmp_path / "checkpoints" / "fpm_forward_smoke.json"
    checkpoint_path.parent.mkdir()
    checkpoint_path.write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {cell.cell_id: {"status": "failed", "attempt_id": "original"}},
            }
        )
    )
    before = checkpoint_path.read_bytes()
    kwargs = dict(
        generator_overrides=overrides,
        checkpoint_dir=str(checkpoint_path.parent),
        artifact_root=str(root),
        resume=True,
        retry_failed=True,
        smoke=True,
    )
    for value in (None, "changed-test-value"):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match="requires the original value"):
            run_collection(plan, **kwargs)
        assert checkpoint_path.read_bytes() == before
        assert evidence.read_bytes() == b"retained evidence"

    delivered = []

    def record_render(*args, **kwargs):
        if kwargs.get("resolve_environment") is False:
            monkeypatch.setenv(name, "changed-after-verification")
            return
        delivered.extend(resolve_archived_generator_overrides(overrides)["K8sConfig"]["extra_env"])
        raise ValueError("end of synthetic launch")

    monkeypatch.setenv(name, original)
    monkeypatch.setattr(fpm_runner, "_render_cell", record_render)
    assert run_collection(plan, **kwargs)
    assert {item["name"]: item["value"] for item in delivered}[name] == original
    assert not evidence.exists()
    assert json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]["attempt_id"] != "original"


@pytest.mark.parametrize("missing_rank", [None, 0, 1])
def test_k31_native_exact_context_is_required_on_every_decode_rank(tmp_path, missing_rank):
    cell = _cell(phase="decode", dp=2)
    plan = _plan(cell)
    plan.capability.architecture = "KimiK31ForConditionalGeneration"
    plan.capability.model_config = ResolvedModelConfig(
        {"linear_attn_config": {}}, source_kind="test", source_reference="synthetic KDA"
    )
    for rank in range(2):
        raw = tmp_path / str(rank)
        raw.mkdir()
        _write_provenance(raw / "collector-provenance.json", cell_id=cell.cell_id)
        payload = _native_payload(phase="decode", rank=rank, dp=2)
        payload["kvwarm"] = {"enabled": True, "warm_eligible": True, "skip_reason": None}
        if rank != missing_rank:
            payload["kvwarm"]["initialization_strategy"] = "native_exact_context"

        def stamp(value):
            if isinstance(value, dict):
                if "point_type" in value:
                    value["sample_reasons"] = ["kvwarm_real_kv"]
                for item in value.values():
                    stamp(item)
            elif isinstance(value, list):
                for item in value:
                    stamp(item)

        stamp(payload)
        (raw / "benchmark.json").write_text(json.dumps(payload))
    if missing_rank is None:
        assert _runtime_collection_summary(cell, tmp_path, plan=plan)["measured_point_count"] == 1
    else:
        with pytest.raises(ValueError, match="KDA decode publication requires real_kv"):
            _runtime_collection_summary(cell, tmp_path, plan=plan)
    # Older KDA models retain their existing envelope contract.
    plan.capability.architecture = "OtherKdaModel"
    assert _runtime_collection_summary(cell, tmp_path, plan=plan)["measured_point_count"] == 1


@pytest.mark.parametrize("history", [0, 128])
@pytest.mark.parametrize("status", ["passed", "failed"])
def test_k31_prefill_resume_retries_historical_kv_and_retains_zero_history(tmp_path, monkeypatch, history, status):
    cell = _cell(phase="prefill")
    plan = _plan(cell)
    plan.capability.architecture = "KimiK31ForConditionalGeneration"
    root = tmp_path / "artifacts" / plan.sha256[:16] / "smoke"
    raw = root / "cells" / cell.cell_id / "raw" / "pod-0"
    raw.mkdir(parents=True)
    payload = _native_payload(phase="prefill", rank=0, dp=1, prefill_history=history)
    (raw / "benchmark.json").write_text(json.dumps(payload))
    _write_provenance(
        raw / "collector-provenance.json", cell_id=cell.cell_id, plan_sha256=plan.sha256, attempt_id="original"
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "fpm_forward_smoke.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "schema": fpm_runner.CHECKPOINT_SCHEMA,
                "plan_sha256": plan.sha256,
                "cells": {cell.cell_id: {"status": status, "attempt_id": "original"}},
            }
        )
    )
    # This CPU fixture tests retry admission, independently of the existing
    # source-bound worker/instrumentation qualification tests.
    monkeypatch.setattr(fpm_runner, "_require_k31_execution_inputs", lambda _: None)
    attempts = []

    def render(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError("synthetic retry admitted; no GPU launch")

    monkeypatch.setattr(fpm_runner, "_render_cell", render)
    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(checkpoint_dir),
        artifact_root=str(tmp_path / "artifacts"),
        resume=True,
        retry_failed=True,
        smoke=True,
    )
    record = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert attempts == ([True] if history else [])
    assert record["status"] == ("failed" if history else "passed")
    assert bool(errors) == bool(history)
    if not history:
        assert record["attempt_id"] == "original"


def test_preflight_rejects_replaced_public_environment(tmp_path, monkeypatch):
    cell = _cell()
    write = fpm_runner._atomic_json

    def replace_request(path, payload):
        write(path, payload)
        if path.name == "generator-request.json":
            changed = json.loads(path.read_bytes())
            for entry in changed["K8sConfig"]["extra_env"]:
                if entry["name"] == "DYN_BENCH_POOL_TAG":
                    entry["value"] = "another-pool"
            path.write_text(json.dumps(changed))

    monkeypatch.setattr(fpm_runner, "_atomic_json", replace_request)
    overrides = {"K8sConfig": {"extra_env": [{"name": "DYN_BENCH_POOL_TAG", "value": "original-pool"}]}}
    with pytest.raises(ValueError, match="environment changed after"):
        _render_cell(_plan(cell), cell, tmp_path, overrides)
    assert not (tmp_path / fpm_runner.RUNTIME_ENV_FILENAME).exists()


@pytest.mark.parametrize("executor", ["kubernetes", "slurm"])
def test_real_renderer_archives_environment_digest_and_delivers_runtime_value(tmp_path, monkeypatch, executor):
    token = 'synthetic-"private"-$746 café'
    expected = {
        "HF_TOKEN": token,
        "PRIVATE_EMPTY": "",
        "PYTHONPATH": "/synthetic/$overlay 'one'",
        "PYTHONUSERBASE": "/synthetic/user site",
    }
    cell = _cell(dp=4)
    worker = {}
    _render_cell(
        _plan(cell),
        cell,
        tmp_path,
        {"K8sConfig": {"extra_env": [{"name": k, "value": v} for k, v in expected.items()]}},
        worker_environment=worker,
    )
    assert worker == expected
    saved = json.loads((tmp_path / "generator-request.json").read_text())
    for name, value in expected.items():
        assert {
            "name": name,
            "value_from_env": name,
            "value_sha256": hashlib.sha256(value.encode()).hexdigest(),
        } in saved["K8sConfig"]["extra_env"]
    for path in tmp_path.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            for value in expected.values():
                if value:
                    assert value.encode() not in data and json.dumps(value)[1:-1].encode() not in data
    assert "export PRIVATE_EMPTY=" not in (tmp_path / fpm_runner.RUNTIME_ENV_FILENAME).read_text()

    command = [
        sys.executable,
        "-c",
        "import hashlib, json, os, sys; "
        "print(json.dumps([hashlib.sha256(os.environ[k].encode()).hexdigest() for k in sys.argv[1:]]))",
        *expected,
    ]

    for name in expected:
        monkeypatch.delenv(name, raising=False)

    def transport(argv, *, stdin_text, **kwargs):
        assert json.loads(stdin_text) == expected and token not in str(argv)
        if executor == "kubernetes":
            assert argv[0] == "exec" and "-i" in argv
            local = argv[argv.index("--") + 1 :]
        else:
            assert argv[0] == "srun"
            local = argv[argv.index("/usr/bin/env") :]
        return fpm_runner._run_command(local, stdin_text=stdin_text, **kwargs)

    if executor == "kubernetes":
        resource = _runner(tmp_path)
        resource._kubectl = lambda *argv, **kwargs: transport(list(argv), **kwargs)
        completed = resource._exec_checked("pod0", command, timeout=30, worker_environment=worker)
    else:
        monkeypatch.setenv("SLURM_JOB_ID", "1234")
        resource = SlurmCellRunner(
            tmp_path / "k8s_deploy.yaml",
            tmp_path,
            image="test-image",
            mounts=(),
            total_gpus=8,
            cpus_per_task=16,
            cpu_bind="cores",
        )
        resource._worker_environment = worker
        resource.hosts = ["node0"]
        resource._command = transport
        completed = resource._exec("node0000", command, timeout=30)
    assert json.loads(completed.stdout.splitlines()[0]) == [
        hashlib.sha256(v.encode()).hexdigest() for v in expected.values()
    ]


def test_pythonhome_is_rejected_before_fpm_startup_artifacts(tmp_path):
    cell = _cell(dp=4)
    with pytest.raises(ValueError, match="PYTHONHOME"):
        _render_cell(
            _plan(cell), cell, tmp_path, {"K8sConfig": {"extra_env": [{"name": "PYTHONHOME", "value": "/alternate"}]}}
        )
    assert not (tmp_path / "fpm_env.sh").exists()
    assert not (tmp_path / "run.sh").exists()


def test_slurm_collection_rejects_frozen_kubernetes_placement(tmp_path):
    from collector.fpm_forward.config import semantic_generator_overrides
    from collector.fpm_forward.planner import _canonical_hash

    overrides = {"K8sConfig": {"fpm_nvlink_clique_label": "example.com/clique"}}
    plan = SimpleNamespace(
        options=SimpleNamespace(executor="slurm"),
        generator_config_sha256=_canonical_hash(semantic_generator_overrides(overrides)),
    )
    with pytest.raises(ValueError, match="Slurm FPM rejects Kubernetes placement fields: fpm_nvlink_clique_label"):
        run_collection(
            plan,
            generator_overrides=overrides,
            checkpoint_dir=str(tmp_path / "checkpoint"),
            artifact_root=str(tmp_path / "artifacts"),
            resume=True,
            retry_failed=False,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("archived", [False, True])
def test_collection_checks_deployment_identity_before_writing_or_scheduling(tmp_path, monkeypatch, archived):
    from collector.fpm_forward.config import archive_generator_overrides, semantic_generator_overrides
    from collector.fpm_forward.planner import _canonical_hash

    plan = _plan(_cell())
    accepted = {"K8sConfig": {"extra_env": [{"name": "OMP_NUM_THREADS", "value": "4"}]}}
    plan.generator_config_sha256 = _canonical_hash(semantic_generator_overrides(accepted))
    changed = {"K8sConfig": {"extra_env": [{"name": "OMP_NUM_THREADS", "value": "8"}]}}
    monkeypatch.setattr(fpm_runner, "_render_cell", lambda *_a, **_k: pytest.fail("scheduled a changed deployment"))
    with pytest.raises(ValueError, match="differ from the frozen collection plan"):
        run_collection(
            plan,
            generator_overrides=archive_generator_overrides(changed) if archived else changed,
            checkpoint_dir=str(tmp_path / "checkpoint"),
            artifact_root=str(tmp_path / "artifacts"),
            resume=False,
            retry_failed=False,
        )
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "checkpoint").exists()
    # Matching references pass identity verification without replay credentials.
    overrides = archive_generator_overrides(accepted) if archived else accepted
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    def identity_accepted(_plan):
        raise RuntimeError("identity accepted")

    monkeypatch.setattr(fpm_runner, "_require_k31_execution_inputs", identity_accepted)
    with pytest.raises(RuntimeError, match="identity accepted"):
        run_collection(
            plan,
            generator_overrides=overrides,
            checkpoint_dir=str(tmp_path / "checkpoint"),
            artifact_root=str(tmp_path / "artifacts"),
            resume=False,
            retry_failed=False,
        )


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("token", ['synthetic-private-"worker-stream"', "private-\"both'-quotes"])
def test_kubernetes_worker_streams_redact_configured_private_values(tmp_path, monkeypatch, failure, token):
    resource = _runner(tmp_path)
    resource._private_values = (token,)

    def run(pod, timeout):
        if failure:
            raise RuntimeError("worker stderr " + token)
        return pod, subprocess.CompletedProcess([], 0, "stdout " + token, "stderr " + token)

    resource._run_pod = run
    if failure:
        with pytest.raises(RuntimeError, match="worker stderr <redacted>"):
            resource.execute(["pod-0"])
    else:
        resource.execute(["pod-0"])
    logs = list((tmp_path / "logs").glob("*.log"))
    assert logs
    assert all(token not in path.read_text() and "<redacted>" in path.read_text() for path in logs)


@pytest.mark.parametrize("failure", [None, "teardown", "publication", "host_loss"])
def test_private_slurm_result_mount_and_resume_keep_measurements(tmp_path, monkeypatch, failure):
    from collector.fpm_forward.private_inputs import RECEIPT, private_delivery_path

    cell = _cell()
    plan = _plan(cell)
    plan.options.executor = "slurm"
    plan.options.slurm_cpus_per_task = 8
    plan.options.slurm_cpu_bind = "cores"
    artifacts = tmp_path / "campaign"
    checkpoints = tmp_path / "checkpoints"
    directory = artifacts / plan.sha256[:16] / "smoke/cells" / cell.cell_id
    secret = "synthetic-private-cache-dir"
    monkeypatch.setenv("AISIMULATE_PRIVATE_DELIVERY_ROOT", str(tmp_path / "private"))
    native = json.dumps(_native_payload(phase="prefill", rank=0, dp=1)).encode()
    launches = []
    repaired = False
    live = None

    def render(_plan, _cell, stage, *args, **kwargs):
        for filename in ("k8s_deploy.yaml", "run.sh", "fpm_env.sh", "collector-runtime-env.sh"):
            (stage / filename).write_text("synthetic")
        (stage / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")

    class Resource:
        def __init__(self):
            self.cell_dir = self.output_dir = directory

        def cleanup(self):
            if launches and failure == "teardown" and not repaired:
                raise OSError("worker still running")

        def apply(self):
            launches.append("launch")

        def wait_ready(self, expected):
            return ["node0000"]

        def stage(self, pods, files):
            nonlocal live
            live = self.output_dir / "raw" / pods[0]
            assert not live.is_relative_to(artifacts)
            assert live.is_relative_to(private_delivery_path(directory))
            live.mkdir(parents=True)
            self.runtime_dir.mkdir()
            (self.runtime_dir / "run.sh").write_text("secret worker script " + secret)
            (self.runtime_dir / "runtime-error.log").write_text("diagnosis " + secret)

        def prepare_attempt(self, pods, *, cell_id, plan_sha256, attempt_id, **kwargs):
            _write_provenance(
                live / "collector-provenance.json", cell_id=cell_id, plan_sha256=plan_sha256, attempt_id=attempt_id
            )

        def execute(self, pods):
            (live / "benchmark.json").write_bytes(native)
            (live / "resolved-config.json").write_text(json.dumps({"private_cache": secret}))
            assert not (directory / "raw/node0000/resolved-config.json").exists()
            if failure == "host_loss":
                raise SystemExit("host stopped")

        collect = SlurmCellRunner.collect

    monkeypatch.setattr(fpm_runner, "_render_cell", render)
    monkeypatch.setattr(fpm_runner, "_cell_runner", lambda *args: Resource())
    snapshot = fpm_runner.publish_private_diagnostics

    def publish(*args, **kwargs):
        if failure in {"publication", "host_loss"} and not repaired:
            if failure == "host_loss":
                raise SystemExit("host stopped")
            raise OSError("archive storage unavailable")
        return snapshot(*args, **kwargs)

    monkeypatch.setattr(fpm_runner, "publish_private_diagnostics", publish)
    kwargs = dict(
        generator_overrides={"K8sConfig": {"extra_env": [{"name": "HF_HUB_CACHE", "value": secret}]}},
        artifact_root=str(artifacts),
        checkpoint_dir=str(checkpoints),
        smoke=True,
        retry_failed=False,
    )
    if failure == "host_loss":
        with pytest.raises(SystemExit):
            run_collection(plan, resume=False, **kwargs)
    else:
        assert bool(run_collection(plan, resume=False, **kwargs)) == bool(failure)
    assert (directory / RECEIPT).exists() == bool(failure)
    if failure == "teardown":
        (live / "late.log").write_text("late " + secret)
        assert not (directory / "raw/node0000/late.log").exists()
    for path in artifacts.rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes()
    repaired = True
    assert run_collection(plan, resume=True, **kwargs) == []
    assert launches == ["launch"]
    assert not (directory / RECEIPT).exists() and not live.exists()
    retained = directory / "raw/node0000"
    assert (retained / "benchmark.json").read_bytes() == native
    assert (directory / "logs/slurm-runtime/runtime-error.log").read_text() == "diagnosis <redacted>"
    assert not (directory / "logs/slurm-runtime/run.sh").exists()
    assert json.loads((retained / "resolved-config.json").read_text()) == {"private_cache": "<redacted>"}
    if failure == "teardown":
        assert (retained / "late.log").read_text() == "late <redacted>"


@pytest.mark.parametrize("teardown_fails", [False, True])
def test_collection_reclaims_private_slurm_receipt_after_verified_teardown(tmp_path, monkeypatch, teardown_fails):
    from collector.fpm_forward.private_inputs import RECEIPT, SlurmDelivery

    cell = _cell()
    plan = _plan(cell)
    plan.options.executor = "slurm"
    plan.options.slurm_cpus_per_task = 8
    plan.options.slurm_cpu_bind = "cores"
    artifacts = tmp_path / "artifacts"
    directory = artifacts / plan.sha256[:16] / "smoke/cells" / cell.cell_id
    directory.mkdir(parents=True)
    (directory / "k8s_deploy.yaml").write_text("synthetic owned Slurm identity")
    monkeypatch.setenv("AISIMULATE_PRIVATE_DELIVERY_ROOT", str(tmp_path / "shared-private-delivery"))
    abandoned = SlurmDelivery(artifacts, directory)
    private_path = Path(abandoned.name)
    (private_path / "run.sh").write_text("synthetic private delivery")
    events = []

    def cleanup():
        events.append("teardown")
        assert private_path.exists() == (len(events) == 1 or teardown_fails)
        if teardown_fails:
            raise RuntimeError("owned Slurm step remains")

    def render(*args, **kwargs):
        events.append("render")
        assert not private_path.exists()
        raise RuntimeError("synthetic stop after verified reclaim")

    monkeypatch.setattr(fpm_runner, "_cell_runner", lambda *args: SimpleNamespace(cleanup=cleanup))
    monkeypatch.setattr(fpm_runner, "_render_cell", render)
    errors = run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(tmp_path / "checkpoint"),
        artifact_root=str(artifacts),
        resume=False,
        retry_failed=False,
        smoke=True,
    )
    assert errors
    assert private_path.exists() == teardown_fails
    assert (directory / RECEIPT).exists() == teardown_fails
    assert events == (["teardown"] if teardown_fails else ["teardown", "teardown", "render"])


def test_config_redaction_keeps_numeric_measurements_and_backend_markers(tmp_path):
    from collector.fpm_forward.private_inputs import redact_diagnostics

    raw = tmp_path / "raw"
    raw.mkdir()
    measured = raw / "benchmark.json"
    measured.write_text(json.dumps({"latency_ms": 0.044, "batch_size": 4}))
    before = measured.read_bytes()
    config = raw / "resolved-config.json"
    config.write_text(
        json.dumps(
            {
                "config": {
                    "engine_args": {"kernel_config": {"moe_backend": "triton"}},
                    "environment": {"OMP_NUM_THREADS": "4", "PRIVATE_INPUT": "triton"},
                    "max_model_len": 4096,
                }
            }
        )
    )
    cell = SimpleNamespace(
        backend_policy=SimpleNamespace(expected_markers={"config.engine_args.kernel_config.moe_backend": "triton"})
    )
    binary = raw / "bad-config.log"
    binary.write_bytes(b"\xfftriton")
    redact_diagnostics(tmp_path, ("4", "triton"), cell=cell)
    assert not binary.exists()
    assert measured.read_bytes() == before
    saved = json.loads(config.read_text())["config"]
    assert saved["max_model_len"] == 4096
    assert saved["environment"]["OMP_NUM_THREADS"] == "<redacted>"
    assert saved["environment"]["PRIVATE_INPUT"] == "<redacted>"
    assert saved["engine_args"]["kernel_config"]["moe_backend"] == "triton"


@pytest.mark.parametrize("flag, digit", [("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "0")])
@pytest.mark.parametrize("historical_control", [False, True])
def test_offline_flags_preserve_configuration_and_repeat_redaction(
    tmp_path, monkeypatch, flag, digit, historical_control
):
    from collector.fpm_forward.config import archive_generator_overrides
    from collector.fpm_forward.database import _validate_backend_markers
    from collector.fpm_forward.private_inputs import private_values, redact_diagnostics, sanitize_recovered_diagnostics

    name = "DYN_BENCH_PREFILL_CONTENT"
    inputs = {flag: digit, name: "sharegpt", "HF_TOKEN": "synthetic-secret"}
    entries = [{"name": key, "value": value} for key, value in inputs.items()]
    if historical_control:
        entries[1] = {"name": name, "value_from_env": name, "value_sha256": hashlib.sha256(b"sharegpt").hexdigest()}
    archived = archive_generator_overrides({"K8sConfig": {"extra_env": entries}})
    marker = "config.engine_args.attention_config.indexer_kv_dtype"
    cell = SimpleNamespace(backend_policy=SimpleNamespace(expected_markers={marker: "fp8"}))
    original = {
        "config": {
            "engine_args": {"attention_config": {"indexer_kv_dtype": "fp8"}},
            "env": [{"name": flag, "value": digit}, {"name": "OTHER", "value": digit}],
            "environment": inputs,
            "rank10": "max_model_len=1024",
        }
    }
    trace = (
        f"max_model_len=1024 rank=10; export {flag}='{digit}'\n"
        + json.dumps({"name": flag, "value": digit})
        + "\n"
        + json.dumps({"value": digit, "name": flag})
        + "\n"
        + json.dumps({"name": "OTHER", "value": digit})
        + "\nsharegpt synthetic-secret"
    )
    initial, retry = tmp_path / "initial", tmp_path / "retry"
    native = b'{"latency_ms": 0.01, "rank": 10}\n'
    for target in (initial, retry):
        raw = target / "raw" / "worker"
        raw.mkdir(parents=True)
        (raw / "resolved-config.json").write_text(json.dumps(original))
        (raw / "benchmark.json").write_bytes(native)
        (raw / "worker.log").write_text(trace)
    for key, value in inputs.items():
        monkeypatch.setenv(key, value)
    redact_diagnostics(initial, private_values(archived), cell=cell)
    for key in inputs:
        monkeypatch.delenv(key)
    sanitize_recovered_diagnostics(retry, archived, environment=inputs, cell=cell)
    initial_raw, retry_raw = (target / "raw" / "worker" for target in (initial, retry))
    for filename in ("resolved-config.json", "worker.log", "benchmark.json"):
        assert (initial_raw / filename).read_bytes() == (retry_raw / filename).read_bytes()
    assert (retry_raw / "benchmark.json").read_bytes() == native
    _validate_backend_markers(cell, retry)
    retained = json.loads((retry_raw / "resolved-config.json").read_text())["config"]
    assert retained["rank10"] == "max_model_len=1024"
    assert retained["env"] == [{"name": flag, "value": "<redacted>"}, {"name": "OTHER", "value": digit}]
    assert retained["environment"] == {
        flag: "<redacted>",
        name: "<redacted>" if historical_control else "sharegpt",
        "HF_TOKEN": "<redacted>",
    }
    logs = (retry_raw / "worker.log").read_text().splitlines()
    assert logs[0] == f"max_model_len=1024 rank=10; export {flag}='<redacted>'"
    assert json.loads(logs[1]) == json.loads(logs[2]) == {"name": flag, "value": "<redacted>"}
    assert json.loads(logs[3]) == {"name": "OTHER", "value": digit}
    assert logs[4] == ("<redacted> <redacted>" if historical_control else "sharegpt <redacted>")


@pytest.mark.parametrize("marker_value", ["fp8", "unexpected"])
def test_private_secret_matching_offline_digit_is_still_redacted(tmp_path, marker_value):
    from collector.fpm_forward.database import _validate_backend_markers
    from collector.fpm_forward.private_inputs import private_values, redact, redact_diagnostics

    entries = [{"name": "HF_HUB_OFFLINE", "value": "1"}, {"name": "HF_TOKEN", "value": "1"}]
    values = private_values({"K8sConfig": {"extra_env": entries}})
    assert redact("unlabeled secret 1", values) == "unlabeled secret <redacted>"
    cell = SimpleNamespace(
        backend_policy=SimpleNamespace(expected_markers={"config.dtype": "fp8"}, policy_id="synthetic")
    )
    path = tmp_path / "raw" / "resolved-config.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"config": {"dtype": marker_value}, "private-key-1": "other private diagnostic"}))
    redact_diagnostics(tmp_path, values, cell=cell)
    if marker_value == "fp8":
        assert json.loads(path.read_text()) == {"config": {"dtype": "fp8"}}
        _validate_backend_markers(cell, tmp_path)
    else:
        assert json.loads(path.read_text()) == {}
        with pytest.raises(ValueError, match="backend marker mismatch"):
            _validate_backend_markers(cell, tmp_path)


def test_private_fp8_value_preserves_the_declared_kimi_indexer_marker(tmp_path):
    from collector.fpm_forward.config import archive_generator_overrides
    from collector.fpm_forward.database import _validate_backend_markers
    from collector.fpm_forward.private_inputs import sanitize_recovered_diagnostics

    override = {"name": "PRIVATE_INPUT", "value": "fp8"}
    archived = archive_generator_overrides({"K8sConfig": {"extra_env": [override]}})
    assert archived["K8sConfig"]["extra_env"][0]["value_from_env"] == "PRIVATE_INPUT"
    marker = "config.engine_args.attention_config.indexer_kv_dtype"
    cell = SimpleNamespace(backend_policy=SimpleNamespace(expected_markers={marker: "fp8"}))
    path = tmp_path / "raw" / "worker" / "resolved-config.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "config": {
                    "engine_args": {"attention_config": {"indexer_kv_dtype": "fp8"}},
                    "environment": {"PRIVATE_INPUT": "fp8"},
                }
            }
        )
    )
    sanitize_recovered_diagnostics(tmp_path, archived, cell=cell, environment={"PRIVATE_INPUT": "fp8"})
    _validate_backend_markers(cell, tmp_path)
    assert json.loads(path.read_text())["config"]["environment"]["PRIVATE_INPUT"] == "<redacted>"


def test_worker_repr_error_redacts_both_quote_characters(tmp_path, monkeypatch):
    from collector.fpm_forward.private_inputs import redact

    token = "synthetic-'both\"-quotes\\secret"
    resource = _runner(tmp_path)
    resource._private_values = (token,)
    resource._kubectl = lambda *a, **kw: subprocess.CompletedProcess([], 1, "", "worker stderr " + token)
    resource._run_pod = lambda pod, timeout: resource._exec_checked(pod, ["worker"], timeout=timeout)
    with pytest.raises(RuntimeError) as error:
        resource.execute(["pod-0"])
    diagnostics = str(error.value) + (tmp_path / "logs/pod-0.run.stderr.log").read_text()
    for encoded in (token, repr(token)[1:-1], json.dumps(token)[1:-1]):
        assert encoded not in diagnostics
    assert "<redacted>" in diagnostics
    assert redact(token, (token,)) == "<redacted>"


@pytest.mark.parametrize("configured", [False, True])
def test_slurm_private_delivery_requires_explicit_shared_root(tmp_path, monkeypatch, configured):
    from collector.fpm_forward.private_inputs import RECEIPT, SlurmDelivery

    campaign = tmp_path / "campaign"
    cell = campaign / "cell"
    cell.mkdir(parents=True)
    root = tmp_path / "shared"
    monkeypatch.delenv("AISIMULATE_PRIVATE_DELIVERY_ROOT", raising=False)
    if not configured:
        with pytest.raises(ValueError, match="requires AISIMULATE_PRIVATE_DELIVERY_ROOT"):
            SlurmDelivery(campaign, cell)
        assert not (cell / RECEIPT).exists()
        return
    monkeypatch.setenv("AISIMULATE_PRIVATE_DELIVERY_ROOT", str(root))
    delivery = SlurmDelivery(campaign, cell)
    assert Path(delivery.name).parent == root
    assert root.stat().st_mode & 0o777 == 0o700
    delivery.cleanup()
    assert not Path(delivery.name).exists()


def test_render_cell_rejects_private_environment_that_run_script_would_overwrite(tmp_path):
    # Private extra_env reaches the engine through the worker process environment,
    # before run.sh exports the hardware facts; a fact export would silently win.
    cell = _cell()
    plan = _plan(cell)
    plan.system = "gb200"
    overrides = {
        "K8sConfig": {"k8s_image": "synthetic:image", "extra_env": [{"name": "NCCL_NVLS_ENABLE", "value": "0"}]}
    }
    shadowed = tmp_path / "shadowed"
    shadowed.mkdir()
    with pytest.raises(ValueError, match="extra_env cannot override NCCL_NVLS_ENABLE"):
        _render_cell(plan, cell, shadowed, overrides, worker_environment={})

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    worker_environment = {}
    overrides["K8sConfig"]["extra_env"] = [{"name": "NCCL_DEBUG", "value": "INFO"}]
    _render_cell(plan, cell, allowed, overrides, worker_environment=worker_environment)
    assert worker_environment["NCCL_DEBUG"] == "INFO"


def test_shadowed_worker_environment_ignores_exports_that_keep_the_inherited_value():
    script = 'export NCCL_P2P_LEVEL=NVL\nexport DYN_FPM_WORKER_ID="${DYN_FPM_WORKER_ID:-fpm}"\n'
    fpm_runner._reject_shadowed_worker_environment(script, {"DYN_FPM_WORKER_ID", "HF_TOKEN"})
    with pytest.raises(ValueError, match="NCCL_P2P_LEVEL"):
        fpm_runner._reject_shadowed_worker_environment(script, {"NCCL_P2P_LEVEL"})


@pytest.mark.parametrize(
    ("name", "pod_value", "private_value"),
    [("DYN_FPM_WORKER_ID", "pod-id", "private-id"), ("HF_HOME", "/cache/$tenant", "/private-cache")],
)
def test_render_cell_rejects_pod_environment_that_shadows_private_input(tmp_path, name, pod_value, private_value):
    overrides = {
        "K8sConfig": {
            "k8s_image": "synthetic:image",
            "worker_extra_pod_spec": {"mainContainer": {"env": [{"name": name, "value": pod_value}]}},
            "extra_env": [{"name": name, "value": private_value}],
        }
    }
    with pytest.raises(ValueError, match=f"extra_env cannot override {name}"):
        _render_cell(_plan(_cell()), _cell(), tmp_path, overrides, worker_environment={})


@pytest.mark.parametrize(
    ("script", "preserved"),
    [
        ('export PRIVATE="${PRIVATE:-default}"', True),
        ('export PRIVATE=pod\nexport PRIVATE="${PRIVATE:-default}"', False),
        ('saved="${PRIVATE}"\nexport PRIVATE=pod\nexport PRIVATE="${saved}"', True),
        ('export PRIVATE=pod\nsaved="${PRIVATE}"\nexport PRIVATE="${saved}"', False),
        ('saved="${PRIVATE}"\nsaved=pod\nexport PRIVATE="${saved}"', False),
        ("export PRIVATE='/cache/$tenant'", False),
        (r'export PRIVATE="\$PRIVATE"', False),
        ('export PRIVATE="${OTHER:-default}"', False),
        ('export PRIVATE="${PRIVATE}-suffix"', False),
        ('export PRIVATE="${PRIVATE:-default}-${OTHER:-suffix}"', False),
    ],
)
def test_worker_environment_validation_matches_shell_assignment_order(script, preserved):
    observed = subprocess.run(
        ["bash", "-c", script + '\nprintf %s "$PRIVATE"'],
        env={"PRIVATE": "private-value"},
        text=True,
        capture_output=True,
        check=True,
    )
    assert (observed.stdout == "private-value") is preserved
    if preserved:
        fpm_runner._reject_shadowed_worker_environment(script, {"PRIVATE"})
    else:
        with pytest.raises(ValueError, match="extra_env cannot override PRIVATE"):
            fpm_runner._reject_shadowed_worker_environment(script, {"PRIVATE"})


@pytest.mark.parametrize("delivered", ["private-value", ""])
@pytest.mark.parametrize(
    "script",
    [
        'export PRIVATE="${PRIVATE:-default}"',
        'export PRIVATE="${PRIVATE}"',
        'export PRIVATE="$PRIVATE"',
        'saved="${PRIVATE}"\nexport PRIVATE="${saved:-default}"',
        'saved="${PRIVATE:-default}"\nexport PRIVATE="${saved}"',
    ],
)
def test_worker_environment_validation_treats_empty_values_as_bash_does(script, delivered):
    # Bash applies a ``:-`` default to an empty value as well as an unset one.
    observed = subprocess.run(
        ["bash", "-c", script + '\nprintf %s "$PRIVATE"'],
        env={"PRIVATE": delivered},
        text=True,
        capture_output=True,
        check=True,
    )
    empty = {"PRIVATE"} if delivered == "" else set()
    if observed.stdout == delivered:
        fpm_runner._reject_shadowed_worker_environment(script, {"PRIVATE"}, empty)
    else:
        with pytest.raises(ValueError, match="extra_env cannot override PRIVATE"):
            fpm_runner._reject_shadowed_worker_environment(script, {"PRIVATE"}, empty)


@pytest.mark.parametrize("value", ["", "private-id"])
def test_render_cell_rejects_an_empty_private_value_that_run_script_defaults(tmp_path, value):
    # run.sh exports DYN_FPM_WORKER_ID="${DYN_FPM_WORKER_ID:-...}", which replaces an empty value.
    overrides = {
        "K8sConfig": {"k8s_image": "synthetic:image", "extra_env": [{"name": "DYN_FPM_WORKER_ID", "value": value}]}
    }
    worker_environment = {}
    if value:
        _render_cell(_plan(_cell()), _cell(), tmp_path, overrides, worker_environment=worker_environment)
        assert worker_environment["DYN_FPM_WORKER_ID"] == value
    else:
        with pytest.raises(ValueError, match="extra_env cannot override DYN_FPM_WORKER_ID"):
            _render_cell(_plan(_cell()), _cell(), tmp_path, overrides, worker_environment=worker_environment)


@pytest.mark.parametrize("override_gpus", [8, 4])
@pytest.mark.parametrize("sdk_override", [False, True])
def test_profile_free_render_keeps_operation_hardware_lookup(
    tmp_path, monkeypatch, override_gpus, sdk_override, hardware_profile
):
    import yaml

    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    cell = _cell(dp=8)
    plan = _plan(cell, model_path=hardware_profile["model"])
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: pytest.fail("opened operation dataset"))
    hardware = yaml.safe_load((PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml").read_text())
    hardware["node"]["num_gpus_per_node"] = override_gpus
    override = tmp_path / "hardware"
    override.mkdir()
    (override / "b200_sxm.yaml").write_text(yaml.safe_dump(hardware))
    if sdk_override:
        perf_database.set_systems_paths([str(override)])
    before = plan.to_dict()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(override))
    rendered = tmp_path / "rendered"
    rendered.mkdir()
    _render_cell(plan, cell, rendered, {})
    nodes = 8 // override_gpus if sdk_override else 1
    assert fpm_runner._expected_nodes(rendered / "k8s_deploy.yaml") == nodes
    assert f"export FPM_NODE_COUNT={nodes}" in (rendered / "fpm_env.sh").read_text()
    assert plan.to_dict() == before


@pytest.mark.parametrize("system", ["h20", "b200_sxm"])
@pytest.mark.parametrize("sdk_override", [False, True])
def test_profile_free_render_missing_hardware_uses_packaged_or_historical_defaults(
    tmp_path, monkeypatch, system, sdk_override
):
    from collector.fpm_forward import cli as collector_cli
    from collector.fpm_forward import entry
    from collector.model_cases import build_collection_case_plan

    from aisim_core.sdk import perf_database

    operations = tmp_path / "operation-tables-only"
    operations.mkdir()
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(operations)] if sdk_override else None)
    # Profile-free model admission may consult operation metadata. Keep that
    # planning step local; the render below must never initialize that dataset.
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: str(operations))
    # Profile-free rendering historically ignores this environment override,
    # including when neither the SDK nor the package contains the selected SKU.
    (operations / "h20.yaml").write_text("{}")
    if sdk_override:
        (operations / "h20.yaml").unlink()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(operations))
    args = collector_cli._parser().parse_args(
        [
            "--backend",
            "vllm",
            "--model-path",
            "Qwen/Qwen3-0.6B",
            "--gpu",
            system,
            "--sm",
            "90" if system == "h20" else "100",
            "--fpm-backend-version",
            "0.27.0",
            "--fpm-max-gpus",
            "1",
        ]
    )
    cases = build_collection_case_plan(
        backend=args.backend,
        model_path=args.model_path,
        model_architecture=args.model_architecture,
        gpu_type=args.gpu,
        sm_version=args.sm,
        model_cases_path=args.model_cases,
    )
    plan, overrides = entry.resolve_run_inputs(args, cases)
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: pytest.fail("opened operation dataset"))
    rendered = tmp_path / "rendered"
    rendered.mkdir()
    _render_cell(plan, plan.cells[0], rendered, overrides)
    assert fpm_runner._expected_nodes(rendered / "k8s_deploy.yaml") == 1
    assert "export FPM_NODE_COUNT=1" in (rendered / "fpm_env.sh").read_text()


def test_profile_free_render_reads_edited_hardware_afresh(tmp_path, monkeypatch, hardware_profile):
    from aisim_core.sdk import perf_database

    cell = _cell(dp=8)
    plan = _plan(cell, model_path=hardware_profile["model"])
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(tmp_path)])
    hardware = tmp_path / "b200_sxm.yaml"
    for gpus_per_node, nodes in ((8, 1), (4, 2)):
        hardware.write_text(f"gpu: {{mem_capacity: 193273528320}}\nnode: {{num_gpus_per_node: {gpus_per_node}}}\n")
        # Populate the prediction cache as well; it must not freeze render inputs.
        perf_database.load_system_spec(plan.system, [str(tmp_path)])
        rendered = tmp_path / str(nodes)
        rendered.mkdir()
        _render_cell(plan, cell, rendered, {})
        assert fpm_runner._expected_nodes(rendered / "k8s_deploy.yaml") == nodes
        assert f"export FPM_NODE_COUNT={nodes}" in (rendered / "fpm_env.sh").read_text()


@pytest.mark.parametrize(
    "contents,error",
    [
        ("{}", "gpu.mem_capacity"),
        ("null", "invalid hardware specification"),
        ("gpu: {mem_capacity: 0}", "gpu.mem_capacity"),
        ("gpu: {mem_capacity: 1000}\nnode: {num_gpus_per_node: 0}", "num_gpus_per_node"),
        ("gpu: {mem_capacity: 1000, mem_capacity: 2000}", "duplicate YAML key.*mem_capacity"),
        (
            "gpu: {mem_capacity: 1000}\nnode: {num_gpus_per_node: 8, num_gpus_per_node: 4}",
            "duplicate YAML key.*num_gpus_per_node",
        ),
    ],
)
def test_profile_free_render_rejects_selected_invalid_hardware(
    tmp_path, monkeypatch, contents, error, hardware_profile
):
    from aisim_core.sdk import perf_database

    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(tmp_path)])
    (tmp_path / "b200_sxm.yaml").write_text(contents)
    rendered = tmp_path / "rendered"
    rendered.mkdir()
    with pytest.raises(ValueError, match=error):
        _render_cell(_plan(_cell(), model_path=hardware_profile["model"]), _cell(), rendered, {})
    assert not (rendered / "k8s_deploy.yaml").exists()
