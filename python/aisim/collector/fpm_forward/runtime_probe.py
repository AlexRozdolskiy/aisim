# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch runtime observations before simulation cache geometry is known."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import re
import shutil
import uuid
import zipfile
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aisim.fpm_advisory import prefill_graph_advisory
from aisim.fpm_contract import FPM_K8S_PLACEMENT_FIELDS, validate_fpm_k8s_placement

from . import runner
from .capabilities import bfloat16_kv_cache, checkpoint_fmha_quant_mode, has_checkpoint_fmha
from .config import (
    FPM_WARMUP_ITERATIONS,
    FPMCollectionOptions,
    archive_generator_overrides,
    collection_phases,
    resolve_archived_generator_overrides,
    semantic_generator_overrides,
)
from .entry import _load_generator_overrides
from .model_capability import ResolvedModelConfig, load_model_config, validate_kimi_k31_checkpoint_compute
from .planner import FPMCell, _backend_policies, _canonical_hash
from .private_inputs import (
    RECEIPT,
    private_delivery_path,
    private_temporary_directory,
    private_values,
    reclaim_delivery,
    redact,
    redact_diagnostics,
)
from .private_inputs import probe_delivery_directory as new_delivery_directory
from .private_inputs import publish_private_diagnostics as _publish_probe_diagnostics
from .runtime_instrumentation import contained_file, read_json, validate_sha256
from .topology import enumerate_fpm_topologies, topology_strategy
from .types import ParallelTopology

INDEX_SCHEMA = "aisimulate-runtime-observations/v1"
LAUNCH_SCHEMA = "aisimulate-runtime-probe-launch/v1"
CONTEXT_FILENAME = "runtime-probe-context.json"
BUNDLE_FILENAME = "runtime-instrumentation.zip"
PHASES = ("prefill", "decode")
# Dynamo b83b1d9304ebfc624709ac46db32b1b6f1ff1615, backend_args.py:
# _validate_benchmark_sampling requires two endpoints on each uniform axis.
DEFAULT_SAMPLING = {"max_new_token_samples": 2, "max_kv_read_token_samples": 2, "max_batch_size_samples": 2}


@dataclass(frozen=True, slots=True)
class _RuntimeModel:
    architecture: str
    aic_database_version: str
    model_config: ResolvedModelConfig


@dataclass(frozen=True, slots=True)
class RuntimeProbePlan:
    """The renderer's launch inputs, with no performance or resource profile."""

    configuration: str
    _launch_json: str
    options: FPMCollectionOptions
    capability: _RuntimeModel
    cells: tuple[FPMCell, ...]
    runtime_instrumentation: Any
    sha256: str
    _environment: list[dict[str, str]] | None = field(default=None, repr=False, compare=False)

    @property
    def launch(self) -> dict[str, Any]:
        return json.loads(self._launch_json)

    @property
    def model_path(self) -> str:
        return self.launch["identity"]["model"]

    @property
    def system(self) -> str:
        return self.launch["identity"]["gpu"]

    @property
    def system_spec(self) -> dict[str, Any]:
        from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
        from aisim_core.sdk.perf_database import load_system_spec

        # Explicit campaign hardware is frozen in the launch identity. Guided
        # campaigns without a binding retain the packaged, offline default.
        if "system_spec" in self.launch:
            return self.launch["system_spec"]
        return json.loads(json.dumps(load_system_spec(self.system, systems_paths=[str(PACKAGED_SYSTEMS_DIR)])))

    @property
    def backend(self) -> str:
        return self.launch["identity"]["framework"]

    @property
    def fpm_profile(self) -> None:
        return None

    @property
    def runtime_backend_version(self) -> str:
        return self.runtime_instrumentation.manifest["runtime"]["version"]

    @property
    def runtime_launch(self) -> dict[str, Any]:
        return self.launch

    @property
    def probe_sampling(self) -> dict[str, int]:
        return dict(DEFAULT_SAMPLING)


def _required_mapping(payload: dict[str, Any], field: str) -> dict[str, Any]:
    value = payload.get(field)
    if not isinstance(value, dict):
        raise ValueError(f"runtime probe requires {field} launch facts")
    return value


def normalize_probe_launch(value: dict[str, Any], *, allow_pending_version: bool = False) -> dict[str, Any]:
    """Freeze explicit stage-2 launch facts and documented sampling defaults."""

    launch = json.loads(json.dumps(value, allow_nan=False))
    collection_phases(launch.get("worker_type"))
    identity = _required_mapping(launch, "identity")
    for name in ("model", "model_revision", "model_kind", "framework", "framework_version", "gpu", "interconnect"):
        item = identity.get(name)
        if name == "framework_version" and item is None and allow_pending_version:
            continue
        if not isinstance(item, str) or not item.strip() or item != item.strip() or any(ord(c) < 32 for c in item):
            raise ValueError(f"runtime probe requires identity.{name}")
    if identity["framework"] != "vllm" or identity["model_kind"] not in {"dense", "moe"}:
        raise ValueError("runtime probe requires framework=vllm and explicit model_kind=dense|moe")
    if "system_spec" in launch:
        from aisim.generator.naive import _get_system_config

        spec = _required_mapping(launch, "system_spec")
        # Match collection's effective node size, including capacity-only YAML.
        per_node = _get_system_config(identity["gpu"], system_spec=spec)["gpus_per_node"]
        spec.setdefault("node", {})["num_gpus_per_node"] = per_node
    if identity["model_revision"].lower() in {"main", "master", "latest", "head"}:
        raise ValueError("runtime probe requires a pinned model revision")
    runtime_version = identity.get("runtime_framework_version")
    if runtime_version is not None and (
        not isinstance(runtime_version, str)
        or not runtime_version.strip()
        or runtime_version != runtime_version.strip()
    ):
        raise ValueError("runtime probe requires a nonempty identity.runtime_framework_version when provided")
    topology = _required_mapping(launch, "topology")
    for name in ("tp", "pp", "dp", "moe_tp", "moe_ep", "cp"):
        if type(topology.get(name)) is not int or topology[name] < 1:
            raise ValueError(f"runtime probe requires positive topology.{name}")
    if topology["pp"] != 1 or topology["cp"] != 1:
        raise ValueError("runtime observation currently supports PP1 and CP1")
    precision = _required_mapping(launch, "precision")
    for name in ("gemm_quant_mode", "moe_quant_mode", "fmha_quant_mode", "kvcache_quant_mode", "comm_quant_mode"):
        if not isinstance(precision.get(name), str) or not precision[name] or precision[name] == "auto":
            raise ValueError(f"runtime probe requires explicit precision.{name}")
    if precision["comm_quant_mode"] != "half":
        raise ValueError("runtime probe requires the collector comm_quant_mode=half identity")
    for name in ("moe_backend", "attention_backend"):
        precision.setdefault(name, "auto")
        if not isinstance(precision[name], str) or not precision[name]:
            raise ValueError(f"precision.{name} must be a nonempty string")
    for name in ("enable_wideep", "enable_eplb"):
        precision.setdefault(name, False)
        if type(precision[name]) is not bool:
            raise ValueError(f"precision.{name} must be boolean")
    collection = _required_mapping(launch, "collection")
    for name in ("max_model_len", "max_num_batched_tokens", "max_num_seqs"):
        if type(collection.get(name)) is not int or collection[name] < 1:
            raise ValueError(f"runtime probe requires positive collection.{name}")
    fraction = collection.get("gpu_memory_utilization")
    if type(fraction) not in {int, float} or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("runtime probe requires collection.gpu_memory_utilization in (0, 1]")
    policy = collection.get("prefill_cudagraph_policy")
    if policy not in {"runtime", "explicit"}:
        raise ValueError("runtime probe requires collection.prefill_cudagraph_policy=runtime|explicit")
    if collection.get("max_prefill_cudagraph_size") is None:
        collection["max_prefill_cudagraph_size"] = None if policy == "runtime" else 2048
    collection.setdefault("async_scheduling", False)
    if collection["async_scheduling"] is not False:
        raise ValueError("the native prefill observation protocol requires async_scheduling=false in both phases")
    collection.setdefault("enforce_eager", False)
    if type(collection["enforce_eager"]) is not bool:
        raise ValueError("collection.enforce_eager must be boolean")
    collection.setdefault("warmup_iterations", FPM_WARMUP_ITERATIONS)
    if type(collection["warmup_iterations"]) is not int or collection["warmup_iterations"] < 0:
        raise ValueError("collection.warmup_iterations must be a nonnegative integer")
    config = _required_mapping(launch, "model_config")
    if not isinstance(config.get("path"), str) or not config["path"]:
        raise ValueError("runtime probe requires model_config.path and model_config.sha256")
    validate_sha256(config.get("sha256"), "model configuration")
    sources = config.get("source_files", {})
    if not isinstance(sources, dict) or sources.keys() - {"hf_quant_config.json"}:
        raise ValueError("model_config.source_files supports the adjacent hf_quant_config.json only")
    for name, digest in sources.items():
        validate_sha256(digest, f"model configuration source {name}")
    deployment = _required_mapping(launch, "deployment")
    # This declaration is retained in the onboarding/deployment input archive;
    # it must not become a probe compatibility pin or alter resume identity.
    deployment.pop("dynamo_version", None)
    deployment.setdefault("executor", "kubernetes")
    deployment.setdefault("container_mount", [])
    if deployment["executor"] not in {"kubernetes", "slurm"}:
        raise ValueError("runtime probe executor must be kubernetes or slurm")
    image = deployment.get("image")
    if not isinstance(image, str) or not image or any(c.isspace() or ord(c) < 32 for c in image):
        raise ValueError("runtime probe requires deployment.image for the pinned runtime")
    mounts = deployment["container_mount"]
    if not isinstance(mounts, list) or any(
        not isinstance(m, str) or not m or any(ord(c) < 32 or c == "," for c in m) for m in mounts
    ):
        raise ValueError("deployment.container_mount must contain valid Slurm mount strings")
    if deployment["executor"] == "slurm":
        kubernetes_fields = (
            "namespace",
            "model_cache",
            "image_pull_secret",
            *FPM_K8S_PLACEMENT_FIELDS,
        )
        incompatible = [key for key in kubernetes_fields if deployment.get(key) is not None]
        if incompatible:
            raise ValueError(f"Slurm runtime probes reject Kubernetes fields: {', '.join(incompatible)}")
    else:
        validate_fpm_k8s_placement(deployment, executor=deployment["executor"])
    if deployment["executor"] != "slurm" and mounts:
        raise ValueError("container_mount requires the Slurm executor")
    cpus, binding = deployment.get("cpus_per_task"), deployment.get("cpu_bind")
    if cpus is not None or binding is not None:
        if deployment["executor"] != "slurm":
            raise ValueError("CPU deployment options require the Slurm executor")
        if type(cpus) is not int or cpus < 1 or binding not in {"cores", "none"}:
            raise ValueError("Slurm CPU policy requires positive cpus_per_task and cpu_bind cores or none")
    if deployment.get("extra_env") is not None:
        # Keep the public KDA layout input readable by offline validation.
        original = deployment["extra_env"]
        archived = archive_generator_overrides({"K8sConfig": {"extra_env": original}})["K8sConfig"]["extra_env"]
        by_name = {item["name"]: item for item in original}
        deployment["extra_env"] = [
            by_name.get(item["name"], item) if item["name"] == "VLLM_SSM_CONV_STATE_LAYOUT" else item
            for item in archived
            if item["name"] in by_name
        ]
    return launch


def _model_config_bytes(config: dict[str, Any]) -> dict[str, bytes]:
    """Bind the raw config and every adjacent file consumed by the local loader."""

    path = Path(config["path"]).expanduser().absolute()
    sources = config.get("source_files", {})
    adjacent = path.parent / "hf_quant_config.json"
    if (adjacent.exists() or adjacent.is_symlink()) and adjacent.name not in sources:
        raise ValueError("adjacent hf_quant_config.json must be recorded in model_config.source_files")
    contents = {"model-config.json": path.read_bytes()}
    if hashlib.sha256(contents["model-config.json"]).hexdigest() != config["sha256"]:
        raise ValueError("runtime probe model config does not match its recorded SHA-256")
    for name, digest in sources.items():
        # HF snapshots use adjacent symlinks into a shared blob directory. The
        # logical name is constrained above; its loaded bytes remain hash-bound.
        source = path.parent / name
        if not source.is_file():
            raise ValueError(f"model configuration source is not a regular file: {name}")
        contents[name] = source.read_bytes()
        if hashlib.sha256(contents[name]).hexdigest() != digest:
            raise ValueError(f"model configuration source {name} does not match its recorded SHA-256")
    return contents


def probe_generator_overrides(launch: dict[str, Any], *, resolve_environment: bool = False) -> dict[str, Any]:
    """Translate the existing deployment options through their shared parser."""

    deployment = launch["deployment"]
    # Some callers translate launch facts directly without normalizing them first.
    validate_fpm_k8s_placement(deployment, executor=deployment.get("executor", "kubernetes"))
    image = deployment["image"]
    args = argparse.Namespace(
        generator_config=None,
        generator_set=[
            f"K8sConfig.k8s_image={json.dumps(image)}",
            *(
                f"K8sConfig.fpm_{name}={json.dumps(deployment[name])}"
                for name in FPM_K8S_PLACEMENT_FIELDS
                if deployment.get(name) is not None
            ),
        ],
        generator_dynamo_version=deployment.get("dynamo_version"),
        generated_config_version=None,
        namespace=deployment.get("namespace"),
        transport=deployment.get("transport"),
        image_pull_secret=deployment.get("image_pull_secret"),
        model_cache=deployment.get("model_cache"),
    )
    overrides = _load_generator_overrides(args)
    overrides.setdefault("K8sConfig", {})["extra_env"] = copy.deepcopy(deployment.get("extra_env") or [])
    return resolve_archived_generator_overrides(overrides) if resolve_environment else overrides


def build_runtime_probe_plan(configuration: str, facts: dict[str, Any], bundle: Any) -> RuntimeProbePlan:
    launch = normalize_probe_launch(facts)
    identity, precision, collection, deployment = (
        launch[key] for key in ("identity", "precision", "collection", "deployment")
    )
    if (
        identity.get("runtime_framework_version") is not None
        and bundle.manifest["runtime"]["version"] != identity["runtime_framework_version"]
    ):
        raise ValueError("instrumentation runtime version does not match the requested pin")
    _model_config_bytes(launch["model_config"])
    model = load_model_config(identity["model"], explicit_config_path=launch["model_config"]["path"])
    # The shared loader reads the adjacent sidecar; reject changes during loading
    # without replacing the raw primary-config hash with a merged payload hash.
    _model_config_bytes(launch["model_config"])
    config = model.effective_payload
    architecture = (config.get("architectures") or [None])[0]
    if (model.payload.get("architectures") or [])[:1] == ["KimiK31ForConditionalGeneration"]:
        architecture = "KimiK31ForConditionalGeneration"
    k31_listed = any(
        "KimiK31ForConditionalGeneration" in (candidate.get("architectures") or [])
        for candidate in (model.payload, config)
    )
    if k31_listed and any(len(candidate.get("architectures") or []) > 1 for candidate in (model.payload, config)):
        raise ValueError("Kimi K3.1 runtime probing requires single-entry architecture lists for wrapper and decoder")
    if k31_listed and (model.payload.get("architectures") or []) != ["KimiK31ForConditionalGeneration"]:
        raise ValueError("Kimi K3.1 requires the K3.1 top-level architecture identity")
    if not isinstance(architecture, str) or not architecture:
        raise ValueError("runtime probe model config requires an architecture")
    from aisim_core.sdk.models.helpers import _infer_quant_modes_from_raw_config
    from aisim_core.sdk.utils import _attach_inferred_quant_fields

    inferred = _infer_quant_modes_from_raw_config(_attach_inferred_quant_fields(config), architecture)
    # K3.1's MXFP4 checkpoint describes expert weights only. The audited
    # Mxfp4MoEMethod selects activation quantization after loading, so the
    # source-bound probe may request its precise TRTLLM MXFP8 candidate.
    # Every initialized layer is independently checked by the observer/importer;
    # this exception is permission to probe, never evidence of execution.
    from .runtime_k31 import is_audited_runtime

    k31_native = architecture == "KimiK31ForConditionalGeneration" and is_audited_runtime(bundle.manifest["runtime"])
    if architecture == "KimiK31ForConditionalGeneration" and not k31_native:
        raise ValueError("K3.1 runtime probing requires an audited instrumentation bundle")
    if k31_native:
        if launch.get("worker_type") not in {"prefill", "decode"}:
            raise ValueError("K3.1 native state probing requires an independent prefill or decode worker")
        compute_dtype = {"bfloat16": "bfloat16", "float16": "half", "half": "half"}.get(
            config.get("dtype") or config.get("torch_dtype")
        )
        if compute_dtype is None or precision["fmha_quant_mode"] != compute_dtype:
            raise ValueError(
                "K3.1 native probe requires FMHA precision matching the supported checkpoint compute dtype"
            )
        if precision["moe_quant_mode"] != "w4a8_mxfp4_mxfp8_trtllm":
            raise ValueError("K3.1 native probe requires the initialized TRTLLM MXFP4/MXFP8 candidate")
        if precision["kvcache_quant_mode"] != "fp8" or precision["attention_backend"] not in {
            "trtllm_mla",
            "flashmla",
        }:
            raise ValueError("K3.1 native probe requires explicit sparse MLA and FP8 cache")
        validate_kimi_k31_checkpoint_compute(precision["attention_backend"], config)
    for name in ("gemm_quant_mode", "moe_quant_mode"):
        actual = getattr(inferred.get(name), "name", inferred.get(name))
        if actual is None:
            actual = {"bfloat16": "bfloat16", "float16": "half", "half": "half"}.get(
                config.get("dtype") or config.get("torch_dtype")
            )
        native_activation_candidate = k31_native and name == "moe_quant_mode" and actual == "w4a16_mxfp4"
        if actual != precision[name] and not native_activation_candidate:
            raise ValueError(f"precision.{name}={precision[name]!r} does not match checkpoint-native {actual!r}")
    # Collection labels FMHA with the checkpoint-native mode of an AIC KV-cache mode other than bfloat16, and the import
    # accepts only that label, so another label is refused here, before any GPU work. Collection labels the FMHA of a
    # bfloat16 KV cache bfloat16 (checkpoint_fmha_quant_mode), so another label is refused here too. For an
    # unquantized float16 checkpoint the import also requires the label to equal the compute dtype half, so no label of
    # a bfloat16 KV cache imports, and that cache is refused here as a whole.
    if has_checkpoint_fmha(precision["kvcache_quant_mode"]):
        expected = checkpoint_fmha_quant_mode(config, architecture, precision["kvcache_quant_mode"], inferred)
        if precision["fmha_quant_mode"] != expected:
            raise ValueError(
                f"precision.fmha_quant_mode={precision['fmha_quant_mode']!r} does not match checkpoint-native "
                f"{expected!r}"
            )
    elif bfloat16_kv_cache(precision["kvcache_quant_mode"]):
        if precision["gemm_quant_mode"] == "half":
            raise ValueError(
                f"precision.kvcache_quant_mode={precision['kvcache_quant_mode']!r} cannot be imported for an "
                "unquantized float16 checkpoint: the observation import accepts no FMHA label for it (a bfloat16 KV "
                "cache takes the label bfloat16, and the label must equal the compute dtype half)"
            )
        if precision["fmha_quant_mode"] != "bfloat16":
            raise ValueError(
                f"precision.fmha_quant_mode={precision['fmha_quant_mode']!r} does not match 'bfloat16', the "
                "collection label of a bfloat16 KV cache"
            )
    topology = ParallelTopology(**launch["topology"])
    is_moe = identity["model_kind"] == "moe"
    strategy = topology_strategy(topology, is_moe=is_moe)
    preset = strategy if strategy != "single" else ("tep" if is_moe else "tp")
    options = FPMCollectionOptions(
        max_gpus=topology.total_gpus,
        gpu_counts=(topology.total_gpus,),
        parallel_presets=(preset,),
        parallel_axes=(),
        # A TDEP width admits several attention splits; the launch names exactly one.
        tp_sizes=(topology.tp,) if preset == "tdep" else None,
        dp_sizes=(topology.dp,) if preset == "tdep" else None,
        moe_backend=precision["moe_backend"],
        attention_backend=precision["attention_backend"],
        enable_wideep=str(precision["enable_wideep"]).lower(),
        enable_eplb=str(precision["enable_eplb"]).lower(),
        weight_quantizations=(precision["gemm_quant_mode"],),
        kv_cache_dtypes=(precision["kvcache_quant_mode"],),
        warmup_iterations=collection["warmup_iterations"],
        vllm_max_model_len=collection["max_model_len"],
        max_num_batched_tokens=collection["max_num_batched_tokens"],
        max_num_seqs=collection["max_num_seqs"],
        prefill_cudagraph_policy=collection["prefill_cudagraph_policy"],
        worker_type=launch.get("worker_type"),
        cudagraph_mode=collection.get("cudagraph_mode"),
        cudagraph_capture_sizes=(
            tuple(collection["cudagraph_capture_sizes"])
            if collection.get("cudagraph_capture_sizes") is not None
            else None
        ),
        max_cudagraph_capture_size=collection.get("max_cudagraph_capture_size"),
        max_prefill_cudagraph_size=collection["max_prefill_cudagraph_size"],
        gpu_memory_utilization=collection["gpu_memory_utilization"],
        enforce_eager=collection["enforce_eager"],
        executor=deployment["executor"],
        slurm_container_image=deployment["image"] if deployment["executor"] == "slurm" else "",
        slurm_container_mounts=tuple(deployment["container_mount"]),
        slurm_cpus_per_task=deployment.get("cpus_per_task"),
        slurm_cpu_bind=deployment.get("cpu_bind"),
    )
    options = options.resolve_model_execution(architecture)
    collection["enforce_eager"] = options.enforce_eager
    admitted = enumerate_fpm_topologies(backend="vllm", is_moe=is_moe, options=options, allow_pure_tp=True)
    if topology not in admitted:
        raise ValueError(f"collector does not admit exact topology {topology.to_dict()}")
    policy = _backend_policies(options, {}, backend="vllm", architecture=architecture)[0]
    sha256 = _canonical_hash({"launch": launch, "bundle_sha256": bundle.sha256})
    cells = tuple(
        FPMCell(
            cell_id="probe-" + _canonical_hash({"configuration": configuration, "phase": phase, "plan": sha256})[:20],
            workload_kind=phase,
            topology=topology,
            weight_quantization=precision["gemm_quant_mode"],
            kv_cache_dtype=precision["kvcache_quant_mode"],
            backend_policy=policy,
            gemm_quant_mode=precision["gemm_quant_mode"],
            moe_quant_mode=precision["moe_quant_mode"],
            fmha_quant_mode=precision["fmha_quant_mode"],
            comm_quant_mode=precision["comm_quant_mode"],
            parallel_strategy=strategy,
            fmha_resolution="runtime_probe_requested",
        )
        for phase in options.workload_kinds
    )
    return RuntimeProbePlan(
        configuration,
        json.dumps(launch, sort_keys=True),
        options,
        _RuntimeModel(architecture, identity["framework_version"], model),
        cells,
        bundle,
        sha256,
        copy.deepcopy(facts.get("deployment", {}).get("extra_env")),
    )


def validate_collection_probe_launch(
    launch,
    bundle,
    *,
    model_path,
    system,
    backend,
    backend_version,
    cells,
    options,
    profile,
    generator_overrides,
    phases=None,
    system_spec=None,
    probe_context=None,
):
    """Bind optional formal instrumentation to the actual collection inputs."""

    expected = build_runtime_probe_plan("collection", launch, bundle)
    identity = launch["identity"]
    if (model_path, system, backend, backend_version) != (
        identity["model"],
        identity["gpu"],
        identity["framework"],
        identity["framework_version"],
    ):
        raise ValueError("formal collection identity differs from the accepted runtime probe")
    if profile is None or profile.model_revision != identity["model_revision"]:
        raise ValueError("formal collection model revision differs from the accepted runtime probe")
    expected_cell = expected.cells[0]
    required = set(expected.options.workload_kinds)
    if phases is not None:
        if not phases or not set(phases) <= required:
            raise ValueError("formal collection phases differ from the accepted serving role")
        required = set(phases)
    if {cell.workload_kind for cell in cells} != required:
        raise ValueError("formal collection phases differ from the accepted serving role")
    for cell in cells:
        fields = (
            "topology",
            "gemm_quant_mode",
            "moe_quant_mode",
            "fmha_quant_mode",
            "comm_quant_mode",
            "kv_cache_dtype",
        )
        if (
            any(getattr(cell, key) != getattr(expected_cell, key) for key in fields)
            or cell.backend_policy.to_dict() != expected_cell.backend_policy.to_dict()
        ):
            raise ValueError("formal collection topology or precision differs from the accepted runtime probe")
    expected_options = expected.options
    for name in (
        "vllm_max_model_len",
        "prefill_cudagraph_policy",
        "max_prefill_cudagraph_size",
        "gpu_memory_utilization",
        "enforce_eager",
        "warmup_iterations",
        "executor",
        "slurm_container_image",
        "slurm_container_mounts",
        "slurm_cpus_per_task",
        "slurm_cpu_bind",
        "worker_type",
        "cudagraph_mode",
        "cudagraph_capture_sizes",
        "max_cudagraph_capture_size",
    ):
        if getattr(options, name) != getattr(expected_options, name):
            raise ValueError(f"formal collection {name} differs from the accepted runtime probe")
    deployment = profile.select(
        model=model_path,
        system=system,
        backend=backend,
        backend_version=backend_version,
        tp_size=expected_cell.topology.tp,
        pp_size=expected_cell.topology.pp,
        attention_dp_size=expected_cell.topology.dp,
        moe_tp_size=expected_cell.topology.moe_tp,
        moe_ep_size=expected_cell.topology.moe_ep,
        cp_size=expected_cell.topology.cp,
        worker_type=options.worker_type or "aggregated",
    )
    limits = {
        "decode": (
            options.max_num_batched_tokens or deployment.resources.max_num_tokens,
            options.max_decode_batch_size or options.max_num_seqs or deployment.resources.max_batch_size,
        ),
        "prefill": (
            options.prefill_sampling.max_total_prefill_tokens,
            options.prefill_sampling.max_batch_size or options.max_num_seqs or deployment.resources.max_batch_size,
        ),
    }
    required_limits = (launch["collection"]["max_num_batched_tokens"], launch["collection"]["max_num_seqs"])
    if any(limits[phase] != required_limits for phase in required):
        raise ValueError("formal phase scheduler limits differ from the accepted runtime probe")
    wanted = probe_generator_overrides(launch)
    actual = copy.deepcopy(generator_overrides)
    if options.executor == "slurm":
        wanted.get("K8sConfig", {}).pop("k8s_image", None)
        actual.get("K8sConfig", {}).pop("k8s_image", None)
    if semantic_generator_overrides(wanted) != semantic_generator_overrides(actual):
        raise ValueError("formal collection deployment settings differ from the accepted runtime probe")
    if (
        not isinstance(probe_context, dict)
        or probe_context.get("schema_version") != LAUNCH_SCHEMA
        or probe_context.get("launch") != launch
        or probe_context.get("bundle_sha256") != bundle.sha256
        or "node_layout" not in probe_context
    ):
        raise ValueError("formal collection requires the accepted runtime probe context with node layout evidence")
    if _checked_node_layout(probe_context["node_layout"]) != _node_layout(
        expected_cell.topology.total_gpus, system_spec
    ):
        raise ValueError("formal collection hardware node layout differs from the accepted runtime probe")


def prepare_collection_observations(plan, root: Path, parent_attempt_id: str):
    """Freeze one parent attempt shared by phase-specific collector attempts."""

    from .runtime_instrumentation import freeze_instrumentation, load_instrumentation

    destination = root / "runtime-observations" / parent_attempt_id / "instrumentation"
    bundle = plan.runtime_instrumentation
    if destination.exists():
        frozen = load_instrumentation(destination / "manifest.json")
        if frozen.sha256 != bundle.sha256:
            raise ValueError("formal collection frozen instrumentation hash mismatch")
        return frozen
    destination.parent.mkdir(parents=True, exist_ok=True)
    return freeze_instrumentation(bundle, destination)


def record_collection_observations(
    plan, root: Path, parent_attempt_id: str, cell, cell_attempt_id: str, cell_dir: Path, status: str
) -> Path:
    """Archive a cell's evidence before the ordinary collector can retry it."""

    index_path = root / "runtime-observations.json"
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {"schema_version": INDEX_SCHEMA, "configurations": {}}
    )
    configuration = plan.runtime_configuration
    entry = index["configurations"].setdefault(
        configuration, {"launch": plan.runtime_launch, "active_attempt_id": parent_attempt_id, "attempts": []}
    )
    if entry["launch"] != plan.runtime_launch or entry["active_attempt_id"] != parent_attempt_id:
        raise ValueError("formal collection observation attempt identity mismatch")
    if not entry["attempts"]:
        entry["attempts"].append(
            {
                "attempt_id": parent_attempt_id,
                "status": "incomplete",
                "bundle": {
                    "manifest": f"runtime-observations/{parent_attempt_id}/instrumentation/manifest.json",
                    "sha256": plan.runtime_instrumentation.sha256,
                },
                "phases": {},
                "phase_attempts": {},
            }
        )
    attempt = entry["attempts"][-1]
    if attempt["attempt_id"] != parent_attempt_id or attempt["bundle"]["sha256"] != plan.runtime_instrumentation.sha256:
        raise ValueError("formal collection frozen observation identity mismatch")

    def verify_context(path: Path) -> None:
        saved = read_json(path)
        expected = launch_context(
            plan,
            cell,
            configuration=configuration,
            attempt_id=parent_attempt_id,
            saved_context=saved,
            resource_manifest=path.parent / runner.FPM_MANIFEST_FILENAME,
        )
        expected.update(collector_attempt_id=cell_attempt_id, cell_id=cell.cell_id)
        if saved != expected:
            raise ValueError("formal collection saved runtime context does not match its attempt")

    history = attempt["phase_attempts"].setdefault(cell.workload_kind, [])
    context = cell_dir / CONTEXT_FILENAME
    if context.is_file():
        verify_context(context)
    elif status in {"passed", "validating"}:
        raise ValueError("formal collection passed attempt requires its saved runtime context")
    if status not in {"passed", "validating"}:
        for previous in history:
            if previous["collector_attempt_id"] == cell_attempt_id:
                previous["status"] = status
    for previous in reversed(history):
        if (
            previous["collector_attempt_id"] != cell_attempt_id
            or status not in {"passed", "validating"}
            or previous["status"] not in {"passed", "validating"}
            or previous.get("launch_manifest") is None
        ):
            continue
        saved_context = _verified_artifact(root, previous["launch_manifest"])
        verify_context(saved_context)
        if saved_context.read_bytes() != context.read_bytes():
            continue
        saved_artifacts = []
        for artifact in previous["artifacts"]:
            path = _verified_artifact(root, artifact)
            saved_artifacts.append({**artifact, "path": str(path.relative_to(saved_context.parent))})
        if saved_artifacts != observation_artifacts(cell_dir, cell_dir):
            continue
        phase = previous
        phase["status"] = status
        break
    else:
        snapshot = root / "runtime-observations" / parent_attempt_id / cell.workload_kind / cell_attempt_id
        # A host can die after copying files and before committing the index.
        # Preserve that unindexed directory and publish a new complete snapshot.
        if snapshot.exists():
            snapshot = snapshot.with_name(snapshot.name + "-" + uuid.uuid4().hex)
        staging = snapshot.with_name(".staging-" + uuid.uuid4().hex)
        staging.mkdir(parents=True)
        for name in ("raw", "logs"):
            if (cell_dir / name).exists():
                shutil.copytree(cell_dir / name, staging / name, symlinks=True)
        for path in cell_dir.iterdir():
            if path.is_file():
                if path.is_symlink():
                    raise ValueError("formal collection launch files cannot be symlinks")
                shutil.copy2(path, staging / path.name)
        # Validate containment before exposing the snapshot to its index.
        observation_artifacts(root, staging)
        if (staging / CONTEXT_FILENAME).exists():
            verify_context(staging / CONTEXT_FILENAME)
        staging.rename(snapshot)
        phase = {
            "status": status,
            "collector_attempt_id": cell_attempt_id,
            "cell_id": cell.cell_id,
            "artifacts": observation_artifacts(root, snapshot),
        }
        if context.is_file():
            phase["launch_manifest"] = {
                "path": str((snapshot / CONTEXT_FILENAME).relative_to(root)),
                **runner._file_metadata(snapshot / CONTEXT_FILENAME),
            }
        history.append(phase)
    attempt["phases"][cell.workload_kind] = phase
    attempt["status"] = (
        "captured"
        if set(attempt["phases"]) == set(collection_phases(plan.runtime_launch.get("worker_type")))
        and all(item["status"] == "passed" for item in attempt["phases"].values())
        else "incomplete"
    )
    runner._atomic_json(index_path, index)
    return index_path


def launch_context(
    plan,
    cell: FPMCell,
    *,
    configuration: str,
    attempt_id: str,
    saved_context: dict[str, Any] | None = None,
    resource_manifest: Path | None = None,
) -> dict[str, Any]:
    from .runtime_instrumentation import runtime_binding

    topology = cell.topology
    context = {
        "schema_version": LAUNCH_SCHEMA,
        "configuration": configuration,
        "attempt_id": attempt_id,
        "phase": cell.workload_kind,
        "bundle_sha256": plan.runtime_instrumentation.sha256,
        "instrumentation_binding": runtime_binding(),
        "launch": plan.runtime_launch,
        "sampling": getattr(plan, "probe_sampling", None),
        "expected_ranks": {
            "workers": [
                {"dp_rank": dp, "tp_rank": tp, "pp_rank": pp}
                for dp in range(topology.dp)
                for tp in range(topology.tp)
                for pp in range(topology.pp)
            ],
            "schedulers": [{"dp_rank": dp} for dp in range(topology.dp)],
        },
    }
    if resource_manifest is not None:
        context["node_layout"] = _rendered_node_layout(topology.total_gpus, resource_manifest)
    else:
        system_spec = getattr(plan, "system_spec", None)
        if system_spec is not None:
            context["node_layout"] = _node_layout(topology.total_gpus, system_spec)
    if saved_context is not None:
        # Recovery compares the archived attempt's identity. A loader upgrade
        # does not invalidate its ownership or authorize relabeling old imports.
        if "instrumentation_binding" in saved_context:
            context["instrumentation_binding"] = saved_context["instrumentation_binding"]
        else:
            context.pop("instrumentation_binding")
        if "node_layout" not in saved_context:
            context.pop("node_layout", None)
    return context


def _node_layout(total_gpus: int, system_spec: dict[str, Any]) -> dict[str, int]:
    per_node = system_spec.get("node", {}).get("num_gpus_per_node", 8)
    if type(per_node) is not int or per_node < 1:
        raise ValueError("runtime probe requires positive node.num_gpus_per_node")
    nodes = (total_gpus + per_node - 1) // per_node
    if total_gpus % nodes:
        raise ValueError("FPM GPUs must divide evenly across nodes")
    return {"nodes": nodes, "gpus_per_node": total_gpus // nodes}


def _rendered_node_layout(total_gpus: int, manifest: Path, *, raw: bytes | None = None) -> dict[str, int]:
    nodes = runner.fpm_workload_node_count(runner._workload_document(runner._manifest_documents(manifest, raw=raw)))
    if nodes < 1 or total_gpus % nodes:
        raise ValueError("accepted runtime probe has invalid rendered node layout")
    return {"nodes": nodes, "gpus_per_node": total_gpus // nodes}


def _checked_node_layout(value) -> dict[str, int]:
    if (
        not isinstance(value, dict)
        or set(value) != {"nodes", "gpus_per_node"}
        or any(type(item) is not int or item < 1 for item in value.values())
    ):
        raise ValueError("accepted runtime probe has invalid node layout evidence")
    return value


def probe_node_layout(provenance, root: Path, total_gpus: int) -> dict[str, int]:
    """Check the accepted attempt's SHA-bound placement, including pre-layout archives."""
    wanted = None
    if not provenance["launch_artifacts"]:
        raise ValueError("accepted runtime probe has no retained node layout; run a fresh probe")
    for reference in provenance["launch_artifacts"]:
        context = _read_probe_artifact(root, reference)
        context_path = contained_file(root, reference["path"])
        recorded = context.get("node_layout")
        if recorded is not None:
            _checked_node_layout(recorded)
        manifests = [
            _verified_artifact_snapshot(root, artifact)
            for artifact in provenance["runtime_artifacts"]
            if Path(artifact["path"]).name == runner.FPM_MANIFEST_FILENAME
            and (root / artifact["path"]).is_relative_to(context_path.parent)
        ]
        # Older launches have no node-layout field. Their archived render is
        # the evidence of what ran; today's packaged YAML cannot supply it.
        if recorded is None and not manifests:
            raise ValueError("accepted runtime probe has no retained node layout; run a fresh probe")
        layouts = [] if recorded is None else [recorded]
        for manifest, raw in manifests:
            layouts.append(_rendered_node_layout(total_gpus, manifest, raw=raw))
        if wanted is None:
            wanted = layouts[0]
        if any(layout != wanted for layout in layouts):
            raise ValueError("accepted runtime probe has inconsistent node layout evidence")
    return wanted


def validate_probe_node_layout(provenance, root: Path, system_spec, total_gpus: int) -> None:
    if probe_node_layout(provenance, root, total_gpus) != _node_layout(total_gpus, system_spec):
        raise ValueError("formal collection hardware node layout differs from the accepted runtime probe")


def _canonical_probe_context(root: Path, references, launch) -> dict[str, Any]:
    """Retain one real phase context for a verified multi-phase attempt."""
    canonical_phase = collection_phases(launch.get("worker_type"))[0]
    for reference in references:
        context = _read_probe_artifact(root, reference)
        if context.get("phase") == canonical_phase:
            return context
    raise ValueError("accepted runtime probe evidence is missing its canonical phase context")


def load_collection_probe_context(path: Path, configuration: str) -> dict[str, Any]:
    """Read a probe context, or recover an older import's SHA-bound rendered placement."""
    document = read_json(path)
    if document.get("schema_version") == LAUNCH_SCHEMA:
        if not isinstance(document.get("launch"), dict):
            raise ValueError("accepted runtime probe context requires launch facts")
        if "node_layout" in document:
            _checked_node_layout(document["node_layout"])
        index_path = next(
            (
                parent / "observations.json"
                for parent in path.absolute().parents
                if (parent / "observations.json").is_file()
            ),
            None,
        )
        if index_path is None:
            raise ValueError("formal collection requires completed runtime probe evidence")
        index = read_json(index_path)
        if index.get("schema_version") != INDEX_SCHEMA:
            raise ValueError("unsupported runtime observation index schema")
        entry = index.get("configurations", {}).get(configuration, {})
        attempts = entry.get("attempts", [])
        active = entry.get("active_attempt_id")
        matches = [attempt for attempt in attempts if attempt.get("attempt_id") == active]
        if len(matches) != 1 or active != document.get("attempt_id"):
            raise ValueError("accepted runtime probe context does not match its active attempt")
        attempt = matches[0]
        from .runtime_instrumentation import load_instrumentation

        root = index_path.parent
        bundle = load_instrumentation(contained_file(root, attempt["bundle"]["manifest"]))
        launch = entry["launch"]
        if "status" not in attempt or attempt.get("status") == "captured":
            # Historical imported indexes predate the aggregate attempt status.
            # Formal cohorts use captured/passed rather than completed phases.
            # Both must pass the import validator's lifecycle, cache and native
            # attempt bindings before their retained placement can be trusted.
            from .runtime_observations import validate_observations

            result = validate_observations(index_path, {configuration: launch})[configuration]
            if result["status"] != "complete":
                raise ValueError("accepted runtime probe evidence is incomplete: " + "; ".join(result["diagnostics"]))
            contexts = result["provenance"]["launch_artifacts"]
            artifacts = result["provenance"]["runtime_artifacts"]
        else:
            phases = attempt.get("phases", {})
            if (
                attempt.get("status") != "completed"
                or attempt["bundle"]["sha256"] != bundle.sha256
                or set(phases) != set(collection_phases(launch.get("worker_type")))
            ):
                raise ValueError("accepted runtime probe evidence is incomplete")
            contexts, artifacts = [], []
            for name, phase in phases.items():
                if phase.get("status") != "completed":
                    raise ValueError("accepted runtime probe evidence is incomplete")
                for reference in phase["artifacts"]:
                    _verified_artifact(root, reference)
                issue = _phase_capture_error(
                    root,
                    phase,
                    phase["artifacts"],
                    expected_context={
                        "attempt_id": active,
                        "phase": name,
                        "configuration": configuration,
                        "launch": launch,
                        "bundle_sha256": bundle.sha256,
                    },
                )
                if issue:
                    raise ValueError("accepted runtime probe evidence is incomplete: " + issue)
                contexts.append(phase["launch_manifest"])
                artifacts.extend(phase["artifacts"])
        if not any(_read_probe_artifact(root, context) == document for context in contexts):
            raise ValueError("accepted runtime probe context differs from retained evidence")
        # Verify the archived evidence itself. Rebuilding a probe here would
        # consult today's model files/hardware and reject valid imported contexts.
        layout = probe_node_layout(
            {"launch_artifacts": contexts, "runtime_artifacts": artifacts},
            root,
            ParallelTopology(**launch["topology"]).total_gpus,
        )
        # Both phase contexts qualify the same attempt. Always retain its first
        # serving phase so choosing the decode file cannot change the plan hash.
        context = _canonical_probe_context(root, contexts, launch)
        return {**context, "node_layout": layout}
    from .runtime_observations import validate_observations

    index = path.parent / "observations.json"
    if not index.is_file():
        raise ValueError("formal collection requires the accepted runtime probe context with node layout evidence")
    result = validate_observations(index, {configuration: document})[configuration]
    if result["status"] != "complete":
        raise ValueError("accepted runtime probe evidence is incomplete: " + "; ".join(result["diagnostics"]))
    proof = result["provenance"]
    topology = ParallelTopology(**document["topology"])
    layout = probe_node_layout(proof, index.parent, topology.total_gpus)
    context = _canonical_probe_context(index.parent, proof["launch_artifacts"], document)
    return {**context, "node_layout": layout}


def stage_runtime_instrumentation(bundle, cell_dir: Path, context: dict[str, Any]) -> list[Path]:
    """Package data without importing it; activation occurs only in the worker."""

    from .runtime_instrumentation import INSTRUMENTATION_LOADER, runtime_binding

    if context.get("instrumentation_binding") != runtime_binding():
        raise ValueError("runtime instrumentation requires the current verified loader binding")
    for name, payload in _model_config_bytes(context["launch"]["model_config"]).items():
        (cell_dir / name).write_bytes(payload)
    archive = cell_dir / BUNDLE_FILENAME
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as target:
        target.writestr("manifest.json", json.dumps(bundle.manifest, sort_keys=True))
        for relative, expected in bundle.files.items():
            payload = (bundle.root / relative).read_bytes()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"instrumentation changed before staging: {relative}")
            target.writestr(relative, payload)
    context_path = cell_dir / CONTEXT_FILENAME
    runner._atomic_json(context_path, context)
    archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    # Archive bytes and entry names are verified before extraction. The host
    # never imports campaign Python modules, including during preview.
    setup = f"""
python3 - <<'AISIMULATE_INSTRUMENTATION'
import hashlib, pathlib, zipfile
archive = pathlib.Path('/tmp/fpm-bench/{BUNDLE_FILENAME}')
if hashlib.sha256(archive.read_bytes()).hexdigest() != {archive_sha256!r}:
    raise RuntimeError('runtime instrumentation archive hash mismatch')
root = pathlib.Path('/tmp/fpm-bench/runtime-instrumentation')
with zipfile.ZipFile(archive) as bundle:
    for name in bundle.namelist():
        path = pathlib.PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or path.as_posix() != name:
            raise RuntimeError('unsafe runtime instrumentation path')
    bundle.extractall(root)
AISIMULATE_INSTRUMENTATION
export PYTHONPATH="/tmp/fpm-bench/runtime-instrumentation:/tmp/fpm-bench${{PYTHONPATH:+:${{PYTHONPATH}}}}"
"""
    with (cell_dir / runner.RUNTIME_ENV_FILENAME).open("a") as handle:
        handle.write(setup)
    return [archive, context_path, Path(__file__).parent / "runtime" / INSTRUMENTATION_LOADER]


def _native_observation(path):
    if path.suffix == ".json":
        try:
            record = json.loads(path.read_text())
        except (ValueError, UnicodeError):
            return None
        if isinstance(record, dict) and record.get("schema_version") == "aisimulate-runtime-observation/v1":
            return record
    return None


def observation_artifacts(root: Path, phase_dir: Path) -> list[dict[str, Any]]:
    artifacts = []
    for directory in (phase_dir, phase_dir / "raw", phase_dir / "logs"):
        paths = directory.iterdir() if directory == phase_dir else directory.rglob("*")
        for path in sorted(paths) if directory.exists() else ():
            if not path.is_file():
                continue
            if path.name in {CONTEXT_FILENAME, RECEIPT} and path.parent == phase_dir:
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("runtime artifacts must be regular files within the probe output")
            kind = "observation" if _native_observation(path) is not None else "runtime-artifact"
            artifacts.append({"path": str(path.relative_to(root)), "kind": kind, **runner._file_metadata(path)})
    return artifacts


def _snapshot_probe_artifacts(root: Path, phase_dir: Path) -> list[dict[str, Any]]:
    """Keep imported evidence outside the executor's potentially live result mount."""

    references = observation_artifacts(root, phase_dir)
    snapshot = phase_dir / ("evidence-" + uuid.uuid4().hex)
    snapshot.mkdir()
    artifacts = []
    for reference in references:
        source = root / reference["path"]
        target = snapshot / source.relative_to(phase_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        artifacts.append(
            {"path": str(target.relative_to(root)), "kind": reference["kind"], **runner._file_metadata(target)}
        )
    return artifacts


class _MismatchedProbeContext(ValueError):
    """Saved evidence belongs to a different launch or attempt."""


def _read_probe_artifact(root, reference):
    return read_json(
        contained_file(root, reference["path"]),
        expected_sha256=validate_sha256(reference.get("sha256"), "saved artifact"),
    )


def _require_observation_owner(record, context):
    if context is None:
        raise _MismatchedProbeContext(
            "saved runtime observation has no launch manifest to verify its original private delivery"
        )
    if record.get("schema_version") != "aisimulate-runtime-observation/v1" or any(
        record.get(key) != context[key] for key in ("attempt_id", "phase", "configuration", "bundle_sha256", "launch")
    ):
        raise _MismatchedProbeContext(
            "collected phase requires a verified retained observation from its original private delivery and attempt"
        )


def _verify_recovery_observation_owners(root, phase, phase_dir, source, runtime_dir):
    """Check available envelopes before teardown, even when rank collection was incomplete."""
    reference = phase.get("launch_manifest")
    context = _read_probe_artifact(root, reference) if reference is not None else None
    for key in ("artifacts", "recovery_artifacts"):
        for reference in phase.get(key, []):
            if reference["kind"] == "observation":
                _require_observation_owner(_read_probe_artifact(root, reference), context)

    # The Slurm runtime mount also contains staged inputs. Check the same
    # worker-produced files that diagnostic publication would preserve.
    for directory in (phase_dir, source, runtime_dir):
        if directory is None:
            continue
        patterns = ("**/*.json",) if directory == runtime_dir else ("*.json", "raw/**/*.json", "logs/**/*.json")
        for pattern in patterns:
            for path in directory.glob(pattern):
                if directory == runtime_dir and (directory.parent / path.relative_to(directory)).exists():
                    continue
                if path.is_symlink() or not path.resolve().is_relative_to(directory):
                    raise ValueError("runtime observations must be regular files in their original delivery")
                if path.is_file() and (record := _native_observation(path)) is not None:
                    _require_observation_owner(record, context)


def _phase_capture_error(root: Path, phase, artifacts, *, expected_context=None) -> str | None:
    """Return definitive capture errors; I/O, digest and ownership failures must propagate."""
    from .runtime_observations import expected_ranks, observation_rank

    context = _read_probe_artifact(root, phase["launch_manifest"])
    if context.get("schema_version") != LAUNCH_SCHEMA or (
        expected_context is not None and any(context.get(key) != value for key, value in expected_context.items())
    ):
        raise _MismatchedProbeContext("saved runtime launch context does not match its enclosing attempt")
    topology = context["launch"]["topology"]
    ranks = expected_ranks(topology)
    if context.get("expected_ranks") != ranks:
        raise _MismatchedProbeContext("saved runtime rank coverage does not match its launch topology")
    remaining = {("worker", rank["dp_rank"], rank["tp_rank"], rank["pp_rank"]) for rank in ranks["workers"]}
    remaining.update(("scheduler", rank["dp_rank"], None, None) for rank in ranks["schedulers"])
    rejections = []
    for reference in artifacts:
        if reference.get("kind") != "observation":
            continue
        record = _read_probe_artifact(root, reference)
        _require_observation_owner(record, context)
        try:
            rank = observation_rank(record, topology)
        except ValueError as error:
            rejections.append(str(error))
            continue
        if record.get("unresolved_fields") != [] or record.get("error"):
            rejections.append(f"unresolved runtime observation for {rank[0]} rank {rank[1:]}")
        if rank not in remaining:
            rejections.append(f"duplicate observed {rank[0]} rank {rank[1:]}")
        else:
            remaining.remove(rank)
    if remaining:
        rejections.append(
            "worker/scheduler rank evidence is incomplete in the verified retained observations "
            f"from the original private delivery; missing {sorted(remaining)}"
        )
    return "; ".join(rejections) or None


def _retained_probe_node_layout(root: Path, phase: dict[str, Any], total_gpus: int) -> dict[str, int]:
    """Recover completed placement from SHA-bound renders, including archive imports."""
    artifacts = list(phase["artifacts"])
    context = _verified_artifact(root, phase["launch_manifest"])
    if not any(
        Path(artifact["path"]).name == runner.FPM_MANIFEST_FILENAME
        and (root / artifact["path"]).is_relative_to(context.parent)
        for artifact in artifacts
    ):
        raise ValueError("saved runtime probe has no retained resource manifest for node layout verification")
    return probe_node_layout(
        {"launch_artifacts": [phase["launch_manifest"]], "runtime_artifacts": artifacts}, root, total_gpus
    )


def _recorded_attempt_valid(
    root: Path,
    attempt: dict[str, Any],
    plan,
    bundle,
    phases: tuple[str, ...] = PHASES,
    *,
    partial: bool = False,
) -> bool:
    from .runtime_instrumentation import load_instrumentation

    if (not partial and attempt.get("status") != "completed") or attempt.get("bundle", {}).get(
        "sha256"
    ) != bundle.sha256:
        return False
    frozen = load_instrumentation(contained_file(root, attempt["bundle"]["manifest"]))
    if frozen.sha256 != bundle.sha256 or set(attempt.get("phases", {})) != set(phases):
        raise ValueError("saved probe attempt does not match its frozen instrumentation")
    rejected = []
    for name, phase in attempt["phases"].items():
        if phase.get("status") != "completed":
            return False
        for artifact in phase["artifacts"]:
            _verified_artifact(root, artifact)
        issue = _phase_capture_error(
            root,
            phase,
            phase["artifacts"],
            expected_context={
                "attempt_id": attempt["attempt_id"],
                "phase": name,
                "configuration": plan.configuration,
                "launch": plan.launch,
                "bundle_sha256": bundle.sha256,
            },
        )
        if issue:
            rejected.append((phase, issue))
    if rejected:
        # A historical completed index may have accepted an incomplete cohort.
        # Retain its original references and mark only proven capture failures.
        for phase, message in rejected:
            phase.update(status="failed", observation_error=message)
        attempt["status"] = "failed"
        return False
    # Reuse may finish missing phases. They must use the same placement as the
    # retained phases, including contexts written before node_layout existed.
    retained_layout = None
    for phase in attempt["phases"].values():
        layout = _retained_probe_node_layout(root, phase, plan.cells[0].topology.total_gpus)
        if retained_layout is not None and layout != retained_layout:
            raise ValueError("saved runtime probe has inconsistent node layout evidence")
        retained_layout = layout
        if layout != _node_layout(plan.cells[0].topology.total_gpus, plan.system_spec):
            return False
    return True


def _verified_artifact(root: Path, reference: dict[str, Any]) -> Path:
    return _verified_artifact_snapshot(root, reference)[0]


def _verified_artifact_snapshot(root: Path, reference: dict[str, Any]) -> tuple[Path, bytes]:
    path = contained_file(root, reference["path"])
    digest = validate_sha256(reference.get("sha256"), "saved artifact")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"saved artifact SHA-256 mismatch: {reference['path']}")
    return path, raw


def resolve_probe_cpu_policy(
    configuration: str, deployment: dict[str, Any], output_dir: str | Path, *, resume: bool
) -> dict[str, Any]:
    """Resolve omitted CPU fields before launch validation, retaining old absence."""
    from .config import resolve_slurm_cpu_policy

    deployment = copy.deepcopy(deployment)
    if deployment.get("executor") != "slurm":
        return deployment
    root = Path(output_dir).expanduser().resolve()
    index_path = root / "observations.json"
    if resume and index_path.exists():
        index = read_json(index_path)
        if index.get("schema_version") != INDEX_SCHEMA or not isinstance(index.get("configurations"), dict):
            raise ValueError("runtime probe observation index has an unsupported schema")
        existing = index["configurations"].get(configuration)
        if existing is not None:
            if not isinstance(existing, dict):
                raise ValueError("saved runtime probe configuration must be an object")
            saved = _required_mapping(_required_mapping(existing, "launch"), "deployment")
            inherited = {
                field: saved[field]
                for field in ("cpus_per_task", "cpu_bind")
                if deployment.get(field) is None and field in saved
            }
            if inherited:
                attempts = existing.get("attempts", [])
                if not isinstance(attempts, list) or any(not isinstance(attempt, dict) for attempt in attempts):
                    raise ValueError("saved runtime probe attempts must be a list of objects")
                phases = _required_mapping(attempts[-1], "phases") if attempts else {}
                if any(not isinstance(phase, dict) for phase in phases.values()):
                    raise ValueError("saved runtime probe phases must be objects")
                references = [phase["launch_manifest"] for phase in phases.values() if "launch_manifest" in phase]
                if not references or any(not isinstance(reference, dict) for reference in references):
                    raise ValueError("saved CPU policy has no SHA-bound runtime launch context")
                for reference in references:
                    context = _read_probe_artifact(root, reference)
                    if context.get("launch") != existing["launch"]:
                        raise ValueError("saved CPU policy differs from its archived runtime launch context")
            deployment.update(inherited)
            return deployment
    cpus, binding = resolve_slurm_cpu_policy(deployment.get("cpus_per_task"), deployment.get("cpu_bind"))
    deployment.update(cpus_per_task=cpus, cpu_bind=binding)
    return deployment


def _probe_configuration_slug(configuration: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "-", configuration)[:40] + "-" + _canonical_hash(configuration)[:8]


def _resource_manifest_reference(root: Path, plan, cell, directory: Path) -> dict[str, Any]:
    manifest = contained_file(root, str((directory / runner.FPM_MANIFEST_FILENAME).relative_to(root)))
    documents = runner._manifest_documents(manifest)
    runner._workload_document(documents)
    ownership = {
        "aiconfigurator.nvidia.com/owned-by": "fpm-forward-collector",
        "aiconfigurator.nvidia.com/plan": plan.sha256[:16],
        runner.FPM_CELL_LABEL: cell.cell_id,
    }
    for document in documents:
        labels = (document.get("metadata") or {}).get("labels") or {}
        if any(labels.get(key) != value for key, value in ownership.items()):
            raise ValueError("saved runtime resource does not match collector ownership")
    return {
        "path": str(manifest.relative_to(root)),
        **runner._file_metadata(manifest),
        "ownership": ownership,
        "resources": [list(runner._resource_identity(document)) for document in documents],
    }


def _cleanup_previous_attempt(root: Path, plan, attempt: dict[str, Any], *, persist=None) -> bool:
    """Verify saved launch ownership before any recovery command is allowed."""

    from .private_inputs import sanitize_recovered_diagnostics
    from .runtime_instrumentation import load_instrumentation

    attempt_id = attempt["attempt_id"]
    if not isinstance(attempt_id, str) or not re.fullmatch(r"[0-9a-f]{32}", attempt_id):
        raise ValueError("invalid saved runtime probe attempt identity")
    directory = root / "attempts" / _probe_configuration_slug(plan.configuration) / attempt_id
    manifest_path = contained_file(root, attempt["bundle"]["manifest"])
    if manifest_path != directory / "instrumentation" / "manifest.json":
        raise ValueError("saved runtime bundle path does not belong to this attempt")
    bundle = load_instrumentation(manifest_path)
    if bundle.sha256 != attempt["bundle"]["sha256"]:
        raise ValueError("saved runtime instrumentation SHA-256 mismatch")
    previous_plan = build_runtime_probe_plan(plan.configuration, plan.launch, bundle)

    phases = attempt.get("phases", {})
    if not set(phases) <= set(previous_plan.options.workload_kinds):
        raise ValueError("saved runtime probe contains a phase outside its launch")
    verified = []
    for cell in previous_plan.cells:
        phase = phases.get(cell.workload_kind)
        if phase is None:
            continue
        pending = phase.get("status") in {"running", "interrupted", "cleanup_failed", "publication_pending"}
        phase_dir = directory / cell.workload_kind
        reference = phase.get("launch_manifest")
        if reference is not None:
            context_path = contained_file(root, reference["path"])
            if context_path != phase_dir / CONTEXT_FILENAME:
                raise ValueError("saved runtime launch path does not belong to this attempt/phase")
            saved = _read_probe_artifact(root, reference)
            resource_reference = phase.get("resource_manifest")
            if not pending:
                # Older attempts could save the launch context before the resource
                # receipt failed, before allocating any worker. A failed phase has
                # no evidence to reuse or pending teardown. Verify its context even
                # if the failed render is absent. Completed archive imports may
                # instead carry their render in the retained artifact list.
                manifest = None
            else:
                if not isinstance(resource_reference, dict):
                    raise ValueError("runtime probe has no saved resource manifest")
                manifest = _verified_artifact(root, resource_reference)
            expected = launch_context(
                previous_plan,
                cell,
                configuration=plan.configuration,
                attempt_id=attempt_id,
                saved_context=saved,
                resource_manifest=manifest,
            )
            if not pending:
                if phase.get("status") != "failed":
                    layout = _retained_probe_node_layout(root, phase, cell.topology.total_gpus)
                    if "node_layout" in saved:
                        expected["node_layout"] = layout
                elif "node_layout" in saved:
                    # A terminal failure supplies no reusable measurements or
                    # pending teardown. Validate its recorded placement; a new
                    # attempt renders with today's hardware independently.
                    layout = _checked_node_layout(saved["node_layout"])
                    if layout["nodes"] * layout["gpus_per_node"] != cell.topology.total_gpus:
                        raise ValueError("saved runtime probe node layout differs from its launch topology")
                    expected["node_layout"] = layout
            if saved != expected:
                raise ValueError("saved runtime launch context does not match its attempt identity")
        elif phase.get("status") != "failed":
            # Rendering can fail before a worker has a launch context.
            raise ValueError("saved runtime probe phase has no launch manifest")
        delivery = private_delivery_path(phase_dir)
        source = delivery / "diagnostics" if delivery is not None else None
        runtime_dir = delivery / "slurm-runtime" if delivery is not None and plan.options.executor == "slurm" else None
        _verify_recovery_observation_owners(root, phase, phase_dir, source, runtime_dir)
        if not pending:
            continue
        resource_reference = phase.get("resource_manifest")
        if not isinstance(resource_reference, dict):
            raise ValueError("interrupted runtime probe has no saved resource manifest")
        manifest = _verified_artifact(root, resource_reference)
        if resource_reference != _resource_manifest_reference(root, previous_plan, cell, phase_dir):
            raise ValueError("saved runtime resource manifest identity mismatch")
        # Reclamation can be interrupted after removing the directory but
        # before deleting its receipt. Do not recreate that private delivery.
        rejected = phase.get("observation_error")
        if rejected and not _phase_capture_error(root, phase, phase["artifacts"]):
            raise ValueError("saved runtime observation rejection does not match its retained evidence")
        if delivery is not None and not delivery.exists():
            if phase.get("collection_succeeded") and not rejected:
                # The public directory could be a partial copy. It cannot
                # authorize replacement without a receipt for the rejected snapshot.
                incomplete = _phase_capture_error(root, phase, observation_artifacts(root, phase_dir))
                if incomplete:
                    raise ValueError(incomplete)
            delivery = runtime_dir = None
        verified.append((cell, phase, manifest, delivery, runtime_dir))

    if not verified:
        return False

    recovered_publication = False
    with private_temporary_directory(root, prefix="aisimulate-probe-recovery-") as temporary:
        resources = []
        # A later phase can expose foreign observations only during salvage.
        # Retrieve and verify each pending phase before publishing or releasing any of them.
        for cell, phase, manifest, delivery, runtime_dir in verified:
            resource = runner._cell_runner(previous_plan, cell, manifest, manifest.parent)
            resource.output_dir = (
                delivery / "diagnostics" if delivery is not None else Path(temporary) / cell.workload_kind
            )
            resource.output_dir.mkdir(parents=True, exist_ok=True)
            resource._private_values = ()
            if runtime_dir is not None:
                resource.runtime_dir = runtime_dir
            if not (
                delivery is not None and plan.options.executor == "kubernetes" and phase.get("collection_succeeded")
            ):
                runner._salvage_artifacts(resource, cell.cell_id)
            resources.append((cell, phase, resource, runtime_dir))
        for _cell, phase, resource, runtime_dir in resources:
            _verify_recovery_observation_owners(root, phase, resource.cell_dir, resource.output_dir, runtime_dir)

        for cell, phase, resource, runtime_dir in resources:
            phase_dir = resource.cell_dir
            rejected = phase.get("observation_error")

            def publish():
                _publish_probe_diagnostics(
                    resource.output_dir,
                    phase_dir,
                    lambda snapshot: sanitize_recovered_diagnostics(
                        snapshot,
                        probe_generator_overrides(plan.launch),
                        cell=cell,
                        phase_dir=phase_dir,
                        environment={
                            item["name"]: item["value"] for item in plan._environment or [] if "value" in item
                        },
                    ),
                    campaign_root=root,
                    runtime_dir=runtime_dir,
                )

            try:
                if plan.options.executor == "kubernetes":
                    # Once the pod is gone this is the only copy. Publish the
                    # sanitized bytes before teardown, even on repeated resume.
                    publish()
                resource.cleanup()
            finally:
                if plan.options.executor == "slurm":
                    publish()
            phase["recovery_artifacts"] = _snapshot_probe_artifacts(root, phase_dir)
            completed = phase["status"] == "publication_pending" or phase.get("collection_succeeded") is True
            if completed and not rejected:
                phase["artifacts"] = phase["recovery_artifacts"]
                rejected = _phase_capture_error(root, phase, phase["artifacts"])
                if rejected:
                    phase["observation_error"] = rejected
                    if persist is not None:
                        persist()
            reclaim_delivery(phase_dir)
            if completed:
                phase.pop("diagnostic_error", None)
                phase.pop("capture_error", None)
                if phase.get("observation_error"):
                    phase["status"] = attempt["status"] = "failed"
                else:
                    phase["status"] = "completed"
                    recovered_publication = True
    if (
        recovered_publication
        and set(phases) == set(previous_plan.options.workload_kinds)
        and all(phase.get("status") == "completed" for phase in phases.values())
    ):
        attempt["status"] = "completed"
    return recovered_publication


@contextmanager
def _probe_lock(root: Path):
    with (root / ".runtime-probe.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another runtime probe owns this output directory") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def probe_runtime(
    configurations: dict[str, dict[str, Any]],
    *,
    instrumentation=None,
    output_dir: str | Path,
    execute: bool = False,
    resume: bool = False,
    private_environment: dict[str, Any] | None = None,
    previous_reports: dict[str, str] | None = None,
    detected_versions: dict[str, str] | None = None,
    before_worker_launch: Callable[[str, dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Preview or capture all selected exact tuples; preserve every attempt."""

    from .runtime_instrumentation import freeze_instrumentation, load_instrumentation

    if not isinstance(configurations, dict) or not configurations:
        raise ValueError("runtime probe requires at least one selected configuration")
    if instrumentation is None:
        from .bundled_instrumentation import bundled_instrumentation

        versions = set()
        unresolved = []
        for name, item in configurations.items():
            identity = item.get("identity", {})
            version = identity.get("runtime_framework_version")
            if version is None and bundled_instrumentation(identity.get("framework_version")) is not None:
                # Existing literal-version previews can still select their
                # historical bundle; this is not a claim of runtime detection.
                version = identity["framework_version"]
            if version is None and detected_versions and name in detected_versions:
                # The version that the caller detected in the target container,
                # taken as the version of the bundled selection only when neither
                # source above gives one. When the selected configurations give
                # one version in all and no bundle exists for it, the refusal
                # below names the missing observer.
                version = detected_versions[name]
            if version is None:
                unresolved.append(name)
            else:
                versions.add(version)
        if unresolved:
            if execute:
                raise ValueError("runtime probe requires target-container version detection before execution")
            return {
                "status": "pending_runtime_version",
                "configurations": {
                    name: {
                        "status": "pending_runtime_version" if name in unresolved else "deferred",
                        "message": "Detect the backend in the target container."
                        if name in unresolved
                        else "Preview is deferred until every selected runtime version is known.",
                    }
                    for name in configurations
                },
            }
        if len(versions) != 1:
            raise ValueError("bundled instrumentation selection requires one pinned runtime version")
        version = next(iter(versions))
        instrumentation = bundled_instrumentation(version)
        if instrumentation is None:
            raise ValueError(
                f"no bundled runtime observer for vLLM {version}; provide campaign-local --instrumentation"
            )
    # Runtime probes launch vLLM workers; the loader rejects a manifest for any other framework.
    bundle = load_instrumentation(instrumentation) if isinstance(instrumentation, (str, Path)) else instrumentation
    if bundle.manifest["runtime"]["framework"] != "vllm":
        raise ValueError(
            f"instrumentation manifest declares framework {bundle.manifest['runtime']['framework']!r}; expected 'vllm'"
        )
    root = Path(output_dir).expanduser().resolve()
    if root.exists() and not (root / "probe-plan.json").exists():
        for path in root.iterdir():
            if (
                not re.fullmatch(r"onboarding-probe-[0-9a-f]{32}\.json", path.name)
                or path.is_symlink()
                or not path.is_file()
                or (previous_reports or {}).get(str(path)) != hashlib.sha256(path.read_bytes()).hexdigest()
            ):
                raise ValueError("runtime probe output must be fresh or contain this probe's saved plan")
    root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    with _probe_lock(root), runner._sigterm_as_interrupt():
        index_path = root / "observations.json"
        if index_path.exists() and execute and not resume:
            raise ValueError("runtime probe observations already exist; use --resume or a fresh output directory")
        index = (
            json.loads(index_path.read_text())
            if index_path.exists()
            else {"schema_version": INDEX_SCHEMA, "configurations": {}}
        )
        if index.get("schema_version") != INDEX_SCHEMA or not isinstance(index.get("configurations"), dict):
            raise ValueError("runtime probe observation index has an unsupported schema")
        plans = {}
        for configuration, facts in configurations.items():
            try:
                if not isinstance(configuration, str) or not configuration:
                    raise ValueError("configuration labels must be nonempty strings")
                if facts.get("deployment", {}).get("executor") == "slurm":
                    facts = copy.deepcopy(facts)
                    facts["deployment"] = resolve_probe_cpu_policy(
                        configuration, facts["deployment"], root, resume=resume
                    )
                delivery_facts = copy.deepcopy(facts)
                if private_environment is not None and private_environment.get(configuration) is not None:
                    delivery_facts["deployment"]["extra_env"] = private_environment[configuration]
                plan = build_runtime_probe_plan(configuration, delivery_facts, bundle)
                detected = (detected_versions or {}).get(configuration)
                if detected is not None and bundle.manifest["runtime"]["version"] != detected:
                    # The command of each launch compares the installed vLLM
                    # version with the bundle version and stops on a difference
                    # (runner._attempt_provenance_command). The detected version
                    # is the installed version of the same image, so the same
                    # comparison refuses here, before any launch.
                    raise ValueError(
                        f"instrumentation runtime version {bundle.manifest['runtime']['version']} differs from "
                        f"vLLM {detected} detected in the target container; "
                        f"provide campaign-local --instrumentation for vLLM {detected}"
                    )
                existing = index["configurations"].get(configuration)
                if existing is not None and existing["launch"] != plan.launch:
                    raise ValueError("launch settings changed; use a fresh probe output directory")
                plans[configuration] = plan
            except (OSError, TypeError, ValueError) as error:
                results[configuration] = {"status": "failed", "diagnostics": [str(error)]}
        runner._atomic_json(
            root / "probe-plan.json",
            {
                "schema_version": "aisimulate-runtime-probe-plan/v1",
                "configurations": {name: plan.launch for name, plan in plans.items()},
                "bundle_sha256": bundle.sha256,
            },
        )
        for configuration, plan in plans.items():
            slug = _probe_configuration_slug(configuration)
            result = results[configuration] = {
                "status": "preview" if not execute else "completed",
                "minimum_gpus": plan.cells[0].topology.total_gpus,
                "launch": plan.launch,
                "phases": {},
                "diagnostics": [],
            }
            collection = plan.launch["collection"]
            advisory = (
                prefill_graph_advisory(
                    collection["prefill_cudagraph_policy"], enforce_eager=collection["enforce_eager"]
                )
                if plan.launch.get("worker_type") is None
                else None
            )
            if advisory:
                result["diagnostics"].append(advisory)
            entry = index["configurations"].setdefault(configuration, {"launch": plan.launch, "attempts": []})
            previous = entry["attempts"][-1] if entry["attempts"] else None
            continue_attempt = False
            if execute and resume and previous is not None:
                ids = [item.get("attempt_id") if isinstance(item, dict) else None for item in entry["attempts"]]
                active = entry.get("active_attempt_id")
                if (
                    not all(isinstance(item, str) and item for item in ids)
                    or active not in ids
                    or len(ids) != len(set(ids))
                ):
                    result["status"] = "failed"
                    result["diagnostics"].append("saved runtime probe requires a unique active attempt identity")
                    continue
                previous = entry["attempts"][ids.index(active)]
                try:
                    if _recorded_attempt_valid(root, previous, plan, bundle, plan.options.workload_kinds):
                        result.update(
                            status="completed",
                            resumed=True,
                            attempt_id=previous["attempt_id"],
                            phases=copy.deepcopy(previous["phases"]),
                        )
                        continue
                except _MismatchedProbeContext as error:
                    result["status"] = "failed"
                    result["diagnostics"].append(str(error))
                    continue
                except (OSError, TypeError, KeyError, ValueError) as error:
                    result["diagnostics"].append(f"previous attempt cannot be reused: {error}")
            if execute and plan.options.executor == "slurm" and plan.options.slurm_cpus_per_task is None:
                result["status"] = "failed"
                result["diagnostics"].append(
                    "saved Slurm campaign has no frozen CPU policy; compatible recorded observations remain "
                    "readable, but new workers require a fresh campaign and smoke with explicit CPU settings"
                )
                continue
            if execute and resume and previous is not None:
                try:
                    recovered_publication = _cleanup_previous_attempt(
                        root, plan, previous, persist=lambda: runner._atomic_json(index_path, index)
                    )
                    runner._atomic_json(index_path, index)
                    if recovered_publication and _recorded_attempt_valid(
                        root, previous, plan, bundle, plan.options.workload_kinds
                    ):
                        result.update(
                            status="completed",
                            resumed=True,
                            attempt_id=previous["attempt_id"],
                            phases=copy.deepcopy(previous["phases"]),
                        )
                        continue
                    # A host can stop after one collected phase, before the next
                    # worker is launched. Verify that phase and finish the same attempt.
                    phases = previous.get("phases", {})
                    continue_attempt = (
                        bool(phases)
                        and previous.get("status") != "completed"
                        and set(phases) <= set(plan.options.workload_kinds)
                        and all(
                            p.get("status") == "completed" and p.get("collection_succeeded") for p in phases.values()
                        )
                        and _recorded_attempt_valid(root, previous, plan, bundle, tuple(phases), partial=True)
                    )
                    if previous.get("status") == "failed":
                        runner._atomic_json(index_path, index)
                    if continue_attempt and set(phases) == set(plan.options.workload_kinds):
                        previous.update(status="completed", completed_at=runner._utc_now())
                        runner._atomic_json(index_path, index)
                        result.update(
                            status="completed",
                            resumed=True,
                            attempt_id=previous["attempt_id"],
                            phases=copy.deepcopy(phases),
                        )
                        continue
                except Exception as error:
                    result["status"] = "failed"
                    result["diagnostics"].append(f"previous attempt cleanup failed: {error}")
                    continue
            if execute and before_worker_launch is not None:
                try:
                    detected = before_worker_launch(configuration, plan.launch)
                    if detected != bundle.manifest["runtime"]["version"]:
                        raise ValueError("detected runtime differs from the frozen probe instrumentation")
                except (ValueError, OSError) as error:
                    result["status"] = "failed"
                    result["diagnostics"].append(str(error))
                    continue
            attempt_id = previous["attempt_id"] if continue_attempt else uuid.uuid4().hex
            attempt_dir = root / ("attempts" if execute else "previews") / slug / attempt_id
            if continue_attempt:
                attempt = previous
                frozen = load_instrumentation(attempt_dir / "instrumentation" / "manifest.json")
                result.update(resumed=True, phases=copy.deepcopy(attempt["phases"]))
            else:
                attempt_dir.mkdir(parents=True)
                frozen = freeze_instrumentation(bundle, attempt_dir / "instrumentation")
                attempt = {
                    "attempt_id": attempt_id,
                    "status": "running",
                    "started_at": runner._utc_now(),
                    "bundle": {"manifest": str(frozen.manifest_path.relative_to(root)), "sha256": frozen.sha256},
                    "phases": {},
                }
                if execute:
                    entry["attempts"].append(attempt)
                    entry["active_attempt_id"] = attempt_id
                    runner._atomic_json(index_path, index)
            for cell in plan.cells:
                if cell.workload_kind in attempt["phases"]:
                    continue
                phase_dir = attempt_dir / cell.workload_kind
                if continue_attempt and phase_dir.exists():
                    # An unindexed phase has not launched a worker yet. Preserve its
                    # partial render separately from the verified attempt's inputs.
                    phase_dir.rename(phase_dir.with_name(f".{cell.workload_kind}-unindexed-{uuid.uuid4().hex}"))
                phase_dir.mkdir()
                phase = attempt["phases"][cell.workload_kind] = {"status": "running", "artifacts": []}
                resource = None
                delivery_directory = None
                sensitive_values = ()
                try:
                    delivery = plan.launch
                    if plan._environment is not None:
                        delivery["deployment"]["extra_env"] = plan._environment
                    sensitive_values = private_values(probe_generator_overrides(delivery))
                    runner._render_cell(
                        plan, cell, phase_dir, probe_generator_overrides(delivery), resolve_environment=False
                    )
                    context = launch_context(
                        plan,
                        cell,
                        configuration=configuration,
                        attempt_id=attempt_id,
                        resource_manifest=phase_dir / runner.FPM_MANIFEST_FILENAME,
                    )
                    stage_runtime_instrumentation(frozen, phase_dir, context)
                    resource_reference = _resource_manifest_reference(root, plan, cell, phase_dir)
                    phase.update(
                        launch_manifest={
                            "path": str((phase_dir / CONTEXT_FILENAME).relative_to(root)),
                            **runner._file_metadata(phase_dir / CONTEXT_FILENAME),
                        },
                        resource_manifest=resource_reference,
                    )
                    phase["generator_request"] = str(phase_dir / "generator-request.json")
                    if execute:
                        runner._atomic_json(index_path, index)
                        # Workers receive concrete credentials over stdin. Private
                        # staging holds worker inputs and diagnostics until publication.
                        # Pyxis bind mounts need the campaign's shared storage;
                        # the login node's default temporary directory may be local.
                        delivery_directory = new_delivery_directory(root, phase_dir, plan.options.executor)
                        worker_dir = Path(delivery_directory.name)
                        worker_environment = {}
                        runner._render_cell(
                            plan,
                            cell,
                            worker_dir,
                            probe_generator_overrides(delivery),
                            worker_environment=worker_environment,
                        )
                        worker_extras = stage_runtime_instrumentation(frozen, worker_dir, context)
                        runner._atomic_json(index_path, index)
                        manifest = worker_dir / runner.FPM_MANIFEST_FILENAME
                        resource = runner._cell_runner(plan, cell, manifest, phase_dir)
                        resource.output_dir = worker_dir / "diagnostics"
                        resource.output_dir.mkdir()
                        resource._private_values = sensitive_values
                        resource._worker_environment = worker_environment
                        resource._diagnostic_cell = cell
                        resource._campaign_root = root
                        if plan.options.executor == "slurm":
                            resource.runtime_dir = worker_dir / "slurm-runtime"
                        resource.cleanup()
                        resource.apply()
                        pods = resource.wait_ready(runner._expected_nodes(manifest))
                        runtime = Path(runner.__file__).parent / "runtime"
                        resource.stage(
                            pods,
                            [
                                worker_dir / runner.FPM_RUN_SCRIPT_FILENAME,
                                worker_dir / runner.FPM_ENV_FILENAME,
                                worker_dir / runner.RUNTIME_ENV_FILENAME,
                                runtime / "fpm_exec.sh",
                                runtime / "preflight.py",
                                *([runtime / "fpm_memory_observer.py"] if plan.options.executor == "slurm" else []),
                                *worker_extras,
                            ],
                        )
                        resource.prepare_attempt(
                            pods,
                            cell_id=cell.cell_id,
                            plan_sha256=plan.sha256,
                            attempt_id=attempt_id,
                            expected_backend_version=plan.capability.aic_database_version,
                            runtime_backend_version=plan.runtime_backend_version,
                        )
                        resource.execute(pods)
                        resource.collect(pods, require_benchmark=False)
                    phase["status"] = "completed" if execute else "preview"
                    if execute:
                        # The receipt already locates verified private results if publication
                        # or teardown is interrupted after collection.
                        phase.update(status="publication_pending", collection_succeeded=True)
                        runner._atomic_json(index_path, index)
                except KeyboardInterrupt:
                    phase["status"] = "interrupted"
                    result["status"] = attempt["status"] = "interrupted"
                    if resource is not None:
                        runner._salvage_artifacts(resource, cell.cell_id)
                    raise
                except Exception as error:
                    phase.update(
                        status="failed", error=redact(str(error), sensitive_values), error_type=type(error).__name__
                    )
                    result["status"] = "failed"
                    result["diagnostics"].append(f"{cell.workload_kind}: {redact(str(error), sensitive_values)}")
                    if resource is not None:
                        runner._salvage_artifacts(resource, cell.cell_id)
                finally:
                    teardown_ok = resource is None
                    if resource is not None:
                        try:
                            resource.cleanup()
                            teardown_ok = True
                        except Exception as error:
                            phase.update(cleanup_error=redact(str(error), sensitive_values))
                            if phase["status"] != "interrupted":
                                phase["status"] = "cleanup_failed"
                            result["status"] = "failed"
                            result["diagnostics"].append(
                                f"{cell.workload_kind} cleanup: {redact(str(error), sensitive_values)}"
                            )
                    diagnostics_ok = True
                    try:
                        if resource is not None:
                            _publish_probe_diagnostics(
                                resource.output_dir,
                                phase_dir,
                                lambda snapshot: redact_diagnostics(
                                    snapshot, sensitive_values, cell=cell, phase_dir=phase_dir
                                ),
                                campaign_root=root,
                                runtime_dir=resource.runtime_dir if plan.options.executor == "slurm" else None,
                            )
                    except Exception as error:
                        diagnostics_ok = False
                        phase["diagnostic_error"] = redact(str(error), sensitive_values)
                        if phase["status"] not in {"interrupted", "cleanup_failed", "publication_pending"}:
                            # A failed collection still needs its retained private
                            # delivery published and reclaimed on cleanup retry.
                            phase["status"] = "cleanup_failed"
                        if result["status"] != "interrupted":
                            result["status"] = "failed"
                        result["diagnostics"].append(
                            f"{cell.workload_kind} diagnostic sanitization: {phase['diagnostic_error']}"
                        )
                    try:
                        if diagnostics_ok:
                            phase["artifacts"] = _snapshot_probe_artifacts(root, phase_dir)
                            if phase["status"] == "publication_pending":
                                issue = _phase_capture_error(root, phase, phase["artifacts"])
                                if issue:
                                    phase["observation_error"] = issue
                                    result["status"] = "failed"
                                    result["diagnostics"].append(f"{cell.workload_kind}: {issue}")
                                    runner._atomic_json(index_path, index)
                                else:
                                    phase["status"] = "completed"
                    except (OSError, ValueError) as error:
                        diagnostics_ok = False
                        phase["capture_error"] = redact(str(error), sensitive_values)
                        if phase["status"] not in {"interrupted", "cleanup_failed"}:
                            phase["status"] = "publication_pending" if phase.get("collection_succeeded") else "failed"
                        if result["status"] != "interrupted":
                            result["status"] = "failed"
                        result["diagnostics"].append(f"{cell.workload_kind} evidence capture: {phase['capture_error']}")
                    if delivery_directory is not None and teardown_ok and diagnostics_ok:
                        try:
                            delivery_directory.cleanup()
                        except Exception as error:
                            phase.update(private_cleanup_error=redact(str(error), sensitive_values))
                            if phase["status"] != "interrupted":
                                phase["status"] = "cleanup_failed"
                            result["status"] = "failed"
                            result["diagnostics"].append(
                                f"{cell.workload_kind} delivery cleanup: {redact(str(error), sensitive_values)}"
                            )
                    if (
                        teardown_ok
                        and diagnostics_ok
                        and phase["status"] == "publication_pending"
                        and phase.get("observation_error")
                    ):
                        phase["status"] = "failed"
                    result["phases"][cell.workload_kind] = copy.deepcopy(phase)
                    if execute:
                        attempt["status"] = result["status"] if result["status"] != "completed" else "running"
                        runner._atomic_json(index_path, index)
            attempt.update(status=result["status"], completed_at=runner._utc_now())
            result["attempt_id"] = attempt_id
            if execute:
                runner._atomic_json(index_path, index)
    failed = sum(result["status"] == "failed" for result in results.values())
    status = "failed" if failed == len(results) else "partial" if failed else "completed" if execute else "preview"
    return {
        "status": status,
        "observations_path": str(root / "observations.json") if execute else None,
        "configurations": results,
    }
