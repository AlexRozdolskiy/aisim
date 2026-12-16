# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only validation of saved runtime observations, independent of timing data.

The supported allocation representation is one HBM pool shared by full-history,
sliding-window or fixed-state groups. Runtime mappings are evidence: the importer
rechecks raw geometry, configuration, physical views, and pool accounting itself.

vLLM 0.27/0.28 name the layers sharing each allocation slot (``shared_by``).
An explicit nonzero ``block_stride`` can place projected layer allocations in
one backing buffer. The declared page width, including padding, must fit the
stride, and ``offset + (num_blocks - 1) * block_stride + page_width`` must fit
the storage. Allocations on one storage must use the same stride; their repeated
page intervals must not overlap, except for aliases within one ``shared_by``.
Zero stride retains the unpacked, zero-offset, single-allocation storage rules.
vLLM 0.32 places a group's layers in one backing buffer at
``offset + layer * layer_stride + block * block_stride``; vLLM 0.33 uses its
separate audited hybrid mapping.

The transfer bytes of a cache group follow a modified port of the region rule of
the vLLM v0.33.0 NIXL connector (4ba787ec9959e566d3b587a796dff07673324da5),
Copyright contributors to the vLLM project, Apache-2.0. The comment above
``_transfer_shape_refusal`` names the source files, and THIRD_PARTY_NOTICES.md
holds the entry.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import re
from collections import Counter, deque
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any

from aisim_core.fpm_profile import FpmResourceProfile
from aisim_core.sdk.perf_database import load_system_spec
from aisim_core.sdk.utils import _attach_inferred_quant_fields

from . import runtime_evidence, runtime_memory
from .bundled_instrumentation import bundled_instrumentation
from .capabilities import bfloat16_kv_cache, checkpoint_fmha_quant_mode, has_checkpoint_fmha
from .config import PrefillSamplingProfile, collection_phases
from .model_capability import ResolvedModelConfig, _attach_modelopt_sidecar, kimi_k31_native_attention_backend
from .planner import BackendPolicy, FPMCell
from .runtime.fpm_memory_observer import (
    _LEGACY_SPECS,
    _MAMBA_MANAGER,
    _MAMBA_SPEC,
    _RING_MANAGER,
    _SPEC_MODULE,
    _WINDOW_SPECS,
    EXECUTION_SUPPORTED_VERSIONS,
    GROUPED_CACHE_RELEASE,
    GROUPED_CACHE_REVISION,
    HYBRID_EVIDENCE_VERSION,
    HYBRID_EVIDENCE_VERSIONS,
    NIXL_035_SOURCE_HASHES,
    NIXL_TRANSFER_SOURCE_HASHES,
    audited_release,
)
from .runtime_instrumentation import (
    OBSERVATION_SCHEMA,
    InstrumentationBundle,
    canonical_json,
    contained_file,
    load_instrumentation,
    read_json,
    read_json_snapshot,
    sha256_bytes,
    validate_sha256,
)
from .types import ParallelTopology

INDEX_SCHEMA = "aisimulate-runtime-observations/v1"
LAUNCH_SCHEMA = "aisimulate-runtime-probe-launch/v1"
_SEMANTICS = {
    "allocation": "shared_block_pool",
    "storage": "hbm",
    "retention": "full_or_window",
    "prefix_reuse": False,
    "offload": False,
    "speculative": False,
}
# Runtime versions whose allocation evidence uses the layer-strided plan. At vLLM
# 0.32.0 (5df63a7203cdb9328d824a27b682e77c7b9928be) v1/kv_cache_interface.py
# KVCacheTensor (L1409-L1429) replaced shared_by with layers/layer_stride, and
# v1/worker/utils.py:allocate_kv_cache (L564-L627) allocates one buffer of the
# common KVCacheTensor.size, binding each layer the 4D [B, H, N, C] view from
# v1/kv_cache_interface.py:create_kv_cache_views (L377-L441).
_LAYER_STRIDED_VERSIONS = frozenset({"0.32.0"})
# Both v0.32.0 GPU runners select kernel sizes in worker/utils.py and create views in kv_cache_interface.py.
_V032_GPU_ALLOCATOR_SOURCES = {
    "vllm/v1/worker/utils.py": "85b23497017e5db07ea8f3fa56807c44dd7dd269f1977031bd86acdadfb0b5ec",
    "vllm/v1/kv_cache_interface.py": "39ea5be3054f97238f81ba070ea661f1b5975a6268ced5f413d4a057ea449d4a",
}
_VIEW_FIELDS = ("shape", "stride_bytes", "element_size_bytes", "block_axis", "kernel_block_size_tokens")
# The released worker inherits its lifecycle hook, which calls the observer that records the raw KVCacheTensor plan.
_HYBRID_RAW_WRITER_IMPORTS = {
    "instrumentation.vllm_033": "059f68d424a47f87b22d91bfbbd7d20119acb49f5040d9ef047781a785074fc9",
    "instrumentation.hooks": "2323ea740d3c3c214bef01d52ed63908d16230f7d6d0876c9d59944d0e9f5d27",
}
# These observer revisions write the complete v0.33 allocation plan. The K3.1 adapter
# selects its own layout only on its pinned development version.
_HYBRID_RAW_OBSERVERS = {
    "773258f389fd224db43655a5088ac3888fd3512c43ce6032d0ca7c78eef07128",
    "8599bfd59f1b4fc93c98a354075b4fe7026c014003242fbe209c1d93c7225839",
    "1f4528a39d1797a18d46da3cf1be655ce4a98a9fa0afd92a23a27f9a114db116",
    "2c2c0605c441d5b8d0a44666aebc8ec00bd1063bf0e47c7e1dff58782c2e0a0f",
}


def _same(actual: Any, expected: Any, label: str) -> None:
    if canonical_json(actual) != canonical_json(expected):
        raise ValueError(f"runtime observation {label} mismatch")


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"runtime observation requires {label}")
    return value


def _nonnegative(value: Any, label: str) -> int:
    if type(value) is not int or not 0 <= value <= 2**53:
        raise ValueError(f"{label} must be a nonnegative integer no greater than 2**53")
    return value


def _positive(value: Any, label: str) -> int:
    return runtime_memory._positive(value, label)


def expected_ranks(topology: dict[str, int]) -> dict[str, list[dict[str, int]]]:
    """Derive rank coverage from explicit topology, never configuration labels."""
    if not isinstance(topology, dict) or set(topology) != {"tp", "pp", "dp", "moe_tp", "moe_ep", "cp"}:
        raise ValueError("runtime observations require complete explicit topology")
    for key, value in topology.items():
        _positive(value, f"topology.{key}")
    if topology["pp"] != 1 or topology["cp"] != 1:
        raise ValueError("runtime observation allocation supports PP1 and CP1")
    return {
        "workers": [
            {"dp_rank": dp, "tp_rank": tp, "pp_rank": 0} for dp in range(topology["dp"]) for tp in range(topology["tp"])
        ],
        "schedulers": [{"dp_rank": dp} for dp in range(topology["dp"])],
    }


def observation_rank(record: dict[str, Any], topology: dict[str, int]) -> tuple[str, int, int | None, int | None]:
    """Read the native rank identity shared by probe completion and import."""
    kind = record.get("kind")
    dp, tp, pp = (record.get(key) for key in ("dp_rank", "tp_rank", "pp_rank"))
    if type(dp) is not int or not 0 <= dp < topology["dp"]:
        raise ValueError("invalid observed DP rank")
    if kind == "worker":
        if type(tp) is not int or not 0 <= tp < topology["tp"] or type(pp) is not int or pp != 0:
            raise ValueError("invalid observed TP/PP rank")
    elif kind == "scheduler":
        if tp is not None or pp is not None:
            raise ValueError("duplicate or invalid observed scheduler rank")
    else:
        raise ValueError("runtime observation requires worker or scheduler role")
    return kind, dp, tp, pp


def _launch_cell(launch: dict[str, Any], phase: str) -> FPMCell:
    identity, collection, precision = (launch[key] for key in ("identity", "collection", "precision"))
    topology = launch["topology"]
    kind = identity.get("model_kind")
    if kind == "moe":
        if topology["moe_tp"] * topology["moe_ep"] != topology["tp"] * topology["dp"]:
            raise ValueError("runtime observation attention and MoE topology sizes disagree")
    elif kind != "dense" or any(topology[name] != 1 for name in ("dp", "moe_tp", "moe_ep")):
        raise ValueError("dense runtime observations require DP1 and MoE TP1/EP1")
    if identity.get("framework") != "vllm":
        raise ValueError("runtime observation currently requires a vLLM source mapping")
    for field in ("model", "model_revision", "framework_version", "gpu", "interconnect"):
        _text(identity.get(field), f"identity.{field}")
    for field in ("max_model_len", "max_num_batched_tokens", "max_num_seqs"):
        _positive(collection.get(field), f"collection.{field}")
    fraction = collection.get("gpu_memory_utilization")
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("GPU memory utilization must be finite and in (0, 1]")
    policy, size = collection.get("prefill_cudagraph_policy"), collection.get("max_prefill_cudagraph_size")
    if policy not in {"runtime", "explicit"} or (policy == "runtime" and size is not None):
        raise ValueError("runtime observation has an inconsistent prefill graph policy")
    if policy == "explicit":
        _positive(size, "explicit prefill graph size")
    if collection.get("async_scheduling", False) is not False:
        raise ValueError("runtime observation requires synchronous scheduling")
    if precision.get("enable_eplb", False) is not False or precision.get("enable_wideep", False) is not False:
        raise ValueError("runtime observation does not support EPLB or wide-EP allocations")
    if precision.get("comm_quant_mode") != "half":
        raise ValueError("runtime observation requires the collector half communication identity")
    for field in ("gemm_quant_mode", "fmha_quant_mode", "kvcache_quant_mode"):
        _text(precision.get(field), f"precision.{field}")
    validate_sha256(launch["model_config"]["sha256"], "model configuration")
    _text(launch["deployment"].get("image"), "exact runtime image")
    return FPMCell(
        cell_id="runtime-observation",
        workload_kind=phase,
        topology=ParallelTopology(**launch["topology"]),
        weight_quantization=precision["gemm_quant_mode"],
        kv_cache_dtype=precision["kvcache_quant_mode"],
        backend_policy=BackendPolicy("runtime-observation", {}, {}, aic_fields=precision),
        gemm_quant_mode=precision["gemm_quant_mode"],
        moe_quant_mode=precision.get("moe_quant_mode"),
        fmha_quant_mode=precision["fmha_quant_mode"],
        comm_quant_mode=precision["comm_quant_mode"],
    )


def _artifact(root: Path, reference: dict[str, Any]) -> tuple[Path, str]:
    path = contained_file(root, reference["path"])
    digest = validate_sha256(reference["sha256"], "runtime artifact")
    if sha256_bytes(path.read_bytes()) != digest:
        raise ValueError(f"runtime artifact hash mismatch: {reference['path']}")
    return path, digest


def _source_files(launch: dict[str, Any]) -> dict[str, str]:
    source_files = launch["model_config"].get("source_files", {})
    if not isinstance(source_files, dict) or source_files.keys() - {"hf_quant_config.json"}:
        raise ValueError("model configuration source files must name the adjacent hf_quant_config.json")
    for name, digest in source_files.items():
        validate_sha256(digest, f"model configuration source {name}")
    return source_files


def _staged_checkpoint(root: Path, references: list[Any], launch: dict[str, Any], kv_cache_dtype: str):
    """The checkpoint-native FMHA label of the model configuration that a phase staged.

    The finalization recheck and the collection verifier validate saved evidence when the launch path can be gone, so
    the configuration comes from hash-bound copies. runtime_probe.stage_runtime_instrumentation writes model-config.json
    and each declared sidecar into every probe and collection phase, and the phase lists them with their digests. The
    collector's loader reads the copy and merges the hf_quant_config.json beside it, so that sidecar must be declared.
    A staged hf_quant_config.json that the launch does not declare is refused on purpose: the probe stages only declared
    sidecars, so such a file does not belong to the launch.
    """
    sources = _source_files(launch)
    staged: dict[str, list[tuple[Path, str]]] = {"model-config.json": [], "hf_quant_config.json": []}
    for reference in references:
        name = PurePosixPath(reference["path"]).name
        if name in staged:
            staged[name].append((contained_file(root, reference["path"]), validate_sha256(reference["sha256"], name)))
    if len(staged["model-config.json"]) != 1:
        raise ValueError(
            f"runtime phase must stage exactly one model-config.json, found {len(staged['model-config.json'])}"
        )
    path, digest = staged["model-config.json"][0]
    if digest != launch["model_config"]["sha256"]:
        raise ValueError("staged model-config.json differs from the launch model configuration SHA-256")
    sidecar = path.parent / "hf_quant_config.json"
    if "hf_quant_config.json" not in sources:
        if staged["hf_quant_config.json"] or sidecar.exists() or sidecar.is_symlink():
            raise ValueError("staged hf_quant_config.json is not declared in model_config.source_files")
    elif sidecar not in {item for item, _ in staged["hf_quant_config.json"]}:
        raise ValueError("declared hf_quant_config.json is not staged beside model-config.json")
    elif any(value != sources["hf_quant_config.json"] for _, value in staged["hf_quant_config.json"]):
        raise ValueError("staged hf_quant_config.json differs from its declared SHA-256")
    raw = read_json(path, expected_sha256=digest)
    payload = raw
    if "hf_quant_config.json" in sources:
        if len(staged["hf_quant_config.json"]) != 1:
            raise ValueError("frozen phase has ambiguous model configuration sources: hf_quant_config.json")
        quant = read_json(sidecar, expected_sha256=sources["hf_quant_config.json"])
        payload = _attach_modelopt_sidecar(copy.deepcopy(raw), quant)
    config = ResolvedModelConfig(payload, source_kind="explicit", source_reference=str(path)).effective_payload
    _attach_inferred_quant_fields(config)
    # The architecture as the runtime probe takes it.
    return raw, checkpoint_fmha_quant_mode(config, (config.get("architectures") or [None])[0], kv_cache_dtype)


def _validate_hardware(hardware: dict[str, Any], identity: dict[str, Any]) -> None:
    system = identity["gpu"]
    family = system.split("_", 1)[0]
    if system == "rtx_pro_6000_server":
        family = "rtx pro 6000"
    elif not re.fullmatch(r"(?:a100|h100|h200|b200|b300|gh200|gb200|gb300|l40s|l4)(?:_sxm|_pcie)?", system):
        raise ValueError("runtime hardware lacks a supported device-family mapping")
    spec = load_system_spec(system, systems_paths=str(files("aisim_core") / "systems"))
    expected_sm = spec.get("gpu", {}).get("sm_version")
    actual_name = _text(hardware.get("device_name"), "hardware device name")
    if (
        hardware.get("gpu") != system
        or hardware.get("sm") != expected_sm
        or not re.search(r"(?<![a-z0-9])" + re.escape(family) + r"(?![a-z0-9])", actual_name.lower())
    ):
        raise ValueError("observed hardware device family or SM differs from the packaged system")
    if identity.get("sm") is not None and hardware["sm"] != identity["sm"]:
        raise ValueError("observed GPU SM differs from the selected hardware")


def _deployed_model_path(launch: dict[str, Any]) -> str:
    deployment = launch["deployment"]
    model_cache = deployment.get("model_cache")
    if not model_cache:
        return launch["identity"]["model"]
    if deployment.get("executor") != "kubernetes":
        raise ValueError("model_cache checkpoint mapping requires the Kubernetes executor")
    parts = _text(model_cache, "deployment.model_cache").split(":")
    if len(parts) > 3 or not parts[0]:
        raise ValueError("model_cache must be NAME[:MOUNT[:SUBPATH]] with a non-empty PVC name")
    # Match entry._load_generator_overrides and runner._cell_generator_overrides:
    # a cache-only PVC preserves the public model; mount + subpath select the
    # actual --model path while the served model name keeps its public identity.
    mount = parts[1] if len(parts) > 1 else ""
    subpath = parts[2] if len(parts) > 2 else ""
    if not mount and not subpath:
        return launch["identity"]["model"]
    if not mount or not subpath:
        raise ValueError("model_cache checkpoint mapping requires both mount and subpath")
    relative = PurePosixPath(subpath)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("model_cache checkpoint subpath must be relative without '..'")
    return str(PurePosixPath(mount) / relative)


def _matches_model_path(observed: Any, launch: dict[str, Any]) -> bool:
    expected = _deployed_model_path(launch)
    if observed == expected:
        return True
    revision = launch["identity"]["model_revision"]
    # vLLM 0.27.0 engine/arg_utils.py:EngineArgs.__post_init__ resolves HF
    # identifiers to local snapshots in offline mode. Bind that spelling to
    # the exact repo and immutable revision; never alias explicit local paths.
    if (
        not isinstance(observed, str)
        or expected != launch["identity"]["model"]
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?", expected) is None
        or "--" in expected
        or ".." in expected
        or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None
    ):
        return False
    path = PurePosixPath(observed)
    return (
        path.is_absolute()
        and ".." not in path.parts
        and path.parts[-3:] == ("models--" + expected.replace("/", "--"), "snapshots", revision)
    )


def _checkpoint_config(
    launch: dict[str, Any], *, root=None, references=None, phase_dir=None, fallback_artifacts=None
) -> dict[str, Any]:
    if root is None:
        from .runtime_probe import _model_config_bytes

        return json.loads(_model_config_bytes(launch["model_config"])["model-config.json"])
    config = launch["model_config"]
    contents = {}
    for name, expected in {"model-config.json": config["sha256"], **_source_files(launch)}.items():
        matches = [ref for ref in references if PurePosixPath(ref["path"]).name == name]
        if len(matches) > 1:
            raise ValueError(f"frozen phase has ambiguous model configuration sources: {name}")
        if matches:
            path, digest = _artifact(root, matches[0])
            _same(digest, expected, f"frozen model configuration source {name}")
        else:
            # Phase-local staged inputs are independently bound by the launch
            # hash even when absent from the observation artifact index.
            relative = str((phase_dir / name).relative_to(root))
            path = contained_file(root, relative)
            if fallback_artifacts is not None:
                fallback_artifacts.append({"path": relative, "sha256": expected})
        contents[name] = read_json(path, expected_sha256=expected)
    return contents["model-config.json"]


def _validate_record(
    record: dict[str, Any],
    *,
    launch: dict[str, Any],
    bundle: InstrumentationBundle,
    binding: dict[str, str],
    cell: FPMCell,
    checkpoint_fmha: str | None,
    checkpoint_config: dict[str, Any] | None = None,
    formal_collection: bool = False,
) -> dict[str, Any]:
    """Validate one rank record of a phase.

    ``checkpoint_fmha`` is the checkpoint-native FMHA label of the phase's staged model configuration. It is None for
    a bfloat16 KV cache and for a KV-cache dtype without an AIC mode, whose FMHA precision is the observed compute
    dtype. A bfloat16 KV cache takes the label bfloat16.
    """
    if record.get("schema_version") != OBSERVATION_SCHEMA:
        raise ValueError("unsupported runtime observation schema")
    for name, value in binding.items():
        _same(record.get(name), value, name)
    _same(record.get("identity"), launch["identity"], "model/hardware identity")
    _same(record.get("launch"), launch, "effective launch settings")
    validate_sha256(record.get("model_config_sha256"), "observed model configuration")
    _same(record["model_config_sha256"], launch["model_config"]["sha256"], "loaded model configuration hash")
    source_files = _source_files(launch)
    _same(record.get("model_config_source_files", {}), source_files, "loaded model configuration source hashes")
    _same(
        record.get("runtime"),
        {**bundle.manifest["runtime"], "image": launch["deployment"]["image"]},
        "runtime build/source",
    )
    # Grouped observations require an exact audited release.
    version = record["runtime"]["version"]
    if version == GROUPED_CACHE_RELEASE and not runtime_memory._hybrid_evidence(record.get("cache")):
        raise ValueError("vLLM 0.35.0 requires grouped probe evidence")
    if runtime_memory._hybrid_evidence(record.get("cache")) and version not in HYBRID_EVIDENCE_VERSIONS:
        raise ValueError(
            f"hybrid cache evidence requires vLLM {HYBRID_EVIDENCE_VERSION}; the record names vLLM {version}"
        )
    if record.get("unresolved_fields") != [] or record.get("error"):
        raise ValueError(
            f"runtime observation has unresolved fields: {record.get('unresolved_fields')}: {record.get('error')}"
        )
    kind = record.get("kind")
    if kind not in {"worker", "scheduler"}:
        raise ValueError("runtime observation requires worker or scheduler role")
    from .runtime_k31 import LAYOUT, is_audited_runtime

    cache = record.get("cache")
    if not isinstance(cache, dict):
        raise ValueError("runtime observation cache must be an object")
    if cache.get("allocation_layout") == LAYOUT and not is_audited_runtime(record.get("runtime")):
        raise ValueError("K3.1 native cache mapping requires the exact audited runtime source map")
    lifecycle = record.get("lifecycle", {})
    if not isinstance(lifecycle, dict):
        raise ValueError("runtime observation lifecycle must be an object")
    if lifecycle.get("cache_initialized") is not True:
        raise ValueError("cache initialization lifecycle evidence is missing")
    if kind == "worker":
        if (
            lifecycle.get("measurement") != "after_warmup"
            or lifecycle.get("warmup_completed") is not True
            or lifecycle.get("capture_completed") is not True
        ):
            raise ValueError("worker warmup and graph capture completion evidence is missing")
        hardware = record.get("hardware", {})
        if not isinstance(hardware, dict):
            raise ValueError("runtime observation hardware must be an object")
        _validate_hardware(hardware, launch["identity"])
        total = _positive(hardware.get("total_memory_bytes"), "hardware memory bytes")
        if _positive(record["cache"]["available_cache_bytes"], "profiled cache allowance") > total:
            raise ValueError("profiled cache allowance exceeds physical device memory")
    elif lifecycle.get("measurement") != "scheduler_initialized":
        raise ValueError("scheduler initialization lifecycle evidence is missing")
    collection = launch["collection"]
    native_layout = record["cache"].get("allocation_layout") == LAYOUT
    observed_config = record.get("resolved_config", {})
    observed_model = observed_config.get("model_config", {}) if isinstance(observed_config, dict) else {}
    native_architecture = isinstance(observed_model, dict) and observed_model.get("architectures") == [
        "KimiK31ForConditionalGeneration"
    ]
    if native_layout and not native_architecture:
        raise ValueError("K3.1 native cache mapping requires the observed KimiK31ForConditionalGeneration architecture")
    config = runtime_memory._validate_config(
        record,
        cell,
        context=collection["max_model_len"],
        tokens=collection["max_num_batched_tokens"],
        sequences=collection["max_num_seqs"],
        fraction=float(collection["gpu_memory_utilization"]),
    )
    if native_architecture:
        if not is_audited_runtime(record.get("runtime")) or record["cache"].get("allocation_layout") != LAYOUT:
            raise ValueError("K3.1 initialization requires the exact audited runtime and native cache mapping")
        if (
            config["cache_config"].get("enable_prefix_caching") is not False
            or config["cache_config"].get("mamba_cache_mode") != "none"
        ):
            raise ValueError("K3.1 initialization requires native mamba none and prefix caching disabled")
        if (formal_collection or binding.get("collector_attempt_id") is not None) and config["cache_config"].get(
            "mamba_ssm_cache_dtype"
        ) not in {"auto", "float32"}:
            # Formal collection renders --mamba-ssm-cache-dtype float32.
            # Standalone observations may still describe verified BF16 state.
            # The native tensor checks independently bind auto to effective FP32.
            raise ValueError("K3.1 formal collection requires effective float32 recurrent state")
        if kind == "worker":
            from .runtime_k31 import moe_precision

            # Use the hash-bound checkpoint config, independently of the
            # worker's model-tree enumeration. All downstream consumers
            # revalidate this record before admitting its precision evidence.
            if checkpoint_config is None:
                checkpoint_config = _checkpoint_config(launch)
            moe_precision(record.get("initialized_moe"), model_config=checkpoint_config)
    if launch["identity"]["model_kind"] == "moe":
        parallel = config["parallel_config"]
        enabled = parallel["enable_expert_parallel"]
        if type(enabled) is not bool:
            raise ValueError("observed expert topology requires a Boolean expert-parallel setting")
        # vLLM .27/.28 fused_moe/config.py:FusedMoEParallelConfig.make flattens
        # attention TP and DP (supported PCP1). EP owns whole experts; partial
        # simultaneous expert TP/EP is not represented by this source mapping.
        width = parallel["tensor_parallel_size"] * parallel["data_parallel_size"]
        expert_axes = (1, width) if enabled else (width, 1)
        if (cell.topology.moe_tp, cell.topology.moe_ep) != expert_axes:
            raise ValueError("observed expert topology differs from the selected MoE TP/EP axes")
    if config.get("speculative_config") is not None or config.get("kv_transfer_config") is not None:
        raise ValueError("speculative or transferred cache semantics are unsupported")
    model = config["model_config"]
    # The observer hashes the loaded config.json only for the auto and hf formats
    # (runtime/instrumentation/observer.py:78-80). Each scheduler's resolved model settings must equal the worker's
    # (runtime_memory._validate_scheduler_config).
    if (
        kind == "worker"
        and runtime_memory._hybrid_evidence(record["cache"])
        and model.get("config_format", "auto") not in ("auto", "hf")
    ):
        raise ValueError(f"loaded config format requires another source mapping: {model['config_format']}")
    if kind == "worker" and (native_architecture or runtime_memory._hybrid_evidence(record["cache"])):
        runtime_evidence._check_hf_overrides(record)
    if not _matches_model_path(model.get("model"), launch):
        raise ValueError("observed model path differs from the selected deployment")
    revision = launch["identity"]["model_revision"]
    if revision not in (model.get("revision"), model.get("loaded_config_commit_hash")):
        raise ValueError("observed model revision differs from the selected model")
    runtime_memory._validate_revision(config, revision)
    _validate_attention_backend(record, launch, config)
    observed = runtime_memory._dtype(model.get("dtype"))
    if checkpoint_fmha is None:
        if cell.fmha_quant_mode not in {"half", "bfloat16"} or observed != cell.fmha_quant_mode:
            raise ValueError("FMHA precision lacks a supported observed compute-dtype mapping")
        if bfloat16_kv_cache(cell.kv_cache_dtype) and cell.fmha_quant_mode != "bfloat16":
            raise ValueError(
                f"FMHA precision {cell.fmha_quant_mode!r} differs from 'bfloat16', the collection label of KV-cache "
                f"dtype {cell.kv_cache_dtype!r}"
            )
    elif observed not in {"half", "bfloat16"}:
        raise ValueError("FMHA precision lacks a supported observed compute-dtype mapping")
    elif cell.fmha_quant_mode != checkpoint_fmha:
        # Collection labels this KV cache's FMHA with the checkpoint-native mode and refuses a profile with another one.
        raise ValueError(
            f"FMHA precision {cell.fmha_quant_mode!r} differs from the checkpoint-native {checkpoint_fmha!r} "
            f"for KV-cache dtype {cell.kv_cache_dtype!r}"
        )
    # The raw launch config is independent corroboration of the envelope.
    if model.get("enforce_eager") is not collection.get("enforce_eager", False):
        raise ValueError("runtime graph eager setting differs from the reviewed launch")
    if (
        (binding["phase"] == "prefill" or launch.get("worker_type") is not None)
        and collection["prefill_cudagraph_policy"] == "explicit"
        and not model["enforce_eager"]
    ):
        sampling = PrefillSamplingProfile.build(
            max_isl=collection["max_num_batched_tokens"],
            max_batch_size=collection["max_num_seqs"],
            max_cudagraph_capture_size=collection["max_prefill_cudagraph_size"],
        )
        # Historical launches apply this to prefill only; explicit serving
        # roles apply their accepted configuration to every exercised phase.
        # Backend-dependent
        # worker mode downgrades are checked against the scheduler separately;
        # they do not authorize a different initial capture list or maximum.
        initial = runtime_memory._validate_graph(
            record.get("initial_compilation_config", config["compilation_config"])
            if kind == "worker"
            else config["compilation_config"],
            eager=model["enforce_eager"],
            tokens=collection["max_num_batched_tokens"],
        )
        if (
            initial["cudagraph_capture_sizes"] != list(sampling.cudagraph_capture_sizes)
            or initial["max_cudagraph_capture_size"] != sampling.max_cudagraph_capture_size
        ):
            raise ValueError("initialized explicit prefill graph captures differ from the reviewed launch")
    graph_settings = {
        name: collection[name]
        for name in ("cudagraph_mode", "cudagraph_capture_sizes", "max_cudagraph_capture_size")
        if collection.get(name) is not None
    }
    if graph_settings:
        if launch.get("worker_type") is None:
            raise ValueError("reviewed CUDA graph settings require an explicit serving role")
        if "cudagraph_capture_sizes" in graph_settings:
            graph_settings.setdefault("max_cudagraph_capture_size", max(graph_settings["cudagraph_capture_sizes"]))
        runtime_memory.validate_requested_graph(record, config, graph_settings)
    if native_layout and kind == "worker":
        from .runtime_k31 import validate_attention_assignments

        environment = {
            item["name"]: item["value"]
            for item in launch["deployment"].get("extra_env") or ()
            if item["name"] == "VLLM_SSM_CONV_STATE_LAYOUT" and "value" in item
        }
        validate_attention_assignments(
            record,
            model_config=checkpoint_config,
            conv_state_layout=environment.get("VLLM_SSM_CONV_STATE_LAYOUT", "SD"),
        )
    return config


def _validate_attention_backend(record: dict, launch: dict, config: dict) -> None:
    """Bind public policy to observed native names without changing row identity."""
    requested = launch["precision"].get("attention_backend", "auto")
    if requested in (None, "auto"):
        return
    architectures = config.get("model_config", {}).get("architectures")
    architecture = architectures[0] if isinstance(architectures, list) and len(architectures) == 1 else None
    native = kimi_k31_native_attention_backend(architecture, requested)
    if native is None:
        if record.get("attention_backend") != requested:
            raise ValueError("runtime observation lacks the selected attention backend evidence")
        return
    attention = config.get("attention_config", {})
    if attention.get("backend") != native or attention.get("indexer_kv_dtype") != "fp8":
        raise ValueError("runtime observation lacks the selected native K3.1 attention configuration")
    # Pinned FlashMLASparseBackend.supported_dtypes contains only BF16.
    if native == "FLASHMLA_SPARSE" and runtime_memory._dtype(config.get("model_config", {}).get("dtype")) != "bfloat16":
        raise ValueError("native K3.1 FlashMLA requires BF16 compute")
    # Schedulers record resolved configuration; only workers own initialized
    # attention groups. Rank-complete worker evidence is required by the importer.
    if record.get("kind") == "scheduler":
        return
    # Pinned sparse backend supports_compute_capability contracts: FlashInfer
    # TRTLLM requires SM10x; FlashMLA supports SM9x and SM10x. Only workers
    # own GPUs and emit hardware observations.
    sm = record.get("hardware", {}).get("sm")
    supported_majors = {10} if native == "FLASHINFER_MLA_SPARSE" else {9, 10}
    if type(sm) is not int or sm // 10 not in supported_majors:
        raise ValueError("selected native K3.1 attention backend does not support the observed GPU SM")
    observed = record.get("attention_backend")
    names = [observed] if isinstance(observed, str) else observed
    # The pinned image's get_name() implementations report these auxiliary
    # KDA/indexer groups alongside DSA; neither is an alternative DSA backend.
    auxiliary = {"KIMI_K3_KDA", "DEEPSEEK_V32_INDEXER"}
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) for name in names)
        or len(names) != len(set(names))
        or native not in names
        or set(names) - {native} - auxiliary
    ):
        raise ValueError("runtime observation lacks the selected native K3.1 attention backend evidence")


def _validate_import_binding(record: dict, expected: dict, bundle: InstrumentationBundle) -> None:
    """Recheck actual runtime imports without importing any campaign code."""
    evidence = record.get("instrumentation_binding")
    if not isinstance(evidence, dict) or evidence.get("status") != "verified" or evidence.get("error"):
        raise ValueError("runtime observation lacks verified instrumentation imports")
    if (
        not isinstance(expected, dict)
        or set(expected) != {"schema_version", "loader_sha256"}
        or expected.get("schema_version") != "aisimulate-runtime-instrumentation-imports/v1"
    ):
        raise ValueError("unsupported runtime instrumentation import binding")
    validate_sha256(expected.get("loader_sha256"), "runtime instrumentation loader")
    for name, value in expected.items():
        _same(evidence.get(name), value, f"instrumentation import {name}")
    for name in ("attempt_id", "configuration", "phase", "bundle_sha256"):
        _same(evidence.get(name), record.get(name), f"instrumentation import {name}")
    _same(evidence.get("expected_bundle_sha256"), bundle.sha256, "instrumentation expected bundle")
    _same(evidence.get("files"), bundle.files, "runtime instrumentation file hashes")
    _positive(evidence.get("pid"), "instrumentation import process ID")
    _text(evidence.get("hostname"), "instrumentation import hostname")
    cpu = record.get("cpu_affinity_observation")
    if isinstance(cpu, dict):
        for name in ("pid", "hostname"):
            if cpu.get(name) is not None:
                _same(evidence[name], cpu[name], f"instrumentation import process {name}")
    root = PurePosixPath(_text(evidence.get("root"), "runtime instrumentation root"))
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("runtime instrumentation root must be an absolute normalized path")
    imports = evidence.get("imports")
    if not isinstance(imports, dict) or not imports:
        raise ValueError("runtime instrumentation import evidence is empty")
    for module, imported in imports.items():
        if not isinstance(module, str) or not isinstance(imported, dict):
            raise ValueError("runtime instrumentation module evidence must be an object")
        filename = imported.get("file")
        if (
            not isinstance(filename, str)
            or filename not in bundle.files
            or filename
            not in (
                module.replace(".", "/") + ".py",
                module.replace(".", "/") + "/__init__.py",
            )
        ):
            raise ValueError("runtime instrumentation module is not a declared bundle source")
        _same(imported.get("sha256"), bundle.files[filename], "imported instrumentation source")
        path = PurePosixPath(_text(imported.get("path"), "imported instrumentation path"))
        if path != root / filename:
            raise ValueError("runtime instrumentation module origin contradicts its declared source")
    field = "worker_class" if record["kind"] == "worker" else "scheduler_class"
    classes = evidence.get("classes")
    if not isinstance(classes, dict):
        raise ValueError("runtime instrumentation classes must be an object")
    _same(classes.get(field), bundle.manifest[field], "imported instrumentation class")
    if bundle.manifest[field].rsplit(".", 1)[0] not in imports:
        raise ValueError("runtime instrumentation class module was not observed")


def _validate_alias_ownership(views: list[tuple[dict[str, Any], int, int]], count: int) -> None:
    """Prove disjoint pool-block ownership for the union of aliased views.

    Each view comes with its kernel blocks per pool block and the kernel blocks from one pool block to the next:
    the same number, unless a vLLM 0.33.0 kernel-block view has a larger stride.
    """
    ownership, block_span = None, 0
    periodic = True
    for view, ratio, pages in views:
        axis = view["block_axis"]
        strides = view["stride_bytes"]
        step = pages * strides[axis]
        within = view["element_size_bytes"] + (ratio - 1) * strides[axis]
        planes: list[tuple[int, int]] = []
        for stride, dimension in sorted(
            (stride, dimension)
            for index, (stride, dimension) in enumerate(zip(strides, view["shape"], strict=True))
            if index != axis and dimension > 1
        ):
            if stride < step:
                within += (dimension - 1) * stride
            elif planes and stride == planes[-1][0] * planes[-1][1]:
                previous_stride, previous_dimension = planes.pop()
                planes.append((previous_stride, previous_dimension * dimension))
            else:
                planes.append((stride, dimension))
        # One pool block may contain several kernel blocks, and K/V planes may
        # enclose the block axis. Normalize those dimensions, including physical
        # permutations, before comparing which pool ID owns a byte. Matching
        # tensor-local bounds alone cannot establish this cross-layer property.
        mapping = (step, planes)
        # When outer planes start at whole-pool periods, a byte's owner is
        # floor((byte % (count * step)) / step), regardless of how many layers
        # a view covers. Smaller same-offset aliases can omit outer planes.
        # Keep the exact mapping proof for layouts without this periodicity.
        view_periodic = step > 0 and all(stride % (count * step) == 0 for stride, _dimension in planes)
        if (
            ownership is not None
            and mapping != ownership
            and (step != ownership[0] or not periodic or not view_periodic)
        ):
            raise ValueError("aliased tensors have incompatible pool block ownership")
        periodic = periodic and view_periodic
        ownership = mapping
        block_span = max(block_span, within)
    step, planes = ownership
    if block_span > step:
        raise ValueError("aliased pool block byte intervals overlap")
    span = (count - 1) * step + block_span
    for stride, dimension in planes:
        if stride < span:
            raise ValueError("aliased pool block planes overlap")
        span += (dimension - 1) * stride


def _view_shape(view: dict[str, Any]) -> tuple[list[int], list[int], int]:
    """Validate the shape, byte strides and element size of one physical view."""
    shape, strides = view.get("shape"), view.get("stride_bytes")
    item_size = _positive(view.get("element_size_bytes"), "tensor element bytes")
    if not isinstance(shape, list) or not shape or not isinstance(strides, list) or len(shape) != len(strides):
        raise ValueError("physical tensor shape and strides are incomplete")
    for dimension in shape:
        _positive(dimension, "tensor dimension")
    for value in strides:
        _nonnegative(value, "tensor byte stride")
        if value % item_size:
            raise ValueError("tensor byte strides must align to its element size")
    return shape, strides, item_size


def _view_offset(view: dict[str, Any]) -> int:
    offset = _nonnegative(view.get("storage_offset_bytes"), "tensor storage byte offset")
    if offset % _positive(view.get("element_size_bytes"), "tensor element bytes"):
        raise ValueError("tensor storage byte offset must align to its element size")
    return offset


def _view_extent(shape: list[int], strides: list[int], item_size: int, start: int, size: int) -> int:
    """The byte span of a view that starts at byte ``start`` of a ``size``-byte backing storage.

    Sufficient affine non-overlap check for the dense/permuted/strided views produced by the
    audited runtime; no enumeration of blocks.
    """
    span = item_size
    for byte_stride, dimension in sorted(zip(strides, shape, strict=True)):
        if dimension > 1:
            if byte_stride < span:
                raise ValueError("physical tensor dimensions overlap")
            span += (dimension - 1) * byte_stride
    if start + span > size:
        raise ValueError("physical tensor byte bounds exceed its backing storage")
    return span


def _check_element_size(item_size: int, precision: str) -> None:
    expected_item_size = {"bfloat16": 2, "half": 2, "fp8": 1}.get(precision)
    if expected_item_size is not None and item_size != expected_item_size:
        raise ValueError("tensor element size contradicts cache dtype")


# The element bytes of the vLLM 0.33.0 Mamba state dtypes. MambaStateDtypeCalculator gives every state the model
# dtype, a MambaDType choice (config/cache.py:175) or float32 (model_executor/layers/mamba/mamba_utils.py:53-150).
_STATE_DTYPE_BYTES = {"torch.float32": 4, "torch.float16": 2, "torch.bfloat16": 2}
# vLLM 0.33.0 views the indexer in its spec dtype (kv_cache_interface.py:467, :479-480) and pins torch 2.14.0
# (requirements/cuda.txt). The offline importer checks the recorded element width using str(dtype) and dtype.itemsize
# for that release's torch.dtype objects.
_INDEXER_DTYPE_BYTES = {
    **dict.fromkeys(
        (
            *(f"torch.int{bits}" for bits in range(1, 9)),
            *(f"torch.uint{bits}" for bits in range(1, 9)),
            "torch.bits1x8",
            "torch.bits2x4",
            "torch.bits4x2",
            "torch.bits8",
            "torch.bool",
            "torch.float4_e2m1fn_x2",
            "torch.float8_e4m3fn",
            "torch.float8_e4m3fnuz",
            "torch.float8_e5m2",
            "torch.float8_e5m2fnuz",
            "torch.float8_e8m0fnu",
            "torch.qint8",
            "torch.quint2x4",
            "torch.quint4x2",
            "torch.quint8",
        ),
        1,
    ),
    **dict.fromkeys(("torch.bfloat16", "torch.bits16", "torch.float16", "torch.int16", "torch.uint16"), 2),
    **dict.fromkeys(
        ("torch.bcomplex32", "torch.complex32", "torch.float32", "torch.int32", "torch.qint32", "torch.uint32"), 4
    ),
    **dict.fromkeys(("torch.complex64", "torch.float64", "torch.int64", "torch.uint64"), 8),
    "torch.complex128": 16,
}


def _indexer(spec: dict[str, Any]) -> bool:
    """The sparse MLA indexer, an MLAAttentionSpec with role INDEXER (vLLM 0.33.0 kv_cache_interface.py:737).

    It stores uint8 keys at every KV precision (models/glm5next/common/attention.py:260-262).
    """
    return (
        spec.get("spec_type") == "vllm.v1.kv_cache_interface.MLAAttentionSpec" and spec.get("cache_role") == "INDEXER"
    )


def _layer_views(
    name: str,
    entries: Any,
    storage_id: str,
    region: int,
    block_stride: int,
    count: int,
    size: int,
    group: dict[str, Any],
    precision: str,
    group_kernel: int,
) -> list[tuple[dict[str, Any], int, int]]:
    """Check the views of one vLLM 0.33.0 layer, of any rank with the block axis first.

    A layer views its pages as one tensor, or as one tensor per state that a Mamba layer
    cuts from its page (kv_cache_interface.py:418-482, mamba/abstract.py:28-42). Each view
    starts and ends inside the layer's page of a block, the views of one layer do not
    overlap there, and together they hold at most that page, because pages share bytes only
    for the same block ID in different groups. A block-outer block also holds the pages of
    the tensor's other layers.

    A layer of an attention group whose backend sets a kernel_block_size is bound to a view in kernel
    blocks (v1/worker/utils.py:460-473): kernel block j of block b is b * kernel_block_stride + j, so the
    view holds (count - 1) * stride + block // kernel of them, one kernel page apart (:419-430). With
    stride 0, vLLM binds the manager view, which holds count * (block // kernel) of them (:402-403).
    """
    spec = group["layer_specs"][name]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"physical layer views are missing: {name}")
    if any(not isinstance(view, dict) or view.get("storage_id") != storage_id for view in entries):
        raise ValueError("layer tensor aliases or offsets contradict the allocation plan")
    if any("kernel_block_stride" not in view for view in entries):
        raise ValueError(f"layer view lacks its kernel block stride: {name}")
    block = group["block_size_tokens"]
    # A Mamba layer keeps the group block, which both native runners also give its group (utils.py:677-679). vLLM
    # maps only a cache with more than one token per state (utils.py:404-411), so any other layer keeps the
    # runner's kernel block of its group and stride 0. Every view of one layer has one kernel block and stride.
    kernel = (entries[0].get("kernel_block_size_tokens"), entries[0]["kernel_block_stride"])
    tokens = spec.get("tokens_per_state")
    if spec.get("spec_type") == _MAMBA_SPEC:
        expected = (block, 0) if group_kernel == block else None
    elif kernel == (group_kernel, 0) or (
        runtime_memory._kernel_state_count(tokens, 1) == 0
        and type(kernel[0]) is int
        and kernel[0] > 0
        and group_kernel % kernel[0] == 0
    ):
        expected = kernel
    else:
        expected = (group_kernel, 0)
    if expected != kernel or any(
        (view.get("kernel_block_size_tokens"), view["kernel_block_stride"]) != kernel for view in entries
    ):
        raise ValueError(f"layer view kernel block contradicts its cache spec: {name}")
    views, intervals, dense = [], [], 0
    for view in entries:
        start = _view_offset(view) - region
        shape, strides, item_size = _view_shape(view)
        kernel = _positive(view.get("kernel_block_size_tokens"), "kernel block tokens")
        stride = _nonnegative(view["kernel_block_stride"], "kernel block stride")
        ratio = block // kernel
        layer = group.get("layer_classes", {}).get(name)
        # Stock indexers squeeze the head axis in [B, H, N, C] only when H is one.
        sparse_mla = (layer, spec.get("cache_role")) in {
            ("vllm.model_executor.layers.attention.mla_attention.MLAAttention", "SPARSE"),
            ("vllm.model_executor.models.deepseek_v2.DeepseekV32IndexerCache", "INDEXER"),
            ("vllm.models.glm5next.common.attention.Glm5NextIndexerCache", "INDEXER"),
        } and spec.get("spec_type") == _MLA_SPEC
        if sparse_mla:
            if len(entries) != 1 or len(shape) != 3 or shape[1] != runtime_memory._kernel_state_count(tokens, kernel):
                raise ValueError(f"layer view shape contradicts its sparse MLA kernel states: {name}")
        elif (
            layer == "vllm.models.glm5next.common.attention.Glm5NextTailCache"
            and (spec.get("spec_type") == _RING_SPEC or group.get("manager_type") == _RING_MANAGER)
            and (
                len(entries) != 1
                or len(shape) != 4
                or (shape[1], shape[2]) != (2, runtime_memory._kernel_state_count(tokens, kernel))
            )
        ):
            raise ValueError(f"layer view shape contradicts its tail-cache kernel states: {name}")
        if view.get("block_axis") != 0 or block % kernel:
            raise ValueError("kernel tensor block coverage contradicts pool block geometry")
        if stride and stride < ratio:
            raise ValueError("kernel block stride is below the kernel blocks of one block")
        # The kernel blocks from one pool block to the next.
        pages = stride or ratio
        if shape[0] != (count - 1) * pages + ratio or strides[0] * pages != block_stride:
            raise ValueError("kernel tensor block coverage contradicts pool block geometry")
        if kernel != group_kernel and stride == 0:
            raise ValueError(f"layer view kernel block contradicts its cache spec: {name}")
        _view_extent(shape, strides, item_size, region + start, size)
        within = item_size + (ratio - 1) * strides[0]
        within += sum((dimension - 1) * stride for dimension, stride in zip(shape[1:], strides[1:], strict=True))
        if not 0 <= start < spec["page_size_bytes"] or start + within > spec["page_size_bytes"]:
            raise ValueError(f"layer view lies outside the page of its layer: {name}")
        if group["kind"] == "attention" and not _indexer(spec):
            _check_element_size(item_size, precision)
        elif _indexer(spec) and (
            not isinstance(spec.get("dtype"), str) or _INDEXER_DTYPE_BYTES.get(spec["dtype"]) != item_size
        ):
            raise ValueError("tensor element size contradicts cache dtype")
        if sparse_mla and stride and strides[0] != shape[1] * strides[1]:
            raise ValueError(f"layer view stride contradicts its sparse MLA kernel states: {name}")
        intervals.append((start, start + within))
        dense += ratio * math.prod(shape[1:]) * item_size
        views.append((view, ratio, pages))
    intervals.sort()
    if any(end > following for (_, end), (following, _) in itertools.pairwise(intervals)):
        raise ValueError(f"views of one layer overlap inside the block: {name}")
    if spec.get("spec_type") == _MAMBA_SPEC:
        # bind_kv_cache cuts one view per state from the page, in the order of the spec's shapes and dtypes: the
        # block axis, then the state's shape (mamba/abstract.py:28-42, :76-78). The states fill the spec's real
        # page, and the page may pad it (kv_cache_interface.py:1116-1129).
        state = group["state"]
        shapes, dtypes = state.get("shapes"), state.get("dtypes")
        if (
            not isinstance(shapes, list)
            or not isinstance(dtypes, list)
            or not len(entries) == len(shapes) == len(dtypes)
            or any(
                view["shape"][1:] != shape
                or not isinstance(dtype, str)
                or view["element_size_bytes"] != _STATE_DTYPE_BYTES.get(dtype)
                for view, shape, dtype in zip(entries, shapes, dtypes, strict=True)
            )
            or type(state.get("real_page_size_bytes")) is not int
            or dense != state["real_page_size_bytes"]
        ):
            raise ValueError(f"layer views do not match the recorded state tensors: {name}")
        # Each state starts where the one before it ends, from the start of the layer's page, and is viewed
        # contiguously (mamba/abstract.py:34-41).
        offset = region
        for view, shape in zip(entries, shapes, strict=True):
            item = view["element_size_bytes"]
            if view["storage_offset_bytes"] != offset or view["stride_bytes"][1:] != [
                item * math.prod(shape[axis + 1 :]) for axis in range(len(shape))
            ]:
                raise ValueError(f"layer views do not match the recorded state tensors: {name}")
            offset += item * math.prod(shape)
    return views


def _layer_strided_views(
    allocations: list[Any],
    tensors: dict[str, Any],
    storages: dict[str, dict[str, Any]],
    layer_groups: dict[str, tuple[int, dict[str, Any]]],
    count: int,
    precision: str,
    kernels: list[int],
) -> None:
    """Check the vLLM 0.33.0 placement of every cache layer in one backing buffer.

    Block ``b`` of layer ``layers[l]`` starts at ``offset + l * layer_stride + b * block_stride``
    (kv_cache_interface.py:1475-1495). The last page of the last layer bounds the region in
    layer-outer and block-outer layouts. Tensors whose regions intersect overlay
    cache groups, which is sound because a block ID belongs to one group at a time (:1485-1487).
    The generic layouts start every group's tensors at byte 0 (v1/core/kv_cache_planning.py:706-732), so
    overlapping tensors may differ in offset and layer count. The overlap check therefore compares pages:
    two pages may share bytes only when they hold one block ID for layers of different groups.
    """
    if len(storages) != 1:
        raise ValueError("layer-strided cache allocations require one backing storage")
    ((storage_id, storage),) = storages.items()
    size = storage["size_bytes"]
    placements: list[tuple[list[str], int, int, int, int]] = []
    views: dict[str, list[tuple[dict[str, Any], int, int]]] = {}
    for allocation in allocations:
        if (
            not isinstance(allocation, dict)
            or allocation.get("storage_id") != storage_id
            or type(allocation.get("size")) is not int
            or allocation["size"] != size
        ):
            raise ValueError("allocation plan differs from actual backing storage")
        names = allocation.get("layers")
        # The observer writes a layer-strided allocation without shared_by (runtime/fpm_memory_observer.py,
        # _layer_strided_allocations).
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or name not in layer_groups for name in names)
            or len(set(names)) != len(names)
            or views.keys() & set(names)
            or "shared_by" in allocation
        ):
            raise ValueError("allocation plan has missing, duplicate or unknown layers")
        offset = _nonnegative(allocation.get("offset"), "allocation byte offset")
        layer_stride = _nonnegative(allocation.get("layer_stride"), "allocation layer stride")
        block_stride = _positive(allocation.get("block_stride"), "allocation block stride")
        page = max(layer_groups[name][1]["layer_specs"][name]["page_size_bytes"] for name in names)
        end = offset + (len(names) - 1) * layer_stride + (count - 1) * block_stride + page
        if page > block_stride or end > size:
            raise ValueError("allocation layers exceed their block stride or the backing storage")
        placements.append((names, offset, layer_stride, block_stride, end))
        for position, name in enumerate(names):
            region = offset + position * layer_stride
            group_id, group = layer_groups[name]
            views[name] = _layer_views(
                name, tensors[name], storage_id, region, block_stride, count, size, group, precision, kernels[group_id]
            )
    if views.keys() != layer_groups.keys():
        raise ValueError("allocation plan does not account for every layer and backing storage")
    pages = {name: layer_groups[name][1]["layer_specs"][name]["page_size_bytes"] for name in views}
    for first, second in itertools.combinations_with_replacement(range(len(placements)), 2):
        names, offset, layer_stride, block_stride, end = placements[first]
        others, other_offset, other_layer_stride, other_block_stride, other_end = placements[second]
        if not (offset < other_end and other_offset < end):
            continue
        if block_stride != other_block_stride:
            raise ValueError("aliased cache allocations must share one block stride")
        for position, name in enumerate(names):
            for other_position, other in enumerate(others):
                if first == second and other_position <= position:
                    continue
                # Page b of name and page b + d of other share bytes iff
                # -page(other) < delta + d * block_stride < page(name), for d in a contiguous range.
                delta = other_offset + other_position * other_layer_stride - offset - position * layer_stride
                low = max((-pages[other] - delta) // block_stride + 1, 1 - count)
                high = min(-((delta - pages[name]) // block_stride) - 1, count - 1)
                if low > high:
                    continue
                if (low, high) != (0, 0):
                    raise ValueError(f"cache pages of different block IDs overlap: {name}, {other}")
                if layer_groups[name][0] == layer_groups[other][0]:
                    raise ValueError(f"cache pages of one block overlap for layers of one group: {name}, {other}")
        _validate_alias_ownership([item for name in dict.fromkeys([*names, *others]) for item in views[name]], count)


def _physical_views(
    cache: dict[str, Any],
    scheduled: dict[str, Any],
    precision: str,
    runtime_version: str,
    record: dict[str, Any] | None = None,
    *,
    context: int | None = None,
    sequences: int | None = None,
    metadata_builders: int = 1,
    runtime_source_revision: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from .runtime_k31 import LAYOUT

    semantics = {**_SEMANTICS, "retention": "full_or_state"} if cache.get("allocation_layout") == LAYOUT else _SEMANTICS
    _same(cache.get("semantics"), semantics, "supported allocation semantics")
    accounting = runtime_memory.validate_shared_pool_accounting(cache, scheduled)
    count, page = accounting["num_blocks"], accounting["page_size_bytes"]
    pool = _text(cache.get("pool_id"), "pool identity")
    if scheduled.get("pool_id") != pool or scheduled.get("group_pool_ids") != [pool] * len(cache["groups"]):
        raise ValueError("worker and scheduler group-to-pool mapping disagrees")
    reserved = scheduled.get("permanent_reserved_block_ids")
    if (
        not isinstance(reserved, list)
        or any(type(value) is not int or not 0 <= value < count for value in reserved)
        or len(set(reserved)) != len(reserved)
        or len(reserved) != scheduled["reserved_blocks"]
        or scheduled["null_block_id"] not in reserved
    ):
        raise ValueError("scheduler permanent reservation IDs do not account for usable blocks")
    hybrid = runtime_memory._hybrid_evidence(cache)
    # A vLLM 0.33.0 scheduler reserves only the null block (runtime/instrumentation/observer.py _reservations).
    if hybrid and reserved != [scheduled["null_block_id"]]:
        raise ValueError("additional initialized reservations lack an audited permanent-reservation mapping")
    groups = runtime_memory._normalized_groups(cache, scheduled, page, context=context, backend_version=runtime_version)
    from .runtime_k31 import LAYOUT, LEGACY_SOURCE_REVISION, validate_views

    if cache.get("allocation_layout") == LAYOUT:
        if reserved != [scheduled["null_block_id"]]:
            raise ValueError("K3.1 native scheduler permits only the singleton null-block reservation")
        for group in cache["groups"]:
            if (
                group.get("pool_id") != pool
                or group.get("extra_retained_tokens") != 0
                or group.get("attention_chunk_size") is not None
            ):
                raise ValueError("K3.1 cache group pool or retention is unsupported")
        validate_views(
            cache,
            precision,
            count,
            page,
            context=context,
            sequences=sequences,
            metadata_builders=metadata_builders,
            verify_planner_slot=runtime_source_revision is not None
            and runtime_source_revision != LEGACY_SOURCE_REVISION,
        )
        # Pinned vLLM kv_cache_interface.py::max_memory_usage_bytes and
        # kv_cache_utils.py::check_enough_kv_cache_memory_available sum demand
        # once per shared-pool group. Uniform specs share a block table;
        # non-speculative Mamba mode none retains one page per request.
        demand = sum(
            group["blocks_per_request"]
            if group["kind"] == "state"
            else (context + group["block_size_tokens"] - 1) // group["block_size_tokens"]
            for group in groups
        )
        if accounting["initial_free_blocks"] < demand:
            raise ValueError(f"K3.1 native pool cannot hold one request at the reviewed context: needs {demand} blocks")
        return groups, accounting
    layer_groups = {}
    for group_id, group in enumerate(cache["groups"]):
        # _normalized_groups accepts every table class, but vLLM 0.27.0 and 0.28.0 records hold only the legacy ones.
        if not hybrid and group.get("spec_type") not in _LEGACY_SPECS:
            raise ValueError(f"unsupported runtime cache spec: {group.get('spec_type')!r}")
        if group.get("pool_id") != pool:
            raise ValueError("cache group references another pool")
        if (
            group.get("extra_retained_tokens") != 0
            or type(group.get("extra_retained_tokens")) is not int
            or group.get("attention_chunk_size") is not None
        ):
            raise ValueError("unsupported or unresolved extra/chunk cache retention")
        # A vLLM 0.33.0 uniform group can mix dtypes, so its layers are checked one by one. Only
        # attention layers store KV at the requested precision; the sparse MLA indexer is exempt.
        dtypes = (
            [
                group["layer_specs"][name].get("dtype")
                for name in group["layer_names"]
                if group["kind"] == "attention" and not _indexer(group["layer_specs"][name])
            ]
            if hybrid
            else [group.get("dtype")]
        )
        for dtype in dtypes:
            storage_dtype = runtime_memory._dtype(dtype)
            # vLLM 4bdc8a788d2e2ce9165d552b3d4d8b72604626bf
            # utils/torch_utils.py:STR_DTYPE_TO_TORCH_DTYPE stores FP8 as uint8,
            # also used by other packed formats. Only the independently validated
            # resolved cache precision establishes FP8; retain raw storage evidence.
            if storage_dtype != precision and not (storage_dtype == "torch.uint8" and precision == "fp8"):
                raise ValueError("cache group dtype contradicts requested KV precision")
        _positive(group.get("spec_page_size_bytes"), "cache spec page bytes")
        # The page of a vLLM 0.33.0 uniform group is the sum of its layer pages (kv_cache_interface.py:1319-1320). In
        # any other group, the spec of each layer is the group spec (runtime/fpm_memory_observer.py cache_groups).
        if hybrid:
            pages = [spec["page_size_bytes"] for spec in group["layer_specs"].values()]
            if any(
                page != group["spec_page_size_bytes"]
                for page in ([sum(pages)] if runtime_memory._uniform(group) else pages)
            ):
                raise ValueError(f"cache group page contradicts its layer specs: {group['layer_names']}")
        for name in group["layer_names"]:
            layer_groups[name] = (group_id, group)
    storages = {}
    for storage in cache["storages"]:
        key = _text(storage.get("storage_id"), "backing storage identity")
        if key in storages or storage["size_bytes"] % count:
            raise ValueError("duplicate storage identity or non-integral storage slot size")
        storages[key] = storage
    tensors = cache.get("layer_tensors")
    allocations = cache.get("tensor_allocations")
    if (
        not isinstance(tensors, dict)
        or set(tensors) != set(layer_groups)
        or not isinstance(allocations, list)
        or not allocations
    ):
        raise ValueError("physical layer tensor/allocation coverage is incomplete")
    if hybrid:
        # The runner's kernel block of every group, which the worker records before any view
        # (runtime/instrumentation/observer.py, _layer_views).
        runner = cache.get("model_runner")
        kernels = runner.get("kernel_block_sizes") if isinstance(runner, dict) else None
        if not isinstance(kernels, list) or len(kernels) != len(cache["groups"]):
            raise ValueError("initialized kernel block sizes do not cover every cache group")
        for kernel in kernels:
            _positive(kernel, "kernel block size")
        # The observer reads that list only from the two audited native runners
        # (runtime/instrumentation/observer.py, _layer_views).
        if runner.get("class") not in (
            "vllm.v1.worker.gpu_model_runner.GPUModelRunner",
            "vllm.v1.worker.gpu.model_runner.GPUModelRunner",
        ):
            raise ValueError(f"model runner has no audited cache mapping: {runner.get('class')}")
        _layer_strided_views(allocations, tensors, storages, layer_groups, count, precision, kernels)
        return groups, accounting
    if runtime_version in _LAYER_STRIDED_VERSIONS:
        covered, used_storage = _layer_strided_allocations(
            allocations,
            storages,
            tensors,
            layer_groups,
            count=count,
            precision=precision,
            stock_record=record if _check_v032_gpu_allocator(record, cache.get("model_runner")) else None,
        )
    else:
        covered, used_storage = _shared_slot_allocations(
            allocations, storages, tensors, layer_groups, count=count, precision=precision
        )
    if covered != set(layer_groups) or used_storage != set(storages):
        raise ValueError("allocation plan does not account for every layer and backing storage")
    return groups, accounting


def _allocation_storage(allocation: dict[str, Any], storages: dict[str, dict[str, Any]]) -> str:
    storage_id = allocation.get("storage_id")
    if (
        storage_id not in storages
        or allocation.get("size") != storages[storage_id]["size_bytes"]
        or type(allocation.get("size")) is not int
    ):
        raise ValueError("allocation plan differs from actual backing storage")
    return storage_id


def _allocation_layers(
    allocation: dict[str, Any], field: str, layer_groups: dict[str, Any], covered: set[str]
) -> list[str]:
    names = allocation.get(field)
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or name not in layer_groups for name in names)
        or len(set(names)) != len(names)
        or covered.intersection(names)
    ):
        raise ValueError("allocation plan has missing, duplicate or unknown layers")
    return names


def _affine_span(shape: list[int], strides: list[int], item_size: int) -> int:
    """Byte extent of a strided view; raises when two of its elements could overlap.

    Sufficient affine non-overlap check for the dense/permuted/strided views
    produced by the audited runtimes; no enumeration of blocks.
    """
    span = item_size
    for byte_stride, dimension in sorted(zip(strides, shape, strict=True)):
        if dimension > 1:
            if byte_stride < span:
                raise ValueError("physical tensor dimensions overlap")
            span += (dimension - 1) * byte_stride
    return span


def _checked_view(view: dict[str, Any], group: dict[str, Any], count: int, precision: str) -> tuple[int, int]:
    """Validate one layer view against its pool geometry; return its kernel ratio and byte span."""
    shape, strides = view.get("shape"), view.get("stride_bytes")
    item_size = _positive(view.get("element_size_bytes"), "tensor element bytes")
    if not isinstance(shape, list) or not shape or not isinstance(strides, list) or len(shape) != len(strides):
        raise ValueError("physical tensor shape and strides are incomplete")
    for dimension in shape:
        _positive(dimension, "tensor dimension")
    for value in strides:
        _nonnegative(value, "tensor byte stride")
        if value % item_size:
            raise ValueError("tensor byte strides must align to its element size")
    axis = _nonnegative(view.get("block_axis"), "tensor block axis")
    kernel = _positive(view.get("kernel_block_size_tokens"), "kernel block tokens")
    if (
        axis >= len(shape)
        or group["block_size_tokens"] % kernel
        or shape[axis] != count * (group["block_size_tokens"] // kernel)
    ):
        raise ValueError("kernel tensor block coverage contradicts pool block geometry")
    span = _affine_span(shape, strides, item_size)
    logical = math.prod(shape) * item_size
    if logical > count * group["spec_page_size_bytes"]:
        raise ValueError("tensor logical bytes exceed source cache spec page bytes")
    expected_item_size = {"bfloat16": 2, "half": 2, "fp8": 1}.get(precision)
    if expected_item_size is not None and item_size != expected_item_size:
        raise ValueError("tensor element size contradicts cache dtype")
    return group["block_size_tokens"] // kernel, span


def _shared_slot_allocations(
    allocations: list[dict[str, Any]],
    storages: dict[str, dict[str, Any]],
    tensors: dict[str, dict[str, Any]],
    layer_groups: dict[str, tuple[int, dict[str, Any]]],
    *,
    count: int,
    precision: str,
) -> tuple[set[str], set[str]]:
    """Validate projected layer allocations, with aliases declared only inside ``shared_by``."""
    covered: set[str] = set()
    used_storage: set[str] = set()
    intervals: dict[str, list[tuple[int, int]]] = {}
    packing: dict[str, int] = {}
    for allocation in allocations:
        if "layers" in allocation:
            raise ValueError("shared-slot allocation evidence cannot use the layer-strided plan")
        storage_id = _allocation_storage(allocation, storages)
        names = _allocation_layers(allocation, "shared_by", layer_groups, covered)
        if len({layer_groups[name][0] for name in names}) != len(names):
            raise ValueError("layers in one cache group cannot alias the same allocation slot")
        stride = _nonnegative(allocation.get("block_stride"), "allocation block stride")
        offset = _nonnegative(allocation.get("offset"), "allocation byte offset")
        slot = storages[storage_id]["size_bytes"] // count
        if not stride and (offset or storage_id in used_storage):
            raise ValueError("allocation has an unsupported packed stride or undeclared storage alias")
        if storage_id in packing and packing[storage_id] != stride:
            raise ValueError("packed and unpacked allocations alias one storage")
        packing[storage_id] = stride
        width = max(layer_groups[name][1]["spec_page_size_bytes"] for name in names)
        if width > (stride or slot):
            raise ValueError("allocation page bytes exceed the physical storage slot")
        if offset + (count - 1) * stride + width > storages[storage_id]["size_bytes"]:
            raise ValueError("allocation page bounds exceed the backing storage")
        for lower, upper in intervals.setdefault(storage_id, []):
            # Explicit strides also describe layer-outer buffers: each layer's
            # offset may span many pool blocks. Compare all repeating pages,
            # including padding, without enumerating the block count. Pages b
            # and b+d overlap iff -other_width < delta+d*stride < width.
            delta = lower - offset
            low = max((-(upper - lower) - delta) // stride + 1, 1 - count)
            high = min(-((delta - width) // stride) - 1, count - 1)
            if low <= high:
                raise ValueError("packed allocation page intervals overlap")
        intervals[storage_id].append((offset, offset + width))
        views = []
        for name in names:
            view = tensors[name]
            group = layer_groups[name][1]
            observed_offset = _view_offset(view)
            if view.get("storage_id") != storage_id or observed_offset != offset:
                raise ValueError("layer tensor aliases or offsets contradict the allocation plan")
            shape, strides, item_size = _view_shape(view)
            axis = _nonnegative(view.get("block_axis"), "tensor block axis")
            kernel = _positive(view.get("kernel_block_size_tokens"), "kernel block tokens")
            if (
                axis >= len(shape)
                or group["block_size_tokens"] % kernel
                or shape[axis] != count * (group["block_size_tokens"] // kernel)
            ):
                raise ValueError("kernel tensor block coverage contradicts pool block geometry")
            ratio = group["block_size_tokens"] // kernel
            if stride and (ratio != 1 or strides[axis] != stride):
                raise ValueError("packed kernel tensor block stride is unsupported")
            _view_extent(shape, strides, item_size, offset, storages[storage_id]["size_bytes"])
            logical = math.prod(shape) * item_size
            if logical > count * group["spec_page_size_bytes"]:
                raise ValueError("tensor logical bytes exceed source cache spec page bytes")
            if stride:
                within_page = item_size + sum(
                    (d - 1) * s for index, (d, s) in enumerate(zip(shape, strides, strict=True)) if index != axis
                )
                if within_page > group["spec_page_size_bytes"]:
                    raise ValueError("packed tensor exceeds its declared per-slot page interval")
            _check_element_size(item_size, precision)
            views.append((view, ratio, ratio))
        _validate_alias_ownership(views, count)
        covered.update(names)
        used_storage.add(storage_id)
    return covered, used_storage


def _validate_raw_cache_groups(record: dict[str, Any]) -> None:
    for group in record.get("raw_cache_config", {}).get("groups", []):
        if (
            group.get("host_resident", False) is not False
            or group.get("enable_kv_transfer", True) is not True
            or group.get("is_eagle_group", False) is not False
            or group.get("role", "default") not in ("DEFAULT", "default")
        ):
            raise ValueError("raw cache group contradicts the transferable GPU cache groups")


def _validate_raw_cache(worker: dict[str, Any]) -> None:
    """Check retained placement and match raw allocations to the bound GPU views."""
    binding = worker.get("instrumentation_binding", {})
    imports = binding.get("imports", {})
    complete_plan = (
        worker["runtime"]["version"] == HYBRID_EVIDENCE_VERSION
        and binding.get("status") == "verified"
        and binding["classes"]["worker_class"] == "instrumentation.vllm_033.ObservedWorker"
        and all(imports.get(module, {}).get("sha256") == sha for module, sha in _HYBRID_RAW_WRITER_IMPORTS.items())
        and imports.get("instrumentation.observer", {}).get("sha256") in _HYBRID_RAW_OBSERVERS
    )
    raw_config = worker.get("raw_cache_config", {})
    cache = worker["cache"]
    if any(row.get("host_resident", False) is not False for row in cache["tensor_allocations"]):
        raise ValueError("bound cache allocation contradicts GPU placement")
    if "tensor_allocations" not in raw_config:
        if complete_plan:
            raise ValueError("raw cache allocation plan is missing")
        return
    rows = raw_config["tensor_allocations"]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("raw cache allocation plan must be a list of allocations")
    if any(row.get("host_resident", False) is not False for row in rows):
        raise ValueError("raw cache allocation contradicts GPU placement")
    layered = (
        complete_plan
        or any("layer_specs" in group for group in cache["groups"])
        or any("layers" in row for row in (*cache["tensor_allocations"], *rows))
    )
    # Original shared-slot observers could emit an empty raw plan when no allocations were captured.
    if not layered and not rows:
        return
    owner, other = ("layers", "shared_by") if layered else ("shared_by", "layers")
    # shared_by lists aliases of one allocation; only layers has a physical position for each name.
    owner_key = tuple if layered else frozenset
    unmatched = {owner_key(row[owner]): row for row in cache["tensor_allocations"] if owner in row}
    fields = ("offset", "layer_stride", "block_stride", "size")
    anonymous = []
    for raw in rows:
        if other in raw or any(type(raw[field]) is not int for field in fields if field in raw):
            raise ValueError("raw cache allocation has invalid layer-strided geometry")
        if owner not in raw and not complete_plan:
            projection = {field: raw[field] for field in fields if field in raw}
            if not projection:
                raise ValueError("raw cache allocation lacks names or comparable geometry")
            anonymous.append(projection)
            continue
        names = raw.get(owner)
        if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
            raise ValueError("raw cache allocation lacks a valid layer list")
        if len(set(names)) != len(names):
            raise ValueError("raw cache allocation repeats a layer name")
        bound = unmatched.pop(owner_key(names), None)
        if bound is None or any(
            raw.get(field) != bound.get(field) for field in fields if complete_plan or field in raw
        ):
            raise ValueError("raw cache allocation contradicts the bound tensor allocation")
    if not _anonymous_allocations_match(anonymous, list(unmatched.values())):
        raise ValueError("raw cache allocation plan contradicts the bound tensor allocations")


def _anonymous_allocations_match(raw: list[dict], bound: list[dict]) -> bool:
    if len(raw) != len(bound):
        return False
    if not raw:
        return True
    fields = tuple(raw[0])
    if all(row.keys() == raw[0].keys() for row in raw):
        # The default _raw_cache(config) writer projects the same scalar fields from every row.
        return Counter(tuple(row[key] for key in fields) for row in raw) == Counter(
            tuple(row.get(key) for key in fields) for row in bound
        )
    # Different projections can overlap. Reassign earlier matches along an augmenting path
    # so a raw row's position never decides whether the saved allocation is valid.
    owners: dict[int, int] = {}
    assignments: dict[int, int] = {}
    for start in range(len(raw)):
        queue = deque([start])
        parent = {}
        free = None
        while queue and free is None:
            left = queue.popleft()
            for right, row in enumerate(bound):
                if right in parent or any(row.get(key) != value for key, value in raw[left].items()):
                    continue
                parent[right] = left
                if right not in owners:
                    free = right
                    break
                queue.append(owners[right])
        if free is None:
            return False
        while free is not None:
            left = parent[free]
            owners[free] = left
            free, assignments[left] = assignments.get(left), free
    return True


def _check_v032_gpu_allocator(record: dict | None, runner: Any) -> bool:
    if not record or not isinstance(runner, dict):
        return False
    sources = record["runtime"].get("source_files")
    if not isinstance(sources, dict) or any(
        sources.get(path) != digest for path, digest in _V032_GPU_ALLOCATOR_SOURCES.items()
    ):
        return False
    if runner.get("class") == "vllm.v1.worker.gpu_model_runner.GPUModelRunner":
        return (
            sources.get("vllm/v1/worker/gpu_model_runner.py")
            == "4cf95efe4ea8caa3110dcd231ff95ceb97e8136f5056e6bdd388300a484c4a81"
        )
    if (
        record["runtime"].get("version") != "0.32.0"
        or runner.get("class") != "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
        or sources.get("vllm/v1/worker/gpu/model_runner.py")
        != "5240fe8d62d403e466a4aa07a28fb7af5c0f1e9b9c3bb08c4003185bde461f87"
        or sources.get("vllm/v1/worker/gpu/attn_utils.py")
        != "4ff080ab9c815037b53daceae4bd4654b5e9077b02e534bfb86b40f2a0edbe82"
    ):
        return False
    # gpu/attn_utils.py:init_kv_cache selects HiSparse for any non-null config.
    # Its stock binding uses the common GPU allocator and requires an additional host tensor.
    stock_hisparse = (
        sources.get("vllm/v1/hisparse/binding.py") == "56cbcbaa9e4b7c92b00efd93c8e828aaaf8b0ac2936fad52fa653c277507bada"
    )
    attention = record.get("resolved_config", {}).get("attention_config")
    if isinstance(attention, dict) and "hisparse_config" in attention:
        if attention["hisparse_config"] is None:
            return True
        if stock_hisparse:
            raise ValueError("stock vLLM 0.32 HiSparse requires a host-resident cache allocation")
    return stock_hisparse


def _layer_strided_allocations(
    allocations: list[dict[str, Any]],
    storages: dict[str, dict[str, Any]],
    tensors: dict[str, dict[str, Any]],
    layer_groups: dict[str, tuple[int, dict[str, Any]]],
    *,
    count: int,
    precision: str,
    stock_record: dict[str, Any] | None,
) -> tuple[set[str], set[str]]:
    """vLLM 0.32 plan: layer ``layers[l]``'s block ``b`` starts at ``offset + l*layer_stride + b*block_stride``.

    At vLLM 0.32.0 v1/core/kv_cache_utils.py:get_kv_cache_config_from_groups
    (L1631-L1678) emits one tensor per same-spec layer set of one group, and
    every group starts from byte 0 ("Groups alias from byte 0"). Tensors at the
    same offset are aliasing groups and must agree on which pool block owns each
    byte. Tensors at different offsets must not overlap; vLLM interleaves them
    only for mixed-spec groups, which have no audited mapping here.
    """
    if len(storages) != 1:
        raise ValueError("vLLM 0.32 layer-strided allocations require one GPU backing storage")
    group_kernels = {}
    covered: set[str] = set()
    used_storage: set[str] = set()
    alias_sets: dict[tuple[str, int], list[tuple[int, dict[str, Any], int, int]]] = {}
    for allocation in allocations:
        if "shared_by" in allocation:
            raise ValueError("layer-strided allocation evidence cannot use the shared_by plan")
        storage_id = _allocation_storage(allocation, storages)
        if allocation.get("host_resident") is not False:
            raise ValueError("host-resident cache allocations are unsupported")
        names = _allocation_layers(allocation, "layers", layer_groups, covered)
        if len({layer_groups[name][0] for name in names}) != 1:
            raise ValueError("one layer-strided allocation must hold layers of one cache group")
        group_id, group = layer_groups[names[0]]
        layer_stride = _positive(allocation.get("layer_stride"), "allocation layer stride")
        block_stride = _positive(allocation.get("block_stride"), "allocation block stride")
        offset = _nonnegative(allocation.get("offset"), "allocation byte offset")
        first = tensors[names[0]]
        ratio, _span = _checked_view(first, group, count, precision)
        if len(first["shape"]) != 4 or first["block_axis"] != 0:
            raise ValueError("vLLM 0.32 layer-strided views require four dimensions with the block axis first")
        if stock_record is not None:
            kernels = stock_record["cache"]["model_runner"].get("kernel_block_sizes")
            kernel = first["kernel_block_size_tokens"]
            if group_kernels.setdefault(group_id, kernel) != kernel or (
                kernels is not None
                and (
                    not isinstance(kernels, list)
                    or len(kernels) != len(stock_record["cache"]["groups"])
                    or type(kernels[group_id]) is not int
                    or kernels[group_id] != kernel
                )
            ):
                raise ValueError("initialized kernel block size contradicts the recorded vLLM GPU view")
            if ratio > 1:
                _, heads, kernel_states, content = first["shape"]
                states, remainder = divmod(block_stride, heads * content * first["element_size_bytes"])
                raw_groups = stock_record.get("raw_cache_config", {}).get("groups", [])
                # A compressed spec stores floor(manager_states / ratio) states per kernel block.
                # A fixed-state spec stores one state for both block sizes.
                if (
                    block_stride > layer_stride
                    or block_stride != group["spec_page_size_bytes"]
                    or remainder
                    or (states // ratio != kernel_states and (states, kernel_states) != (1, 1))
                    or group.get("page_size_padded") is not None
                    or (group_id < len(raw_groups) and raw_groups[group_id].get("page_size_padded") is not None)
                ):
                    raise ValueError("kernel block splitting requires dense unpadded pages in the vLLM GPU allocation")
        for index, name in enumerate(names):
            view = tensors[name]
            observed_offset = _view_offset(view)
            if view.get("storage_id") != storage_id or observed_offset != offset + index * layer_stride:
                raise ValueError("layer tensor aliases or offsets contradict the allocation plan")
            if any(view.get(field) != first.get(field) for field in _VIEW_FIELDS):
                raise ValueError("layers of one layer-strided allocation have different physical views")
        axis, strides = first["block_axis"], first["stride_bytes"]
        # create_kv_cache_views divides the manager block stride evenly among
        # kernel blocks (kv_cache_interface.py L396-L414 at 0.32.0).
        if strides[axis] * ratio != block_stride:
            raise ValueError("layer tensor block stride contradicts the allocation plan")
        # The allocation as one [L, B, H, N, C] tensor: proves every layer page
        # of every block is disjoint and inside the backing storage for each
        # KVCacheLayout permutation (kv_cache_layout.py L23-L28 at 0.32.0),
        # including layouts whose block pages are not one contiguous run.
        whole = {
            "shape": [len(names), *first["shape"]],
            "stride_bytes": [layer_stride, *strides],
            "element_size_bytes": first["element_size_bytes"],
            "block_axis": axis + 1,
        }
        try:
            extent = _affine_span(whole["shape"], whole["stride_bytes"], whole["element_size_bytes"])
        except ValueError as error:
            raise ValueError("layer-strided allocation pages overlap") from error
        if offset + extent > storages[storage_id]["size_bytes"]:
            raise ValueError("physical tensor byte bounds exceed its backing storage")
        alias_sets.setdefault((storage_id, offset), []).append((group_id, whole, ratio, offset + extent))
        covered.update(names)
        used_storage.add(storage_id)
    ranges: dict[str, list[tuple[int, int]]] = {}
    for (storage_id, offset), members in alias_sets.items():
        if len({group_id for group_id, *_rest in members}) != len(members):
            raise ValueError("allocations of one cache group cannot alias the same bytes")
        _validate_alias_ownership([(whole, ratio, ratio) for _group, whole, ratio, _end in members], count)
        end = max(member[3] for member in members)
        for lower, upper in ranges.setdefault(storage_id, []):
            if offset < upper and lower < end:
                raise ValueError("layer-strided allocations at different offsets overlap")
        ranges[storage_id].append((offset, end))
    return covered, used_storage


def _prefix_caching_settings(cache: dict[str, Any], *, scheduler: bool, hybrid: bool) -> dict[str, Any] | None:
    """The prefix-caching settings that one vLLM 0.33.0 process recorded; None for other records.

    vLLM 0.27.0 and 0.28.0 records have no ``prefix_caching`` key. A campaign-local adapter can add one;
    the import reads it only when ``hybrid`` says that the phase holds vLLM 0.33.0 records. The scheduler
    adds its block size and hash block size (core/sched/scheduler.py:218, :348-350).
    """
    if not hybrid or "prefix_caching" not in cache:
        return None
    value = cache["prefix_caching"]
    keys = {"enable_prefix_caching", "mamba_cache_mode"} | ({"block_size", "hash_block_size"} if scheduler else set())
    if (
        not isinstance(value, dict)
        or set(value) != keys
        or type(value["enable_prefix_caching"]) is not bool
        or value["mamba_cache_mode"] not in {"none", "align", "all"}
    ):
        raise ValueError("runtime observation requires complete prefix-caching evidence")
    if value["mamba_cache_mode"] == "all":
        raise ValueError(runtime_memory._MAMBA_ALL_UNMODELED)
    if value["mamba_cache_mode"] == "align" and not value["enable_prefix_caching"]:
        raise ValueError("mamba_cache_mode align requires enable_prefix_caching=true")
    if scheduler:
        _positive(value["block_size"], "scheduler block size")
        _positive(value["hash_block_size"], "scheduler hash block size")
    return value


def _scheduler_hash_block_sizes(record: dict[str, Any]) -> list[Any]:
    """The hash block sizes that vLLM 0.33.0 can derive for a scheduler from its cache groups and cache settings.

    The engine core resolves the hash block size from the scheduler copies of the cache groups (engine/core.py:176-188,
    v1/core/kv_cache_utils.py:816-891). One group hashes in its own block size. Several groups hash in the scheduler
    block size, the LCM of their block sizes, when prefix caching is off or a Mamba group is outside align mode. A KV
    connector would give them finer hashes without prefix caching, but every accepted record has no
    kv_transfer_config. Otherwise several groups hash in prefix_match_unit tokens, or in the GCD of the block sizes of
    the groups that take part in prefix caching, or of every group when none does. Each of these cases gives one size.
    Each SlidingWindowMLASpec group takes part unless its spec replays a bounded window (kv_cache_interface.py:1015,
    :1027-1029). The record does not hold which groups replay. The groups that replay share one window, their
    sliding_window (core/sched/scheduler.py:302-313, kv_cache_interface.py:1031-1033), so the SlidingWindowMLASpec
    groups that stay out have one sliding_window, and each such choice gives one size. A group whose record holds no
    positive integer window may stay out with any window.
    """
    groups, settings = record["cache"]["groups"], record["resolved_config"]["cache_config"]
    blocks = [_positive(group["block_size_tokens"], "cache block size") for group in groups]
    if (
        len(groups) == 1
        or not settings.get("enable_prefix_caching")
        or any(
            group["spec_type"] == _MAMBA_SPEC and group["state"].get("mamba_cache_mode") != "align" for group in groups
        )
    ):
        return [math.lcm(*blocks)]
    if settings.get("prefix_match_unit") is not None:
        return [settings["prefix_match_unit"]]
    unknown = _SPEC_MODULE + "SlidingWindowMLASpec"
    caching = [
        block
        for block, group in zip(blocks, groups, strict=True)
        if group["spec_type"] not in {*runtime_memory._NO_PREFIX_CACHING_SPECS, unknown}
    ]
    # Each SlidingWindowMLASpec block with its window, None when the record holds no positive integer window.
    sliding = [
        (block, group.get("sliding_window"))
        for block, group in zip(blocks, groups, strict=True)
        if group["spec_type"] == unknown
    ]
    sliding = [(block, window if type(window) is int and window > 0 else None) for block, window in sliding]
    hashes = set()
    for out in {window for _, window in sliding if window is not None} or {None}:
        # Start from the GCD of the blocks of the groups that surely take part, with the groups of another window,
        # which is 0 without such a group. Each group that may stay out with window `out` may add its block to every
        # GCD so far, so the set holds the GCD of every choice of those groups, and it never holds more values than
        # there are distinct GCDs.
        choices = {math.gcd(*caching, *(block for block, window in sliding if window not in (None, out)))}
        for block, window in sliding:
            if window in (None, out):
                choices |= {math.gcd(value, block) for value in choices}
        hashes |= choices
    # Without a group in prefix caching, vLLM hashes in the GCD of every block.
    return sorted({math.gcd(*blocks) if value == 0 else value for value in hashes})


def _scheduler_hash_block_size_fits(record: dict[str, Any]) -> bool:
    """Whether vLLM 0.33.0 starts with the hash block size of a scheduler and its cache groups.

    The engine core resolves the block sizes before it builds the scheduler (engine/core.py:176-188). With several
    groups that hash in prefix_match_unit tokens or in a GCD, resolve_kv_cache_block_sizes raises unless two rules hold
    (v1/core/kv_cache_utils.py:885-917). The hash block size divides the block size of every group that takes part in
    prefix caching, or of every group when none does (:885-898). A GCD always does, so only a unit can break this rule.
    The cache-hit alignment is a multiple of every int tokens_per_state above 1 of a spec in prefix caching
    (:899-917). At the decode context parallel size of 1 that every accepted record has, the alignment is the hash
    block size when a Mamba group has a larger block, else the scheduler block size. The scheduler record holds the
    groups that vLLM reads, in which a uniform group keeps only its first inner spec (:1110-1116).

    A SlidingWindowMLASpec group takes part unless it replays a bounded window, which the record does not hold. The
    groups that replay share one window, their sliding_window (core/sched/scheduler.py:302-313,
    kv_cache_interface.py:1031-1033). So for one sliding_window, every such group with another window takes part, and
    one choice of the groups with that window must give the recorded hash block size and meet both rules. A group
    whose record holds no positive integer window may stay out with any window. With that hash block size, the
    alignment no longer depends on the choice. So every group that takes part must pass the same test: the hash block
    size divides its block, and the alignment is a multiple of its tokens per state. A group of that window that passes
    it may take part whatever the other groups do. Every such group keeps the GCD a multiple of the hash block size, so
    the choice with all of them gives the smallest GCD.

    With one group, vLLM raises when prefix_match_unit is neither None nor the block size times the decode context
    parallel size, a factor of 1 unless the spec is dcp_sharded (v1/core/kv_cache_utils.py:841-842), and prefix
    caching is on or a KV connector is set (v1/core/kv_cache_utils.py:840-858). The record
    shows every part of that rule: the decode context parallel size is 1, every accepted record has no
    kv_transfer_config, and the scheduler block size is that block size (:858). For one group, that block size is
    also the block of the group, because the engine core sets cache_config.block_size from the group blocks before it
    resolves the scheduler block (v1/engine/core.py:342-351, :163, :176-178).
    """
    cache, settings = record["cache"], record["resolved_config"]["cache_config"]
    groups, hash_block = cache["groups"], cache["hash_block_size"]
    if len(groups) == 1:
        return not settings.get("enable_prefix_caching") or settings.get("prefix_match_unit") in (
            None,
            cache["block_size"],
        )
    if not settings.get("enable_prefix_caching") or any(
        group["spec_type"] == _MAMBA_SPEC and group["state"].get("mamba_cache_mode") != "align" for group in groups
    ):
        return True
    partial = any(group["spec_type"] == _MAMBA_SPEC and group["block_size_tokens"] > hash_block for group in groups)
    alignment = hash_block if partial else cache["block_size"]

    def can_take_part(group: dict[str, Any]) -> bool:
        return group["block_size_tokens"] % hash_block == 0 and all(
            not isinstance(tokens, int) or tokens <= 1 or alignment % tokens == 0
            for tokens in (spec.get("tokens_per_state") for spec in group["layer_specs"].values())
        )

    unknown = _SPEC_MODULE + "SlidingWindowMLASpec"
    # Each SlidingWindowMLASpec group with its window, None when the record holds no positive integer window.
    windows = [(group, group.get("sliding_window")) for group in groups if group["spec_type"] == unknown]
    windows = [(group, window if type(window) is int and window > 0 else None) for group, window in windows]
    unit = settings.get("prefix_match_unit") is not None
    blocks = [group["block_size_tokens"] for group in groups]

    def fits(out: int | None) -> bool:
        caching = [
            group for group in groups if group["spec_type"] not in {*runtime_memory._NO_PREFIX_CACHING_SPECS, unknown}
        ] + [group for group, window in windows if window not in (None, out)]
        sliding = [
            group["block_size_tokens"] for group, window in windows if window in (None, out) and can_take_part(group)
        ]
        if caching:
            # The groups that surely take part meet both rules under every choice or under none. A unit is the hash
            # block size of every choice. Without one, the smallest GCD must be the hash block size.
            return all(can_take_part(group) for group in caching) and (
                unit or math.gcd(*(group["block_size_tokens"] for group in caching), *sliding) == hash_block
            )
        # Otherwise some of the groups that may stay out take part, or no group does and vLLM hashes every block.
        if unit:
            return bool(sliding) or all(block % hash_block == 0 for block in blocks)
        return math.gcd(*sliding) == hash_block or math.gcd(*blocks) == hash_block

    return any(fits(out) for out in {window for _, window in windows if window is not None} or {None})


def _phase_prefix_caching(
    phase: str, workers: dict[tuple[int, int], dict[str, Any]], schedulers: dict[int, dict[str, Any]]
) -> dict[str, Any] | None:
    """The prefix-caching evidence of one phase, on which every rank of the phase agrees.

    The hash block size comes from the scheduler. Every MambaSpec takes the mode of its cache
    config (mamba/abstract.py:83), so each Mamba state group reports the phase's mode. A vLLM
    0.33.0 record always carries the evidence. Every other record gives None.
    """
    label = f"{phase} prefix-caching settings across ranks"
    hybrid = any(runtime_memory._hybrid_evidence(record["cache"]) for record in workers.values())
    if hybrid and any("prefix_caching" not in record["cache"] for record in (*schedulers.values(), *workers.values())):
        raise ValueError("runtime observation requires complete prefix-caching evidence")
    settings = [
        _prefix_caching_settings(record["cache"], scheduler=True, hybrid=hybrid)
        for _, record in sorted(schedulers.items())
    ]
    for value in settings[1:]:
        _same(value, settings[0], label)
    scheduled = settings[0]
    shared = (
        None if scheduled is None else {key: scheduled[key] for key in ("enable_prefix_caching", "mamba_cache_mode")}
    )
    if scheduled is not None and scheduled["enable_prefix_caching"]:
        # Under VLLM_BATCH_INVARIANT, an attention layer of the TRITON_MLA or FLASHINFER backend turns prefix caching
        # off in the cache config of its own worker process (layers/attention/mla_attention.py:550-563,
        # layers/attention/attention.py:373-388), and the engine core keeps it on. Only a well-formed worker block gets
        # this text; every other shape of the worker evidence is left to _prefix_caching_settings.
        for _, record in sorted(workers.items()):
            value = record["cache"]["prefix_caching"]
            if (
                isinstance(value, dict)
                and set(value) == {"enable_prefix_caching", "mamba_cache_mode"}
                and value["enable_prefix_caching"] is False
                and value["mamba_cache_mode"] in ("none", "align")
            ):
                raise ValueError(
                    f"{phase} worker turned prefix caching off while its scheduler keeps it on; vLLM does this under "
                    "VLLM_BATCH_INVARIANT with the TRITON_MLA or FLASHINFER backend; run the probe without that "
                    "variable"
                )
    for _, record in sorted(workers.items()):
        _same(_prefix_caching_settings(record["cache"], scheduler=False, hybrid=hybrid), shared, label)
    if scheduled is None:
        return None
    for record in workers.values():
        for group in record["cache"]["groups"]:
            state = group.get("state")
            # A vLLM 0.33.0 record holds the mode of every MambaSpec, also inside a uniform group
            # (runtime/fpm_memory_observer.py _state). The scheduler copy of each group equals the worker group
            # (runtime_memory._normalized_groups), so it holds the mode too.
            if (
                hybrid
                and _MAMBA_SPEC in runtime_memory._spec_classes(group, group["layer_names"], hybrid)
                and "mamba_cache_mode" not in state
            ):
                raise ValueError(f"runtime state cache group lacks Mamba cache mode evidence: {group['layer_names']}")
            if group.get("kind") == "state" and isinstance(state, dict) and "mamba_cache_mode" in state:
                _same(state["mamba_cache_mode"], scheduled["mamba_cache_mode"], f"{phase} Mamba cache mode")
            # A MambaSpec takes the Mamba block size of its worker's cache config, which the worker resolves before it
            # builds the specs (mamba/abstract.py:72-91). Grouping keeps that block: the packed path never scales it
            # (v1/core/kv_cache_planning.py:914-1041), the other path pads a Mamba page rather than scale its block
            # (:380-389), and only HiddenStateCacheSpec layers scale every group block there (:1081-1110, :1179-1182).
            # Those layers serve hidden-state extraction through a KV connector (:1089-1090), and the probe refuses a
            # run with a KV transfer config.
            if (
                hybrid
                and _MAMBA_SPEC in runtime_memory._spec_classes(group, group["layer_names"], hybrid)
                and canonical_json(group["block_size_tokens"])
                != canonical_json(record["resolved_config"]["cache_config"].get("mamba_block_size"))
            ):
                raise ValueError(
                    f"cache group block size contradicts the resolved Mamba block size: {group['layer_names']}"
                )
    # Each process reads this evidence from the cache config that it resolved
    # (runtime/instrumentation/observer.py, _prefix_caching). The launch-setting comparisons leave those resolved
    # settings out, so the evidence must equal them.
    if hybrid:
        names = ("enable_prefix_caching", "mamba_cache_mode")
        for record in (*schedulers.values(), *workers.values()):
            resolved = record["resolved_config"]["cache_config"]
            if canonical_json([record["cache"]["prefix_caching"][name] for name in names]) != canonical_json(
                [resolved.get(name) for name in names]
            ):
                raise ValueError("runtime prefix-caching evidence contradicts the resolved cache settings")
        # The prefix-match unit is a launch argument that vLLM only reads afterwards (config/cache.py:203,
        # engine/arg_utils.py:2324, v1/core/kv_cache_utils.py:846, :890, mamba/abstract.py:126-127), and each process
        # gets a copy of one configuration, so a worker holds the unit of the scheduler of its DP rank.
        for (dp, _), record in sorted(workers.items()):
            if canonical_json(record["resolved_config"]["cache_config"].get("prefix_match_unit")) != canonical_json(
                schedulers[dp]["resolved_config"]["cache_config"].get("prefix_match_unit")
            ):
                raise ValueError("runtime prefix-match unit differs between scheduler and worker")
        # A scheduler copies its own block size and hash block size into the evidence
        # (runtime/instrumentation/observer.py, _prefix_caching).
        sizes = ("block_size", "hash_block_size")
        for record in schedulers.values():
            cache = record["cache"]
            if canonical_json([cache["prefix_caching"][name] for name in sizes]) != canonical_json(
                [cache.get(name) for name in sizes]
            ):
                raise ValueError("runtime prefix-caching evidence contradicts the scheduler block sizes")
            # The scheduler also records the mode of its resolved cache config
            # (runtime/fpm_memory_observer.py, scheduler_memory).
            if canonical_json(cache["prefix_caching"]["mamba_cache_mode"]) != canonical_json(
                cache.get("mamba_cache_mode")
            ):
                raise ValueError("runtime prefix-caching evidence contradicts the resolved cache settings")
            # The scheduler block size is the LCM of the block sizes of the scheduler's cache groups, which a decode
            # context parallel size of 1 leaves unscaled (v1/core/kv_cache_utils.py:860-863, engine/core.py:176-188).
            # The hash block size is one that vLLM can derive from those groups, and vLLM also refuses to start unless
            # it fits them (v1/core/kv_cache_utils.py:885-917).
            hash_blocks = {canonical_json(value) for value in _scheduler_hash_block_sizes(record)}
            if (
                cache["block_size"] != math.lcm(*(group["block_size_tokens"] for group in cache["groups"]))
                or canonical_json(cache["hash_block_size"]) not in hash_blocks
                or not _scheduler_hash_block_size_fits(record)
            ):
                raise ValueError("scheduler block sizes contradict its cache groups")
    return {
        "enable_prefix_caching": scheduled["enable_prefix_caching"],
        "mamba_cache_mode": scheduled["mamba_cache_mode"],
        "hash_block_size_tokens": scheduled["hash_block_size"],
    }


# The vLLM 0.33.0 spec classes that vLLM's startup sizing counts as one block per request: the ring
# (kv_cache_interface.py:982-985).
_ONE_BLOCK_SPECS = frozenset({_SPEC_MODULE + "CircularBufferSpec"})


def _validate_startup_concurrency(record: dict[str, Any]) -> None:
    """Check the kv_cache_max_concurrency of a vLLM 0.33.0 scheduler against its cache groups.

    vLLM divides the pool blocks by the blocks that its startup sizing counts for one request at max_model_len in the
    scheduler's groups (v1/core/kv_cache_utils.py:1076-1087, v1/engine/core.py:335-352). It counts 2 + k + c blocks
    for a MambaSpec group in align mode and 1 + k in mode none (kv_cache_interface.py:1135-1141), so this check sees
    the align count that the steady blocks_per_request leaves out. It counts one block for the ring (:982-985).
    Every other class of SPEC_KINDS but the windowed ones is FullAttentionSpec or a subclass of it. For these it counts
    cdiv(max_model_len, block_size) blocks at the decode context parallel size of 1 that every accepted record has
    (:643-648). vLLM's count for a windowed group also covers the tokens in flight (:918-944), which this check does
    not model, so a layout with one keeps the other checks only.
    """
    cache = record["cache"]
    context = record["resolved_config"]["model_config"]["max_model_len"]
    blocks = 0
    for group in cache["groups"]:
        spec = group["spec_type"]
        if spec == _MAMBA_SPEC:
            state = group["state"]
            expected = state["num_speculative_blocks"] + (
                2 + state["num_prefill_checkpoint_blocks"] if cache["mamba_cache_mode"] == "align" else 1
            )
            startup = state.get("startup_blocks_per_request", expected)
            if type(startup) is not int or startup != expected:
                raise ValueError("runtime Mamba startup blocks_per_request contradicts its scheduler cache mode")
            blocks += startup
        elif spec in _ONE_BLOCK_SPECS or group.get("manager_type") == _RING_MANAGER:
            blocks += 1
        elif spec.removeprefix(_SPEC_MODULE) in _WINDOW_SPECS:
            return
        else:
            blocks += -(-context // group["block_size_tokens"])
    label = f"{record['phase']} scheduler of DP rank {record['dp_rank']}"
    concurrency = runtime_evidence.scheduler_concurrency(record, label)
    # vLLM keeps the quotient as a float. The tolerance covers its rounding, far below the change of one block.
    if not math.isclose(concurrency, cache["num_blocks"] / blocks, rel_tol=1e-9):
        raise ValueError(
            f"{label} records kv_cache_max_concurrency {concurrency!r}, which gives "
            f"{cache['num_blocks'] / concurrency:.3f} blocks per request, but its cache groups reserve {blocks}"
        )


def _mode_free(groups: list[dict[str, Any]], *, grouped_release: bool = False) -> list[dict[str, Any]]:
    """Cache groups without the parts of a state group that follow the prefix-caching mode.

    A Mamba block holds the hybrid block in align mode and max_model_len in none mode
    (models/config.py:763-787), and every MambaSpec records the mode (kv_cache_interface.py:1099).
    No layer spec field follows the block size, so the layer specs stay compared.
    """
    result = copy.deepcopy(groups)
    for group in result:
        if group.get("kind") == "state":
            group.pop("block_size_tokens", None)
            if isinstance(group.get("state"), dict):
                group["state"].pop("mamba_cache_mode", None)
                group["state"].pop("startup_blocks_per_request", None)
                if grouped_release:
                    group["state"].pop("num_prefill_checkpoint_blocks", None)
                    group["state"].pop("prefill_checkpoint_alignment", None)
            if grouped_release:
                group.pop("prefill_checkpoint_blocks", None)
                group.pop("prefill_checkpoint_alignment", None)
    return result


def _runtime_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Compare complete validated settings, excluding phase-local prefix caching."""
    return {
        **config,
        "cache_config": {key: value for key, value in config["cache_config"].items() if key != "enable_prefix_caching"},
    }


_TRANSFER_PHASE_REFUSAL = "the record comes from a probe phase without prefix caching"
_TRANSFER_VALUES_DIFFER = "the worker records of the phases with prefix caching give different values"
_TRANSFER_EVIDENCE_GAP = (
    "the record lacks a field that the transfer rule reads, or holds a value that the import does not know"
)
_TRANSFER_HYBRID_REFUSAL = f"the record holds no hybrid cache evidence of vLLM {HYBRID_EVIDENCE_VERSION}"
_TRANSFER_LAYOUT_REFUSAL = "the worker did not establish the DS convolution state layout required by NIXL"
_TRANSFER_SOURCE_REFUSAL = "the worker lacks matching hashes for the audited vLLM 0.33.0 NIXL transfer sources"
_TRANSFER_SPLIT_REFUSAL = "the NIXL DS convolution split is missing or contradicts the observed Mamba state"
_RING_SPEC = _SPEC_MODULE + "CircularBufferSpec"
_MLA_SPEC = _SPEC_MODULE + "MLAAttentionSpec"


# The bytes that the NIXL connector of vLLM 0.33.0 (4ba787ec9959e566d3b587a796dff07673324da5) reads for one block
# of each cache group on one TP rank, in a model with Mamba layers and a ring. A modified port of the region rule of
# vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py (bw below):
# https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py
# - A ring model registers its layers in the order of the manager views (bw:1573-1580). vLLM builds these views in
#   the order of the allocation plan (vllm/v1/worker/utils.py:598-627), which tensor_allocations of the record keeps.
# - In storage of whole block rows (bw:1670-1672), each layer gives one region at the address of its page in block
#   0, with the page as its length (bw:1646-1657 for a Mamba layer, bw:1716-1719 for every other layer).
# - Layers at one address share one region. An MLA layer sets its length, and a layer of another group gives it
#   the group ID -1 (bw:1747-1766). A Mamba layer marks an SSM region, and a ring layer a scratch region
#   (bw:1774-1786). The connector then sorts the scratch regions (bw:1820).
# - For one block, a ring group reads its scratch regions, every other attention group reads every region, and a
#   Mamba group reads its state bytes in every SSM region (bw:237-278). The state bytes are the two state tensors
#   without padding (vllm/distributed/kv_transfer/kv_connector/v1/ssm_conv_transfer_utils.py:155-156).
# The pinned worker and connector source establish further properties of this layout. Storage of
# whole block rows starts only with one kernel block for one manager block (bw:1611-1615, :1670-1672, :1720-1730),
# because vLLM never splits the block of a group whose layers share block rows (vllm/v1/worker/utils.py:663-675).
# A ring model accepts a tp_replicated state only in a group of one layer (bw:680-697). The connector asks for
# another layout only for a model without MLA (vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py:148-166).
# The worker separately verifies DS convolution layout and calls the pinned connector's native split for its actual
# Mamba specs (bw:699-720, ssm_conv_transfer_utils.py:127-208). The split must cover the observed state tensors.
# benchmarks/evidence/nixl-pd-transfer-bytes-20261117 holds the measured bytes and the region table of a live run.
def _transfer_shape_refusal(cache: dict[str, Any], runtime_version: str) -> str | None:
    """The text of the first transfer-writer condition that the cache does not meet, or None when it meets them all.

    After condition 1, layer specs or an allocation plan that lack a field of the rule give _TRANSFER_EVIDENCE_GAP,
    which is the text of no condition. After condition 5, a Mamba state of an unknown data type gives it too.
    """
    if not _hybrid_record(cache, runtime_version):
        return _TRANSFER_HYBRID_REFUSAL
    layers = _transfer_layers(cache)
    if isinstance(layers, str):
        return layers
    storages = cache.get("storages")
    strides = {allocation["block_stride"] for allocation in cache["tensor_allocations"]}
    if (
        not isinstance(storages, list)
        or len(storages) != 1
        or not isinstance(storages[0], dict)
        or len(strides) != 1
        or not _nonnegative_int(cache.get("num_blocks"))
        or storages[0].get("size_bytes") != cache["num_blocks"] * next(iter(strides))
    ):
        return "the cache is not one storage of whole block rows with one block stride"
    groups = cache["groups"]
    classes = [{group["layer_specs"][name]["spec_type"] for name in group["layer_names"]} for group in groups]
    mamba = [group for group, kinds in zip(groups, classes, strict=True) if kinds == {_MAMBA_SPEC}]
    if not mamba or {_RING_SPEC} not in classes:
        return "the cache groups hold no Mamba group or no ring group"
    if (
        {_MLA_SPEC} not in classes
        or any(kinds not in ({_MAMBA_SPEC}, {_RING_SPEC}, {_MLA_SPEC}) for kinds in classes)
        or any(group.get("sliding_window") is not None for group in groups)
    ):
        return (
            "the cache holds no MLA attention layer, a layer outside the Mamba and ring groups is no MLA attention "
            "layer, or a group holds a sliding window"
        )
    tensors = [_state_tensors(group.get("state")) for group in mamba]
    if (
        any(len(group["layer_names"]) < 2 for group in mamba)
        or any(tensor != tensors[0] for tensor in tensors)
        or tensors[0] is None
        or not all(isinstance(part, list) and len(part) == 2 for part in tensors[0])
    ):
        return "a Mamba group holds fewer than two layers, or the Mamba layers do not hold the same two state tensors"
    state = mamba[0]["state"]
    sizes = _state_sizes(state)
    if sizes is None:
        return _TRANSFER_EVIDENCE_GAP
    if _record_prefix_caching(cache) is not True:
        return _TRANSFER_PHASE_REFUSAL
    evidence = cache.get("nixl_transfer")
    if not isinstance(evidence, dict):
        return _TRANSFER_LAYOUT_REFUSAL
    if evidence.get("source_files") != NIXL_TRANSFER_SOURCE_HASHES:
        return _TRANSFER_SOURCE_REFUSAL
    if evidence.get("conv_state_layout") != "DS":
        return _TRANSFER_LAYOUT_REFUSAL
    if (
        "error" in evidence
        or canonical_json(evidence.get("conv_shape")) != canonical_json(state["shapes"][0])
        or canonical_json(evidence.get("state_bytes")) != canonical_json(sizes)
    ):
        return _TRANSFER_SPLIT_REFUSAL
    return None


def _hybrid_record(cache: dict[str, Any], runtime_version: str) -> bool:
    """Whether the record holds hybrid cache evidence of vLLM 0.33.0, which condition 1 requires."""
    return runtime_version == HYBRID_EVIDENCE_VERSION and runtime_memory._hybrid_evidence(cache)


def _record_prefix_caching(cache: dict[str, Any]) -> bool | None:
    """Whether the worker record comes from a probe phase with prefix caching, or None when it does not say."""
    phase = cache.get("prefix_caching")
    value = phase.get("enable_prefix_caching") if isinstance(phase, dict) else None
    return value if isinstance(value, bool) else None


def _transfer_outcome(cache: dict[str, Any], runtime_version: str) -> list[int] | str:
    """The transfer bytes of one worker record, or the text that explains their absence.

    A record without the evidence of condition 1 gives its text first. Then a record of a phase without prefix caching
    gives _TRANSFER_PHASE_REFUSAL before the other conditions, so that the merge of a role takes its value from the
    phases with prefix caching alone.
    """
    if runtime_version == GROUPED_CACHE_RELEASE:
        return _grouped_release_transfer(cache)
    if not _hybrid_record(cache, runtime_version):
        return _TRANSFER_HYBRID_REFUSAL
    if _record_prefix_caching(cache) is False:
        return _TRANSFER_PHASE_REFUSAL
    refusal = _transfer_shape_refusal(cache, runtime_version)
    return refusal if refusal is not None else _region_table_bytes(_nixl_region_table(cache))


def _nonnegative_int(value: Any) -> bool:
    """Whether a record value is an integer of zero or more."""
    return type(value) is int and value >= 0


def _grouped_release_transfer(cache: dict[str, Any]) -> list[int] | str:
    """Derive group-local bytes for block-row NIXL pull with matching TP."""
    if _record_prefix_caching(cache) is not True:
        return _TRANSFER_PHASE_REFUSAL
    evidence = cache.get("nixl_transfer", {})
    if not isinstance(evidence, dict) or evidence.get("source_files") != NIXL_035_SOURCE_HASHES:
        return "the worker lacks matching hashes for the audited vLLM 0.35.0 NIXL transfer sources"
    layers = _transfer_layers(cache)
    if isinstance(layers, str):
        return layers
    storages = cache.get("storages", [])
    strides = {item["block_stride"] for item in cache["tensor_allocations"]}
    if (
        len(storages) != 1
        or len(strides) != 1
        or storages[0]["size_bytes"] != cache["num_blocks"] * next(iter(strides))
    ):
        return "vLLM 0.35.0 transfer sizing requires whole block rows in one storage"
    row_stride = next(iter(strides))
    widths = []
    for group in cache["groups"]:
        names = group["layer_names"]
        state = group.get("state", {})
        if group["manager_type"] == _MAMBA_MANAGER:
            if evidence.get("conv_state_layout") != "DS":
                return _TRANSFER_LAYOUT_REFUSAL
            sizes = _state_sizes(state)
            if (
                sizes is None
                or "error" in evidence
                or evidence.get("conv_shape") != state["shapes"][0]
                or evidence.get("state_bytes") != sizes
            ):
                return _TRANSFER_SPLIT_REFUSAL
            widths.append(len(names) * sum(sizes))
        else:
            # The connector can register alternate kernel-row layouts. Price only
            # a contiguous page per layer, with one kernel block per manager block.
            for name in names:
                _, spec = layers[name]
                views = cache["layer_tensors"][name]
                if len(views) != 1 or views[0].get("kernel_block_size_tokens") != group["block_size_tokens"]:
                    return "vLLM 0.35.0 transfer sizing requires one kernel block per manager block"
                view = views[0]
                # NIXL checks cache[0].is_contiguous(). A permuted page can
                # occupy contiguous bytes and still register the whole row.
                width = view["element_size_bytes"]
                for size, stride in reversed(list(zip(view["shape"][1:], view["stride_bytes"][1:], strict=True))):
                    if size > 1 and stride != width:
                        return "vLLM 0.35.0 transfer sizing requires a contiguous payload for each layer page"
                    width *= size
                if (
                    view.get("kernel_block_stride") != 0
                    or view["stride_bytes"][0] != row_stride
                    or width != spec["page_size_bytes"]
                ):
                    return "vLLM 0.35.0 transfer sizing requires a contiguous payload for each layer page"
            widths.append(sum(layers[name][1]["page_size_bytes"] for name in names))
    return widths


def _transfer_layers(cache: Any) -> dict[str, tuple[int, dict[str, Any]]] | str:
    """The group index and the spec of each layer of a cache, or the refusal text for its layer specs or allocations."""
    groups = cache.get("groups") if isinstance(cache, dict) else None
    allocations = cache.get("tensor_allocations") if isinstance(cache, dict) else None
    if not isinstance(groups, list) or not isinstance(allocations, list) or not allocations:
        return _TRANSFER_EVIDENCE_GAP
    layers: dict[str, tuple[int, dict[str, Any]]] = {}
    for index, group in enumerate(groups):
        specs = group.get("layer_specs") if isinstance(group, dict) else None
        if not isinstance(specs, dict):
            # A hybrid record holds the spec of every layer (runtime_memory._hybrid_evidence).
            return _TRANSFER_HYBRID_REFUSAL
        names = group.get("layer_names")
        if not isinstance(names, list) or not names:
            return _TRANSFER_EVIDENCE_GAP
        for name in names:
            if not isinstance(name, str):
                return _TRANSFER_EVIDENCE_GAP
            spec = specs.get(name)
            if spec is None:
                return _TRANSFER_HYBRID_REFUSAL
            if (
                not isinstance(spec, dict)
                or not isinstance(spec.get("spec_type"), str)
                or not _nonnegative_int(spec.get("page_size_bytes"))
                or name in layers
            ):
                return _TRANSFER_EVIDENCE_GAP
            layers[name] = (index, spec)
    for allocation in allocations:
        if (
            not isinstance(allocation, dict)
            or not all(_nonnegative_int(allocation.get(key)) for key in ("offset", "layer_stride", "block_stride"))
            or not isinstance(allocation.get("layers"), list)
            or any(not isinstance(name, str) for name in allocation["layers"])
        ):
            return _TRANSFER_EVIDENCE_GAP
    return layers


def _state_tensors(state: Any) -> tuple[Any, Any] | None:
    """The shapes and the data types of the state tensors of a Mamba group, or None without a state."""
    return (state.get("shapes"), state.get("dtypes")) if isinstance(state, dict) else None


def _state_sizes(state: Any) -> list[int] | None:
    """The bytes of each of the two state tensors of a Mamba group, or None without two known state tensors."""
    shapes, dtypes = _state_tensors(state) or (None, None)
    if (
        not isinstance(shapes, list)
        or not isinstance(dtypes, list)
        or len(shapes) != 2
        or len(dtypes) != 2
        or any(not isinstance(shape, list) or not all(_nonnegative_int(size) for size in shape) for shape in shapes)
        or any(not isinstance(dtype, str) or dtype not in _STATE_DTYPE_BYTES for dtype in dtypes)
    ):
        return None
    return [math.prod(shape) * _STATE_DTYPE_BYTES[dtype] for shape, dtype in zip(shapes, dtypes, strict=True)]


def _nixl_region_table(cache: dict[str, Any]) -> dict[str, Any]:
    """The region table of the vLLM 0.33.0 NIXL connector for a ring model with Mamba layers in whole block rows.

    For another cache the result is not the connector's table. It is empty without the layer specs or the allocation
    plan, or without a Mamba group with two known state tensors.
    """
    layers = _transfer_layers(cache)
    if isinstance(layers, str):
        return {}
    groups = cache["groups"]
    mamba = [
        group
        for group in groups
        if {group["layer_specs"][name]["spec_type"] for name in group["layer_names"]} == {_MAMBA_SPEC}
    ]
    sizes = _state_sizes(mamba[0].get("state")) if mamba else None
    if sizes is None:
        return {}
    addresses: list[int] = []
    lengths: list[int] = []
    group_ids: list[int] = []
    names: list[str] = []
    ssm: list[int] = []
    scratch: list[int] = []
    for allocation in cache["tensor_allocations"]:
        for position, name in enumerate(allocation["layers"]):
            if name not in layers:  # The connector skips a layer without a spec (bw:1587-1594).
                continue
            group, spec = layers[name]
            kind, page = spec["spec_type"], spec["page_size_bytes"]
            address = allocation["offset"] + position * allocation["layer_stride"]
            if address in addresses:
                region = addresses.index(address)
                if kind == _MLA_SPEC:
                    lengths[region] = page
                if group_ids[region] != group:
                    group_ids[region] = -1
            else:
                region = len(addresses)
                addresses.append(address)
                lengths.append(page)
                group_ids.append(group)
                names.append(name)
            marks = ssm if kind == _MAMBA_SPEC else scratch if kind == _RING_SPEC else None
            if marks is not None and region not in marks:
                marks.append(region)
    return {
        "num_regions": len(addresses),
        "physical_blocks_per_logical": 1,
        "group_spec_types": [
            group["layer_specs"][group["layer_names"][0]]["spec_type"].removeprefix(_SPEC_MODULE) for group in groups
        ],
        "block_len_per_layer": lengths,
        "region_group_ids": group_ids,
        "region_names": names,
        "ssm_region_indices": ssm,
        "scratch_region_indices": sorted(scratch),
        "mamba_ssm_size": sizes,
    }


def _region_table_bytes(table: dict[str, Any]) -> list[int]:
    """The bytes that one block of each cache group reads from the regions of a region table."""
    lengths = table.get("block_len_per_layer", [])
    values = []
    for kind in table.get("group_spec_types", []):
        if kind == _MAMBA_SPEC.removeprefix(_SPEC_MODULE):
            values.append(len(table["ssm_region_indices"]) * sum(table["mamba_ssm_size"]))
        elif kind == _RING_SPEC.removeprefix(_SPEC_MODULE):
            values.append(sum(lengths[region] for region in table["scratch_region_indices"]))
        else:
            values.append(sum(lengths))
    return values


def _merged_transfer_bytes(outcomes: list[list[int] | str]) -> list[int] | str:
    """The transfer bytes of a role from the outcomes of its worker records, or the text that explains their absence."""
    left = [outcome for outcome in outcomes if outcome != _TRANSFER_PHASE_REFUSAL]
    if not left:
        return _TRANSFER_PHASE_REFUSAL
    texts = [outcome for outcome in left if isinstance(outcome, str)]
    if texts:
        return texts[0]
    if any(outcome != left[0] for outcome in left):
        return _TRANSFER_VALUES_DIFFER
    return left[0]


def _configuration(
    root: Path,
    label: str,
    saved: dict[str, Any],
    launch: dict[str, Any],
    *,
    phase: str | None = None,
    attempt_id: str | None = None,
    collector_binding: dict[str, str] | None = None,
) -> dict[str, Any]:
    _same(saved.get("launch"), launch, "reviewed configuration launch")
    ranks = expected_ranks(launch["topology"])
    attempts = saved.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("configuration has no runtime probe attempts")
    ids = [_text(attempt.get("attempt_id"), "attempt identity") for attempt in attempts]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate runtime probe attempt identity")
    active = saved.get("active_attempt_id")
    if active not in ids:
        raise ValueError("configuration requires an explicit active attempt identity")
    if phase is not None:
        _same(active, attempt_id, "selected phase attempt identity")
    attempt = attempts[ids.index(active)]
    bundle_path = contained_file(root, attempt["bundle"]["manifest"])
    identity = launch["identity"]
    bundle = load_instrumentation(
        bundle_path,
        expected_version=identity.get("runtime_framework_version"),
    )
    _same(bundle.sha256, attempt["bundle"].get("sha256"), "instrumentation bundle hash")
    if not bundle.manifest.get("source_notes") or not bundle.manifest["runtime"].get("source_files"):
        raise ValueError("runtime source mapping requires hashed source_notes and runtime.source_files")
    bulk_import = phase is None
    runtime_version = bundle.manifest["runtime"]["version"]
    release = audited_release(runtime_version, EXECUTION_SUPPORTED_VERSIONS)
    if release == GROUPED_CACHE_RELEASE:
        stock = bundled_instrumentation(GROUPED_CACHE_RELEASE)
        if stock is None or bundle.manifest["runtime"] != stock.manifest["runtime"]:
            raise ValueError(f"vLLM 0.35.0 grouped import requires the audited source map at {GROUPED_CACHE_REVISION}")
    from .runtime_k31 import LEGACY_SOURCE_REVISION, is_audited_runtime

    is_k31_runtime = is_audited_runtime(bundle.manifest["runtime"])
    if is_k31_runtime:
        release = runtime_version
    if release is None:
        raise ValueError(f"runtime observation import requires audited vLLM; the bundle names vLLM {runtime_version}")
    phases = attempt.get("phases", {})
    required_phases = collection_phases(launch.get("worker_type"))
    if phase is not None:
        if phase not in required_phases or phase not in phases or set(phases) - set(required_phases):
            raise ValueError("runtime evidence does not contain the selected serving-role phase")
        required_phases = (phase,)
    elif set(phases) != set(required_phases):
        raise ValueError("runtime evidence requires every phase of the selected serving role")
    canonical_settings, canonical_geometry, canonical_hardware, normalized = None, None, None, None
    capacities, artifacts, launch_artifacts, runtime_artifacts, import_bindings = [], [], [], [], []
    prefix_caching: dict[str, dict[str, Any] | None] = {}
    geometry_differences: list[str] = []
    transfer_outcomes: list[list[int] | str] = []
    used_paths: set[str] = set()
    grouped_release = release == GROUPED_CACHE_RELEASE
    warm_geometry = None
    warm_phase = None
    for phase in required_phases:
        checkpoint_config = None
        result = phases[phase]
        collector_phase = all(
            isinstance(result.get(key), str) and result[key] for key in ("cell_id", "collector_attempt_id")
        )
        if any(key in result for key in ("cell_id", "collector_attempt_id")) and not collector_phase:
            raise ValueError("Collector phase requires both cell_id and collector_attempt_id")
        expected_status = "passed" if collector_phase else "completed"
        if bulk_import and result.get("status") != expected_status:
            raise ValueError(
                f"{phase} runtime probe phase status is {result.get('status')!r}, expected {expected_status}"
            )
        binding = {"attempt_id": active, "configuration": label, "phase": phase, "bundle_sha256": bundle.sha256}
        launch_path, digest = _artifact(root, result["launch_manifest"])
        context = read_json(launch_path, expected_sha256=digest)
        if context.get("schema_version") != LAUNCH_SCHEMA:
            raise ValueError("unsupported runtime launch manifest schema")
        for name, value in {**binding, "launch": launch, "expected_ranks": ranks}.items():
            _same(context.get(name), value, f"launch manifest {name}")
        for name, value in (
            {key: result[key] for key in ("cell_id", "collector_attempt_id")} if collector_phase else {}
        ).items():
            _same(context.get(name), value, f"launch manifest {name}")
        if not collector_phase and any(name in context for name in ("cell_id", "collector_attempt_id")):
            raise ValueError("standalone phase includes Collector identities in its launch manifest")
        for name, value in (collector_binding or {}).items():
            _same(result.get(name), value, f"selected phase {name}")
            _same(context.get(name), value, f"launch manifest {name}")
        launch_artifacts.append({**result["launch_manifest"], "sha256": digest})
        import_binding = context.get("instrumentation_binding")
        import_bindings.append(import_binding is not None)
        workers, schedulers = {}, {}
        cell = _launch_cell(launch, phase)
        references = result.get("artifacts")
        if not isinstance(references, list):
            raise ValueError("runtime phase is missing its artifact manifest")
        fmha_references = references
        if is_k31_runtime and has_checkpoint_fmha(cell.kv_cache_dtype):
            # Historical Kimi archives bind phase-local config files through
            # the launch hashes, even when the artifact index lists only ranks.
            fmha_references = list(references)
            for name, expected in {
                "model-config.json": launch["model_config"]["sha256"],
                **_source_files(launch),
            }.items():
                if not any(PurePosixPath(ref["path"]).name == name for ref in references):
                    fmha_references.append(
                        {"path": str((launch_path.parent / name).relative_to(root)), "sha256": expected}
                    )
        # Only an AIC KV-cache mode other than bfloat16 reads the staged model configuration.
        checkpoint_fmha = None
        if has_checkpoint_fmha(cell.kv_cache_dtype):
            checkpoint_config, checkpoint_fmha = _staged_checkpoint(root, fmha_references, launch, cell.kv_cache_dtype)
        for reference in fmha_references:
            if checkpoint_fmha is not None and PurePosixPath(reference["path"]).name in {
                "model-config.json",
                "hf_quant_config.json",
            }:
                # _staged_checkpoint verified these exact bytes before deriving both views.
                path, digest = contained_file(root, reference["path"]), reference["sha256"]
            else:
                path, digest = _artifact(root, reference)
            if str(path.resolve()) in used_paths:
                raise ValueError("duplicate runtime artifact path across ranks or phases")
            used_paths.add(str(path.resolve()))
            if reference.get("kind") != "observation":
                runtime_artifacts.append(copy.deepcopy(reference))
                continue
            record = read_json(path, expected_sha256=digest)
            from .runtime_k31 import LAYOUT

            if (
                checkpoint_config is None
                and record.get("kind") == "worker"
                and isinstance(record.get("cache"), dict)
                and record["cache"].get("allocation_layout") == LAYOUT
            ):
                checkpoint_config = _checkpoint_config(
                    launch,
                    root=root,
                    references=references,
                    phase_dir=launch_path.parent,
                    fallback_artifacts=runtime_artifacts,
                )
            if not collector_phase and any(name in record for name in ("cell_id", "collector_attempt_id")):
                raise ValueError("standalone runtime observation contains Collector binding fields")
            config = _validate_record(
                record,
                launch=launch,
                bundle=bundle,
                binding={
                    **binding,
                    **({key: result[key] for key in ("cell_id", "collector_attempt_id")} if collector_phase else {}),
                    **(collector_binding or {}),
                },
                cell=cell,
                checkpoint_config=checkpoint_config,
                checkpoint_fmha=checkpoint_fmha,
            )
            if import_binding is not None:
                _validate_import_binding(record, import_binding, bundle)
            elif "instrumentation_binding" in record:
                raise ValueError("observed instrumentation imports lack their frozen launch binding")
            kind, dp, tp, _ = observation_rank(record, launch["topology"])
            if kind == "worker":
                if (dp, tp) in workers:
                    raise ValueError("duplicate observed worker rank")
                workers[(dp, tp)] = record
                if canonical_hardware is None:
                    canonical_hardware = {key: record["hardware"][key] for key in ("gpu", "device_name", "sm")}
                else:
                    _same(
                        {key: record["hardware"][key] for key in ("gpu", "device_name", "sm")},
                        canonical_hardware,
                        "hardware across phases/ranks",
                    )
                settings = copy.deepcopy(config)
                # In a vLLM 0.33.0 record these settings follow the phase's prefix-caching mode or the engine core,
                # and provenance prefix_caching records the mode of every phase instead. Another record can hold
                # them only from a campaign-local adapter, and its provenance keeps them, as finalized campaigns
                # compare that provenance byte for byte.
                removed = (
                    runtime_memory._PHASE_CACHE_SETTINGS
                    if runtime_memory._hybrid_evidence(record["cache"])
                    else ("enable_prefix_caching",)
                )
                for name in removed:
                    settings["cache_config"].pop(name, None)
                if canonical_settings is None:
                    canonical_settings = settings
                else:
                    if settings["compilation_config"] != canonical_settings["compilation_config"]:
                        raise ValueError(
                            "effective runtime/graph settings across phases/ranks differ: a shared memory "
                            "profile requires matching observed compilation and CUDA-graph captures. "
                            "use separate prefill/decode serving-role configurations when the intended engines differ"
                        )
                    _same(settings, canonical_settings, "effective runtime/graph settings across phases/ranks")
            else:
                if dp in schedulers:
                    raise ValueError("duplicate or invalid observed scheduler rank")
                schedulers[dp] = record
            artifacts.append({"path": reference["path"], "sha256": digest, "evidence": record})
        if set(workers) != {(r["dp_rank"], r["tp_rank"]) for r in ranks["workers"]} or set(schedulers) != {
            r["dp_rank"] for r in ranks["schedulers"]
        }:
            raise ValueError(f"{phase} worker/scheduler rank evidence is incomplete")
        phase_geometry = None
        for (dp, tp), worker in sorted(workers.items()):
            from .runtime_k31 import metadata_builder_count

            scheduler = schedulers[dp]
            runtime_memory._validate_scheduler_config(worker, scheduler)
            groups, accounting = _physical_views(
                worker["cache"],
                scheduler["cache"],
                runtime_memory._resolved_cache_dtype(worker["resolved_config"], cell),
                release,
                record=worker,
                runtime_source_revision=worker["runtime"]["source_revision"],
                context=launch["collection"]["max_model_len"],
                sequences=launch["collection"]["max_num_seqs"],
                metadata_builders=metadata_builder_count(worker["resolved_config"])
                if worker["cache"].get("kernel_block_views")
                else 1,
            )
            transfer_outcomes.append(_transfer_outcome(worker["cache"], release))

            geometry = [
                {key: value for key, value in group.items() if key != "pool_id"} for group in worker["cache"]["groups"]
            ]
            # The ranks of one phase agree exactly. Another phase may differ only in the parts of a
            # state group that follow the prefix-caching mode; the first phase's groups are kept.
            if phase_geometry is None:
                phase_geometry = geometry, groups
            else:
                _same(geometry, phase_geometry[0], "cache geometry across phases/ranks")
                _same(groups, phase_geometry[1], "physical page cost across phases/ranks")
            if canonical_geometry is None:
                canonical_geometry, normalized = geometry, groups
            else:
                _same(
                    _mode_free(geometry, grouped_release=grouped_release),
                    _mode_free(canonical_geometry, grouped_release=grouped_release),
                    "cache geometry across phases/ranks",
                )
                _same(
                    _mode_free(groups, grouped_release=grouped_release),
                    _mode_free(normalized, grouped_release=grouped_release),
                    "physical page cost across phases/ranks",
                )
                for group, first in zip(groups, normalized, strict=True):
                    if group["block_size_tokens"] != first["block_size_tokens"]:
                        difference = (
                            f"{phase}: {group['name']} block_size_tokens "
                            f"{group['block_size_tokens']} != {first['block_size_tokens']}"
                        )
                        if difference not in geometry_differences:
                            geometry_differences.append(difference)
            capacities.append(
                {
                    "phase": phase,
                    "dp_rank": dp,
                    "tp_rank": tp,
                    **accounting,
                    "kv_cache_bytes": accounting["initial_free_blocks"] * accounting["page_size_bytes"],
                }
            )
        if is_k31_runtime and bundle.manifest["runtime"]["source_revision"] != LEGACY_SOURCE_REVISION:
            # The captured default builder consumes the TP workers' profiled budgets; historical receipts
            # do not bind the selected builder. Physical allocation and budget bounds apply to both.
            runtime_evidence.validate_rank_block_counts(phase, workers, schedulers)
        prefix_caching[phase] = _phase_prefix_caching(phase, workers, schedulers)
        # Grouped records hold prefix-caching evidence and the startup concurrency.
        if prefix_caching[phase] is not None:
            if grouped_release and prefix_caching[phase]["enable_prefix_caching"]:
                if warm_geometry is None:
                    warm_phase, warm_geometry = phase, phase_geometry
                else:
                    _same(phase_geometry, warm_geometry, "cache geometry across warm phases")
                    _same(prefix_caching[phase], prefix_caching[warm_phase], "prefix caching across warm phases")
            for _, scheduler in sorted(schedulers.items()):
                _validate_startup_concurrency(scheduler)
            # The evidence checks of a vLLM 0.33.0 phase run after the checks above, so a refusal of one of those
            # keeps its text.
            runtime_evidence.validate_phase(phase, workers, schedulers, bundle.manifest["runtime"]["source_files"])
        # An indexed hybrid capture first reconciles each raw record with its own process and peers.
        # Then check GPU placement and the complete allocation plan where its writer is known.
        for record in (*workers.values(), *schedulers.values()):
            _validate_raw_cache_groups(record)
        for _, worker in sorted(workers.items()):
            _validate_raw_cache(worker)
    # The import of one phase writes the transfer bytes only for a phase with prefix caching. Another record gets no
    # value, and the result gives the reason in its own key, outside the provenance and the profile.
    if warm_geometry is not None:
        normalized = warm_geometry[1]
    transfer_bytes = _merged_transfer_bytes(transfer_outcomes)
    # The writer never makes an import fail: values that do not cover each cache group once give no value.
    if not isinstance(transfer_bytes, str) and len(transfer_bytes) != len(normalized):
        transfer_bytes = _TRANSFER_EVIDENCE_GAP
    if not isinstance(transfer_bytes, str):
        for group, value in zip(normalized, transfer_bytes, strict=True):
            group["transfer_bytes_per_block"] = value
    # The record holds the prefix-caching values of the role's first collection phase that this validation covers.
    record_phase = warm_phase or required_phases[0]
    # Older non-hybrid records do not carry these keys. Every
    # hybrid record must. The cache geometry comparison across phases includes layer_specs, so every phase
    # agrees on hybrid evidence. The provenance of a vLLM 0.27.0 or 0.28.0 import stays as it was, because
    # finalized campaigns compare it byte for byte.
    hybrid_evidence = (
        {
            "prefix_caching": {item: value for item, value in prefix_caching.items() if value is not None},
            "phase_geometry_differences": geometry_differences,
        }
        if any(value is not None for value in prefix_caching.values())
        else {}
    )
    provenance = {
        "source": "runtime_observations",
        "observation_schema": OBSERVATION_SCHEMA,
        "configuration": label,
        "attempt_id": active,
        "bundle_sha256": bundle.sha256,
        "runtime": bundle.manifest["runtime"],
        "launch": launch,
        "runtime_settings": canonical_settings,
        **hybrid_evidence,
        "rank_capacities": capacities,
        "launch_artifacts": launch_artifacts,
        "artifacts": artifacts,
        "runtime_artifacts": runtime_artifacts,
        "instrumentation": {
            "manifest": str(bundle_path.relative_to(root)),
            "files": bundle.files,
            "import_binding": "verified" if all(import_bindings) else "unverified_legacy",
        },
        "scope": "Physical memory of every loaded worker component. The loaded model configuration hash "
        "does not attest weight file contents. Source and synthetic checks alone do not establish "
        "live runtime qualification.",
    }
    collection = launch["collection"]
    resources = {
        "cache_layout": "grouped",
        "cache_groups": normalized,
        "max_num_tokens": collection["max_num_batched_tokens"],
        "max_batch_size": collection["max_num_seqs"],
        "runtime_memory": {
            "kv_cache_bytes": min(value["kv_cache_bytes"] for value in capacities),
            "gpu_memory_utilization": float(collection["gpu_memory_utilization"]),
            "max_model_len": collection["max_model_len"],
            **(prefix_caching[record_phase] or {}),
            # The prefix-caching evidence and the cache groups that it describes hold for this vLLM version, which can
            # differ from the dataset label of the launch. Records without hybrid evidence, of vLLM 0.27.0, 0.28.0
            # and 0.32.0, keep their bytes.
            **(
                {
                    "runtime_framework_version": bundle.manifest["runtime"]["version"],
                    "model_dtype": canonical_settings["model_config"]["dtype"],
                }
                if prefix_caching[record_phase] is not None
                else {}
            ),
            "provenance": canonical_json(provenance),
        },
        "provenance": "Validated runtime shared-pool observations; minimum usable capacity across compatible phases "
        "and ranks, including padding and permanent reservations.",
    }
    FpmResourceProfile.model_validate(resources)
    result = {
        "status": "complete",
        "resources": resources,
        "diagnostics": [],
        "provenance": provenance,
        # Bind the exact manifest bytes parsed above without changing serialized
        # provenance, which existing finalized campaigns compare byte for byte.
        "instrumentation_manifest_sha256": bundle.manifest_sha256,
    }
    if isinstance(transfer_bytes, str):
        result["transfer_bytes_reason"] = transfer_bytes
    return result


def validate_observation_phase(
    index_path: str | Path,
    configuration: str,
    launch: dict[str, Any],
    *,
    phase: str,
    _index_snapshot: tuple[dict[str, Any], bytes] | None = None,
    attempt_id: str,
    expected_cell_id: str | None = None,
    expected_collector_attempt_id: str | None = None,
) -> dict[str, Any]:
    """Validate one explicitly bound active phase; does not qualify a serving role.

    The onboarding collection verifier binds this selection to its frozen plan
    and passed native attempt, then requires complete role coverage separately.
    """
    index_path = Path(index_path).absolute()
    if index_path.is_symlink():
        raise ValueError("runtime observation index cannot be a symlink")
    index, index_bytes = _index_snapshot if _index_snapshot is not None else read_json_snapshot(index_path)
    if index.get("schema_version") != INDEX_SCHEMA or not isinstance(index.get("configurations"), dict):
        raise ValueError("unsupported runtime observation index schema")
    result = _configuration(
        index_path.parent,
        configuration,
        index["configurations"][configuration],
        launch,
        phase=phase,
        attempt_id=_text(attempt_id, "selected phase attempt identity"),
        collector_binding={
            key: value
            for key, value in {
                "cell_id": expected_cell_id,
                "collector_attempt_id": expected_collector_attempt_id,
            }.items()
            if value is not None
        },
    )
    result["provenance"]["observations_index"] = {
        "path": str(index_path),
        "sha256": sha256_bytes(index_bytes),
    }
    result["resources"]["runtime_memory"]["provenance"] = canonical_json(result["provenance"])
    return result


def validate_observations(
    index_path: str | Path, expected_configurations: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Validate every requested configuration while preserving independent success.

    Only AISim code runs. No observer verdict is authoritative, no timing
    rows are required, and historical attempts never substitute for the active
    attempt. Returned resources remain drafts for the existing review workflow.
    """
    index_path = Path(index_path).absolute()
    if index_path.is_symlink():
        raise ValueError("runtime observation index cannot be a symlink")
    index, index_bytes = read_json_snapshot(index_path)
    if index.get("schema_version") != INDEX_SCHEMA or not isinstance(index.get("configurations"), dict):
        raise ValueError("unsupported runtime observation index schema")
    if not isinstance(expected_configurations, dict) or not expected_configurations:
        raise ValueError("runtime import requires selected configurations with reviewed launch facts")
    results = {}
    for label, launch in expected_configurations.items():
        try:
            if label not in index["configurations"]:
                raise ValueError("selected configuration has no runtime observation evidence")
            results[label] = _configuration(index_path.parent, label, index["configurations"][label], launch)
            results[label]["provenance"]["observations_index"] = {
                "path": str(index_path),
                "sha256": sha256_bytes(index_bytes),
            }
            results[label]["resources"]["runtime_memory"]["provenance"] = canonical_json(results[label]["provenance"])
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError) as error:
            results[label] = {
                "status": "incomplete",
                "resources": None,
                "diagnostics": [f"{label}: {error}"],
                "provenance": {"observations_index": str(index_path)},
            }
    return results
