# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original read-only adapters; see the bundled version-specific source notes.

The runner imports this file only inside the selected runtime. Inspection and
CPU import use the manifest, never this module. No model or timing code is run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import fpm_memory_observer as legacy


def _json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    return legacy._json_value(value)


def _runtime(payload: dict, manifest: dict, version: str) -> None:
    legacy._runtime_source(payload, manifest["runtime"], version)
    payload["runtime"]["image"] = payload["launch"]["deployment"]["image"]


def _loaded_config(owner: Any, payload: dict) -> None:
    model = owner.vllm_config.model_config
    config_format = getattr(model, "config_format", "auto")
    if config_format not in ("auto", "hf"):
        raise ValueError(f"loaded config format requires another source mapping: {config_format}")
    source = getattr(model, "hf_config_path", None) or model.model
    candidate = Path(source)
    if candidate.is_dir():
        if config_format == "auto" and (candidate / "params.json").exists():
            raise ValueError("automatic HF/Mistral config selection requires an explicit loaded-file mapping")
        candidate = candidate / "config.json"
    elif not candidate.is_file():
        # Resolve only the already-loaded immutable HF revision. Never download
        # another config during observation or hash a caller-supplied host copy.
        # Read the commit that the loaded config object holds itself. A config that
        # forwards attribute reads to a nested text config can report that config's
        # _commit_hash, which is the commit of another configuration, not of the loaded
        # one, so only the own instance dictionary counts.
        # transformers 5.19.0 sets no _commit_hash at all; then take the commit of the
        # pinned snapshot that holds the loaded config.json.
        hf_config = getattr(model, "hf_config", None)
        try:
            attributes = object.__getattribute__(hf_config, "__dict__")
        except AttributeError:
            attributes = {}
        commit = attributes.get("_commit_hash")
        if not isinstance(commit, str) or len(commit) != 40:
            commit = legacy._cached_config_commit(model)
        if commit is None:
            raise ValueError("loaded remote config has no immutable cache commit")
        from huggingface_hub import try_to_load_from_cache

        if config_format == "auto" and isinstance(try_to_load_from_cache(source, "params.json", revision=commit), str):
            raise ValueError("automatic cached HF/Mistral config selection is ambiguous")
        cached = try_to_load_from_cache(source, "config.json", revision=commit)
        if not isinstance(cached, str):
            raise ValueError("actual loaded config.json is absent from the local HF cache")
        candidate = Path(cached)
    if candidate.name != "config.json":
        raise ValueError("this adapter requires an actual loaded HF config.json")
    raw = candidate.read_bytes()
    document = json.loads(raw)
    if document.get("configuration_files"):
        raise ValueError("version-selected HF configuration files require a separate audited mapping")
    digest = hashlib.sha256(raw).hexdigest()
    payload["model_config_sha256"] = digest
    payload["loaded_model_config"] = {"path": str(candidate.resolve()), "sha256": digest}
    expected_sources = payload["launch"].get("model_config", {}).get("source_files")
    if expected_sources is not None:
        observed = payload["model_config_source_files"] = {}
        for name in expected_sources:
            if (
                not isinstance(name, str)
                or name in ("", ".", "..")
                or Path(name).name != name
                or any(char in name for char in ("\\", ":", "\x00", "\n", "\r"))
            ):
                raise ValueError("model config sidecars must be adjacent relative filenames")
            observed[name] = hashlib.sha256((candidate.parent / name).read_bytes()).hexdigest()


def _resolved(owner: Any, *, hybrid_evidence: bool = False) -> dict:
    config = owner.vllm_config
    value = legacy.resolved_config(config, hybrid_evidence=hybrid_evidence)
    for key in ("speculative_config", "kv_transfer_config"):
        value[key] = _json(getattr(config, key, None))
    for key in ("hf_config_path", "hf_overrides", "config_format"):
        if hasattr(config.model_config, key):
            value["model_config"][key] = _json(getattr(config.model_config, key))
    for key in ("mamba_cache_mode", "mamba_cache_dtype", "mamba_ssm_cache_dtype", "mamba_block_size"):
        if hasattr(config.cache_config, key):
            value["cache_config"][key] = _json(getattr(config.cache_config, key))
    # The pinned V2 runner creates one metadata builder per effective ubatch.
    for key in ("use_ubatching", "num_ubatches"):
        if hasattr(config.parallel_config, key):
            value["parallel_config"][key] = _json(getattr(config.parallel_config, key))
    return value


def _worker_cache(owner: Any) -> dict:
    cache = legacy.worker_memory(owner)
    # Only a version without hybrid evidence reaches this route; it reads shared_by with vLLM 0.27.0 meaning.
    # Of such versions only 0.27.0 has an audited bundle; 0.28.0 has an example campaign-local manifest.
    if any("layers" in item or "layer_stride" in item for item in cache.get("tensor_allocations", [])):
        raise ValueError("layer-strided cache tensor records need an audited instrumentation adapter")
    return cache


def _raw_cache(
    config: Any, *, hybrid_evidence: bool = False, kimi_k31: bool = False, grouped_release: bool = False
) -> dict:
    fields = (
        "block_size",
        "storage_block_size",
        "page_size_bytes",
        "page_size_padded",
        "dtype",
        "sliding_window",
        "extra_retained_tokens",
        "attention_chunk_size",
        "num_kv_heads",
        "head_size",
        "kv_quant_mode",
    )
    tensor_fields = ("size", "shared_by", "block_stride", "offset")
    if hybrid_evidence:
        # vLLM 0.33.0 token-state, MLA role and Mamba state spec fields
        # (kv_cache_interface.py:569, :737, :1095-1102) and layer placement (:1490-1494).
        fields += (
            "mamba_cache_mode",
            "num_speculative_blocks",
            "num_prefill_checkpoint_blocks",
            "prefill_checkpoint_alignment",
            "tokens_per_state",
            "cache_role",
            "shapes",
            "dtypes",
        )
        tensor_fields += ("layers", "layer_stride")
    # A vLLM 0.33.0 UniformTypeKVCacheSpecs inherits the abstract KVCacheSpec.tokens_per_state, which
    # raises NotImplementedError (kv_cache_interface.py:251-252, :1291-1389). The layer specs of its
    # cache group record the value of each layer (fpm_memory_observer._layer_spec).
    uniform_fields = tuple(key for key in fields if key != "tokens_per_state")
    if kimi_k31:
        fields += (
            "shapes",
            "dtypes",
            "state_content_size_bytes",
            "mamba_cache_mode",
            "num_speculative_blocks",
            "num_prefill_checkpoint_blocks",
            "prefill_checkpoint_alignment",
        )
        tensor_fields += ("layers", "layer_stride", "host_resident")

    def spec_fields(spec):
        name = legacy._class_name(spec)
        if kimi_k31 and name == "vllm.v1.kv_cache_interface.UniformTypeKVCacheSpecs":
            # The pinned K3.1 kv_cache_interface.UniformTypeKVCacheSpecs
            # exposes child specs and an aggregate page size. Its inherited
            # state_content_size_bytes property is abstract, not optional.
            return {
                "spec_type": name,
                "block_size": spec.block_size,
                "page_size_bytes": spec.page_size_bytes,
                "kv_cache_specs": {key: spec_fields(child) for key, child in spec.kv_cache_specs.items()},
            }
        keys = uniform_fields if name == legacy._UNIFORM_SPEC else fields
        return {"spec_type": name, **{key: _json(getattr(spec, key)) for key in keys if hasattr(spec, key)}}

    def raw_group(group):
        if not grouped_release:
            return {"layer_names": list(group.layer_names), **spec_fields(group.kv_cache_spec)}
        return {
            "layer_names": list(group.layer_names),
            "manager_type": f"{group.manager_cls.__module__}.{group.manager_cls.__qualname__}",
            "manager_params": _json(asdict(group.manager_config.params)),
            "manager_prefix_cacheable": group.prefix_cacheable,
            "block_size": group.block_size,
            "host_resident": group.host_resident,
            "enable_kv_transfer": group.enable_kv_transfer,
            "role": _json(group.role),
            "layer_specs": {name: spec_fields(spec) for name, spec in group.kv_cache_specs.items()},
        }

    if grouped_release:
        tensor_fields += ("host_resident",)
    record = {
        "num_blocks": config.num_blocks,
        "groups": [raw_group(group) for group in config.kv_cache_groups],
        "tensor_allocations": [
            {key: _json(getattr(tensor, key)) for key in tensor_fields if hasattr(tensor, key)}
            for tensor in config.kv_cache_tensors
        ],
    }
    if hybrid_evidence and hasattr(config, "kv_cache_layout"):
        # The layout name that the engine core resolves for every worker (engine/core.py:324-325).
        record["kv_cache_layout"] = _json(config.kv_cache_layout)
    return record


def _layer_specs(spec: Any) -> list[Any]:
    """The spec of every layer of a cache group: the inner specs of a uniform group."""
    return list(spec.kv_cache_specs.values()) if legacy._class_name(spec) == legacy._UNIFORM_SPEC else [spec]


def _nixl_transfer(owner: Any, config: Any, version: str = legacy.HYBRID_EVIDENCE_VERSION) -> dict:
    """Observe the native DS convolution split without initializing a connector or allocating a KV cache."""
    evidence = {}
    try:
        grouped_release = version == legacy.GROUPED_CACHE_RELEASE
        specs = {
            spec
            for group in config.kv_cache_groups
            for spec in (group.kv_cache_specs.values() if grouped_release else _layer_specs(group.kv_cache_spec))
            if legacy._class_name(spec) == legacy._MAMBA_SPEC
        }
        if not specs and not grouped_release:
            return evidence
        expected = legacy.NIXL_035_SOURCE_HASHES if grouped_release else legacy.NIXL_TRANSFER_SOURCE_HASHES
        sources = evidence["source_files"] = {}
        for name in expected:
            sources[name] = hashlib.sha256(legacy._installed_file(name).read_bytes()).hexdigest()
        if sources != expected or not specs:
            return evidence
        from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout

        evidence["conv_state_layout"] = get_conv_state_layout()
        if evidence["conv_state_layout"] != "DS" or any(spec.tp_replicated for spec in specs):
            return evidence
        # The pull worker calls the same routine after checking the layout (nixl/base_worker.py:699-720).
        from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import derive_mamba_conv_split

        tp = owner.vllm_config.parallel_config.tensor_parallel_size
        splits = [derive_mamba_conv_split(spec, tp) for spec in specs]
        sizes = {(split.local_conv_dim, split.conv_rows, *split.ssm_sizes) for split in splits}
        if len(sizes) == 1:
            dim, rows, conv_bytes, temporal_bytes = sizes.pop()
            evidence.update(conv_shape=[dim, rows], state_bytes=[conv_bytes, temporal_bytes])
    except Exception as error:
        # Connector support is optional. Preserve the worker's physical memory observations.
        evidence["error"] = f"{type(error).__name__}: {error}"
    return evidence


def _retention(spec: Any) -> tuple[Any, Any]:
    # vLLM 0.33.0 SlidingWindowSpec and its subclasses declare extra_retained_tokens
    # with the default 0 (kv_cache_interface.py:908); its absence there is an
    # incompatible runtime API. Other spec classes have no such field.
    window = legacy._class_name(spec).removeprefix(legacy._SPEC_MODULE) in legacy._WINDOW_SPECS
    return getattr(spec, "extra_retained_tokens", None if window else 0), getattr(spec, "attention_chunk_size", None)


def _block_pool_groups(cache: dict, config: Any, pool_id: str) -> None:
    """Apply the vLLM 0.33.0 retention and placement rules."""
    errors = []
    for raw, group in zip(config.kv_cache_groups, cache["groups"], strict=True):
        names = group["layer_names"]
        specs = _layer_specs(raw.kv_cache_spec)
        retention = [_retention(spec) for spec in specs]
        extra, chunk = retention[0]
        group.update(pool_id=pool_id, extra_retained_tokens=extra, attention_chunk_size=chunk)
        if any(value != retention[0] for value in retention):
            errors.append(f"cache group layers disagree on retention: {names}")
        if type(extra) is not int or extra != 0 or chunk is not None:
            errors.append(f"unsupported cache retention for {names}: extra={extra!r}, chunk={chunk!r}")
        # HiSparse places groups in a host pool or outside the transferable state
        # (kv_cache_interface.py:1505-1522, v1/hisparse/layout.py). One device pool is modeled.
        host, role, transfer = (
            getattr(raw, "host_resident", None),
            _json(getattr(raw, "role", None)),
            getattr(raw, "enable_kv_transfer", None),
        )
        if host is not False or role != "DEFAULT" or transfer is not True:
            errors.append(
                f"unsupported cache group placement for {names}: "
                f"host_resident={host!r}, role={role!r}, enable_kv_transfer={transfer!r}"
            )
    for tensor in config.kv_cache_tensors:
        host = getattr(tensor, "host_resident", None)
        if host is not False:
            errors.append(f"unsupported cache tensor placement for {list(tensor.layers)}: host_resident={host!r}")
    if errors:
        raise ValueError("; ".join(errors))


def _groups(cache: dict, config: Any, version: str, pool_id: str) -> None:
    if version == legacy.GROUPED_CACHE_RELEASE:
        for group in cache["groups"]:
            group.update(pool_id=pool_id, extra_retained_tokens=0, attention_chunk_size=None)
        return
    if version == legacy.HYBRID_EVIDENCE_VERSION:
        _block_pool_groups(cache, config, pool_id)
        return
    errors = []
    for raw, group in zip(config.kv_cache_groups, cache["groups"], strict=True):
        spec = raw.kv_cache_spec
        # 0.27 lacks this field. 0.28 introduces it on SlidingWindowSpec; its
        # absence there is an incompatible runtime API, not a default of zero.
        if version == "0.28.0" and group["spec_type"].endswith(".SlidingWindowSpec"):
            extra = getattr(spec, "extra_retained_tokens", None)
        else:
            extra = getattr(spec, "extra_retained_tokens", 0)
        chunk = getattr(spec, "attention_chunk_size", None)
        group.update(pool_id=pool_id, extra_retained_tokens=extra, attention_chunk_size=chunk)
        if type(extra) is not int or extra != 0 or chunk is not None:
            errors.append(f"unsupported cache retention for {group['layer_names']}: extra={extra!r}, chunk={chunk!r}")
        if getattr(spec, "storage_block_size", spec.block_size) != spec.block_size:
            errors.append(f"compressed cache storage is unsupported: {group['layer_names']}")
    if errors:
        raise ValueError("; ".join(errors))


def _view_kernel_block(group: Any, spec: Any, kernel: int, block: int) -> tuple[int, int]:
    """The kernel block and the kernel block stride of the views of one vLLM 0.33.0 attention group.

    A Mamba layer keeps the group block size (v1/worker/utils.py:677-679). Any other layer takes the
    group's kernel_block_size when its backend set one, else the runner's kernel block, and the stride
    of the group's kernel-block view (utils.py:261-273). The stride stays 0 when vLLM binds the
    manager view unchanged (utils.py:402-403). Both fields are read without a default.
    """
    if legacy._class_name(spec) == legacy._MAMBA_SPEC:
        return block, 0
    stride = group.kernel_block_stride
    if type(stride) is not int or stride < 0:
        raise ValueError("kernel block stride must be a nonnegative integer")
    if group.kernel_block_size is not None:
        kernel = legacy._positive(group.kernel_block_size, "kernel block size")
    return kernel, stride


def _block_first_views(
    name: str, kv_cache: Any, storage_ids: dict, kernel: int, stride: int, block: int, num_blocks: int
) -> list[dict]:
    """Record every view of one vLLM 0.33.0 layer: one tensor, or each tensor of a tuple.

    create_kv_cache_views gives each layer a [B, H, N, C] view, block axis first
    (kv_cache_interface.py:418-482). The layer's bind_kv_cache keeps it first: MLA
    and the indexer drop H (mla_attention.py:748-750, deepseek_v2.py:653-656), and
    a Mamba layer cuts one view per state from the page (mamba/abstract.py:28-42).
    AttentionBackend.get_kv_cache_block_dim no longer exists, so no axis is
    searched by its length. A manager view holds num_blocks * (block // kernel)
    kernel blocks. A kernel-block view with a positive stride holds
    (num_blocks - 1) * stride + block // kernel of them: kernel block j of block b
    is b * stride + j (v1/worker/utils.py:419-430).
    """
    blocks = (num_blocks - 1) * stride + block // kernel if stride else num_blocks * (block // kernel)
    views = []
    for tensor in kv_cache if isinstance(kv_cache, (tuple, list)) else (kv_cache,):
        key, _ = legacy._storage(tensor)
        width = legacy._positive(tensor.element_size(), "tensor element size")
        shape = list(tensor.shape)
        if shape[0] != blocks:
            raise ValueError(f"cache view block axis does not hold its kernel blocks: {name}")
        views.append(
            {
                "storage_id": storage_ids[key],
                "storage_offset_bytes": tensor.storage_offset() * width,
                "shape": shape,
                "stride_bytes": [stride * width for stride in tensor.stride()],
                "element_size_bytes": width,
                "block_axis": 0,
                "kernel_block_size_tokens": kernel,
                "kernel_block_stride": stride,
            }
        )
    return views


def _layer_views(owner: Any, cache: dict, source_files: dict, version: str) -> None:
    runner = owner.model_runner
    runner_class = legacy._class_name(runner)
    # Worker.init_device selects either native runner. Each initialize_kv_cache
    # stores the sizes it passes to the tensor allocator under a different name;
    # missing state must not fall back to another runner's field or spec sizes.
    size_fields = {
        "vllm.v1.worker.gpu_model_runner.GPUModelRunner": "_kernel_block_sizes",
        "vllm.v1.worker.gpu.model_runner.GPUModelRunner": "kernel_block_sizes",
    }
    if runner_class not in size_fields:
        raise ValueError(f"model runner has no audited cache mapping: {runner_class}")
    runner_source = type(runner).__module__.replace(".", "/") + ".py"
    if runner_source not in source_files:
        raise ValueError(f"selected model runner source has not been audited: {runner_source}")
    kernel_block_sizes = getattr(runner, size_fields[runner_class])
    if not isinstance(kernel_block_sizes, list) or len(kernel_block_sizes) != len(cache["groups"]):
        raise ValueError("initialized kernel block sizes do not cover every cache group")
    kernel_block_sizes = [legacy._positive(size, "kernel block size") for size in kernel_block_sizes]
    cache["model_runner"] = {"class": runner_class, "kernel_block_sizes": kernel_block_sizes}
    layers = owner.vllm_config.compilation_config.static_forward_context
    storage_ids = {}
    for index, storage in enumerate(cache["storages"]):
        storage["storage_id"] = f"storage-{index}"
        storage_ids[(storage["device"], storage["pointer"])] = storage["storage_id"]
    for allocation in cache["tensor_allocations"]:
        # worker_memory proved that the layers of an allocation use one storage;
        # a vLLM 0.33.0 Mamba layer binds a tuple of state views on it.
        # A layer-strided allocation names its layers; a vLLM 0.27.0 or 0.28.0 one names them in shared_by.
        names = allocation["layers"] if "layers" in allocation else allocation["shared_by"]
        (key,) = legacy._layer_storages(layers[names[0]].kv_cache)
        allocation["storage_id"] = storage_ids[key]
    views = cache["layer_tensors"] = {}
    groups = []
    backends = set()
    for attention_groups in runner.attn_groups:
        for group in attention_groups:
            spec = group.kv_cache_spec
            kernel = kernel_block_sizes[group.kv_cache_group_id]
            if version in legacy.HYBRID_EVIDENCE_VERSIONS:
                block = cache["groups"][group.kv_cache_group_id]["block_size_tokens"]
                kernel, stride = _view_kernel_block(group, spec, kernel, block)
            else:
                if getattr(spec, "storage_block_size", spec.block_size) != spec.block_size:
                    raise ValueError("compressed kernel cache blocks are unsupported")
                # Both audited runners use auto for an unquantized group's shape.
                # Read KVQuantMode by its public enum name; do not infer from dtype.
                mode = getattr(spec, "kv_quant_mode", None)
                if mode is None:
                    raise ValueError("cache spec has no observed KV quantization mode")
                dtype = (
                    "auto"
                    if getattr(mode, "name", None) == "NONE"
                    else (getattr(spec, "cache_dtype_str", None) or owner.vllm_config.cache_config.cache_dtype)
                )
            backend = group.backend
            backend_source = backend.__module__.replace(".", "/") + ".py"
            if backend_source not in source_files:
                raise ValueError(f"selected backend source has not been audited: {backend_source}")
            if version not in legacy.HYBRID_EVIDENCE_VERSIONS:
                axis = backend.get_kv_cache_block_dim(kernel, spec.num_kv_heads, spec.head_size, cache_dtype_str=dtype)
                if type(axis) is not int or axis < 0:
                    raise ValueError("backend returned an invalid cache block dimension")
            backends.add(backend.get_name())
            groups.append(
                {
                    "kv_cache_group_id": group.kv_cache_group_id,
                    "backend_class": f"{backend.__module__}.{backend.__qualname__}",
                    "layer_names": list(group.layer_names),
                }
            )
            if version in legacy.HYBRID_EVIDENCE_VERSIONS:
                groups[-1].update(
                    kernel_block_size=group.kernel_block_size, kernel_block_stride=group.kernel_block_stride
                )
            for name in group.layer_names:
                if name in views:
                    raise ValueError(f"duplicate attention group layer: {name}")
                if version in legacy.HYBRID_EVIDENCE_VERSIONS:
                    views[name] = _block_first_views(
                        name, layers[name].kv_cache, storage_ids, kernel, stride, block, cache["num_blocks"]
                    )
                    continue
                tensor = layers[name].kv_cache
                key, _ = legacy._storage(tensor)
                width = legacy._positive(tensor.element_size(), "tensor element size")
                shape = list(tensor.shape)
                if axis >= len(shape):
                    raise ValueError("backend block axis is outside the physical tensor shape")
                views[name] = {
                    "storage_id": storage_ids[key],
                    "storage_offset_bytes": tensor.storage_offset() * width,
                    "shape": shape,
                    "stride_bytes": [stride * width for stride in tensor.stride()],
                    "element_size_bytes": width,
                    "block_axis": axis,
                    "kernel_block_size_tokens": kernel,
                }
    expected = {name for group in cache["groups"] for name in group["layer_names"]}
    if set(views) != expected:
        raise ValueError("attention backend views do not cover every physical cache layer")
    cache["attention_groups"] = groups
    cache["attention_backends"] = sorted(backends)


def _reservations(owner: Any, cache: dict) -> None:
    pool = owner.kv_cache_manager.block_pool
    free = [block.block_id for block in pool.free_block_queue.get_all_free_blocks()]
    ids = [block.block_id for block in pool.blocks]
    if len(set(ids)) != cache["num_blocks"] or set(ids) != set(range(cache["num_blocks"])):
        raise ValueError("block pool does not expose every unique block ID")
    if len(set(free)) != len(free) or len(free) != cache["initial_free_blocks"] or not set(free) <= set(ids):
        raise ValueError("free block queue disagrees with the observed initial count")
    reserved = sorted(set(ids) - set(free))
    cache["permanent_reserved_block_ids"] = reserved
    cache["group_pool_ids"] = [cache["pool_id"]] * len(cache["groups"])
    # Audited BlockPool constructors reserve only null_block. Do not classify
    # a live request allocation as a permanent reservation from its ref count.
    if reserved != [pool.null_block.block_id]:
        raise ValueError("additional initialized reservations lack an audited permanent-reservation mapping")


def _semantics(owner: Any, payload: dict) -> None:
    config = owner.vllm_config
    offload = payload["resolved_config"]["offload_config"]
    semantics = payload["cache"]["semantics"] = {
        "allocation": "shared_block_pool",
        "storage": "hbm",
        "retention": "full_or_state"
        if payload["cache"].get("allocation_layout") == "kimi-k31-block-outer/v1"
        else "full_or_window",
        "prefix_reuse": False,
        "offload": (
            offload["offload_backend"] != "auto"
            or offload["uva"]["cpu_offload_gb"] != 0
            or offload["prefetch"]["offload_group_size"] != 0
            or payload.get("effective_offloader") != "vllm.model_executor.offloader.base.NoopOffloader"
        ),
        "speculative": getattr(config, "speculative_config", None) is not None,
    }
    if (
        semantics["offload"]
        or semantics["speculative"]
        or getattr(config, "kv_transfer_config", None) is not None
        or getattr(config.cache_config, "kv_cache_memory_bytes", None) is not None
        or getattr(config.cache_config, "num_gpu_blocks_override", None) is not None
    ):
        raise ValueError("offload, speculative, transferred or manually overridden cache is unsupported")


def _hardware(owner: Any, gpu: str) -> dict:
    import torch

    properties = torch.cuda.get_device_properties(owner.device)
    return {
        "gpu": gpu,
        "sm": properties.major * 10 + properties.minor,
        "device_name": properties.name,
        "total_memory_bytes": properties.total_memory,
    }


def _grouped_release_options(owner: Any, payload: dict, cache: dict) -> None:
    settings = owner.vllm_config.cache_config
    options = {
        "mamba_cache_mode": legacy.grouped_release_mamba_mode(cache["groups"]),
        "prefix_cache_retention_interval": settings.prefix_cache_retention_interval,
        "enable_mamba_shared_prefix_checkpoint": settings.enable_mamba_shared_prefix_checkpoint,
        "enable_extensible_kv_cache": settings.enable_extensible_kv_cache,
        "prefill_schedule_interval": owner.vllm_config.scheduler_config.prefill_schedule_interval,
    }
    cache["release_options"] = options
    payload["resolved_config"]["cache_config"].update(options)


def _prefix_caching(owner: Any, cache: dict, kind: str) -> dict:
    """The vLLM 0.33.0 prefix-caching settings of one process; None where absent.

    The scheduler adds its block size and hash block size (core/sched/scheduler.py:218, :348-350).
    """
    settings = owner.vllm_config.cache_config
    value = {
        "enable_prefix_caching": _json(getattr(settings, "enable_prefix_caching", None)),
        "mamba_cache_mode": cache.get("release_options", {}).get(
            "mamba_cache_mode", getattr(settings, "mamba_cache_mode", None)
        ),
    }
    if kind == "scheduler":
        value.update(block_size=cache.get("block_size"), hash_block_size=cache.get("hash_block_size"))
    return value


def observe(
    kind: str,
    owner: Any,
    *,
    version: str,
    dp_rank: int,
    tp_rank: int | None = None,
    pp_rank: int | None = None,
    cache_config: Any = None,
) -> None:
    """Publish raw independent observations after a successful runtime hook."""
    context = json.loads(Path(os.environ["AISIMULATE_RUNTIME_CONTEXT"]).read_text())
    manifest = json.loads(Path(os.environ["AISIMULATE_RUNTIME_INSTRUMENTATION"]).read_text())
    directory = Path(os.environ["AISIMULATE_RUNTIME_OBSERVATION_DIR"])
    payload = {
        "schema_version": "aisimulate-runtime-observation/v1",
        **{key: context[key] for key in ("attempt_id", "configuration", "phase", "bundle_sha256", "launch")},
        **{key: context[key] for key in ("cell_id", "collector_attempt_id") if key in context},
        "identity": context["launch"]["identity"],
        "kind": kind,
        "dp_rank": dp_rank,
        "tp_rank": tp_rank,
        "pp_rank": pp_rank,
        "unresolved_fields": [],
        "lifecycle": {
            "measurement": "after_warmup",
            "cache_initialized": bool(getattr(owner, "_fpm_cache_initialized", False)),
            "warmup_completed": bool(getattr(owner, "_observation_warmup_completed", False)),
            "capture_completed": bool(getattr(owner, "_observation_warmup_completed", False)),
        }
        if kind == "worker"
        else {"measurement": "scheduler_initialized", "cache_initialized": True},
    }
    errors = []

    # CPU readiness is independent of physical-memory import. A missing or
    # partial CPU snapshot must not relabel otherwise valid cache observations.
    try:
        cpu = legacy.observe_cpu(kind, dp_rank=dp_rank, tp_rank=tp_rank, pp_rank=pp_rank, directory=directory)
        payload["cpu_affinity_observation"] = {"status": cpu["status"], "hostname": cpu["hostname"], "pid": cpu["pid"]}
    except Exception as error:
        payload["cpu_affinity_observation"] = {"status": "unavailable", "error": f"{type(error).__name__}: {error}"}
        logging.getLogger(__name__).warning("CPU affinity observation unavailable: %s", error)

    def capture(label, action):
        try:
            action()
        except Exception as error:
            payload["unresolved_fields"].append(label)
            errors.append(f"{label}: {type(error).__name__}: {error}")

    if "instrumentation_binding" in context:
        from fpm_runtime_instrumentation import observed_binding

        capture("instrumentation_binding", lambda: payload.update(instrumentation_binding=observed_binding()))
    # Keep the historical record format for non-hybrid releases.
    hybrid = version in legacy.HYBRID_EVIDENCE_VERSIONS
    grouped_release = version == legacy.GROUPED_CACHE_RELEASE
    backend_version = version if grouped_release else None
    capture("runtime", lambda: _runtime(payload, manifest, version))
    capture("model_config_sha256", lambda: _loaded_config(owner, payload))
    capture("resolved_config", lambda: payload.update(resolved_config=_resolved(owner, hybrid_evidence=hybrid)))
    pool_id = f"dp{dp_rank}-shared-pool"
    native_k31 = version == "0.1.dev24216+g266e88c05"
    if native_k31:
        from . import kimi_k31
    if kind == "worker":
        capture("hardware", lambda: payload.update(hardware=_hardware(owner, payload["identity"]["gpu"])))
        capture("effective_offloader", lambda: payload.update(effective_offloader=legacy._offloader_type()))
        if hasattr(owner, "_fpm_initial_compilation_config"):
            payload["initial_compilation_config"] = owner._fpm_initial_compilation_config
        if native_k31:
            capture("cache", lambda: payload.update(cache=kimi_k31.worker_memory(owner)))
            capture("initialized_moe", lambda: payload.update(initialized_moe=kimi_k31.initialized_moe(owner)))
        elif hybrid:
            capture(
                "cache",
                lambda: payload.update(
                    cache=legacy.worker_memory(owner, hybrid_evidence=True, backend_version=backend_version)
                ),
            )
        else:
            capture("cache", lambda: payload.update(cache=_worker_cache(owner)))
        config = getattr(getattr(owner, "model_runner", None), "kv_cache_config", None)
    else:
        config = cache_config
        if native_k31:
            capture("cache", lambda: payload.update(cache=kimi_k31.scheduler_memory(owner, config)))
        else:
            capture(
                "cache",
                lambda: payload.update(
                    cache=legacy.scheduler_memory(
                        owner, config, hybrid_evidence=hybrid, backend_version=backend_version
                    )
                ),
            )
    capture(
        "raw_cache_config",
        lambda: payload.update(
            raw_cache_config=_raw_cache(
                config, hybrid_evidence=hybrid, kimi_k31=native_k31, grouped_release=grouped_release
            )
        ),
    )
    if "cache" in payload:
        cache = payload["cache"]
        cache["pool_id"] = pool_id
        if grouped_release:
            capture("cache.release_options", lambda: _grouped_release_options(owner, payload, cache))
        if hybrid:
            capture("cache.prefix_caching", lambda: cache.update(prefix_caching=_prefix_caching(owner, cache, kind)))
        capture("cache.groups", lambda: _groups(cache, config, version, pool_id))
        if kind == "worker":
            if hybrid and (transfer := _nixl_transfer(owner, config, version)):
                cache["nixl_transfer"] = transfer
            capture("cache.semantics", lambda: _semantics(owner, payload))
            if native_k31:
                capture(
                    "cache.layer_tensors",
                    lambda: kimi_k31.attention_groups(owner, cache, manifest["runtime"]["source_files"]),
                )
            else:
                capture(
                    "cache.layer_tensors",
                    lambda: _layer_views(owner, cache, manifest["runtime"]["source_files"], version),
                )
            if "attention_groups" in cache:
                payload["attention_groups"] = cache.pop("attention_groups")
                names = cache.pop("attention_backends")
                payload["attention_backend"] = names[0] if len(names) == 1 else names
        else:
            capture("cache.permanent_reserved_block_ids", lambda: _reservations(owner, cache))
    if kind == "worker" and ("collector_attempt_id" in context or (directory / "collector-provenance.json").exists()):
        # Retain the existing formal-collection execution contract unchanged.
        previous = legacy.RESULTS_DIR
        try:
            legacy.RESULTS_DIR = directory
            capture(
                "execution_evidence",
                lambda: legacy.observe_execution(
                    owner,
                    dp_rank=dp_rank,
                    tp_rank=tp_rank,
                    pp_rank=pp_rank,
                    audited_version=version if native_k31 else None,
                ),
            )
        finally:
            legacy.RESULTS_DIR = previous
    if errors:
        payload["error"] = "; ".join(errors)
        logging.getLogger(__name__).warning("Runtime observation incomplete: %s", payload["error"])
    directory.mkdir(parents=True, exist_ok=True)
    suffix = f"-tp{tp_rank}-pp{pp_rank}" if kind == "worker" else ""
    path = directory / f"runtime-observation-{kind}-dp{dp_rank}{suffix}.json"
    legacy._write_execution_file(path, payload)
