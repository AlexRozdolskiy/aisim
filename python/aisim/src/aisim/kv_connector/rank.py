# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One TP rank: vLLM's unmodified LMCache connector fed with rebuilt scheduler objects.

Three things are injected at run time, none of them a change to LMCache or vLLM: a GPU
connector that moves no data, the CPU pool allocator, and vLLM's parallel groups and config.
The storage manager's put and get are wrapped, so that every object LMCache stores gets a
header that names it, checked when the object is loaded, and a few LMCache methods are
wrapped to record lookups and storage operations.
torch, vllm and lmcache are imported only inside this process.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import pickle
import random
import time
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import object_header
from .virtual_pool import HUGE_PAGE, SMALL_PAGE, map_hugepages, map_virtual

_STORE_MARK = ".aisim-kv-connector"


def claim_store(config, existing_store: bool) -> None:
    """Refuse to save synthetic objects where a serving deployment may read them as KV data.

    The worker stores objects under the names of a real deployment. Without ``--existing-store``
    it writes only into a NIXL directory that was empty when a connector worker first used it,
    which a file in the directory records: a directory that replaces it starts over.
    """
    extra = config.extra_config or {}
    if extra.get("enable_nixl_storage") and extra.get("nixl_pool_size", 0):
        raise RuntimeError("the worker supports the dynamic NIXL backend only: set nixl_pool_size to 0")
    if existing_store or not extra.get("enable_nixl_storage"):
        return
    # LMCache's dynamic NIXL backend, the one the worker supports, takes the string as one
    # directory. Only these backends keep their objects there; the others ignore the path.
    path = extra.get("nixl_path")
    if extra.get("nixl_backend") in ("POSIX", "GDS", "GDS_MT", "HF3FS") and isinstance(path, str) and path:
        directory = Path(path)
        mark = directory / _STORE_MARK
        if mark.exists():
            return
        # Another rank may be writing the mark right now, so the mark itself is not an object.
        if not (directory.is_dir() and any(entry.name != _STORE_MARK for entry in directory.iterdir())):
            directory.mkdir(parents=True, exist_ok=True)
            mark.touch()
            return
        store = f"{directory}, which holds objects that no connector worker wrote"
    else:
        store = f"a NIXL {extra.get('nixl_backend')} store that it cannot inspect"
    raise RuntimeError(
        f"the worker would save synthetic objects into {store}. Pass --existing-store only when no "
        "serving deployment reads this store"
    )


def rank_main(pipe, rank: int, engine_id: str, options) -> None:
    code = 1
    try:
        worker = _Rank(rank, engine_id, options)
        pipe.send((True, worker.ready()))
        op = None
        while op != "close":
            op, *args = pipe.recv()
            reply = getattr(worker, op)(*args)
            if op != "request":
                pipe.send((True, reply))
        code = 0
    except BaseException:
        with contextlib.suppress(OSError):  # the supervisor may be gone
            pipe.send((False, traceback.format_exc()))
    # LMCache's shutdown races its own server threads and its storage loop is not a daemon
    # thread. NIXL puts are synchronous (checked at start-up), so they leave nothing to flush.
    os._exit(code)


class _Rank:
    def __init__(self, rank: int, engine_id: str, options):
        os.environ["LMCACHE_CONFIG_FILE"] = options.lmcache_config
        os.environ["LMCACHE_TRACK_USAGE"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"  # --model is read from a local path or the cache, never downloaded

        import lmcache.v1.gpu_connector as gpu_connector
        import lmcache.v1.memory_management as memory_management
        import lmcache.v1.token_database as token_database
        import torch
        import vllm.distributed.parallel_state as parallel_state
        from lmcache.integration.vllm.utils import lmcache_get_or_create_config
        from lmcache.v1.gpu_connector.gpu_connectors import GPUConnectorInterface
        from lmcache.v1.memory_allocators.paged_tensor_memory_allocator import PagedTensorMemoryAllocator
        from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig, ParallelConfig
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
        from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import LMCacheConnectorV1
        from vllm.sampling_params import SamplingParams
        from vllm.v1.core import kv_cache_utils
        from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
        from vllm.v1.request import Request, RequestStatus

        self._vllm = SimpleNamespace(
            NewRequestData=NewRequestData,
            Request=Request,
            RequestStatus=RequestStatus,
            SchedulerOutput=SchedulerOutput,
            sampling_params=SamplingParams(max_tokens=1),
        )
        self._block_size = options.block_size
        self._requests: dict[str, object] = {}
        self._next_block = 0
        self._counts: Counter = Counter()
        self._rank = rank
        self._ops = os.open(options.ops_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        # A non-None attention metadata tells the adapter that this step runs a forward.
        self._forward = SimpleNamespace(attn_metadata=object())

        counts = self._counts
        layers, heads, head_dim, dtype, mla = _geometry(options, torch)
        lmcache_config = lmcache_get_or_create_config()
        claim_store(lmcache_config, options.existing_store)
        if mla and (lmcache_config.extra_config or {}).get("save_only_first_rank", True):
            # LMCache's default for MLA stores on the first rank and broadcasts through a GPU.
            raise RuntimeError("an MLA model needs extra_config.save_only_first_rank: false in the LMCache config")
        object_bytes = (1 if mla else 2) * layers * lmcache_config.chunk_size * heads * head_dim * dtype.itemsize

        class SyntheticGpuConnector(GPUConnectorInterface):
            """Stands in for the GPU copy: waits bytes / bandwidth and moves no data."""

            def __init__(self):
                self.tokens: dict[str, int] = {}

            def _copy(self, memory_objs, starts, ends, gbps, total, request_id):
                tokens = sum(end - start for start, end in zip(starts, ends, strict=True))
                self.tokens[request_id] = self.tokens.get(request_id, 0) + tokens
                counts[total] += tokens
                if gbps:
                    time.sleep(sum(obj.get_size() for obj in memory_objs) / (gbps * 1e9))

            def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
                self._copy(memory_objs, starts, ends, options.d2h_gbps, "saved_tokens", kwargs["req_id"])

            def batched_to_gpu(self, memory_objs=None, starts=None, ends=None, **kwargs):
                self._copy(memory_objs, starts, ends, options.h2d_gbps, "loaded_tokens", kwargs["req_id"])

            def from_gpu(self, memory_obj, start, end, **kwargs):
                self.batched_from_gpu([memory_obj], [start], [end], **kwargs)

            def to_gpu(self, memory_obj, start, end, **kwargs):
                self.batched_to_gpu([memory_obj], [start], [end], **kwargs)

            def get_shape(self, num_tokens):
                return torch.Size([1 if mla else 2, layers, num_tokens, heads * head_dim])

        self._gpu = SyntheticGpuConnector()
        # On a CPU host LMCache finds no GPU connector and silently degrades to "no cache".
        gpu_connector.CreateGPUConnector = lambda config, metadata, engine, layout_hints=None: self._gpu
        allocate = memory_management._allocate_cpu_memory
        self._pools: set[int] = set()  # address of every pool handed to LMCache
        self._pool: dict = {}

        def allocate_pool(size, numa_mapping=None, shm_name=None, use_hugepages=False):
            if size == 0:
                return allocate(size)
            address = None
            self._pool = {"virtual": not options.real_pool, "hugepages": use_hugepages}
            if not options.real_pool:
                if shm_name:
                    raise RuntimeError("a shared-memory pool (shm_name) needs --real-pool")
                # LMCache would allocate and zero the whole pool; here only the headers are real.
                address = map_virtual(
                    size, object_bytes, use_hugepages, numa_node=getattr(options, "bound_numa_node", None)
                )
                page = HUGE_PAGE if use_hugepages else SMALL_PAGE
                self._pool.update(object_bytes=object_bytes, objects=size // object_bytes, header_page_bytes=page)
            elif use_hugepages:
                # Off CUDA, LMCache answers this with ordinary pages and a warning.
                address = map_hugepages(size, numa_node=getattr(options, "bound_numa_node", None))
            if address is None:
                buffer = allocate(size, numa_mapping, shm_name)
            else:
                buffer = torch.frombuffer((ctypes.c_uint8 * size).from_address(address), dtype=torch.uint8)
            if options.real_pool:
                # Not zeros: one mebibyte of random bytes, repeated.
                unit = torch.frombuffer(bytearray(random.Random(0).randbytes(1 << 20)), dtype=torch.uint8)
                buffer[: size >> 20 << 20].view(-1, 1 << 20).copy_(unit)
            self._pools.add(buffer.data_ptr())
            return buffer

        # Nothing frees the pool: the rank leaves through os._exit and never closes LMCache.
        memory_management._allocate_cpu_memory = allocate_pool
        group = SimpleNamespace(
            rank_in_group=rank,
            is_last_rank=True,
            broadcast=lambda tensor, src=0: tensor,
            broadcast_object=lambda obj=None, src=0: obj,
        )
        parallel_state._TP = parallel_state._PP = group

        parallel = ParallelConfig(tensor_parallel_size=options.tp)
        parallel.rank = rank
        cache = CacheConfig(block_size=options.block_size)
        cache.kv_cache_layout = "NHD"  # LMCache passes it to the GPU connector factory only
        # The adapter only reads attributes, and a real ModelConfig needs the model files.
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                model=options.model_name,
                served_model_name=options.model_name,
                dtype=dtype,
                use_mla=mla,
                get_num_layers=lambda parallel_config: layers,
                get_num_kv_heads=lambda parallel_config: heads,
                get_head_size=lambda: head_dim,
            ),
            parallel_config=parallel,
            cache_config=cache,
            device_config=DeviceConfig(device="cpu"),
            kv_transfer_config=KVTransferConfig(
                kv_connector="LMCacheConnectorV1", kv_role="kv_both", engine_id=engine_id
            ),
            speculative_config=None,
        )
        connectors = []
        if rank == 0:
            self._scheduler = LMCacheConnectorV1(config, KVConnectorRole.SCHEDULER, None)
            connectors.append(self._scheduler)
        self._worker = LMCacheConnectorV1(config, KVConnectorRole.WORKER, None)
        self._worker.register_kv_caches({"layer0": torch.empty(0)})
        connectors.append(self._worker)
        for connector in connectors:
            manager = connector._lmcache_engine._manager
            if manager._init_failed:
                raise RuntimeError(f"LMCache failed to initialize:\n{manager._init_failed_reason}")
        # Without vLLM's value LMCache roots every chunk hash at 0 and names no object like a
        # real deployment does.
        if token_database._normalize_hash_to_int(kv_cache_utils.NONE_HASH) != token_database.NONE_HASH:
            raise RuntimeError("LMCache did not take NONE_HASH from vLLM")

        self._engine = self._worker._lmcache_engine.lmcache_engine
        # Decode passes are not sent to the worker, and the other paths bypass the object headers.
        for name in (
            "save_decode_cache", "use_layerwise", "enable_blending", "enable_async_loading", "enable_p2p", "enable_pd"
        ):  # fmt: skip
            if getattr(self._engine.config, name):
                raise RuntimeError(f"{name} is not supported")
        if (self._engine.config.extra_config or {}).get("nixl_async_put"):
            raise RuntimeError("nixl_async_put is not supported: the worker needs synchronous puts")
        # A second engine build, or an LMCache that resolved its factories earlier, would leave
        # the run on LMCache's own connector or pool without any error.
        allocator = self._engine.storage_manager.allocator_backend.memory_allocator
        if self._engine.gpu_connector is not self._gpu or allocator.buffer.data_ptr() not in self._pools:
            raise RuntimeError("LMCache does not use the injected GPU connector and CPU pool")
        paged = getattr(allocator, "pin_allocator", None)
        if not options.real_pool and not (
            isinstance(paged, PagedTensorMemoryAllocator) and paged.align_bytes == object_bytes
        ):
            raise RuntimeError(
                f"the virtual pool was laid out for fixed objects of {object_bytes} bytes, which this LMCache "
                "configuration does not allocate: use --real-pool"
            )
        self._bad_object: Exception | None = None
        self._identify_objects(options.verify)
        self._trace_engine()

    def ready(self) -> dict:
        return {
            "pid": os.getpid(),
            "logical_g2_bytes": int(self._engine.config.max_local_cpu_size * 2**30),
            "pool": self._pool,
        }

    # Scheduler role (rank 0): what vLLM's scheduler does around the connector.

    def request(self, request_id: str, tokens: list[int]) -> None:
        self._requests[request_id] = self._vllm.Request(request_id, tokens, self._vllm.sampling_params, None)

    def lookup(self, request_id: str, local: int, length: int) -> tuple[int, int]:
        request = self._requests[request_id]
        if request.status == self._vllm.RequestStatus.RUNNING:
            # A lookup after admission means the simulated scheduler preempted the request.
            request.status = self._vllm.RequestStatus.PREEMPTED
            request.num_computed_tokens = 0
        # LMCache keys chunks by all known tokens; output tokens only matter by count here.
        request.append_output_token_ids([0] * (length - request.num_tokens))
        external, _ = self._scheduler.get_num_new_matched_tokens(request, local)
        return external, self._scheduler._lmcache_engine.load_specs[request_id].lmcache_cached_tokens

    def schedule(self, step: dict) -> tuple[bytes, bool]:
        output = self._vllm.SchedulerOutput.make_empty()
        for request_id in step["finished"]:
            request = self._requests.pop(request_id)
            request.status = self._vllm.RequestStatus.FINISHED_STOPPED
            self._scheduler.request_finished(request, [])
        output.finished_req_ids = set(step["finished"])
        # vLLM's V2 model runner reports a resumed request like a new one.
        for entry in step["new"] + step["resumed"]:
            request = self._requests[entry["id"]]
            self._scheduler.update_state_after_alloc(request, None, entry["external"])
            request.num_computed_tokens = entry["local"] + entry["external"]
            request.status = self._vllm.RequestStatus.RUNNING
            # Block ids only have to be unique: the adapter maps tokens to slots through them.
            count = -(-request.num_tokens // self._block_size)
            blocks = (list(range(self._next_block, self._next_block + count)),)
            self._next_block += count
            output.scheduled_new_reqs.append(
                self._vllm.NewRequestData.from_request(request, blocks, request._all_token_ids)
            )
        for entry in step["running"]:
            self._requests[entry["id"]].num_computed_tokens = entry["computed"]
            output.scheduled_cached_reqs.req_ids.append(entry["id"])
            output.scheduled_cached_reqs.new_block_ids.append(None)  # admission allocated the whole request
        for name in ("new", "resumed", "running"):
            for entry in step[name]:
                output.num_scheduled_tokens[entry["id"]] = entry["scheduled"]
        metadata = self._scheduler.build_connector_meta(output)
        return pickle.dumps(metadata), any(map(_moves_kv, metadata.requests))

    # Worker role (every rank): what vLLM's model runner does around the forward.

    def load(self, metadata: bytes) -> tuple[float, dict[str, int]]:
        self._worker.bind_connector_metadata(pickle.loads(metadata))
        return self._timed(lambda: self._worker.start_load_kv(self._forward))

    def save(self) -> tuple[float, dict[str, int]]:
        reply = self._timed(self._worker.wait_for_save)
        failed = self._worker.get_block_ids_with_load_errors()
        self._worker.clear_connector_metadata()
        if failed:
            raise RuntimeError(f"LMCache failed to load {len(failed)} blocks it had reported as hits")
        return reply

    def _timed(self, call) -> tuple[float, dict[str, int]]:
        self._gpu.tokens = {}
        start = time.perf_counter()
        call()
        if self._bad_object:  # LMCache answers a failed load as a miss and a failed put as saved
            raise self._bad_object
        return (time.perf_counter() - start) * 1e3, self._gpu.tokens

    def close(self) -> dict:
        return dict(self._counts)

    def _identify_objects(self, verify: bool) -> None:
        """Write a block into every object on its way to the stores and check it on the way back."""
        manager = self._engine.storage_manager
        put, get = manager.batched_put, manager.batched_get
        headers = object_header.Headers(self._rank, verify)

        def batched_put(keys, memory_objs, *args, **kwargs):
            for key, obj in zip(keys, memory_objs, strict=True):
                headers.saved(obj.data_ptr, obj.get_size(), key.to_string())
            return put(keys, memory_objs, *args, **kwargs)

        def batched_get(keys, location=None):
            objs = get(keys, location)
            try:
                for key, obj in zip(keys, objs, strict=True):
                    if obj is not None:
                        headers.loaded(obj.data_ptr, obj.get_size(), key.to_string(), location == "LocalCPUBackend")
                        self._counts["verified_objects"] += 1
            except ValueError as error:
                self._bad_object = self._bad_object or error
                raise
            return objs

        manager.batched_put = batched_put
        if verify:
            manager.batched_get = batched_get

    # Run-time taps for ops.jsonl. Each counter is written by one thread only.

    def _log(self, op: str, **fields) -> None:
        # One write per record: every rank appends to the same file.
        os.write(self._ops, (json.dumps({"op": op, "rank": self._rank, **fields}) + "\n").encode())

    def _trace_engine(self) -> None:
        engine, counts = self._engine, self._counts
        backends = engine.storage_manager.storage_backends
        # The other backends queue their writes, which the exit of this process would cut short.
        if other := set(backends) - {"LocalCPUBackend", "NixlStorageBackend"}:
            raise RuntimeError(f"the worker supports the CPU pool and NIXL storage only, not {sorted(other)}")

        engine_lookup = engine.lookup

        def lookup(*args, **kwargs):
            hit = engine_lookup(*args, **kwargs)
            pins = engine.lookup_pins.get(kwargs.get("lookup_id"), {})
            chunks = {location: len(keys) for location, keys in pins.items()}
            for location, count in chunks.items():
                counts[f"hit_chunks_{location}"] += count
            self._log("lookup", t=time.time(), req=kwargs.get("lookup_id"), hit_tokens=hit, hit_chunks=chunks)
            return hit

        engine.lookup = lookup

        if cpu := backends.get("LocalCPUBackend"):
            g2_put, g2_remove = cpu.submit_put_task, cpu.batched_remove

            def submit_put_task(key, *args, **kwargs):
                absent = key not in cpu.hot_cache
                result = g2_put(key, *args, **kwargs)
                if absent and key in cpu.hot_cache:
                    counts["g2_inserted"] += 1
                    self._log("g2_insert", t=time.time(), objects=1)
                return result

            def batched_remove(keys, force=True):
                removed = g2_remove(keys, force)
                if not force:  # the allocator's eviction path
                    counts["g2_evicted"] += len(keys)
                    self._log("g2_evict", t=time.time(), objects=len(keys))
                return removed

            cpu.submit_put_task, cpu.batched_remove = submit_put_task, batched_remove

        if nixl := backends.get("NixlStorageBackend"):
            if not hasattr(nixl, "_format_object_key"):
                raise RuntimeError("ops.jsonl taps fit the dynamic NIXL backend only: set nixl_pool_size to 0")
            put, get = nixl.mem_to_storage, nixl.storage_to_mem

            def storage_op(op, t0, keys, objects):
                size = objects * nixl.memory_allocator.align_bytes
                counts[f"{op}_ops"] += 1
                counts[f"{op}_objects"] += objects
                counts[f"{op}_bytes"] += size
                names = [nixl._format_object_key(key) for key in keys]
                self._log(op, t0=t0, t1=time.time(), objects=objects, bytes=size, names=names)

            async def mem_to_storage(keys, *args, **kwargs):
                t0 = time.time()
                try:
                    result = await put(keys, *args, **kwargs)
                except Exception as error:  # LMCache logs a failed put and reports the save as done
                    self._bad_object = self._bad_object or error
                    raise
                storage_op("put", t0, keys, len(keys))
                return result

            def storage_to_mem(keys, *args, **kwargs):
                t0 = time.time()
                objs = get(keys, *args, **kwargs)
                loaded = [key for key, obj in zip(keys, objs, strict=True) if obj is not None]
                storage_op("get", t0, loaded, len(loaded))
                return objs

            nixl.mem_to_storage, nixl.storage_to_mem = mem_to_storage, storage_to_mem


def _moves_kv(request) -> bool:
    """Whether the worker loads or saves for a request of the step's metadata, as LMCache decides it."""
    load, save = request.load_spec, request.save_spec
    # The adapter skips a save whose tokens are all saved already, which an empty range is.
    saves = save is not None and save.can_save and save.skip_leading_tokens < len(request.token_ids)
    return (load is not None and load.can_load) or saves


def _geometry(options, torch) -> tuple:
    """Layers, KV heads of one rank, head size, KV dtype and MLA; a flag wins over the model's config."""
    layers, heads, head_dim, mla = options.num_layers, options.num_kv_heads, options.head_dim, False
    dtype = options.kv_dtype and getattr(torch, options.kv_dtype)
    if options.model:
        from vllm.transformers_utils.config import get_config, get_hf_text_config
        from vllm.transformers_utils.model_arch_config_convertor import (
            MODEL_ARCH_CONFIG_CONVERTORS,
            ModelArchConfigConvertorBase,
        )

        config = get_config(options.model, trust_remote_code=False)
        convertor = MODEL_ARCH_CONFIG_CONVERTORS.get(config.model_type, ModelArchConfigConvertorBase)
        arch = convertor(config, get_hf_text_config(config)).convert()
        if arch.per_layer_overrides:
            raise RuntimeError(f"{options.model} has layers of different geometry, which is not supported")
        layers, heads = layers or arch.total_num_hidden_layers, heads or arch.total_num_kv_heads
        head_dim, mla = head_dim or arch.head_size, arch.is_deepseek_mla
        if dtype is None:
            dtype = convertor.get_torch_dtype(config, options.model, None, "hf")
            if dtype == torch.float32:
                # vLLM picks the serving dtype of a float32 checkpoint per device.
                raise RuntimeError(f"{options.model} is stored as float32: pass --kv-dtype")
    if not mla and heads % options.tp and options.tp % heads:
        # vLLM splits the KV heads evenly over the ranks, or repeats them on every rank.
        raise RuntimeError(f"{heads} KV heads do not divide over {options.tp} TP ranks")
    return layers, (1 if mla else max(1, heads // options.tp)), head_dim, dtype, mla
