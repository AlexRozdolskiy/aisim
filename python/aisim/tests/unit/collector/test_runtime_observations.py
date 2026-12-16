# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import pytest
from collector.fpm_forward import runtime_evidence, runtime_memory, runtime_observations
from collector.fpm_forward.runtime import fpm_memory_observer as legacy
from collector.fpm_forward.runtime_instrumentation import load_instrumentation
from collector.fpm_forward.runtime_observations import validate_observations

from aisim_core.fpm_profile import FpmResourceProfile

from .test_fpm_forward import _MODEL_CONFIGS
from .test_fpm_profile_collection import no_models_or_timing_data  # noqa: F401
from .test_fpm_runtime_memory import _probe_backed_glm_plan, _vllm_config
from .test_runtime_instrumentation import _manifest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "version,layout",
    [("0.27.0", "attention"), ("0.28.0", "attention"), ("0.32.0", "attention"), ("0.33.0", "mamba_hybrid")],
)
def test_import_keeps_serialized_instrumentation_provenance_compatible(tmp_path, version, layout):
    if version == "0.32.0":
        path, launches = _strided_fixture(tmp_path)
    else:
        path, launches = observation_fixture(tmp_path, version=version, layout=layout)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result
    instrumentation = result["provenance"]["instrumentation"]
    assert set(instrumentation) == {"manifest", "files", "import_binding"}
    assert json.loads(result["resources"]["runtime_memory"]["provenance"])["instrumentation"] == instrumentation
    manifest = path.parent / instrumentation["manifest"]
    assert result["instrumentation_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()


@pytest.mark.parametrize("layout", ["attention", "mamba_hybrid"])
def test_preexisting_finalized_provenance_remains_verifiable(tmp_path, capsys, monkeypatch, layout):
    from aisim.support.finalization import finalize
    from aisim.support.plan import check_plan
    from aisim.support.runtime import verify_runtime_profile
    from aisim.support.schema import SupportRequest
    from aisim_core.sdk import perf_database

    from ..test_onboard_runtime import _completed_runtime_collection

    # Finalization needs hardware capacity, not operation measurements. Use the
    # packaged hardware specs with the fixture's synthetic FPM table explicitly.
    specs = Path(perf_database.__file__).resolve().parents[1] / "systems"
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(specs))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(specs)])
    current = runtime_observations._configuration

    def historical_import(*args, **kwargs):
        result = current(*args, **kwargs)
        # Previously finalized campaigns serialized this exact instrumentation
        # shape, including hybrid vLLM 0.33.0 campaigns. Keep their old bytes.
        result["provenance"]["instrumentation"].pop("manifest_sha256", None)
        return result

    target = tmp_path / "finalized"
    with monkeypatch.context() as patch:
        patch.setattr(runtime_observations, "_configuration", historical_import)
        _, request, _, root = _completed_runtime_collection(tmp_path, capsys, layout=layout)
        finalize(request, root, target)
    resolved = SupportRequest.from_yaml(target / "request.yaml")
    assert verify_runtime_profile(resolved) is None
    check_plan(resolved, target)


def test_nixl_transfer_source_digest_matches_rust_width_validator():
    rust_path = Path(__file__).resolve().parents[5] / "crates/core/src/perfmodel/fpm/nixl/transfer_widths.rs"
    digest_literal = re.search(r'^const SOURCE_DIGEST: &str = "([0-9a-f]{64})";$', rust_path.read_text(), re.MULTILINE)
    assert digest_literal is not None, "Rust transfer-width source digest must be pinned"
    sources = json.dumps(runtime_observations.NIXL_TRANSFER_SOURCE_HASHES, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(sources.encode()).hexdigest() == digest_literal.group(1)


@pytest.mark.parametrize("observed", [None, {}, {"hf_quant_config.json": "b" * 64}, {"hf_quant_config.json": "a" * 64}])
def test_import_independently_verifies_model_config_source_hashes(tmp_path, observed):
    path, launches = observation_fixture(tmp_path)
    launches["tp2"]["model_config"]["source_files"] = {"hf_quant_config.json": "a" * 64}
    _replace_launch(path, launches)
    if observed is not None:
        _mutate(path, lambda record: record.update(model_config_source_files=observed))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if observed == {"hf_quant_config.json": "a" * 64} else "incomplete")
    if result["status"] == "incomplete":
        assert "source" in str(result["diagnostics"])


def test_cpu_sidecars_are_archived_without_changing_memory_import(tmp_path):
    from collector.fpm_forward.runtime_probe import observation_artifacts

    path, launches = observation_fixture(tmp_path)
    baseline = validate_observations(path, launches)["tp2"]
    cpu = tmp_path / "prefill/fpm-cpu-scheduler-dp0.json"
    cpu.write_text(
        json.dumps({"schema_name": "aisimulate_fpm_cpu_affinity", "schema_version": 1, "status": "unavailable"})
    )
    references = observation_artifacts(tmp_path, tmp_path / "prefill")
    reference = next(item for item in references if item["path"] == "prefill/fpm-cpu-scheduler-dp0.json")
    assert reference["kind"] == "runtime-artifact"
    index = json.loads(path.read_text())
    index["configurations"]["tp2"]["attempts"][0]["phases"]["prefill"]["artifacts"].append(reference)
    path.write_text(json.dumps(index))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete"
    assert result["resources"]["cache_groups"] == baseline["resources"]["cache_groups"]
    assert (
        result["resources"]["runtime_memory"]["kv_cache_bytes"]
        == baseline["resources"]["runtime_memory"]["kv_cache_bytes"]
    )
    assert reference in result["provenance"]["runtime_artifacts"]


@pytest.mark.parametrize(
    "policy, native",
    [("flashmla", "FLASHMLA_SPARSE"), ("trtllm_mla", "FLASHINFER_MLA_SPARSE")],
)
@pytest.mark.parametrize("hybrid", [False, True])
def test_k31_native_attention_names_match_explicit_policy(policy, native, hybrid):
    from collector.fpm_forward.runtime_observations import _validate_attention_backend

    # Raw get_name() output from initialized native groups, not public aliases.
    # This isolates identity validation and does not qualify hybrid cache memory.
    names = ["KIMI_K3_KDA", "DEEPSEEK_V32_INDEXER", native] if hybrid else native
    config = {
        "model_config": {"architectures": ["KimiK31ForConditionalGeneration"], "dtype": "torch.bfloat16"},
        "attention_config": {"backend": native, "indexer_kv_dtype": "fp8"},
    }
    launch = {"precision": {"attention_backend": policy}}
    worker = {"kind": "worker", "attention_backend": names, "hardware": {"sm": 103}}
    scheduler = {"kind": "scheduler", "hardware": {"sm": 103}}
    _validate_attention_backend(worker, launch, config)
    _validate_attention_backend(scheduler, launch, config)
    # The real scheduler producer does not own a GPU or emit hardware.
    _validate_attention_backend({"kind": "scheduler"}, launch, config)
    for sm in (None, True, 80):
        with pytest.raises(ValueError, match="observed GPU SM"):
            _validate_attention_backend({**worker, "hardware": {"sm": sm}}, launch, config)
    for invalid in (None, policy, ["KIMI_K3_KDA"], [native, "FLASH_ATTN"], [native, native], [native, {}]):
        with pytest.raises(ValueError, match="native K3.1 attention backend"):
            _validate_attention_backend({**worker, "attention_backend": invalid}, launch, config)
    for key, value in (("backend", "FLASH_ATTN"), ("indexer_kv_dtype", "mxfp4")):
        bad = copy.deepcopy(config)
        bad["attention_config"][key] = value
        with pytest.raises(ValueError, match="native K3.1 attention configuration"):
            _validate_attention_backend(scheduler, launch, bad)
        with pytest.raises(ValueError, match="native K3.1 attention configuration"):
            _validate_attention_backend({"kind": "scheduler"}, launch, bad)
    config["model_config"]["architectures"] = ["KimiK3ForConditionalGeneration"]
    with pytest.raises(ValueError, match="selected attention backend evidence"):
        _validate_attention_backend(worker, launch, config)


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


_V033_SPEC = "vllm.v1.kv_cache_interface."
_V033_BACKEND = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
# The runner and backend sources of the vLLM 0.33.0 test records, beside the block pool of every manifest.
_V033_SOURCE_FILES = {
    "vllm/v1/worker/gpu/model_runner.py": "c" * 64,
    "vllm/v1/attention/backends/flash_attn.py": "d" * 64,
}


def _raw_allocations(cache: dict) -> list[dict]:
    """The tensor allocations of a worker cache as a raw cache block holds them: without the storage id."""
    return [
        {key: copy.deepcopy(value) for key, value in item.items() if key != "storage_id"}
        for item in cache["tensor_allocations"]
    ]


def _raw_cache_config(record: dict, allocations: list[dict] | None = None) -> dict:
    """The raw cache block that the observer writes beside ``record["cache"]`` (observer._raw_cache).

    Each group holds the fields of its vLLM spec that the cache record determines. A UniformTypeKVCacheSpecs group
    holds only its names, type, block and page, as in the live worker records. A worker holds its own tensor
    allocations. A scheduler holds ``allocations``, the list of the first worker of its DP rank, because vLLM builds
    the scheduler configuration as a deep copy of that worker's (kv_cache_utils.py:1109). A live block also holds
    kv_cache_layout and, in each attention group, head_size, num_kv_heads and kv_quant_mode: the cache record does not
    determine them, and no import check reads them.
    """
    cache = record["cache"]
    groups = []
    for group in cache["groups"]:
        spec_type = group["spec_type"]
        entry = {
            "layer_names": list(group["layer_names"]),
            "spec_type": spec_type,
            "block_size": group["block_size_tokens"],
            "page_size_bytes": group["spec_page_size_bytes"],
        }
        if spec_type != _V033_SPEC + "UniformTypeKVCacheSpecs":
            first = group["layer_specs"][group["layer_names"][0]]
            entry["tokens_per_state"] = first["tokens_per_state"]
            if spec_type == _V033_SPEC + "MambaSpec":
                state = group["state"]
                for key in (
                    "mamba_cache_mode",
                    "num_speculative_blocks",
                    "num_prefill_checkpoint_blocks",
                    "prefill_checkpoint_alignment",
                    "shapes",
                    "dtypes",
                ):
                    entry[key] = copy.deepcopy(state[key])
                page = group["spec_page_size_bytes"]
                entry["page_size_padded"] = page if page != state["real_page_size_bytes"] else None
            else:
                entry.update(dtype=group["dtype"], page_size_padded=None)
                if spec_type != _V033_SPEC + "CircularBufferSpec":
                    entry["sliding_window"] = group["sliding_window"]
                    # SlidingWindowSpec and SlidingWindowMLASpec hold no attention_chunk_size
                    # (kv_cache_interface.py:901-908, :1008).
                    if spec_type.startswith(_V033_SPEC + "SlidingWindow"):
                        entry["extra_retained_tokens"] = group["extra_retained_tokens"]
                    else:
                        entry["attention_chunk_size"] = group["attention_chunk_size"]
                if spec_type == _V033_SPEC + "MLAAttentionSpec":
                    entry["cache_role"] = first["cache_role"]
        groups.append(entry)
    if record["kind"] == "worker":
        allocations = _raw_allocations(cache)
    return {"num_blocks": cache["num_blocks"], "groups": groups, "tensor_allocations": allocations}


def _attention_groups(cache: dict) -> list[dict]:
    """The attention groups that the observer writes for a worker (observer._layer_views).

    vLLM 0.33.0 builds one attention group for each backend, layer spec and Q-head count of a cache group, in the
    order of their first layers (v1/worker/gpu/attn_utils.py:233-265). The test records name one backend and no head
    count, so the layers of a cache group split by their layer spec and by the kernel blocks of their views. An
    attention group holds a kernel block size only when it differs from the block size of its spec
    (v1/worker/utils.py:292-299), and the stride of its kernel-block view, which is 0 when vLLM binds the view
    unchanged (:402-403, :419-423). A Mamba view keeps the group block (:677-679).

    A live worker record also holds attention_backend, the backend name or the list of the names
    (observer.observe). The test records hold none: the import reads it only for a launch that names a backend.
    """
    entries = []
    for index, group in enumerate(cache["groups"]):
        parts: dict[tuple, dict] = {}
        for name in group["layer_names"]:
            view = cache["layer_tensors"][name][0]
            kernel, stride = view["kernel_block_size_tokens"], view["kernel_block_stride"]
            if kernel == group["block_size_tokens"]:
                kernel = None
            key = (json.dumps(group["layer_specs"][name], sort_keys=True), kernel, stride)
            if key not in parts:
                parts[key] = {
                    "kv_cache_group_id": index,
                    "backend_class": _V033_BACKEND,
                    "layer_names": [],
                    "kernel_block_size": kernel,
                    "kernel_block_stride": stride,
                }
            parts[key]["layer_names"].append(name)
        entries.extend(parts.values())
    return entries


def _derive_observer_copies(record: dict, first_workers: dict) -> None:
    """Write the raw cache block, and for a worker the attention groups, into a vLLM 0.33.0 record.

    ``first_workers`` maps a phase and a DP rank to the raw tensor allocations of the first worker that the caller
    derived with it. A scheduler takes that list, so derive the workers of a phase before its schedulers, as the
    fixture writes them. A scheduler whose workers were not derived keeps the list of its own raw block.
    A record without layer specs is left as it is. So is a cache that an edit made malformed: an older check refuses
    it first.
    """
    if not runtime_memory._hybrid_evidence(record.get("cache")):
        return
    key = (record.get("phase"), record.get("dp_rank"))
    try:
        if record["kind"] == "worker":
            raw, attention = _raw_cache_config(record), _attention_groups(record["cache"])
            if key not in first_workers:
                first_workers[key] = copy.deepcopy(raw["tensor_allocations"])
        else:
            allocations = first_workers.get(key)
            if allocations is None:
                allocations = record["raw_cache_config"]["tensor_allocations"]
            raw, attention = _raw_cache_config(record, copy.deepcopy(allocations)), None
    except (KeyError, TypeError, AttributeError, IndexError):
        return
    record["raw_cache_config"] = raw
    if attention is not None:
        record["attention_groups"] = attention


def _v033_records(layout, *, prefix_caching, dp, max_model_len=4096, checkpoint=None):
    """The worker cache, scheduler cache and resolved config of one vLLM 0.33.0 rank.

    ``glm_tp4`` holds the groups, pages, strides, view shapes, pool block count, capacity and startup concurrency
    of the live prefill record of GLM-5.3-Flash at TP 4 (fixtures/glm53flash_vllm_0330_probe) in its block-outer
    BLHNC layout: G0 to G3 are uniform groups of 9, 9, 8 and 8 KDA layers, G4 lists each indexer before its MLA
    latent layer, and G5 holds the 11 tail rings. The scheduler copy of each uniform group is its first inner spec,
    and the scheduler keeps the Mamba block size of configuration time, as with the multiprocess executor of the live
    run. The other cases of ``prefix_caching``,
    ``checkpoint`` and ``max_model_len`` change only what follows from them. ``mamba_hybrid`` is vLLM's generic
    layer-outer grouping of two attention and four Mamba layers: every group's tensor starts at byte 0
    (kv_cache_planning.py:685-732). Without prefix caching a Mamba block holds max_model_len
    tokens (models/config.py:786-787), and the scheduler block size is the LCM of the group
    blocks (kv_cache_utils.py:863, :872-873). ``checkpoint`` is the prefill checkpoint count and
    alignment of every Mamba spec: (0, None) as with the Triton KDA prefill backend, or (1, 16) as with FlashKDA
    (models/glm5next/common/kda.py:168-176, mamba/kda_checkpoint.py:9-10). By default it is (1, 16) for ``glm_tp4``,
    as in its live record, and (0, None) for the other layouts.
    """
    mode = "align" if prefix_caching else "none"
    if checkpoint is None:
        checkpoint = (1, 16) if layout == "glm_tp4" else (0, None)
    allocations, views = [], {}

    def spec(name, page, dtype, tokens, role=None):
        return {
            "spec_type": _V033_SPEC + name,
            "page_size_bytes": page,
            "dtype": dtype,
            "tokens_per_state": tokens,
            "cache_role": role,
        }

    def group(names, name, block, page, specs, kind, dtype, classes, state=None):
        record = {
            "layer_names": names,
            "spec_type": _V033_SPEC + name,
            "block_size_tokens": block,
            "spec_page_size_bytes": page,
            "sliding_window": None,
            "dtype": dtype,
            "kind": kind,
            "layer_specs": specs,
            "layer_classes": dict.fromkeys(names, classes) if isinstance(classes, str) else classes,
            "extra_retained_tokens": 0,
            "attention_chunk_size": None,
            "pool_id": "pool",
        }
        if state is not None:
            record["state"] = state
        return record

    def mamba_state(shapes, dtypes, real_page):
        return {
            "mamba_cache_mode": mode,
            "num_speculative_blocks": 0,
            "num_prefill_checkpoint_blocks": checkpoint[0],
            "prefill_checkpoint_alignment": checkpoint[1],
            "shapes": shapes,
            "dtypes": dtypes,
            "real_page_size_bytes": real_page,
            "blocks_per_request": 1,
        }

    def place(names, offset, layer_stride, block_stride):
        allocations.append(
            {
                "storage_id": "s0",
                "layers": names,
                "layer_stride": layer_stride,
                "block_stride": block_stride,
                "offset": offset,
            }
        )

    def view(offset, shape, strides, element, kernel, kernel_stride=0):
        return {
            "storage_id": "s0",
            "storage_offset_bytes": offset,
            "shape": shape,
            "stride_bytes": strides,
            "element_size_bytes": element,
            "block_axis": 0,
            "kernel_block_size_tokens": kernel,
            "kernel_block_stride": kernel_stride,
        }

    def scheduled(record, **first_spec):
        return {key: value for key, value in record.items() if key not in ("kind", "layer_classes")} | first_spec

    if layout == "glm_tp4":
        # The live prefill record of GLM-5.3-Flash at TP 4 on GB300 (fixtures/glm53flash_vllm_0330_probe): 13,697 pool
        # blocks of 13,516,800 bytes.
        blocks, free, page, block, hash_block = 13_697, 13_696, 13_516_800, 2176, 2176
        mamba_block = block if prefix_caching else max_model_len
        mla = list(range(3, 45, 4))
        kda = [index for index in range(45) if index % 4 != 3]
        layer = "language_model.model.layers.{}.self_attn".format
        # The KDA bucket splits into the 4 groups that 11 states per block need, layer i into group i mod 4
        # (v1/core/kv_cache_planning.py:1018-1039).
        members = [[layer(index) for index in kda[start::4]] for start in range(4)]
        latent = spec("MLAAttentionSpec", 1_114_112, "torch.uint8", 1, "SPARSE")
        indexer = spec("MLAAttentionSpec", 71_808, "torch.uint8", 4, "INDEXER")
        tail = spec("CircularBufferSpec", 2048, "torch.bfloat16", 1)
        state = spec("MambaSpec", 1_114_112, None, -1)
        attention = [name for index in mla for name in (layer(index) + ".indexer.k_cache", layer(index) + ".attn")]
        indexers, latents = attention[::2], attention[1::2]
        tails = [layer(index) + ".indexer.tail_cache" for index in mla]
        mla_class = "vllm.model_executor.layers.attention.mla_attention.MLAAttention"
        indexer_class = "vllm.models.glm5next.common.attention.Glm5NextIndexerCache"
        groups = [
            *(
                group(
                    names,
                    "UniformTypeKVCacheSpecs",
                    mamba_block,
                    len(names) * 1_114_112,
                    dict.fromkeys(names, state),
                    "state",
                    None,
                    "vllm.models.glm5next.common.kda.Glm5NextLinearAttention",
                    mamba_state([[6144, 3], [16, 128, 128]], ["torch.bfloat16", "torch.float32"], 1_085_440),
                )
                for names in members
            ),
            group(
                attention,
                "UniformTypeKVCacheSpecs",
                block,
                13_045_120,
                {name: latent if name in latents else indexer for name in attention},
                "attention",
                "torch.uint8",
                {name: mla_class if name in latents else indexer_class for name in attention},
            ),
            group(
                tails,
                "UniformTypeKVCacheSpecs",
                4,
                22_528,
                dict.fromkeys(tails, tail),
                "state",
                "torch.bfloat16",
                "vllm.models.glm5next.common.attention.Glm5NextTailCache",
                {"blocks_per_request": 1},
            ),
        ]
        # The scheduler copy of a uniform group keeps its first inner spec (kv_cache_utils.py:1110-1116).
        scheduler_groups = [
            *(scheduled(item, spec_type=state["spec_type"], spec_page_size_bytes=1_114_112) for item in groups[:4]),
            scheduled(
                groups[4],
                spec_type=indexer["spec_type"],
                spec_page_size_bytes=71_808,
                dtype="torch.uint8",
                layer_specs=dict.fromkeys(attention, indexer),
            ),
            scheduled(groups[5], spec_type=tail["spec_type"], spec_page_size_bytes=2048),
        ]
        # Block-outer: every tensor has the pool block as its block stride and the page of its layers as its layer
        # stride. Each group starts at byte 0, and the latent tensor follows the 11 indexer pages of its group.
        for names in members:
            place(names, 0, 1_114_112, page)
            for position, name in enumerate(names):
                region = position * 1_114_112
                views[name] = [
                    view(region, [blocks, 6144, 3], [page, 6, 2], 2, mamba_block),
                    view(region + 36_864, [blocks, 16, 128, 128], [page, 65_536, 512, 4], 4, mamba_block),
                ]
        place(indexers, 0, 71_808, page)
        place(latents, 789_888, 1_114_112, page)
        place(tails, 0, 2048, page)
        for position in range(len(mla)):
            # The indexer view is in 128-token kernel blocks that start 3,200 apart.
            views[indexers[position]] = [view(position * 71_808, [43_827_217, 32, 132], [4224, 132, 1], 1, 128, 3200)]
            views[latents[position]] = [
                view(789_888 + position * 1_114_112, [blocks, 2176, 512], [page, 512, 1], 1, block)
            ]
            views[tails[position]] = [view(position * 2048, [blocks, 2, 4, 128], [page, 1024, 256, 2], 2, 4)]
        kernels = [*[mamba_block] * 4, block, 4]
    elif layout == "kernel_view":
        # test_runtime_adapter._v033_runtime("kernel_view"): one uniform group of 64-token blocks in the block-outer
        # layout. Each 4,096-byte block holds the 3,840-byte page of a bf16 latent layer and the 256-byte page of an
        # indexer. The indexer view is in 32-token kernel blocks: kernel block j of block b is the 128-byte page
        # b * 32 + j (v1/worker/utils.py:419-430).
        blocks, free, page, block, hash_block = 8, 7, 4096, 64, 64
        mamba_block = block if prefix_caching else max_model_len
        latent = spec("MLAAttentionSpec", 3840, "torch.bfloat16", 1, "SPARSE")
        indexer = spec("MLAAttentionSpec", 256, "torch.uint8", 4, "INDEXER")
        names = ["latent.0", "indexer.0"]
        groups = [
            group(
                names,
                "UniformTypeKVCacheSpecs",
                block,
                4096,
                {"latent.0": latent, "indexer.0": indexer},
                "attention",
                None,
                {
                    "latent.0": "vllm.model_executor.layers.attention.mla_attention.MLAAttention",
                    "indexer.0": "vllm.models.glm5next.common.attention.Glm5NextIndexerCache",
                },
            )
        ]
        scheduler_groups = [
            scheduled(
                groups[0],
                spec_type=latent["spec_type"],
                spec_page_size_bytes=3840,
                dtype="torch.bfloat16",
                layer_specs=dict.fromkeys(names, latent),
            )
        ]
        place(["latent.0"], 0, 3840, 4096)
        views["latent.0"] = [view(0, [8, 64, 30], [4096, 60, 2], 2, 64)]
        place(["indexer.0"], 3840, 256, 4096)
        views["indexer.0"] = [view(3840, [226, 8, 16], [128, 16, 1], 1, 32, 32)]
        kernels = [64]
    elif layout == "block_outer_short":
        # Generic block-outer layout: one tensor per (group, spec), every group from byte 0, the
        # layer stride is the spec page and the block stride the largest group's bytes per block
        # (kv_cache_planning.py:574-605, :685-732). G0 packs two specs; G2 is the short last group.
        # A block-outer view cannot split kernel blocks (kv_cache_interface.py:438-452). With layer pages of more
        # than one size, as here, vLLM builds the groups of a block-outer layout on its packed path, where each bucket
        # becomes a uniform group (kv_cache_planning.py:929-932, :1159).
        blocks, free, page, block, hash_block = 10, 9, 10_240, 64, 64
        mamba_block = block if prefix_caching else max_model_len
        wide = spec("FullAttentionSpec", 4096, "torch.bfloat16", 1)
        narrow = spec("FullAttentionSpec", 1024, "torch.bfloat16", 1)
        attention = ["attn.0", "small.0", "attn.1", "small.1"]
        mamba = [["mamba.0", "mamba.2"], ["mamba.1"]]
        groups = [
            group(
                attention,
                "UniformTypeKVCacheSpecs",
                block,
                10_240,
                {name: wide if name.startswith("attn.") else narrow for name in attention},
                "attention",
                "torch.bfloat16",
                "vllm.model_executor.layers.attention.Attention",
            ),
            *(
                group(
                    names,
                    "UniformTypeKVCacheSpecs",
                    mamba_block,
                    len(names) * 5120,
                    dict.fromkeys(names, spec("MambaSpec", 5120, None, -1)),
                    "state",
                    None,
                    "vllm.model_executor.layers.mamba.mamba_mixer2.MambaMixer2",
                    mamba_state([[4, 100], [2, 16, 32]], ["torch.bfloat16", "torch.float32"], 4896),
                )
                for names in mamba
            ),
        ]
        scheduler_groups = [
            scheduled(
                groups[0],
                spec_type=wide["spec_type"],
                spec_page_size_bytes=4096,
                dtype="torch.bfloat16",
                layer_specs=dict.fromkeys(attention, wide),
            ),
            *(scheduled(item, spec_type=_V033_SPEC + "MambaSpec", spec_page_size_bytes=5120) for item in groups[1:]),
        ]
        for names, offset, layer_stride, shape, strides in (
            (["attn.0", "attn.1"], 0, 4096, [10, 1, 64, 32], [10_240, 4096, 64, 2]),
            (["small.0", "small.1"], 8192, 1024, [10, 1, 64, 8], [10_240, 1024, 16, 2]),
            *((names, 0, 5120, None, None) for names in mamba),
        ):
            place(names, offset, layer_stride, 10_240)
            for position, name in enumerate(names):
                region = offset + position * layer_stride
                views[name] = (
                    [view(region, shape, strides, 2, block)]
                    if shape is not None
                    else [
                        view(region, [10, 4, 100], [10_240, 200, 2], 2, mamba_block),
                        view(region + 800, [10, 2, 16, 32], [10_240, 2048, 128, 4], 4, mamba_block),
                    ]
                )
        kernels = [block, mamba_block, mamba_block]
    else:
        blocks, free, page, block, hash_block = 10, 9, 16_384, 64, 64
        mamba_block = block if prefix_caching else max_model_len
        # layer_outer_short ends with a short last group (kv_cache_planning.py:509-555).
        short = layout == "layer_outer_short"
        layers = [["attn.0", "attn.1"], ["mamba.0", "mamba.2"], ["mamba.1"] if short else ["mamba.1", "mamba.3"]]
        state_spec = spec("MambaSpec", 8192, None, -1)
        groups = [
            group(
                layers[0],
                "FullAttentionSpec",
                block,
                8192,
                dict.fromkeys(layers[0], spec("FullAttentionSpec", 8192, "torch.bfloat16", 1)),
                "attention",
                "torch.bfloat16",
                "vllm.model_executor.layers.attention.Attention",
            ),
            *(
                group(
                    names,
                    "MambaSpec",
                    mamba_block,
                    8192,
                    dict.fromkeys(names, state_spec),
                    "state",
                    None,
                    "vllm.model_executor.layers.mamba.mamba_mixer2.MambaMixer2",
                    mamba_state([[4, 100], [2, 30, 30]], ["torch.bfloat16", "torch.float32"], 8000),
                )
                for names in layers[1:]
            ),
        ]
        scheduler_groups = [scheduled(item) for item in groups]
        for names in layers:
            # Layer-outer: layer l of every group's tensor holds its pages of every block.
            place(names, 0, 81_920, 8192)
            for position, name in enumerate(names):
                region = position * 81_920
                views[name] = (
                    [view(region, [40, 2, 16, 32], [2048, 1024, 64, 2], 2, 16)]
                    if name.startswith("attn.")
                    else [
                        view(region, [10, 4, 100], [8192, 200, 2], 2, mamba_block),
                        view(region + 800, [10, 2, 30, 30], [8192, 3600, 120, 4], 4, mamba_block),
                    ]
                )
        kernels = [16, mamba_block, mamba_block]
    for allocation in allocations:
        allocation["size"] = blocks * page
    scheduler_block = math.lcm(*(item["block_size_tokens"] for item in groups))
    hash_block = hash_block if prefix_caching else scheduler_block

    def reserved(item):
        # The startup count of one request at max_model_len in a group (kv_cache_interface.py:643-648, :1135-1141,
        # :982-985): the context in attention blocks, 2 + c Mamba blocks in align mode and 1 in mode none, 1 tail
        # block. c is the checkpoint count.
        if item["kind"] == "attention":
            return -(-max_model_len // item["block_size_tokens"])
        return (2 + checkpoint[0] if mode == "align" else 1) if "mamba_cache_mode" in item["state"] else 1

    # The engine-core startup capacity (kv_cache_utils.py:1076-1087, :1120-1128). Import checks the concurrency.
    concurrency = blocks / sum(reserved(item) for item in groups)
    size_tokens = int(concurrency * max_model_len)
    if layout == "glm_tp4" and (mode, checkpoint, max_model_len) == ("align", (1, 16), 1_048_576):
        # The kv_cache_max_concurrency and kv_cache_size_tokens of the live scheduler record.
        concurrency, size_tokens = 27.67070707070707, 29_014_839
    worker = {
        "num_blocks": blocks,
        # The profiled allowance of the live worker record exceeds the pool by 1,262,490 bytes.
        "available_cache_bytes": 185_140_872_090 if layout == "glm_tp4" else blocks * page + 256,
        "allocated_cache_bytes": blocks * page,
        "storages": [{"storage_id": "s0", "device": "cuda:0", "pointer": 1024, "size_bytes": blocks * page}],
        "tensor_allocations": allocations,
        "groups": groups,
        "pool_id": "pool",
        "prefix_caching": {"enable_prefix_caching": prefix_caching, "mamba_cache_mode": mode},
        "semantics": {
            "allocation": "shared_block_pool",
            "storage": "hbm",
            "retention": "full_or_window",
            "prefix_reuse": False,
            "offload": False,
            "speculative": False,
        },
        "model_runner": {"class": "vllm.v1.worker.gpu.model_runner.GPUModelRunner", "kernel_block_sizes": kernels},
        "layer_tensors": views,
    }
    if layout == "glm_tp4":
        # This synthetic record follows the DS launch of the NIXL measurement. The archived probe used SD.
        worker["nixl_transfer"] = {
            "conv_state_layout": "DS",
            "conv_shape": [6144, 3],
            "state_bytes": [36_864, 1_048_576],
            "source_files": dict(runtime_observations.NIXL_TRANSFER_SOURCE_HASHES),
        }
    scheduler = {
        "num_blocks": blocks,
        "initial_free_blocks": free,
        "reserved_blocks": blocks - free,
        "null_block_id": 0,
        "watermark_blocks": 0,
        "pool_count": 1,
        "groups": scheduler_groups,
        "pool_id": "pool",
        "permanent_reserved_block_ids": [0],
        "group_pool_ids": ["pool"] * len(groups),
        "block_size": scheduler_block,
        "hash_block_size": hash_block,
        "mamba_cache_mode": mode,
        "kv_cache_size_tokens": size_tokens,
        "kv_cache_max_concurrency": concurrency,
        "prefix_caching": {
            "enable_prefix_caching": prefix_caching,
            "mamba_cache_mode": mode,
            "block_size": scheduler_block,
            "hash_block_size": hash_block,
        },
    }
    config = _vllm_config(dp=dp)
    config.model_config.max_model_len = max_model_len
    vars(config.cache_config).update(
        cache_dtype="fp8" if layout == "glm_tp4" else "bfloat16",
        enable_prefix_caching=prefix_caching,
        block_size=block,
        mamba_cache_mode=mode,
        mamba_block_size=mamba_block,
        prefix_match_unit=None,
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype="auto",
    )
    resolved = {
        **legacy.resolved_config(config, hybrid_evidence=True),
        "speculative_config": None,
        "kv_transfer_config": None,
    }
    scheduler_resolved = copy.deepcopy(resolved)
    if layout == "glm_tp4" and mode == "align":
        # With the multiprocess executor of the live run, the engine core keeps the Mamba block size of configuration
        # time, the 16-token block of that time (models/config.py:778-779), and only a worker process sets it to the
        # enlarged block (v1/executor/multiproc_executor.py:802, platforms/interface.py:1106-1115). The uniprocess
        # executor sets it in the engine-core process (v1/executor/uniproc_executor.py:75).
        scheduler_resolved["cache_config"]["mamba_block_size"] = 16
    return worker, scheduler, resolved, scheduler_resolved


def observation_fixture(
    root: Path,
    *,
    packed=False,
    planar=False,
    dense=False,
    tp=2,
    version=None,
    layout="attention",
    decode_prefix_caching=True,
    checkpoint=None,
    runtime_sources=None,
):
    """Synthetic source, rank and runtime records; no GPU or runtime qualification.

    ``layout`` "attention" writes vLLM 0.28.0 records by default; "glm_tp4", "kernel_view", "mamba_hybrid",
    "layer_outer_short" and "block_outer_short" write vLLM 0.33.0 records (see
    ``_v033_records``), and ``decode_prefix_caching=False`` runs their decode phase without
    prefix caching. ``checkpoint`` is the prefill checkpoint count and alignment of their Mamba specs. "glm_tp4" holds
    the 1,048,576-token context of its live record.
    """
    version = version or ("0.28.0" if layout == "attention" else "0.33.0")
    root.mkdir(parents=True, exist_ok=True)
    path, manifest = _manifest(root)
    manifest["runtime"]["version"] = version
    if runtime_sources is None:
        runtime_sources = {"vllm/v1/core/block_pool.py": "b" * 64}
        if version == "0.33.0":
            runtime_sources.update(_V033_SOURCE_FILES)
            if layout == "attention":
                # The layer-strided control of the attention layout records the runner of gpu_model_runner.py.
                runtime_sources["vllm/v1/worker/gpu_model_runner.py"] = "e" * 64
    manifest["runtime"]["source_files"] = runtime_sources
    if version == "0.35.0":
        release = Path(legacy.__file__).with_name("vllm-0.35.0.json")
        manifest["runtime"] = json.loads(release.read_text())["runtime"]
    path.write_text(json.dumps(manifest))
    bundle = load_instrumentation(path)
    model = root / "model.json"
    # The GLM layout runs an fp8 KV cache, so collection labels FMHA with the checkpoint-native mode, fp8 for this
    # NVFP4 checkpoint, and the import reads that label from the configuration that the probe stages.
    quantization = {"quant_method": "modelopt", "quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"}
    model.write_text(
        json.dumps({"model_type": "example", "quantization_config": quantization})
        if layout == "glm_tp4"
        else '{"model_type":"example"}'
    )
    launch = {
        "identity": {
            "model": "example/model",
            "model_revision": "immutable",
            "model_kind": "dense" if dense else "moe",
            "framework": "vllm",
            "framework_version": version,
            "gpu": "gb300",
            "interconnect": "nvlink",
            "sm": 103,
        },
        "topology": {
            "tp": tp,
            "pp": 1,
            "dp": 1 if dense else 2,
            "moe_tp": 1,
            "moe_ep": 1 if dense else tp * 2,
            "cp": 1,
        },
        "precision": {
            "gemm_quant_mode": "nvfp4",
            "moe_quant_mode": "nvfp4",
            "fmha_quant_mode": "fp8" if layout == "glm_tp4" else "bfloat16",
            # GLM-5.3-Flash runs an fp8_e4m3 cache (audit Q1).
            "kvcache_quant_mode": "fp8" if layout == "glm_tp4" else "bfloat16",
            "comm_quant_mode": "half",
            "moe_backend": "auto",
            "attention_backend": "auto",
            "enable_wideep": False,
            "enable_eplb": False,
        },
        "collection": {
            "max_model_len": 1_048_576 if layout == "glm_tp4" else 4096,
            "max_num_batched_tokens": 1024,
            "max_num_seqs": 64,
            "gpu_memory_utilization": 0.9,
            "prefill_cudagraph_policy": "runtime",
            "max_prefill_cudagraph_size": None,
            "async_scheduling": False,
        },
        "model_config": {"path": str(model), "sha256": hashlib.sha256(model.read_bytes()).hexdigest()},
        "deployment": {"executor": "slurm", "image": "example/runtime@sha256:" + "c" * 64},
    }
    attempt = {
        "attempt_id": "attempt-001",
        "bundle": {"manifest": "manifest.yaml", "sha256": bundle.sha256},
        "phases": {},
    }
    index = {
        "schema_version": "aisimulate-runtime-observations/v1",
        "configurations": {"tp2": {"launch": launch, "active_attempt_id": "attempt-001", "attempts": [attempt]}},
    }
    first_workers: dict = {}
    # Synthetic placement follows the packaged four-GPU GB300 node.
    total_gpus = launch["topology"]["tp"] * launch["topology"]["dp"]
    nodes = (total_gpus + 3) // 4
    for phase in ("prefill", "decode"):
        expected = {
            "workers": [
                {"dp_rank": dp, "tp_rank": tp, "pp_rank": 0}
                for dp in range(launch["topology"]["dp"])
                for tp in range(launch["topology"]["tp"])
            ],
            "schedulers": [{"dp_rank": dp} for dp in range(launch["topology"]["dp"])],
        }
        context = {
            "schema_version": "aisimulate-runtime-probe-launch/v1",
            "configuration": "tp2",
            "attempt_id": "attempt-001",
            "phase": phase,
            "bundle_sha256": bundle.sha256,
            "launch": launch,
            "expected_ranks": expected,
            "node_layout": {"nodes": nodes, "gpus_per_node": total_gpus // nodes},
        }
        ref = _write(root / phase / "launch.json", context)
        ref["path"] = str(Path(ref["path"]).relative_to(root))
        result = {"status": "completed", "launch_manifest": ref, "artifacts": []}
        attempt["phases"][phase] = result
        v033 = (
            None
            if layout == "attention"
            else _v033_records(
                layout,
                prefix_caching=phase == "prefill" or decode_prefix_caching,
                dp=launch["topology"]["dp"],
                max_model_len=launch["collection"]["max_model_len"],
                checkpoint=checkpoint,
            )
        )
        for rank in expected["workers"] + [{**r, "tp_rank": None, "pp_rank": None} for r in expected["schedulers"]]:
            worker = rank["tp_rank"] is not None
            dp = rank["dp_rank"]
            count = 100 - dp * 10 - (5 if phase == "decode" else 0)
            groups = [
                {
                    "layer_names": [name],
                    "spec_type": "vllm.v1.kv_cache_interface.FullAttentionSpec",
                    "block_size_tokens": 16,
                    "spec_page_size_bytes": 64,
                    "sliding_window": None,
                    "extra_retained_tokens": 0,
                    "attention_chunk_size": None,
                    "dtype": "torch.bfloat16",
                    "pool_id": "pool",
                }
                for name in ("layer0", "layer1")
            ]
            # Different cache groups reuse one shared pool storage; a second
            # slot represents padding or a simultaneously needed group layer.
            if packed:
                groups[0]["layer_names"].append("layer2")
            cache = {"num_blocks": count, "groups": copy.deepcopy(groups), "pool_id": "pool"}
            if worker:
                cache.update(
                    {
                        "available_cache_bytes": count * 128 + 256,
                        "allocated_cache_bytes": count * 128,
                        "semantics": {
                            "allocation": "shared_block_pool",
                            "storage": "hbm",
                            "retention": "full_or_window",
                            "prefix_reuse": False,
                            "offload": False,
                            "speculative": False,
                        },
                        "storages": [
                            {"storage_id": "s0", "device": "cuda:0", "pointer": 1024, "size_bytes": count * 128}
                        ],
                        "tensor_allocations": [
                            {
                                "storage_id": "s0",
                                "size": count * 128,
                                "shared_by": ["layer0", "layer1"],
                                "block_stride": 128 if packed else 0,
                                "offset": 0,
                            }
                        ],
                        "layer_tensors": {},
                    }
                )
                if packed:
                    cache["tensor_allocations"].append(
                        {
                            "storage_id": "s0",
                            "size": count * 128,
                            "shared_by": ["layer2"],
                            "block_stride": 128,
                            "offset": 64,
                        }
                    )
                for group in cache["groups"]:
                    group["kind"] = "attention"
                    group["layer_classes"] = dict.fromkeys(
                        group["layer_names"], "vllm.model_executor.layers.attention.Attention"
                    )
                    for name in group["layer_names"]:
                        cache["layer_tensors"][name] = {
                            "storage_id": "s0",
                            "storage_offset_bytes": 64 if name == "layer2" else 0,
                            "shape": [2, count, 16] if planar else [count, 32],
                            "stride_bytes": [count * 32, 32, 2] if planar else [128, 2],
                            "element_size_bytes": 2,
                            "block_axis": 1 if planar else 0,
                            "kernel_block_size_tokens": 16,
                        }
            else:
                cache.update(
                    {
                        "initial_free_blocks": count - 2,
                        "reserved_blocks": 2,
                        "null_block_id": 0,
                        "watermark_blocks": 0,
                        "pool_count": 1,
                        "permanent_reserved_block_ids": [0, 1],
                        "group_pool_ids": ["pool"] * len(groups),
                    }
                )
            resolved = legacy.resolved_config(_vllm_config(dp=launch["topology"]["dp"]))
            if v033 is not None:
                # vLLM 0.33.0 records replace the attention cache and add the hybrid cache settings.
                worker_cache, scheduler_cache, worker_resolved, scheduler_resolved = copy.deepcopy(v033)
                cache, resolved = (worker_cache, worker_resolved) if worker else (scheduler_cache, scheduler_resolved)
            record = {
                "schema_version": "aisimulate-runtime-observation/v1",
                **{k: context[k] for k in ("configuration", "attempt_id", "phase", "bundle_sha256")},
                "kind": "worker" if worker else "scheduler",
                **rank,
                "identity": launch["identity"],
                "model_config_sha256": launch["model_config"]["sha256"],
                "runtime": {**manifest["runtime"], "image": launch["deployment"]["image"]},
                "launch": launch,
                "hardware": {
                    "gpu": "gb300",
                    "sm": 103,
                    "device_name": "NVIDIA GB300",
                    # The device memory of the live GLM-5.3-Flash worker record holds its pool.
                    "total_memory_bytes": 297_020_948_480 if layout == "glm_tp4" else 1000000000,
                },
                "resolved_config": resolved,
                "cache": cache,
                "lifecycle": {
                    "measurement": "after_warmup",
                    "cache_initialized": True,
                    "warmup_completed": True,
                    "capture_completed": True,
                }
                if worker
                else {"measurement": "scheduler_initialized", "cache_initialized": True},
                "effective_offloader": "vllm.model_executor.offloader.base.NoopOffloader",
                "unresolved_fields": [],
            }
            record["resolved_config"]["parallel_config"]["enable_expert_parallel"] = not dense
            record["resolved_config"]["parallel_config"]["tensor_parallel_size"] = tp
            _derive_observer_copies(record, first_workers)
            ref = _write(
                root / phase / (f"worker-{dp}-{rank['tp_rank']}.json" if worker else f"scheduler-{dp}.json"), record
            )
            ref["path"] = str(Path(ref["path"]).relative_to(root))
            result["artifacts"].append({**ref, "kind": "observation"})
    _write(root / "observations.json", index)
    # The import reads the staged configuration only for an AIC KV-cache mode other than bfloat16. The other layouts
    # keep the evidence that they had before the probe staged copies were read.
    if launch["precision"]["kvcache_quant_mode"] != "bfloat16":
        stage_model_config(root / "observations.json")
    return root / "observations.json", {"tp2": launch}


def stage_model_config(index_path):
    """Copy the launch's model configuration and its declared sidecars into every phase, as the probe stages them.

    runtime_probe.stage_runtime_instrumentation writes model-config.json and each declared sidecar into the phase
    directory, whose artifact list then holds them. Earlier copies are replaced.
    """
    index = json.loads(index_path.read_text())
    entry = index["configurations"]["tp2"]
    config = entry["launch"]["model_config"]
    source = Path(config["path"])
    files = {"model-config.json": source, **{name: source.parent / name for name in config.get("source_files", {})}}
    for phase, result in entry["attempts"][0]["phases"].items():
        result["artifacts"] = [item for item in result["artifacts"] if Path(item["path"]).name not in files]
        for name, origin in files.items():
            target = index_path.parent / phase / name
            target.write_bytes(origin.read_bytes())
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            result["artifacts"].append({"path": f"{phase}/{name}", "sha256": digest, "kind": "runtime-artifact"})
    index_path.write_text(json.dumps(index))


def _mutate(index_path, edit, *, derive=True, configuration="tp2"):
    index = json.loads(index_path.read_text())
    attempt = index["configurations"][configuration]["attempts"][0]
    first_workers: dict = {}
    for phase in attempt["phases"].values():
        for artifact in phase["artifacts"]:
            if artifact.get("kind") != "observation":
                continue
            path = index_path.parent / artifact["path"]
            record = json.loads(path.read_text())
            edit(record)
            if derive:
                _derive_observer_copies(record, first_workers)
            path.write_text(json.dumps(record))
            artifact["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    index_path.write_text(json.dumps(index))


def _replace_launch(index_path, launches):
    launch = launches["tp2"]
    index = json.loads(index_path.read_text())
    index["configurations"]["tp2"]["launch"] = launch
    for phase in index["configurations"]["tp2"]["attempts"][0]["phases"].values():
        path = index_path.parent / phase["launch_manifest"]["path"]
        context = json.loads(path.read_text())
        context["launch"] = launch
        model = Path(launch["model_config"]["path"])
        (path.parent / "model-config.json").write_bytes(model.read_bytes())
        for name in launch["model_config"].get("source_files", {}):
            source = model.parent / name
            if source.is_file():
                (path.parent / name).write_bytes(source.read_bytes())
        path.write_text(json.dumps(context))
        phase["launch_manifest"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    index_path.write_text(json.dumps(index))
    _mutate(index_path, lambda r: r.update(launch=launch, identity=launch["identity"]))


@pytest.mark.parametrize("worker_type,mode", [("prefill", "PIECEWISE"), ("decode", "FULL_DECODE_ONLY")])
def test_role_observations_keep_their_own_graph_settings_and_capacity(tmp_path, worker_type, mode):
    path, launches = observation_fixture(tmp_path)
    launch = launches["tp2"]
    launch["worker_type"] = worker_type
    launch["collection"]["cudagraph_mode"] = mode
    _replace_launch(path, launches)
    index = json.loads(path.read_text())
    phases = index["configurations"]["tp2"]["attempts"][0]["phases"]
    phases.pop("decode" if worker_type == "prefill" else "prefill")
    path.write_text(json.dumps(index))
    _mutate(path, lambda record: record["resolved_config"]["compilation_config"].update(cudagraph_mode=mode))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result
    assert result["resources"]["runtime_memory"]["kv_cache_bytes"] == (88 if worker_type == "prefill" else 83) * 128
    assert {value["phase"] for value in result["provenance"]["rank_capacities"]} == {worker_type}
    # A correctly hashed worker record still cannot contradict its role's
    # accepted engine settings. Other roles are not substitutes for evidence.
    _mutate(path, lambda record: record["resolved_config"]["compilation_config"].update(cudagraph_mode="FULL"))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert "reviewed serving role" in str(result["diagnostics"])


def test_aggregated_generic_graph_settings_are_checked_in_both_phases(tmp_path):
    path, launches = observation_fixture(tmp_path)
    launch = launches["tp2"]
    launch["worker_type"] = "aggregated"
    launch["collection"].update(cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64])
    _replace_launch(path, launches)
    _mutate(
        path,
        lambda record: record["resolved_config"]["compilation_config"].update(
            cudagraph_mode="FULL_AND_PIECEWISE",
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64],
            max_cudagraph_capture_size=64,
        ),
    )
    assert validate_observations(path, launches)["tp2"]["status"] == "complete"
    _mutate(
        path,
        lambda record: (
            record["resolved_config"]["compilation_config"].update(
                cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32], max_cudagraph_capture_size=32
            )
            if record["phase"] == "decode"
            else None
        ),
    )
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert "reviewed serving role" in str(result["diagnostics"])


@pytest.mark.parametrize("packed,planar", [(False, False), (True, False), (False, True)])
def test_import_recomputes_storage_and_pool_capacity_and_keeps_every_rank(tmp_path, packed, planar):
    path, launch = observation_fixture(tmp_path, packed=packed, planar=planar)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    resources = FpmResourceProfile.model_validate(result["resources"])
    assert resources.runtime_memory.kv_cache_bytes == 83 * 128
    assert [group.page_size_bytes for group in resources.cache_groups] == [128, 128]
    assert len(result["provenance"]["rank_capacities"]) == 8
    assert len(result["provenance"]["artifacts"]) == 12


def _shared_stride_fixture(root, *, stride=8, offsets=(0, 32), storage_bytes=64, independent=False):
    """Four synthetic blocks, 8-byte declared pages and 4-byte tensor payloads.

    layer0 and layer1 explicitly alias across groups; layer2 needs its own pages.
    The default layer-outer placement fills one 64-byte storage exactly, even
    though its block stride is 8 rather than storage_bytes // num_blocks (16).
    """
    path, launches = observation_fixture(root, packed=True)

    def place(record):
        cache = record["cache"]
        cache["num_blocks"] = 4
        for group in cache["groups"]:
            group["spec_page_size_bytes"] = 8
        if record["kind"] != "worker":
            cache["initial_free_blocks"] = 2
            return
        cache["storages"][0]["size_bytes"] = storage_bytes
        if independent:
            cache["storages"].append(
                {"storage_id": "s1", "device": "cuda:0", "pointer": 2048, "size_bytes": storage_bytes}
            )
        cache["allocated_cache_bytes"] = storage_bytes * len(cache["storages"])
        cache["available_cache_bytes"] = cache["allocated_cache_bytes"] + 256
        for index, allocation in enumerate(cache["tensor_allocations"]):
            storage_id = f"s{index}" if independent else "s0"
            allocation.update(storage_id=storage_id, size=storage_bytes, block_stride=stride, offset=offsets[index])
            for name in allocation["shared_by"]:
                cache["layer_tensors"][name].update(
                    storage_id=storage_id,
                    storage_offset_bytes=offsets[index],
                    shape=[4, 2],
                    stride_bytes=[stride, 2],
                )

    _mutate(path, place)
    return path, launches


@pytest.mark.parametrize("field", [None, "size", "offset", "block_stride", "duplicate_owner", "unknown_owner"])
def test_shared_by_raw_allocations_bind_retained_geometry(tmp_path, field):
    from aisim import _runtime

    path, launches = _shared_stride_fixture(tmp_path)
    original = validate_observations(path, launches)["tp2"]
    assert original["status"] == "complete", original["diagnostics"]

    def edit(record):
        if record["kind"] == "worker":
            rows = [
                {k: a[k] for k in ("shared_by", "size", "offset", "block_stride")}
                for a in record["cache"]["tensor_allocations"]
            ]
            for row in rows:
                row["shared_by"] = list(reversed(row["shared_by"]))
            aliases = next(row["shared_by"] for row in rows if len(row["shared_by"]) > 1)
            if field == "duplicate_owner":
                aliases[0] = aliases[1]
            elif field == "unknown_owner":
                aliases[0] = "unowned-layer"
            elif field:
                rows[0][field] += 2
            record.setdefault("raw_cache_config", {})["tensor_allocations"] = list(reversed(rows))

    _mutate(path, edit, derive=False)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"] == "complete") == (field is None), result["diagnostics"]
    provenance = original["provenance"]
    if "observations_index" in provenance:
        provenance["observations_index"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for artifact in provenance["artifacts"]:
        data = (path.parent / artifact["path"]).read_bytes()
        artifact.update(evidence=json.loads(data), sha256=hashlib.sha256(data).hexdigest())
    args = "decode", (json.dumps(provenance), None, "auto")
    if field:
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _runtime.GroupedPdObservation(*args)
    else:
        _runtime.GroupedPdObservation(*args)


@pytest.mark.parametrize(
    "stride,offsets,storage_bytes,independent,pool_page",
    [
        (8, (0, 32), 64, False, 16),
        (8, (32, 0), 64, False, 16),
        (12, (0, 48), 96, False, 24),
        (8, (0, 0), 64, True, 32),
    ],
    ids=["layer-outer", "reversed-offsets", "padded-stride", "independent-storages"],
)
def test_shared_by_explicit_stride_imports_and_round_trips(
    tmp_path, stride, offsets, storage_bytes, independent, pool_page
):
    path, launches = _shared_stride_fixture(
        tmp_path, stride=stride, offsets=offsets, storage_bytes=storage_bytes, independent=independent
    )
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    resources = FpmResourceProfile.model_validate(result["resources"])
    # Physical storage, including page/stride padding, is charged once despite
    # the declared alias; the scheduler reserves two of the four pool blocks.
    assert resources.runtime_memory.kv_cache_bytes == 2 * pool_page
    assert [group.page_size_bytes for group in resources.cache_groups] == [pool_page, pool_page]
    assert [group.num_layers for group in resources.cache_groups] == [2, 1]
    assert len(result["provenance"]["rank_capacities"]) == 8
    assert FpmResourceProfile.model_validate_json(resources.model_dump_json()) == resources


@pytest.mark.parametrize(
    "offsets,diagnostic",
    [
        ((0, 0), "packed allocation page intervals overlap"),
        ((0, 4), "packed allocation page intervals overlap"),
        ((0, 8), "packed allocation page intervals overlap"),
        ((8, 0), "packed allocation page intervals overlap"),
        ((0, 36), "allocation page bounds exceed the backing storage"),
    ],
    ids=["same-block", "page-padding", "cross-block", "reversed-cross-block", "final-page-padding"],
)
def test_shared_by_explicit_stride_refuses_overlapping_or_out_of_bounds_pages(tmp_path, offsets, diagnostic):
    path, launches = _shared_stride_fixture(tmp_path, offsets=offsets)
    # Every tensor fits: four blocks at stride 8 with a 4-byte payload. In the
    # final-page case the last tensor ends at 64, but its 8-byte page ends at 68.
    assert all(offset + 3 * 8 + 4 <= 64 for offset in offsets)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None
    assert diagnostic in str(result["diagnostics"])


@pytest.mark.parametrize("inconsistent", [False, True], ids=["page-wider-than-stride", "inconsistent-strides"])
def test_shared_by_explicit_stride_refuses_invalid_strides(tmp_path, inconsistent):
    path, launches = _shared_stride_fixture(tmp_path, stride=8 if inconsistent else 6)
    if inconsistent:

        def change_stride(record):
            if record["kind"] == "worker":
                record["cache"]["tensor_allocations"][1]["block_stride"] = 6
                record["cache"]["layer_tensors"]["layer2"]["stride_bytes"][0] = 6

        _mutate(path, change_stride)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None
    diagnostic = (
        "packed and unpacked allocations alias one storage"
        if inconsistent
        else "allocation page bytes exceed the physical storage slot"
    )
    assert diagnostic in str(result["diagnostics"])


@pytest.mark.parametrize("kernel_subdivision", [False, True])
def test_aliased_layers_cannot_assign_same_bytes_to_different_pool_blocks(tmp_path, kernel_subdivision):
    path, launch = observation_fixture(tmp_path)

    def collide(record):
        if record["kind"] == "worker":
            view = record["cache"]["layer_tensors"]["layer1"]
            if kernel_subdivision:
                view.update(
                    shape=[record["cache"]["num_blocks"] * 2, 16],
                    stride_bytes=[32, 2],
                    kernel_block_size_tokens=8,
                )
            else:
                view["stride_bytes"] = [64, 2]

    _mutate(path, collide)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None
    assert "pool block" in " ".join(result["diagnostics"])


@pytest.mark.parametrize("planar", [False, True])
def test_aliases_preserve_pool_ownership_after_kernel_subdivision_and_permutation(tmp_path, planar):
    path, launch = observation_fixture(tmp_path, planar=planar)

    def equivalent_ownership(record):
        if record["kind"] == "worker":
            count = record["cache"]["num_blocks"]
            record["cache"]["layer_tensors"]["layer1"].update(
                shape=[8, 2, count * 2] if planar else [count * 2, 16],
                stride_bytes=[2, count * 32, 16] if planar else [64, 2],
                block_axis=2 if planar else 0,
                kernel_block_size_tokens=8,
            )

    _mutate(path, equivalent_ownership)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert result["resources"]["runtime_memory"]["kv_cache_bytes"] == 83 * 128


@pytest.mark.parametrize("maximum", [16, 64])
def test_explicit_graph_launch_must_match_initialized_capture_sizes(tmp_path, maximum):
    path, launch = observation_fixture(tmp_path)
    launch["tp2"]["collection"].update(prefill_cudagraph_policy="explicit", max_prefill_cudagraph_size=maximum)
    _replace_launch(path, launch)
    # The synthetic runtime captured powers of two through 64. An explicit
    # limit of 16 is ignored; explicit 64 also requires the intervening sizes
    # emitted by the collector's existing prefill sampling policy.
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None
    assert "explicit prefill graph" in " ".join(result["diagnostics"])


@pytest.mark.parametrize(
    "maximum,tokens,sizes",
    [
        (16, 1024, [1, 2, 4, 8, 16]),
        (64, 1024, [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]),
        (64, 32, [1, 2, 4, 8, 16, 24, 32]),
    ],
)
@pytest.mark.parametrize("fallback", [None, "PIECEWISE", "NONE"])
def test_explicit_graph_capture_contract_allows_verified_worker_mode_downgrades(
    tmp_path, maximum, tokens, sizes, fallback
):
    path, launch = observation_fixture(tmp_path)
    sequences = min(tokens, 64)
    launch["tp2"]["collection"].update(
        prefill_cudagraph_policy="explicit",
        max_prefill_cudagraph_size=maximum,
        max_num_batched_tokens=tokens,
        max_num_seqs=sequences,
    )
    _replace_launch(path, launch)

    def captured(record):
        config = record["resolved_config"]
        config["scheduler_config"].update(max_num_batched_tokens=tokens, max_num_seqs=sequences)
        config["compilation_config"].update(cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=sizes[-1])
        if fallback and record["kind"] == "worker":
            record["initial_compilation_config"] = copy.deepcopy(config["compilation_config"])
            config["compilation_config"]["cudagraph_mode"] = fallback

    _mutate(path, captured)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert result["provenance"]["runtime_settings"]["compilation_config"]["cudagraph_mode"] == (
        fallback or "FULL_AND_PIECEWISE"
    )


def test_explicit_prefill_does_not_impose_capture_override_on_decode(tmp_path):
    path, launch = observation_fixture(tmp_path)
    launch["tp2"]["collection"].update(prefill_cudagraph_policy="explicit", max_prefill_cudagraph_size=16)
    _replace_launch(path, launch)
    _mutate(
        path,
        lambda r: (
            r["resolved_config"]["compilation_config"].update(
                cudagraph_capture_sizes=[1, 2, 4, 8, 16], max_cudagraph_capture_size=16
            )
            if r["phase"] == "prefill"
            else None
        ),
    )
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    # Decode legitimately keeps runtime defaults. Its different graph memory
    # still makes the two phases incompatible for a shared resource profile.
    assert "across phases/ranks" in " ".join(result["diagnostics"])


@pytest.mark.parametrize("declared_eager", [False, True])
def test_explicit_graph_override_is_omitted_only_for_declared_eager_execution(tmp_path, declared_eager):
    path, launch = observation_fixture(tmp_path)
    launch["tp2"]["collection"].update(prefill_cudagraph_policy="explicit", max_prefill_cudagraph_size=16)
    if declared_eager:
        launch["tp2"]["collection"]["enforce_eager"] = True
    _replace_launch(path, launch)

    def eager(record):
        record["resolved_config"]["model_config"]["enforce_eager"] = True
        record["resolved_config"]["compilation_config"].update(
            mode="NONE", cudagraph_mode="NONE", cudagraph_capture_sizes=[], max_cudagraph_capture_size=0
        )

    _mutate(path, eager)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == ("complete" if declared_eager else "incomplete"), result["diagnostics"]


def test_deployed_checkpoint_path_keeps_public_identity_and_loaded_config_binding(tmp_path):
    path, launch = observation_fixture(tmp_path)
    launch["tp2"]["deployment"].update(executor="kubernetes", model_cache="models:/cache:checkpoint")
    _replace_launch(path, launch)
    _mutate(path, lambda r: r["resolved_config"]["model_config"].update(model="/cache/checkpoint"))
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert result["provenance"]["launch"]["identity"]["model"] == "example/model"
    assert result["provenance"]["runtime_settings"]["model_config"]["model"] == "/cache/checkpoint"


@pytest.mark.parametrize(
    "executor,model_cache,cache_root",
    [
        ("slurm", None, "/root/.cache/huggingface/hub"),
        ("slurm", None, "/custom/cache"),
        ("kubernetes", "models", "/cache"),
    ],
)
def test_cached_hf_snapshot_keeps_public_identity_and_loaded_config_binding(
    tmp_path, executor, model_cache, cache_root
):
    path, launches = observation_fixture(tmp_path)
    launch = launches["tp2"]
    revision = "a" * 40
    launch["identity"]["model_revision"] = revision
    launch["deployment"].update(executor=executor, model_cache=model_cache)
    _replace_launch(path, launches)
    snapshot = f"{cache_root}/models--example--model/snapshots/{revision}"
    _mutate(
        path,
        lambda record: record["resolved_config"]["model_config"].update(
            model=snapshot, revision=revision, loaded_config_commit_hash=revision
        ),
    )
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert result["provenance"]["launch"]["identity"]["model"] == "example/model"
    assert result["provenance"]["runtime_settings"]["model_config"]["model"] == snapshot


@pytest.mark.parametrize(
    "corruption",
    [
        "repo",
        "snapshot_revision",
        "symbolic_revision",
        "local_path",
        "relative_path",
        "nested_path",
        "parent_path",
        "blob_path",
        "explicit_checkpoint",
        "hash",
        "sidecar",
        "revision",
        "loaded_revision",
        "identity",
    ],
)
def test_cached_hf_snapshot_does_not_weaken_model_identity(tmp_path, corruption):
    path, launches = observation_fixture(tmp_path)
    launch = launches["tp2"]
    revision = "main" if corruption == "symbolic_revision" else "a" * 40
    launch["identity"]["model_revision"] = revision
    launch["model_config"]["source_files"] = {"hf_quant_config.json": "b" * 64}
    if corruption == "explicit_checkpoint":
        launch["deployment"].update(executor="kubernetes", model_cache="models:/cache:checkpoint")
    _replace_launch(path, launches)

    def mismatch(record):
        model = record["resolved_config"]["model_config"]
        snapshot = f"/cache/models--example--model/snapshots/{revision}"
        if corruption == "repo":
            snapshot = snapshot.replace("models--example--model", "models--another--model")
        elif corruption == "snapshot_revision":
            snapshot = snapshot.replace(revision, "c" * 40)
        elif corruption == "local_path":
            snapshot = "/unexpected/checkpoint"
        elif corruption == "relative_path":
            snapshot = snapshot.lstrip("/")
        elif corruption == "nested_path":
            snapshot += "/checkpoint"
        elif corruption == "parent_path":
            snapshot = "/cache/../" + snapshot.lstrip("/")
        elif corruption == "blob_path":
            snapshot = snapshot.replace("/snapshots/", "/blobs/")
        model.update(model=snapshot, revision=revision, loaded_config_commit_hash=revision)
        record["model_config_source_files"] = {"hf_quant_config.json": "b" * 64}
        if corruption == "hash":
            record["model_config_sha256"] = "f" * 64
        elif corruption == "sidecar":
            record["model_config_source_files"]["hf_quant_config.json"] = "f" * 64
        elif corruption == "revision":
            model["revision"] = "f" * 40
        elif corruption == "loaded_revision":
            model["loaded_config_commit_hash"] = "f" * 40
        elif corruption == "identity":
            record["identity"]["model"] = "another/model"

    _mutate(path, mismatch)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None


@pytest.mark.parametrize("corruption", ["path", "hash", "revision", "missing_mount", "parent_subpath", "slurm"])
def test_deployed_checkpoint_mapping_does_not_weaken_model_identity(tmp_path, corruption):
    path, launch = observation_fixture(tmp_path)
    launch["tp2"]["deployment"].update(executor="kubernetes", model_cache="models:/cache:checkpoint")
    if corruption == "missing_mount":
        launch["tp2"]["deployment"]["model_cache"] = "models::checkpoint"
    elif corruption == "parent_subpath":
        launch["tp2"]["deployment"]["model_cache"] = "models:/cache:../checkpoint"
    elif corruption == "slurm":
        launch["tp2"]["deployment"]["executor"] = "slurm"
    _replace_launch(path, launch)

    def mismatch(record):
        model = record["resolved_config"]["model_config"]
        model["model"] = "/cache/another" if corruption == "path" else "/cache/checkpoint"
        if corruption == "hash":
            record["model_config_sha256"] = "f" * 64
        elif corruption == "revision":
            model["revision"] = "another"

    _mutate(path, mismatch)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None


def test_cache_only_pvc_preserves_public_model_path(tmp_path):
    path, launch = observation_fixture(tmp_path)
    launch["tp2"]["deployment"].update(executor="kubernetes", model_cache="models")
    _replace_launch(path, launch)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]


def test_observed_expert_parallelism_cannot_certify_partial_tensor_expert_split(tmp_path):
    path, launch = observation_fixture(tmp_path)
    launch["tp2"]["topology"].update(moe_tp=2, moe_ep=2)
    _replace_launch(path, launch)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None
    assert "expert topology" in " ".join(result["diagnostics"])


@pytest.mark.parametrize("enabled,moe_tp,moe_ep", [(True, 1, 4), (False, 4, 1)])
def test_expert_axes_follow_resolved_ep_setting_and_attention_worker_width(tmp_path, enabled, moe_tp, moe_ep):
    path, launch = observation_fixture(tmp_path)
    launch["tp2"]["topology"].update(moe_tp=moe_tp, moe_ep=moe_ep)
    _replace_launch(path, launch)
    _mutate(path, lambda r: r["resolved_config"]["parallel_config"].update(enable_expert_parallel=enabled))
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert len(result["provenance"]["rank_capacities"]) == 8


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        (lambda r: r.update(attempt_id="another"), "attempt"),
        (lambda r: r["runtime"].update(source_revision="e" * 40), "build"),
        (lambda r: r["runtime"]["source_files"].update({"vllm/v1/core/block_pool.py": "e" * 64}), "build"),
        (lambda r: r["resolved_config"]["model_config"].update(quantization=None), "precision"),
        (lambda r: r["lifecycle"].update(warmup_completed=False) if r["kind"] == "worker" else None, "warmup"),
        (lambda r: r["cache"]["groups"][0].update(extra_retained_tokens=3), "retention"),
        (lambda r: r["cache"].update(group_pool_ids=["other", "pool"]) if r["kind"] == "scheduler" else None, "pool"),
        (lambda r: r["cache"]["storages"][0].update(size_bytes=1) if r["kind"] == "worker" else None, "storage"),
        (
            lambda r: (
                r["cache"]["layer_tensors"]["layer0"].update(stride_bytes=[2, 2]) if r["kind"] == "worker" else None
            ),
            "overlap",
        ),
        (
            lambda r: (
                r["cache"]["tensor_allocations"][0].update(shared_by=["layer0"]) if r["kind"] == "worker" else None
            ),
            "layer",
        ),
        (
            lambda r: r["cache"].update(permanent_reserved_block_ids=[0]) if r["kind"] == "scheduler" else None,
            "reservation",
        ),
        (lambda r: r["cache"]["semantics"].update(offload=True) if r["kind"] == "worker" else None, "semantics"),
    ],
)
def test_import_independently_rejects_corrupt_or_unsupported_evidence(tmp_path, mutation, diagnostic):
    path, launch = observation_fixture(tmp_path)
    _mutate(path, mutation)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None
    assert diagnostic in " ".join(result["diagnostics"])


@pytest.mark.parametrize("mode", ["missing", "duplicate", "hash", "phase", "graph"])
def test_rank_phase_hash_and_graph_coverage_is_required(tmp_path, mode):
    path, launch = observation_fixture(tmp_path)
    index = json.loads(path.read_text())
    phases = index["configurations"]["tp2"]["attempts"][0]["phases"]
    if mode == "missing":
        phases["prefill"]["artifacts"].pop()
    elif mode == "duplicate":
        phases["prefill"]["artifacts"].append(phases["prefill"]["artifacts"][0])
    elif mode == "hash":
        phases["prefill"]["artifacts"][0]["sha256"] = "f" * 64
    elif mode == "phase":
        phases.pop("decode")
    path.write_text(json.dumps(index))
    if mode == "graph":
        _mutate(
            path,
            lambda r: (
                r["resolved_config"]["compilation_config"].update(cudagraph_mode="PIECEWISE")
                if r["phase"] == "decode"
                else None
            ),
        )
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"]


def test_other_configurations_keep_successful_result_and_legacy_guard_survives(tmp_path):
    path, launch = observation_fixture(tmp_path)
    result = validate_observations(path, {**launch, "missing": launch["tp2"]})
    assert result["tp2"]["status"] == "complete", result
    assert result["missing"]["status"] == "incomplete"
    with pytest.raises(ValueError, match="currently supports vLLM 0.27.0"):
        runtime_memory.resolve_runtime_resources(
            None,
            tmp_path,
            expected_plan_sha256="p",
            expected_attempt_id="a",
            expected_backend_version="0.28.0",
            expected_context_length=4096,
            expected_max_num_tokens=1024,
            expected_max_batch_size=64,
            expected_gpu_memory_utilization=0.9,
        )


def test_dense_tp_configuration_does_not_require_moe_axes_to_equal_worker_width(tmp_path):
    path, launch = observation_fixture(tmp_path, dense=True)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert len(result["provenance"]["rank_capacities"]) == 4


def test_packaged_hardware_is_checked_when_request_omits_optional_sm(tmp_path):
    path, launch = observation_fixture(tmp_path)
    launch["tp2"]["identity"].pop("sm")
    index = json.loads(path.read_text())
    index["configurations"]["tp2"]["launch"] = launch["tp2"]
    for phase in index["configurations"]["tp2"]["attempts"][0]["phases"].values():
        context_path = path.parent / phase["launch_manifest"]["path"]
        context = json.loads(context_path.read_text())
        context["launch"] = launch["tp2"]
        context_path.write_text(json.dumps(context))
        phase["launch_manifest"]["sha256"] = hashlib.sha256(context_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(index))

    def wrong_hardware(record):
        record["identity"] = launch["tp2"]["identity"]
        record["launch"] = launch["tp2"]
        record["hardware"].update(sm=90, device_name="NVIDIA H100 80GB HBM3")

    _mutate(path, wrong_hardware)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert "hardware" in " ".join(result["diagnostics"])


@pytest.mark.parametrize("change", ["missing", "different"])
def test_loaded_model_config_hash_is_independently_required(tmp_path, change):
    path, launch = observation_fixture(tmp_path)
    _mutate(
        path, lambda r: r.pop("model_config_sha256") if change == "missing" else r.update(model_config_sha256="f" * 64)
    )
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert "model configuration" in " ".join(result["diagnostics"])


def test_changed_bundle_code_invalidates_saved_observations_without_execution(tmp_path):
    path, launch = observation_fixture(tmp_path)
    (tmp_path / "observer.py").write_text("raise RuntimeError('must never execute')\n")
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert "bundle hash" in " ".join(result["diagnostics"])


def test_invented_observer_verdict_does_not_authorize_invalid_physical_evidence(tmp_path):
    path, launch = observation_fixture(tmp_path, packed=True)

    def corrupt(record):
        record["passed"] = True
        record["status"] = "validated"
        if record["kind"] == "worker":
            record["cache"]["tensor_allocations"][1]["offset"] = 0
            record["cache"]["layer_tensors"]["layer2"]["storage_offset_bytes"] = 0

    _mutate(path, corrupt)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert "overlap" in " ".join(result["diagnostics"])


@pytest.mark.parametrize("status", ["failed", "cleanup_failed", "interrupted", "running", None])
def test_bulk_import_retains_terminal_phase_status_without_blocking_staged_validation(tmp_path, status):
    from collector.fpm_forward.runtime_observations import validate_observation_phase

    path, launches = observation_fixture(tmp_path)
    index = json.loads(path.read_text())
    index["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]["status"] = status
    path.write_text(json.dumps(index))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert any(f"decode runtime probe phase status is {status!r}" in item for item in result["diagnostics"])
    staged = validate_observation_phase(path, "tp2", launches["tp2"], phase="decode", attempt_id="attempt-001")
    assert staged["status"] == "complete"


# vLLM 0.32.0 kv_cache_layout.py:KVCacheLayout permutations of logical [L, B, H, N, C].
_LAYOUTS = {
    "LBHNC": (0, 1, 2, 3, 4),
    "LBNHC": (0, 1, 3, 2, 4),
    "LHBNC": (0, 2, 1, 3, 4),
    "BLHNC": (1, 0, 2, 3, 4),
    "BLNHC": (1, 0, 3, 2, 4),
    "BHLNC": (1, 2, 0, 3, 4),
}
_ONE_GROUP = (("layer0", "layer1"),)
_TWO_GROUPS = (("layer0", "layer1"), ("layer2", "layer3"))


def _layout_strides(order, shape):
    """Byte strides in logical [L, B, H, N, C] order, as vLLM 0.32 compute_layout_strides."""
    strides, current = [0] * 5, 1
    for dimension in reversed(order):
        strides[dimension] = current
        current *= shape[dimension]
    return strides


def _layer_strided(record, *, layout="LBNHC", groups=_ONE_GROUP, kernel=16, heads=2, content=8, block=16):
    """Rewrite a record into the vLLM 0.32 single-buffer plan; every group aliases from byte 0."""
    cache = record["cache"]
    count = cache["num_blocks"]
    template = {key: value for key, value in cache["groups"][0].items() if key not in ("layer_names", "layer_classes")}
    template["block_size_tokens"] = block
    page = heads * block * content
    cache["groups"] = [{**template, "layer_names": list(names), "spec_page_size_bytes": page} for names in groups]
    if record["kind"] == "scheduler":
        cache["group_pool_ids"] = ["pool"] * len(groups)
        return
    size = max(len(names) for names in groups) * count * page
    cache.update(allocated_cache_bytes=size, available_cache_bytes=size + 256)
    cache["storages"][0]["size_bytes"] = size
    ratio = block // kernel
    cache["tensor_allocations"], cache["layer_tensors"] = [], {}
    for group, names in zip(cache["groups"], groups, strict=True):
        group["layer_classes"] = dict.fromkeys(names, "vllm.model_executor.layers.attention.Attention")
        strides = _layout_strides(_LAYOUTS[layout], (len(names), count * ratio, heads, kernel, content))
        cache["tensor_allocations"].append(
            {
                "storage_id": "s0",
                "size": size,
                "layers": list(names),
                "layer_stride": strides[0],
                "block_stride": strides[1] * ratio,
                "offset": 0,
                "host_resident": False,
            }
        )
        for index, name in enumerate(names):
            # create_kv_cache_views views C bytes as bfloat16 elements of 2 bytes.
            cache["layer_tensors"][name] = {
                "storage_id": "s0",
                "storage_offset_bytes": index * strides[0],
                "shape": [count * ratio, heads, kernel, content // 2],
                "stride_bytes": [strides[1], strides[2], strides[3], 2],
                "element_size_bytes": 2,
                "block_axis": 0,
                "kernel_block_size_tokens": kernel,
            }


def _strided_fixture(root, version="0.32.0", *, runtime_sources=None, **layout):
    path, launch = observation_fixture(root, dense=True, version=version, runtime_sources=runtime_sources)
    _mutate(path, lambda record: _layer_strided(record, **layout))
    return path, launch


@pytest.mark.parametrize(
    "layout,kernel,recorded_kernel,runner,change,valid",
    [
        ("BLHNC", 8, 8, "GPUModelRunner", None, False),
        ("BLHNC", 16, 16, "GPUModelRunner", None, True),
        ("LBHNC", 8, 8, "GPUModelRunner", None, True),
        ("LBHNC", 16, 16, "GPUModelRunner", None, True),
        ("LBHNC", 8, 16, "GPUModelRunner", None, False),
        ("BLHNC", 8, 8, "CustomRunner", None, True),
        ("BLHNC", 8, 8, "GPUModelRunner", "vllm/v1/worker/utils.py", True),
        ("BLHNC", 8, 8, "GPUModelRunner", "vllm/v1/worker/gpu_model_runner.py", True),
        ("BLHNC", 8, 8, "GPUModelRunner", "vllm/v1/kv_cache_interface.py", True),
        ("BLHNC", 8, None, "GPUModelRunner", None, False),
        ("LBHNC", 8, None, "GPUModelRunner", None, True),
        ("LBHNC", 8, 8, "GPUModelRunner", "padded", False),
        ("LBHNC", 16, 16, "GPUModelRunner", "padded", True),
        ("LBHNC", 8, 8, "GPUModelRunner", "declared_padding", False),
        ("LBHNC", 16, None, "GPUModelRunner", "two_rows", True),
        ("LBHNC", 16, None, "GPUModelRunner", "two_kernel_sizes", False),
        ("BLHNC", 16, 32, "V2", None, False),
        ("BLHNC", 16, 16, "V2", None, False),
        ("BLHNC", 32, 32, "V2", None, True),
        ("LBHNC", 16, 16, "V2", None, True),
        ("LBHNC", 16, 16, "V2", "padded", False),
        ("LBHNC", 32, 32, "V2", "padded", True),
        ("BLHNC", 16, 32, "V2", "vllm/v1/worker/gpu/model_runner.py", True),
        ("BLHNC", 16, 32, "V2", "vllm/v1/worker/gpu/attn_utils.py", True),
        ("BLHNC", 16, 32, "V2", "missing_helper", True),
        ("BLHNC", 16, 32, "V2", "unobserved_allocator", True),
        ("BLHNC", 16, 32, "V2", "stock_hisparse_binding", False),
        ("BLHNC", 16, 32, "V2", "custom_hisparse_binding", True),
        ("BLHNC", 32, 32, "V2", "enabled_stock_hisparse", False),
        ("LBHNC", 16, 16, "V2", "enabled_stock_hisparse", False),
        ("BLHNC", 32, 32, "V2", "disabled_stock_hisparse", True),
        ("BLHNC", 32, 32, "V2", "stock_hisparse_binding", True),
        ("LBHNC", 16, 16, "V2", "unrecorded_hisparse_binding", True),
        ("LBHNC", 16, 16, "V2", "enabled_hisparse_missing_helper", True),
        ("LBHNC", 16, 16, "V2", "enabled_hisparse_other_version", True),
        ("LBHNC", 16, 16, "V2", "custom_hisparse_binding", True),
    ],
)
def test_stock_vllm_032_split_blocks_before_import_and_compaction(
    tmp_path, layout, kernel, recorded_kernel, runner, change, valid
):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    # Hashes of the installed allocator, runner and view constructor at vLLM 5df63a720.
    sources = {
        "vllm/v1/worker/utils.py": "85b23497017e5db07ea8f3fa56807c44dd7dd269f1977031bd86acdadfb0b5ec",
        "vllm/v1/worker/gpu_model_runner.py": "4cf95efe4ea8caa3110dcd231ff95ceb97e8136f5056e6bdd388300a484c4a81",
        "vllm/v1/kv_cache_interface.py": "39ea5be3054f97238f81ba070ea661f1b5975a6268ced5f413d4a057ea449d4a",
    }
    runner_class = f"vllm.v1.worker.gpu_model_runner.{runner}"
    if runner == "V2":
        runner_class = "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
        del sources["vllm/v1/worker/gpu_model_runner.py"]
        sources["vllm/v1/worker/gpu/model_runner.py"] = (
            "5240fe8d62d403e466a4aa07a28fb7af5c0f1e9b9c3bb08c4003185bde461f87"
        )
        sources["vllm/v1/worker/gpu/attn_utils.py"] = "4ff080ab9c815037b53daceae4bd4654b5e9077b02e534bfb86b40f2a0edbe82"
        if change in ("missing_helper", "enabled_hisparse_missing_helper"):
            del sources["vllm/v1/worker/gpu/attn_utils.py"]
        if change in (
            "stock_hisparse_binding",
            "enabled_stock_hisparse",
            "enabled_hisparse_missing_helper",
            "enabled_hisparse_other_version",
            "disabled_stock_hisparse",
            "custom_hisparse_binding",
        ):
            sources["vllm/v1/hisparse/binding.py"] = (
                "56cbcbaa9e4b7c92b00efd93c8e828aaaf8b0ac2936fad52fa653c277507bada"
                if change != "custom_hisparse_binding"
                else "a" * 64
            )
    if change in sources:
        sources[change] = "a" * 64
    path, launch = _strided_fixture(
        tmp_path,
        layout=layout,
        kernel=kernel,
        block=32 if runner == "V2" else 16,
        version="0.32.1" if change == "enabled_hisparse_other_version" else "0.32.0",
        heads=1 if runner == "V2" else 2,
        runtime_sources=sources,
    )
    if runner == "V2" and change not in ("unobserved_allocator", "stock_hisparse_binding"):
        enabled = change in (
            "enabled_stock_hisparse",
            "custom_hisparse_binding",
            "unrecorded_hisparse_binding",
            "enabled_hisparse_missing_helper",
            "enabled_hisparse_other_version",
        )
        _mutate(
            path,
            lambda r: r["resolved_config"]
            .setdefault("attention_config", {})
            .update(hisparse_config={} if enabled else None),
        )
    original = validate_observations(path, launch)["tp2"]
    assert original["status"] == "complete", original["diagnostics"]
    resources = original["resources"]

    def identify(record):
        if record["kind"] == "worker":
            record["cache"]["model_runner"] = {"class": runner_class}
            if recorded_kernel is not None:
                record["cache"]["model_runner"]["kernel_block_sizes"] = [recorded_kernel]
            if change == "padded":
                for view in record["cache"]["layer_tensors"].values():
                    view["shape"][-1] //= 2
            if change == "declared_padding":
                page = record["cache"]["groups"][0]["spec_page_size_bytes"]
                record["raw_cache_config"] = {"groups": [{"page_size_padded": page}]}
            if change in ("two_rows", "two_kernel_sizes"):
                cache = record["cache"]
                (allocation,) = cache["tensor_allocations"]
                cache["tensor_allocations"] = [
                    {**allocation, "layers": [name], "offset": i * allocation["layer_stride"]}
                    for i, name in enumerate(allocation["layers"])
                ]
                if change == "two_kernel_sizes":
                    view = cache["layer_tensors"][allocation["layers"][1]]
                    view["shape"][0] *= 2
                    view["shape"][2] //= 2
                    view["stride_bytes"][0] //= 2
                    view["stride_bytes"][1] //= 2
                    view["kernel_block_size_tokens"] //= 2

    _mutate(path, identify)
    imported = validate_observations(path, launch)["tp2"]
    assert (imported["status"] == "complete") == valid, imported["diagnostics"]
    # Detached evidence also enters replay and the public profile saver without rerunning indexed import.
    provenance = json.loads(resources["runtime_memory"]["provenance"])
    for artifact in provenance["artifacts"]:
        identify(artifact["evidence"])
    resources["runtime_memory"]["provenance"] = json.dumps(provenance)

    def bind():
        _runtime.GroupedPdObservation("decode", (resources["runtime_memory"]["provenance"], None, "auto"))

    if valid:
        bind()
        _merge_resources([resources], {}, source_references=True)
    else:
        diagnostic = (
            "requires a host-resident cache allocation" if change == "enabled_stock_hisparse" else "kernel block"
        )
        assert diagnostic in " ".join(imported["diagnostics"])
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            bind()
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _merge_resources([resources], {}, source_references=True)


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
@pytest.mark.parametrize("groups", [_ONE_GROUP, _TWO_GROUPS], ids=["one-group", "aliased-groups"])
def test_vllm_032_layer_strided_plan_imports_every_layout(tmp_path, layout, groups):
    from aisim import _runtime

    path, launch = _strided_fixture(tmp_path, layout=layout, groups=groups)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    resources = FpmResourceProfile.model_validate(result["resources"])
    # Smallest pool: decode DP0 has 95 blocks, two permanently reserved; each
    # pool block holds two layers of 256-byte pages.
    assert resources.runtime_memory.kv_cache_bytes == 93 * 2 * 256
    assert [group.num_layers for group in resources.cache_groups] == [2] * len(groups)
    assert {group.page_size_bytes for group in resources.cache_groups} == {512}
    _runtime.GroupedPdObservation("decode", (resources.runtime_memory.provenance, None, "auto"))


@pytest.mark.parametrize("mutation", ["block_axis", "rank", "storages"])
def test_vllm_032_typed_attention_layout_cannot_drop_its_binding(tmp_path, mutation):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    path, launch = _strided_fixture(tmp_path, layout="BLHNC", heads=1, content=16)
    original = validate_observations(path, launch)["tp2"]
    assert original["status"] == "complete", original["diagnostics"]

    def edit(record):
        if record["kind"] != "worker":
            return
        cache = record["cache"]
        if mutation == "storages":
            (allocation,) = cache["tensor_allocations"]
            (storage,) = cache["storages"]
            page, size = allocation["block_stride"] // 2, storage["size_bytes"] // 2
            cache["storages"], cache["tensor_allocations"] = [], []
            for i, name in enumerate(allocation["layers"]):
                key = f"storage{i}"
                cache["storages"].append({**storage, "storage_id": key, "size_bytes": size, "pointer": 1024 + i * size})
                cache["tensor_allocations"].append(
                    {
                        **allocation,
                        "storage_id": key,
                        "layers": [name],
                        "size": size,
                        "layer_stride": size,
                        "block_stride": page,
                    }
                )
                view = cache["layer_tensors"][name]
                view.update(storage_id=key, storage_offset_bytes=0)
                view["stride_bytes"][0] = page
        else:
            for view in cache["layer_tensors"].values():
                for field in ("shape", "stride_bytes"):
                    if mutation == "block_axis":
                        view[field][0], view[field][1] = view[field][1], view[field][0]
                    else:
                        view[field].pop(1)  # Removing a singleton head preserves every byte offset.
                view["block_axis"] = int(mutation == "block_axis")

    _mutate(path, edit)
    imported = validate_observations(path, launch)["tp2"]
    assert imported["status"] == "incomplete", imported["diagnostics"]
    for artifact in original["provenance"]["artifacts"]:
        edit(artifact["evidence"])
    resources = original["resources"]
    provenance = json.dumps(original["provenance"])
    resources["runtime_memory"]["provenance"] = provenance
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.GroupedPdObservation("decode", (provenance, None, "auto"))
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _merge_resources([resources], {}, source_references=True)


@pytest.mark.parametrize("field", ["cache", "raw_cache_config"])
@pytest.mark.parametrize("heads,named,valid", [(2, "LBHNC", False), (2, "LBNHC", True), (1, "LBHNC", True)])
@pytest.mark.parametrize("prefix_lm", [False, True])
def test_nixl_compaction_checks_named_and_physical_layouts(tmp_path, field, heads, named, valid, prefix_lm):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    path, launch = _strided_fixture(tmp_path, layout="LBNHC", heads=heads)

    def name_worker_layout(row):
        if prefix_lm:
            row["resolved_config"]["cache_config"]["enable_prefix_caching"] = False
            row["resolved_config"]["scheduler_config"]["enable_chunked_prefill"] = False
        if row["kind"] == "worker":
            row.setdefault(field, {})["kv_cache_layout"] = named
            if prefix_lm:
                cls = "vllm.model_executor.layers.attention.prefill_prefix_lm_attention.PrefillPrefixLMAttention"
                for group in row["cache"]["groups"]:
                    group["layer_classes"] = dict.fromkeys(group["layer_names"], cls)

    _mutate(path, name_worker_layout)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    memory = result["resources"]["runtime_memory"]
    if valid:
        _runtime.observed_model_dtype(memory["provenance"])
        _merge_resources([result["resources"]], {}, source_references=True)
    else:
        with pytest.raises(ValueError, match="kv_cache_layout"):
            _runtime.observed_model_dtype(memory["provenance"])
        with pytest.raises(ValueError, match="kv_cache_layout"):
            _merge_resources([result["resources"]], {}, source_references=True)


def test_nixl_archive_checks_selected_groups_in_both_phases(tmp_path):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    path, launch = _strided_fixture(tmp_path)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    resources = result["resources"]

    def raw():
        _runtime.GroupedPdObservation(
            "decode",
            (resources["runtime_memory"]["provenance"], None, "auto"),
            groups=json.dumps(resources["cache_groups"]),
        )

    raw()
    _merge_resources([resources], {}, source_references=True)
    group = resources["cache_groups"][0]
    original = group["block_size_tokens"]
    group["block_size_tokens"] = 2 * original
    with pytest.raises(ValueError, match="block_size_tokens"):
        raw()
    with pytest.raises(ValueError, match="block_size_tokens"):
        _merge_resources([resources], {}, source_references=True)
    group["block_size_tokens"] = original

    evidence = result["provenance"]
    for file in evidence["artifacts"]:
        record = file["evidence"]
        if record["phase"] == "decode":
            group = record["cache"]["groups"][0]
            group.update(spec_type="vllm.v1.kv_cache_interface.SlidingWindowSpec", sliding_window=32)
    resources["runtime_memory"]["provenance"] = json.dumps(evidence)
    with pytest.raises(ValueError, match="sliding_window"):
        raw()
    with pytest.raises(ValueError, match="sliding_window"):
        _merge_resources([resources], {}, source_references=True)


@pytest.mark.parametrize(
    "change",
    [
        "scheduler_raw_blocks",
        "worker_tp",
        "scheduler_dp",
        "allocation_offset",
        "second_layer_offset",
        "overlap",
        "host",
        "shared_slot",
        "element_width",
    ],
)
def test_nixl_archive_checks_recorded_pool_topology_and_view_offsets(tmp_path, change):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    # Two layers of one non-dense allocation use different byte offsets.
    path, launch = _strided_fixture(tmp_path, layout="BLHNC" if change in ("overlap", "host") else "LHBNC")
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    resources = result["resources"]
    _runtime.observed_model_dtype(resources["runtime_memory"]["provenance"])
    _merge_resources([resources], {}, source_references=True)

    def edit(record):
        if change == "element_width" and record["kind"] == "worker":
            # Both ends must reject a one-byte view of the resolved bfloat16 cache.
            for view in record["cache"]["layer_tensors"].values():
                view["element_size_bytes"] = 1
            return
        if record["phase"] != "decode" or record["dp_rank"] != 0:
            return
        cache = record["cache"]
        if record["kind"] == "scheduler":
            if change == "scheduler_raw_blocks":
                record.setdefault("raw_cache_config", {})["num_blocks"] = cache["num_blocks"] - 1
            elif change == "scheduler_dp":
                record["resolved_config"]["parallel_config"]["data_parallel_size"] *= 2
        elif record["tp_rank"] == 1:
            if change == "worker_tp":
                record["resolved_config"]["parallel_config"]["tensor_parallel_size"] *= 2
            elif change == "allocation_offset":
                cache["tensor_allocations"][0]["offset"] = cache["storages"][0]["size_bytes"]
            elif change == "second_layer_offset":
                # Keep the view inside the backing storage while moving it outside its layer.
                cache["layer_tensors"]["layer1"]["storage_offset_bytes"] -= 2
            elif change == "overlap":
                # Each 512-byte block has two 256-byte layers. Move the second into the first.
                allocation = cache["tensor_allocations"][0]
                cache["tensor_allocations"] = [
                    {**allocation, "layers": ["layer0"]},
                    {**allocation, "layers": ["layer1"], "offset": 128},
                ]
                cache["layer_tensors"]["layer1"]["storage_offset_bytes"] = 128
            elif change == "host":
                cache["tensor_allocations"][0]["host_resident"] = True
            elif change == "shared_slot":
                allocation = cache["tensor_allocations"][0]
                allocation["shared_by"] = allocation.pop("layers")
                del allocation["layer_stride"]
                cache["layer_tensors"]["layer1"]["storage_offset_bytes"] = 0

    if change != "scheduler_raw_blocks":
        _mutate(path, edit)
        assert validate_observations(path, launch)["tp2"]["status"] == "incomplete"
    for file in result["provenance"]["artifacts"]:
        edit(file["evidence"])
    memory = resources["runtime_memory"]
    memory["provenance"] = json.dumps(result["provenance"])
    diagnostic = "worker roster" if change in ("worker_tp", "scheduler_dp") else "kv_cache_bytes"
    with pytest.raises(ValueError, match=diagnostic):
        _runtime.observed_model_dtype(memory["provenance"])
    with pytest.raises(ValueError, match=diagnostic):
        _merge_resources([resources], {}, source_references=True)


def test_detached_window_retention_must_fit_the_selected_cache_group(tmp_path):
    from aisim import _runtime

    path, launches = observation_fixture(tmp_path)
    original = validate_observations(path, launches)["tp2"]
    assert original["status"] == "complete", original["diagnostics"]
    source = original["provenance"]
    for count in (None, 0, 32):
        for artifact in source["artifacts"]:
            record = artifact["evidence"]
            for group in record["cache"]["groups"][:1] + record.get("raw_cache_config", {}).get("groups", [])[:1]:
                group.update(spec_type=_V033_SPEC + "SlidingWindowSpec", sliding_window=32)
                if count is None:
                    group.pop("extra_retained_tokens", None)
                else:
                    group["extra_retained_tokens"] = count
        captured = (json.dumps(source), None, "auto")
        if count in (None, 0):
            _runtime.GroupedPdObservation("decode", captured)
        else:
            with pytest.raises(ValueError, match="retention|kv_cache_bytes"):
                _runtime.GroupedPdObservation("decode", captured)


@pytest.mark.parametrize(
    "version,plan",
    [
        ("0.33.0", "reordered"),
        ("0.33.0", "duplicate"),
        ("0.33.0", "omitted"),
        ("0.33.0", "empty"),
        ("0.33.0", "scalar_only"),
        ("0.33.0", "scalar_extra"),
        ("0.33.0", "scalar_changed"),
        ("0.33.0", "mixed"),
        ("0.33.0", "mixed_reversed"),
        ("0.33.0", "mixed_duplicate"),
        ("0.33.0", "mixed_duplicate_reversed"),
        ("0.33.0", "device_resident"),
        ("0.33.0", "host_resident"),
        ("0.33.0", "bound_host_resident"),
        ("0.32.0", "reordered"),
        ("0.32.0", "scalar_only"),
        ("0.32.0", "scalar_extra"),
        ("0.32.0", "scalar_changed"),
        ("0.32.0", "mixed"),
        ("0.32.0", "mixed_reversed"),
        ("0.32.0", "mixed_duplicate"),
        ("0.32.0", "mixed_duplicate_reversed"),
        ("0.32.0", "scalar_device_resident"),
        ("0.32.0", "scalar_host_resident"),
        ("0.32.0", "geometry_free"),
    ],
)
def test_nixl_raw_allocation_plan_accounts_for_every_bound_allocation(tmp_path, monkeypatch, version, plan):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "fpm_memory_observer", legacy)
    from collector.fpm_forward.runtime.instrumentation.observer import _raw_cache

    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    if version == "0.32.0":
        path, launch = _strided_fixture(tmp_path, layout="LBHNC", groups=_TWO_GROUPS, block=32, kernel=16, heads=1)
        if plan.startswith("mixed"):

            def split_offsets(record):
                if record["kind"] != "worker":
                    return
                cache = record["cache"]
                width = cache["allocated_cache_bytes"]
                cache["allocated_cache_bytes"] = cache["storages"][0]["size_bytes"] = 2 * width
                cache["available_cache_bytes"] += width
                for i, allocation in enumerate(cache["tensor_allocations"]):
                    allocation.update(size=2 * width, offset=i * width)
                    for name in allocation["layers"]:
                        cache["layer_tensors"][name]["storage_offset_bytes"] += i * width

            _mutate(path, split_offsets)
    else:
        path, launch = observation_fixture(tmp_path, layout="glm_tp4" if plan.startswith("mixed") else "mamba_hybrid")
    original = validate_observations(path, launch)["tp2"]
    assert original["status"] == "complete", original["diagnostics"]

    def edit(record):
        if record["kind"] != "worker" or record["phase"] != "decode" or record["tp_rank"] != 0:
            return
        fields = ("layers", "offset", "size", "block_stride", "layer_stride")
        raw = [{key: row[key] for key in fields} for row in reversed(record["cache"]["tensor_allocations"])]
        assert len(raw) > 1
        if plan.startswith("scalar_"):
            config = SimpleNamespace(
                num_blocks=record["cache"]["num_blocks"],
                kv_cache_groups=[],
                kv_cache_tensors=[SimpleNamespace(**row) for row in raw],
            )
            raw = _raw_cache(config)["tensor_allocations"]
            assert all(row.keys() == {"offset", "size", "block_stride"} for row in raw)
        if plan == "bound_host_resident":
            record["cache"]["tensor_allocations"][0]["host_resident"] = True
        elif plan.endswith("_resident"):
            raw[0]["host_resident"] = "host" in plan
        elif plan.startswith("mixed"):
            zero = next(row for row in reversed(raw) if row["offset"] == 0)
            other = next(row for row in raw if row["offset"] > 0)
            raw.remove(zero)
            raw.remove(other)
            # Both rows share block_stride and size. Only one can satisfy the specific offset.
            # The two anonymous projections still have to bind distinct allocations.
            flexible = {"size": zero["size"], "block_stride": zero["block_stride"]}
            specific = {"size": zero["size"], "offset": zero["offset"]}
            if "duplicate" in plan:
                flexible = {"block_stride": other["block_stride"], "offset": other["offset"]}
                specific["offset"] = other["offset"]
            raw.extend([specific, flexible] if plan.endswith("reversed") else [flexible, specific])
        elif plan == "geometry_free":
            raw = [{} for _ in raw]
        elif plan == "scalar_extra":
            raw.append(raw[0])
        elif plan == "scalar_changed":
            raw[0]["block_stride"] *= 2
        elif plan == "duplicate":
            raw[1] = raw[0]
        elif plan == "omitted":
            raw.pop()
        elif plan == "empty":
            raw.clear()
        record.setdefault("raw_cache_config", {})["tensor_allocations"] = raw

    _mutate(path, edit, derive=False)
    imported = validate_observations(path, launch)["tp2"]
    resources = original["resources"]
    for artifact in original["provenance"]["artifacts"]:
        edit(artifact["evidence"])
        assert artifact["evidence"] == json.loads((path.parent / artifact["path"]).read_text())
    memory = resources["runtime_memory"]
    memory["provenance"] = json.dumps(original["provenance"])
    valid = plan in ("reordered", "scalar_only", "mixed", "mixed_reversed", "device_resident", "scalar_device_resident")
    if version == "0.33.0":
        # The indexed hybrid writer preserves the exact ordered raw copy. Older or custom
        # standalone observations can retain a projection of the same bound allocations.
        kind = "scheduler" if plan == "bound_host_resident" else "worker"
        assert imported["diagnostics"] == [_raw_refusal("decode", kind, 0, "tensor_allocations")]
    elif valid:
        assert imported["status"] == "complete", imported["diagnostics"]
    else:
        assert imported["status"] == "incomplete"
        assert "cache allocation" in " ".join(imported["diagnostics"])
    if valid:
        records = [artifact["evidence"] for artifact in original["provenance"]["artifacts"]]
        assert json.loads(_runtime.nixl_worker_observations(json.dumps(records)))
        _runtime.GroupedPdObservation("decode", (memory["provenance"], None, "auto"))
        _merge_resources([resources], {}, source_references=True)
    else:
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _runtime.GroupedPdObservation("decode", (memory["provenance"], None, "auto"))
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _merge_resources([resources], {}, source_references=True)


@pytest.mark.parametrize(
    "group,offset,valid",
    [
        ({}, 1, False),
        ({}, 2, True),
        ({"host_resident": True}, 0, False),
        ({"enable_kv_transfer": False}, 0, False),
        ({"is_eagle_group": True}, 0, False),
        ({"role": "hisparse_indexer"}, 0, False),
        ({"role": "HISPARSE_SOURCE"}, 0, False),
        ({"host_resident": False, "enable_kv_transfer": True, "is_eagle_group": False, "role": "DEFAULT"}, 0, True),
        ({"role": "default"}, 0, True),
    ],
)
def test_grouped_gpu_pool_checks_retained_group_placement_and_tensor_offset(tmp_path, group, offset, valid):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    path, launch = _strided_fixture(tmp_path, layout="LBHNC")
    original = validate_observations(path, launch)["tp2"]
    assert original["status"] == "complete", original["diagnostics"]

    def edit(record):
        if record["kind"] != "worker":
            return
        cache = record["cache"]
        allocation = cache["tensor_allocations"][0]
        allocation["offset"] = offset
        record["raw_cache_config"] = {"groups": [group], "tensor_allocations": [dict(allocation)]}
        for view in cache["layer_tensors"].values():
            # Leave two padding bytes in each row. Either offset fits the allocation.
            view["shape"][-1] -= 1
            view["storage_offset_bytes"] += offset

    _mutate(path, edit)
    imported = validate_observations(path, launch)["tp2"]
    assert (imported["status"] == "complete") == valid, imported["diagnostics"]
    resources = original["resources"]
    for artifact in original["provenance"]["artifacts"]:
        edit(artifact["evidence"])
    memory = resources["runtime_memory"]
    memory["provenance"] = json.dumps(original["provenance"])
    if valid:
        _runtime.GroupedPdObservation("decode", (memory["provenance"], None, "auto"))
        _merge_resources([resources], {}, source_references=True)
    else:
        diagnostic = "tensor storage byte offset" if offset else "raw cache group"
        assert diagnostic in " ".join(imported["diagnostics"])
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _runtime.GroupedPdObservation("decode", (memory["provenance"], None, "auto"))
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _merge_resources([resources], {}, source_references=True)


@pytest.mark.parametrize("device", ["cuda:0", None, "cpu"])
def test_bare_strided_worker_layout_requires_gpu_backing_when_recorded(tmp_path, device):
    from aisim import _runtime

    path, launches = _strided_fixture(tmp_path, layout="LBNHC", heads=2)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    worker = next(
        item["evidence"] for item in result["provenance"]["artifacts"] if item["evidence"]["kind"] == "worker"
    )
    for row in worker["cache"]["tensor_allocations"]:
        row["host_resident"] = False
    for storage in worker["cache"]["storages"]:
        if device is None:
            storage.pop("device", None)
        else:
            storage["device"] = device
    if device == "cpu":
        with pytest.raises(ValueError, match="storage device"):
            _runtime.nixl_worker_observations(json.dumps([worker]))
    else:
        [observed] = json.loads(_runtime.nixl_worker_observations(json.dumps([worker])))
        assert observed["gpu_cache_layout"] == "LBNHC"


@pytest.mark.parametrize("split_buffer", [False, True])
def test_v033_layer_strided_cache_uses_one_backing_buffer_before_compaction(tmp_path, split_buffer):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    path, launch = observation_fixture(tmp_path, layout="mamba_hybrid")
    original = validate_observations(path, launch)["tp2"]
    assert original["status"] == "complete", original["diagnostics"]

    def edit(record):
        if record["kind"] != "worker":
            return
        cache = record["cache"]
        (storage,) = cache["storages"]
        half = storage["size_bytes"] // 2
        if split_buffer:
            cache["storages"] = [
                {**storage, "storage_id": f"s{i}", "size_bytes": half, "pointer": storage["pointer"] + i * half}
                for i in range(2)
            ]
        rows = []
        for allocation in cache["tensor_allocations"]:
            for i, name in enumerate(allocation["layers"]):
                row = {**allocation, "layers": [name]}
                if split_buffer:
                    row.update(storage_id=f"s{i}", size=half)
                    for view in cache["layer_tensors"][name]:
                        view["storage_id"] = row["storage_id"]
                        view["storage_offset_bytes"] -= i * half
                else:
                    row["offset"] += i * row["layer_stride"]
                rows.append(row)
        cache["tensor_allocations"] = rows
        record.setdefault("raw_cache_config", {})["tensor_allocations"] = [
            {field: row[field] for field in ("size", "offset", "block_stride")} for row in rows
        ]

    _mutate(path, edit)
    imported = validate_observations(path, launch)["tp2"]
    resources = original["resources"]
    for artifact in original["provenance"]["artifacts"]:
        edit(artifact["evidence"])
    memory = resources["runtime_memory"]
    memory["provenance"] = json.dumps(original["provenance"])
    if split_buffer:
        assert imported["status"] == "incomplete"
        assert "require one backing storage" in " ".join(imported["diagnostics"])
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _runtime.GroupedPdObservation("decode", (memory["provenance"], None, "auto"))
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _merge_resources([resources], {}, source_references=True)
    else:
        assert imported["status"] == "complete", imported["diagnostics"]
        _runtime.GroupedPdObservation("decode", (memory["provenance"], None, "auto"))
        _merge_resources([resources], {}, source_references=True)


@pytest.mark.parametrize("layout", ["LBHNC", "LBNHC"])
def test_vllm_032_kernel_block_subdivision_keeps_manager_block_stride(tmp_path, layout):
    path, launch = _strided_fixture(tmp_path, layout=layout, kernel=8)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert result["resources"]["runtime_memory"]["kv_cache_bytes"] == 93 * 2 * 256


@pytest.mark.parametrize("layout", ["LBHNC", "LBNHC", "LHBNC"])
def test_vllm_032_layer_outer_aliases_allow_a_smaller_last_group(tmp_path, layout):
    from aisim import _runtime

    groups = (*_TWO_GROUPS, ("layer4",))
    path, launch = _strided_fixture(tmp_path, layout=layout, groups=groups)

    result = validate_observations(path, launch)["tp2"]

    assert result["status"] == "complete", result["diagnostics"]
    resources = FpmResourceProfile.model_validate(result["resources"])
    assert [group.num_layers for group in resources.cache_groups] == [2, 2, 1]
    _runtime.GroupedPdObservation("decode", (resources.runtime_memory.provenance, None, "auto"))
    # The smaller alias uses only part of the two-layer backing pool; it does
    # not add storage or change which block owns any shared byte.
    assert resources.runtime_memory.kv_cache_bytes == 93 * 2 * 256


def _legacy_field(cache):
    cache["tensor_allocations"][0]["shared_by"] = cache["tensor_allocations"][0]["layers"]


def _wrong_layer_offset(cache):
    cache["layer_tensors"]["layer1"]["storage_offset_bytes"] += 256


def _overlapping_layers(cache):
    # LBNHC layer pages need count * 256 bytes; a 256-byte layer stride overlaps.
    cache["tensor_allocations"][0]["layer_stride"] = 256
    cache["layer_tensors"]["layer1"]["storage_offset_bytes"] = 256


def _wrong_block_stride(cache):
    cache["tensor_allocations"][0]["block_stride"] *= 2


def _past_storage_end(cache):
    cache["tensor_allocations"][0]["offset"] = 256
    for name in ("layer0", "layer1"):
        cache["layer_tensors"][name]["storage_offset_bytes"] += 256


def _host_resident(cache):
    cache["tensor_allocations"][0]["host_resident"] = True


def _mixed_views(cache):
    view = cache["layer_tensors"]["layer1"]
    view["stride_bytes"] = [view["stride_bytes"][0], 32, 16, 2]


def _mixed_groups(cache):
    first, second = cache["tensor_allocations"]
    first["layers"], second["layers"] = ["layer0", "layer2"], ["layer1", "layer3"]


def _same_group_alias(cache):
    allocation = cache["tensor_allocations"][0]
    allocation["layers"] = ["layer0"]
    cache["tensor_allocations"].append({**allocation, "layers": ["layer1"]})
    cache["layer_tensors"]["layer1"]["storage_offset_bytes"] = 0


@pytest.mark.parametrize(
    "layout,groups,edit,diagnostic",
    [
        ("LBNHC", _ONE_GROUP, _legacy_field, "shared_by plan"),
        ("LBNHC", _ONE_GROUP, _wrong_layer_offset, "offsets contradict"),
        ("LBNHC", _ONE_GROUP, _overlapping_layers, "pages overlap"),
        ("BLNHC", _ONE_GROUP, _wrong_block_stride, "block stride"),
        ("LBNHC", _ONE_GROUP, _past_storage_end, "backing storage"),
        ("LBNHC", _ONE_GROUP, _host_resident, "host-resident"),
        ("LBNHC", _ONE_GROUP, _mixed_views, "different physical views"),
        ("LBNHC", _TWO_GROUPS, _mixed_groups, "one cache group"),
        ("LBNHC", _ONE_GROUP, _same_group_alias, "same bytes"),
    ],
)
def test_vllm_032_layer_strided_plan_rejects_unproven_placement(tmp_path, layout, groups, edit, diagnostic):
    path, launch = _strided_fixture(tmp_path, layout=layout, groups=groups)
    _mutate(path, lambda record: edit(record["cache"]) if record["kind"] == "worker" else None)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None
    assert diagnostic in " ".join(result["diagnostics"])


def test_vllm_032_aliased_groups_must_agree_on_block_ownership(tmp_path):
    from aisim import _runtime

    path, launch = _strided_fixture(tmp_path, groups=_TWO_GROUPS)
    original = validate_observations(path, launch)["tp2"]
    assert original["status"] == "complete", original["diagnostics"]

    def block_outer_second_group(record):
        # Group 1 reuses the same bytes in BLNHC order, so one byte would
        # belong to different pool blocks in the two aliased groups.
        if record["kind"] != "worker":
            return
        cache = record["cache"]
        strides = _layout_strides(_LAYOUTS["BLNHC"], (2, cache["num_blocks"], 2, 16, 8))
        cache["tensor_allocations"][1].update(layer_stride=strides[0], block_stride=strides[1])
        for index, name in enumerate(("layer2", "layer3")):
            cache["layer_tensors"][name].update(
                storage_offset_bytes=index * strides[0], stride_bytes=[strides[1], strides[2], strides[3], 2]
            )

    _mutate(path, block_outer_second_group)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert "pool block ownership" in " ".join(result["diagnostics"])
    worker = next(a["evidence"] for a in original["provenance"]["artifacts"] if a["evidence"]["kind"] == "worker")
    block_outer_second_group(worker)
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.nixl_worker_observations(json.dumps([worker]), None)


def test_vllm_032_allocations_at_different_offsets_cannot_overlap(tmp_path):
    path, launch = _strided_fixture(tmp_path, groups=(("layer0", "layer1"), ("layer2",)))

    def shifted_second_group(record):
        if record["kind"] == "worker":
            record["cache"]["tensor_allocations"][1]["offset"] = 256
            record["cache"]["layer_tensors"]["layer2"]["storage_offset_bytes"] = 256

    _mutate(path, shifted_second_group)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert "different offsets overlap" in " ".join(result["diagnostics"])


def test_layer_strided_plan_is_bound_to_its_audited_runtime_version(tmp_path):
    path, launch = _strided_fixture(tmp_path, version="0.28.0")
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "incomplete"
    assert "layer-strided plan" in " ".join(result["diagnostics"])


def _phase_records(path, phase, kind):
    index = json.loads(path.read_text())
    artifacts = index["configurations"]["tp2"]["attempts"][0]["phases"][phase]["artifacts"]
    records = [
        json.loads((path.parent / artifact["path"]).read_text())
        for artifact in artifacts
        if artifact.get("kind") == "observation"
    ]
    return [record for record in records if record["kind"] == kind]


def _evidence(result):
    memory = result["resources"]["runtime_memory"]
    return tuple(memory.get(name) for name in ("enable_prefix_caching", "mamba_cache_mode", "hash_block_size_tokens"))


def glm_tp4_cache_groups():
    """GLM-5.3-Flash groups with the audited DS layout of the vLLM 0.33.0 P/D run.

    The four KDA groups come first, each with one prefill checkpoint block aligned to 16 tokens, then the attention
    group and the tail group. Every page is one 13,516,800-byte pool block.

    Only the tail ring takes no part in prefix caching. Every group holds the transfer bytes that the import computes
    for this cache shape.
    """
    page = 13_516_800
    return [
        *(
            {
                "name": f"runtime_group_{index}",
                "kind": "state",
                "num_layers": layers,
                "block_size_tokens": 2176,
                "page_size_bytes": page,
                "sliding_window": None,
                "blocks_per_request": 1,
                "prefill_checkpoint_blocks": 1,
                "prefill_checkpoint_alignment": 16,
                "prefix_cacheable": True,
                "transfer_bytes_per_block": 9_768_960,
            }
            for index, layers in enumerate((9, 9, 8, 8))
        ),
        {
            "name": "runtime_group_4",
            "kind": "attention",
            "num_layers": 22,
            "block_size_tokens": 2176,
            "page_size_bytes": page,
            "sliding_window": None,
            "prefix_cacheable": True,
            "transfer_bytes_per_block": 21_978_496,
        },
        {
            "name": "runtime_group_5",
            "kind": "state",
            "num_layers": 11,
            "block_size_tokens": 4,
            "page_size_bytes": page,
            "sliding_window": None,
            "blocks_per_request": 1,
            "prefix_cacheable": False,
            "transfer_bytes_per_block": 92_288,
        },
    ]


def test_glm_tp4_observations_import_state_groups(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    resources = result["resources"]
    assert resources["cache_groups"] == glm_tp4_cache_groups()
    assert resources["runtime_memory"]["kv_cache_bytes"] == 13_696 * 13_516_800 == 185_126_092_800
    assert _evidence(result) == (True, "align", 2176)
    FpmResourceProfile.model_validate(resources)


_GLM_SCHEDULER = "prefill scheduler of DP rank 0"


@pytest.mark.parametrize(
    "concurrency,diagnostic",
    [
        # The value of the live record: 13,697 / 495. For one request at 1,048,576 tokens, vLLM counts 482 attention
        # blocks, 2 + 1 blocks of each of the 4 KDA groups in align mode and 1 tail block (kv_cache_utils.py:1076-1087).
        (27.67070707070707, None),
        # A count without the checkpoint block gives 491 blocks per request.
        (
            13_697 / 491,
            f"{_GLM_SCHEDULER} records kv_cache_max_concurrency 27.89613034623218, which gives 491.000 blocks per "
            "request, but its cache groups reserve 495",
        ),
        (None, f"{_GLM_SCHEDULER} lacks a positive kv_cache_max_concurrency"),
        (0, f"{_GLM_SCHEDULER} lacks a positive kv_cache_max_concurrency"),
        (-27.67070707070707, f"{_GLM_SCHEDULER} lacks a positive kv_cache_max_concurrency"),
        (True, f"{_GLM_SCHEDULER} lacks a positive kv_cache_max_concurrency"),
    ],
    ids=["vllm", "no_checkpoint_block", "missing", "zero", "negative", "bool"],
)
def test_v033_glm_scheduler_concurrency_must_follow_its_cache_groups(tmp_path, concurrency, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    _mutate(
        path,
        lambda record: record["cache"].update(kv_cache_max_concurrency=concurrency)
        if record["kind"] == "scheduler"
        else None,
    )
    result = validate_observations(path, launches)["tp2"]
    if diagnostic is None:
        assert result["status"] == "complete", result["diagnostics"]
        assert result["resources"]["runtime_memory"]["kv_cache_bytes"] == 13_696 * 13_516_800
        assert result["resources"]["cache_groups"] == glm_tp4_cache_groups()
        return
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


def _startup_record(mode, specs, concurrency):
    """A vLLM 0.33.0 scheduler record of 13,697 blocks at 1,048,576 tokens, one group per (class, block).

    Each Mamba group holds one prefill checkpoint block, as in the live GLM-5.3-Flash record.
    """
    groups = [
        {"spec_type": _V033_SPEC + spec, "block_size_tokens": block}
        | ({"state": {"num_speculative_blocks": 0, "num_prefill_checkpoint_blocks": 1}} if spec == "MambaSpec" else {})
        for spec, block in specs
    ]
    return {
        "phase": "decode",
        "dp_rank": 1,
        "cache": {
            "num_blocks": 13_697,
            "mamba_cache_mode": mode,
            "groups": groups,
            "kv_cache_max_concurrency": concurrency,
        },
        "resolved_config": {"model_config": {"max_model_len": 1_048_576}},
    }


# The scheduler groups of the live GLM-5.3-Flash record: 4 KDA groups, the attention group and the tail ring.
_GLM_SPECS = [*[("MambaSpec", 2176)] * 4, ("MLAAttentionSpec", 2176), ("CircularBufferSpec", 4)]


@pytest.mark.parametrize(
    "mode,specs,concurrency,blocks",
    [
        # In mode none vLLM counts 1 + k blocks for a Mamba group (kv_cache_interface.py:1140-1141): 482 + 1 + 4 x 1.
        ("none", _GLM_SPECS, 13_697 / 487, None),
        ("none", _GLM_SPECS, 13_697 / 495, 487),
        # The value of the live record: in align mode 2 + k + c blocks (:1135-1139), 482 + 1 + 4 x 3.
        ("align", _GLM_SPECS, 27.67070707070707, None),
        # vLLM counts one block for a ring (:982-985) and cdiv(1,048,576, 64) for a full-attention group (:643-648).
        ("none", [("FullAttentionSpec", 64), ("CircularBufferSpec", 128)], 13_697 / 16_385, None),
        # vLLM's count for a windowed group also covers the tokens in flight (:918-944), which the check does not model.
        ("align", [("SlidingWindowSpec", 64), ("MambaSpec", 64)], 1.0, None),
    ],
    ids=["none", "none_with_the_align_count", "align", "ring", "windowed"],
)
def test_v033_startup_concurrency_follows_the_mamba_cache_mode(mode, specs, concurrency, blocks):
    record = _startup_record(mode, specs, concurrency)
    if blocks is None:
        runtime_observations._validate_startup_concurrency(record)
        return
    with pytest.raises(ValueError, match=f"but its cache groups reserve {blocks}$"):
        runtime_observations._validate_startup_concurrency(record)


@pytest.mark.parametrize("layout", ["mamba_hybrid", "glm_tp4"])
def test_import_reads_the_staged_model_configuration_not_the_launch_path(tmp_path, layout):
    # Finalization and the collection verifier recheck saved evidence when the launch path can be gone. The fp8 KV
    # cache of the GLM layout takes its FMHA label from the configuration that the probe staged. The bfloat16 KV cache
    # of the hybrid layout needs no staged configuration.
    path, launches = observation_fixture(tmp_path, layout=layout)
    phases = json.loads(path.read_text())["configurations"]["tp2"]["attempts"][0]["phases"]
    staged = [Path(item["path"]).name for phase in phases.values() for item in phase["artifacts"]]
    assert staged.count("model-config.json") == (2 if layout == "glm_tp4" else 0)
    Path(launches["tp2"]["model_config"]["path"]).unlink()
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]


def _sidecar_fixture(tmp_path):
    """GLM evidence of a checkpoint that names its NVFP4 quantization only in its declared hf_quant_config.json."""
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    config = launches["tp2"]["model_config"]
    model = Path(config["path"])
    model.write_text('{"model_type":"example"}')
    sidecar = model.parent / "hf_quant_config.json"
    sidecar.write_text(json.dumps({"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"}}))
    config.update(
        sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        source_files={sidecar.name: hashlib.sha256(sidecar.read_bytes()).hexdigest()},
    )
    _replace_launch(path, launches)
    _mutate(
        path,
        lambda record: record.update(
            model_config_sha256=config["sha256"], model_config_source_files=config["source_files"]
        ),
    )
    stage_model_config(path)
    return path, launches


def test_fp8_kv_import_reads_the_staged_sidecar_beside_the_staged_configuration(tmp_path):
    path, launches = _sidecar_fixture(tmp_path)
    # Without its sidecar this checkpoint names no quantization, and its FMHA label would be bfloat16. The loader
    # reads the staged copy and the staged sidecar beside it, so the launch files can be gone.
    model = Path(launches["tp2"]["model_config"]["path"])
    model.unlink()
    (model.parent / "hf_quant_config.json").unlink()
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        ("missing", "runtime phase must stage exactly one model-config.json, found 0"),
        ("second_copy", "runtime phase must stage exactly one model-config.json, found 2"),
        ("other_digest", "staged model-config.json differs from the launch model configuration SHA-256"),
        ("undeclared_sidecar", "staged hf_quant_config.json is not declared in model_config.source_files"),
        ("unlisted_sidecar", "staged hf_quant_config.json is not declared in model_config.source_files"),
        ("unstaged_sidecar", "declared hf_quant_config.json is not staged beside model-config.json"),
        ("other_sidecar_digest", "staged hf_quant_config.json differs from its declared SHA-256"),
    ],
)
def test_fp8_kv_import_refuses_a_missing_or_mismatched_staged_file(tmp_path, case, diagnostic):
    declared = case in {"unstaged_sidecar", "other_sidecar_digest"}
    path, launches = _sidecar_fixture(tmp_path) if declared else observation_fixture(tmp_path, layout="glm_tp4")
    assert validate_observations(path, launches)["tp2"]["status"] == "complete"
    index = json.loads(path.read_text())
    artifacts = index["configurations"]["tp2"]["attempts"][0]["phases"]["prefill"]["artifacts"]
    staged = {Path(item["path"]).name: item for item in artifacts if item["kind"] == "runtime-artifact"}

    def write(relative, payload, *, listed=True):
        target = path.parent / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        if listed:
            digest = hashlib.sha256(payload).hexdigest()
            artifacts.append({"path": relative, "sha256": digest, "kind": "runtime-artifact"})

    if case == "missing":
        artifacts.remove(staged["model-config.json"])
    elif case == "second_copy":
        write("prefill/copy/model-config.json", (path.parent / "prefill/model-config.json").read_bytes())
    elif case == "other_digest":
        artifacts.remove(staged["model-config.json"])
        write("prefill/model-config.json", b'{"model_type":"other"}')
    elif case in {"undeclared_sidecar", "unlisted_sidecar"}:
        # The loader would merge a sidecar beside the staged copy, so an unlisted one is refused too.
        write("prefill/hf_quant_config.json", b"{}", listed=case == "undeclared_sidecar")
    elif case == "unstaged_sidecar":
        artifacts.remove(staged["hf_quant_config.json"])
    else:
        artifacts.remove(staged["hf_quant_config.json"])
        write("prefill/hf_quant_config.json", b"{}")
    path.write_text(json.dumps(index))
    assert validate_observations(path, launches)["tp2"]["diagnostics"] == [f"tp2: {diagnostic}"]


# The labels of an FP8 block checkpoint such as GLM-5.3-Flash with an fp8 KV cache. Every published GLM-5.3-Flash and
# DeepSeek V4.1 profile with an fp8 KV cache has this FMHA label.
_FP8_BLOCK_PRECISION = {
    "gemm_quant_mode": "fp8_block",
    "moe_quant_mode": "fp8_block",
    "fmha_quant_mode": "fp8",
    "kvcache_quant_mode": "fp8",
}


def _fp8_block_evidence(root, precision):
    """GLM evidence of the packaged GLM-5.3-Flash checkpoint with ``precision``, staged as the probe stages it."""
    path, launches = observation_fixture(root, layout="glm_tp4")
    launch = launches["tp2"]
    model = Path(launch["model_config"]["path"])
    model.write_bytes((_MODEL_CONFIGS / "zai-org--GLM-5.3-Flash_config.json").read_bytes())
    launch["model_config"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    launch["precision"].update(precision)
    _replace_launch(path, launches)

    def fp8_block(record):
        record["model_config_sha256"] = launch["model_config"]["sha256"]
        # The vLLM quantization of this checkpoint: FP8 weights in 128 x 128 blocks with dynamic activation scales.
        record["resolved_config"]["model_config"]["quantization"] = "fp8"
        record["resolved_config"]["quantization_config"] = {
            "type": "vllm.model_executor.layers.quantization.fp8.Fp8Config",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }

    _mutate(path, fp8_block)
    stage_model_config(path)
    return path, launches


@pytest.mark.usefixtures("no_models_or_timing_data")
def test_one_fp8_block_precision_passes_the_probe_preview_the_import_and_collection_planning(tmp_path):
    from collector.fpm_forward.runtime_probe import build_runtime_probe_plan

    precision = _FP8_BLOCK_PRECISION
    for name in ("plan", "plan-bfloat16"):
        (tmp_path / name).mkdir()
    # Collection planning: the profile deployment has the same labels, and the planner rechecks the probe launch.
    plan, _ = _probe_backed_glm_plan(tmp_path / "plan", precision=precision)
    assert {(cell.fmha_quant_mode, cell.kv_cache_dtype) for cell in plan.cells} == {("fp8", "fp8")}
    # The probe preview of that launch, which runs before any GPU work.
    launch, bundle = plan.runtime_launch, plan.runtime_instrumentation
    assert {name: launch["precision"][name] for name in precision} == precision
    build_runtime_probe_plan("gb300-tp4", launch, bundle)
    # The import of staged evidence with the same labels.
    path, launches = _fp8_block_evidence(tmp_path / "import", precision)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]

    # The FMHA label of the compute dtype fails every step, and each text names the checkpoint-native fp8.
    wrong = {**precision, "fmha_quant_mode": "bfloat16"}
    with pytest.raises(ValueError) as error:
        build_runtime_probe_plan("gb300-tp4", {**launch, "precision": {**launch["precision"], **wrong}}, bundle)
    assert str(error.value) == "precision.fmha_quant_mode='bfloat16' does not match checkpoint-native 'fp8'"
    path, launches = _fp8_block_evidence(tmp_path / "import-bfloat16", wrong)
    assert validate_observations(path, launches)["tp2"]["diagnostics"] == [
        "tp2: FMHA precision 'bfloat16' differs from the checkpoint-native 'fp8' for KV-cache dtype 'fp8'"
    ]
    with pytest.raises(ValueError) as error:
        _probe_backed_glm_plan(tmp_path / "plan-bfloat16", precision=wrong)
    assert str(error.value).startswith(
        "FPM collection profile identity mismatch: fmha_quant_mode: resolved='fp8', profile='bfloat16';"
    )


def test_mamba_hybrid_observations_import_state_groups(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert result["resources"]["cache_groups"] == [
        {
            "name": "runtime_group_0",
            "kind": "attention",
            "num_layers": 2,
            "block_size_tokens": 64,
            "page_size_bytes": 16_384,
            "sliding_window": None,
            "prefix_cacheable": True,
        },
        *(
            {
                "name": f"runtime_group_{index}",
                "kind": "state",
                "num_layers": 2,
                "block_size_tokens": 64,
                "page_size_bytes": 16_384,
                "sliding_window": None,
                "blocks_per_request": 1,
                "prefill_checkpoint_blocks": 0,
                "prefix_cacheable": True,
            }
            for index in (1, 2)
        ),
    ]
    # Each Mamba page is padded (8,000 of 8,192 bytes), and no group holds transfer bytes: equality pins the absence.
    assert result["resources"]["runtime_memory"]["kv_cache_bytes"] == 9 * 16_384


@pytest.mark.parametrize("retention,permuted", [(None, False), (None, True), (0, False)])
def test_v035_grouped_probe_import(tmp_path, retention, permuted):
    path, launches = observation_fixture(tmp_path, layout="block_outer_short", version="0.35.0", dense=True)

    def release_record(record):
        cache = record["cache"]
        options = {
            "mamba_cache_mode": cache["prefix_caching"]["mamba_cache_mode"],
            "prefix_cache_retention_interval": retention,
            "enable_mamba_shared_prefix_checkpoint": False,
            "enable_extensible_kv_cache": False,
            "prefill_schedule_interval": 1,
        }
        cache["release_options"] = options
        record["resolved_config"]["cache_config"].update(options)
        _add_startup_blocks(record)
        raw = record["raw_cache_config"]
        for group, entry in zip(cache["groups"], raw["groups"], strict=True):
            names = group["layer_names"]
            state = group.get("state")
            if state:
                manager, kind = legacy._MAMBA_MANAGER, "MambaSpec"
                params = {
                    "enable_prefix_caching": True,
                    **{
                        key: state[key]
                        for key in (
                            "num_speculative_blocks",
                            "num_prefill_checkpoint_blocks",
                            "prefill_checkpoint_alignment",
                        )
                    },
                }
            else:
                manager, kind, params = legacy._FULL_MANAGER, "AttentionSpec", {}
                # v0.35.0 retains the worker's per-layer specs on the scheduler.
                if record["kind"] == "scheduler":
                    group["layer_specs"] = {
                        name: dict(
                            group["layer_specs"][name], page_size_bytes=4096 if name.startswith("attn.") else 1024
                        )
                        for name in names
                    }
                group.update(spec_type=legacy._UNIFORM_SPEC, spec_page_size_bytes=10_240, dtype=None)
            if state:
                group.update(spec_type=legacy._MAMBA_SPEC, spec_page_size_bytes=5120)
            group.update(manager_type=manager, manager_prefix_cacheable=True)
            for name, original in group["layer_specs"].items():
                group["layer_specs"][name] = dict(original, spec_type=legacy._SPEC_MODULE + kind)
            entry.clear()
            entry.update(
                layer_names=names,
                manager_type=manager,
                manager_prefix_cacheable=True,
                manager_params=params,
                block_size=group["block_size_tokens"],
                layer_specs={
                    name: dict(
                        spec,
                        block_size=group["block_size_tokens"],
                        **({key: state[key] for key in ("shapes", "dtypes")} if state else {}),
                    )
                    for name, spec in group["layer_specs"].items()
                },
            )
        if record["kind"] == "worker":
            if permuted:
                cache["layer_tensors"]["attn.0"][0].update(shape=[10, 2, 64, 16], stride_bytes=[10_240, 32, 64, 2])
            cache["nixl_transfer"] = {
                "source_files": legacy.NIXL_035_SOURCE_HASHES,
                "conv_state_layout": "DS",
                "conv_shape": [4, 100],
                "state_bytes": [800, 4096],
            }

    _mutate(path, release_record, derive=False)
    result = validate_observations(path, launches)["tp2"]
    if retention == 0:
        assert result["status"] == "incomplete"
        assert "requires dense checkpoint retention" in str(result["diagnostics"])
    else:
        assert result["status"] == "complete", result["diagnostics"]
        resources = result["resources"]
        assert resources["runtime_memory"]["runtime_framework_version"] == "0.35.0"
        assert [group["kind"] for group in resources["cache_groups"]] == ["attention", "state", "state"]
        if permuted:
            assert all("transfer_bytes_per_block" not in group for group in resources["cache_groups"])
        else:
            assert [group["transfer_bytes_per_block"] for group in resources["cache_groups"]] == [10_240, 9792, 4896]
            from aisim import _runtime

            memory = resources["runtime_memory"]
            _runtime.GroupedPdObservation(
                "prefill",
                (memory["provenance"], None, "auto"),
                tp_size=2,
                groups=json.dumps(resources["cache_groups"]),
            )


def _add_startup_blocks(record):
    for group in record["cache"]["groups"]:
        state = group.get("state", {})
        if "num_speculative_blocks" in state:
            state["startup_blocks_per_request"] = (
                2 + state["num_speculative_blocks"] + state["num_prefill_checkpoint_blocks"]
                if state["mamba_cache_mode"] == "align"
                else 1 + state["num_speculative_blocks"]
            )


@pytest.mark.parametrize("decode_prefix_caching", [False, True])
@pytest.mark.parametrize("startup", [0, 1, 3, None, True, 2.0])
def test_import_checks_observed_mamba_startup_blocks_per_phase(tmp_path, decode_prefix_caching, startup):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid", decode_prefix_caching=decode_prefix_caching)
    _mutate(path, _add_startup_blocks)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]

    def edit(record):
        if record["phase"] == "decode":
            record["cache"]["groups"][1]["state"]["startup_blocks_per_request"] = startup

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if startup == 1 and type(startup) is int and not decode_prefix_caching:
        assert result["status"] == "complete", result["diagnostics"]
    else:
        assert result["status"] == "incomplete"
        assert "startup blocks_per_request contradicts its spec" in " ".join(result["diagnostics"])


def test_aggregated_phases_with_different_prefix_caching_import_the_prefill_values(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid", decode_prefix_caching=False)
    _mutate(path, _add_startup_blocks)
    # The engine core sets a different startup capacity in each phase. Import checks each one against the Mamba cache
    # mode of its own phase, and it does not compare the phases.
    capacity = {
        phase: _phase_records(path, phase, "scheduler")[0]["cache"]["kv_cache_size_tokens"]
        for phase in ("prefill", "decode")
    }
    assert capacity["prefill"] != capacity["decode"]
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert _evidence(result) == (True, "align", 64)
    provenance = result["provenance"]
    assert provenance["prefix_caching"] == {
        "prefill": {"enable_prefix_caching": True, "mamba_cache_mode": "align", "hash_block_size_tokens": 64},
        "decode": {"enable_prefix_caching": False, "mamba_cache_mode": "none", "hash_block_size_tokens": 4096},
    }
    assert result["resources"]["cache_groups"][1]["block_size_tokens"] == 64
    assert provenance["phase_geometry_differences"] == [
        "decode: runtime_group_1 block_size_tokens 4096 != 64",
        "decode: runtime_group_2 block_size_tokens 4096 != 64",
    ]
    from aisim import _runtime

    resources = result["resources"]
    memory = resources["runtime_memory"]
    _runtime.GroupedPdObservation(
        "prefill",
        (memory["provenance"], None, "auto"),
        None,
        2,
        json.dumps(resources["cache_groups"]),
        memory=json.dumps({key: val for key, val in memory.items() if key != "provenance"}),
    )
    from aisim.support.finalization import _merge_resources

    _merge_resources([resources], {}, source_references=True)
    # The mode-dependent settings and the engine-core block size leave the compared runtime settings.
    cache = provenance["runtime_settings"]["cache_config"]
    assert not {
        "enable_prefix_caching",
        "mamba_cache_mode",
        "mamba_block_size",
        "prefix_match_unit",
        "block_size",
    } & set(cache)
    assert (cache["mamba_cache_dtype"], cache["mamba_ssm_cache_dtype"]) == ("auto", "auto")


def test_decode_role_record_holds_the_decode_values(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid", decode_prefix_caching=False)
    launches["tp2"]["worker_type"] = "decode"
    _replace_launch(path, launches)
    index = json.loads(path.read_text())
    index["configurations"]["tp2"]["attempts"][0]["phases"].pop("prefill")
    path.write_text(json.dumps(index))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert _evidence(result) == (False, "none", 4096)
    assert result["provenance"]["phase_geometry_differences"] == []


def test_mamba_cache_mode_all_is_incomplete(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")
    _mutate(path, lambda record: record["cache"]["prefix_caching"].update(mamba_cache_mode="all"))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert "mamba_cache_mode all is not modeled; run the probe with prefix caching off (none) or on (align)" in (
        " ".join(result["diagnostics"])
    )


@pytest.mark.parametrize(
    "change,diagnostic",
    [
        ("align_without_prefix_caching", "mamba_cache_mode align requires enable_prefix_caching=true"),
        ("one_worker_disagrees", "prefill prefix-caching settings across ranks"),
        ("state_mode_disagrees", "prefill Mamba cache mode"),
    ],
)
def test_prefix_caching_evidence_must_be_modeled_and_agree_across_ranks(tmp_path, change, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        if change == "align_without_prefix_caching":
            record["cache"]["prefix_caching"]["enable_prefix_caching"] = False
        elif change == "one_worker_disagrees" and (record["kind"], record["dp_rank"], record["tp_rank"]) == (
            "worker",
            1,
            1,
        ):
            record["cache"]["prefix_caching"]["mamba_cache_mode"] = "none"
        elif change == "state_mode_disagrees":
            # Every MambaSpec records the mode of its own cache config (mamba/abstract.py:83).
            record["cache"]["groups"][1]["state"]["mamba_cache_mode"] = "none"

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert diagnostic in " ".join(result["diagnostics"])


@pytest.mark.parametrize("workers", ["every_worker", "first_worker", "middle_worker", "last_worker"])
@pytest.mark.parametrize("mode", ["align", "none"])
@pytest.mark.parametrize("layout", ["kernel_view", "mamba_hybrid"])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_v033_worker_that_turned_prefix_caching_off_names_batch_invariance(tmp_path, layout, phase, mode, workers):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        if record["phase"] != phase:
            return
        if mode == "none":
            # A model without Mamba layers records the mode none with prefix caching on.
            record["cache"]["prefix_caching"]["mamba_cache_mode"] = "none"
            record["resolved_config"]["cache_config"]["mamba_cache_mode"] = "none"
        # The worker process changed its own cache configuration, and the engine core kept prefix caching on.
        ranks = {"first_worker": (0, 0), "middle_worker": (0, 1), "last_worker": (1, 1)}
        if record["kind"] == "worker" and (
            workers == "every_worker" or (record["dp_rank"], record["tp_rank"]) == ranks[workers]
        ):
            record["cache"]["prefix_caching"]["enable_prefix_caching"] = False
            record["resolved_config"]["cache_config"]["enable_prefix_caching"] = False

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == (
        "incomplete",
        [
            f"tp2: {phase} worker turned prefix caching off while its scheduler keeps it on; vLLM does this under "
            "VLLM_BATCH_INVARIANT with the TRITON_MLA or FLASHINFER backend; run the probe without that variable"
        ],
    )


_INCOMPLETE_PREFIX_CACHING = "runtime observation requires complete prefix-caching evidence"


@pytest.mark.parametrize(
    "shape,diagnostic",
    [
        ("integer", _INCOMPLETE_PREFIX_CACHING),
        ("null", _INCOMPLETE_PREFIX_CACHING),
        ("missing", _INCOMPLETE_PREFIX_CACHING),
        ("not_a_mapping", _INCOMPLETE_PREFIX_CACHING),
        # The worker block holds false, but it is not the block that one vLLM process writes.
        ("false_with_extra_key", _INCOMPLETE_PREFIX_CACHING),
        ("false_without_mode", _INCOMPLETE_PREFIX_CACHING),
        ("false_with_unknown_mode", _INCOMPLETE_PREFIX_CACHING),
        (
            "false_with_mode_all",
            "mamba_cache_mode all is not modeled; run the probe with prefix caching off (none) or on (align)",
        ),
    ],
)
def test_v033_worker_prefix_caching_evidence_that_is_not_well_formed_keeps_its_text(tmp_path, shape, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        # Only the worker evidence is malformed; every scheduler records prefix caching on.
        if record["kind"] != "worker":
            return
        evidence = record["cache"]["prefix_caching"]
        if shape == "integer":
            evidence["enable_prefix_caching"] = 0
        elif shape == "null":
            evidence["enable_prefix_caching"] = None
        elif shape == "missing":
            evidence.pop("enable_prefix_caching")
        elif shape == "not_a_mapping":
            record["cache"]["prefix_caching"] = sorted(evidence)
        else:
            evidence["enable_prefix_caching"] = False
            if shape == "false_with_extra_key":
                evidence["block_size"] = 64
            elif shape == "false_without_mode":
                evidence.pop("mamba_cache_mode")
            elif shape == "false_with_unknown_mode":
                evidence["mamba_cache_mode"] = "auto"
            else:
                evidence["mamba_cache_mode"] = "all"

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


@pytest.mark.parametrize("layout", ["kernel_view", "mamba_hybrid"])
def test_v033_worker_on_under_a_scheduler_off_keeps_the_mismatch_text(tmp_path, layout):
    # The engine core can turn prefix caching off in its own process only (v1/engine/core.py:266-280), so the decode
    # scheduler records it off and its workers on. That is not the record of VLLM_BATCH_INVARIANT.
    path, launches = observation_fixture(tmp_path, layout=layout, decode_prefix_caching=False)

    def edit(record):
        if (record["kind"], record["phase"]) == ("worker", "decode"):
            record["cache"]["prefix_caching"]["enable_prefix_caching"] = True
            record["resolved_config"]["cache_config"]["enable_prefix_caching"] = True

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == (
        "incomplete",
        ["tp2: runtime observation decode prefix-caching settings across ranks mismatch"],
    )


@pytest.mark.parametrize("change", ["speculative", "checkpoint"])
def test_speculative_or_checkpoint_mamba_groups_are_incomplete(tmp_path, change):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        if record["phase"] != "prefill":
            return
        for group in record["cache"]["groups"]:
            state = group.get("state", {})
            if "num_speculative_blocks" not in state:
                continue
            if change == "speculative":
                # What a speculative run records: the marker and one more block per request.
                state.update(num_speculative_blocks=1, blocks_per_request=2)
            else:
                # vLLM 0.33.0 gives a KDA spec at most one checkpoint block (models/glm5next/common/kda.py:174).
                state.update(num_prefill_checkpoint_blocks=2, prefill_checkpoint_alignment=16)
        if change == "speculative" and record["kind"] == "worker":
            record["cache"]["semantics"]["speculative"] = True

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    diagnostics = " ".join(result["diagnostics"])
    if change == "speculative":
        assert "supported allocation semantics" in diagnostics
    else:
        assert "mamba prefill checkpoint blocks must be 0 or 1: ['mamba.0', 'mamba.2']" in diagnostics


def _concurrency_without_checkpoint(record):
    """The kv_cache_max_concurrency of a scheduler record whose align-mode Mamba groups count no checkpoint block."""
    cache = record["cache"]
    mamba = sum("mamba_cache_mode" in group.get("state", {}) for group in cache["groups"])
    reserved = cache["num_blocks"] / cache["kv_cache_max_concurrency"]
    return cache["num_blocks"] / round(reserved - mamba)


def test_startup_concurrency_counts_the_checkpoint_block_in_align_mode(tmp_path):
    # vLLM sizes an align-mode Mamba group at 2 + k + c blocks (kv_cache_interface.py:1135-1139).
    path, launches = observation_fixture(tmp_path, layout="glm_tp4", checkpoint=(1, 16))
    assert {record["cache"]["mamba_cache_mode"] for record in _phase_records(path, "prefill", "scheduler")} == {"align"}
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    groups = result["resources"]["cache_groups"]
    assert [group.get("prefill_checkpoint_alignment") for group in groups] == [16, 16, 16, 16, None, None]

    def edit(record):
        if record["kind"] == "scheduler":
            record["cache"]["kv_cache_max_concurrency"] = _concurrency_without_checkpoint(record)

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    # Each request at 1,048,576 tokens reserves 482 MLA blocks, 1 tail block and 3 blocks of each of the 4 KDA groups.
    assert "which gives 491.000 blocks per request, but its cache groups reserve 495" in " ".join(result["diagnostics"])


def test_import_refuses_workers_that_disagree_on_the_checkpoint_alignment(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="glm_tp4", checkpoint=(1, 16))

    def edit(record):
        if record["kind"] == "worker" and record["tp_rank"] == 1:
            for group in record["cache"]["groups"]:
                if "mamba_cache_mode" in group.get("state", {}):
                    group["state"]["prefill_checkpoint_alignment"] = 32

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    # The worker of TP rank 1 no longer matches the scheduler copy of its groups.
    assert result["diagnostics"] == ["tp2: worker and scheduler cache group geometry disagrees"]


@pytest.mark.parametrize(("ranks", "complete"), [((0, 1), True), ((1,), False)], ids=["both", "one"])
def test_import_refuses_a_dp_rank_that_disagrees_on_the_checkpoint_count(tmp_path, ranks, complete):
    # Start without checkpoint blocks, as with the Triton KDA prefill backend.
    path, launches = observation_fixture(tmp_path, layout="glm_tp4", checkpoint=(0, None))

    def edit(record):
        if record["dp_rank"] not in ranks:
            return
        # Every record of the rank holds one FlashKDA checkpoint block per KDA group. Its schedulers count it at
        # startup in align mode (kv_cache_interface.py:1135-1139), so their concurrency follows.
        cache = record["cache"]
        mamba = [group for group in cache["groups"] if "mamba_cache_mode" in group.get("state", {})]
        for group in mamba:
            group["state"].update(num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=16)
        if record["kind"] == "scheduler":
            reserved = round(cache["num_blocks"] / cache["kv_cache_max_concurrency"]) + len(mamba)
            cache["kv_cache_max_concurrency"] = cache["num_blocks"] / reserved
            cache["kv_cache_size_tokens"] = int(cache["kv_cache_max_concurrency"] * 1_048_576)

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if complete:
        assert result["status"] == "complete", result["diagnostics"]
        return
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == ["tp2: runtime observation cache geometry across phases/ranks mismatch"]


@pytest.mark.parametrize(
    "layout,index,names",
    [
        # A MambaSpec without speculative blocks holds one block per request (kv_cache_interface.py:1100, :1141).
        ("mamba_hybrid", 1, ["mamba.0", "mamba.2"]),
        # A CircularBufferSpec holds one block per request (kv_cache_interface.py:982-989).
        (
            "glm_tp4",
            5,
            [f"language_model.model.layers.{index}.self_attn.indexer.tail_cache" for index in range(3, 45, 4)],
        ),
    ],
    ids=["mamba", "tail"],
)
def test_state_group_blocks_per_request_must_follow_its_spec(tmp_path, layout, index, names):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        # Every record of the group gets the same count, so only the check against the spec's count can refuse it.
        state = record["cache"]["groups"][index]["state"]
        assert (state["blocks_per_request"], state.get("num_speculative_blocks", 0)) == (1, 0)
        state["blocks_per_request"] = 2

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: runtime state cache group blocks_per_request contradicts its spec: {names}"]


@pytest.mark.parametrize("uniform", [False, True], ids=["mamba", "uniform"])
@pytest.mark.parametrize(
    "field", [None, "num_prefill_checkpoint_blocks", "prefill_checkpoint_alignment", "num_speculative_blocks"]
)
def test_v033_mamba_state_groups_require_their_block_counts(tmp_path, field, uniform):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        group = record["cache"]["groups"][1]
        if uniform and record["kind"] == "worker":
            # The worker groups the two Mamba layers as a UniformTypeKVCacheSpecs, whose page holds both layer
            # pages. The scheduler copy keeps the first inner spec (kv_cache_utils.py:1110-1116).
            group.update(spec_type=_V033_SPEC + "UniformTypeKVCacheSpecs", spec_page_size_bytes=16_384)
        if field is not None:
            # Every worker and scheduler Mamba state lacks the count, so the records still agree with each other.
            for item in record["cache"]["groups"]:
                if "mamba_cache_mode" in item.get("state", {}):
                    item["state"].pop(field)

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if field is None:
        assert result["status"] == "complete", result["diagnostics"]
        return
    assert result["status"] == "incomplete"
    evidence = "blocks_per_request" if field == "num_speculative_blocks" else "prefill checkpoint"
    names = "['mamba.0', 'mamba.2']"
    assert result["diagnostics"] == [f"tp2: runtime state cache group lacks {evidence} evidence: {names}"]


def test_v033_mamba_speculative_blocks_are_refused_without_the_speculative_marker(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        # The count matches 1 + num_speculative_blocks, while speculative_config stays None and the worker's
        # speculative marker stays false.
        for group in record["cache"]["groups"]:
            if "mamba_cache_mode" in group.get("state", {}):
                group["state"].update(num_speculative_blocks=1, blocks_per_request=2)

    _mutate(path, edit)
    records = _phase_records(path, "prefill", "worker")
    assert {record["cache"]["semantics"]["speculative"] for record in records} == {False}
    assert {record["resolved_config"]["speculative_config"] for record in records} == {None}
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == ["tp2: mamba speculative blocks are not modeled: ['mamba.0', 'mamba.2']"]


@pytest.mark.parametrize("change", [None, "latent_page", "block_size"])
def test_uniform_type_groups_compare_their_first_spec_with_the_scheduler(tmp_path, change):
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    # The live scheduler copy of the attention group G4 is its first inner spec, the indexer.
    scheduled = _phase_records(path, "prefill", "scheduler")[0]["cache"]["groups"][4]
    assert scheduled["spec_page_size_bytes"] == 71_808
    indexer = "language_model.model.layers.3.self_attn.indexer.k_cache"
    assert scheduled["layer_specs"][indexer]["cache_role"] == "INDEXER"

    def edit(record):
        if record["kind"] != "scheduler":
            return
        if change == "latent_page":
            record["cache"]["groups"][4]["spec_page_size_bytes"] = 1_114_112
        elif change == "block_size":
            record["cache"]["groups"][2]["block_size_tokens"] = 4096

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if change is None:
        assert result["status"] == "complete", result["diagnostics"]
        return
    assert result["status"] == "incomplete"
    assert "geometry disagrees" in " ".join(result["diagnostics"])


def test_unknown_spec_class_is_incomplete_with_its_name(tmp_path):
    # A Mamba group that is not uniform, so that its worker and scheduler copies hold the same class.
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        group = record["cache"]["groups"][1]
        group["spec_type"] = "vllm.v1.kv_cache_interface.HiSparseHotSpec"
        if "kind" in group:  # Only the worker records the kind.
            group["kind"] = "hisparse"

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    diagnostics = " ".join(result["diagnostics"])
    assert "runtime cache group kind is unsupported" in diagnostics
    assert "vllm.v1.kv_cache_interface.HiSparseHotSpec" in diagnostics


@pytest.mark.parametrize(
    "layout,groups",
    [
        ("layer_outer_short", [("attention", 2, 16_384), ("state", 2, 16_384), ("state", 1, 16_384)]),
        ("block_outer_short", [("attention", 4, 10_240), ("state", 2, 10_240), ("state", 1, 10_240)]),
    ],
)
def test_v033_generic_layouts_with_a_short_last_group_import_complete(tmp_path, layout, groups):
    # Overlapping tensors of different groups differ in layer count, and block-outer ones in offset, but
    # their pages share bytes only for the same block ID in different groups.
    path, launches = observation_fixture(tmp_path, layout=layout)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    resources = result["resources"]
    assert [(item["kind"], item["num_layers"], item["page_size_bytes"]) for item in resources["cache_groups"]] == groups
    assert resources["runtime_memory"]["kv_cache_bytes"] == 9 * groups[0][2]


def _move(cache, layers, shift):
    """Move an allocation and its layer views by ``shift`` bytes."""
    allocation = next(item for item in cache["tensor_allocations"] if item["layers"] == layers)
    allocation["offset"] += shift
    for name in layers:
        for view in cache["layer_tensors"][name]:
            view["storage_offset_bytes"] += shift


@pytest.mark.parametrize(
    "case,layout,diagnostic",
    [
        ("region", "mamba_hybrid", "allocation layers exceed their block stride or the backing storage"),
        (
            "same_group",
            "glm_tp4",
            "cache pages of one block overlap for layers of one group: "
            "language_model.model.layers.3.self_attn.indexer.k_cache, language_model.model.layers.3.self_attn.attn",
        ),
        ("cross_block", "layer_outer_short", "cache pages of different block IDs overlap: attn.0, mamba.1"),
        ("view", "glm_tp4", "layer view lies outside the page of its layer: language_model.model.layers.0.self_attn"),
        ("block_outer_view", "block_outer_short", "layer view lies outside the page of its layer: attn.0"),
    ],
)
def test_v033_layout_rules_reject_region_overflow_and_same_group_aliasing(tmp_path, case, layout, diagnostic):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        if record["kind"] != "worker":
            return
        cache = record["cache"]
        if case == "region":
            # Layer 1 of each two-layer tensor then ends past the 163,840-byte storage.
            for allocation in cache["tensor_allocations"]:
                allocation["layer_stride"] = 90_112
        elif case == "same_group":
            # The latent tensor of the attention group G4 moved onto the indexer pages of the same group, before it in
            # each block: pages of two layers of one group would then share bytes of one pool block.
            _move(cache, [f"language_model.model.layers.{index}.self_attn.attn" for index in range(3, 45, 4)], -789_888)
        elif case == "cross_block":
            # Half a page off, block b of mamba.1 straddles blocks b and b + 1 of attn.0.
            _move(cache, ["mamba.1"], 4096)
        elif case == "view":
            # The convolution view of the first KDA layer of G0 moved into the page of the next layer of the group.
            cache["layer_tensors"]["language_model.model.layers.0.self_attn"][0]["storage_offset_bytes"] += 1_114_112
        else:
            # The block-outer block holds attn.1 right after attn.0, so this view enters the page of attn.1.
            cache["layer_tensors"]["attn.0"][0]["storage_offset_bytes"] += 1024

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


_MAMBA_ALL = "mamba_cache_mode all is not modeled; run the probe with prefix caching off (none) or on (align)"


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        # Case A of the task review: no evidence key, Mamba groups in mode all.
        ("no_evidence_mode_all", _MAMBA_ALL),
        ("no_evidence", "runtime observation requires complete prefix-caching evidence"),
        ("no_scheduler_evidence", "runtime observation requires complete prefix-caching evidence"),
        ("mode_all_with_evidence", _MAMBA_ALL),
    ],
)
def test_v033_records_require_prefix_caching_evidence_and_refuse_mamba_mode_all(tmp_path, case, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        if case.startswith("no_evidence") or (case == "no_scheduler_evidence" and record["kind"] == "scheduler"):
            record["cache"].pop("prefix_caching")
        if case.endswith("mode_all") or case == "mode_all_with_evidence":
            for group in record["cache"]["groups"]:
                if "mamba_cache_mode" in group.get("state", {}):
                    group["state"]["mamba_cache_mode"] = "all"

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


@pytest.mark.parametrize(
    "shape",
    [
        "scheduler_without_hash_block_size",
        "enable_prefix_caching_string",
        "unknown_mamba_cache_mode",
        "evidence_not_a_mapping",
    ],
)
def test_v033_malformed_prefix_caching_evidence_is_incomplete(tmp_path, shape):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        # The evidence key is present, so only the malformed-evidence rule can refuse it.
        evidence = record["cache"]["prefix_caching"]
        if shape == "scheduler_without_hash_block_size":
            if record["kind"] == "scheduler":
                evidence.pop("hash_block_size")
        elif shape == "enable_prefix_caching_string":
            evidence["enable_prefix_caching"] = "true"
        elif shape == "evidence_not_a_mapping":
            # A list of the record's own key names passes the key-set comparison, so only the mapping check refuses
            # it. A string such as "align" would also fail the key-set comparison.
            record["cache"]["prefix_caching"] = sorted(evidence)
        else:
            evidence["mamba_cache_mode"] = "auto"

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == ["tp2: runtime observation requires complete prefix-caching evidence"]


@pytest.mark.parametrize(
    "kind,field,value",
    [
        ("worker", "enable_prefix_caching", False),
        ("worker", "mamba_cache_mode", "none"),
        ("scheduler", "enable_prefix_caching", False),
    ],
)
def test_v033_prefix_caching_evidence_must_match_the_resolved_cache_settings(tmp_path, kind, field, value):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        # One process resolved a setting that its own evidence contradicts. The evidence of every rank still agrees,
        # and the launch-setting comparisons leave the prefix-caching settings out.
        rank = (record["phase"], record["kind"], record["dp_rank"], record["tp_rank"])
        if rank == ("prefill", kind, 0, 0 if kind == "worker" else None):
            record["resolved_config"]["cache_config"][field] = value

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == ["tp2: runtime prefix-caching evidence contradicts the resolved cache settings"]


@pytest.mark.parametrize("uniform", [False, True], ids=["mamba", "uniform"])
@pytest.mark.parametrize("records", ["worker_and_scheduler", "scheduler"])
def test_v033_mamba_state_groups_require_their_cache_mode(tmp_path, records, uniform):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        group = record["cache"]["groups"][1]
        if uniform and record["kind"] == "worker":
            # The worker groups the two Mamba layers as a UniformTypeKVCacheSpecs, whose page holds both layer
            # pages. The scheduler copy keeps the first inner spec (kv_cache_utils.py:1110-1116).
            group.update(spec_type=_V033_SPEC + "UniformTypeKVCacheSpecs", spec_page_size_bytes=16_384)
        if record["phase"] == "decode" and (records == "worker_and_scheduler" or record["kind"] == "scheduler"):
            group["state"].pop("mamba_cache_mode")

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    if records == "scheduler":
        # The scheduler copy of every group is compared with the worker group field by field.
        assert result["diagnostics"] == ["tp2: worker and scheduler cache group geometry disagrees"]
        return
    # Every copy of the group lacks the mode, so the copies still agree with each other.
    assert result["diagnostics"] == [
        "tp2: runtime state cache group lacks Mamba cache mode evidence: ['mamba.0', 'mamba.2']"
    ]


@pytest.mark.parametrize("field,value", [("hash_block_size", 128), ("block_size", 128), ("block_size", 64.0)])
def test_v033_prefix_caching_evidence_must_match_the_scheduler_block_sizes(tmp_path, field, value):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        # One scheduler reports its own block size apart from the accepted copy in its prefix-caching evidence.
        if (record["phase"], record["kind"], record["dp_rank"]) == ("prefill", "scheduler", 0):
            assert record["cache"][field] == record["cache"]["prefix_caching"][field] == 64
            record["cache"][field] = value

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == ["tp2: runtime prefix-caching evidence contradicts the scheduler block sizes"]


@pytest.mark.parametrize(
    "case,layout,names",
    [
        (
            "uniform_group_page",
            "glm_tp4",
            [
                f"language_model.model.layers.{i}.self_attn.{kind}"
                for i in range(3, 45, 4)
                for kind in ("indexer.k_cache", "attn")
            ],
        ),
        ("state_layer_page", "mamba_hybrid", ["mamba.0", "mamba.2"]),
        ("attention_group_page", "mamba_hybrid", ["attn.0", "attn.1"]),
    ],
    ids=["uniform_group_page", "state_layer_page", "attention_group_page"],
)
def test_v033_cache_group_page_must_follow_its_layer_specs(tmp_path, case, layout, names):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        groups = record["cache"]["groups"]
        if case == "uniform_group_page" and record["kind"] == "worker":
            # The page of a uniform group is the sum of its layer pages (kv_cache_interface.py:1318-1320). The
            # scheduler copy of the attention group G4 takes the page of its first inner spec
            # (kv_cache_utils.py:1110-1116), so it still matches.
            groups[4]["spec_page_size_bytes"] = 1
        elif case == "state_layer_page":
            # Every layer of a MambaSpec group has the group spec. This 8,000-byte page still holds the 8,000 bytes
            # of states that the views of mamba.2 cut from it.
            groups[1]["layer_specs"]["mamba.2"]["page_size_bytes"] = 8000
        elif case == "attention_group_page":
            groups[0]["spec_page_size_bytes"] = 4096

    # A change is the same in every record that it touches, so the worker and scheduler copies and the phases agree.
    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: cache group page contradicts its layer specs: {names}"]


@pytest.mark.parametrize(
    "layout,name,kernel,shape,strides",
    [
        # A Mamba state view with 32-token kernel blocks: vLLM gives a Mamba layer its group block
        # (v1/worker/utils.py:677-679). The kernel rule comes before the geometry of each view.
        ("mamba_hybrid", "mamba.0", 32, None, None),
        # An attention view with 32-token kernel blocks while the runner gives the group 16-token ones.
        ("mamba_hybrid", "attn.0", 32, [20, 2, 32, 32], [4096, 2048, 64, 2]),
    ],
    ids=["mamba", "attention"],
)
def test_v033_layer_view_kernel_block_must_follow_its_cache_spec(tmp_path, layout, name, kernel, shape, strides):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        # The view keeps its bytes and pool block geometry; only its kernel block contradicts the spec.
        if record["kind"] == "worker":
            for view in record["cache"]["layer_tensors"][name]:
                view["kernel_block_size_tokens"] = kernel
                if shape is not None:
                    view.update(shape=shape, stride_bytes=strides)

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: layer view kernel block contradicts its cache spec: {name}"]


@pytest.mark.parametrize(
    "change,diagnostic",
    [
        ("missing", "initialized kernel block sizes do not cover every cache group"),
        ("short", "initialized kernel block sizes do not cover every cache group"),
        ("zero", "kernel block size must be a positive integer no greater than 2**53"),
    ],
    ids=["missing", "short", "zero"],
)
def test_v033_runner_kernel_blocks_must_cover_every_cache_group(tmp_path, change, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        if record["kind"] != "worker":
            return
        if change == "missing":
            record["cache"].pop("model_runner")
            return
        kernels = record["cache"]["model_runner"]["kernel_block_sizes"]
        # The runner gives the two Mamba groups their 64-token group block; no view takes its kernel block from them.
        assert kernels == [16, 64, 64]
        if change == "short":
            kernels.pop()
        else:
            kernels[2] = 0

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


@pytest.mark.parametrize("field,value", [("kernel_block_size_tokens", 32), ("kernel_block_stride", 1)])
def test_v033_views_of_one_layer_must_share_a_kernel_block_and_stride(tmp_path, field, value):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        # Only the SSM state view of mamba.0 changes; its convolution state view keeps the group block and stride 0.
        if record["kind"] == "worker":
            record["cache"]["layer_tensors"]["mamba.0"][1][field] = value

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == ["tp2: layer view kernel block contradicts its cache spec: mamba.0"]


@pytest.mark.parametrize(
    "layout,entry,field,value,layer",
    [
        ("mamba_hybrid", 0, "kernel_block_size", 32, "attn.0"),
        ("mamba_hybrid", 0, "kernel_block_stride", False, "attn.0"),
        ("mamba_hybrid", 0, "kernel_block_size", 16.0, "attn.0"),
        # The runner gives this group 16 tokens, so an unset override still matches both layers.
        ("mamba_hybrid", 0, "kernel_block_size", None, None),
        # The Mamba state views use the manager block and stride zero independently of these group fields.
        ("mamba_hybrid", 1, "kernel_block_size", 32, None),
        ("mamba_hybrid", 1, "kernel_block_stride", 16, None),
        # The two layers of this uniform cache group have separate attention groups. The indexer uses a
        # 32-token kernel and a stride of 32, while the runner gives the cache group 64 tokens.
        ("kernel_view", 1, "kernel_block_size", None, "indexer.0"),
        ("kernel_view", 1, "kernel_block_stride", 16, "indexer.0"),
        ("kernel_view", 1, "kernel_block_stride", 32, None),
    ],
)
def test_v033_attention_group_geometry_must_match_its_layer_views(tmp_path, layout, entry, field, value, layer):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        if (record["kind"], record["phase"], record["tp_rank"]) == ("worker", "decode", 1):
            record["attention_groups"][entry][field] = value

    _mutate(path, edit, derive=False)
    result = validate_observations(path, launches)["tp2"]
    if layer is None:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
    else:
        assert (result["status"], result["diagnostics"]) == (
            "incomplete",
            [f"tp2: layer view kernel block contradicts its attention group: {layer}"],
        )


def _edit_view(path, name, **change):
    """Change the one view of layer ``name`` in every worker record."""

    def edit(record):
        if record["kind"] == "worker":
            (view,) = record["cache"]["layer_tensors"][name]
            view.update(change)

    _mutate(path, edit)


def _import_diagnostics(path, launches):
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    return result["diagnostics"]


@pytest.mark.parametrize("version", ["0.33.1", "0.28.0"])
@pytest.mark.parametrize("layout", ["mamba_hybrid", "glm_tp4"])
def test_import_refuses_hybrid_evidence_of_another_vllm_version(tmp_path, layout, version):
    # The vLLM 0.33.0 records of _v033_records under a campaign-local bundle that pins another version. The bundled
    # observer writes hybrid evidence only for vLLM 0.33.0 (runtime/instrumentation/observer.py _runtime), but a
    # campaign-local bundle ships its own observer code.
    path, launches = observation_fixture(tmp_path, layout=layout, version=version)
    diagnostics = " ".join(_import_diagnostics(path, launches))
    assert f"hybrid cache evidence requires vLLM 0.33.0; the record names vLLM {version}" in diagnostics


def test_import_keeps_plain_records_of_a_patch_release(tmp_path):
    # A plain record may use a patch release of an audited runtime line, as with the collection observers.
    path, launches = observation_fixture(tmp_path, layout="attention", version="0.33.1")
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]


@pytest.mark.parametrize(
    "version", ["0.26.0", "0.28.1", "0.31.0", "0.34.0", "0.35.1", "0.33.0rc1", "0.33.0.dev1", "0.33.0+custom"]
)
def test_import_refuses_unaudited_runtime_even_when_bundle_and_launch_agree(tmp_path, version):
    path, launches = observation_fixture(tmp_path, version=version)
    launches["tp2"]["identity"]["runtime_framework_version"] = version
    _replace_launch(path, launches)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["resources"] is None
    assert f"runtime observation import requires audited vLLM; the bundle names vLLM {version}" in str(
        result["diagnostics"]
    )
    with pytest.raises(ValueError, match="runtime observation import requires audited vLLM"):
        runtime_observations.validate_observation_phase(
            path, "tp2", launches["tp2"], phase="prefill", attempt_id="attempt-001"
        )


@pytest.mark.parametrize("version", ["0.27.0", "0.28.0"])
def test_import_keeps_audited_shared_slot_runtimes(tmp_path, version):
    path, launches = observation_fixture(tmp_path, version=version)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]


@pytest.mark.parametrize("version", ["0.32.0", "0.32.1"])
def test_import_uses_the_audited_layer_strided_mapping_for_patch_releases(tmp_path, version):
    path, launches = _strided_fixture(tmp_path, version=version)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]


def test_indexed_gpu_manager_rows_constrain_only_a_measured_cuda_mla_handoff(tmp_path):
    from aisim import _runtime
    from aisim.support import runtime

    def worker(phase, swap):
        path, launches = observation_fixture(tmp_path / f"{phase}-{swap}", layout="kernel_view")

        def relocate(record):
            if swap and record["kind"] == "worker":
                cache = record["cache"]
                for allocation in cache["tensor_allocations"]:
                    offset = 0 if allocation["layers"] == ["indexer.0"] else 256
                    allocation["offset"] = offset
                    for name in allocation["layers"]:
                        cache["layer_tensors"][name][0]["storage_offset_bytes"] = offset

        _mutate(path, relocate)
        batch = runtime_observations.validate_observation_phase(
            path, "tp2", launches["tp2"], phase=phase, attempt_id="attempt-001"
        )
        receipt = json.loads(batch["resources"]["runtime_memory"]["provenance"])
        return next(
            entry["evidence"]
            for entry in receipt["artifacts"]
            if entry["evidence"]["kind"] == "worker" and entry["evidence"]["phase"] == phase
        )

    def observation(record, device, compact):
        phase = record["phase"]
        selected = {key: record[key] for key in ("kind", "phase", "tp_rank", "dp_rank", "runtime")}
        selected.update(
            cache={"kv_cache_layout": "BLHNC"},
            resolved_config={
                "model_config": {"use_mla": True},
                "kv_transfer_config": {"kv_connector": "NixlConnector", "kv_buffer_device": device},
            },
        )
        evidence = {"artifacts": [{"evidence": row} for row in (record, selected)]}
        if compact:
            workers = runtime._worker_observations(evidence)
            pages = next(w["gpu_mla_pages"]["members"] for w in workers if "gpu_mla_pages" in w)
            assert pages["indexer.0"][1] == 256 and pages["latent.0"][1] == 3840
            assert not any(
                "gpu_mla_pages" in w
                for w in runtime._worker_observations(evidence, include_page_or_query_geometry=False)
            )
            evidence = {"worker_observations": workers}
        return _runtime.GroupedPdObservation(phase, (json.dumps(evidence), None, "auto"))

    prefill = worker("prefill", False)
    same, swapped = (worker("decode", other_order) for other_order in (False, True))
    for compact in (False, True):
        for device in ("cuda", "cpu", None):
            source = observation(prefill, device, compact)
            assert source.requirement(observation(same, device, compact)) is None
            reason = source.requirement(observation(swapped, device, compact))
            if device == "cuda":
                assert reason and ("packed" in reason or "layout" in reason)
            else:
                assert reason is None


def test_compressed_kernel_requires_evidence_of_the_manager_view_remap():
    group = {
        "kind": "attention",
        "block_size_tokens": 64,
        "layer_names": ["x"],
        "layer_specs": {
            "x": {
                "spec_type": "vllm.v1.kv_cache_interface.MLAAttentionSpec",
                "cache_role": "INDEXER",
                "tokens_per_state": "2",
                "page_size_bytes": 192,
                "dtype": "torch.uint8",
            }
        },
        "layer_classes": {"x": "vllm.model_executor.models.deepseek_v2.DeepseekV32IndexerCache"},
    }

    def check(kernel, stride, shape, strides):
        view = {
            "storage_id": "s",
            "storage_offset_bytes": 0,
            "element_size_bytes": 1,
            "kernel_block_size_tokens": kernel,
            "kernel_block_stride": stride,
            "shape": shape,
            "stride_bytes": strides,
            "block_axis": 0,
            "dtype": "torch.uint8",
        }
        return runtime_observations._layer_views("x", [view], "s", 0, 192, 2, 384, group, "fp8", 64)

    with pytest.raises(ValueError, match="kernel block contradicts"):
        check(32, 0, [4, 16, 4], [96, 4, 1])
    check(32, 3, [5, 16, 4], [64, 4, 1])
    check(64, 0, [2, 32, 4], [192, 4, 1])


@pytest.mark.parametrize("byte_offset", [3840, 3841])
def test_import_accepts_the_kernel_block_view_of_the_indexer(tmp_path, byte_offset):
    path, launches = observation_fixture(tmp_path, layout="kernel_view")
    if byte_offset == 3841:
        # The uint8 view can start one byte into the page when the last dimension leaves room.
        _edit_view(path, "indexer.0", shape=[226, 8, 15], storage_offset_bytes=byte_offset)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    (group,) = result["resources"]["cache_groups"]
    assert (group["kind"], group["num_layers"], group["block_size_tokens"]) == ("attention", 2, 64)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        # 226 kernel blocks are (8 - 1) * 32 + 2, not (8 - 1) * 31 + 2.
        ({"kernel_block_stride": 31}, "kernel tensor block coverage contradicts pool block geometry"),
        # Two kernel blocks of one block cannot start one page apart.
        (
            {"kernel_block_stride": 1, "shape": [9, 8, 16], "stride_bytes": [4096, 16, 1]},
            "kernel block stride is below the kernel blocks of one block",
        ),
        # Without a stride, the view would hold 8 * 2 kernel blocks of 2,048 bytes.
        ({"kernel_block_stride": 0}, "kernel tensor block coverage contradicts pool block geometry"),
    ],
    ids=["other_stride", "below_one_block", "no_stride"],
)
def test_import_refuses_a_kernel_block_stride_below_the_blocks_of_one_block(tmp_path, change, error):
    path, launches = observation_fixture(tmp_path, layout="kernel_view")
    _edit_view(path, "indexer.0", **change)
    assert _import_diagnostics(path, launches) == [f"tp2: {error}"]


def test_compressed_layer_kernel_cannot_exceed_its_group_kernel(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="kernel_view")
    # The observed runner picked 64. Its compressed indexer normally uses the supported divisor 32.
    assert validate_observations(path, launches)["tp2"]["status"] == "complete"
    _edit_view(path, "indexer.0", kernel_block_size_tokens=128)
    assert _import_diagnostics(path, launches) == ["tp2: layer view kernel block contradicts its cache spec: indexer.0"]


def test_import_refuses_a_kernel_block_of_a_layer_that_stores_one_state_per_token(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="kernel_view")
    # vLLM maps only a cache with more than one token per state (v1/worker/utils.py:404-411).
    _edit_view(path, "latent.0", kernel_block_size_tokens=32, kernel_block_stride=32, shape=[226, 8, 16])
    assert _import_diagnostics(path, launches) == ["tp2: layer view kernel block contradicts its cache spec: latent.0"]


def test_split_sparse_mla_kernel_pages_must_use_the_state_axis_stride(tmp_path):
    from aisim import _runtime

    path, launches = observation_fixture(tmp_path, layout="kernel_view")
    result = validate_observations(path, launches)["tp2"]
    archive = json.loads(result["resources"]["runtime_memory"]["provenance"])
    # Older raw archives contain the stock layer class and view, but omit the writer binding.
    for artifact in archive["artifacts"]:
        artifact["evidence"].pop("instrumentation_binding", None)
    original = json.dumps(archive)
    assert _runtime.GroupedPdObservation("prefill", (original, None, "auto"))
    compact = {"worker_observations": json.loads(_runtime.nixl_worker_observations(original))}
    assert _runtime.GroupedPdObservation("prefill", (json.dumps(compact), None, "auto"))
    for artifact in archive["artifacts"]:
        record = artifact["evidence"]
        if record["kind"] == "worker":
            (view,) = record["cache"]["layer_tensors"]["indexer.0"]
            view.update(shape=[226, 8, 8], stride_bytes=[128, 15, 1])
    invalid = json.dumps(archive)
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.GroupedPdObservation("prefill", (invalid, None, "auto"))
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.nixl_worker_observations(invalid)
    _edit_view(path, "indexer.0", shape=[226, 8, 8], stride_bytes=[128, 15, 1])
    assert _import_diagnostics(path, launches) == [
        "tp2: layer view stride contradicts its sparse MLA kernel states: indexer.0"
    ]


def test_import_refuses_a_hybrid_view_without_a_kernel_block_stride(tmp_path):
    # A record of the removed 0.31.0 bundle has no such key.
    path, launches = observation_fixture(tmp_path, layout="kernel_view")

    def edit(record):
        if record["kind"] == "worker":
            del record["cache"]["layer_tensors"]["indexer.0"][0]["kernel_block_stride"]

    _mutate(path, edit)
    assert _import_diagnostics(path, launches) == ["tp2: layer view lacks its kernel block stride: indexer.0"]


def _uniform(record, index, name, spec_type):
    """Make group ``index`` of a worker record a uniform group and give layer ``name`` another spec class."""
    group = record["cache"]["groups"][index]
    # The page of a uniform group holds both layer pages. The scheduler copy keeps the first inner spec
    # (kv_cache_utils.py:1110-1116), so it still matches.
    group.update(spec_type=_V033_SPEC + "UniformTypeKVCacheSpecs", spec_page_size_bytes=16_384)
    group["layer_specs"][name] = {**group["layer_specs"][name], "spec_type": _V033_SPEC + spec_type}


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        ("config_format_hf", None),
        ("allocation_shared_by", "allocation plan has missing, duplicate or unknown layers"),
        ("scheduler_mamba_mode", "runtime prefix-caching evidence contradicts the resolved cache settings"),
        ("extra_reservation", "additional initialized reservations lack an audited permanent-reservation mapping"),
        ("config_format", "loaded config format requires another source mapping: mistral"),
        (
            "runner_class",
            "model runner has no audited cache mapping: vllm.v1.worker.cpu_model_runner.CPUModelRunner",
        ),
        ("window_mix", "cache group layers disagree on sliding window"),
        ("state_mix", "cache group layers disagree on state evidence"),
    ],
    ids=[
        "config_format_hf",
        "allocation_shared_by",
        "scheduler_mamba_mode",
        "extra_reservation",
        "config_format",
        "runner_class",
        "window_mix",
        "state_mix",
    ],
)
def test_v033_records_must_hold_what_the_observer_guarantees(tmp_path, case, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        cache, worker = record["cache"], record["kind"] == "worker"
        if case.startswith("config_format"):
            # Every process records the format. The observer hashes config.json only for auto and hf.
            record["resolved_config"]["model_config"]["config_format"] = "hf" if case.endswith("_hf") else "mistral"
        elif case == "allocation_shared_by" and worker:
            # The observer writes a layer-strided allocation without shared_by.
            allocation = next(item for item in cache["tensor_allocations"] if item["layers"] == ["attn.0", "attn.1"])
            allocation["shared_by"] = ["attn.0", "attn.1"]
        elif case == "scheduler_mamba_mode" and (record["phase"], record["kind"], record["dp_rank"]) == (
            "prefill",
            "scheduler",
            0,
        ):
            # The scheduler records the mode of its cache config next to its evidence.
            cache["mamba_cache_mode"] = "none"
        elif case == "extra_reservation" and not worker:
            # A second permanent reservation, counted consistently, which the observer never writes.
            cache.update(permanent_reserved_block_ids=[0, 1], reserved_blocks=2, initial_free_blocks=8)
        elif case == "runner_class" and worker:
            cache["model_runner"]["class"] = "vllm.v1.worker.cpu_model_runner.CPUModelRunner"
        elif case == "window_mix" and worker:
            # A full-attention and a sliding-window layer in one uniform group without a window.
            _uniform(record, 0, "attn.1", "SlidingWindowSpec")
        elif case == "state_mix" and worker:
            # A Mamba layer and a circular-buffer layer in one uniform state group with Mamba state evidence.
            _uniform(record, 1, "mamba.2", "CircularBufferSpec")

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if diagnostic is None:
        assert result["status"] == "complete", result["diagnostics"]
        return
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


def test_v033_scheduler_concurrency_must_be_finite():
    # A JSON record cannot hold infinity, so import refuses such a file before this check. The check refuses it too.
    record = {
        "phase": "prefill",
        "dp_rank": 0,
        "resolved_config": {"model_config": {"max_model_len": 4096}},
        "cache": {
            "groups": [{"spec_type": "vllm.v1.kv_cache_interface.FullAttentionSpec", "block_size_tokens": 16}],
            "num_blocks": 512,
            "kv_cache_max_concurrency": 2.0,
        },
    }
    runtime_observations._validate_startup_concurrency(record)  # 512 blocks of 256 blocks per request.
    record["cache"]["kv_cache_max_concurrency"] = math.inf
    with pytest.raises(ValueError, match="^prefill scheduler of DP rank 0 lacks a positive kv_cache_max_concurrency$"):
        runtime_observations._validate_startup_concurrency(record)


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        ("view_storage", "layer tensor aliases or offsets contradict the allocation plan"),
        ("allocation_size", "allocation plan differs from actual backing storage"),
        ("allocation_layer", "allocation plan does not account for every layer and backing storage"),
    ],
)
def test_v033_layer_strided_allocations_must_cover_the_one_backing_storage(tmp_path, case, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        if record["kind"] != "worker":
            return
        cache = record["cache"]
        allocation = next(item for item in cache["tensor_allocations"] if item["layers"] == ["attn.0", "attn.1"])
        if case == "view_storage":
            # A view of another storage than the one of its allocation.
            cache["layer_tensors"]["attn.0"][0]["storage_id"] = "storage-other"
        elif case == "allocation_size":
            # vLLM gives every KVCacheTensor the size of the one shared buffer (v1/worker/utils.py:579-581).
            allocation["size"] -= 1
        else:
            # attn.1 keeps its views but no allocation lists it.
            allocation["layers"] = ["attn.0"]

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


_BLOCK_SIZES = "scheduler block sizes contradict its cache groups"
_STATE_VIEWS = "layer views do not match the recorded state tensors: mamba.0"


@pytest.mark.parametrize(
    "case,layout,diagnostic",
    [
        ("scheduler_block_size", "mamba_hybrid", _BLOCK_SIZES),
        ("hash_block_size", "glm_tp4", _BLOCK_SIZES),
        ("prefix_match_unit", "mamba_hybrid", _BLOCK_SIZES),
        ("prefix_match_unit_control", "mamba_hybrid", None),
        ("mamba_state_order", "mamba_hybrid", _STATE_VIEWS),
        ("mamba_state_strides", "mamba_hybrid", _STATE_VIEWS),
        ("no_prefix_caching_hash_block_size", "mamba_hybrid", _BLOCK_SIZES),
        ("no_prefix_caching_control", "glm_tp4", None),
        (
            "mamba_block_size",
            "mamba_hybrid",
            "cache group block size contradicts the resolved Mamba block size: ['mamba.0', 'mamba.2']",
        ),
        ("mamba_runner_kernel", "mamba_hybrid", "layer view kernel block contradicts its cache spec: mamba.0"),
    ],
    ids=[
        "scheduler_block_size",
        "hash_block_size",
        "prefix_match_unit",
        "prefix_match_unit_control",
        "mamba_state_order",
        "mamba_state_strides",
        "no_prefix_caching_hash_block_size",
        "no_prefix_caching_control",
        "mamba_block_size",
        "mamba_runner_kernel",
    ],
)
def test_v033_records_must_hold_what_vllm_derives_from_them(tmp_path, case, layout, diagnostic):
    # The no_prefix_caching cases run the decode phase without prefix caching.
    path, launches = observation_fixture(
        tmp_path, layout=layout, decode_prefix_caching=not case.startswith("no_prefix_caching")
    )

    def edit(record):
        cache, worker = record["cache"], record["kind"] == "worker"
        if case == "no_prefix_caching_hash_block_size" and not worker and record["phase"] == "decode":
            # Both copies of every decode scheduler hash in 64 tokens, while the scheduler block is the 4,096-token
            # LCM of the group blocks.
            cache["hash_block_size"] = cache["prefix_caching"]["hash_block_size"] = 64
        if case == "mamba_state_order" and worker:
            # The SSM state first and the convolution state after it. The views still hold the 8,000 bytes of states
            # in the 8,192-byte page of mamba.0, without overlap.
            convolution, ssm = cache["layer_tensors"]["mamba.0"]
            convolution["storage_offset_bytes"], ssm["storage_offset_bytes"] = 7200, 0
        elif case == "mamba_state_strides" and worker:
            # The [4, 100] convolution state viewed column by column holds the same 800 bytes.
            cache["layer_tensors"]["mamba.0"][0]["stride_bytes"] = [8192, 2, 8]
        elif case == "mamba_block_size":
            # The two Mamba groups of every record hold 128-token blocks, with view and runner kernels of 128, the
            # scheduler block 128 (the LCM with the 64-token attention block) and the hash block 64 (the GCD). The
            # resolved Mamba block size and block size stay 64.
            for group in cache["groups"][1:]:
                group["block_size_tokens"] = 128
                for name in group["layer_names"] if worker else []:
                    for view in cache["layer_tensors"][name]:
                        view["kernel_block_size_tokens"] = 128
            if worker:
                cache["model_runner"]["kernel_block_sizes"][1:] = [128, 128]
            else:
                cache["block_size"] = cache["prefix_caching"]["block_size"] = 128
        elif case == "mamba_runner_kernel" and worker:
            # The runner gives the Mamba group G1 a 32-token kernel block, while its views keep its 64-token block.
            cache["model_runner"]["kernel_block_sizes"][1] = 32
        if record["phase"] != "prefill":
            return
        if case.startswith("prefix_match_unit"):
            # Every prefill process resolves a 32-token prefix-match unit, which sets the hash block size.
            record["resolved_config"]["cache_config"]["prefix_match_unit"] = 32
        if worker:
            return
        # Both copies of the block sizes of every prefill scheduler change, so they still agree with each other.
        evidence = cache["prefix_caching"]
        if case == "scheduler_block_size":
            # The LCM of the 64-token group blocks is 64.
            cache["block_size"] = evidence["block_size"] = 128
        elif case == "hash_block_size":
            # The GCD with the 4-token tail group, which takes no part in prefix caching, instead of the 2,176 tokens
            # of the other groups.
            cache["hash_block_size"] = evidence["hash_block_size"] = 4
        elif case == "prefix_match_unit_control":
            cache["hash_block_size"] = evidence["hash_block_size"] = 32

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if diagnostic is None:
        assert result["status"] == "complete", result["diagnostics"]
        if case == "prefix_match_unit_control":
            assert _evidence(result) == (True, "align", 32)
        else:
            # Without prefix caching, the scheduler hashes in its block size: the LCM of the 2,176-token attention,
            # 4-token tail and 1,048,576-token Mamba group blocks.
            assert result["provenance"]["prefix_caching"]["decode"] == {
                "enable_prefix_caching": False,
                "mamba_cache_mode": "none",
                "hash_block_size_tokens": 17_825_792,
            }
        return
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


_PLAIN_SPECS = "cache group layer specs contradict its group spec: ['attn.0', 'attn.1']"
_LAYER_SPEC_EVIDENCE = "runtime memory cache lacks complete layer spec evidence"


def _prefill(edit):
    return lambda record: edit(record) if record["phase"] == "prefill" else None


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        ("tokens_per_state", _PLAIN_SPECS),
        ("group_dtype", _PLAIN_SPECS),
        ("mamba_tokens_per_state", "cache group layer specs contradict its group spec: ['mamba.0', 'mamba.2']"),
    ],
    ids=["tokens_per_state", "group_dtype", "mamba_tokens_per_state"],
)
def test_v033_plain_group_layer_specs_must_equal_the_group_spec(tmp_path, case, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    # Every record of every phase holds the edit, so the phases keep one cache geometry and only this relation breaks.
    def edit(record):
        groups = record["cache"]["groups"]
        if case == "tokens_per_state":
            group = groups[0]  # the FullAttentionSpec group of attn.0 and attn.1
            group["layer_specs"]["attn.1"] = {**group["layer_specs"]["attn.1"], "tokens_per_state": 2}
        elif case == "group_dtype":
            groups[0]["dtype"] = "torch.float16"
        else:
            group = groups[1]  # the MambaSpec group of mamba.0 and mamba.2
            group["layer_specs"]["mamba.2"] = {**group["layer_specs"]["mamba.2"], "tokens_per_state": 1}

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("incomplete", [f"tp2: {diagnostic}"])


@pytest.mark.parametrize(
    "kinds,ranks,complete",
    [
        (("worker",), (0, 1), False),
        (("scheduler",), (0, 1), False),
        (("worker", "scheduler"), (0, 1), True),
        # Each DP rank runs its own engine core with its own scheduler (v1/engine/core.py:150, :180), so a worker
        # holds the unit of the scheduler of its DP rank and not of another rank.
        (("scheduler",), (1,), False),
        (("worker", "scheduler"), (1,), True),
    ],
    ids=["workers", "schedulers", "both", "scheduler_of_rank_1", "rank_1"],
)
def test_v033_prefix_match_unit_must_agree_between_worker_and_scheduler(tmp_path, kinds, ranks, complete):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        # 64 tokens is the hash block size that the scheduler records, so the unit changes no block size.
        if record["kind"] in kinds and record["dp_rank"] in ranks:
            record["resolved_config"]["cache_config"]["prefix_match_unit"] = 64

    _mutate(path, _prefill(edit))
    result = validate_observations(path, launches)["tp2"]
    if complete:
        # The decode phase keeps no unit: two phases may differ.
        assert (result["status"], result["diagnostics"]) == ("complete", [])
        return
    assert result["diagnostics"] == ["tp2: runtime prefix-match unit differs between scheduler and worker"]


# The indexer view has the same 128-byte page of 8 states for every element width.
_INDEXER_VIEWS = {
    width: {"element_size_bytes": width, "shape": [226, 8, 16 // width], "stride_bytes": [128, 16, width]}
    for width in (1, 2, 4, 8, 16)
}


@pytest.mark.parametrize(
    "dtype,width,complete",
    [
        # vLLM's element sizes of these dtypes (torch_utils.py:347-349). The indexer caches of vLLM 0.33.0 store
        # uint8 (models/deepseek_v2.py:733), float8_e4m3fn or bfloat16 (models/minimax_m3/common/indexer.py:118-121).
        *[
            (dtype, width, True)
            for dtype, width in [
                ("torch.uint8", 1),
                ("torch.int8", 1),
                ("torch.float8_e4m3fn", 1),
                ("torch.float8_e5m2", 1),
                ("torch.float16", 2),
                ("torch.bfloat16", 2),
                ("torch.float32", 4),
                ("torch.qint8", 1),
                ("torch.qint32", 4),
                ("torch.float64", 8),
                ("torch.complex128", 16),
            ]
        ],
        *[
            (dtype, width, False)
            for dtype, width in [
                ("torch.uint8", 2),
                ("torch.int8", 4),
                ("torch.float8_e4m3fn", 2),
                ("torch.float8_e5m2", 4),
                ("torch.float16", 1),
                ("torch.bfloat16", 1),
                ("torch.bfloat16", 4),
                ("torch.float32", 2),
                ("torch.qint8", 2),
                ("torch.qint32", 1),
                ("not-a-torch-dtype", 1),
                ("torch.float33", 4),
            ]
        ],
        # The observer records a dtype by its name, so a dtype that is not a string is no dtype.
        (["torch.uint8"], 1, False),
    ],
)
def test_v033_indexer_view_width_must_match_its_spec_dtype(tmp_path, dtype, width, complete):
    path, launches = observation_fixture(tmp_path, layout="kernel_view")

    def edit(record):
        if record["kind"] != "worker":
            return
        cache, group = record["cache"], record["cache"]["groups"][0]
        cache["layer_tensors"]["indexer.0"][0].update(copy.deepcopy(_INDEXER_VIEWS[width]))
        group["layer_specs"]["indexer.0"]["dtype"] = dtype
        # The group holds the dtype of its layers when they share one (runtime/fpm_memory_observer.py, cache_groups).
        group["dtype"] = dtype if dtype == group["layer_specs"]["latent.0"]["dtype"] else None

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if complete:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
        return
    assert result["diagnostics"] == ["tp2: tensor element size contradicts cache dtype"]


# The specs that a row edits, in every record. A scheduler group of a uniform worker group holds the first inner spec
# for each layer name, so the rows select by spec and not by layer name.
_SPEC_OF = {
    "attention": lambda spec: spec["spec_type"].endswith(".FullAttentionSpec"),
    "mamba": lambda spec: spec["spec_type"].endswith(".MambaSpec"),
    "latent": lambda spec: spec["spec_type"].endswith(".MLAAttentionSpec") and spec.get("cache_role") == "SPARSE",
}


@pytest.mark.parametrize(
    "layout,which,change,complete",
    [
        ("mamba_hybrid", "attention", "absent", False),
        ("mamba_hybrid", "attention", None, False),
        ("mamba_hybrid", "mamba", None, False),
        ("kernel_view", "latent", "no_role", False),
        ("kernel_view", "latent", "null_role", False),
        # SparseCacheRole has the members SPARSE and INDEXER (kv_cache_interface.py:196-198), and the observer records
        # a member by its name. Another name and the value of a member are refused.
        ("kernel_view", "latent", "DEFAULT", False),
        ("kernel_view", "latent", "sparse", False),
        # A spec inside a uniform group (kv_cache_interface.py:1291-1298).
        ("kernel_view", "latent", None, False),
        ("glm_tp4", "mamba", None, False),
        # floor(64 / (129/130)) remains 64, the state extent of this kernel view.
        ("kernel_view", "latent", "129/130", True),
        ("kernel_view", "latent", "garbage", False),
        ("kernel_view", "latent", "1/0", False),
        ("kernel_view", "latent", True, False),
        ("mamba_hybrid", "attention", "1/4", True),
    ],
)
def test_v033_layer_specs_must_hold_tokens_per_state_and_the_mla_role(tmp_path, layout, which, change, complete):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        for group in record["cache"]["groups"]:
            for spec in [item for item in group["layer_specs"].values() if _SPEC_OF[which](item)]:
                if change == "absent":
                    del spec["tokens_per_state"]
                elif change == "no_role":
                    spec.pop("cache_role")
                elif change == "null_role":
                    spec["cache_role"] = None
                elif change in ("DEFAULT", "sparse"):
                    spec["cache_role"] = change
                else:
                    spec["tokens_per_state"] = change

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if complete:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
        return
    assert result["diagnostics"] == [f"tp2: {_LAYER_SPEC_EVIDENCE}"]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("dp", [0, 1])
def test_v033_worker_block_count_must_follow_the_cache_budget(tmp_path, phase, dp):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record, ranks):
        # One more 16,384-byte pool block fits in the budget of these workers.
        if (record["kind"], record["phase"], record["dp_rank"]) == ("worker", phase, dp) and record["tp_rank"] in ranks:
            record["cache"]["available_cache_bytes"] += 16_384

    _mutate(path, lambda record: edit(record, (1,)))
    # The smallest count of the DP rank decides, and TP rank 0 still fits 10 blocks.
    assert validate_observations(path, launches)["tp2"]["status"] == "complete"
    _mutate(path, lambda record: edit(record, (0,)))
    result = validate_observations(path, launches)["tp2"]
    assert result["diagnostics"] == [
        f"tp2: {phase} worker block count of DP rank {dp} contradicts the profiled cache budgets: "
        "10 blocks recorded, 11 fit"
    ]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("dp", [0, 1])
def test_v033_worker_block_count_follows_the_smallest_budget_of_its_dp_rank(tmp_path, phase, dp):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        # One more 16,384-byte pool block fits in the budget of TP rank 0 only. TP rank 1 still fits 10 blocks.
        if (record["kind"], record["phase"], record["dp_rank"], record["tp_rank"]) == ("worker", phase, dp, 0):
            record["cache"]["available_cache_bytes"] += 16_384

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("complete", [])


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("dp", [0, 1])
@pytest.mark.parametrize(
    "value,expected",
    [(29_802_496, False), (None, False), (29_014_839.0, False), (True, False), (29_014_839, True)],
)
def test_v033_scheduler_size_tokens_must_follow_its_concurrency(tmp_path, phase, dp, value, expected):
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")

    def edit(record):
        if (record["kind"], record["phase"], record["dp_rank"]) == ("scheduler", phase, dp):
            record["cache"]["kv_cache_size_tokens"] = value

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if expected:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
        return
    # 29,802,496 is 13,696 usable blocks of 2,176 tokens, which is not vLLM's rule.
    assert result["diagnostics"] == [
        f"tp2: {phase} scheduler of DP rank {dp} records kv_cache_size_tokens {value!r}, "
        "but its kv_cache_max_concurrency and max_model_len give 29014839"
    ]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("dp", [0, 1])
@pytest.mark.parametrize("value,expected", [(29_251_212, True), (29_251_213, False), ("absent", False)])
def test_v033_scheduler_size_tokens_truncate_the_capacity_product(tmp_path, phase, dp, value, expected):
    # Without a checkpoint block, each of the four Mamba groups reserves 2 blocks in align mode, the MLA group
    # cdiv(1,048,576, 2,176) = 482 and the ring 1: 491 blocks for one request. The concurrency is 13,697 / 491 =
    # 27.896130..., and the product with 1,048,576 tokens is 29,251,212.774. vLLM keeps the integer part, 29,251,212,
    # where rounding would give 29,251,213.
    path, launches = observation_fixture(tmp_path, layout="glm_tp4", checkpoint=(0, None))

    def edit(record):
        if (record["kind"], record["phase"], record["dp_rank"]) == ("scheduler", phase, dp):
            if value == "absent":
                del record["cache"]["kv_cache_size_tokens"]
            else:
                record["cache"]["kv_cache_size_tokens"] = value

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if expected:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
        return
    recorded = None if value == "absent" else value
    assert result["diagnostics"] == [
        f"tp2: {phase} scheduler of DP rank {dp} records kv_cache_size_tokens {recorded!r}, "
        "but its kv_cache_max_concurrency and max_model_len give 29251212"
    ]


def test_v033_size_tokens_check_refuses_an_infinite_concurrency():
    # read_json refuses Infinity before any check of the import, so only a direct call reaches this bound.
    record = {
        "phase": "prefill",
        "dp_rank": 0,
        "cache": {"kv_cache_max_concurrency": math.inf, "kv_cache_size_tokens": 0},
        "resolved_config": {"model_config": {"max_model_len": 4096}},
    }
    with pytest.raises(ValueError, match="^prefill scheduler of DP rank 0 lacks a positive kv_cache_max_concurrency$"):
        runtime_evidence._check_size_tokens(record)


def _window_attention(record):
    # The attention group of the mamba_hybrid layout as a sliding-window group. The startup concurrency check does not
    # model the blocks that vLLM reserves for a window group, so it skips this layout.
    for group in record["cache"]["groups"]:
        if group["spec_type"] == _V033_SPEC + "FullAttentionSpec":
            group.update(spec_type=_V033_SPEC + "SlidingWindowSpec", sliding_window=32)
            for spec in group["layer_specs"].values():
                spec["spec_type"] = _V033_SPEC + "SlidingWindowSpec"


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("dp", [0, 1])
@pytest.mark.parametrize(
    "concurrency,tokens,diagnostic",
    [
        # The fixture value: 10 pool blocks over 68 blocks of one request, int(10 / 68 * 4,096) = 602.
        ("keep", 602, None),
        ("keep", 603, "tokens 603 602"),
        # A pool that holds exactly two requests, written as a JSON integer: int(2 * 4,096) = 8,192.
        (2, 8_192, None),
        (2, 8_193, "tokens 8193 8192"),
        # int(1 / 4,096 * 4,096) = 1, which a boolean equals.
        (1 / 4096, 1, None),
        (1 / 4096, True, "tokens True 1"),
        ("absent", 602, "concurrency"),
        (None, 602, "concurrency"),
        (True, 602, "concurrency"),
        ("0.147", 602, "concurrency"),
        (0, 0, "concurrency"),
        (-0.5, 602, "concurrency"),
    ],
)
def test_v033_scheduler_size_tokens_follow_the_concurrency_of_a_window_layout(
    tmp_path, phase, dp, concurrency, tokens, diagnostic
):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        _window_attention(record)
        if (record["kind"], record["phase"], record["dp_rank"]) == ("scheduler", phase, dp):
            cache = record["cache"]
            if concurrency == "absent":
                del cache["kv_cache_max_concurrency"]
            elif concurrency != "keep":
                cache["kv_cache_max_concurrency"] = concurrency
            cache["kv_cache_size_tokens"] = tokens

    _mutate(path, edit)
    records = []
    _mutate(path, records.append)
    assert all(record["cache"]["groups"][0]["spec_type"] == _V033_SPEC + "SlidingWindowSpec" for record in records)
    result = validate_observations(path, launches)["tp2"]
    if diagnostic is None:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
        return
    if diagnostic == "concurrency":
        expected = f"tp2: {phase} scheduler of DP rank {dp} lacks a positive kv_cache_max_concurrency"
    else:
        _, value, rule = diagnostic.split()
        expected = (
            f"tp2: {phase} scheduler of DP rank {dp} records kv_cache_size_tokens {value}, "
            f"but its kv_cache_max_concurrency and max_model_len give {rule}"
        )
    assert result["diagnostics"] == [expected]


def _legacy_blocks(record):
    # A real record of vLLM 0.27.0 or 0.28.0 holds both blocks too (observer.observe). These contradict the cache
    # record and name a backend file that the bundle does not hold, so an evidence check that read them would refuse
    # the record.
    record["raw_cache_config"] = {"num_blocks": 0, "groups": [], "tensor_allocations": []}
    if record["kind"] == "worker":
        record["attention_groups"] = [
            {"kv_cache_group_id": 0, "backend_class": "vllm.unaudited.Backend", "layer_names": []}
        ]


@pytest.mark.parametrize("version", ["0.27.0", "0.28.0"])
@pytest.mark.parametrize("blocks", [False, True])
def test_legacy_records_get_no_new_evidence_check(tmp_path, version, blocks):
    path, launches = observation_fixture(tmp_path, version=version)
    if blocks:
        _mutate(path, _legacy_blocks)
    # Every process of the launch also holds configuration overrides, which a vLLM 0.33.0 worker may not hold.
    _mutate(
        path, lambda record: record["resolved_config"]["model_config"].update(hf_overrides={"num_hidden_layers": 2})
    )
    records = []
    _mutate(path, records.append)
    worker = next(record for record in records if record["kind"] == "worker")["cache"]
    # The record breaks the vLLM 0.33.0 relations: its budget fits two more 128-byte blocks, and it holds no capacity
    # tokens.
    assert worker["available_cache_bytes"] // 128 == worker["num_blocks"] + 2
    assert all("kv_cache_size_tokens" not in record["cache"] for record in records)
    assert all(("raw_cache_config" in record) == blocks for record in records)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("complete", [])
    assert "prefix_caching" not in result["provenance"]


def test_vllm_032_records_get_no_block_count_check(tmp_path):
    path, launches = _strided_fixture(tmp_path)

    def edit(record):
        # One more 512-byte pool block fits in the budget of every worker.
        if record["kind"] == "worker":
            record["cache"]["available_cache_bytes"] += 512

    _mutate(path, edit)
    records = []
    _mutate(path, records.append)
    workers = [record["cache"] for record in records if record["kind"] == "worker"]
    assert all(
        cache["available_cache_bytes"] // (cache["allocated_cache_bytes"] // cache["num_blocks"])
        == cache["num_blocks"] + 1
        for cache in workers
    )
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("complete", [])
    assert "prefix_caching" not in result["provenance"]


@pytest.mark.parametrize(
    "value,complete",
    [
        ({"num_hidden_layers": 2}, False),
        ("<function overrides>", False),
        # Empty values of another JSON type are no empty mapping.
        ([], False),
        ("", False),
        (0, False),
        (False, False),
        ({}, True),
        (None, True),
        ("absent", True),
    ],
)
def test_v033_import_refuses_hf_overrides(tmp_path, value, complete):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        # Every process of the launch holds the setting, as vLLM copies one configuration to each.
        model = record["resolved_config"]["model_config"]
        model.pop("hf_overrides", None) if value == "absent" else model.update(hf_overrides=value)

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if complete:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
        return
    assert result["diagnostics"] == [
        f"tp2: loaded model configuration overrides require another source mapping: hf_overrides={value!r}"
    ]


def test_v033_import_refuses_hf_overrides_of_a_worker_before_the_scheduler_comparison(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        if record["kind"] == "worker":
            record["resolved_config"]["model_config"]["hf_overrides"] = {"num_hidden_layers": 2}

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["diagnostics"] == [
        "tp2: loaded model configuration overrides require another source mapping: "
        "hf_overrides={'num_hidden_layers': 2}"
    ]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_v033_import_refuses_hf_overrides_of_one_phase(tmp_path, phase):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        if record["phase"] == phase:
            record["resolved_config"]["model_config"]["hf_overrides"] = {"num_hidden_layers": 2}

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["diagnostics"] == [
        "tp2: loaded model configuration overrides require another source mapping: "
        "hf_overrides={'num_hidden_layers': 2}"
    ]


_VIEWS = "attention backend views do not cover every physical cache layer"
_UNAUDITED = "selected backend source has not been audited: vllm/v1/attention/backends/unknown.py"
_UNAUDITED_RUNNER = "selected model runner source has not been audited: vllm/v1/worker/gpu_model_runner.py"
_OUTSIDE = "attention group layers lie outside their cache group: ['attn.0', 'attn.1']"


@pytest.mark.parametrize(
    "layout,case,diagnostic",
    [
        ("mamba_hybrid", "backend", _UNAUDITED),
        ("mamba_hybrid", "runner", _UNAUDITED_RUNNER),
        ("mamba_hybrid", "other_group", _OUTSIDE),
        ("mamba_hybrid", "group_index", _OUTSIDE),
        ("mamba_hybrid", "layer_missing", _VIEWS),
        ("mamba_hybrid", "no_groups", _VIEWS),
        ("mamba_hybrid", "empty", _VIEWS),
        ("mamba_hybrid", "not_a_list", _VIEWS),
        ("mamba_hybrid", "entry_not_an_object", _VIEWS),
        ("mamba_hybrid", "nested_class", None),
        # The one cache group of kernel_view has two attention groups, latent.0 and indexer.0, as the MLA cache group
        # of the live record has.
        ("kernel_view", "second_backend", _UNAUDITED),
        ("kernel_view", "second_entry_missing", _VIEWS),
        ("kernel_view", "layer_twice", "duplicate attention group layer: latent.0"),
        ("kernel_view", "merged_entries", "layer view kernel block contradicts its attention group: indexer.0"),
        ("kernel_view", "nested_class", None),
        # Only the last worker of the second DP rank names the backend.
        ("mamba_hybrid", "one_rank_backend", _UNAUDITED),
        # A module path alone is no class of that module.
        ("mamba_hybrid", "module_only", "selected backend source has not been audited: vllm/v1/attention/backends.py"),
        ("mamba_hybrid", "missing_backend", "selected backend source has not been audited: backend class None"),
        ("mamba_hybrid", "missing_group_id", _OUTSIDE),
        (
            "mamba_hybrid",
            "bool_group_id",
            "attention group layers lie outside their cache group: ['mamba.0', 'mamba.2']",
        ),
        (
            "mamba_hybrid",
            "negative_group_id",
            "attention group layers lie outside their cache group: ['mamba.1', 'mamba.3']",
        ),
        ("mamba_hybrid", "missing_layer_names", "attention group layers lie outside their cache group: None"),
        (
            "mamba_hybrid",
            "layer_name_not_a_string",
            "attention group layers lie outside their cache group: [['attn.0'], 'attn.1']",
        ),
        # A module whose name only starts with the name of an audited module.
        (
            "mamba_hybrid",
            "sibling_module",
            "selected backend source has not been audited: vllm/v1/attention/backends/flash_attn_diffkv.py",
        ),
        ("mamba_hybrid", "a_number", _VIEWS),
        ("mamba_hybrid", "true", _VIEWS),
        # vLLM gives every cache group an attention group, a state or a ring group too
        # (v1/worker/gpu/attn_utils.py:217-265); only a spec without layer views gets none (:221-223), and the observer
        # supports no such spec.
        ("mamba_hybrid", "attention_group_without_entry", _VIEWS),
        ("mamba_hybrid", "state_group_without_entry", _VIEWS),
        ("glm_tp4", "ring_group_without_entry", _VIEWS),
        # The state groups and the ring group of glm_tp4 each hold their own attention group.
        ("glm_tp4", "unchanged", None),
        ("mamba_hybrid", "layer_twice_in_one_entry", "duplicate attention group layer: attn.0"),
        ("mamba_hybrid", "entry_twice", "duplicate attention group layer: attn.0"),
    ],
)
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_v033_import_requires_audited_runner_and_backends(tmp_path, phase, layout, case, diagnostic):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        if (record["kind"], record["phase"]) != ("worker", phase):
            return
        groups = record["attention_groups"]
        if case == "one_rank_backend":
            if (record["dp_rank"], record["tp_rank"]) == (1, 1):
                groups[0]["backend_class"] = "vllm.v1.attention.backends.unknown.Backend"
        elif case == "module_only":
            groups[0]["backend_class"] = "vllm.v1.attention.backends.flash_attn"
        elif case.startswith("missing_"):
            del groups[0][{"backend": "backend_class", "group_id": "kv_cache_group_id"}.get(case[8:], case[8:])]
        elif case == "bool_group_id":
            # True indexes the second cache group in Python.
            groups[1]["kv_cache_group_id"] = True
        elif case == "negative_group_id":
            # -1 indexes the last cache group in Python.
            groups[2]["kv_cache_group_id"] = -1
        elif case == "sibling_module":
            groups[0]["backend_class"] = "vllm.v1.attention.backends.flash_attn_diffkv.FlashAttentionDiffKVBackend"
        elif case == "a_number":
            record["attention_groups"] = 7
        elif case == "true":
            record["attention_groups"] = True
        elif case == "attention_group_without_entry":
            del groups[0]
        elif case == "state_group_without_entry":
            del groups[1]
        elif case == "ring_group_without_entry":
            # The last cache group holds the rings, and only the last attention group names it.
            ring = len(record["cache"]["groups"]) - 1
            specs = record["cache"]["groups"][ring]["layer_specs"].values()
            assert {spec["spec_type"] for spec in specs} == {_V033_SPEC + "CircularBufferSpec"}
            assert [entry["kv_cache_group_id"] for entry in groups].index(ring) == len(groups) - 1
            del groups[-1]
        elif case == "unchanged":
            pass
        elif case == "layer_twice_in_one_entry":
            groups[0]["layer_names"].append(groups[0]["layer_names"][0])
        elif case == "entry_twice":
            groups.append(copy.deepcopy(groups[0]))
        elif case == "layer_name_not_a_string":
            groups[0]["layer_names"][0] = ["attn.0"]
        elif case == "backend":
            groups[0]["backend_class"] = "vllm.v1.attention.backends.unknown.Backend"
        elif case == "second_backend":
            groups[1]["backend_class"] = "vllm.v1.attention.backends.unknown.Backend"
        elif case == "runner":
            # The other audited runner class, whose file the manifest of this fixture does not name.
            record["cache"]["model_runner"]["class"] = "vllm.v1.worker.gpu_model_runner.GPUModelRunner"
        elif case == "other_group":
            groups[0]["kv_cache_group_id"] = 1
        elif case == "group_index":
            groups[0]["kv_cache_group_id"] = 7
        elif case == "layer_missing":
            groups[1]["layer_names"] = groups[1]["layer_names"][:1]
        elif case == "second_entry_missing":
            del groups[1]
        elif case == "layer_twice":
            groups[1]["layer_names"] = ["latent.0", "indexer.0"]
        elif case == "merged_entries":
            groups[0]["layer_names"].extend(groups.pop(1)["layer_names"])
        elif case == "no_groups":
            del record["attention_groups"]
        elif case == "empty":
            record["attention_groups"] = []
        elif case == "not_a_list":
            record["attention_groups"] = {"0": groups[0]}
        elif case == "entry_not_an_object":
            groups[0] = "attn.0"
        else:
            groups[0]["backend_class"] = _V033_BACKEND + ".Inner"

    _mutate(path, edit, derive=False)
    result = validate_observations(path, launches)["tp2"]
    if diagnostic is None:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
        return
    assert (result["status"], result["diagnostics"]) == ("incomplete", [f"tp2: {diagnostic}"])


_RAW = "raw cache configuration contradicts the cache record: "


def _raw_refusal(phase, kind, dp, what):
    """The refusal of the raw cache check for the first record of a phase that breaks it: a worker is TP rank 0."""
    record = f"{phase} {kind} of DP rank {dp}" + (" and TP rank 0" if kind == "worker" else "")
    return f"tp2: {record}: {_RAW}{what}"


_MAMBA = _V033_SPEC + "MambaSpec"


def _raw_edit(what):
    def edit(raw):
        groups = raw.get("groups")
        if what == "num_blocks":
            raw["num_blocks"] += 1
        elif what == "group count":
            groups.pop()
        elif what == "group 0 layer_names":
            groups[0]["layer_names"] = groups[0]["layer_names"][::-1]
        elif what == "group 5 spec_type":
            groups[5]["spec_type"] = _MAMBA
        elif what == "group 4 block_size":
            groups[4]["block_size"] = 16
        elif what == "group 4 page_size_bytes":
            groups[4]["page_size_bytes"] += 1
        elif what == "group 4 tokens_per_state":
            groups[4]["tokens_per_state"] = 1
        elif what == "group 4 cache_role":
            groups[4]["cache_role"] = "SPARSE"
        elif what == "group 5 dtype":
            groups[5]["dtype"] = "torch.float16"
        elif what == "group 4 sliding_window":
            groups[4]["sliding_window"] = 64
        elif what == "group 4 attention_chunk_size":
            groups[4]["attention_chunk_size"] = 64
        elif what == "group 0 num_prefill_checkpoint_blocks":
            groups[0]["num_prefill_checkpoint_blocks"] = 0
        elif what == "tensor_allocations":
            raw["tensor_allocations"][0]["offset"] += 4096

    return edit


@pytest.mark.parametrize(
    "kind,what",
    [
        ("worker", "num_blocks"),
        ("scheduler", "num_blocks"),
        ("worker", "group count"),
        ("worker", "group 0 layer_names"),
        ("worker", "group 5 spec_type"),
        ("scheduler", "group 4 block_size"),
        ("worker", "group 4 page_size_bytes"),
        # The scheduler groups of glm_tp4 are plain: 0 to 3 MambaSpec, 4 the indexer spec of the MLA group, 5 the ring.
        ("scheduler", "group 4 tokens_per_state"),
        ("scheduler", "group 4 cache_role"),
        ("scheduler", "group 5 dtype"),
        ("scheduler", "group 4 sliding_window"),
        ("scheduler", "group 4 attention_chunk_size"),
        ("scheduler", "group 0 num_prefill_checkpoint_blocks"),
        ("worker", "tensor_allocations"),
        # The scheduler block holds the list of its workers, and its cache record holds none.
        ("scheduler", "tensor_allocations"),
        ("worker", "missing"),
        ("scheduler", "missing"),
        ("worker", "not an object"),
    ],
)
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_v033_raw_cache_config_must_match_the_cache_record(tmp_path, phase, kind, what):
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")

    def edit(record):
        if (record["kind"], record["phase"]) != (kind, phase):
            return
        if what == "missing":
            del record["raw_cache_config"]
        elif what == "not an object":
            record["raw_cache_config"] = [record["raw_cache_config"]]
        else:
            _raw_edit(what)(record["raw_cache_config"])

    _mutate(path, edit, derive=False)
    result = validate_observations(path, launches)["tp2"]
    expected = "missing" if what == "not an object" else what
    assert (result["status"], result["diagnostics"]) == ("incomplete", [_raw_refusal(phase, kind, 0, expected)])


@pytest.mark.parametrize(
    "layout,kind,case,what",
    [
        # A value of another JSON type that Python compares equal, a missing key and an empty value of each type.
        ("glm_tp4", "scheduler", "num_blocks_float", "num_blocks"),
        # A number written as a string, for each kind of compared number.
        ("glm_tp4", "scheduler", "num_blocks_string", "num_blocks"),
        ("glm_tp4", "worker", "block_size_string", "group 4 block_size"),
        ("glm_tp4", "worker", "page_size_string", "group 0 page_size_bytes"),
        ("glm_tp4", "scheduler", "tokens_per_state_string", "group 4 tokens_per_state"),
        ("glm_tp4", "scheduler", "speculative_string", "group 0 num_speculative_blocks"),
        ("glm_tp4", "scheduler", "checkpoint_string", "group 0 num_prefill_checkpoint_blocks"),
        ("glm_tp4", "scheduler", "alignment_string", "group 0 prefill_checkpoint_alignment"),
        ("glm_tp4", "scheduler", "shape_string", "group 0 shapes"),
        ("glm_tp4", "worker", "allocation_offset_string", "tensor_allocations"),
        ("glm_tp4", "scheduler", "allocation_size_string", "tensor_allocations"),
        ("mamba_hybrid", "worker", "attention_sliding_window_none_string", "group 0 sliding_window"),
        # An allocation number of another JSON type that Python compares equal.
        ("glm_tp4", "worker", "allocation_size_float", "tensor_allocations"),
        ("glm_tp4", "scheduler", "allocation_size_float", "tensor_allocations"),
        ("glm_tp4", "worker", "allocation_offset_false", "tensor_allocations"),
        ("glm_tp4", "scheduler", "allocation_offset_false", "tensor_allocations"),
        ("glm_tp4", "scheduler", "allocation_stride_float", "tensor_allocations"),
        # More raw groups than cache groups.
        ("glm_tp4", "worker", "group_extra", "group count"),
        ("glm_tp4", "worker", "num_blocks_missing", "num_blocks"),
        ("glm_tp4", "worker", "groups_missing", "group count"),
        ("glm_tp4", "worker", "groups_object", "group count"),
        ("glm_tp4", "worker", "groups_empty", "group count"),
        ("glm_tp4", "worker", "group_not_an_object", "group 0 layer_names"),
        ("glm_tp4", "worker", "group_empty", "group 0 layer_names"),
        ("glm_tp4", "worker", "group_number", "group 0 layer_names"),
        ("glm_tp4", "scheduler", "block_size_float", "group 4 block_size"),
        ("glm_tp4", "scheduler", "ring_tokens_per_state_true", "group 5 tokens_per_state"),
        ("glm_tp4", "scheduler", "tokens_per_state_missing", "group 4 tokens_per_state"),
        ("glm_tp4", "scheduler", "dtype_missing", "group 4 dtype"),
        ("glm_tp4", "scheduler", "dtypes_reversed", "group 0 dtypes"),
        ("glm_tp4", "scheduler", "shapes_reversed", "group 0 shapes"),
        ("glm_tp4", "scheduler", "speculative_false", "group 0 num_speculative_blocks"),
        ("glm_tp4", "scheduler", "mode_missing", "group 0 mamba_cache_mode"),
        ("glm_tp4", "worker", "allocations_missing", "tensor_allocations"),
        ("glm_tp4", "worker", "allocations_object", "tensor_allocations"),
        ("glm_tp4", "worker", "allocations_empty", "tensor_allocations"),
        ("glm_tp4", "scheduler", "allocations_reversed", "tensor_allocations"),
        ("glm_tp4", "worker", "allocation_storage_id", "tensor_allocations"),
        # The groups of a mamba_hybrid worker are plain: 0 FullAttentionSpec, 1 and 2 MambaSpec without a checkpoint.
        ("mamba_hybrid", "worker", "attention_dtype", "group 0 dtype"),
        ("mamba_hybrid", "worker", "attention_sliding_window", "group 0 sliding_window"),
        ("mamba_hybrid", "worker", "attention_tokens_per_state", "group 0 tokens_per_state"),
        ("mamba_hybrid", "worker", "attention_cache_role", "group 0 cache_role"),
        ("mamba_hybrid", "worker", "mamba_cache_role", "group 1 cache_role"),
        # The alignment of the state is None, so the key must be there: a missing key is no None.
        ("mamba_hybrid", "worker", "alignment_missing", "group 1 prefill_checkpoint_alignment"),
        ("mamba_hybrid", "worker", "alignment_zero", "group 2 prefill_checkpoint_alignment"),
        ("mamba_hybrid", "scheduler", "alignment_missing", "group 1 prefill_checkpoint_alignment"),
    ],
)
def test_v033_raw_cache_config_refuses_each_malformed_value(tmp_path, layout, kind, case, what):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        if (record["kind"], record["phase"], record["dp_rank"]) != (kind, "decode", 1):
            return
        raw = record["raw_cache_config"]
        groups = raw["groups"]
        allocation = raw["tensor_allocations"][0] if isinstance(raw.get("tensor_allocations"), list) else None
        if case == "num_blocks_float":
            raw["num_blocks"] = float(raw["num_blocks"])
        elif case == "num_blocks_string":
            raw["num_blocks"] = str(raw["num_blocks"])
        elif case == "block_size_string":
            groups[4]["block_size"] = str(groups[4]["block_size"])
        elif case == "page_size_string":
            groups[0]["page_size_bytes"] = str(groups[0]["page_size_bytes"])
        elif case == "tokens_per_state_string":
            assert groups[4]["tokens_per_state"] == 4
            groups[4]["tokens_per_state"] = "4"
        elif case == "speculative_string":
            groups[0]["num_speculative_blocks"] = str(groups[0]["num_speculative_blocks"])
        elif case == "checkpoint_string":
            groups[0]["num_prefill_checkpoint_blocks"] = str(groups[0]["num_prefill_checkpoint_blocks"])
        elif case == "alignment_string":
            assert groups[0]["prefill_checkpoint_alignment"] == 16
            groups[0]["prefill_checkpoint_alignment"] = "16"
        elif case == "shape_string":
            groups[0]["shapes"][0][0] = str(groups[0]["shapes"][0][0])
        elif case == "allocation_offset_string":
            allocation["offset"] = str(allocation["offset"])
        elif case == "allocation_size_string":
            allocation["size"] = str(allocation["size"])
        elif case == "attention_sliding_window_none_string":
            assert groups[0]["sliding_window"] is None
            groups[0]["sliding_window"] = "None"
        elif case == "allocation_size_float":
            allocation["size"] = float(allocation["size"])
        elif case == "allocation_offset_false":
            assert allocation["offset"] == 0
            allocation["offset"] = False
        elif case == "allocation_stride_float":
            allocation["block_stride"] = float(allocation["block_stride"])
        elif case == "group_extra":
            groups.append(copy.deepcopy(groups[-1]))
        elif case == "num_blocks_missing":
            del raw["num_blocks"]
        elif case == "groups_missing":
            del raw["groups"]
        elif case == "groups_object":
            raw["groups"] = {}
        elif case == "groups_empty":
            raw["groups"] = []
        elif case == "group_not_an_object":
            groups[0] = "group"
        elif case == "group_empty":
            groups[0] = {}
        elif case == "group_number":
            groups[0] = 7
        elif case == "block_size_float":
            groups[4]["block_size"] = float(groups[4]["block_size"])
        elif case == "ring_tokens_per_state_true":
            assert groups[5]["tokens_per_state"] == 1
            groups[5]["tokens_per_state"] = True
        elif case == "tokens_per_state_missing":
            del groups[4]["tokens_per_state"]
        elif case == "dtype_missing":
            del groups[4]["dtype"]
        elif case == "dtypes_reversed":
            groups[0]["dtypes"] = groups[0]["dtypes"][::-1]
        elif case == "shapes_reversed":
            groups[0]["shapes"] = groups[0]["shapes"][::-1]
        elif case == "speculative_false":
            assert groups[0]["num_speculative_blocks"] == 0
            groups[0]["num_speculative_blocks"] = False
        elif case == "mode_missing":
            del groups[0]["mamba_cache_mode"]
        elif case == "allocations_missing":
            del raw["tensor_allocations"]
        elif case == "allocations_object":
            raw["tensor_allocations"] = {}
        elif case == "allocations_empty":
            raw["tensor_allocations"] = []
        elif case == "allocations_reversed":
            raw["tensor_allocations"] = raw["tensor_allocations"][::-1]
        elif case == "allocation_storage_id":
            raw["tensor_allocations"][0]["storage_id"] = record["cache"]["tensor_allocations"][0]["storage_id"]
        elif case == "attention_dtype":
            groups[0]["dtype"] = "torch.float16"
        elif case == "attention_sliding_window":
            groups[0]["sliding_window"] = 64
        elif case == "attention_tokens_per_state":
            groups[0]["tokens_per_state"] = 2
        elif case == "attention_cache_role":
            groups[0]["cache_role"] = "SPARSE"
        elif case == "mamba_cache_role":
            groups[1]["cache_role"] = "SPARSE"
        elif case == "alignment_missing":
            assert groups[1]["prefill_checkpoint_alignment"] is None
            del groups[1]["prefill_checkpoint_alignment"]
        elif case == "alignment_zero":
            groups[2]["prefill_checkpoint_alignment"] = 0

    _mutate(path, edit, derive=False)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("incomplete", [_raw_refusal("decode", kind, 1, what)])


@pytest.mark.parametrize("kind", ["worker", "scheduler"])
@pytest.mark.parametrize("value", [1, True])
def test_v033_raw_tensor_allocation_number_one_is_no_boolean(tmp_path, kind, value):
    # Move the adjacent byte-typed indexer and latent allocations together, preserving their
    # disjoint pages in every worker. The indexer then has integer offset 1.
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")

    def move(record):
        if record["kind"] == "worker":
            cache = record["cache"]
            for allocation in cache["tensor_allocations"]:
                if allocation["layers"][0] in cache["groups"][4]["layer_names"]:
                    allocation["offset"] += 1
                    for name in allocation["layers"]:
                        for view in cache["layer_tensors"][name]:
                            assert view["element_size_bytes"] == 1
                            view["storage_offset_bytes"] += 1

    _mutate(path, move)

    def edit(record):
        if (record["kind"], record["phase"], record["dp_rank"]) == (kind, "decode", 1):
            (allocation,) = [item for item in record["raw_cache_config"]["tensor_allocations"] if item["offset"] == 1]
            allocation["offset"] = value

    _mutate(path, edit, derive=False)
    result = validate_observations(path, launches)["tp2"]
    if value is True:
        assert result["diagnostics"] == [_raw_refusal("decode", kind, 1, "tensor_allocations")]
    else:
        assert (result["status"], result["diagnostics"]) == ("complete", [])


@pytest.mark.parametrize(
    "kind,field,value,complete",
    [
        ("worker", "sliding_window", 32, True),
        ("worker", "sliding_window", 64, False),
        ("scheduler", "sliding_window", "missing", False),
        ("worker", "sliding_window", 32.0, False),
        ("scheduler", "sliding_window", "32", False),
        ("worker", "extra_retained_tokens", 64, False),
        ("scheduler", "extra_retained_tokens", 64, False),
        ("worker", "extra_retained_tokens", False, False),
        ("scheduler", "extra_retained_tokens", "missing", False),
    ],
)
def test_v033_raw_window_must_be_the_window_of_the_cache_record(tmp_path, kind, field, value, complete):
    # The attention group of mamba_hybrid as a sliding-window group of 32 tokens. Its raw group takes the form that
    # vLLM writes for SlidingWindowSpec, which has extra_retained_tokens and no attention_chunk_size
    # (vLLM 0.33.0 v1/kv_cache_interface.py:901-908).
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")
    _mutate(path, _window_attention)

    def edit(record):
        group = record["raw_cache_config"]["groups"][0]
        assert (group["spec_type"], group["sliding_window"]) == (_V033_SPEC + "SlidingWindowSpec", 32)
        assert "attention_chunk_size" not in group
        assert group["extra_retained_tokens"] == 0
        if (record["kind"], record["phase"], record["dp_rank"]) != (kind, "decode", 1):
            return
        if value == "missing":
            del group[field]
        else:
            group[field] = value

    _mutate(path, edit, derive=False)
    result = validate_observations(path, launches)["tp2"]
    if complete:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
    else:
        assert (result["status"], result["diagnostics"]) == (
            "incomplete",
            [_raw_refusal("decode", kind, 1, f"group 0 {field}")],
        )


def test_v033_scheduler_window_retention_must_be_an_integer_in_both_copies(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")
    _mutate(path, _window_attention)

    def edit(record):
        if (record["kind"], record["phase"], record["dp_rank"]) == ("scheduler", "decode", 1):
            for key in ("cache", "raw_cache_config"):
                record[key]["groups"][0]["extra_retained_tokens"] = False

    _mutate(path, edit, derive=False)
    assert _import_diagnostics(path, launches) == [
        _raw_refusal("decode", "scheduler", 1, "group 0 extra_retained_tokens")
    ]


def _reorder_allocations(record):
    """Reverse the tensor allocations of a worker cache and its views keep their bytes: no other check reads order."""
    record["cache"]["tensor_allocations"].reverse()


def test_v033_raw_cache_config_of_a_scheduler_follows_the_workers_of_its_own_rank_and_phase(tmp_path):
    # Only the workers of DP rank 1 in decode hold their allocations in another order. Their scheduler takes the list
    # of its first worker, and every other scheduler keeps the list of its own workers.
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")

    def edit(record):
        if (record["kind"], record["phase"], record["dp_rank"]) == ("worker", "decode", 1):
            _reorder_allocations(record)

    _mutate(path, edit)
    records = []
    _mutate(path, records.append, derive=False)
    lists = {
        (record["phase"], record["dp_rank"], record["kind"]): canonical
        for record in records
        for canonical in [json.dumps(record["raw_cache_config"]["tensor_allocations"])]
    }
    assert lists[("decode", 1, "scheduler")] == lists[("decode", 1, "worker")]
    assert lists[("decode", 1, "scheduler")] != lists[("decode", 0, "scheduler")]
    assert lists[("decode", 0, "scheduler")] == lists[("prefill", 1, "scheduler")] == lists[("prefill", 0, "worker")]
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("complete", [])


@pytest.mark.parametrize("change", ["reordered", "moved"])
def test_v033_raw_cache_config_of_a_scheduler_must_match_each_worker_of_its_rank(tmp_path, change):
    # The second worker of DP rank 1 holds its allocations in another order, or one Mamba group 4,096 bytes further in
    # the second worker of every rank, and its own raw block follows it. The scheduler holds the list of the first
    # worker, which vLLM gives every worker of an engine core.
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    move = _shift_group(3, tp=1)

    def edit(record):
        if change == "moved":
            move(record)
        elif (record["kind"], record["phase"], record["dp_rank"], record["tp_rank"]) == ("worker", "decode", 1, 1):
            _reorder_allocations(record)

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    phase, dp = ("prefill", 0) if change == "moved" else ("decode", 1)
    assert (result["status"], result["diagnostics"]) == (
        "incomplete",
        [_raw_refusal(phase, "scheduler", dp, "tensor_allocations")],
    )


@pytest.mark.parametrize("kind", ["worker", "scheduler"])
@pytest.mark.parametrize("padded", [8200, None, "absent", "8192", 8192.0, True])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_v033_mamba_group_page_must_be_its_padded_page(tmp_path, kind, padded, phase):
    # Group 1 of mamba_hybrid is a plain MambaSpec group: page 8,192, state tensors 8,000, so vLLM padded it to 8,192.
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        if (record["kind"], record["phase"], record["dp_rank"]) != (kind, phase, 1):
            return
        raw = record["raw_cache_config"]["groups"][1]
        raw.pop("page_size_padded") if padded == "absent" else raw.update(page_size_padded=padded)

    _mutate(path, edit, derive=False)
    result = validate_observations(path, launches)["tp2"]
    assert result["diagnostics"] == ["tp2: Mamba group page contradicts its padded page: ['mamba.0', 'mamba.2']"]


def _unpad_mamba_groups(record):
    """Give every Mamba state of a mamba_hybrid record 8,192 bytes of tensors, the page of its group."""
    cache = record["cache"]
    for group in cache["groups"]:
        if group["spec_type"] == _MAMBA:
            group["state"]["shapes"][0] = [4, 124]
            group["state"]["real_page_size_bytes"] = 8192
            if record["kind"] == "worker":
                for name in group["layer_names"]:
                    first, second = cache["layer_tensors"][name]
                    first["shape"][2] = 124
                    first["stride_bytes"][1] = 248
                    second["storage_offset_bytes"] += 192


@pytest.mark.parametrize(
    "kind,padded,complete",
    [
        ("scheduler", "derived", True),
        ("scheduler", 8192, True),
        ("worker", 8192, True),
        ("scheduler", "absent", False),
        ("worker", "absent", False),
        ("scheduler", 8000, False),
    ],
)
def test_v033_unpadded_mamba_group_page_is_its_state_tensors(tmp_path, kind, padded, complete):
    # vLLM pads no Mamba page that equals the attention page (vLLM 0.33.0 platforms/interface.py:1121-1122), and then
    # page_size_padded is None. The derived raw block writes None for these groups.
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")
    _mutate(path, _unpad_mamba_groups)

    def edit(record):
        if (record["kind"], record["phase"], record["dp_rank"]) != (kind, "decode", 1):
            return
        raw = record["raw_cache_config"]["groups"][1]
        assert raw["page_size_padded"] is None
        raw.pop("page_size_padded") if padded == "absent" else raw.update(page_size_padded=padded)

    if padded != "derived":
        _mutate(path, edit, derive=False)
    result = validate_observations(path, launches)["tp2"]
    if complete:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
    else:
        assert result["diagnostics"] == ["tp2: Mamba group page contradicts its padded page: ['mamba.0', 'mamba.2']"]


def test_v033_mamba_layers_of_one_group_must_have_one_page(tmp_path):
    # Group 1 of block_outer_short is a uniform group of mamba.0 and mamba.2 with 5,120-byte pages.
    path, launches = observation_fixture(tmp_path, layout="block_outer_short")

    def edit(record):
        if record["kind"] == "worker":
            group = record["cache"]["groups"][1]
            group["layer_specs"]["mamba.2"]["page_size_bytes"] = 5000
            group["spec_page_size_bytes"] = 10_120

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["diagnostics"] == [
        "tp2: Mamba layers of one cache group disagree on their page: ['mamba.0', 'mamba.2']"
    ]


def test_v033_mamba_page_below_its_state_tensors_is_refused_by_the_view_checks(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="block_outer_short")

    def edit(record):
        if record["kind"] == "worker":
            group = record["cache"]["groups"][1]
            # 4,800 bytes are below the 4,896 bytes of the two state tensors.
            group["layer_specs"]["mamba.2"]["page_size_bytes"] = 4800
            group["spec_page_size_bytes"] = 9920

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["diagnostics"] == ["tp2: layer view lies outside the page of its layer: mamba.2"]


@pytest.mark.parametrize(
    "kinds,diagnostic",
    [
        # vLLM adds a KV-sharing layer to the group of its target in the worker only (v1/worker/utils.py:795-805).
        (("worker",), "worker and scheduler cache group geometry disagrees"),
        (("worker", "scheduler"), "runtime memory cache lacks complete layer spec evidence"),
    ],
)
def test_v033_import_refuses_a_layer_that_shares_the_cache_of_another(tmp_path, kinds, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")
    _mutate(
        path,
        lambda record: record["cache"]["groups"][0]["layer_names"].append("shared.0")
        if record["kind"] in kinds
        else None,
    )
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("incomplete", [f"tp2: {diagnostic}"])


@pytest.mark.parametrize(
    "layout,parameters",
    [
        # The scheduler record of glm_tp4 keeps the Mamba block size of configuration time.
        ("glm_tp4", {}),
        ("mamba_hybrid", {}),
        ("block_outer_short", {}),
        ("layer_outer_short", {}),
        ("kernel_view", {}),
        ("mamba_hybrid", {"decode_prefix_caching": False}),
        ("mamba_hybrid", {"checkpoint": (1, 16)}),
    ],
)
def test_v033_records_of_every_layout_pass_the_raw_cache_and_mamba_page_checks(tmp_path, layout, parameters):
    path, launches = observation_fixture(tmp_path, layout=layout, **parameters)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("complete", [])


@pytest.mark.parametrize(
    "unit,prefix_caching,diagnostic",
    [
        # With one cache group and prefix caching on, vLLM refuses to start unless the unit is None or the block size
        # (kv_cache_utils.py:840-858). The kernel_view layout has one group of 64-token blocks.
        (32, True, _BLOCK_SIZES),
        (None, True, None),
        (64, True, None),
        # Without prefix caching and without a KV connector, vLLM ignores the unit and starts.
        (32, False, None),
    ],
    ids=["other_unit", "no_unit", "block_size_unit", "other_unit_without_prefix_caching"],
)
def test_v033_single_group_prefix_match_unit_follows_vllm(tmp_path, unit, prefix_caching, diagnostic):
    path, launches = observation_fixture(tmp_path, layout="kernel_view", decode_prefix_caching=prefix_caching)
    # The decode phase of the fixture runs prefix caching only when asked, so it carries the unit.
    _mutate(
        path,
        lambda record: record["resolved_config"]["cache_config"].update(prefix_match_unit=unit)
        if record["phase"] == "decode"
        else None,
    )
    result = validate_observations(path, launches)["tp2"]
    if diagnostic is None:
        assert result["status"] == "complete", result["diagnostics"]
        return
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


@pytest.mark.parametrize(
    "layout,unit,diagnostic",
    [
        # 48 tokens divide none of the 64-token blocks of the groups in prefix caching (kv_cache_utils.py:892-898).
        ("mamba_hybrid", 48, _BLOCK_SIZES),
        # 2 tokens divide the 2,176-token attention and Mamba blocks. The Mamba blocks are larger than the hash block,
        # so the cache-hit alignment is the 2-token hash block, which is not a multiple of the 4 tokens per state of
        # the indexer spec that the scheduler keeps for the attention group (kv_cache_utils.py:899-917, :1110-1116).
        ("glm_tp4", 2, _BLOCK_SIZES),
        # 8 tokens divide the 2,176-token attention and Mamba blocks and are a multiple of the 4 tokens per state.
        ("glm_tp4", 8, None),
    ],
    ids=["divisibility", "state_alignment", "state_alignment_control"],
)
def test_v033_prefix_match_unit_must_fit_the_scheduler_cache_groups(tmp_path, layout, unit, diagnostic):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        if record["phase"] != "prefill":
            return
        # Every prefill process resolves the unit, and both copies of the hash block size of every prefill scheduler
        # take it (kv_cache_utils.py:890-891).
        record["resolved_config"]["cache_config"]["prefix_match_unit"] = unit
        if record["kind"] == "scheduler":
            record["cache"]["hash_block_size"] = record["cache"]["prefix_caching"]["hash_block_size"] = unit

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if diagnostic is None:
        assert result["status"] == "complete", result["diagnostics"]
        assert _evidence(result) == (True, "align", unit)
        return
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


@pytest.mark.parametrize(
    "specs,prefix_caching,unit,expected",
    [
        (["FullAttentionSpec", "FullAttentionSpec"], True, None, [32]),
        # A SlidingWindowMLASpec group takes part in prefix caching unless it replays a bounded window
        # (kv_cache_interface.py:1027-1029), which no record holds, so the hash block size is 32 or 64 tokens.
        (["SlidingWindowMLASpec", "FullAttentionSpec"], True, None, [32, 64]),
        # Each of two such groups may take part: 64 tokens with neither, 32 with the 96-token group alone, and 16 with
        # the 80-token group, alone or with the other.
        (["SlidingWindowMLASpec", "FullAttentionSpec", "SlidingWindowMLASpec"], True, None, [16, 32, 64]),
        # A CircularBufferSpec group takes no part (kv_cache_interface.py:998-1000). Without the 96-token group no group
        # takes part, and vLLM hashes in the GCD of every block, 32 tokens (kv_cache_utils.py:885-891). With that group
        # alone, it hashes in 96 tokens.
        (["SlidingWindowMLASpec", "CircularBufferSpec"], True, None, [32, 96]),
        # One cache group hashes in its own block size (kv_cache_utils.py:840-858). vLLM 0.33.0 does not start with
        # this shape: with prefix caching on, it refuses a prefix-match unit other than that block (:844-857).
        (["FullAttentionSpec"], True, 32, [96]),
        # Several groups hash in the scheduler block size, the LCM of their block sizes, without prefix caching or
        # with a Mamba group outside align mode, whatever the prefix-match unit (kv_cache_utils.py:860-883). A
        # vLLM 0.33.0 record does not hold the Mamba case: prefix caching turns mode none into align
        # (models/config.py:763-765).
        (["FullAttentionSpec", "FullAttentionSpec"], False, 32, [192]),
        (["FullAttentionSpec", "MambaSpec"], True, 32, [192]),
    ],
    ids=[
        "two_groups",
        "bounded_replay_unknown",
        "two_bounded_replay_unknown",
        "no_group_in_prefix_caching",
        "one_group",
        "prefix_caching_off",
        "mamba_none_mode",
    ],
)
def test_v033_scheduler_hash_block_size_follows_its_cache_groups(specs, prefix_caching, unit, expected):
    groups = [
        {"spec_type": _V033_SPEC + spec, "block_size_tokens": block}
        | ({"state": {"mamba_cache_mode": "none"}} if spec == "MambaSpec" else {})
        for spec, block in zip(specs, (96, 64, 80), strict=False)
    ]
    record = {
        "cache": {"groups": groups},
        "resolved_config": {"cache_config": {"enable_prefix_caching": prefix_caching, "prefix_match_unit": unit}},
    }
    assert runtime_observations._scheduler_hash_block_sizes(record) == expected


_SLIDING_AND_FULL = [("SlidingWindowMLASpec", 96, 1), ("FullAttentionSpec", 64, 1)]
_SLIDING_WITH_MAMBA = [("FullAttentionSpec", 64, 1), ("MambaSpec", 64, -1), ("SlidingWindowMLASpec", 96, 3)]


@pytest.mark.parametrize(
    "specs,unit,hash_block,refused",
    [
        # vLLM hashes these groups in 32 tokens when the 96-token SlidingWindowMLASpec group takes part in prefix
        # caching, and in 64 tokens when it replays a bounded window (kv_cache_utils.py:885-891,
        # kv_cache_interface.py:1027-1029). No hash block size of 7 tokens can follow.
        (_SLIDING_AND_FULL, None, 7, True),
        (_SLIDING_AND_FULL, None, 32, False),
        (_SLIDING_AND_FULL, None, 64, False),
        # 32 tokens need the 96-token group in prefix caching. The 64-token Mamba block is then larger than the hash
        # block, so the cache-hit alignment is 32 tokens, which is not a multiple of that group's 3 tokens per state
        # (kv_cache_utils.py:899-917). Without that group, vLLM hashes in 64 tokens.
        (_SLIDING_WITH_MAMBA, None, 32, True),
        (_SLIDING_WITH_MAMBA, None, 64, False),
        # With a 32-token unit, the 96-token group meets the divisibility rule, but its 5 tokens per state do not divide
        # the 96-token scheduler block. When it takes no part, no group does, and the unit must divide every block,
        # also the 4-token tail block (kv_cache_utils.py:885-898). So each rule holds only under the other choice.
        ([("SlidingWindowMLASpec", 96, 5), ("CircularBufferSpec", 4, 1)], 32, 32, True),
        # With 3 tokens per state, both rules hold when the 96-token group takes part.
        ([("SlidingWindowMLASpec", 96, 3), ("CircularBufferSpec", 4, 1)], 32, 32, False),
        # Without a unit, no group takes part when the 96-token group replays a bounded window, and vLLM hashes in the
        # GCD of every block, 4 tokens (kv_cache_utils.py:885-891). With that group alone, it hashes in 96 tokens, and
        # the 96-token scheduler block is a multiple of the group's 3 tokens per state (kv_cache_utils.py:899-917).
        ([("SlidingWindowMLASpec", 96, 3), ("CircularBufferSpec", 4, 1)], None, 4, False),
        ([("SlidingWindowMLASpec", 96, 3), ("CircularBufferSpec", 4, 1)], None, 96, False),
        # The 192-token scheduler block is not a multiple of the 5 tokens per state, so vLLM starts only when the
        # 96-token group takes no part. Then no group does, and the 32-token unit divides every block
        # (kv_cache_utils.py:885-917).
        ([("SlidingWindowMLASpec", 96, 5), ("CircularBufferSpec", 64, 1)], 32, 32, False),
    ],
    ids=[
        "7",
        "32",
        "64",
        "alignment_only_without_the_hash",
        "alignment_control",
        "unit_rules_under_different_choices",
        "unit_rules_under_one_choice",
        "every_block_without_a_unit",
        "sliding_group_alone_without_a_unit",
        "every_block_with_a_unit",
    ],
)
def test_v033_scheduler_hash_block_size_must_be_one_that_vllm_can_derive(specs, unit, hash_block, refused):
    # One worker and one scheduler of a prefix-caching phase, with one layer for each (class, block, tokens per state)
    # and the LCM of the blocks as the scheduler block.
    groups = [
        {
            "layer_names": [f"layer.{index}"],
            "spec_type": _V033_SPEC + spec,
            "block_size_tokens": block,
            "layer_specs": {
                f"layer.{index}": {"spec_type": _V033_SPEC + spec, "page_size_bytes": 4096, "tokens_per_state": tokens}
            },
        }
        | ({"kind": "state", "state": {"mamba_cache_mode": "align"}} if spec == "MambaSpec" else {})
        for index, (spec, block, tokens) in enumerate(specs)
    ]
    mamba = [block for spec, block, _ in specs if spec == "MambaSpec"]
    settings = {"enable_prefix_caching": True, "mamba_cache_mode": "align" if mamba else "none"}
    resolved = {
        "cache_config": {**settings, "prefix_match_unit": unit, "mamba_block_size": mamba[0] if mamba else None}
    }
    sizes = {"block_size": math.lcm(*(block for _, block, _ in specs)), "hash_block_size": hash_block}
    workers = {
        (0, 0): {
            "cache": {"tensor_allocations": [{"layer_stride": 4096}], "groups": groups, "prefix_caching": settings},
            "resolved_config": resolved,
        }
    }
    schedulers = {
        0: {
            "cache": {
                "groups": groups,
                "mamba_cache_mode": settings["mamba_cache_mode"],
                "prefix_caching": {**settings, **sizes},
                **sizes,
            },
            "resolved_config": resolved,
        }
    }
    if refused:
        with pytest.raises(ValueError, match=f"^{_BLOCK_SIZES}$"):
            runtime_observations._phase_prefix_caching("prefill", workers, schedulers)
        return
    assert runtime_observations._phase_prefix_caching("prefill", workers, schedulers) == {
        **settings,
        "hash_block_size_tokens": hash_block,
    }


@pytest.mark.parametrize(
    "specs,unit,expected",
    [
        # A SlidingWindowMLASpec group takes part in prefix caching unless it replays a bounded window
        # (kv_cache_interface.py:1027-1029), which no record holds. A 64-token unit divides the 64-token
        # full-attention block, so vLLM starts unless the 96-token group takes part (kv_cache_utils.py:885-898).
        ([("SlidingWindowMLASpec", 96, 1), ("FullAttentionSpec", 64, 1)], 64, True),
        # A 48-token unit does not divide the 64-token block, whichever groups take part.
        ([("SlidingWindowMLASpec", 96, 1), ("FullAttentionSpec", 64, 1)], 48, False),
        # Without the 96-token group no group takes part, and the unit must divide every block, so a 64-token unit
        # fails either way.
        ([("SlidingWindowMLASpec", 96, 1), ("CircularBufferSpec", 4, 1)], 64, False),
        # 3 tokens per state do not divide the 64-token scheduler block (kv_cache_utils.py:899-917). vLLM starts unless
        # the SlidingWindowMLASpec group that holds them takes part.
        ([("SlidingWindowMLASpec", 64, 3), ("FullAttentionSpec", 64, 1)], None, True),
        # The full-attention group that holds them always takes part.
        ([("FullAttentionSpec", 64, 3), ("SlidingWindowMLASpec", 64, 1)], None, False),
    ],
    ids=[
        "bounded_replay_unit",
        "unit_fails_either_way",
        "unit_without_other_groups",
        "bounded_replay_alignment",
        "alignment_fails_either_way",
    ],
)
def test_v033_scheduler_hash_block_size_fits_its_cache_groups(specs, unit, expected):
    groups = [
        {
            "spec_type": _V033_SPEC + spec,
            "block_size_tokens": block,
            "layer_specs": {f"layer.{index}": {"spec_type": _V033_SPEC + spec, "tokens_per_state": tokens}},
        }
        for index, (spec, block, tokens) in enumerate(specs)
    ]
    blocks = [block for _, block, _ in specs]
    record = {
        "cache": {"groups": groups, "block_size": math.lcm(*blocks), "hash_block_size": unit or math.gcd(*blocks)},
        "resolved_config": {"cache_config": {"enable_prefix_caching": True, "prefix_match_unit": unit}},
    }
    assert runtime_observations._scheduler_hash_block_size_fits(record) is expected


@pytest.mark.parametrize(
    "windows,sizes,fits_with_a_unit",
    [
        # Two replay windows: the two groups cannot both stay out. 64 tokens, which needs that, is no hash block size.
        ((64, 128), [16, 32], False),
        # One window, and records without the field: both window groups may stay out, so 64 tokens is a size.
        ((64, 64), [16, 32, 64], True),
        ((None, None), [16, 32, 64], True),
        # A group without a positive integer window may stay out with any window.
        ((None, 64), [16, 32, 64], True),
        (("64", 64), [16, 32, 64], True),
        ((True, 64), [16, 32, 64], True),
        ((-64, 64), [16, 32, 64], True),
        ((0, 64), [16, 32, 64], True),
    ],
)
def test_v033_replay_windows_of_sliding_mla_groups_must_agree(windows, sizes, fits_with_a_unit):
    def record(unit):
        groups = [
            {
                "spec_type": _V033_SPEC + spec,
                "block_size_tokens": block,
                "layer_specs": {"layer": {"tokens_per_state": 1}},
            }
            | ({} if window is None else {"sliding_window": window})
            for spec, block, window in (
                ("SlidingWindowMLASpec", 96, windows[0]),
                ("FullAttentionSpec", 64, None),
                ("SlidingWindowMLASpec", 80, windows[1]),
            )
        ]
        return {
            "cache": {"groups": groups, "block_size": 960, "hash_block_size": 64},
            "resolved_config": {"cache_config": {"enable_prefix_caching": True, "prefix_match_unit": unit}},
        }

    assert runtime_observations._scheduler_hash_block_sizes(record(None)) == sizes
    # With a unit of 64 tokens, only the fit test can refuse: neither window group has a block that 64 divides, so
    # both must stay out.
    assert runtime_observations._scheduler_hash_block_sizes(record(64)) == [64]
    assert runtime_observations._scheduler_hash_block_size_fits(record(64)) is fits_with_a_unit


@pytest.mark.parametrize(
    "specs,unit,hash_block,sizes,fits",
    [
        # Each window gives a hash block size that the other does not: 96 tokens when the 64-token group stays out,
        # 64 tokens when the 96-token group does, and 32 tokens when both take part. Both cannot stay out, so 192
        # tokens is none.
        (
            [("FullAttentionSpec", 192, None), ("SlidingWindowMLASpec", 64, 1), ("SlidingWindowMLASpec", 96, 2)],
            None,
            32,
            [32, 64, 96],
            True,
        ),
        (
            [("FullAttentionSpec", 192, None), ("SlidingWindowMLASpec", 64, 1), ("SlidingWindowMLASpec", 96, 2)],
            None,
            192,
            [32, 64, 96],
            False,
        ),
        # A 64-token unit fits when the 96-token group stays out and the 128-token group takes part.
        (
            [("FullAttentionSpec", 64, None), ("SlidingWindowMLASpec", 96, 1), ("SlidingWindowMLASpec", 128, 2)],
            64,
            64,
            [32, 64],
            True,
        ),
        # The same unit fits only with the larger window out: the 96-token group of window 2 stays out, and the
        # 128-token group of window 1 takes part.
        (
            [("FullAttentionSpec", 64, None), ("SlidingWindowMLASpec", 96, 2), ("SlidingWindowMLASpec", 128, 1)],
            64,
            64,
            [32, 64],
            True,
        ),
        # The group without a window may stay out or take part with the group of window 64. When it takes part, vLLM
        # hashes in 32 tokens.
        (
            [("FullAttentionSpec", 64, None), ("SlidingWindowMLASpec", 96, None), ("SlidingWindowMLASpec", 128, 64)],
            None,
            32,
            [32, 64],
            True,
        ),
    ],
    ids=[
        "two_windows_gcd",
        "two_windows_both_out",
        "two_windows_unit",
        "two_windows_unit_larger_window_out",
        "group_without_a_window",
    ],
)
def test_v033_groups_of_one_replay_window_stay_out(specs, unit, hash_block, sizes, fits):
    groups = [
        {"spec_type": _V033_SPEC + spec, "block_size_tokens": block, "layer_specs": {"layer": {"tokens_per_state": 1}}}
        | ({} if window is None else {"sliding_window": window})
        for spec, block, window in specs
    ]
    cache = {"groups": groups, "block_size": math.lcm(*(block for _, block, _ in specs)), "hash_block_size": hash_block}
    settings = {"enable_prefix_caching": True}
    assert (
        runtime_observations._scheduler_hash_block_sizes(
            {"cache": cache, "resolved_config": {"cache_config": {**settings, "prefix_match_unit": None}}}
        )
        == sizes
    )
    assert (
        runtime_observations._scheduler_hash_block_size_fits(
            {"cache": cache, "resolved_config": {"cache_config": {**settings, "prefix_match_unit": unit}}}
        )
        is fits
    )


def _sliding_mla_groups(record, windows, hash_block):
    # The two Mamba groups of mamba_hybrid as SlidingWindowMLASpec groups of 96 and 80 tokens, beside the attention
    # group of 64 tokens. Each layer keeps its place in the tensor: 10 blocks of one 8,192-byte page.
    cache, mla = record["cache"], _V033_SPEC + "SlidingWindowMLASpec"
    for index, (block, window) in enumerate(zip((96, 80), windows, strict=True), start=1):
        group = cache["groups"][index]
        names = group["layer_names"]
        spec = {
            "spec_type": mla,
            "page_size_bytes": 8192,
            "dtype": "torch.bfloat16",
            "tokens_per_state": 1,
            "cache_role": None,
        }
        group.update(spec_type=mla, block_size_tokens=block, dtype="torch.bfloat16", sliding_window=window)
        group["layer_specs"] = {name: dict(spec) for name in names}
        group.pop("state", None)
        if record["kind"] == "worker":
            group.update(kind="attention", layer_classes=dict.fromkeys(names, "example.SlidingCache"))
            for position, name in enumerate(names):
                cache["layer_tensors"][name] = [
                    {
                        "storage_id": "s0",
                        "storage_offset_bytes": position * 81_920,
                        "shape": [10, 2, 64, 32],
                        "stride_bytes": [8192, 4096, 64, 2],
                        "element_size_bytes": 2,
                        "block_axis": 0,
                        "kernel_block_size_tokens": block,
                        "kernel_block_stride": 0,
                    }
                ]
    if record["kind"] == "worker":
        cache["model_runner"]["kernel_block_sizes"] = [16, 96, 80]
        cache["prefix_caching"]["mamba_cache_mode"] = "none"
    else:
        # The scheduler block is the LCM of 64, 96 and 80 tokens.
        cache.update(block_size=960, hash_block_size=hash_block, mamba_cache_mode="none")
        cache["prefix_caching"].update(block_size=960, hash_block_size=hash_block, mamba_cache_mode="none")
    record["resolved_config"]["cache_config"]["mamba_cache_mode"] = "none"


@pytest.mark.parametrize(
    "windows,hash_block,diagnostic",
    [
        # One window: both window groups stay out, and vLLM hashes in the 64 tokens of the attention group.
        ((64, 64), 64, None),
        # Two windows: the 80-token group stays out, and vLLM hashes in gcd(64, 96) = 32 tokens.
        ((64, 128), 32, None),
        # Two windows: 64 tokens needs both groups out.
        ((64, 128), 64, _BLOCK_SIZES),
    ],
    ids=["one_window_both_out", "two_windows_one_out", "two_windows_both_out"],
)
def test_v033_import_lets_window_groups_stay_out_only_when_their_windows_are_one(
    tmp_path, windows, hash_block, diagnostic
):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")
    _mutate(path, lambda record: _sliding_mla_groups(record, windows, hash_block))
    result = validate_observations(path, launches)["tp2"]
    if diagnostic is None:
        assert (result["status"], result["diagnostics"]) == ("complete", [])
        return
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


@pytest.mark.parametrize("spec", ["MLAAttentionSpec", "MambaSpec"])
def test_legacy_records_refuse_classes_outside_the_legacy_allow_list(tmp_path, spec):
    path, launches = observation_fixture(tmp_path)

    def edit(record):
        group = record["cache"]["groups"][0]
        group["spec_type"] = f"vllm.v1.kv_cache_interface.{spec}"
        if spec == "MambaSpec":
            group["state"] = {"blocks_per_request": 1}
            if record["kind"] == "worker":
                group["kind"] = "state"

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: unsupported runtime cache spec: 'vllm.v1.kv_cache_interface.{spec}'"]


def _restride(cache, layers, field, value):
    """Change an allocation's layer or block stride and move its layer views to match."""
    allocation = next(item for item in cache["tensor_allocations"] if item["layers"] == layers)
    shift = value - allocation[field]
    allocation[field] = value
    for position, name in enumerate(layers):
        for view in cache["layer_tensors"][name]:
            if field == "layer_stride":
                view["storage_offset_bytes"] += position * shift
            else:
                view["stride_bytes"][0] = value


@pytest.mark.parametrize(
    "case,layout,diagnostic",
    [
        ("block_stride", "layer_outer_short", "aliased cache allocations must share one block stride"),
        ("views_overlap", "mamba_hybrid", "views of one layer overlap inside the block: mamba.0"),
        ("views_missing", "mamba_hybrid", "physical layer views are missing: attn.0"),
        ("two_storages", "mamba_hybrid", "layer-strided cache allocations require one backing storage"),
        (
            "kind_contradicts",
            "mamba_hybrid",
            "runtime cache group kind contradicts its spec classes: "
            "'attention' ['vllm.v1.kv_cache_interface.MambaSpec']",
        ),
        ("layer_specs", "mamba_hybrid", "runtime memory cache lacks complete layer spec evidence"),
        ("state_window", "mamba_hybrid", "state cache groups cannot have a sliding_window"),
        # Only the pairing of a tensor with itself sees two of its own layers overlap.
        ("self_pair", "block_outer_short", "cache pages of one block overlap for layers of one group: attn.0, attn.1"),
    ],
)
def test_v033_importer_diagnostics_are_reachable(tmp_path, case, layout, diagnostic):
    path, launches = observation_fixture(tmp_path, layout=layout)

    def edit(record):
        cache, worker = record["cache"], record["kind"] == "worker"
        if case == "block_stride" and worker:
            _restride(cache, ["mamba.1"], "block_stride", 16_384)
        elif case == "views_overlap" and worker:
            cache["layer_tensors"]["mamba.0"][1]["storage_offset_bytes"] = 400
        elif case == "views_missing" and worker:
            cache["layer_tensors"]["attn.0"] = []
        elif case == "two_storages" and worker:
            cache["storages"].append(
                {"storage_id": "s1", "device": "cuda:0", "pointer": 999_999, "size_bytes": 163_840}
            )
            cache["allocated_cache_bytes"] += 163_840
            cache["available_cache_bytes"] += 163_840
        elif case == "kind_contradicts" and worker:
            cache["groups"][1]["kind"] = "attention"
        elif case == "layer_specs":
            cache["groups"][1].pop("layer_specs")
        elif case == "state_window":
            cache["groups"][1]["sliding_window"] = 4
        elif case == "self_pair" and worker:
            _restride(cache, ["attn.0", "attn.1"], "layer_stride", 2048)

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [f"tp2: {diagnostic}"]


@pytest.mark.parametrize("change", ["missing_view", "shape", "element_size", "real_page"])
def test_v033_mamba_layer_views_must_match_the_recorded_state_tensors(tmp_path, change):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        if change == "real_page":
            # Every record of the group keeps one state, now with a real page that the views do not fill.
            record["cache"]["groups"][1]["state"]["real_page_size_bytes"] = 8064
            return
        if (record["phase"], record["kind"], record["dp_rank"], record["tp_rank"]) != ("prefill", "worker", 0, 0):
            return
        # A bfloat16 [10, 4, 100] convolution view and a float32 [10, 2, 30, 30] SSM view cut the recorded
        # states [4, 100] and [2, 30, 30] from the 8,192-byte page of mamba.0 (mamba/abstract.py:28-42).
        views = record["cache"]["layer_tensors"]["mamba.0"]
        if change == "missing_view":
            # The convolution view alone is nonempty, fits the page and aliases nothing.
            views.pop(1)
        elif change == "shape":
            views[1]["shape"][1] = 1
        else:
            views[1]["element_size_bytes"] = 2

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == ["tp2: layer views do not match the recorded state tensors: mamba.0"]


@pytest.mark.parametrize("first_state_elements,valid", [(398, True), (399, False)])
def test_v033_mamba_float32_state_starts_at_a_whole_element(tmp_path, first_state_elements, valid):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")
    first_state_bytes = 2 * first_state_elements

    def edit(record):
        cache = record["cache"]
        group = cache["groups"][1]
        state = group["state"]
        state["shapes"][0] = [1, first_state_elements]
        state["real_page_size_bytes"] += first_state_bytes - 800
        if record["kind"] == "worker":
            for name in group["layer_names"]:
                first, second = cache["layer_tensors"][name]
                first["shape"][1:] = state["shapes"][0]
                first["stride_bytes"][1] = first_state_bytes
                second["storage_offset_bytes"] = first["storage_offset_bytes"] + first_state_bytes

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"] == "complete") == valid, result["diagnostics"]
    if not valid:
        assert "tensor storage byte offset" in str(result["diagnostics"])


def test_v033_state_group_layer_specs_stay_compared_across_phases(tmp_path):
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid", decode_prefix_caching=False)

    def edit(record):
        # A layer spec field that followed the Mamba block size would differ between the phases.
        for group in record["cache"]["groups"]:
            if "mamba_cache_mode" in group.get("state", {}):
                for spec in group["layer_specs"].values():
                    spec["tokens_per_state"] = group["block_size_tokens"]

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == ["tp2: runtime observation cache geometry across phases/ranks mismatch"]


@pytest.mark.parametrize("packed", [False, True])
def test_legacy_bundle_imports_are_unchanged_by_the_state_mapping(tmp_path, packed):
    path, launch = observation_fixture(tmp_path, packed=packed)
    result = validate_observations(path, launch)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    resources = result["resources"]
    assert resources["cache_groups"] == [
        {
            "name": f"runtime_group_{index}",
            "kind": "attention",
            "num_layers": 2 if packed and index == 0 else 1,
            "block_size_tokens": 16,
            "page_size_bytes": 128,
            "sliding_window": None,
        }
        for index in range(2)
    ]
    assert resources["runtime_memory"]["kv_cache_bytes"] == 83 * 128
    assert not {"enable_prefix_caching", "mamba_cache_mode", "hash_block_size_tokens"} & set(
        resources["runtime_memory"]
    )
    provenance = result["provenance"]
    assert len(provenance["rank_capacities"]) == 8
    assert len(provenance["artifacts"]) == 12
    # The provenance keeps the keys of imports before hybrid cache support, because finalized campaigns compare the
    # runtime memory provenance byte for byte.
    assert not {"prefix_caching", "phase_geometry_differences"} & set(provenance)
    assert (
        set(provenance)
        == set(json.loads(resources["runtime_memory"]["provenance"]))
        == {
            "source",
            "observation_schema",
            "configuration",
            "attempt_id",
            "bundle_sha256",
            "runtime",
            "launch",
            "runtime_settings",
            "rank_capacities",
            "launch_artifacts",
            "artifacts",
            "runtime_artifacts",
            "instrumentation",
            "scope",
            "observations_index",
        }
    )
    # Only enable_prefix_caching leaves the legacy settings, as before.
    assert set(provenance["runtime_settings"]["cache_config"]) == {
        "cache_dtype",
        "gpu_memory_utilization",
        "kv_cache_memory_bytes",
    }


@pytest.mark.parametrize("version", ["0.27.0", "0.28.0"])
@pytest.mark.parametrize(
    "field,value",
    [("block_size", 16), ("mamba_cache_mode", "none"), ("mamba_block_size", 16), ("prefix_match_unit", 16)],
)
def test_legacy_imports_keep_extra_cache_settings_in_the_runtime_settings(tmp_path, version, field, value):
    path, launches = observation_fixture(tmp_path, version=version)
    # A campaign-local adapter can record more cache settings than the bundled adapters. Finalized campaigns compare
    # the runtime settings of the provenance byte for byte, so only a vLLM 0.33.0 record drops these settings.
    _mutate(path, lambda record: record["resolved_config"]["cache_config"].update({field: value}))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    expected = {"cache_dtype": "bfloat16", "gpu_memory_utilization": 0.9, "kv_cache_memory_bytes": None, field: value}
    assert result["provenance"]["runtime_settings"]["cache_config"] == expected
    recorded = json.loads(result["resources"]["runtime_memory"]["provenance"])
    assert recorded["runtime_settings"]["cache_config"] == expected


@pytest.mark.parametrize(
    "field,values",
    [
        ("block_size", (16, 32)),
        ("mamba_cache_mode", ("none", "align")),
        ("mamba_block_size", (16, 64)),
        ("prefix_match_unit", (16, 32)),
    ],
)
def test_legacy_imports_compare_extra_cache_settings_across_phases(tmp_path, field, values):
    path, launches = observation_fixture(tmp_path)
    # The extra settings stay in the compared runtime settings, so phases that disagree on them are refused.
    for phase, value in zip(("prefill", "decode"), values, strict=True):
        _mutate(
            path,
            lambda record, phase=phase, value=value: (
                record["resolved_config"]["cache_config"].update({field: value}) if record["phase"] == phase else None
            ),
        )
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == [
        "tp2: runtime observation effective runtime/graph settings across phases/ranks mismatch"
    ]


@pytest.mark.parametrize("version", ["0.27.0", "0.28.0"])
@pytest.mark.parametrize("evidence", ["complete", "workers_only", "decode_only", "malformed"])
def test_legacy_imports_do_not_read_a_prefix_caching_key_of_an_adapter(tmp_path, version, evidence):
    path, launches = observation_fixture(tmp_path, version=version)

    def edit(record):
        worker = record["kind"] == "worker"
        value = {"enable_prefix_caching": True, "mamba_cache_mode": "none"}
        if not worker:
            value.update(block_size=16, hash_block_size=16)
        if (evidence == "workers_only" and not worker) or (evidence == "decode_only" and record["phase"] != "decode"):
            return
        record["cache"]["prefix_caching"] = "yes" if evidence == "malformed" else value

    # Only a vLLM 0.33.0 record holds this evidence. A campaign-local adapter can add a key of that name to its
    # records, which import as they did before: finalized campaigns compare the provenance byte for byte.
    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert not {"prefix_caching", "phase_geometry_differences"} & set(result["provenance"])
    assert set(result["resources"]["runtime_memory"]) == {
        "kv_cache_bytes",
        "gpu_memory_utilization",
        "max_model_len",
        "provenance",
    }


def _make_layer_strided(record):
    """Rewrite a vLLM 0.28.0 attention record as the vLLM 0.33.0 observer records it.

    The worker allocation places its layers with a layer stride, the views of a layer form a list, and the
    kernel blocks of the runner are recorded. A scheduler reserves only the null block. Every process records the
    prefix-caching evidence of its resolved cache config, and the scheduler adds its block sizes and its startup
    concurrency.
    """
    cache, resolved = record["cache"], record["resolved_config"]["cache_config"]
    resolved["mamba_cache_mode"] = "none"
    evidence = {"enable_prefix_caching": True, "mamba_cache_mode": "none"}
    if record["kind"] == "worker":
        # The fixture holds 16-token blocks and views that stride 128 bytes per block. Its two layers belong to two
        # groups, so they can overlay each other.
        (allocation,) = cache["tensor_allocations"]
        allocation.update(layers=allocation.pop("shared_by"), layer_stride=0, block_stride=128)
        cache["layer_tensors"] = {
            name: [{**view, "kernel_block_stride": 0}] for name, view in cache["layer_tensors"].items()
        }
        cache["model_runner"] = {
            "class": "vllm.v1.worker.gpu_model_runner.GPUModelRunner",
            "kernel_block_sizes": [16] * len(cache["groups"]),
        }
        cache["available_cache_bytes"] = cache["allocated_cache_bytes"] + 100
    else:
        sizes = {"block_size": 16, "hash_block_size": 16}
        cache.update(
            reserved_blocks=1,
            initial_free_blocks=cache["num_blocks"] - 1,
            permanent_reserved_block_ids=[0],
            mamba_cache_mode="none",
            # For one request at 4,096 tokens, vLLM counts 256 blocks of each of the two 16-token groups.
            kv_cache_max_concurrency=cache["num_blocks"] / 512,
            kv_cache_size_tokens=int(cache["num_blocks"] / 512 * 4096),
            **sizes,
        )
        evidence.update(sizes)
    cache["prefix_caching"] = evidence


@pytest.mark.parametrize(
    "hybrid,complete",
    [(("prefill",), False), (("decode",), False), (("prefill", "decode"), True)],
    ids=["prefill_strided", "decode_strided", "both_strided_control"],
)
def test_v033_role_phases_cannot_mix_hybrid_and_plain_records(tmp_path, hybrid, complete):
    # Hybrid evidence imports only from vLLM 0.33.0 records, so the attention fixture pins that version.
    path, launches = observation_fixture(tmp_path, version="0.33.0")

    def edit(record):
        # Only a hybrid phase holds the layer specs of its groups; the other phase keeps its older record.
        if record["phase"] not in hybrid:
            return
        for group in record["cache"]["groups"]:
            group["layer_specs"] = {
                name: {
                    "spec_type": group["spec_type"],
                    "page_size_bytes": group["spec_page_size_bytes"],
                    "dtype": group["dtype"],
                    "tokens_per_state": 1,
                    "cache_role": None,
                }
                for name in group["layer_names"]
            }
        _make_layer_strided(record)

    # The layer specs are part of the cache geometry, so phases that differ in hybrid evidence are refused. The role
    # with both phases layer-strided shows that the edits build a valid layer-strided phase.
    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    if complete:
        assert result["status"] == "complete", result["diagnostics"]
        evidence = {"enable_prefix_caching": True, "mamba_cache_mode": "none", "hash_block_size_tokens": 16}
        assert result["provenance"]["prefix_caching"] == {"prefill": evidence, "decode": evidence}
        return
    assert result["status"] == "incomplete"
    assert result["diagnostics"] == ["tp2: runtime observation cache geometry across phases/ranks mismatch"]


@pytest.mark.parametrize(
    "layout,field,value,complete",
    [
        ("mamba_hybrid", "block_size", 16, True),
        ("mamba_hybrid", "mamba_ssm_cache_dtype", "float32", False),
        ("attention", "enable_prefix_caching", False, False),
    ],
)
def test_v033_worker_block_size_is_not_compared_with_the_scheduler(tmp_path, layout, field, value, complete):
    path, launches = observation_fixture(tmp_path, layout=layout)
    # vLLM 0.33.0 resolves block_size in the engine-core process only (engine/core.py:337-351).
    _mutate(
        path,
        lambda record: record["resolved_config"]["cache_config"].update({field: value})
        if record["kind"] == "worker"
        else None,
    )
    result = validate_observations(path, launches)["tp2"]
    if complete:
        assert result["status"] == "complete", result["diagnostics"]
        return
    assert result["status"] == "incomplete"
    assert "configurations differ between scheduler and worker" in " ".join(result["diagnostics"])


FIXTURES = Path(__file__).with_name("fixtures")
# The live record of GLM-5.3-Flash at TP 4 on GB300 with vLLM 0.33.0: 5 state groups, of which the 4 KDA groups hold
# one prefill checkpoint block each, as vLLM gives with the FlashKDA prefill backend
# (models/glm5next/common/kda.py:168-176, mamba/kda_checkpoint.py:9-10).
LIVE_STATE_GROUPS = 5
LIVE_KDA_GROUPS = {"runtime_group_0", "runtime_group_1", "runtime_group_2", "runtime_group_3"}
# The probe staged the checkpoint's config.json, which is byte-identical to the bundled GLM-5.3-Flash config. The
# fixture leaves it out, and the campaign copy takes the bundled file.
LIVE_MODEL_CONFIG = _MODEL_CONFIGS / "zai-org--GLM-5.3-Flash_config.json"


def _campaign_from_fixture(root, fixture):
    """A copy of a live probe record: its observation index, its one configuration, launch and active attempt.

    The copy stages the bundled model configuration where the record lists the staged model-config.json.
    """
    shutil.copytree(fixture, root / fixture.name)
    path = root / fixture.name / "observations.json"
    ((label, saved),) = json.loads(path.read_text())["configurations"].items()
    for reference in saved["attempts"][0]["phases"]["prefill"]["artifacts"]:
        if Path(reference["path"]).name == "model-config.json":
            shutil.copyfile(LIVE_MODEL_CONFIG, path.parent / reference["path"])
    return path, label, saved["launch"], saved["active_attempt_id"]


def _import(campaign):
    """Import the one phase that the live record holds."""
    path, label, launch, attempt_id = campaign
    return runtime_observations.validate_observation_phase(path, label, launch, phase="prefill", attempt_id=attempt_id)


@pytest.mark.parametrize(
    "field", ["raw_cache_config", "tensor_allocations", "size", "offset", "layer_stride", "block_stride"]
)
def test_live_v033_observer_requires_its_complete_raw_allocation_plan(tmp_path, field):
    from aisim import _runtime

    campaign = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    path, label, _, _ = campaign
    index = json.loads(path.read_text())
    artifacts = index["configurations"][label]["attempts"][0]["phases"]["prefill"]["artifacts"]
    reference = next(a for a in artifacts if Path(a["path"]).name == "runtime-observation-worker-dp0-tp0-pp0.json")
    source = path.parent / reference["path"]
    worker = json.loads(source.read_text())
    if field == "raw_cache_config":
        del worker[field]
    elif field == "tensor_allocations":
        del worker["raw_cache_config"][field]
    else:
        del worker["raw_cache_config"]["tensor_allocations"][0][field]
    source.write_text(json.dumps(worker))
    reference["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    path.write_text(json.dumps(index))
    detail = "missing" if field == "raw_cache_config" else "tensor_allocations"
    with pytest.raises(ValueError, match=f"prefill worker of DP rank 0 and TP rank 0: {_RAW}{detail}"):
        _import(campaign)
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.nixl_worker_observations(json.dumps([worker]), None)


@pytest.mark.parametrize("stock", [True, False], ids=["stock", "custom"])
def test_v033_mamba_view_gap_in_indexed_raw_and_compact_observations(tmp_path, stock):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    if stock:
        campaign = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    else:
        path, launches = observation_fixture(tmp_path, layout="mamba_hybrid")
        attempt = json.loads(path.read_text())["configurations"]["tp2"]["active_attempt_id"]
        campaign = (path, "tp2", launches["tp2"], attempt)

    path, label, _, _ = campaign
    result = _import(campaign)
    resources, provenance = result["resources"], result["provenance"]

    def select(payload):
        _runtime.GroupedPdObservation(
            "prefill",
            (payload["runtime_memory"]["provenance"], None, "auto"),
            groups=json.dumps(payload["cache_groups"]),
        )

    select(resources)
    select(_merge_resources([resources], {}, source_references=True))
    artifact = next(item for item in provenance["artifacts"] if item["evidence"]["kind"] == "worker")
    worker = artifact["evidence"]
    group = next(g for g in worker["cache"]["groups"] if len((g.get("state") or {}).get("shapes", [])) == 2)
    name = group["layer_names"][-1]
    first, second = worker["cache"]["layer_tensors"][name]
    first_bytes, second_bytes = (math.prod(v["shape"][1:]) * v["element_size_bytes"] for v in (first, second))
    assert second["storage_offset_bytes"] == first["storage_offset_bytes"] + first_bytes
    page = (group.get("layer_specs") or {}).get(name, {}).get("page_size_bytes", group["spec_page_size_bytes"])
    assert first_bytes + second_bytes + 4 <= page
    second["storage_offset_bytes"] += 4

    index = json.loads(path.read_text())
    refs = index["configurations"][label]["attempts"][0]["phases"]["prefill"]["artifacts"]
    ref = next(ref for ref in refs if ref["path"] == artifact["path"])
    source = path.parent / ref["path"]
    source.write_text(json.dumps(worker))
    ref["sha256"] = artifact["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    path.write_text(json.dumps(index))
    provenance["observations_index"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    resources["runtime_memory"]["provenance"] = json.dumps(provenance)

    with pytest.raises(ValueError, match="state tensors"):
        _import(campaign)
    if stock:
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            select(resources)
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _merge_resources([resources], {}, source_references=True)
    else:
        # A custom recorder may store disjoint states with its own padding.
        select(resources)
        select(_merge_resources([resources], {}, source_references=True))


def test_import_accepts_the_live_glm53flash_record_of_vllm_0330(tmp_path):
    campaign = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    result = _import(campaign)
    assert result["status"] == "complete"
    resources = result["resources"]
    kinds = [group["kind"] for group in resources["cache_groups"]]
    assert kinds.count("state") == LIVE_STATE_GROUPS
    assert all(
        group.get("prefill_checkpoint_blocks") == 1
        for group in resources["cache_groups"]
        if group["name"] in LIVE_KDA_GROUPS
    )
    # Every group page is one pool block, and the pool has 13,697 blocks, of which the null block is not usable.
    assert {group["page_size_bytes"] for group in resources["cache_groups"]} == {13_516_800}
    assert {capacity["num_blocks"] for capacity in result["provenance"]["rank_capacities"]} == {13_697}
    assert resources["runtime_memory"]["kv_cache_bytes"] == 13_696 * 13_516_800 == 185_126_092_800
    assert [
        group.get("prefill_checkpoint_alignment")
        for group in resources["cache_groups"]
        if group["name"] in LIVE_KDA_GROUPS
    ] == [16] * 4
    records = [artifact["evidence"] for artifact in result["provenance"]["artifacts"]]
    workers = [record for record in records if record["kind"] == "worker"]
    (scheduler,) = [record for record in records if record["kind"] == "scheduler"]
    assert len(workers) == 4
    for worker in workers:
        assert worker["raw_cache_config"]["kv_cache_layout"] == "BLHNC"
        assert worker["cache"]["model_runner"]["kernel_block_sizes"] == [2176, 2176, 2176, 2176, 2176, 4]
        # The indexer of the attention group reads its cache in kernel blocks of 128 tokens, 3,200 apart.
        (indexer,) = worker["cache"]["layer_tensors"]["language_model.model.layers.3.self_attn.indexer.k_cache"]
        assert (indexer["kernel_block_size_tokens"], indexer["kernel_block_stride"]) == (128, 3200)
        assert indexer["shape"] == [43_827_217, 32, 132]
    # vLLM counts 482 attention blocks, 1 tail block and 2 + 1 blocks of each of the 4 KDA groups for one request at
    # 1,048,576 tokens: 13,697 / 495 (kv_cache_utils.py:1076-1087, kv_cache_interface.py:1135-1141).
    assert scheduler["cache"]["kv_cache_max_concurrency"] == 27.67070707070707
    # The launch labels FMHA with fp8, the checkpoint-native mode that the staged configuration of this FP8 checkpoint
    # gives with an fp8 KV cache, and the import keeps that label.
    path, label, launch, _ = campaign
    assert hashlib.sha256(LIVE_MODEL_CONFIG.read_bytes()).hexdigest() == launch["model_config"]["sha256"]
    assert result["provenance"]["launch"]["precision"]["fmha_quant_mode"] == "fp8"
    assert result["provenance"]["launch"]["precision"]["kvcache_quant_mode"] == "fp8"
    references = json.loads(path.read_text())["configurations"][label]["attempts"][0]["phases"]["prefill"]["artifacts"]
    assert runtime_observations._staged_checkpoint(path.parent, references, launch, "fp8")[1] == "fp8"


def test_live_glm_record_passes_every_evidence_check(tmp_path, monkeypatch):
    from collector.fpm_forward import runtime_evidence

    calls = {}
    for name in (
        "_check_hf_overrides",
        "_check_size_tokens",
        "_check_worker_block_count",
        "_check_layer_specs",
        "_check_audited_sources",
        "_check_raw_cache_config",
        "_check_mamba_pages",
    ):
        original = getattr(runtime_evidence, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] = calls.get(_name, 0) + 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(runtime_evidence, name, counted)
    result = _import(_campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe"))
    assert result["status"] == "complete"
    # One scheduler and four workers of one DP rank: no check is skipped for the live record.
    assert calls == {
        "_check_hf_overrides": 4,
        "_check_size_tokens": 1,
        "_check_worker_block_count": 1,
        "_check_layer_specs": 5,
        "_check_audited_sources": 4,
        "_check_raw_cache_config": 5,
        "_check_mamba_pages": 5,
    }


def _live_records():
    root = FIXTURES / "glm53flash_vllm_0330_probe"
    return [json.loads(path.read_text()) for path in sorted(root.rglob("runtime-observation-*.json"))]


def test_observer_copies_agree_with_the_live_records():
    live = _live_records()
    assert [record["kind"] for record in live] == ["scheduler", "worker", "worker", "worker", "worker"]
    first_workers: dict = {}
    # The workers come first, as in the fixture: the scheduler block holds the tensor allocations of the first one.
    for recorded in [*live[1:], live[0]]:
        record = {
            key: value
            for key, value in copy.deepcopy(recorded).items()
            if key not in ("raw_cache_config", "attention_groups")
        }
        _derive_observer_copies(record, first_workers)
        derived, raw = record["raw_cache_config"], recorded["raw_cache_config"]
        # The derived block holds every key of the live block but the layout name, with the live value.
        assert derived.keys() == raw.keys() - {"kv_cache_layout"}
        assert (derived["num_blocks"], derived["tensor_allocations"]) == (raw["num_blocks"], raw["tensor_allocations"])
        assert len(derived["groups"]) == len(raw["groups"])
        for mine, theirs in zip(derived["groups"], raw["groups"], strict=True):
            # A derived group holds every key of the live group but the three that the cache record does not
            # determine, with the live value.
            assert mine.keys() == theirs.keys() - {"head_size", "num_kv_heads", "kv_quant_mode"}
            assert mine == {key: theirs[key] for key in mine}
        if recorded["kind"] == "worker":
            # Entry by entry: the cache group, the layers and the kernel fields of the live record. The test records
            # name one backend class.
            assert record["attention_groups"] == [
                {**entry, "backend_class": _V033_BACKEND} for entry in recorded["attention_groups"]
            ]
            assert all(type(entry["backend_class"]) is str for entry in recorded["attention_groups"])
        else:
            assert "attention_groups" not in record
        # The copies share no list with the cache record.
        for group in derived["groups"]:
            group["layer_names"].append("extra")
            for shape in group.get("shapes", []):
                shape.append(0)
        for item in derived["tensor_allocations"]:
            item["layers"].append("extra")
        for entry in record.get("attention_groups", []):
            entry["layer_names"].append("extra")
        assert record["cache"] == recorded["cache"]


@pytest.mark.parametrize(
    "layout,kernels",
    [
        # The indexers of the MLA group read kernel blocks of 128 tokens, 3,200 apart, as in the live record.
        ("glm_tp4", [(None, 0)] * 4 + [(128, 3200), (None, 0), (None, 0)]),
        ("kernel_view", [(None, 0), (32, 32)]),
        # The attention group of 64-token blocks reads kernel blocks of 16 tokens in place.
        ("mamba_hybrid", [(16, 0), (None, 0), (None, 0)]),
        ("layer_outer_short", [(16, 0), (None, 0), (None, 0)]),
        # The attention group holds two layer specs, so it has two attention groups.
        ("block_outer_short", [(None, 0)] * 4),
    ],
)
def test_synthetic_v033_records_hold_the_observer_copies(tmp_path, layout, kernels):
    path, launches = observation_fixture(tmp_path, layout=layout)
    records = []
    _mutate(path, records.append, derive=False)
    assert {record["kind"] for record in records} == {"worker", "scheduler"}
    for record in records:
        raw, cache = record["raw_cache_config"], record["cache"]
        assert raw.keys() == {"num_blocks", "groups", "tensor_allocations"}
        assert (raw["num_blocks"], len(raw["groups"])) == (cache["num_blocks"], len(cache["groups"]))
        # Every process of a DP rank holds the tensor allocations of its workers.
        rank = [
            item["cache"]
            for item in records
            if (item["kind"], item["phase"], item["dp_rank"]) == ("worker", record["phase"], record["dp_rank"])
        ]
        assert rank and all(raw["tensor_allocations"] == _raw_allocations(item) for item in rank)
        if record["kind"] == "scheduler":
            assert "attention_groups" not in record
            continue
        entries = record["attention_groups"]
        assert [(entry["kernel_block_size"], entry["kernel_block_stride"]) for entry in entries] == kernels
        for index, group in enumerate(cache["groups"]):
            names = [name for entry in entries if entry["kv_cache_group_id"] == index for name in entry["layer_names"]]
            assert sorted(names) == sorted(group["layer_names"])
        for entry in entries:
            group = cache["groups"][entry["kv_cache_group_id"]]
            assert entry["backend_class"] == _V033_BACKEND
            # An entry holds one layer spec, and every view of its layers reads the kernel blocks that it names.
            assert len({json.dumps(group["layer_specs"][name], sort_keys=True) for name in entry["layer_names"]}) == 1
            kernel = group["block_size_tokens"] if entry["kernel_block_size"] is None else entry["kernel_block_size"]
            for name in entry["layer_names"]:
                assert {
                    (view["kernel_block_size_tokens"], view["kernel_block_stride"])
                    for view in cache["layer_tensors"][name]
                } == {(kernel, entry["kernel_block_stride"])}
    files = json.loads((tmp_path / "manifest.yaml").read_text())["runtime"]["source_files"]
    assert _V033_SOURCE_FILES.items() <= files.items()
    assert validate_observations(path, launches)["tp2"]["status"] == "complete"


def test_legacy_fixture_records_hold_no_observer_copies(tmp_path):
    # A real record of vLLM 0.27.0 or 0.28.0 holds both blocks too, in the shape of its version (observer.observe).
    # The fixture writes none: no import check reads the blocks of a record without layer specs.
    path, _ = observation_fixture(tmp_path)
    seen = []
    _mutate(path, lambda record: seen.append({"raw_cache_config", "attention_groups"} & record.keys()))
    assert seen and not any(seen)
    files = json.loads((tmp_path / "manifest.yaml").read_text())["runtime"]["source_files"]
    assert files == {"vllm/v1/core/block_pool.py": "b" * 64}


def test_mutate_derives_the_observer_copies_again(tmp_path):
    path, _ = observation_fixture(tmp_path, layout="mamba_hybrid")

    def edit(record):
        record["cache"].update(num_blocks=11)
        if (record["kind"], record["tp_rank"]) == ("worker", 0):
            record["cache"]["tensor_allocations"][0]["offset"] = 4096

    _mutate(path, edit)
    records = []
    _mutate(path, records.append, derive=False)
    assert {record["raw_cache_config"]["num_blocks"] for record in records} == {11}
    # The scheduler block follows the first worker of its DP rank, and each worker block its own cache record.
    offsets = {
        (record["kind"], record["tp_rank"]): record["raw_cache_config"]["tensor_allocations"][0]["offset"]
        for record in records
    }
    assert offsets == {("worker", 0): 4096, ("worker", 1): 0, ("scheduler", None): 4096}
    # derive=False keeps a copy that an edit changed.
    _mutate(path, lambda record: record["raw_cache_config"].update(num_blocks=12), derive=False)
    values = []
    _mutate(path, lambda record: values.append(record["raw_cache_config"]["num_blocks"]), derive=False)
    assert set(values) == {12}


def test_block_outer_layout_holds_uniform_mamba_groups():
    worker, scheduler, _, _ = _v033_records("block_outer_short", prefix_caching=True, dp=2)
    uniform, mamba = _V033_SPEC + "UniformTypeKVCacheSpecs", _V033_SPEC + "MambaSpec"
    assert [group["spec_type"] for group in worker["groups"]] == [uniform] * 3
    assert [group["spec_page_size_bytes"] for group in worker["groups"]] == [10_240, 10_240, 5120]
    assert [(group["spec_type"], group["spec_page_size_bytes"]) for group in scheduler["groups"][1:]] == [
        (mamba, 5120)
    ] * 2


def test_import_refuses_the_live_glm53flash_record_declared_with_bfloat16_attention(tmp_path):
    # A copy of the live record whose launch, launch manifest and records declare bfloat16 FMHA. The staged model
    # configuration names fp8 for this fp8 KV cache, so the import refuses the declared label.
    path, label, launch, attempt_id = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    launch["precision"]["fmha_quant_mode"] = "bfloat16"
    index = json.loads(path.read_text())
    index["configurations"][label]["launch"] = launch
    phase = index["configurations"][label]["attempts"][0]["phases"]["prefill"]
    for reference in [phase["launch_manifest"], *phase["artifacts"]]:
        artifact = path.parent / reference["path"]
        if artifact.name == "model-config.json":
            continue
        value = json.loads(artifact.read_text())
        value["launch"] = launch
        artifact.write_text(json.dumps(value))
        reference["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError) as error:
        _import((path, label, launch, attempt_id))
    assert (
        str(error.value)
        == "FMHA precision 'bfloat16' differs from the checkpoint-native 'fp8' for KV-cache dtype 'fp8'"
    )


# The group of the live record that takes no part in prefix caching: the ring of the 11 indexer tail layers, a
# CircularBufferSpec group.
LIVE_RING_GROUP = "runtime_group_5"


def test_import_marks_the_ring_group_of_vllm_0330_as_not_prefix_cacheable(tmp_path):
    groups = _import(_campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe"))["resources"][
        "cache_groups"
    ]
    ring = next(group for group in groups if group["name"] == LIVE_RING_GROUP)
    assert ring["prefix_cacheable"] is False  # CircularBufferSpec, vLLM 0.33.0 kv_cache_interface.py:999-1000


def test_import_records_the_vllm_version_of_the_cache_group_evidence(tmp_path):
    from aisim.support.config_profile import linear_runtime_resources

    resources = _import(_campaign_from_fixture(tmp_path / "live", FIXTURES / "glm53flash_vllm_0330_probe"))["resources"]
    assert resources["runtime_memory"]["runtime_framework_version"] == "0.33.0"
    assert resources["runtime_memory"]["model_dtype"] == "torch.bfloat16"
    # The import of a vLLM 0.28.0 record holds no prefix-caching evidence, and its result keeps its bytes.
    path, launches = observation_fixture(tmp_path / "attention", layout="attention")
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert "runtime_framework_version" not in result["resources"]["runtime_memory"]
    assert "model_dtype" not in result["resources"]["runtime_memory"]
    # A vLLM 0.33.0 record of one attention group has a linear layout. That layout has no cache groups, so it does not
    # hold the version of their evidence.
    path, launches = observation_fixture(tmp_path / "kernel", layout="kernel_view")
    result = validate_observations(path, launches)["tp2"]
    assert result["resources"]["runtime_memory"]["runtime_framework_version"] == "0.33.0"
    linear = linear_runtime_resources(result["resources"])
    assert linear is not None and "cache_groups" not in linear
    assert "runtime_framework_version" not in linear["runtime_memory"]
    assert "model_dtype" not in linear["runtime_memory"]


def test_the_live_glm53flash_record_of_vllm_0330_passes_the_grouped_prefix_caching_gate(tmp_path):
    from types import SimpleNamespace

    from aisim.config.engine import grouped_prefix_caching_requirements

    resources = _import(_campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe"))["resources"]
    # The groups of the native replay test grouped_prefix_cache_replays_the_vllm_0330_probe_groups.
    assert [
        (
            group["name"],
            group["kind"],
            group["num_layers"],
            group["block_size_tokens"],
            group["page_size_bytes"],
            group.get("blocks_per_request"),
            group.get("prefill_checkpoint_blocks"),
            group.get("prefill_checkpoint_alignment"),
            group["prefix_cacheable"],
        )
        for group in resources["cache_groups"]
    ] == [
        ("runtime_group_0", "state", 9, 2176, 13_516_800, 1, 1, 16, True),
        ("runtime_group_1", "state", 9, 2176, 13_516_800, 1, 1, 16, True),
        ("runtime_group_2", "state", 8, 2176, 13_516_800, 1, 1, 16, True),
        ("runtime_group_3", "state", 8, 2176, 13_516_800, 1, 1, 16, True),
        ("runtime_group_4", "attention", 22, 2176, 13_516_800, None, None, None, True),
        ("runtime_group_5", "state", 11, 4, 13_516_800, 1, None, None, False),
    ]
    memory = resources["runtime_memory"]
    assert (memory["kv_cache_bytes"], memory["max_model_len"]) == (13_696 * 13_516_800, 1_048_576)
    assert (memory["enable_prefix_caching"], memory["mamba_cache_mode"], memory["hash_block_size_tokens"]) == (
        True,
        "align",
        2176,
    )
    assert memory["runtime_framework_version"] == "0.33.0"

    def gate(label):
        deployment = SimpleNamespace(resources=FpmResourceProfile.model_validate(resources), backend_version=label)
        return grouped_prefix_caching_requirements(
            deployment,
            backend_version=label,
            architecture="Glm5NextForConditionalGeneration",
            prefix_match_unit=None,
            max_batched_tokens=8192,
        )

    # The label of the probe passes and gives the hash block. Another label does not take the evidence.
    assert gate("0.33.0") == 2176
    error = r"runtime_framework_version \(0.33.0\) to equal the deployment's backend_version \(0.32.0\)"
    with pytest.raises(ValueError, match=error):
        gate("0.32.0")


def test_archived_sd_glm_probe_imports_memory_without_nixl_transfer_bytes(tmp_path):
    result = _import(_campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe"))
    groups = result["resources"]["cache_groups"]
    assert result["status"] == "complete"
    assert [group["prefix_cacheable"] for group in groups] == [True] * 5 + [False]
    assert all("transfer_bytes_per_block" not in group for group in groups)
    assert "DS convolution state layout" in result["transfer_bytes_reason"]
    assert _live_worker_caches()[0]["groups"][0]["state"]["shapes"][0] == [3, 6144]


@pytest.mark.parametrize("fault", ["sd", "missing-source", "patched-source", "wrong-shape", "wrong-size"])
def test_nixl_requires_observed_ds_state_and_audited_sources_on_each_worker(tmp_path, fault):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    path, launches = observation_fixture(tmp_path, layout="glm_tp4")

    def edit(record):
        if (record["kind"], record["tp_rank"], record["phase"]) != ("worker", 1, "prefill"):
            return
        evidence = record["cache"].setdefault("nixl_transfer", {})
        if fault == "sd":
            evidence["conv_state_layout"] = "SD"
        elif fault == "wrong-shape":
            evidence["conv_shape"] = [3, 6144]
        elif fault == "wrong-size":
            evidence["state_bytes"] = [36_865, 1_048_576]
        else:
            sources = evidence.setdefault("source_files", {})
            name = "vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py"
            if fault == "missing-source":
                sources.pop(name, None)
            else:
                sources[name] = "b" * 64

    _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert all("transfer_bytes_per_block" not in group for group in result["resources"]["cache_groups"])
    # An unavailable measurement permits a declaration. A pinned observation that
    # contradicts the worker's raw state tensor dimensions disproves the declaration.
    resources = result["resources"]
    declared = [
        {**group, "transfer_bytes_per_block": width}
        for group, width in zip(resources["cache_groups"], LIVE_TRANSFER_BYTES, strict=True)
    ]
    FpmResourceProfile.model_validate({**resources, "cache_groups": declared})
    compact = _merge_resources([resources], {}, source_references=True)
    for profile in (resources, compact):
        evidence = (profile["runtime_memory"]["provenance"], None, "auto")
        _runtime.GroupedPdObservation("prefill", evidence, groups=json.dumps(resources["cache_groups"]))
        if fault in ("wrong-shape", "wrong-size"):
            with pytest.raises(ValueError, match="transfer_bytes_per_block"):
                _runtime.GroupedPdObservation("prefill", evidence, groups=json.dumps(declared))
        else:
            _runtime.GroupedPdObservation("prefill", evidence, groups=json.dumps(declared))
    assert ("source" if fault.endswith("source") else "DS convolution") in result["transfer_bytes_reason"]


def test_import_writes_no_transfer_bytes_for_a_cache_outside_the_measured_shape(tmp_path):
    # One MLA group without a Mamba group and without a ring. The connector reads such a cache in another way, which
    # no run measured. The latent layer views 64 x 28 bf16 values of its 3,840-byte page, so 256 bytes are padding.
    path, launches = observation_fixture(tmp_path, layout="kernel_view")
    _edit_view(path, "latent.0", shape=[8, 64, 28])
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    (group,) = result["resources"]["cache_groups"]
    assert group["prefix_cacheable"] is True
    assert "transfer_bytes_per_block" not in group
    assert result["transfer_bytes_reason"] == "the cache groups hold no Mamba group or no ring group"


# The vLLM 0.33.0 DS P/D run measured these block bytes per TP rank for the KDA, attention and ring groups
# (benchmarks/evidence/nixl-pd-transfer-bytes-20261117).
LIVE_TRANSFER_BYTES = [9_768_960] * 4 + [21_978_496, 92_288]
_REGION_TABLE = (
    Path(__file__).resolve().parents[5] / "benchmarks/evidence/nixl-pd-transfer-bytes-20261117/region-table.json"
)
# The text for a record outside each of the six conditions of the transfer writer, in their order.
_TRANSFER_REFUSALS = (
    "the record holds no hybrid cache evidence of vLLM 0.33.0",
    "the cache is not one storage of whole block rows with one block stride",
    "the cache groups hold no Mamba group or no ring group",
    "the cache holds no MLA attention layer, a layer outside the Mamba and ring groups is no MLA attention layer, or a "
    "group holds a sliding window",
    "a Mamba group holds fewer than two layers, or the Mamba layers do not hold the same two state tensors",
    "the record comes from a probe phase without prefix caching",
)
# The text for a record that lacks a field of the rule or holds a value that the import does not know (condition None).
_TRANSFER_EVIDENCE_GAP = (
    "the record lacks a field that the transfer rule reads, or holds a value that the import does not know"
)


def _live_worker_caches():
    paths = sorted((FIXTURES / "glm53flash_vllm_0330_probe").rglob("runtime-observation-worker-*.json"))
    return [json.loads(path.read_text())["cache"] for path in paths]


def test_region_table_of_the_live_glm53flash_record_equals_the_table_of_the_live_connector():
    logged = json.loads(_REGION_TABLE.read_text())
    for key in ("schema", "vllm_version", "source"):
        logged.pop(key)
    caches = _live_worker_caches()
    assert len(caches) == 4
    for cache in caches:
        assert (
            runtime_observations._transfer_shape_refusal(cache, "0.33.0")
            == runtime_observations._TRANSFER_LAYOUT_REFUSAL
        )
        table = runtime_observations._nixl_region_table(cache)
        assert table == logged
        assert runtime_observations._region_table_bytes(table) == LIVE_TRANSFER_BYTES


def _plain(cache):
    for group in cache["groups"]:
        del group["layer_specs"]


def _second_storage(cache):
    cache["storages"].append({**cache["storages"][0], "storage_id": "other"})


def _storage_beyond_the_block_rows(cache):
    cache["storages"][0]["size_bytes"] += 13_516_800


def _second_block_stride(cache):
    cache["tensor_allocations"][-1]["block_stride"] = 2048


def _respec(cache, group, name):
    for spec in cache["groups"][group]["layer_specs"].values():
        spec["spec_type"] = _V033_SPEC + name


def _one_full_attention_layer(cache):
    group = cache["groups"][3]
    group["layer_specs"][group["layer_names"][0]]["spec_type"] = _V033_SPEC + "FullAttentionSpec"


def _mamba_group_of_one_layer(cache):
    group = cache["groups"][3]
    group["layer_names"] = group["layer_names"][:1]


def _no_mla_layer(cache):
    names = set(cache["groups"].pop(4)["layer_names"])
    cache["tensor_allocations"] = [
        allocation for allocation in cache["tensor_allocations"] if names.isdisjoint(allocation["layers"])
    ]


@pytest.mark.parametrize(
    ("version", "edit", "condition"),
    [
        ("0.32.0", lambda cache: None, 1),
        ("0.33.0", _plain, 1),
        ("0.33.0", _second_storage, 2),
        ("0.33.0", _storage_beyond_the_block_rows, 2),
        ("0.33.0", _second_block_stride, 2),
        ("0.33.0", lambda cache: _respec(cache, 5, "MLAAttentionSpec"), 3),
        ("0.33.0", lambda cache: [_respec(cache, index, "MLAAttentionSpec") for index in range(4)], 3),
        ("0.33.0", _one_full_attention_layer, 4),
        ("0.33.0", lambda cache: _respec(cache, 3, "SlidingWindowMLASpec"), 4),
        ("0.33.0", lambda cache: cache["groups"][4].update(sliding_window=4096), 4),
        ("0.33.0", _mamba_group_of_one_layer, 5),
        ("0.33.0", lambda cache: cache["groups"][0]["state"].update(shapes=[[3, 6144], [16, 64, 128]]), 5),
        ("0.33.0", lambda cache: cache["groups"][0]["state"].update(dtypes=["torch.bfloat16", "torch.bfloat16"]), 5),
        ("0.33.0", lambda cache: [group["state"]["shapes"].append([1]) for group in cache["groups"][:4]], 5),
        ("0.33.0", lambda cache: cache["prefix_caching"].update(enable_prefix_caching=False), 6),
        ("0.33.0", lambda cache: cache["storages"][0].update(size_bytes=cache["storages"][0]["size_bytes"] + 1), 2),
        ("0.33.0", _no_mla_layer, 4),
        ("0.33.0", lambda cache: cache.pop("prefix_caching"), 6),
        ("0.33.0", lambda cache: cache.update(prefix_caching=True), 6),
        ("0.33.0", lambda cache: cache["prefix_caching"].pop("enable_prefix_caching"), 6),
        ("0.33.0", lambda cache: cache["prefix_caching"].update(enable_prefix_caching=1), 6),
        ("0.33.0", lambda cache: cache["groups"][5].pop("layer_specs"), 1),
        ("0.33.0", lambda cache: cache["groups"][5].update(layer_names=[]), None),
        ("0.33.0", lambda cache: cache.pop("tensor_allocations"), None),
        ("0.33.0", lambda cache: cache["storages"][0].pop("size_bytes"), 2),
        (
            "0.33.0",
            lambda cache: [
                group["state"].update(dtypes=["torch.bfloat16", "torch.float64"]) for group in cache["groups"][:4]
            ],
            None,
        ),
        ("0.33.0", lambda cache: [group.pop("state") for group in cache["groups"][:4]], 5),
    ],
    ids=[
        "another_version",
        "no_hybrid_evidence",
        "two_storages",
        "storage_beyond_the_block_rows",
        "two_block_strides",
        "no_ring_group",
        "no_mamba_group",
        "full_attention_layer",
        "sliding_window_mla_layer",
        "sliding_window",
        "mamba_group_of_one_layer",
        "other_state_shapes",
        "other_state_dtypes",
        "three_state_tensors",
        "phase_without_prefix_caching",
        "storage_tail_below_one_block_row",
        "no_mla_layer",
        "no_prefix_caching_evidence",
        "prefix_caching_no_mapping",
        "no_enable_prefix_caching",
        "enable_prefix_caching_not_a_bool",
        "group_without_layer_specs",
        "ring_group_without_layers",
        "no_tensor_allocations",
        "storage_without_size",
        "unknown_state_dtype",
        "no_state",
    ],
)
def test_transfer_writer_refuses_a_record_outside_each_condition(version, edit, condition):
    cache = _live_worker_caches()[0]
    edit(cache)
    expected = _TRANSFER_EVIDENCE_GAP if condition is None else _TRANSFER_REFUSALS[condition - 1]
    assert runtime_observations._transfer_shape_refusal(cache, version) == expected


def test_transfer_bytes_of_a_role_follow_its_phases_with_prefix_caching():
    merge = runtime_observations._merged_transfer_bytes
    phase, shape = _TRANSFER_REFUSALS[5], _TRANSFER_REFUSALS[2]
    assert phase == runtime_observations._TRANSFER_PHASE_REFUSAL
    assert merge([[1, 2], [1, 2]]) == [1, 2]
    # A phase without prefix caching takes no part.
    assert merge([phase, [1, 2], phase]) == [1, 2]
    assert merge([phase, phase]) == phase
    assert merge([[1, 2], [1, 3]]) == "the worker records of the phases with prefix caching give different values"
    # One record outside another condition leaves the role without a value.
    assert merge([[1, 2], shape]) == shape
    assert merge([phase, shape]) == shape
    # The first text of a record outside a condition wins.
    other = _TRANSFER_REFUSALS[1]
    assert merge([[1, 2], shape, other]) == shape
    assert merge([other, shape]) == other


def test_region_table_sorts_the_scratch_regions_as_the_connector_does():
    # The first tail page ends where the first latent page starts, so the first ring layer opens a region after the
    # latent regions and the second joins the region of the first latent page. The connector sorts the scratch regions
    # (base_worker.py:1820).
    cache = _live_worker_caches()[0]
    cache["tensor_allocations"][-1]["offset"] = 787_840
    table = runtime_observations._nixl_region_table(cache)
    assert table["scratch_region_indices"] == [19, *range(30, 40)]
    assert runtime_observations._region_table_bytes(table)[5] == 1_134_592


def test_region_table_skips_an_allocated_layer_without_a_spec():
    # The connector skips a layer without a spec (base_worker.py:1587-1594).
    logged = json.loads(_REGION_TABLE.read_text())
    for key in ("schema", "vllm_version", "source"):
        logged.pop(key)
    cache = _live_worker_caches()[0]
    cache["tensor_allocations"][0]["layers"].append("language_model.model.layers.99.self_attn")
    assert runtime_observations._nixl_region_table(cache) == logged


@pytest.mark.parametrize(
    "edit",
    [
        lambda cache: cache["groups"][5].pop("layer_specs"),
        lambda cache: cache.pop("tensor_allocations"),
        lambda cache: [_respec(cache, index, "MLAAttentionSpec") for index in range(4)],
        lambda cache: [
            group["state"].update(dtypes=["torch.bfloat16", "torch.float64"]) for group in cache["groups"][:4]
        ],
        lambda cache: [group.pop("state") for group in cache["groups"][:4]],
    ],
    ids=["group_without_layer_specs", "no_tensor_allocations", "no_mamba_group", "unknown_state_dtype", "no_state"],
)
def test_region_table_of_a_cache_without_its_evidence_is_empty(edit):
    cache = _live_worker_caches()[0]
    edit(cache)
    assert runtime_observations._nixl_region_table(cache) == {}
    assert runtime_observations._region_table_bytes({}) == []


@pytest.mark.parametrize("decode_prefix_caching", [True, False])
def test_import_takes_the_transfer_bytes_from_the_phases_with_prefix_caching(tmp_path, decode_prefix_caching):
    # These synthetic records have the DS cache shape of the P/D run, in a launch of two TP ranks.
    path, launches = observation_fixture(tmp_path, layout="glm_tp4", decode_prefix_caching=decode_prefix_caching)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    groups = result["resources"]["cache_groups"]
    assert [group["transfer_bytes_per_block"] for group in groups] == LIVE_TRANSFER_BYTES
    assert "transfer_bytes_reason" not in result
    # The values are no part of the provenance, which a finalized session compares byte for byte.
    assert "transfer_bytes" not in result["resources"]["runtime_memory"]["provenance"]
    # The import of the decode phase alone.
    attempt_id = json.loads(path.read_text())["configurations"]["tp2"]["active_attempt_id"]
    decode = runtime_observations.validate_observation_phase(
        path, "tp2", launches["tp2"], phase="decode", attempt_id=attempt_id
    )
    values = [group.get("transfer_bytes_per_block") for group in decode["resources"]["cache_groups"]]
    if decode_prefix_caching:
        assert values == LIVE_TRANSFER_BYTES and "transfer_bytes_reason" not in decode
    else:
        assert values == [None] * 6 and decode["transfer_bytes_reason"] == _TRANSFER_REFUSALS[5]


def _attention_without_mla(record):
    """Give the attention layers of the glm_tp4 records the spec of full attention, which is no MLA spec."""
    group = record["cache"]["groups"][4]
    for spec in group["layer_specs"].values():
        spec["spec_type"] = "vllm.v1.kv_cache_interface.FullAttentionSpec"
        spec.pop("cache_role", None)
    if record["kind"] == "scheduler":
        group["spec_type"] = "vllm.v1.kv_cache_interface.FullAttentionSpec"


def _other_state_dtype(record):
    """Give one Mamba group of the glm_tp4 records other state data types of the same sizes."""
    record["cache"]["groups"][3]["state"]["dtypes"] = ["torch.float16", "torch.float32"]


def _shift_group(index, *, tp=None):
    """Move the allocation and the layer views of one cache group by 4,096 bytes in the worker records of ``tp``.

    The cache groups stay the same. Only the region table of the connector, and so the transfer bytes, change.
    """

    def edit(record):
        if record["kind"] != "worker" or (tp is not None and record["tp_rank"] != tp):
            return
        cache = record["cache"]
        names = set(cache["groups"][index]["layer_names"])
        for allocation in cache["tensor_allocations"]:
            if set(allocation["layers"]) <= names:
                allocation["offset"] += 4096
                for name in allocation["layers"]:
                    for view in cache["layer_tensors"][name]:
                        view["storage_offset_bytes"] += 4096

    return edit


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_selected_transfer_widths_match_the_measured_regions_before_compaction(tmp_path, phase):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    _mutate(path, _shift_group(3))
    imported = runtime_observations.validate_observation_phase(
        path, "tp2", launches["tp2"], phase=phase, attempt_id="attempt-001"
    )
    resources = imported["resources"]
    groups = resources["cache_groups"]
    field = "transfer_bytes_per_block"
    measured = [g[field] for g in groups]
    assert measured == [18_452_480] * 4 + [30_889_344, 1_204_352]
    evidence = (resources["runtime_memory"]["provenance"], None, "auto")

    for values in [measured, [None] * len(groups), LIVE_TRANSFER_BYTES, [*measured[:-1], None], [*measured[:-1], 0]]:
        selected = [{k: v for k, v in group.items() if k != field} for group in groups]
        for group, nbytes in zip(selected, values, strict=True):
            if nbytes is not None:
                group[field] = nbytes
        cell = {**resources, "cache_groups": selected}
        if values == measured or all(n is None for n in values):
            # Profiles saved before the optional transfer writer had no widths.
            _runtime.GroupedPdObservation(phase, evidence, groups=json.dumps(selected))
            _merge_resources([cell], {}, source_references=True)
        else:
            with pytest.raises(ValueError, match=field):
                _runtime.GroupedPdObservation(phase, evidence, groups=json.dumps(selected))
            with pytest.raises(ValueError, match=field):
                _merge_resources([cell], {}, source_references=True)


@pytest.mark.parametrize("layout", ["glm_tp4", "mamba_hybrid"])
def test_declared_widths_bind_an_audited_ds_split_error_only_on_its_supported_layout(tmp_path, layout):
    from aisim import _runtime

    path, launches = observation_fixture(tmp_path, layout=layout)
    resources = runtime_observations.validate_observation_phase(
        path, "tp2", launches["tp2"], phase="prefill", attempt_id="attempt-001"
    )["resources"]
    source = json.loads(resources["runtime_memory"]["provenance"])
    artifact = next(
        a
        for a in source["artifacts"]
        if a["evidence"]["kind"] == "worker" and a["evidence"]["cache"]["prefix_caching"]["enable_prefix_caching"]
    )
    rank = artifact["evidence"]
    rank["cache"].setdefault("nixl_transfer", {}).update(
        conv_state_layout="DS", source_files=runtime_observations.NIXL_TRANSFER_SOURCE_HASHES, error="split failed"
    )
    artifact["sha256"] = hashlib.sha256((json.dumps(rank, sort_keys=True) + "\n").encode()).hexdigest()
    groups = resources["cache_groups"]
    evidence = (json.dumps(source), None, "auto")
    field = "transfer_bytes_per_block"
    declared = json.dumps([{**g, field: g.get(field, g["page_size_bytes"])} for g in groups])
    if layout == "glm_tp4":
        with pytest.raises(ValueError, match="transfer_bytes_per_block"):
            _runtime.GroupedPdObservation("prefill", evidence, groups=declared)
    else:
        _runtime.GroupedPdObservation("prefill", evidence, groups=declared)
    omitted = json.dumps([{k: v for k, v in group.items() if k != field} for group in groups])
    _runtime.GroupedPdObservation("prefill", evidence, groups=omitted)


def test_selected_widths_preserve_every_measurement_of_the_same_rank_across_cells(tmp_path):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    def cell(name):
        path, launches = observation_fixture(tmp_path / name, layout="glm_tp4")

        def change(row):
            if row["kind"] == "worker":
                if name == "unmeasured":
                    row["cache"].pop("nixl_transfer", None)
                elif name == "contradictory" and (row["phase"], row["tp_rank"]) == ("prefill", 1):
                    row["cache"]["nixl_transfer"]["conv_shape"] = [3, 6144]

        _mutate(path, change)
        result = validate_observations(path, launches)["tp2"]
        assert result["status"] == "complete", result["diagnostics"]
        resources = result["resources"]
        for group in resources["cache_groups"]:
            group.pop("transfer_bytes_per_block", None)
        return resources

    missing = cell("unmeasured")
    for mode in ("measured", "contradictory"):
        other = cell(mode)
        for ordered in ([missing, other], [other, missing]):
            for compact in (False, True):
                merged = _merge_resources(ordered, {}, source_references=compact)
                evidence = (merged["runtime_memory"]["provenance"], None, "auto")
                groups = merged["cache_groups"]
                _runtime.GroupedPdObservation("prefill", evidence, groups=json.dumps(groups))
                for widths in [LIVE_TRANSFER_BYTES, [1] * len(groups)]:
                    selected = [
                        dict(group, transfer_bytes_per_block=n) for group, n in zip(groups, widths, strict=True)
                    ]
                    if mode == "measured" and widths == LIVE_TRANSFER_BYTES:
                        _runtime.GroupedPdObservation("prefill", evidence, groups=json.dumps(selected))
                    else:
                        with pytest.raises(ValueError, match="transfer_bytes_per_block"):
                            _runtime.GroupedPdObservation("prefill", evidence, groups=json.dumps(selected))


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("peer", ["different", "unmeasured", "split_error"])
def test_declared_transfer_widths_require_agreement_across_warm_ranks(tmp_path, phase, peer):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    resources = runtime_observations.validate_observation_phase(
        path, "tp2", launches["tp2"], phase=phase, attempt_id="attempt-001"
    )["resources"]
    groups = resources["cache_groups"]
    provenance = json.loads(resources["runtime_memory"]["provenance"])
    shift = _shift_group(3)

    def change_peer(row):
        if row["kind"] == "worker" and row["dp_rank"] == 1:
            if peer == "different":
                shift(row)
            elif peer == "split_error":
                row["cache"]["nixl_transfer"]["error"] = "audited DS split failed"
            else:
                row["cache"].pop("nixl_transfer", None)

    _mutate(path, change_peer)
    if peer in ("unmeasured", "split_error"):
        imported = runtime_observations.validate_observation_phase(
            path, "tp2", launches["tp2"], phase=phase, attempt_id="attempt-001"
        )["resources"]
        assert all("transfer_bytes_per_block" not in group for group in imported["cache_groups"])
    provenance["observations_index"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for artifact in provenance["artifacts"]:
        data = (path.parent / artifact["path"]).read_bytes()
        artifact.update(evidence=json.loads(data), sha256=hashlib.sha256(data).hexdigest())
    legacy = [{k: v for k, v in group.items() if k != "transfer_bytes_per_block"} for group in groups]
    cell = {
        **resources,
        "cache_groups": legacy,
        "runtime_memory": {**resources["runtime_memory"], "provenance": json.dumps(provenance)},
    }
    compact = _merge_resources([cell], {}, source_references=True)
    for profile in (cell, compact):
        evidence = (profile["runtime_memory"]["provenance"], None, "auto")
        _runtime.GroupedPdObservation(phase, evidence, groups=json.dumps(legacy))
        for widths in [LIVE_TRANSFER_BYTES, [18_452_480] * 4 + [30_889_344, 1_204_352]]:
            declared = [{**group, "transfer_bytes_per_block": n} for group, n in zip(legacy, widths, strict=True)]
            if peer == "unmeasured" and widths == LIVE_TRANSFER_BYTES:
                _runtime.GroupedPdObservation(phase, evidence, groups=json.dumps(declared))
            else:
                with pytest.raises(ValueError, match="transfer_bytes_per_block"):
                    _runtime.GroupedPdObservation(phase, evidence, groups=json.dumps(declared))


def _stock_probe_record(observer, kind):
    fixture = FIXTURES / "glm53flash_vllm_0330_probe"
    record = json.loads(next(fixture.rglob(f"runtime-observation-{kind}-dp0*.json")).read_text())
    root = (
        next(fixture.rglob("instrumentation/manifest.json")).parent
        if observer != "packaged"
        else Path(runtime_observations.__file__).parent / "runtime"
    )
    binding = record["instrumentation_binding"]
    for module in (
        "instrumentation.vllm_033",
        "instrumentation.hooks",
        "instrumentation.observer",
        "fpm_memory_observer",
    ):
        relative = module.replace(".", "/") + ".py"
        digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if observer == "minimax" and module == "fpm_memory_observer":
            # The MiniMax M2.7 GB300 capture used c4eb77f47, with the same cache_groups as the GLM archive.
            digest = "da24fb239330f93926e6066da0b8405c8c1e530071171bdf2e3278799b457dfa"
        if observer == "grouped_pd":
            # The v0.33 writer and normalizer shipped together in 2bf1e6af1.
            digest = {
                "instrumentation.observer": "1f4528a39d1797a18d46da3cf1be655ce4a98a9fa0afd92a23a27f9a114db116",
                "fpm_memory_observer": "5ebe41da804861bb90ff4a27169c2b2e45f23098e26c188270ef0f5e99aba17b",
            }.get(module, digest)
        binding["files"][relative] = binding["imports"][module]["sha256"] = digest
    return record


@pytest.mark.parametrize("observer", ["archived", "grouped_pd", "packaged"])
def test_verified_stock_writers_keep_the_whole_allocation_plan(observer):
    from aisim import _runtime

    worker = _stock_probe_record(observer, "worker")
    runtime_observations._validate_raw_cache(worker)
    assert json.loads(_runtime.nixl_worker_observations(json.dumps([worker])))
    for field in ("offset", "tensor_allocations"):
        changed = copy.deepcopy(worker)
        raw = changed["raw_cache_config"]
        del (raw if field == "tensor_allocations" else raw["tensor_allocations"][0])[field]
        with pytest.raises(ValueError, match="raw cache allocation"):
            runtime_observations._validate_raw_cache(changed)
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _runtime.nixl_worker_observations(json.dumps([changed]))


@pytest.mark.parametrize(
    "change",
    [
        "scheduler_missing",
        "scheduler_stride",
        "worker_order",
        "storage_id",
        "tp3_order",
        "member_missing_tokens",
        "member_null_tokens",
        "member_invalid_role",
        "member_wrong_kind",
        "tp3_role",
    ],
)
def test_stock_cache_plans_match_each_worker_before_compaction(tmp_path, change):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    campaign = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    path, label, _, _ = campaign
    resources = _import(campaign)["resources"]
    compact = _merge_resources([resources], {}, source_references=True)
    _runtime.GroupedPdObservation("prefill", (compact["runtime_memory"]["provenance"], None, "auto"))

    def edit(record):
        raw = record["raw_cache_config"]
        plan = raw["tensor_allocations"]
        if record["kind"] == "scheduler":
            if change == "scheduler_missing":
                del raw["tensor_allocations"]
            elif change == "scheduler_stride":
                plan[0]["block_stride"] += 1
        elif record["tp_rank"] == 3 or change == "member_wrong_kind":
            if change.startswith("member_") or change == "tp3_role":
                group = record["cache"]["groups"][4]
                member = group["layer_specs"][group["layer_names"][-1]]
                assert group["spec_type"] == _V033_SPEC + "UniformTypeKVCacheSpecs"
                assert len(group["layer_names"]) == 22 and member["cache_role"] == "SPARSE"
                if change == "member_missing_tokens":
                    del member["tokens_per_state"]
                elif change == "member_null_tokens":
                    member["tokens_per_state"] = None
                elif change == "member_wrong_kind":
                    member["spec_type"] = _MAMBA
                else:
                    member["cache_role"] = "INDEXER" if change == "tp3_role" else "unknown"
            elif change == "storage_id":
                plan[0]["storage_id"] = record["cache"]["tensor_allocations"][0]["storage_id"]
            elif change in ("worker_order", "tp3_order"):
                assert len(plan) > 1 and plan[0] != plan[-1]
                plan.reverse()
                if change == "tp3_order":
                    # This worker still agrees with its own raw plan, but its scheduler kept the original order.
                    record["cache"]["tensor_allocations"].reverse()

    _mutate(path, edit, configuration=label, derive=False)
    diagnostic = _RAW + "tensor_allocations"
    if change == "member_wrong_kind":
        diagnostic = "cache group kind contradicts its spec classes"
    elif change.startswith("member_"):
        diagnostic = "lacks complete layer spec evidence"
    elif change == "tp3_role":
        diagnostic = "cache geometry across phases/ranks"
    worker_refused = change.startswith("member_") or change in ("storage_id", "worker_order")
    _check_rejected_stock_capture(campaign, resources, diagnostic, worker_refused=worker_refused)


def _check_rejected_stock_capture(campaign, resources, diagnostic, *, worker_refused=True):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    path = campaign[0]
    provenance = json.loads(resources["runtime_memory"]["provenance"])
    with pytest.raises(ValueError, match=diagnostic):
        _import(campaign)
    provenance["observations_index"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for artifact in provenance["artifacts"]:
        data = (path.parent / artifact["path"]).read_bytes()
        artifact.update(evidence=json.loads(data), sha256=hashlib.sha256(data).hexdigest())
    records = [a["evidence"] for a in provenance["artifacts"]]
    worker = next(r for r in records if r["kind"] == "worker" and r["tp_rank"] == 3)
    if worker_refused:
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _runtime.nixl_worker_observations(json.dumps([worker]))
    else:
        assert json.loads(_runtime.nixl_worker_observations(json.dumps([worker])))
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.nixl_worker_observations(json.dumps(records))
    saved = resources["runtime_memory"]["provenance"] = json.dumps(provenance)
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.GroupedPdObservation("prefill", (saved, None, "auto"))
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _merge_resources([resources], {}, source_references=True)


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ("uniform_page", "cache group page contradicts"),
        ("mamba_page", "Mamba layers of one cache group disagree on their page"),
        ("mamba_width", "layer views do not match the recorded state tensors"),
        ("mamba_shape", "layer views do not match the recorded state tensors"),
        ("mamba_order", "layer views do not match the recorded state tensors"),
        ("indexer_dtype", "tensor element size contradicts cache dtype"),
        ("sparse_dtype", "cache group dtype contradicts requested KV precision"),
        ("sparse_view", "tensor element size contradicts cache dtype"),
        ("missing_class", "lacks complete layer class evidence"),
        ("convolution_class", "cache kind contradicts actual layer classes"),
    ],
)
def test_stock_worker_layer_specs_match_the_bound_tensors(tmp_path, change, diagnostic):
    campaign = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    path, label, _, _ = campaign
    resources = _import(campaign)["resources"]

    def edit(record):
        if record["kind"] != "worker":
            return
        cache = record["cache"]
        index = 0 if change.startswith("mamba") else 4
        group = cache["groups"][index]
        names = group["layer_names"]
        role = "INDEXER" if change == "indexer_dtype" else "SPARSE"
        name = names[-1] if index == 0 else next(n for n in names[1:] if group["layer_specs"][n]["cache_role"] == role)
        spec = group["layer_specs"][name]
        views = cache["layer_tensors"][name]
        if change in ("mamba_page", "uniform_page"):
            delta = -4096 if change == "mamba_page" else 1
            group["spec_page_size_bytes"] += delta
            record["raw_cache_config"]["groups"][index]["page_size_bytes"] += delta
            if change == "mamba_page":
                spec["page_size_bytes"] += delta
        elif change in ("indexer_dtype", "sparse_dtype"):
            spec["dtype"] = "torch.float32"
            group["dtype"] = None
        elif change == "sparse_view":
            # Keep the tensor's byte span: it now binds two-byte elements to a one-byte FP8 layer.
            view = views[0]
            view["shape"][-1] //= 2
            view["stride_bytes"][-1] = view["element_size_bytes"] = 2
        elif change == "mamba_width":
            views[0]["element_size_bytes"] = 1
        elif change == "mamba_shape":
            views[0]["shape"][-1] -= 1
        elif change == "mamba_order":
            views.reverse()
        elif change == "missing_class":
            del group["layer_classes"][name]
        else:
            group["layer_classes"][name] = "vllm.models.inkling.nvidia.sconv_swa_attn.InklingConvState"

    _mutate(path, edit, configuration=label, derive=False)
    _check_rejected_stock_capture(campaign, resources, diagnostic)


def test_stock_indexer_binds_its_own_dtype_in_a_mixed_group(tmp_path):
    from aisim.support.finalization import _merge_resources

    campaign = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    path, label, _, _ = campaign

    def edit(record):
        if record["kind"] != "worker":
            return
        group = record["cache"]["groups"][4]
        name = next(n for n in group["layer_names"][1:] if group["layer_specs"][n]["cache_role"] == "INDEXER")
        group["layer_specs"][name]["dtype"] = "torch.float32"
        group["dtype"] = None
        for view in record["cache"]["layer_tensors"][name]:
            view["shape"][-1] //= 4
            view["stride_bytes"][-1] = view["element_size_bytes"] = 4

    _mutate(path, edit, configuration=label, derive=False)
    resources = _import(campaign)["resources"]
    compact = _merge_resources([resources], {}, source_references=True)
    assert json.loads(compact["runtime_memory"]["provenance"])["observation_provenance"] == "source_references_v2"


def test_stock_worker_groups_agree_across_dp_pools_while_allocation_order_can_differ():
    from aisim import _runtime

    worker = _stock_probe_record("archived", "worker")
    peer = copy.deepcopy(worker)
    peer["dp_rank"] = 1
    peer["cache"]["pool_id"] = "dp1-shared-pool"
    for group in peer["cache"]["groups"]:
        group["pool_id"] = peer["cache"]["pool_id"]
    peer["cache"]["tensor_allocations"].reverse()
    peer["raw_cache_config"]["tensor_allocations"].reverse()
    assert json.loads(_runtime.nixl_worker_observations(json.dumps([worker, peer])))
    group = peer["cache"]["groups"][4]
    group["layer_specs"][group["layer_names"][-1]]["cache_role"] = "INDEXER"
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.nixl_worker_observations(json.dumps([worker, peer]))
    peer["phase"] = peer["instrumentation_binding"]["phase"] = "decode"
    assert json.loads(_runtime.nixl_worker_observations(json.dumps([peer])))
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.nixl_worker_observations(json.dumps([worker, peer]))
    peer["attempt_id"] = peer["instrumentation_binding"]["attempt_id"] = "independent-attempt"
    assert json.loads(_runtime.nixl_worker_observations(json.dumps([worker, peer])))


def test_bare_stock_records_match_scheduler_plans_within_each_capture():
    from aisim import _runtime

    first = [_stock_probe_record("archived", kind) for kind in ("worker", "scheduler")]
    second = copy.deepcopy(first)
    for record in second:
        record["attempt_id"] = record["instrumentation_binding"]["attempt_id"] = "independent-attempt"
        record["raw_cache_config"]["tensor_allocations"].reverse()
        if record["kind"] == "worker":
            record["cache"]["tensor_allocations"].reverse()
    projected = json.loads(_runtime.nixl_worker_observations(json.dumps(first)))
    assert json.loads(_runtime.nixl_worker_observations(json.dumps(first + second))) == projected * 2


@pytest.mark.parametrize("observer", ["archived", "minimax", "grouped_pd", "packaged"])
@pytest.mark.parametrize("kind", ["worker", "scheduler"])
def test_verified_stock_writers_bind_the_raw_block_count_and_group_specs(observer, kind):
    from aisim import _runtime

    record = _stock_probe_record(observer, kind)
    raw = record["raw_cache_config"]
    _runtime.nixl_worker_observations(json.dumps([record]))
    edits = [
        lambda r: r.pop("num_blocks"),
        lambda r: r.update(num_blocks=True),
        lambda r: r.pop("groups"),
        lambda r: r["groups"].pop(),
        lambda r: r.update(groups=[42, *r["groups"][1:]]),
        lambda r: r["groups"][0].update(layer_names=None),
    ]
    for field in ("layer_names", "spec_type", "block_size", "page_size_bytes"):
        edits.append(lambda r, k=field: r["groups"][0].pop(k))
        edits.append(lambda r, k=field: r["groups"][0].update({k: "wrong"}))
    if kind == "scheduler":
        # The scheduler's first group is a concrete MambaSpec. The worker records the UniformType wrapper.
        assert raw["groups"][0]["spec_type"] == _MAMBA
        edits.extend(
            [
                lambda r: r["groups"][0].pop("prefill_checkpoint_alignment"),
                lambda r: r["groups"][0].update(num_prefill_checkpoint_blocks=0),
                lambda r: r["groups"][4].update(cache_role="SPARSE"),
                lambda r: r["groups"][5].update(dtype="torch.float16"),
            ]
        )
    else:
        assert raw["groups"][0].keys() == {"layer_names", "spec_type", "block_size", "page_size_bytes"}
    for edit in edits:
        record["raw_cache_config"] = copy.deepcopy(raw)
        edit(record["raw_cache_config"])
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _runtime.nixl_worker_observations(json.dumps([record]))


@pytest.mark.parametrize(
    "value,states,accepted",
    [
        (-(1 << 63), 1, True),
        ((1 << 64) - 1, 2176, False),
        (-(1 << 63) - 1, 2176, False),
        (1 << 64, 2176, False),
        (0, 1, True),
        (-1, 1, True),
        (-1, 2176, False),
        (2, 2176, False),
        (2, 1088, True),
        ("2361183241434822606849/1180591620717411303427", 2176, False),
        ("2361183241434822606849/1180591620717411303427", 1088, True),
        ("-1180591620717411303425/1180591620717411303427", 2176, False),
        ("0", 1, True),
        ("-2", 1, True),
        ("-1/3", 1, True),
        ("9223372036854775809/9223372036854775811", 2176, True),
        ("18446744073709551617/18446744073709551619", 2176, True),
        ("-18446744073709551617", 1, True),
        ("18446744073709551618/18446744073709551620", 2176, False),
        ("0/3", 2176, False),
        ("2/1", 2176, False),
        ("-0", 2176, False),
        ("+2", 2176, False),
        ("02/3", 2176, False),
        ("1e1000", 2176, False),
        ("1/0", 2176, False),
        (1.0, 2176, False),
        (True, 2176, False),
    ],
)
def test_sparse_layer_token_state_agrees_in_index_detached_and_compact_archives(tmp_path, value, states, accepted):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    campaign = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    index, label, _, _ = campaign
    resources = _import(campaign)["resources"]

    def edit(record):
        if record["kind"] == "worker":
            group = record["cache"]["groups"][4]
            layer = next(
                name for name in group["layer_names"][1:] if group["layer_specs"][name]["cache_role"] == "SPARSE"
            )
            group["layer_specs"][layer]["tokens_per_state"] = value
            # The 512-byte rows can occupy the whole page or only its unpadded prefix.
            record["cache"]["layer_tensors"][layer][0]["shape"][1] = states

    _mutate(index, edit, configuration=label, derive=False)
    if not accepted:
        _check_rejected_stock_capture(campaign, resources, "sparse MLA kernel states|complete layer spec evidence")
        return

    resources = _import(campaign)["resources"]
    _runtime.GroupedPdObservation("prefill", (resources["runtime_memory"]["provenance"], None, "auto"))
    compact = _merge_resources([resources], {}, source_references=True)
    _runtime.GroupedPdObservation("prefill", (compact["runtime_memory"]["provenance"], None, "auto"))


@pytest.mark.parametrize(
    "value,states,accepted",
    [
        (1, 4, True),
        ("18446744073709551617/18446744073709551619", 4, True),
        ("2361183241434822606849/1180591620717411303427", 4, False),
        ("2361183241434822606849/1180591620717411303427", 2, True),
        (0, 4, False),
        (0, 1, True),
    ],
)
def test_tail_cache_token_state_agrees_in_index_detached_and_compact_archives(tmp_path, value, states, accepted):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    campaign = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    index, label, _, _ = campaign
    resources = _import(campaign)["resources"]

    def edit(record):
        if record["kind"] == "worker":
            group = record["cache"]["groups"][5]
            layer = group["layer_names"][2]
            assert group["layer_classes"][layer] == "vllm.models.glm5next.common.attention.Glm5NextTailCache"
            group["layer_specs"][layer]["tokens_per_state"] = value
            shape = record["cache"]["layer_tensors"][layer][0]["shape"]
            assert shape[1:3] == [2, 4]
            shape[2] = states

    _mutate(index, edit, configuration=label, derive=False)
    if not accepted:
        _check_rejected_stock_capture(campaign, resources, "tail-cache kernel states|complete layer spec evidence")
        return
    resources = _import(campaign)["resources"]
    _runtime.GroupedPdObservation("prefill", (resources["runtime_memory"]["provenance"], None, "auto"))
    compact = _merge_resources([resources], {}, source_references=True)
    _runtime.GroupedPdObservation("prefill", (compact["runtime_memory"]["provenance"], None, "auto"))


def test_token_state_rejects_scientific_notation_before_numeric_conversion(monkeypatch):
    from fractions import Fraction

    def unexpected(*args):
        pytest.fail("an exponent reached numeric conversion")

    monkeypatch.setattr(Fraction, "__new__", unexpected)
    monkeypatch.setattr(runtime_memory, "Decimal", unexpected, raising=False)
    assert not runtime_memory._recorded_token_state("1e1000")
    assert not runtime_memory._recorded_token_state("1/2e1000")


@pytest.mark.parametrize(
    "kind,field",
    [
        ("worker", "groups"),
        ("scheduler", "num_prefill_checkpoint_blocks"),
        ("scheduler", "host_resident"),
        ("scheduler", "tokens_per_state"),
        ("scheduler", "dtype"),
        ("worker", "invalid_token_state"),
    ],
)
def test_stock_raw_groups_agree_through_indexed_import_and_compaction(tmp_path, kind, field):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    campaign = _campaign_from_fixture(tmp_path, FIXTURES / "glm53flash_vllm_0330_probe")
    path, label, _, _ = campaign
    resources = _import(campaign)["resources"]
    provenance = json.loads(resources["runtime_memory"]["provenance"])
    worker = next(a["evidence"] for a in provenance["artifacts"] if a["evidence"]["kind"] == "worker")
    mla = worker["cache"]["groups"][4]
    assert mla["spec_type"] == _V033_SPEC + "UniformTypeKVCacheSpecs"
    assert {s["cache_role"] for s in mla["layer_specs"].values()} == {"INDEXER", "SPARSE"}
    compact = _merge_resources([resources], {}, source_references=True)
    _runtime.GroupedPdObservation("prefill", (compact["runtime_memory"]["provenance"], None, "auto"))

    def edit(record):
        if record["kind"] != kind:
            return
        raw = record["raw_cache_config"]
        if field == "groups":
            del raw["groups"]
        elif field == "invalid_token_state":
            group = record["cache"]["groups"][4]
            name = next(
                name for name in group["layer_names"][1:] if group["layer_specs"][name]["cache_role"] == "SPARSE"
            )
            group["layer_specs"][name]["tokens_per_state"] = "garbage"
        elif field == "num_prefill_checkpoint_blocks":
            raw["groups"][0]["num_prefill_checkpoint_blocks"] = 0
        elif field == "host_resident":
            raw["groups"][0]["host_resident"] = True
        else:
            # The scheduler broadcasts its first concrete MLA spec to every layer in this group.
            group = record["cache"]["groups"][4]
            assert group["spec_type"] == _V033_SPEC + "MLAAttentionSpec"
            group["layer_specs"][group["layer_names"][1]][field] = 2 if field == "tokens_per_state" else "torch.float16"

    _mutate(path, edit, configuration=label, derive=False)
    with pytest.raises(
        ValueError,
        match="layer spec evidence|raw cache group"
        if field in ("invalid_token_state", "host_resident")
        else "cache group geometry disagrees"
        if field in ("tokens_per_state", "dtype")
        else _RAW,
    ):
        _import(campaign)
    provenance["observations_index"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for artifact in provenance["artifacts"]:
        data = (path.parent / artifact["path"]).read_bytes()
        artifact.update(evidence=json.loads(data), sha256=hashlib.sha256(data).hexdigest())
        if artifact["evidence"]["kind"] == kind:
            with pytest.raises(ValueError, match="kv_cache_bytes"):
                _runtime.nixl_worker_observations(json.dumps([artifact["evidence"]]))
    saved = resources["runtime_memory"]["provenance"] = json.dumps(provenance)
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.GroupedPdObservation("prefill", (saved, None, "auto"))
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _merge_resources([resources], {}, source_references=True)


@pytest.mark.parametrize(
    ("layout", "edit", "condition"),
    [
        ("attention", None, 1),
        ("mamba_hybrid", None, 2),
        ("block_outer_short", None, 3),
        ("kernel_view", None, 3),
        ("glm_tp4", _attention_without_mla, 4),
        ("glm_tp4", _other_state_dtype, 5),
    ],
    ids=["attention", "mamba_hybrid", "block_outer_short", "kernel_view", "attention_without_mla", "other_state_dtype"],
)
def test_import_of_a_record_outside_the_conditions_is_complete_and_gives_the_reason(tmp_path, layout, edit, condition):
    path, launches = observation_fixture(tmp_path, layout=layout)
    if edit is not None:
        _mutate(path, edit)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("complete", [])
    assert all("transfer_bytes_per_block" not in group for group in result["resources"]["cache_groups"])
    assert result["transfer_bytes_reason"] == _TRANSFER_REFUSALS[condition - 1]
    # The reason is no part of the provenance, which a finalized session compares byte for byte.
    assert "transfer_bytes" not in result["resources"]["runtime_memory"]["provenance"]


@pytest.mark.parametrize("moved", ["dp_rank_1", "decode_phase"])
def test_import_of_ranks_that_give_different_values_is_complete_and_gives_the_reason(tmp_path, moved):
    # One Mamba group lies 4,096 bytes further in its block row in the worker records of DP rank 1, or in those of the
    # decode phase, which runs with prefix caching too, so the ranks or the phases give different values. The import
    # compares the allocations inside one engine core only: the TP workers of one get the same tensors
    # (vLLM 0.33.0 v1/core/kv_cache_planning.py:1505-1508, :1583-1595, :1620-1628). The DP row is a built difference
    # between two engine cores that tests how the writer handles values that differ, not a record of one launch.
    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    if moved == "dp_rank_1":
        move = _shift_group(3)
        _mutate(path, lambda record: move(record) if record["dp_rank"] == 1 else None)
    else:
        move = _shift_group(3)
        _mutate(path, lambda record: move(record) if record["phase"] == "decode" else None)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("complete", [])
    assert all("transfer_bytes_per_block" not in group for group in result["resources"]["cache_groups"])
    assert result["transfer_bytes_reason"] == runtime_observations._TRANSFER_VALUES_DIFFER


def test_import_of_values_that_do_not_cover_each_cache_group_is_complete_and_gives_the_reason(tmp_path, monkeypatch):
    # With every cache shape let through, the records of one MLA group give a region table without groups.
    monkeypatch.setattr(runtime_observations, "_transfer_shape_refusal", lambda cache, runtime_version: None)
    path, launches = observation_fixture(tmp_path, layout="kernel_view")
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("complete", [])
    assert all("transfer_bytes_per_block" not in group for group in result["resources"]["cache_groups"])
    assert result["transfer_bytes_reason"] == _TRANSFER_EVIDENCE_GAP


def _without_prefix_caching(cache):
    cache["prefix_caching"]["enable_prefix_caching"] = False


@pytest.mark.parametrize(
    ("edits", "expected"),
    [
        ((_without_prefix_caching, _storage_beyond_the_block_rows), _TRANSFER_REFUSALS[5]),
        ((_storage_beyond_the_block_rows,), _TRANSFER_REFUSALS[1]),
        ((), runtime_observations._TRANSFER_LAYOUT_REFUSAL),
        ((_plain, _without_prefix_caching), _TRANSFER_REFUSALS[0]),
    ],
    ids=["no_prefix_caching_and_a_storage_tail", "a_storage_tail", "live_record", "no_hybrid_evidence"],
)
def test_transfer_outcome_of_a_record_without_prefix_caching_is_the_phase_text(edits, expected):
    # The merge of a role takes its value from the records of the phases with prefix caching alone, so a record of a
    # phase without prefix caching gives the phase text before the other conditions, after the text of condition 1.
    cache = _live_worker_caches()[0]
    for edit in edits:
        edit(cache)
    assert runtime_observations._transfer_outcome(cache, "0.33.0") == expected


def _shorter_block_rows(record):
    """Space the block rows of a glm_tp4 worker record one indexer kernel page closer, with its views.

    The pages of every layer still fit in the shorter row, so the import accepts the record, and its storage keeps a
    tail after the last row: the record is outside condition 2.
    """
    if record["kind"] != "worker":
        return
    cache = record["cache"]
    stride = 13_512_576  # 3,199 indexer kernel pages of 4,224 bytes, one page less than the pool page
    for allocation in cache["tensor_allocations"]:
        allocation["block_stride"] = stride
    for entries in cache["layer_tensors"].values():
        for view in entries:
            if view["kernel_block_stride"]:
                view["kernel_block_stride"] = stride // view["stride_bytes"][0]
                view["shape"][0] = (cache["num_blocks"] - 1) * view["kernel_block_stride"] + 17
            else:
                view["stride_bytes"][0] = stride


def test_import_takes_the_transfer_bytes_from_prefill_when_decode_without_prefix_caching_has_a_storage_tail(tmp_path):
    # The decode phase runs without prefix caching, and its block rows leave a tail in the storage, so its records
    # are outside condition 2. They do not change the value, which the prefill phase with prefix caching gives.
    path, launches = observation_fixture(tmp_path, layout="glm_tp4", decode_prefix_caching=False)
    _mutate(path, lambda record: _shorter_block_rows(record) if record["phase"] == "decode" else None)
    result = validate_observations(path, launches)["tp2"]
    assert (result["status"], result["diagnostics"]) == ("complete", [])
    assert [group["transfer_bytes_per_block"] for group in result["resources"]["cache_groups"]] == LIVE_TRANSFER_BYTES
    assert "transfer_bytes_reason" not in result


def test_import_of_a_decode_phase_without_prefix_caching_gives_the_phase_text(tmp_path):
    # The mamba_hybrid records are outside condition 2 too. A phase without prefix caching gives the phase text first.
    path, launches = observation_fixture(tmp_path, layout="mamba_hybrid", decode_prefix_caching=False)
    attempt_id = json.loads(path.read_text())["configurations"]["tp2"]["active_attempt_id"]
    decode = runtime_observations.validate_observation_phase(
        path, "tp2", launches["tp2"], phase="decode", attempt_id=attempt_id
    )
    assert (decode["status"], decode["diagnostics"]) == ("complete", [])
    assert decode["transfer_bytes_reason"] == _TRANSFER_REFUSALS[5]


@pytest.mark.unit
def test_detached_selection_rejects_conflicting_rank_transfer_vectors(tmp_path):
    from aisim import _runtime

    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    move = _shift_group(3)
    _mutate(path, lambda record: move(record) if record["dp_rank"] == 1 else None)
    result = validate_observations(path, launches)["tp2"]
    resources = result["resources"]
    evidence = (resources["runtime_memory"]["provenance"], None, "auto")
    groups = resources["cache_groups"]
    _runtime.GroupedPdObservation("prefill", evidence, groups=json.dumps(groups))
    for widths in (LIVE_TRANSFER_BYTES, [18_452_480] * 4 + [30_889_344, 1_204_352]):
        declared = [{**group, "transfer_bytes_per_block": width} for group, width in zip(groups, widths, strict=True)]
        with pytest.raises(ValueError, match="transfer_bytes_per_block"):
            _runtime.GroupedPdObservation("prefill", evidence, groups=json.dumps(declared))
