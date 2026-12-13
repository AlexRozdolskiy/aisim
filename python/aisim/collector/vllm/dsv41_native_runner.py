# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure native vLLM V4.1 components while serving real text requests.

The engine is vLLM's offline ``LLM`` with the recipe's flags; the TP workers run the
production model. Each worker gets CUDA-event wrappers around the same component
boundaries the SOL graph prices, through ``collective_rpc``. Nothing here replaces a kernel
or rebuilds attention metadata: the workloads are real prompts (prefix state comes from the
engine's own prefix cache) and every row records the callable that ran.

Source pin: vllm v0.33.0 (4ba787ec) ``vllm/models/deepseek_v41``:
- attention: ``attention.py`` ``DeepseekV4Attention.forward`` (class chosen by
  ``nvidia/model.py:_select_dsv4_attn_cls``).
- mHC: ``nvidia/model.py`` calls ``mhc_pre_delayed_tilelang`` / ``mhc_pre_delayed_overlap``,
  ``mhc_shifted_post_pre`` and ``mhc_post_tilelang`` by module-level name.
- Engram: ``common/engram.py`` ``ParallelEngramEmbedding.lookup`` (this rank's heads, host table
  over UVA, BF16 out), ``wkv`` (``ColumnParallelLinear`` with ``gather_output=True``), and the
  fused gate kernel ``_fused_engram_post_wkv_kernel``. The head all-gather and the ``wkv``
  output gather are separate collectives the model prices as NCCL ops, so both stay outside the
  timed intervals.
- Dsv41Linear: the shared-expert ``gate_up_proj`` and ``down_proj`` linears.
CUDA graphs are off, so every interval is eager (``used_cuda_graph`` False).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from collector.sglang.dsv41_workloads import coordinates

MODEL_PATH = "deepseek-ai/DeepSeek-V4.1-Flash"
DECODER_LAYER = "DeepseekV4DecoderLayer"
ENGINE_READY_LOG = "dsv41: engine ready"
MHC_FUNCTIONS = ("mhc_pre_delayed_tilelang", "mhc_pre_delayed_overlap", "mhc_shifted_post_pre", "mhc_post_tilelang")
SOURCE_FILES = ("nvidia/model.py", "attention.py", "common/engram.py")
# The recipes of the three measured cells (INFERENCEX flags of the V4.1 decision): H200 uses the
# FlashMLA sparse backend with the SM90 fp8_ds_mla records; B300 uses FlashInfer sparse MLA with
# fp8 KV and an MXFP4 indexer cache. Engram tables are host-offloaded on both (EngramConfig
# default); B300 also uses transparent huge pages.
HOPPER_FLAGS = {
    "attention_config": {"backend": "FLASHMLA_SPARSE_DSV41"},
    "kv_cache_dtype": "auto",
    "block_size": 64,
    "engram_config": {"cpu_offload": True},
}
BLACKWELL_FLAGS = {
    "attention_config": {"backend": "FLASHINFER_MLA_SPARSE_DSV41", "indexer_kv_dtype": "mxfp4"},
    "kv_cache_dtype": "fp8",
    "block_size": 128,
    "engram_config": {"cpu_offload": True, "use_thp": True},
}


def serving_flags(sm_version: int) -> dict:
    """The engine flags of the recipe that serves this SM (90, 100 or 103)."""
    if sm_version == 90:
        return dict(HOPPER_FLAGS)
    if sm_version in (100, 103):
        return dict(BLACKWELL_FLAGS)
    raise ValueError(f"no V4.1 vLLM recipe for SM{sm_version}")


def dispatch_label(module, method: str) -> str:
    """The callable that ran, with the quantization method that owns a linear's kernel."""
    quant = getattr(module, "quant_method", None)
    suffix = "" if quant is None else f"/{type(quant).__module__}.{type(quant).__name__}"
    return f"{type(module).__module__}.{type(module).__name__}.{method}{suffix}"


def source_sha256(vllm_root: Path) -> str:
    """Hash of the model, attention and Engram sources the components run (relative paths included)."""
    digest = hashlib.sha256()
    for name in SOURCE_FILES:
        digest.update(name.encode())
        digest.update((vllm_root / "models" / "deepseek_v41" / name).read_bytes())
    return digest.hexdigest()


def select_entries(manifest: dict, phase: str) -> dict:
    """(component, geometry) -> the first layer that carries it: one measured owner per physical key.

    Layers 0 and 1 are skipped for mHC: layer 0 has the embedding-broadcast entry and layer 1 the
    first predecessor-fused site, neither of which repeats on a normal layer.
    """
    selected = {}
    for entry in manifest["phases"][phase]:
        if entry["component"] == "mhc" and entry["layer"] < 2:
            continue
        selected.setdefault((entry["component"], entry["geometry"]), entry["layer"])
    return selected


def rows_from_events(events, manifest, phase, batch, query, prefix, real_kv) -> list[dict]:
    """Group timed events by physical key and build the measurement rows.

    ``events`` holds (entry, elapsed_ms, witness) triples.
    """
    grouped: dict = {}
    for entry, elapsed, witness in events:
        value = grouped.setdefault((entry["component"], entry["geometry"]), [0.0, set()])
        value[0] += elapsed
        value[1].add(witness)
    rows = []
    for (component, geometry_json), (latency, sources) in grouped.items():
        geometry = json.loads(geometry_json)
        b, p, x = coordinates(component, geometry, phase, batch, query, prefix)
        rows.append(
            {
                "component": component,
                "geometry": geometry_json,
                "batch_size": b,
                "prefix": p,
                "x": x,
                "latency": latency,
                "kernel_source": "+".join(sorted(sources)),
                "measurement_scope": "local_compute",
                "used_cuda_graph": False,
                "sample_count": 1,
                "kv_seed_regime": "real_kv" if component == "attention" and (real_kv or p > 0) else "n/a",
            }
        )
    return rows


class _TimedKernel:
    """Wraps a Triton kernel so ``kernel[grid](...)`` is timed like a method."""

    def __init__(self, recorder, kernel, layer_of, component):
        self._recorder, self._kernel, self._layer_of, self._component = recorder, kernel, layer_of, component

    def __getitem__(self, grid):
        launch = self._kernel[grid]
        return lambda *args, **kwargs: self._recorder.timed(
            self._layer_of(),
            self._component,
            f"{self._kernel.__module__}.{self._kernel.fn.__name__}",
            launch,
            args,
            kwargs,
        )


class ComponentRecorder:
    """CUDA-event intervals of one TP rank, keyed by the manifest's native operations."""

    def __init__(self, model, manifest):
        import torch

        self.torch = torch
        self.manifest = manifest
        self.active = False
        self.forward = -1  # index of the engine step inside the current request: 0 prefill, k decode
        self.layer_id = None
        self.events: list = []
        self.schedule: list = []  # scheduler view of each recorded engine step (observation only, never timed)
        layers = [m for m in model.modules() if type(m).__name__ == DECODER_LAYER]
        if len(layers) != 40:
            raise RuntimeError(f"expected 40 actual text decoder layers, got {len(layers)}")
        self.selected = {phase: select_entries(manifest, phase) for phase in manifest["phases"]}
        for layer_id, layer in enumerate(layers):
            self._wrap_layer(layer, layer_id)
        self._wrap_mhc(sys.modules[type(layers[0]).__module__])

    @property
    def phase(self):
        return self.phase_of(self.forward)

    @staticmethod
    def phase_of(forward):
        return "context" if forward == 0 else "generation"

    def entries(self, layer_id, component, selector=None, forward=None):
        phase = self.phase_of(self.forward if forward is None else forward)
        selected = self.selected[phase]
        return [
            entry
            for entry in self.manifest["phases"][phase]
            if entry["layer"] == layer_id
            and entry["component"] == component
            and (selector is None or selector in entry["name"])
            and selected.get((component, entry["geometry"])) == layer_id
        ]

    def timed(self, layer_id, component, witness, call, args, kwargs, selector=None, ahead=False):
        # ``ahead``: the call runs before the decoder layers of its step, while ``forward`` still counts the
        # previous step (layer 0 advances it), so the event belongs to the step that follows.
        forward = self.forward + 1 if ahead else self.forward
        entries = self.entries(layer_id, component, selector, forward) if self.active else []
        if not entries:
            return call(*args, **kwargs)
        start, end = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True)
        start.record()
        result = call(*args, **kwargs)
        end.record()
        self.events.append((forward, entries[0], start, end, witness))
        return result

    def _wrap_method(self, module, method, layer_id, component, selector=None, ahead=False):
        original = getattr(module, method)
        witness = dispatch_label(module, method)

        def wrapped(*args, **kwargs):
            return self.timed(layer_id, component, witness, original, args, kwargs, selector, ahead)

        setattr(module, method, wrapped)

    def _wrap_layer(self, layer, layer_id):
        forward = layer.forward

        def entered(*args, **kwargs):
            self.layer_id = layer_id
            if layer_id == 0 and self.active:
                self.forward += 1
            return forward(*args, **kwargs)

        layer.forward = entered
        # Attention: forward includes the output projection; the output reduction is deferred into
        # the mHC all-reduce by the layer (fuse_mhc_all_reduce) and is priced as NCCL.
        self._wrap_method(layer.attn, "forward", layer_id, "attention")
        shared = getattr(layer.ffn, "shared_experts", None)
        if shared is None or getattr(layer.ffn.experts, "has_fused_shared_experts", False):
            raise RuntimeError("shared experts are fused into the routed MoE; no separate Dsv41Linear to time")
        self._wrap_method(shared.gate_up_proj, "forward", layer_id, "linear", "gate_up")
        self._wrap_method(shared.down_proj, "forward", layer_id, "linear", "ffn2")
        engram = getattr(layer, "engram", None)
        if engram is not None:
            embed = engram.embed_tokens
            if not getattr(embed, "cpu_offload", False):
                raise RuntimeError("Engram tables must be host-offloaded for the vLLM recipes")
            # The lookup runs before the decoder layers of its step (the model stages every Engram layer's rows first).
            self._wrap_method(embed, "lookup", layer_id, "engram", ahead=True)
            # Only the local GEMM; ColumnParallelLinear's gather_output all-gather stays outside.
            self._wrap_method(engram.wkv.quant_method, "apply", layer_id, "engram")

    def _wrap_mhc(self, model_module):
        for name in MHC_FUNCTIONS:
            original = getattr(model_module, name, None)
            if original is None:
                continue
            witness = f"{original.__module__}.{getattr(original, '__qualname__', name)}"

            def wrapped(*args, __original=original, __witness=witness, **kwargs):
                return self.timed(self.layer_id, "mhc", __witness, __original, args, kwargs)

            setattr(model_module, name, wrapped)
        # The Engram gate is a Triton kernel launched by Engram.forward; time that launch alone.
        from vllm.models.deepseek_v41.common import engram as engram_module

        kernel = engram_module._fused_engram_post_wkv_kernel
        engram_module._fused_engram_post_wkv_kernel = _TimedKernel(self, kernel, lambda: self.layer_id, "engram")

    def note_schedule(self, scheduler_output):
        """One entry per engine step of the recorded request: the token count the scheduler gave each request.

        Called from the worker's ``execute_model`` before the step runs, outside every timed interval. A request
        scheduled for the first time is a prefill; a cached one is a decode (one token) or a prefill chunk.
        """
        counts = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        if not counts:
            return
        new = {request.req_id for request in (getattr(scheduler_output, "scheduled_new_reqs", None) or ())}
        self.schedule.append(
            {
                "tokens": sum(int(n) for n in counts.values()),
                "requests": [
                    [str(rid), int(n), "prefill" if rid in new else "decode" if int(n) == 1 else "continue"]
                    for rid, n in counts.items()
                ],
            }
        )

    def drain_schedule(self):
        schedule, self.schedule = self.schedule, []
        return schedule

    def drain(self, batch, query, prefix):
        """Rows of the recorded request: step 0 is the prefill, step k the k-th decode forward."""
        self.torch.cuda.synchronize()
        by_forward: dict = {}
        for forward, entry, start, end, witness in self.events:
            by_forward.setdefault(forward, []).append((entry, start.elapsed_time(end), witness))
        self.events.clear()
        rows = []
        for forward, events in sorted(by_forward.items()):
            if forward == 0:
                rows += rows_from_events(events, self.manifest, "context", batch, query, prefix, bool(prefix))
            else:
                # The k-th decode forward reads the prompt plus k - 1 generated tokens before itself.
                rows += rows_from_events(
                    events, self.manifest, "generation", batch, 1, batch_total(query, prefix) + forward - 1, True
                )
        return rows


def batch_total(query: int, prefix: int) -> int:
    return query + prefix


# vLLM runs collective_rpc callables in spawned workers, and this file runs as __main__, so each shipped
# function is pickled by value with its own copy of the module globals: a global set by one call is invisible
# to the next. The recorder therefore lives on the worker object (``_dsv41_recorder``), which persists.
def install_recorder(worker, manifest_json: str) -> int:
    """collective_rpc target: wrap the worker's model and return its TP rank."""
    from vllm.distributed import get_tensor_model_parallel_rank

    recorder = ComponentRecorder(worker.model_runner.get_model(), json.loads(manifest_json))
    worker._dsv41_recorder = recorder
    original = worker.execute_model  # the engine calls it by name on this object, so an instance attribute wins

    def execute_model(scheduler_output, *args, **kwargs):
        if recorder.active:
            recorder.note_schedule(scheduler_output)
        return original(scheduler_output, *args, **kwargs)

    worker.execute_model = execute_model
    return get_tensor_model_parallel_rank()


def set_recording(worker, active: bool) -> None:
    recorder = getattr(worker, "_dsv41_recorder", None)
    if recorder is None:
        raise RuntimeError("no recorder on this worker: install_recorder has not run in this process")
    recorder.active = active
    recorder.forward = -1
    if active:
        recorder.schedule.clear()


def drain_rows(worker, batch: int, query: int, prefix: int) -> dict:
    from vllm.distributed import get_tensor_model_parallel_rank

    recorder = getattr(worker, "_dsv41_recorder", None)
    if recorder is None:
        raise RuntimeError("no recorder on this worker: install_recorder has not run in this process")
    rows = recorder.drain(batch, query, prefix)
    return {"tp_rank": get_tensor_model_parallel_rank(), "rows": rows, "schedule": recorder.drain_schedule()}


def build_engine(options, flags: dict, replay: bool):
    from vllm import LLM

    longest = max(options.lengths) + max(options.prefixes) + options.decode_steps + 8
    return LLM(
        model=options.model_path,
        tensor_parallel_size=options.tp_size,
        enforce_eager=True,
        enable_prefix_caching=True,
        swa_bounded_replay=replay,
        max_model_len=longest,
        max_num_seqs=max(options.batches),
        max_num_batched_tokens=max(4096, longest * max(options.batches)),
        kv_cache_dtype=flags["kv_cache_dtype"],
        block_size=flags["block_size"],
        attention_config=flags["attention_config"],
        engram_config=flags["engram_config"],
    )


def run(options) -> None:
    import vllm
    from vllm import SamplingParams

    manifest = json.loads(Path(options.manifest).read_text())
    replay = manifest["execution_profile"] == "decoder_bounded"
    sm = int(options.sm_version)
    llm = build_engine(options, serving_flags(sm), replay)
    ranks = llm.collective_rpc(install_recorder, args=(json.dumps(manifest),))
    if sorted(ranks) != list(range(options.tp_size)):
        raise RuntimeError("recorder did not install on every TP rank")
    print(ENGINE_READY_LOG, flush=True)  # watched by the collector (autotune miss limit); no engine effect
    tokens = [int(t) for t in json.loads(Path(options.prompt_file).read_text())]
    provenance = {
        "source_sha256": source_sha256(Path(vllm.__file__).parent),
        "config_sha256": manifest["config_sha256"],
        "runtime_digest": options.runtime_digest,
        "execution_profile": manifest["execution_profile"],
    }
    output = Path(options.output)
    handles = {rank: (output / f"rank-{rank}.jsonl").open("w") for rank in range(options.tp_size)}
    # The scheduler's view of each recorded request (token count per request per engine step); read by the
    # aggregator only to explain excluded requests. Observational: nothing here reaches the engine.
    schedules = (
        {}
        if options.no_schedule_log
        else {rank: (output / f"schedule-rank-{rank}.jsonl").open("w") for rank in range(options.tp_size)}
    )
    invocation = 0
    generate = {"temperature": 0.0, "ignore_eos": True}
    for batch in options.batches:
        for prefix in options.prefixes:
            for query in options.lengths:
                total = prefix + query
                if total + options.decode_steps + 1 > len(tokens):
                    raise ValueError("prompt file is shorter than the longest planned request")
                prompts = [{"prompt_token_ids": tokens[:total]} for _ in range(batch)]
                for sample in range(options.warmup + options.iterations):
                    llm.reset_prefix_cache()
                    if prefix:
                        # Seed the prefix cache: the measured request then extends cached KV.
                        llm.generate(
                            [{"prompt_token_ids": tokens[:prefix]} for _ in range(batch)],
                            SamplingParams(max_tokens=1, **generate),
                            use_tqdm=False,
                        )
                    llm.collective_rpc(set_recording, args=(True,))
                    llm.generate(
                        prompts, SamplingParams(max_tokens=1 + options.decode_steps, **generate), use_tqdm=False
                    )
                    llm.collective_rpc(set_recording, args=(False,))
                    results = llm.collective_rpc(drain_rows, args=(batch, query, prefix))
                    invocation += 1
                    if sample < options.warmup:
                        continue
                    for result in results:
                        for row in result["rows"]:
                            row.update(provenance, sample=sample, invocation=invocation, tp_rank=result["tp_rank"])
                            handles[result["tp_rank"]].write(json.dumps(row, sort_keys=True) + "\n")
                        if result["tp_rank"] in schedules:
                            entry = {"sample": sample, "invocation": invocation, "tp_rank": result["tp_rank"]}
                            entry["forwards"] = result["schedule"]
                            schedules[result["tp_rank"]].write(json.dumps(entry, sort_keys=True) + "\n")
    for handle in [*handles.values(), *schedules.values()]:
        handle.close()
    (output / "COMPLETE").write_text("ok\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--runtime-digest", required=True)
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tp-size", type=int, required=True)
    parser.add_argument("--sm-version", type=int, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", required=True)
    parser.add_argument("--prefixes", type=int, nargs="+", required=True)
    parser.add_argument("--batches", type=int, nargs="+", required=True)
    parser.add_argument("--decode-steps", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--no-schedule-log", action="store_true", help="do not write the per-step scheduler log")
    options = parser.parse_args()
    if options.warmup < 0 or options.iterations < 1 or options.decode_steps < 0:
        raise ValueError("warmup/decode steps must be nonnegative and iterations positive")
    if any(Path(options.output).glob("rank-*.jsonl")) or (Path(options.output) / "COMPLETE").exists():
        raise RuntimeError("output has prior raw records; use a fresh attempt directory")
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # collective_rpc ships callables
    run(options)


if __name__ == "__main__":
    main()
