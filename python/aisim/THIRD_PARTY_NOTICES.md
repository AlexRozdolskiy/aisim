<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Third-Party Notices

AISim contains source material derived from the projects identified below.
These notices apply only to the identified third-party material. Dependencies
installed separately by package managers are governed by the license material
distributed with those packages.

Unless otherwise stated, AISim file paths in this document are relative
to `python/aisim/` in the repository source tree.

AISim no longer distributes model-configuration files. Every file that earlier releases
shipped under `src/aisim_core/model_configs/`, including the provenance notes next to
them, was removed from the source tree and the wheel; AISim retrieves a model's
configuration from that model's own Hugging Face repository instead. The two
Qwen3.8-Flash-Next files were on the `main` branch only and in no release. Two notes,
`GLM53FLASH_PROVENANCE.md` and `QWEN38_FLASH_NEXT_PROVENANCE.md`, moved to
`src/aisim_core/sdk/models/`: the first holds the license text for the GLM-5.3-Flash
analytical model, which is still distributed, and the second records what the
Qwen3.8-Flash-Next model was built against. The notices for
those files are retained conservatively for historical attribution. Where a notice
refers to a file in that directory, it describes those earlier releases. A retained
notice does not mean that a configuration is still packaged: the repository-root
`scripts/ci/bundled_configs.json` inventory, which CI checks the source tree and the
wheel against, lists none.

## TensorRT-LLM Nemotron Shortcut collector boundaries

`collector/trtllm/collect_gdp.py`, `collect_nvsa_module.py`, and
`collect_nemotron_shortcut_moe.py` adapt invocation and synthetic cache setup
from NVIDIA TensorRT-LLM at commit
`4b604a2ad76358492413c6e04c6cb436a5d03d79`, including
`tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/{gdp,indexer,moe}.py`,
`nvfp4__sm_10x__default/ops.py`, and
`tests/unittest/_torch/modeling_v2/attention/test_modeling_v2_thop_attention.py`:
https://github.com/NVIDIA/TensorRT-LLM/tree/4b604a2ad76358492413c6e04c6cb436a5d03d79

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under Apache-2.0; the full license is included here as `LICENSE`.
Modified for AISim's standalone per-operator timing and parquet rows. Serving
implementations are imported from the pinned runtime, not vendored.

## NVIDIA Agent Skills CI request workflow

The repository-root `.github/workflows/request-nvskills-ci.yml` is a modified
copy of `.github/workflows/request-nvskills-ci.yml` in NVIDIA/skills at immutable
commit `bdc6bf92f4f76c741f0d499415f75c2ee7ceab6f`.

Upstream source:
https://github.com/NVIDIA/skills/blob/bdc6bf92f4f76c741f0d499415f75c2ee7ceab6f/.github/workflows/request-nvskills-ci.yml

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under Apache-2.0, as specified for source code in the upstream README.
Upstream license:
https://github.com/NVIDIA/skills/blob/bdc6bf92f4f76c741f0d499415f75c2ee7ceab6f/LICENSE-APACHE

The full Apache-2.0 license text is included here as `LICENSE`. The pinned
upstream source has no separate NOTICE file on this workflow's ancestor paths.
Modified for AISim by adding SPDX/provenance headers and pinning the reusable
workflow reference to the same immutable commit instead of `main`, and by
disabling default token permissions while retaining the request job's explicit
read scopes.

## SGLang Kimi K3.1 native module contract

`collector/sglang/collect_kimi_k31_dsa_v1.py` adapts the native batch/request
lifecycle from `python/sglang/benchmark/one_batch.py` and the attention
observation boundary from `python/sglang/srt/models/kimi_k3.py`. Decode history
continuation also follows `python/sglang/srt/managers/schedule_batch.py`,
`python/sglang/srt/mem_cache/common.py`, and
`python/sglang/srt/mem_cache/allocation.py` at the same revision. The image
identifies the upstream repository as `radixark/sglang-k31`, commit
`afcd7d6b487a9cbe73e25941971b4cc107e6f9ae`; that GitHub repository is not
publicly accessible. The immutable source is embedded in the official
[`lmsysorg/sglang` image](https://hub.docker.com/r/lmsysorg/sglang/tags?name=dev-kimi-k31-pro) index
`sha256:67fc77d1cbe67de27ca54d874c82757a4844743fea899ea7d0df547e30c2c391`,
whose `.k31-source-commit` records that revision. The aarch64 model implementation
is byte-identical to the public SGLang file at
https://github.com/sgl-project/sglang/blob/e086da8aa1b675a61e08cc09c9aa940a7f66f490/python/sglang/srt/models/kimi_k3.py.

Copyright 2023-2024 SGLang Team; Copyright 2023-2026 SGLang Team and
contributors (runtime overrides). Apache-2.0; the license text is included
at repository root as `LICENSE`. No applicable upstream
NOTICE file was present in the inspected source. Modified by NVIDIA: retain
the native model/batch builders, reduce the untimed model to one layer,
observe gated attention with CUDA events, and emit AISimulate DSA rows.
Complete decode history is built through bounded native request continuations;
the timed decode boundary remains unchanged.
The serving implementation is imported from the runtime, not vendored.

The gated-module and physical KV-layout accounting in
`src/aisim_core/sdk/models/kimi_k3.py`, repository-root
`crates/core/src/perfmodel/operators/dsa.rs`,
`crates/core/src/perfmodel/perf_database/dsa.rs`,
`docs/perf-model/configuration.md`, and `docs/perf-model/models/kimi-k31.md`
describes and independently models the same native attention boundary and
`python/sglang/srt/mem_cache/memory_pool.py` layout and
`python/sglang/srt/arg_groups/overrides.py` runtime restrictions at that revision.
The analytical equations and hand-derived regression vectors are original
AISimulate work. No Kimi K3.1 checkpoint config, weights, or checkpoint Python
source is redistributed by this change.

## SGLang v0.5.22 HiCache residency and merged backups

The merged backup submission in repository-root
`crates/core/src/engine/host_offload/tier.rs`, host-backed radix residency in
`crates/core/src/engine/cache/{radix_cache.rs,radix_cache/hicache.rs}`,
the controller in `crates/core/src/engine/kv_manager/{sglang_backend.rs,sglang_backend/hicache.rs}`,
admission and transfer timing in `crates/core/src/engine/scheduler/sglang/{core.rs,decode.rs,host_loop.rs,policy.rs,prefill.rs,tests.rs}`,
the offline scenarios in `crates/core/tests/sglang_fidelity.rs`,
the descriptions in `docs/replay/engine/kv-cache.md`, and their
regression tests are modified behavioral adaptations of
`python/sglang/srt/mem_cache/l2_transfer.py` and
`python/sglang/srt/mem_cache/unified_radix_cache.py` and
`python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py`, and
`python/sglang/srt/managers/schedule_policy.py` in SGLang
v0.5.22 at commit `baa9befa381511cd4d56f83980951e5a45fffc6d`:
https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d

Copyright 2023-2026 SGLang Team. Licensed under Apache-2.0; the upstream
license is at the pinned repository's `LICENSE`, and the full license is
included here as `LICENSE`. Modified for AISim's private FIFO transfer lane
and discrete-event acknowledgements. No serving implementation is vendored.

## SGLang v0.5.22 data-parallel token budgets

Token-budget selection and snapshot refresh in repository-root
`crates/core/src/replay/core/{mod.rs,round_robin.rs}`,
`crates/core/src/replay/{disagg.rs,replayer.rs}`,
`crates/core/src/replay/components/engine.rs`,
`crates/core/src/engine/scheduler/rank.rs`,
`crates/core/src/engine/scheduler/sglang/{core.rs,tests.rs}`,
`tests/test_sglang_pd_replay.py`, and the descriptions in
`docs/replay/engine/workers.md` and `docs/adapters/native-composition.md`
are modified behavioral adaptations of SGLang v0.5.22 at commit
`baa9befa381511cd4d56f83980951e5a45fffc6d`:
https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d

Original paths: `python/sglang/srt/managers/data_parallel_controller.py` and
`python/sglang/srt/managers/scheduler_components/{load_inquirer.py,pool_stats_observer.py}`.
Copyright 2023-2024 SGLang Team. Licensed under Apache-2.0; the upstream
license is at the pinned repository's `LICENSE`, and the full license is
included here as `LICENSE`. Modified for deterministic virtual time and
settled-pass snapshots instead of shared-memory reads. No serving code is vendored.

## SGLang v0.5.21 sliding-window prefix reuse

The sliding-window (SWA) prefix marks, page grid, and pool bound in repository-root
`crates/core/src/engine/cache/radix_cache.rs`, their sizing in
`crates/core/src/engine/kv_manager/{sglang_backend.rs,sglang_backend/hicache.rs}`,
the finish boundary in `crates/core/src/engine/scheduler/sglang/{decode.rs,tests.rs}`,
the lowering in `python/aisim/src/aisim/compiler.py`, the descriptions in
`docs/replay/engine/kv-cache.md`, `tests/test_sglang_pd_replay.py`, and their
regression tests are modified
behavioral adaptations of
`python/sglang/srt/mem_cache/unified_cache/components/swa.py` in SGLang
v0.5.21 at commit `e00930c5489053f26d86b179cee0d087f846acbb`:
https://github.com/sgl-project/sglang/tree/e00930c5489053f26d86b179cee0d087f846acbb

Copyright 2023-2026 SGLang Team. Licensed under Apache-2.0; the upstream
license is at the pinned repository's `LICENSE`, and the full license is
included here as `LICENSE`. Modified for AISim's page-hash radix cache,
least-recently-used page bound, and synthetic replay outputs. No serving
implementation is vendored.

## SGLang v0.5.22 cache-salt namespaces

The cache-salt behavior in repository-root
`crates/core/src/engine/common/hashing.rs`,
`crates/core/src/engine/common/protocols.rs`,
`crates/core/src/engine/protocol.rs`,
`crates/core/src/engine/kv_manager/sglang_backend.rs`,
`crates/core/src/engine/scheduler/sglang/request.rs`,
`crates/core/src/engine/scheduler/sglang/tests.rs`,
`crates/core/src/replay/{protocol.rs,spec.rs,replayer.rs}`,
`crates/core/src/replay/loadgen/{types.rs,tests.rs}`,
`crates/core/tests/replay_cache_salt.rs`,
`docs/replay/engine/kv-cache.md`, and the inline request normalization in
`src/aisim/traffic.py` and repository-root `tests/test_traffic.py`
is a modified behavioral adaptation of SGLang v0.5.22 at commit
`baa9befa381511cd4d56f83980951e5a45fffc6d`:
https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d

Upstream paths: `python/sglang/srt/managers/io_struct.py`,
`python/sglang/srt/managers/schedule_batch.py`,
`python/sglang/srt/managers/schedule_policy.py`, and
`python/sglang/srt/mem_cache/{radix_cache.py,utils.py,events.py}`.
Copyright 2023-2024 SGLang Team. Licensed under Apache-2.0; the upstream
license is at the pinned repository's `LICENSE`, and the full license is
included here as `LICENSE`. Modified for AISim's native request lifecycle,
replay, and XXH3 page/sequence identities. No serving code is vendored;
the hashes model namespace isolation rather than SGLang's SHA256 encoding.

## SGLang v0.5.22 computed KV and finish boundaries

The output/committed-KV bookkeeping and regression cases in repository-root
`crates/core/src/engine/scheduler/sglang/{decode.rs,request.rs,tests.rs}` and
the descriptions in `docs/replay/engine/workers.md` are modified behavioral
adaptations of SGLang v0.5.22 at immutable commit
`baa9befa381511cd4d56f83980951e5a45fffc6d`.

Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d

Original paths: `python/sglang/srt/managers/{schedule_batch.py,scheduler.py}`,
`python/sglang/srt/managers/scheduler_components/batch_result_processor.py`,
`python/sglang/srt/mem_cache/{allocation.py,common.py}`, and
`python/sglang/srt/disaggregation/decode.py`.
Copyright 2023-2026 SGLang Team. Apache-2.0; the license is at the pinned
repository's `LICENSE` and its full text is included here as `LICENSE`.
Modified for AISim's page leases, deterministic length stops, and sampled
speculative acceptance. Tests use synthetic requests; no upstream fixture is vendored.

## SGLang v0.5.22 disaggregated admission and retraction recovery

The native controls and scheduler wiring in repository-root
`crates/core/src/engine/{config.rs,common/protocols.rs,scheduler/rank.rs}`,
the request-capacity, transfer-admission and restoration behavior in
`crates/core/src/engine/scheduler/sglang/{config.rs,core.rs,host_loop.rs,prefill.rs,request.rs,tests.rs}`,
the native-limit regression in `crates/core/tests/engine.rs`, and the
descriptions in `docs/replay/engine/workers.md` are modified
behavioral adaptations of SGLang v0.5.22 at immutable commit
`baa9befa381511cd4d56f83980951e5a45fffc6d`.

Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d

Original paths: `python/sglang/srt/disaggregation/{decode.py,prefill.py}`,
`python/sglang/srt/arg_groups/{fields/disagg.py,pd_disaggregation_hook.py}`,
`python/sglang/srt/managers/{scheduler.py,schedule_batch.py}`, and
`python/sglang/srt/mem_cache/kv_cache_configurator.py`.
Copyright 2023-2026 SGLang Team. Apache-2.0; the license is at the pinned
repository's `LICENSE` and its full text is included here as `LICENSE`.
Modified for AISim's synchronous request leases and discrete-event replay.
Tests use synthetic requests; no upstream implementation or fixture is vendored.

## SGLang v0.5.22 prefill admission and ratio lifecycle

The admission budget, arrival limits, continuation priority, and ratio
lifecycle in repository-root
`crates/core/src/engine/scheduler/sglang/{config.rs,core.rs,decode.rs,host_loop.rs,policy.rs,prefill.rs,tests.rs}`,
the protected-prefix capacity check in
`crates/core/src/engine/kv_manager/sglang_backend.rs`, the regression fixtures in
`crates/core/src/replay/components/engine.rs` and `crates/core/tests/engine.rs`,
and the descriptions in
`docs/replay/engine/{workers.md,sglang-vl-host-loop.md}` are modified behavioral
adaptations of SGLang v0.5.22 at commit
`baa9befa381511cd4d56f83980951e5a45fffc6d`:
https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d

Upstream paths: `python/sglang/srt/mem_cache/{prefill_budget.py,allocator/base.py}`,
`python/sglang/srt/managers/{scheduler.py,schedule_policy.py,schedule_batch.py,tp_worker.py,utils.py}`,
and `python/sglang/srt/managers/scheduler_components/new_token_ratio_tracker.py`.
Copyright 2023-2026 SGLang Team. Licensed under Apache-2.0; the upstream
license is at the pinned repository's `LICENSE`, and the full license is
included here as `LICENSE`. Modified for AISim's synchronous request leases
and discrete-event scheduling. No serving implementation is vendored.

## SGLang v0.5.22 semantic comparison probes

The synthetic probes in repository-root
`crates/core/src/engine/scheduler/sglang/semantic_evidence.rs` and their inputs,
expected contracts and synthetic probe reports in
`benchmarks/evidence/sglang-semantics-20261105/` are modified behavioral
adaptations of the pinned SGLang v0.5.22 sources identified in the three
preceding sections and the decode radix-cache section below.
Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d

Copyright 2023-2026 SGLang Team. Apache-2.0; the upstream license is at the
pinned repository's `LICENSE` and its full text is included here as `LICENSE`.
Modified for AISim's synchronous leases, synthetic token IDs and fixed
timing model. No upstream implementation or production request is vendored.

## SGLang native FPM counter correction

The following repository-root files derive from
`python/sglang/srt/managers/scheduler_components/metrics_reporter.py` in SGLang:

- `scripts/fpm_self_service/native_patches/sglang-native-five-fields.patch`
- `scripts/fpm_self_service/native_patches/fixtures/metrics_reporter_scheduled_method.py.txt`

Upstream: https://github.com/sgl-project/sglang , immutable revision
`e087e662ba1ac4ef7747537e2a9141085efd4561`. Original source:
https://github.com/sgl-project/sglang/blob/e087e662ba1ac4ef7747537e2a9141085efd4561/python/sglang/srt/managers/scheduler_components/metrics_reporter.py .
Copyright 2023-2024 SGLang Team; Apache-2.0. The unmodified upstream license is
retained at
`scripts/fpm_self_service/native_patches/licenses/sglang-e087e662-LICENSE`.
The pinned repository has no separate NOTICE on this source's ancestor paths.

Modification status: the patch changes scheduled-prefill accounting to use
pre-forward batch lengths and adds a prominent modification comment. The fixture
extracts the unmodified original method into a standalone class wrapper; its
comments identify the extraction and SGLang ownership. It is stored as text to
preserve its byte-addressed provenance through formatters.

The adjacent `materialize_sglang_patch.py` and tests are original orchestration.
The helper generates a modified full SGLang source file, preserves the upstream
license and explicit modification marker, and copies the patch and provenance
beside it. The expected generated SHA256 is
`f1d164ebc657edece79640c86ba72b51f58c0949798aea0ad768e2c98d176318`.
`provenance.json` identifies the original, patch, fixture and license hashes.
These notices also apply to generated source copies; materialization alone does
not qualify a runtime or captured labels.

## TensorRT-LLM DeepSeek-V4.1 transfer check and serving settings

The paths in this entry are relative to the repository root. The loop over the
decode ranks' transfer summaries in
`scripts/fpm_self_service/trtllm_pilot/check_handoff.py` is adapted and
modified from `_deepseek_v41_handoff` in
`tests/integration/defs/disaggregated/test_disaggregated.py` of NVIDIA
TensorRT-LLM at tag `v1.4.0rc2`, commit
`b96ba434e8a05e2ab52d2082bd8d70b1d844739b`:
https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tests/integration/defs/disaggregated/test_disaggregated.py#L3066-L3123

The engine settings in
`docs/perf-model/fpm-self-service/native-trtllm-setup.md`,
`benchmarks/evidence/fpm_trtllm_agentx_bc_20261126/engine/aggregated.yaml` and
`benchmarks/evidence/fpm_trtllm_agentx_bc_20261126/engine/pd.yaml` are adapted
and modified from `model_kwargs` in
`tests/integration/defs/deepseek_v41_serving.py` at the same commit:
https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tests/integration/defs/deepseek_v41_serving.py#L42-L75

Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under Apache-2.0; the full license is reproduced in `LICENSE`.
Upstream license: https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/LICENSE
The check keeps the upstream rank parsing and positive-size test. It adds the
receipts of every request, file hashes and the link to the Dynamo request ID.
The settings raise the context, batch and prefill limits, list more CUDA Graph
batch sizes, turn prefix reuse on, set serial scheduling and per-iteration
statistics, and leave out the fixture's MoE, sparse-attention and KV dtype
settings. The two evidence files are kept byte for byte as the workers loaded
them, so their source is recorded here and in the adjacent `README.md`.

## TensorRT-LLM Nemotron Shortcut model

The KVCM V2 bookkeeping in
`crates/core/src/engine/kv_manager/trtllm_kvcm_v2.rs` adapts the state-slot,
snapshot and sparse-history rules from NVIDIA TensorRT-LLM at commit
`4b604a2ad76358492413c6e04c6cb436a5d03d79`, specifically
`tensorrt_llm/_torch/pyexecutor/kv_cache/{kv_cache_manager_v2.py,sparse_offload_memory.py,mamba_cache_manager/mamba_cache_manager_v2.py}`:
https://github.com/NVIDIA/TensorRT-LLM/tree/4b604a2ad76358492413c6e04c6cb436a5d03d79/tensorrt_llm/_torch/pyexecutor/kv_cache

Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under Apache-2.0; the full license is reproduced in `LICENSE`.

The Nemotron Shortcut projector geometry in
`python/aisim/src/aisim_core/sdk/utils.py` is a modified adaptation of
`tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/vision.py` from
NVIDIA TensorRT-LLM at commit `4b604a2ad76358492413c6e04c6cb436a5d03d79`:
https://github.com/NVIDIA/TensorRT-LLM/blob/4b604a2ad76358492413c6e04c6cb436a5d03d79/tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/vision.py

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
The decode buffer sizing in
`python/aisim/src/aisim_core/sdk/memory/nemotron_shortcut.py` is a modified
adaptation of `tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/indexer.py`
at the same revision:
https://github.com/NVIDIA/TensorRT-LLM/blob/4b604a2ad76358492413c6e04c6cb436a5d03d79/tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut/indexer.py

The model graph and weight geometry in
`python/aisim/src/aisim_core/sdk/models/nemotron_shortcut.py` are modified
adaptations of `decoder.py`, `manifest.py`, and `mtp.py` at the same revision:
https://github.com/NVIDIA/TensorRT-LLM/tree/4b604a2ad76358492413c6e04c6cb436a5d03d79/tensorrt_llm/_torch/modeling_v2/models/nemotron_shortcut

Licensed under Apache-2.0; the full license is reproduced in `LICENSE`.
Upstream license: https://github.com/NVIDIA/TensorRT-LLM/blob/4b604a2ad76358492413c6e04c6cb436a5d03d79/LICENSE

## TensorRT-LLM PyExecutor overlap scheduling, MTP draft budget, forced acceptance and attention-DP routing

The paths in this entry are relative to the repository root. The TensorRT-LLM
overlap-scheduler batch depth in `crates/core/src/engine/config.rs`, the
one-model MTP first-token, draft-budget and whole-round rules in
`crates/core/src/engine/scheduler/vllm/{policy.rs,core.rs}` and their tests in
`crates/core/src/engine/scheduler/vllm/tests.rs`, the forced speculative
acceptance (`nextn_acceptance_sampling: trtllm_forced`) in
`crates/core/src/engine/common/speculative.rs`,
`crates/core/src/engine/scheduler/vllm/{policy.rs,core.rs}` and
`crates/core/src/engine/config.rs` and its tests in
`crates/core/src/engine/runtime.rs`, the `trtllm_adp` placement in
`crates/core/src/replay/core/round_robin.rs` and
`crates/core/src/replay/replayer.rs`, and the descriptions in
`docs/replay/engine/{workers.md,speculation.md}` and
`docs/adapters/native-composition.md` are modified behavioral adaptations of
NVIDIA TensorRT-LLM at commit `7a44720abe0f72f78f45a9db4cf95d1d443aec77`
(`v1.4.0rc5-148-g7a44720abe`):
https://github.com/NVIDIA/TensorRT-LLM/tree/7a44720abe0f72f78f45a9db4cf95d1d443aec77

Original paths: `tensorrt_llm/_torch/pyexecutor/py_executor.py`
(`_executor_loop_overlap`, `_prepare_and_schedule_batch`),
`tensorrt_llm/_torch/pyexecutor/scheduler/{scheduler_v2.py,adp_router.py}`,
`tensorrt_llm/_torch/pyexecutor/_util.py` (`should_enable_overlap_headroom`)
and `tensorrt_llm/_torch/speculative/{mtp.py,interface.py,fused_accept.py}`
(`_ensure_force_accept_rng_state`, `_apply_force_accepted_tokens`, the
strict-accept kernel).
Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under Apache-2.0; the full license is reproduced in `LICENSE`.
Upstream license: https://github.com/NVIDIA/TensorRT-LLM/blob/7a44720abe0f72f78f45a9db4cf95d1d443aec77/LICENSE
Modified for the shared replay scheduler core and per-arrival placement in
virtual time; the forced-acceptance pool values come from SplitMix64, not
`torch.rand`. No TensorRT-LLM code is vendored.

## TensorRT-LLM attention-DP context balancing

The paths in this entry are relative to the repository root. The
`attention_dp_balance` configuration and group state machine in
`crates/core/src/engine/{config.rs,generalized/contracts.rs,generalized/engine.rs}`,
the scheduler policy and occupancy snapshot in
`crates/core/src/engine/scheduler/{mod.rs,rank.rs,vllm/core.rs,vllm/policy.rs}`,
the focused tests in `crates/core/src/engine/generalized/tests.rs` and
`tests/test_cli_config.py`, and the description in
`docs/replay/engine/workers.md` are modified behavioral adaptations of
NVIDIA TensorRT-LLM at commit
`a9aab9605ab233104355a72770a8cc13ce365280`:
https://github.com/NVIDIA/TensorRT-LLM/tree/a9aab9605ab233104355a72770a8cc13ce365280

Original path: `tensorrt_llm/_torch/pyexecutor/py_executor.py`
(`_balance_adp_requests`). Copyright (c) 2022-2026 NVIDIA CORPORATION &
AFFILIATES. All rights reserved. Licensed under Apache-2.0; the full license
is reproduced in `LICENSE`. Upstream license:
https://github.com/NVIDIA/TensorRT-LLM/blob/a9aab9605ab233104355a72770a8cc13ce365280/LICENSE
Modified for AISim's group-pass scheduler in virtual time. No TensorRT-LLM
code is vendored.

## AIPerf AgentX snapshot oracle

The reference sampling vectors and recycling contract in repository-root
`crates/core/src/replay/loadgen/snapshot_tests.rs` and
`docs/replay/workloads.md`, plus the invocation contract in
`scripts/prediction_regression/export_agentx_snapshots.py`, are derived from
`src/aiperf/timing/trajectory_source.py` and
`src/aiperf/timing/strategies/agentic_replay.py` in SemiAnalysisAI/aiperf at
commit `754356e9a39acc6cc6afb242d123bb57c3fb6f75`:
https://github.com/SemiAnalysisAI/aiperf/tree/754356e9a39acc6cc6afb242d123bb57c3fb6f75

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under Apache-2.0. The upstream license is at
https://github.com/SemiAnalysisAI/aiperf/blob/754356e9a39acc6cc6afb242d123bb57c3fb6f75/LICENSE
and the full license is included in this repository as `LICENSE`.
Modified by NVIDIA: executed the pinned sampler on a small synthetic corpus
to freeze expected cuts, and documented its sequential recycling behavior.
No upstream implementation is vendored; AISim consumes explicit cuts.

The live warmup policy in repository-root
`crates/core/src/replay/loadgen/phase.rs` and
`crates/core/src/replay/loadgen/driver.rs`, its regression tests in those files,
and `docs/replay/agentic/warmup.md`, `docs/replay/agentic/continuous-profiles.md`
and `docs/replay/workloads.md` are modified re-implementations of the same
pinned `agentic_replay.py` behavior: globally aligned primers, per-lane
admission quotas, compressed dependency waits, shared-cursor recycling, and
source-clock frontier handoff. NVIDIA modified these algorithms to use the
native deterministic dependency executor and its transactional server-settlement
barrier. The original NVIDIA copyright and Apache-2.0 license apply; no
upstream serving implementation is vendored.

The primers-only warmup policy in repository-root
`crates/core/src/replay/loadgen/phase.rs`, its regression test there, and its
descriptions in `docs/replay/agentic/warmup.md` and `docs/replay/workloads.md`
model the snapshot warmup of NVIDIA AIPerf without a cache-pressure warmup
(https://github.com/ai-dynamo/aiperf/blob/bb79be22fdc8ce7860e7b81eda1e7765474d568c/src/aiperf/timing/strategies/agentic_replay.py,
`_execute_warmup` and `_capped_warmup_lead_ms`): one primer per stream, leads
capped at the idle cap and aligned on the cut, and no further warmup request.
Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
Licensed under Apache-2.0; no upstream implementation is vendored.

The continuous-profile release rules in the same `driver.rs`, their regression
tests there, and the release descriptions in
`docs/replay/agentic/continuous-profiles.md` and `docs/replay/workloads.md` are
modified re-implementations of the pinned `agentic_replay.py`,
`src/aiperf/timing/branch_orchestrator.py`,
`src/aiperf/timing/replay_dependencies.py` and
`src/aiperf/common/loop_scheduler.py` behavior: dependency-relative release of
continuations, spawns and joins, joins gated by the parent's own replay
deadline, detected chains released when their replay barrier clears, and
uniform idle shifts of every pending replay timer, repeated when a shift lands
on a request still held by its replay barrier. The `agentx` Weka client in
repository-root `crates/core/src/replay/loadgen/weka.rs`, its regression tests
there, and its descriptions in the same two documents likewise re-implement
the pinned `branch_orchestrator.py` branch dispatch with
`src/aiperf/dataset/loader/weka_trace.py` and
`src/aiperf/dataset/loader/weka_synth_buf.py`: subagents and flattened chains
spawned and joined in groups by main-conversation turn, and each stream
rendered as its own chat conversation. NVIDIA modified these rules to operate
on the native dependency graph. The original NVIDIA copyright and Apache-2.0
license apply; no upstream implementation is vendored.

## AIConfigurator

The repository-root `.coderabbit.yaml` is adapted and modified from
AIConfigurator's `.coderabbit.yaml` at commit
`13b5cf2697876692b0a52098266c81162add11fc`. The original imported policy is
preserved at `python/aisim/.coderabbit.yaml` as migration provenance.

Upstream source:
https://github.com/ai-dynamo/aiconfigurator/blob/13b5cf2697876692b0a52098266c81162add11fc/.coderabbit.yaml

Pinned upstream collection and preserved-file SHA-256:
`5fb7a61a53f71f476169fa8e2419d3073c8d7e96206d8986b7d4fbb0f11fbcdd`

AISim-modified root overlay SHA-256:
`c2c927f49fc270c4ceb754b7e1cbca7e42ea4ecbb7247fce3c560742ccc1e89d`

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

This material is licensed under the Apache License 2.0. The upstream license
at the identified revision is available at:
https://github.com/ai-dynamo/aiconfigurator/blob/13b5cf2697876692b0a52098266c81162add11fc/LICENSE

The 18 B200 TensorRT-LLM 1.3.0rc20 performance tables under
`src/aisim_core/systems/data/b200_sxm/*/trtllm/1.3.0rc20/` include
power measurements derived from AIConfigurator commit
`915f590680d8a79fe9c39f6f3a9ff13bc267fcce` (PR #1584). Fourteen tables remain
unmodified, byte-identical copies after the September 17-18 refresh. The
context-MLA table was replaced with locally collected measurements, and the
MoE table has locally refreshed MXFP4 rows with unavailable-power sentinels.
The context-attention and
generation-attention tables are modified derivatives: AISim preserves
newer local timing rows and adds the typed `0.0` / `0.0` unavailable sentinel
to those local-only identities. Source paths, row counts, measured coverage,
and merge details are recorded in
`src/aisim_core/systems/data/b200_sxm/README.md`. The two unmodified
upstream attention copies under
`src/aisim_core/systems/data/b200_sxm/power_upstream/` support focused
import regression tests, which pin source and packaged SHA-256 digests.

The corresponding energy expectations in the repository-root file
`crates/core/parity_tests/perfmodel/goldens/per_op.json` are modified generated
derivatives of those measurements. AISim's native pinning workflow at
commit `36dcc8f3afe9e6e2e9de976737b6337fad8c4d74` produced the two case updates;
the adjacent parity README records the reviewed energy-only delta.

Upstream source:
https://github.com/ai-dynamo/aiconfigurator/tree/915f590680d8a79fe9c39f6f3a9ff13bc267fcce/aic-core/src/aiconfigurator_core/systems/data/b200_sxm

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

This material is licensed under the Apache License 2.0. The upstream license
at the identified revision is available at:
https://github.com/ai-dynamo/aiconfigurator/blob/915f590680d8a79fe9c39f6f3a9ff13bc267fcce/LICENSE

## Dynamo V4.1 FPM collection adapter

`collector/fpm_forward/runtime/dsv41/dsv41_scheduler.py` is modified code
adapted from `components/src/dynamo/vllm/instrumented_scheduler.py` in
https://github.com/ai-dynamo/dynamo/tree/54960177085413259859c88bd34ed0734d4c2ea9.
It adds bounded same-request real-KV collection while preserving the native
benchmark and FPM contracts. Copyright (c) 2025-2026 NVIDIA CORPORATION &
AFFILIATES. All rights reserved. Licensed under Apache-2.0; the upstream
license is preserved in the adapter's adjacent `LICENSE`. The adjacent README
records the inspected vLLM API revision and immutable runtime image/source
hashes. vLLM implementation files are not vendored. The text fixture and
lifecycle tests are original work for this change, with no external corpus.

## Dynamo GLM-5.3-Flash default-serving (prefix-cache) FPM adapter

`python/aisim/collector/fpm_forward/runtime/glm53flash/glm53flash_prefix_scheduler.py`
is modified code adapted from `components/src/dynamo/vllm/instrumented_scheduler.py`
in https://github.com/ai-dynamo/dynamo/tree/54960177085413259859c88bd34ed0734d4c2ea9
(benchmark state machine on the native scheduler). Its prefix-cache real-seed staging
(seed shot, untimed warm shot, validated measured shot; `_bench_realseed_stage_point` /
`_bench_realseed_pending_step`) is ported from the same path at
https://github.com/ai-dynamo/dynamo/tree/99dae1f53e5a0534c274223ff9daa97f0b1fc2ea, the revision
shipped as ai-dynamo 1.5.0.dev20260917 in
`lmsysorg/sglang@sha256:b0d8718a4424bb22e448e04407ab3ce5f7399a4c5fc702d6fbe36c3772ec8862`
(file SHA256 `76cdd291e92c3c41f259279c316bcdedcc6a9aa615ad61e29ca6997105950047`, git blob
`cbc2a12947ce18304721ac0549274fbeac51ddef`). Its queued-request classification for vLLM
v0.33.0 (`_compute_queued` over `waiting` and `kv_holding_waiting`, replacing the removed
`skipped_waiting`) is ported from the same path at
https://github.com/ai-dynamo/dynamo/tree/9abd2ef0d908c4bb323e1b8956ea76a5772a1d41 (file SHA256
`2509d616b888cbbdf87888a7f305feeb8c1c6643c4dd5bc348c66b5fb297aaee`, git blob
`ff366785a75d0d5aadf8b0cfbc85c4de96a8ea1a`; ai-dynamo 1.7.0.dev20261109 ships the same file). Changes: GLM-5.3-Flash
default serving state (prefix caching on, Mamba align mode), seeded token inputs, executed
per-request geometries on the 4-token IndexPool grid with recorded prefill chunk starts,
5+10 repetitions with native-FPM validation, and compact deferred evidence. Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under Apache-2.0; the upstream license is preserved in the adjacent `LICENSE`.
No upstream root NOTICE exists. vLLM and SGLang implementation files are not vendored.

## Dynamo 1.7 merge checks in the GLM-5.3-Flash producer tests

`dynamo_merge_refusal` in
`python/aisim/tests/unit/collector/test_fpm_glm53flash_prefix_seed.py` is
modified code adapted from `components/src/dynamo/vllm/worker_factory.py` in
https://github.com/ai-dynamo/dynamo/tree/9abd2ef0d908c4bb323e1b8956ea76a5772a1d41
(file SHA256 `4560426701a52a5adb56a37ef3831d905a2c677eb7d72050f840b53f71401b77`, git blob
`c2ad87ce4b475b53ff733dd5a1e27d785801a64b`; ai-dynamo 1.7.0.dev20261109 ships the same file).
It follows the point checks of `_merge_benchmark_rank_results` and
`_validate_execution_measurement` and keeps their error texts. Changes: it checks the
saved points of one attention-DP rank of a test fake and returns the refusal text
instead of raising. Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights
reserved. Licensed under Apache-2.0; the upstream license is preserved in
`python/aisim/collector/fpm_forward/runtime/glm53flash/LICENSE`. No upstream root
NOTICE exists.

## NVIDIA AIConfigurator speculative decoding

The speculation SDK, compatibility exports, task integration, attention and whole-forward FPM operation changes, native bindings, and their tests are adapted and modified from AIConfigurator PR #1563, pinned at commit `6290c161a354da5250c391bd43372b2e9c6f4a51`. Original paths are under `aic-core/src/aiconfigurator_core/sdk/`, `src/aiconfigurator/`, `aic-core/rust/aiconfigurator-core/`, `aic-core/rust/tests/public-api/`, and `tests/`.

Derived AISim paths are under `python/aisim/src/aisim_core/sdk/`, `python/aisim/src/aisim_core/sdk/speculation/`, and `python/aisim/tests/`; repository-root Rust paths are under `crates/core/src/perfmodel/`, `crates/core/parity_tests/perfmodel/`, and `crates/tests/public-api/`. The repository's [synchronization provenance](https://github.com/ai-dynamo/aisim/blob/main/docs/ci/aic-sync.md#source-provenance) records import boundaries and the path mapping. Changes preserve AISim's current native contracts and strengthen configuration validation and regression coverage.

Upstream source:
https://github.com/ai-dynamo/aiconfigurator/tree/6290c161a354da5250c391bd43372b2e9c6f4a51

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. Licensed under Apache-2.0; the original license is at:
https://github.com/ai-dynamo/aiconfigurator/blob/6290c161a354da5250c391bd43372b2e9c6f4a51/LICENSE

This records provenance for NVIDIA-authored predecessor code, without implying ownership by an unaffiliated third party.

## NVIDIA AIConfigurator CI provenance

Selected CI definitions were adapted from NVIDIA's
AIConfigurator repository at commit
`77fd0773407b3683d8a671fe24a30a7110651b64` and modified for AISim's
unified package layout and Fast CI / Full CI execution model:

- repository-root `.github/workflows/ci.yml` (selected jobs)
- repository-root `.github/actions/build-platform-wheel/action.yml`
- repository-root `.github/actions/setup-python-rust/action.yml`
- repository-root `.github/workflows/collector-check.yml`
- repository-root `.github/workflows/prediction-regression-gate.yml`
- repository-root `.github/workflows/validate-platform-wheels.yml`

Upstream source:
https://github.com/ai-dynamo/AIConfigurator/tree/77fd0773407b3683d8a671fe24a30a7110651b64

Copyright (c) NVIDIA CORPORATION & AFFILIATES.

AIConfigurator is licensed under the Apache License, Version 2.0. The full
Apache-2.0 license text is reproduced in `LICENSE`. This section records
cross-repository provenance for NVIDIA-authored predecessor code; it is not a
claim that AIConfigurator is owned by an unaffiliated third party.

## NVIDIA Dynamo Weka regression provenance

The `weka_seam_rekey_never_uses_a_future_parent` regression in repository-root
`crates/core/src/replay/loadgen/weka.rs` is adapted and modified from NVIDIA
Dynamo's `lib/mocker/src/loadgen/tests.rs` at immutable commit
`b113ceae74da3f6754429ade750b0f5b0c8de5d6`. The adaptation uses AISim's public
graph loader and adds assertions that the later continuation was selected while
the earlier fork retains its original parent.

Upstream source:
https://github.com/ai-dynamo/dynamo/blob/b113ceae74da3f6754429ade750b0f5b0c8de5d6/lib/mocker/src/loadgen/tests.rs

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

This material is licensed under the Apache License, Version 2.0. The upstream
license at the identified revision is available at:
https://github.com/ai-dynamo/dynamo/blob/b113ceae74da3f6754429ade750b0f5b0c8de5d6/LICENSE

The full Apache-2.0 license text is reproduced in `LICENSE`. This section
records provenance for NVIDIA-authored predecessor code; it is not a claim
that Dynamo is owned by an unaffiliated third party.

## SGLang feed-forward/decode composition and quantization exclusions

The dense-prefix composition and exclusion resolver in `src/aisim_core/sdk/models/deepseek_v32.py` and their regression fixtures in `tests/unit/sdk/models/test_deepseek_v32_dense.py` and `tests/unit/sdk/models/test_large_ep_model_graphs.py` adapt and modify the tensor-parallel communication and packed-linear selection behavior from SGLang revision `02c5a855aceb968c310e6fbc6632270e26edc84b`. Original source paths are `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/layers/communicator.py`, `python/sglang/srt/layers/quantization/modelopt_quant.py`, and `python/sglang/srt/layers/quantization/utils.py`. The adaptation models operator composition and projection precision without importing the serving runtime or its GPU dependencies.

The vLLM copyright in `src/aisim_core/sdk/models/deepseek_v32.py` is retained from those SGLang sources. At the pinned SGLang revision, the header of `python/sglang/srt/models/deepseek_v2.py` identifies its own upstream as [`vllm/model_executor/models/deepseek_v2.py` at vLLM commit `fb6af8bc086328ca6659e72d11ffd4309ce4de22`](https://github.com/vllm-project/vllm/blob/fb6af8bc086328ca6659e72d11ffd4309ce4de22/vllm/model_executor/models/deepseek_v2.py), licensed under Apache-2.0. This records the inherited attribution chain; the SGLang revision above is the source adapted for AISim.

Public reference source: [SGLang v0.5.18 at `71de97b264b04dcd514cf904003028aefe9775c8`](https://github.com/sgl-project/sglang/tree/71de97b264b04dcd514cf904003028aefe9775c8/python/sglang/srt).
The corresponding public files are:

- [`models/deepseek_v2.py`](https://github.com/sgl-project/sglang/blob/71de97b264b04dcd514cf904003028aefe9775c8/python/sglang/srt/models/deepseek_v2.py)
- [`layers/communicator.py`](https://github.com/sgl-project/sglang/blob/71de97b264b04dcd514cf904003028aefe9775c8/python/sglang/srt/layers/communicator.py)
- [`layers/quantization/modelopt_quant.py`](https://github.com/sgl-project/sglang/blob/71de97b264b04dcd514cf904003028aefe9775c8/python/sglang/srt/layers/quantization/modelopt_quant.py)
- [`layers/quantization/utils.py`](https://github.com/sgl-project/sglang/blob/71de97b264b04dcd514cf904003028aefe9775c8/python/sglang/srt/layers/quantization/utils.py)

These public files contain the corresponding dense MLP, communication, and
quantization-exclusion behavior. The original audit revision above identifies
the fork used for the adaptation; the public reference is not a verified
byte-for-byte mirror of that fork.

Copyright contributors to the vLLM project. Copyright 2023-2024 SGLang Team.
These source files are licensed under the Apache License, Version 2.0; see the
[public SGLang license at the reference revision](https://github.com/sgl-project/sglang/blob/71de97b264b04dcd514cf904003028aefe9775c8/LICENSE).

The SGLang LLaVA lookup in `src/aisim_core/sdk/memory/kv_cache.py` and `sglang_text_architectures.txt` follows [the SGLang config-class dispatch](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/models/llava.py) and the Transformers packages pinned by SGLang 0.5.6.post2 through 0.5.23. The table derives its names from the [Transformers auto configuration](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/auto/configuration_auto.py) and [causal-LM mapping](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/auto/modeling_auto.py) in versions 4.57.1, 5.3.0, 5.6.0, 5.8.1, 5.12.1 and 5.19.0. The dispatched decoder also uses the [GPT-2 attribute map](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/gpt2/configuration_gpt2.py), [Qwen2MoE layer pattern](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen2_moe/configuration_qwen2_moe.py), [Ministral 3 defaults](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/ministral3/configuration_ministral3.py) and [SGLang's routed-layer predicate](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/models/deepseek_v2.py). Copyright the HuggingFace Team and contributors to the SGLang project.

AISim groups the public SGLang model class names in `src/aisim_core/sdk/memory/sglang_multimodal_architectures.txt` by release and distinguishes the stock entrypoints from the declared multimodal classes. The Transformers fallback entries are derived from the pinned Hugging Face config classes, their auto model mappings, and their exported PyTorch modeling classes and inherited attention-backend compatibility declarations. The table retains the AutoConfig identifiers of those composite configurations, including the [LLaVA configuration](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/llava/configuration_llava.py). The release-specific alternatives use the [public Transformers exports](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/__init__.py) and the loader’s per-class compatibility check. The [Transformers auto model factory](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/auto/auto_factory.py) identifies factories that can accompany a model class. Copyright the HuggingFace Team. The [pretrained base class](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/modeling_utils.py) credits the Google AI Language Team Authors, Facebook AI Research authors, the HuggingFace Inc. team and NVIDIA Corporation (2018). The [watermark detector](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/generation/watermarking.py) credits the HuggingFace Inc. team and Google DeepMind (2024). These sources use Apache-2.0. SGLang loads every declared dynamic class before checking the installed model under its [v0.5.9 loader](https://github.com/sgl-project/sglang/blob/bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2/python/sglang/srt/model_loader/utils.py) and handles import failures under its [v0.5.10 loader](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/model_loader/utils.py). AISim checks the structure of the supplied [Transformers dynamic class references](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/dynamic_module_utils.py), copyright 2021 The HuggingFace Inc. team, Apache-2.0. SGLang selects its modeling backend in its [model loader](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/model_loader/utils.py). The declarations come from `python/sglang/srt/configs/model_config.py` in SGLang v0.5.6.post2 through v0.5.23, copyright 2023–2024 SGLang Team. The stock names are the Python classes exposed by `EntryClass` in the corresponding SGLang wheels. The selection order in `src/aisim_core/sdk/memory/kv_cache.py` adapts SGLang’s registry, copyright contributors to the vLLM project. Both sources are licensed under Apache-2.0. [v0.5.6.post2 multimodal classes](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/configs/model_config.py), [v0.5.23 multimodal classes](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/configs/model_config.py#L2391-L2473), [stock model entries](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/models), [registry resolution](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/models/registry.py), [SGLang license](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/LICENSE).

The selected Qwen3 decoder uses the fixed [dense text constructor](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen3_vl/configuration_qwen3_vl.py) and [MoE text constructor](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen3_vl_moe/configuration_qwen3_vl_moe.py) of the Transformers Qwen3-VL checkpoint classes. Copyright the HuggingFace Team and the Qwen team, licensed under Apache-2.0.

The Idefics2 fallback follows the [Transformers child configuration](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/idefics2/configuration_idefics2.py) and [exported model classes](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/idefics2/modeling_idefics2.py), copyright the HuggingFace Team. Native Qwen selection follows [vLLM’s text config remapping](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/transformers_utils/config.py), [Qwen3 decoder and output head](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/qwen3.py), and [Qwen3 MoE rank-local projections](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/qwen3_moe.py), copyright contributors to the vLLM project. These sources are licensed under Apache-2.0.

The registered multimodal decoder path in `src/aisim_core/sdk/memory/kv_cache.py` uses the parent model dtype retained by [vLLM's submodel configuration](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/config/vllm.py) and its [model loader](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/model_loader/base_loader.py). Its encoder-only cache handling follows the [native decoder layers](https://github.com/vllm-project/vllm/tree/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models) and [EncoderOnlyAttention](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/layers/attention/encoder_only_attention.py) in vLLM v0.33.0. Copyright contributors to the vLLM project.

The selected-decoder cache and weight estimates in `src/aisim_core/sdk/memory/kv_cache.py` and the RoPE checks in `src/aisim_core/sdk/utils.py` adapt the released vLLM attention, weight and quantization rules. Copyright contributors to the vLLM project, the vLLM team, DeepSeek-AI, the Swiss AI Initiative, Google Inc., EleutherAI and the HuggingFace Inc. team. Licensed under Apache-2.0. [Llama projections](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llama.py), [OPT projections](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/opt.py), [Gemma 4 RoPE](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/gemma4.py), [Apertus attention](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/apertus.py), [DeepSeek encoder attention in v0.29.0rc1](https://github.com/vllm-project/vllm/blob/33898f832c53c3e98999e0ec2c689f61ee92a9bc/vllm/model_executor/models/deepseek_v2.py), [FP8 layers](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/fp8.py), [checkpoint quantization settings](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/model_loader/weight_utils.py), [ModelOpt weight algorithm](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/modelopt.py), [packed W8 group scales](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py), [Marlin group sizes](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/utils/marlin_utils.py), [OneVision module names](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llava_onevision.py), [group activation formats in v0.10.1rc1](https://github.com/vllm-project/vllm/blob/0fc8fa751a4321d6531467537ff77cf3c1c70260/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py), [packed group formats in v0.10.2rc1](https://github.com/vllm-project/vllm/blob/b8a93076d36eff5cff8a89f99a7370d0cc6f0e98/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py), [compressed-tensors attention groups in v0.15.0rc0](https://github.com/vllm-project/vllm/blob/cf1167e50b809f18efd21fb3418dd75d2805b14f/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py), [compressed-tensors activation ordering in v0.30.0rc1](https://github.com/vllm-project/vllm/blob/a00a3544b93edbd66c8eda7285e4468f1202dc4b/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py).

The MXFP8 exclusion and dtype handling in `src/aisim_core/sdk/memory/kv_cache.py` adapts the serving runtime’s module renaming and selection of checkpoint dtypes. Copyright contributors to the vLLM project. Licensed under Apache-2.0. [ModelOpt exclusion matching](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/modelopt.py), [OneVision checkpoint names](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llava_onevision.py), [checkpoint dtype selection](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/transformers_utils/model_arch_config_convertor.py). The recognized header dtype names follow the [safetensors v0.8.0 PyTorch mapping](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/bindings/python/py_src/safetensors/torch.py). Copyright the safetensors contributors. [Apache License 2.0](https://github.com/huggingface/safetensors/blob/a406ca3e7a90598be0cd05a50069cb9bf5ef6ba6/LICENSE).

The same estimates adapt the source configuration defaults and aliases from Transformers v5.19.0. Copyright Google Inc., the BigCode team, Salesforce authors, EleutherAI, the OpenAI Team Authors, NVIDIA CORPORATION, the Qwen team, Alibaba Group and the HuggingFace teams. Licensed under Apache-2.0. [Gemma](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/gemma/configuration_gemma.py), [GPT-2](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/gpt2/configuration_gpt2.py), [GPT-J](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/gptj/configuration_gptj.py), [GPT-Neo](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/gpt_neo/configuration_gpt_neo.py), [GPTBigCode](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/gpt_bigcode/configuration_gpt_bigcode.py), [CodeGen](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/codegen/configuration_codegen.py), [OpenAI GPT](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/openai/configuration_openai.py), [GPT-Sw3 registration](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/auto/configuration_auto.py), [Qwen2MoE](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen2_moe/configuration_qwen2_moe.py).

The native FP8 weight and scale estimates in `src/aisim_core/sdk/memory/kv_cache.py` and their tests in `tests/unit/sdk/test_memory_estimation.py` adapt the [vLLM v0.32.0 FP8 linear method](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/fp8.py), [FP8 parameter allocation](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/utils/fp8_utils.py), and [QKV tensor-parallel partitioning](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/linear.py) to calculate rank-local bytes without allocating tensors. The expert exclusion check follows the [SGLang v0.5.9 selector](https://github.com/sgl-project/sglang/blob/bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2/python/sglang/srt/layers/quantization/fp8.py) and [v0.5.10rc0 selector](https://github.com/sgl-project/sglang/blob/9b0c470a6a13bedc860c6836f5d07b6c2f62e61a/python/sglang/srt/layers/quantization/fp8.py). Copyright contributors to the vLLM project and the SGLang Team. The test uses dimensions and quantization settings from the [InternLM Intern-S1-mini-FP8 configuration](https://huggingface.co/internlm/Intern-S1-mini-FP8/blob/6809eb525d995d6ad8fbe46fecabe55398df61c9/config.json). These sources are licensed under the Apache License, Version 2.0.

The ordinary decoder cache precision rules in `src/aisim_core/sdk/memory/kv_cache.py` adapt SGLang v0.5.20 checkpoint selection and automatic dtype resolution to calculate memory without loading tensors. Copyright 2023-2024 SGLang Team. [Checkpoint metadata](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/model_loader/checkpoint_quantization.py), [ModelOpt config](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/layers/quantization/modelopt_quant.py), [FP8 config](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/layers/quantization/fp8.py), [compressed-tensors config](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors.py), [cache dtype](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/mem_cache/kv_cache_dtype.py), [Apache License, Version 2.0](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE).

AISim applies the release that introduced each automatic cache dtype. The SGLang sources are [ModelOpt flat metadata in v0.5.15](https://github.com/sgl-project/sglang/blob/f63458b5beaceabbd9d749b9fc956370e1b649e6/python/sglang/srt/layers/quantization/modelopt_quant.py), [FP8 in v0.5.18](https://github.com/sgl-project/sglang/blob/71de97b264b04dcd514cf904003028aefe9775c8/python/sglang/srt/layers/quantization/fp8.py) and [compressed tensors in v0.5.19](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors.py). These sources carry the same copyright and Apache license.

The explicit cache dtype checks in `src/aisim_core/sdk/memory/kv_cache.py` use SGLang’s released CLI values. SGLang first accepts the literal `nvfp4` in v0.5.16. Copyright 2023-2024 SGLang Team. [v0.5.15.post1 cache dtype choices](https://github.com/sgl-project/sglang/blob/0b3bb0cbe31873994c9f989fddfe2f87ca839fdd/python/sglang/srt/server_args.py), [v0.5.16 cache dtype choices](https://github.com/sgl-project/sglang/blob/fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1/python/sglang/srt/server_args.py), [Apache License, Version 2.0](https://github.com/sgl-project/sglang/blob/fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1/LICENSE).

The SGLang rules in `src/aisim_core/sdk/memory/kv_cache.py` and `src/aisim_core/sdk/utils.py` adapt the [v0.5.9 MXFP8 registration](https://github.com/sgl-project/sglang/blob/bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2/python/sglang/srt/layers/quantization/__init__.py), [v0.5.20 FP8 and MXFP8 linear and expert block checks](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/layers/quantization/fp8.py), [ModelOpt sidecar selection, pool KV heads and sparse-index layer selection](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/configs/model_config.py) and the sparse MLA cache defaults from [v0.5.10](https://github.com/sgl-project/sglang/blob/1519acf37c23f2189adb93f57ca9cd2db1bebf18/python/sglang/srt/server_args.py) and [v0.5.20](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/arg_groups/overrides.py). AISim validates the local weight dimensions and estimates the sparse cache from the target GPU. Copyright 2023-2024 SGLang Team. Licensed under the [Apache License, Version 2.0](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE).

The selected decoder reads Kimi-K2 expert defaults from the [Kimi-K2.5 text configuration](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/configs/kimi_k25.py). The default decoder comes from the [LLaVA](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/llava/configuration_llava.py), [LLaVA-NeXT](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/llava_next/configuration_llava_next.py), [LLaVA-NeXT-Video](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/llava_next_video/configuration_llava_next_video.py), [LLaVA-OneVision](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/llava_onevision/configuration_llava_onevision.py) configuration. The selected Llama and Qwen2 dimensions and Qwen2 sliding-window settings follow [LlamaConfig](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/llama/configuration_llama.py) and [Qwen2Config](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen2/configuration_qwen2.py) from Transformers v5.19.0, Copyright the HuggingFace Team, Apache-2.0. Its SGLang cache checks follow the [v0.5.7 value dimension](https://github.com/sgl-project/sglang/blob/232982a0dee4f0f9545189a7d9b6b9bb802e4910/python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py) and [v0.5.19 zero-value fallback](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/configs/model_config.py). Its dense FP8 partition checks use the [Qwen3 attention projections](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/qwen3.py) and [Qwen2 gated MLP](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/qwen2.py). Copyright SGLang contributors. Licensed under the [Apache License, Version 2.0](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE).

The selected decoder and the registered Gemma 4 model in `src/aisim_core/sdk/models/gemma4.py` follow SGLang’s [v0.5.20 flat Gemma 4 fields](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/utils/hf_transformers/config.py) and [v0.5.22 effective per-layer attention shapes](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/utils/hf_transformers/config.py), adapted in `src/aisim_core/sdk/utils.py` for checkpoint-only sizing. The expert checks use the [Mixtral module prefixes](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/mixtral.py), [Qwen3-VL language model prefix](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/qwen3_vl.py), [v0.5.16 MXFP8 block initialization](https://github.com/sgl-project/sglang/blob/fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1/python/sglang/srt/layers/quantization/fp8.py), the [DeepSeek routed layer selection](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/deepseek_v2.py), the [SGLang module-path matching rule](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/layers/quantization/utils.py), the [SGLang FP8 fused-expert exclusion rule](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/layers/quantization/fp8.py), the [DSA pool's index width](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/mem_cache/memory_pool.py) and [v0.5.18 index-cache allocation](https://github.com/sgl-project/sglang/blob/71de97b264b04dcd514cf904003028aefe9775c8/python/sglang/srt/mem_cache/index_key_cache.py) to check which modules and layers allocate quantized storage. Copyright SGLang contributors. Licensed under the [Apache License, Version 2.0](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE).

The FP8 estimates in `src/aisim_core/sdk/memory/kv_cache.py` also adapt SGLang’s [v0.5.23 block-FP8 expert weights and scales](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/layers/quantization/fp8.py), [v0.5.13 DeepSeek MLA prefill context parallelism](https://github.com/sgl-project/sglang/blob/28b095c01005d4a3a2a5b637b7d028b07fba31b2/python/sglang/srt/server_args.py), [v0.5.20 dense TP override](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/arg_groups/model_overrides/deepseek_v2.py), [LLaVA language model prefix](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/llava.py), [Qwen3-MoE expert prefix](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/qwen3_moe.py), [DeepSeek dense and routed layer selection](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/deepseek_v2.py), [model-selected packed projections](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/model_loader/loader.py), [0.5.10rc0 exclusion normalization](https://github.com/sgl-project/sglang/blob/9b0c470a6a13bedc860c6836f5d07b6c2f62e61a/python/sglang/srt/layers/quantization/fp8.py), and [0.5.22 per-layer tensor-parallel checks](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/layers/quantization/fp8.py). Copyright SGLang contributors. [Apache License, Version 2.0](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE).

The per-backend Step-3.7 cache geometry in `src/aisim_core/sdk/memory/kv_cache.py` adapts the sliding KV-head selection from [SGLang v0.5.20 `python/sglang/srt/configs/model_config.py`](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/configs/model_config.py) and its [Step attention implementation](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/step3p5.py). AISim checks agreement with the model’s sliding KV-head count and computes a rank-local byte estimate. Copyright 2023-2024 SGLang Team. Licensed under the [Apache License, Version 2.0](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE).

## vLLM

The stock class inventory in `src/aisim_core/sdk/memory/vllm_text_architectures.txt` and decoder selection in `src/aisim_core/sdk/memory/vllm_registry.py` adapt the vLLM model registries and their multimodal declarations to select a generation wrapper and its language model without loading weights. Copyright contributors to the vLLM project. Licensed under the Apache License, Version 2.0. [v0.31.0 registry](https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/model_executor/models/registry.py), [v0.32.0 registry](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/registry.py), [v0.33.0 registry](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/registry.py), [architecture suffixes](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/model.py). The multimodal class inventory includes registered implementations that inherit the [vLLM multimodal interface](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/interfaces.py), including [HCXVisionV2](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/hyperclovax_vision_v2.py). For releases outside the three recorded native resolvers, the table also identifies multimodal names from the v0.7.0 through v0.30.0 minor releases and v0.34.0. [v0.7.0 registry](https://github.com/vllm-project/vllm/blob/5204ff5c3feeb96e8a6eea65dfcb78395f90d4d8/vllm/model_executor/models/registry.py), [v0.20.0 registry](https://github.com/vllm-project/vllm/blob/88d34c6409e9fb3c7b8ca0c04756f061d2099eb1/vllm/model_executor/models/registry.py), [v0.30.0 registry](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/models/registry.py), [v0.34.0 registry](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/registry.py). The table also records public names in the permitted Transformers wheels (5.10.4 through 5.20.2) that can prevent a native fallback or shadow a custom AutoModel. AISim groups the names, supported AutoConfig model types and their default causal LM classes by vLLM release. The table distinguishes exports that fail the registry’s pretrained-model subclass check in every permitted wheel, including the [tokenizer utility AddedToken](https://github.com/huggingface/transformers/blob/18329f1065382e54db698e242cf98bd3f3e5a766/src/transformers/tokenization_utils_base.py) and [PyTorch-enabled exports](https://github.com/huggingface/transformers/blob/18329f1065382e54db698e242cf98bd3f3e5a766/src/transformers/__init__.py) such as the [checkpoint conversion operation Chunk](https://github.com/huggingface/transformers/blob/18329f1065382e54db698e242cf98bd3f3e5a766/src/transformers/core_model_loading.py), copyright 2025 The HuggingFace Inc. team. Copyright the HuggingFace Team, Apache-2.0. Transformers 5.10.4 wheel SHA-256 is `8c5b99b141b53619435a76629b0284f04d27ff46d788b463fc0ecb23b8ff130e`. [Transformers 5.10.4 wheel](https://files.pythonhosted.org/packages/d7/f1/d66881f28d3e64002a21d043c7c8db306c0ad5a711c85337ff551bfbc040/transformers-5.10.4-py3-none-any.whl), [v5.20.2 configuration mapping](https://github.com/huggingface/transformers/blob/18329f1065382e54db698e242cf98bd3f3e5a766/src/transformers/models/auto/auto_mappings.py), [v5.20.2 modeling utilities](https://github.com/huggingface/transformers/blob/18329f1065382e54db698e242cf98bd3f3e5a766/src/transformers/modeling_utils.py).

The config-only selection in `src/aisim_core/sdk/memory/kv_cache.py` follows the fixed Llama text model in [vLLM v0.32.0 Idefics3](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/idefics3.py) and its [SmolVLM subclass](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/smolvlm.py). AISim uses the decoder dimensions without loading weights. Copyright contributors to the vLLM project and 2024 the HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.

The wrapper selection in `src/aisim_core/sdk/memory/kv_cache.py` and `src/aisim_core/sdk/memory/vllm_registry.py` uses the registered [vLLM Intern-S1 language model](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/interns1.py) with the text configuration defaults of the checkpoint. AISim adapts the [Intern-S1-mini configuration constructor](https://huggingface.co/internlm/Intern-S1-mini/blob/0f25c8f60f4190a18dd6620c94bdccedbebc208d/configuration_interns1.py) to resolve the default Qwen3 text configuration. Copyright contributors to the vLLM project and 2025 the HuggingFace Inc. team. Both sources use the Apache License, Version 2.0.

The native registry and resolver also match the [v0.31.0rc5](https://github.com/vllm-project/vllm/tree/db9527a46873454610df6dbedf79a36d6bf1a7f6) and [v0.33.0rc3](https://github.com/vllm-project/vllm/tree/4ba787ec9959e566d3b587a796dff07673324da5) tags. DeepSeek rank-local MLA projections, gated MLPs and expert placement follow the [vLLM DeepSeek V2/V3 implementation](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/deepseek_v2.py). Geometry for explicit language models using a different config follows [Phi3Config](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/phi3/configuration_phi3.py) and [GemmaConfig](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/gemma/configuration_gemma.py). Copyright the vLLM contributors, Microsoft, Google and the HuggingFace Team. Licensed under the Apache License, Version 2.0.

AISim resolves the selected text constructor and its cache projections using the vLLM v0.32.0 submodel, Qwen2 and OPT implementations, SGLang v0.5.20 model selection and cache pools, and Transformers v5.19.0 InternVL, Mistral and OPT configuration defaults. The OPT source credits 2023 the vLLM team and 2022 the Fairseq Authors and the HuggingFace Inc. team. Copyright contributors to the vLLM project, 2023–2024 SGLang Team, and the HuggingFace Team. All three projects use the Apache License, Version 2.0. [vLLM submodel configuration](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/vllm.py), [Qwen2](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/qwen2.py), [OPT](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/opt.py), [SGLang LLaVA](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/models/llava.py), [SGLang cache pools](https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt/configs/model_config.py), [OPTConfig](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/opt/configuration_opt.py), [InternVLConfig](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/internvl/configuration_internvl.py), [MistralConfig](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/mistral/configuration_mistral.py).

The config-only weight estimate reserves the colocated vision transformer and connector using the vLLM v0.32.0 [LLaVA](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llava.py), [OneVision](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llava_onevision.py) and [Intern-S1](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/interns1.py) model definitions and the Transformers v5.19 [LLaVA](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/src/transformers/models/llava/configuration_llava.py), [OneVision](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/src/transformers/models/llava_onevision/configuration_llava_onevision.py) and [InternVL](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/src/transformers/models/internvl/configuration_internvl.py) constructor defaults. Its weight-class, packed activation and fused-exclusion checks adapt vLLM’s [ModelOpt](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/modelopt.py), [compressed-tensors](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py) and [module matching](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/quantization/utils/config_utils.py) rules. The packed INT activation selectors follow [v0.23.0rc2](https://github.com/vllm-project/vllm/blob/78743ab5bffd381e88f97e1c8ba20473b0ae6d75/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py) and [v0.26.0rc1](https://github.com/vllm-project/vllm/blob/e5949f10009c8b1803e2e37f5610b4dd047d432f/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py). The multimodal compressed-tensors unit fixture uses synthetic dimensions and exclusions.

The ordinary decoder cache precision rules in `src/aisim_core/sdk/memory/kv_cache.py` adapt the ModelOpt cache dtype and compressed-tensors attention rules from vLLM v0.33.0 to calculate rank-local bytes. The explicit BF16 check adapts the [XPU platform](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/platforms/xpu.py) and its inherited [dtype preference](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/platforms/interface.py), [multimodal model dtype selection](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/transformers_utils/model_arch_config_convertor.py), [local safetensors headers](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/transformers_utils/config.py), [lossless dtype promotion](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/utils/torch_utils.py), [automatic model dtype](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/config/model.py), [CUDA dtype preference](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/platforms/cuda.py), and [vLLM’s model and cache dtype validation](https://github.com/vllm-project/vllm/blob/2365177ddda7714502e4df7a1669cc79c0a4dfd0/vllm/config/vllm.py). Copyright contributors to the vLLM project. [ModelOpt cache dtype](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/utils/torch_utils.py), [checkpoint loader](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/transformers_utils/config.py), [attention](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/layers/attention/attention.py), [Apache License, Version 2.0](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE).

AISim distinguishes [automatic FP8 in v0.14.0](https://github.com/vllm-project/vllm/blob/b17039bccc17b94a2ea107272ad7bc93508708df/vllm/utils/torch_utils.py), [ModelOpt NVFP4 in v0.20.0](https://github.com/vllm-project/vllm/blob/88d34c6409e9fb3c7b8ca0c04756f061d2099eb1/vllm/utils/torch_utils.py) and [compressed-tensors cache selection in v0.22.0](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/attention/attention.py). These sources carry the same copyright and Apache license.

The selected decoder’s cache checks use the vLLM v0.33.0 dtype declarations, SM120 sparse cache layout, and query quantization group size. Copyright contributors to the vLLM project. [Cache dtype choices](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/config/cache.py), [SM120 sparse attention](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py), [DeepSeek indexer](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/deepseek_v2.py), [quantization group constraints](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/layers/quantization/utils/fp8_utils.py), [Apache License, Version 2.0](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE).

The Gemma 4 cache geometry in `src/aisim_core/sdk/utils.py` adapts vLLM’s [v0.31.0rc1 expert width selection](https://github.com/vllm-project/vllm/blob/ee09ef4a60bcf8bba3d8cd2e32e584a460c0c459/vllm/model_executor/models/gemma4.py), release-specific global config reads and per-layer selection of KV heads and head dimensions. AISim represents one shape for each attention layer type. Copyright contributors to the vLLM project, the vLLM team, Google Inc. and the HuggingFace Inc. team. [v0.27.1 flat fields](https://github.com/vllm-project/vllm/blob/6e448d0ea9bf3d88d898b65449ca6dc2aec170ac/vllm/model_executor/models/gemma4.py), [v0.28.0rc1 per-layer configuration adapter](https://github.com/vllm-project/vllm/blob/cd6ae1e0a08845eb4e186ca7fdbb25cfc7008014/vllm/transformers_utils/configs/gemma4.py), [v0.32.0 per-layer attention](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/gemma4.py), [Apache License, Version 2.0](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/LICENSE).

The sparse MLA cache rules in `src/aisim_core/sdk/memory/kv_cache.py` adapt the [v0.33.0 sparse attention dtype selection](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/layers/attention/mla_attention.py), the [DeepSeek V3.2 BF16 override](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/config.py), the [SM120 automatic cache format introduced in v0.24.0rc1](https://github.com/vllm-project/vllm/blob/7b3d595eb197d714052ce296cc8b124f0dc8af31/vllm/model_executor/layers/attention/mla_attention.py) and the GLM override [introduced in v0.32.0](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/config.py) to determine the rank-local transfer format. Copyright contributors to the vLLM project. Licensed under the [Apache License, Version 2.0](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE).

The selected decoder adapts vLLM's [per-tensor validation in v0.14.0](https://github.com/vllm-project/vllm/blob/b17039bccc17b94a2ea107272ad7bc93508708df/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py), [per-head validation in v0.15.0rc1](https://github.com/vllm-project/vllm/blob/58996f3589434d99c320e6ee2460a231135f9641/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py), [NVFP4 dtype in v0.20.0rc1](https://github.com/vllm-project/vllm/blob/5a532c7e0b8b07d9715e64e3ca3546d7b9e5b35a/vllm/config/cache.py), [sparse index allocation in v0.24.0rc1](https://github.com/vllm-project/vllm/blob/7b3d595eb197d714052ce296cc8b124f0dc8af31/vllm/model_executor/models/deepseek_v2.py) and [FP8 block refinement in v0.29.0rc1](https://github.com/vllm-project/vllm/blob/33898f832c53c3e98999e0ec2c689f61ee92a9bc/vllm/model_executor/layers/fused_moe/oracle/fp8.py) to estimate storage without instantiating the runtime. Copyright contributors to the vLLM project. Licensed under the [Apache License, Version 2.0](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE).

The native expert models and config-only reader in `src/aisim_core/sdk/models/`, `src/aisim_core/sdk/memory/kv_cache.py` and `src/aisim_core/sdk/utils.py` adapt vLLM’s [0.28.0 FP8 alignment checks](https://github.com/vllm-project/vllm/blob/2cf0a6915ce544dc493a0990f2ea38d81601128a/vllm/model_executor/layers/quantization/fp8.py), [0.33.0 Triton expert selection](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/layers/fused_moe/experts/triton_moe.py) and [CUDA FP8 capability](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/platforms/cuda.py). The Gemma 4 model follows the [per-rank attention constructor](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/gemma4.py) and [initialized text window](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/src/transformers/models/gemma4/configuration_gemma4.py). The SGLang cache reader follows its [0.5.23 text execution dtype](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/configs/model_config.py). Modified for AISim. Copyright contributors to the vLLM project, the Hugging Face team and the SGLang team. Licensed under Apache-2.0.

The scheduler-capacity bound in `src/aisim_core/sdk/memory/kv_cache.py` adapts and modifies the uniform-page grouping in vLLM’s `_get_kv_cache_groups_uniform_page_size`. AISim uses the physical row width and number of padded groups to bound independent cold requests, including one reserved row. The source functions are in [v0.14.0 `vllm/v1/core/kv_cache_utils.py`](https://github.com/vllm-project/vllm/blob/b17039bccc17b94a2ea107272ad7bc93508708df/vllm/v1/core/kv_cache_utils.py), [v0.31.0 `kv_cache_utils.py`](https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/kv_cache_utils.py), [v0.32.0 `kv_cache_utils.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_utils.py) and [v0.33.0 `vllm/v1/core/kv_cache_planning.py`](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/kv_cache_planning.py). Copyright contributors to the vLLM project. Licensed under the [Apache License, Version 2.0](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE).

The repository-root file `crates/core/src/engine/scheduler/interface.rs` adapts and modifies, from vLLM [v0.34.0 `vllm/v1/core/sched/interface.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/interface.py), the names and call order of `add_request`, `finish_requests`, `has_requests`, `schedule`, `update_from_output` and `make_stats`, and from [`vllm/v1/engine/core.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py) the prefill cadence that the engine passes to `schedule`. The signatures, arguments and results are AISim's own. Copyright contributors to the vLLM project. Licensed under the [Apache License, Version 2.0](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/LICENSE).

Selected synchronous MTP scheduling, uniform full-attention KV allocation,
host-offload behaviors, and the async engine's CPU-tier load polling in the
following repository-root paths are adapted and modified from vLLM `v0.32.0` at
commit
`5df63a7203cdb9328d824a27b682e77c7b9928be`:

- `crates/core/src/engine/cache/vllm_block_pool.rs`
- `crates/core/src/engine/kv_manager/vllm_backend.rs`
- `crates/core/src/engine/kv_manager/g1_manager.rs`
- `crates/core/src/engine/scheduler/vllm/core.rs`
- `crates/core/src/engine/scheduler/vllm/policy.rs`
- `crates/core/src/engine/scheduler/vllm/host_offload.rs`
- `crates/core/src/engine/scheduler/vllm/tests.rs`
- `crates/core/src/engine/scheduler/vllm/mtp_offload_tests.rs`
- `crates/core/src/engine/scheduler/vllm/native_mtp_tests.rs`
- `docs/replay/engine/kv-cache.md` (MTP with host offload; CPU-tier loads)
- `docs/replay/engine/speculation.md` (MTP with host offload)
- `docs/replay/features.md` (MTP/G2 composition boundaries)
- `docs/replay/engine/workers.md` (CPU-tier loads)

Upstream source and regression scenarios:

- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_coordinator.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/core.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/model_runner.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/kv_connector.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_offload/cpu/gpu_worker.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/simple_kv_offload/copy_backend.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/simple_kv_offload/manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/simple_kv_offload/worker.py

Copyright contributors to the vLLM project.

This material is licensed under the Apache License 2.0. The upstream license
at this revision is available at:
https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/LICENSE

These are modified Rust simulation adaptations, not the upstream serving
implementation. The scheduling baseline does not change the provenance or
backend-version labels of AISim's measured performance data.

No root NOTICE file is present at the identified revision. The repository's
Apache-2.0 LICENSE supplies the license text; no upstream source file is vendored.

The grouped-cache config derivation and metadata regression tests in
`src/aisim/support/config_profile.py`,
`tests/unit/test_support_config_profile.py`, and
`tests/unit/test_support_topology.py` are adapted and modified from vLLM's
Inkling cache layout, decoder state construction, and configuration defaults at
commit `98dff2a81d747d1dba01a47f939f48c3526d4206`:

- [`vllm/models/inkling/nvidia/sconv_swa_attn.py`](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/models/inkling/nvidia/sconv_swa_attn.py)
- [`vllm/models/inkling/nvidia/model.py`](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/models/inkling/nvidia/model.py)
- [`vllm/models/inkling/configs.py`](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/models/inkling/configs.py)

Copyright contributors to the vLLM project.

This material is licensed under Apache-2.0; the upstream license at the
identified revision is available at:
https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/LICENSE

AISim modifies these contracts for metadata-only rank-local aggregate
cache sizing and validation, without constructing runtime tensors or a model.
The derived tests use original synthetic geometries and do not copy a
checkpoint fixture. The derived files retain the upstream copyright and
identify the modified source material.

The repository-root files `crates/core/src/engine/scheduler/vllm/core.rs`,
`crates/core/src/engine/kv_manager/{state_cache_manager,vllm_backend}.rs`,
`crates/core/src/engine/kv_manager/state_cache_manager/align.rs`,
`crates/core/src/engine/cache/vllm_block_pool.rs`,
`crates/core/src/engine/kv_manager/g1_manager.rs`,
and `crates/core/src/engine/kv_manager/state_cache_tests.rs` adapt the align-mode
prefill split, state-slot turnover/copy lifetimes and default checkpoint-retention
behavior from vLLM v0.29.0, and, when `junction_checkpoints` is set, its
shared-prefix junction stop, junction retention and same-pass wait, from
immutable commit `98dff2a81d747d1dba01a47f939f48c3526d4206`:

- https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/v1/core/kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/v1/core/kv_cache_coordinator.py
- https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/v1/worker/mamba_utils.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/LICENSE

These are modified Rust simulation adaptations without periodic retention.
Speculative scratch states and internal prefill checkpoints follow the later
revisions named in the sections below.
The identified upstream revision has no root NOTICE file. The repository's
Apache-2.0 LICENSE supplies the license text; no upstream source file is vendored.

The repository-root file `crates/core/src/engine/scheduler/vllm/core.rs` adapts
the scheduler's use of a synchronous KV connector (when the connector is asked
for external tokens, how they are allocated, budgeted and cached, and the
attention-DP prefill cadence check after them) from vLLM v0.31.0, immutable
commit `db9527a46873454610df6dbedf79a36d6bf1a7f6`:

- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/kv_cache_manager.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/LICENSE

This is a modified Rust simulation adaptation; the connector itself runs
outside AISim. The identified upstream revision has no root NOTICE file. The
repository's Apache-2.0 LICENSE supplies the license text; no upstream source
file is vendored.

The repository-root files
`crates/core/src/engine/kv_manager/{state_cache_manager,vllm_backend}.rs`,
`crates/core/src/engine/kv_manager/state_cache_tests.rs`,
`crates/core/src/engine/scheduler/vllm/host_offload.rs` (state checkpoints in
the host tier) and
`python/aisim/src/aisim_core/sdk/memory/deepseek_v4.py` model the
sliding-window prefix-cache retention (`VLLM_PREFIX_CACHE_RETENTION_INTERVAL`,
replay boundaries, the EAGLE/MTP block after a boundary and the DeepSeek V4 MTP
group) and its offload to the host tier of vLLM [`v0.32.0`](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be)
(commit `5df63a7203cdb9328d824a27b682e77c7b9928be`). The modeled functions of the
first four files below are unchanged at main commit
`0d5306aaca3971b620443a3ea779550ffe4d5114`. Files at v0.32.0:

- [`vllm/v1/core/kv_cache_coordinator.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_coordinator.py)
  (`_validate_prefix_cache_retention_interval`, `replay_boundaries`,
  `KVCacheCoordinator.cache_blocks`; lines 33-86 and 354-376)
- [`vllm/v1/core/single_type_kv_cache_manager.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/single_type_kv_cache_manager.py)
  (`SlidingWindowManager._contiguous_blocks_for_hit`,
  `SlidingWindowManager.find_longest_cache_hit`,
  `SlidingWindowManager.reachable_block_mask`; lines 933-1133)
- [`vllm/v1/core/kv_cache_utils.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_utils.py)
  (`_annotate_eagle_groups`; lines 2029-2085)
- [`vllm/models/deepseek_v4/attention.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/deepseek_v4/attention.py)
  (MTP layer without a compressor; line 235)
- [`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py)
  (`RequestOffloadState.storable_chunks`, `_sliding_window_lookup`,
  `_lookup_complete_chunks`, `_reachable_store_block_mask`, `_build_store_jobs`:
  the sliding-window blocks the connector stores in one job with a step's other
  blocks, and the window it loads at a hit; lines 450-481, 708-952 and 1517-1844)

Copyright contributors to the vLLM project. Licensed under Apache-2.0
(https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/LICENSE).
These are modified Rust and Python simulations of the behavior: a retained
boundary is one whole-state copy, and no upstream source file is vendored.


The repository-root files `crates/core/src/engine/kv_manager/grouped_prefix.rs`,
`crates/core/src/engine/kv_manager/state_cache_manager.rs`,
`crates/core/src/engine/kv_manager/state_cache_manager/{align,grouped}.rs`,
`crates/core/src/engine/kv_manager/grouped_prefix_tests.rs` (its test module,
with cases ported from the upstream tests) and
`crates/core/src/engine/kv_manager/grouped.rs` adapt rules of vLLM v0.31.0,
immutable commit `db9527a46873454610df6dbedf79a36d6bf1a7f6`, of vLLM
v0.32.0, immutable commit `5df63a7203cdb9328d824a27b682e77c7b9928be`, and of
vLLM v0.33.0, immutable commit `4ba787ec9959e566d3b587a796dff07673324da5`.
From `kv_cache_coordinator.py`, `block_pool.py` and
`single_type_kv_cache_manager.py`, the block mode of `grouped.rs` adapts the one
block pool of all groups, the capacity cost of a cached hit block that leaves
the free queue and the tail-first free order of a request's cached blocks.
The state cache manager and its grouped module adapt the state block lifecycle
in `single_type_kv_cache_manager.py`: the running block, a hit block, the previous
running block, partial-hit copy sources and destinations, and the prefill
checkpoint block of v0.32.0. The grouped module models when each state key
becomes visible and which positions to search for a reusable state.
In `grouped_prefix.rs`, one rule table keyed by the vLLM version holds the three
rows. The v0.33.0 row follows the rules of v0.32.0, which the listed v0.33.0
files keep for a cache without speculative decoding.
From `kv_cache_coordinator.py`, `grouped_prefix.rs` adapts the hybrid cache-hit
lookup over the spec groups, the hit alignment, the scheduler block, the pinning
of the hit blocks before an allocation and the release of the groups in group
order. From `single_type_kv_cache_manager.py`, it adapts the hit rules of each
attention group type, the copy of an attention hit that ends inside a block
and the cached partial-tail entry. From `kv_cache_manager.py`, it adapts the hit cap,
the junction of a hit, the whole-prompt block count of an admission and the
release of the skipped blocks before an allocation. From `sched/scheduler.py`,
the state cache manager adapts the release of a copied hit block at the end of
its step. Its align module adapts the prefill split and retention boundaries,
including the checkpoint branch of v0.32.0 and the checkpoint position and
validity tests in `kv_cache_interface.py`. The grouped coordinator adapts the
admission cap of a sliding-window group from that same interface.
From `kv_cache_manager.py`, `kv_cache_coordinator.py` and `sched/scheduler.py`,
the grouped coordinator also adapts the local prefix that a decode rank takes for a KV load: the
full-attention hit of a model with Mamba layers unless another group hits
deeper, and otherwise the hit that every group agrees on.
From `single_type_kv_cache_manager.py`, the state cache manager also adapts the count of a state
group's own hit in both admission tests of a KV load. The decode rank then
drops that hit block without holding it.
From `block_pool.py`, it adapts the lookup of one spec group and the free order
of cached blocks. From `kv_cache_utils.py`, it adapts the rule that the hash
block divides the block of every prefix-cacheable group. From `engine/core.py`,
it adapts the block of the align split, which is the smallest block of the
prefix-cacheable groups. From `config/vllm.py`, it adapts the bound on in-flight
tokens that the admission cap uses. The test module ports cases from the
upstream tests listed below.
From `block_pool.py` of v0.31.0, v0.32.0 and v0.33.0,
`crates/core/src/engine/cache/vllm_block_pool.rs` adapts the later keys that one
cached block of a grouped pool holds beside its first key, and their removal
with the block when it is evicted. With the full-attention manager of
`single_type_kv_cache_manager.py`, which registers the prompt's tail entry
again in the cache step that gives a block its full key, it adapts the order
of the blocks of a key: such a block becomes the last block of its tail key.
From v0.31.0, v0.32.0 and v0.33.0, `crates/core/src/engine/kv_manager/vllm_backend.rs`
adapts, from `kv_cache_manager.py`, the whole-prompt admission cost of
`allocate_slots`, its test of the first chunk before the hit blocks are
pinned and the prefill end of a request that resumes after a preemption, and
`grouped_prefix.rs` counts the blocks of that first chunk. From `request.py`,
`vllm_backend.rs` adapts the block hashes that each output token of a request
extends.
`crates/core/src/engine/scheduler/vllm/policy.rs` adapts the whole-prompt test
of `allocate_slots` and, from `sched/scheduler.py`, the token budget of a prompt
without chunked prefill and the stop of the waiting loop at a request that does
not fit, whose hit is searched again at the next step.
`crates/core/src/engine/scheduler/vllm/core.rs` adapts, from
`sched/scheduler.py`, the point where the copied hit blocks of a scheduling
pass are released: after the waiting loop, at the end of the pass.
`crates/core/src/engine/scheduler/vllm/grouped_tests.rs` holds the scheduler
tests of these rules.
`crates/core/src/engine/config.rs` and `grouped_prefix.rs` adapt the startup
check of `kv_cache_utils.py` that the pool holds one request of `max_model_len`
tokens, with the size of each group from `kv_cache_interface.py`, summed per
group.
In v0.33.0 that check is in `kv_cache_planning.py`.
`crates/core/src/perfmodel/fpm/resources.rs` adapts, from
`kv_cache_interface.py`, the startup size of a `MambaSpec` in align mode and the
startup size of a `SlidingWindowSpec`, which is its admission cap, and, from
`config/vllm.py`, the bound on in-flight tokens that the cap uses, with two
concurrent batches, for the peak cache bound of planning.
`config.rs` also refuses
`prefill_schedule_interval` above 1 on the v0.33.0 row, because
`sched/scheduler.py` of v0.33.0 applies that interval without data parallelism
and the simulation does not.
From `sched/scheduler.py` and `kv_cache_interface.py`, `grouped_prefix.rs` also
adapts the rule that only a rank with a Mamba layer in align mode splits its
prefill.
`crates/core/src/engine/scheduler/vllm/core.rs` and `vllm_backend.rs` adapt the
release of the skipped blocks of an ending request on a prefill or decode rank,
before the release of its other blocks.
`vllm_backend.rs` also adapts the two admission tests of an async KV load and
the reservation of the blocks that the loads in flight still need, which
`grouped_prefix.rs` counts by `_request_remaining_blocks` of
`sched/scheduler.py` with the admission cap of a sliding-window group.
`core.rs` also adapts the set of prefills in flight of `sched/scheduler.py`,
so that a decode rank keeps free what its local prefills still need. `core.rs`
also adapts the queue order that serves the requests that hold KV blocks first.
`crates/core/tests/runtime_contract.rs` holds replay tests of these rules.

- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/kv_cache_coordinator.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/kv_cache_interface.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/kv_cache_utils.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/block_pool.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/engine/core.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/config/vllm.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/request.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_coordinator.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_cache_interface.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_utils.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/block_pool.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/core.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/vllm.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/request.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/tests/v1/core/test_mamba_align_chunk_split.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/kv_cache_coordinator.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/kv_cache_interface.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/kv_cache_utils.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/kv_cache_planning.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/block_pool.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/engine/core.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/config/vllm.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/request.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/LICENSE
https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/LICENSE
https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE

These are modified Rust simulation adaptations, restricted to no speculative
decoding, no EAGLE and the default retention only. The identified upstream
revisions have no root NOTICE file. The
repository's Apache-2.0 LICENSE supplies the license text; no upstream source
file is vendored.


The repository-root file `crates/core/src/engine/kv_manager/grouped_transfer.rs`
adapts the P/D transfer rules of vLLM's NIXL connector and KV cache manager
from vLLM v0.31.0, immutable commit `db9527a46873454610df6dbedf79a36d6bf1a7f6`,
from vLLM v0.32.0, immutable commit
`5df63a7203cdb9328d824a27b682e77c7b9928be`, and from vLLM v0.33.0, immutable
commit `4ba787ec9959e566d3b587a796dff07673324da5`: the block clip of each cache
group, the whole-block reads of a full-attention group, the in-window block
count of a decode rank for a sliding-window group, the prefill backoff and
truncation, the blocks that a decode rank pulls, the state pairing and the
copy on each TP rank. The rules count the same blocks in the three versions
and take the bytes that the connector reads for one block of each group from
the profile, so one set of rules covers them.
`crates/core/src/engine/scheduler/vllm/grouped_tests.rs` holds the scheduler
tests of these rules. The native replay pair validation in
`crates/core/src/replay/engine.rs`, the initialized identity comparison in
`crates/core/src/perfmodel/fpm/nixl.rs`, the model and rank head geometry in
`crates/core/src/perfmodel/fpm/nixl/heads.rs`, the physical layout permutations in
`crates/core/src/perfmodel/fpm/nixl/layout.rs`, and profile pairing in
`python/aisim/src/aisim/config/engine.py` adapt the observable model identity,
version, KV head geometry, transfer mode, attention backend and cache dtype checks
of the NIXL handshake. GPU layout resolution in the engine core applies to its TP workers, while the NIXL
worker selects the registered GPU or host buffer layout. The ordinary per-layer head dimensions and TP partition follow
`vllm/model_executor/models/{falcon,llama,mistral,nemotron_h,qwen2,qwen3}.py` at the same three
revisions. The Qwen2-VL and Qwen2.5-VL wrappers select their Qwen2 language model in
`vllm/model_executor/models/{qwen2_vl,qwen2_5_vl}.py`. The stock class names and their release-specific registrations in
`crates/core/src/perfmodel/fpm/nixl/registry.rs` derive from the three model registries. Architecture selection and model-level fields follow
`vllm/model_executor/models/registry.py`, `vllm/config/model.py` and
`vllm/transformers_utils/{config,model_arch_config_convertor}.py`. The NemotronH
attention and Mamba mixer names follow `vllm/model_executor/models/nemotron_h.py`.
GPU page registration and shared addresses follow `register_kv_caches` in
`vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`. The singleton latent KV head follows
`vllm/model_executor/layers/attention/mla_attention.py` at those revisions.
The packed MLA row checks in `crates/core/src/perfmodel/fpm/nixl/layout.rs`
and their regressions in `tests/test_fpm_grouped_workflow.py` also adapt
`_split_remote_packed_rows` at the v0.33.0 revision above: a packed row shared
by several transfer groups cannot be split into per-layer receive regions.
These Rust checks and Python tests are modified adaptations.

- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/model_executor/models/registry.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/model_executor/models/qwen2_vl.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/model_executor/models/qwen2_5_vl.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/transformers_utils/model_arch_config_convertor.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/models/inkling/nvidia/sconv_swa_attn.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/kv_cache_layout.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/config/cache.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/engine/core.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/attention/backends/utils.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/distributed/kv_transfer/kv_connector/utils.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/kv_cache_interface.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/registry.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/qwen2_vl.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/qwen2_5_vl.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/transformers_utils/model_arch_config_convertor.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/inkling/nvidia/sconv_swa_attn.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_cache_layout.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/cache.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/core.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/attention/backends/utils.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/utils.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_cache_interface.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/attention/prefill_prefix_lm_attention.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/registry.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/qwen2_vl.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/qwen2_5_vl.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/transformers_utils/model_arch_config_convertor.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/transformers_utils/config.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/models/inkling/nvidia/sconv_swa_attn.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/kv_cache_layout.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/config/cache.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/engine/core.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/attention/backends/utils.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/utils.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/kv_cache_interface.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/layers/attention/prefill_prefix_lm_attention.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/LICENSE
https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/LICENSE
https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE

This is a modified Rust simulation adaptation, restricted to no speculative
decoding, no HiSparse, no bounded replay window and no `all` Mamba cache mode.
No upstream method body is copied. The identified upstream revisions have no
root NOTICE file. The repository's Apache-2.0 LICENSE supplies the license
text, and no upstream source file is vendored.

`crates/core/src/replay/cross_tp.rs` adapts shard and block-ratio rules from
the following vLLM files at `5a6706eb7264f6906bc32e39863abf7625d59605`.
The source is copyright contributors to the vLLM project and licensed under
Apache-2.0. The Rust replay model modifies these rules to price link work.

- https://github.com/vllm-project/vllm/blob/5a6706eb7264f6906bc32e39863abf7625d59605/vllm/distributed/kv_transfer/kv_connector/utils.py
- https://github.com/vllm-project/vllm/blob/5a6706eb7264f6906bc32e39863abf7625d59605/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py
- https://github.com/vllm-project/vllm/blob/5a6706eb7264f6906bc32e39863abf7625d59605/vllm/distributed/kv_transfer/kv_connector/v1/nixl/validation.py

The Rust pool checks in `crates/core/src/perfmodel/fpm/nixl/roster.rs` adapt the scheduler group and hash block rules in [`vllm/v1/core/kv_cache_utils.py`](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/kv_cache_utils.py) and the kernel block mapping in [`vllm/v1/worker/utils.py`](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/worker/utils.py). Both files are copyright the contributors to the vLLM project and use Apache-2.0.

The vLLM 0.32.0 GPU allocation checks in `crates/core/src/perfmodel/fpm/nixl/roster.rs` and `python/aisim/collector/fpm_forward/runtime_observations.py`, and their cases in `python/aisim/tests/unit/collector/test_runtime_observations.py`, adapt the kernel-block selection and dense-page requirements of the tagged V1 and V2 GPU model runners. The upstream files are copyright the contributors to the vLLM project and use Apache-2.0. [V1 GPU model runner](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu_model_runner.py) · [V2 GPU model runner](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/model_runner.py#L665-L674) · [V2 cache initialization](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/attn_utils.py#L395-L425) · [HiSparse GPU and host allocation](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/hisparse/binding.py#L80-L100) · [Allocation and block selection](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/utils.py) · [Cache views](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_cache_interface.py).

The checkpoint projection in `crates/core/src/perfmodel/fpm/nixl/heads.rs` is a modified Rust adaptation of the Qwen2-VL and Qwen2.5-VL text configuration constructors. Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved. Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved. Both upstream configuration files use Apache-2.0. Neither Transformers revision has a root NOTICE file.

The ordinary Qwen2, Qwen3, Llama, Mistral, Falcon and NemotronH checkpoint projections in the same Rust module follow the corresponding stock Transformers configuration constructors. The ordinary Qwen2 and Qwen3 configurations are copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved. The Llama configuration is copyright 2022 EleutherAI and the HuggingFace Inc. team. The Mistral configuration is copyright 2023 Mistral AI and the HuggingFace Inc. team. The Falcon configuration is copyright 2023 the Falcon authors and HuggingFace Inc. team. All rights reserved. These sources use Apache-2.0.

The stock multimodal text configuration mappings are factual constructor metadata from Transformers 5.10.4 through 5.20.2. These wrappers construct the explicitly selected child class or the enclosing configuration’s default. The modified Rust projection also uses the wrapper-specific child constructor arguments from the six configuration files listed below. Voxtral applies its defaults to a partial text configuration as well. The LLaVA configuration is copyright 2023 Microsoft Research & University of Wisconsin-Madison and the HuggingFace Inc. team. The LLaVA-NeXT and Idefics2 configurations are copyright 2024 The HuggingFace Inc. team. All rights reserved. These sources use Apache-2.0.

- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/llava/configuration_llava.py
- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/llava_next/configuration_llava_next.py
- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/idefics2/configuration_idefics2.py
- Copyright 2025 The HuggingFace Team. All rights reserved. [configuration_fast_vlm.py](https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/fast_vlm/configuration_fast_vlm.py)
- Copyright 2024 HuggingFace Inc. team. All rights reserved. [configuration_got_ocr2.py](https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/got_ocr2/configuration_got_ocr2.py)
- Copyright 2026 The PaddlePaddle Team and The HuggingFace Inc. team. All rights reserved. [configuration_pp_chart2table.py](https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/pp_chart2table/configuration_pp_chart2table.py)
- Copyright 2026 The LightOn Team and The HuggingFace Inc. team. All rights reserved. [configuration_lighton_ocr.py](https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/lighton_ocr/configuration_lighton_ocr.py)
- Copyright 2025 HuggingFace Inc. team. All rights reserved. [configuration_mistral3.py](https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/mistral3/configuration_mistral3.py)
- Copyright 2025 The HuggingFace Inc. team. All rights reserved. [configuration_voxtral.py](https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/voxtral/configuration_voxtral.py)
- https://github.com/huggingface/transformers/blob/18329f1065382e54db698e242cf98bd3f3e5a766/src/transformers/configuration_utils.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/transformers_utils/configs/qianfan_ocr.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/transformers_utils/configs/granite4_vision.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/transformers_utils/configs/qianfan_ocr.py

The RefinedWeb and RefinedWebModel configuration projects the vLLM RWConfig constructor, attribute aliases and computed head dimension. Copyright 2023 The vLLM team. Copyright 2022 the Big Science Workshop and HuggingFace Inc. team. All rights reserved. The upstream source uses Apache-2.0.

- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/transformers_utils/config.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/transformers_utils/config.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/transformers_utils/configs/falcon.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/transformers_utils/configs/falcon.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/transformers_utils/configs/falcon.py

The NemotronH model layer list and its computed layer count follow the stock Transformers configuration. Copyright 2024-2025 NVIDIA Corporation and The HuggingFace Inc. team. All rights reserved. The ordered native loader fallback uses the public Transformers modeling classes from the published wheels allowed by each tagged vLLM release, from Transformers 5.10.4 through 5.20.2. The table in `crates/core/src/perfmodel/fpm/nixl/transformers_models.txt` includes every exported modeling class whose stock `is_backend_compatible` or `_can_set_attn_implementation` can succeed, including classes whose compatibility is unknown. A possible backend in any permitted Transformers version retains the corresponding vLLM release bit. A zero mask identifies a stock class present and incompatible across all permitted versions. vLLM checks a literal class before it tries a dynamic model mapping. The underlying class names are factual package metadata.

- [Transformers 5.10.4 source distribution](https://files.pythonhosted.org/packages/f7/5d/1df789ca27a436ce09de67c8fee6acd2a528d34c28685991f8203e5418ae/transformers-5.10.4.tar.gz), `src/transformers/modeling_utils.py`
- https://github.com/huggingface/transformers/blob/18329f1065382e54db698e242cf98bd3f3e5a766/src/transformers/modeling_utils.py
- https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/requirements/common.txt
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/requirements/common.txt
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/requirements/common.txt

- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/qwen2/configuration_qwen2.py
- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/qwen3/configuration_qwen3.py
- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/llama/configuration_llama.py
- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/mistral/configuration_mistral.py
- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/falcon/configuration_falcon.py
- https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen2/configuration_qwen2.py
- https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen3/configuration_qwen3.py
- https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/llama/configuration_llama.py
- https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/mistral/configuration_mistral.py
- https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/falcon/configuration_falcon.py
- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/nemotron_h/configuration_nemotron_h.py
- https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/nemotron_h/configuration_nemotron_h.py
- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/qwen2_vl/configuration_qwen2_vl.py
- https://github.com/huggingface/transformers/blob/5eddc12edfaf8cafde8c9bae4ccb12f8a139b4f9/src/transformers/models/qwen2_5_vl/configuration_qwen2_5_vl.py
- https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen2_vl/configuration_qwen2_vl.py
- https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen2_5_vl/configuration_qwen2_5_vl.py
- https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/LICENSE


The repository-root file
`python/aisim/collector/fpm_forward/runtime_observations.py` adapts the region
rule of vLLM's NIXL connector from vLLM v0.33.0, immutable commit
`4ba787ec9959e566d3b587a796dff07673324da5`: the regions that the connector
registers for the layers of a model with Mamba layers and a ring, the group ID
of a shared region, the SSM and scratch marks, and the regions that one block
of each cache group reads. The runtime probe import computes the
`transfer_bytes_per_block` of each cache group from them.
`crates/core/src/perfmodel/fpm/nixl/transfer_widths.rs` adapts the same region rules
to verify these byte counts against the worker records before compacting or replaying a profile.
`python/aisim/tests/unit/collector/test_runtime_observations.py` holds the
tests of this rule.

- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/ssm_conv_transfer_utils.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/worker/utils.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE

These are modified Python and Rust adaptations, restricted to storage of whole block
rows, MLA attention layers, Mamba groups of two or more layers and a ring. No
upstream method body is copied. The identified upstream revision has no root
NOTICE file. The repository's Apache-2.0 LICENSE supplies the license text, and
no upstream source file is vendored.


The repository-root file `python/aisim/collector/fpm_forward/glm53flash_points.py`
adapts rules of vLLM v0.33.0, immutable commit
`4ba787ec9959e566d3b587a796dff07673324da5`, for a Mamba cache in align mode
with prefix caching. From `sched/scheduler.py`, `glm_align_stop` adapts the
stops of the last prefill chunk: the last cacheable block boundary and, for a
start inside a block, the next block boundary. From `kv_cache_interface.py`,
`glm_align_stop` adapts the position of the prefill checkpoint and the validity
test of a checkpoint inside the chunk, and `glm_point_blocks` adapts the one
block of a ring group. From `single_type_kv_cache_manager.py`,
`glm_point_blocks` adapts the blocks that a request holds in a Mamba group when
it is admitted: its running block, the cached block of its prefix and the
checkpoint block. The planner generates the GLM-5.3-Flash point list with these
rules. `_glm_align_stop` in
`python/aisim/collector/fpm_forward/runtime/glm53flash/glm53flash_prefix_scheduler.py`
holds the same adaptation of the chunk stops and of the checkpoint test. The
producer refuses a prefill point that vLLM would split.

- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/kv_cache_interface.py
- https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/single_type_kv_cache_manager.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/LICENSE

This is a modified Python adaptation, restricted to no EAGLE, no speculative
blocks, no hash lookahead tokens, no partial hash hits, no shared-prefix
junction stop and no async scheduling. No upstream method body is copied. The identified upstream
revision has no root NOTICE file. The repository's Apache-2.0 LICENSE supplies
the license text, and no upstream source file is vendored.


The inference-mode scope and MSA query-position metadata integration in
`collector/vllm/collect_mla_module.py` and
`collector/vllm/collect_msa_module.py` are adapted (modified) from serving
behavior at vLLM commit `dd10e03f95f94edbea1975c67ace3a35ec9a8a40`:

- `vllm/v1/worker/gpu_model_runner.py` (query positions, common attention metadata,
  and the inference-mode model execution boundary).
- `vllm/models/minimax_m3/nvidia/indexer_msa.py` (MSA positions metadata contract).
- `vllm/models/minimax_m3/nvidia/model.py` (versioned shared top-k buffer layout).

Upstream source:
https://github.com/vllm-project/vllm/tree/dd10e03f95f94edbea1975c67ace3a35ec9a8a40

Copyright contributors to the vLLM project. Licensed under Apache-2.0;
modifications adapt the serving contracts to synthetic collector batches.

The capture-dependent DSA choices of `_dsa_serving_capture_parity` in
`collector/vllm/collect_mla_module.py` are adapted (modified) from vLLM
`v0.32.0` at commit `5df63a7203cdb9328d824a27b682e77c7b9928be`:

- [`vllm/models/deepseek_v32/attention.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/deepseek_v32/attention.py)
  (`_should_prepare_mqa_query`: when the W_UK BMM and the MQA query quantization run).
- [`vllm/model_executor/layers/sparse_attn_indexer.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/sparse_attn_indexer.py)
  (the dense-MHA early return of `sparse_attn_indexer`).

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/LICENSE

Both predicates are modified: the CUDA-stream capture term is replaced by
whether serving captures a step of that size. No upstream file is vendored.


The independently written Rust deferred-queue and post-lookup-touch behavior in
`crates/core/src/engine/scheduler/vllm/{core,host_offload}.rs`
and related G3 fixtures in `crates/core/src/replay/agg_tests.rs` reference vLLM at
immutable revision `6e448d0ea9bf3d88d898b65449ca6dc2aec170ac`:
[`vllm/v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/6e448d0ea9bf3d88d898b65449ca6dc2aec170ac/vllm/v1/core/sched/scheduler.py),
`vllm/v1/core/sched/request_queue.py` and `vllm/v1/kv_offload/tiering/manager.py`.
The upstream project is copyright contributors to the vLLM project and licensed
under Apache-2.0. These repository-root-relative files adapt behavioral contracts;
no upstream method bodies are copied. The Rust implementation and fixtures are
modified for simulation and do not reproduce native filesystem timing.

The KVCR model in these repository-root files is an independently written,
modified Rust simulation adaptation of behavioral contracts of vLLM and KVCR:

- `crates/core/src/engine/kvcr.rs`
- `crates/core/src/engine/scheduler/vllm/kvcr.rs`
- `crates/core/src/engine/scheduler/vllm/kvcr_g3.rs`
- the KVCR call sites in `crates/core/src/engine/scheduler/vllm/host_offload.rs`
- their tests in those files and in `crates/core/tests/kvcr_replay.rs`
- the KVCR sections of `docs/replay/engine/kv-cache.md`

vLLM at commit `68e478651a20e3d23bf939912c38883d511ac3ee`:

- https://github.com/vllm-project/vllm/blob/68e478651a20e3d23bf939912c38883d511ac3ee/vllm/v1/kv_offload/tiering/kvcr/manager.py
- https://github.com/vllm-project/vllm/blob/68e478651a20e3d23bf939912c38883d511ac3ee/vllm/v1/kv_offload/tiering/manager.py
- https://github.com/vllm-project/vllm/blob/68e478651a20e3d23bf939912c38883d511ac3ee/vllm/v1/kv_offload/base.py
- https://github.com/vllm-project/vllm/blob/68e478651a20e3d23bf939912c38883d511ac3ee/vllm/v1/kv_offload/cpu/manager.py
- https://github.com/vllm-project/vllm/blob/68e478651a20e3d23bf939912c38883d511ac3ee/vllm/v1/kv_offload/cpu/policies/lru.py
- https://github.com/vllm-project/vllm/blob/68e478651a20e3d23bf939912c38883d511ac3ee/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py
- https://github.com/vllm-project/vllm/blob/68e478651a20e3d23bf939912c38883d511ac3ee/vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/68e478651a20e3d23bf939912c38883d511ac3ee/LICENSE

KVCR at commit `ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71`:

- https://github.com/ai-dynamo/kvcr/blob/ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71/src/kvcr/runtime/core.py
- https://github.com/ai-dynamo/kvcr/blob/ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71/src/kvcr/runtime/policy_runtime.py
- https://github.com/ai-dynamo/kvcr/blob/ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71/src/kvcr/policy.py
- https://github.com/ai-dynamo/kvcr/blob/ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71/src/kvcr/backends/local_dram.py
- https://github.com/ai-dynamo/kvcr/blob/ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71/src/kvcr/backends/local_dram_pools.py
- https://github.com/ai-dynamo/kvcr/blob/ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71/src/kvcr/backends/local_disk.py
- https://github.com/ai-dynamo/kvcr/blob/ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71/src/kvcr/backends/remote_fw_dram.py
- https://github.com/ai-dynamo/kvcr/blob/ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71/src/kvcr/backends/remote_sources.py

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. Licensed under Apache-2.0:
https://github.com/ai-dynamo/kvcr/blob/ca61ea0cb1cdbaa86dc6b33ab9007be3e9276f71/LICENSE

No upstream method bodies or test fixtures are copied. The adaptation models
which blocks a rank pulls from a hinted peer and when the pull starts and
lands, which blocks KVCR-owned memory stores, evicts and promotes, the order
its LRU and FIFO policies keep, and how long each operation protects the
blocks it reads. With `kvcr.g3` it also models which blocks that
memory writes to KVCR's disk tier and reads back, what a write and a read hold
meanwhile, and the order the disk tier keeps.

The `offloading_v0_32` and `simple_cpu_v0_32` G2 connector profiles in
repository-root files `crates/core/src/engine/host_offload/tier.rs` and
`crates/core/src/engine/scheduler/vllm/{core,host_offload}.rs`, their tests in
those files, and their description in `docs/replay/engine/kv-cache.md` are
independently written, modified Rust simulation adaptations of behavioral
contracts at vLLM tag `v0.32.0` (commit `5df63a7203cdb9328d824a27b682e77c7b9928be`):

- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/simple_kv_offload/manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/simple_kv_offload/worker.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_offload/base.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_offload/cpu/manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_offload/cpu/policies/base.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_offload/cpu/policies/lru.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/scheduler.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/LICENSE

No upstream method bodies or test fixtures are copied. The adaptation models
which blocks each connector stores, when a lookup hits, misses or defers, the
eviction order of the CPU cache, how long a store holds its G1 source blocks,
what a preemption waits for, and the engine step that submits the stores of a
finished request.

With a state cache, the same profiles also keep recurrent states: the
connectors' hybrid lookup and their stores of the states the scheduler hands
off, with the G1 side in repository-root
`crates/core/src/engine/kv_manager/{g1_manager,state_cache_manager,vllm_backend}.rs`.
These follow the connector files above and, at the same commit, the boundary
hand-off, its drain and the hybrid hit in:

- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_coordinator.py

The speculative scheduling/progress corrections in repository-root files
`crates/core/src/engine/scheduler/vllm/{core,policy,tests}.rs` and
`crates/core/src/engine/common/speculative.rs` are independently written,
modified Rust simulation adaptations of behavioral contracts at vLLM commit
`b3563fc65ae0f5359802593d78e7ea097e1fed31`:

- https://github.com/vllm-project/vllm/blob/b3563fc65ae0f5359802593d78e7ea097e1fed31/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/b3563fc65ae0f5359802593d78e7ea097e1fed31/vllm/v1/core/sched/async_scheduler.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/b3563fc65ae0f5359802593d78e7ea097e1fed31/LICENSE

No upstream method bodies or test fixtures are copied. The adaptation models
scheduled draft positions, first-output and preemption state in virtual time;
it does not reproduce asynchronous worker execution. That revision has no
root NOTICE file. The repository LICENSE contains the Apache-2.0 license text.

The async-scheduling admission in repository-root files
`crates/core/src/engine/scheduler/vllm/{core,tests}.rs` is an independently
written, modified Rust simulation adaptation of behavioral contracts at vLLM
tag `v0.28.0` (commit `2cf0a6915ce544dc493a0990f2ea38d81601128a`):

- https://github.com/vllm-project/vllm/blob/2cf0a6915ce544dc493a0990f2ea38d81601128a/vllm/v1/engine/core.py
- https://github.com/vllm-project/vllm/blob/2cf0a6915ce544dc493a0990f2ea38d81601128a/vllm/config/vllm.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/2cf0a6915ce544dc493a0990f2ea38d81601128a/LICENSE

No upstream method bodies or test fixtures are copied. The adaptation models,
in virtual time, which committed batch an arriving request can join while the
engine core keeps a queue of `max_concurrent_batches`; it does not reproduce
asynchronous worker execution. That revision has no root NOTICE file.

The async-scheduling block frees, preemption rules and engine-loop timing in
repository-root files `crates/core/src/engine/scheduler/vllm/core.rs` and
`crates/core/src/engine/scheduler/rank.rs` are an independently written,
modified Rust simulation adaptation of behavioral contracts at vLLM tag
`v0.30.0` (commit `ced6857afa0ea7b2e3f0846a62e1394e90f15607`):

- https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/engine/core.py
- https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/config/parallel.py
- https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/executor/uniproc_executor.py

and of the CUDA-graph dispatch at vLLM tag `v0.32.0` (commit
`5df63a7203cdb9328d824a27b682e77c7b9928be`):

- https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/cudagraph_utils.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/LICENSE
https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/LICENSE

No upstream method bodies or test fixtures are copied. The adaptation models,
in virtual time, when a finished request's blocks return to the pool, which
running request may be preempted while a pass is in flight, when the engine
loop decides a pass and returns the previous pass's outputs, and which passes
run without a CUDA graph; it does not reproduce asynchronous worker execution.
Neither revision has a root NOTICE file.

The following files are derived from vLLM's attention test utilities at tag
`v0.11.0` (commit `b8b302cde434df8c9289a2b465406b47ebab1c2d`):

- `collector/vllm/utils.py`
- `collector/vllm/utils_xpu.py`

Upstream source:
https://github.com/vllm-project/vllm/blob/v0.11.0/tests/v1/attention/utils.py

The Gemma 4 visual-mask behavior and replicated multimodal adapter in
`src/aiconfigurator_core/sdk/models/gemma4.py` and
`src/aiconfigurator_core/sdk/models/blocks/vit.py` are adapted and modified
for performance modeling from vLLM at commit
`d2906091bfc579cebefe3d8e8fb9077397ce9882`:

https://github.com/vllm-project/vllm/blob/d2906091bfc579cebefe3d8e8fb9077397ce9882/vllm/model_executor/models/gemma4.py
https://github.com/vllm-project/vllm/blob/d2906091bfc579cebefe3d8e8fb9077397ce9882/vllm/model_executor/models/gemma4_mm.py

The Gemma 4 source preserves these upstream notices:

Copyright contributors to the vLLM project.
Copyright 2025 The vLLM team.
Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.

This material is licensed under the Apache License 2.0.

The Mistral3 projector topology modeled in
`src/aisim_core/sdk/models/blocks/vit.py` and parsed in
`src/aisim_core/sdk/utils.py`, and Pixtral image geometry and prompt-token
accounting in `src/aisim_core/sdk/backends/base_backend.py`, with regression
coverage in `tests/unit/sdk/models/test_mistral3.py`, are adapted and modified for
performance modeling from vLLM v0.24.0 at immutable commit
`ee0da84ab9e04ac7610e28580af62c365e898389`:

https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/model_executor/models/mistral3.py
https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/model_executor/models/pixtral.py

Copyright contributors to the vLLM project. This material is licensed under
the Apache License 2.0. The upstream license is available at:

https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/LICENSE

The Kimi K2.5 and Kimi K3 vision-tower topology, pooled PatchMerger, and
PatchMergerV2 adapters modeled in
`src/aiconfigurator_core/sdk/models/blocks/vit.py` and parsed in
`src/aiconfigurator_core/sdk/utils.py`, with Kimi K3 rotary-grid validation in
`src/aiconfigurator_core/sdk/backends/base_backend.py` and regression derivatives in
`tests/unit/sdk/models/test_kimi_k25_vision.py` and
`tests/unit/sdk/models/test_kimi_k3_vision.py`, are modified adaptations of the
MoonViT3D implementation that Kimi K3 reuses from Kimi K2.5 in vLLM at commit
`d2906091bfc579cebefe3d8e8fb9077397ce9882`:

- https://github.com/vllm-project/vllm/blob/d2906091bfc579cebefe3d8e8fb9077397ce9882/vllm/model_executor/models/kimi_k25.py
- https://github.com/vllm-project/vllm/blob/d2906091bfc579cebefe3d8e8fb9077397ce9882/vllm/model_executor/models/kimi_k25_vit.py
- https://github.com/vllm-project/vllm/blob/d2906091bfc579cebefe3d8e8fb9077397ce9882/vllm/model_executor/layers/quantization/modelopt.py

The upstream license at that revision is available at:
https://github.com/vllm-project/vllm/blob/d2906091bfc579cebefe3d8e8fb9077397ce9882/LICENSE

The Llama 4 encoder operation topology in
`src/aiconfigurator_core/sdk/models/blocks/vit.py` is adapted (modified) from vLLM's Llama 4
implementation at tag `v0.8.5` (commit
`ba41cc90e8ef7f236347b2f1599eec2cbb9e1f0d`):

https://github.com/vllm-project/vllm/blob/ba41cc90e8ef7f236347b2f1599eec2cbb9e1f0d/vllm/model_executor/models/mllama4.py

Copyright 2025 the LLAMA4, Meta Inc., vLLM, and HuggingFace Inc. team. All rights reserved.

The upstream license at that revision is available at:
https://github.com/vllm-project/vllm/blob/ba41cc90e8ef7f236347b2f1599eec2cbb9e1f0d/LICENSE

Copyright contributors to the vLLM project.

The vLLM `LICENSE` file at commit
`b8b302cde434df8c9289a2b465406b47ebab1c2d` is reproduced verbatim below:

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

## DeepEP

The following files are derived from DeepEP test utilities at commit
`73b6ea4a439ba03a695563f9fd242c8e4b02b37c` and contain NVIDIA modifications:

- `collector/wideep/sglang/deepep/test_internode.py`
- `collector/wideep/sglang/deepep/test_intranode.py`
- `collector/wideep/sglang/deepep/test_low_latency.py`
- `collector/wideep/sglang/deepep/utils.py`

The patch `collector/wideep/vllm/patches/deepep_73b_nvl4.patch` is also a
modification of DeepEP source at that commit.

Upstream source:
https://github.com/deepseek-ai/DeepEP/tree/73b6ea4a439ba03a695563f9fd242c8e4b02b37c

```text
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## SGLang DeepSeek-V4.1 serving contracts

The V4.1 execution and performance-model logic in
`src/aisim_core/sdk/deepseek_v41.py`, `sdk/models/deepseek_v41.py`
(with the same `src/aisim_core/` prefix), and repository-root
`crates/core/src/perfmodel/operators/dsv41.rs` is informed by and modified from
SGLang's serving architecture at immutable commit
`1aa0e962b206102b7c439a4a0c4981cfec6e87bc`:

- `python/sglang/srt/models/deepseek_v4.py` and `deepseek_v2.py`
- `python/sglang/srt/layers/engram.py`
- `python/sglang/srt/layers/attention/dsv4/compressor.py`
- `python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py`
- `python/sglang/srt/layers/attention/deepseek_v4_backend.py`
- `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`
- `python/sglang/kernels/ops/attention/dsv4_attn_metadata_kernels.py`
- `python/sglang/kernels/ops/attention/dsv4/sm90_fp4_indexer.py`
- `python/sglang/benchmark/one_batch.py`

The original integration adapter
`collector/sglang/dsv41_native_runner.py` calls that pinned benchmark's model
builder and request lifecycle. Its component boundaries are modified from
the serving contracts above; it does not copy framework metadata builders.
The original attention-only adapter `collector/sglang/dsv41_attention_runner.py`,
its `tests/unit/collector/test_dsv41_attention.py` fixtures and the attention
section of `collector/sglang/README.dsv41.md` also adapt those API boundaries
(modified), including native dummy-loader post-load order from
`python/sglang/srt/model_loader/loader.py` and random initialization from
`python/sglang/srt/model_loader/weight_utils.py` at the same immutable revision.
They call native attention, pool and request builders; they do not copy those
implementations or represent the isolated stack as the complete model.
The matching loaded-dimension guards in `collector/sglang/dsv41_contract.py`
and their CPU fixtures in `tests/unit/collector/test_dsv41_contract.py` are
modified analytical adaptations of the indexer layout in `dsv41_sparse.py`.
The SM90 index-score arithmetic and query-width formulas in
`crates/core/src/perfmodel/operators/dsv41.rs`, their Rust regression tests,
and `docs/perf-model/models/deepseek-v41.md` are independently expressed, modified
analytical adaptations of those same pinned BF16 indexer contracts.

The measured operator databases referenced by the documentation under
`src/aisim_core/systems/profiles/dsv41/` contain AISim timings
and geometry adapted from the same serving contracts (modified). Their
README and adjacent provenance identify the immutable collection runtime
and source identities. The restored GB300 tables preserve their historical
timings and documented source-audited indexer metadata correction. The
B300 TP4 and TP2 tables are new native measurements with loaded-module dimension
validation; they do not inherit that historical correction.

The FPM table execution identities, geometry, collection sidecars and accompanying
README under `src/aisim_core/systems/profiles/dsv41_fpm/`, including
B300 TP2/TP4 and GB300 TP2 full/bounded measurements, are modified AISim
adaptations of the SGLang serving-contract paths and immutable commit
listed above (Copyright 2023-2024 SGLang Team and SGLang contributors,
Apache-2.0), and of `config.json`, `inference/model.py` and
`DeepSeek_V41_Tech_Report.pdf` from
`deepseek-ai/DeepSeek-V4.1-Flash@fb2764a5cf321eaa5070ca8f9e892818f477c16d`
(Copyright (c) 2023 DeepSeek, MIT; source and license below). The latencies are
new AISim measurements; these files contain no upstream model execution
code. The SGLang source revision identifies the serving-contract reference,
not the entire measured runtime image; the immutable image and captured source
identities remain collection provenance.

Source: https://github.com/sgl-project/sglang/tree/1aa0e962b206102b7c439a4a0c4981cfec6e87bc
Copyright 2023-2024 SGLang Team and SGLang contributors. Licensed under Apache-2.0; its terms are
reproduced in the repository `LICENSE`. These are analytical adaptations,
not a copy of the model execution implementation. The modified analytical
scoring/storage adaptations and their independently written regression cases
also appear in `python/aisim/tests/unit/sdk/models/test_deepseek_v41.py`,
Rust operator/spec unit tests, `docs/perf-model/models/deepseek-v41.md`. They distinguish candidate masking from scoring
and physical FlashMLA cache payload from logical FP4 values.

## SGLang 0.5.19 multimodal frontend and scheduler behavior

The native VL replay path models sgl-project/sglang v0.5.19 at immutable commit
`0bcd822377da7b5718e674eaf9c870d349424dd1`. Repository-root paths:

- `crates/core/src/engine/scheduler/sglang/{host_loop,vision,frontend}.rs` and
  their tests re-implement the observed behavior of `Scheduler.event_loop_overlap`,
  `run_batch`, `recv_requests`, `process_batch_result_prefill`,
  `_batch_encode_per_image_misses`, `MultiModalStaticCache`, `TokenizerManager`,
  `BaseMultimodalProcessor`, the scheduler's receive preparation
  (`managers/scheduler_components/request_receiver.py`) and the Rust multimodal workers'
  feature transport (`RustMmProcessor._use_feature_shm`) as performance models.
  They do not execute or copy the upstream implementation.
- `crates/core/src/engine/scheduler/sglang/core.rs` (disaggregated prefill) and
  `crates/core/src/replay/components/encoder.rs` likewise re-implement the
  observed behavior of `disaggregation/prefill.py` (`SchedulerDisaggregationPrefillMixin`)
  and of `disaggregation/encoder/{runtime,server,receiver,preprocessor}.py`
  (`EncoderScheduler`, `_assign_items_by_modality`, `zmq_to_scheduler`) as
  performance models, without copying the upstream implementation.
- `python/aisim/src/aisim/vl/collect/` instantiates the pinned
  upstream frontend objects unmodified on the serving host and times them from
  the outside; it does not copy or modify their implementations.

Source: https://github.com/sgl-project/sglang/tree/0bcd822377da7b5718e674eaf9c870d349424dd1
Copyright 2023-2024 SGLang Team and SGLang contributors. Licensed under Apache-2.0; its terms are
at https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/LICENSE.

## DeepSeek model configuration files

The following model configuration files are copied from, or formatting-only
adaptations of, the named DeepSeek model repositories:

| AISim file | Upstream revision |
| --- | --- |
| `src/aisim_core/model_configs/deepseek-ai--DeepSeek-R1_config.json` | `deepseek-ai/DeepSeek-R1@56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad` |
| `src/aisim_core/model_configs/deepseek-ai--DeepSeek-V3.2_config.json` | `deepseek-ai/DeepSeek-V3.2@c69397ecfd1fd142e90e3fbad51f4c7e40b9f3d3` |
| `src/aisim_core/model_configs/deepseek-ai--DeepSeek-V4-Flash_config.json` | `deepseek-ai/DeepSeek-V4-Flash@60d8d70770c6776ff598c94bb586a859a38244f1` |
| `src/aisim_core/model_configs/deepseek-ai--DeepSeek-V4.1-Flash_config.json` | `deepseek-ai/DeepSeek-V4.1-Flash@fb2764a5cf321eaa5070ca8f9e892818f477c16d` |
| `src/aisim_core/model_configs/deepseek-ai--DeepSeek-V4-Pro_config.json` | `deepseek-ai/DeepSeek-V4-Pro@b5968e9190ef611bbf34a7229255be88a0e937c1` |

The test fixture
`python/aisim/tests/fixtures/support_matrix/RedHatAI--DeepSeek-V4-Flash-NVFP4-FP8/config.json`
is an unmodified copy of `config.json` from the Red Hat AI quantization of
DeepSeek-V4-Flash at revision `2fbcdd3edcf3eab328afdca42fa8a4ece34dfbb4`.
Red Hat AI publishes the checkpoint under the MIT license. The base
configuration carries the DeepSeek copyright and MIT terms below.
Source: https://huggingface.co/RedHatAI/DeepSeek-V4-Flash-NVFP4-FP8/blob/2fbcdd3edcf3eab328afdca42fa8a4ece34dfbb4/config.json

The V4.1 descriptor and performance formulas in `src/aisim_core/sdk/deepseek_v41.py`,
`src/aisim_core/sdk/models/deepseek_v41.py`, and repository-root
`crates/core/src/perfmodel/operators/dsv41.rs` are AISim performance-model
adaptations of the architecture described by `inference/model.py` and
`DeepSeek_V41_Tech_Report.pdf` at the same V4.1 revision (modified; no model execution code).
Source: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/fb2764a5cf321eaa5070ca8f9e892818f477c16d

Upstream repositories:
https://huggingface.co/deepseek-ai

```text
MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Meta Muse Glimmer model configuration

`src/aisim_core/model_configs/meta-models--Muse-Glimmer-30B_config.json`
is an unmodified copy of `config.json` from the Meta Muse Glimmer model
repository at immutable revision
`f84ecc3a0ea984a4c04542a84269e3d065350a6e`:

https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/f84ecc3a0ea984a4c04542a84269e3d065350a6e/config.json

Copyright owner: Meta Platforms, Inc. and affiliates.

License: Apache License 2.0. The upstream license is available at:
https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/f84ecc3a0ea984a4c04542a84269e3d065350a6e/LICENSE

The Apache License 2.0 terms are reproduced in this distribution's `LICENSE`
file.

## Qwen3.8-Max model configuration files

The following model configuration files are copied byte-for-byte from the
named Qwen model repositories at the immutable revisions shown:

| Packaged file | Upstream revision |
| --- | --- |
| `aisim_core/model_configs/Qwen--Qwen3.8-2.4T-A95B_config.json` | `Qwen/Qwen3.8-2.4T-A95B@207bd685a7e3696cfaff12ded7c6a7ea0f88c996` |
| `aisim_core/model_configs/Qwen--Qwen3.8-2.4T-A95B-FP8_config.json` | `Qwen/Qwen3.8-2.4T-A95B-FP8@d2dc35658bcf77e66643428cb52e774cc3b5bd29` |

Upstream repositories:
https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B and
https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8

Copyright owner: Qwen. The copied files are unmodified. Both upstream
revisions apply the same custom Qwen3.8-Max License, reproduced in full
below:

```text
Qwen3.8-Max License

Copyright (c) 2026 Qwen

Permission is hereby granted, free of charge, to any person obtaining a copy of this software, including the model weights, parameters, configuration files, inference code and associated documentation files (collectively, the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, sell, deploy, host, fine-tune, and create derivative works from (collectively, "Use" or "Using") copies of the Software; and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

1. The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. If the Software (or any derivative works thereof) is Used for any of the licensee's commercial products or services that have more than 100,000,000 monthly active users or US$ 20,000,000 (or equivalent in other currencies) monthly revenue, respective model name must be prominently displayed on the user interface of such product or service; and,

2. If the licensee or any of its affiliates conducts a Model as a Service or AI Work Assistant business, and the aggregate revenue of the licensee and its affiliates exceeds US$50,000,000 (or the equivalent amount in any other currencies) during any consecutive twelve (12) months, the licensee shall obtain a separate license from Qwen before Using the Software or its derivative works for any commercial purpose. The foregoing requirement shall not apply to the licensee's internal Use of the Software, provided that such Use does not make the Software, its outputs, or its underlying model capabilities available to any third party.

"Model as a Service" means giving a third party access to language model inference or fine-tuning (e.g., via API or a hosted endpoint) in a manner that allows such third parties to exercise meaningful control over the inputs, parameters, or training data. This does not include the mere relaying of requests to models hosted by other third parties.
“AI Work Assistant” means an independent AI-powered product primarily designed for AI-assisted coding or office productivity (e.g., Qoder and QwenWork). It does not include: (a) a single-purpose AI tool (such as an AI translation tool); (b) an AI assistant primarily designed for a domain other than coding or office productivity (such as Taobao AI Shopping Assistant or AMap AI Chat); or (c) an AI assistant that is a feature of a product whose primary purpose is not AI-assisted coding or office productivity.

THE SOFTWARE AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL QWEN, ITS AFFILIATES OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE. THE USE OF THE SOFTWARE MUST COMPLY WITH APPLICABLE LAWS AND REGULATIONS, AND MUST NOT INFRINGE THE INTELLECTUAL PROPERTY RIGHTS OF ANY THIRD PARTY.

For any questions regarding this license, please contact model-business@notice.qwencloud.com.
```

## NVIDIA Qwen3.5-397B-A17B-NVFP4-V2 model configuration files

The following files are unmodified copies of the named Hugging Face
configuration files at the immutable revision shown:

| Packaged file | Upstream file and revision |
| --- | --- |
| `src/aisim_core/model_configs/nvidia--Qwen3.5-397B-A17B-NVFP4-V2_config.json` | `config.json` from `nvidia/Qwen3.5-397B-A17B-NVFP4-V2@8f590eae8f10bf55d9a46f79ea0280bde435c9f8` |
| `src/aisim_core/model_configs/nvidia--Qwen3.5-397B-A17B-NVFP4-V2_hf_quant_config.json` | `hf_quant_config.json` from `nvidia/Qwen3.5-397B-A17B-NVFP4-V2@8f590eae8f10bf55d9a46f79ea0280bde435c9f8` |

Upstream repository:
https://huggingface.co/nvidia/Qwen3.5-397B-A17B-NVFP4-V2/tree/8f590eae8f10bf55d9a46f79ea0280bde435c9f8

Copyright owners: NVIDIA CORPORATION & AFFILIATES (the quantized export and
its quantization metadata) and Alibaba Cloud (the base Qwen3.5-397B-A17B
configuration). The copied files are unmodified.

License, as declared by the upstream model card at that revision: the Apache
License, Version 2.0 (`license: apache-2.0`). The upstream repository ships
no separate license or NOTICE file. The base model, Qwen/Qwen3.5-397B-A17B,
uses the same license; its `LICENSE` at revision
`8472618112abcbd45acbcdc58436aff4233c23f7` states "Copyright 2026 Alibaba
Cloud". The license text is in the `LICENSE` file distributed with this
notice. The file digests are recorded in the adjacent
`src/aisim_core/model_configs/QWEN35_397B_NVFP4_V2_PROVENANCE.md`.

## StepFun Step-3.7-Flash model configuration files

The following files are modified adaptations of the named Hugging Face
configuration files at the immutable revisions shown:

| Packaged file | Upstream file and revision |
| --- | --- |
| `src/aisim_core/model_configs/stepfun-ai--Step-3.7-Flash_config.json` | `config.json` from `stepfun-ai/Step-3.7-Flash@5f6244077ac62e04eec3f320501ff8c2b293373a` |
| `src/aisim_core/model_configs/stepfun-ai--Step-3.7-Flash-FP8_config.json` | `config.json` from `stepfun-ai/Step-3.7-Flash-FP8@b3d7916fccac844cca050d7520f2aaa513f9a84f` |

Upstream repositories:
https://huggingface.co/stepfun-ai/Step-3.7-Flash and
https://huggingface.co/stepfun-ai/Step-3.7-Flash-FP8

Copyright owner: StepFun. Both repositories declare the Apache-2.0 license in
their model cards. Its terms are in this repository's `LICENSE` and at
https://www.apache.org/licenses/LICENSE-2.0.

The packaged files are modified. They keep the decoder (`text_config`) fields
that AISim reads, moved to the top level, with these changes:

- The architecture is named `Step3p7FlashForCausalLM` and the model type
  `step3p7`.
- `num_attention_groups` is written as `num_key_value_heads`.
- The MoE fields are written as `num_experts`, `num_experts_per_tok`,
  `first_k_dense_replace`, `n_shared_experts` and `scoring_func`.
- The `layer_types` entries of the MTP layers are dropped.
- In the FP8 file, `quantization_config` keeps `quant_method`,
  `weight_block_size` and `activation_scheme`.

## Qwen3.8-Flash-Next model configuration files

The following model configuration files are copied byte-for-byte from the
named Qwen model repositories at the immutable revisions shown:

| Packaged file | Upstream revision |
| --- | --- |
| `src/aisim_core/model_configs/Qwen--Qwen3.8-Flash-Next_config.json` | `Qwen/Qwen3.8-Flash-Next@de4b8e4d43b917e7706784d8bb445c9af86a3540` |
| `src/aisim_core/model_configs/Qwen--Qwen3.8-Flash-Next-FP8_config.json` | `Qwen/Qwen3.8-Flash-Next-FP8@236dfdf285828023ca3bcd3f37366c58a3469b13` |

Upstream repositories:
https://huggingface.co/Qwen/Qwen3.8-Flash-Next and
https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8

Copyright owner: Qwen. The copied files are unmodified. The FP8 repository is a
quantized derivative of the BF16 repository. Both upstream revisions apply the
same Qwen Community License 1.0, reproduced in full below:

```text
Qwen Community License 1.0

Copyright (c) 2026 Qwen

Permission is hereby granted, free of charge, to any person obtaining a copy of this software, including the model weights, parameters, configuration files, inference code and associated documentation files (collectively, the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, sell, deploy, host, fine-tune, and create derivative works from (collectively, "Use" or "Using") copies of the Software; and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

1. The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. If the Software (or any derivative works thereof) is Used for any of the licensee's commercial products or services that have more than 100,000,000 monthly active users or US$ 20,000,000 (or equivalent in other currencies) monthly revenue, respective model name must be prominently displayed on the user interface of such product or service; and,

2. If the licensee or any of its affiliates conducts a Model as a Service or AI Work Assistant business, the licensee shall obtain a separate license from Qwen before Using the Software or its derivative works for any commercial purpose. The foregoing requirement shall not apply to the licensee's internal Use of the Software, provided that such Use does not make the Software, its outputs, or its underlying model capabilities available to any third party.

"Model as a Service" means giving a third party access to language model inference or fine-tuning (e.g., via API or a hosted endpoint) in a manner that allows such third parties to exercise meaningful control over the inputs, parameters, or training data. This does not include the mere relaying of requests to models hosted by other third parties.
“AI Work Assistant” means an independent AI-powered product primarily designed for AI-assisted coding or office productivity (e.g., Qoder and QwenWork). It does not include: (a) a single-purpose AI tool (such as an AI translation tool); (b) an AI assistant primarily designed for a domain other than coding or office productivity (such as Taobao AI Shopping Assistant or AMap AI Chat); or (c) an AI assistant that is a feature of a product whose primary purpose is not AI-assisted coding or office productivity.

THE SOFTWARE AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL QWEN, ITS AFFILIATES OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE. THE USE OF THE SOFTWARE MUST COMPLY WITH APPLICABLE LAWS AND REGULATIONS, AND MUST NOT INFRINGE THE INTELLECTUAL PROPERTY RIGHTS OF ANY THIRD PARTY.

For any questions regarding this license, please contact model-business@notice.qwencloud.com.
```

## Meta Llama 4

The following bundled model configs are modified copies of Meta Llama 4
checkpoint configuration files:

- `src/aisim_core/model_configs/meta-llama--Llama-4-Scout-17B-16E-Instruct_config.json`
  from revision `92f3b1597a195b523d8d9e5700e57e4fbb8f20d3`:
  https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct/blob/92f3b1597a195b523d8d9e5700e57e4fbb8f20d3/config.json
- `src/aisim_core/model_configs/meta-llama--Llama-4-Maverick-17B-128E-Instruct_config.json`
  from revision `73d14711bcc77c16df3470856949c3764056b617`:
  https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct/blob/73d14711bcc77c16df3470856949c3764056b617/config.json

Required attribution: Llama 4 is licensed under the Llama 4 Community License,
Copyright © Meta Platforms, Inc. All Rights Reserved.

The Llama 4 Community License below is reproduced from the official Meta Llama
repository at commit `0e0b8c519242d5833d8c11bffc1232b77ad7f301`:

https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama4/LICENSE

```text
LLAMA 4 COMMUNITY LICENSE AGREEMENT

Llama 4 Version Effective Date: April 5, 2025

“Agreement” means the terms and conditions for use, reproduction, distribution and modification of the Llama Materials set forth herein.

“Documentation” means the specifications, manuals and documentation accompanying Llama 4 distributed by Meta at https://www.llama.com/docs/overview.

“Licensee” or “you” means you, or your employer or any other person or entity (if you are entering into this Agreement on such person or entity’s behalf), of the age required under applicable laws, rules or regulations to provide legal consent and that has legal authority to bind your employer or such other person or entity if you are entering in this Agreement on their behalf.

“Llama 4” means the foundational large language models and software and algorithms, including machine-learning model code, trained model weights, inference-enabling code, training-enabling code, fine-tuning enabling code and other elements of the foregoing distributed by Meta at https://www.llama.com/llama-downloads.

“Llama Materials” means, collectively, Meta’s proprietary Llama 4 and Documentation (and any portion thereof) made available under this Agreement.

“Meta” or “we” means Meta Platforms Ireland Limited (if you are located in or, if you are an entity, your principal place of business is in the EEA or Switzerland) and Meta Platforms, Inc. (if you are located outside of the EEA or Switzerland).

By clicking “I Accept” below or by using or distributing any portion or element of the Llama Materials, you agree to be bound by this Agreement.

1. License Rights and Redistribution.

a. Grant of Rights. You are granted a non-exclusive, worldwide, non-transferable and royalty-free limited license under Meta’s intellectual property or other rights owned by Meta embodied in the Llama Materials to use, reproduce, distribute, copy, create derivative works of, and make modifications to the Llama Materials.

b. Redistribution and Use.

i. If you distribute or make available the Llama Materials (or any derivative works thereof), or a product or service (including another AI model) that contains any of them, you shall (A) provide a copy of this Agreement with any such Llama Materials; and (B) prominently display “Built with Llama” on a related website, user interface, blogpost, about page, or product documentation. If you use the Llama Materials or any outputs or results of the Llama Materials to create, train, fine tune, or otherwise improve an AI model, which is distributed or made available, you shall also include “Llama” at the beginning of any such AI model name.

ii. If you receive Llama Materials, or any derivative works thereof, from a Licensee as part of an integrated end user product, then Section 2 of this Agreement will not apply to you.

iii. You must retain in all copies of the Llama Materials that you distribute the following attribution notice within a “Notice” text file distributed as a part of such copies: “Llama 4 is licensed under the Llama 4 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.”

iv. Your use of the Llama Materials must comply with applicable laws and regulations (including trade compliance laws and regulations) and adhere to the Acceptable Use Policy for the Llama Materials (available at https://www.llama.com/llama4/use-policy), which is hereby incorporated by reference into this Agreement.

2. Additional Commercial Terms. If, on the Llama 4 version release date, the monthly active users of the products or services made available by or for Licensee, or Licensee’s affiliates, is greater than 700 million monthly active users in the preceding calendar month, you must request a license from Meta, which Meta may grant to you in its sole discretion, and you are not authorized to exercise any of the rights under this Agreement unless or until Meta otherwise expressly grants you such rights.

3. Disclaimer of Warranty. UNLESS REQUIRED BY APPLICABLE LAW, THE LLAMA MATERIALS AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED ON AN “AS IS” BASIS, WITHOUT WARRANTIES OF ANY KIND, AND META DISCLAIMS ALL WARRANTIES OF ANY KIND, BOTH EXPRESS AND IMPLIED, INCLUDING, WITHOUT LIMITATION, ANY WARRANTIES OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. YOU ARE SOLELY RESPONSIBLE FOR DETERMINING THE APPROPRIATENESS OF USING OR REDISTRIBUTING THE LLAMA MATERIALS AND ASSUME ANY RISKS ASSOCIATED WITH YOUR USE OF THE LLAMA MATERIALS AND ANY OUTPUT AND RESULTS.

4. Limitation of Liability. IN NO EVENT WILL META OR ITS AFFILIATES BE LIABLE UNDER ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, TORT, NEGLIGENCE, PRODUCTS LIABILITY, OR OTHERWISE, ARISING OUT OF THIS AGREEMENT, FOR ANY LOST PROFITS OR ANY INDIRECT, SPECIAL, CONSEQUENTIAL, INCIDENTAL, EXEMPLARY OR PUNITIVE DAMAGES, EVEN IF META OR ITS AFFILIATES HAVE BEEN ADVISED OF THE POSSIBILITY OF ANY OF THE FOREGOING.

5. Intellectual Property.

a. No trademark licenses are granted under this Agreement, and in connection with the Llama Materials, neither Meta nor Licensee may use any name or mark owned by or associated with the other or any of its affiliates, except as required for reasonable and customary use in describing and redistributing the Llama Materials or as set forth in this Section 5(a). Meta hereby grants you a license to use “Llama” (the “Mark”) solely as required to comply with the last sentence of Section 1.b.i. You will comply with Meta’s brand guidelines (currently accessible at https://about.meta.com/brand/resources/meta/company-brand/). All goodwill arising out of your use of the Mark will inure to the benefit of Meta.

b. Subject to Meta’s ownership of Llama Materials and derivatives made by or for Meta, with respect to any derivative works and modifications of the Llama Materials that are made by you, as between you and Meta, you are and will be the owner of such derivative works and modifications.

c. If you institute litigation or other proceedings against Meta or any entity (including a cross-claim or counterclaim in a lawsuit) alleging that the Llama Materials or Llama 4 outputs or results, or any portion of any of the foregoing, constitutes infringement of intellectual property or other rights owned or licensable by you, then any licenses granted to you under this Agreement shall terminate as of the date such litigation or claim is filed or instituted. You will indemnify and hold harmless Meta from and against any claim by any third party arising out of or related to your use or distribution of the Llama Materials.

6. Term and Termination. The term of this Agreement will commence upon your acceptance of this Agreement or access to the Llama Materials and will continue in full force and effect until terminated in accordance with the terms and conditions herein. Meta may terminate this Agreement if you are in breach of any term or condition of this Agreement. Upon termination of this Agreement, you shall delete and cease use of the Llama Materials. Sections 3, 4 and 7 shall survive the termination of this Agreement.

7. Governing Law and Jurisdiction. This Agreement will be governed and construed under the laws of the State of California without regard to choice of law principles, and the UN Convention on Contracts for the International Sale of Goods does not apply to this Agreement. The courts of California shall have exclusive jurisdiction of any dispute arising out of this Agreement.
```

## Hugging Face Transformers

The GPT-OSS window size and alternating attention counts in `src/aisim_core/sdk/memory/kv_cache.py` derive from Transformers v5.24.0 when the exported config omits its defaults. Copyright 2025 The HuggingFace Team. [GPT-OSS configuration](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/src/transformers/models/gpt_oss/configuration_gpt_oss.py), [Apache License, Version 2.0](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/LICENSE).

The selected text decoder in `src/aisim_core/sdk/memory/kv_cache.py` and the Gemma4 parser in `src/aisim_core/sdk/utils.py` adapt cache head dimensions, KV head counts, routed expert counts and intermediate widths, Qwen3 attention layouts, and Gemma4 global K/V heads and effective sliding windows from [Transformers v5.24.0](https://github.com/huggingface/transformers/tree/eeee11099135592f1d03c2871fbd3d8132e5a4d7/src/transformers/models), including the [Gemma3 sliding-window pattern](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/src/transformers/models/gemma3/configuration_gemma3.py). The upstream paths are `src/transformers/models/<model>/configuration_<model>.py` for `deepseek_v3`, `gemma3`, `gemma4`, `glm4_moe`, `gpt_oss`, `llama`, `llama4`, `minimax_m2`, `mistral`, `mixtral`, `qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `qwen3_vl` and `qwen3_vl_moe`. The individual files identify Mistral AI, Mixtral AI and HuggingFace Inc. (2023), the Qwen team, Alibaba Group and HuggingFace Inc. (2024), bzantium, Google Inc., the Qwen Team, the LLAMA4 team, the MiniMax AI Team, ZhipuAI Inc. and HuggingFace Inc. (2025), and the HuggingFace Team (2026) as copyright holders. Licensed under the [Apache License, Version 2.0](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/LICENSE).

The selected decoder geometry in `src/aisim_core/sdk/memory/kv_cache.py` also adapts the [Qwen3 constructor](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/qwen3/configuration_qwen3.py) and [DeepSeek-V3 constructor](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/deepseek_v3/configuration_deepseek_v3.py) for dense FFN and MLA dimensions. Copyright 2024 the Qwen team, Alibaba Group and the HuggingFace Inc. team, and 2025 bzantium and the HuggingFace Inc. team. [Apache License, Version 2.0](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/LICENSE).

The Gemma 4 release checks in `src/aisim_core/sdk/utils.py` adapt the rules for Gemma4TextConfig defaults, global attribute access, removing redundant per-layer overrides, and resolving or serializing individual Gemma attention layers. Copyright 2026 the HuggingFace Team and NVIDIA CORPORATION. [Transformers v5.14.1 heterogeneous configuration](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/integrations/heterogeneity/configuration_utils.py), [v5.19.0 Gemma 4 configuration](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/models/gemma4/configuration_gemma4.py), [inherited configuration defaults](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/src/transformers/configuration_utils.py), [Apache License, Version 2.0](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/LICENSE). The inherited rotary attributes follow the Transformers [v5.16.1](https://github.com/huggingface/transformers/blob/93c8b7b485963a10800c91f55304db6be211c2bd/src/transformers/modeling_rope_utils.py) and [v5.17.0](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/modeling_rope_utils.py) readers.

The default sliding/full layer count in `src/aisim_core/sdk/memory/kv_cache.py` is derived from [`Gemma4TextConfig` in Transformers v5.24.0](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/src/transformers/models/gemma4/configuration_gemma4.py). AISim counts the periodic full layers and the required final full layer directly. Copyright 2026 the HuggingFace Team. Licensed under the [Apache License, Version 2.0](https://github.com/huggingface/transformers/blob/eeee11099135592f1d03c2871fbd3d8132e5a4d7/LICENSE).

The `rotate_half` function in `collector/trtllm/collect_mla.py` is copied from
`transformers.models.llama.modeling_llama.rotate_half` in the Hugging Face
Transformers project at tag `v4.57.1`:

https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llama/modeling_llama.py#L109-L113

The Gemma 4 vision-tower graph, bidirectional visual-block mask behavior, and
aspect-ratio-preserving processor math in these files are adapted and modified
for performance modeling from Hugging Face
Transformers at commit `cbc1651a032b923da7f4b44b3d0e6f68e6ba6b55`:

- `src/aiconfigurator_core/sdk/models/blocks/vit.py`
- `src/aiconfigurator_core/sdk/models/gemma4.py`
- `src/aiconfigurator_core/sdk/backends/base_backend.py`

Upstream sources:

- https://github.com/huggingface/transformers/blob/cbc1651a032b923da7f4b44b3d0e6f68e6ba6b55/src/transformers/models/gemma4/modeling_gemma4.py
- https://github.com/huggingface/transformers/blob/cbc1651a032b923da7f4b44b3d0e6f68e6ba6b55/src/transformers/models/gemma4/image_processing_gemma4.py

Copyright 2026 the HuggingFace Team. All rights reserved.
This Gemma 4 material is licensed under the Apache License 2.0.

The Kimi K2.5 and Kimi K3 spatial-temporal vision-tower, processor, and temporal-pooling
behavior in `src/aiconfigurator_core/sdk/models/blocks/vit.py`,
`src/aiconfigurator_core/sdk/utils.py`, and `src/aiconfigurator_core/sdk/backends/base_backend.py`,
with regression derivatives in `tests/unit/sdk/models/test_kimi_k25_vision.py`
and `tests/unit/sdk/models/test_kimi_k3_vision.py`,
are modified adaptations of Hugging Face Transformers at
commit `cbc1651a032b923da7f4b44b3d0e6f68e6ba6b55`:

- https://github.com/huggingface/transformers/blob/cbc1651a032b923da7f4b44b3d0e6f68e6ba6b55/src/transformers/models/kimi_k25/modeling_kimi_k25.py
- https://github.com/huggingface/transformers/blob/cbc1651a032b923da7f4b44b3d0e6f68e6ba6b55/src/transformers/models/kimi_k25/image_processing_kimi_k25.py
- https://github.com/huggingface/transformers/blob/cbc1651a032b923da7f4b44b3d0e6f68e6ba6b55/src/transformers/models/kimi_k25/video_processing_kimi_k25.py

Copyright 2026 the HuggingFace Inc. team. All rights reserved.
Copyright 2026 the HuggingFace Team. All rights reserved.
This material is licensed under the Apache License 2.0.

The upstream license at that revision is available at:
https://github.com/huggingface/transformers/blob/cbc1651a032b923da7f4b44b3d0e6f68e6ba6b55/LICENSE

The Qwen VL `smart_resize` pixel-budget rule in
`python/aisim/src/aisim_core/sdk/backends/base_backend.py`
(`_qwen_smart_resize`) is a modified adaptation of the Qwen2-VL image processor
in Hugging Face Transformers at tag `v4.57.0`:

- https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py

Copyright 2024 the HuggingFace Inc. team. All rights reserved.
This material is licensed under the Apache License 2.0.

The fixed-tile canvas and global-tile logic in
`src/aiconfigurator_core/sdk/backends/base_backend.py`, and the processor metadata
normalization in `src/aiconfigurator_core/sdk/utils.py`, are modified adaptations
of the Llama 4 image processor (Copyright 2025 HuggingFace Inc. team. All rights
reserved.) at tag `v4.51.0` (commit
`0720e206c6ba28887e4d60ef60a6a089f6c1cc76`):

https://github.com/huggingface/transformers/blob/0720e206c6ba28887e4d60ef60a6a089f6c1cc76/src/transformers/models/llama4/image_processing_llama4_fast.py

The upstream license at that revision is available at:
https://github.com/huggingface/transformers/blob/0720e206c6ba28887e4d60ef60a6a089f6c1cc76/LICENSE

The Transformers `LICENSE` file at tag `v4.57.1` is reproduced verbatim below:

```text
Copyright 2018- The Hugging Face team. All rights reserved.

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

## Published FPM dataset pin manifests

The `hf_dataset.json` manifests and adjacent attribution README files under
`python/aisim/src/aisim_core/systems/profiles/` in
`minimax_m27_fpm/`, `dsv4pro_fpm/`, `dsv4flash_fpm/`, `glm52_fpm/`,
`kimi_k3_fpm/` and `inkling_fpm/` adapt published NVIDIA collection metadata
into hash-pinned download indexes (modified). No external timing tables,
model weights or collection implementation are bundled in these directories.

- Source: https://huggingface.co/datasets/nvidia/aisimulate-fpm-dataset/tree/dbfcdd9eb62ea733efbc3f0cbd78277f2960061a
- Immutable revision: `dbfcdd9eb62ea733efbc3f0cbd78277f2960061a`.
- Current location: https://huggingface.co/datasets/ai-dynamo/aisim-data. The
  files moved there byte-identically (same SHA-256) from `data/<rest>` to
  `data/fpm/<rest>`; each `hf_dataset.json` pins the `ai-dynamo/aisim-data`
  commit and the `data/fpm/` paths. The source revision above and its old
  paths remain resolvable in `nvidia/aisimulate-fpm-dataset`.
- Original paths: configuration `manifest.json` files and `fpm/*.metadata.json`
  under `data/MiniMaxAI--MiniMax-M2.7/`, `data/deepseek-ai--DeepSeek-V4-Pro/`,
  `data/deepseek-ai--DeepSeek-V4-Flash-0731/`, `data/nvidia--GLM-5.2-NVFP4/`,
  `data/moonshotai--Kimi-K3/` and `data/thinkingmachines--Inkling-NVFP4/`.
  Each derived pin records the exact artifact paths and SHA-256 values.
- Copyright: NVIDIA CORPORATION & AFFILIATES.
- License: Apache-2.0, as declared in the dataset card at the pinned revision;
  the Apache-2.0 terms are reproduced in this repository's `LICENSE`.
- Modifications: separate deployment roots, explicit development/diagnostic
  admission, canonical loader targets and explicit references to installed
  AISim hardware configurations. Source artifact bytes are unchanged when
  downloaded.

The dataset's root `THIRD_PARTY_NOTICES.md` is explicitly scoped to separate
DeepSeek V4.1 source archives; it is not a license grant for these six models.
This attribution relies on the dataset card for the indexed collection metadata
and does not relicense model weights, producer code or their upstream projects.

## AISim FPM Gym

- Public migrated source: [FPM evaluator and overview](https://github.com/ai-dynamo/aisim/tree/4acab657e054b0ac135599b3a5206899cf831c3e/scripts/fpm_accuracy).
  This is the modified public copy; the predecessor revision and paths follow.
- Revision: `e8221729db2802e822f6919fd68bc2941743385b`.
- Original paths: `src/aisim_fpm/{hf,types,models,evals/fpt}`,
  `dashboard/index.html`, `dashboard/assets/gym.css`, and `tests/test_hf_dataset.py`.
- Derived files: `scripts/fpm_accuracy/`, `pages/fpm-accuracy/`, and
  `tests/fpm_accuracy/test_hf_dataset.py`.
- Copyright: NVIDIA CORPORATION & AFFILIATES.
- License: Apache-2.0; NVIDIA maintainer confirmed permission to migrate and
  publish this code under Apache-2.0.
- Modified: development-only two-predictor evaluation, public overview export,
  GitHub Pages presentation, local import paths, and canonical estimator API
  adaptation with older-wheel compatibility.
- Public dashboard migration: [dashboard source](https://github.com/ai-dynamo/aisim/tree/379d33493610e9adf234374a84bee3be74ccecb8/scripts/fpm_accuracy/dashboard).
- Additional revision: `f934c030afc3a03cb04d8f3ff4709194f7445c98`.
  Original paths: `src/aisim_fpm/dashboard/{data,measurement_heatmaps,visualization,visualization_diagnostics}.py`,
  `dashboard/3d-visualization.html`, `dashboard/assets/visualization.{js,css}`,
  and `tests/test_visualization.py`.
  Derived files: `scripts/fpm_accuracy/dashboard/`,
  `pages/fpm-accuracy/3d-visualization.html`, `pages/fpm-accuracy/assets/visualization.{js,css}`,
  `tests/fpm_accuracy/test_visualization.py`, and its synthetic outputs in
  `tests/fpm_accuracy/fixtures/dashboard/`.
  Modified imports, reduced contracts, GitHub artifact publication, navigation,
  theme integration, and tests. Same NVIDIA copyright and Apache-2.0 license.

## Plotly.js (FPM visualization)

- Upstream: https://github.com/plotly/plotly.js/tree/v3.4.0
- Immutable release tag: `v3.4.0`; original path: `dist/plotly.min.js`.
- Distributed unmodified as `pages/fpm-accuracy/assets/plotly.min.js`.
- Copyright 2012–2026 Plotly, Inc.; MIT license preserved in the bundled header
  and `pages/fpm-accuracy/assets/PLOTLY-LICENSE.txt`. The Pages build copies both.

## Plotly.js (replay dashboard)

- The replay HTML renderer embeds the unmodified Plotly.js bundle supplied by
  the installed `plotly` Python dependency, preserving its version and copyright
  header. No Plotly.js source is vendored in the Python renderer.
- `python/aisim/src/aisim/replay/plotly-js-LICENSE.txt` is an unmodified
  copy of the MIT license from https://github.com/plotly/plotly.js/blob/v3.4.0/LICENSE
  (immutable release tag `v3.4.0`, original path `LICENSE`). It is packaged and
  embedded in generated `report.html` files.
- Copyright (c) 2012–2026 Plotly, Inc. The dashboard template and telemetry
  transformations are AISim code; they do not modify Plotly.js.


## jemalloc

The Python wheel's native extension statically links jemalloc as its Rust
global allocator. It is built, unmodified, from jemalloc 5.3.0 at commit
`e13ca993e8ccb9ba9847cc330696e02839f328f7`, as vendored by the
`tikv-jemalloc-sys` 0.6.1 crate. No jemalloc source is vendored in this
repository.

Upstream source:
https://github.com/tikv/jemalloc/tree/e13ca993e8ccb9ba9847cc330696e02839f328f7

```text
Unless otherwise specified, files in the jemalloc source distribution are
subject to the following license:
--------------------------------------------------------------------------------
Copyright (C) 2002-present Jason Evans <jasone@canonware.com>.
All rights reserved.
Copyright (C) 2007-2012 Mozilla Foundation.  All rights reserved.
Copyright (C) 2009-present Facebook, Inc.  All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice(s),
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice(s),
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDER(S) ``AS IS'' AND ANY EXPRESS
OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO
EVENT SHALL THE COPYRIGHT HOLDER(S) BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
--------------------------------------------------------------------------------
```

## vLLM Kimi KDA state sizing

`src/aisim_core/sdk/memory/kimi_k3.py` and the cache-dtype controls in
`src/aisim/config/engine.py` are adapted and modified from vLLM commit
`a474da28131f61684849b31e29af0eebaaedc383`. Original paths:
`vllm/model_executor/layers/mamba/mamba_utils.py`,
`vllm/model_executor/models/kimi_linear.py`,
`vllm/model_executor/layers/kda.py`,
`vllm/platforms/interface.py`, `vllm/v1/kv_cache_interface.py`,
`vllm/v1/attention/backends/mla/triton_mla.py`, and `vllm/config/cache.py`.
The modified implementation reuses AISim's Kimi model for token KV geometry,
resolves the requested block granularity to fit one state using CPU arithmetic,
and adds AISim validation and diagnostics.

Source: https://github.com/vllm-project/vllm/tree/a474da28131f61684849b31e29af0eebaaedc383

Copyright contributors to the vLLM project.
Licensed under Apache-2.0;
the license is included at the repository root as `LICENSE` and in the Python
distribution. Upstream license:
https://github.com/vllm-project/vllm/blob/a474da28131f61684849b31e29af0eebaaedc383/LICENSE

## GLM-5.3 model configuration files

The following files are unmodified copies of the named Hugging Face
configuration files at the immutable revisions shown:

| Packaged file | Upstream file and revision |
| --- | --- |
| `src/aisim_core/model_configs/zai-org--GLM-5.3_config.json` | `config.json` from `zai-org/GLM-5.3@ba32f8c19c8738e2c57c71798c601d477a7bf844` |
| `src/aisim_core/model_configs/zai-org--GLM-5.3-BF16_config.json` | `config.json` from `zai-org/GLM-5.3-BF16@abf42e6c0e53bc29a875511301e7b7fcd220315b` |

Upstream repositories:
https://huggingface.co/zai-org/GLM-5.3 and
https://huggingface.co/zai-org/GLM-5.3-BF16

Copyright owner: Z.AI. The copied files are unmodified. Both upstream
revisions ship the GLM-5.3 License, reproduced in full below:

```text
GLM-5.3 License

Copyright (c) 2026 Z.AI

Permission is hereby granted, free of charge, to any person or entity (the "Licensee") obtaining a copy of this software — including the model weights, parameters, configuration files, inference and training code, and associated documentation (collectively, the "Software") — to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software; to run, deploy, fine-tune, or otherwise modify the Software and create derivative works from it; and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

1. The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. The Licensee's use of the Software must comply with applicable laws and regulations.

2. "Model as a Service" means giving a third party access to language model inference or fine-tuning (e.g., via API) in a manner that allows such third party to exercise meaningful control over the inputs, parameters, or training data. This does not include (a) end-user products with model capabilities solely embedded within specific features or harnesses, or (b) mere relaying of requests to models hosted by others.
If the Licensee or any of its affiliates operates a Model as a Service business, and the aggregate revenue of the Licensee and its affiliates exceeds 10 billion US dollars (or the equivalent in other currencies) in total over any consecutive 12 months, the Licensee must pass Z.AI's security review before using the Software or its derivative works for any commercial purpose. The scope and method of the security review shall be reasonably determined by Z.AI.

3. THE SOFTWARE AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL Z.AI OR ITS AFFILIATES OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

For any questions regarding this license, please contact glmlicense@z.ai.

-----

版权所有 (c) 2026 Z.AI

特此免费授予任何获得本软件副本的个人或实体（"被许可方"）——包括模型权重、参数、配置文件、推理和训练代码及相关文档（统称"软件"）——不受限制地处理本软件的权利，包括但不限于：使用、复制、修改、合并、发布、分发、再许可和/或销售软件副本；运行、部署、微调或以其他方式修改软件并创建衍生作品；以及允许获得软件的其他人行使上述权利，但须遵守以下条件：

1. 上述版权声明和本许可声明应包含在软件的所有副本或实质性部分中。被许可方对软件的使用必须符合适用法律法规。

2. "模型即服务"指以允许第三方对输入、参数或训练数据行使实质性控制的方式，向第三方提供语言模型推理或微调服务（如通过API）。不包括：(a) 模型能力仅嵌入特定功能或框架中的终端用户产品，或(b) 单纯转发请求至他人托管的模型。
若被许可方或其关联方运营"模型即服务"业务，且被许可方及关联方在任意连续12个月内累计总收入超过100亿美元（或等值其他货币），则被许可方在使用软件或其衍生作品进行任何商业用途之前，须通过Z.AI的安全审查。安全审查的范围和方式由Z.AI合理确定。

3. 软件及其任何输出和结果均按"现状"提供，不附带任何形式的保证，无论是明示还是暗示，包括但不限于适销性、特定用途适用性和不侵权的保证。在任何情况下，Z.AI或其关联方或版权持有人均不对任何索赔、损害或其他责任承担责任，无论该责任是基于合同、侵权或其他方式，因软件或使用软件而产生或与之相关。

如对本许可有任何疑问，请联系 glmlicense@z.ai。
```

## GLM-5.3-Flash configurations and analytical model

Earlier releases included unmodified configurations at
`src/aisim_core/model_configs/zai-org--GLM-5.3-Flash_config.json`,
`nvidia--GLM-5.3-Flash-NVFP4_config.json`, and
`nvidia--GLM-5.3-Flash-NVFP4_hf_quant_config.json` in the same directory.
Sources are Z.AI's `config.json` at
https://huggingface.co/zai-org/GLM-5.3-Flash/tree/eb9eb208eb0d988989d07a6a12d0fdeb5f52574a
and NVIDIA's `config.json` / `hf_quant_config.json` at
https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4/tree/09b04e5e74bca08ca8549fc736d4cdd8624bfde3.
Copyright (c) 2026 Z.AI Co., Ltd. MIT license; the full license is preserved
in the distributed `src/aisim_core/sdk/models/GLM53FLASH_PROVENANCE.md`.

The geometry in `src/aisim_core/sdk/glm53flash.py`,
`src/aisim_core/sdk/models/glm53flash.py`, repository-root
`crates/core/src/perfmodel/operators/glm53flash.rs`, and their GLM tests is a
modified analytical adaptation of those configurations. Execution boundaries
and precision partitions are independently expressed adaptations of
`vllm/models/glm5next/common/{model,attention,kda}.py` and
`vllm/models/glm5next/{nvidia,common}/sparse_indexer.py`,
`vllm/model_executor/layers/logits_processor.py`, and
`vllm/platforms/interface.py` from vLLM at
https://github.com/vllm-project/vllm/tree/db9527a46873454610df6dbedf79a36d6bf1a7f6 (v0.31.0)
(Copyright vLLM contributors, Apache-2.0), and
`python/sglang/srt/models/glm5_next.py`, `python/sglang/srt/models/deepseek_v2.py`,
`python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py`, and
`python/sglang/srt/layers/communicator_mhc.py` and
`python/sglang/srt/layers/logits_processor.py` from SGLang at
https://github.com/sgl-project/sglang/tree/94602c9c2b7cbdb8efd5c52802dac6a1c180089e
(Copyright SGLang contributors, Apache-2.0). No serving implementation is
vendored. Upstream licenses are at `LICENSE` under those immutable revisions;
the repository Apache-2.0 license text applies to these adaptations.

The Hopper SGLang FP8-KV attention precision in
`crates/core/src/perfmodel/operators/glm53flash.rs` and its arithmetic tests
is a modified, independently expressed analytical adaptation of
`python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py` at
https://github.com/sgl-project/sglang/tree/9336681310c7a7153c4fbd7c2b9ae62011899014
(Copyright SGLang contributors, Apache-2.0). Changes: express the raw-FP8
TileLang QK/PV precision as a tensor-core roofline rate on SM90 and verify
the mathematical work with hand-calculated examples; no kernel source is
vendored. The upstream license is preserved by the repository and packaged
Apache-2.0 `LICENSE` text.

## NVIDIA GLM-5.3-NVFP4 model configuration files

The following files are unmodified copies of the named Hugging Face
configuration files at the immutable revision shown:

| Packaged file | Upstream file and revision |
| --- | --- |
| `src/aisim_core/model_configs/nvidia--GLM-5.3-NVFP4_config.json` | `config.json` from `nvidia/GLM-5.3-NVFP4@e3b8f9f2fad29727dfa95e766c5cac18ea1414bf` |
| `src/aisim_core/model_configs/nvidia--GLM-5.3-NVFP4_hf_quant_config.json` | `hf_quant_config.json` from `nvidia/GLM-5.3-NVFP4@e3b8f9f2fad29727dfa95e766c5cac18ea1414bf` |

Upstream repository:
https://huggingface.co/nvidia/GLM-5.3-NVFP4/tree/e3b8f9f2fad29727dfa95e766c5cac18ea1414bf

Copyright owners: NVIDIA CORPORATION & AFFILIATES (the quantized export and
its quantization metadata) and Z.AI (the base GLM-5.3 configuration). The
copied files are unmodified.

License, as declared by the upstream model card at that revision: "License
type: NVIDIA Proprietary", with use governed by the NVIDIA Open Model
Agreement,
https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/
(the card links the unversioned page; the agreement text preserved in the
provenance file named below was retrieved 2026-10-27 and is v. March 9,
2026, page release date April 2, 2026). The card metadata declares
`license_name: nvidia-open-model-license`. The original GLM-5.3 model is
licensed under the GLM-5.3 License (Copyright (c) 2026 Z.AI), which ships in
the upstream repository as `LICENSE`; the card states that the NVIDIA Open
Model Agreement does not modify or supersede it. The full texts of both are
preserved in the adjacent distributed
`src/aisim_core/model_configs/GLM53_NVFP4_PROVENANCE.md`.

The two license texts are also preserved together here so the canonical
wheel notice and the bundled-config inventory bind both sets of terms.
The wording is unchanged from the adjacent provenance file above.

```text
GLM-5.3 License

Copyright (c) 2026 Z.AI

Permission is hereby granted, free of charge, to any person or entity (the "Licensee") obtaining a copy of this software — including the model weights, parameters, configuration files, inference and training code, and associated documentation (collectively, the "Software") — to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software; to run, deploy, fine-tune, or otherwise modify the Software and create derivative works from it; and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

1. The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. The Licensee's use of the Software must comply with applicable laws and regulations.

2. "Model as a Service" means giving a third party access to language model inference or fine-tuning (e.g., via API) in a manner that allows such third party to exercise meaningful control over the inputs, parameters, or training data. This does not include (a) end-user products with model capabilities solely embedded within specific features or harnesses, or (b) mere relaying of requests to models hosted by others.
If the Licensee or any of its affiliates operates a Model as a Service business, and the aggregate revenue of the Licensee and its affiliates exceeds 10 billion US dollars (or the equivalent in other currencies) in total over any consecutive 12 months, the Licensee must pass Z.AI's security review before using the Software or its derivative works for any commercial purpose. The scope and method of the security review shall be reasonably determined by Z.AI.

3. THE SOFTWARE AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL Z.AI OR ITS AFFILIATES OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

For any questions regarding this license, please contact glmlicense@z.ai.

-----

版权所有 (c) 2026 Z.AI

特此免费授予任何获得本软件副本的个人或实体（"被许可方"）——包括模型权重、参数、配置文件、推理和训练代码及相关文档（统称"软件"）——不受限制地处理本软件的权利，包括但不限于：使用、复制、修改、合并、发布、分发、再许可和/或销售软件副本；运行、部署、微调或以其他方式修改软件并创建衍生作品；以及允许获得软件的其他人行使上述权利，但须遵守以下条件：

1. 上述版权声明和本许可声明应包含在软件的所有副本或实质性部分中。被许可方对软件的使用必须符合适用法律法规。

2. "模型即服务"指以允许第三方对输入、参数或训练数据行使实质性控制的方式，向第三方提供语言模型推理或微调服务（如通过API）。不包括：(a) 模型能力仅嵌入特定功能或框架中的终端用户产品，或(b) 单纯转发请求至他人托管的模型。
若被许可方或其关联方运营"模型即服务"业务，且被许可方及关联方在任意连续12个月内累计总收入超过100亿美元（或等值其他货币），则被许可方在使用软件或其衍生作品进行任何商业用途之前，须通过Z.AI的安全审查。安全审查的范围和方式由Z.AI合理确定。

3. 软件及其任何输出和结果均按"现状"提供，不附带任何形式的保证，无论是明示还是暗示，包括但不限于适销性、特定用途适用性和不侵权的保证。在任何情况下，Z.AI或其关联方或版权持有人均不对任何索赔、损害或其他责任承担责任，无论该责任是基于合同、侵权或其他方式，因软件或使用软件而产生或与之相关。

如对本许可有任何疑问，请联系 glmlicense@z.ai。

NVIDIA Open Model Agreement

TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

Release Date: April 2, 2026

NVIDIA Works released under this License are intended to be used permissively and enable the further development of AI technologies. Subject to the terms of this License, NVIDIA confirms that:

- Works are commercially usable.

- You are free to create and distribute Derivative Works.

- NVIDIA does not claim ownership to any outputs generated using the Works or Derivative Works.

By using, reproducing, modifying, distributing, performing or displaying any portion or element of the Works or Derivative Works, or otherwise accepting the terms of this License, you agree to be bound by this License.

1. Definitions.

   “License” shall mean the terms and conditions for use, reproduction, and distribution as defined by Sections 1 through 10 of this document.

   “Legal Entity” shall mean the union of the acting entity and all other entities that control, are controlled by, or are under common control with that entity. For the purposes of this definition, “control” means (i) the power, direct or indirect, to cause the direction or management of such entity, whether by contract or otherwise, or (ii) ownership of fifty percent (50%) or more of the outstanding shares, or (iii) beneficial ownership of such entity.

   “You” (or “Your”) shall mean an individual or Legal Entity exercising permissions granted by this License.

   “Work” shall mean the work of authorship, including machine learning model, software, checkpoints, learnt weights, algorithms, parameters, configuration files and documentation, made available under the License, as indicated by a copyright notice that is included in or attached to the work (an example is provided in the Appendix below).

   “Derivative Works” shall mean any work, whether in source or object form, that is based on (or derived from) the Work and for which the editorial revisions, annotations, elaborations, or other modifications represent, as a whole, an original work of authorship. For the purposes of this License, Derivative Works shall not include works that remain separable from, or merely link (or bind by name) to the interfaces of, the Work and Derivative Works thereof.

2. Grant of License. Subject to the terms and conditions of this License, NVIDIA hereby grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable license to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work and such Derivative Works in source or object form.

   If You institute patent or copyright litigation against any entity (including a cross-claim or counterclaim in a lawsuit) alleging that the Work or an output from the Work constitutes direct or contributory patent or copyright infringement, then any licenses granted to You under this License for that Work shall terminate as of the date such litigation is filed.

3. Redistribution. You may reproduce and distribute copies of the Work or Derivative Works thereof in any medium, with or without modifications, and in source or object form, provided that You meet the following conditions:

      a. You must give any other recipients of the Work a copy of this License; and

      b. You must retain, in the source form of any Derivative Works that You distribute, all copyright, patent, trademark, and attribution notices from the source form of the Work, excluding those notices that do not pertain to any part of the Derivative Works; and

      c. If the Work includes a “NOTICE” text file as part of its distribution, then any Derivative Works that You distribute must include a readable copy of the following attribution notice within a “Notice” text file with such copies and the following statement: “Licensed by NVIDIA Corporation under the NVIDIA Open Model Agreement.”

   You may add Your own copyright statement to Your modifications and may provide additional or different license terms and conditions for use, reproduction, or distribution of Your modifications, or for any such Derivative Works as a whole, provided Your use, reproduction, and distribution of the Work otherwise complies with the conditions stated in this License.

4. Trademarks. This License does not grant permission to use the trade names, trademarks, service marks, or product names of NVIDIA, except as required for reasonable and customary use in describing the origin of the Work and reproducing the content of the NOTICE file.

5. Disclaimer of Warranty. Unless required by applicable law or agreed to in writing, NVIDIA provides the Work on an “AS IS” BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied, including, without limitation, any warranties or conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A PARTICULAR PURPOSE. You are solely responsible for determining the appropriateness of using or redistributing the Work and assume any risks associated with Your exercise of permissions under this License.

6. Limitation of Liability. In no event and under no legal theory, whether in tort (including negligence), contract, or otherwise, unless required by applicable law (such as deliberate and grossly negligent acts) or agreed to in writing, shall NVIDIA be liable to You for damages, including any direct, indirect, special, incidental, or consequential damages of any character arising as a result of this License or out of the use or inability to use the Work, a Derivative Work or an output from the Work or Derivative Work (including but not limited to damages for loss of goodwill, work stoppage, computer failure or malfunction, or any and all other commercial damages or losses), even if NVIDIA has been advised of the possibility of such damages.

7. Accepting Warranty or Additional Liability. While redistributing the Work or Derivative Works thereof, You may choose to offer, and charge a fee for, acceptance of support, warranty, indemnity, or other liability obligations and/or rights consistent with this License. However, in accepting such obligations, You may act only on Your own behalf and on Your sole responsibility, not on behalf of NVIDIA, and only if You agree to indemnify, defend, and hold NVIDIA harmless for any liability incurred by, or claims asserted against, NVIDIA by reason of your accepting any such warranty or additional liability. You will indemnify and hold harmless NVIDIA from and against any claim by any third party arising out of or related to your use or distribution of the Works, Derivative Works thereof, or output from the Works or Derivative Works.

8. Feedback. NVIDIA appreciates your feedback, and You agree that NVIDIA may use it without restriction or compensation to You.

9. Governing Law. This Agreement will be governed in all respects by the laws of the United States and the laws of the State of Delaware, without regard to conflict of laws principles or the United Nations Convention on Contracts for the International Sale of Goods. The state and federal courts residing in Santa Clara County, California will have exclusive jurisdiction over any dispute or claim arising out of or related to this Agreement, and the parties irrevocably consent to personal jurisdiction and venue in those courts; except that, either party may apply for injunctive remedies or an equivalent type of urgent legal relief in any jurisdiction.

10. Trade and Compliance. You agree to comply with all applicable export, import, trade and economic sanctions laws and regulations, as amended, including without limitation U.S. Export Administration Regulations and Office of Foreign Assets Control regulations. These laws include restrictions on destinations, end-users and end-use.

(v. March 9, 2026)

End of terms and conditions
```

## NVIDIA Nemotron 3.5 Super VL NVFP4 model configuration files

The following files are unmodified copies of the named Hugging Face
configuration files at the immutable revision shown:

| Packaged file | Upstream file and revision |
| --- | --- |
| `src/aisim_core/model_configs/nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4_config.json` | `config.json` from `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@da5b2650a835292c678994a1fa3fb653250fb508` |
| `src/aisim_core/model_configs/nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4_hf_quant_config.json` | `hf_quant_config.json` from `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@da5b2650a835292c678994a1fa3fb653250fb508` |

Upstream repository:
https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/tree/da5b2650a835292c678994a1fa3fb653250fb508

Copyright owner: NVIDIA CORPORATION & AFFILIATES. The copied files are
unmodified.

License, as declared by the upstream model card at that revision: the
OpenMDW License Agreement, version 1.1 (OpenMDW-1.1),
https://openmdw.ai/license/1-1/. The card metadata declares
`license: other` and `license_name: openmdw-1.1`, and the upstream
repository ships no separate license file. The full agreement text is
preserved in the adjacent distributed
`src/aisim_core/model_configs/NEMOTRON35_SUPER_VL_NVFP4_PROVENANCE.md`.

```text
OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)

By exercising rights granted to you under this agreement, you accept and agree to its terms.

As used in this agreement, “Model Materials” means the materials provided to you under this agreement, consisting of: (1) one or more machine learning models (including architecture and parameters); and (2) all related artifacts (including associated data, documentation and software) that are provided to you hereunder.

Subject to your compliance with this agreement, permission is hereby granted, free of charge, to deal in the Model Materials without restriction, including under all copyright, patent, database, and trade secret rights included or embodied therein.

If you distribute any portion of the Model Materials, you shall retain in your distribution (1) a copy of this agreement, and (2) all copyright notices and other notices of origin included in the Model Materials that are applicable to your distribution.

If you file, maintain, or voluntarily participate in a lawsuit against any person or entity asserting that the Model Materials directly or indirectly infringe any patent or copyright, then all rights and grants made to you hereunder are terminated, unless that lawsuit was in response to a corresponding lawsuit first brought against you.

This agreement does not impose any restrictions or obligations with respect to any use, modification, or sharing of any outputs generated by using the Model Materials.

THE MODEL MATERIALS ARE PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE, NONINFRINGEMENT, ACCURACY, OR THE ABSENCE OF LATENT OR OTHER DEFECTS OR ERRORS, WHETHER OR NOT DISCOVERABLE, ALL TO THE GREATEST EXTENT PERMISSIBLE UNDER APPLICABLE LAW.

YOU ARE SOLELY RESPONSIBLE FOR (1) CLEARING RIGHTS OF OTHER PERSONS THAT MAY APPLY TO THE MODEL MATERIALS OR ANY USE THEREOF, INCLUDING WITHOUT LIMITATION ANY PERSON’S COPYRIGHTS OR OTHER RIGHTS INCLUDED OR EMBODIED IN THE MODEL MATERIALS; (2) OBTAINING ANY NECESSARY CONSENTS, PERMISSIONS OR OTHER RIGHTS REQUIRED FOR ANY USE OF THE MODEL MATERIALS; OR (3) PERFORMING ANY DUE DILIGENCE OR UNDERTAKING ANY OTHER INVESTIGATIONS INTO THE MODEL MATERIALS OR ANYTHING INCORPORATED OR EMBODIED THEREIN.

IN NO EVENT SHALL THE PROVIDERS OF THE MODEL MATERIALS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE MODEL MATERIALS, THE USE THEREOF OR OTHER DEALINGS THEREIN.
```

## vLLM DeepSeek V4 cache sizing

`src/aisim_core/sdk/memory/deepseek_v4.py` and the indexer cache-dtype
control in `src/aisim/config/engine.py` are adapted and modified from vLLM
commit `c5c116138267ac738bc262495326d28ffff834a2`. Original paths:
`vllm/models/deepseek_v4/attention.py`, `vllm/models/deepseek_v4/compressor.py`,
`vllm/v1/attention/backends/mla/sparse_swa.py`, `vllm/v1/kv_cache_interface.py`,
`vllm/v1/core/kv_cache_utils.py`, `vllm/v1/core/single_type_kv_cache_manager.py`,
and `vllm/config/attention.py`. The modified implementation computes DeepSeek V4
cache pages, packed cache groups and resident sliding-window blocks with CPU
arithmetic, maps them onto AISim's state cache, and adds AISim
validation and diagnostics.

Source: https://github.com/vllm-project/vllm/tree/c5c116138267ac738bc262495326d28ffff834a2

Copyright contributors to the vLLM project.
Licensed under Apache-2.0;
the license is included at the repository root as `LICENSE` and in the Python
distribution. Upstream license:
https://github.com/vllm-project/vllm/blob/c5c116138267ac738bc262495326d28ffff834a2/LICENSE

## SemiAnalysis AgentX simulation-performance fixture

`python/aisim/tools/simulation_perf_gate/fixtures/agentx.jsonl` is derived
from `traces.jsonl` in the SemiAnalysis dataset
https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740
at revision `8fecd2fc56694469f758f0afbbb6335ad3043740`.
`python/aisim/tools/simulation_perf_gate/fixtures/DATASET_CARD.md` is adapted
from upstream `README.md` at the same revision. Modified by NVIDIA: omitted the
distribution-plot section and added a source and scope note. The remaining
upstream text and license declaration are retained.

Upstream authors: SemiAnalysis. The upstream card supplies no separate
copyright or NOTICE statement. License: Apache License 2.0, declared in the
pinned dataset card and reproduced in `fixtures/LICENSE`.

Modified by NVIDIA: selected four complete plays and normalized JSON whitespace.
The original play retains its rows-API representation; the three added plays
retain their raw JSONL request values, dependencies, hashes, and timestamps.
See the adjacent fixture README and `agentx.json` manifest for the source,
play identities, counts, and content checksum.

## NVIDIA Dynamo CI callback contract

The callback contract harness in `scripts/performance/check_dynamo_callback.py`
compiles NVIDIA Dynamo's `lib/bindings/python/rust/llm/ais_callback.rs` at commit
`df666fbc6284e540ea0f5cac613da7f992b1fc7b` with the real AISim core. It does not change the
callback. It only appends the AISim contract tests to a temporary copy. Its
minimal trait interfaces are adapted from `lib/mocker/src/common/perf_model.rs`
and `lib/router/scheduler/src/prefill_load.rs` at the same immutable commit:
https://github.com/ai-dynamo/dynamo/blob/df666fbc6284e540ea0f5cac613da7f992b1fc7b/lib/mocker/src/common/perf_model.rs
https://github.com/ai-dynamo/dynamo/blob/df666fbc6284e540ea0f5cac613da7f992b1fc7b/lib/router/scheduler/src/prefill_load.rs

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under Apache-2.0; the full license is reproduced in `LICENSE`.
Upstream license: https://github.com/ai-dynamo/dynamo/blob/df666fbc6284e540ea0f5cac613da7f992b1fc7b/LICENSE
The harness modifies their module placement to test the callback independently
of the Dynamo scheduler; it does not replace callback or estimator behavior.

## SGLang simulator and HiSim feature definitions

The per-request feature set of the learned forward-pass model
(`REQUEST_FEATURE_NAMES` in `python/aisim/src/aisim_core/sdk/fpm_learned.py` and
`REQUEST_FEATURE_NAMES` in `crates/core/src/perfmodel/fpm/learned.rs`,
relative to the repository root) is a re-implementation of the 18 batch
features defined by `MLTimePredictor.FEATURE_NAMES` in the SGLang simulator,
and the 32 `(present, past, extend)` request slots follow the feature layout
of HiSim's XGBoost predictor. No upstream source code is copied; the feature
names, ordering, and formulas were adapted so that models trained for either
tool line up with this one.

Upstream sources:
- https://github.com/sgl-project/sglang/blob/59799a368793b9f795baf59b067233a65ad8e38e/tools/sglang-simulator/src/sglang_simulator/time_predictor/ml.py
  (SGLang, Apache License 2.0; copyright the SGLang project contributors)
- https://github.com/alibaba/tair-kvcache/blob/85402f1a012fb4279be5bb4b57613bb0a067d361/hisim/src/hisim/time_predictor/aiconfigurator.py
  (HiSim, Alibaba tair-kvcache, Apache License 2.0; copyright Alibaba Group)

Both upstream licenses at the identified revisions:
https://github.com/sgl-project/sglang/blob/59799a368793b9f795baf59b067233a65ad8e38e/LICENSE
https://github.com/alibaba/tair-kvcache/blob/85402f1a012fb4279be5bb4b57613bb0a067d361/LICENSE

The AISim files are modified re-implementations, not verbatim copies.
Both derived files carry the source URLs and revisions in their headers.

## SGLang v0.5.20 transferred-prompt publication at running admission and release on ready-queue cancellation

The following repository-root files independently model transferred-prompt publication at running admission and release on ready-queue cancellation:

- `crates/core/src/engine/kv_manager/sglang_backend.rs`
- `crates/core/src/engine/scheduler/sglang/core.rs`
- `crates/core/src/engine/scheduler/sglang/tests.rs`
- `crates/core/src/replay/disagg_tests.rs`
- `crates/core/src/replay/handoff.rs`

The modified Rust behavior and synthetic regression fixtures adapt the contract
observed in SGLang v0.5.20, commit `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`.
Original source paths: python/sglang/srt/disaggregation/decode.py (get_new_prebuilt_batch), python/sglang/srt/disaggregation/decode_schedule_batch_mixin.py (process_prebuilt), and python/sglang/srt/managers/scheduler.py (waiting-queue cancellation).

Source: https://github.com/sgl-project/sglang/tree/94602c9c2b7cbdb8efd5c52802dac6a1c180089e

Copyright 2023-2024 SGLang Team and SGLang contributors. Apache-2.0;
the upstream license is at
https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE
and its full text is included in this repository as `LICENSE`.
Modified for AISim request leases, physical page accounting and replay.
No serving implementation, production request content or upstream test fixture is vendored.

## SGLang v0.5.20 partial-edge access recency and reinsertion of an already cached prefix

The following repository-root files independently model partial-edge access recency and reinsertion of an already cached prefix:

- `crates/core/src/engine/cache/radix_cache.rs`

The modified Rust behavior and synthetic regression fixtures adapt the contract
observed in SGLang v0.5.20, commit `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`.
Original source paths: python/sglang/srt/mem_cache/radix_cache.py (_match_prefix_helper and _insert_helper).

Source: https://github.com/sgl-project/sglang/tree/94602c9c2b7cbdb8efd5c52802dac6a1c180089e

Copyright 2023-2024 SGLang Team and SGLang contributors. Apache-2.0;
the upstream license is at
https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE
and its full text is included in this repository as `LICENSE`.
Modified for AISim request leases, physical page accounting and replay.
No serving implementation, production request content or upstream test fixture is vendored.

## SGLang v0.5.20 stable length-policy retraction order and post-release cache eviction toward the survivor reserve

The following repository-root files independently model stable length-policy retraction order and post-release cache eviction toward the survivor reserve:

- `crates/core/src/engine/scheduler/sglang/core.rs`
- `crates/core/src/engine/scheduler/sglang/decode.rs`
- `crates/core/src/engine/scheduler/sglang/tests.rs`

The modified Rust behavior and synthetic regression fixtures adapt the contract
observed in SGLang v0.5.20, commit `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`.
Original source paths: python/sglang/srt/managers/schedule_batch.py (_get_decode_retraction_order, retract_decode and release_req).

Source: https://github.com/sgl-project/sglang/tree/94602c9c2b7cbdb8efd5c52802dac6a1c180089e

Copyright 2023-2024 SGLang Team and SGLang contributors. Apache-2.0;
the upstream license is at
https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE
and its full text is included in this repository as `LICENSE`.
Modified for AISim request leases, physical page accounting and replay.
No serving implementation, production request content or upstream test fixture is vendored.

## SGLang v0.5.20 completed source-prompt publication before the transfer hold

The following repository-root files independently model completed source-prompt publication before the transfer hold:

- `crates/core/src/engine/scheduler/sglang/core.rs`
- `crates/core/src/engine/scheduler/sglang/tests.rs`

The modified Rust behavior and synthetic regression fixtures adapt the contract
observed in SGLang v0.5.20, commit `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`.
Original source paths: python/sglang/srt/disaggregation/prefill.py (process_batch_result_disagg_prefill).

Source: https://github.com/sgl-project/sglang/tree/94602c9c2b7cbdb8efd5c52802dac6a1c180089e

Copyright 2023-2024 SGLang Team and SGLang contributors. Apache-2.0;
the upstream license is at
https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE
and its full text is included in this repository as `LICENSE`.
Modified for AISim request leases, physical page accounting and replay.
No serving implementation, production request content or upstream test fixture is vendored.

## SGLang cache publication and KV event cadence

The modified behavior and synthetic tests in `crates/core/src/engine/kv_manager/sglang_backend.rs`, `crates/core/src/engine/scheduler/sglang/core.rs`, `crates/core/src/engine/scheduler/sglang/decode.rs`, `crates/core/src/engine/scheduler/sglang/host_loop.rs`, and `crates/core/src/engine/scheduler/sglang/tests.rs` adapt the cache insert points and event queue/publish contract from SGLang v0.5.20, immutable commit `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`: `python/sglang/srt/mem_cache/radix_cache.py`, `python/sglang/srt/mem_cache/events.py`, `python/sglang/srt/managers/scheduler.py`, `python/sglang/srt/managers/scheduler_components/batch_result_processor.py`, and `python/sglang/srt/managers/scheduler_components/metrics_reporter.py`. Source: https://github.com/sgl-project/sglang/tree/94602c9c2b7cbdb8efd5c52802dac6a1c180089e . Copyright 2023-2024 SGLang Team and contributors, Apache-2.0. The license text is included as `LICENSE`. Modified for AISim request leases, overlap observation, and physical page accounting. No production fixture is included.

Running-request cancellation retains its KV lease until the in-flight forward
is observed, adapting `Scheduler.abort_request` and result-time
`release_kv_cache` from the same pinned scheduler and batch-result sources.

## SGLang v0.5.22 decode radix cache and decode waiting-queue order

The following repository-root files independently model the decode server's opt-in radix cache and its arrival-order waiting queue:

- `crates/core/src/engine/config.rs`
- `crates/core/src/engine/scheduler/sglang/config.rs`
- `crates/core/src/engine/scheduler/sglang/tests.rs`
- `python/aisim/src/aisim/config/engine.py`

The modified Rust behavior, configuration validation and synthetic regression
fixtures adapt the contract observed in SGLang v0.5.22, commit
`baa9befa381511cd4d56f83980951e5a45fffc6d`.
Original source paths: python/sglang/srt/arg_groups/fields/disagg.py (disaggregation_decode_enable_radix_cache), python/sglang/srt/arg_groups/pd_disaggregation_hook.py (handle_pd_disaggregation), python/sglang/srt/mem_cache/registry.py (decode tree-cache selection), python/sglang/srt/managers/schedule_policy.py (_validate_and_adjust_policy), and python/sglang/srt/disaggregation/decode.py (waiting-queue batch selection).

Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d

Copyright 2023-2024 SGLang Team and SGLang contributors. Apache-2.0;
the upstream license is at
https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/LICENSE
and its full text is included in this repository as `LICENSE`.
Modified for AISim request leases, physical page accounting and replay.
No serving implementation, production request content or upstream test fixture is vendored.

## SGLang 0.5.21 collector serving-shape adaptation

The synthetic batch staging in repository-root file
`python/aisim/collector/sglang/collect_mla_module.py` adapts the native
padded-decode buffer contract at SGLang revision
`e00930c5489053f26d86b179cee0d087f846acbb`:

- `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`
  (`DecodeCudaGraphRunner.load_batch`).
- `python/sglang/srt/model_executor/cuda_graph_buffer_registry.py`.
- `python/sglang/srt/model_executor/runner_utils/buffers.py`.

Source: https://github.com/sgl-project/sglang/tree/e00930c5489053f26d86b179cee0d087f846acbb

Copyright SGLang Team and contributors, Apache-2.0. Upstream license:
https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/LICENSE

Modified for isolated synthetic attention collection: preserve real request
counts in performance keys while staging sentinel slots for native graph
buckets. The evidence harness calls the installed native runner; it does not
vendor its implementation. This source attribution does not assert separate
OSRB approval.

## AISimulate heterogeneous AFD and super-node behavior

The heterogeneous-node and fabric-tier behavior in the repository-root files
listed below is adapted and reimplemented for the native worker-role architecture
from the AISimulate fork at immutable commit
`af56328c4ba7ffa1b8c42c8375244568c2e7bb8c`:

https://github.com/LPhgh/aisimulate/tree/af56328c4ba7ffa1b8c42c8375244568c2e7bb8c

| Derived files (repository-root paths) | Original paths at the pinned revision |
| --- | --- |
| `crates/core/src/perfmodel/common/system_spec.rs`, `crates/core/src/perfmodel/operators/communication.rs`, `crates/core/src/perfmodel/operators/afd_comm.rs`, `crates/core/src/perfmodel/afd/model.rs`, `crates/core/src/perfmodel/afd/execution.rs` | `crates/core/src/perfmodel/common/system_spec.rs`, `crates/core/src/perfmodel/operators/communication.rs`, `python/aisimulate/src/aiconfigurator_core/sdk/operations/afd_transfer.py`, `python/aisimulate/src/aiconfigurator/sdk/inference_session.py` |
| `crates/core/src/engine/config.rs`, `crates/core/src/perfmodel/afd/mod.rs`, `python/aisim/src/aisim/sweeper/afd_parallel.py`, `python/aisim/src/aisim/sweeper/search_space.py`, `python/aisim/src/aisim/compiler.py` | `python/aisimulate/src/aiconfigurator_core/sdk/config.py`, `python/aisimulate/src/aiconfigurator/sdk/task_v2.py`, `python/aisimulate/src/aiconfigurator/sdk/pareto_analysis.py` |
| `docs/replay/engine/analytical.md`, `docs/sweeper/afd-topology.md` | `docs/cli/legacy-aic-user-guide.md`, `python/aisimulate/docs/advanced_tuning.md` |

All listed derivatives are modified. New rank-mapping preparation and regression
tests were written for the current implementation; the old Python execution path
was not imported. Upstream material retains its original copyright:
Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Applicable license: Apache License 2.0, preserved in the repository `LICENSE`.
The upstream license is available at:
https://github.com/LPhgh/aisimulate/blob/af56328c4ba7ffa1b8c42c8375244568c2e7bb8c/LICENSE

## AIPerf request metric compatibility

- Derived files: the request metric populations in
  `crates/core/src/replay/report.rs` and `crates/core/src/replay/report/bounded.rs`,
  the selector names in `python/aisim/src/aisim/aiperf_metrics.py`, and
  `tests/fixtures/aiperf_0.13.0_request_metrics.json`.
- Source: [ai-dynamo/aiperf](https://github.com/ai-dynamo/aiperf/tree/v0.13.0),
  release `v0.13.0` (commit `794f8bb75f8582f22e412d7e650fc71ca2a3d21a`).
- Original paths: `src/aiperf/metrics/types/ttft_metric.py`,
  `request_latency_metric.py`, `inter_token_latency_metric.py`,
  `output_token_throughput_metrics.py`, and `src/aiperf/metrics/accumulator.py`.
- Copyright: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- License: Apache-2.0 (the repository's `LICENSE` includes the license text).
- Modifications: independent implementation of the pinned request metric
  definitions in native replay reporting, with nearest-rank percentiles.
  The fixture holds values computed by the pinned AIPerf metric classes with
  `benchmarks/evidence/aiperf-metrics/aiperf_expected.py`.
  No AIPerf runtime dependency or source files are bundled.

## vLLM SM90 sparse MLA runtime test fixture

`python/aisim/tests/unit/collector/test_runtime_adapter.py` contains a modified,
synthetic CPU fixture informed by the backend identity, supported cache shape,
block size and row-alignment contracts in these upstream files:

- `vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py`
- `vllm/v1/attention/backends/mla/sparse_utils.py`

Source repository: https://github.com/vllm-project/vllm
Immutable revision: `4ba787ec9959e566d3b587a796dff07673324da5`.
Source URL: https://github.com/vllm-project/vllm/tree/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/attention/backends/mla
Copyright contributors to the vLLM project. Licensed under Apache-2.0, included
in the repository root `LICENSE` and Python distribution. No upstream kernel
implementation is copied. The fixture uses synthetic hardware capacity and
does not constitute a measured H200 probe.

## vLLM Kimi K3.1 FPM runtime evidence mapping

Paths to AISim collector files in this entry are relative to `python/aisim/`.
The Kimi K3.1 native backend, cache precision and MXFP4 evidence mappings in
`collector/fpm_forward/{model_capability,planner,runner,runtime_probe,runtime_memory,runtime_observations}.py`,
the configuration observations in `collector/fpm_forward/runtime/instrumentation/observer.py`,
`collector/fpm_forward/runtime_k31.py`, the `collector/fpm_forward/runtime/instrumentation/{kimi_k31,vllm_kimi_k31}.py`
adapters, `collector/fpm_forward/runtime/vllm-kimi-k31.example.json`, and associated collector tests
are original AISimulate integrations informed by
vLLM's runtime interfaces. The inspected upstream artifact is
`vllm/vllm-openai:kimi-k31`, pinned to AMD64 image manifest
`sha256:88175ddf4f59944ccbb24c6b60c1bc535a160be3c4f09a3b08702c5e301a599e`
(package version `0.1.dev24216+g266e88c05`). A full upstream Git commit is not
asserted from the abbreviated build version. Original paths:
`vllm/model_executor/models/config.py`,
`vllm/model_executor/layers/quantization/mxfp4.py`,
`vllm/model_executor/layers/fused_moe/oracle/mxfp4.py`,
`vllm/v1/attention/backends/registry.py`,
`vllm/v1/attention/backends/mla/indexer.py`, and
`vllm/models/kimi_k3/nvidia/kda_metadata.py`.

Source repository: https://github.com/vllm-project/vllm
Artifact: https://hub.docker.com/r/vllm/vllm-openai/tags?name=kimi-k31
Copyright contributors to the vLLM project. The inspected files are licensed
under Apache-2.0, available in the repository root `LICENSE` and Python
distribution. No upstream implementation is copied; the integrations are
modified for AISimulate's explicit policy and evidence validation contracts.

The ARM64 image child is
`sha256:52b793567651780dc529647a211a3d15cec11ebc872ac7492636d7d75340eab4`.
Within the Python distribution, the current original path and SHA-256 inventory
for the source-bound vLLM interfaces is in
[`collector/fpm_forward/runtime/vllm-kimi-k31.example.json`](https://github.com/ai-dynamo/aisim/blob/2b2f521641f4bb0e736c2be099a46dd142b2bf23/python/aisim/collector/fpm_forward/runtime/vllm-kimi-k31.example.json).
The inspected reference `vllm/v1/attention/backends/registry.py` listed above
is outside that hash inventory. The adjacent
[`collector/fpm_forward/runtime/instrumentation/vllm-kimi-k31.md`](https://github.com/ai-dynamo/aisim/blob/2b2f521641f4bb0e736c2be099a46dd142b2bf23/python/aisim/collector/fpm_forward/runtime/instrumentation/vllm-kimi-k31.md)
records their observation contracts.
The K3.1 importer and its tests adapt the block-outer footprint, state-group
packing and allocation placement rules from `vllm/v1/core/kv_cache_planning.py`
to validate observed group sizes, allocation order and offsets, resolved stride
alignments and storage size. The associated source
map and observer follow `vllm/v1/core/kv_cache_config_builder.py`,
`vllm/platforms/__init__.py`, `vllm/platforms/interface.py` and
`vllm/platforms/cuda.py` for CUDA builder selection. The installed files
match the corresponding Apache-2.0 sources, Copyright contributors to the
vLLM project, at
[vLLM revision 266e88c051ca46607fd9de20216bd58426f80052](https://github.com/vllm-project/vllm/tree/266e88c051ca46607fd9de20216bd58426f80052).
The initialized cache comparison also observes the representative-child projection
in `vllm/v1/core/kv_cache_utils.py::generate_scheduler_kv_cache_config`, preserving
the worker's full per-layer cache geometry and physical allocation evidence.
The strided DSA indexer view additionally follows the initialized kernel-block
mapping exposed through `vllm/v1/worker/gpu/attn_utils.py` and
`vllm/v1/attention/backends/mla/compressor_utils.py`. The adapter observes this
mapping and validates addresses; it does not change native cache views.
The additional source pin for `vllm/v1/worker/block_table.py::get_block_table_width`
is SHA-256 `4068aea7336627f809def92f45401659d7c7c592d4da5dace6a11c90e7850c4a`,
computed from the unmodified upstream file at immutable vLLM commit
`266e88c051ca46607fd9de20216bd58426f80052`:
https://github.com/vllm-project/vllm/blob/266e88c051ca46607fd9de20216bd58426f80052/vllm/v1/worker/block_table.py
(Apache-2.0; Copyright contributors to the vLLM project). The caller at this
revision matches its existing installed-file pin. Observation requires the
installed helper to match as well; this source inspection does not requalify
image execution or refresh historical runtime evidence. No upstream code is
redistributed by this addition.
The inherited CUDA indexer rule is additionally pinned to the unmodified
`vllm/v1/attention/backends/mla/indexer.py` at the same immutable commit:
https://github.com/vllm-project/vllm/blob/266e88c051ca46607fd9de20216bd58426f80052/vllm/v1/attention/backends/mla/indexer.py
(SHA-256 `b43f5404f67b02c7e5e205320f44ec3680e0a55541ae7718297944036b20dd60`).
The MLA payload checks in `collector/fpm_forward/runtime_k31.py` and their synthetic collector tests
also follow `vllm/models/kimi_k3/nvidia/mla.py`,
`vllm/model_executor/layers/attention/mla_attention.py`,
`vllm/v1/kv_cache_interface.py` and
`vllm/v1/attention/backends/mla/flashmla_sparse.py` at that same revision:
https://github.com/vllm-project/vllm/tree/266e88c051ca46607fd9de20216bd58426f80052
These files are Apache-2.0, Copyright contributors to the vLLM project.
The mappings, manifest, adjacent observation contract and tests are modified
AISimulate integrations; no upstream implementation is redistributed.
The source mapping also reads Dynamo's
`components/src/dynamo/vllm/instrumented_scheduler.py` at immutable commit
`17628144dc33c9d5916b08789f9d317924217dad`:
https://github.com/ai-dynamo/dynamo/blob/17628144dc33c9d5916b08789f9d317924217dad/components/src/dynamo/vllm/instrumented_scheduler.py
(Apache-2.0; Copyright NVIDIA Corporation & Affiliates). No upstream
implementation is copied into these adapters; native scheduling and timing
continue to execute the upstream runtime unchanged.

The K3.1 launch and zero-history prefill integration in `collector/fpm_forward/runner.py`,
`collector/fpm_forward/runtime_probe.py`, and the repository guide
`docs/perf-model/fpm-self-service/implementation.md`
also uses this pinned Dynamo scheduler interface. It does not copy or modify
the native sampling or forward implementation.

The current K3.1 source inventory also pins the unmodified upstream helper
`vllm/v1/worker/ubatch_utils.py::get_num_ubatches` at vLLM commit
`266e88c051ca46607fd9de20216bd58426f80052`, SHA-256
`8aef5a51c45d603ac1408d1224301f0cd536d59698975d704f53af84410453dd`
([source](https://github.com/vllm-project/vllm/blob/266e88c051ca46607fd9de20216bd58426f80052/vllm/v1/worker/ubatch_utils.py)).
Copyright contributors to the vLLM project; Apache-2.0. No helper implementation
is copied into AISimulate.


## DeepSeek V3 configuration license scope unresolved

`src/aisim_core/model_configs/deepseek-ai--DeepSeek-V3_config.json`
is a modified configuration from `config.json` at
https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json.
Copyright owner: DeepSeek. The configuration was adapted for AISim;
its exact bundled bytes are recorded in `scripts/ci/bundled_configs.json`.

Applicable configuration license: **UNKNOWN / unresolved**. This revision
contains an MIT `LICENSE-CODE` and a separate `LICENSE-MODEL`:

- https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/LICENSE-CODE
- https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/LICENSE-MODEL

The MIT code-license text retained in the preceding DeepSeek section does
not establish the license applicable to this configuration. Maintainer or
Open Source Review Board confirmation is required to resolve that scope.
The frozen legacy inventory records this unresolved status; it does not
assert license approval or grant distribution permission.

## Split decode attention and CUDA-graph dispatch regression axes

The `longest_split` and `eager` regression axes in the repository-root files
`crates/core/src/perfmodel/fpm/regression/feature_axes.rs` and
`crates/core/src/perfmodel/fpm/estimator.rs`, with their synthetic tests in
`crates/core/src/perfmodel/fpm/regression/tests_configured.rs`, are
independently written regression features that model two behavioral rules:

- FlashInfer v0.7.0.post1, immutable commit
  `946200de1ae94fc93fdd0926f0a13afd1fa7f0f1`: the KV splits the TensorRT-LLM
  decode kernel gives each request (`numCtasPerSeqKv` in
  [`include/flashinfer/trtllm/fmha/fmhaKernels.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/include/flashinfer/trtllm/fmha/fmhaKernels.cuh)).
  Copyright (c) 2020-2026, NVIDIA CORPORATION. The project NOTICE reads
  "FlashInfer, Copyright 2025-2026 NVIDIA, Copyright 2023-2026 FlashInfer
  community (https://flashinfer.ai/)". Licensed under Apache-2.0:
  https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/LICENSE
- vLLM v0.32.0, immutable commit `5df63a7203cdb9328d824a27b682e77c7b9928be`:
  a pass with more tokens than every captured CUDA graph runs without one
  (`dispatch` in
  [`vllm/v1/worker/gpu/cudagraph_utils.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/cudagraph_utils.py)).
  Copyright contributors to the vLLM project. Licensed under Apache-2.0:
  https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/LICENSE
  That revision has no root NOTICE file.

No upstream source or test fixture is copied. The axes are modified
simplifications: the kernel's split cap and tile choice and the CUDA-graph
padding are not modeled, and `longest_split` counts every scheduled request,
including prefill requests, which vLLM runs in the context kernel rather
than the decode kernel. The Apache-2.0 license text is included in this
repository as `LICENSE`.

## AIConfigurator PR #1606 migration

The following repository-root paths contain modified adaptations of the
AIConfigurator contribution at immutable commit `a97c69677af23190eada7ee893afa6a04a0ef269`:

- `python/aisim/tests/unit/collector/_real_torch.py` from
  https://github.com/ai-dynamo/aiconfigurator/blob/a97c69677af23190eada7ee893afa6a04a0ef269/tests/unit/collector/_real_torch.py
- `python/aisim/tests/unit/collector/test_real_torch.py` from
  https://github.com/ai-dynamo/aiconfigurator/blob/a97c69677af23190eada7ee893afa6a04a0ef269/tests/unit/collector/test_real_torch.py
- `python/aisim/tests/unit/collector/test_dsv4_megamoe_workload.py` from
  https://github.com/ai-dynamo/aiconfigurator/blob/a97c69677af23190eada7ee893afa6a04a0ef269/tests/unit/collector/test_dsv4_megamoe_workload.py
- `python/aisim/tests/unit/collector/test_helper_moe_distribution.py` from
  https://github.com/ai-dynamo/aiconfigurator/blob/a97c69677af23190eada7ee893afa6a04a0ef269/tests/unit/collector/test_helper_moe_distribution.py
- `python/aisim/tests/unit/collector/test_sglang_moe_ep_routing.py` from
  https://github.com/ai-dynamo/aiconfigurator/blob/a97c69677af23190eada7ee893afa6a04a0ef269/tests/unit/collector/test_sglang_moe_ep_routing.py

- `python/aisim/tests/unit/collector/test_vllm_mla_input_population.py`
  adapts the shared borrow context in
  https://github.com/ai-dynamo/aiconfigurator/blob/a97c69677af23190eada7ee893afa6a04a0ef269/tests/unit/collector/_real_torch.py

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
The contribution was submitted by xinjun.jiang. Licensed under Apache-2.0;
the license text is included in the repository and Python distribution.
Upstream license:
https://github.com/ai-dynamo/aiconfigurator/blob/a97c69677af23190eada7ee893afa6a04a0ef269/LICENSE

Modified for AISim's current layout and contracts; source links are
preserved beside the adapted content.

## vLLM speculative Mamba state reservations

The private scratch reservations in repository-root
`crates/core/src/engine/kv_manager/{state_cache_manager,vllm_backend}.rs` adapt
the align-mode allocation lifecycle from vLLM revision
`db9527a46873454610df6dbedf79a36d6bf1a7f6`,
`vllm/v1/core/single_type_kv_cache_manager.py` (`MambaManager`).
AISim models ownership and capacity without allocating GPU tensors.

Source: https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/single_type_kv_cache_manager.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0.
The full license text is reproduced in `LICENSE`.

The same revision supplies the fine-grained MTP lookup and prefill-boundary
behavior in repository-root `crates/core/src/engine/kv_manager/vllm_backend.rs`,
`crates/core/src/engine/kv_manager/state_cache_manager/align.rs` and
`crates/core/src/engine/scheduler/vllm/core.rs`.
The source paths are `vllm/v1/core/single_type_kv_cache_manager.py`,
`vllm/v1/core/kv_cache_coordinator.py`, `vllm/v1/core/kv_cache_manager.py`,
`vllm/v1/core/sched/scheduler.py`, and `vllm/v1/kv_cache_interface.py`.
The modified tests in `crates/core/src/engine/kv_manager/state_cache_tests.rs`
and the scheduler use synthetic fixtures derived from the same lookup and
retention rules.
The shared-pool geometry in `crates/core/src/perfmodel/fpm/resources.rs`
adapts `vllm/v1/core/kv_cache_utils.py` at that revision.

## vLLM Mamba2 prefill checkpoints and the EAGLE drop switch

The internal prefill checkpoints in repository-root
`crates/core/src/engine/kv_manager/{state_cache_manager,vllm_backend}.rs`,
`crates/core/src/engine/kv_manager/state_cache_manager/align.rs` and
`crates/core/src/engine/scheduler/vllm/core.rs`, the
`disable_eagle_block_drop` switch, and the tests in
`crates/core/src/engine/scheduler/vllm/hybrid_prefix_tests.rs` (which also cover
the v0.29.0 junction rules above) adapt vLLM at commit
`43b4aaea3e40e20ef53ce2bfecfa1b72060bf2b5`:

- https://github.com/vllm-project/vllm/blob/43b4aaea3e40e20ef53ce2bfecfa1b72060bf2b5/vllm/v1/kv_cache_interface.py
- https://github.com/vllm-project/vllm/blob/43b4aaea3e40e20ef53ce2bfecfa1b72060bf2b5/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/43b4aaea3e40e20ef53ce2bfecfa1b72060bf2b5/vllm/v1/core/single_type_kv_cache_manager.py
- https://github.com/vllm-project/vllm/blob/43b4aaea3e40e20ef53ce2bfecfa1b72060bf2b5/vllm/config/speculative.py

Copyright contributors to the vLLM project. Licensed under Apache-2.0:
https://github.com/vllm-project/vllm/blob/43b4aaea3e40e20ef53ce2bfecfa1b72060bf2b5/LICENSE

These are modified Rust simulation adaptations; no upstream source file is
vendored.


## SGLang extra-buffer hybrid prefix checkpoints

Modified checkpoint ownership/tracking contracts in repository-root
`crates/core/src/engine/cache/radix_cache.rs`, `engine/kv_manager/sglang_backend.rs`,
`engine/scheduler/sglang/{config,core,decode,prefill,tests}.rs`, and their configuration
plumbing (`engine/{config,mod}.rs`, `engine/common/protocols.rs`, `engine/scheduler/rank.rs`;
all abbreviated engine paths are under `crates/core/src/`) derive from SGLang
commit `94602c9c2b7cbdb8efd5c52802dac6a1c180089e`.
Original paths under `python/sglang/srt/`: `mem_cache/{mamba_radix_cache,memory_pool}.py`,
`runtime_context.py`, `managers/{schedule_batch,scheduler}.py`, and
`managers/scheduler_components/batch_result_processor.py`.
Source: https://github.com/sgl-project/sglang/tree/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/python/sglang/srt
Copyright 2023-2024 SGLang Team and contributors; `runtime_context.py` is
Copyright 2023-2026 SGLang Team. Apache-2.0 (included in `LICENSE`).
Upstream license: https://github.com/sgl-project/sglang/blob/94602c9c2b7cbdb8efd5c52802dac6a1c180089e/LICENSE
The simulation adaptation rejects state/KV eviction pressure; no upstream GPU
allocator, production prompts, or external trace fixtures are included.

## AIConfigurator PR #1613 migration

The following repository-root paths contain modified adaptations of the
AIConfigurator contribution at immutable commit `d1fe4661bca3af24daab50300f196f6d9ff75d1f`:

- `docs/perf-model/extending.md` from
  https://github.com/ai-dynamo/aiconfigurator/blob/d1fe4661bca3af24daab50300f196f6d9ff75d1f/docs/add_a_new_model.md
- `python/aisim/src/aisim_core/sdk/operations/README.md` from
  https://github.com/ai-dynamo/aiconfigurator/blob/d1fe4661bca3af24daab50300f196f6d9ff75d1f/docs/add_a_new_model.md

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
The contribution was submitted by xinjun.jiang. Licensed under Apache-2.0;
the license text is included in the repository and Python distribution.
Upstream license:
https://github.com/ai-dynamo/aiconfigurator/blob/d1fe4661bca3af24daab50300f196f6d9ff75d1f/LICENSE

Modified for AISim's current layout and contracts; source links are
preserved beside the adapted content.

## Dynamo vLLM self-benchmark rules in the SGLang self-benchmark producer core

Repository-root files `python/aisim/collector/fpm_forward/runtime/sglbench_grid.py` and
`python/aisim/collector/fpm_forward/runtime/sglbench_artifact.py`, with the tests
`python/aisim/tests/unit/collector/test_fpm_sglbench_{grid,artifact,producer}.py`,
re-implement rules of NVIDIA Dynamo's vLLM self-benchmark for an SGLang engine. They are
modified re-implementations: no upstream function or block of source is copied; the flag,
key and reason names and two short error-message phrases are upstream's.
`python/aisim/collector/fpm_forward/runtime/sglbench_content.py`, with the test
`python/aisim/tests/unit/collector/test_fpm_sglbench_content.py`, takes no code. Its
docstring names Dynamo's content-seed variable and its default, and the caller passes the
value in. It restates two rules of the same source at the same revision for prompts made
of dataset text: which conversations of a ShareGPT-style dataset are kept and how the text
of one is formed (`_kvwarm_load_texts`, restated in `conversation_texts`, with the pool
name `conversation_sha256_even`), and the chain of whole conversations in a seeded order
that a prompt is cut from (`_kvwarm_chain_token_ids`). No upstream function or block of
source is copied. Changes: the order of a chain comes from the module's own SHA-256
counter stream and not from `random.Random`, a chain belongs to one prompt part and not to
a batch position, the conversations are tokenized before the plan is built into a pool
that leaves out a token id the served model does not count, and the first token of every
prompt part is allocated and is not text.

`python/aisim/collector/fpm_forward/runtime/sglbench_driver.py` and
`python/aisim/collector/fpm_forward/runtime/sglbench_launcher.py`, with the tests
`python/aisim/tests/unit/collector/test_fpm_sglbench_{driver,launcher}.py`, re-implement
further parts of the same source at the same revision. From `instrumented_scheduler.py`:
the run lifecycle and the point procedures of the driver (`_bench_step_warmup`,
`_bench_realseed_stage_point`, `_bench_realseed_pending_step`,
`_bench_stop_at_timeout_boundary`, `_bench_fpm_validation_failure`,
`_bench_start_timing`) with five failure reason strings, and the environment variables
the launcher reads (`_bench_init`, `_kvwarm_flag_on`, `_bench_realseed_on`). From
`backend_args.py`: the names, defaults and `DYN_*` variables of the benchmark flags. No
upstream function or block of source is copied. Changes: the driver stages every point
through engine requests and takes batch times from a recorder log, where upstream steps
its own scheduler; it also looks at the soft deadline before the first point; the
launcher requires a benchmark mode and refuses the options this producer does not
implement.

For a run whose prompts are dataset text the launcher also restates, from
`instrumented_scheduler.py` at the same revision, the resolution of the dataset
(`_kvwarm_resolve_dataset`): the three variables `DYN_BENCH_KV_WARMUP_DATASET`,
`DYN_BENCH_KV_WARMUP_CACHE_DIR` and `DYN_BENCH_KV_WARMUP_SHA256`, the default cache folder
beside `HF_HOME`, the download with `urllib` into a part file that is hashed before it is
moved into place, and three constants with upstream's values: the default dataset URL,
its pinned SHA-256 and the download timeout. The driver and the launcher use the names of
the four verdicts of upstream's content probe (`_kvwarm_probe_content`):
`dataset_unavailable`, `dataset_empty`, `tokenizer_unavailable` and `content_too_shallow`.
The record of the dataset that `sglbench_artifact.py` writes into the `kvwarm` block of a
decode or agg artifact has the four keys upstream writes there (`_kvwarm_load_texts`):
`path`, `sha256`, `collection_pool` and `conversations`;
`python/aisim/tests/unit/collector/test_fpm_sglang_moe.py` types a record with these keys.
The value `sharegpt_chain` of `DYN_BENCH_PREFILL_CONTENT` is upstream's name
(`_bench_synthetic_token_ids`). No upstream function or block of source is copied.
Changes: an empty variable counts as unset; the hash of a local file is compared with the
expected one too; a dataset that cannot be had, is empty, cannot be tokenized or is too
short fails the run, where upstream skips its warm-up; the launcher tokenizes with the
engine's tokenizer in batches until a bounded pool is full; and in such a run every prompt
is text, where upstream's variable changes its prefill prompts only. The dataset itself is
not part of this repository or of its distributions: the pod reads a file the deployment
provides, or downloads the file from the URL at run time.

Source: https://github.com/ai-dynamo/dynamo/tree/b20fe6fe94021b854597965c7305931175e8f482

Original paths and what follows them:

- `components/src/dynamo/vllm/instrumented_scheduler.py`: the uniform axis cut
  (`_uniformly_limit_axis`), the tail-protecting cut (`_limit_cudagraph_axis`), the
  candidates of a graph-driven axis (`_cudagraph_axis_points`), the doubling ladder
  (`_powers_of_two_up_to`), the composition, numbering and digest of the grid
  (`_bench_build_grid`), its order (`_bench_generate_prefill_grid`,
  `_kvwarm_order_decode_points`), the text of the infeasible-point error
  (`_bench_raise_explicit_infeasible`), the key names and the status rule of the result
  envelope, the upper median of the kept decode steps, the text of the failed-point
  error (`_bench_skip_point`) and the name and default of the content seed
  (`ENV_BENCH_CONTENT_SEED`). For dataset text: the dataset resolution
  (`_kvwarm_resolve_dataset`) with the default URL (`_KVWARM_DEFAULT_DATASET_URL`), its
  pinned SHA-256 (`_KVWARM_DEFAULT_DATASET_SHA256`) and the download timeout
  (`_KVWARM_DOWNLOAD_TIMEOUT_S`), the text recipe and the dataset record
  (`_kvwarm_load_texts`), the chain of conversations (`_kvwarm_chain_token_ids`), the
  verdict names of the content probe (`_kvwarm_probe_content`) and the content word
  `sharegpt_chain` (`_bench_synthetic_token_ids`).
- `components/src/dynamo/vllm/backend_args.py`: the names and defaults of the five
  sample-cap flags and of `--benchmark-max-batch-size`, and the bounds of the caps
  (`_validate_benchmark_sampling`).
- `components/src/dynamo/vllm/benchmark_points.py`: the benchmark modes, the points
  manifest schema and the point checks (`validate_totals`).
- `components/src/dynamo/vllm/worker_factory.py`: the merged result file
  (`_merge_benchmark_rank_results`).
- `components/src/dynamo/common/forward_pass_metrics.py`: the field names of a
  forward-pass record.

Closest to the upstream code are `limit_uniform`, `limit_graph_axis`, `_doubling`,
`SampleCaps.__post_init__` and the digest expression in `sglbench_grid.py`, and the two
error-message phrases.
Changes: the cached-token axis is page aligned, decode contexts start at four tokens per
request, a generated point that does not fit raises instead of being skipped, manifest
totals that do not divide by the batch size are refused, a decode record keeps its six
raw step times, and the modules use the standard library only.

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. Licensed
under Apache-2.0. No upstream root NOTICE exists. Upstream license:
https://github.com/ai-dynamo/dynamo/blob/b20fe6fe94021b854597965c7305931175e8f482/LICENSE

## SGLang v0.5.22 and v0.5.23 admission rules in the SGLang self-benchmark producer core

The feasibility rules and the first step of the prefill new-token axis in repository-root
`python/aisim/collector/fpm_forward/runtime/sglbench_grid.py`, the admission,
graph-size and graph-replay models in
`python/aisim/tests/unit/collector/test_fpm_sglbench_grid.py`, whose graph sizes
`python/aisim/tests/unit/collector/test_fpm_sglbench_producer.py` also uses, and the
prefix-cache model `PageCacheModel` in
`python/aisim/tests/unit/collector/test_fpm_sglbench_content.py`, which
`python/aisim/tests/unit/collector/test_fpm_sglbench_{driver,launcher}.py` also use, are
modified behavioral adaptations of SGLang v0.5.22 at commit
`baa9befa381511cd4d56f83980951e5a45fffc6d` and SGLang v0.5.23 at commit
`297e54fd105e974cdf401e5b4d20253a22c16f90`:
https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90

Upstream paths, under `python/sglang/srt/`:
`managers/{tp_worker.py,utils.py,scheduler.py,schedule_policy.py,schedule_batch.py}`,
`mem_cache/{prefill_budget.py,allocator/base.py,radix_cache.py,kv_cache_configurator.py,common.py}`,
`model_executor/pool_configurator.py`,
`model_executor/runner/{prefill_cuda_graph_runner.py,base_cuda_graph_runner.py}`,
`arg_groups/{validation_hook.py,cuda_graph_hook.py}`,
`hardware_backend/npu/utils.py` and `layers/attention/dsv4/metadata.py`.
Copyright 2023-2026 SGLang Team. Licensed under Apache-2.0. No upstream root NOTICE
exists. The upstream license is at
https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/LICENSE

Modified: the admission arithmetic is restated as closed forms over a record of engine
limits, the rule by which a batch replays a captured prefill graph is restated as the
smallest token count that runs with the smallest captured size, and the tests model one
admission pass, the graph-size ladders, that replay rule and whole-page
prefix matching. Nothing is imported from SGLang, no upstream function is copied and no
serving implementation is vendored. `test_fpm_sglbench_grid.py` holds single upstream
statements as strings and compares them with a local checkout of each release when one is
given: the last five statements of `PrefillCudaGraphRunner.can_replay_locally`, the last
two of `BaseCudaGraphRunner._pad_to_bucket`, two assignments of the prefill runner and two
statements of `generate_prefill_cuda_graph_batch_sizes`. `sglbench_content.py` and
`sglbench_artifact.py` name SGLang functions in comments and docstrings only.

## SGLang v0.5.22 and v0.5.23 interfaces used by the SGLang self-benchmark launcher

Repository-root files `python/aisim/collector/fpm_forward/runtime/sglbench_recorder.py`,
`python/aisim/collector/fpm_forward/runtime/sglbench_compat.py`,
`python/aisim/collector/fpm_forward/runtime/sglbench_driver.py` and
`python/aisim/collector/fpm_forward/runtime/sglbench_launcher.py`, with the tests
`python/aisim/tests/unit/collector/test_fpm_sglbench_{recorder,compat,driver,launcher}.py`,
are written against the interfaces of SGLang v0.5.22 at commit
`baa9befa381511cd4d56f83980951e5a45fffc6d` and SGLang v0.5.23 at commit
`297e54fd105e974cdf401e5b4d20253a22c16f90`:
https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90

What follows SGLang: `sglbench_recorder.py` subclasses SGLang's `Scheduler` at run time,
wraps `run_batch` and `process_batch_result`, and reads batch, limit and rank attributes
and the KV-cache dtype of the model runner under SGLang's names. `sglbench_compat.py`
imports SGLang inside its functions and calls
its argument parser, engine, tokenizer and plugin loader; it follows the layout of the
streamed response chunks. `sglbench_driver.py` checks the batch sequences SGLang's
scheduler produces for one call, and `sglbench_launcher.py` tests SGLang's resolved
arguments and environment variables under their upstream names and sets one of them
(`SGLANG_ENABLE_COLOCATED_BATCH_GEN`) for a run with DP attention; these two import no
SGLang. The tests model those interfaces with fakes. One test of
`test_fpm_sglbench_launcher.py` also looks up, in a local checkout of each release when
one is given, the SGLang names of the fields the launcher hides in its dump; it holds
names only. `sglbench_recorder.py` and `sglbench_driver.py` name
`configure_kv_cache_dtype` and `TpModelWorker` in comments and docstrings only.

The collector path that starts the launcher follows the same two revisions.
`python/aisim/collector/fpm_forward/sglang_fpm_builder.py`, with the test
`python/aisim/tests/unit/collector/test_fpm_sglang_builder.py`, writes eleven of SGLang's
command-line flags under their upstream names, among them `--ep-size` for the
expert-parallel size of a MoE cell and `--attn-dp-size` for the data-parallel ranks of a
DEP cell, and repeats the choice names of the `kv_cache_dtype` field; it imports no SGLang.
`python/aisim/collector/fpm_forward/runtime/sglbench_preflight.py`, with the tests
`python/aisim/tests/unit/collector/test_fpm_sglbench_{preflight,gate}.py`, types no SGLang
name: it looks up the module, class, attribute and field names that `sglbench_compat.py`
and `sglbench_recorder.py` list in `SGLANG_SEAM_NAMES`.
`python/aisim/collector/fpm_forward/runtime/fpm_exec.sh` takes no code. Its comments say
that SGLang kills the process tree of its engine when a scheduler process fails and again
when the engine shuts down. The tests `python/aisim/tests/unit/collector/test_fpm_exec.py`
and `python/aisim/tests/unit/collector/test_fpm_sglbench_gate.py` model that with a FAKE
engine that lists and kills its own descendants.
`python/aisim/collector/fpm_forward/native_artifact.py` holds two things a result file
records against its cell: the sizes, under SGLang's meaning of `tp_size` and
`attn_dp_size`, and the dtype of the KV pool, under the names of the torch dtypes SGLang
stores and, for an NVFP4 KV cache, the name of SGLang's argument.
`python/aisim/collector/README.md` describes SGLang's input blocker, its rules on the slice
of an expert that one rank holds, the KV-cache dtype it stores for `auto` and how a failed
engine build ends. Both name SGLang files in prose only, and the README quotes short texts
of SGLang messages.

Upstream paths, under `python/sglang/`: `__init__.py`, `launch_server.py`, `version.py`,
`kernels/ops/attention/dsv4/unified_kv_kernels/env_gate.py` (v0.5.22 only)
and, under `srt/`,
`server_args.py`, `environ.py`, `runtime_context.py`,
`arg_groups/{arg_utils.py,kv_cache_hook.py,memory_hook.py,model_override_base.py,moe_hook.py,overrides.py,parallel_hook.py,pipeline.py,serving_hook.py,validation_hook.py}`,
`arg_groups/fields/{device.py,disagg.py,exec_.py,memory.py,model.py,parallel.py,schedule.py,serving.py,spec.py}`,
`arg_groups/model_overrides/{minimax_m3.py,qwen3_moe.py}`,
`configs/{glm5_next.py,model_config.py,step3_vl.py}`, `entrypoints/engine.py`, `eplb/expert_location.py`,
`layers/attention/attention_registry.py`,
`layers/attention/dsv4/unified_kv_gate.py` (v0.5.23 only),
`layers/linear.py`, `layers/moe/{ep_moe/layer.py,fused_moe_triton/layer.py}`,
`layers/quantization/{fp4_kv_cache_quant_method.py,fp8.py,modelopt_quant.py}`,
`layers/quantization/compressed_tensors/compressed_tensors.py`,
`layers/quantization/minimax_m3_nvfp4.py` (v0.5.23 only),
`managers/{data_parallel_controller.py,detokenizer_manager.py,io_struct.py,min_free_slots_delayer.py,schedule_batch.py,schedule_policy.py,scheduler.py,scheduler_input_blocker.py,tokenizer_manager.py,tp_worker.py,utils.py}`,
`managers/async_d2h_copy_worker.py` (v0.5.23 only),
`managers/scheduler_components/{batch_result_processor.py,dp_attn.py,invariant_checker.py,ipc_channels.py,metrics_reporter.py,output_streamer.py,recv_skipper.py,request_receiver.py}`,
`mem_cache/{common.py,kv_cache_builder.py,kv_cache_configurator.py,kv_cache_dtype.py,registry.py}`,
`mem_cache/minimax_m3_nvfp4_pool.py` (v0.5.23 only),
`mem_cache/storage/seaweedfs/seaweedfs_store.py`,
`model_executor/{forward_batch_info.py,model_runner.py,pool_configurator.py}`,
`model_executor/model_runner_components/moe_ep_setup.py`,
`model_executor/runner/{decode_cuda_graph_runner.py,eager_runner.py,prefill_cuda_graph_runner.py}`,
`model_loader/{loader.py,utils.py}`,
`models/{dbrx.py,glm_image_vl.py,minimax_m2.py,qwen3_moe.py,step3_vl.py,step3p5.py,step3p7.py}`,
`plugins/{__init__.py,hook_registry.py}`,
`sampling/{sampling_params.py,watermarking/core.py}` and
`utils/{common.py,poll_based_barrier.py,watchdog.py,hf_transformers/common.py}`.
Copyright 2023-2026 SGLang Team. Licensed under Apache-2.0. No upstream root NOTICE
exists. The upstream license is at
https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/LICENSE

No upstream function is copied and nothing is vendored. `test_fpm_sglang_builder.py`
holds single expressions of `handle_data_parallelism` and `resolve_max_num_reqs` as
strings and compares them with a local checkout of each release when one is given.
`sglang_fpm_builder.py` and `sglbench_launcher.py` name `handle_deprecated_dp_attention`,
`derive_attn_tp_size` and `derive_parallel_widths` in comments and docstrings only.
SGLang is not a dependency of AISim:
only the staged runtime files (`runtime/sglbench_*.py` and `fpm_exec.sh`) run inside an SGLang
container, where SGLang is already installed. `sglang_fpm_builder.py`, `native_artifact.py` and the
tests run on the collector host and import no SGLang.

## AIConfigurator PR #1611 migration

The following repository-root paths contain modified adaptations of the
AIConfigurator contribution at immutable commit `7ce66d6c01f77365e2592956f99be4ff0ae6eecc`:

- `python/aisim/collector/sglang/collect_dsv4_attn.py` from
  https://github.com/ai-dynamo/aiconfigurator/blob/7ce66d6c01f77365e2592956f99be4ff0ae6eecc/collector/sglang/collect_dsv4_attn.py
- `python/aisim/tests/unit/collector/sglang/test_collect_dsv4_attn_contract.py` from
  https://github.com/ai-dynamo/aiconfigurator/blob/7ce66d6c01f77365e2592956f99be4ff0ae6eecc/tests/unit/collector/sglang/test_collect_dsv4_attn_contract.py

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
The contribution was submitted by xinjun.jiang. Licensed under Apache-2.0;
the license text is included in the repository and Python distribution.
Upstream license:
https://github.com/ai-dynamo/aiconfigurator/blob/7ce66d6c01f77365e2592956f99be4ff0ae6eecc/LICENSE

Modified for AISim's current layout and contracts; source links are
preserved beside the adapted content.

## AIConfigurator PR #1612 migration

The following repository-root path contains a modified adaptation of the
AIConfigurator contribution at immutable commit `bff1492d4f668232b9dd411f9b28d849a2776000`:

- `docs/sweeper/optimization-goals.md` from
  https://github.com/ai-dynamo/aiconfigurator/blob/bff1492d4f668232b9dd411f9b28d849a2776000/docs/dynamo_deployment_guide.md

Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
The contribution was submitted by xinjun.jiang. Licensed under Apache-2.0;
the license text is included in the repository and Python distribution.
Upstream license:
https://github.com/ai-dynamo/aiconfigurator/blob/bff1492d4f668232b9dd411f9b28d849a2776000/LICENSE

Modified for AISim's current layout and contracts; source links are
preserved beside the adapted content.

## vLLM `nemotron_shortcut` model description

`python/aisim/src/aisim_core/sdk/nemotron_shortcut.py` and
`python/aisim/src/aisim_core/sdk/models/nemotron_shortcut.py` are modified adaptations of
vLLM at immutable commit `418af607309d819bf091229bcc3d8ca8e5ce007f`:
`vllm/models/nemotron_shortcut/nvidia/model.py`, `gdp.py` and `moe/layer.py`
(layer kinds, GDP/attention/MoE parameter shapes and tensor-parallel sharding),
and the module-exclusion rule in
`vllm/model_executor/layers/quantization/modelopt.py`.
Source: https://github.com/vllm-project/vllm/tree/418af607309d819bf091229bcc3d8ca8e5ce007f/vllm/models/nemotron_shortcut
Copyright contributors to the vLLM project. Apache-2.0 (included in `LICENSE`).
Upstream license: https://github.com/vllm-project/vllm/blob/418af607309d819bf091229bcc3d8ca8e5ce007f/LICENSE

Modified by NVIDIA to describe the configuration and resident weights without
building layers; no GPU implementation or measured timing is copied.

<!-- BEGIN native wheel notices -->
## Native wheel dependencies

The AISim Python wheel builds its native extension from unmodified Rust dependencies. The list covers the release platforms together. Individual builds can use a subset.

The package LICENSE supplies Apache 2.0 terms. The jemalloc section above covers the allocator. The following notices come from the listed crate releases.

<!-- Refresh with python3 scripts/ci/update_rust_notices.py after changing Cargo.lock. -->

- [arrayref 0.3.9](https://github.com/droundy/arrayref) (BSD-2-Clause), [`LICENSE`](https://docs.rs/crate/arrayref/0.3.9/source/LICENSE)

```text
Copyright (c) 2015 David Roundy <roundyd@physics.oregonstate.edu>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the
   distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

- [arrow-array 59.3.2](https://github.com/apache/arrow-rs) (MIT), [`LICENSE-MIT`](https://docs.rs/crate/arrow-array/59.3.2/source/LICENSE-MIT)

```text
MIT License

Copyright (c) 2020-2022 Oliver Margetts

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [arrow-array 59.3.2](https://github.com/apache/arrow-rs) (Apache-2.0), [`NOTICE.txt`](https://docs.rs/crate/arrow-array/59.3.2/source/NOTICE.txt)
- [arrow-buffer 59.3.2](https://github.com/apache/arrow-rs) (Apache-2.0), [`NOTICE.txt`](https://docs.rs/crate/arrow-buffer/59.3.2/source/NOTICE.txt)
- [arrow-data 59.3.2](https://github.com/apache/arrow-rs) (Apache-2.0), [`NOTICE.txt`](https://docs.rs/crate/arrow-data/59.3.2/source/NOTICE.txt)
- [arrow-ipc 59.3.2](https://github.com/apache/arrow-rs) (Apache-2.0), [`NOTICE.txt`](https://docs.rs/crate/arrow-ipc/59.3.2/source/NOTICE.txt)
- [arrow-schema 59.3.2](https://github.com/apache/arrow-rs) (Apache-2.0), [`NOTICE.txt`](https://docs.rs/crate/arrow-schema/59.3.2/source/NOTICE.txt)
- [arrow-select 59.3.2](https://github.com/apache/arrow-rs) (Apache-2.0), [`NOTICE.txt`](https://docs.rs/crate/arrow-select/59.3.2/source/NOTICE.txt)
- [parquet 59.3.0](https://github.com/apache/arrow-rs) (Apache-2.0), [`NOTICE.txt`](https://docs.rs/crate/parquet/59.3.0/source/NOTICE.txt)

```text
Apache Arrow
Copyright 2016-2026 The Apache Software Foundation

This product includes software developed at
The Apache Software Foundation (http://www.apache.org/).

This product includes software from the chronoutil crate (MIT)
 * Copyright (c) 2020-2022 Oliver Margetts
 * https://github.com/olliemath/chronoutil

This product includes software from the compact-thrift project (Apache 2.0)
 * Copyright Jörn Horstmann
 * https://github.com/jhorstmann/compact-thrift
```

- [bincode 1.3.3](https://github.com/servo/bincode) (MIT), [`LICENSE.md`](https://docs.rs/crate/bincode/1.3.3/source/LICENSE.md)

```text
The MIT License (MIT)

Copyright (c) 2014 Ty Overby

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [bytes 1.12.1](https://github.com/tokio-rs/bytes) (MIT), [`LICENSE`](https://docs.rs/crate/bytes/1.12.1/source/LICENSE)

```text
Copyright (c) 2018 Carl Lerche

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

- [console 0.16.4](https://github.com/console-rs/console) (MIT), [`LICENSE`](https://docs.rs/crate/console/0.16.4/source/LICENSE)
- [indicatif 0.18.6](https://github.com/console-rs/indicatif) (MIT), [`LICENSE`](https://docs.rs/crate/indicatif/0.18.6/source/LICENSE)

```text
The MIT License (MIT)

Copyright (c) 2017 Armin Ronacher <armin.ronacher@active-4.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [foldhash 0.2.0](https://github.com/orlp/foldhash) (Zlib), [`LICENSE`](https://docs.rs/crate/foldhash/0.2.0/source/LICENSE)

```text
Copyright (c) 2024 Orson Peters

This software is provided 'as-is', without any express or implied warranty. In
no event will the authors be held liable for any damages arising from the use of
this software.

Permission is granted to anyone to use this software for any purpose, including
commercial applications, and to alter it and redistribute it freely, subject to
the following restrictions:

1. The origin of this software must not be misrepresented; you must not claim
    that you wrote the original software. If you use this software in a product,
    an acknowledgment in the product documentation would be appreciated but is
    not required.

2. Altered source versions must be plainly marked as such, and must not be
    misrepresented as being the original software.

3. This notice may not be removed or altered from any source distribution.
```

- [generic-array 0.14.7](https://github.com/fizyk20/generic-array.git) (MIT), [`LICENSE`](https://docs.rs/crate/generic-array/0.14.7/source/LICENSE)

```text
The MIT License (MIT)

Copyright (c) 2015 Bartłomiej Kamiński

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [libm 0.2.16](https://github.com/rust-lang/compiler-builtins) (MIT), [`LICENSE.txt`](https://docs.rs/crate/libm/0.2.16/source/LICENSE.txt)

```text
rust-lang/libm as a whole is available for use under the MIT license:

------------------------------------------------------------------------------
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
------------------------------------------------------------------------------

As a contributor, you agree that your code can be used under either the MIT
license or the Apache-2.0 license:

------------------------------------------------------------------------------
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
------------------------------------------------------------------------------

This Rust library contains the following copyrights:

    Copyright (c) 2018 Jorge Aparicio

Portions of this software are derived from third-party works licensed under
terms compatible with the above MIT license:

* musl libc https://www.musl-libc.org/. This library contains the following
  copyright:

      Copyright © 2005-2020 Rich Felker, et al.

* The CORE-MATH project https://core-math.gitlabpages.inria.fr/. CORE-MATH
  routines are available under the MIT license on a per-file basis.

The musl libc COPYRIGHT file also includes the following notice relevant to
math portions of the library:

------------------------------------------------------------------------------
Much of the math library code (src/math/* and src/complex/*) is
Copyright © 1993,2004 Sun Microsystems or
Copyright © 2003-2011 David Schultz or
Copyright © 2003-2009 Steven G. Kargl or
Copyright © 2003-2009 Bruce D. Evans or
Copyright © 2008 Stephen L. Moshier or
Copyright © 2017-2018 Arm Limited
and labelled as such in comments in the individual source files. All
have been licensed under extremely permissive terms.
------------------------------------------------------------------------------

Copyright notices are retained in src/* files where relevant.
```

- [memchr 2.8.3](https://github.com/BurntSushi/memchr) (MIT), [`LICENSE-MIT`](https://docs.rs/crate/memchr/2.8.3/source/LICENSE-MIT)

```text
The MIT License (MIT)

Copyright (c) 2015 Andrew Gallant

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

- [quick_cache 0.7.0](https://github.com/arthurprs/quick-cache) (MIT), [`LICENCE.md`](https://docs.rs/crate/quick_cache/0.7.0/source/LICENCE.md)

```text
MIT License

Copyright (c) 2022 Arthur Silva

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [simd-adler32 0.3.10](https://github.com/mcountryman/simd-adler32) (MIT), [`LICENSE.md`](https://docs.rs/crate/simd-adler32/0.3.10/source/LICENSE.md)

```text
MIT License

Copyright (c) [2021] [Marvin Countryman]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [slotmap 1.1.1](https://github.com/orlp/slotmap) (Zlib), [`LICENSE`](https://docs.rs/crate/slotmap/1.1.1/source/LICENSE)

```text
Copyright (c) 2021 Orson Peters <orsonpeters@gmail.com>

This software is provided 'as-is', without any express or implied warranty. In
no event will the authors be held liable for any damages arising from the use of
this software.

Permission is granted to anyone to use this software for any purpose, including
commercial applications, and to alter it and redistribute it freely, subject to
the following restrictions:

 1. The origin of this software must not be misrepresented; you must not claim
    that you wrote the original software. If you use this software in a product,
    an acknowledgment in the product documentation would be appreciated but is
    not required.

 2. Altered source versions must be plainly marked as such, and must not be
    misrepresented as being the original software.

 3. This notice may not be removed or altered from any source distribution.
```

- [snap 1.1.2](https://github.com/BurntSushi/rust-snappy) (BSD-3-Clause), [`COPYING`](https://docs.rs/crate/snap/1.1.2/source/COPYING)

```text
Copyright 2011, The Snappy-Rust Authors. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
    * Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

- [tracing 0.1.44](https://github.com/tokio-rs/tracing) (MIT), [`LICENSE`](https://docs.rs/crate/tracing/0.1.44/source/LICENSE)
- [tracing-core 0.1.36](https://github.com/tokio-rs/tracing) (MIT), [`LICENSE`](https://docs.rs/crate/tracing-core/0.1.36/source/LICENSE)

```text
Copyright (c) 2019 Tokio Contributors

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

- [tracing-core 0.1.36](https://github.com/tokio-rs/tracing) (MIT), [`src/spin/LICENSE`](https://docs.rs/crate/tracing-core/0.1.36/source/src/spin/LICENSE)

```text
The MIT License (MIT)

Copyright (c) 2014 Mathijs van de Nes

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [twox-hash 2.1.3](https://github.com/shepmaster/twox-hash) (MIT), [`LICENSE.txt`](https://docs.rs/crate/twox-hash/2.1.3/source/LICENSE.txt)

```text
The MIT License (MIT)

Copyright (c) 2015 Jake Goulding

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [unit-prefix 0.5.2](https://codeberg.org/commons-rs/unit-prefix) (MIT), [`LICENSE`](https://docs.rs/crate/unit-prefix/0.5.2/source/LICENSE)

```text
MIT License

Copyright (c) 2024 Benjamin Sago, Fabio Valentini

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [unsafe-libyaml 0.2.11](https://github.com/dtolnay/unsafe-libyaml) (MIT), [`LICENSE-MIT`](https://docs.rs/crate/unsafe-libyaml/0.2.11/source/LICENSE-MIT)
- [zmij 1.0.23](https://github.com/dtolnay/zmij) (MIT), [`LICENSE-MIT`](https://docs.rs/crate/zmij/1.0.23/source/LICENSE-MIT)

```text
Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

- [xxhash-rust 0.8.18](https://github.com/DoumanAsh/xxhash-rust) (BSL-1.0), [`LICENSE`](https://docs.rs/crate/xxhash-rust/0.8.18/source/LICENSE)

```text
Boost Software License - Version 1.0 - August 17th, 2003

Permission is hereby granted, free of charge, to any person or organization
obtaining a copy of the software and accompanying documentation covered by
this license (the "Software") to use, reproduce, display, distribute,
execute, and transmit the Software, and to prepare derivative works of the
Software, and to permit third-parties to whom the Software is furnished to
do so, all subject to the following:

The copyright notices in the Software and this entire statement, including
the above license grant, this restriction and the following disclaimer,
must be included in all copies of the Software, in whole or in part, and
all derivative works of the Software, unless such copies or derivative
works are solely in the form of machine-executable object code generated by
a source language processor.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT
SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE
FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

- [zstd 0.13.3](https://github.com/gyscos/zstd-rs) (MIT), [`LICENSE`](https://docs.rs/crate/zstd/0.13.3/source/LICENSE)

```text
The MIT License (MIT)
Copyright (c) 2016 Alexandre Bury

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

- [zstd-sys 2.0.16+zstd.1.5.7](https://github.com/gyscos/zstd-rs) (BSD-3-Clause), [`LICENSE.BSD-3-Clause`](https://docs.rs/crate/zstd-sys/2.0.16+zstd.1.5.7/source/LICENSE.BSD-3-Clause)

```text
The auto-generated bindings are under the 3-clause BSD license:

BSD License

For Zstandard software

Copyright (c) 2016-present, Facebook, Inc. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Facebook nor the names of its contributors may be used to
   endorse or promote products derived from this software without specific
   prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

- [zstd-sys 2.0.16+zstd.1.5.7](https://github.com/gyscos/zstd-rs) (BSD-3-Clause), [`zstd/LICENSE`](https://docs.rs/crate/zstd-sys/2.0.16+zstd.1.5.7/source/zstd/LICENSE)

```text
BSD License

For Zstandard software

Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Facebook, nor Meta, nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

<!-- END native wheel notices -->
