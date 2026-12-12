<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Migrate from AIC to AISim

AISim 0.15.0 is the last release that ships the `aiconfigurator` command and
the AIC SDK. After it, AISim has no `aiconfigurator` command, no
`aisim.legacy_cli` Python package and none of the AIC SDK modules listed under
[Python imports and resources](#python-imports-and-resources).

This guide maps each AIConfigurator (AIC) command, flag and Python/Rust API to
`aisim predict`, `aisim recommend` or the generator API. A mapping does not
imply identical estimation or search semantics. Workflows that have no
replacement are listed under
[Workflows without a replacement](#workflows-without-a-replacement).

Published AIC and AISim artifacts retain their original behavior. For upstream
source provenance and synchronization, see
[AIC synchronization](../ci/aic-sync.md).

> [!WARNING]
> Replay and Sweeper interfaces are experimental. Validate selected deployments
> on the target hardware; simulation results do not establish serving accuracy.

## Contents

- [Installation and package mapping](#installation-and-package-mapping)
- [Command mapping](#command-mapping)
- [Verified serving examples](#verified-serving-examples)
- [Configuration and workflow mapping](#configuration-and-workflow-mapping)
- [Workflows without a replacement](#workflows-without-a-replacement)
- [Python and Rust API migration](#python-and-rust-api-migration)

## Installation and package mapping

Remove the standalone `aiconfigurator` and `aiconfigurator-core` distributions
before installing the `aisim` wheel. The wheel installs the `aisim` command and
its `aisimulate` alias; it installs no `aiconfigurator` command. There is no
separate core wheel. See the [installation guide](../getting-started/installation.md).

| AIConfigurator 0.12.0 surface | AISim surface | Compatibility |
| --- | --- | --- |
| Python distribution `aiconfigurator` | `aisim` | The `aisim` wheel has no `aiconfigurator` command; the Python import namespace was removed in 0.13.0 |
| CLI `aiconfigurator ...` | `aisim predict` / `aisim recommend`; the generator API for deployment files | See [command mapping](#command-mapping); this is not a flag-compatible rename, and some workflows have no replacement |
| Python distribution `aiconfigurator-core` | included in `aisim` | No separate core distribution is installed |
| `aiconfigurator_core` | `aisim_core` from the `aisim` wheel | Update Python imports |
| `aiconfigurator_core.sdk` | `aisim_core.sdk` in the same wheel | The old import path was removed in 0.13.0 |
| Rust package/import `aiconfigurator-core` / `aiconfigurator_core` | `aisim-core` / `aisim_core` | Cargo consumers may temporarily alias the new package under the old dependency key |

Rust consumers may alias the package `aisim-core` under the old dependency
key `aiconfigurator-core`. The former compiled-engine module moves to
`aisim_core::perfmodel::engine`; `aisim_core::engine` is Replay's
scheduler. New code should use the canonical `perfmodel` namespace.
`AicEngineBuilder` and `AicEngine` require the `python` feature; standalone
embedded binaries also require `embed-python` and an importable matching wheel.
Pure Rust performance-model types do not require Python.

## Command mapping

The `aiconfigurator cli` command had six modes. AISim has none of them under
that name. There is no automatic converter for AIC experiment files and no
flag-compatible CLI rename.

| AIC command | Implemented destination | Difference / boundary |
| --- | --- | --- |
| `generate` | `aisim.generator.api.generate_naive_config` | Same starting aggregated deployment, without a recommendation sweep; pass `model_path`, `system`, `total_gpus`, and `output_dir` (plus `backend` when needed). No `aisim generate` command. See the example below and [deployment files](#deployment-files). |
| `estimate` | `aisim predict` | Serving simulation uses arrivals and scheduler-formed batches. The unified CLI has no static estimates (fixed batch, prefill-only, decode-only) or fixed cached-token assumption (`--prefix`). The SDK retains [static phase diagnostics](../perf-model/api/python.md#static-phase-diagnostics), including `prefix`. |
| `support` | None | Support queries have no replacement. |
| `recommend` | `aisim recommend` with `optimization.target: min_gpus` | Smallest qualifying candidate evaluated; not AIC's analytical replica sizing or proof of a global minimum. |
| `default` | `aisim recommend` | Choose workload, GPU ceiling, objective, and search budget explicitly. |
| `exp` | One or more `aisim predict` or `aisim recommend` commands per serving experiment | No equivalent named-file orchestration. Expand search dimensions unsupported by `recommend` into separate pinned predictions; see [context parallelism](#context-parallelism). The [workflows without a replacement](#workflows-without-a-replacement) still have no equivalent. |

For the same starting deployment that `aiconfigurator cli generate` created,
call its underlying function directly:

```python
from aisim.generator.api import generate_naive_config

result = generate_naive_config(
    model_path="Qwen/Qwen3-32B",
    system="h200_sxm",
    total_gpus=8,
    backend="vllm",
    output_dir="./deployment",
)
```

This chooses a starting aggregated configuration and writes deployment artifacts
without running a recommendation sweep or validating deployment memory. To
generate artifacts from a selected recommendation instead, follow the
[deployment-generation recipe](../sweeper/deployment-generation.md).

`aiconfigurator version` maps to `aisim --version`. `aisim onboard` is an
additional FPM onboarding workflow, not an AIC command replacement; see the
[onboarding guide](../perf-model/fpm-self-service/implementation.md).

## Verified serving examples

These examples use the offline `engine` stack, H200 op-level performance data,
and the `current` vLLM data version. Run them in one working directory with
fresh output directories.
They describe simulated serving traffic, not fixed-batch AIC results.
[Archived example checks](../../benchmarks/evidence/migration/examples.json) retain the exact source
revision, environment and commands used at capture time, when the examples
pinned vLLM 0.24.0. They are historical
execution evidence, not current qualification or silicon-accuracy results.

### Predict one deployment

AIC's `estimate` fixed an estimator batch. The following input instead keeps up
to 64 requests in flight and lets the scheduler form batches. Save as
`prediction.yaml`:

```yaml
traffic:
  source: {type: synthetic, input_tokens: 1024, output_tokens: 128}
  load: {type: concurrency, concurrency: 64}
  stop: {requests: 100}
engine:
  mode: aggregated
  model: meta-llama/Meta-Llama-3.1-8B
  hardware: h200_sxm
  backend: vllm
  backend_version: current
  workers:
    aggregated:
      parallelism: {tensor: 2, replicas: 1}
```

```bash
aisim predict --stack engine --config prediction.yaml --output-dir ./prediction-output
```

Inspect `prediction-output/prediction.json` for 100 completed requests, TTFT,
inter-token latency, and output throughput. TP=2 and one replica use two GPUs.

### Search with a GPU ceiling

AIC's `default` performed its own capacity sweep. This replacement samples eight
candidates under fixed serving traffic and an eight-GPU ceiling. Save as
`budget-search.yaml`:

```yaml
traffic:
  source: {type: synthetic, input_tokens: 1024, output_tokens: 128}
  load: {type: concurrency, concurrency: 32}
  stop: {requests: 320}
engine:
  mode: aggregated
  model: meta-llama/Meta-Llama-3.1-8B
  hardware: h200_sxm
  backend: vllm
  backend_version: current
  workers:
    aggregated:
      parallelism: {preset: default}
evaluation:
  sla: {ttft_ms: 800, itl_ms: 30}
optimization:
  target: throughput
  strict_sla: true
  constraints: {max_candidate_gpus: 8}
optimizer: {algorithm: random, max_trials: 8, parallelism: 1, seed: 11}
```

```bash
aisim recommend --stack engine --config budget-search.yaml --output-dir ./budget-search
aisim predict --stack engine --config ./budget-search/recommendations/0001.yaml \
  --output-dir ./budget-selected
```

Inspect `budget-search/recommendation.json` for candidate metrics and rejection
reasons, and `budget-selected/prediction.json` for the selected serving result.
Saved prediction inputs live in `recommendations/`, in rank order.

`throughput` scores output tokens/s. The GPU count is a ceiling; the winner may
use fewer GPUs. Strict SLA filtering checks aggregate-mean latency bounds.
Eight random trials do not enumerate the full domain.

A completed search with no qualifying candidate exits 1 and writes no selected
YAML. Resource-limited candidates cause exit 3, even when some selected YAML is
available. Inspect the ledger and [resource diagnostics](../reference/local-resources.md)
before replaying a selected candidate.

## Configuration and workflow mapping

### Common inputs

Use these mappings when translating a workflow; choose traffic and search objectives explicitly.

| AIC input | AISim input | Translation note |
|---|---|---|
| `--model-path`, `--system`, `--backend` | `engine.model`, `engine.hardware`, `engine.backend` | Concrete model, hardware, and backend; optional `engine.backend_version` pins the version. |
| `--isl`, `--osl` | `traffic.source.input_tokens`, `traffic.source.output_tokens` | Synthetic request lengths. |
| `--total-gpus` | `optimization.constraints.max_candidate_gpus` | Search ceiling; prediction GPU use follows worker parallelism and replicas. |
| `--target-request-rate` | `traffic.load: {type: constant_rate, requests_per_second: N}` | Offered traffic. |
| `--target-concurrency` | `traffic.load: {type: concurrency, concurrency: N}` | In-flight request cap. |
| `--ttft`, `--tpot` | `evaluation.sla.ttft_ms`, `evaluation.sla.itl_ms` | Goodput uses request-level latency; strict filtering uses aggregate means, including mean TPOT. |
| `--request-latency` | `evaluation.sla.e2e_ms` | Use instead of TTFT/ITL bounds. |
| `--strict-sla` | `optimization.strict_sla: true` | Reject aggregate-mean latency violations before ranking. |

See the [AISim input reference](../reference/configuration.md#configuration-model) for full schemas and
[result reference](../reference/cli.md#outputs) for files and metric units. Analytical EPD uses
aggregate-only SLA semantics, described in its feature guide.

### Deployment files

AIC's `generate` mode maps to `generate_naive_config` in `aisim.generator.api`.
Like `generate`, it sizes one aggregated deployment from the model weights
without a search. To render a candidate that `aisim recommend` selected, follow
the [deployment-generation recipe](../sweeper/deployment-generation.md) instead.

| AIC input | Generator API (`aisim.generator.api`) |
| --- | --- |
| `--model-path`, `--total-gpus`, `--system`, `--backend` | `generate_naive_config(model_path, total_gpus, system, backend, output_dir="./output")` |
| `--save-dir` | `output_dir` |
| `--deployment-target` | `deployment_target` |
| `--generated-config-version`, `--generator-dynamo-version` | `generated_config_version`, `generator_dynamo_version` |
| `--generator-config FILE`, `--generator-set KEY=VALUE` | `generator_overrides`; `load_generator_overrides(FILE, ["KEY=VALUE"])` builds the mapping |
| `--generator-help`, `--generator-help-backend` | `print_generator_help(section, backend)` |
| `--namespace` | `generator_overrides["K8sConfig"]["k8s_namespace"]` |
| `--transport` | `generator_overrides["K8sConfig"]["transport"]` |
| `--image-pull-secret` | `generator_overrides["K8sConfig"]["k8s_image_pull_secret"]` |
| `--model-cache NAME[:MOUNT[:SUBPATH]]` | `generator_overrides["K8sConfig"]`: `k8s_pvc_name` = `NAME`, `k8s_pvc_mount_path` = `MOUNT`, `k8s_model_path_in_pvc` = `SUBPATH`; omitted components keep their configured values or defaults |

Set `output_dir` to write deployment files, as the old command did by default.
Omitting it returns the generated artifacts in memory only.

For example, `--model-cache models:/workspace/models:checkpoints/model` becomes
`{"K8sConfig": {"k8s_pvc_name": "models", "k8s_pvc_mount_path": "/workspace/models", "k8s_model_path_in_pvc": "checkpoints/model"}}`
in `generator_overrides`. Merge these values after file/inline overrides to
preserve the old deployment flags' precedence.

### Traffic, parallelism, and minimum GPUs

| Workflow | Current mapping and limits |
| --- | --- |
| Request-rate sizing | `traffic.load.type: constant_rate` and `requests_per_second` set offered load. `goodput_per_gpu` ranks SLA-qualified output tokens/s/GPU; it does not minimize GPU count. |
| Minimum-GPU sizing | `optimization.target: min_gpus` minimizes GPUs among evaluated qualifying candidates. Open-loop traffic (a request or session rate, or trace timestamps without agentic lanes) also requires `optimization.constraints.min_goodput_rps`; fixed concurrency does not. |
| Parallelism search | `engine.workers.<role>.parallelism` controls tensor, attention-data, MoE tensor/expert, and replica domains. `optimization.target: pareto` returns throughput/GPU versus throughput/user tradeoffs. |
| Regular P/D | `engine.mode: disaggregated` with `prefill` and `decode` workers replaces AIC disaggregated estimates with scheduled serving traffic. `engine.kv_transfer` controls bandwidth and prompt-KV accounting. |
| Traces and sessions | `traffic.source` accepts supported trace/session inputs. `--capture-per-request` writes individual request evidence. AIC has no equivalent replay command. |
| Dynamo Router/Planner | The optional `dynamo` stack supplies Router/Planner integration. Install its matching dependencies; Planner scaling limits and candidate GPU budgets are separate controls. AIC has no equivalent replay command. |

`min_gpus` enforces aggregate-mean SLA bounds and ranks qualifying candidates by
GPU count, then higher goodput output throughput and lower E2E latency. It finds
the smallest qualifying candidate evaluated, not a global minimum or an
extrapolated replica count. Offered rate and delivered goodput differ because
startup and drain count toward the replay duration. Random `min_gpus` searches
visit the smallest legal backend/topology pairs first, before revisiting their
scheduler domains. The CLI reports suggestion-budget coverage.

Minimum-GPU selection supports static engine pools, optionally behind the Dynamo
Router, and synthetic request, synthetic session, or trace traffic at a fixed
load. It rejects the Dynamo Planner and other adapters, searched loads, and
candidate-relative KV load. Analytical EPD supports fixed concurrency and
aggregate latency only. See [optimization goals](../sweeper/optimization-goals.md#minimum-gpus).

### Context parallelism

Unified `predict` exposes two per-role controls under
`engine.workers.<role>.parallelism`; `recommend` does not sweep them and rejects
`prefill_context` above one. An AIC experiment that sweeps
`prefill_cp_candidates` therefore needs a separate `aisim predict` invocation
for every valid combination of CP and all other applicable search dimensions,
including tensor parallelism. Pin every searched setting to its value in that
combination; keep only settings that were not searched fixed across runs.

For example, if `prefill_cp_candidates: [1, 2]` and
`prefill_tp_candidates: [1, 2]` are swept and all four combinations are valid,
run predictions with `(prefill_context, tensor)` set to `(1, 1)`, `(1, 2)`,
`(2, 1)`, and `(2, 2)` under `engine.workers.prefill.parallelism`. Pinning tensor
parallelism to one would omit two candidates. One named experiment can require
several prediction commands. A sweep whose applicable combinations you do not
enumerate has no equivalent: AISim 0.15.0 is the last release that runs
`aiconfigurator cli exp`.

| AIC input | Prediction input | Meaning |
| --- | --- | --- |
| `*_cp_candidates` | `prefill_context` | Prefill CP: SGLang `--attn-cp-size`, vLLM `-pcp`; adds attention ranks. |
| `dcp_size`, `prefill_dcp_size`, `decode_dcp_size` | `decode_context` | Decode CP: vLLM `-dcp`, SGLang `--dcp-size`; stripes KV over existing attention ranks without adding GPUs. |

Both default to one. Aggregated workers accept at most one above one;
disaggregated roles carry each independently. Support depends on the model
family and backend (`supports_cp` / `supports_dcp`). The canonical performance
model config exposes `cp_size` and `dcp_size`; see
[context-parallel controls](../perf-model/README.md).

### Cache capacity and shared prefixes

AIC's GPU-memory fraction maps to
`engine.workers.<role>.kv_cache.capacity.memory_fraction`. Other capacity controls
include block size, fixed GPU blocks, and `cuda_graph_reserved_bytes`.

AIC's `--prefix N` assumed a fixed cached-token count for every request. There is
no equivalent serving-cache assumption. `traffic.source.cached_prefix_tokens`
sets shared synthetic input, with a cold first request and later hits governed
by worker placement, block size, eviction, and cache state. Trace/session shared
prefixes likewise describe workload sharing, not guaranteed hits. Enable
`kv_cache.prefix_caching` on supported backends; enabling it alone creates no
shared input.

`kv_cache.host_offload` adds vLLM host-cache simulation, with no AIC CLI flag
counterpart. It requires prefix caching and supports aggregated or P/D
workers, including attention DP. Recommendation keeps host capacity and
bandwidth fixed while searching supported parallelism. Cluster-shared G2 on
both P/D roles requires identical explicit integer tensor/pipeline values.
See the [host-offload contract](../replay/engine/kv-cache.md#host-offload-g2)
and [G2 scope](../replay/engine/kv-cache.md#g2-scope).

### Estimator selection and data policies

| AIC / saved input | Current input | Boundary |
| --- | --- | --- |
| `--forward-model fpm` | Per-role `timing.estimation_mode: fpm_interpolation` | Requires matching whole-forward profiles and default timing. |
| `--database-mode` | `engine.database_mode` | Preserve the selected data policy; `SOL` uses theoretical estimates. |
| `--transfer-policy` | `engine.transfer_policy` | Controls performance-data transfer, not serving KV bandwidth. |
| `--systems-paths` | `engine.systems_paths` | Ordered roots; `default` includes bundled system data. |
| Regression/correction options | `engine.estimator_config` | Canonical nested estimator configuration; see [estimator controls](../perf-model/configuration.md). |
| Saved `timing.forward_model` | `timing.estimation_mode` | Preserve the old explicit selection and strict fallback behavior. |

The default selection is `auto` with fallback `deny`. Auto checks
`op_level`, `fpm_interpolation`, then `fpm_regression` during construction, even
with deny. Explicit mode plus deny prevents switching estimators; allow tries
that mode first, then the other modes in global priority order. Invalid inputs
do not trigger fallback. An untrained regression is not ready for offline
simulation, and queries do not switch estimators after construction.

Engine-wide data policies apply to regular aggregated/disaggregated language
workers with default timing and to native AFD pools. Analytical encoders and
fixed/polynomial timing retain their separate paths. Saved recommendation YAML
preserves resolved role data roots, versions, policies, and estimator settings.
External FPM profiles require a matching parquet/metadata pair; see the
[FPM guide](../perf-model/methods/whole-forward.md).

### Analytical EPD

AIC encoder flags map to `engine.workers.encoder`; image inputs map to
`traffic.source.images`. Prediction supports E+aggregated and E+P+D layouts;
recommendation can search encoder/language-worker configurations. These paths
require fixed synthetic images and concurrency, with aggregate-only SLA
semantics. They model encoder capacity and latency without event-level encoder
queueing or embedding transfer. Traces, sessions, and per-request capture are
unsupported. See [EPD inputs and limits](../replay/engine/analytical.md#epd).

### Heterogeneous P/D hardware

AIC `prefill_system_name` and `decode_system_name` map to
`engine.workers.prefill.hardware` and `engine.workers.decode.hardware`.
Omitted roles inherit `engine.hardware`. These are concrete SKUs, not search
domains. P/D shares one model, backend, and backend version; pin a common version
if the SKUs resolve different latest versions.

Each role receives independent parallelism and KV-capacity checks on its
effective SKU. Aggregated candidates use the fallback SKU. Hardware overrides
are rejected on aggregated workers and AFD companions; analytical encoder
hardware has its own setting. The Sweeper SDK retains
`search_space.prefill_hardware_sku` and `search_space.decode_hardware_sku`.
Dynamo Router AIC hooks must consume the effective prefill SKU or use a non-AIC
prefill load model. Heterogeneous deployment generation is unsupported.

### Prediction details and power

`aisim predict` supports `--detail summary,memory,time,energy,source`;
`all` requests all five. Run prediction on saved recommendation YAML to inspect
a selected candidate. AIC's `--detail` belonged to `estimate`, not `default`.

| Selector | Available evidence |
| --- | --- |
| `summary` | Serving metrics for the configured traffic. |
| `memory` | Initial per-rank capacity and available components, before native capacity adjustments. |
| `time` | Request latency statistics and, on native op-level paths, scheduled phase/operation timing and SOL comparisons. |
| `source` | Operation source tags and executed measurement substitutions; not full file/row lineage. |
| `energy` | Available scheduled active forward-pass energy, covered latency, and modeled power per GPU. |

JSON keeps complete detail evidence and explicit skipped-section reasons;
`--detail-top-n` limits terminal tables only. Explicit KV blocks or unsupported
providers can omit memory details. Analytical EPD reports available language
memory without claiming a complete encoder breakdown.

Whole-forward FPM and latency-only providers do not expose per-operation
timing/source evidence. Analytical EPD overlays and the external Dynamo Python adapter
do not export a qualified combined operation report. Missing SOL evidence keeps
the measured timing and an explicit reason.

Normal prediction/recommendation summaries include `power_w` and
`power_coverage`, without requiring energy detail. Numeric watts require valid
operation-energy evidence at the 90% latency-coverage gate. Missing coverage is
not zero power, and coverage is not prediction accuracy. Adding energy detail
does not create missing measurements. See the [modeled-power contract](../perf-model/power.md)
and [detail output contract](../reference/cli.md#prediction-details).

### Ngram prompt-lookup speculation

AIC's scalar accepted-token mean maps to explicit workload assumptions, not an
automatically inferred replay distribution. Unified `engine.speculation` uses
`kind: ngram`, a draft-token count, conditional `acceptance_rates`, and a seed.
Each rate is conditional on earlier draft tokens being accepted. The scalar
mean alone does not determine these rates.

Prediction/recommendation support offline engine-stack vLLM aggregated/P/D
language workers with op-level timing. Search preserves draft count and
acceptance assumptions rather than optimizing them. Lookup drafts are assumed
available every round; actual token matching, host lookup latency, and mixed
drafted/draftless rounds are not modeled. KV prefix reuse is separate. See
[ngram combinations](../replay/engine/speculation.md#prompt-lookup-ngram).

### Preserve pinned engine and request controls

The unified `predict` and `recommend` configurations accept the following flat
`engine` controls. They use the same canonical estimator interface as estimator
selection and fallback policy.

| AIC control | Unified configuration |
| --- | --- |
| `nextn`, `nextn_accepted` | `engine.nextn`, `engine.nextn_accepted` (both required for MTP) |
| Chunked prefill | `engine.enable_chunked_prefill` (omit for backend default) |
| EPLB and redundant expert slots | `engine.enable_eplb`, `engine.wideep_num_slots` |
| MoE and attention kernel backends | `engine.moe_backend`, `engine.attention_backend` |
| Quantization overrides | `engine.gemm_quant_mode`, `engine.moe_quant_mode`, `engine.kvcache_quant_mode`, `engine.fmha_quant_mode`, `engine.comm_quant_mode` |
| Exact synthetic shared prefix | `traffic.source.cached_prefix_tokens` |
| Maximum sequence length | Existing `engine.context_length` |
| GPU memory fraction | Existing `engine.workers.<role>.kv_cache.capacity.memory_fraction` |

`enable_wideep` is obsolete: topology now determines the MoE execution regime.
The model controls require default timing on ordinary language roles. Native
AFD supports precision overrides, kernel selectors and MTP; EPLB, redundant
slots and nondefault MoE backends remain unsupported. Analytical encoder
configurations reject unsupported controls. Backend/model compatibility is
validated by the canonical constructor before simulation. Use `--stack engine`
for these controls and exact synthetic shared prefixes. Older Dynamo adapters
do not support them and fail capability validation before replay. Explicit MTP
expected acceptance also requires an opt-in runner capability; legacy acceptance-rate
payloads retain their existing compatibility. Native AFD supports positive
`cached_prefix_tokens` and prices the actual uncached prefill suffix.

Save this bounded recommendation as `controls.yaml` to preserve a shared prefix
and KV quantization while using the existing capacity field:

```yaml
engine:
  mode: aggregated
  model: Qwen/Qwen3-32B
  hardware: h200_sxm
  backend: vllm
  context_length: 4096
  estimation_mode: op_level
  fallback_policy: deny
  kvcache_quant_mode: fp8
  enable_chunked_prefill: true
  workers:
    aggregated:
      kv_cache:
        capacity:
          memory_fraction: 0.85
traffic:
  source:
    type: synthetic
    input_tokens: 1024
    output_tokens: 128
    cached_prefix_tokens: 256
  load:
    type: concurrency
    concurrency: 8
  stop:
    requests: 32
optimization:
  constraints:
    max_candidate_gpus: 8
optimizer: {algorithm: random, max_trials: 2, parallelism: 1, seed: 11}
```

```bash
aisim recommend --stack engine --config controls.yaml --output-dir ./controls-search
```

For MTP-capable models, specify both `engine.nextn` and
`engine.nextn_accepted`. The accepted count is a workload assumption;
replay samples fractional accepted-token progress.
Saved candidate YAML retains these values and all engine model controls.
A shared prefix does not mean a prewarmed cache; the first request remains cold.
Only complete cache blocks can be reused, so a shared prefix shorter than the
engine cache block size can produce zero hits.

### AFD translation

Use unified `aisim recommend` and `aisim predict` with SGLang.

| Previous input | Current input | Saved-artifact action |
| --- | --- | --- |
| `engine.mode: afd`, top-level `engine.afd`, `phase: both` | `mode: aggregated`, `workers.aggregated.type: afd`, role-local `afd` | Recompile the deployment and regenerate qualification. |
| `combined_with_pd: true`, `phase: prefill` or `decode` | `mode: disaggregated`; put AFD on that role and configure the opposite role explicitly | Recompile; dual-sided AFD needs an independent block per role. |
| `boundary_on_attn`, even `true` | Remove from YAML, topology and native rank/timing inputs; boundary work stays on A | Regenerate saved deployments. |
| Timing provider `aic-afd` | `afd`; the input boundary normalizes the old name | New metadata uses `afd`; ordinary provider `aic` is unchanged. |
| `estimator_config.afd.frozen_decode_identity` or saved `frozen_decode_identity` | Per-pass replay batch/context pricing | Regenerate for every old value, including `false` and `null`; static forward queries remain available. |
| Development ReplaySpec API 2, obsolete AFD topology or qualification | ReplaySpec API 1; AFD topology and qualification schema 2 | Regenerate; development intermediate formats are unsupported. |
| AFD EngineSpec without a source layer plan | Compile through the canonical constructor | Recompile; ordinary EngineSpecs may still omit a plan. |

Set `afd.a_batch_size` explicitly. Omitted F EP resolves to F GPU count;
explicit saved EP1 is preserved and rejected on multi-GPU F pools. Standalone
shape-name aliases are normalized and revalidated; internal mappings use canonical
names. See [topology identity](../sweeper/afd-topology.md#topology-identity).

Legacy native timing copies of rank topology/backend/MTP/context are removed
when consistent and rejected when conflicting, before model loading.
Top-level timing `comm_quant_mode` migrates to `quant.comm_quant_mode` with the
same conflict check. Legacy timing `max_seq_len` migrates to optional rank
`max_model_len`; an unset memory window removes a matching derived `isl + osl`
scheduler cap. A differing independent legacy cap is rejected because one
declaration cannot represent it. Reload derives an absent scheduler limit again.

Source-ordered timing replaces uniform-layer approximations. With a dense prefix,
embedding executes once at full replica batch; otherwise it executes per
microbatch. Logits remain per microbatch. Historical numerical goldens describe
their recorded versions, not current serving accuracy. For current configuration,
limits and timing see [AFD](../replay/engine/analytical.md#afd).

Save as `afd-recommendation.yaml`:

<!-- afd-migration-contract-start -->
```yaml
traffic:
  source:
    type: synthetic
    input_tokens: 1024
    output_tokens: 128
  load:
    type: constant_rate
    requests_per_second: 4
  stop:
    requests_per_load_unit: 10
engine:
  mode: disaggregated
  model: Qwen/Qwen3-30B-A3B
  context_length: 2048
  hardware: h200_sxm
  backend: sglang
  workers:
    prefill:
      parallelism:
        preset:
        - attention_data: 1
          moe_expert: 1
          moe_tensor: 16
          pipeline: 1
          replicas: 1
          tensor: 16
      scheduler:
        max_batched_tokens: 8192
        max_sequences: 16
    decode:
      type: afd
      afd:
        a_batch_size: 128
        tp_a: 1
        num_microbatches: 3
evaluation:
  sla:
    ttft_ms: 800
    itl_ms: 300
optimization:
  target: throughput_per_gpu
  strict_sla: true
  constraints:
    max_candidate_gpus: 32
optimizer:
  algorithm: random
  max_trials: 2
  parallelism: 1
  seed: 11
```
<!-- afd-migration-contract-end -->

```bash
aisim recommend --stack engine --config afd-recommendation.yaml --output-dir ./afd-search
aisim predict --stack engine --config ./afd-search/recommendations/0001.yaml \
  --output-dir ./afd-selected
```

Inspect `afd-selected/afd-replay-spec.json` and `afd-qualification.json` for
analytical inputs and GPU accounting. AIC's capped/truncated topology search and
this fixed attention-batch search do not enumerate identical operating points.
See [AFD topology and limits](../sweeper/afd-topology.md).

## Workflows without a replacement

Static estimates, the fixed cached-token assumption, and support queries have no
`aisim predict` or `aisim recommend` equivalent. Retained SDK diagnostics and the
generator API cover parts of these workflows as noted below.

| Workflow | Current boundary |
| --- | --- |
| Static `static`, `static_ctx`, `static_gen` estimates | No CLI replacement. The Python SDK retains fixed-batch prefill and decode [static phase diagnostics](../perf-model/api/python.md#static-phase-diagnostics) through `RustForwardPassPerfModel.static_phase_diagnostics(batch_size=..., context_length=..., prefill=...)`. `aisim predict` simulates serving traffic; its serving concurrency and scheduler admission limits do not fix every batch size. |
| Fixed cached-token assumption (`--prefix`) | No CLI replacement. The Python [static phase diagnostics API](../perf-model/api/python.md#static-phase-diagnostics) accepts an explicit cached-prefix length via `prefix` for prefill; decode diagnostics require `prefix=0`. Shared input in Replay preserves cold-cache behavior. |
| Support queries (`support`) | No replacement. Estimator coverage alone does not establish end-to-end topology support. |
| Named experiment files (`exp`) | No orchestration equivalent. Serving experiments may require multiple `aisim predict` or `aisim recommend` commands; expand unsupported search dimensions into pinned predictions as in [context parallelism](#context-parallelism). Static estimates, the fixed cached-token assumption, and support queries have no equivalent. |
| Deployment artifacts | Use `aisim.generator.api.generate_naive_config` for a starting aggregated deployment without a sweep (see [deployment files](#deployment-files)), or the [deployment-generation recipe](../sweeper/deployment-generation.md) for a selected recommendation. `recommendations/*.yaml` are simulation inputs, not launch scripts or Kubernetes manifests. Generating artifacts from selected EPD/AFD or heterogeneous recommendations is unsupported. |
| Pipeline parallelism | No replacement for PP-dependent workflows. Unified defaults use PP=1; explicit PP can affect timing, capacity, and GPU accounting but does not establish pipeline scheduling, overlap, or bubble fidelity. |
| Context-parallel candidate sweeps | No replacement for automatic CP sweeps; unified `recommend` does not sweep context parallelism. Run a pinned `aisim predict` for every valid combination of CP and all other applicable search dimensions, including tensor parallelism, using the [per-phase controls](#context-parallelism). |
| Exact legacy search domains | AIC `*_num_gpu_candidates` describes worker GPU counts. Unified default presets use 1/2/4/8/16 per worker; `max_candidate_gpus` limits the whole deployment. |
| Context/request-length sweeps | Unified context length, synthetic input length, and output length stay fixed within a search. Use a separate config for each length. |
| Exhaustive capacity sweeps and legacy ranking | Bayesian/random optimizers sample within `max_trials`; a larger budget does not guarantee exhaustive coverage or AIC ranking semantics. |
| Other speculative schemes | Use `aisim predict --stack engine` with `engine.speculation` for [registered schemes](../replay/engine/speculation.md#registered-schemes), including linear EAGLE3, within the documented model/backend and replay limits. Registered-scheme blocks are prediction-only; `recommend` retains fixed legacy MTP and ngram inputs. Acceptance remains a user-supplied workload assumption. |

See the [generator API](../sweeper/deployment-generation.md) and
[speculation limits](../../python/aisim/src/aisim_core/sdk/speculation/README.md).

Recommendation performs search and replay, whereas AIC sizing uses different
analytical semantics. Choose algorithm, trial budget, and concurrency explicitly;
faster search can reduce recommendation quality. Search budgets should be chosen for the required coverage.

## Python and Rust API migration

### Python imports and resources

The `aiconfigurator` and `aiconfigurator_core` import namespaces were removed in
0.13.0. The `aisim.legacy_cli` package, the former `aiconfigurator.cli`, is
removed together with the `aiconfigurator` command. The AIC SDK modules, which
AISim shipped as `aisim.sdk.<module>` through 0.15.0, are removed too, and so is
the rest of the `aisim.sdk` package; see
[imports from `aisim.sdk`](#imports-from-aisimsdk). There is no legacy import
hook. Convert old pickles that encode removed module paths in the old
environment before upgrading.

| Removed import | Replacement |
|---|---|
| `aiconfigurator_core` | `aisim_core` |
| `aiconfigurator_core.sdk` | `aisim_core.sdk` |
| `aiconfigurator.sdk.<core module>` | `aisim_core.sdk.<core module>` |
| `aiconfigurator.sdk.task_v2`, `task_v1_compat`, `sweep`, `pareto_analysis`, `picking` | None; see [SDK entry points](#sdk-entry-points). |
| `aiconfigurator.sdk.inference_session`, `predict`, `predictor` | None; see [SDK entry points](#sdk-entry-points). |
| `aiconfigurator.sdk.speculative` | None; configure `aisim_core.sdk.speculation.SpeculationConfig`. See the [speculation limits](../../python/aisim/src/aisim_core/sdk/speculation/README.md). |
| `aiconfigurator.sdk.moe_comm_resolver` | None. |
| `aiconfigurator.sdk.config_adapter` | None; it built requests for the removed `estimate` command. |
| `aiconfigurator.generator` | `aisim.generator` |
| `aiconfigurator.generator.module_bridge` | None; see [SDK entry points](#sdk-entry-points). |
| `aiconfigurator.cli` | None; see the [command mapping](#command-mapping). `cli_generate` was `aisim.generator.api.generate_naive_config`. |

For new estimator integrations, prefer the supported
[core SDK facade](../perf-model/api/python.md):

```python
from aisim_core.sdk import EngineHandle, estimate_kv_cache
```

Resource lookup must use `importlib.resources.files("aisim_core")` for
`model_configs/` and `systems/`. The old `aic-core/` source symlinks are removed.
The wheel no longer ships `aisim_core/systems/silicon_sample.csv`, because
nothing in AISim reads it any more. If you read that file directly, keep a copy
from a 0.15.0 wheel before you upgrade.

The `aisim` package owns orchestration, configuration adapters, Replay,
Sweeper, the generator, and `_runtime`. `aisim_core` owns the
estimator SDK, model/performance data, and `_native` facade. Core code does not
import application orchestration.

`aisim_core.fpm_profile` and `aisim_core.quantization` own lightweight
metadata types; application exports refer to those same types. Importing
metadata does not load the native extension.

### Imports from `aisim.sdk`

AISim 0.15.0 is the last release that ships the `aisim.sdk` package. Apart from
the AIC SDK modules, every module in it stood for the core module with the same
name, and only the import path changes. A leaf module, such as
`aisim.sdk.perf_database`, was an alias: `aisim_core.sdk.perf_database` is the
same module object, with the same names, registries, and caches. The six
packages (`aisim.sdk.memory`, `models`, `models.blocks`, `operations`,
`speculation`, and `work_delta`) were facades: separate package objects that
forwarded every attribute to the core package. The classes and functions they
exported are the core objects, but code that inspects a package's `__name__` or
`__path__` now sees the `aisim_core.sdk` values.

| Import through 0.15.0 | Import now |
|---|---|
| `aisim.sdk.<core module>`, such as `aisim.sdk.common`, `aisim.sdk.perf_database`, `aisim.sdk.models`, or `aisim.sdk.operations.gemm` | `aisim_core.sdk.<core module>` |
| `aisim.sdk.afd_memory` | `aisim.afd_memory` |
| `aisim.sdk.task_v2`, `task_v1_compat`, `sweep`, `pareto_analysis`, `picking`, `inference_session`, `predict`, `predictor`, `speculative`, `moe_comm_resolver`, `config_adapter` | None. The `aiconfigurator.sdk` rows for the same modules under [Python imports and resources](#python-imports-and-resources) apply, with the [SDK entry points](#sdk-entry-points). |

```python
from aisim.sdk.perf_database import get_database  # through 0.15.0
from aisim_core.sdk.perf_database import get_database  # now
```

`import aisim.sdk` now raises `ModuleNotFoundError`. Rename
`unittest.mock.patch` targets and other dotted paths that name `aisim.sdk` in
the same way.

### SDK entry points

| Previous interface | Current interface | Required caller change |
| --- | --- | --- |
| `Task`, `sweep_agg`, `sweep_disagg`, the Pareto helpers and `pick_default`, `pick_load_match`, `pick_autoscale` | `aisim recommend`, or `aisim.sweeper.Sweeper(...).run(config)` | These interfaces are removed. Supply a runner factory and typed search configuration; workload/search semantics differ. See the [Sweeper guide](../sweeper/README.md). |
| `InferenceSession`, `DisaggInferenceSession`, `predict_agg_worker`, `predict_disagg_worker`, `AnalyticPredictor` | `aisim predict`; for step estimates, the [core SDK facade](../perf-model/api/python.md) | These wrappers are removed. The backend methods they called, `run_static` and `run_agg` of `aisim_core.sdk.backends.factory.get_backend(...)`, stay importable by module path but are outside the facade. The disaggregated session has no SDK replacement. |
| `task_config_to_generator_config`, `task_config_to_request` | `aisim.generator.request.from_sweeper_candidate` with `generate_from_request` | The Task bridge is removed. `from_sweeper_candidate` does not copy every launch setting that the bridge took from a `Task`. An explicit SGLang `attention_backend` of the candidate is not written to the launch artifacts, so SGLang chooses its own default and can run a different kernel from the evaluated one. Before `generate_from_request`, copy each active role's evaluated `attention_backend` into that role's `extra`, as shown below. A caller with complete generator parameters can pass them to `generate_backend_artifacts`. See the [deployment-generation recipe](../sweeper/deployment-generation.md). |
| Legacy `sweep_afd`, `afd_pareto`, and AFD `Task` fields | Unified CLI with `workers.<role>.type: afd` | These legacy interfaces are removed. Use the [AFD workflow](#afd-translation). |
| Flat Rust `build_aic_engine` adapter | `aisim_core::perfmodel::AicEngineBuilder` | Construct through the builder; the flat adapter is removed. |
| Positional worker/options and separate estimator constructors | `RustForwardPassPerfModel.best_available(config)` / Rust `ForwardPassPerfModel::best_available(config)` | Pass one complete `ForwardPassPerfModelConfig`; use its Rust constructor or Python SDK config class. |
| Flat `EngineConfig` plus `ForwardPassPerfOptions` | Canonical `ForwardPassPerfModelConfig` | Convert saved legacy values with the explicit migration helper below. |

For SGLang, use each role's resolved estimator configuration from the evaluated
candidate to build `evaluated_attention_backend_by_role`. The active roles are
`agg`, or `prefill` and `decode`; prefill and decode can have different resolved
values. `flashinfer` is only an example backend, not a value to copy for every
candidate. Preserve the evaluated value for each role:

```python
from dataclasses import replace

roles = {
    role: replace(
        sizing,
        extra={**sizing.extra, "attention_backend": evaluated_attention_backend_by_role[role]},
    )
    for role, sizing in request.topology.roles.items()
}
request = replace(request, topology=replace(request.topology, roles=roles))
artifacts = generate_from_request(request)
```

Each role's command then carries its own `--attention-backend` value.

### SDK power results and accessors

SDK static and aggregate schema-6 and schema-7 FPM results now
publish `power_w: null` (`None` in Python), previously `0.0`. The row and
`get_e2e_power_avg()` preserve unavailable power as `None`. For static
summaries, `get_context_power_avg()` and
`get_generation_power_avg()` also return `None`. Handle unavailable power
before arithmetic or numeric formatting; do not interpret it as zero watts.
Latency and available operation energy are unchanged, and true coverage remains
available through `get_power_data_coverage()`.

For op-level aggregate summaries, `get_e2e_power_avg()` now
returns the published row's `power_w`, rather than the previously unset default
`0.0`. For FPM it returns `None` whenever that row withholds watts. Optimization
summaries use their first ranked row and return `None` for an empty result.
Schema-8 aggregate FPM watts are coverage-gated, just like static results:
numeric power requires at least 90% latency-weighted coverage and the other
[SDK publication conditions](../perf-model/power.md); aggregate watts are not
unconditionally withheld. DataFrame columns and result keys are unchanged;
the power values and accessor behavior change as described above.

The synthetic SDK regressions in
[`TestFPMPowerPublication`](../../python/aisim/tests/unit/sdk/test_fpm_forward.py)
cover the schema-6/schema-7 nulls, the getters, and op-level row/accessor
agreement. The optimization regressions in
[`test_agg_optimization_power.py`](../../python/aisim/tests/unit/sdk/test_agg_optimization_power.py)
cover selected, withheld, NaN, and empty results. These tests establish output
contracts, not measured power accuracy.

### Saved performance-model configuration

Saved AIC `exp_config.yaml` files have no loader: `Task.from_yaml()` is removed
with the AIC SDK. Write the deployment as an `aisim predict` or
`aisim recommend` configuration; see
[configuration and workflow mapping](#configuration-and-workflow-mapping).

Use `ForwardPassPerfModelConfig.from_legacy_engine_config(old_config,
worker_type, old_options, allow_regression=False)` to convert a saved flat
EngineConfig and tuning options. It pins the old explicit native mode instead
of changing it to auto. Set `allow_regression=True` only for an old caller that
allowed direct regression fallback; the migration preserves that two-mode
order rather than adding interpolation. Legacy `forward_model: fpm` maps to
`fpm_interpolation`, and `fallback_policy: error` maps to deny. The deprecated
`regression` policy remains readable for these saved direct-fallback requests.
Legacy `extra.fpm_profile` and `extra.fpm_interpolation` migrate to the full
canonical profile and nested interpolation method; newly exported configuration
uses only the canonical fields.

Migration merges saved estimator controls with explicitly supplied legacy
options before applying ordinary defaults. It preserves disjoint settings and
accepts agreeing overlaps; contradictory explicit values report the canonical
setting's path. The same rule applies to legacy and canonical interpolation
methods, including an explicit `auto`. An omitted field does not override a
saved value. `ForwardPassPerfOptions.to_dict()` serializes only arguments
explicitly supplied to that legacy options object, including explicit defaults.

Previously saved CLI timing with `forward_model` retains explicit selection
and deny. Newly authored requests without a selection use auto. `ForwardPassPerfOptions`
is retained as a legacy migration value type; new construction has one complete
config and no separate options argument. The raw PyO3 class also exposes
`normalize_config` and migration helpers for JSON-oriented consumers.

The [FPM regression design](../perf-model/methods/online-regression.md)
explains the retained workload routing and feature mathematics.

### Rust resource and memory literals

- `KvCacheEstimateRequest` struct literals must supply
  `cuda_graph_reserved_bytes: 0` when no additional reservation is needed.
  Exhaustive `MemoryBreakdown` literals/patterns must include the same field.
  Missing serialized values default to zero.
- `FpmResourceConfig` literals must wrap legacy byte values in `Some(...)` and
  supply `runtime_memory: None` when using declared memory. Runtime memory and
  the four legacy non-KV fields cannot coexist. See the
  [resource contract](../perf-model/memory.md).
- `FpmCacheGroup` literals must supply `blocks_per_request: None` for attention
  and convolution groups. Exhaustive matches on `FpmCacheKind` must handle
  `State`. Serialized groups that omit the field still deserialize, and `None`
  is not serialized. Literals must also supply `prefix_cacheable` and
  `transfer_bytes_per_block`. Use `None` for unknown values. A hand-made
  `transfer_bytes_per_block` requires a measurement or other evidence that
  identifies the bytes of that specific group;
  aggregate transfer sizes for multiple state groups cannot populate it. See
  the [transfer measurement limits](../perf-model/memory.md#fpm-profile-cache-groups-and-byte-budgets).
  Serialized groups that omit these fields still deserialize, and `None` is
  not serialized.
- A vLLM 0.33.0 runtime probe import now writes `prefix_cacheable` for each
  cache group, except a group that holds a `SlidingWindowMLASpec` layer. An onboarding session whose
  probe was imported before this change keeps working without the new field,
  also for a memory revision:
  - Before the formal collection, its accepted draft still verifies and stays
    accepted. Plan and collect as before.
  - After the formal collection, `aisim onboard finalize` of the existing
    collection with the accepted draft works. The finalized profile has no
    `prefix_cacheable`.
  - If the formal collection measured less capacity than the accepted bound,
    import the formal observations, accept that draft and run
    `aisim onboard finalize --memory-config` with it, as before. The new import
    states `prefix_cacheable`, and the finalized profile still has none.
  - A profile that was finalized before this change still verifies.
  A saved cache group that states `prefix_cacheable` or
  `transfer_bytes_per_block` must state the value of a fresh import of the same
  evidence. Every other difference is still refused with `saved observed
  resources differ from immutable runtime evidence`.
- To get `prefix_cacheable` into the profile of such a session, run
  `aisim onboard import-observations` again on the same observations, then
  review and accept the new draft. The new draft has a new request identity, so
  `aisim onboard finalize` refuses the existing collection directory. Plan and
  collect again into a new output directory. That costs a new formal
  collection. Aggregated cold replay does not read the field. Grouped prefix caching
  reads it, so such a session needs the new import to plan prefix caching on.
  Without it the plan stays cold. The peak bound of the cache budget
  (`request_peak_cache_bytes`) reads the field too. Without it each `state`
  group counts `blocks_per_request` blocks in that bound. For a Mamba group
  that is below vLLM's startup count in `align` mode, and with the field the
  bound equals that count. See [memory accounting](../perf-model/memory.md#fpm-profile-cache-groups-and-byte-budgets).
- A vLLM 0.33.0 runtime probe import now also writes
  `runtime_memory.runtime_framework_version`, the version of the runtime that
  observed the cache groups. A session whose probe was imported before this
  change keeps working without it, in the same steps as for `prefix_cacheable`
  above: its draft verifies, the existing collection finalizes, and the
  finalized profile has no `runtime_framework_version`. A saved record that
  states the field must state the value of a fresh import. Sizing and cold
  replay do not read the field, so such a session does not need it. A new
  import of the same observations, as for `prefix_cacheable` above, also
  writes it.
- A vLLM 0.33.0 runtime probe import now also writes
  `transfer_bytes_per_block` for each cache group, only from a probe phase
  with prefix caching and only for the measured cache shape, which
  [memory accounting](../perf-model/memory.md#fpm-profile-cache-groups-and-byte-budgets)
  describes. For every other record it gives no value. A record without a
  value never makes an import incomplete, and the result of a complete import
  names the reason in `transfer_bytes_reason`. A session whose probe was imported
  before this change keeps working without the field, in the same steps as for
  `prefix_cacheable` above: its draft verifies, the existing collection
  finalizes, and the finalized profile has no `transfer_bytes_per_block`. A
  saved record that states the field must state the value of a fresh import.
  The checks of the formal collection compare the field with the accepted
  probe only when the saved probe resources hold it, so such a session is
  checked without it, as before. Then the check over the whole role compares
  it, and the check of one bound phase compares it unless that phase ran
  without prefix caching.
  Sizing and aggregated replay do not read the field. Reimport the same
  observations to add the transfer evidence to a fresh draft.
- Replay now holds grouped prefix-caching rules for vLLM 0.33.0. A new plan
  of a profile from the runtime probe with the label `0.33.0` sets
  `prefix_caching: true` when the profile meets the conditions of
  [grouped caches](../replay/engine/kv-cache.md#other-cache-modes). A plan that was saved for such a profile before
  holds `prefix_caching: false`. It still verifies, and `aisim onboard
  collect-fpm`, `aisim onboard finalize` and `aisim onboard validate-fpm` of
  that session work. `aisim onboard plan --overwrite` writes the new plan,
  and `aisim onboard finalize` writes the plan of the resolved profile with
  prefix caching on. A prediction with `prefix_caching: true`,
  `backend_version` 0.33.0 and `prefill_schedule_interval` above 1 on a
  grouped profile is refused.
- A profile imported before these fields existed holds no `prefix_cacheable`
  marks either, so its plan is cold and a configuration with prefix caching is
  refused. `aisim onboard plan` and `aisim onboard finalize` record the reason
  of a cold plan of a grouped profile in `fpm.prefix_caching_reason` of
  `support-plan.json`, and they print it when the probe ran with prefix
  caching. When the marks are what the profile lacks, the text names them and
  says to import the runtime probe again. Follow the steps for
  `prefix_cacheable` above. Do not set the marks of an imported profile by
  hand: the onboarding commands refuse a draft from the runtime probe import
  whose cache groups state a mark that its saved import record does not state.
  Only a hand-made profile sets the marks itself. If its evidence comes from a
  probe, it also sets `runtime_memory.runtime_framework_version` to the version
  that the probe ran on. With the marks and without the version, a label of
  `0.31.0` or `0.32.0`
  on vLLM 0.33.0 evidence can plan grouped prefix caching on, which is not
  modeled.
- An onboarding plan that an earlier AISim saved for a grouped profile holds
  `prefix_caching: false`, because that AISim planned every grouped profile
  cold or had no grouped rules for the vLLM version of the profile. The
  commands that verify a saved plan still accept it, and it keeps prefix
  caching off until `aisim onboard plan --overwrite` writes the plan again.
  Such a plan holds no `fpm.prefix_caching_reason`. It verifies without the
  key, and `aisim onboard plan --overwrite` adds the key when the plan stays
  cold. A
  profile of `backend_version` 0.31.0, 0.32.0 or 0.33.0 with prefix-caching
  evidence of that version then plans prefix caching on. `aisim onboard
  finalize` plans the resolved profile with the current rule.
- `FpmRuntimeMemoryConfig` literals must supply `enable_prefix_caching`,
  `mamba_cache_mode`, `hash_block_size_tokens`, `runtime_framework_version` and
  `model_dtype` as `None`. Serialized records that omit these fields still deserialize, and
  `None` is not serialized.

### Rust P/D reservation events

Forward `transferable_prompt_tokens` unchanged from `LifecycleEvent::DestinationReserved` to `HandoffFact::DestinationReserved`. A linear cache reports prompt-token slots. A grouped cache reports the bytes it will read, including the required window and state blocks. A grouped destination that needs no remote read reports zero. The grouped source reports its total bytes with `kv_bytes_per_token: Some(1)` and `state_bytes: 0`. Both public variants retain the existing Rust fields and serialized reservation shape.

`aisim_core::engine::Metrics` gained `g1_destination_lookup: Option<PrefixCacheLookupCounts>`. Rust struct literals can set it to `None` or use `..Default::default()`. A grouped destination prefix lookup sets it to `Some` with the query and match counts.

### Rust Mooncake turn literals

`aisim_core::replay::loadgen::TurnTrace` now includes
`request_id: Option<String>` to preserve explicit Mooncake source IDs through
detokenizer placement and reporting. Exhaustive Rust struct literals must add
`request_id: None` when no source ID is available, or use
`..Default::default()` for unspecified fields. Use `Some(source_id)` to retain
an authored ID; it is separate from the replay-local request UUID. This is a
Rust source API change; Mooncake input rows still accept an omitted ID.

### Captured trace row ordering

Native Mooncake and standard Dynamo trace loading now retain authored request
IDs in captured per-request records. The `per_request` array and exported
`requests.jsonl` sort by `request_id`: rows without an ID come first, followed
by IDs in lexicographic order, with `arrival_time_ms` breaking ties. This also
applies with detokenization disabled. For example, rows arriving as `z`, `a`,
then a row without an ID are reported as anonymous, `a`, `z`. Sort by
`arrival_time_ms` when chronological output is required.

### Rust AgentX snapshot options

The snapshot-import extension changes the public Rust
`aisim_core::replay::loadgen::AgenticSnapshotOptions` source API. Replace
seed-only literals such as `AgenticSnapshotOptions { seed }` with
`AgenticSnapshotOptions::seeded(seed)`; the constructor leaves imported
selections and the corpus cursor unset. Code importing exact selections must
provide those two optional fields together.

The options now own imported selections and are no longer `Copy`. Move the
options into their consumer, borrow them where the API permits, or explicitly
`.clone()` when the same selection must be consumed more than once. Floating-point
cuts also mean the type retains `PartialEq` but no longer implements `Eq`; update
generic bounds accordingly. These changes break Rust source compatibility, not
legacy seed-only JSON:
`{"seed": 42}` still deserializes and serializes without optional fields.

Before the next stable `aisim-core` publication, the release owner must
record this source API break in the release notes, select a compatible release
version, and coordinate downstream caller migration and exact-artifact tests.
This migration note neither changes package versions nor certifies downstream
compatibility; nightly availability and the stable-release checklist remain
separate steps under the [release contract](../ci/release.md#nightly-ci-and-fpe-qualification).

### Release and downstream contracts

Wheel and crate versions must match. Namespace changes do not preserve removed
constructor signatures. Exact-wheel qualification of Dynamo Router, Planner,
Mocker, and deployment adapters remains separate from this documentation's
example checks; see the [release gates](../../.github/release-gates.json).

Role-based AFD keeps ReplaySpec API 1 for both ordinary and native AFD deployments.
Its topology and qualification schema 2 are independent of that public runner
contract. Ordinary API-1 consumers do not need an AFD migration; runners that do
not advertise AFD support reject it during capability preflight. Development
API-2 saved specs must be regenerated, not automatically downgraded. See the
[runner contract](../adapters/runner-abi.md#capabilities).

Existing `aic_*` replay transport fields, native `AicEngine` names, and FPM
resource labels remain distinct downstream contracts. Do not rename them as
part of updating Python imports. See the [public API contract](../perf-model/api/python.md) for
wire-schema and compatibility requirements.

## Legacy AIC result mapping

The legacy AIC `ColumnsAgg`, `ColumnsDisagg`, `ColumnsAggEpd`, and `ColumnsAFD` DataFrame rows map to
candidate records as follows. Parenthesized role prefixes become explicit prefill/decode/encoder or
attention/FFN keys in `provenance.topology` and `config`; they are not retained as punctuation-based
field names.

| Legacy DataFrame/CLI field or artifact | Canonical field | Conversion |
|---|---|---|
| `best_config_topn.csv` row | `candidates[]` plus `views.top_n[]` | Convert the row, then place its ID in best-first view order. |
| `pareto.csv` row | `candidates[]` plus `views.pareto_front[]` | Convert the row, then place its ID in frontier order. |
| `model` | `provenance.model` | Exact string. |
| `system`, `(p)system`, `(d)system` | `provenance.hardware`, `provenance.topology` | A homogeneous system is candidate hardware; role-specific systems remain role topology fields. |
| `backend`, `(p)backend`, `(d)backend` | `provenance.backend`, `config` | Exact backend strings; heterogeneous role values remain explicit in `config`. |
| `version`, `(p)version`, `(d)version` | `provenance.backend_version`, `config` | Exact resolved versions; heterogeneous versions remain role-specific in `config`. |
| `isl`, `osl`, `prefix`, `concurrency`, `request_rate` | `provenance.workload` and concrete `config` load | Token counts are tokens; rate is requests/s. |
| `tp`, `pp`, `dp`, `moe_tp`, `moe_ep`, `cp`, role-prefixed variants | `provenance.topology` and `config` | Integers copy without reinterpretation; `dp` maps to `attention_dp`. |
| `workers`, `replicas`, `(p)workers`, `(d)workers`, `(e)workers` | `provenance.topology` and `config` | Counts of role replicas. |
| `bs`, `global_bs`, role-prefixed variants | `config` batching fields | Preserve concrete per-worker/global batching values. |
| `num_total_gpus` | `used_gpus` | Integer GPUs. |
| `ttft` | `metrics.mean_ttft_ms` | Milliseconds. |
| `tpot` | `metrics.mean_tpot_ms` | Milliseconds/token. |
| `request_latency` | `metrics.mean_e2e_latency_ms` | Milliseconds. |
| `encoder_latency`, `encoder_memory` | `metrics` and encoder fields in `provenance.topology` | Milliseconds and bytes/GiB as declared by the legacy source schema. |
| `tokens/s` | `metrics.output_throughput_tok_s` | Output tokens/s. |
| `tokens/s/gpu`, `tokens/s/gpu_cluster` | `objectives.throughput_per_gpu` or derived display field | Tokens/s/GPU; retain the source numerator and GPU normalization evidence. |
| `tokens/s/user` | `metrics.mean_output_token_throughput_per_user` | Tokens/s/user. |
| `seq/s`, `seq/s/gpu`, role worker rates | `metrics` | Sequences/s, with the legacy label preserved in migration metadata until a typed metric is added. |
| `balance_score`, `num_ctx_reqs`, `num_gen_reqs`, `num_tokens`, `ctx_tokens`, `gen_tokens` | `metrics` | Exact numeric values; request/token counts are counts. |
| `power_w`, `power_coverage` | `metrics` and `provenance.power` | Both keys are required in a conforming summary. Use watts per GPU and a latency-weighted ratio in `[0, 1]`, or `null` for each unavailable value; `power_w` is `null` below the gate. |
| `gemm`, `kvcache`, `fmha`, `moe`, `comm`, `memory`, role variants | `metrics` | Legacy component estimates remain named metrics with original units recorded by the converter. |
| EPD `(a)workers` and `(e)workers`, `(e)tp`, `(e)pp`, `(e)bs`, `(e)parallel`, `(e)memory` | `config` and `provenance.topology` | Preserve the rate-matched aggregate and encoder cell as explicit roles. |
| AFD `phase`, `(a)nodes/tp/bs/micro_bs/workers`, `(f)nodes/tp/ep/workers` | `config` and `provenance.topology` | Preserve attention/FFN role topology and whether AFD applies to prefill, decode, or both. |
| AFD `t_a_layer`, `t_f_layer`, transfer/collective times, `t_step`, `balance_ratio`, `comm_hidden`, and prefill/decode variants | `metrics` | Preserve per-phase numeric values and source units; do not select one headline value for `phase=both`. |
| Legacy `is_oom` role flags | `status`, `reason_category`, `reason` | Map an OOM candidate to `infeasible`; preserve the role and memory detail in the reason/config. |
| `_per_ops_source` and saved `per_ops_source.json` | `provenance.operations` | One typed operation/source/version record per entry. |
| CLI warning/skip text | `status`, `reason_category`, `reason` | Convert known gates to stable categories; preserve original text as detail. |
| Missing/empty DataFrame | empty `SweepResult` | Preserve zero counts and run provenance instead of returning only `None`/empty output. |

Approved migration exceptions:

- Legacy DataFrames round many display columns to three decimal places. Canonical JSON retains the
  unrounded replay float; rounding is a presentation concern.
- `parallel` is a legacy display string. Canonical topology fields are authoritative; a converter
  may preserve the display string under runner metadata.
- Legacy component columns do not consistently declare units. A converter preserves their names and
  records the source schema instead of guessing units.
- PNG plots and generated deployment artifacts are not embedded. Plots derive from result views;
  deployable artifacts remain owned by the generator component and reference a selected candidate ID.
