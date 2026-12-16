---
name: aisim-onboard-model-code
description: Adds or extends AISim model support for one checkpoint on the CPU, without GPU time - checks what already builds and prices, compares the checkpoint with the nearest model family, then parses its own configuration and builds the per-rank op graph, memory and speculative decoding wiring, with tests, documentation and, when the user authorizes it, a reviewed draft pull request. Use when a requested configuration does not build or price in AISim (step 1 of aisim-onboard), or when changing how a model is parsed, built or sized. Collector code for a new op belongs to aisim-onboard-op-collector-code, op data to aisim-onboard-op-data-collect and accuracy to aisim-onboard-validate; an FPM profile used with direct interpolation needs no model class.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, onboarding, model-support, op-graph, memory]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim onboard: model code

Step 1 of [`aisim-onboard`](../aisim-onboard/SKILL.md). Make AISim build and price one checkpoint
for every requested configuration: configuration parsing, the per-rank op graph, memory and
speculative decoding. This step runs on the CPU and spends no GPU time. It ends with a code
change (a draft PR when the user authorizes one) and a list of what the data steps must supply.
An agentic campaign runs this step inside
[`aisim-agentic-campaign-onboard`](../aisim-agentic-campaign-onboard/SKILL.md), which adds its
own approvals and records.

Follow the [rules for every step](../aisim-onboard/SKILL.md#rules-for-every-step) of
`aisim-onboard`; this skill adds the rules of step 1.

Loading this skill does not authorize pushing a branch, opening a PR or starting a GPU job.

Paths below are relative to the repository root. Run commands from the root, in an environment
built as the [development guide](../../../DEVELOPMENT.md) describes.

## If you skip this step

Skip it when the route needs no AISim model class (table below), or when the checks below show
that the architecture already parses and prices every requested configuration at the pinned
AISim commit, its per-rank graph matches what the framework runs, and its memory accounting
holds.

| Route | Needs an AISim model class? |
| --- | --- |
| Op tables (`estimation_mode: op_level`) | Yes: a registered family that parses the checkpoint |
| FPM profile, direct interpolation | No: a verified architecture without a class is valid ([model execution route](../../../docs/perf-model/fpm-self-service/implementation.md#choose-the-model-execution-route)) |
| FPM profile, SOL interpolation | Yes: a registered class that passes the [SOL-assisted FPM checks](../../../docs/perf-model/extending.md#sol-assisted-fpm-checks) |

What AISim uses if you skip it: the family that its architecture mapping selects at that
commit. An architecture AISim does not map has no default model. Op-level construction fails
with `The model's architecture <name> is not supported`, and `estimation_mode: auto` can select
an untrained regression model that reports `ok, not ready` and prices nothing.

## Read first

1. Root [`AGENTS.md`](../../../AGENTS.md): "Performance Model Changes" (with "Multi-rank iteration
   queries"), "Required Third-Party Attribution", "Documentation", "Pull request titles" and
   "CODEOWNERS".
2. [`REVIEW.md`](../../../REVIEW.md): the product invariants and the review method.
3. [`docs/perf-model/extending.md`](../../../docs/perf-model/extending.md): the model extension
   guide.
4. The rule files
   [`perfmodel-api.md`](../../../python/aisim/.claude/rules/perfmodel-api.md) (one
   performance-model interface),
   [`rust-core/parity.md`](../../../python/aisim/.claude/rules/rust-core/parity.md) (single
   oracle, golden diffs) and
   [`repo-guide.md`](../../../python/aisim/.claude/rules/repo-guide.md) (a task stays in its
   module; rule files are human-owned). The repo guide's module map still names
   `aic-core/rust/aiconfigurator-core/`; the Rust core is `crates/core/`.
5. The [source map](references/source-map.md): where each part of a model lives, and its tests.

Rule files and repository documents win over this skill. Check each path in your checkout
before you rely on it.

## Inputs

[`aisim-onboard`](../aisim-onboard/SKILL.md) resolves these from source metadata before it asks
the user. If you start here, resolve them the same way first; never guess a configuration.

- The checkpoint: a Hub model ID at a pinned revision (full commit SHA), or a local directory
  with its `config.json` (and `hf_quant_config.json` when the checkpoint has one).
- Each requested configuration: GPU system, framework and exact version, precision (weights and
  KV cache), parallelism (TP, PP, attention DP, MoE TP and EP, context parallelism), worker role
  (aggregated, prefill or decode) and speculative decoding.
- The route: op tables or an FPM profile.
- The AISim checkout and its commit (full SHA).

AISim reads a Hub model's `config.json` at the commit it pinned for `main`
([model configs](../../../docs/reference/cli.md#model-configs)). To check the exact revision you
onboard, pass the absolute path of a local directory that holds that revision's files. A `model`
value is read as a local directory when it is absolute, starts with `./`, `../` or `~`, or names
an existing directory; any other value is a Hub ID. A relative path starts at the working
directory, not at a config file's folder, so `org/name` silently picks a local directory of that
name when one exists.

## 1. Check what already works

Run these for every requested configuration before you write code. Read
`aisim perf-model check --help` at your checkout first
([perf-model tools](../../../docs/reference/cli.md#perf-model)).

1. **Model code alone.** Build the op graph with analytical timing, which needs no op tables:

   ```bash
   aisim perf-model check \
     '{"model": "<model id or absolute local path>", "system": "<system>", "backend": "<backend>",
       "backend_version": "<version>", "tp": <tp>,
       "estimation_mode": "op_level", "database_mode": "SOL"}' \
     --worker-type <aggregated|prefill|decode>
   ```

   Add the configuration's other fields (`pp`, `attention_dp`, `moe_tp_size`, `moe_ep_size`,
   `cp_size`, `dcp`, the quantization modes, `speculation`) under the names of the
   [forward-pass API](../../../docs/perf-model/configuration.md#choosing-a-forward-pass-api).

   For an MoE model, set `moe_tp_size` and `moe_ep_size` together, with their product equal to
   `tp` × `attention_dp` × `cp_size`: for example `"moe_tp_size": 8, "moe_ep_size": 1` for TP8
   without EP. With neither set, the build takes both as 1, so a wider deployment fails with
   `Parallelism width mismatch`; with only one set, the check fails with
   `moe_tp_size and moe_ep_size must be configured together`.

   The command exits 1 when an entry does not build. A parser, family or graph error here is
   this step's work. A version or system error is not, even when the message calls it an
   unsupported model:

   - An unlisted `backend_version` fails with `UnlistedQueryVersionError`, which names the
     accepted `current`, `previous` and `next` versions
     ([backend versions](../../../docs/replay/engine/README.md#backend-versions)). Rerun the check
     at one of them to isolate the model code.
   - A system without published data fails with `no backend version is available` unless
     `backend_version` names a version. An alias such as `current` does not resolve there.

   Hand the version or system gap to
   [`aisim-onboard-op-data-collect`](../aisim-onboard-op-data-collect/SKILL.md). The framework
   version you serve and AISim's query version are separate facts.
2. **With op data.** Repeat without `database_mode` (the default reads measured tables). A parser
   or graph error is still this step. A missing table or missing data is for the data steps.
3. **Always set `estimation_mode: op_level`.** Under the default `auto`, an architecture AISim
   cannot build can still report `ok, not ready` through an untrained regression model.
4. **Per op and phase.** Build the model from the configuration check 1 used, every field it set
   included, and price one static phase (`prefill=True` for the context phase, `False` for
   decode). Each row is one op, with its latency and source tag (`silicon`, `sol` and others):

   ```python
   from aisim_core.sdk import RustForwardPassPerfModel

   model = RustForwardPassPerfModel.best_available({
       # the configuration of check 1, every field it set included
       "model": "<model id or absolute local path>", "system": "<system>",
       "backend": "<backend>", "backend_version": "<version>", "tp": <tp>,
       "worker_type": "<worker type of check 1>", "estimation_mode": "op_level",
   })
   rows = model.static_phase_diagnostics(batch_size=<b>, context_length=<s>, prefill=<phase>)
   for row in rows:
       print(row["name"], row["source"], row["latency_ms"])
   ```

   Pass the same parallelism fields as in check 1. `prefix` (default 0) is the cached part of
   `context_length`: a prefill prices `context_length - prefix` new tokens per request
   ([static phase diagnostics](../../../docs/perf-model/api/python.md#static-phase-diagnostics)).
   It must not exceed `context_length` (equal returns no rows), and decode takes none; otherwise
   the call fails with `invalid static phase prefix`.

5. **A whole deployment.** Run `aisim predict --stack engine -c <config> --detail memory,source`
   on a config built from the [quickstart](../../../docs/getting-started/quickstart.md) with the
   [worker parallelism fields](../../../docs/replay/engine/workers.md). `memory` shows the per-rank
   capacity estimate and `source` the op sources and fallbacks
   ([prediction details](../../../docs/reference/cli.md#prediction-details)).

Record each configuration as one of: builds and prices; builds, with the ops that miss data;
does not build, with the error.

## 2. Compare with the nearest family

Read three sources side by side: the checkpoint's `config.json` and quantization metadata, the
framework's model implementation at the pinned version, and the nearest AISim family (its model
module and parser branch; the [source map](references/source-map.md) says where). A name or a
parameter count proves nothing.

| Aspect | Compare |
| --- | --- |
| Layers | Layer types and counts, the dense and MoE split, the per-layer pattern of a hybrid, MTP layers |
| Attention | Query and KV heads, head dimensions, latent ranks, windows, sparse attention and indexers, norms and RoPE |
| MoE | Experts, top-k, expert size, shared experts, routing and gating |
| Quantization | Precision of each component from the checkpoint's metadata, excluded modules, KV-cache dtype |
| Memory and state | KV bytes per token for each layer type, recurrent state per request, windowed or compressed caches |
| Communication | Collectives per layer under TP and EP, attention-DP gathers |
| Speculative decoding | MTP heads or a draft model, verification width |
| Framework execution | Fusions and kernel paths per phase and token count, at the pinned version |

An earlier branch or notes for this model are a reference, not a base. When the branch is far
behind main, port the parts you need by hand onto the current head.

## 3. Choose the smallest complete change

Model changes and data changes are separate decisions. Do not add a family or a collector only
because the model name is new.

| Finding | Action |
| --- | --- |
| An existing family and parser already express the checkpoint | Exercise it: tests for this checkpoint, no new class |
| Same op graph, new architecture name or config fields | Map the architecture and extend the parser, with focused tests |
| New layer composition from existing ops | Add or extend a registered family with the shared builders |
| An op is missing | Add the native operator, its Python op and the wire contract ([extension guide, step 2](../../../docs/perf-model/extending.md#2-extend-the-operation-contract-when-necessary)); its collector comes next. A table-backed op adds a perf file and its loader. That is a data-contract change: get the user's explicit approval before you write either side ([module boundary](../../../python/aisim/.claude/rules/collector/layer_permissions.md#module-boundary-a-collector-task-may-only-touch-collector), [stop and escalate](#stop-and-escalate)) |
| Existing silicon data covers the needed queries | Reuse it through the resolver; the data step records the donor |
| Measurements are missing or unsuitable | List the op keys; the collector cases and the collection come next |

## 4. Implement

### Order of work

1. Architecture and config parsing.
2. The op graph, per rank and per phase. Add a new op only where no existing op expresses the work.
3. Memory: weights, KV cache and recurrent state per rank, and offload where the deployment uses it.
4. Speculative decoding: MTP heads and draft models through the registered schemes
   ([speculative decoding configuration](../../../docs/perf-model/configuration.md#speculative-decoding-configuration)).
5. Then collectors, for ops that have none: list them ([output](#output-and-hand-off)) for
   [`aisim-onboard-op-collector-code`](../aisim-onboard-op-collector-code/SKILL.md), the next step.

Test each piece as you add it ([step 6](#6-tests)).

### Implementation checks

- **Parse the checkpoint's own configuration**, including nested sub-configs (a text config
  inside a multimodal config), the per-layer type pattern of a hybrid model, and quantization
  metadata with its excluded modules. Never flatten them into the nearest family's defaults.
  Malformed or unexpected values fail loudly.
- **Config files.** AISim distributes no checkpoint config: never add one to the repository
  ([model config files](references/source-map.md#model-config-files)). Never point a new
  model at another model's config, and never add an alias in place of parsing.
- **Match the framework.** Price what the framework runs at the pinned version and at real token
  counts: fused projections, kernel paths per phase, and where it communicates. Two projections
  that the framework fuses below a token threshold are one GEMM there.
- **Check the built graph per rank and per phase**
  ([next section](#per-rank-and-per-phase-graph-checks)).
- **Single oracle.** Python describes the model; only Rust computes per-op latency, energy and
  SOL ([parity rules](../../../python/aisim/.claude/rules/rust-core/parity.md)). Add no Python
  interpolation or performance formula.
- **One interface, synchronized contracts.** A new control goes through the Rust-owned
  performance-model configuration
  ([`perfmodel-api.md`](../../../python/aisim/.claude/rules/perfmodel-api.md)). Rust, Python,
  CLI and serialized contracts, defaults, docs and fixtures change together.
- **Per-rank metrics.** Callers pass the per-attention-DP-rank metrics list to the per-iteration
  query without reducing it
  ([multi-rank iteration queries](../../../AGENTS.md#multi-rank-iteration-queries)).
- **Separately wired paths.** Large EP, AFD and context parallelism are not enabled by adopting a
  family. Check each one the user requested
  ([models README](../../../python/aisim/src/aisim_core/sdk/models/README.md),
  [AFD compatibility](../../../docs/perf-model/extending.md#afd-execution-plan-compatibility)).
- **No silent fallback.** Missing data stays a data gap and unsupported input fails explicitly.
  Do not add an analytic stand-in or a default to make a configuration price.
- **Third-party content.** A copied config, or code adapted from a framework, follows the
  [attribution rules](../../../AGENTS.md#required-third-party-attribution) before the commit.

### Per-rank and per-phase graph checks

Build the model with `aisim_core.sdk.models.get_model` and one `aisim_core.sdk.config.ModelConfig`
per requested parallelism, then read its `context_ops` and `generation_ops`. For each rank and
phase, confirm:

| Check | Confirm |
| --- | --- |
| Attention heads | Query heads per rank under TP; KV heads per rank, with replication when TP exceeds the KV head count, as the framework does it |
| Experts | Routed experts per rank under EP, expert size under MoE TP, top-k |
| Shared experts | Where they run (replicated or sharded) and whether they overlap the routed experts |
| Layer split | Dense and MoE layer counts; for a hybrid, the count of each layer type |
| Phases | Both op lists exist, and they differ where the framework's kernels differ |
| Communication | Collectives per layer and message size per rank for TP, EP and attention DP, plus the embedding and logits collectives |
| Pipeline | Layers per stage |
| Speculative decoding | Draft or MTP ops are present, and the verification width is applied once |

## 5. Memory fit

AISim's memory model decides whether a configuration fits and how many KV tokens each rank
holds; replay admission depends on it. Check it against a real run when one exists. This matters
most for hybrid and linear-attention models, where KV and recurrent-state bytes are easy to miss
or count twice.

1. Find a serving log of the same deployment: framework version, parallelism, precision and KV
   dtype, memory fraction, token and batch limits, graph capture and speculative decoding. It can
   be the user's own run, an existing end-to-end result, or the runtime probe of the FPM route.
   Read the effective settings from the run itself, not from the request
   ([benchmark guidelines](../../../docs/perf-model/collector/README.md#benchmark-guidelines)).
2. Read the KV capacity the server reports at startup, per attention-DP rank: tokens or blocks,
   and every pool of a hybrid model. A published end-to-end result records the cache settings its
   server observed, such as the block count, block size and memory fraction, in its manifest
   `settings`
   ([e2e schema](../../../docs/reference/e2e-schema.md#manifest-body-aisim-e2e-manifestv1)).
   They give this capacity, not the component split of item 4: compare the capacity, say which
   pools the block count covers (for a hybrid model, whether it includes the recurrent state),
   and report the component comparison as analytic only.
3. Compute AISim's estimate with the same settings: `estimate_kv_cache` from `aisim_core.sdk`
   ([KV-cache capacity reservation](../../../docs/perf-model/memory.md#kv-cache-capacity-reservation)),
   or `aisim predict --detail memory`.
4. Compare per rank and by component: weights, activations, graph reservation, state and KV bytes
   per token. Explain a difference before you change code, and never fit a coefficient to close
   it. The acceptable difference comes from the user or the approved plan; without one, report
   the measured difference.
5. Without a log, report the fit as analytic only. Do not start a GPU job from this step to get
   one: ask the user. A new run follows the GPU rules of
   [`aisim-onboard`](../aisim-onboard/SKILL.md).

A memory accounting bug that also affects other models is a general bug: it gets its own PR.

## 6. Tests

Add tests that fail without the change. Build them from small local config fixtures (an inline
dict or a file in the tests tree); tests never download. The
[source map](references/source-map.md#tests) lists the existing tests for each part.

| Cover | How |
| --- | --- |
| Parsing | The checkpoint's own config through the parser: nested sub-configs, per-layer patterns, quantization metadata; malformed input fails |
| Op lists | Names, counts and per-rank shapes of `context_ops` and `generation_ops` for each requested parallelism, communication ops included |
| Bytes | Weight bytes and KV or state bytes per rank |
| Contracts | Every changed Rust, wire or serialized contract, with its round trip and the contract tests |
| Matrix | Each requested backend, quantization and parallelism |

An exact expected number in a test names its independent source, and a changed engine number
carries its golden diff; both rules are in the
[parity rules](../../../python/aisim/.claude/rules/rust-core/parity.md). Run the focused tests,
then the groups in the [development guide](../../../DEVELOPMENT.md) and the
[validation step of the extension guide](../../../docs/perf-model/extending.md#4-validate-the-intended-public-path).

When the change makes a new model or op path reachable, pin a parity case for it with
`crates/core/parity_tests/perfmodel/pin_goldens.py` (append-only by default). After that, or
after any change to what the compiled engine computes, run both parity suites and cite the
commands and results:

```bash
python -m pytest -q -rx -c python/aisim/pytest.ini \
  crates/core/parity_tests/perfmodel/test_engine_step_parity.py \
  crates/core/parity_tests/perfmodel/test_compile_engine_parity.py
```

## 7. Documentation

Update every page the change affects in the same PR, following the
[documentation rules](../../../AGENTS.md#documentation):

- The [support page](../../../docs/perf-model/support-matrix.md): what the model supports and
  which parts are approximations.
- A page under `docs/perf-model/models/` only when the model has its own execution or memory
  contract.
- [Memory](../../../docs/perf-model/memory.md) for memory behavior and
  [limitations](../../../docs/perf-model/limitations.md) for known gaps.
- The [models README](../../../python/aisim/src/aisim_core/sdk/models/README.md) for a new family
  or a change to a shared builder.
- The collector pages, when the change adds or changes collector cases, tables or columns:
  [`python/aisim/collector/cases/README.md`](../../../python/aisim/collector/cases/README.md),
  the [collector README](../../../python/aisim/collector/README.md) and the pages under
  [`docs/perf-model/collector/`](../../../docs/perf-model/collector/README.md), such as the
  [data format](../../../docs/perf-model/collector/data-format.md) for a new table or column.
- A new or changed configuration field, on the page of its YAML block.

Run the documentation link check from the development guide.

## PR rules for AISim code changes

These rules hold for every AISim code change made while onboarding, collector code included.

1. **Authorization.** Push a branch, open a PR or mark it ready only when the user says so.
   Maintainers merge. Never force-push a PR branch.
2. **Title.** `<type>: <short description>`, with a type from
   [the title rules](../../../AGENTS.md#pull-request-titles). Check it before you create or edit
   the PR.
3. **Commits.** Sign off every commit (`git commit -s`); the DCO check fails without it. New files
   carry the SPDX header.
4. **Draft.** Open the PR as a draft. It leaves draft when the user decides.
5. **Review before each push.** A reviewer subagent on the strongest model available reviews the
   complete PR at the new head, following [`REVIEW.md`](../../../REVIEW.md) and its Codex review
   method. Push only when no P0 or P1 finding is open. Never downgrade a finding to pass.
6. **CI.** Fast CI runs on every push. Full CI runs only when
   [`REVIEW.md`](../../../REVIEW.md#risk-tiered-review-and-ci) admits it: the required reviews are
   done on the exact head with no open P0 or P1. Admission is a maintainer step (for a draft,
   `/ok to test <full head SHA>`). Count only runs whose SHA equals the PR head.
7. **PR body.** Keep model construction, data coverage, native execution, replay compatibility
   and accuracy as separate claims
   ([extension guide](../../../docs/perf-model/extending.md#4-validate-the-intended-public-path)).
   List the known limits: unsupported configurations, analytic-only memory, missing data and
   approximations.
8. **Public text.** The repository is public. Before the first push, scrub every commit: its
   files (code, comments, test fixtures, docs) and its message. Scrub the PR
   text and each comment before you post it. Follow the
   [scrub rule](../aisim-dev-publish-aisim-data/SKILL.md#rules) of
   `aisim-dev-publish-aisim-data`. A later commit or a squash does not remove a string from refs
   already pushed.
9. **One concern per PR.** A general bug found on the way, one that affects other models, gets
   its own small PR, opened when the user agrees. If another open PR adds the same model, ask the
   user which PR owns it; never edit the other PR.
10. **Ownership.** A new directory needs a CODEOWNERS claim
    ([CODEOWNERS rules](../../../AGENTS.md#codeowners)).
11. **Documentation.** Update every page the change affects in the same PR, collector pages
    included ([step 7](#7-documentation)).

## Output and hand-off

Report to [`aisim-onboard`](../aisim-onboard/SKILL.md), or to the user:

| Item | Content |
| --- | --- |
| Code | The branch or draft PR, its head as a full SHA copied from command output, and the reviewer's result |
| Each configuration | Builds and prices, builds with missing data, or does not build, with the command and its result |
| Ops that need a collector | Op, framework and version, kernel path and phases, for [`aisim-onboard-op-collector-code`](../aisim-onboard-op-collector-code/SKILL.md); it also owns new model cases for existing collectors |
| Op keys that need data | Op, phase, precision, per-rank shape range, parallelism, framework version and GPU system, from the queries that missed in step 1, for [`aisim-onboard-op-data-collect`](../aisim-onboard-op-data-collect/SKILL.md) |
| Memory fit | The comparison with a serving log, or "analytic only" |
| Feature status | For each configuration and requested feature (speculative decoding, attention DP, large EP, context parallelism, offload): supported, partial, unsupported or unknown; measured, analytic or transferred; and its evidence |
| Tests | The commands and their results |
| Known limits | What is unsupported or only approximated |

This step claims implementation only. A configuration that builds and prices shows neither data
coverage nor accuracy: those belong to the data steps and to
[`aisim-onboard-validate`](../aisim-onboard-validate/SKILL.md). Do not claim support for a
backend, GPU, parallelism or feature that you did not test.

## Stop and escalate

Ask the user, who involves the maintainers, instead of looping when:

- the model needs an execution contract that the engine lacks, such as a new parallelism,
  scheduling or cache-pool behavior;
- the change crosses modules, such as a new data column and its SDK consumer: that needs explicit
  human approval ([repo guide](../../../python/aisim/.claude/rules/repo-guide.md));
- the source, revision or license of third-party content is unclear;
- the checkpoint config and the framework disagree, and the framework source does not settle it;
- an engine number moves and you cannot explain why.
