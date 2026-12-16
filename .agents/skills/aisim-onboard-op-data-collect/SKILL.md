---
name: aisim-onboard-op-data-collect
description: Reuses published AISim op-latency data first and collects only what is missing for one GPU system, framework and framework version - donor reuse audit, numerical checks, framework and kernel preflight, smoke then resumable sweeps, collector fixes and skips, content-based quality gates, consumer checks on a locally composed systems root, and handoff as an aisim-data candidate. Step 3 of aisim-onboard, on the op route. Use when bringing up a GPU, refreshing a framework version, filling op timing gaps or qualifying op collectors. A collector for a new op is aisim-onboard-op-collector-code; whole-forward FPM profiles are the FPM route of aisim-onboard; serving-host CPU overhead is aisim-onboard-cpu-overhead-collect; accuracy is aisim-onboard-validate; publishing is aisim-dev-publish-aisim-data.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, collector, op-latency, reuse, dataset]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim onboard: op data collection

Step 3 of [`aisim-onboard`](../aisim-onboard/SKILL.md), on the op route: reuse published op data
first, then collect only what is missing.

Follow the [rules for every step](../aisim-onboard/SKILL.md#rules-for-every-step) of
`aisim-onboard`; this skill adds the rules of step 3.

## Start with the project playbook

Read [`docs/perf-model/collector/upgrade.md`](../../../docs/perf-model/collector/upgrade.md)
before changing collector code: it is the canonical upgrade and bring-up workflow. This skill
is the run pipeline; the repository-owned policy in `python/aisim/.claude/rules/collector/`
is authoritative over anything restated here. For a new collector operation, use step 2,
[`aisim-onboard-op-collector-code`](../aisim-onboard-op-collector-code/SKILL.md).

Paths below are relative to `python/aisim/`, and commands run from there, unless they start
with `docs/`, `crates/`, `examples/`, `scripts/` or `.agents/` (repository root). `collect.py`
runs from a task-owned working directory instead ([Prepare](#1-prepare)).

## Goal

Deliver traceable operation timing coverage for one `(GPU system, framework, framework version)`
and the requested case matrix: reuse qualified measurements, collect what changed or is missing,
fix collector failures, and verify that AISim consumers read the result.

- **Data leaves as an aisim-data candidate.** The repository carries no operation tables.
  `collect.py` writes finalized tables and `collection_meta.yaml` into its working directory, and
  step 7 copies the accepted ones to a staging data root outside the checkout. Hand them to
  [`aisim-dev-publish-aisim-data`](../aisim-dev-publish-aisim-data/SKILL.md), which builds,
  audits and stages the `data/op-latency/` candidate. Never commit measured tables to the AISim
  repository.
- **Collector code** (fixes, `collector/skips.py` entries, version routes, system specs) goes to
  an AISim PR, only when the user authorizes pushing or opening one.
- A version bump alone does not justify blanket recollection. Creating or loading this skill
  does not authorize GPU jobs, uploads, PRs, merges or default promotion.

## If you skip this step

AISim reads the published aisim-data op-latency tables at the dataset revision pinned in
`src/aisim_core/data/op_latency_pin.json`
([default operation data](../../../docs/reference/cli.md#default-operation-data)). Each table
resolves through the
[donor channels](references/reuse-audit.md#donor-channels-how-aisim-resolves-a-table-today) of
the reuse audit.

- A query outside that coverage fails with a coverage error (such as `PerfDataNotAvailableError`),
  or uses a fallback where the configuration allows one (for example the `HYBRID` database mode).
  Fallbacks are labelled: `prediction_provenance` names the estimator and database mode, and
  `aisim predict --detail source` names each op's source class, not the table or donor version
  that served it ([step 4](#4-audit-reuse-then-plan)).
- Step 4 below maps what the default already serves for your queries, without GPU time.
- Collecting needs one GPU for most ops. Communication ops need several GPUs, some several nodes;
  without them, reuse the published communication tables, which resolve through fewer channels.

## Operating mode

Collect the scope the approved plan lists
([aisim-onboard step 0](../aisim-onboard/SKILL.md#step-0-plan)): the missing or stale op keys of
the requested cells. A complete bring-up (every supported registry op for the framework version)
is for a new system or a framework refresh the user asks for; get the user's go-ahead for that
scope and its GPU-hours.

- Run collectors inside the target framework runtime image on the target GPU. Do not claim data
  for a framework version unless the collector ran in that image on that GPU.
- Full collection means every supported registry op for the framework version has real rows,
  accepted reuse, or an evidenced unsupported scope.
- Smoke and `--limit` runs are gates before the full run; never present them as final data.
- Keep working through multi-hour or multi-day runs: stable resume checkpoints, inspect
  errors, patch, retry. Checkpoint safe collector fixes with signed-off commits.
- One framework version at a time: when several are requested, finish and hand off one before
  starting the next.
- Do not synthesize missing rows. An unsupported runtime or kernel path gets a
  `collector/skips.py` entry or fails and is recorded; it is never filled with fake numbers.
- Run every GPU job through the
  [collection route](../aisim-onboard/references/gpu-jobs.md#collection-route) chosen in
  planning; it meets the [job contract](../aisim-onboard/references/gpu-jobs.md#job-contract).

## Required inputs

Establish these before collecting:

- AISim checkout and its full commit SHA: collector code is pinned by commit. Stage that commit
  for the job ([run each job](../aisim-onboard/references/gpu-jobs.md#run-each-job), item 2) and
  set `AISIM_COLLECTOR_REF` to the SHA in the job. Without it, a run from a copy without `.git`
  (such as a `git archive` of the commit), or in an image without git, records
  `collector_ref: unknown` in `collection_meta.yaml`.
- Target framework and exact version: `sglang`, `vllm` or `trtllm`. Treat "all three" as an
  ordered queue.
- Runtime image: the `collector/framework_manifest.yaml` pin for each (framework, op family). The
  pin is a multi-architecture index digest, and `collection_meta.yaml` records that digest; record
  the child digest for the host's CPU architecture beside the run
  ([resolve the target](../aisim-onboard/references/plan.md#resolve-the-target), item 3). A
  hand-typed tag is a review finding.
- Target system name, such as `b200_sxm`, and whether AISim already has its system spec.
- Target ops: the ones the approved plan lists. Start narrow, then expand within that scope.
- The frozen scope: the phases, dtypes and state dtypes, graph or eager timing and fused work the
  serving path uses. Do not add models, GPUs, forced fallback paths, FPM or wide-EP runtimes to
  fill a matrix.
- Whether to collect power columns.
- The collection route (above) and the data destination for the candidate (the user's choice).

Discover the node inside a job:

```bash
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
python3 -c 'import torch; print([(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())])'
```

## Protect the host and other workloads

Run framework inspection and collection inside the pinned container. Treat the host driver,
CUDA toolkit, kernel, container runtime and system packages as immutable. Before every GPU run,
inspect running containers, `nvidia-smi` (including `--query-compute-apps`), `df -h` and
`df -h /dev/shm`. Use task-unique container names and persistent output, checkpoint and log
roots. Clean only task-owned workers and containers; never kill or restart another container,
restart the container daemon, or run a global prune. If another workload blocks the run,
report it.

The collector's checkpoint and finalize writers need an atomic no-replace rename (`renameat2`
with `RENAME_NOREPLACE`, in `collector/helper.py`). A Lustre or NFS mount may refuse it: each
module then fails with `ModuleCollectionFailure` (`Atomic no-replace rename is unsupported by
this filesystem`) and collects nothing. On such storage, put the working and checkpoint
directories on node-local disk, copy them to the persistent root before the job ends, and end the
job with the collector's exit code
([GPU time](../aisim-onboard/references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record)).

When the runtime root is read-only, mount every framework JIT or cache location the selected
path may create (DeepGEMM `DG_JIT_CACHE_DIR`, TensorRT-LLM, TileLang, Triton/TorchInductor,
CUDA, FlashInfer). A family-wide `EROFS` failure while creating one of these is runner
plumbing, not an unsupported shape: keep the rejected attempt, fix only the runner and rerun
in a fresh namespace. Treat an OOM as unclassified until the same case fails on a clean GPU.

## 1. Prepare

```bash
export PYTHONPATH=<checkout>/python/aisim     # collector code at the pinned commit
export AISIM_COLLECTOR_REF=<full commit SHA>  # see Required inputs
RUN=<task-owned directory outside the checkout>; CKPT="$RUN/checkpoints"
C=<checkout>/python/aisim/collector/collect.py
mkdir -p "$RUN"/{smoke,cases,limit,sweep} "$CKPT"
```

`collect.py` writes its finalized tables (`<table>_perf.parquet`), `collection_meta.yaml` and its
logs (`<ops>_<timestamp>/`, or `model_cases_full_<timestamp>/` with `--model-cases-full`) into
its working directory, and finalization merges into a table already there. It reads no checkpoint
or log directory variable: without `--checkpoint-dir` it uses `.collector_checkpoint` in the
working directory. Give each run in step 5 its own working and checkpoint directory.

Container pattern (adapt the mounts to the launcher; mount the checkout and `$RUN` at the same
paths, and set the variables above inside the container):

```bash
docker run --rm --gpus all --ipc=host --network host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v <checkout>:<checkout> -v "$RUN:$RUN" -w "$RUN" <runtime-image@digest> bash
```

Inside the container, record the installed framework version (`importlib.metadata.version` of
`tensorrt_llm`, `sglang` or `vllm`) and source revision (read as item 3 of
[resolve the target](../aisim-onboard/references/plan.md#resolve-the-target) says), the Torch and
CUDA versions, the versions of the kernel libraries the selected paths load, and which providers
actually loaded; never trust only the image tag. If the local environment lacks framework
packages, run framework-dependent smoke tests in the container instead of changing the host.

## 2. Add or validate the system spec

For a new or incomplete system: add `src/aisim_core/systems/<system>.yaml` and the system to
`SupportedSystems` in `src/aisim_core/sdk/common.py`. Populate memory bandwidth and capacity,
the tensor-core FLOPS of the architecture, power, `sm_version`, GPUs per node, inter-node,
intra-node and PCIe bandwidth, NCCL version and other memory. Prefer values from
`nvidia-smi`, node documentation or nearby system files; comment any estimate. Run
`pytest tests/unit/sdk/test_common.py -q`. A changed spec is also a publishing gate
(`check_published_systems` in
[`aisim-dev-publish-aisim-data`](../aisim-dev-publish-aisim-data/SKILL.md)).

## 3. Framework version and kernel preflight

1. Record the exact runtime package version and source revision inside the container.
2. Read `collector/<backend>/registry.py` version routes and the registered `collect_*.py`
   modules for this version, their `__compat__` pins, deviation notes, and the op's
   `collector/skips.py` entries.
3. Compare against the framework source at that exact version where there is API or kernel
   churn (attention and MLA backends, DeepGEMM, FlashInfer, MoE runners, GDN/Mamba, quantized
   GEMM, custom all-reduce).
4. For a new SM, check kernel architecture support before full collection: tiny smoke
   cases, import probes and framework source guards.
5. When the runtime cannot run a whole block (an op, dtype or model on this SM), add a
   `collector/skips.py` entry with its reason before full collection. Scattered failures
   still run and are recorded.
6. Try a special framework image for a model or kernel family before declaring an op
   unsupported; record its version and digest.

## 4. Audit reuse, then plan

Snapshot coverage by real queries at the current pins, without GPU time:

- Run the requested cells through `aisim predict --stack engine -c <config> --detail source`. It
  tags each op `silicon`, `empirical`, `estimated`, `sol` or `mixed`. `silicon` also covers donor
  rows and values interpolated or extrapolated from measured rows.
- Load `aisim_core.sdk.perf_database.get_database(...)` once with `shared_layer=False` (the primary
  channel alone) and once with the default. Fetch each needed table from both with
  `fetch_table_view(db, "<attribute>")` from `aisim_core.sdk.engine_table_view`, for example
  `"_gemm_data"` (`VIEW_KEY_LAYERS` there lists the attributes). A view holds the table's rows by
  key: a key that only the default view holds comes from a donor.
- The first fetch also fills `db.data_provenance`, which is empty until then. Per table, it lists
  the admitted channels and versions in priority order, not the one that served a query.

Record which channel and donor version serve each needed table and op key. A table file that
exists is not query coverage.

Read the [reuse audit](references/reuse-audit.md) before any GPU time: map how AISim resolves
each needed table today (donor channels), decide per row between reuse, bounded spot-checks,
fresh collection and an evidenced gap, and run numerical checks for changed arithmetic.
Record the decisions per GPU in one coverage table; H100 does not qualify H200.

Collect only what the question needs (`python/aisim/.claude/rules/collector/overview.md`,
"Collection cost"): a fix runs the affected ops and cases on one system per SM generation; a
full plan is for a new system or a family whose kernels changed at a pin bump; the other
families declare reuse. Recommended order: `gemm`, `moe`, attention and MLA, module-level ops,
then communication ops (multi-GPU, often a full node). For each op, track: collector file, table,
planned cases, smoke status, full status, rows, unique keys, duplicate-key status, consumer
check and unsupported notes.

`--plan-only` lists a plan without a GPU. It needs the plan selector the run will use:
`--model-cases-full` (base cases plus every model case file) or `--model-path <hf-id>` (one
model's plan). With `--sm <sm>`, `--plan-table DIR` writes one CSV row per case. A run with no
selector runs the backend registry directly, which is not the full plan
([upgrade guide](../../../docs/perf-model/collector/upgrade.md), step 4).

A model's own plan can lack keys the model queries. Before collecting from one, check that its
`--plan-table` CSV holds each key the cells query: for a GEMM, its N, K and dtype from the
model's per-rank op graph
([model code](../aisim-onboard-model-code/SKILL.md#per-rank-and-per-phase-graph-checks)).
Collect a key that only the full plan holds with an exact `--case-filter` on a
`--model-cases-full` run. Report a key that no plan holds to step 2,
[`aisim-onboard-op-collector-code`](../aisim-onboard-op-collector-code/SKILL.md), which owns
model cases.

A "collect only missing data" mode decides missingness by its own rule, often table presence,
and skips stale tables during a refresh. Read how it decides before enabling it.

## 5. Smoke, then collect

```bash
cd "$RUN/smoke" && python3 "$C" --backend <backend> --ops <op> --sm <sm> <plan> --smoke \
  --checkpoint-dir "$CKPT/<op>-smoke"
cd "$RUN/limit" && python3 "$C" --backend <backend> --ops <op> --sm <sm> <plan> \
  --shuffle --limit 100 --checkpoint-dir "$CKPT/<op>-limit"
cd "$RUN/sweep" && python3 "$C" --backend <backend> --ops <op> --sm <sm> <plan> \
  --checkpoint-dir "$CKPT/<op>" --resume
```

`<plan>` is the plan selector of [step 4](#4-audit-reuse-then-plan). `--smoke` samples four
random cases per op from the whole plan (`--shuffle --limit 4`): it shows that the collector runs
end to end in this image on this GPU, but it need not reach the planned keys, dtypes or boundary
shapes. The [smoke gate](references/reuse-audit.md#smoke-versus-spot-check) also needs them: run
them with exact `--case-filter` strings in `$RUN/cases`, with a checkpoint directory of their
own, before the sweep.

- To run exact cases, pass each case's full string as its own `--case-filter`, for example
  `--case-filter "['fp8_block', 64, 32, 4096]"`; take fragments from a smoke checkpoint and
  check the log's `--case-filter kept N/M` against the planned count. `--plan-only` ignores
  `--case-filter`, so only a run shows what a filter keeps.
- `collect.py` exits 0 when individual cases fail; it exits non-zero only when a whole module
  fails (`ModuleCollectionFailure`). Judge a run by its checkpoint's done and failed lists and
  its row counts, never by the exit code or the scheduler state.
- `--resume` skips passed **and** failed cases; add `--resume-retry-failed` to retry failures.
  Before resuming, confirm the runtime, collector and plan identities still match, and reconcile
  the checkpoint's done list with the rows actually written: either can hold cases the other
  lacks. Schedule only what is truly missing.
- `--shuffle --limit N` uses a fixed seed, but it is a sample, not an exact case set. It checks a
  release; it is not a reuse spot-check and does not limit how much communication data to collect.
- Record the GPU clocks and power limits every sweep ran with. Follow the cluster's clock-locking
  rule, and say when clocks were not controlled.
- To add rows to a table the dataset already publishes for this version (a refresh or a
  re-collection), copy that version directory's `*_perf.parquet` tables and `collection_meta.yaml`
  from the default systems root ([step 8](#8-verify-that-aisim-consumes-the-data)) into the
  sweep's working directory before the run. Finalization then merges the new rows into each
  table, keeping the newest row per identity key (every column but the measured metrics), and
  adds the run to the sidecar's collection history. The collector refuses to finalize there when
  the runtime identity (framework, version, image, digest, source commit) differs from the
  sidecar's, when the sidecar's `provenance` is `legacy`, or when a schema 1 sidecar holds a
  table entry with only a status or a row summary. It checks this only at finalization, after the
  sweep: check the copied sidecar and the run's pin before the run. Seed one working directory
  per version directory: a working directory holds one `collection_meta.yaml`. A schema change,
  such as power columns the published table lacks, overwrites the table instead, with a
  `schema mismatch` warning: check that the merged table keeps at least the published row count.
  A key whose `kernel_source` changed keeps its old row beside the new one; explain it in the
  duplicate-key scan.

For the full plan on several GPUs, use the checked-in launcher instead of a hand-written one:

```bash
python3 tools/perf_database/collect_campaign.py build-image --backend <backend> --op <op>
python3 tools/perf_database/collect_campaign.py run      --plan shards.yaml --root <ws>/collect --gpus 0,1,2,3
python3 tools/perf_database/collect_campaign.py status   --plan shards.yaml --root <ws>/collect
python3 tools/perf_database/collect_campaign.py finalize --plan shards.yaml --root <ws>/collect --gpus 0
```

`shards.yaml` declares `backend`, `sm` and `shards[{op, name, case_filter}]`; one shard is one
output and checkpoint namespace; rerun `run` after any interruption. Rules for every run:
`--resume` always and `--keep-csv` never for data you deliver (it skips finalization: no
parquet, no `collection_meta.yaml`); `--sm` explicit; never two concurrent runs in one working
directory (staging files are named per table); the image is the manifest pin for the op.

## 6. Fix collector errors

Inspect `collection_summary_<backend>.json`, `errors_*.json`, worker logs and the failing
task parameters. Keep a failure ledger per run: op, collector file, image and version, SM,
task parameters, error, classification and action. Follow
`python/aisim/.claude/rules/collector/failure_handling.md`; the default action for a recorded,
classified failure is no change.

- API, import or signature errors: map the op to its collector through the registry, find the
  real API in the framework source at the target version, and upgrade the collector in place
  with `__compat__` pinned to exactly that release (`layer_permissions.md`, "Version contract").
- A dtype or op the GPU cannot run at all, or a whole block the backend cannot run: a
  `collector/skips.py` entry with the reason as a comment. Never filter with `get_sm_version()`.
- A shape or dimension boundary one framework rejects: no change; the cases fail and are
  recorded. Count failures per consumer key and name the unavailable keys.
- A worker guard only when a case would mismeasure, hang or kill the worker, or waste
  significant time, and the check needs the running kernel; it raises `FIXME(kernel-limit):`.
- A valid production-like case that crashes in the framework kernel: serving-parity audit
  first, then an upstream bug report with image, version, SM, minimal repro and traceback.
- Never reduce benchmark repetitions or dimensions to pass, and never add side-by-side
  version fork modules.
- Moving a collector's `__compat__` pin is not enough on its own. Check constructors, metadata,
  selector behavior, tensor and state lifetime, layouts, output buffers and the timed interval
  against the new release, and keep a focused regression test for each changed contract.

After a fix: `pytest tests/unit/collector -q`, then the smoke, then the resumed run.
[Failure patterns](references/failure-patterns.md) lists starting hypotheses per framework.

## 7. Quality gates: judge content, not status

A green job only means the wrapper exited zero. An op whose case population raised can leave a
green job with zero rows, and a container that died mid-run can leave a packaged partial
result. Always verify by content:

1. Count rows per expected op family; an op with zero rows and no `collector/skips.py`
   entry is a failure regardless of status. Any `ModuleCollectionFailure` means that op
   collected nothing.
2. Compare collected against planned counts (`--plan-only --sm <sm>` with the run's plan
   selector); a large shortfall means the run died early.
3. Accept a table only when it is finalized as parquet in the run's working directory, non-empty
   with the expected schema, with the expected framework, version and device, finite plausible
   latencies (zero only where the table derives a clamped difference, such as
   `computescale_perf.parquet`), plausible power, no unexplained duplicate keys, coverage
   comparable to the nearest system, and every missing case explained by a skip entry or a
   recorded failure. Copy each accepted table and its `collection_meta.yaml` to
   `<staging data root>/<system>/<family>/<backend>/<version>/`, outside the checkout (the family
   from `collector/op_backend_catalog.yaml`).
4. Never disable a strict-provenance policy, invent an `approved_by` identity, or mark new
   measurements as legacy to get a table through metadata checks; fix the metadata or keep the
   table out. Combine several jobs' outputs, or add rows to an existing table, only through the
   supported finalize or merge path ([step 5](#5-smoke-then-collect)), which keeps existing rows,
   per-event provenance and sidecars; never replace a table with a partial one.
5. Op rows come only from the collector. Never write a value measured from a serving trace
   into an op table: keep it as a model constant with its source, or add a collector for it.
6. Compare against the previous release and a sibling system:
   `python3 collector/opharness/components/run_diff.py tables <staging data root> --base <composed root>/data [--sibling <system>]`,
   and `run_diff.py failures <result dirs> --base <previous run>` for the failure set.

[Failure patterns](references/failure-patterns.md) has a latency and schema check script.

## 8. Verify that AISim consumes the data

Compose a local systems root with the new tables: `python scripts/ci/compose_systems_root.py`
prints the path of the default root; copy it, put the staged tables under
`data/<system>/<family>/<backend>/<version>/` (with any declared-reuse `reuse.yaml`), and point
`AICONFIGURATOR_SYSTEMS_PATH` at the copy
([default operation data](../../../docs/reference/cli.md#default-operation-data)). A complete
local dataset-layout tree can instead be read through `AISIM_OP_LATENCY_LOCAL`. A staged table
replaces the published table of the same name. Never stage a table that holds only the new rows
in place of a published one: donors or interpolation would then price the keys it lacks, still
tagged `silicon`. Collect such rows in a seeded working directory instead
([step 5](#5-smoke-then-collect)). Then:

- `pytest tests/unit/sdk/test_common.py tests/unit/sdk/database tests/unit/collector -q`.
- Load the database with
  `aisim_core.sdk.perf_database.get_database("<system>", "<backend>", "<version>", systems_paths=<root>)`,
  once with `shared_layer=False` (primary only) and once with the default shared layer, and
  compare their table views for the originally missing keys, as in
  [step 4](#4-audit-reuse-then-plan): a key that only the default view holds still comes from a
  donor.
- Run `aisim predict --stack engine -c <config>` for representative models on this system and
  backend (examples under `examples/cli/`). A `PerfDataNotAvailableError` or a query served only
  by an unqualified fallback means coverage is not closed; collect the missing op or report the
  path as unsupported.
- A new table can change which donor serves other requested versions or backends. Rerun their
  affected queries and tests and inspect the new provenance before handing off.

`aisim onboard validate-collection` assesses an FPM collection only; it does not check op tables.
Op tables pass the quality gates of step 7 and the consumer checks of this step.

## 9. Hand off

- **Data:** run the [`aisim-dev-publish-aisim-data`](../aisim-dev-publish-aisim-data/SKILL.md)
  gates and stage the op-latency candidate (with declared reuse) for the destination the user
  chose. Upload only with explicit authorization.
- **GPU time:** record every job with `record_gpu_time.py`
  ([GPU time](../aisim-onboard/references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record)).
- **Code:** reviewable commits under the
  [PR rules](../aisim-onboard-model-code/SKILL.md#pr-rules-for-aisim-code-changes) of
  `aisim-onboard-model-code`. Before marking a PR ready, run
  `python -m pytest -c pytest.ini tests/unit tests/golden -q` and `ruff check` plus
  `ruff format --check` on changed files.
- **Resume:** for every unfinished or partial run, hand off the exact resume command, its
  checkpoint, output and log roots, and the runtime, collector and plan identities it must match.
- **Report:** separate collected data, accepted reuse (with its proof and original provenance),
  collector fixes, `collector/skips.py` entries added, changed or deleted, failure counts per
  consumer key with the unavailable keys, the comparison with the previous run, whether measured
  values changed (before/after on one system per SM generation when they did), validation
  commands and results, candidate path and hashes, job IDs and GPU time, and remaining gaps.
  Data coverage does not establish step or end-to-end accuracy; that is
  [`aisim-onboard-validate`](../aisim-onboard-validate/SKILL.md).

## Stop and escalate

Escalate instead of looping when the framework kernel crashes consistently on valid
production-like configurations, the image cannot run on the node, the GPU platform or driver
is unstable, system spec values are unknown and material, data quality is suspect and
unexplained, or AISim needs SDK or model changes beyond collector and data bring-up (a data
contract change needs explicit human approval: `layer_permissions.md`, "Module boundary").
