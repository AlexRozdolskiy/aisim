---
name: aisim-onboard
description: Plans and runs the onboarding of a model into AISim on a target GPU and framework with little compute - resolves the target from source metadata, finds the data, code support and measured results that already exist, chooses the op route (model code, op collector code, op data) or the FPM route (aisim onboard), adds the optional host CPU overhead and validation steps on either route, estimates GPU-hours per step, and holds the GPU job contract and GPU-time recording that every step uses. Use when asked to get a new model, GPU or framework version simulating in AISim, to plan what to reuse or collect, or to choose the next onboarding step. Multi-session campaigns with abundant GPUs and owner checkpoints use aisim-agentic-campaign-onboard; a prediction that misses measured results goes to aisim-gaps-no-gpu.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, onboarding, planning, reuse, gpu-time]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim onboard

Gets a model simulating in AISim on a target GPU and framework, then checks it cheaply. This skill
is the workflow head: it plans (step 0), runs the step skills in order, and holds the rules every
step follows. Each step skill holds how its own step is done.

| Situation | Skill |
| --- | --- |
| One user or agent and little compute (none, one GPU, a node); goal: a model that simulates, checked cheaply | this skill |
| Many sessions, abundant GPUs and owner checkpoints; the work may also improve AISim (features, data, fixes) | [`aisim-agentic-campaign-onboard`](../aisim-agentic-campaign-onboard/SKILL.md) |
| A prediction misses measured results | [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md), then [`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md) |

Loading this skill authorizes nothing. Planning and work on this machine's CPU need no go-ahead. A
job that holds a GPU allocation is a GPU job even when it measures only the CPU: it needs the
go-ahead, and its GPU time is recorded. The user's go-ahead on the plan covers the GPU jobs it
lists, within each step's estimate, including routine retries. More GPU time, uploads, dataset
commits and pull requests each need their own; maintainers merge.

## What you need

| Input | Notes |
| --- | --- |
| Model | A Hugging Face model ID, or a local `config.json` or checkpoint path |
| GPU | The target GPU system, by its AISim name (`python/aisim/src/aisim_core/systems/<system>.yaml`) |
| Framework | vLLM, SGLang or TensorRT-LLM, and its exact version |
| Compute | None, one GPU, or a node or more, and how GPU jobs run ([collection route](references/gpu-jobs.md#collection-route)) |
| Optional | The serving configuration you run, existing measurements (E2E results, step captures), accuracy thresholds |

Derive everything else from source metadata before asking: the model's config and card, the
framework's published serving recipes, and this checkout
([resolve the target](references/plan.md#resolve-the-target)). Ask only for what none of them give.

The steps need an AISim source checkout: the skills, their scripts and the collectors live there.
Run the scripts from its root with an interpreter that imports this checkout's `aisim_core` (for
example `python/aisim/.venv/bin/python`). Steps that run tests also need the dev extra in that
environment: `uv sync --project python/aisim --extra dev`
([development guide](../../../DEVELOPMENT.md#2-install-development-dependencies)). A sync
removes every extra it does not name: on a cell that trains a GBDT, add `--extra learned`
([training environment](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#before-you-start)).

## Step 0: plan

Planning uses no GPU. The full procedure is in [plan](references/plan.md).

1. Resolve the target from source metadata and freeze the cells.
2. Ask the [collection-route questions](references/gpu-jobs.md#collection-route) once. With no
   route, the plan has no GPU steps.
3. Find what exists: the coverage catalog (`scripts/plan_catalog.py`), published data
   (`aisim data fetch --dry-run`, `aisim perf-model fetch --list`), measured results, and what this
   checkout already builds.
4. Choose the route per cell ([below](#choose-the-route)) and the steps it needs.
5. Estimate GPU-hours per step and compare them with the compute the user has.
6. Write the plan. Stop for the user's go-ahead before the first GPU job.

## Choose the route

| | Op route: steps 1-3 | FPM route: `aisim onboard` |
| --- | --- | --- |
| Measures | Kernel time per op; AISim composes the forward pass | Whole forward passes of one deployment |
| Model code | AISim must build the model (step 1) | Not needed for direct interpolation |
| Compute | None when published op data covers the model; otherwise one GPU for most op families | None when a published profile matches the deployment exactly, or when published native step captures of it exist (GBDT training runs on the CPU); otherwise the deployment's GPUs, through a Kubernetes or Slurm executor |
| Covers | The parallelism and shapes the op tables cover | Only the measured configuration and its query shapes |
| Frameworks | Those with a collector registry (`python/aisim/collector/<framework>/registry.py`) | What `aisim onboard init --help` lists for self-benchmarking, SGLang through the collector entry point, and the guide's other [profiling route](../../../docs/perf-model/fpm-self-service/README.md#choose-a-profiling-route) |

Pick the FPM route in these cases and the op route in every other case; record why, per cell.

- A published profile matches the deployment exactly.
- Published native step captures of the exact deployment exist, and the user agrees to train a
  GBDT from them on the CPU. `aisim data fetch --dry-run --category fpm --hardware <system>
  --model <hf-id>` lists their files under `native-step/`. Review their identity and provenance,
  then start at step 2 of the
  [collection and GBDT chapter](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#2-check-and-prepare-the-data).
- `aisim onboard` supports the framework and worker role, and the user can run the deployment's
  GPUs. Read `aisim onboard init --help` and `aisim onboard collect-fpm --help` in this checkout;
  never assume a framework, worker role or executor they do not list.
- The deployment is SGLang at a release and in a cell that
  [SGLang cells](../../../python/aisim/collector/README.md#sglang-cells) admits, and the user can
  run its GPUs. `aisim onboard` does not take SGLang: run the collector entry point
  (`python -m collector.fpm_forward --backend sglang`) as
  [Example E](../../../docs/perf-model/fpm-self-service/examples.md#example-e-collect-an-sglang-profile-with-the-collector)
  maps it onto the six stages, and record the guided steps it lacks (repeatability validation,
  runtime probe, memory finalization, guided Replay and serving validation) as not available.
  A passing `--plan-only` does not show that a cell can run: the cell builder can still refuse
  a flag of the rendered command, and the launcher refuses a serving setting it
  does not admit (`_RESOLVED_CHECKS` in
  `python/aisim/collector/fpm_forward/runtime/sglbench_launcher.py`) during pod startup, after
  SGLang resolves its arguments and before engine construction or model load. The tokenizer
  range check happens after engine construction.
  Before asking for the go-ahead, compare the deployment's serving flags with those refusals and
  record each the cell would hit. For a generated grid, run `--smoke` before the full collection.
  A user-supplied `--fpm-benchmark-points-file` has no smoke subset and cannot be combined with
  `--smoke`, including when resuming a frozen plan. Keep the file and record smoke as unavailable;
  removing it would exercise a different grid.
- The user runs the deployment themselves with native capture on its Dynamo workers, and agrees
  to train a GBDT from their own workload's captures on the CPU: start at step 1 of the
  [collection and GBDT chapter](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#1-collect).
  `aisim onboard` neither reads native captures nor trains a GBDT.

Before you pick `aisim onboard` for a cell, check the guide's
[environment](../../../docs/perf-model/fpm-self-service/implementation.md#prepare-the-environment)
and
[executor](../../../docs/perf-model/fpm-self-service/implementation.md#choose-the-collection-executor)
prerequisites against the user's environment, and record each item:

- a runtime image pinned for the host's CPU architecture, at a framework release the collector
  has audited: for vLLM, a Dynamo image with `dynamo.vllm.instrumented_scheduler`, at a release
  that
  [finalize runtime memory](../../../docs/perf-model/fpm-self-service/implementation.md#finalize-runtime-memory)
  accepts (the lists are in `python/aisim/collector/fpm_forward/runtime/fpm_memory_observer.py`);
- the checkpoint at its pinned revision, on storage the allocation mounts;
- an install of this checkout that runs on the allocation host.

A missing item blocks the cell's FPM route: record what is missing and what would unblock it.

For the FPM route, follow
[`AGENTS.md`, "FPM model onboarding"](../../../AGENTS.md#fpm-model-onboarding) and all six stages
of the
[FPM self-service guide](../../../docs/perf-model/fpm-self-service/implementation.md#onboard-with-an-agent).
Record the GPU time of its jobs as [GPU jobs](references/gpu-jobs.md) says. Its stage 6 results are
validation: score and record them as in step 5. Stages 5 and 6 read a
[validation policy](../../../docs/perf-model/fpm-self-service/implementation.md#validate-collection-and-serving-accuracy)
whose omitted fields take the guide's default pass lines and repeat counts. Write the policy from
the user's thresholds and the approved GPU estimate, or report the result as measured against the
guide's default policy, named as such, not as meeting a user threshold.

## Steps

The op route runs steps 1 to 3 in order, and the FPM route runs `aisim onboard`. Either route then
runs the optional steps 4 and 5. Skip a step only for a reason the plan records.

| Step | Skill | Produces | Needs | If you skip it | Run it when |
| --- | --- | --- | --- | --- | --- |
| 1 | [`aisim-onboard-model-code`](../aisim-onboard-model-code/SKILL.md) | AISim builds and prices the model: config parsing, op graph, memory, speculative decoding wiring, tests | CPU | The family AISim's architecture mapping selects at this commit, which may build the checkpoint wrong; an unmapped architecture has no model and does not predict on this route (under `estimation_mode: auto` it can report `ok, not ready` and price nothing) | AISim does not build the model yet, or builds it wrong |
| 2 | [`aisim-onboard-op-collector-code`](../aisim-onboard-op-collector-code/SKILL.md) | A collector, or new collector cases, for each new op or shape | CPU; a GPU of the target type for the runtime smoke | The new op or shape has no measured rows: its queries fail, or fall back to an estimate labelled as such | Step 1 found an op no collector measures, or shapes no case file plans |
| 3 | [`aisim-onboard-op-data-collect`](../aisim-onboard-op-data-collect/SKILL.md) | Op tables for the target GPU, framework and version, as a local candidate | One GPU for most op families; several GPUs (often a node) for communication ops | The published op tables at the dataset revision this release pins ([default op data](../../../docs/reference/cli.md#default-operation-data)), plus the resolver's donor channels (declared reuse, earlier versions, kernel-matched cross-backend fill); a query outside that coverage fails or falls back, labelled | The plan finds needed op data missing or stale, and a GPU of the target type is available |
| 4, optional | [`aisim-onboard-cpu-overhead-collect`](../aisim-onboard-cpu-overhead-collect/SKILL.md) | Host CPU time per request before the engine: `engine.tokenization` and `engine.extra_cpu_overhead` | A node of the target system, for its host CPU; the deployment's GPUs for one-lane serving runs | No default yet. Replay prices only what the config sets in `engine.tokenization` and `engine.extra_cpu_overhead`, plus, for a caller that opts in with the endpoint and host CPU (`aisim predict` cannot), a measurement that [no default from a neighbour](../aisim-onboard-cpu-overhead-collect/SKILL.md#rules-for-every-part) allows ([measured CPU overhead](../../../docs/replay/engine/README.md#measured-cpu-overhead)). Without either, predicted TTFT reads low, most on long prompts | TTFT matters and no published measurement matches the deployment |
| 5, optional | [`aisim-onboard-validate`](../aisim-onboard-validate/SKILL.md) | Predictions scored against measured E2E results, and step records when captures exist, as eval records | CPU with existing results; the deployment's GPUs for new runs | No accuracy evidence: report the predictions as not validated | Before relying on the predictions; cheapest with existing results |
| FPM | `aisim onboard` ([above](#choose-the-route)) | An accepted FPM profile per configuration, finalized for simulation, or a GBDT trained from native step captures | See the route table | A published profile when one matches the deployment exactly (`aisim perf-model fetch --list`); otherwise there is no FPM model | The route table picks it |

Each step skill states its own inputs, procedure and hand-off. Code changes in steps 1 and 2 follow
the [pull request rules](../aisim-onboard-model-code/SKILL.md#pr-rules-for-aisim-code-changes) of
step 1.

## Rules for every step

- **Follow the
  [benchmark guidelines](../../../docs/perf-model/collector/README.md#benchmark-guidelines)** for
  every measurement. Never invent a measurement fact: an unknown GPU type, setting, cache state,
  GPU time or threshold stays null.
- **Keep claims separate:** implementation (steps 1-2), feature coverage (the feature status of
  step 1), data coverage (step 3 or the FPM profile), host CPU overhead (step 4), and step and E2E
  accuracy (step 5). Requested and observed settings, collection quality, resolved memory, replay
  coverage and measured accuracy are separate claims. Data that built or calibrated a model is not
  validation evidence. A smoke run is not qualification. Label every number with its statistic
  (for example mean or worst step), its held-out set when it is a score, the cell, the AISim
  commit and the data pins. A number from an unfinished run or an unchecked record is interim: say
  so, and never relay it as final.
- **Reuse before collecting.** Check published data, earlier records and existing measured results
  first. Collect only what is missing or stale, at the smallest layer that answers the question.
- **Full SHAs from command output.** Copy every commit, revision and digest from the output of the
  command that printed it, in the same turn. Never retype one or extend a short prefix.
- **Read the run's provenance, not metadata.** Before spending GPU time on a claim about a runtime,
  read what the run itself recorded: image digest, framework version and source SHA, effective
  settings and environment flags. A tag, label or metadata field does not show what ran.
- **Never replace the requested model, precision or hardware.** When something cannot run, report
  it and ask. Do not substitute a nearby checkpoint, dtype, GPU or framework version.
- **No default values.** Pass lines, budgets and check values come from the user or the plan they
  approved; never take one from memory, a skill or a tool's default. Without a pass line, report
  "measured, no threshold".
- **Run the check instead of reasoning about its answer.** Use the scripts in this skill. For
  `aisim_core.data`, cite the names the [library reference](references/library.md) lists; grep any
  other name in this checkout before relying on it.
- **Record every GPU job's time from the scheduler's record**, including failed, cancelled and
  retried jobs ([GPU time](references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record)).
  Never type GPU time by hand.
- **Raw files become findings, then are deleted.** Process logs, traces, profiler dumps and scratch
  output as soon as their question is settled: into a record, or into a finding kept with the run
  (one line, labelled numbers, the command, the source file's sha256). Then delete the raw file.
  Keep a raw file while a pending step still reads it: collector checkpoints and failure lists
  until their run is done, the FPM route's collection and validation directories (the guide's
  resume and reassessment read them), and a validation run's server and client logs and launch
  command until its result is settled or its gap analysis ends. Keep measurement outputs (op
  tables, profiles, client results, truth rows) and records. Never delete a log that the
  collection route keeps (for example the scheduler logs of failed jobs) or that a job record
  points to; delete only your own copies and scratch output. Run logs and results never go in
  `docs/`.
- **Publish nothing without authorization.** Uploads, dataset commits, pull requests and dashboards
  each need the user's go-ahead. Data and records leave as a candidate through
  [`aisim-dev-publish-aisim-data`](../aisim-dev-publish-aisim-data/SKILL.md).
- **E2E predictions come from AISim engine replay only** (`aisim predict --stack engine`), never
  from `cli_estimate` or a wrapper around it. When replay cannot run a cell, report that; do not
  fall back. [`aisim-onboard-validate`](../aisim-onboard-validate/SKILL.md) has the details.
- **Call the project `aisim` or `AISim`** in all new text: code, docs, commit messages, PR text,
  names, records and reports. Keep the old name `aisimulate` only inside an existing identifier
  that still uses it, such as a schema id or an environment variable.

## GPU jobs

Every step that runs a GPU job uses [GPU jobs](references/gpu-jobs.md): the collection-route
questions (asked once, in step 0), the job contract the route must meet, monitoring to a terminal
state, and GPU-time recording with `scripts/record_gpu_time.py`. On the FPM route,
`aisim onboard probe-runtime`, `collect-fpm` and `validate-collection` launch GPU work with
`--execute`, and stage 6 needs a serving deployment the user launches. Record the GPU time of every
one of these as [GPU time](references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record)
says, including when the helper cannot read the executor's workloads.

## Resume

Read the saved plan and each step's hand-off: resume commands, checkpoints and job IDs. For the FPM
route, run `aisim onboard resume --checkpoint PATH` first. Saved stages and commands are context,
not proof of completion: check the artifacts before you continue.

## Done and hand-off

A cell is done when:

1. Its route is recorded with the reason, and each step is done, reused (source and full
   revision), skipped (with the default AISim then uses) or blocked (with the reason and what would
   unblock it).
2. A prediction for the cell runs through engine replay and names its AISim commit and the data it
   read (`aisim predict --stack engine -c <config> --detail source` shows the operation sources).
3. Validation, if it ran, reports its result against the user's threshold or as "measured, no
   threshold". Otherwise the cell is reported as not validated.
4. Every GPU job's time is recorded with its authority (`measured`, `declared` or unknown).

Report per cell: the route, each step's status, full pins (AISim commit, dataset revisions, image
digest, framework version), the validation result, GPU-hours per step with their authority, open
items with resume commands, and the next action.

| Situation | Next |
| --- | --- |
| A validated prediction misses the user's threshold, or the user asks why it differs | [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md) (analysis, no GPU), then [`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md) for each settling measurement or fix, CPU-only fixes included, as the [hand-off](../aisim-gaps-no-gpu/SKILL.md#hand-off) of `aisim-gaps-no-gpu` says |
| Data or records to share | [`aisim-dev-publish-aisim-data`](../aisim-dev-publish-aisim-data/SKILL.md) |
| The work needs many sessions, more GPUs and owner checkpoints | [`aisim-agentic-campaign-onboard`](../aisim-agentic-campaign-onboard/SKILL.md) |

## Read next

- [Plan](references/plan.md): step 0 in full.
- [GPU jobs](references/gpu-jobs.md): collection route, job contract, monitoring and GPU time.
- [Library](references/library.md): the data-library functions the steps call.
- [`AGENTS.md`](../../../AGENTS.md) and [`REVIEW.md`](../../../REVIEW.md): repository rules for any
  code change.
- [Quickstart](../../../docs/getting-started/quickstart.md): run a prediction.
