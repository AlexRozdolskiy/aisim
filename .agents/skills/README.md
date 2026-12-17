<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim agent skills

These agent skills onboard a model into AISim, check how well AISim predicts it, explain
prediction gaps, and change AISim itself. Each skill is one folder with a `SKILL.md`, an
`agents/openai.yaml` and, where needed, `references/` and `scripts/`. `.claude/skills/<name>`
links to the same folder.

## Two paths

| | Onboard a model | Agentic campaign |
| --- | --- | --- |
| For | Most users: one person or agent, little compute (none, one GPU or a node) | An owner who sponsors many agent sessions and abundant GPUs, within approved budgets |
| Goal | Get a model simulating, then validate it cheaply | The same, and improve AISim itself: features, data, fixes |
| Checkpoints | The user's go-ahead for GPU jobs, fixes, uploads and pull requests | Owner approvals at fixed stages, with typed campaign records |
| Start with | [`aisim-onboard`](aisim-onboard/SKILL.md) | [`aisim-agentic-campaign-onboard`](aisim-agentic-campaign-onboard/SKILL.md) |
| When a prediction misses | [`aisim-gaps-no-gpu`](aisim-gaps-no-gpu/SKILL.md), then [`aisim-gaps-with-gpu`](aisim-gaps-with-gpu/SKILL.md) | [`aisim-agentic-campaign-gaps`](aisim-agentic-campaign-gaps/SKILL.md) (stage S6) |

Contributors who change AISim itself use the [`aisim-dev-*` skills](#contributor-skills).

## Names

Skill loaders read one folder level, so the hierarchy is in the names: `aisim-onboard` and its
`aisim-onboard-<step>` skills, `aisim-gaps-<scope>`, their campaign forms
`aisim-agentic-campaign-<part>`, and the contributor skills `aisim-dev-<topic>`. A `-code` step
changes AISim code; a `-collect` step measures on the target hardware. Each rule has one home
skill; the others link to it. The end-user skills in [`skills/`](../../skills/) are published to a
skills catalog and maintained separately.

## Onboarding flow

[`aisim-onboard`](aisim-onboard/SKILL.md) plans first (step 0, no GPU), then runs only the steps
the plan needs, on the op route or the FPM route. Its [steps table](aisim-onboard/SKILL.md#steps)
says what each step needs and produces, and what AISim uses if you skip it. Its
[rules](aisim-onboard/SKILL.md#rules-for-every-step) apply to every step.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TD
    head["aisim-onboard<br/>step 0: plan and choose the route, no GPU"]
    modelCode["aisim-onboard-model-code<br/>step 1: model support, CPU only"]
    collectorCode["aisim-onboard-op-collector-code<br/>step 2: a collector for a new op or shape"]
    dataCollect["aisim-onboard-op-data-collect<br/>step 3: reuse published op data first,<br/>collect only what is missing"]
    fpmRoute["a whole-forward FPM profile (aisim onboard CLI),<br/>or a GBDT trained on the CPU<br/>from published native step captures"]
    cpuOverhead["aisim-onboard-cpu-overhead-collect<br/>step 4, optional<br/>if skipped: no host CPU time priced"]
    subgraph staticPath["static workloads, such as InferenceX"]
        validateStatic["aisim-onboard-validate<br/>step 5, optional: score the points<br/>if skipped: not validated"]
        gapsStatic["aisim-gaps-no-gpu<br/>explain the miss, no GPU:<br/>static-workloads.md"]
    end
    subgraph agenticPath["agentic workloads, such as AgentX"]
        validateAgentic["aisim-onboard-validate<br/>step 5, optional: reuse AgentX points<br/>or collect them (AgentX collection guide),<br/>then score<br/>if skipped: not validated"]
        gapsAgentic["aisim-gaps-no-gpu<br/>explain the miss, no GPU:<br/>agentic-replay.md"]
    end
    gapsWithGpu["aisim-gaps-with-gpu<br/>measure on GPUs, fix as experiments,<br/>for either workload"]

    head -->|"op route"| modelCode
    head -->|"FPM route"| fpmRoute
    modelCode -->|"new op or shape"| collectorCode
    modelCode -->|"no new op or shape"| dataCollect
    collectorCode --> dataCollect
    dataCollect --> cpuOverhead
    fpmRoute --> cpuOverhead
    cpuOverhead --> staticPath
    cpuOverhead --> agenticPath
    validateStatic -->|"miss"| gapsStatic
    validateAgentic -->|"miss"| gapsAgentic
    gapsStatic -->|"needs a measurement or a fix"| gapsWithGpu
    gapsAgentic -->|"needs a measurement or a fix"| gapsWithGpu

    classDef optional stroke-dasharray: 5 5
    class cpuOverhead,validateStatic,validateAgentic optional
```

## Static and agentic workloads

Validation and gap analysis follow the workload the truth ran, on either of the
[two paths](#two-paths). A static workload is a fixed request set at fixed concurrency points. An
agentic workload is a set of closed-loop, multi-turn agent sessions. "Agentic" here names the
workload, not the agentic campaign.

| | Static, such as InferenceX | Agentic, such as AgentX |
| --- | --- | --- |
| Validate with [`aisim-onboard-validate`](aisim-onboard-validate/SKILL.md) | [Reuse](aisim-onboard-validate/references/scoring.md#reuse-existing-end-to-end-measurements) published points or [collect a few](aisim-onboard-validate/references/scoring.md#collect-a-few-points), then [score](aisim-onboard-validate/references/scoring.md#score) them | [Reuse](aisim-onboard-validate/references/scoring.md#reuse-existing-end-to-end-measurements) published AgentX points or collect them with the [AgentX collection guide](aisim-onboard-validate/references/agentx-collect.md), then [score](aisim-onboard-validate/references/scoring.md#score) them |
| Explain a miss with [`aisim-gaps-no-gpu`](aisim-gaps-no-gpu/SKILL.md) | [Static workloads](aisim-gaps-no-gpu/references/static-workloads.md) | [Agentic workloads](aisim-gaps-no-gpu/references/agentic-replay.md) |
| Measure and fix with [`aisim-gaps-with-gpu`](aisim-gaps-with-gpu/SKILL.md) | The [settling measurements](aisim-gaps-with-gpu/SKILL.md#run-the-settling-measurements) and [experiments](aisim-gaps-with-gpu/references/experiments.md) | The same, and [new AgentX runs](aisim-gaps-with-gpu/SKILL.md#run-a-new-agentx-measurement) |

## Supersets

Each outer skill runs the inner one and adds only its own rules. The campaign's
[stage pipeline](aisim-agentic-campaign-onboard/SKILL.md#stage-pipeline) names the step skill
each stage uses.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart LR
    subgraph campaignOnboard["aisim-agentic-campaign-onboard"]
        campaignOnboardAdds["adds stages S0-S8 and S3f,<br/>owner approvals, campaign records"]
        subgraph stepsBox["aisim-onboard"]
            stepList["plan: S0<br/>GPU jobs: S1<br/>model-code: S2<br/>op-collector-code: S2<br/>op-data-collect: S3<br/>FPM route: S3f<br/>validate: S4, S5, S7<br/>cpu-overhead-collect: S5"]
        end
    end
    subgraph campaignGaps["aisim-agentic-campaign-gaps"]
        campaignGapsAdds["adds stage S6: the M1-M8 loop,<br/>attempt budgets, owner decisions"]
        subgraph withGpuBox["aisim-gaps-with-gpu"]
            withGpuAdds["adds GPU rungs<br/>and experiments"]
            subgraph noGpuBox["aisim-gaps-no-gpu"]
                noGpuCore["analysis only, cause catalog,<br/>static and agentic workloads"]
            end
        end
    end
    campaignOnboardAdds -->|"dispatches S6"| campaignGapsAdds
```

At close (S8), a campaign publishes its data and records through
[`aisim-dev-publish-aisim-data`](aisim-dev-publish-aisim-data/SKILL.md) once the owner approves,
and its supported or confirmed causes extend the
[cause catalog](aisim-gaps-no-gpu/references/gap-causes.md).

## Defaults first

AISim aims to pre-collect an out-of-box default for each measured input, so it can predict with
no compute: less accurate, but usable. For each input, a step skill measures the real value on your
hardware for the best fidelity, and says what AISim uses if you skip it.

| Input | Default today | Measured on your hardware by |
| --- | --- | --- |
| Op latency | Published op-latency tables at the dataset revision this release pins ([default operation data](../../docs/reference/cli.md#default-operation-data)), plus [donor tables](aisim-onboard-op-data-collect/references/reuse-audit.md#donor-channels-how-aisim-resolves-a-table-today) (declared reuse, earlier versions, kernel-matched fill from another framework). Outside that coverage, a query fails or falls back, labelled. | [`aisim-onboard-op-data-collect`](aisim-onboard-op-data-collect/SKILL.md); a new op first needs [`aisim-onboard-op-collector-code`](aisim-onboard-op-collector-code/SKILL.md) |
| Host CPU overhead | AISim ships no CPU-overhead default yet. Without collected data, replay prices no host CPU time before the engine, and predicted TTFT reads low by about the per-request host cost, which grows with prompt length ([if you skip it](aisim-onboard-cpu-overhead-collect/SKILL.md#if-you-skip-this-step)). | [`aisim-onboard-cpu-overhead-collect`](aisim-onboard-cpu-overhead-collect/SKILL.md) |
| FPM profile | A published profile (`aisim perf-model fetch --list`), if one matches the deployment exactly and you fetch it. A GBDT you train on the CPU from published native step captures of the exact deployment, if they exist. Otherwise there is no FPM model, and the op route applies. | The FPM route of [`aisim-onboard`](aisim-onboard/SKILL.md#choose-the-route) (`aisim onboard`) |
| E2E truth, for validation only | None needed to predict. Validation reuses public results (InferenceX, AgentX) first; without truth, predictions are reported as not validated. | [`aisim-onboard-validate`](aisim-onboard-validate/SKILL.md) |

## All skills

### Onboard a model

| Skill | Use it to |
| --- | --- |
| [`aisim-onboard`](aisim-onboard/SKILL.md) | Plan and run an onboarding: resolve the target, find what exists, choose the route, estimate GPU-hours. Holds the GPU job contract and GPU-time recording |
| [`aisim-onboard-model-code`](aisim-onboard-model-code/SKILL.md) | Step 1, CPU only: add model support (config parsing, op graph, memory, speculative decoding, tests) |
| [`aisim-onboard-op-collector-code`](aisim-onboard-op-collector-code/SKILL.md) | Step 2, only for a new op or shape: write its collector code and cases |
| [`aisim-onboard-op-data-collect`](aisim-onboard-op-data-collect/SKILL.md) | Step 3: reuse published op data, collect only what is missing, check its quality |
| [`aisim-onboard-cpu-overhead-collect`](aisim-onboard-cpu-overhead-collect/SKILL.md) | Step 4, optional: measure the serving host's CPU time per request before the engine |
| [`aisim-onboard-validate`](aisim-onboard-validate/SKILL.md) | Step 5, optional: score predictions against existing results or a few runs, and write eval records |

### Explain gaps

| Skill | Use it to |
| --- | --- |
| [`aisim-gaps-no-gpu`](aisim-gaps-no-gpu/SKILL.md) | Explain a prediction gap by analysis only, with no GPU time, on a static or an agentic workload. Holds the cause catalog |
| [`aisim-gaps-with-gpu`](aisim-gaps-with-gpu/SKILL.md) | Superset of `aisim-gaps-no-gpu`: run the settling measurements on GPUs, new AgentX runs included, and land fixes as pre-registered, reviewed experiments |

### Agentic campaign

| Skill | Use it to |
| --- | --- |
| [`aisim-agentic-campaign-onboard`](aisim-agentic-campaign-onboard/SKILL.md) | Superset of `aisim-onboard`: run stages S0-S8 and S3f with owner approvals, campaign records and sessions |
| [`aisim-agentic-campaign-gaps`](aisim-agentic-campaign-gaps/SKILL.md) | Superset of `aisim-gaps-with-gpu`: run stage S6, the M1-M8 loop, with attempt budgets, reviews and owner decisions |

### Contributor skills

| Skill | Use it to |
| --- | --- |
| [`aisim-dev-improve-model`](aisim-dev-improve-model/SKILL.md) | Turn a measured gap in an existing prediction into a tested correction, compare matched cases and preserve a regression fixture |
| [`aisim-dev-host-performance`](aisim-dev-host-performance/SKILL.md) | Keep the simulator itself fast (FPE prediction and replay execution); not the serving host's CPU overhead |
| [`aisim-dev-replay-parity`](aisim-dev-replay-parity/SKILL.md) | Check engine-only replay changes for byte parity and golden points against a pinned baseline |
| [`aisim-dev-publish-aisim-data`](aisim-dev-publish-aisim-data/SKILL.md) | Validate and stage already-collected data (op-latency tables, FPM profiles, E2E truth, host-cost coefficients) and eval records as an aisim-data candidate. Never collects; never uploads without authorization |
