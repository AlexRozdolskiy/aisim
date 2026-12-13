---
name: aisim-agentic-campaign-gaps
description: Runs stage S6 (gap closure) of an agentic AISim campaign as the superset of aisim-gaps-with-gpu for many sessions and owner checkpoints - per-target attempt budgets, the M1-M8 loop as typed experiment records owned by the gap session, the orchestrator and a reviewer session, decision rules, gap states, campaign causes with confidence and outcome, progress patterns, stop reports and owner acceptance of non-model causes. Use when a campaign's step or end-to-end gates still fail after the baselines, or to resume or audit S6 experiments, budgets, gaps or causes. Investigation methods and experiment discipline are in aisim-gaps-no-gpu and aisim-gaps-with-gpu, and the other stages, records and approvals in aisim-agentic-campaign-onboard; a gap outside a campaign uses aisim-gaps-with-gpu.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, campaign, accuracy, gap-closure, experiments]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim agentic campaign: gap closure

Stage S6 of an agentic campaign: explain each gap the baselines left, fix its cause within the
target's attempt budget, and keep the evidence for the next campaign. It is the campaign form of
[`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md): the same investigation and experiments,
plus attempt budgets, typed experiment records with fixed owners, gap states, campaign causes,
progress patterns, stop reports and owner acceptance of non-model causes. A campaign also
improves AISim itself: kept fixes land in the main PR, and the causes it supports extend the cause
catalog at close.

Reading this skill does not authorize GPU jobs, data publication, or opening or merging pull
requests. Each needs the approval its step names.

## Where each rule lives

| Need | Home |
| --- | --- |
| Triage per component, the cause catalog and its status words, claims rules, the gap report | [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md) |
| The ladder, the measurement parity checklist, how to run an experiment, stop rules | [`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md) |
| AgentX and other agentic workloads | analysis: [agentic replay](../aisim-gaps-no-gpu/references/agentic-replay.md) in `aisim-gaps-no-gpu`; GPU measurements and fixes: [`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md) |
| Stages, the stage loop, owner approvals, sessions and briefs, conventions | [`aisim-agentic-campaign-onboard`](../aisim-agentic-campaign-onboard/SKILL.md) |
| Record types, digests, pins, the kept build and verdicts | [campaign records](../aisim-agentic-campaign-onboard/references/records.md) |
| The S6 card, the M1-M8 loop, budgets, decision rules, gaps, causes in a campaign, progress, stops, accepted causes | this skill |

## Start here

1. Check the inputs on the [S6 card](references/stage-6-gap-closure.md). A campaign that only
   closes gaps (records exist, nothing to onboard) starts at S0 and skips S1-S5 against the
   records it reuses.
2. Derive from the records: the open gaps and their states, each target's budget (used, held,
   left), and each gate's kept build and verdict
   ([derived views](../aisim-agentic-campaign-onboard/references/records.md#derived-views)).
3. Read the [cause catalog](../aisim-gaps-no-gpu/references/gap-causes.md) of
   `aisim-gaps-no-gpu` and the campaign's own causes, and summarize those relevant to the failing
   gates: each one's confidence and outcome, and its
   [claim type](../aisim-gaps-no-gpu/SKILL.md#claims) (reported elsewhere, reproduced at this
   campaign's pins, or a hypothesis).
4. Pick the next gap with the [scorecard](#scorecard-which-gap-next), then run
   [the loop](references/loop.md), one pass per experiment. Each experiment climbs the
   [ladder](../aisim-gaps-with-gpu/references/ladder.md) from rung 0.

## Rules

The rules for every stage in
[`aisim-agentic-campaign-onboard`](../aisim-agentic-campaign-onboard/SKILL.md#rules-for-every-stage)
and the experiment rules of [`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md#rules) hold
in S6. Where `aisim-gaps-with-gpu` asks the user for a value or a go-ahead, a campaign reads the
approved plan and the owner's approvals. S6 adds:

- **Step before E2E.** E2E inherits step error. E2E gaps wait for the conditions on the
  [S6 card](references/stage-6-gap-closure.md#inputs). Within a layer, the largest miss relative
  to its pass line goes first, unless an owner `decision` orders otherwise.
- **A gap closes only through a kept experiment.** A `not_kept` attempt never closes a gap, even
  when its own records pass. Only kept experiments move a verdict
  ([records](../aisim-agentic-campaign-onboard/references/records.md#experiments)).
- **The gap session never asks the owner.** It hands every owner question (`gpu_spend`, an
  extension, an override, a held experiment, `accept_cause`) to the orchestrator, ends its turn
  and waits. It starts nothing that depends on the answer.
- **The reviewer writes under its own session name**, never the author's.
- **Kept fixes go to the main PR writer** by full SHA. The gap session works on its own branch and
  never writes the main PR branch
  ([conventions](../aisim-agentic-campaign-onboard/references/conventions.md)).

## Who does what

| Step | Owner | Records it leaves |
| --- | --- | --- |
| Enter S6, once | orchestrator | `stage.enter` |
| M1 Pick and triage | gap session | `gap.triage`; `gap.state` set to `investigating` |
| M2 Hypothesis and cause | gap session | `cause`; `exp.open` with the targets |
| M3 Pass rule | gap session | `exp.rule` |
| M4 GPU approval | orchestrator | the rule-file check, then `approval.request` for `gpu_spend` (none when CPU-only) |
| M5 Change | gap session | `exp.change` |
| M6 Score | gap session | `job` records, `exp.records` |
| M7 Review | reviewer session | `exp.review` |
| M8 Decide | orchestrator, on the gap session's proposal | `exp.decide`; `gap.state` when the gap stops or is accepted |
| Exit S6 | orchestrator | `stage.exit` with S6-1 to S6-7; `approval.request` for `report` on the exit digest |

The gap session runs this skill. The orchestrator runs
[`aisim-agentic-campaign-onboard`](../aisim-agentic-campaign-onboard/SKILL.md), which also holds
session roles and briefs. The reviewer is an agent with its own session name: another session, or
a subagent that records under its own name.

## Attempt budgets

The approved plan caps the counted attempts of each target: a step gate with its phase, or an E2E
gate with all its metrics. Derive the count from the experiment records by these rules, never
from a list counted by hand.

| Counts against a target | Does not count |
| --- | --- |
| an attempt decided `kept`, `not_kept` or `held` | a baseline, a re-evaluation, a revert |
| an open attempt, from `exp.open` until its decision | a check, a collection, a diagnostic |
| an attempt imported from earlier bookkeeping whose status is unknown | a rework within the free reworks per attempt that the plan sets |
| a rework beyond the free ones | an attempt decided `no_count` or `withdrawn` under an owner override |

- An attempt counts against every target it names: name only the targets the change touches.
- Never open an experiment on a gap, whatever its kind, against a target with nothing left,
  except as [M1](references/loop.md#m1-pick-and-triage) step 2 allows.
  [Stop the target](#stop-a-target), or ask the orchestrator to request an extension.
- When the plan sets no free reworks, a rework counts like an attempt. The orchestrator may ask
  the owner for a `decision` that sets them.
- Extending a target's cap, and creating a separate budget that several targets share for one
  class of changes, are owner `decision`s. An attempt that names a separate budget counts only
  against it.

<!-- example -->
A campaign's TTFT target reached its cap with a plausible cause left. The owner extended the TTFT
budget by a few attempts and created a separate budget for recipe-flag fidelity, shared by TTFT
and TPOT. A held TTFT attempt went on counting against the extended cap.
<!-- /example -->

## Gaps

A gap is one target with a `fail` verdict on any of its cells or points at the kept build. Its key
names the target, such as `<gate>:<phase>` for a step gate or `<gate>` for an E2E gate. Two record
types, with the
[fields of every record](../aisim-agentic-campaign-onboard/references/records.md#fields-of-every-record)
and the subject `gap:<key>`, track it:

| Type | Written when | Holds |
| --- | --- | --- |
| `gap.triage` | M1 | the triage card's path and SHA-256, the component, the next check and its rung |
| `gap.state` | the state changes | the new state and what it rests on: the stop report's path and SHA-256 for `stopped`, the granted `accept_cause` for `accepted` |

| State | Means | Set by |
| --- | --- | --- |
| `open` | the verdict is `fail` (or `insufficient` for an evidence gap) and no triage is recorded | derived |
| `investigating` | M1 triaged it | the gap session |
| `stopped` | the budget is used, the verdict still `fail`, and a stop report is cited | the orchestrator, after the M8 decision |
| `accepted` | the owner granted `accept_cause`; a `fail` verdict reads `accepted` | the orchestrator, citing the approval |
| `closed` | a kept experiment put every cell and point of the target within its pass line | derived from the verdicts, never written |

An evidence gap is a target whose verdict is `insufficient`: too few usable cases to judge it. It
is tracked like a gap, with the same key, records and states, but it uses no attempt budget and is
never `stopped`. It closes when a usable record lands (a collection, then a `reeval`), never by
editing records; the target then reads `pass`, or `fail` as a gap. On a target with nothing left,
[M1](references/loop.md#m1-pick-and-triage) step 2 opens no experiment, a collection included:
the orchestrator asks the owner for an extension first. When it cannot close, the orchestrator
asks the owner for `accept_cause` or a scope `decision`.

## Scorecard: which gap next

Put the gaps in state `open` or `investigating` in the order the [rules](#rules) give. Read the
table top to bottom for the first of them; the first row that matches applies.

| Pattern | The records show | Next |
| --- | --- | --- |
| no records | no scored records yet | wait for the baselines (S4, S5). When they are `done` and this gap still shows none, check that the model IDs and pinned revisions the approved plan names match those in the records the producers wrote: a mismatch hides records that exist |
| stale | records whose experiment is not at the current build or pins | re-score them as a `reeval` before reading them |
| evidence | the records behind this gap are flagged (failed or unsupported prediction, broken or partial record, host cost not priced or not stated, identity mismatch), or its verdict is `insufficient` | fix the evidence first, with the [evidence checks](../aisim-gaps-no-gpu/references/components/evidence.md) of `aisim-gaps-no-gpu`; a re-collection is a `collection` experiment, then a `reeval` ([kinds](references/loop.md#kinds-and-budgets)). While an owner question on this gap waits, take the next gap |
| missing | a listed phase or point with no records | name the stage that produces them; work other gaps meanwhile |
| no gap | every verdict `pass` or `accepted` | nothing to close: skip S6 |
| all stopped | every gap with a `fail` verdict is `stopped` | tell the orchestrator, which evaluates S6-1 and exits S6 ([S6 card](references/stage-6-gap-closure.md#steps)) |
| ladder | a verdict `fail` on this gap (a `stopped` gap is never picked) | triage it from rung 0 ([M1](references/loop.md#m1-pick-and-triage)) |

**A flag an earlier stage should have caught.** When a flagged record passed an exit criterion of
an earlier stage that should have stopped it, also tell the orchestrator which record and which
criterion: that stage's exit check missed it. For example, an E2E record that prices no host cost,
or does not state it, should have failed
[S5-2](../aisim-agentic-campaign-onboard/references/stage-5-e2e.md#exit-criteria). Fix the
evidence as the `evidence` row says either way.

## Progress: keep fixing or stop

Read per target after each decision, top to bottom; the first row that matches applies. Counted
experiments are the attempts that count against this target.

| Pattern | The target's records show | Next |
| --- | --- | --- |
| no data | no scored records | record the baseline experiment when the first records land |
| unlogged | scored records that no experiment's `exp.records` lists | they count for nothing yet: a record joins an experiment only through that experiment's `exp.records`, never by matching pins ([pins](../aisim-agentic-campaign-onboard/references/records.md#pins)). The session that scored them lists them on the open experiment it scored them for; otherwise the orchestrator files them under a `diagnostic` experiment, in-sample, never a verdict |
| within the pass line | every cell within its pass line at the kept build | done for this target |
| stop | the budget used, extensions included, and still above the pass line | [stop the target](#stop-a-target) |
| stalled | no gain on any cell over the last two counted experiments | the change missed the owning component: go back down the ladder and pick another cause |
| overfit | the last experiment improved the cells it was developed on and worsened others | revert or narrow the change |
| regressed | the last experiment made most cells worse | revert it and pick another cause, unless the compensation rule applies |
| continue | budget left, and the last experiment helped | the next experiment on the leading cause, from the rung that named it |

**Compensation rule.** When the regressing change corrects a proven defect, the
[stop rules](../aisim-gaps-with-gpu/references/experiments.md#stop-rules) of
`aisim-gaps-with-gpu` apply: name the offsetting error as a cause, never keep the defect as
compensation, and propose `held` so the owner decides.

## Causes in a campaign

A campaign cause is a
[`cause` record](../aisim-agentic-campaign-onboard/references/records.md#causes): one mechanism
the campaign investigates, linked to a catalog entry of
[`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md) when the mechanism matches.

The [status words](../aisim-gaps-no-gpu/references/gap-causes.md#status-words) keep their meaning;
in a campaign, the user who accepts a result is the owner.

- **Confidence** (`suspected`, `supported`, `confirmed`) lives on the cause record. Only the
  author's session updates it, and each update names the cause record it supersedes, so an update
  made from a stale read shows. Evidence reaches a cause through Findings whose subject is the
  cause, never a raw path.
- **Outcome** comes from the decisions. Each `exp.decide` sets the outcome of every linked cause,
  with the Findings behind it, by the keep-or-revert table of
  [`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/references/experiments.md#7-keep-or-revert):
  `mitigated`, `open`, `disproven` or `superseded`.
- **`verified`** is never set in S6. It is set at close (S8), and only after the owner accepted
  the result through an approval or final verdicts, on held-out evidence.
- The catalog is not edited during S6. The
  [S8 card](../aisim-agentic-campaign-onboard/references/stage-8-close.md) harvests the
  campaign's supported and confirmed causes into it.

## Stop a target

When a target has used its budget and is still above its pass line:

1. The gap session writes the stop report of the
   [stop rules](../aisim-gaps-with-gpu/references/experiments.md#stop-rules), with the curve per
   counted experiment (id, status, build and value) and a GPU-hour estimate for the next idea, so
   the owner can weigh an extension.
2. It commits the report and proposes `stopped` in its M8 proposal.
3. After the decision, the orchestrator writes `gap.state` `stopped`, citing the report.

A stopped target moves again only through an owner extension.

## Accept a non-model cause

Some gaps are not AISim errors: for example, the truth ran on a runtime other than the pin and
cannot be re-collected. The owner may accept such a gap.

1. The gap session records the evidence as Findings, then writes and commits a short acceptance
   report: the gap, the cause and its Findings, why it is not a model error, and its effect on the
   verdict. It sends the report to the orchestrator.
2. The orchestrator requests `accept_cause` with the gap as the subject, on the report's SHA-256.
   Wait.
3. After a grant, the orchestrator writes `gap.state` `accepted`, citing the approval. A `fail`
   verdict then reads `accepted`, never `pass`.
4. After a denial, the gap stays open: go on with the loop, or stop the target at its cap.

## Without a campaign

Outside a campaign there are no budgets, experiment records or owner checkpoints: use
[`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md), or
[`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md) when no GPU may be spent. When the work grows
into several sessions with an owner and a GPU budget, start a campaign at S0
([`aisim-agentic-campaign-onboard`](../aisim-agentic-campaign-onboard/SKILL.md)).
