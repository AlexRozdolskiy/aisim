<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S6 loop: M1-M8

Stage S6 runs this loop once per experiment, in order. An experiment opened on a gap starts at
M1, whatever its kind. An attempt or rework runs M1 in full. A check, diagnostic or collection
runs it too, though it uses no budget: the gap's latest triage card names it as the next check,
with its rung (otherwise triage again first), and its targets pass the budget check of
[M1](#m1-pick-and-triage) step 2. A `reeval`, `baseline` or `revert` starts at `exp.open` (M2). A
kind other than an attempt or rework names a cause only when its hypothesis names one, and a
collection writes no `exp.records`. M4 is skipped when `gpu_cap_h` is 0. A resumed session
continues at the first applicable step whose record is missing. Each step's owner and records:
[who does what](../SKILL.md#who-does-what) and the
[experiment records](../../aisim-agentic-campaign-onboard/references/records.md#experiments).

How to run an experiment (hypothesis, rule, measured constants, one change, scoring, review) is
[experiments](../../aisim-gaps-with-gpu/references/experiments.md) in `aisim-gaps-with-gpu`. This
page adds what a campaign needs on top: targets, budgets, records and the decision rules.

## Kinds and budgets

A campaign uses the experiment kinds of `aisim-gaps-with-gpu`, plus `rework`, `baseline`,
`reeval` and `pr_ladder`.

| Kind | Use | Targets | Budget |
| --- | --- | --- | --- |
| `attempt` | one fix for one hypothesis | at least one: every target the change touches, and only those | counts |
| `rework` | a corrected implementation of an attempt's hypothesis, for example after a review asked for changes | the attempt's targets | free up to the plan's free reworks per attempt, then counts |
| `baseline` | the first scores of a stage (S4, S5) | the gates it scores | none |
| `reeval` | a re-score at another build, other data pins or new truth, with no new fix | the gates it scores | none |
| `pr_ladder` | one step of a [PR ladder](../../aisim-agentic-campaign-onboard/references/stage-7-reports.md#accuracy-per-pr), scored with no new fix; it never defines the kept build or a verdict | the gates it scores | none |
| `revert` | undoes an earlier kept change | the reverted experiment's targets | none |
| `check` | a discriminating check that changes no code | optional: the targets its hypothesis is about | none |
| `diagnostic` | a capture whose records are in-sample | optional | none |
| `collection` | new data or truth: op or FPM data through a reopened S3 or S3f run ([S3](../../aisim-agentic-campaign-onboard/references/stage-3-op-data.md#data-runs-for-s6), [S3f](../../aisim-agentic-campaign-onboard/references/stage-3f-fpm.md#data-runs-for-s6)); E2E truth on the pinned runtime or host CPU overhead through the collection route, as the [S5 card](../../aisim-agentic-campaign-onboard/references/stage-5-e2e.md) collects them, with a `gpu_spend` that names the experiment | optional | none |

New E2E truth, or a new host-cost pin with no code change, is scored as a `reeval` (no budget)
before triage reads it.

## M1 Pick and triage

Owner: gap session.

1. Pick the gap with the [scorecard](../SKILL.md#scorecard-which-gap-next).
2. Check the budget of every target you plan to name, whatever the experiment's kind: each needs
   an attempt left. For a target with nothing left, [stop it](../SKILL.md#stop-a-target) or ask
   the orchestrator to request an extension; never open an experiment against it. The one
   exception is a measurement that an open attempt on that target needs ([M5](#m5-change)): the
   attempt already holds the budget.
3. Triage from the records with [`aisim-gaps-no-gpu`](../../aisim-gaps-no-gpu/SKILL.md): the
   [triage statistics](../../aisim-gaps-no-gpu/references/triage-statistics.md), then one coarse
   triage per component the scorecard points at, ending in one named next check and the ladder
   rung it belongs to. In a campaign,
   [rung 0](../../aisim-gaps-no-gpu/references/ladder.md#rung-0-truth-audit) compares the failing
   point's truth provenance with the S1 runtime row of its (hardware, framework) and the S1 flag
   table, and reads the S1 caveat Findings for its GPU first
   ([S1](../../aisim-agentic-campaign-onboard/references/stage-1-runtime.md)).
4. Write the triage card as a short
   [gap report](../../aisim-gaps-no-gpu/references/gap-report.md): the evidence check, the pattern
   with its numbers, the likely component, the next check and its rung, the confidence, and the
   unknowns the next check must settle. Add the campaign identity: the verdicts and record ids it
   read, the code version and data pins, and the open experiment's id if there is one. Commit it,
   then write `gap.triage` with its path and SHA-256. A cited card never changes; a new triage is
   a new card. A check, diagnostic or collection that the gap's latest card already names as its
   next check, with its rung, needs no new card.
5. Write `gap.state` `investigating`.

## M2 Hypothesis and cause

Owner: gap session.

1. State the hypothesis as step 1 of
   [experiments](../../aisim-gaps-with-gpu/references/experiments.md#1-state-the-hypothesis)
   says, starting from the cause catalog.
2. Write a `cause` record with confidence `suspected`, or, when the cause already exists, update
   it from its author's session.
3. Write `exp.open`: the kind, the targets (a step gate with its phase, or an E2E gate; every
   target the change will touch, and only those), the gap, the cause, the cells you develop on and
   the one-line hypothesis. A `rework` names its attempt and a `revert` the experiment it reverts.
   Name a separate budget only when an owner `decision` created one.
4. Confirm that the gap is still open and that, counting this open attempt, no named target is
   over its cap (another session may have opened an attempt meanwhile).

## M3 Pass rule

Owner: gap session.

Write the rule file of step 2 of
[experiments](../../aisim-gaps-with-gpu/references/experiments.md#2-write-the-rule-before-any-job),
commit it, and write `exp.rule` with its path and SHA-256, before the experiment's first job or
record. In a campaign:

- `targets` are the targets of `exp.open`. `gpu_cap_h` and `stop_rule` are required; `gpu_cap_h`
  is `0` for a CPU-only experiment.
- Each entry under `rules` is typed, so its result can be derived from the records:

| Rule kind | Fields | Judged by |
| --- | --- | --- |
| `metric` | `id`, `gate` (a gate id) or `metric`, `scope`, `op`, `value`, `must_hold` | derived from the scored records |
| `reported` | `id`, `text` (a pass line in words), `must_hold: false` | the reviewer, against the text |

- `metric` is a metric that a gate of the approved plan names (for example step MAPE, or the TTFT
  or TPOT statistic of an E2E gate), spelled as the plan spells it.
- `op` is one of `le`, `lt`, `ge`, `gt`, `delta_le` and `delta_ge`; `value` is a number or
  `pass_line`. A delta compares with the kept build the change starts from.
- `scope` is `all`, `hardware:<hw>`, `cell:<cell id>`, `phase:<phase>` or `point:<label>`,
  comma-separated when several must all hold. Reject any other form: a typo must never widen or
  narrow a rule.
- The non-regression rule is a `must_hold` metric rule with `scope: all`. Its tolerance is the
  plan's non-regression check value, or an owner `decision`.
- A check, diagnostic or collection has no gate to test: its pass line goes in `reported` rules.

```yaml
rules:
  - id: R1          # the target reaches its pass line
    kind: metric
    gate: <gate id>
    scope: <scope>
    op: le
    value: pass_line
    must_hold: true
  - id: R2          # no cell regresses beyond the plan's tolerance
    kind: metric
    metric: <a metric that a plan gate names>
    scope: all
    op: delta_le
    value: <the plan's non-regression tolerance>
    must_hold: true
  - id: R3
    kind: reported
    text: <a pass line in words, judged by the reviewer>
    must_hold: false
```

## M4 GPU approval

Owner: orchestrator. Skipped when `gpu_cap_h` is `0`.

1. The gap session sends the experiment id, `gpu_cap_h` and the stop rule.
2. The orchestrator checks the committed rule file before asking: written before any job or
   record; a non-regression rule over all cells for a change that moves timing; a like-for-like
   reference; the cells that must not move; every scope in a listed form; a stop rule; and a cap
   within the plan's per-job cap. A larger cap is an owner `decision`.
3. A flawed rule file goes back. The author opens a new experiment with a sound rule, and the
   flawed one is decided `withdrawn` (on an attempt, with an owner override).
4. The orchestrator requests `gpu_spend` with the experiment as the subject, the cap as its
   GPU-hours and the rule file's SHA-256 as the digest it approves; the question names the
   hypothesis, the cap and the stop rule. The owner grants it, or a delegate as
   [owner approvals](../../aisim-agentic-campaign-onboard/SKILL.md#owner-approvals) allows.
5. No GPU job of the experiment starts before the grant.

## M5 Change

Owner: gap session.

Make the change as steps 3 and 4 of
[experiments](../../aisim-gaps-with-gpu/references/experiments.md#3-measure-what-the-change-needs)
say. In a campaign:

1. Branch off the main PR head.
2. Any measurement the change needs runs first, as its own `check`, `diagnostic` or `collection`
   experiment, decided before this experiment's `exp.change`. Each Finding behind a new or changed
   constant has this experiment as its subject, so the reviewer can check it.
3. Data the change needs comes from a reopened S3 or S3f run limited to the keys it names (data
   runs for S6:
   [S3](../../aisim-agentic-campaign-onboard/references/stage-3-op-data.md#data-runs-for-s6),
   [S3f](../../aisim-agentic-campaign-onboard/references/stage-3f-fpm.md#data-runs-for-s6)). Its
   `gpu_spend` names this experiment as the subject, and its data pin comes back for this change.
4. Write `exp.change`: the code version (the full commit SHA, copied from command output), the
   commit it branched from, the
   [data pins](../../aisim-agentic-campaign-onboard/references/records.md#pins), the source
   revisions and the PR. Records join this experiment only through its `exp.records`
   ([M6](#m6-score)), never because their code version and data pins match these.

## M6 Score

Owner: gap session.

Score as step 5 of
[experiments](../../aisim-gaps-with-gpu/references/experiments.md#5-score-every-cell-on-held-out-data)
says. In a campaign:

1. Record every GPU job as a
   [`job` record](../../aisim-agentic-campaign-onboard/references/records.md#jobs) of this
   experiment, failed and cancelled ones included.
2. Write the eval records as the baselines do, through
   [evaluate](../../aisim-onboard-validate/references/evaluate.md), from the build and data that
   this experiment's `exp.change` names; each record's own pin fields follow the writer
   ([data pins](../../aisim-agentic-campaign-onboard/references/records.md#pins)). Step records
   follow [S4](../../aisim-agentic-campaign-onboard/references/stage-4-step.md#steps) steps 6 and 7,
   including its rule for a capture that no dataset revision holds yet. End-to-end records follow
   [S5](../../aisim-agentic-campaign-onboard/references/stage-5-e2e.md#steps) step 7.
3. Write `exp.records` with their ids.
4. Derive each metric rule's result, and whether the cells that must not move reproduce exactly,
   from the records. Never type a result by hand.
5. Until M8 decides `kept`, the records are a preview: they move no verdict.

## M7 Review

Owner: a reviewer session, never the author's.

The reviewer works as step 6 of
[experiments](../../aisim-gaps-with-gpu/references/experiments.md#6-review-by-another-agent) says
and writes `exp.review` under its own session name: the reviewer, the scopes covered (premise,
mechanism, code), the outcome and a reference to the review text. Give it the rule file too, so it
can judge the `reported` rules.

| Outcome | Effect |
| --- | --- |
| `approve` | the experiment goes to M8 with its rule results |
| `changes` | the author makes the changes as a `rework`, a new experiment that names this one, and proposes `not_kept` for this one: it is never `kept` as reviewed |
| `refuted` | final: the experiment is `not_kept`, the change is dropped and the claim withdrawn; a change already kept is undone by a `revert` |

## M8 Decide

Owner: orchestrator, on the gap session's proposal.

| Status | Means | Counts as an attempt | Allowed when |
| --- | --- | --- | --- |
| `kept` | the change stays; its records define the kept build of the gates it scored | yes | every `must_hold` rule passes, the cells that must not move reproduce exactly (checked in M6, [keep or revert](../../aisim-gaps-with-gpu/references/experiments.md#7-keep-or-revert)), and the review is `approve`; against a failed rule or a moved cell only with an owner override |
| `not_kept` | the change is dropped | yes | always |
| `held` | scored, neither kept nor dropped; waits for the owner's ruling | yes | the compensation rule, or another question for the owner |
| `no_count` | counts against no budget, for example a superseded or invalid run | no | on an attempt, only with an owner override |
| `withdrawn` | abandoned and its claim retracted, for example a flawed rule file | no | on an attempt, only with an owner override |

A `refuted` review is final: never `kept`, override or not. A baseline, re-evaluation, check,
diagnostic or collection is decided `kept` when its results stand and `not_kept` otherwise; none
of them uses budget. When the owner rules on a `held` experiment, the orchestrator writes a new
`exp.decide` that supersedes the held one.

1. Read the rule results derived from the records. Never decide from your own arithmetic.
2. The gap session proposes a status, each linked cause's new confidence and outcome, and the
   next step from the [progress patterns](../SKILL.md#progress-keep-fixing-or-stop).
3. The orchestrator writes `exp.decide`: the status by the table above, the outcome of each
   linked cause with its Findings ([causes](../SKILL.md#causes-in-a-campaign)), and the owner's
   override `decision` when one applies.
4. The cause's author updates its confidence.
5. Process the experiment's traces and logs into Findings, then delete them under the
   [raw-file rule](../../aisim-agentic-campaign-onboard/references/records.md#raw-files-and-findings).
6. A target at its cap and still failing: [stop it](../SKILL.md#stop-a-target). A non-model cause:
   [ask the owner to accept it](../SKILL.md#accept-a-non-model-cause).
7. Kept: hand the commit to the main PR writer by full SHA
   ([one writer per PR](../../aisim-agentic-campaign-onboard/references/conventions.md#one-writer-per-pr),
   [pending rulings](../../aisim-agentic-campaign-onboard/references/conventions.md#pending-rulings)).
   The writer records the experiment's
   [PR link](../../aisim-agentic-campaign-onboard/references/records.md#pr-links) after the push.

A gap closes only through a kept experiment whose records put the target within its pass line;
its closed state then follows from the verdicts.
