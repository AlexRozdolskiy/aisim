<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Campaign records

Every fact of a campaign lives in typed records: what ran, what the owner approved, what was
measured and what was decided. Status, budgets and verdicts are never written down; they are
derived from the records each time they are needed. This page defines the records so that an
agent can keep them by hand and another tool can map its own records onto them.

## Where records live

- Keep the records, the plan, rule files, reports and briefs in a private location the owner
  names at S0: a private repository or directory. They hold scheduler job ids, campaign-storage
  paths and collection-route details. Never put them in the public AISim repository, a public
  dataset or `docs/`.
- One append-only log per campaign that every session can read and the owner can review. For
  example: one JSON file per record in a version-controlled campaign directory, on a branch of its
  own in that private repository, or a tool that gives the same guarantees.
- Save each record to the log when you write it, not at the end of your turn. In a
  version-controlled log, commit each record file and push it right away to the campaign's own
  branch. Never push records to the repository's main branch, and never force-push. Other sessions
  and the orchestrator's scheduled checks then read current records, and a session that crashes
  loses none.
- Never edit or delete a record. A correction is a new record that names the record it supersedes.
- Records stay small. Bulk files go to campaign storage and are named by path and SHA-256
  ([files](#files)).
- The plan, reports and experiment rule files sit next to the records. Records cite each one by
  path and SHA-256.

## Fields of every record

| Field | Holds |
|---|---|
| `id` | unique and time-sortable, for example a ULID |
| `type` | one of the types below |
| `time` | UTC time of writing |
| `session` | the session name that wrote it ([sessions](sessions.md)) |
| `actor` | the writer's own role, never another's: `owner` only on the owner's own answers and decisions; `delegate` only on a `gpu_spend` grant under an owner delegation; `orchestrator` only on the rulings, `exp.decide` records and `gap.state` records the orchestrator session writes; `agent` on every other record, whatever the session |
| `subject` | what it is about: `campaign`, `stage:<S>#<k>`, `exp:<id>`, `gap:<key>`, `cause:<id>` or `cell:<id>` |
| `refs` | the records, Findings, PRs and published files it cites |
| `supersedes` | the record it corrects, if any |

`<S>#<k>` is run `k` of stage `S`, counted from 1: `S3#2` is the second run of S3. Each type
below adds its own fields.

<!-- example -->
An exit record kept by hand as one JSON file:

```json
{
  "id": "01JE8Q6X1V3M2K9T4R7B5N0C8D",
  "type": "stage.exit",
  "time": "2026-12-01T10:00:00Z",
  "session": "acme-dense34b-vllm-h100-step",
  "actor": "agent",
  "subject": "stage:S4#1",
  "refs": ["exp:01JE8P2A7Q4W9Z3X6C1V5B8N2M"],
  "criteria": [
    {"id": "S4-1", "result": "pass", "evidence": ["<record ids>"]},
    {"id": "S4-3", "result": "pass", "evidence": ["finding:01JE8Q2..."]}
  ],
  "exit_digest": "<64-hex>"
}
```
<!-- /example -->

## Record types

### Stage runs

| Type | Written when | Holds |
|---|---|---|
| `stage.enter` | a stage starts | stage, run number, inputs (S2: the code version) |
| `stage.skip` | the outputs already exist at the current pins | the reused record ids or revisions, and each exit criterion's result |
| `stage.block` | a criterion cannot be met or evaluated | the criterion id or the missing tool, and what is missing |
| `stage.unblock` | the blocker is gone | what changed |
| `stage.exit` | every exit criterion passes | each criterion with its result and evidence, and the exit digest |
| `stage.reopen` | S6 needs more data from S3 or S3f | the new run number and the requesting experiment |

A reopened stage starts a new run; the earlier run stays `done`.

### Approvals

| Type | Holds |
|---|---|
| `approval.request` | kind ([approvals](../SKILL.md#owner-approvals)), subject, the digest it approves, a one-line question, the options, the recommendation, and the GPU-hours for `gpu_spend` |
| `approval.answer` | the request it answers, `granted` or `denied`, who answered, and for a delegate the delegation decision it acts under |

An approval holds only for the digest it names.

### Decisions and rulings

| Type | Written by | Holds |
|---|---|---|
| `decision` | the owner | a value set or changed (gate, pass line, budget, check value, runtime row, source, storage, scope), an override, a delegation (delegate, GPU-hour cap, end date), a ratified or voided ruling, an FPM profile acceptance (configuration id and the SHA-256 of the exact draft or resolved request), or closing the campaign; the request it answers |
| `ruling` | the orchestrator session | a choice that changes no value: declared data reuse (donor, scope, proof), a scope note, an interpretation; the Findings it rests on and whether it can be undone |

### Experiments

An experiment is one unit of measured work with its own rule, build and records. Baselines (S4,
S5), collections (S3, S3f, host cost), checks (a reuse spot-check) and re-scores (S8) are
experiments too.

An experiment's id is the `id` of its `exp.open` record. Subjects (`exp:<id>`), approval requests,
Findings, briefs and reports name the experiment by that id, never by a short or display name. In
a campaign, the rule file's `id` field holds that same record id.

| Type | Holds |
|---|---|
| `exp.open` | kind (`baseline`, `attempt`, `rework`, `reeval`, `revert`, `check`, `collection`, `diagnostic`, `pr_ladder`), targets (step gates with their phases, or E2E gates), linked gap and cause, the cells it is tuned on (an `attempt` or `rework` that lists none is tuned on every cell its targets cover), a one-line hypothesis; for a `rework`, the attempt it corrects; for a `revert`, the experiment it undoes; the separate budget it counts against, when an owner `decision` created one |
| `exp.rule` | path and SHA-256 of the rule file: its pass rules, GPU-hour cap and stop rule |
| `exp.change` | code version, the commit it branched from (for a code change), data pins, source revisions and the PR the change is made for; the PR its commits land in is a [PR link](#pr-links) |
| `exp.records` | the eval record ids it produced, or the reused ids it lists on a skip |
| `exp.review` | reviewer session, scope (premise, mechanism, code), outcome (`approve`, `changes`, `refuted`) and reference |
| `exp.decide` | status (`kept`, `not_kept`, `held`, `no_count`, `withdrawn`), the outcome of each linked cause with its Findings, and an override decision if one applies |

The records reflect the experiment discipline of
[`aisim-gaps-with-gpu`](../../aisim-gaps-with-gpu/references/experiments.md) in a form a tool can
check:

- `exp.rule`, then `exp.change`, come before the experiment's first `job` or record. Neither
  changes once a job or record exists: a different rule or build is a new experiment.
- An `exp.review` from the session that wrote `exp.open` does not count.
- A collection experiment has data candidates and jobs, not records.
- Only records of `kept` experiments count toward verdicts. Records of any other experiment are
  previews.
- Reused records count toward verdicts only when a kept experiment lists them. A skip of S4 or S5
  therefore opens a `baseline` experiment with no jobs and no new records: `exp.rule` with
  reported rules only and a GPU-hour cap of 0; `exp.change` with the code version and data pins
  the reused records were scored at; `exp.records` with the reused ids. The orchestrator then
  decides it `kept`, and the skip record cites it.

Attempt budgets, decision rules, and the `gap.triage` and `gap.state` records of S6 are in
[`aisim-agentic-campaign-gaps`](../../aisim-agentic-campaign-gaps/SKILL.md).

### PR links

A PR link records the PR that an experiment's own commits landed in. Commits often reach a PR
other than the one `exp.change` names, or in another form: cherry-picked, rebased, squashed, or
split over several PRs. So a link can be written at any time after `exp.change`, even after the
experiment is decided, its PR merged or the campaign closed.

| Type | Holds |
|---|---|
| `pr.link` | subject `exp:<id>`; the commits it covers, as full SHAs: the experiment's own, from the commit it branched from to its code version (both on `exp.change`), and for a `rework` built on its attempt's commits, those too; the PR (repository and number) and the PR head SHA the link was checked at, or `none` with the reason (`not kept`, `reverted` or `data only`); the evidence: `patch-id` or `commit range`, with the command and the SHA-256 of its output, or `inferred`, with its source |

- **Checked evidence.** `patch-id`: each commit's `git patch-id --stable` equals that of a commit
  on the PR; a patch-id survives a cherry-pick or a rebase. `commit range`: each commit lies in
  `<base>..<head>`, where `<base>` is the PR's merge base with its target branch before it merged.
  Check against the PR's own commits (on GitHub, `refs/pull/<number>/head`); a squash merge leaves
  them in place.
- **Inferred evidence** comes from text, such as a change description or a PR body, when the
  commits cannot be reached or neither check matches, for example after a cherry-pick with
  resolved conflicts or a squash before the push. The link names the mismatch. Every use of it
  says `inferred`, and a checked link supersedes it once the check can run.
- An experiment whose commits landed in several PRs has one link per PR, each listing its commits.
- A link never changes `exp.change`. A corrected link supersedes the one it corrects.
- A link written after S7's exit makes no exited stage run `stale`.
- The PR's writer records the link after pushing a handed commit
  ([one writer per PR](conventions.md#one-writer-per-pr)); any session may add a later one.

### Jobs

| Type | Holds |
|---|---|
| `job` | scheduler, the job id as `<cluster>:<job id>` ([job contract](../../aisim-onboard/references/gpu-jobs.md#job-contract)), GPU type and count, start and end, terminal state, GPU-hours and their authority (`measured`, `declared`, `unknown`), and the stage run or experiment it belongs to |

- GPU-hours and their authority are the output of
  `.agents/skills/aisim-onboard/scripts/record_gpu_time.py` on the scheduler's record, as
  [GPU jobs](../../aisim-onboard/references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record)
  says. Where that page says the helper cannot read a workload, such as those the FPM route's
  Kubernetes executor starts, the authority is `declared` or `unknown`, with the reason.
- Every job that page counts gets a job record, failed and cancelled ones included, with a
  Finding that says what failed and why.

### Findings

A Finding keeps what a raw file showed after the file is deleted.

| Type | Holds |
|---|---|
| `finding` | subject, a one-line summary, numbers (name, value and unit, each labelled with its statistic, held-out set or `in-sample`, build, data pins and cell where they apply), the tool and command that produced the source, and the source file's path and SHA-256 |

- A Finding never says "see the log". Numbers are few and labelled.
- A corrected Finding supersedes the old one; the old one stays.

### Causes

| Type | Holds |
|---|---|
| `cause` | id, the catalog entry it extends (if any), component, mechanism, signal, discriminating check and confidence; later updates come from its author's session only |

The [cause catalog](../../aisim-gaps-no-gpu/references/gap-causes.md) and its status words live in
[`aisim-gaps-no-gpu`](../../aisim-gaps-no-gpu/SKILL.md). The lifecycle of a cause inside a
campaign is in [`aisim-agentic-campaign-gaps`](../../aisim-agentic-campaign-gaps/SKILL.md).

### Coverage rows

| Type | Holds |
|---|---|
| `coverage` | one snapshot of rows for a (hardware, framework, version) key: the columns of the [reuse audit table](../../aisim-onboard-op-data-collect/references/reuse-audit.md#decide-per-row), each row's catalog status (`have`, `stale`, `missing` or none), and the decision or ruling behind its action |

- A new snapshot replaces the previous one for its key: start from the latest snapshot and carry
  every row to keep.
- Coverage comes from real queries through AISim at the current pins. A file that exists is not
  query coverage.

### Feature entries

| Type | Holds |
|---|---|
| `feature` | cell, feature, status (`supported`, `partial`, `unsupported`, `unknown`), mode (`measured`, `analytic`, `transfer`) and evidence (a Finding or a PR) |

The plan lists the required features of each cell; use AISim's names where one exists, as in the
[replay feature list](../../../../docs/replay/features.md).

### Files

| Type | Holds |
|---|---|
| `file` | path in campaign storage, kind, SHA-256, size, subject, and each state change: `registered`, `processed` (with the Findings or records it became), `deleted`, `published` (with the published id or URL) or `discarded` |

| Kind | Holds | Lifetime |
|---|---|---|
| raw | logs, traces, profiler dumps, scratch input and output | processed, then deleted |
| benchmark output | client results and end-to-end truth rows | kept until close; published only when an owner `promotion` approval names it, otherwise `discarded` at S8, even when an experiment cites it. The records that scored it keep its SHA-256, and the Findings keep what it showed |
| record | eval records and their side files | published at S8; never deleted |
| data candidate | op tables, FPM profiles, host-cost coefficients | published at S8, or discarded there |

Registered bytes are frozen: a changed file gets a new path and a new entry.

## Raw files and Findings

Only knowledge outlives a campaign: records, Findings, causes, decisions, reports and published
files. This is the raw-file rule of
[`aisim-onboard`](../../aisim-onboard/SKILL.md#rules-for-every-step), kept as records:

1. Register each file when it lands in campaign storage.
2. Process a raw file as soon as the question it answers is settled: extract records, data
   candidates or a Finding.
3. Mark it processed with what it became, then delete it. Its file entry stays, with its hash, as
   the Finding's source.
4. A file that a pending check or review still needs stays until that check or review ends.
5. A Finding about something you wrote yourself (a pin table, a caveat list): write it as a file,
   register it, cite it from the Finding, then delete it.

- Durable references (cause evidence, reports, rulings) cite a Finding, a record, a PR or a
  published file, never a raw file or a benchmark output in campaign storage.
- No mirrors, snapshots or uploads of raw files.
- Never delete a truth row, a benchmark output, a data candidate or a record.

## Exit criteria

- Each stage card lists its exit criteria with stable ids `<stage>-<n>`, such as `S3-1`. An id
  never changes meaning; a new criterion takes a new number.
- A `stage.exit` record lists every criterion of the card with its result (`pass`, or `n/a` with
  the reason) and its evidence: record ids, Finding ids, or the command run with the SHA-256 of
  its output.
- Another tool may map its own checks onto these ids. A mapped check tests at least what the
  criterion's words say.
- A criterion that cannot be evaluated is not a pass, and a missing tool is not a skip: block the
  stage. Never fabricate a record, a file entry or a result to meet a criterion.

## Digests

- A digest is the SHA-256 of a canonical serialization: UTF-8 JSON with sorted keys and no
  insignificant whitespace.
- The exit digest covers the stage, the run number, and each exit criterion's id, result and the
  identities of the inputs it read (code version, data pins, record ids, file hashes, report
  hashes).
- The S0 exit digest covers the plan file's SHA-256, so the `plan` approval approves exactly that
  plan. A report approval names the report file and its SHA-256 in the question.
- When an input of an exited run changes, the run turns `stale`: exit it again and request its
  approvals again on the new digest.

## Pins

| Pin | Form |
|---|---|
| Code version | the full 40-hex commit SHA of the AISim build, copied from command output |
| Data pins | one per kind of data (`op`, `fpm`, `host_cost`), recorded on `exp.change`: for a local data root, one digest of the sorted list of (relative path, file SHA-256) pairs, serialized as in [digests](#digests), names the whole root; for published data, the source revision it was read from |
| Source revisions | each dataset repository at a full 40-hex commit |

Keep one local data root per kind of data (`op`, `fpm`, `host_cost`), and add a kind's candidates
only to its own root. A data pin then names its own kind's root, so adding data of one kind never
changes another kind's pin or makes records scored earlier stale.

The campaign's data pins live on `exp.change`. A record's own `data_pins` are whatever its writer
sets. The step writer sets `op` to the SHA-256 of `op_latency_pin.json` at the code version. That
names the published op data, not a local root; when the scorer read a root that names no
revision, the writer only asserts that pin
([writer notes](../../../../scripts/fpm_accuracy/README.md#sglang-serving-step-scoring)). So a
record joins an experiment through that experiment's `exp.records`, never by pin equality. A
check that compares the pins of records compares the `exp.change` pins of the experiments that
list them. Records the campaign writes with the library carry the root digests in `data_pins`,
under `op`, `fpm` and `host_cost`.

## Derived views

Derive these from the records each time you need them. Never store one as a record or write one
as prose.

| View | Derived from |
|---|---|
| Effective values | the plan as the `plan` approval ratified it, then each later owner `decision` in order |
| Stage status | `n/a` (does not apply), `todo`, `ready` (dependencies met), `entered`, `blocked`, `exited` (exit approvals pending), `done` (exited, and every exit approval granted on the current digest), `skipped`, `stale` (an input changed after exit) |
| Next stages | every stage, in pipeline order, that is `ready` or `stale` |
| Kept build | per gate, the code version and data pins on the `exp.change` of the latest `kept` experiment that scored it, never a `pr_ladder` experiment |
| PRs | per PR, the experiments whose [links](#pr-links) name it, superseded links aside, with each link's evidence; per kept build, the PRs that hold the commits of the `kept` `attempt`, `rework` and `revert` experiments whose code versions are its ancestors, and any of their commits that no link covers |
| In-sample points | every E2E point of each cell that an `attempt` or `rework` with an E2E target, kept or not, is tuned on or scores with its target rules ([experiments](#experiments)): the fixes were developed on or selected by those points. Only the other points can support a held-out claim |
| Verdict | per gate scope: the records that `kept` experiments (never `pr_ladder` ones) at the kept build list in `exp.records`, scored as [`aisim-onboard-validate`](../../aisim-onboard-validate/SKILL.md) says, against the effective pass line |
| GPU-hours | the sum over job records, per stage run, experiment and campaign |
| Budget used and left | per target, by the rules of [`aisim-agentic-campaign-gaps`](../../aisim-agentic-campaign-gaps/SKILL.md) |
| Open gaps | gate scopes whose verdict is `fail`; their states are in `aisim-agentic-campaign-gaps` |

| Verdict | Means |
|---|---|
| `pass` | within the pass line |
| `fail` | outside the pass line |
| `accepted` | outside the pass line, and the owner granted `accept_cause` for the gap |
| `insufficient` | fewer usable cases than the plan's minimums: an evidence gap, never `fail` |
| `missing` | a listed phase or point with no records |
| `stale` | records whose experiment is not at the current build or pins: score again, never report as `pass` or `fail` |

A verdict is `provisional` until its records pass the record check of S7-2 and every experiment the
S7 reports include has a finished review (S7-4); then it is `final`. Nothing is final while an
included experiment is under review. S7 runs both checks, and S8 step 10 runs the record check on
the records it scores again.
