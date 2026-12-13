<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Conventions

Rules every session of a campaign follows. Where this page and a repository's own rules differ,
the repository wins: the AISim [AGENTS.md](../../../../AGENTS.md) and
[REVIEW.md](../../../../REVIEW.md), and each dataset repository's README.

## Names

| Thing | Form |
|---|---|
| Campaign id | lowercase `<model>-<framework>-<gpu or scope>` |
| GPU job name | `<campaign id>-<stage or experiment>-<what>`, the [job name pattern](../../aisim-onboard/references/gpu-jobs.md#run-each-job) for the whole campaign |
| Session name | `<campaign id>-<role>`, unique per role. A session that resumes a role after a crash reuses its name, so it can continue its experiments and causes |
| Ids in text | cite ids, not descriptions: stages (`S0`-`S8`, `S3f`), stage runs (`S3#2`), exit criteria (`S3-1`), loop steps (`M1`-`M8`), approval kinds (`gpu_spend`), gate and cell ids and metric names as the plan spells them, and record, experiment and Finding ids |

## Pull requests and commits

Every AISim code change of a campaign follows the
[PR rules](../../aisim-onboard-model-code/SKILL.md#pr-rules-for-aisim-code-changes) of
`aisim-onboard-model-code`: authorization, title, sign-off, draft, a review before each push, CI
as [REVIEW.md](../../../../REVIEW.md#risk-tiered-review-and-ci) admits it, and public text. In a
campaign, "the user" in those rules is the owner, and these rules add to them.

## Main PR

- **One main PR** holds the model, the collectors, the performance-model fixes and the data pin
  bumps. It is opened as a draft only because the approved plan names it, and it stays a draft
  until the S7 reports are approved and the owner grants `pr_ready`. Only the owner merges.
- **Separate PRs** only for replay code, general tooling (scorers, importers, general bug fixes
  found on the way) and the close-out knowledge PR of S8. A separate PR the plan does not name
  needs an owner `decision` before it is opened.
- **Where a change landed** is what its [PR links](records.md#pr-links) say, not the PR that
  `exp.change` names. Kept changes can ship in several PRs, and a commit can reach its PR
  cherry-picked, rebased or squashed.
- **No evidence-only PRs.** Evidence becomes Findings and records.
- **Duplicate model identity.** When another open PR adds the same model identity, the owner
  decides which PR owns it and in what order they land. Parts of the other PR that still apply
  reach the owning PR's writer as commits handed over by full SHA.

## One writer per PR

- One session writes the main PR branch. Fix sessions work on their own branches and hand over
  commits by full SHA. Every separate PR also has exactly one writing session.
- The writer checks each handed commit and refuses one that carries a pending-ruling marker.
- The writer reports the head SHA after each push, read from the API. A head SHA relayed by
  another session is checked, not trusted.
- After pushing a handed commit, the writer records the experiment's
  [PR link](records.md#pr-links), checked by patch-id or commit range.
- Never force-push any campaign branch, fix branches included: a commit handed over by full SHA
  must stay reachable at that SHA.

## Pending rulings

A message to another session queues while that session is mid-turn, so "ask and proceed" races
the answer.

- A commit that depends on an open owner or orchestrator question carries
  `pending ruling: <question>` in its message, and is not handed to the PR writer until the answer
  arrives.
- The orchestrator names the blocking decisions in each brief.
- Ask once, end the turn and wait. Do not start the work that depends on the answer.

## Talking to the owner

- Bullets and tables, blockers first, no unrequested detail. Flag anything abnormal.
- Label every number as the "Keep claims separate" rule of
  [`aisim-onboard`](../../aisim-onboard/SKILL.md#rules-for-every-step) says.
- State the review status before relaying a report.
- Do not ask the owner to repeat a decision: read the decision records first.
- The status line is short and derived from the records: a table of stage, status, blocker,
  GPU-hours and next action, with pending approvals first. It names every server error, warning
  and failed job since the last status line.
