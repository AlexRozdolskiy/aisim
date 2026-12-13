<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S8 Close and promote

Places every kept file at its published home, scores again on the published pins, harvests the
campaign's knowledge, and removes campaign storage. The publication rules (gates, scrubbing,
catalog checks, serialized publishers, guard code, third-party truth) are in
[`aisim-dev-publish-aisim-data`](../../aisim-dev-publish-aisim-data/SKILL.md); this card adds the
campaign order and approvals. Card shape and the loop around it:
[the stage loop](../SKILL.md#the-stage-loop).

Until S8 nothing reaches a dataset repository, with one exception: the owner may approve one
stage's files early through a `promotion` approval on a promotion plan limited to those files,
which then follows steps 2 to 8 of this card for those files only. Every other file entry waits
for S8.

## Inputs

- S7 `done`: reports approved, records checked at the kept build.
- The file entries of campaign storage ([files](records.md#files)).
- Every Finding, cause and decision of the campaign.
- The dataset repositories the owner named at S0, and each repository's README (its write rules).

## Steps

1. Write the S8 enter record.
2. **Plan the promotion**: one line per file entry, with its action and target, stored next to
   the campaign records. Take the plan's SHA-256.
   - `publish`, with the target path that `aisim-dev-publish-aisim-data` gives for its kind, in
     the repository the owner named. Every record an experiment cites, baselines and `not_kept`
     attempts included, is `publish`. A record's side files go with their record.
   - Third-party truth, and the records that score it, follow the publication skill's license rule
     to the place the owner names.
   - A benchmark output is `publish` only when the owner names it in the approval, and `discard`
     otherwise, even when an experiment cites it.
   - `delete` for every raw file, processed first. Raw files are never published.
   - `discard` for any other file only when no experiment cites it.
3. **Run the publication gates** of
   [`aisim-dev-publish-aisim-data`](../../aisim-dev-publish-aisim-data/SKILL.md) on the candidate
   tree at the kept build, including its record checks and the scrub before the first commit to
   any public repository.
4. **Request `promotion`** on the campaign, on the promotion plan's SHA-256: "Promote per the
   promotion plan (file and SHA-256), naming <benchmark outputs, if any>?" Wait.
5. **Apply and publish**, per dataset repository, as its README and
   `aisim-dev-publish-aisim-data` say: upload, then check what landed. A dataset PR counts only
   once it is merged into the dataset's main branch. A pin to a revision that never reached that
   branch is an owner `decision`: ask how to fix it, and change neither the dataset repository nor
   the pin outside the approved plan and step 6.
6. **The owner sets the sources.** Request a `decision`: "Set sources = <repo>@<40-hex>, ...?"
   Wait. Then the main AISim PR raises its data pins to the same revisions, as
   [raise a pin](../../aisim-dev-publish-aisim-data/SKILL.md#6-raise-a-pin) says; in a campaign
   that change rides in the main PR the plan names.
7. **Refresh** the coverage catalog at the new sources, as in S0.
8. **Settle every file entry**, in this order: `published` (with the published id or URL) for
   each publish line; `deleted` for each raw file, processed first; `discarded` for each planned
   discard: every benchmark output the approval does not name, and any other file that no
   experiment cites.
9. **Harvest the knowledge** from Findings, causes and decisions:
   - Each cause whose confidence ended `supported` or `confirmed` extends an entry of the
     [cause catalog](../../aisim-gaps-no-gpu/references/gap-causes.md) of
     [`aisim-gaps-no-gpu`](../../aisim-gaps-no-gpu/SKILL.md), or takes the next free id, in the
     catalog's own entry format and status words, with no internal paths or ids. Its outcome is
     `mitigated` for a kept fix; it becomes `verified` only after the owner accepted the result on
     held-out evidence, never on [in-sample points](records.md#derived-views) alone.
   - Each lesson (what went wrong, its cost, the rule or check that now prevents it) becomes a row
     in [lessons](lessons.md).
   - Open both as one draft AISim PR, the close-out knowledge PR the plan names. It is the only
     way the campaign's new or changed causes reach the catalog. Only the owner merges it: no
     agent marks it ready or merges it.
10. **Score again at the published pins.** The pin bump made a new code version. Open a `reeval`
    experiment with only reported rules and a GPU-hour cap of zero, and record its change (the new
    code version, the published data pins and the bumped source revisions) before any record.
    Score again every scope that was scored on a local data root and list the new records on the
    experiment. Check each new record as S7-2 does, with the predictor built at the new code
    version (recompute where a per-case predictor exists, otherwise the load and content-hash
    check), before you decide the experiment `kept`. Re-scored records written as new files need a
    revised promotion plan that keeps every earlier line and adds the new ones (one plan per
    campaign), taken through steps 2 to 8 again.
11. **Seal the ledger.** After the last write to campaign storage, when every file entry is
    settled, write one record that lists every file entry with its SHA-256 and final state.
12. Evaluate S8-1 to S8-6, then write the exit record. Then request `promotion` on the S8 exit
    digest and a `decision` to close the campaign. Wait.
13. **Close.** Confirm that the sealed ledger matches the file entries. Then check the campaign
    records as a whole, as they will stand once campaign storage is gone: the plan has every field
    of [plan contents](stage-0-plan.md#plan-contents); every record has the
    [fields of every record](records.md#fields-of-every-record) and those of its
    [type](records.md#record-types); every id a record cites exists; every file entry resolves
    through its sealed state (a published entry by its published id or URL, a deleted or
    discarded one by its SHA-256); and every durable reference follows the
    [raw-file rule](records.md#raw-files-and-findings). Fix each problem with a new record that
    names the one it supersedes, and check again until none is left. Keep campaign storage until
    both checks are clean, then remove it. The plan, the promotion plan, records, reports, rule
    files and the sealed ledger stay for good.

## Exit criteria

- **S8-1** The promotion plan has one line per file entry, and an owner `promotion` approval holds
  for its SHA-256.
- **S8-2** The candidate tree passes the publication gates for its target, the public disclosure
  check included for a public repository, at the kept build.
- **S8-3** Every publish line is at its target on the dataset's main branch: each changed file was
  downloaded again from that commit and its SHA-256 matches.
- **S8-4** An owner decision sets the sources to the published revisions, and the main AISim PR
  pins the same revisions.
- **S8-5** The re-score experiment at the published pins is decided, and each of its records
  passed the record check of S7-2 first.
- **S8-6** Every file entry is `published`, `deleted` or `discarded`; the ledger is sealed; the
  close-out knowledge PR with the catalog entries and lesson rows is open as a draft.

## Approvals

Owner `promotion` on each promotion plan's SHA-256 before publishing; a `decision` that sets the
sources; `promotion` on the S8 exit digest; and a `decision` that closes the campaign.

## Outputs

Published revisions, `final` verdicts at the published pins, the sealed ledger, the close-out
knowledge PR, and campaign storage removed last.

## Rules

- A data pin to a revision that never reached the dataset's main branch is fixed, through the
  owner `decision` of step 5, before the main AISim PR leaves draft (`pr_ready`). A pin raised
  after `pr_ready` (step 6) is fixed the same way before the owner merges the PR.
- Lesson rows and catalog entries are public text: scrub them like data, as
  `aisim-dev-publish-aisim-data` says, before the knowledge PR's first commit.
