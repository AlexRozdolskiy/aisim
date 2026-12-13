<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S7 Reports and records

The owner reads one short report per layer the cells expect: step and end-to-end. Every number
traces to verdicts at the kept build and to records checked at that build. Card shape and the
loop around it: [the stage loop](../SKILL.md#the-stage-loop).

## Inputs

- S4, S5 and S6 `done` (or S6 stopped with its reports) at the kept build.
- The verdicts derived at the kept build ([derived views](records.md#derived-views)) and every
  experiment a report includes.
- Skip when: the owner approved the reports for the current kept build, and no included
  experiment or record changed since.

## Steps

1. Write the S7 enter record.
2. **Check every cited record at the kept build**, as
   [evaluate](../../aisim-onboard-validate/references/evaluate.md) says, with the predictor built
   at the kept code version. Where a record has a per-case predictor, recompute and verify it, and
   record the verified copy as a record file; the reports cite the verified record ids. A record
   without one (step records from the writer, records from a whole replay) gets the load and
   content-hash check, and the report says it was not recomputed. Verdicts become `final` only
   after this check and the review check of step 3 ([derived views](records.md#derived-views)).
3. **Confirm review status.** Every experiment a report includes has finished its review. No
   report goes out while an included experiment is unreviewed.
4. **Write each report** for a three-minute read, tables first and caveats first. Numbers come
   from the verdicts derived after step 2, never from a file copied by hand.
5. Store each report next to the campaign records and take its SHA-256.
6. Evaluate S7-1 to S7-6, then write the exit record.
7. After the exit, request `report` for each report that exists and `pr_ready` for the main PR
   ("Take the main PR out of draft?"), all on the exit digest. Wait.

### Step report

| Field | Content |
|---|---|
| Table | per cell and phase: the value of each gate metric with its standard error, the pass line, the verdict, and the attempt budget used |
| Labels | statistic (mean or worst step), held-out set, kept build, data pins, record ids, `provisional` or `final` |
| Closest calls | results within the plan's close-call margin of their pass line |
| Review status | per experiment: reviewer, outcome, claims withdrawn |
| Caveats | S1 runtime caveats, unmeasured values, known limits |
| Not verified | what was not run |

### E2E report

| Field | Content |
|---|---|
| Table | per point: each gate metric for TTFT and TPOT with its bootstrap standard error, the pass line and the verdict |
| Counts | points within the pass line out of the total, per gate and metric; the worst points named |
| Host cost | results with and without host cost; which points were in-sample for a host-cost coefficient |
| In-sample | the points the fixes were developed on or selected by ([in-sample points](records.md#derived-views)): "none", their list, or "all points"; the table labels each `in-sample`, and each count says how many of its points are in-sample |
| Labels | kept build, data pins, truth revision, replay configuration hash, timing boundary |
| Review status and caveats | as in the step report |

### Accuracy per PR

Optional: when kept changes ship in several PRs and the owner asks what each PR did. Numbers of
the combined kept build say nothing about any PR alone. A PR ladder scores the same points at one
build per PR. That gives each PR the before/after numbers that
[REVIEW.md](../../../../REVIEW.md#product-invariants) asks of a changed answer; its experiments'
Findings and causes explain them.

1. **Pin one base**: a commit of the target branch before the first PR. The branch moves, so
   cherry-pick the PRs onto the base, or follow the branch's first-parent merges with unrelated
   commits as a step of their own.
2. **Add one PR per step**, in merge order (for open PRs, the order the owner sets), at the PR
   head SHA the step records. The [PR links](records.md#pr-links) say which experiments' changes
   each step carries. Then build the top step without each PR in turn (leave-one-out); without the
   last PR, that is the step before the top. A PR whose in-order and leave-one-out shifts differ
   interacts with another: show both.
3. **Fix the truth and inputs.** Every code step scores the same cells and points, with the kept
   build's data pins and the S5 baseline's truth revision and replay inputs. A truth correction, or
   a change to the replay inputs, is a step of its own after the last code step, labelled as such
   and credited to no PR.
4. **Reproduce the report.** The final step (the truth or input step if there is one, else the top
   code step) must reproduce this report's numbers at the kept build. Where it does not, the report
   states each difference with its explanation.
5. **Shifts, not counts.** Per point and statistic, report the change in signed error from the
   step before, with a bootstrap standard error that resamples the same requests for both builds.
   Near a pass line, a count of passing points can move on noise alone. A step that cannot replay
   a point, such as a base without the model, reports it as not predicted.
6. **Records.** Every step, leave-one-out builds and the truth or input step included, is a
   `pr_ladder` experiment that names no gap and uses no budget: reported rules only, a GPU-hour cap
   of 0, its build and sources on `exp.change` before any record, and its records on
   `exp.records`. A step that repeats another's build and sources reuses that experiment. It is
   decided `kept` when its results stand, and never defines the kept build or a verdict. Its
   numbers keep the `in-sample` label of their points, and a step whose PR has only inferred links
   says `inferred`.

## Report rules

- Use only the verdict words of [derived views](records.md#derived-views), or "measured, no
  threshold" for a scope the plan gives no gate. Never invent a pass. A `stale` result is scored
  again, never reported as `pass` or `fail`.
- Check that the experiments listing the S4 and S5 records at one code version carry the same op
  or fpm data pins on `exp.change` (S5 adds the host-cost pin): two pin sets for one build mean
  one layer was scored on other data. Records join experiments through `exp.records`, never by
  their own pins ([pins](records.md#pins)).
- Keep apart the separate claims that [`aisim-onboard`](../../aisim-onboard/SKILL.md) names: a
  number for one claim is not evidence for another.
- **In-sample is never held-out.** The fixes, kept or not, were developed on or selected by the
  [in-sample points](records.md#derived-views), so their scores are in-sample. Label each one
  `in-sample` in the report and in every Finding that carries its numbers, and make no held-out
  claim from it. When every point is in-sample, say so above the table.
- Never edit a record to change a report. A record that fails its checks is written again, as
  [`aisim-onboard-validate`](../../aisim-onboard-validate/SKILL.md) says.

## Exit criteria

- **S7-1** The step report (when a cell expects step results) and the end-to-end report (when a
  cell expects end-to-end results) exist, and every gate scope in them cites verdicts and record
  ids that resolve in the campaign records.
- **S7-2** Every record a report cites passes the record check at the kept build: where a per-case
  predictor exists, recomputing with the predictor built at the kept code version agrees with the
  record; otherwise the record loads under its content hash and the report says it was not
  recomputed.
- **S7-3** Every cited record carries the GPU time of its jobs with its authority, as
  [GPU time](../../aisim-onboard/references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record)
  gives it, or says that the time is unknown and why; the record check reports no GPU-time error.
- **S7-4** Every experiment a report includes has a finished review.
- **S7-5** The end-to-end report labels `in-sample` every point that the
  [in-sample points](records.md#derived-views) view derives from the records, and makes no
  held-out claim from any of them.
- **S7-6** When a report includes a PR ladder, its final step reproduces the report's numbers at
  the kept build, or the report states each difference with its explanation; every step whose PR
  has only inferred links says `inferred`. Without a ladder, `n/a`.

## Approvals

Owner `report` for each report and `pr_ready` for the main PR, on the S7 exit digest. If a review
changes a number or a claim after an approval, tell the owner at once and run S7 again.

## Outputs

The step and end-to-end reports, the checked records (verified copies where a per-case predictor
exists) and `final` verdicts.
