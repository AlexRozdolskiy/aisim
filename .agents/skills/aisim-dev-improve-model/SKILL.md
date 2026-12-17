---
name: aisim-dev-improve-model
description: Improve an existing AISim performance model when measured and predicted timings, capacity or replay outcomes disagree. Use for requested code fixes and regression coverage after diagnosing a prediction gap. For analysis alone use aisim-gaps-no-gpu. For new model support use aisim-onboard.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, prediction, regression, accuracy]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Improve an existing performance model

Start from the case that disagrees. End with an isolated change, a test that
fails on the old behavior and a matched comparison against measured truth.
Use the repository root for the commands below.

## Establish what is wrong

1. Read the [repository rules](../../../AGENTS.md) and the
   [performance model contract](../../../python/aisim/.claude/rules/perfmodel-api.md).
   For an unexplained discrepancy, start with the
   [offline gap report](../aisim-gaps-no-gpu/SKILL.md). An analysis request
   alone ends at the report. Stay within the requested scope for code edits,
   GPU runs, uploads and PRs.
2. Record the baseline revision, data pins, selected estimator, actual backend
   and hardware, per-rank layout, precision, graph policy, cache state, input
   distribution, seed and timed region where known. Check the effective
   serving settings against replay. Correct mismatched inputs before using a
   timing gap as evidence for a model change. Keep unknowns visible.
3. Freeze the measured cases and partition by workload before choosing a fix.
   A probe that suggested the fix is diagnostic. Keep calibration and unseen
   workloads separate. If no independent measurements exist, report that
   limitation and keep the result diagnostic.

## Trace the path from input to output

```bash
python scripts/dev/doctor.py --json
python scripts/dev/model_change.py locate --model Qwen3.8-Flash-Next --backend sglang --json
```

Substitute the model and backend under investigation. Review the doctor's
warnings about skipped fixtures or missing systems data. Check the
[development guide](../../../DEVELOPMENT.md) before rebuilding the native
extension. An import check cannot detect every stale binary. The
[locator](../../../scripts/dev/model_change.md) gives source candidates.
Confirm the dispatch at the actual caller.

| Symptom | First comparison | Change only after checking |
| --- | --- | --- |
| Missing cost at one speculative depth | Same hardware, TP, lane, state type and active requests at measured depths | Exact cell lookup, fallback provenance and the no-cell case |
| KV pool too large | Logged blocks per rank versus the capacity estimate at the same depth | State reservations, measured overrides and graph headroom |
| Decode slows for mixed contexts | Short-only control and one long request on both sides of the batch boundary | Per-rank lengths, graph padding and whether measured indexer rows already cover the batch |
| Step time agrees but serving misses | Uncached tokens per request, evictions and queue time | Replay and cache behavior before changing operator timing |

## Make the smallest testable change

- Derive one expected value independently from the hypothesis. Add a boundary
  case and an unaffected control. Demonstrate the failing baseline where
  possible. A fixed constant chosen solely to match the observed gap needs
  independent justification.
- Keep timing math in the Rust oracle. Follow the typed configuration through
  the SDK, compiled engine, replay and serialization where affected. Respect
  the [parity rules](../../../python/aisim/.claude/rules/rust-core/parity.md).
  Preserve measured paths and label new estimates. Rebuild after a Rust edit.
- Preview the [change-based test plan](../../../scripts/dev/model_change.md).
  For a stack, set `BASE` to the parent branch. Inspect unknown paths and add
  the required checks manually. Use `--run` only on a trusted checkout.

```bash
python scripts/dev/model_change.py test --changed --base "$BASE" --json
```

## Check the numerical result

Produce baseline and candidate exports from their respective builds while
holding other inputs fixed. See the [input format](../../../scripts/dev/compare_predictions.md)
or [paired diagnostic records](../../../scripts/dev/export_diagnostics.md).
Use matching units. Two files with different coverage do not establish an
improvement.

```bash
python scripts/dev/compare_predictions.py --truth truth.json \
  --baseline baseline.json --candidate candidate.json --json
```

Inspect the worst changes in each split and report sample counts, relative
errors and changes in percentage points. An average can hide a regression.
Use a regression limit only when its value has an agreed basis. For a durable
[regression case](../../../scripts/dev/regression_cases.md) document the
selection threshold and allowed loss, then check a fresh prediction export.
Keep the independent holdout out of the fixture. A stored export comparison
supplements the executable model tests.

## Prepare review

Report the causal hypothesis, measured and derived values, the changed code
path, excluded cases, before and after errors, exact test commands and skips.
Identify whether the change affects predictions, actual serving behavior or
only evidence. For a full worked handoff see the
[diagnostic example](../../../scripts/dev/export_diagnostics.md#try-the-workflow-offline).

Use the [publication guide](../aisim-dev-publish-aisim-data/SKILL.md) for data
changes. Run the [public preflight](../../../python/aisim/src/aisim_core/data/README.md)
against complete snapshots and report inherited findings separately. An
incomplete comparison or zero applicable records cannot establish public
readiness. Review the intended files, commit messages and PR text for private
identifiers before publication.
