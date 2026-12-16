<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Op timing

Reference of [`aisim-gaps-no-gpu`](../../SKILL.md). What AISim predicts here: the kernel time of
each operation family, from the op-latency tables of the pinned aisim-data revision and their
interpolation. When the target's own rows are missing, the resolver serves declared donors,
earlier versions or cross-backend rows
([donor channels](../../../aisim-onboard-op-data-collect/references/reuse-audit.md#donor-channels-how-aisim-resolves-a-table-today)).
A query outside coverage fails or falls back, labelled.

## Patterns

| What you see | Likely cause | Next check |
|---|---|---|
| One family owns the step error (per-family records), or one family's rows look off | that family's data, coverage or kernel identity | [follow the selected rows](#follow-the-selected-rows), starting with the family's worst case |
| A prediction spike at one shape with no counterpart in serving | an anomalous table row (GAP-012) | the neighboring rows, repetitions and collection conditions of that row |
| The error jumps between two adjacent batch sizes with no workload change | the grid straddles a kernel-regime switch (GAP-031) | the serving kernel's launch rule at the pinned version; which grid points bracket the query |
| One large GEMM, such as the LM head, is over-priced everywhere | a shape outside the collected grid, priced by holding the utilization of a smaller shape (GAP-033) | whether the exact (n, k) is in the table |
| Predictions grow beyond the collected domain of a variant while serving stays flat | extrapolation charges work that the variant does not do (GAP-020) | the variant's work ledger and the coverage the query selected |
| Shape and dtype match, time does not | kernel identity (GAP-013), or an untuned benchmark (GAP-019) | serving's selected kernel against the row's kernel identity; whether the collector autotunes |
| A row is flat across token counts while serving grows with them | a precision or kernel-class mismatch (GAP-001) | the effective compute precision of each op |
| MoE at verify or draft-extend token counts is over-priced | the routing distribution differs from serving's (GAP-034) | the table's routing distribution against the deployment's |
| Speculative verification is priced as many one-token requests | the query width collapsed (GAP-029) | how replay packs verify work ([engine replay timing](../../../../../docs/perf-model/configuration.md#engine-replay-timing)) |
| New data did not move a GPU's predictions | that GPU's data was not re-collected, or the new data is not read | whether the new data has rows for that GPU; the data version selected and its rows |

## Follow the selected rows

1. **Read the selected rows.** `estimate_forward_pass_detailed(metrics_by_rank)` returns each
   rank's operations with their latency, `source` and `details`; `static_phase_diagnostics(...)`
   does the same for one phase shape; `aisim predict ... --detail time,source --format json` does
   it for a replay
   ([static phase diagnostics](../../../../../docs/perf-model/api/python.md#static-phase-diagnostics),
   [prediction details](../../../../../docs/reference/cli.md#prediction-details)).
2. **Follow the exact rows, not the table file name.** Check the operation composition,
   dimensions, kernel, dtype, lookup and interpolation, timing method and data quality. Check that
   the rows cover the query's phase and shape: rows measured at one token per request do not price
   multi-token prefill, and version priority can select such a lane.
3. **Find the channel.** Load the database with
   `aisim_core.sdk.perf_database.get_database(system, backend, version, shared_layer=False)` (the
   primary rows alone) and with the default shared layer. A query that a donor or an earlier
   version answers is not proof that the kernel matches.
4. **Read the collector behind the row** (`python/aisim/collector/<framework>/`): its compute
   precision, graph or eager timing, the timed region, and whether one timing loop covers several
   ops or iterations and divides.
5. **Compare coordinates with the grid.** Place the workload's actual tokens, batch sizes and
   context lengths on the table's grid. Outside it, the utilization of the nearest measured shape
   is held
   ([empirical utilization](../../../../../docs/perf-model/methods/op-level.md#empirical-utilization-and-transfers)).
   Report the share of queries priced that way as unmeasured.
6. **For a data refresh,** split results by GPU and by the data version actually selected. For
   each GPU, check that its data was re-collected and that prediction reads it. The newest code or
   an omitted version does not prove that the new data is read. An omitted
   `engine.backend_version` selects that GPU's `current` slot, the newest completed full
   collection, so rows that landed only in a newer version are not read
   ([backend versions](../../../../../docs/replay/engine/README.md#backend-versions)). Query the
   exact version and confirm the rows.

## Rules

- Keep the correct quantization and kernel, even when a mismatched profile scores better. Never
  relabel rows to another precision, kernel or version to restore coverage.
- Never smooth, delete or replace a measurement to improve a score. A narrow spike is a data
  question for a remeasurement.

## Clears when

The selected rows match serving's kernel identity, dtype, graph mode and phase; the queries lie in
measured coverage; and, with per-family records, the family's difference is small against the step
error.

## Settling measurements (aisim-gaps-with-gpu)

- The rows checked against serving's exclusive kernel time at the real shapes, from one trace.
- A remeasurement of the exact shape and kernel, or grid points on both sides of a regime switch.
- Rows that are missing: op collection
  ([`aisim-onboard-op-data-collect`](../../../aisim-onboard-op-data-collect/SKILL.md)).
