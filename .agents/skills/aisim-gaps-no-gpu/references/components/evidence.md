<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Evidence

Reference of [`aisim-gaps-no-gpu`](../../SKILL.md). Nothing is predicted here: this component
decides whether the records and the comparison can be read at all. Check it before reading any
number. It covers the truth audit ([rung 0](../ladder.md#rung-0-truth-audit)) and the
reproduction of the prediction.

## Patterns

| What you see | Likely cause | Next check |
|---|---|---|
| Exclusions `prediction_unsupported:<family or op>` | AISim does not support that op or family | not a fidelity gap: model support, in [`aisim-onboard-model-code`](../../../aisim-onboard-model-code/SKILL.md) |
| Exclusions `prediction_error:<message>` | the predictor failed | reproduce on CPU at the record's build and debug from the message |
| A record fails its schema, content-address or artifact check: the record check of an eval record, or `aisim data validate` on a truth manifest ([rung 0](../ladder.md#rung-0-truth-audit)), such as a `configuration identity hash mismatch` | a broken or edited record: its identity fields are not evidence | an eval record: rewrite it with the record writer ([eval records](../../../aisim-onboard-validate/references/evaluate.md)); a truth record: ask its producer for the original, or re-collect it; never edit either by hand |
| Record status `partial` or `failed` | an incomplete evaluation | read `status_reason`; its numbers are not the cell's accuracy |
| An E2E record does not state its host cost, or priced none | TTFT read without host cost | price host cost before reading TTFT ([host](host.md)) |
| A low scored fraction, or queries without performance data | coverage | which queries missed ([op](op.md), [fpm](fpm.md)); filling data is GPU work |
| The identity differs between layers or from the request (model revision, framework version, parallelism, precision), or a record is stale | the wrong records are paired | the truth audit; pair the cells again |
| Two evaluations of one cell disagree | different truth, predictions, population or arithmetic | [two evaluations disagree](#two-evaluations-disagree) |
| The prediction does not reproduce | a build, data revision or configuration difference | stop and report the difference; it is not a fidelity gap |
| A per-family or per-op reference disagrees on one GPU only | the reference attribution (GAP-035) | how the reference was built: family mapping, block boundaries |

## What served the prediction

| Measured input | When it was not collected for this deployment, AISim uses | Where to read what was used |
|---|---|---|
| Op latency | the published aisim-data tables at the pinned revision, then declared and earlier-version donors; a query outside coverage fails or falls back, labelled | `prediction_provenance`, `--detail source` |
| Whole-forward (FPM) profile | a published profile where one exists (`aisim perf-model fetch --list`); otherwise none | `prediction_provenance` (`data_version`, `data_identity`) |
| Host CPU overhead | nothing: there is no default yet, so replay prices no host cost and TTFT reads low on long prompts | `engine.tokenization` and `engine.extra_cpu_overhead` in the replay configuration |

- `prediction_provenance` in `prediction.json` gives, per worker role, the `estimator`,
  `timing_source`, `data_version` and `database_mode` that actually ran
  ([standard output](../../../../../docs/reference/cli.md#standard-output)). With
  `estimation_mode: auto`, AISim tries op-level, then FPM interpolation, then FPM regression, and
  can degrade a `SILICON` request to `HYBRID` over a missing linear-attention table
  ([selection and fallback](../../../../../docs/perf-model/configuration.md#selection-and-fallback)).
  Confirm that the estimator you analyze is the one that served.
- `prediction.json` names an FPM profile's revision (`data_version`). For operation data, check the
  run's `AISIM_DATASET` or the composed root's `.aisim-default-systems.json`. An offline run with
  no saved or selected source uses the shipped `op_latency_pin.json`. Host cost uses the shipped
  `host_cost_pin.json` or the run's `AISIM_HOST_COST_DATASET`. A local dataset or explicit systems
  root needs its own provenance. `aisim data status` lists cached revisions. A case-by-case
  reproduction at those revisions makes them reproduced at your pins
  ([claims](../../SKILL.md#claims)); otherwise label them inferred.
- `kv_cache_precision.<role>` gives the KV dtype the prediction used and its source; compare it
  with the dtype the server allocated.
- Note the data mode of every prediction in the classes that
  [the predictor](../../../aisim-onboard-validate/references/scoring.md#the-predictor) requires. A
  miss that sits only on donor, extrapolated or fallback predictions points at data, not at the
  model.

## Analysis checks

1. **Reproduce** at the prediction's identity (code path, code version, data pins, system spec) and
   compare case by case, not only the summary:
   - an eval record with a per-case predictor: the record check recomputes every case
     ([eval records](../../../aisim-onboard-validate/references/evaluate.md)), without
     `--attest-root`:

     ```bash
     python/aisim/.venv/bin/python .agents/skills/aisim-onboard-validate/scripts/check_eval_record.py \
       <record.json> --truth-root <dir> --predictor <predictor.py>
     ```

   - step records: rerun the step scorer on the same shards at the record's code version and data
     pins;
   - a replay: rerun it through the caller that produced it, at the stated AISim commit, with the
     data revisions pinned (`AISIM_DATASET`, the FPM profile revision;
     [default operation data](../../../../../docs/reference/cli.md#default-operation-data)).
     `aisim predict --stack engine -c <config> --format json --output-dir <dir>` prices only the
     host cost the config sets: it never reads host-cost data. A prediction that filled host cost
     from measured data
     (`prediction_to_replay_spec(config, cpu_overhead_endpoint=..., cpu_overhead_host_cpu=...)`,
     revision pinned with `AISIM_HOST_COST_DATASET`) reproduces only through that call, or with
     the filled `engine.tokenization` and `engine.extra_cpu_overhead` values written into the config
     ([measured CPU overhead](../../../../../docs/replay/engine/README.md#measured-cpu-overhead)).
2. **Rank groups (GAP-003).** Rebuild the attention and expert rank groups from the server's
   arguments and log: attention TP and DP, MoE TP and EP. Dimensions that share ranks do not
   multiply.
3. **Assumed values.** A value assumed for a setting the run did not record restores coverage, not
   accuracy: label it estimated and list it.
4. **Versions.** When the truth ran another framework version than the data, label the comparison
   cross-version. Older runtime data does not validate a newer runtime. The backend version that
   replay uses (`engine.backend_version`) follows
   [configure replay](../../../aisim-onboard-validate/references/scoring.md#configure-replay-from-the-servers-resolved-settings).
5. **Populations.** Held-out records only; a record marked diagnostic is in-sample. A verified
   status of one population does not carry over to another set of measurements that shares its
   keys.
6. **Pairing.** Requests and steps pair by identity. Batch means that agree do not replace
   per-request errors.

## Two evaluations disagree

Check in this order, and stop at the first difference:

1. The same truth values.
2. The predictions reproduced at the same build and data revisions.
3. The same population: membership, exclusions, warm-up window, seeds.
4. The same arithmetic: statistic, units, weighting, pooling.
5. Then a data-only against a code-only change: vary one of them at a time, on CPU.

## Clears when

Every eval record you read passes the record check
([eval records](../../../aisim-onboard-validate/references/evaluate.md)), every truth manifest
passes `aisim data validate` ([rung 0](../ladder.md#rung-0-truth-audit)), and no pattern in the
table above applies to the current records. That means no unsupported or failed prediction, no
`partial` or `failed` status, no identity mismatch or stale record, and no record that the
comparison needs is missing. Every E2E record whose TTFT you read states its host cost and priced
it ([host](host.md)). The scored fraction is at or above the minimum that the user or the approved
plan sets; without one, report the fraction. The prediction also reproduces case by case, the
truth audit finds no unexplained mismatch, and every exclusion is counted with its reason. A
pattern that only a measurement can clear (a capture, a collection or a re-run) stays in the gap
report as an evidence gap, with the record that would close it.

## Settling measurements (aisim-gaps-with-gpu)

- A re-collection of a point whose truth ran another runtime, other flags, another workload or
  another timing boundary than the one it claims.
