<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Speculative decoding cost models

Speculation adds draft operations and widens target verification. The performance model prices each iteration; the caller supplies the average number of accepted draft tokens to project that cost into service metrics. Acceptance is an input assumption, not a prediction from the cost model.

This package supports `ngram`, `eagle3`, `dflash`, `dspark`, `draft_model`, and `mtp`. Draft schemes require their checkpoint configuration; n-gram drafting has no draft network, weights, or KV cache. `dense_draft.py` contains shared draft geometry rather than a separate registered scheme.

## Configuration

Core SDK callers configure `ModelConfig(speculation=SpeculationConfig(...))`, which selects the scheme and its draft length:

```python
speculation = SpeculationConfig(kind="ngram", params={"num_speculative_tokens": 3})
```

With three draft tokens the target verifies four tokens per request. N-gram, EAGLE-3, and standalone-draft schemes use `num_speculative_tokens`; DFlash and DSpark use `num_draft_tokens`; MTP uses `depth`. N-gram requires `trigger_rate=1.0`; mixed drafted and draft-less rounds are rejected until weighted round costs are supported. The model exposes the resulting scheme and verification width. Model construction snapshots the speculation inputs; changing the caller's configuration requires building a new model.

Core timing APIs return iteration cost; applying accepted-token progress is the caller's responsibility. The scheme's `expected_progress(accepted_tokens)` gives the output tokens per iteration: with an illustrative acceptance assumption of `1.5`, the n-gram example above progresses 2.5 tokens per iteration, and an aggregate estimate takes that value as `decode_tokens_per_iteration` of `run_agg`.

Non-MTP schemes support `run_agg` and the `static`, `static_ctx`, and `static_gen` modes of `run_static`. MTP retains the existing `nextn` behavior. The unified `aisim predict` and `aisim recommend` commands do not acquire speculative configuration through this migration.

Standalone drafts support registry model families, including MoE, subject to their existing backend and performance-data coverage requirements. Draft TP defaults to target TP and can be set with `params.draft_tp_size`; expert TP follows draft TP, while the existing configuration resolver derives expert parallelism. Each draft step repeats the native generation graph, including composite operations, while reusing the same weights and prefill graph.

## Whole-forward FPM

The legacy `forward_model="fpm"` combination of target FPM timing and explicit OP draft operations is deprecated. Construction emits a warning when it retains draft operations, while existing timing remains available during migration. Pure OP speculative decoding remains supported; ordinary AR FPM and n-gram FPM verification without a draft network are outside this deprecation.

In the preserved hybrid route, target verification uses a whole-model FPM operation and draft operations remain explicit. At concurrency `c` and verification width `w`, the target query uses `c * w` tokens while retaining the total KV of `c` requests. Existing FPM model, system, backend, worker-role, and coverage requirements still apply. Plain MTP remains unsupported with this legacy FPM rewrite because the collected target curves do not include its draft-head cost.

Migrate to [Option 1: an ordinary non-SD FPM queried with `draft_length`, or Option 2: a measured complete SD-round profile](../../../../../../docs/perf-model/methods/whole-forward.md#hybrid-fpmop-deprecation-and-migration). Option 1 currently supports pure-decode prediction queries, and Option 2 requires its exact measured identity, timing coverage and observed resources. During the transition, preserve applicable OP draft estimates; explicitly use Option 1 when its query contract and STP coverage apply. `best_available` does not automatically substitute that approximation for unsupported speculative inputs. Removal depends on replacement readiness for affected callers and workloads, with no fixed date.

The operation schema changes to version 18; rebuild the native extension and recompile cached engine plans. Existing autoregressive defaults remain width one.

## Modeling limits

- Schemes that require draft query overrides are rejected before materialization. This includes DeepSeek-V4 DSpark with its sliding-window KV cap; dense DSpark without overrides remains supported.
- Host-side proposal lookup, sampling, and framework overhead are outside the operation graph.
- FPM verification maps onto autoregressive collection rows; it is not a measured wide-verification surface.
- Aggregate scheduling retains the source mean-field approximation. The upstream source documents errors at workloads below one full prefill per round.
- In op-level mixed estimates, draft prefill uses the same full-prefill amortization as target context attention, including draft compute operations. Its cost depends only on the prefill workload. Draft generation runs only for decode requests and uses the draft's own query width.
- Model-registry support does not guarantee backend/system performance coverage: unsupported operation graphs and missing required data fail explicitly, and composite overlap operations retain their existing refusal of a complete SOL decomposition.
- The attention model uses physical bounds without fitted calibration. Source accuracy numbers are historical measurements, not validation of this migration or a guarantee for another model or workload.

## Source

Adapted from [AIConfigurator PR #1563](https://github.com/ai-dynamo/aiconfigurator/pull/1563), pinned at [6290c161a354da5250c391bd43372b2e9c6f4a51](https://github.com/ai-dynamo/aiconfigurator/tree/6290c161a354da5250c391bd43372b2e9c6f4a51/aic-core/src/aiconfigurator_core/sdk/speculation). Original path: `aic-core/src/aisim_core/sdk/speculation/`. Copyright NVIDIA CORPORATION & AFFILIATES; Apache-2.0. AISim adaptations preserve current engine contracts and strengthen invalid-input handling. See the repository migration ledger for the complete path mapping.
