<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# MoE workload sampling

The collector's [`helper.py`](../../../python/aisim/collector/helper.py)
builds expert-load quotas and token assignments for synthetic MoE measurements.
Persist the selected workload distribution with the table identity; it changes
kernel efficiency and must not be inferred from a precision label.

The `distribution` column of `moe_perf` takes these values:

| Value | Router input | Declared by |
|---|---|---|
| `balanced` | One deterministic routing that spreads the slots evenly | The shared MoE grid |
| `power_law_<alpha>` | Five draws of [power-law quotas](#parameters-and-quota-generation) | The shared MoE grid (`1.01`, `1.2`) |
| `zipf_<s>` | Five draws of [Zipf routing](#zipf-routing) | A model row's `model_sweeps` (`1.04` for Qwen3.8-Flash-Next) |

The SGLang MoE collector raises on any other routing name, before it builds the
layer. Only SGLang draws `zipf`: `collector/skips.py` leaves `zipf` cases out of
the TRT-LLM and vLLM MoE plans.

## Parameters and quota generation

Let `T` be source tokens, `E` experts, `K` selected experts per token, and `EP`
expert-parallel ranks. Valid routing assigns exactly `T*K` expert slots, with
no expert receiving more than `T` tokens and no token selecting an expert twice.
Experts are placed in contiguous groups of `E/EP`.

`sample_power_law` samples bounded positive weights using a uniform `u`:

```text
alpha != 1: x = ((xmax**(1-alpha) - xmin**(1-alpha))*u + xmin**(1-alpha))**(1/(1-alpha))
alpha == 1: x = xmin * exp(u * log(xmax/xmin))
```

The caller normalizes weights to `T*K`, rounds integer quotas, caps each at `T`,
and redistributes overflow and rounding residuals in rank-round-robin order.
The busiest contiguous rank is swapped with rank zero so single-rank compute
measurements exercise the bottleneck. `alpha=0` in the benchmark's distribution
selection uses balanced routing; it is distinct from sampling a bounded uniform
weight distribution. Positive alpha, including exactly 1, remains stochastic.
Model defaults such as `power_law_1.01` or `power_law_1.2` are synthetic workload
choices, not measured routing histograms or universal model properties.

![Illustrative sampled weight distributions](assets/power_law_comparison.png)

## Token assignment

The current `_assign_experts_from_counts` sorts experts by descending quota,
expands each expert ID by its count, then reshapes the flat vector to `(K,T)`
and transposes it to `(T,K)`. The cap `quota <= T` keeps one expert's contiguous
run from appearing twice at the same token position. Quotas are preserved.
Sorting and output materialization cost work; this is not a constant-time or
`O(E)` total computation independent of token count.

These retained illustrations explain assignment order and layout; the helper
source above defines the current algorithm:

![Assignment layout](assets/token_assignment.png)
![Sorted-expert assignment comparison](assets/token_assignment_sorted.png)

The [DeepEP-LL communication model](../methods/deepep-ll.md) shares quota
semantics but intentionally uses randomized exact-quota assignments to model
source/destination endpoint contention. Do not substitute the deterministic
compute assignment for that Monte Carlo routing or assume identical seeds
produce identical streams across Rust and PyTorch.

## Zipf routing

`zipf_topk_ids` draws routing whose distinct experts per rank match serving,
where the power-law quotas overstate them. Each draw gives the `E` experts the
popularity `rank**-s` in a fresh random order. Every token selects `K` distinct
experts by sampling without replacement in proportion to popularity
(Plackett-Luce, computed as a Gumbel top-k), independently of the other tokens.
No quota is fixed in advance, so the number of distinct experts a rank holds
varies from draw to draw. At 4 to 64 tokens the Triton and FlashInfer TRT-LLM
MoE kernels are bound by expert-weight reads, so their time follows that count.
The router logits are the softmax over the one-hot top-k map, as for
`power_law_logits_v3`. The case carries `s` in its `power_law_alpha` field.

The busiest contiguous rank is swapped with rank zero, as for power-law quotas,
so that single-rank measurements exercise the bottleneck. The busiest rank holds
the most distinct experts; ties go to the most token slots, then to the lowest
rank. At 32 tokens, 512 experts, top-10 and `s = 1.04`, rank zero then holds
75.1 distinct experts at EP2, against 71.0 on a typical rank. At EP4 it holds
40.8, against 35.5.

All draws of one token point come from one CPU `torch.Generator`, seeded with
`ZIPF_ROUTING_SEED` plus the token count (`zipf_routing_generator`). The timed
draws of a point take that generator's stream in order, so a row's routing
depends only on its case and token count. The seed is neither a row column nor
a case field: it is a constant of the collector source, which `collector_hash`
in `collection_meta.yaml` covers.

`s = 1.04` was fitted to SGLang 0.5.23 serving's expert-distribution recorder
for the Qwen3.8-Flash-Next MTP target-verify forward. Serving's busiest rank
matches the busiest-rank convention. The source, the method, the fit, serving's
busiest-rank counts and an H200 smoke run are in
`aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-moe-zipf-routing/`
(internal dataset `ai-dynamo/aisim-data-internal`, revision `e3c3f8a6`).

The fit covers 4 to 56 tokens of serving's recorder (the 1- and 2-token points
sit below it). The `zipf_verify` sweep runs to 256 tokens (the 64-request
verify graphs) and on to 512 tokens (128 requests, for deployments whose
verify forwards reach 96 or 128 requests): its rows from 60 tokens up
extend the same draw beyond that evidence, with no serving check yet. In the
fitted range Zipf's largest per-expert load is about twice serving's. The
kernels follow the distinct count at 4 to 64 tokens, so that does not move
those rows; at 72 to 512 tokens, where a kernel's time may start to follow the
largest load, it is not checked.

The draw is Qwen3.8-Flash-Next's verify fit, not a property of other models. A
model row opts into it through `model_sweeps`
([`cases/README.md`](../../../python/aisim/collector/cases/README.md)).

### Consumer lookup

The MoE table ([`moe.rs`](../../../crates/core/src/perfmodel/perf_database/moe.rs))
keys `distribution` by its exact string; Python reaches it through the same
Rust table. The fallback depends on what the table holds for the quant mode:

- **No rows of the requested distribution:** the lookup silently uses
  `uniform` instead. That value exists only in legacy tables, since the
  collector writes `balanced`. With no `uniform` rows, the slice is missing.
  A `zipf_<s>` distribution never falls back: its slice is missing.
- **Rows of the distribution, but not for the queried shape:** the slice is
  missing, with no fallback to another distribution.

A missing slice raises under SILICON; HYBRID prices it empirically, except a
`zipf_<s>` slice, which raises under HYBRID too and makes the forward-pass
model not ready at construction
([Qwen3.8-Flash-Next](../models/qwen38-flash-next.md#moe-routing-of-the-verify-forward)). The
[DeepEP-LL communication model](../methods/deepep-ll.md#9-monte-carlo-routing-model)
does not sample `zipf_<s>` and treats it as an unknown name.

## Validation

Check the exact quota sum, nonnegative integer quotas bounded by `T`, `(T,K)`
assignment shape, unique experts within each token, and reconstructed expert
counts. Check busiest-rank placement separately from token assignment. Retain
the random seed and distribution in collection evidence. `AIC_DEBUG=1` prints
quota details from the common helper; other operation debug controls have their
own scope. EPLB changes placement/replication and needs its explicit collector
and consumer contract rather than relabeling ordinary power-law data.
