<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Speculative decoding

Prediction Replay accepts the following speculative-decoding inputs. Select
one input; `engine.speculation` cannot be combined with `engine.nextn` or
`engine.nextn_accepted`.

| Input | Drafts from | Configure with |
| --- | --- | --- |
| [Prompt lookup (ngram)](#prompt-lookup-ngram) | Earlier tokens of the request | `engine.speculation` |
| [Registered speculative schemes](#registered-schemes) | The selected scheme's draft head or checkpoint | `engine.speculation` with `params` and `expected_accepted_tokens` |
| [MTP / EAGLE](#mtp) | A draft head of the model | `engine.nextn`, `engine.nextn_accepted` |

In each case you provide how often draft tokens are accepted. That rate
depends on the workload, so Replay does not predict it. Each decode round then
emits a sampled number of tokens. The selected cost model prices the configured
verification round, including draft operations for schemes that model them.

## Speculation fields

| Knob | Default | Recommend | Rules |
|---|---|---|---|
| `engine.speculation` | Unset (off) | Fixed ngram or MTP depth choices | Ngram block or registered-scheme block below. Rejected together with `nextn` or `nextn_accepted`; omit it to disable speculation. |
| `engine.speculation.kind` | Required | Fixed ngram or MTP depth choices | `ngram` for prompt lookup; registered schemes include `mtp`, `eagle3`, `dflash`, `dspark`, and `draft_model`, subject to model/backend and replay limits below. Only `mtp` supports the scoped G2 composition below. |
| `engine.speculation.depth.choices` | Required for an MTP depth search | Searched | Unique integers from 0 to 7. Zero disables speculation. A fitted snapshot requires a single choice equal to its saved depth. |
| `engine.speculation.params` | `{}` | Rejected | Scheme-specific cost parameters. MTP accepts 1–7 draft tokens. Other replay schemes accept 1–5 and EAGLE requires a chain. |
| `engine.speculation.draft_model_path` | Unset | Rejected | Draft checkpoint path or model ID, when required by the scheme. |
| `engine.speculation.draft_config` | Unset | Rejected | Resolved draft geometry retained with the cost identity. See the [cost configuration](../../perf-model/configuration.md#speculative-decoding-configuration) for checkpoint requirements. |
| `engine.speculation.expected_accepted_tokens` | Required for registered-scheme input | Rejected | Expected accepted draft tokens per round, excluding the base token, in `[0, resolved draft depth]`. |
| `engine.speculation.num_speculative_tokens` | Required for flat ngram input | fixed | Integer from 1 to 5. |
| `engine.speculation.acceptance_rates` | Required for ngram and MTP depth search. Optional for MTP prediction. | fixed | One conditional acceptance probability per draft position, each in `[0, 1]`. A depth search supplies rates through its largest depth. |
| `engine.speculation.seed` | `42` | fixed | Unsigned 64-bit sampling seed. |
| `engine.speculation.disable_eagle_block_drop` | `false` | Fixed for MTP | Registered schemes only. Prefix-cache hits keep their last matched block; see [prefix caching](#prefix-caching). |
| `engine.nextn` | `0` (off) | fixed | MTP/EAGLE draft tokens, 0 to 5. For a measured SD-round FPM profile, must equal its recorded draft depth. AFD decode communication also uses the model’s MTP work scale. |
| `engine.nextn_accepted` | Unset | fixed | Required when `nextn > 0`. Expected accepted **draft** tokens per round, excluding the base token, in `[0, nextn]`. |
| `engine.nextn_acceptance_sampling` | `independent` | Rejected | How rounds draw the accepted count from `nextn_accepted`: `independent` (each attention-DP rank samples its own seeded stream) or `trtllm_forced` (TensorRT-LLM's forced acceptance, identical on every rank). `trtllm_forced` requires `backend: trtllm`, `nextn > 0` and `nextn_accepted`, and rejects `engine.speculation` and AFD. See [TensorRT-LLM forced acceptance](#trtllm-forced-acceptance). |

`recommend` retains the flat ngram and legacy `nextn` inputs, fixed for every
candidate. [MTP depth choices](../../sweeper/search-space.md#mtp-draft-depth) compare positive depths and an optional depth-zero baseline in one search.

## Registered schemes

The prediction `engine.speculation` block combines the existing
[canonical cost configuration](../../perf-model/configuration.md#speculative-decoding-configuration)
with a workload acceptance assumption and a sampling seed. For example, merge
this fragment into an aggregated prediction for a supported model:

```yaml
engine:
  speculation:
    kind: mtp
    params: {depth: 3}
    expected_accepted_tokens: 1.5
    seed: 42
  workers:
    aggregated:
      kv_cache:
        capacity: {type: fixed, blocks: 4096}
```

The block count is illustrative: supply the target KV capacity available after
reserving memory for the selected draft weights and draft KV cache. Every
configured language-worker role requires explicit fixed capacity for a generic
scheme, including MTP configured through this block. Replay does not infer that
capacity. Legacy `nextn` and flat ngram keep their existing capacity paths.

For a full draft-ready round, `expected_accepted_tokens: 1.5` means one draft
token is always accepted and a second is accepted with probability 0.5, before
clipping to the remaining output length. The base token is additional.
For fixed MTP, you can also supply `acceptance_rates` with one conditional
probability per draft position. Then `expected_accepted_tokens` must equal the
sum of the cumulative products of those rates. For example, rates
`[0.5, 0.5, 0.25]` give `0.5 + 0.25 + 0.0625 = 0.8125` accepted drafts.
Acceptance and `seed` control progress;
they are excluded from the cost configuration passed to
`ForwardPassPerfModel::best_available`. The scheme parameters and resolved draft
identity are preserved through that constructor and saved configuration.
Direct replay descriptors using a generic canonical timing identity must also
provide explicit `aic_nextn_accept_rates` on the worker rank. They do not inherit
the legacy `nextn` acceptance defaults. The rank may omit `aic_nextn` or set it to `null`; native
replay derives it from the canonical scheme. An explicit numeric rank depth must match.
The shared `EngineLaunchConfig` adapter follows the same rule: canonical
`nextn` remains zero for registered schemes, while scheduler `aic_nextn` uses
the resolved draft depth. Saved-timing compatibility checks use these launch
rules too, including explicit acceptance and capacity provenance. Rust adapters
can resolve this depth with `ForwardPassSpeculationConfig::replay_depth()`;
registered schemes require an initialized Python interpreter or the
`embed-python` feature. Disabled speculation and ngram resolve in Rust.
Direct ngram descriptors retain the native default conditional acceptance rates
`[0.85, 0.3, 0, 0, 0]`, truncated to draft depth, when
`aic_nextn_accept_rates` is omitted or blank. The public Runner ngram block still
requires an explicit workload acceptance assumption. On vLLM, ngram defaults to
synchronous scheduling and rejects explicit `async_scheduling: true`.
The legacy `aic_nextn_accepted` shorthand still requires an explicit rank depth
to convert the expected count to acceptance rates.

For a linear EAGLE3 draft, use `kind: eagle3`,
`params: {num_speculative_tokens: 3}`, and the draft checkpoint path or validated
configuration required by the scheme. Standalone `draft_model` still requires
its checkpoint path; retained `draft_config` does not replace checkpoint access.
Scheme-specific model and backend checks remain unchanged. Under OP timing,
the DSPARK capability gate rejects explicit MTP for Kimi-K3
(`KimiK3ForConditionalGeneration`). An explicit vLLM `fpm_regression` does not
compile that OP graph; it follows the fitted-snapshot requirements below.
MiniMax EAGLE3 remains unsupported.
Selecting a scheme does not override these model-family gates.

Replay uses the NextN executor for a linear chain of up to seven MTP drafts, or five drafts for other schemes.
EAGLE trees, a verification budget inconsistent with the chain, and wider
blocks are rejected even when the cost API can estimate them. A scheme name
does not enable a separate scheduler, tree traversal, dynamic verification
width, or draft offload behavior. The first-token, partial-round and preemption
semantics described under [MTP](#mtp) still apply.

Supported compositions use the offline `engine` stack, vLLM or SGLang language
workers, aggregated or P/D topology, and synthetic or agentic traffic within
the cache boundaries below.
The selected scheme may impose a narrower backend/model constraint. Use default
timing so the canonical constructor retains draft costs; fixed and polynomial
timing are rejected for generic schemes. OP/SOL support and estimator fallback
follow the [cost-model contract](../../perf-model/configuration.md#speculative-decoding-configuration):
an unsupported explicit FPM request with `fallback_policy: deny` fails, while an
allowed fallback can select OP without discarding the scheme. An explicit vLLM
`fpm_regression` accepts MTP directly instead: a matching `state_snapshot`
fitted at depth N times `kind: mtp` with `depth: N` as legacy `nextn: N`, and
requires `fallback_policy: deny`. Without a snapshot, `fallback_policy: allow`
still selects the regression, then Runner preflight rejects its untrained fit;
it does not retry OP. Select `estimation_mode: op_level` explicitly for OP
timing. See
[engine replay timing](../../perf-model/configuration.md#engine-replay-timing).
For `recommend` with a fitted vLLM snapshot, set `engine.speculation.depth.choices`
to a single value equal to the snapshot's draft depth. Use `[0]` and an empty
`acceptance_rates` list for a snapshot fitted without speculation. For a
positive depth, `recommend` saves the conditional rates and seed in the
prediction configuration. To compare depths, run a separate recommendation
with the matching snapshot at each depth.

An explicit `fpm_learned` artifact trained on MTP-on step captures also accepts
MTP (`nextn: N` or `kind: mtp` with `depth: N`) through depth 5 on vLLM or
SGLang workers. Select operation-level timing for MTP depths 6 and 7. The
learned estimator prices each speculative decode step as one measured round.
The artifact's recorded training depth (`metadata.nextn`) must equal N. An artifact
trained without MTP is rejected. Each decode request is queried at its verify
width: SGLang supplies `nextn + 1` for every request, while vLLM supplies each
request's scheduled query width, which can be smaller at token or context
limits, and includes the padding a one-token waiting request computes.
Such a model also rejects `draft_length` scaling, since the round is already
measured. See
[learned MTP](../../perf-model/fpm_ml/configuration.md#mtp-speculative-decoding).
Other schemes remain rejected for both fitted estimators.

`kind: mtp` also supports [G2 host offload](kv-cache.md#host-offload-g2)
on aggregated and P/D vLLM workers with prefix caching enabled and
any `attention_data`, including agentic traffic on static workers. Every
worker type takes a local or a shared pool. An aggregated worker with a uniform
token cache uses synchronous, single-module MTP with a uniform shared
FullAttention cache. Prefill and decode workers, and workers with a
sliding-window state cache, keep the lifecycle described
under [MTP](#mtp); see [what G2 supports](kv-cache.md#supported). Separate
draft models, other speculative schemes,
and asynchronous scheduling are outside this combined
scope. [G3](kv-cache.md#g3-offload) can sit below this G2. Keep the canonical `engine.speculation` block, fixed KV capacity and
default timing; acceptance and seed remain workload assumptions. This composition
defaults `scheduler.async_scheduling` to `false` and rejects an explicit `true`.
A [hybrid G2](kv-cache.md#hybrid-g2) takes MTP separately: it needs
`engine.speculation.disable_eagle_block_drop` and keeps vLLM's default asynchronous scheduling.
It is supported by `--stack engine`; the optional Dynamo stack retains its
independent G2/speculation rejection until its consumer and dependency pins are updated.

The combined scheduler and cache behavior is a modified simulation adaptation
of [vLLM v0.32.0](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be),
Copyright contributors to the vLLM project, Apache-2.0. It does not change the
backend-version labels or provenance of the selected performance data.

Grouped caches, other G2 speculation (except MTP for a [hybrid G2](kv-cache.md#hybrid-g2)),
sub-block state-cache `prefix_match_unit` without `state_cache.num_speculative_states`, AFD/EPD,
TensorRT-LLM, and optional Dynamo-stack execution are outside this generic
replay path. Functional replay does not establish AgentX prediction accuracy,
model quality, or measured hardware speedup; see [feature support](../features.md).

### Prefix caching

vLLM drops the last matched block from every prefix-cache hit of an EAGLE-like
method, MTP included, and recomputes it so the drafter sees fresh hidden
states. Replay applies the same drop; a `state_cache` with `prefix_match_unit`
applies it only with `state_cache.num_speculative_states`. vLLM's
`speculative_config.disable_eagle_block_drop` turns it off; set the same switch
on the speculation block:

```yaml
engine:
  speculation:
    kind: mtp
    params: {depth: 3}
    expected_accepted_tokens: 1.5
    disable_eagle_block_drop: true
```

Hits then follow the non-speculative rules: a hit is capped at
`(len - 1) // block_size` blocks, and a hybrid model's state is retained at the
prompt's last full block. A follow-up whose previous prompt ended mid-block
resumes at that block instead of one block earlier. Speculative scratch states
and burst scheduling are unchanged. The switch is not part of the cost
configuration. This follows vLLM 43b4aaea.

With a `state_cache`, the switch also lets `kind: mtp` run with G2; see
[hybrid models](kv-cache.md#hybrid-g2).

<a id="prompt-lookup-ngram"></a>
<a id="prompt-lookup-ngram-speculative-decoding"></a>

## Prompt lookup (ngram)

Merge this fragment into an existing `engine` block from the [engine overview](README.md):

```yaml
engine:
  backend: vllm
  speculation:
    kind: ngram
    num_speculative_tokens: 3
    acceptance_rates: [0.8, 0.6, 0.4]
    seed: 42
```

Or from the command line:

```bash
aisim predict -c prediction.yaml \
  --set 'engine.speculation={kind: ngram, num_speculative_tokens: 3, acceptance_rates: [0.8, 0.6, 0.4], seed: 42}' \
  --output-dir ./ngram-prediction
```

`acceptance_rates[i]` is the probability that draft token `i` is accepted given
that all earlier draft tokens were accepted. Each round samples until the first
rejection and is clipped to the remaining output length. The example averages
`1 + 0.8 + 0.8×0.6 + 0.8×0.6×0.4 = 2.472` tokens per round.

Each round is priced as one target-model pass over `num_speculative_tokens + 1`
tokens. There is no draft model, draft weights or draft KV cache. Replay assumes
a draft is available in every steady-state round; fresh and recomputing
requests first emit one base token without draft verification. Real n-gram
matching, other rounds without a draft, and CPU lookup time are not modeled.
With `fixed` or `polynomial` timing,
the decode time you supply is used per verification round as-is.

Supported: vLLM aggregated or disaggregated workers with `op_level`, `fixed` or
`polynomial` timing, offline `engine` stack. Rejected: SGLang, TensorRT-LLM, FPM timing, AFD/EPD, and host
or G3 offload. HBM-only agentic traffic is supported with the same functional-only
qualification as ordinary AgentX replay. The Dynamo stack is not supported for ngram.
Deployment artifacts are not generated for ngram candidates.

An engine-level FPM `estimation_mode` request with `fallback_policy: allow` can
fall back to OP timing through the canonical estimator. With `deny`, that
unsupported request fails instead.

Prompt lookup is unrelated to `kv_cache.prefix_caching`.

<a id="mtp"></a>

## MTP / EAGLE

Merge this fragment into an existing `engine` block from the [engine overview](README.md):

```yaml
engine:
  nextn: 3
  nextn_accepted: 2.2
```

`nextn` sets the draft-token count used by the timing model, and
`nextn_accepted` sets the expected number of accepted draft tokens per round.
Replay turns it into per-position acceptance: the whole part is always
accepted and the fraction is the chance of one more. The example accepts
2 draft tokens every round and a third in 20% of rounds, so each round emits 3
or 4 tokens. Output is clipped to the request's remaining length. The selected timing model must price
verification passes; see
[performance-model configuration](../../perf-model/configuration.md#flat-engine-precision-and-execution-controls).

For a measured mean total acceptance length of 2.78 with three draft tokens,
set `nextn: 3` and `nextn_accepted: 1.78`: the base token accounts for the
remaining one token per round. A mean is an assumption, not a complete
empirical acceptance distribution.

The vLLM scheduler charges known and draft verification positions against
`max_batched_tokens`. A partial round can verify fewer drafts when its token
budget is small. Fresh requests and requests recomputing after preemption have
no drafts yet: their first output is one base token. An aggregated request's
first token comes from its final prefill forward, without a second decode
forward. Rejected speculative reservations are released, and preemption clears
draft readiness.

TensorRT-LLM (`backend: trtllm`) follows its PyExecutor with one-model MTP:

- The last prompt chunk emits one token, the first token, at the end of its
  pass, with no decode forward. The MTP heads run in that context forward, so
  the request's next pass verifies a full round.
- Each later generation pass emits 1 to `nextn + 1` tokens and charges
  `1 + nextn` tokens against `max_batched_tokens`. A context chunk carries no
  drafts. A round that does not fit the budget left is not narrowed: the
  generation phase stops there and the request runs in a later pass, while
  context chunks, including a prompt already in progress, still take the
  budget left in first-come order. A TensorRT-LLM worker that drafts must set
  `max_batched_tokens` to at least `nextn + 1`, or no round would ever fit.
- Acceptance follows `nextn_accepted` as above. TensorRT-LLM's forced
  acceptance (`TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=f`) emits
  `1 + floor(f)` tokens, plus one more with probability `frac(f)`: the same
  distribution with `nextn_accepted: f`. To also reproduce how its draws are
  correlated across requests and attention-DP ranks, set
  `nextn_acceptance_sampling: trtllm_forced`; see
  [TensorRT-LLM forced acceptance](#trtllm-forced-acceptance).
- A request on a disaggregated decode worker keeps the earlier approximation:
  its first round charges no drafts and may emit `nextn + 1` tokens. An
  activated handoff still waits if an earlier round stopped generation in
  that pass.

These rules adapt `PyExecutor._prepare_and_schedule_batch`,
`KVCacheV2Scheduler._try_schedule_generation` and `MTPWorker` in
[TensorRT-LLM 7a44720abe](https://github.com/NVIDIA/TensorRT-LLM/tree/7a44720abe0f72f78f45a9db4cf95d1d443aec77)
(Apache-2.0).

<a id="trtllm-forced-acceptance"></a>

#### TensorRT-LLM forced acceptance

Set `nextn_acceptance_sampling: trtllm_forced` to replay a TensorRT-LLM run
with `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=f`. Set `nextn` to the MTP
draft depth and `nextn_accepted` to `f`.

```yaml
engine:
  backend: trtllm
  nextn: 3
  nextn_accepted: 1.6
  nextn_acceptance_sampling: trtllm_forced
```

Every pass with model work increments one counter for the attention-DP group,
including idle ranks. It starts at zero and survives periods of inactivity.
Each rank numbers its generation rows in admission order, starting at slot
zero. Context rows take no slot and emit one token when they finish prefill.

A generation row emits `min(floor(f) + 1, nextn + 1)` tokens. It emits one
more if there is room in the round and
`pool[(counter × 6007 + slot × 1009) mod 65536] < frac(f)`. Replay clips the
result to the remaining output length. Replay fills the float32 pool with
SplitMix64 using TensorRT-LLM's seed (`0xACCE9D`). TensorRT-LLM uses
`torch.rand`, so the draws differ from the server's at the same index.

Rows in the same slot across ranks draw together. Replay warns when forced
acceptance is enabled with attention DP and zero request-path jitter, since
requests that arrive together can keep ranks in lockstep. Configure the
serving path's measured spread with
[`engine.extra_cpu_overhead.jitter_ms`](README.md#extra-cpu-overhead).

Direct replay ranks must encode the forced count as conditional
`aic_nextn_accept_rates` with leading ones, an optional fraction, and trailing
zeros. Replay omits CUDA graph warmup, which the server excludes from its
counter. The rule adapts `_ensure_force_accept_rng_state` and
`_apply_force_accepted_tokens` in `tensorrt_llm/_torch/speculative/interface.py`
and the strict-accept kernel in `tensorrt_llm/_torch/speculative/fused_accept.py`
at [TensorRT-LLM 7a44720abe](https://github.com/NVIDIA/TensorRT-LLM/tree/7a44720abe0f72f78f45a9db4cf95d1d443aec77)
(Apache-2.0).

These are scheduling/progress semantics, not a new timing estimator: the
current timing callback still prices the configured verification round for a
partial-width decode. It does not interpolate dynamically by actual draft
width. Measured full-SD-round profiles use the separate timing contract below. These limits matter
when benchmarking tiny token budgets.

HBM-only agentic MTP/EAGLE replay is supported by the offline engine stack,
including aggregated and P/D configurations supported by the selected backend.
This is functional replay, not a claim of AgentX hardware accuracy.
For AFD, decode verification widens each request to `nextn + 1` tokens.
Injected A/F transfers, F-node collectives, A-side combine, shared merge and
all-gather also scale latency and energy by `(num_layers + nextn) / num_layers`,
as generation compute does. This draft-work approximation distributes work
across the target source layout, including its routed-layer fraction. It applies
before pipeline evaluation and evidence, independently of `comm_overhead_factor`;
compiled A-local TP collectives already carry the scale. Prefill and `nextn: 0`
are unchanged. See [AFD batch pricing](../../sweeper/afd-topology.md#batch-pricing).

For MTP with G2, use the scoped canonical `engine.speculation` composition
above, or a [hybrid G2](kv-cache.md#hybrid-g2) with `engine.speculation.disable_eagle_block_drop`
(legacy `nextn` cannot set the switch). Grouped caches and state-cache prefix matching with
`prefix_match_unit` smaller than `block_size` remain unsupported unless
`state_cache.num_speculative_states` is set. Full-block alignment is supported. Combinations accepted by the
timing model are not necessarily supported by Replay; see
[feature support](../features.md).

### Measured SD-round FPM

Ordinary `predict` can consume an explicitly tagged EAGLE3 profile through
`fpm_profile` of `engine.ais_perf_model`, including HBM-only AgentX traffic. Each deployment records
the [SD execution identity](../../perf-model/methods/whole-forward.md#recorded-speculative-round-identity)
and observed linear-cache `runtime_memory`. Alongside `fpm_profile` under
`engine.ais_perf_model`, set `estimation_mode: fpm_interpolation`,
`fallback_policy: deny` and `estimator_config.fpm_interpolation.method: direct`; `nextn`
must match the recorded depth. For three drafts and mean total acceptance length
2.78, use `nextn: 3` and `nextn_accepted: 1.78`. Leave `engine.speculation`
unset: the registered-scheme configuration above models analytical draft work
and cannot be combined with a measured full-round profile.

Acceptance determines sampled output progress, not a latency multiplier. Each
decode query consumes one measured complete round at the request count and
actual past-KV total, without another draft charge. Prefill uses its own matching
SD cell. A mixed scheduled iteration costs its prefill plus a full decode
round as one forward. Without online corrections that equals replay's separate
P/D phase costs; a tuned model applies the mixed iteration's correction to the
sum instead of each phase's own. The data does not establish mixed-round
fidelity. Small token budgets can produce partial-width rounds that are still
priced at the configured depth. Query coverage and a measured serving
comparison remain separate checks.

The recorded usable pool is already net of draft/graph allocations. Do not add
another reservation or scalar capacity override. This path requires vLLM pure
TP, PP1/DP1/CP1, no recorded DCP, linear cache and HBM-only replay. It does not
enable grouped-cache or offload SD, nor expand guided `onboard` collection.
