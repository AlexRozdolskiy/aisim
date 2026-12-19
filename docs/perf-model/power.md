<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Modeled power and energy

Native Replay accumulates op-level FPE energy and non-speculative
schema-v8 FPM component energy. Unified prediction and recommendation display
`power_w` and `power_coverage`. Use `predict --detail energy` for the
breakdown. Combined EPD power remains unavailable.

SDK static and aggregate results use the same 90% coverage
threshold. For mixed FPM, measured prefill energy
is retained and decode marginal energy subtracts the measured KV-floor
baseline. A marginal with zero latency or missing target or floor power
contributes zero energy. A positive-latency marginal with zero energy is
uncovered.

FPM and op-level Replay with attention DP sum active energy and covered
component time across working ranks. The summary divides each by summed
active rank time and applies the existing 90% coverage gate. The scheduler
uses the slowest rank to price the step.

With `predict --stack engine --detail energy`, `attention_dp_wait_ms` reports
the modeled wait inside lockstep forward passes, in rank-ms. Each executed
pass contributes `N × T − Σ t_r`, where `N` is the attention-DP width,
`T` is the corrected step duration and `t_r` is a rank's corrected active
duration. A rank with no modeled work waits for the full step.

`step_power_w` estimates watts per GPU over those passes. For each role,
multiply its wait by its assumed [`wait_power_w`](../replay/engine/workers.md#attention-dp-wait-power)
and add that energy to the role's active energy. Pool the energy and rank
time across roles before dividing. Step watts are null when active watts
are unavailable or a role with positive wait lacks its input. When there
is no wait, step watts equal active watts. Uncovered active work supplies
no modeled energy. If any role's timing model does not track attention-DP
wait, such as AFD timing, Replay omits `attention_dp_wait_ms` and reports
null step watts rather than assuming zero wait. Active watts and coverage
are unchanged.

For example, one of two ranks works for 10 ms at 400 W while the other
waits for 10 ms. With `wait_power_w: 60`, step power is
`(400 × 10 + 60 × 10) / 20 = 230 W/GPU`. The active result is still
400 W/GPU with 100% active coverage.

FPM v6/v7 have no row-power evidence. FPM watts are withheld for speculative
schemes, models with encoder operations, and language-only EPD workers.
Missing `power_w` keys, explicit `None`, and NaN all mean withheld worker power.
This also applies to the analytical encoder overlay:
it preserves `power_w: None` when any language worker lacks
power, without changing latency or throughput. An omitted overlay power
argument is withheld as well. Rows without a coverage field also withhold
watts when encoder coverage is below 1.0 or unavailable. Explicit zero worker
watts remain numeric during composition; absence is never replaced with zero.
Raw SDK summaries expose coverage through `get_power_data_coverage()`. Below
the gate, available operation energy remains accessible for diagnostics.
Mixed-step watts are **unqualified** until the measured mixed-step campaign
passes. The result uses the standard power fields.
See [schema-8 behavior](methods/whole-forward.md) for the interpolation contract.
Where V1 publishes whole-forward FPM watts, and where it withholds them, is
summarized in [whole-forward FPM power](#whole-forward-fpm-power).

The current producers and consumers are
[Replay reports](../../crates/core/src/replay/report.rs),
[power validation/presentation](../../python/aisim/src/aisim/power.py),
and [Sweeper results](../../python/aisim/src/aisim/sweeper/result.py).
The [synthetic contract fixture](../../tests/fixtures/power-contract-v1.json)
checks semantics, not measured accuracy.

## Scope and units

`power_w` is the active forward-pass average power of one GPU, in watts. It is
derived from modeled operation energy and modeled active latency. It is not:

- whole-cluster power or the sum across workers;
- wall-plug, CPU, host-memory, networking, storage, or cooling power;
- idle power between forward passes; or
- a measurement of the simulated deployment.

Operation energy uses watt-milliseconds (`energy_wms`). Operation and phase
latency use milliseconds (`latency_ms`). Dividing summed `energy_wms` by summed
`latency_ms` therefore yields watts without a unit conversion.

AFD execution plans sum energy and active GPU time across the participating
ranks, then divide both totals by the pool pair's GPU count for per-GPU
evidence. Uneven token slices use each nonempty rank's actual operation time.
The pipeline latency still uses the slowest rank; it is not the denominator
for active-operation power. Uncovered operations retain their active time in
the coverage calculation.

AFD timing and energy use the same operator queries and
[batch-pricing rules](../sweeper/afd-topology.md#batch-pricing): embedding joins a
dense prefix once at full replica batch, otherwise it runs per microbatch;
logits always run per microbatch. Decode queries timing and energy with the
actual batch size and mean context length on every pass. Prefill uses actual batch
and uncached tokens for both timing and evidence.

These values are modeling evidence. They must retain the timing provider,
performance-data identity, operation source, backend/version, hardware, and
role topology needed to interpret them. They are not a replacement for
hardware validation.

## Operation evidence and coverage

For every modeled operation `i`, let:

- `L_i` be its finite, non-negative active latency in milliseconds; and
- `E_i` be its finite, non-negative energy in watt-milliseconds.

An operation is power-covered only when `E_i > 0`. A zero energy value is the
missing-data sentinel; it must not be interpreted as a zero-power operation.
Coverage is weighted by active latency so many short covered operations cannot
hide one long uncovered operation:

```text
total_latency_ms   = sum(L_i)
covered_latency_ms = sum(L_i where E_i > 0)
power_coverage     = covered_latency_ms / total_latency_ms
power_w            = sum(E_i) / total_latency_ms
```

When `total_latency_ms` is zero, `power_coverage` is `0` and `power_w` is
unavailable. Implementations clamp a computed coverage ratio to `[0, 1]` after
validating the inputs; they must reject non-finite or negative evidence instead
of silently repairing it.

## Publication gate

AISim uses AIC's fail-closed 90% coverage threshold. A numeric `power_w`
may be published only when every condition below is true:

1. every replay role uses a timing provider that supplies operation-energy
   evidence;
2. total modeled active latency is positive;
3. `power_coverage >= 0.9`; and
4. the resulting power is finite and positive.

Coverage is based on modeled active time, not operation count. If operations
covering 90 ms of a 100 ms forward pass have energy data, `power_coverage` is
`0.90`. Because the threshold is inclusive, exactly `0.90` is sufficient;
`0.899` is not. Below the threshold, JSON output keeps numeric `power_coverage`
and sets `power_w` to `null`, allowing a consumer to distinguish insufficient
data from an unsupported energy path. A provider with an energy channel but
no covered operations therefore reports `power_coverage: 0` and `power_w: null`.

Fixed, polynomial, fitted, and v6/v7 FPM timing do not supply an energy
channel. A Replay with an energy-unaware role returns `power_w: null` and
`power_coverage: null`. Unified prediction preserves these nulls.

## Aggregate and disaggregated deployments

Aggregation always happens on energy and active latency, never by taking an
unweighted mean of already averaged power values.

For an aggregated deployment, all prefill and decode forward-pass invocations
from the aggregated role contribute their operation energy, active latency,
and covered active latency.

For a disaggregated deployment, the prefill and decode roles are combined by
the same sums:

```text
power_w = (prefill_energy_wms + decode_energy_wms)
          / (prefill_active_latency_ms + decode_active_latency_ms)
```

`power_coverage` uses the corresponding covered-latency numerator across both
roles. This is a latency-weighted per-GPU mean across the modeled P+D request
path, not the sum of prefill-GPU and decode-GPU power and not a fleet power
estimate. Role-specific topology and timing provenance remain explicit.

If a configured timing speedup changes modeled active time, both that phase's
energy and latency evidence are scaled by the same factor before aggregation.
This preserves the phase-average power while changing its weight in the
end-to-end result.

Analytical encoder/EPD and attention/FFN-disaggregated (AFD) overlays do not
provide a qualified combined operation-energy report. Their unified power
summary remains unavailable; an encoder-specific field is not a combined
deployment estimate.

## Output contract

Replay JSON and prediction summaries include both fields. Each value is a
number or `null`:

| Field | Unit | JSON value (key always present) |
|---|---|---|
| `power_coverage` | Ratio in `[0, 1]` | Numeric for a supported energy-aware path, including below the gate and at zero coverage; otherwise `null`. |
| `power_w` | W/GPU | Numeric only when `power_coverage >= 0.9` and the other publication conditions hold; otherwise `null`. |

For example, insufficient coverage returns
`{"power_w": null, "power_coverage": 0.75}`. An unsupported energy provider
returns `{"power_w": null, "power_coverage": null}`. Qualifying synthetic
evidence can return `{"power_w": 450, "power_coverage": 0.9}`.

The machine-readable fragment is
[`schemas/power-metrics-v1.schema.json`](schemas/power-metrics-v1.schema.json).
It deliberately permits unrelated report metrics so it can validate both a
replay report and a Sweeper candidate's `metrics` object.

Recommendation results with a valid replay report retain both fields in
`candidates[].metrics` using the same names, units, and null semantics.
`candidates[].provenance.power` repeat both values, including nulls, and
may add evidence metadata such as the method, threshold, role, and source
identities. It must not contain numeric watts when candidate metrics contain
`power_w: null`. Failed attempts without a valid replay report retain the
existing empty-metrics envelope; they have no power summary to validate.

### Normal summaries and optional energy details

Normal human-readable `predict` summaries and each displayed `recommend`
candidate row must always show both `power_w` and `power_coverage` labels,
without requiring `--detail`. Watts are per GPU; display numeric coverage as a
percentage. When a value is unavailable, keep its label and show `unavailable`
with a short reason:

- Qualifying evidence: show numeric watts and coverage.
- Coverage below 90%: show unavailable watts and the computed coverage ratio,
  including `0%` when an energy-aware provider has no covered operations.
- Zero active latency on an energy-aware path: show unavailable watts and
  `0%` coverage, with a reason identifying the absence of active latency.
- Unsupported providers or topologies, including a role without an energy
  channel: show both values as unavailable; do not invent `0 W` or `0%`.

The `predict --detail energy` selector adds phase and per-operation
energy evidence to that normal summary. It must not change summary power,
coverage, or the publication gate. Missing breakdown evidence must carry an
unavailable reason. A detail request cannot promote partial or unsupported
evidence into a qualified summary value. Recommendation details use `predict`
on a saved candidate YAML; this contract does not add `recommend --detail`.

Both JSON keys are mandatory, independent of detail selection. JSON retains
numeric coverage when it can be computed, sets unavailable watts to `null`,
and sets both values to `null` when the provider or topology cannot supply the
required energy evidence. CSV exporters use an empty field for each null
value. Unavailable values must not be serialized as strings or zero watts.
Before validating or serializing a host-language metrics object, producers
must reject `NaN` and positive or negative infinity;
permissive encoder extensions are not valid JSON values under this contract.

## Whole-forward FPM power

Schema-8 whole-forward FPM tables record measured GPU power per row. The
[table contract and measurement method](methods/whole-forward.md#measured-power-schema-8)
describe how a row's `power_w` is measured and turned into operation energy.
This section describes where that power is published.

### Supported paths

Numeric FPM watts come from non-speculative `fpm_interpolation` with the SOL
or direct method over a schema-8 power table. Sources include the vLLM
self-benchmark and the opt-in stock SGLang 0.5.23 eager dense TP2/DP1
collector points under the `sglbench_single_sample_power_window_v1` policy.
Numeric power is available on these paths:

- native Replay and unified `aisim predict` and `aisim recommend`, including
  attention-DP configurations;
- the SDK backend methods `run_static` (`static`, `static_ctx`,
  `static_gen`) and `run_agg`, except for `language_only` (EPD) workers,
  which are [withheld](#withheld-or-unsupported).

An aggregated run combines mixed steps with pure-decode steps. Non-speculative
mixed steps retain measured prefill energy and subtract measured KV-floor
energy from the decode target when both have power and marginal latency is
positive. Each component contributes its own covered latency. Aggregated watts
are total energy over total active latency and follow the same gate.
Mixed-step watts remain unqualified pending measured validation.

Each FPM query contributes `E_i = power_w * L_i`. A query that touched a row
without power contributes `E_i = 0` and is uncovered. Every step of a static
decode trajectory counts as its own query, weighted by its repeat count, so
coverage is the latency share of the queries that touched only powered rows.
The [coverage](#operation-evidence-and-coverage) formulas above apply
unchanged.

The SDK applies the 0.9 [publication gate](#publication-gate) to FPM models
itself, so every direct SDK caller sees the same result: below
the gate, `power_w` and the context, generation and end-to-end power getters
return `None`, while latency, energy and the true coverage stay available.
Op-level SDK outputs are not gated and keep their raw watts and coverage.

Coverage depends on the context length per request. Decode points below
roughly ten times the power-window iteration count in context tokens per
request carry no power, so short-context workloads can fall below the gate
even on a powered table.

A static or disaggregated FPM run over a schema-6 or 7 table now reports
`power_w: None` instead of `0.0`. Its latency is unchanged.

### Published Qwen3-32B-FP8 power profiles

The `qwen3_32b_fpm` manifest provides measured-power profiles for all nine
backend/GPU combinations below. They are development profiles; fetching requires
`--allow-unqualified`. Qualification covers aggregate active-forward power for
eager TP2/DP1 at concurrency 1, 4 and 8. It does not establish latency accuracy,
isolated mixed-step accuracy, or behavior under a changed TGP cap.

| Backend | Runtime | Profile names (replace `GPU`) |
| --- | --- | --- |
| vLLM | 0.34.0 | `GPU-vllm-fp8-tp2` |
| SGLang | 0.5.23 | `GPU-sglang-fp8-tp2` |
| TRT-LLM | 1.3.0rc29 | `GPU-trtllm-fp8-tp2` |

`GPU` is `h200_sxm`, `b200_sxm`, or `gb200`. For example:

```bash
aisim perf-model fetch qwen3_32b_fpm gb200-sglang-fp8-tp2 --allow-unqualified
```

The command prints the staged systems directory. Use it in
`engine.ais_perf_model.systems_paths`, select `fpm_interpolation`, and match the
backend, exact runtime version, TP2/DP1, FP8-block weights and BF16 KV. SGLang
uses `moe_quant_mode: fp8_block`; TRT-LLM uses `moe_quant_mode: bfloat16`
in the recorded dense identity. Power and latency are queried from the same
pinned table. The packaged hardware definition is a reference, so provide
measured serving memory and scheduler limits when reproducing a deployment.

### Try the published H200 profile

Schema-8 tables with measured power are published for Qwen/Qwen3-32B-FP8,
TP2, vLLM 0.34.0 on H200 SXM, B200 SXM and GB200. The pins are marked as
development, so
`fetch` requires `--allow-unqualified`. To collect a measured-power profile, follow
[Example F](fpm-self-service/examples.md#example-f-collect-a-qwen3-32b-fp8-tp2-profile-with-measured-power).

Fetch the profile. The command prints the local folder and the
`systems_paths` line for it:

```bash
aisim perf-model fetch qwen3_32b_fpm h200_sxm-vllm-fp8-tp2 --allow-unqualified
```

Run the prediction from the repository root, with the printed folder in place
of `FOLDER`:

```bash
aisim predict --stack engine -c examples/cli/fpm-power-predict.yaml \
  --set 'engine.ais_perf_model.systems_paths=["FOLDER"]' \
  --detail energy --output-dir ./fpm-power-prediction
```

**Expected:** the summary reports `power_w` 546.13 W per GPU and
`power_coverage` 100%, and `--detail energy` adds the prefill and decode
breakdown. The workload is 256 synthetic requests of 2,048 input and 256
output tokens at concurrency 8. Adding `--set traffic.load.concurrency=1`
gives 461.74 W, and `--set traffic.load.concurrency=32` gives 658.56 W.

The example file names the table's exact identity under
`workers.aggregated`: MoE TP 2, a `bfloat16` KV cache and attention backend
`default`. With another value the run stops with `No FPM cell matches`. See
[`perf-model fetch`](../reference/cli.md#perf-model-fetch) for the cache and
offline options.

### Compare against captured H200 arrivals

The measurement used a shared H200 SXM GPU pair with Qwen/Qwen3-32B-FP8
(checkpoint `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`), TP2/PP1/DP1, and
vLLM 0.34.0 from Dynamo `c2dba18c6db916153db553925e1da51ccda0ef99`.
The vLLM runtime OCI digest was
`sha256:62d85e8a01c7739bc271bdb59f14b44b43ce2b581799ac51bd1083caf53f9653`.

The comparison used the staged Linux x86-64 AISim 0.15.0 review wheel,
`aisim-0.15.0-cp311-abi3-manylinux_2_34_x86_64.whl`. To reproduce it, set
`wheel` to the local review wheel and run these commands from the repository
root with `uv` installed.

```bash
wheel=/absolute/path/to/aisim-0.15.0-cp311-abi3-manylinux_2_34_x86_64.whl
printf '%s  %s\n' e8ef1dc2d1da17fb2a9cc25ecd9b843ae6523c60da407f6b6597fb8d773477c5 "$wheel" | sha256sum -c
uv venv --python 3.12 .venv-h200-power
uv pip install --python .venv-h200-power/bin/python "$wheel"
.venv-h200-power/bin/python examples/cli/fpm-power-prepare-h200.py ./fpm-h200
for concurrency in 1 4 8; do
  AIC_ALLOW_UNLISTED_VERSIONS=1 .venv-h200-power/bin/aisim predict \
    --stack engine -c "fpm-h200/h200-c${concurrency}.yaml" \
    --detail energy --capture-per-request \
    --output-dir "fpm-h200/h200-c${concurrency}"
done
```

The preparation script checks the Parquet and metadata hashes in the
[packaged pin manifest](../../python/aisim/src/aisim_core/systems/profiles/qwen3_32b_fpm/hf_dataset.json).
It turns the captured submit offsets into three timestamped Mooncake traces.
Each trace has 64 requests with 2,048 input and 256 output tokens and no
shared prefixes. Replay uses the same offered arrivals and request lengths.
In-flight concurrency can differ when Replay completion times differ.

Measured watts are the two GPUs' NVML energy over scheduler busy intervals,
normalized per GPU. Replay reports its modeled active-forward `power_w`.
Latency uses submit, first visible token, and last visible token timestamps
on both sides. Paired values are measured / Replay.

| Captured concurrency | Active-forward W/GPU | Power error | `power_coverage` | Mean TTFT (ms) | Mean TPOT (ms) | Mean request latency (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 461.58 / 463.33 | +0.38% | 100% | 89.18 / 98.60 | 7.70 / 8.08 | 2052.77 / 2158.61 |
| 4 | 510.79 / 509.16 | −0.32% | 100% | 231.71 / 240.05 | 8.16 / 9.50 | 2312.80 / 2663.53 |
| 8 | 553.57 / 550.95 | −0.47% | 100% | 437.26 / 447.01 | 8.89 / 9.24 | 2703.02 / 2802.67 |

All three cases passed the 90% coverage and 10% aggregate active-forward
power error criteria across the NVML energy-attribution bounds. At
captured concurrency 4, Replay reached eight in-flight requests and mean
request latency was 15.2% high. The aggregate results include 32 mixed
prefill/decode steps at concurrency 4 and 16 at concurrency 8. NVML sampling
could not isolate their energy tightly enough to evaluate the separate
10% mixed-step power criterion.

### Compare against captured B200 SXM and GB200 arrivals

Use the environment above, then prepare and run each hardware case. The
[dataset pin](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/aee22a4f3a91b45aad69a5bbb8a4d9e9afe95d7e/)
covers both sets of profile files. The preparation script checks their hashes
and reconstructs the three original request traces from relative submit times.

```bash
for hardware in b200_sxm gb200; do
  gpu=${hardware%_sxm}
  output_dir="./fpm-${gpu}"
  .venv-h200-power/bin/python examples/cli/fpm-power-prepare-h200.py \
    "$output_dir" --hardware "$hardware"
  for concurrency in 1 4 8; do
    case_name="${gpu}-c${concurrency}"
    AIC_ALLOW_UNLISTED_VERSIONS=1 .venv-h200-power/bin/aisim predict \
      --stack engine -c "$output_dir/$case_name.yaml" \
      --detail energy --capture-per-request --output-dir "$output_dir/$case_name"
  done
done
```

See the [B200 SXM and GB200 benchmark evidence](../../benchmarks/evidence/fpm-power-b200-gb200.md)
for measured and Replay power, latency, and the mixed-step qualification limits.

### Withheld or unsupported

These report no numeric FPM watts in V1. Latency is unaffected.

| Path | Result |
| --- | --- |
| `estimate_forward_pass_time_ms()` iteration queries | Latency only; the query has no power output. |
| `fpm_regression` and `fpm_learned` (telemetry-trained), including roles restored from a state snapshot | Latency-only. |
| Draft-scheme FPM (FPM target with operation-level draft, such as EAGLE-3) | Watts withheld pending qualification. |
| Speculative Option 1 (`draft_length`) and Option 2 (measured SD-round tables) | Latency-only. |
| A multimodal model with `fpm_interpolation.text_only` | Watts withheld whenever the model has encoder operations, including runs without images and the decode worker of a disaggregated run. |
| EPD with FPM language-model workers (`language_only`) | Watts withheld, because the deployment would mix op-level encoder energy with FPM energy. |
| Schema-6 and 7 tables, including every table published before schema 8 | `power_w: null`. |
| GLM-5.3-Flash native-median, SGLang native-FPM metrics client and native-CUDA (`model_step_cuda`) tables | Latency-only. |
| DeepSeek-V4.1 real-KV and GLM-5.3-Flash prefix-seed adapter cells | Collected without a power window. |
| Decode points of hybrid, sliding-window and Mamba KV-warmup shadow layouts | Power unavailable per point. |

### Collection requirement

The FPM collector measures power by default for vLLM plans
(`--backend vllm`). A power-measuring plan needs a
Dynamo image whose self-benchmark accepts `--benchmark-power-window-s`, and
fails before model loading on an older image. Opt out with
`--no-fpm-measure-power`, or `collection.measure_power: false` in guided
onboarding; see the
[onboarding guide](fpm-self-service/implementation.md#how-the-collection-grid-is-determined).

SGLang power collection is off by default. Use `--fpm-measure-power`
with the SGLang 0.5.23 eager TP2 pilot points described in the
[collector README](../../python/aisim/collector/README.md).

An archived latency-only campaign has power disabled, including when its
saved plan predates the `measure_power` field. Guided readiness rejects it
against a request with `collection.measure_power: true` (also the default
when omitted). Set the request field explicitly to `false` to reuse that
campaign. Guided readiness supports this reuse only for schema-v11 plans;
it rejects other schema versions before checking `collection.measure_power`.
To retain power collection, re-plan and collect in a new campaign
directory instead. For a direct collector resume of a pre-power campaign,
pass `--no-fpm-measure-power` with its original arguments and `--resume`.

### Synthetic contract tests

These tests write synthetic schema-6, 7 and 8 pairs. They check semantics,
not accuracy:

- [`test_fpm_power_reconciliation.py`](../../python/aisim/tests/unit/sdk/test_fpm_power_reconciliation.py)
  checks that published static watts equal summed operation energy over summed
  latency at full coverage; that schema-6, 7 and all-null
  schema-8 tables give `None` with unchanged latency; that unpowered low-KV
  decode rows remove exactly their queries' latency from coverage; that Replay,
  `predict` and `recommend` publish power from fully powered schema-8 tables;
  that restored fitted roles remain unsupported; and that a draft-scheme static
  estimate withholds watts at full coverage.
- In [`test_fpm_forward.py`](../../python/aisim/tests/unit/sdk/test_fpm_forward.py),
  `TestFPMPowerPublication` checks each publication gate, and
  `TestFPMStaticPowerCoverage` checks per-query coverage of static decode
  trajectories, including the 0.9 threshold.

### Measured validation

FPM power accuracy has not been qualified yet. AISIM-1973 ends with a GPU
pipe-cleaning run that exercises the whole chain on a minimal matrix and
reports its errors for information only. Accuracy qualification comes with a
later power-collection campaign. It compares leave-one-out point power per
phase (median error at most 5%, p90 at most 10%) and end-to-end busy-iteration
power against DCGM energy (at most 10% per configuration at three or more load
levels). A configuration that misses these tolerances is left out of the
support matrix. Results go under `benchmarks/evidence/`, not these pages.

## Provenance boundary

At minimum, a consumer must be able to recover the concrete model, hardware,
backend and version, aggregate or disaggregated topology, timing provider per
role, performance-data source/revision, operation source, coverage threshold,
and computed coverage. Unknown runner metadata remains preserved under the
existing `runner_metadata` escape hatch until promoted to a typed field.

Modeled power and measured runtime or telemetry power must never share an
unqualified field. `power_w` is reserved for the modeled active-forward-pass
quantity in this contract. A future measured value must use a distinct name
and provenance that states its measurement boundary.

## Compatibility rules

This is the v1 modeled-power contract. Conforming producers
must emit both keys and use `null` for unavailable values. Legacy reports
produced before this integration may lack the keys; readers may treat that
legacy absence as unavailable, but such reports do not satisfy this schema.
Consumers must handle nulls before numeric formatting, arithmetic, or ranking.
Neither a null nor an absent legacy value may be coerced to zero.

Changing a field name, unit, scope, aggregation formula, missing-value rule, or
the `0.9` gate is a breaking semantic change. It requires a versioned schema
and an explicit converter or coordinated result-schema version bump. Adding
new optional provenance details is backward-compatible when existing meanings
do not change.

**AISIM-2001 release note.** Supported schema-v8 FPM now reports power in
Replay and prices mixed-step energy in legacy aggregate. This includes
`method: direct`, which prices power from the anchors selected for latency.
DP>1 Replay divides energy and covered time by summed active rank time.
Mixed-step watts remain unqualified pending measured validation. The approved mixed-step
exception retains `power-metrics-v1`. Use the producer revision when
comparing results across the change.

The public Rust `aisim_core::FpmRankEstimate`
(`crates/core/src/perfmodel/fpm/evidence.rs`) gains `prefill_energy_wms` and
`decode_energy_wms`, both `Option<f64>`. These fields are optional in serde:
missing fields deserialize as `None`, and `None` fields are omitted when
serializing. Existing Rust struct literals that enumerate the old fields
without a `..` update no longer compile. Callers should use
`..Default::default()` for unspecified fields. This source compatibility
change is separate from the additive JSON fields.

**AISIM-2452 release note.** Engine Replay energy details add
`attention_dp_wait_ms` and `step_power_w`. The `power-metrics-v1` summary
continues to describe active work and retains its 90% gate.

Support and accuracy remain separate gates. Execution with sufficient data
coverage establishes that a power result can be produced; parity with AIC and
accuracy against target-hardware measurements require their own qualification.
