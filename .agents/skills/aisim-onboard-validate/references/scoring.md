<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scoring rules: step MAPE and end-to-end TTFT/TPOT

What to compare and how to score, for [`aisim-onboard-validate`](../SKILL.md). Validate model
timing (forward-pass steps) and serving behavior (end-to-end TTFT and TPOT) separately. A result
covers only the layers you scored: state each unscored layer as an evidence gap.

## Freeze the comparison

- The target runtime is the one the plan resolved
  ([resolve the target](../../aisim-onboard/references/plan.md#resolve-the-target)); new truth
  runs and step captures use it. Pin the predictor checkout and native build and the
  performance-data revision, and record uncommitted code separately.
- Match parallelism (TP/PP/EP/DP) and node topology, the precision of each component and of the KV
  or state cache, workload and tokenization, arrival or concurrency policy, cache state, scheduler
  limits, chunked prefill, graph mode and reservation, offload and speculative decoding. Use the
  measured effective settings, not defaults inferred from another framework version. Keep
  unknowns unknown.
- Agree on cells and thresholds before looking at scores, and with them each metric's acceptance
  statistic (mean, median or a named percentile, with its estimator), its population and its
  truth basis: the benchmark's own request accounting, or a declared variant that names and
  counts the requests it leaves out. Never switch any of them after seeing the scores; report
  other statistics beside the declared one, labelled. Thresholds and substitutions follow the
  [rules for every step](../../aisim-onboard/SKILL.md#rules-for-every-step).
- Keep calibration or training data apart from validation data; keep a held-out campaign or
  temporal split when fitting. Selecting an artifact by its validation score is exploration, not an
  unbiased result.

## The predictor

End-to-end TTFT and TPOT predictions come from AISim **engine replay only**:
`aisim predict --stack engine` (`--capture-per-request` for request auditing) or the Python
runner (`aisim.runner.EngineReplayRunnerFactory().create(worker_id=0)`, then `runner.run(spec)`
and `runner.close()`; request
`ReplayOutputRequirements(include_raw_report=True, capture_per_request=True)` when auditing
admission). Verify signatures at the checkout under test.

- Never score an analytical (static) estimate or a wrapper around one. `cli_estimate` of AISim
  0.15.0 and earlier (`aisim.legacy_cli.api.cli_estimate`) was one. Replay models scheduling and
  KV admission that the analytical estimate does not.
- When replay is unsupported or fails for a cell, report that outcome. Do not fall back to an
  analytical estimate, and do not relabel one as replay.
- Verify that the loaded native extension matches the Python checkout before scoring.
  `json.loads(aisim._runtime._build_source_files_json())` gives the SHA-256 of each native build
  input at build time: `Cargo.toml`, `Cargo.lock`, `crates/core/Cargo.toml`,
  `crates/core/build.rs` and every file under `crates/core/src/`. Compare it with the same files
  in the checkout, as `_verify_native_build` in `scripts/afd_parity.py` does; any difference
  means rebuild first. Record the replay's effective KV capacity and whether it was measured,
  supplied or estimated.
- Distinguish operation-level replay from replay with a whole-forward (FPM) model and an explicit
  artifact. Keep scheduling, workload and memory settings matched across methods. Pin the timing
  estimation mode, since an adaptive mode can switch timing sources silently; when the timing
  source is in question, replay the cell with both models and all else unchanged.
- Record the data mode of every prediction with the source classes of the
  [reuse audit](../../aisim-onboard-op-data-collect/references/reuse-audit.md#decide-per-row): the
  target's own measured or interpolated rows; a donor channel (declared donor, earlier version or
  cross-backend), naming the donor version or backend; extrapolated rows; or a fallback on a
  silicon miss. Count donor, extrapolated and fallback predictions separately, and never report
  them as silicon accuracy of the requested version.

This rule is for end-to-end predictions; it does not replace step validation.

## Configure replay from the server's resolved settings

Build each point's replay configuration from the settings the server resolved at startup (its
logs and its resolved configuration), not from the requested recipe or another version's
defaults. The [engine block map](../../../../docs/replay/engine/README.md#read-by-block) names the
page for each field.

- Take parallelism, scheduler limits, chunked prefill, context length, KV block size, prefix
  caching, offload and graph settings from the resolved values of every worker and rank. Reject
  unexplained rank disagreements.
- KV precision is the dtype the worker allocated its KV cache with. Do not let AISim infer it from
  the checkpoint's quantization.
- To replay with the KV capacity the server resolved, set it in usable blocks per attention-DP
  rank at the runtime's block size (`kv_cache.capacity: {type: fixed, blocks: <n>}`,
  [GPU cache](../../../../docs/replay/engine/kv-cache.md#gpu-cache-g1)): subtract the blocks the
  runtime reserves. vLLM's block count includes one null block that holds no request's data, and
  replay's pool has none; `derive_manual_geometry` below subtracts it.
- A hybrid model with recurrent state also needs the per-request state that replay reserves
  ([state cache](../../../../docs/replay/engine/kv-cache.md#state-cache)). `state_cache: {}`
  infers it only for the models that page names, and needs fixed capacity or an FPM profile that
  records runtime memory. Otherwise set `state_cache.bytes_per_request`, `block_size`,
  `bytes_per_token` and a fixed `capacity` from the cache groups the run resolved (block size,
  page size, state dtype, usable block count), and label the geometry as derived on every record.
  `derive_manual_geometry` in `scripts/e2e_accuracy/agentx_inputs.py` is a reviewed mapping for
  one vLLM 0.31.0 cache layout.
- Speculative decoding uses the method and draft depth the server resolved. Take the acceptance
  length the benchmark pinned or measured, and check that it lies between one and the draft depth
  plus one. Replay's `engine.nextn_accepted` (or `engine.speculation.expected_accepted_tokens`)
  counts accepted draft tokens per round without the base token, in `[0, depth]`: set it to the
  checked acceptance length minus one
  ([speculative decoding](../../../../docs/replay/engine/speculation.md#mtp)). A missing or
  out-of-range value makes the point unscorable; never default it.
- `engine.backend_version` selects performance data, and for a vLLM grouped cache the release
  whose prefix and transfer rules replay applies. Keep it apart from the runtime version the
  server ran ([backend versions](../../../../docs/replay/engine/README.md#backend-versions)); with
  an FPM profile it is the profile's literal version. Otherwise use the served version when it is
  a queryable slot. When it is not, use `current` or the slot the user names, fixed before any
  score, label every number cross-version, and replay another slot only as a labelled
  sensitivity run.
- To reproduce a published evaluation, replay with the settings it recorded, its performance-data
  version and Weka client included, and label that replay a reproduction. The reviewed AgentX
  policies in `scripts/e2e_accuracy/agentx_inputs.py` pin their version in
  `prediction_database_version` and set no client, so they replay with the default `recorded`. A
  pinned version outside the slots needs `AIC_ALLOW_UNLISTED_VERSIONS=1`, which lifts the slot
  check without qualifying the version: never use it for the prediction under validation.
- For operation-level timing, before any score, price one prefill and one decode step of the cell
  at the chosen `engine.backend_version` with `static_phase_diagnostics`
  ([static phase diagnostics](../../../../docs/perf-model/api/python.md#static-phase-diagnostics)),
  with and without each kernel selector the configuration sets, such as `attention_backend` or
  `moe_kernel_source`. An operation that a selector moves far beyond what the kernel change can
  explain, or that prices far above its SOL estimate, is a pricing defect: hand its rows to
  [`aisim-gaps-no-gpu`](../../aisim-gaps-no-gpu/SKILL.md). Keep the resolved setting in the
  scored configuration, or agree on another queryable version with the user before any score. A
  replay without the setting is a labelled diagnostic, never the headline result.
- Read replay's configuration diagnostics: a setting the parser accepts may still be unmodeled.
  List each resolved setting that no replay field consumes as not modeled, with its point. A
  setting with a replay meaning that replay cannot represent makes the point unsupported; never
  drop it silently.
- AgentX points: replay the corpus the client ran with `traffic.source.client: agentx`
  ([Weka client](../../../../docs/replay/workloads.md#weka-client)), using the lane, snapshot,
  warmup and profile settings the run recorded
  ([agentic load controls](../../../../docs/replay/workloads.md#agentic-load-controls)). Replay
  the observed output lengths, and key silicon rows like replay request IDs. Set
  `traffic.source.chat_template` from the served model's template
  ([chat template](../../../../docs/replay/workloads.md#weka-chat-template)), measured as the
  [agentic audit](../../aisim-gaps-no-gpu/references/agentic-replay.md#audit-the-agentic-run)
  says, or list the template tokens as not modeled, with the measured input-length difference.
  Record the client and the template on every record.
- A public AgentX truth (`aisim data fetch --category e2e --purpose full-evidence`) holds
  per-request rows, metrics and observed settings. It lacks the snapshot, harness and cache
  receipts that `scripts/e2e_accuracy/agentx_inputs.py` needs; the accuracy CI reads those from a
  private dataset
  ([E2E accuracy campaigns](../../../../docs/ci/accuracy.md#e2e-accuracy-campaigns)).
  Recover only what the public rows determine, such as the initial plays, lane order, corpus
  cursor and output lengths. Prepare the corpus with the collection's own script, for the Qwen
  collection `normalize.py --prepare-corpus`
  ([its README](../../../../benchmarks/evidence/accuracy/qwen-weka/README.md#normalization-and-hf)).
  Record each recovered input as a truth `Assumption` with status `estimated` and its derivation.
  Name every input the truth did not record, such as the snapshot cut times, as a replay
  difference on every record.
- InferenceX AgentX points kept as raw evidence in the layout that
  `scripts/e2e_accuracy/agentx_cache_points.py` reads (dataset manifest schema
  `aisim.inferencex-agentic-raw/v1`;
  [its guide](../../../../docs/ci/accuracy.md#inferencex-agentx-points-from-the-private-cache)):
  never write their replay configuration by hand. `fetch` the points at a full dataset commit,
  build each point's configuration with `config`, then replay and score it with `run`. Read
  `--help`: pass the model's directory with `--model-dir`, and the performance-data version
  (`engine.backend_version`) with `--database-version`. The script maps the settings the worker
  resolved at startup, fails on a setting replay cannot represent, lists every other unconsumed
  setting as not modeled, verifies every byte it reads, and replays the observed output lengths
  with hashed overrides. It prices host cost only from `--serving-host-cpu` (the pinned host-cost
  lookup) or from fields you add with `--engine-set`; run each point without and with it as
  [host CPU overhead](#host-cpu-overhead) says. It maps only aggregated SGLang points with tensor
  and expert parallelism; other points fail explicitly. Its `result.json` is not an eval record:
  write one as [eval records](evaluate.md) says.

## Host CPU overhead

Replay prices host CPU work in front of the engine through `engine.tokenization` and
`engine.extra_cpu_overhead`, set by hand or filled from measured host-cost data
([measured CPU overhead](../../../../docs/replay/engine/README.md#measured-cpu-overhead)). SGLang
workers with `frontend` or `host_profile` price their frontend stages instead, the tokenizer
included, and replay rejects both blocks on them
([SGLang host loop](../../../../docs/replay/engine/workers.md#sglang-host-loop-frontend-and-vision)).
After the engine, `engine.detokenization` delays every token the client receives, so it moves TTFT
and TPOT
([response detokenization](../../../../docs/replay/engine/README.md#response-detokenization)).
AISim has no default yet for an unmeasured deployment: replay then prices no host overhead, and
predicted TTFT reads low, more so on long prompts.

- When host-cost data exists for the deployment (step 4, or published host-cost data that matches
  the deployment), replay each point without and with it, and keep both. Label in-sample points
  as [`aisim-onboard-cpu-overhead-collect`](../../aisim-onboard-cpu-overhead-collect/SKILL.md)
  defines them.
- On every end-to-end record, state what replay priced:
  - the path: none, the `engine.tokenization` and `engine.extra_cpu_overhead` blocks, or SGLang
    frontend stages from `frontend` or `host_profile`;
  - the values of `engine.tokenization` and `engine.extra_cpu_overhead`, and of
    `engine.detokenization` when the configuration sets it; record an unset block as not priced;
  - the source of each value: set by hand, the host-cost data revision and entry the lookup used,
    or the `host_profile` table;
  - the serving CPU model, the CPUs each server process may use (count and affinity), and the
    frontend, as the truth recorded them; a fact it did not record stays unknown.

  A value measured on another CPU, or on a CPU assumed to be the serving one when the truth
  recorded none, or filled from another framework version by the lookup's closest-version reuse,
  is estimated, not verified; name any assumed CPU and donor version on the record.
- Tokenization and extra CPU overhead sit before the engine. Keep `engine.detokenization` the same
  in the replays without and with host cost, compare TPOT between them, and explain any shift
  before you report either.

## Step MAPE

The measured side is the producer's forward-pass boundary for each observed step; the predicted
side prices **that same scheduled work** (requests, new and cached tokens, decode KV, per-rank
identity, graph mode), never the simulator's own schedule. Joining steps by index across separate
runs is invalid. In this repository, `scripts/fpm_accuracy/score_sglang_steps.py` (`score`, `merge`)
and `scripts/fpm_accuracy/run_fpm_accuracy.py` implement these rules. `score_steps` in
`scripts/e2e_accuracy/agentx_learned.py` scores the held-out seed-7 steps of the published
captures that its `STEP_CAPTURES` lists, Dynamo-native vLLM captures included: decode and prefill
steps, not mixed ones. Prefer them over new scripts. A new scorer is its own tooling change, and
for operation-level timing it follows replay's query convention (`op_level_query` in
`agentx_learned.py`). Capturing new steps, capture provenance, the pinned scorer build and the
timing configuration it reads are in [step capture](step-capture.md).

- For each step with measured latency `y > 0` and prediction `p` in the same units:
  `APE = 100 * |p - y| / y`, `signed_error = 100 * (p - y) / y`.
- **MAPE** is the arithmetic mean of APE over the predicted steps. Not the error of averages, not
  median APE, not token-weighted. Report its standard error with it.
- Count eligible, predicted, unavailable, failed and excluded steps. An invalid or zero
  measurement is flagged, not clamped; a zero or refused prediction is unavailable, not 0 %.
  Unavailable predictions stay in the denominator of coverage.
- Report all, prefill, decode and mixed steps separately (per forward pass for speculative
  decoding), by workload cell, with signed bias and large-error examples.
- **Ranks.** With attention DP, require every rank at an iteration; the observed step is the slowest
  rank, dummy ranks included. Never sum simultaneous rank times or drop dummy-rank timing. Label
  the step's workload with the evaluator's representative-rank rule, not a hand-picked rank, and
  re-read the rank contract for every new trace format.
- **Reconstruction.** When step identity is inferred from aggregate logs instead of recorded, report
  exact, inferred and exact-after-inference steps separately. Without request ids, reconstruction
  holds only with fixed input and output lengths, end-of-sequence ignored, prefix caching off, a
  stable scheduler order and speculation off. Extra generation tokens beyond the decode count fix
  the step's recompute coordinate, not which request owns it. Unresolved lifecycle identity, or a
  reconstructed KV length beyond the observed capacity, is unavailable evidence, not an
  interpolation miss; never fabricate KV histories to raise coverage.
- **Leakage.** Prediction inputs exclude the observed latency; an online regressor predicts a step
  before learning it. Compare predictors on the same ordered membership, and also on their common
  successful set when their coverage differs.
- **Pooling.** A pooled MAPE is the micro average over the steps of all pooled cells, from their
  sums, with the denominators. Pool only compatible inputs: one estimation mode, held-out data
  only (no calibration-seed or warm-up shards unless labelled diagnostic), and the same phase
  rules. A mean of per-cell MAPEs is a separately labelled macro average. A low MAPE on a small
  surviving subset does not qualify a model.

## End-to-end TTFT and TPOT

### Reuse existing end-to-end measurements

Look for public measurements before collecting, for example
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX) results and recipes, including its
AgentX points. Reuse a measurement only when model, checkpoint precision, GPU and topology,
backend and runtime version and workload match, and record its source URL, artifact ID and hash,
source commit, runtime image and metric units. Pin the benchmark repository at the revision that
produced a reused result. Retrieve each reused result's backing config, run identity, metrics file
and server logs, fetching only the files the matched cells need; do not assume one file layout
across releases, and never match on a dashboard view or summary table alone. Import InferenceX
results with `python/aisim/src/aisim_core/data/infx_ingest.py`; an importer fix is its own tooling
PR. Evaluators read the frozen snapshot it writes through `aisim_core.data.e2e.load_e2e`.

Truth from another build than the target runtime (for example a nightly) does not match, so do
not reuse it as validation of the target runtime. If the user still wants it scored, label each
point with both builds and report the score as validating the truth's build only. Reused
TTFT/TPOT does not satisfy step validation.

### Collect a few points

Collect only the points no reuse covers, and only with the user's GPU authorization. Start with
the fewest points that answer the user's question.

1. Use the public recipe that applies to the cell (for example InferenceX's), pinned at its
   current revision; otherwise the framework's own benchmark recipe; otherwise an explicit custom
   campaign, and state why.
2. Keep that recipe's benchmark client, flags, workload and measurement semantics. Adapt only
   cluster plumbing (storage, namespace, allocation) and record each change. A modified run is not
   an official result.
3. Run on the target runtime. Keep the server's resolved settings for replay, per-request rows
   (request ID, actual input and output lengths, timestamps) for scoring, and the serving host's
   CPU model, the CPUs each server process may use (count and affinity) and the frontend. Host
   costs depend on them
   ([`aisim-onboard-cpu-overhead-collect`](../../aisim-onboard-cpu-overhead-collect/SKILL.md)).
4. For AgentX workloads, follow [AgentX truth](agentx-collect.md).

### Use the same serving experiment

Replay the measured experiment: the original workload or trace, arrival timing or concurrency,
actual input and output lengths, warmup, error counts and the measurement window. Mean ISL and OSL
alone are not a matched workload. Replay the observed output lengths, leave the corpus otherwise
unchanged, and record every override with its hash.

### Reconcile metrics before computing errors

- **Requests.** Replay's headline latency covers completed requests only. Compare request counts
  and terminal states before latency
  ([completed and incomplete requests](../../../../docs/getting-started/understand-results.md#completed-and-incomplete-requests)).
- **TTFT.** Identify the clock start and the first-token event, and say whether TTFT was measured
  at the client or the server. Client TTFT may include queueing, transport, tokenization and
  frontend work; record the boundary rather than subtracting unexplained overhead. An isolated
  prefill duration is not end-to-end TTFT.
- **TPOT.** Verify the producer's definition against replay's
  ([latency populations](../../../../docs/getting-started/understand-results.md#latency-populations)).
  Commonly, per request, `(last_token_time - first_token_time) / (output_tokens - 1)` for requests
  with more than one output token, then the mean over requests. Token-weighted ITL, latency
  divided by OSL and reciprocal throughput are different metrics. Speculative bursts follow the
  benchmark's own accounting.
- Single-token, failed and cancelled requests need explicit inclusion rules; undefined TPOT is not
  zero. Match actual output lengths, not requested OSL.
- Compare mean to mean and a percentile to the same percentile; never infer percentiles from means.
  Compute both percentiles with the same estimator. Replay's report uses nearest rank and AIPerf
  interpolates linearly
  ([latency populations](../../../../docs/getting-started/understand-results.md#latency-populations));
  when they differ, recompute one side from per-request rows.
- Convert units once (some exports are seconds, replay reports milliseconds).

### Score

Score TTFT and TPOT **separately at each matched operating point**, and name the statistic of
every number.

- **Point statistics** (for example a published mean or percentile): compare the same statistic,
  then compute MAPE over the valid point pairs. This is point-level error of matching statistics,
  not request-level MAPE.
- **Per-request rows** (AgentX points, your own runs): pair each measured request with its replayed
  request by request ID. AgentX points use the in-repo definitions in
  `scripts/e2e_accuracy/agentx_metrics.py` and `per_request_errors` in
  `scripts/e2e_accuracy/agentx_cache_points.py`: the unsigned per-request error with its standard
  error, and the request-mean and per-request quantile errors, each with a bootstrap standard
  error over requests. Report each one with its standard error.
- Score over every measured request. A request leaves the score only when a metric's definition
  names the exclusion, and then it is counted.

Report signed bias, coverage and latency-versus-load plots. When pooling cells, state whether
points, requests or cells carry the weight. Report saturation, timeouts and missing predictions
instead of trimming the high-concurrency tail after seeing the scores.

## Decide and hand off

- Pass or fail only against the agreed thresholds and required coverage; otherwise report
  `measured, no threshold`, `failed` or `pending evidence`. A validation covers only the layers
  and cells it scored.
- A miss is not fixed here. Hand it to [`aisim-gaps-no-gpu`](../../aisim-gaps-no-gpu/SKILL.md)
  with the paired rows and records. After a fix, rerun the same frozen comparison and keep before
  and after evidence.

Deliver the per-cell comparison, raw paired rows, manifests and hashes, configs and commands,
findings from processed logs
([rules for every step](../../aisim-onboard/SKILL.md#rules-for-every-step)), job IDs, exclusions
and failures, and measured-versus-predicted plots. Keep outputs local unless
publication is authorized; never hand-edit generated dashboard payloads.
