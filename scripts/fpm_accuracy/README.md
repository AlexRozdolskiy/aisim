# FPM accuracy evaluation

Development-only evaluation code adapted from NVIDIA AISim FPM Gym at
`e8221729db2802e822f6919fd68bc2941743385b`:
[Public migrated source](https://github.com/ai-dynamo/aisim/tree/4acab657e054b0ac135599b3a5206899cf831c3e/scripts/fpm_accuracy).
This is the modified public copy, not a mirror of the predecessor revision.

Licensed under Apache-2.0 with maintainer-confirmed migration permission.
See the root THIRD_PARTY_NOTICES.md and LICENSE.

HF manifest/protocol loaders, rank-aware measurement types, FPM staging, and
worker-isolated regression adapters retain upstream behavior. Imports were
renamed to `fpm_accuracy`; the op-based adapter and experimental registry were
removed. Unused presentation metadata and its conversion helpers are omitted;
the worker schema and MoE mapping required for evaluation are retained.
Unsupported measurement protocols remain visible as unsupported
configurations; missing protocol identities and corrupt inputs still fail closed. `evaluate.py` reduces each shared measurement stream directly into
overview and per-variant heatmap aggregates. Optional notification evidence retains observation-order hashes
and compressed percentage-error sequences separately from public Pages artifacts; it does not retain
raw measured or predicted latencies. See [weekly reporting](../../docs/ci/accuracy.md#weekly-accuracy-report).
The public `skipped_count` combines excluded and unavailable source observations;
the Overview labels this count “excluded or unavailable.” It does not mean
that all of these observations were deliberately filtered out.

Native AISim imports remain deferred in the adapted adapters so parser and fake
predictor tests work without an installed native extension. The real campaign
checks that the native SDK is installed before evaluating any case.
When the evaluated wheel provides `ForwardPassPerfModelConfig`, both FPM and
regression use `best_available(config)`, with explicit mode, worker identity,
and migrated tuning options. Native FPM retains its compatibility adapter for
older branch wheels that do not provide the canonical configuration type.

The upstream op-based adapter is still removed. A new, opt-in op-level
baseline (`AicOpLevelPredictor`) scores AISim's operation-level timing on the
same measured steps:

```bash
python -m scripts.fpm_accuracy.run_fpm_accuracy ... --op-level-config op_level.json
```

`op_level.json` is a JSON object of `ForwardPassPerfModelConfig` fields that the
worker record does not carry. Examples are `backend_version` (the queryable
database version), the quantization modes, `attention_backend`,
`moe_kernel_source` and `enable_shared_layer`. Use `{}` when the record is
enough.

The baseline reads no FPM artifact. It runs with silicon data,
`fallback_policy: deny` and correction disabled, and it is never tuned. The
summary then lists `op_level` after the default methods. Without the option,
the published methods and output are unchanged.

The two methods score different populations. `op_level` prices every eligible
measured step, because it trains on nothing. `learned` scores only its held-out
subset. Their MAPEs are therefore not directly comparable. Compare them on the
same steps before ranking them.

Gym regression selects the measured signed 4×1 lazy configuration through
`estimator_config`: attention/MoE features and retention axes, 64 observations
per store, minimum five observations, ridge 1e-9, no scheduled rebuilds, signed
coefficients, and lazy updates with 1% relative / 0.1 ms absolute tolerance,
window 8, trigger 2, cooldown 1, and startup 10. Explicit adapter options for
capacity, minimum observations, ridge, rebuild interval, or legacy bucket grid
remain supported. An explicit canonical `fpm_regression.sampling` block retains
its Rust-resolved axes, grid, and capacity, including an explicitly chosen 4×4
grid; the Gym grid applies only when neither sampling nor legacy grid options
are supplied. This selection is local to the Gym regression adapter; the
shared AISim 4×4 eager defaults and AgentX/ShareGPT/LongBench recommendations
are unchanged. See the [measured configuration](../../benchmarks/evidence/fpm-regression/README.md).

Rust normalizes and validates this configuration before construction. Wheels
that cannot represent or preserve its signed/lazy controls report regression
as unsupported, with all measurements retained in the coverage denominator.
The evaluator never substitutes an older regression policy. Resolved native
diagnostics retain the complete estimator configuration, and each public result
records the evaluator commit. Historical results keep their original policy.

## Dataset access (unified `ai-dynamo/aisim-data`)

Campaigns read `ai-dynamo/aisim-data` at `main`, resolved to one commit SHA per campaign (nightly job, or a manual run with an
explicit `hf_revision`). New data reaches the public FPM page with the next nightly run, or earlier through a manual run.
`HfDataset.from_hub` uses the shared library (`aisim_core.data`, bound to this checkout by `evaluator_library.py`, so
an older wheel under test never supplies it): it reads `catalog/dataset.json` and `catalog/fpm/index.json`, selects
configurations (`--model`, `--hardware`, `--configuration`; all current ones by default), and only then fetches the selected
envelopes' files, hash-verified, into `AISIM_DATA_CACHE`. Artifacts of role `fpm-provenance` (source archives and logs, 75 % of the
FPM bytes) are not read by any evaluation and are not fetched. Trust chain: dataset index, category index, envelope
`aisim-manifest.json`, legacy `manifest.json`, then the measurement and FPM hashes it names, as before.
For unified catalog entries, each FPM metadata path must resolve to a declared `fpm-library-metadata` sidecar, whose size and digest
are checked against the envelope. Ambiguous logical mappings are rejected before loading a case.

The moved files still embed the legacy `data/<model>/...` spelling, so `configuration_path`, the configuration identity
(`configuration_path@snapshot_id`) and observation IDs keep their pre-move values, and `HfDataset` maps them to the physical
`data/fpm/<rest>` path when reading files and building links. Case IDs do not keep them: `_case_id()` hashes the dataset
repository and revision, so every case ID changes across the repository move (and with any revision change). To compare
results across the move, join the old and new runs on the configuration identity and observation ID, never on the case ID. The legacy `catalog/index.json` layout is still read for
checkouts that have no `catalog/dataset.json`. Historical snapshots are not in the default index; explicit history reads need
the local tree (`HfDataset.from_local`).
Pins of the other consumers (profiles, recipes) are set in one step by `scripts/ci/set_fpm_dataset_pin.py`.

Local dataset checkouts retain their strict root boundary. Catalogs,
configuration and measurement manifests, and FPM sidecars share the strict
public-contract JSON parser: duplicate keys (including nested keys) and
non-finite constants fail even when the pinned bytes match their hashes.

Daily campaigns load only current configuration snapshots, including all their
eligible FPM variants and hash-verified measurement evidence. Unrelated archived
snapshots do not gate the current overview. Explicit history reads still require
the recorded manifest hashes and validate all historical snapshots; their cache
is separate from current campaign membership. Optional override selectors are
validated against current snapshots first, so current-only overrides do not
require archived files. Selectors absent from the current snapshots still require
full-catalog validation, including the local files for historical bindings.

Schema v7 FPM pairs retain hash, row-count, base-configuration, and internal
sidecar/Parquet consistency validation. Selector flags must be booleans, the
model-config hash must be a lowercase SHA-256 (or the producer's empty legacy
identity), and other execution fields must be nonblank strings. Optional v7
collection selectors (`measurement_policy`, `state_protocol`, `timing_boundary`,
`measurement_repeats`, `warmup_repeats`, `sglang_allocator_max_split_size_mb`,
and `sglang_allocator_policy_sha256`) are also checked against every Parquet row
when present. A matching first row does not admit mismatched later rows.
Repeat counts and allocator size must be integers: warmups may be
zero, while measurements and allocator size must be positive. The allocator
policy hash must be a nonempty lowercase SHA-256. Unknown selector fields still
fail closed; older v7 pairs need not include these optional fields. This does not
establish a binding to an authoritative execution identity in the selected
configuration. Every v7 pair is therefore rejected by native staging, even if
its sidecar and rows agree. Supporting v7 prediction requires that binding and
an adapter that carries the full identity; this change does not add either.
Measurements still participate in coverage and worker regression, which does
not consume FPM pairs. Unknown schema versions and corrupt pairs fail closed.

Decode context parallelism (`dcp`) is a separate identity dimension from `cp`.
Legacy manifests, sidecars, and parquet files without `dcp` mean `dcp=1`;
non-default values must agree across all three. Native FPM currently has no
DCP input, so `dcp>1` is reported as unsupported with measurements retained in
coverage. Worker-isolated regression continues to score the same observations.

Listener window and single-rank chronology keys use milliseconds so mixed
streams preserve predict → score → tune ordering. Missing MoE parallelism
defaults to one; malformed values and unknown recorded precisions fail closed.
Worker regression verifies required store names before scoring and reports
contract mismatches in Actions logs while retaining measurement coverage.

The `fpm-accuracy` group in [`../pyproject.toml`](../pyproject.toml) declares evaluator dependencies. `requirements.txt` locks
their transitive dependencies and distribution hashes for Python 3.12; CI
installs it with `--require-hashes`. Regenerate with:

```bash
uv pip compile --group scripts/pyproject.toml:fpm-accuracy --generate-hashes \
  --python-version 3.12 --universal \
  --output-file scripts/fpm_accuracy/requirements.txt
```

Install test tools such as pytest separately from the hash-checked campaign
requirements; they are not part of the daily evaluation environment.

The selected AISim wheel and its runtime dependencies are installed separately
because evaluated branches can declare different runtime requirements. The
campaign checks the wheel hash and runs `pip check` after both installs.

## Dashboard migration

The files under `dashboard/` adapt the corresponding
`src/aisim_fpm/dashboard/{data,measurement_heatmaps,visualization,visualization_diagnostics}.py`
from Gym revision `f934c030afc3a03cb04d8f3ff4709194f7445c98`; see the
[public dashboard migration](https://github.com/ai-dynamo/aisim/tree/379d33493610e9adf234374a84bee3be74ccecb8/scripts/fpm_accuracy/dashboard).
Copyright NVIDIA CORPORATION & AFFILIATES; Apache-2.0, under the existing
maintainer-confirmed migration permission. Imports were renamed, unused data
contracts and the GitLab publication helper removed, and publication moved to
qualified GitHub artifacts. Tests in `tests/fpm_accuracy/test_visualization.py`
adapt the upstream file of the same name; dashboard fixtures are synthetic
outputs from those test cases.

Measurement bins and native-rank axis semantics are preserved. Error heatmaps
share measured bins and accumulate alongside prediction, without a second
scoring pass. Only the selected variant contributes to Overview and Trends;
Slice Detail retains every evaluated variant. Measurement-only 3D assets are
produced once per pinned campaign by `scripts/fpm_accuracy/prepare_fpm_measurements.py`.
That script traverses current HF snapshots, matching branch accuracy.
Archived source snapshots do not gate fresh current measurement publication. See the public
[dashboard README](../../pages/fpm-accuracy/README.md) for storage and rollout.

## Columnar measurements and collection metadata

The reader accepts catalog v5/v6, configuration v3/v4, and measurement v4/v5.
Storage format is explicit and separate from the semantic measurement protocol.
Versioned Parquet representations decode into the same rank/grouping validators
as legacy JSON/CSV. Integer nanoseconds, nulls, rank order, and logical source
record IDs survive conversion. `ordering_index` preserves the previous file
ordering for equal timestamps; Parquet row groups do not define observations.
Grouped, benchmark, and reduced-record readers use the stored `source_row`,
including noncontiguous IDs, when binding observations to collection runs.
Reduced records keep optional source provenance nullable; a missing source file
or original row is not an empty supplied value. Supplied empty filenames and
nonpositive original row numbers still fail validation. Synthetic reduced-record
counters retain their evaluation order independently of logical record IDs.
Visualization-only diagnostic grouping uses the same format dispatch and logical
record references, including duplicate-rank exclusions for unsynchronized streams.

Measurement v5 `collection_runs` binds metadata to truth file IDs and disjoint
half-open logical record ranges (one-based; `null` selects the whole file).
Overrides and accepted observation membership restrict which runs enter public
summary/detail v2 assets. Missing metadata in historical evaluations remains
Unknown. Request metrics are separate Parquet evidence; only compact chart JSON
is served publicly. No source request IDs or prompt text enter chart assets.

## SGLang serving-step scoring

`score_sglang_steps.py` scores a performance model against forward-pass steps recorded from a live SGLang server,
for any model the evaluated wheel can price. Capture a run with the `aisim_core.fpm_hooks` launcher and recorder
(per-request lengths, accept lengths and per-category device time on the FPM the scheduler emits), then split it:

```bash
python -m scripts.fpm_accuracy.build_sglang_step_shards RUN_DIR --out SHARD_ROOT
python -m scripts.fpm_accuracy.score_sglang_steps score --shards SHARD_ROOT --timing-config timing.json \
    --cell h200-tp2-ep2-c8 --gate prefill=10 --gate verify=5 --gate draft=5 --gate draft_extend=5 \
    --out result.json --pairs-out pairs.jsonl.gz
python -m scripts.fpm_accuracy.score_sglang_steps merge --result a.json --result b.json --label h200 --out h200.json
```

- Shards are `step-capture/seed<S>/c<C>/{warmup,profiling}.jsonl.gz`. The builder takes each window from the
  AgentX client log of the tier and lists every shard with its SHA-256, and every window of every tier with its
  record count (`windows`; a warm-up window may hold none), in `step-capture/manifest-<run>.json`. The builder
  fails on a record without valid `scheduled_requests` counts (it is not an idle heartbeat), on a tier directory without a client log, a tier without a finished profiling window, on two directories for one seed and concurrency,
  on a busy record without a finite receive time, and on a profiling window with no busy record, so the manifest never hides a
  missing tier. Shards and
  the manifest are staged outside `step-capture/seed*` and installed only after every window has
  passed; they are installed by hard link, which is atomic and never replaces an existing file (a file system without
  hard links is an error, since a copy could be seen half written), the manifest first so that a scorer which looks
  mid-installation finds a listed shard missing and stops. If an installation fails or is interrupted (a `KeyboardInterrupt` after a link is made included: each install is recorded before its link) the files this attempt
  linked are removed (the shards first, the manifest last; a file that is not a link of this attempt's staged file, such as another builder's, is never removed), so a failed build leaves nothing a scorer could find and the output path can be reused. If a removal itself fails, the `.staging*` directory stays (the scorer refuses a tree that has one) and the install error carries a note naming the files that remain: confirm that no builder is running and build into a fresh `--out`. Removing only the `.staging*` directory is not safe, since final links of the interrupted attempt can remain. `build()` and the command both install a manifest
  (by default `manifest-<run>.json`). A custom
  `--manifest` must be a `manifest*.json` directly under `<out>/step-capture`, where the scorer looks (elsewhere it
  would score the shards without checking a hash); `build()` refuses any other location with a `ValueError` before it
  publishes anything. A client log whose last warm-up and profiling markers come after its
  last `PhaseRecordsStats` (a retry that did not finish) has no finished window. Shards have no time or name in their
  gzip header, so a rebuild is byte-identical. Text is read and written as UTF-8. The scorer rejects a shard whose hash differs from its manifest
  (checked on the bytes it prices, not only on a first read; in a tree without a manifest the digest of each selected
  shard when it was listed is the reference, so a shard replaced before it is read is refused too), a manifest that
  lists no step shard (each manifest is checked on its own), several shard paths for one seed and concurrency (`seed7` and `seed07`), and a record whose
  `version` is not 1; the rows are parsed from, and the recorded digest is computed over, the same bytes (the shard is read once more
  after the manifest check, and that second read is the one that is compared with the manifest). The hash and missing-file
  checks apply to the selected seeds and window. A shard directory with a `.staging*` directory beside it (a build that
  is publishing, or was interrupted) is refused, as is a tree whose shards or manifests changed while they were read (a
  manifest is read once and its bytes are compared again at the end, so one rewritten under the same name counts), or
  that holds a listed shard which appeared after the directory was listed, so a part of a build is never scored.
  `--seeds` (default: the held-out seed 7) names seeds that must each have a shard: a requested seed without one is an error, not a reported seed. Two
  shard paths with the same decompressed content (one capture copied under two tiers) are an error, so its steps are
  not priced twice; `--out` and `--pairs-out` must be different files, and neither may be a file the score reads (the timing configuration, the intervals file, any manifest or any shard of the tree: the same path, a symbolic link or a hard link of it); `merge --out` may not be one of its `--result` files. A shard record whose `num_prefill_requests` or `num_decode_requests` is missing or is not a non-negative integer is an error naming the line (a negative count would read as no work and leave without a row).
- `score` options and defaults: `--seeds` 7, `--window` `profiling` (`warmup` for diagnosis), `--drop-shifted` `auto` (`auto` drops
  steps whose device time landed on an adjacent record when the shard's records carry device-time categories, `on` always,
  `off` never; the resolved mode of each shard is `inputs.drop_shifted`), `--min-steps` 30, `--gate` none (`measured, no
  threshold`), `--mtp-phase-ops` none, `--exclude-intervals` none, `--pairs-out` none (its digest is that of the bytes this run wrote; the scorer also refuses a tree whose shards or manifests change while they are scored, and records the scorer commit it started with, none if the checkout changed meanwhile). A result records `schema`
  `aisim.sglang-step-accuracy/v2`.
- `--timing-config` is the `ForwardPassPerfModelConfig` mapping a replay compiles (model, system, backend,
  version, parallelism, quantization, `nextn`). Using the replay's own file keeps step and E2E scores on one model.
- Scoring defaults to the held-out seed 7 profiling window; seed 42 is for diagnosis. Prefill, decode (a speculative
  round is one recorded iteration), mixed steps, and the `verify`, `draft` and `draft_extend` parts of each scored
  speculative round are scored separately, with MAPE, standard error `std / sqrt(n)`,
  signed bias, median and p90, and bins by decode requests and prefill tokens. Idle heartbeats are not steps.
- Phases are per forward pass, as AISimLab defines them. Without speculation an iteration is one forward pass
  (`prefill`, `decode`, `mixed`). With speculation an iteration holds several, so the scorer reports two levels: the
  `phases` (forward level) are `prefill` (the `extend` device-time category), `verify` (`target_verify`), `draft`
  (`eagle_draft`, the draft decodes of one iteration summed into one case) and `draft_extend`
  (`eagle_draft_extend`, from decode iterations; the draft extend after a prefill is timed inside `extend`, so a
  prefill forward is priced with the draft prefill ops too), each against the sum of the estimator's operations
  (`estimate_forward_pass_detailed`) whose names match `generation_`, `draft_.*_decode_`, `draft_.*_extend_`, or
  `context_` and `draft_.*_prefill_`; the `iterations` are the
  recorded `wall_time` of whole prefill, decode and mixed iterations, which latency is made of, reported but not
  gated. Override a pattern with `--mtp-phase-ops <prefill|decode>:<phase>=regex`; an estimator without the
  breakdown (`AttributeError`), or an iteration with an operation that matches no pattern (its time would be missing
  from every forward pass) or more than one (it would be counted twice), leaves the forward passes `unavailable`
  as `prediction_unsupported:`. An operation named `iteration_*` in a decode iteration (the GPU work and idle between
  the forwards' device timers, such as sampling or a state commit) is priced in the iteration only: the iteration
  row counts it, no forward pass does, and it is not unassigned; one that a `--mtp-phase-ops` pattern also matches is
  ambiguous. A response without rank or operation evidence (a learned, regression or whole-model estimator) leaves them `unavailable` as `prediction_unsupported:` and keeps the iteration's own score, and the estimate's `correction_factor` multiplies the phase sums (the operations are uncorrected; a factor that is not a positive finite number leaves them `unavailable`). A breakdown that raises `ValueError` or `RuntimeError` after the iteration priced
  leaves them `unavailable` with the message (`prediction_error:` in the record); a malformed one (a `max_rank` outside `ranks`) stops the run. A forward pass with no usable measurement is `invalid` on every path
  (the record drops it from the truth table), unless its iteration was dropped.
- Every `--pairs-out` row carries a unique `case_id` and the step's `phase`, `batch_size`, `num_tokens`,
  `context_len`, `lanes`, `verify_width` (the verification width SGLang records as `spec_num_draft_tokens`, 4 for 3
  speculative steps: the draft tokens plus the verified root) and `accept_length` (the mean of the recorded accept
  lengths). `write_step_eval_records.py` renames the last two to the AISimLab step inputs `num_draft_tokens` and
  `accept_len` in the record's `inputs_json`.
- `--gate` takes the nominal gate; a phase passes up to the gate plus one point, and the result keeps both.
- Decode counters are packed by the verification width (the speculative depth plus one: `nextn`, or the depth of
  `speculation: {kind: mtp, params: {depth}}`; the native configuration refuses both together, even equal, and no other
  scheme is scored) and prefill KV is the cached prefix, the
  operation-level query convention of `scripts/e2e_accuracy/agentx_learned.py`. A mixed step keeps its decode
  counters unpacked (SGLang degrades its running requests to one-token decodes) and its first
  `num_prefill_requests` list entries are the prefill requests. A decode step recorded at a verify width other
  than the configuration's is `invalid`, not repriced, and so, for operation-level scoring, is a step with prefill requests and no usable
  `past_kv_lengths` (its cached prefix is unknown, or an entry the query sums is not a non-negative integer; a pure prefill needs exactly one entry per request, a mixed step
  at least one per prefill request). Only `estimation_mode` `op_level` and `fpm_learned` are scored (`auto`, unset, `fpm_interpolation` and `fpm_regression`
  may be selected or fallen back to by the runtime, which would read the packed query as counts). The native decoder
  reads `forward_model` as an alias of `estimation_mode`, so the scorer and the writer do too (`estimation_mode()`);
  a configuration that sets both is an error. `fpm_learned` also needs `fallback_policy` `deny` (the native configuration refuses it otherwise; the scorer says so before it builds an estimator). Operation-level scoring needs `fallback_policy` `deny` (with fallback allowed the runtime may select another
  estimator that reads the packed query as counts, and it does not report which). A timing file that lists a key twice in one object is refused (a plain JSON decode would keep the last). A
  `device_time_s_by_category` that is not a mapping reads as no device times (the forward passes are `invalid`, or
  `dropped` when an interval covers the record). A configuration with `estimation_mode` `fpm_learned` is asked
  with the capture as recorded (no prefix check applies to it), as `agentx_learned.score_steps` does. Configurations with attention DP above 1
  (`attention_dp` or `attention_dp_size`) are rejected.
- `--exclude-intervals FILE` (JSON list of `{start, end, reason}` in unix seconds) drops the records received inside
  an interval, for example the seconds around a late Triton kernel load or a CUDA allocator retry that the serving log
  recorded inside a profiling window (a JIT compile inflated one decode step 30x). Every interval needs numeric
  `start <= end` and a reason. With intervals, a busy record without a finite `received_unix_s` (a tree the builder did
  not write) is an error naming the shard and record, because its interval membership is unknown. The scorer result counts the drops; the reason of each is on its `--pairs-out` row.
- Unavailable predictions, non-positive measurements and steps whose device time landed on an adjacent record
  (SGLang 0.5.20; target category `extend`, `target_verify` or `decode`) are counted next to the MAPE, never scored
  as zero. The builder keeps busy records with no `wall_time` (or a non-positive one) so they show up as `invalid`,
  and counts the busy records it leaves outside the windows in the manifest. `--gate` reports `pass` or `fail` for a
  phase that has a prediction for at least 95 % of its priceable steps (`coverage`) and `--min-steps` scored steps;
  `incomplete` below that coverage, `unsupported` when at least `--min-steps` steps could not be priced at all,
  `pending evidence` when there are too few steps; without a gate the result is `measured, no threshold`.
- A `--gate` on a phase the configuration does not produce is refused: `prefill`, `verify`, `draft` and
  `draft_extend` when it speculates, `prefill`, `decode` and `mixed` when it does not. A gated phase with no steps is
  `pending evidence`, not absent. A gate must be a finite percent. A recorded `spec_num_draft_tokens` that is not a finite number, or is negative, makes the
  step `invalid` (zero is the plain-decode sentinel), with no NaN in the pairs file. A prediction whose error against a
  usable measurement is beyond 1e100 percent (a measurement of 1e-160 s) is `unavailable`, so the pooled sums stay
  finite and the step still counts against `coverage` and stays in the truth table; a corrected estimate that is not
  positive and finite is `unavailable` too. A missing, null, non-finite, non-numeric or overflowing (`1e308` s is infinite in ms) `wall_time` or device time is an
  `invalid` measurement, and a NaN or infinite value in a row (a device-time category, an accept length) is written as
  null, never as a number in the pairs file (a mean that overflows, `[1e308, 1e308]`, is null too). The result records the model's `config.json` digest as it was
  when the estimator was built (`inputs.model_config_sha256`; `inputs.model_local` says whether the SDK read `model` as
  a directory, a relative path included; null digest for a hub id), the digest of the system spec the estimator resolves (`inputs.system_spec_sha256`: named only for explicit
  `systems_paths` when every root that holds `<system>.yaml` holds the same file, since the root that built the estimator
  is not reported; null when the roots differ, are omitted or `default` (the SDK resolves those from its environment or
  default dataset), or a data pin replaced them), the directory each explicit `systems_paths` root resolved to when scoring
  started (`inputs.systems_roots`, one real path per root; a configured root that does not exist is refused before the estimator is built, since the estimator would open it by its configured string; null when the roots are
  not explicit, or when the configuration restores a state snapshot (`estimator_config.state_snapshot`): a packed native snapshot replaces `systems_paths` with its own roots, so the configured roots and their spec are not what the estimator read, and the digest and roots are then null, the writer asserting the operation-data revision and needing `--assert-system-spec`; the system spec digest, these roots and the estimator come from one resolution of the links, the estimator being given the resolved real paths, so a link that moves meanwhile cannot make them describe different data; a root that resolves differently by the end of the run is an error) and the resolved shifted-step mode of
  each shard
  (`inputs.drop_shifted`) next to `phase_ops`; `--min-steps` is `min_steps` in the result. `runtime.scorer` names the scorer
  file's SHA-256 and, in a git checkout, its commit and whether the file differed from it; `runtime.distribution` names the
  installed AISim distribution (the version does not name a commit).
- `write_step_eval_records.py` turns a cell's `--pairs-out` rows into an `aisim-eval/v1` record (AISimLab producer
  conventions: per-case Parquet, step `inputs_json`, `prediction_unsupported:`/`prediction_error:` exclusions). It
  needs the AISim runtime, and writes only held-out profiling results unless `--allow-diagnostic` is given. Forward
  passes of iterations that were dropped, invalid or unavailable are counted, not left out. It refuses a pairs file
  that is not the one the result wrote (SHA-256 and window), shards the manifest does not list with the same
  hash, a `--op-latency-pin` that names other operation data than the timing configuration's systems path or the
  data pin the scorer recorded (`runtime.dataset_revisions`, `op-latency`) read, `systems_paths` that name more
  than one operation-data revision (the estimator reads the first usable root), and a timing configuration whose
  system or tensor and expert parallel sizes differ from the published cell's identity, or leave a size that the
  identity declares omitted or ambiguous (`tp` defaults to 1; the estimator requires `moe_tp_size` and
  `moe_ep_size` together and infers neither, so the expert size is known when both are set, or on one GPU when
  neither is). The model is not compared: a local checkpoint is
  pinned by the `config.json` digest the scorer recorded. Every shard the result read must belong to its seeds and
  window, and every case ID must carry its row's seed. `--system-spec` must be the spec of the cell's system (its
  `data_dir` names it) and, when the scorer recorded one, have the same digest as the spec it resolved (the same file
  at another path passes; a spec with the same `data_dir` but other contents is refused); the file is read once for the
  hardware check and the digest. When the scorer recorded none (a data pin replaced the roots, or the roots are not
  explicit) the record's `system_spec_check` assumption says `asserted by the producer`. The `op_data_revision_check` assumption says
  which source verified the operation-data pin (`systems_paths`, `data pin`) or `asserted by the producer`; a root with
  a `..` component names no revision. The revision is read from `inputs.systems_roots`, the directory the scorer
  found, so a link that was retargeted after scoring does not change what the record says (a pin that names another
  revision than the recorded directory is refused). A root the result did not record (a result scored before the field
  existed, or one whose entry is null) can only be resolved at export: the writer still refuses a
  name that contradicts the pin, but records `systems_paths (export-time)` with status `estimated`, because the link
  could have pointed elsewhere when the scorer ran. A revision spelled in upper case is refused (the revision is
  lower-case hex). A directory is named by a whole `[<owner>__]aisim-data-<40 hex>[-<12 hex>]` component, and a root with two components that name different revisions is refused as ambiguous. `--evaluator-revision` must equal the scorer commit the result recorded when that file was unmodified,
  otherwise `evaluator_revision_check` is a producer assertion, and `code_version_check` always records `--code-version`
  as asserted beside the distribution the result evaluated (a result scored before this evidence existed asserts both;
  score it again to verify). A result that names a model but has no `inputs.model_local` (it was scored before the scorer recorded it) must be scored again
  before export: the writer does not infer a local directory from a path prefix. A local model needs the recorded `config.json` digest. The pairs
  file is read once for the rows and its digest. Only an `op_level` result with `fallback_policy` `deny` and, when a state snapshot was restored, its
  `estimator_config.state_snapshot.sha256` pinned is written (the runtime does not report which estimator
  it selected, and a `fpm_learned`, `fpm_interpolation` or `auto` result depends
  on data that the record's identity does not pin), the speculative depth (`nextn` or the MTP depth) must equal the published `speculative_num_steps` (it
  decides how a prefill is timed), and `systems_paths` must not mix a revision-named root with unversioned ones. When neither a revision-bearing path nor a data pin is
  recorded the `op` pin is asserted by the producer. `--manifest` is the `aisim-manifest.json` that publishing the
  configuration writes (`artifacts`, `identity`, `configuration_id`; its shard hashes equal the builder's), not the
  builder's `step-capture/manifest-<run>.json`; the writer raises a `ValueError` naming that format otherwise. The prediction
  identity pins the operation data (the SHA-256 of `op_latency_pin.json` at `--code-version`, as the E2E records do), the timing configuration (without `systems_paths`; a local `model` directory is
  pinned by the hash of its `config.json`) and the `--mtp-phase-ops` overrides, so a changed backend or phase
  pattern is a new prediction, not the same one. It also refuses a result that skipped a held-out shard the
  manifest lists.
- The writer takes only the per-cell result of `score` (schema `aisim.sglang-step-accuracy/v2` with `inputs`, `outputs`, `gates_percent`); the output of `merge` (it has `pooled_from`) pools several cells and is refused with a clear `ValueError`.
- Writer options: `--pairs`, `--result`, `--manifest`, `--dataset-revision`, `--code-version`, `--op-latency-pin`,
  `--system-spec`, `--evaluator-revision`, `--root` and `--producer-name` are required; `--work` (default: a temporary
  directory) holds the Parquet files while they are built, each export in a subdirectory of its own that is removed afterwards (one that cannot be removed is named in a warning once the record is built, or in a note on the error that stopped the export); `--assumption NAME=TEXT` (repeatable, estimated calibration
  note; a value that is not `NAME=TEXT` stops the command); `--allow-diagnostic` writes a calibration-seed or warm-up
  record, which carries the truth assumption `diagnostic` (`true`) so that readers can keep it out of a cell's accuracy (a held-out result is never marked, even with the flag); `--assert-system-spec` exports a result whose scorer recorded no system spec digest (a data pin replaced the roots,
  or the roots were not explicit) with `--system-spec` as the producer's assertion, which the record's `system_spec_check`
  assumption says; without it such a result is refused, because nothing would tie the spec to the predictions. Example:

  ```bash
  # set each variable to the full 40-hex revision: the aisim-data commit, the aisim commit the predictions ran at, the scorer commit
  python -m scripts.fpm_accuracy.write_step_eval_records --pairs pairs.jsonl.gz --result result.json \
      --manifest aisim-manifest.json --dataset-revision "$DATASET_REVISION" --code-version "$CODE_VERSION" \
      --op-latency-pin op_latency_pin.json --system-spec h200_sxm.yaml --evaluator-revision "$EVALUATOR_REVISION" \
      --producer-name q38-step --assumption pricing="a shortcut of the op model" --root dataset/
  ```

  A step record is `submitted` tier. This tool ships no predictor for `verify_record`, so step records are not
  verifier-compatible and stay out of the verify/attest flow. A `--manifest` that lists one artifact more than once is refused.
- Readers of step records. A step record is an ordinary `aisim-eval/v1` record (`truth.layer` `fpm`,
  `prediction.code_path` `op_model_step`, tier `submitted`, status `complete`): no reader in this repository looks at the
  prediction path, so publishing one changes what these readers show for its cell, and the published step records are
  read by them as well (`tests/fpm_accuracy/test_write_step_eval_records.py` runs the writer's real output through each of the first three).

  | Reader | How it treats a step record |
  |---|---|
  | `aisim_core.data.catalog` (`build_catalog`, `Catalog`) | Reads the current records under `eval/` (`current_records`: a record that a successor in the same directory supersedes is left out, and so is not counted in `n_eval_records`) into their (`fpm`, model, hardware, framework) cells. The cell's `acc_*` columns come from the latest complete current record with a MAPE by `created_at` that is not a diagnostic (`aisim_core.data.eval.is_diagnostic`: the `diagnostic` truth assumption is `true`), whatever its prediction path, so a held-out step record is the cell's accuracy (`acc_tier` `submitted`, `acc_record_id`, `acc_mape_pct`, `n_eval_records`) until a later non-diagnostic record of any path replaces it, or until a successor supersedes it. A diagnostic record (a calibration-seed or warm-up step record) counts in `n_eval_records` and never becomes the accuracy, however new; a cell whose current records are all diagnostics has null `acc_*` columns. The cell is `stale` when the record's `spec_sha256` is not the packaged spec of its hardware. |
  | `aisim_core.data.mirror.validate_tree` | The record sits at its identity path, each truth and finding artifact (the truth table and the per-case Parquet) verifies, and a superseding record is not of a lower tier. A changed file is `eval-record-invalid`. |
  | `aisim_core.data.promote` | The closure needs every file the record names and the configuration it evaluated (`truth.configuration_ids`) in the same selection; internal to public promotion also needs the public label and approvals. |
  | `aisim_core.data.validate` (PR validation) | Re-verification needs a predictor factory for the record; none is registered for `op_model_step` (`no_predictor` fails closed), so a step record is not attested `verified` there. |
  | `aisim-onboard` plan (`scripts/plan_catalog.py`) | Counts only `verified` or `qualified` accuracy with a matching prediction fingerprint as reusable, so a cell that has only step records is listed under `evaluate_only`. |
  | `aisim-onboard-validate` record check (`scripts/check_eval_record.py`) | Without `--predictor` it loads the record, checks that its file name is its content hash and reports its `gpu_time` findings. |
  | AISimLab (`aisimlab doctor --lint`, an external tool) | Lints the records against its producer conventions. |
- `merge` pools distinct cells of one seed and window exactly from their sums, a micro average over steps with its
  denominators. It refuses calibration-seed or warm-up inputs without `--allow-diagnostic`, inputs that scored
  the same shard under two labels (compared by the digest of the file, and by that of the decompressed rows where the
  result has one, so one capture built twice counts once; an older result is checked by the file digest alone), and inputs with different `--mtp-phase-ops` or shifted-step modes, or plain and
  speculative cells (their prefill is timed by the iteration wall time and by the `extend` device timer; pooling those
  also needs `--allow-diagnostic`), and cells of different estimation modes (an operation-level and a learned estimator
  are different models); a gated phase that no input has is `pending evidence`. The merged result records `pooling`: whether
  `--allow-diagnostic` was given, which of the phase patterns, shifted-step modes, plain/speculative mix and
  estimation modes the inputs differ in (`mixed`), the modes (`estimation_modes`), and whether the pool is held-out profiling. The scorer refuses a
  shard that no manifest lists once any manifest exists, a manifest that lists no step shard, and a listed shard that
  is missing on disk. The builder never overwrites a shard.

## Scenario comparison

`run_fpm_accuracy.py --scenarios` evaluates the five data populations exposed by
[Scenario Comparison](../../pages/fpm-accuracy/README.md#scenario-comparison):
self-benchmark A, distributed holdout B, strict online C, A+C and temporal B+C.
The nine B/B+C training shares use deterministic, target-blind splits. Every
cell owns fresh predictor state and retains all test observations in its
coverage denominator; MAPE averages successful predictions only.

Protocol v13 admits the first observation at or after each five-second event-time
tick, after prediction and scoring. The first tick is five seconds after the
first test timestamp. Cold start uses the same admission schedule. Missing
chronology is reported explicitly; file order is never converted to a clock.

The adapters construct models through `RustForwardPassPerfModel.best_available`
and prepare GBDT seeds with the AISim SDK trainer. The native API owns tree
updates, hybrid calibration, causal selection and PR #639 mixed composition.
Original-A source hashes bind fallback eligibility; B and C cannot acquire an
A prior. Standalone A+C enables the native quality checker with its defaults.
Frozen hybrid A+C never bootstraps a missing mixed forest. GBDT and selector
append a native mixed checkpoint only after 20 causally admitted observations.

Pure C has no original-A model: initial forests are prepared separately per
worker and native workload store from admitted feedback. Existing store state
survives when another store becomes ready. Offline hybrid/selector retain the
native model's per-worker pools. Cold-start construction contributes to update
time, while initial A/B fitting contributes to preparation time. Native
configuration and aggregate diagnostics accompany each learned result; local
artifact paths are removed from public evidence.

The campaign publishes scenarios only in a complete, checksummed v3 artifact
alongside the exact summary and details. Partial `--configuration` runs remain
smoke evidence and cannot qualify for Pages. Historical paged-C protocols are
not accepted as strict-C results.
