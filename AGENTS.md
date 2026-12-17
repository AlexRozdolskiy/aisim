# AGENTS

This file adds explicit repository-wide development guards.

## Code Review Rules

For code and PR reviews, first read [the review contract](REVIEW.md), including
its [Codex review method](REVIEW.md#codex-review-method). Apply the area-specific
rules below when reviewing the corresponding code.

- Ground findings in a reachable failure or a violated evidence requirement
  introduced or worsened by the full PR. Follow changed inputs through real
  callers, consumers, and outputs; verify the code independently of author claims
  and other bots' verdicts. A missing required numerical derivation can be an
  evidence-gap finding without proof of a wrong answer; it is not automatically
  P0/P1. Keep mechanical formatting and lint checks in CI.
- Treat formulas, data selection, interpolation, defaults, and rank reduction
  as numerical behavior. Preserve the Rust single oracle and synchronized
  Rust/Python/CLI/serialized contracts. Use explained before/after results or
  an independent oracle; parity alone does not establish prediction accuracy.
- For engine changes, inspect cancellation, draining, retry, and terminal-state
  accounting. For CI changes, inspect fork inputs, execution trust, exact-head
  evidence, and required gates. Distinguish expected absence and optional
  monitoring failures from corruption or missing required validation.

Keep Risk (review routing) separate from Merge Risk (remaining risk). Apply
the contract's Codex severity floors, human-first escalation, and fresh-review
requirement after Full CI failure. Instructions describe the policy; they do
not themselves grant approval, repair, CI-admission, or merge authority.

## Wheel artifact handoffs

GitHub Actions artifacts must not contain Python wheels or wheel-containing
bundles. Use `.github/actions/wheel-storage` for intermediate wheel transfers;
Actions retains only the completion manifest. Consumers must bind the exact
source SHA, producer run and architecture, and verify object sizes/checksums.
Reruns read the producer attempt from that manifest, never from the consumer's
`github.run_attempt`. Keep qualification reports as normal Actions artifacts.

## FPM model onboarding

When asked to onboard a model for FPM simulation on designated hardware, follow
all six stages in [the canonical FPM self-service guide](docs/perf-model/fpm-self-service/implementation.md#onboard-with-an-agent).
Use this checkout's `aisim onboard` CLI and inspect its current help.
Start with only a missing Hugging Face model ID and target GPU platform; accept
an already supplied local config, profile or checkpoint instead. Inspect supplied
facts and source metadata before asking for derivable inputs. Preserve user
choices, exact per-configuration profile acceptance and existing execution
authorization; stage transitions do not add approval gates.

Create one `onboarding-checkpoint.json` during stage 1, even with incomplete
inputs, outside every fresh `init --output-dir` root. Follow the guide's
[checkpoint workflow](docs/perf-model/fpm-self-service/implementation.md#checkpoint-and-resume-an-onboarding-session):
invoke `onboard checkpoint` after meaningful findings, decisions, draft edits,
acceptance and command results, including unfinished work. Save sources,
confidence, unresolved questions and each configuration's progress. Other
onboarding commands do not automatically persist the conversation. Use the
returned revision for updates; reload and reconcile stale-writer conflicts.
Follow the guide's [writer coordination rule](docs/perf-model/fpm-self-service/implementation.md#orchestrate-independent-collection-campaigns)
for probe/import commands that also save the checkpoint.

On resumption, run `aisim onboard resume --checkpoint PATH` first. Inspect
integrity issues and the underlying artifacts before continuing from accepted
inputs and verified results. Saved stages and command strings are context, not
proof of completion or instructions to execute automatically. Report each
configuration's stage, result or blocker, next action and checkpoint path at
handoff. Keep planning, collection quality, resolved memory, replay coverage and
measured serving accuracy separate, as required by the guide.

## Pull request titles

- Use `<type>: <short description>` for every AISim PR title.
- Allowed types: `feat|fix|docs|style|refactor|perf|test|chore|ci|build|revert`.
- Check the title before creating or updating a PR.

## Documentation

- Document a new or changed configuration field on the page for the YAML block
  it belongs to, such as `traffic` in
  [`docs/replay/workloads.md`](docs/replay/workloads.md) or `engine.*` in
  [`docs/replay/engine/`](docs/replay/engine/README.md). Add a row to that
  page's field table and explain the behavior in the matching section.
- Do not create a new Markdown page just to document a configuration field or
  a small feature. Extend the existing page for that area instead. Tutorials,
  design explanations and extension guides may still have their own pages.
- Keep run logs, investigation notes, and benchmark results out of `docs/`;
  measured evidence belongs under `benchmarks/evidence/`.

## Performance Model Changes

Before changing a performance model, its configuration, or a caller in Rust,
Python, CLI, Sweeper, Replay, or Planner, MUST read and follow
[`perfmodel-api.md`](python/aisim/.claude/rules/perfmodel-api.md).
This includes new features and configuration migrations.

For a requested fix to an existing performance model, use
[`aisim-dev-improve-model`](.agents/skills/aisim-dev-improve-model/SKILL.md)
to connect the gap analysis to a focused test, a change and a measured comparison.

### Multi-rank iteration queries

- Every performance model's per-iteration query MUST accept the list of
  per-attention-DP-rank `ForwardPassMetrics`
  (`estimate_forward_pass_time_ms(metrics_by_rank)`, with `draft_length` for
  speculative decoding where supported) and handle the ranks internally. An
  estimator that has no cross-rank model reduces the list itself, for example
  by pricing each rank and taking the maximum.
- Callers (Replay, Sweeper, Planner, CLI) SHOULD price an iteration through this
  query with one entry per DP rank, and MUST NOT reduce, normalize or average
  ranks before calling it. For capacity planning without per-rank data, split
  totals evenly across ranks (load-balanced DP) and pass every rank.
- See [Per-iteration queries](docs/perf-model/configuration.md#per-iteration-queries).

## Required First Step

Before making any change under:

- `python/aisim/src/aisim/generator/**`

MUST read:

- `python/aisim/.claude/rules/generator-development.md`

## Required Collector First Step

Before making any change under `python/aisim/collector/**` MUST read:

- `python/aisim/.claude/rules/collector/overview.md` (the five things —
  Pin, Plan, Record, Note, Rule — the failure principle, collection cost, and
  what to record when)
- `python/aisim/.claude/rules/collector/layer_permissions.md` (layer
  permission table, leaving cases out, capacity, serving parity, module
  boundary)
- `python/aisim/.claude/rules/collector/failure_handling.md`
  (observe-don't-predict doctrine, escalation decision tree)
- For case YAML and op-plan work:
  `python/aisim/.claude/rules/collector/case_authoring.md`

For adding a new Collector operation, additionally follow
`.agents/skills/aisim-onboard-op-collector-code/SKILL.md`
(consumer-contract, case-identity, deduplication, and validation gates). Skills are procedural
runbooks; if a skill and a `python/aisim/.claude/rules/` file ever
disagree, the rule file wins.

## Benchmark guidelines

Before collecting, importing, or reporting any operation, FPM, end-to-end, or
evaluation measurement, MUST follow the
[benchmark guidelines](docs/perf-model/collector/README.md#benchmark-guidelines):
effective settings, workload, warmup and cache policy, measurement boundaries,
rank handling, GPU-time capture, and provenance. Keep run logs and results out
of `docs/`.

## Required Third-Party Attribution

Before adding code or other content copied, adapted, translated, or
substantially derived from an external project, MUST:

- Identify the upstream repository, immutable commit or tag, original path,
  and applicable license. This applies to source code, tests, configuration
  files, patches, fixtures, documentation, and generated derivatives.
- Preserve all applicable upstream copyright, license, attribution, and NOTICE
  material, and mark modified files as modified when the upstream license
  requires it.
- Record the source URL and revision in the file header or an adjacent README.
  For formats that cannot carry comments, use an adjacent attribution or
  license file included in distributions, or the canonical
  `THIRD_PARTY_NOTICES.md` when its packaged copy identifies each derived file,
  source URL, immutable revision, license, owner, and modification status.
  Do not duplicate those records in a separate README solely for attribution.
  Preserve any additional file placement required by the upstream license.
- Add an entry to the root `THIRD_PARTY_NOTICES.md` identifying the derived
  files, upstream source and immutable revision, copyright owner, applicable
  license, and whether the files were modified. The root notice is canonical;
  keep `python/aisim/THIRD_PARTY_NOTICES.md` byte-identical so the notice
  is included in Python distributions. Run
  `python3 scripts/ci/check_packaged_legal_files.py` after either copy changes.
- Do not hand-edit generated attribution artifacts. Update their source or
  generation process instead.

The repository's Apache-2.0 license and NVIDIA copyright header do not replace
an upstream license or attribution requirement. Do not label third-party code
as exclusively NVIDIA-authored. If the source, revision, license, compatibility,
or required notice is unclear, stop and request maintainer or Open Source Review
Board guidance before committing the derived content. This is a required gate,
not optional documentation.

## Development and validation

Use [the development guide](DEVELOPMENT.md) for setup, lint and test commands,
and [the quickstart](docs/getting-started/quickstart.md) for a prediction.
For Cursor Cloud setup, see the [bootstrap script](.cursor/cloud-agent-install.sh).

## CODEOWNERS

The root `CODEOWNERS` is generated from `.github/codeowners/areas.yaml` - never
hand-edit it; CI fails on drift. Repository rules must require the `codeowners`
check to make failures merge-blocking. If the check fails on a new directory,
claim it in `areas.yaml`, regenerate with
`.github/codeowners/emit_codeowners.py`, and commit every changed source and
generated artifact together. See the [CODEOWNERS guide](.github/codeowners/README.md)
for review routing and ownership checks.
