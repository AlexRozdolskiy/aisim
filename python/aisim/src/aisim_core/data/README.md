# `aisim_core.data`

Library behind the unified AISim dataset (`ai-dynamo/aisim-data`). It defines the layout and schemas,
fetches and verifies data, and loads it into predictors. Never authenticates, publishes or runs stored scripts.

Categories: `op-latency`, `fpm`, `e2e`, `eval`. User-facing docs: [docs/reference/cli.md](../../../../../docs/reference/cli.md).

## Layout

| Group | Files | Role |
|---|---|---|
| Contract | `__init__.py`, `registry.py`, `parquet.py`, `schemas.py`, `schema_snapshots/` | Manifest, index and identity models; Parquet read/write; JSON Schema snapshots (generated) |
| Names | `names.py`, `names_registry.json`, `names_check.py` | One canonical name per concept, plus source aliases for converters |
| Catalog | `catalog.py`, `systems.py`, `repos.py` | Coverage catalog, content-addressed system specs, retired-repo aliases |
| Fetch | `fetch.py` | Plan, download, hash-verify and cache a selection at a pinned revision |
| Load | `ensure.py`, `loaders.py`, `op_tree.py`, `materialize.py`, `fpm_layout.py` | Turn verified data into predictor inputs; `ensure_data` is the hidden step in `best_available` |
| Op-latency | `op_schema.py`, `op_tree.py` | Row models and the composed `systems/` root |
| E2E and eval | `e2e.py`, `agentx_convert.py`, `eval.py`, `gpu_time.py` | Tolerant e2e tables, AgentX bundle conversion, accuracy records, GPU-time records |
| PR validation | `validate.py` | Trusted-workflow validation of a contributor's candidate |
| Contributor files | `dataset_files/` (`AGENTS.md`, `CONTRIBUTING.md`) | Shipped to the dataset repo root |

## Flow

```
HF dataset ──fetch──▶ local cache ──loader──▶ predictor input
 (pinned SHA)       (hash-verified)     (systems root / FPM config)
```

- `ensure_data(config, pin)`: derive a selection from the config, fetch, verify, load, and wire the result in.
  - No pin means a no-op.
  - A category named by the pin never falls back to packaged data.
- `op-latency` composes every operation family for one system, backend and version, with the system specs, into one root.
  A configuration ID resolves the conflict in its own family while retaining complementary families.
- `fpm` selects one entry; several matches need `AISIM_DATA_CONFIGURATION`.
- `materialize_systems_root` writes a self-contained root for Rust and other consumers that never run Python.

## Usage

| Task | Command |
|---|---|
| Download a selection | `aisim data fetch --category op-latency --repo ai-dynamo/aisim-data --hardware h200_sxm --framework vllm --framework-version <v> [--dry-run] [--offline]` |
| Find non-canonical names | `aisim data check-names <dataset root, category dir or manifest.json>` |
| Regenerate or check schema snapshots | `python -m aisim_core.data.schemas --write` / `--check` |
| Build the op-latency publish tree | `python python/aisim/tools/perf_database/op_latency_publish.py --help` |
| Validate a PR candidate (CI only) | `python -m aisim_core.data.validate --help` |
| Pin a predictor to a dataset | `AISIM_DATASET=<repo>@<full SHA>`, or `AISIM_DATA_LOCAL=<dir>`; `AISIM_DATA_CATEGORIES` (default `fpm`) |

Other environment variables: `AISIM_DATA_CONFIGURATION`, `AISIM_DATA_MAX_BYTES`, `AISIM_DATA_OFFLINE`, `AISIM_DATA_CACHE`.

## Check a public dataset proposal locally

From the AISim repository root, use the development environment and two complete local dataset copies.
Keep the base at the intended parent revision. Supply the candidate with the proposed changes applied.

```sh
python scripts/dev/publication_preflight.py --base /path/to/base --candidate /path/to/candidate
```

The default expected dataset ID is `ai-dynamo/aisim-data`. Set `--repo owner/name` to check a different
public destination. The script uses this checkout's validators offline and never uploads a file.

- Read the JSON `base` and `candidate` coverage first. The local validator checks names, manifests and
  the catalog. The public tree validator checks paths, references and disclosure rules. For indexed FPM
  data the script also requests strict measurement checks. `zero-local-manifests` can be legitimate for
  evaluation records. Verify that the intended records appear in the counts.
- `introduced`, `inherited` and `resolved` compare findings with their original detail and multiplicity.
  The report groups them by check, code, path and severity. It omits validator messages because they can
  quote input values. Inspect paths before sharing. To investigate a finding, run
  `aisim data validate ROOT` or
  `python -m aisim_core.data.mirror validate --root ROOT --repo ai-dynamo/aisim-data --profile public` locally.
- Exit 0 means the candidate passed the automated checks with both catalogs checked. Exit 1 includes
  inherited candidate errors or incomplete coverage. A validator exception or usage error exits 2.
  When `comparison_complete` is false, findings are partial and `resolved` is null. If oversized JSON or
  YAML stops public validation early, `listing_only_files` counts files checked for paths and sizes only.
  New forbidden paths still appear. Contents and disclosure checks remain incomplete.
- Review source licenses, measurement provenance, numerical reproduction and private identifiers before
  publishing. This check neither grants publication approval nor runs category-specific benchmark workflows.

## Integrity and observation versions

Moved FPM catalogs declare `data/fpm` as the category root. Embedded legacy `data/<rest>` keys resolve to
`data/fpm/<rest>` for transport and local reads; their stored strings and identities remain unchanged. Historical
catalogs that declare the old root retain their original paths. Resolution follows the pinned catalog, without
falling back between old and new files.

E2E schema minor 3 adds an optional `observation_sha256` to observations and snapshot members. AIPerf keeps
`raw_record_sha256` as the raw-summary audit digest, `record_sha256` as the evidence revision, and uses
`observation_sha256` for the full observation and request records. Use
`SnapshotMember.from_observation(observation, manifest_path)` for external membership; `write_snapshot` also binds
members to locally available observations, rejecting mismatched versions. Historical members without the new digest
retain their snapshot IDs.

AgentX bundles with different workload facts (including seed, dataset and timing boundary) cannot merge into one
configuration. Differences already represented per observation, such as lane count, remain mergeable. Publication
failures restore replaced files; an incomplete rollback raises and retains the staging directory named in the error
for recovery. A changed calibrated system-spec value requires an explicit `fields` provenance update.

## Rules for changes

- Change a schema, then run `schemas --write` and commit the snapshots; CI fails on drift.
- Stored data uses canonical names only. Add aliases to `names_registry.json`, not to readers.
- Additive e2e changes bump the minor version; see the evolution contract in `e2e.py`.
- Tests: `python/aisim/tests/unit/data`. Run with `PYTHONPATH=python/aisim/src` so the shared venv imports this checkout.
