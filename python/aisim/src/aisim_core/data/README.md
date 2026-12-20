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

## Dataset documentation

The tree validator treats the paths in `METADATA_FILES` in [mirror.py](mirror.py) as repository metadata.
These documents can appear without a measurement manifest. Each file must contain UTF-8 text and stay within 4 MiB.
The validator rejects symlinks, binary signatures and Git LFS pointers. The public profile also scans the text for sensitive content.
The exception for `docs/dsv41-pr304.md` covers only that file.

The disclosure scanner flags internal hostnames. It permits the public NVIDIA vulnerability reporting and PGP key links in documentation.
The exception applies only to the hostname in a complete HTTPS link. The scanner still examines the rest of the text and all credential fields.

To add a public endpoint, add a host and path pattern to `_PUBLIC_ENDPOINT_PATTERNS` in [redaction.py](redaction.py).
Escape dots in the hostname. Test the public URL and a similar URL that must stay blocked.
Increment `VALIDATOR_VERSION` in [mirror.py](mirror.py) when the policy changes.

## JSON and YAML size limits

The tree validator parses every JSON and YAML file whole. The default limit is 4 MiB (`max_json_bytes` in [hygiene.py](hygiene.py)).
Contributor candidate checks run before manifest verification, so all candidate JSON files keep the 4 MiB limit.
For JSON under `data/fpm/` between 4 and 128 MiB, the validator checks the indexes before deciding whether the file qualifies for the exception below.

One exception covers measured samples that an FPM entry stores as JSON.
A file under `data/fpm/` may reach 128 MiB (`max_payload_json_bytes`) when a verified FPM manifest declares it as a JSON artifact with the role `fpm-library-metadata` or `fpm-provenance`.
A shared file keeps the 4 MiB limit if any owner fails these requirements or an index lists it as a support file.
All owners must agree on the file size and SHA-256 digest, including owners discovered by the filenames `manifest.json` and `aisim-manifest.json` outside the catalog.
The validator still verifies its digest, parses it strictly and, in the public profile, scans it for sensitive content.
For a large payload the validator rechecks the dataset index, category indexes, indexed manifests and conventional manifest files against the bytes used to grant the exception.
Indexed manifests must pass strict JSON checks regardless of their filename, even when a caller supplies a parsed manifest.
Before granting the wider limit, disclosure checks each indexed owner's catalog pin against the exact manifest bytes it parsed.
An unindexed owner can restrict a shared file but cannot grant the larger size limit. Standalone disclosure still checks its manifest size and parses the JSON strictly.
If an indexed owner cannot be read, verified or parsed, no payload can qualify for the larger limit.
If the tree validator has verified and parsed that owner but an artifact fails validation, only that owner's files lose the exception.
The standalone FPM entry checker requires a strict JSON manifest of at most 4 MiB.
It reads the metadata sidecar once and uses the same bounded bytes for digest verification and strict JSON parsing.
When the selection includes a preloaded manifest or any of its artifacts, even a small one, the manifest must match its bounded source document.
Standalone disclosure discovers indexed owners of selected artifacts, including category support files and manifests owned by other manifests, regardless of file size or manifest filename.
It also discovers conventional `manifest.json` and `aisim-manifest.json` owners outside the index and selection.
That discovery stays within dataset payload roots; private `evidence/` blobs are hash-checked by the mirror and cannot block an unrelated public selection.
Every matching owner's disclosure policy applies before shared request rows can use the self-collected exception.
It checks both current and preloaded declarations so a newly added artifact cannot escape its owner's disclosure policy.
An unreadable current declaration leaves membership unresolved and fails the check, including when the preloaded declaration does not list the selected file.
Indexes, manifests and every other JSON file keep the 4 MiB limit, and so does a large file that no manifest declares with one of these roles.

## Catalog paths and integrity

Moved FPM catalogs declare `data/fpm` as the category root. Embedded legacy `data/<rest>` keys resolve to
`data/fpm/<rest>` for transport and local reads; their stored strings and identities remain unchanged. Historical
catalogs that declare the old root retain their original paths. Resolution follows the pinned catalog, without
falling back between old and new files.
Within each category, the tree validator and fetch planner require declarations for the same physical file
to agree on SHA-256 digest, size, format, schema and row count.
Promotion copies and registers category support at its verified physical path. When source and target support
declarations resolve to the same path in a category, all other fields must match. Promotion registers identical
declarations once and rejects conflicts before copying files.
Promotion rejects a new category layout if it would move an existing category index.
E2E request and observation support tables require a verified E2E configuration owner under the default disclosure policy.
Only an owner's source policy can establish the self-collected request-row exception; the explicit
`allow_request_rows` override also permits ownerless request tables. Observation support tables receive the same
withheld-provenance checks as manifest artifacts, including at moved physical paths.
Under the default aggregates-only policy, every observation table needs a nonempty text source on each row.
InferenceX observations remain restricted even when another category declares the table.
Snapshot discovery, table payload membership, local member binding, verification and operation YAML sidecar declarations use the resolved physical paths,
while preserving stored keys and identities. A separate file at a legacy key must pass its own
checks or is rejected as an orphan.
Host-cost manifest entries must use physical catalog paths, as required by the host-cost loader.

## Integrity and observation versions

E2E schema minor 3 adds an optional `observation_sha256` to observations and snapshot members. AIPerf keeps
`raw_record_sha256` as the raw-summary audit digest, `record_sha256` as the evidence revision, and uses
`observation_sha256` for the full observation and request records. Use
`SnapshotMember.from_observation(observation, manifest_path)` for external membership; `write_snapshot` also binds
members to locally available observations, rejecting mismatched versions and preserving member extension fields. Historical members without the new digest
retain their snapshot IDs.
Snapshot member verification checks every non-null observation digest against both the stored observation version
and a digest recomputed from the loaded observation and its request rows in persisted order, including configurations
reached through moved catalog paths. Historical members without it retain record-digest verification.
New observation digests omit null extension fields, including fields inside nested records, and hash integral
extension numbers such as 1 and 1.0 identically. Appending another observation can add null fields or widen
numeric types in Arrow without changing the first observation's pin. Declared fields, list positions (including
null elements), non-integral values and request order remain part of the digest. When a historical pin differs,
verification also tries the older representation with all extension fields exactly as loaded, then a representation
omitting null extension fields while preserving numeric types for raw caller pins with sparse integral floats.
Every representation includes request rows in persisted order and requires the stored version to match the pin.
Republication retains an existing observation digest when it still verifies against a supported persisted
representation; corrected contents receive a fresh digest. Appending observations therefore preserves those valid legacy pins.
If none reproduces the pin, preserve the originals and consult the data owner before regenerating from trusted
source rows and updating downstream references.

AgentX bundles with different workload facts (including seed, dataset and timing boundary) cannot merge into one
configuration. Differences already represented per observation, such as lane count, remain mergeable. Publication
failures restore replaced files; an incomplete rollback raises and retains the staging directory named in the error
for recovery. A changed calibrated system-spec value requires an explicit `fields` provenance update.

## Rules for changes

- Change a schema, then run `schemas --write` and commit the snapshots; CI fails on drift.
- Stored data uses canonical names only. Add aliases to `names_registry.json`, not to readers.
- Additive e2e changes bump the minor version; see the evolution contract in `e2e.py`.
- Tests: `python/aisim/tests/unit/data`. Run with `PYTHONPATH=python/aisim/src` so the shared venv imports this checkout.
