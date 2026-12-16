<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Release artifacts and qualification

AISim 0.15.0 has one product version and exactly two release artifacts:

| Artifact | Build manifest | Public purpose |
| --- | --- | --- |
| `aisim` wheel | `python/aisim/pyproject.toml` | Application, CLI, estimator SDK, model/performance data, FPM Collector workflow/runtime, Replay, Sweeper, and the unified native runtime |
| `aisim-core` crate | `crates/core/Cargo.toml` | Engine-neutral estimator, simulation, and deterministic Replay for Rust consumers |

The external public-API test fixture is `publish = false` and excluded from the
product workspace. Imported AIConfigurator source does not retain another buildable `aiconfigurator`,
`aiconfigurator-core`, or Python `aisim-core` manifest. The canonical `aisim` and `aisim_core` namespaces and their `aisimulate` / `aisimulate_core` compatibility aliases live inside the `aisim` wheel.
The legacy `aiconfigurator` executable uses `aisim.legacy_cli`; the old
Python import namespaces are removed. See the [migration guide](../aic-backward-compatibility/migration.md#python-imports-and-resources).

`scripts/release/build_release_artifacts.py` validates the manifest set before it
builds and validates the output directory afterward. A release build fails if
an additional wheel, source distribution, or crate appears.

Both artifacts use version `0.15.0`. The wheel builds its native extension from
the same Rust source as the published crate; it does not install a second core
distribution.

The core crate inherits `[workspace.package].version` from the root `Cargo.toml` through `version.workspace = true`. Nightly stamping updates that workspace version without replacing the inheritance declaration; current release tooling also supports historical sources with an explicit core version.

For published versions, wheel platform tags, source installation, and internal
nightly consumption, see the [installation guide](../getting-started/installation.md). The product
version in a manifest does not establish publication on an index.

The current distribution names are `aisim` (Python) and `aisim-core` (Rust).
Python imports use `aisim` and `aisim_core`, with forwarding aliases under `aisimulate` and `aisimulate_core`; `aisim` and `aisimulate` invoke the same CLI. Current release tooling also validates and qualifies historical `aisimulate` / `aisimulate-core` sources by their committed
manifest identities. Nightly GitLab triggers select the project from the built
wheel identity; renamed builds require release-automation MR !84 before cutover.

## Distribution migration

The renamed `aisim` wheel owns the same Python packages and CLI files as the
historical `aisimulate` wheel. Existing users must uninstall `aisimulate` before
installing `aisim`, including upgrades; mixed installations must be repaired
by removing the old distribution and force-reinstalling the selected new wheel,
or by creating a fresh environment. See the [migration procedure](../getting-started/installation.md#migrate-to-the-renamed-distribution).

Coordinate downstream dependency declarations, especially Dynamo, before the
cutover. A consumer requiring `aisimulate` can reinstall the old distribution
and recreate the overlap. New-name environments require compatible consumers
that declare `aisim`, followed by `pip check`. Historical release qualification
continues using its original distribution in a separate environment.

## Packaged license files

The root `LICENSE` and `THIRD_PARTY_NOTICES.md` are canonical. The wheel build starts in `python/aisim/` and includes byte-identical copies in its distribution metadata. Cargo follows the links in `crates/core/` and writes regular files at the crate root. The copies do not create separate licensing boundaries.

After Rust dependency changes, run `python3 scripts/ci/update_rust_notices.py` with Python 3.11 or later and Cargo. The script reads the wheel dependency tree for Linux and macOS. It compares the downloaded crates with the hashes in `Cargo.lock` and refreshes the native notices in both Markdown files. Review any new third-party terms and nested licenses before committing.

Run `python3 scripts/ci/check_packaged_legal_files.py` to compare the packaging files with the originals. The release build also compares the contents of the wheel and crate archives with the originals. Releases before 0.16.0 retain their historical wheel-only validation.

### Bundled model configuration provenance

AISim distributes no model configuration file
([model configurations are not distributed](#model-configurations-are-not-distributed)),
so `scripts/ci/bundled_configs.json`, the inventory of configurations copied into
the wheel, lists no file. The checker below still runs everywhere it did: a
configuration file found in the source tree or in a wheel has no inventory entry
and fails the check. The rest of this section describes what an entry must
carry. It applies to a release branch that still bundles configurations.

Python and Cargo dependency inventories do not describe model configuration files
copied into the wheel. An entry in `scripts/ci/bundled_configs.json` records a configuration's
packaged path, SHA256, origin, upstream file URL and immutable commit, modification
status, license, copyright owner and canonical notice reference. The checker
validates the complete referenced license text against its recorded digest;
whitespace-only reflow is ignored. License identifiers are bound to registered
legal-text digests, so a custom agreement cannot accidentally be labelled MIT
without changing the license registry too. Explicit required attribution is checked
in notice prose outside the agreement itself. Canonical attribution remains in the root legal
files and their byte-identical packaging copies.

Fast CI runs `scripts/ci/check_bundled_configs.py` against source files. Full CI,
platform-wheel jobs (including macOS), and nightly builds check the exact repaired
wheel before it is staged or its runtime dependencies execute. These checks do not
import the wheel. New files without an inventory entry, changed bytes without
updated provenance, missing source/license information, incomplete notices, and
unexpected or missing wheel configurations fail validation. Inventory and checker
changes use the repository's existing code-owner review process; metadata is a
declaration to review, not proof of legal clearance.

The enforced scope is configuration files under `model_configs/`, plus JSON model
descriptors with top-level `architectures` or `model_type` found elsewhere in the
packaged source and wheel. This detects a Hugging Face config copied to another
package directory, but does not infer arbitrary copied data's origin from numbers
or detect every possible third-party asset. Project-authored files require an
explicit origin and description; generated files also require recorded inputs.

For an existing file whose provenance has not been individually established,
`origin: legacy_unresolved` and `license: UNKNOWN` preserve that uncertainty in
the report. This exception is limited to exact path/hash pairs in
`scripts/ci/bundled_config_legacy.json`, frozen at the recorded bootstrap commit.
The checker pins the baseline file's digest. Adding a file or editing its bytes
cannot use this exception, even if its inventory hash is updated. Resolving an
entry replaces it with verified source/license metadata; do not label unknown
content Apache-2.0 to make CI pass. The baseline is not an OSRB approval.

### Model configurations are not distributed

The source tree and the wheel contain no Hugging Face model configuration or
quantization JSON file. Release 0.14.0 removed the 31 files of models whose
upstream repositories use custom license terms, on its release branch
([PR #1007](https://github.com/ai-dynamo/aisim/pull/1007)). `main` then removed
every file, so that no third-party configuration is left in the product to
review license by license, and release 0.15.0 took the same removal on its
branch: 128 files of 97 model repositories. Later releases inherit the removal
instead of repeating it per release branch.
`THIRD_PARTY_NOTICES.md` keeps the notices of the removed files as a record of
earlier releases.

The supported model IDs did not change: `DefaultHFModels` in
`python/aisim/src/aisim_core/sdk/common.py`. The loader retrieves a
configuration from the model's own Hugging Face repository, under that
repository's license, through the
[model-config cache](../reference/cli.md#hugging-face-model-configs), or reads a
local directory that the user supplies. `aisim init --all` and
`aisim data fetch --category model-config` cache the models listed in
`aisim_core/data/hf_model_manifest.json` for offline use; a gated repository
needs a token for an account that accepted its license. Two supported IDs have
no public Hugging Face repository and are not in the manifest:
`Qwen/Qwen3-32B-FP8-Static-PerTensor` and
`nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-FP8`. A run of either needs a local
directory containing the checkpoint's `config.json`. For Nemotron Ultra FP8,
also include the checkpoint's `hf_quant_config.json`, which declares FP8 weights
and KV cache; omitting it can select BF16 defaults.

A prediction follows the file that the upstream repository serves. The cache
resolves `main` to one commit and keeps it, so a prediction is stable on one
machine, but two machines that downloaded on different days can hold different
commits. Where an upstream file differs from the copy AISim used to bundle,
the prediction of that model can differ from an earlier release.

Loaded by ID at the default revision, the Kimi and Qwen3-VL models keep the
default processor limits that their bundled configurations used; an explicit
revision or a local directory reads the processor files. Do not add a model
configuration file to the repository or to the wheel:
`check_bundled_configs.py`, `verify_release_wheels.py` and
`verify_installed_package_layers.py` reject one.

The collector reads configurations without opening a connection. It takes
the copy in the checkout's `model_configs` directory when one was restored
there, and otherwise the copy that `aisim data fetch --category model-config`
downloaded into the model-config cache. A plan or a run that needs a
configuration found in neither place stops and names that command. The DeepEP
plans take their shapes from every supported MoE model, so they need the
configuration of every model in the manifest.

#### Tests read a private copy from an Actions secret

The tests read model configurations from the model configuration directory, and
the collector reads that directory first. Full CI keeps one private copy in
Actions secrets, so the tests do not download from Hugging Face and nothing is
distributed. The copy is shared with `main` and holds 130 files: the 128 that
this branch removed and the two Qwen3.8-Flash-Next files of `main`. This branch
cannot build that model, so its manifest marks the two files
`"restore": false`: a restore checks them like every other file and does not
write them. One secret holds just under 48 KB and the payload is
larger, so it is split over `AISIM_PRIVATE_TEST_CONFIGS`,
`AISIM_PRIVATE_TEST_CONFIGS_2` and `AISIM_PRIVATE_TEST_CONFIGS_3`
(`AISIM_PRIVATE_TEST_CONFIGS_4` is declared for growth and is not set).
`scripts/ci/private_test_configs.py restore` joins the parts and writes the
files into the checkout's `model_configs` directory after the job has installed
the package, and exports `AICONFIGURATOR_MODEL_CONFIGS_PATH` so that an
installed wheel reads the same directory. These jobs run this step:

| Workflow | Jobs |
|---|---|
| `ci.yml` | `application-tests`, `engine-golden-regression` |
| `prediction-regression-gate.yml` | `collect` |
| `performance.yml` | `compare` |
| `simulation-performance.yml` | `build`, `compare` |

The step runs after every wheel build of its job, and the files go into the
workflow's own checkout, never into a source tree that a wheel is built from.
Jobs that build, verify or publish a wheel never receive the secrets.

The nightly FPE support matrix, the release FPE qualification
(`fpe-release-qualify.yml`) and the E2E, AgentX and FPM accuracy campaigns
evaluate an installed wheel that can come from another commit. After the
install they run `restore --keep-existing --directory` on that wheel's own
`model_configs` directory, which the step creates when the wheel has none: the
files are added next to any file an older wheel ships and never replace one.
The step that holds the secrets runs repository code only, not the evaluated
wheel. Without the secrets the nightly and accuracy workflows continue and read
the configurations from Hugging Face; the release qualification probes offline
and fails for a wheel that distributes no configuration.

Jobs on GitHub-hosted runners receive no secret. `rust-feature-modes` runs
`aisim data fetch --category model-config` for the five public configurations
its embedded-Python tests read, before the tests. The platform-wheel
verification and the README command checks read the few public configurations
they need from Hugging Face, as a user's first run does. In
`python-compatibility`, a test that needs a configuration is skipped.

`scripts/ci/private_test_configs.json` lists each file with its size and
SHA-256. A restore accepts exactly those bytes and refuses anything else in the
payload. Git ignores the whole `model_configs` directory, the wheel build
excludes it (`[tool.maturin] exclude` in `python/aisim/pyproject.toml`), and
`check_bundled_configs.py` rejects a source tree or a wheel that holds a
configuration.

A fork has no secret, and a local checkout usually has no files. There, a test
that needs a configuration is skipped with a reason that names the file; any
other failure is reported as usual. In `ai-dynamo/aisim` the restore step fails
when the secrets are missing, so Full CI never passes on skips alone.

To run those tests locally, use a payload that matches the checkout's manifest:

```bash
python scripts/ci/private_test_configs.py restore --payload-file PAYLOAD
python scripts/ci/private_test_configs.py clean
```

Run `clean` before building a wheel.

##### Rotate the private payload without breaking older revisions

Each secret set is immutable for the lifetime of its manifest. The current,
unsuffixed names above are the first generation. Adding, removing or replacing
a file requires a new generation of secrets: overwriting the current secrets
would make older checkouts fail, while keeping the old payload under the new
manifest would make the new checkout fail. Repository collaborator access is
enough to upload a generation; use the normal review and CI admission process
for the accompanying source changes.

Before changing the manifest, land a preparation change that pins any moving
trusted restore checkout (for example, `trusted/` at `main`) to a full, reviewed
trusted commit SHA with the current manifest and secret bindings. Apply that
preparation to supported release branches, and let runs predating it finish
before the manifest transition. Retire historical workflows that still follow
the moving ref from rerun support. Otherwise an old workflow could read a new
manifest after `main` advances even though its secrets stayed unchanged.

1. In the candidate checkout, prepare a directory containing all reviewed
   files. `pack --update-manifest` updates only files already listed in
   `scripts/ci/private_test_configs.json`; it does not discover new files. To add
   a file, first add an entry to its `files` array with the plain filename and
   placeholder values, for example
   `{"name": "org--Model_config.json", "bytes": 0, "sha256": ""}`. To remove a
   file, remove its entry. Pack into a new or empty directory so that stale part
   files cannot be uploaded:

   ```bash
   PARTS=$(mktemp -d)
   python scripts/ci/private_test_configs.py pack DIRECTORY --update-manifest --split "${PARTS}"
   ```

2. Choose an unused generation suffix, such as `V2`, and upload every generated
   part under that suffix **before** running the candidate's Full CI. The
   command below creates `AISIM_PRIVATE_TEST_CONFIGS_V2`,
   `AISIM_PRIVATE_TEST_CONFIGS_2_V2`, and so on. Leave unused part names in this
   new generation unset. Keep every old secret unchanged, including parts that
   the new payload no longer needs; `pack`'s deletion message applies only to
   unused names in the new generation.

   ```bash
   CONFIG_GENERATION=V2
   for part in "${PARTS}"/*; do
     gh secret set "$(basename "${part}")_${CONFIG_GENERATION}" < "${part}"
   done
   ```

3. In the same commit as the manifest change, bind its restore steps to the new
   secret names. Keep the script's environment variable names unchanged:

   ```yaml
   env:
     AISIM_PRIVATE_TEST_CONFIGS: ${{ secrets.AISIM_PRIVATE_TEST_CONFIGS_V2 }}
     AISIM_PRIVATE_TEST_CONFIGS_2: ${{ secrets.AISIM_PRIVATE_TEST_CONFIGS_2_V2 }}
     AISIM_PRIVATE_TEST_CONFIGS_3: ${{ secrets.AISIM_PRIVATE_TEST_CONFIGS_3_V2 }}
     AISIM_PRIVATE_TEST_CONFIGS_4: ${{ secrets.AISIM_PRIVATE_TEST_CONFIGS_4_V2 }}
   ```

   Trace every consumer with `rg -n AISIM_PRIVATE_TEST_CONFIGS .github/workflows`.
   Update reusable-workflow `workflow_call.secrets` declarations and caller
   `jobs.<job>.secrets` mappings together, passing each generation under its
   distinct suffixed names through every call. Update the workflow contract
   tests to verify those bindings and preserve step-only secret exposure and
   required-payload checks. Check repository and environment secret scopes for
   shadowing; every used scope must supply the same generation's bytes.

   Select the generation for the **manifest used by the restoring script**,
   which can differ from the evaluated wheel or the workflow revision. In
   particular, prediction regression checks out both comparison revisions:
   retain the old generation for the old side and use the new one for the new
   side when their manifests differ, passing both sets to that reusable
   workflow. Bind each side by its reviewed manifest, rather than assuming that
   every comparison base uses the same generation. Keep the prepared `trusted/`
   pin and old mapping until a separate reviewed change advances both to an
   approved trusted source and its matching generation. Do not make credentialed
   steps run untrusted candidate code or fall back to a different payload on a
   hash mismatch.

4. Validate both checkouts with their respective payloads, and obtain passing
   Full CI evidence for both exact SHAs while both secret sets coexist. Include
   the mixed-revision comparison jobs, reusable calls and workflow contract
   tests. The old workflow must still restore the old bytes, and the candidate
   must restore the new bytes without skips. Commit the manifest and all
   consumer bindings together; the recorded sizes and SHA-256 digests are what
   a reviewer approves, since secrets cannot be read back. Merge through the
   normal approval gates only after this validation.

5. Retain the old generation for supported release branches, historical reruns,
   queued or in-progress jobs, and rollback. Delete it only after those consumers
   have been retired and no supported workflow references it. Never reuse its
   names for another payload. A rollback selects the old source and its old
   secret bindings together.

To validate and collect evidence locally:

```bash
python scripts/ci/check_bundled_configs.py check --output-dir /tmp/bundled-config-source
python scripts/ci/check_bundled_configs.py extract --check --wheel dist/*.whl \
  --output-dir /tmp/bundled-config-wheel
```

The `extract` subcommand unpacks the detected configurations and legal files
without importing or installing the wheel. Files retain their archive-relative
paths beneath `files/`; `extracted-files.json` records the wheel SHA256 and each
file's size, hash, and kind. Legal files include the wheel's `.dist-info/licenses/`
contents and conventional LICENSE, LICENCE, COPYING, NOTICE, and
THIRD_PARTY_NOTICES filenames. Use a new or empty output directory.

For inspection of an unrecorded or historical wheel, omit `--check`. Extraction
alone does not validate provenance or produce a compliance assessment. An
explicit `--inventory` can include declared configurations outside the usual
model-config locations. With `--check`, the same invocation applies the existing
source/wheel policy and writes the reports below; a failed check leaves no
extracted output. Existing invocations without a subcommand still mean `check`.

CI uses `extract --check` and retains only `bundled-deps.csv`,
`bundled-provenance.json`, and `extracted-files.json` as report artifacts. The raw
configuration and license copies remain in the runner's temporary directory.

The generated `bundled-deps.csv` uses the existing OSRB columns
`dependency_type,name,version,spdx_license`; each config has type
`bundled_model_config` and a content SHA256 as its version. Content changes
therefore appear in the existing nightly added/removed diff. The accompanying
`bundled-provenance.json` retains the upstream revision, complete metadata,
unresolved entries, and the exact wheel SHA256. Custom licenses keep their
`LicenseRef-*` identifiers and are not silently classified as permissive. These
checks establish inventory coverage and notice integrity, not contractual
compliance or automatic license approval.

Nightly CI uploads each architecture's report and includes both in the combined
`license-artifacts/deps.csv` and diff. Missing architecture reports fail evidence
generation. Historical source builds without their own inventory can use an
explicit trusted inventory with `--allow-subset`: every configuration actually
present must still match a catalog path/hash and its notices. A historical file
with different or unrecorded bytes fails; backport its provenance rather than
silently skipping the check.

Nightly builds stamp a dev suffix with `scripts/release/apply_dev_version.py` before
building: the wheel becomes `0.15.0.devYYYYMMDD` (PEP 440) and the crate
`0.15.0-dev.YYYYMMDD` (SemVer — cargo rejects the PEP 440 spelling, and the
dotted date is a numeric identifier so pre-release versions order
numerically). The wheel form follows the ai-dynamo/dynamo nightly
convention. The release script accepts only this suffix pair and still
anchors both artifacts to the one product version; any other version shape
fails the build.

The bundled performance database can exceed a registry's default per-file upload limit.
Verify the target index quota and the staged wheel before publication; do not
split the product into another distribution to work around an upload limit.

Full CI uploads `license-artifacts` for trusted PR copies and post-merge pushes
to `main` and `release/*`. It contains `deps.csv` (Python and Rust dependency
versions and licenses), `deps-diff.csv`, and `evidence.json` with the source and
comparison commit identities. PR evidence compares with the validated PR base;
`release/*` evidence and superseded `main` commits compare with the push's
previous commit. Other `main` evidence compares with the last full-scope main
commit whose prediction and license comparisons completed successfully, with a
selection failure when no validated ancestor can be established
([batched main validation](README.md#batched-main-validation)). Missing baseline
inputs fail CI. Python inventories resolve runtime requirements at collection
time on amd64/Python 3.12; they are not a wheel payload or a frozen PyPI lock.
An unchanged Python manifest reuses the same resolution for both commits.
The report runs independently of wheel builds and tests, and Full CI Success
requires it. Nightly CI uses the same report generator with its broader
Python/architecture matrix and previous successful scheduled nightly baseline.
Nightly also publishes `evidence.json` with `source_sha` and `source_ref` for
the selected source. Its `base_sha` is empty for the previous-nightly comparison;
`baseline_status` is `previous_scheduled_nightly`, or `unavailable` when no
retained scheduled-run evidence exists. The lookup paginates successful runs
and their artifacts. A selected archive with missing, empty, or malformed
`deps.csv` fails evidence generation instead of using an empty baseline.
Local inventories also reject missing or blank required fields. Both comparison
paths reject conflicting rows for the same dependency type, name, and version
before writing reports; identical duplicates are deduplicated.

## Source layout is not the publication boundary

The combined artifacts deliberately retain stable source subtrees:

- `python/aisim/src/aisim/` and
  `python/aisim/src/aisim_core/` mirror AIC Python code and data;
- `crates/core/src/perfmodel/` mirrors the AIC Rust estimator;
- AISim-owned facades and native integration stay outside those mirrors.

Keeping those folders separate makes an upstream AIC code, data, or test diff
mechanically path-rewritable while AIC remains active. It does not create a
package boundary: one Maturin manifest collects the Python trees and one Cargo
manifest compiles the Rust trees. See [AIC synchronization](aic-sync.md).

## Nightly CI and FPE qualification

Main branch nightly CI builds the approved release surface: one `aisim` wheel per Linux
architecture and one `aisim-core` Rust source crate. A changes guard compares
`main` with the last successful scheduled nightly. The build stamps a dev version using the original UTC run-creation date followed
by its zero-padded ten-digit workflow run number, for example
`0.15.0.dev202609170000001234`. Scheduled and manual runs have distinct versions;
retries retain the same version, and later dates sort after earlier dates. Builds
use pinned tooling and record checksums and provenance.

Development nightlies must be available before downstream consumers can validate
and merge an API migration. Pending entries in
[the stable-release migration checklist](../../.github/release-gates.json) therefore
do not block scheduled or approved manual nightlies. Build, compliance, wheel-smoke,
FPE qualification, and security requirements continue to apply. Publish the nightly,
validate and merge the downstream migration against that wheel, then complete the
migration checklist before a stable release.

Toolchain downloads (`uv` and `rustup-init`) retry transient failures up to five
times with a 10-second delay. Each attempt has a 30-second connection timeout
and a 120-second transfer timeout. The retry window is 300 seconds; an attempt
started within that window may finish afterward. Checksum verification remains
mandatory, and checksum, build, and test failures are not automatically retried.

Python dependency licenses are checked in isolated jobs on both architectures
before building or staging. Artifacts are then staged directly to internal
Artifactory through the protected `automated-release` environment. Each wheel
is downloaded again and checked against the build. Verified wheel/crate bundles and their checksums/provenance are stored in
Artifactory. Actions retains `nightly-dist-<arch>-manifest` completion manifests
before runtime dependencies execute; FPE and accuracy jobs download and verify
the same bundle through the shared wheel-storage action.

Python license evidence covers the installed audit environment, including
the runtime dependency closure and audit tools such as `pip` and `pip-licenses`.
Package names are not exempted through a hard-coded ignore list. Detailed
license failures remain suppressed in public job logs; reproduce with
`pip-licenses --with-system` in the affected environment.

Two kinds of validation then run:

- **Wheel smoke tests:** fresh installations on amd64/arm64, each tested with
  Python 3.11, 3.12, and 3.13; dependencies, package identity/version, imports,
  and console commands are checked using the downloaded wheel.
- **FPE Support Matrix (scheduled and approved manual runs):** the amd64 nightly wheel is reused and checked against
  the expected source SHA and checksum. The installed SDK discovers live
  system/backend combinations, then shards native `op_level` evaluation across
  them. Qualification requires complete reports from the same wheel and the
  [required native probes](../../.github/fpe-required-probes.json).
  Before probing, discovery resolves each required probe's `current` version
  through the selected source's installed SDK and checks it against that source's
  inventory. The resulting plan binds concrete versions to the source, tooling,
  and wheel identities; packaging validates that plan and records its versions in
  `fpe-qualification.json`. A passing older version cannot replace a failing
  required version. Release branches resolve their own `current` versions.

FPE generates deterministic web-matrix artifacts. Its standalone manual mode
builds one wheel for the requested source SHA and uses that same wheel for all
shards. This is native operation-level support qualification; it does not
certify hardware accuracy, backend serving performance, or FPM coverage.

Internal staging uses `nightly/<run_id>/`; staging alone does not certify the
run. The GitLab security handoff requires both smoke tests, FPE qualification,
and license evidence to succeed, and only runs when
`GITLAB_SECURITY_TRIGGER_ENABLED` is enabled. Every rerun also requires approval
recorded for that run attempt through `manual-release-approver`; environment
reviewer protections must be configured to enforce it. FPE output is retained
as workflow artifacts; publishing dashboard pages is a separate Pages workflow
that consumes successful nightlies.

The GitLab request contract was checked against release-automation revision
`cc63ecf80165209f630d4a5b3868983e980c6cc2` (release-automation MR !84), specifically
the root `.gitlab-ci.yml` variable forwarding and `projects/aisim.yml` consumer.
The endpoint comes from `GITLAB_PIPELINE_URL`; the authenticated multipart
request selects `ref=main` and forwards these fields:

| Variable | Nightly value |
| --- | --- |
| `PROJECT` | Built wheel identity: `aisim`, or `aisimulate` for historical source |
| `PIPELINE_TYPE` / `RELEASE_TYPE` | `security` / `nightly` |
| `NIGHTLY_TAG` | `nightly-YYYYMMDDNNNNNNNNNN-<first-seven-commit-characters>` |
| `WHEEL_VERSION` | Exact stamped wheel version |
| `GITHUB_RUN_ID` / `COMMIT_SHA` | Producing GitHub run and full source commit |
| `AISIMULATE_TOOLING_SHA` | Trusted workflow commit providing the version stamper |
| `SLACK_THREAD_TS` / `SLACK_CHANNEL_ID` | Notification thread and channel, optionally empty |
| `DRY_RUN` | `false` |

The workflow-contract test executes the real trigger script against a fake
HTTP client, including missing credentials and HTTP errors. It validates the
request boundary; it does not certify GitLab scan or publication outcomes.

[Release branch nightly CI](../../.github/workflows/release-nightly-ci.yml) separately
discovers every `release/<version>` branch each day, including new releases and
days when their source is unchanged. From trusted `main`, it records each release
branch's current commit SHA and calls a reusable qualification workflow once per
release. Each builds an unchanged wheel and probes that release's inventory with
the current harness.
The release helper uses the same FPE probe and qualification code from `main`,
with the release's own installed package and model inventory. Its separate
wrapper lets older release branches use current qualification tooling without
modifying their source. It performs wheel identity, import, and dependency
checks needed for FPE; it does not run the main nightly's multi-architecture
smoke suites or package staging.
It records release and tooling commits separately. Releases run sequentially,
with up to 20 system/backend jobs and eight probe threads per job. Versioned
wheel, report, and web artifacts keep releases isolated. A failed release does
not cancel the rest, but Pages requires a successful overall nightly run.
Complete qualified results remain GitHub Actions artifacts for 90 days and
trigger Pages; this job does not publish packages.
Release branches without retained qualified CI evidence appear unavailable.
See the [FPE publication contract](accuracy.md#main-and-release-branches).

To build, stage, qualify, and publish a specific commit, dispatch from `main` and supply a full
40-character SHA reachable from `main` or a `release/*` branch:

```bash
gh workflow run nightly-ci.yml --ref main -f commit_sha=<full-source-sha>
```

An empty `commit_sha` selects `main` at dispatch time. Manual builds require
approval for the current run attempt, always build even when the source is
unchanged, and use current license-check tooling against the selected source's
package manifest. They run both architectures' wheel smoke tests and retain
checksums, source provenance, and license evidence. Staging paths include the
unique run ID, and manual runs neither block the scheduled concurrency group nor
count toward its unchanged-source guard.

Approved manual dispatches run FPE qualification and may trigger the GitLab
public publisher under the same successful-build, license, and FPE gates as the
cron. The selected source supplies the package and model inventory; trusted
workflow tooling supplies version stamping, the artifact contract, and FPE
probes, including for older release sources. Qualification records source and
tooling commits separately and uses the exact staged wheel. The GitLab crate
publisher uses that same pinned version stamper and unique numeric suffix.

The GitLab consumer must support `AISIMULATE_TOOLING_SHA` and the 18-digit
nightly suffix before this producer is enabled. Successful GitHub staging or
handoff alone does not establish that the asynchronous GitLab public publication
completed; inspect its wheel and crate publish jobs.


## Required checks and release approval

The intended required statuses are **`Fast CI Success`**, **`Full CI Success`**,
and **`codeowners`**, bound to the GitHub Actions application, with strict branch
currency. Use the direct Fast result and Full aggregate rather than requiring
each conditional/reusable job. Code review requirements remain independent.

The additive [ruleset payload](../../.github/required-main-checks.json) describes
that policy. Inspect the effective branch rules before relying on enforcement. Committing
the ruleset JSON does not activate it.

```bash
gh api repos/ai-dynamo/aisim/rules/branches/main
gh api repos/ai-dynamo/aisim/rulesets
```

After validating the workflow on `main`, a repository administrator can apply
the payload. Inspect existing rules first: update a rule with the same name
instead of creating duplicates, and preserve the existing review/CODEOWNER
rules. If the CI rule does not exist, create it with:

```bash
gh api repos/ai-dynamo/aisim/rulesets --method POST \
  --input .github/required-main-checks.json
gh api repos/ai-dynamo/aisim/rules/branches/main
```

Confirm all three status contexts and strict branch currency in the effective
rules. Maintainer access alone did not permit activation during rollout. Keep
the trusted-copy Full CI backstop until enforcement is verified.

Release staging has a separate control: `automated-release` must exist with
required reviewers before use, and Artifactory credentials belong in that
environment. A reference to a missing environment can create it without the
intended protection. Successful validation does not authorize publication.


## Intermediate wheel storage

Use `.github/actions/wheel-storage` for CI, nightly, accuracy, FPE, and simulation wheel transfers. The action accepts `aisim`, historical `aisimulate`, and Dynamo wheel bundles without choosing a package by filename prefix. It preserves the original relative directory layout and companion provenance/requirements files. Reports and dashboard artifacts continue using normal Actions storage.

Each logical handoff name (for example `application-test-wheel-arm64`) produces an Actions artifact named `<name>-manifest`, containing only `wheel-manifest.json`. The manifest is published after every payload has passed an Artifactory read-back check. It binds source SHA, workflow SHA, repository ID, producer run/attempt, architecture, storage repository, scope/PR identity, relative filenames, sizes, and SHA-256 digests. The path uses the actual wheel source revision, independently of the workflow revision:

| Handoff category | Artifactory path inside the selected repository |
| --- | --- |
| Real PR | `pr/<pr-number>/<source-sha>/<run-id>/<attempt>/<handoff-name>/<sha256>/<relative-path>` |
| Non-PR preview | `preview/<source-sha>/<run-id>/<attempt>/<handoff-name>/<sha256>/<relative-path>` |
| Official main/release/nightly | `ci-wheels/<github-repository-id>/<run-id>/<attempt>/<handoff-name>/<sha256>/<relative-path>` |

CI propagates its verified PR target identity; manual simulation comparisons pass their selected PR number even when dispatched from main, and base/head source revisions retain distinct paths. Accuracy previews propagate the verified caller's PR number when present. A standalone FPE qualification provides an explicit `pr_number` for PR storage; dispatches on `pull-request/<N>` require the matching `N` and reject an omitted or mismatched value before transfer. Non-PR experiments use `preview` rather than a fabricated PR number. Consumers require the same expected scope and PR identity before any authenticated request. The official namespace is retained unchanged by this migration.

The numeric repository ID remains authenticated in every manifest and survives a GitHub repository rename. Downloads bind the caller's expected source SHA, architecture and producer run, then use the **producer attempt recorded in the manifest**. A consumer-only rerun therefore reuses the successful original build; it never guesses a path from its own `github.run_attempt`. Cross-run accuracy consumers also verify the existing nightly provenance. Old wheel-containing Actions archives are not selected as new handoffs; when no manifest exists, accuracy builds the exact selected source. Missing objects, checksum/size mismatches, wrong producers, and path escapes fail before a dependent install can proceed. Upload retries reuse verified objects; publication remains incomplete until the manifest upload succeeds.

### Environment prerequisites

Set repository variable `WHEEL_STORAGE_URL` to `https://artifactory.nvidia.com/artifactory`. Define `WHEEL_STORAGE_REPO` at the **environment level**, with no repository-wide fallback:

| GitHub environment | `WHEEL_STORAGE_REPO` | Used by |
| --- | --- | --- |
| `pr-wheel-staging` | `sw-dynamo-aisimulate-pr-pypi-local` | Copied-PR CI, PR accuracy previews, and simulation comparisons (including manual comparisons launched from main) |
| `automated-release` | `sw-dynamo-aisimulate-pypi-local` | Main/release CI, nightly builds, release FPE, and official accuracy/FPE consumers |

Full CI selects the environment from the workflow ref: `main` and `release/*` use `automated-release`, while PR/source refs use `pr-wheel-staging`. Standalone FPE uses the same rule unless an explicit `pr_number` selects PR storage, including a manual dispatch from main. E2E accuracy previews use PR storage; published accuracy campaigns and their cross-run nightly downloads use official storage. The manifest records the producer's storage repository, and downloads reject a repository mismatch before making an authenticated request. The release-artifact contract now binds this ref-selected environment explicitly to download the application-test wheel.

The separate Dynamo README job always binds `pr-wheel-staging`, including main
and release refs, because the pinned RC bundle is a test dependency. Main seeds
preview scope and verified PR heads use PR scope. Source, development, release,
and macOS README jobs have no environment binding or storage secret references.
The reusable README workflow declares and receives only the named
`ARTIFACTORY_TOKEN`; its Dynamo job uses the selected environment's value and
checks it before native compilation. These are job-binding changes; environment
protection settings and credential grants are unchanged.

Its reuse key binds the storage repository as well as build inputs. PR
consumers can reuse trusted main RC builds with their existing test-storage
credential; they never read the official release repository. Product/release
artifacts retain the environment selection described above.

Before enabling transfer jobs:

- Use the existing `ARTIFACTORY_TOKEN` from each job's selected GitHub environment. PR jobs receive the `pr-wheel-staging` token and repository; post-merge/release jobs receive the separate `automated-release` token and repository. The selected token must support read plus deploy/write for uploads (including read-back) and read for downloads under that repository's applicable `pr/**`, `preview/**`, or official `ci-wheels/1330347449/**` namespace. No new secret names or delete/admin permission are required. Existing final-publication configuration remains unchanged.
- Preserve branch admission: `automated-release` admits `main` and `release/*`; `pr-wheel-staging` admits trusted `pull-request/*` refs and the main/release refs used to launch manual PR comparisons. A manual PR comparison remains in PR storage even when its workflow is dispatched from main.
- Retain objects in **both** repositories for at least as long as their Actions manifests (30 days by default; FPE/accuracy handoffs use seven days). Expired objects require a producer rebuild, not a fallback to a different wheel.

The action never forwards credentials to redirects. The existing environment-scoped credential is referenced only by transfer steps and the Dynamo job's nonempty-credential preflight, and the manifest pins the producer's storage repository before any download. These job bindings do not change credential grants or environment protection settings. Rollout should exercise one copied-PR build, a consumer-only rerun, and a main-branch nightly/accuracy reuse before closing infrastructure validation.

### Wheel producers and retained outputs

Persistent project and Dynamo wheel handoffs use Artifactory, including companion requirements, crate files, checksums, and build provenance in the same bundle. A wheel built, installed, and discarded within one job does not need a storage handoff or release credentials. Its result artifacts must select report directories rather than its build, dist, workspace, or virtual-environment directories.

Historical release qualification resolves the
selected checkout's `python/aisim` or `python/aisimulate` project directory and
keeps its source, locked dependencies, wheel, and inventory unchanged.

| Workflow | Wheel generation or consumption | Retained output / disposition |
| --- | --- | --- |
| `ci.yml` | Application test wheel built once; application tests, application verification, release-artifact contracts, and protected final staging reuse that original wheel | Artifactory `application-test-wheel-<arch>`; Actions completion manifest and reports; no duplicate wheel payload; release contracts still build the crate and validate both artifacts |
| `ci.yml` same-job validation | Rust feature modes, Python compatibility, and engine golden regression build/install locally | Disposable local wheel/build directories; only test/contract reports are retained |
| `validate-platform-wheels.yml` | Docker Linux amd64/arm64 and native macOS invoke `build-platform-wheel` | Disposable local `wheelhouse`; Actions provenance and installed-CLI JSON only |
| `nightly-ci.yml` | Trusted release builder produces wheel/crate/checksum/provenance bundle; staged wheels are downloaded and smoke-tested | Artifactory `nightly-dist-<arch>`; Actions completion manifest and metadata reports |
| `fpe-support-matrix.yml` | Standalone exact wheel build or nightly reuse; discovery, matrix shards, and packaging use the qualified wheel | Artifactory `fpe-qualified-wheel`; matrix/web reports remain Actions artifacts |
| `fpe-release-qualify.yml` | Unmodified selected release built with Maturin/auditwheel; generator and qualifier reuse its wheel/probe-plan bundle | Artifactory `fpe-release-wheel-<release>`; qualification and web reports remain Actions artifacts |
| `release-nightly-ci.yml` | Discovers pinned release refs and calls `fpe-release-qualify.yml` | Covered by the reusable release-FPE handoff; no independent wheel copy |
| `fpm-accuracy-branch.yml` | Exact-source nightly reuse or fresh manylinux build; campaign uses one shared wheel | Artifactory `fpm-accuracy-wheel-<key>`; results and comparisons remain Actions artifacts |
| `fpm-accuracy.yml` | Wrapper invokes the branch workflow and selects manifest-backed nightly reuse | Covered by FPM branch handoffs; measurement metadata remains in Actions |
| `e2e-accuracy-branch.yml` | Exact-source nightly reuse or fresh manylinux build; both InfX shards and AgentX shards consume its wheel | Artifactory `e2e-accuracy-wheel-<key>`; datasets, encrypted results, checkpoints, previews, and public summaries remain Actions artifacts |
| `e2e-accuracy.yml` | Wrapper resolves evaluated source/dataset and invokes the branch workflow | Covered by InfX/AgentX branch handoffs; only completion manifests qualify nightly wheel reuse |
| `simulation-performance.yml` | Builds AISim plus `ai_dynamo_runtime` and `ai_dynamo` wheels, requirements, lock, and build provenance | Entire base/head bundles in Artifactory; comparison results remain Actions artifacts |
| `performance.yml` | Builds base/head wheels into separate temporary dist directories, installs and compares in the same job | Disposable local dist/venv paths; only the separate benchmark results directory is uploaded |
| `prediction-regression-gate.yml` | Source install can build a local wheel before producing snapshots | Disposable install wheel; Actions gate snapshots and comparison reports only |
| `collector-check.yml` | Source install can build a local wheel | Disposable install wheel; cross-backend `.md`/`.json` reports only |
| `readme-checks.yml` | Source/development/release/macOS profiles keep isolated workspaces without a storage environment; the separate Dynamo job builds or reuses a verified matching pinned RC wheel set in `pr-wheel-staging` | Artifactory `readme-rc-wheels-<build-input-hash>` for the three RC wheels and build-input record; Actions retains only its completion manifest and command/provenance reports; every README command runs afresh |
| `accuracy-digest.yml` | No product wheel generation; consumes qualified accuracy data | Actions preview, report, and delivery-state data only |
| `fast-ci.yml` | No product wheel producer; dependency installs and policy/ownership tests may create temporary fixture wheels | Actions source provenance only; fixtures are disposable |
| `pages.yml` | No product wheel producer; dependencies/tests and allowlisted site packaging | Pages/site and validation data only |
| `slack-review-digest.yml` | No wheel generation | No wheel handoff |

The platform Dockerfile's legacy `aiconfigurator` migration-fixture wheel remains inside the local test build stage. The shared manylinux builder's unrepaired wheel is temporary; only its repaired caller-selected output enters a retained handoff. Simulation transfers include every wheel in the bundle, not just the AISim filename. No exported Actions or BuildKit cache is used as a wheel handoff; ordinary dependency-install caches do not change the producer/consumer storage contract.
