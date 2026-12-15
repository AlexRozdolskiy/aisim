<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Synchronizing AIConfigurator

AISim records an immutable AIConfigurator synchronization boundary and
explicit mappings from the pinned upstream layout into the
two canonical Python packages:

| Upstream AIConfigurator path | Stable AISim mirror |
| --- | --- |
| `src/aiconfigurator/sdk/` | manual review only; the AIC SDK is retired |
| `src/aiconfigurator/generator/` (except `module_bridge.py`) | `python/aisim/src/aisim/generator/` |
| `src/aiconfigurator/generator/module_bridge.py` | manual review only; the Task bridge is retired |
| `aic-core/src/aiconfigurator_core/` | `python/aisim/src/aisim_core/` |
| `tests/` (except retired tests listed in the ledger) | `python/aisim/tests/` |
| `collector/`, `tools/` (except `tools/support_matrix/support_matrix.py`) | matching folders under `python/aisim/` |
| `tools/support_matrix/support_matrix.py` | manual adaptation to the retained inventory and FPE task factory; the legacy runner is retired |
| `docs/` | manually adapted into the component documentation under `docs/` |
| `aic-core/rust/aiconfigurator-core/src/` | `crates/core/src/perfmodel/` |
| `aic-core/rust/aiconfigurator-core/tests/` | `crates/core/tests/perfmodel/` |
| `aic-core/rust/aiconfigurator-core/parity_tests/` | `crates/core/parity_tests/perfmodel/` |

The patch renderer maps directory paths, not Python imports. Each mirror's
optional `exclude` list contains literal upstream paths relative to that mirror;
excluded paths must also have a `[[manual]]` entry so their changes remain visible.
The retired SDK (including `config_adapter/`) and `generator/module_bridge.py`
never enter generated patches, including upstream additions. Review their
changes in the manual report against surviving APIs, such as
`generator.request.from_sweeper_candidate` and `generator.api.generate_from_request`.
The released-adapter test fixture is frozen to the old wheel it represents; do not
apply upstream changes to it. AISim also removed its aliases of the
core SDK: core SDK changes arrive through the `aiconfigurator_core` mirror, and
a change to `sdk/moe_comm_resolver.py` is adapted by hand into
`python/aisim/tools/support_matrix/moe_comm_resolver.py`. Upstream
`src/aiconfigurator/cli/`, root `main.py`
and `deprecation.py` have no AISim target because AISim removed the
`aiconfigurator` command; their changes appear only in that report. Removed
resource and module aliases must not be restored. Update imported code to use
`aisim` and `aisim_core` while preserving immutable upstream citations.
Rust composition, Replay, and PyO3 integration remain outside the estimator
source mirror.

Tests deleted or moved with the AIC SDK are also excluded from the test mirror.
The ledger lists retired test directories and individual files explicitly;
their edits and additions go to the manual report so they cannot block a
maintained core or test update or recreate tests of removed APIs. Adapt useful
coverage to the surviving tests named in that report: adapter coverage goes to
`tests/test_e2e_accuracy_nightly.py` or the current AISim adapter tests, not to
the frozen released-adapter fixture, and FPE coverage to the support-matrix tests.

The partially retired `tools/support_matrix/support_matrix.py` also goes only to
the manual report. Adapt upstream inventory and `MatrixTask` changes to the
retained FPE support matrix without restoring the Task-based runner.

## Source provenance

The machine-readable path mapping and current upstream boundary are in
[scripts/aic_sync/aic_sync.toml](../../scripts/aic_sync/aic_sync.toml).
The full application import originated at upstream commit
`13b5cf2697876692b0a52098266c81162add11fc`; the recorded final synchronization
boundary is `c8aee02f0887547a334c3d6cd192c42757e4b40e`. Earlier path-filtered
history and authorship remain in Git. The Replay/engine source also retains
the history imported from Dynamo's former `aisim/` tree.

Preserve immutable source revisions, license notices, collector/runtime
identities, performance-data hashes and deliberate adaptations. The canonical
[third-party notices](../../THIRD_PARTY_NOTICES.md) describe imported material;
the [synchronization ledger](../../scripts/aic_sync/aic_sync.toml) records
mirrored subtrees and paths requiring manual adaptation. Use those current
records when applying another upstream change; completed PR transfer logs are
not a second synchronization procedure.

Documentation is no longer a mirrored subtree: upstream prose must be adapted
to the appropriate component rather than recreating `python/aisim/docs/`.

## Apply an upstream change

To generate a binary-safe patch from the recorded AIC boundary to a newer AIC
commit:

```bash
python scripts/aic_sync/render_aic_sync_patch.py \
  --source ../aiconfigurator \
  --to-ref <new-aic-sha> \
  --manual-report /tmp/aic-manual-changes.md \
  --output /tmp/aic-sync.patch
git apply --check /tmp/aic-sync.patch
git apply /tmp/aic-sync.patch
```

Then review and test the result, update `upstream.last_synced` to the exact AIC
commit, and commit the source changes and ledger update together. The renderer
uses Git binary patches, so performance data is synchronized along with code.

If any configured `[[manual]]` path changed, the renderer fails unless
`--manual-report` is provided. Review and adapt every entry in that report
before advancing `upstream.last_synced`; generating the mirror patch alone is
not evidence that manifests, workflows, or ownership policy were synchronized.

Packaging and repository policy are intentionally manual. Adapt upstream
changes to `pyproject.toml`, Cargo manifests and lockfiles, release workflows,
or CODEOWNERS into the combined AISim equivalents; never copy an upstream
publishable manifest or active workflow into the repository. The ledger lists
these manual paths and the reason for each exception.
