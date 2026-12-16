<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIConfigurator import

Parts of AISim were imported from AIConfigurator (AIC). AISim no longer
synchronizes with AIC: the patch renderer and its ledger are retired, and the
imported source is maintained here as AISim code. This page records where that
source came from and where it lives now.

## Source provenance

The full application import originated at commit
`13b5cf2697876692b0a52098266c81162add11fc` of
[ai-dynamo/aiconfigurator](https://github.com/ai-dynamo/aiconfigurator). The
recorded final synchronization boundary is
`c8aee02f0887547a334c3d6cd192c42757e4b40e`. An upstream change after that
boundary is in AISim only if an AISim commit ported it by hand. Earlier
path-filtered history and authorship remain in Git. The Replay/engine source
also retains the history imported from Dynamo's former `aisim/` tree.

The canonical [third-party notices](../../THIRD_PARTY_NOTICES.md) describe the
imported material. Preserve immutable source revisions, license notices,
collector/runtime identities and performance-data hashes when changing it.

## Where the imported source lives

| Upstream AIConfigurator path | AISim location |
| --- | --- |
| `src/aiconfigurator/generator/` (except `module_bridge.py`) | `python/aisim/src/aisim/generator/` |
| `aic-core/src/aiconfigurator_core/` | `python/aisim/src/aisim_core/` |
| `src/aiconfigurator/sdk/moe_comm_resolver.py` | MoE communication helpers now inlined in [python/aisim/tools/support_matrix/support_matrix.py](../../python/aisim/tools/support_matrix/support_matrix.py) |
| `src/aiconfigurator/sdk/task_v2.py` | default parallel search-list logic retained in [python/aisim/src/aisim_core/sdk/parallel_lists.py](../../python/aisim/src/aisim_core/sdk/parallel_lists.py), used by the generator and support matrix |
| `src/aiconfigurator/sdk/config_adapter/` | frozen released-wheel test fixture in [tests/fixtures/released_config_adapter/](../../tests/fixtures/released_config_adapter/), excluded from the package |
| `tests/` | `python/aisim/tests/`, without the tests of removed APIs |
| `tests/unit/cli/test_estimate_speculative.py` | [python/aisim/tests/unit/sdk/test_speculative_estimate.py](../../python/aisim/tests/unit/sdk/test_speculative_estimate.py) |
| `collector/`, `tools/` (except `tools/support_matrix/support_matrix.py`) | matching folders under `python/aisim/` |
| `tools/support_matrix/support_matrix.py` | adapt inventory and `MatrixTask` changes to the retained FPE support matrix in `python/aisim/tools/support_matrix/support_matrix.py`; the Task-based runner is retired |
| `docs/` | adapted into the component documentation under `docs/` |
| `aic-core/rust/aiconfigurator-core/src/` | `crates/core/src/perfmodel/` |
| `aic-core/rust/aiconfigurator-core/tests/` | `crates/core/tests/perfmodel/` |
| `aic-core/rust/aiconfigurator-core/parity_tests/` | `crates/core/parity_tests/perfmodel/` |

AISim retired the old AIC SDK API under `src/aiconfigurator/sdk/`, retaining
the internal helpers and frozen test fixture mapped above. AISim also removed
the Task bridge `generator/module_bridge.py`, the `aiconfigurator` command
(`src/aiconfigurator/cli/`, root `main.py` and `deprecation.py`), and the
tests of those APIs. The `aiconfigurator` and `aiconfigurator_core` import
aliases that AISim once provided are gone as well. Their history remains in
Git.

Rust composition and Replay sit outside those locations. The unified `_runtime`
module registration lives in [crates/core/src/python.rs](../../crates/core/src/python.rs).
The estimator PyO3 bindings remain inside the mapped `crates/core/src/perfmodel/`
subtree in [py.rs](../../crates/core/src/perfmodel/py.rs) and
[py_ops.rs](../../crates/core/src/perfmodel/py_ops.rs).

Adapt useful coverage of retired APIs to surviving AISim APIs and tests:
generator changes go to `generator.request.from_sweeper_candidate` and
`generator.api.generate_from_request`, adapter coverage to
`tests/test_e2e_accuracy_nightly.py` or the current AISim adapter tests, and
FPE coverage to the support-matrix tests. The released-adapter fixture remains
frozen to the old wheel it represents; do not apply upstream changes to it.

## Port an upstream change

Adapt an upstream AIC change by hand to the AISim location in the table, using
`aisim` and `aisim_core` imports. Follow the repository's
[third-party attribution rule](../../AGENTS.md#required-third-party-attribution):
cite the upstream commit and update the notices when the change adds derived
material. Do not restore a removed module or resource alias, and never copy an
upstream publishable manifest or active workflow into the repository.
