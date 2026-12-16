<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Source map for model code

Where each part of model support lives, and which tests cover it. Used by
[`aisim-onboard-model-code`](../SKILL.md). Paths are relative to the repository root. Re-check
them at the revision you change: the [extension guide](../../../../docs/perf-model/extending.md)
and the package READMEs are the reference, and the rule files win over this page.

## Model code

Edit the canonical modules under `python/aisim/src/aisim_core/`.

| Path under `python/aisim/src/aisim_core/` | What it holds |
| --- | --- |
| `sdk/common.py` | `ARCHITECTURE_TO_MODEL_FAMILY`, `ModelFamily`, `DefaultHFModels`, and the config dataclasses of families with extra parameters |
| `sdk/utils.py` | Config loading (local directory, Hugging Face cache) and `_parse_hf_config_json` with its per-family branches |
| `sdk/hf_model_files.py` | The Hugging Face config cache and the commit it pins for each model |
| `sdk/models/` | `base.py` (`BaseModel`, `register_model`), `__init__.py` (`get_model`), `helpers.py` (family resolution, quantization defaults, MTP scaling), one module per family; see its [README](../../../../python/aisim/src/aisim_core/sdk/models/README.md) |
| `sdk/models/blocks/moe.py` | The shared MoE block builder, its variant registry and `LARGE_EP_READY_FAMILIES` |
| `sdk/config.py` | `ModelConfig`: parallelism, precision and speculation for one build |
| `sdk/operations/` | Typed Python ops: parameters, weight sizing and table views, no performance math; see its [README](../../../../python/aisim/src/aisim_core/sdk/operations/README.md) |
| `sdk/memory/` | KV-cache and state sizing (`kv_cache.py`, `state.py`) |
| `sdk/speculation/` | The registered speculative decoding schemes; see its [README](../../../../python/aisim/src/aisim_core/sdk/speculation/README.md) |
| `sdk/models/afd.py` | AFD composition, only when AFD is in scope |

## Where a config is read from

| `model` value | AISim reads |
| --- | --- |
| An absolute path, a path that starts with `./`, `../` or `~`, or a relative path that names an existing directory (relative paths start at the working directory) | `config.json` and, when present, `hf_quant_config.json` in that directory. Any other value is a Hub ID |
| A Hub ID | The files at the commit pinned for `main` in the user's data cache, fetched once ([model configs](../../../../docs/reference/cli.md#model-configs)). AISim distributes no config file |

To parse the exact revision you onboard, use a local directory that holds that revision's files.
In Python, `get_model(..., model_revision=<full commit SHA>)` reads that commit instead.

## Model config files

AISim distributes no model configuration. Never add a checkpoint's `config.json` or
`hf_quant_config.json` to the repository or the wheel
([model configurations are not distributed](../../../../docs/ci/release.md#model-configurations-are-not-distributed)).
A new supported model touches these instead:

| Piece | Path |
| --- | --- |
| The supported IDs | `DefaultHFModels` in `python/aisim/src/aisim_core/sdk/common.py` |
| IDs that `aisim init` prefetches (IDs only, no metadata) | `python/aisim/src/aisim_core/data/hf_model_manifest.json` |
| The copy that Full CI tests read | Not in the repository: a maintainer adds it to the Actions secrets, and `scripts/ci/private_test_configs.json` lists its name, size and SHA-256 ([tests read a private copy](../../../../docs/ci/release.md#tests-read-a-private-copy-from-an-actions-secret)) |

Check from the repository root that no configuration file was added:

```bash
python3 scripts/ci/check_bundled_configs.py check --output-dir <new empty directory>
```

## A new op

The flow is in the
[operations README](../../../../python/aisim/src/aisim_core/sdk/operations/README.md)
("Adding a new op") and in
[step 2 of the extension guide](../../../../docs/perf-model/extending.md#2-extend-the-operation-contract-when-necessary).
The rules are in
[`rust-core/parity.md`](../../../../python/aisim/.claude/rules/rust-core/parity.md). The places
a new op touches:

| Part | Path |
| --- | --- |
| Native operator: latency, energy and SOL | `crates/core/src/perfmodel/operators/` |
| Table loader, when the op reads measured data | `crates/core/src/perfmodel/perf_database/` |
| The `Op` variant | `crates/core/src/perfmodel/operators/op.rs` |
| Engine specification and its round-trip fixture | `crates/core/src/perfmodel/engine/spec.rs` |
| Python op | `python/aisim/src/aisim_core/sdk/operations/` |
| Whole-forward FPM adapter | `_as_engine_op` in `python/aisim/src/aisim_core/sdk/engine.py` |
| Collector and cases | [`aisim-onboard-op-collector-code`](../../aisim-onboard-op-collector-code/SKILL.md) |

## Tests

| Change | Tests |
| --- | --- |
| Parsing, family resolution, op lists | `python/aisim/tests/unit/sdk/test_utils.py` (config loading, local and Hub sources, `_parse_hf_config_json`), `python/aisim/tests/unit/sdk/test_hf_model_files.py` (Hub config cache and pins) and `python/aisim/tests/unit/sdk/models/` (per-family files and shared files such as `test_model_config.py`, with small inline config fixtures) |
| Memory | `python/aisim/tests/unit/sdk/test_memory_estimation.py` and the family's own tests |
| Op conversion and the single oracle | `python/aisim/tests/unit/sdk/test_opspec_coverage.py` and `python/aisim/tests/cross_package/test_single_oracle_contract.py` |
| Engine numbers | `test_engine_step_parity.py` and `test_compile_engine_parity.py` in `crates/core/parity_tests/perfmodel/`; new cases are pinned with `pin_goldens.py` there |
| Native operators | The `#[cfg(test)]` module beside the operator; `cargo test --workspace` needs a composed systems root ([development guide](../../../../DEVELOPMENT.md)) |
| Documentation | `python scripts/ci/check_documentation_links.py` |

Rebuild the native extension after a Rust change (`uv sync --project python/aisim --extra dev`, with
every other extra the environment uses, as
[what you need](../../aisim-onboard/SKILL.md#what-you-need) says) before you run the Python tests.
