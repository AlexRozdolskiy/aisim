<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Locate model code and preview tests

Run [model_change.py](model_change.py) from the repository root with the
Python version in the [development guide](../../DEVELOPMENT.md).
Previewing requires only the standard library and Git.

## Find a model

```bash
python scripts/dev/model_change.py locate --model Qwen3.8-Flash-Next --backend sglang --json
```

The locator reads literal `@register_model` declarations, the architecture
mapping in [common.py](../../python/aisim/src/aisim_core/sdk/common.py)
and SDK module names. It falls back to the opening line of a module
docstring, which connects Qwen3.8-Flash-Next to the QWEN4EXP family.
It never imports the model. The backend hint adds a matching module such
as `qwen4_exp_sglang.py` when the checkout contains one.

Inspect the returned files. Rust matches can come from comments, and a
test filename can cover several models. Verify runtime dispatch and
measurement coverage separately. If lookup fails, try a registered family
or architecture name.

## Preview a test plan

```bash
python scripts/dev/model_change.py test --changed --base origin/main --json
```

For a stacked PR, pass the preceding branch as `--base`. The default is
`origin/main`. Git compares the merge base with the working tree, covering
committed, staged and unstaged changes together. The plan includes
nonignored untracked files. Renames appear as a deletion and addition.

| Changed file | Suggested checks |
| --- | --- |
| SDK model | Matching SDK tests and both engine parity suites |
| Rust performance model | Core library tests, both parity suites and matching SDK tests for named operators |
| Python binding or KV capacity helper | Both parity suites plus embedded Python tests or the KV budget test |
| SDK unit test or performance-model parity test | The changed test file |
| Markdown in `docs/` | Local link check on the changed page |

An empty comparison, a missing test target or an unmapped file returns 1.
Review partial plans manually. This heuristic cannot infer every dependency
or replace the [performance-model testing rules](../../python/aisim/.claude/rules/rust-core/parity.md).

## Run a complete plan

Only use `--run` in a trusted checkout. Tests, plugins and build scripts
execute project code. Prepare the development environment, rebuild the
extension after Rust edits and export the composed systems root first.

```bash
python scripts/dev/model_change.py test --changed --base origin/main --run
```

The runner uses the current interpreter, passes argument lists without
a shell and stops at the first failing command. Cargo runs offline and
requires cached dependencies. With `--json`, the report goes to stdout
and test output goes to stderr. Check the pytest skip summary even after
a successful exit. A passing test command can include skipped cases.
