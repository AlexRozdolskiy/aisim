<!--
SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

## Test suite usage

This repo uses **pytest** and organizes tests into two primary suites:

- **Unit**: fast, deterministic, no external services (`tests/unit/`)
- **E2E**: end-to-end validations (`tests/e2e/`)

The test runner is **just pytest** (no custom wrapper scripts).

### Setup

Make sure you have an editable install:

```bash
python3 -m pip install -e ./aic-core
python3 -m pip install -e ".[dev]"
```

### Quick start

```bash
# Run everything (includes sweep unless you filter by markers)
python3 -m pytest
```

### Recommended suites

```bash
# PR / local fast checks (unit only)
python3 -m pytest -m unit

# GitHub build workflow subset: unit + a small stable E2E subset
python3 -m pytest -m "unit or build"

# Full validation: all E2E tests + unit tests
python3 -m pytest -m "unit or e2e"
```

### Key markers

Markers are defined in `pytest.ini`:

- **unit**: fast tests (includes lightweight integration-style tests)
- **e2e**: end-to-end tests
- **build**: E2E subset intended for GitHub build workflows (fast & stable)
- **sweep**: large compatibility matrices (typically slow)

Examples:

```bash
# Only the fast/stable CI subset (quick sanity)
python3 -m pytest -m build

# Only the large matrix tests (slow)
python3 -m pytest -m sweep

# E2E tests, excluding the sweep
python3 -m pytest -m "e2e and not sweep"

# For github workflow
python3 -m pytest -m "unit or build"
```

> Note: if encoutering error `NotImplementedError: Implement enable_gui in a subclass`, please add `MPLBACKEND=agg` to your command

### Rust Engine Step

The compiled Rust engine is the only engine-step executor (the Python step
path was removed after the golden fixtures froze its reference values —
see `aic-core/rust/aiconfigurator-core/parity_tests/README.md`). The
maturin-built `aisim_core` extension must be importable; build it
the same way the CI job does:

```bash
cd aic-core && ../.venv/bin/maturin develop --release && cd ..
python3 -m pytest tests/unit/sdk/test_rust_engine_step.py
```

The required native FPE support-matrix sentinels run on the compiled engine:

```bash
python3 -m pytest tests/e2e/support_matrix
```

### Where tests live

- **Unit**
  - `tests/unit/cli/`: CLI unit tests
  - `tests/unit/sdk/`: SDK unit tests (database queries, task config, utilities, etc.)
- **E2E**
  - `tests/e2e/support_matrix/`: required native FPE support-matrix sentinels (`test_pr_fpe_support_matrix.py`)

### Parallel execution

If `pytest-xdist` is installed:

```bash
python3 -m pytest -n 4 -m "unit or build"
```
