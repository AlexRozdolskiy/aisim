# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-request sequence lengths survive the runtime's metadata renames.

The vLLM collectors run against several installed releases: 0.24/0.25 expose
``seq_lens_cpu``, later releases keep only the private spelling or the
``seq_lens_cpu_upper_bound`` fallback. The reader must prefer the exact field
and only then the bound, otherwise a collector silently times a different
sequence length than the runtime prepared.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit

UTILS_SOURCE = Path(__file__).resolve().parents[3] / "collector" / "vllm" / "utils.py"


def _load_function(name: str):
    """Compile the real function body without importing unavailable vLLM."""
    tree = ast.parse(UTILS_SOURCE.read_text(), filename=str(UTILS_SOURCE))
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    namespace = {
        "_COMMON_ATTN_METADATA_PARAMS": set(),
        "torch": SimpleNamespace(Tensor=object),
    }
    exec(compile(module, str(UTILS_SOURCE), "exec"), namespace)
    return namespace[name]


@pytest.fixture(scope="module")
def seq_lens_cpu():
    return _load_function("common_attn_seq_lens_cpu")


def test_the_exact_field_wins_over_the_upper_bound(seq_lens_cpu):
    metadata = SimpleNamespace(
        seq_lens_cpu="exact",
        _seq_lens_cpu="private",
        seq_lens_cpu_upper_bound="bound",
    )

    assert seq_lens_cpu(metadata) == "exact"


def test_the_private_spelling_is_read_before_the_bound(seq_lens_cpu):
    metadata = SimpleNamespace(_seq_lens_cpu="private", seq_lens_cpu_upper_bound="bound")

    assert seq_lens_cpu(metadata) == "private"


def test_the_upper_bound_is_the_last_resort(seq_lens_cpu):
    metadata = SimpleNamespace(seq_lens_cpu_upper_bound="bound")

    assert seq_lens_cpu(metadata) == "bound"


def test_a_metadata_revision_without_cpu_lengths_fails_loudly(seq_lens_cpu):
    with pytest.raises(AttributeError, match="carries no CPU sequence lengths"):
        seq_lens_cpu(SimpleNamespace())
