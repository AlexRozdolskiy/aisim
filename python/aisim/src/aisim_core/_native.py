# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Estimator bindings backed by the unified ``aisim._runtime`` extension."""

from __future__ import annotations

import copyreg

try:
    from aisim import _runtime
except ImportError as exc:
    raise ImportError(
        "AISim's compiled extension aisim._runtime cannot be imported. Install a platform wheel, or build this "
        "checkout (docs/getting-started/installation.md#use-current-source); check with "
        "python -c 'import aisim._runtime'."
    ) from exc

__all__ = tuple(sorted(name for name in dir(_runtime) if not name.startswith("_")))
globals().update({name: getattr(_runtime, name) for name in __all__})


def _reduce_operation(op):
    return _runtime.op_from_spec_json, (op._spec_json(),)


# Exact base-wrapped ops use their wire form. Subclasses keep their native pickle args.
copyreg.pickle(_runtime.Operation, _reduce_operation)


def __getattr__(name: str) -> object:
    try:
        return getattr(_runtime, name)
    except AttributeError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc


def __dir__() -> list[str]:
    return sorted({*globals(), *dir(_runtime)})
