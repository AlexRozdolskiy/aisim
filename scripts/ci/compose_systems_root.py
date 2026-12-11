#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose the default systems root (packaged specs plus the pinned op-latency dataset) and print its path.

Rust tests and other consumers that never run the Python data library read operation tables from a directory named
by ``AICONFIGURATOR_SYSTEMS_PATH``. The first call downloads the pinned dataset into the data cache; later calls
reuse it. Only needs ``pydantic``, ``pyarrow``, ``pyyaml`` and ``huggingface_hub`` (the download transport; it does not
import the native extension)::

    export AICONFIGURATOR_SYSTEMS_PATH="$(python scripts/ci/compose_systems_root.py)"
    # GitHub Actions: python scripts/ci/compose_systems_root.py --github-env
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python" / "aisim" / "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--github-env", action="store_true", help="append AICONFIGURATOR_SYSTEMS_PATH to $GITHUB_ENV")
    parser.add_argument(
        "--github-data-env", action="store_true", help="append the verified dataset root to $GITHUB_ENV"
    )
    args = parser.parse_args(argv)
    from scripts.performance.prefetch_op_latency import prefetch_op_latency

    from aisim_core.data.default_systems import LOCAL_ENV, default_systems_path

    dataset_root = prefetch_op_latency(dataset_root=True)
    if dataset_root is None:
        raise RuntimeError("expected a shipped op-latency dataset pin")
    os.environ[LOCAL_ENV] = dataset_root
    root = default_systems_path()
    if args.github_env or args.github_data_env:
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
            if args.github_env:
                env.write(f"AICONFIGURATOR_SYSTEMS_PATH={root}\n")
            if args.github_data_env:
                env.write(f"{LOCAL_ENV}={dataset_root}\n")
    print(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
