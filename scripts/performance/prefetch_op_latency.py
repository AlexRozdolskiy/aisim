# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download the op-latency dataset pinned by the installed AISim wheel before an offline or timed benchmark.

Run with the interpreter of the environment that holds the revision under test, so the pin comes from that wheel.
With --dataset-root, print the verified dataset-layout cache directory for later readers.
Revisions that still package their operation tables have nothing to fetch.
"""

import argparse
import importlib.util
import os


def prefetch_op_latency(*, dataset_root: bool = False) -> str | None:
    try:
        if importlib.util.find_spec("aisim_core.data.default_systems") is None:
            return None
    except ModuleNotFoundError as exc:
        if exc.name in {"aisim_core", "aisim_core.data"}:
            return None
        raise

    from aisim_core.data.default_systems import DEFAULT_MAX_BYTES, _ensure_tree, default_systems_path, op_latency_pin
    from aisim_core.data.fetch import Cache

    repo, revision = op_latency_pin()
    if dataset_root:
        cache = Cache()
        offline = os.environ.get("AISIM_DATA_OFFLINE", "").lower() in {"1", "true", "yes"}
        budget = int(os.environ.get("AISIM_DATA_MAX_BYTES") or DEFAULT_MAX_BYTES)
        root, _ = _ensure_tree(repo, revision, cache, offline=offline, max_bytes=budget, transport=None)
        return str(root)

    # This prep command has its own process. Benchmarks receive a prepared root separately.
    os.environ["AISIM_DATASET"] = f"{repo}@{revision}"
    os.environ["AISIM_DATA_CATEGORIES"] = "op-latency"
    os.environ.pop("AISIM_OP_LATENCY_LOCAL", None)
    return default_systems_path()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", action="store_true", help="print the verified dataset-layout cache directory")
    args = parser.parse_args()
    root = prefetch_op_latency(dataset_root=args.dataset_root)
    if root:
        print(root)
    elif not args.dataset_root:
        print("op-latency data is packaged in this revision")
