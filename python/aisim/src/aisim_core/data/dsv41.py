# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select a DeepSeek-V4.1 SILICON calibration from the verified op-latency dataset."""

import hashlib
import json
from pathlib import Path

import yaml

from aisim_core.data.default_systems import MARKER, default_systems_path
from aisim_core.data.ensure import MissingDataError
from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

_TABLES = {
    "comm/nccl": "nccl_perf",
    "dsv41/sglang": "dsv41_module_perf",
    "gemm/sglang": "gemm_perf",
    "moe/sglang": "moe_perf",
}

# Immutable collection image versions used by the documented SILICON predictions.
_SGLANG_VERSIONS = {
    (2, "b300_sxm"): "dev-c4ca651192e5-tp267c0e788b4b2",
    (4, "b300_sxm"): "dev-c4ca651192e5",
    (4, "gb300"): "dev-800cc9adea5b",
}


def dsv41_systems_path(*, tp_size: int = 4, decoder_replay: bool = False) -> Path:
    """Return a systems root for B300 TP2, or B300 and GB300 TP4.

    Full and bounded measurements use overlapping runtime keys. Never
    substitute another profile or the default tables for a missing root.
    The default op-latency loader handles dataset overrides and offline use.
    """
    if tp_size not in (2, 4):
        raise ValueError("DeepSeek-V4.1 SILICON profiles support TP2 and TP4")
    profile = ("tp2/" if tp_size == 2 else "") + ("decoder_bounded" if decoder_replay else "full")
    systems_root = Path(default_systems_path())
    root = systems_root / "op-profiles" / "dsv41" / profile
    data = root / "data"
    # rglob yields descendants only. Check the path to the data tree before following it.
    current = systems_root
    for component in data.relative_to(systems_root).parts:
        current = current / component
        if current.is_symlink():
            raise MissingDataError(f"Unexpected DeepSeek-V4.1 profile symlink: {current}")
    try:
        hashes = json.loads((systems_root / MARKER).read_bytes())["profile_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise MissingDataError(f"Missing or unreadable profile digests in {systems_root}") from exc
    if not isinstance(hashes, dict):
        raise MissingDataError(f"Invalid profile digests in {systems_root}")
    packaged = PACKAGED_SYSTEMS_DIR / "profiles" / "dsv41" / profile
    systems = ("b300_sxm",) if tp_size == 2 else ("b300_sxm", "gb300")
    verified_files = set()
    version_dirs = set()
    for system in systems:
        # The runtime follows data_dir in the cached spec. It must still
        # point at the tables verified below when a composed root is reused.
        spec = root / f"{system}.yaml"
        try:
            definition = (packaged / spec.name).read_bytes()
            if spec.is_symlink() or spec.read_bytes() != definition:
                raise MissingDataError(f"DeepSeek-V4.1 hardware spec mismatch: {spec}")
            nccl_version = yaml.safe_load(definition)["misc"]["nccl_version"]
        except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
            raise MissingDataError(f"Missing or unreadable DeepSeek-V4.1 TP{tp_size} hardware spec: {spec}") from exc
        for family, name in _TABLES.items():
            directory = data / system / family
            tables = list(directory.glob(f"*/{name}.parquet"))
            if len(tables) != 1:
                raise MissingDataError(f"Expected one {name} table in {directory}, found {len(tables)}")
            table = tables[0]
            # An override can have valid digests under a version the reader never queries.
            version = nccl_version if family == "comm/nccl" else _SGLANG_VERSIONS[tp_size, system]
            if table.parent.name != version:
                raise MissingDataError(f"Expected {name} version {version} in {directory}, found {table.parent.name}")
            metadata = table.with_name("collection_meta.yaml")
            try:
                raw = metadata.read_bytes()
                sidecar = yaml.safe_load(raw)
                expected = sidecar["tables"][name]["data_sha256"]
                digest = hashlib.sha256(table.read_bytes()).hexdigest()
            except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
                raise MissingDataError(f"Cannot verify DeepSeek-V4.1 table {table}") from exc
            # The sidecar alone would also accept a table and sidecar moved together
            # from another profile or version with overlapping measurement keys.
            if digest != expected or digest != hashes.get(table.relative_to(systems_root).as_posix()):
                raise MissingDataError(f"DeepSeek-V4.1 table checksum mismatch: {table}")
            if hashlib.sha256(raw).hexdigest() != hashes.get(metadata.relative_to(systems_root).as_posix()):
                raise MissingDataError(f"DeepSeek-V4.1 sidecar checksum mismatch: {metadata}")
            verified_files.update((table, metadata))
            version_dirs.add(table.parent)
    # Native lookup searches sibling families by filename and also supports the
    # legacy backend-first layout. Extra tables must not bypass the verified set.
    # rglob does not descend into symlinked directories, but native lookup can.
    for path in data.rglob("*"):
        if path.is_symlink() or (path.suffix.lower() == ".parquet" and path not in verified_files):
            raise MissingDataError(f"Unexpected DeepSeek-V4.1 table or symlink in {root}: {path}")
        # Strict provenance also inspects non-table files next to a measurement.
        if path.parent in version_dirs and path.is_file() and path not in verified_files:
            raise MissingDataError(f"Unexpected DeepSeek-V4.1 file in a verified version directory: {path}")
    return root
