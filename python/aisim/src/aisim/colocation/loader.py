# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read a co-location config and build the request the Rust core answers.

Three things happen here and nothing else:

- Every curve file is read and put into the request. A relative path starts
  at the folder of the config file.
- Two values the files may leave out are filled, and where each came from is
  recorded: ``kv_bytes_per_token`` of a curve file, from
  ``aisim.capacity.estimate_kv_bytes_per_token``, and the GPU's memory
  capacity, from ``gpu.mem_capacity`` of a system spec packaged with AISim.
- The config becomes JSON for the core: a key that is null is left out, so
  the core applies its own default, and a value JSON cannot carry (NaN,
  infinity, a date) is refused with its path.

The shape of the config (which keys exist, which are required, what type
each value has) is checked by the Rust core (``crates/core/src/colocation``),
which names the path of what it refuses. A value of an unexpected shape is
passed on for the core to refuse. No timing is looked up and nothing is
admitted or packed in Python.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ACTIONS = ("plan", "admit", "evaluate")
_SYSTEM_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
# Where a curve document is: its nulls are the curve file's and are sent as written.
_CURVES = re.compile(r"(models\[\d+\]\.|candidate\.)?curves")
# The core reads no deeper (the nesting limit of serde_json); a real config is a few levels deep.
_MAX_DEPTH = 128


@dataclass(frozen=True)
class PreparedRequest:
    """A request ready for the Rust core, with where its inputs came from."""

    command: str
    """``plan``, ``admit`` or ``evaluate``."""
    request: dict[str, Any]
    """The request, with every curve document inline."""
    inputs: dict[str, Any]
    """The config file, each curve file and the source of each filled value."""


def load_config(command: str, path: str | os.PathLike[str]) -> PreparedRequest:
    """Read the config file of one ``colocate`` action and prepare its request.

    A relative curve path in the file starts at the file's folder. A problem
    with the file, a curve file or a value that cannot be filled is a
    ``ValueError``.
    """
    from ..config.cli import config_folder

    source = Path(path)
    return prepare(command, _read_mapping(source), base_dir=config_folder(source), source=source)


def prepare(
    command: str,
    config: Mapping[str, Any],
    *,
    base_dir: str | os.PathLike[str] | None = None,
    source: str | os.PathLike[str] | None = None,
) -> PreparedRequest:
    """Prepare the request of a config mapping.

    ``base_dir`` is where a relative curve path starts; the working directory
    when absent. ``source`` is the config file the mapping was read from, for
    the record.
    """
    if command not in ACTIONS:
        raise ValueError(f"unknown colocate action {command!r}; expected one of {', '.join(ACTIONS)}")
    if not isinstance(config, Mapping):
        raise ValueError(f"the config must be a mapping, not {type(config).__name__}")
    body = _json_value(config, "", strip_nulls=True)
    if "schema" in body:
        # The request's schema is this loader's to write; a config file has none.
        raise ValueError("schema: unknown key; the schema of the request is set by aisim")
    curves = _CurveReader(os.path.abspath(base_dir or os.curdir))
    inputs: dict[str, Any] = {"config": None if source is None else os.path.abspath(source)}

    if command != "evaluate" and isinstance(body.get("gpu"), dict):
        body["gpu"], inputs["hbm_bytes"] = _gpu(body["gpu"])
    if command == "plan":
        models = body.get("models")
        for index, model in enumerate(models if isinstance(models, list) else ()):
            if isinstance(model, dict) and "curves" in model:
                model["curves"] = curves.read(model["curves"], f"models[{index}].curves", model=model.get("name"))
    elif command == "admit":
        candidate = body.get("candidate")
        if isinstance(candidate, dict) and "curves" in candidate:
            candidate["curves"] = curves.read(candidate["curves"], "candidate.curves")
    elif "curves" in body:
        body["curves"] = curves.read(body["curves"], "curves")
    inputs["curves"] = curves.records
    if command == "evaluate":
        # The config file is flat; the request holds it as its candidate, beside the GPU's SM count.
        sm_count = {"sm_count": body.pop("sm_count")} if "sm_count" in body else {}
        body = {**sm_count, "candidate": body}
    return PreparedRequest(
        command=command, request={"schema": f"aisim-colocation-{command}-request/v1", **body}, inputs=inputs
    )


def _json_value(value: Any, path: str, *, strip_nulls: bool, depth: int = 0) -> Any:
    """A copy of ``value`` the core can read as JSON, without the null keys of a mapping when ``strip_nulls``.

    Only what JSON cannot carry is refused, with its path; every other value is the core's to judge.
    """
    where = path or "the config"
    if depth > _MAX_DEPTH:
        raise ValueError(f"{path.split('.')[0].split('[')[0]}: nested more than {_MAX_DEPTH} levels deep")
    if isinstance(value, Mapping):
        copy = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{where}: key {key!r} is not a string")
            inner = f"{path}.{key}" if path else key
            if item is not None or not strip_nulls:
                keep_nulls = not strip_nulls or _CURVES.fullmatch(inner) is not None
                copy[key] = _json_value(item, inner, strip_nulls=not keep_nulls, depth=depth + 1)
        return copy
    if isinstance(value, (list, tuple)):
        return [
            _json_value(item, f"{path}[{index}]", strip_nulls=strip_nulls, depth=depth + 1)
            for index, item in enumerate(value)
        ]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where}: {value} is not a finite number")
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise ValueError(f"{where}: a {type(value).__name__} is not a JSON value")


def _read_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML or JSON (``.json``) file that holds one mapping, refusing a key written twice."""
    from ..config.ais_perf_model import repeated_key_in
    from ..config.common import load_config_with_text

    try:
        value, text = load_config_with_text(path)
    except RecursionError as exc:
        raise ValueError(f"{path}: nested too deeply to read") from exc
    # Both readers keep the last value of a repeated key, which would drop a measurement without a word.
    if path.name.lower().endswith(".json"):
        json.loads(text, object_pairs_hook=lambda pairs: _unique_json_keys(pairs, path))
    elif (repeat := repeated_key_in(text)) is not None:
        key, first_line, line = repeat
        raise ValueError(f"{path}: key {key!r} is written twice, on lines {first_line} and {line}")
    return value


def _unique_json_keys(pairs: list[tuple[str, Any]], path: Path) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    for key in keys:
        if keys.count(key) > 1:
            raise ValueError(f"{path}: key {key!r} is written twice in one object")
    return dict(pairs)


class _CurveReader:
    """Reads each curve document once and records where it and its ``kv_bytes_per_token`` came from."""

    def __init__(self, base_dir: str) -> None:
        self._base_dir = base_dir
        self._files: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        self.records: list[dict[str, Any]] = []

    def read(self, source: Any, field: str, *, model: Any = None) -> Any:
        """The curve document of a path or an inline document; any other value is passed on for the core to refuse."""
        record: dict[str, Any] = {"field": field}
        if model is not None:
            record["model"] = model
        if isinstance(source, str):
            if not source:
                raise ValueError(f"{field}: the curve file's path is empty")
            path = os.path.realpath(os.path.join(self._base_dir, os.path.expanduser(source)))
            if path not in self._files:
                document = _read_mapping(Path(path))
                try:
                    document = _json_value(document, "", strip_nulls=False)
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                self._files[path] = _with_kv_bytes_per_token(document, path)
            document, kv_record = self._files[path]
            record["path"] = path
        elif isinstance(source, dict):
            document, kv_record = _with_kv_bytes_per_token(source, f"{field} (inline)")
            record["inline"] = True
        else:
            return source
        record["kv_bytes_per_token"] = kv_record
        self.records.append(record)
        return document


def _with_kv_bytes_per_token(document: dict[str, Any], label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the curve document with ``kv_bytes_per_token`` present, and the record of where it came from."""
    supplied = document.get("kv_bytes_per_token")
    if supplied is not None:
        return document, {"value": supplied, "source": "curve_file"}
    model, backend = _estimator_identity(document, label)
    # Imported here: the estimator loads the model-geometry code, which a curve file that states the value never needs.
    from ..capacity import DEFAULT_BACKEND_VERSIONS, estimate_kv_bytes_per_token

    if backend not in DEFAULT_BACKEND_VERSIONS:
        raise ValueError(
            f"{label}: kv_bytes_per_token is not given and cannot be derived for identity.backend {backend!r} "
            f"(known: {', '.join(sorted(DEFAULT_BACKEND_VERSIONS))}); set kv_bytes_per_token"
        )
    try:
        # An engine on a share of a GPU, or on a whole GPU, runs on one GPU: no tensor or pipeline parallelism.
        value = estimate_kv_bytes_per_token(model, tp_size=1, pp_size=1, backend=backend)
    # The derivation is optional: whatever stops it, the answer is to state the value in the curve file.
    except Exception as exc:
        raise ValueError(
            f"{label}: kv_bytes_per_token is not given and could not be derived for model {model!r}: {exc}; "
            "set kv_bytes_per_token in the curve file"
        ) from exc
    record = {
        "value": value,
        "source": "analytic",
        "estimator": "aisim.capacity.estimate_kv_bytes_per_token",
        "model": model,
        "backend": backend,
        "tp_size": 1,
        "pp_size": 1,
    }
    return {**document, "kv_bytes_per_token": value}, record


def _estimator_identity(document: Mapping[str, Any], label: str) -> tuple[str, str]:
    """The model and backend ``kv_bytes_per_token`` is derived for, from the curve file's ``identity``."""
    identity = document.get("identity")
    found = {}
    for key in ("model", "backend"):
        value = identity.get(key) if isinstance(identity, Mapping) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{label}: kv_bytes_per_token is not given and cannot be derived without identity.{key}; "
                f"set kv_bytes_per_token or identity.{key}"
            )
        found[key] = value
    return found["model"], found["backend"]


def _gpu(gpu: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The request's ``gpu``, without ``system``, and the record of where its memory capacity came from."""
    system = gpu.pop("system", None)
    if system is not None and not (isinstance(system, str) and system):
        raise ValueError(f"gpu.system {system!r} must be the name of a packaged system spec")
    if "hbm_bytes" in gpu:
        record: dict[str, Any] = {"value": gpu["hbm_bytes"], "source": "config"}
    elif system is None:
        raise ValueError("gpu: give hbm_bytes, or system to read the memory capacity from a system spec")
    else:
        capacity, spec = _system_memory_capacity(system)
        record = {"value": capacity, "source": "system_spec", "system": system, "spec": str(spec)}
    # The memory capacity first, then the rest as written: an unknown key is the core's to refuse.
    return {"hbm_bytes": record["value"], **gpu}, record


def _system_memory_capacity(system: str) -> tuple[int, Path]:
    """``gpu.mem_capacity`` of a system spec packaged with AISim, in bytes, and the spec's path."""
    import yaml

    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR, packaged_system_specs

    if not _SYSTEM_NAME.fullmatch(system):
        raise ValueError(f"gpu.system {system!r} must be the name of a packaged system spec, not a path")
    path = PACKAGED_SYSTEMS_DIR / f"{system}.yaml"
    if not path.is_file():
        known = ", ".join(sorted(packaged_system_specs()))
        raise ValueError(
            f"gpu.system {system!r} is not a system spec packaged with AISim (known: {known}); "
            "give gpu.hbm_bytes instead"
        )
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    gpu = spec.get("gpu") if isinstance(spec, dict) else None
    capacity = gpu.get("mem_capacity") if isinstance(gpu, dict) else None
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(f"system spec {path} has no positive integer gpu.mem_capacity; give gpu.hbm_bytes instead")
    return capacity, path
