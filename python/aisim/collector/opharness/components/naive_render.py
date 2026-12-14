#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One naive render through the generator's own API, for probe_driver.render_golden.

The driver runs this file in the generator's environment (AIS_GENERATOR_PYTHON, with
AIS_GENERATOR_SRC on PYTHONPATH), not its own. The render is the one the legacy
``aiconfigurator cli generate`` command made: aisim.generator.api.generate_naive_config
sizes the smallest parallelism that holds the model (aisim.generator.naive) and renders
the release's templates for one deployment target, into a new directory under
``--save-dir``. The override flags are the generator's own
(add_generator_override_arguments), so targets.yaml cli_extra_args pass through as written.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import logging
import os
import sys
from pathlib import Path

# Select both namespaces from the source pin, before considering installed
# packages. A newer installed aisim must not shadow a pre-rename checkout.
_source = Path(os.environ.get("AIS_GENERATOR_SRC") or Path(__file__).resolve().parents[3] / "src")
_package = next(
    (name for name in ("aisim", "aisimulate", "aiconfigurator") if (_source / name / "generator/api.py").is_file()),
    None,
)
if _package is None:
    raise ModuleNotFoundError(f"No generator API found in AIS_GENERATOR_SRC={_source}")
_api = importlib.import_module(f"{_package}.generator.api")
add_generator_override_arguments = _api.add_generator_override_arguments
generate_naive_config = _api.generate_naive_config
generator_cli_helper = _api.generator_cli_helper
load_generator_overrides_from_args = _api.load_generator_overrides_from_args
perf_database = importlib.import_module(f"{_package}_core.sdk.perf_database")
_common = importlib.import_module(f"{_package}_core.sdk.common")
BackendName = _common.BackendName
DefaultHFModels = _common.DefaultHFModels
get_model_config_from_model_path = importlib.import_module(
    f"{_package}_core.sdk.utils"
).get_model_config_from_model_path


def deployment_targets() -> list[str]:
    """Read the source pin's choices without importing or running its legacy CLI.

    Released generators have no capability API and may silently render Dynamo
    artifacts for an unknown target. Their own artifact parser is authoritative.
    Fail closed if a future pin no longer declares literal choices there.
    """
    path = _source / _package / "generator/main.py"
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and any(isinstance(arg, ast.Constant) and arg.value == "--deployment-target" for arg in node.args)
        ):
            for keyword in node.keywords:
                if keyword.arg == "choices":
                    choices = ast.literal_eval(keyword.value)
                    if isinstance(choices, (list, tuple)) and choices and all(isinstance(c, str) for c in choices):
                        return list(choices)
    raise ValueError(f"Cannot determine supported deployment targets from {path}")


def model_path(value: str) -> str:
    """The check the legacy command made on ``--model-path``, kept so a campaign probes the
    same runs: a Hub repo without a bundled config renders only when the performance model's
    parser reads its config. The naive path alone would also size an architecture that parser
    rejects, from the raw config (naive._estimate_model_weight_bytes)."""
    if os.path.isdir(value):
        if os.path.isfile(os.path.join(value, "config.json")):
            return value
        raise argparse.ArgumentTypeError(f"Directory '{value}' does not contain a config.json file.")
    if value in DefaultHFModels:
        return value
    if os.path.isfile(value) and os.path.basename(value) == "config.json":
        return os.path.dirname(value) or "."
    try:
        get_model_config_from_model_path(value)
    except Exception as exc:
        raise argparse.ArgumentTypeError(f"{value!r} has no config the performance model reads: {exc}") from exc
    return value


def main(argv: list[str] | None = None) -> None:
    if generator_cli_helper(sys.argv[1:] if argv is None else argv):
        return
    # The driver reads the generator's warnings from this output (probe_driver.golden_facts_status).
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(filename)s:%(lineno)d %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--model-path", "--model", type=model_path, required=True, help="Hub repo id or a local model directory"
    )
    ap.add_argument("--total-gpus", type=int, required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--backend", required=True, choices=[backend.value for backend in BackendName])
    ap.add_argument(
        "--deployment-target",
        required=True,
        choices=deployment_targets(),
    )
    ap.add_argument("--log-level", type=str.upper, choices=["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"])
    ap.add_argument("--debug", action="store_true", help="Deprecated alias for --log-level DEBUG")
    ap.add_argument("--no-color", action="store_true", help="Compatibility flag; this helper emits plain output")
    # Accepted by legacy cli generate through its shared experiment parser;
    # none of these controls affects a naive render.
    ap.add_argument("--top-n", type=int, default=5, help="Compatibility flag; unused for naive rendering")
    ap.add_argument("--engine-step-backend", choices=["rust"], help="Compatibility flag; unused for naive rendering")
    ap.add_argument(
        "--forward-model", choices=["op_level", "fpm"], help="Compatibility flag; unused for naive rendering"
    )
    ap.add_argument("--save-dir", required=True, help="the artifacts land in a new directory under this one")
    ap.add_argument("--systems-paths", help="comma-separated systems roots, as in the legacy generate command")
    add_generator_override_arguments(ap)
    args = ap.parse_args(argv)
    # Keep the legacy command's logging priority for custom overlays.
    level = args.log_level or os.environ.get("AICONFIGURATOR_LOG_LEVEL", "").strip().upper()
    if level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}:
        level = "DEBUG" if args.debug else "INFO"
    logging.getLogger().setLevel(level)
    # Resolve before the naive generator can swallow a lookup failure and size
    # against its default GPU capacity instead of the requested system's spec.
    # None only clears an override, so the default data is named when the flag is absent.
    perf_database.set_systems_paths(args.systems_paths or "default")
    result = generate_naive_config(
        model_path=args.model_path,
        total_gpus=args.total_gpus,
        system=args.system,
        backend=args.backend,
        output_dir=args.save_dir,
        generated_config_version=args.generated_config_version,
        generator_dynamo_version=args.generator_dynamo_version,
        generator_overrides=load_generator_overrides_from_args(args),
        deployment_target=args.deployment_target,
    )
    print(result["output_dir"])


if __name__ == "__main__":
    main()
