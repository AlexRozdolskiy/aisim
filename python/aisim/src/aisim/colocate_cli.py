# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``colocate`` command: size LLM engines on shares of a GPU and pack them onto GPUs.

``plan`` sizes every model of a fleet at every measured SM share and packs
the workers onto GPUs. ``admit`` tests one candidate worker against the
residents of one GPU. ``evaluate`` sizes one worker at every measured share,
with no GPU involved. The forward-pass curves are measurements the user
supplies; AISim does not measure them.

Exit codes: 0 when every model is placed (``plan``), the candidate is admitted
(``admit``) or a share is admissible (``evaluate``); 1 when that is not so, or
when a quantity could not be computed from a valid input; 2 for a wrong command
line, a config or curve file that cannot be read or is rejected, or an output
directory that cannot be used.

The argument parser is built on every ``aisim`` call, so this module imports
only the standard library. Each action imports what it needs when it runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

# Each action's help line and description.
_ACTIONS = {
    "plan": (
        "Size every model at every measured share and pack the workers onto GPUs.",
        "Size every model of the config at every measured share, choose the smallest admissible share "
        "and pack the workers onto GPUs by first fit decreasing under the compute test (the shares on "
        "a GPU sum to at most 1) and the memory test. Writes colocation.json and prints a summary. "
        "The exit code is 1 when a model has no admissible share or is not placed.",
    ),
    "admit": (
        "Test one candidate worker against the residents of one GPU.",
        "Size one candidate worker at every measured share and choose the smallest admissible share "
        "that passes the compute test and the memory test next to the GPU's residents. "
        "The exit code is 1 when the candidate is not admitted.",
    ),
    "evaluate": (
        "Size one worker at every measured share, with no GPU involved.",
        "Size one aggregated engine, prefill worker or decode worker at every measured share and report "
        "each share's checks, batches and memory. Nothing is packed. "
        "The exit code is 1 when no measured share is admissible.",
    ),
}


def add_colocate_parser(subparsers: Any) -> None:
    """Add the ``colocate`` command and its actions to the ``aisim`` parser."""
    command = subparsers.add_parser(
        "colocate",
        help="Size LLM engines on shares of a GPU and pack them onto GPUs.",
        description=(
            "Decide which SM share each model needs to meet its SLA next to other models on one GPU, "
            "and how many GPUs the fleet takes. The inputs are an SLA per model and share curves: "
            "forward-pass times and fixed memory that you measured at each SM share. "
            "AISim does not measure the curves and does not interpolate between measured shares."
        ),
    )
    actions = command.add_subparsers(dest="colocate_action", required=True)
    for action, (summary, description) in _ACTIONS.items():
        parser = actions.add_parser(action, help=summary, description=description)
        parser.add_argument(
            "-c",
            "--config",
            required=True,
            metavar="FILE",
            help="Config file, YAML or JSON (.json). A relative curve path in it starts at the file's folder.",
        )
        if action == "plan":
            parser.add_argument(
                "--output-dir", default="./aisim-output", help="Folder for colocation.json (default: ./aisim-output)."
            )
            parser.add_argument(
                "--overwrite", action="store_true", help="Replace the AISim outputs already in --output-dir."
            )
        parser.add_argument(
            "--format", choices=("table", "json"), default="table", help="How to print the result (default: table)."
        )


def _succeeded(command: str, result: dict[str, Any]) -> bool:
    """Whether the result is the one exit code 0 reports. The core decided it; this reads the answer."""
    if command == "plan":
        return all(packing["all_placed"] for packing in result["packings"])
    if command == "admit":
        return result["admitted"]
    return bool(result["options"])


def run_colocate_command(args: argparse.Namespace) -> int:
    """Run one ``colocate`` action and return the exit code.

    A config or curve file that cannot be read or is rejected, and an output
    directory that cannot be used, is a ``ValueError`` or an ``OSError``; the
    caller reports it as a usage error.
    """
    from .colocation import execute, load_config, report
    from .colocation.summary import format_summary

    command = args.colocate_action
    try:
        request = load_config(command, args.config)
        result = execute(request)
    except ValueError as exc:
        raise ValueError(f"{args.config}: {exc}") from exc
    except RuntimeError as exc:
        sys.stderr.write(f"aisim colocate {command} failed: {exc}\n")
        return 1
    document = report(request, result)
    # Encoded before the output directory is touched, so a failure leaves the directory as it was.
    text = json.dumps(document, indent=2, allow_nan=False)

    written = None
    if command == "plan":
        from .output import OutputDirectoryOwnership, prepare_output_directory, write_colocation_report

        # The lock is held from the directory check to the write.
        with OutputDirectoryOwnership():
            root = prepare_output_directory(args.output_dir, overwrite=args.overwrite)
            written = write_colocation_report(root, text, exclusive=True)

    if args.format == "json":
        print(text)
    else:
        print(format_summary(document))
        if written is not None:
            print(f"\nWrote {written}")
    return 0 if _succeeded(command, result) else 1
