# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Look up AISim model sources or preview tests for changes in this checkout."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SDK = "python/aisim/src/aisim_core/sdk"
MODELS = f"{SDK}/models"
UNITS = "python/aisim/tests/unit/sdk"
RUST = "crates/core/src/perfmodel"
PARITY = [f"crates/core/parity_tests/perfmodel/test_{kind}_parity.py" for kind in ("engine_step", "compile_engine")]
BINDINGS = "crates/core/src/python.rs"
SAFE_PATH = re.compile(r"[\w./-]+", re.ASCII)


def key(text: str) -> str:
    return re.sub("[^a-z0-9]", "", text.lower())


def registrations(root: Path) -> dict[str, str]:
    """Read string literals only. Importing the SDK would require a native build."""
    tree = ast.parse((root / SDK / "common.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "ARCHITECTURE_TO_MODEL_FAMILY" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return {}


def model_sources(root: Path, model: str, backend: str = "") -> dict:
    """Find direct matches first, then fall back to names in the module's opening line."""
    query = key(model.rsplit("/", 1)[-1])
    registry = registrations(root)
    direct = set()
    aliases = set()
    families = {}
    for file in sorted((root / MODELS).glob("*.py")):
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=file.name)
        names = {
            arg.value
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            for dec in node.decorator_list
            if isinstance(dec, ast.Call)
            if isinstance(dec.func, ast.Name) and dec.func.id == "register_model"
            for arg in dec.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        }
        families[file.stem] = names
        ids = {file.stem, *names, *(arch for arch, family in registry.items() if family in names)}
        if query and query in {key(name) for name in ids}:
            direct.add(file.stem)
        heading = (ast.get_docstring(tree) or "").partition("\n")[0]
        if len(query) >= 4 and query in key(heading):
            aliases.add(file.stem)

    stems = direct or aliases
    if backend:
        for name in list(stems):
            stems.update(other for other in families if key(other) == key(name + backend))
    found = sorted({name for stem in stems for name in families[stem]})
    tests = sorted(
        {
            path.relative_to(root).as_posix()
            for stem in stems
            for path in (root / UNITS / "models").glob(f"test_{stem}*.py")
        }
    )
    return {
        "sdk_models": [f"{MODELS}/{s}.py" for s in sorted(stems)],
        "families": found,
        "architectures": sorted(arch for arch, family in registry.items() if family in found),
        "sdk_tests": tests,
    }


def locate(root: Path, model: str, backend: str) -> dict:
    result = model_sources(root, model, backend)
    terms = {
        key(s) for s in [model.rsplit("/", 1)[-1], *result["families"], *result["architectures"]] if len(key(s)) >= 4
    }
    rust = []
    if result["sdk_models"]:
        for path in sorted((root / RUST).rglob("*.rs")):
            text = key(path.read_text(encoding="utf-8"))
            if any(t in text for t in terms) or any(
                t.startswith(key(path.stem)) and len(key(path.stem)) >= 5 for t in terms
            ):
                rust.append(path.relative_to(root).as_posix())
    return {
        "ok": bool(result["sdk_models"]),
        "backend_hint": backend,
        "note": "Source matches only. Verify backend dispatch and measured coverage separately."
        if result["sdk_models"]
        else "No SDK match. Try a registered family, architecture or module name.",
        **result,
        "rust_candidates": rust,
    }


def changed(root: Path, base: str) -> tuple[str, list[str]]:
    def git(*args: str) -> bytes:
        return subprocess.check_output(
            ["git", "-c", "core.fsmonitor=false", *args], cwd=root, stderr=subprocess.DEVNULL
        )

    revision = git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").decode("ascii").strip()
    ancestor = git("merge-base", revision, "HEAD").decode("ascii").strip()
    paths = git("diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--name-only", "-z", ancestor, "--")
    paths += git("ls-files", "--others", "--exclude-standard", "-z", "--")
    return ancestor, sorted({os.fsdecode(p) for p in paths.split(b"\0") if p})


def safe_file(root: Path, name: str) -> bool:
    path = root / name
    return bool(
        SAFE_PATH.fullmatch(name)
        and not Path(name).is_absolute()
        and ".." not in Path(name).parts
        and path.is_file()
        and path.resolve() == path
    )


def test_plan(root: Path, paths: list[str]) -> dict:
    """Only schedule known tools with fixed options and checked relative file arguments."""
    python = set()
    docs = set()
    missing = set()
    unmapped = []
    rust = False
    for name in paths:
        file = Path(name)
        if not SAFE_PATH.fullmatch(name):
            unmapped.append(name)
        elif name.startswith(f"{RUST}/") and file.suffix == ".rs":
            rust = True
            python.update(PARITY)
            if file.parent.name == "operators":
                python.update(model_sources(root, file.stem)["sdk_tests"])
        elif name == BINDINGS:
            python.update(PARITY)
        elif name.startswith(f"{MODELS}/") and file.suffix == ".py":
            tests = model_sources(root, file.stem)["sdk_tests"]
            if not tests:
                unmapped.append(name)
            python.update(tests)
            python.update(PARITY)
        elif name == f"{SDK}/memory/kv_cache.py":
            python.update(PARITY)
            python.add(f"{UNITS}/test_kv_cache_budget_semantics.py")
        elif name.startswith((f"{UNITS}/", "crates/core/parity_tests/perfmodel/")) and file.match("test_*.py"):
            python.add(name)
        elif name.startswith("docs/") and file.suffix == ".md":
            docs.add(name)
        else:
            unmapped.append(name)

    commands = []
    cargo = ["cargo", "test", "--locked", "--offline", "-p", "aisim-core", "--lib"]
    if rust:
        commands.append(cargo)
    if BINDINGS in paths:
        commands.append([*cargo, "--features", "embed-python", "python::tests::"])
    if python:
        commands.append(["python", "-m", "pytest", "-rs", "--", *sorted(python)])
    if docs:
        checker = "scripts/ci/check_documentation_links.py"
        commands.append(["python", checker, *sorted(docs)])
        if not safe_file(root, checker):
            missing.add(checker)
    missing.update(name for name in python | docs if not safe_file(root, name))
    return {
        "ok": bool(commands) and not missing and not unmapped,
        "changed": paths,
        "commands": commands,
        "missing_or_unsafe": sorted(missing),
        "unmapped": unmapped,
    }


def execute(root: Path, plan: dict) -> int:
    for argv in plan["commands"]:
        command = [sys.executable, *argv[1:]] if argv[0] == "python" else argv
        result = subprocess.run(command, cwd=root, stdout=sys.stderr)
        if result.returncode:
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lookup = commands.add_parser("locate", help="find model sources without importing AISim")
    lookup.add_argument("--model", required=True)
    lookup.add_argument("--backend", default="", help="also look for a backend-specific SDK module")
    tests = commands.add_parser("test", help="preview tests for the current checkout")
    tests.add_argument("--changed", action="store_true", required=True)
    tests.add_argument("--base", default="origin/main")
    tests.add_argument("--run", action="store_true", help="execute a complete plan in a trusted checkout")
    for command in (lookup, tests):
        command.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "locate":
            result = locate(ROOT, args.model, args.backend)
        else:
            ancestor, paths = changed(ROOT, args.base)
            result = {"merge_base": ancestor, **test_plan(ROOT, paths)}
            if not paths:
                result["note"] = "No changed files found."
            elif not result["ok"]:
                result["note"] = "Incomplete plan. Review missing or unmapped files manually."
    except subprocess.CalledProcessError:
        result = {"ok": False, "note": "Git comparison failed. Check the checkout, base revision and common history."}
    except (OSError, SyntaxError, ValueError) as error:
        result = {"ok": False, "note": f"Cannot inspect the checkout ({type(error).__name__})."}

    if args.command == "test":
        result["execution"] = "preview"
        if args.run and not result["ok"]:
            result["execution"] = "blocked"
        elif args.run:
            try:
                result["ok"] = execute(ROOT, result) == 0
            except OSError:
                result["ok"] = False
                result["note"] = "Could not start a test tool. Check the development environment."
            result["execution"] = "passed" if result["ok"] else "failed"
    if args.json:
        print(json.dumps(result), flush=True)
    else:
        for name, values in result.items():
            if name == "commands":
                for command in values:
                    print(shlex.join(command))
            elif values and name != "ok":
                print(name, json.dumps(values))
        sys.stdout.flush()
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
