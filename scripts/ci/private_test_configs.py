#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Supply the model configurations AISim tests with but does not distribute.

AISim distributes no model configuration: this repository and the wheel hold no copy of a model's ``config.json``
or quantization file (see ``docs/ci/release.md``). The tests and the collector still read those files from the
model configuration directory, so Full CI keeps one private copy in Actions secrets and restores it into the
checkout before the tests run::

    python scripts/ci/private_test_configs.py pack DIRECTORY --split OUTPUT
    python scripts/ci/private_test_configs.py restore --github-env
    python scripts/ci/private_test_configs.py clean

One secret holds 48 KB, less than the payload, so ``pack --split`` writes it in parts: one file per secret, named
after the secret (``AISIM_PRIVATE_TEST_CONFIGS``, ``AISIM_PRIVATE_TEST_CONFIGS_2``, ...). A restore joins the parts
in that order.

The nightly support matrix and the accuracy campaigns evaluate an installed wheel that may come from another
commit. They add the files to that wheel's own directory with ``restore --keep-existing --directory DIRECTORY``,
which never replaces a file an older wheel ships.

``private_test_configs.json`` names every file with its size and SHA-256, so a restore accepts exactly the reviewed
bytes and nothing else. The payload is those files in a tar archive, compressed with xz and encoded as base64.
Restored files are ignored by Git. They must never be committed or built into a wheel:
``check_bundled_configs.py`` rejects a source tree or a wheel that holds one, so a job restores them only after it
has installed the package and never before it builds one.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import io
import json
import lzma
import os
import sys
import tarfile
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("private_test_configs.json")
CONFIG_DIRECTORY = ROOT / "python/aisim/src/aisim_core/model_configs"
PAYLOAD_ENV = "AISIM_PRIVATE_TEST_CONFIGS"
# The secrets that hold the payload, in order. A part that the payload does not need is not set.
PAYLOAD_ENVS = (PAYLOAD_ENV, *(f"{PAYLOAD_ENV}_{number}" for number in range(2, 5)))
CONFIG_DIRECTORY_ENV = "AICONFIGURATOR_MODEL_CONFIGS_PATH"
# GitHub limits one Actions secret to 48,000 bytes after encryption, which adds 48 bytes.
SECRET_LIMIT = 48_000 - 48
# The largest unpacked archive a restore reads, so a corrupt or hostile payload cannot exhaust memory.
ARCHIVE_LIMIT = 64 * 1024 * 1024


class PrivateConfigError(ValueError):
    """The manifest, the payload or a file does not match what was reviewed."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest(path: Path | None = None) -> dict[str, dict]:
    """The reviewed files by name. A name is a plain file name: a restore never writes outside its directory."""
    document = json.loads((path or MANIFEST).read_text())
    entries: dict[str, dict] = {}
    for entry in document["files"]:
        name = entry["name"]
        if Path(name).name != name or not name.endswith(".json") or name in entries:
            raise PrivateConfigError(f"manifest names an unusable or repeated file: {name!r}")
        entries[name] = entry
    if not entries:
        raise PrivateConfigError("manifest lists no file")
    return entries


def check_file(name: str, data: bytes, entry: dict) -> None:
    if len(data) != entry["bytes"] or digest(data) != entry["sha256"]:
        raise PrivateConfigError(f"{name} differs from the reviewed file")


def encode(files: dict[str, bytes]) -> str:
    """The payload for ``files``. The archive has no timestamps or owners, so equal files give an equal payload."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(files):
            member = tarfile.TarInfo(name)
            member.size = len(files[name])
            member.mode = 0o644
            tar.addfile(member, io.BytesIO(files[name]))
    compressed = lzma.compress(archive.getvalue(), preset=9 | lzma.PRESET_EXTREME)
    return base64.b64encode(compressed).decode("ascii")


def decode(payload: str, manifest: dict[str, dict]) -> dict[str, bytes]:
    """The files in ``payload``, each one checked against the manifest. Anything else in the payload is an error."""
    try:
        compressed = base64.b64decode("".join(payload.split()), validate=True)
        archive = lzma.LZMADecompressor().decompress(compressed, max_length=ARCHIVE_LIMIT + 1)
    except (binascii.Error, lzma.LZMAError) as error:
        raise PrivateConfigError(f"payload is not base64-encoded xz data: {error}") from error
    if len(archive) > ARCHIVE_LIMIT:
        raise PrivateConfigError("payload unpacks to more than the archive limit")
    files: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            for member in tar:
                if not member.isfile() or member.name not in manifest or member.name in files:
                    raise PrivateConfigError(f"payload holds an unexpected entry: {member.name!r}")
                data = tar.extractfile(member).read()
                check_file(member.name, data, manifest[member.name])
                files[member.name] = data
    except tarfile.TarError as error:
        raise PrivateConfigError(f"payload is not a tar archive: {error}") from error
    if missing := sorted(manifest.keys() - files.keys()):
        raise PrivateConfigError("payload lacks reviewed files: " + ", ".join(missing))
    return files


def pack(source: Path, manifest_path: Path | None = None, *, update_manifest: bool = False) -> str:
    """The payload for the manifest's files as found in ``source``.

    ``update_manifest`` records the size and SHA-256 of each listed file first. Use it when a file is added or
    replaced; the manifest change is then what a reviewer approves.
    """
    manifest_path = manifest_path or MANIFEST
    document = json.loads(manifest_path.read_text())
    files = {entry["name"]: (source / entry["name"]).read_bytes() for entry in document["files"]}
    if update_manifest:
        for entry in document["files"]:
            entry["bytes"] = len(files[entry["name"]])
            entry["sha256"] = digest(files[entry["name"]])
        document["files"].sort(key=lambda entry: entry["name"])
        manifest_path.write_text(json.dumps(document, indent=2) + "\n")
    manifest = load_manifest(manifest_path)
    for name, data in files.items():
        check_file(name, data, manifest[name])
    payload = encode(files)
    if len(payload) > SECRET_LIMIT * len(PAYLOAD_ENVS):
        raise PrivateConfigError(
            f"payload is {len(payload)} bytes; {len(PAYLOAD_ENVS)} Actions secrets hold "
            f"{SECRET_LIMIT * len(PAYLOAD_ENVS)}. Add a secret name to PAYLOAD_ENVS and to the workflows."
        )
    return payload


def split(payload: str) -> dict[str, str]:
    """The payload in parts of at most one secret each, by the name of the secret that holds the part."""
    parts = [payload[start : start + SECRET_LIMIT] for start in range(0, len(payload), SECRET_LIMIT)]
    return dict(zip(PAYLOAD_ENVS, parts, strict=False))


def join(environment: Mapping[str, str]) -> str:
    """The payload from its parts in ``environment``; empty when no part is set.

    A part may follow only parts that are set: joining across a gap would give a payload that is not the reviewed
    one, and the error would not say why.
    """
    parts = ["".join(environment.get(name, "").split()) for name in PAYLOAD_ENVS]
    count = sum(1 for part in parts if part)
    if any(parts[count:]):
        missing = PAYLOAD_ENVS[parts.index("")]
        raise PrivateConfigError(f"payload part {missing} is missing or empty, but a later part is set")
    return "".join(parts)


def restore(
    payload: str,
    directory: Path = CONFIG_DIRECTORY,
    manifest_path: Path | None = None,
    *,
    keep_existing: bool = False,
) -> list[Path]:
    """Write the payload's files into ``directory`` and return the paths written.

    With ``keep_existing`` a file that ``directory`` already holds stays as it is, so a wheel that still ships its
    own copy is evaluated with that copy.
    """
    files = decode(payload, load_manifest(manifest_path))
    # Neither a checkout nor a wheel has the directory, since neither holds a configuration; the package that
    # owns it must exist.
    if not directory.parent.is_dir():
        raise PrivateConfigError(f"model configuration directory has no parent package: {directory}")
    directory.mkdir(exist_ok=True)
    written = []
    for name, data in sorted(files.items()):
        path = directory / name
        if keep_existing and path.exists():
            continue
        path.write_bytes(data)
        written.append(path)
    return written


def clean(directory: Path = CONFIG_DIRECTORY, manifest_path: Path | None = None) -> list[Path]:
    """Remove every restored file from ``directory``, and the directory once it is empty; return the removed files."""
    removed = []
    for name in sorted(load_manifest(manifest_path)):
        path = directory / name
        if path.is_file():
            path.unlink()
            removed.append(path)
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    pack_parser = commands.add_parser("pack", help="print the payload for the files in a directory")
    pack_parser.add_argument("source", type=Path, help="directory that holds every file the manifest names")
    pack_parser.add_argument(
        "--update-manifest", action="store_true", help="record each file's size and SHA-256 in the manifest first"
    )
    pack_parser.add_argument(
        "--split",
        type=Path,
        metavar="DIRECTORY",
        help="write one file per secret, named after it, and print no payload",
    )

    restore_parser = commands.add_parser("restore", help="write the files into the model configuration directory")
    restore_parser.add_argument("--directory", type=Path, default=CONFIG_DIRECTORY)
    restore_parser.add_argument(
        "--payload-file", type=Path, help=f"read the whole payload from a file, not from ${PAYLOAD_ENV} and its parts"
    )
    restore_parser.add_argument("--require", action="store_true", help="fail when there is no payload")
    restore_parser.add_argument(
        "--keep-existing", action="store_true", help="leave a file that the directory already holds as it is"
    )
    restore_parser.add_argument(
        "--github-env", action="store_true", help=f"export {CONFIG_DIRECTORY_ENV} to the following steps of the job"
    )

    clean_parser = commands.add_parser("clean", help="remove the restored files")
    clean_parser.add_argument("--directory", type=Path, default=CONFIG_DIRECTORY)

    args = parser.parse_args(argv)
    try:
        if args.command == "pack":
            payload = pack(args.source, update_manifest=args.update_manifest)
            if args.split is None:
                print(payload)
                return 0
            args.split.mkdir(parents=True, exist_ok=True)
            parts = split(payload)
            for name, part in parts.items():
                (args.split / name).write_text(part)
                print(f"{name}: {len(part)} bytes")
            if unused := PAYLOAD_ENVS[len(parts) :]:
                print("not needed; delete the secret if it exists: " + ", ".join(unused))
            return 0
        if args.command == "clean":
            print(f"removed {len(clean(args.directory))} private test configurations from {args.directory}")
            return 0
        payload = args.payload_file.read_text() if args.payload_file else join(os.environ)
        if not payload.strip():
            if args.require:
                print(f"no payload: the {PAYLOAD_ENV} secrets are missing or empty", file=sys.stderr)
                return 1
            print("no private test configurations supplied; tests that need one are skipped")
            return 0
        written = restore(payload, args.directory, keep_existing=args.keep_existing)
        if args.github_env:
            with open(os.environ["GITHUB_ENV"], "a") as github_env:
                github_env.write(f"{CONFIG_DIRECTORY_ENV}={args.directory.resolve()}\n")
        print(f"restored {len(written)} private test configurations")
        return 0
    except (PrivateConfigError, OSError, KeyError) as error:
        print(f"private test configurations: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
