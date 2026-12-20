# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One dataset-tree validator for the public dataset and its private mirror (DEP #435, Phase 7).

``ai-dynamo/aisim-data-internal`` has the same layout and schemas as the public
dataset, so its CI runs exactly this function, from a pinned checkout of this
repository. There is no separate "internal" rule set: a tree the public CI would
reject fails the mirror CI for the same reason.

Two profiles exist and differ only in what the *public* repository additionally
forbids:

* ``mirror``  structure, identity, integrity, schema and catalog checks. Sensitive
  content (unredacted logs, run URLs, image digests) is allowed.
* ``public``  everything in ``mirror`` plus the publication rules in
  :mod:`aisim_core.data.redaction`, and no ``mirror/`` control directory.

Both profiles separate the installed ``.github/workflows/validate.yml`` from
dataset payloads. This exact repository infrastructure path is reviewed as code,
never loaded as data, and still must not be a symlink. The exact paths in
``METADATA_FILES`` cover the dataset card, governance and attribution documents,
and ``.gitattributes``. Each must be UTF-8 text of at most 4 MiB, pass content
checks and, in the public profile, pass disclosure scanning. Candidate hygiene
does not permit contributors to change these repository files.

JSON and YAML are parsed whole, so each file must fit ``max_json_bytes`` (4 MiB).
One exception covers measured samples stored as JSON: a file under ``data/fpm/``
may reach ``max_payload_json_bytes`` if every owner is a verified FPM manifest
using a role in ``LARGE_JSON_ROLES``. It gets the same integrity, strict-parse and
disclosure checks as a small file. Indexes, manifests and every other document
keep the 4 MiB limit.

``aisim-infx-cache`` is a separate private cache that is never promoted
(:data:`NEVER_PROMOTED`). It uses the same E2E layout, so it can be validated with
``repo=INFX_CACHE_REPO``.

Nothing here touches the network. The report carries a validator fingerprint (the
hash of every generated schema snapshot plus :data:`VALIDATOR_VERSION`), so a CI
log shows which rule set judged the tree.

CLI: ``python -m aisim_core.data.mirror validate --root DIR [--repo ID]
[--profile mirror|public]``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
from pydantic import ValidationError

from aisim_core.data import (
    Artifact,
    CategoryIndex,
    DatasetIndex,
    Entry,
    Manifest,
    _check_manifest,
    _check_manifest_fields,
    _file,
    _verify,
    configuration_id,
)
from aisim_core.data.catalog import CATALOG_DIR, COVERAGE_FILE, _write, build_catalog, catalog_files, known_system_specs
from aisim_core.data.e2e import SNAPSHOT_SCHEMA, load_e2e, read_snapshot, verify_snapshot_members
from aisim_core.data.eval import TIER_RANK, load_record, record_dir, record_paths
from aisim_core.data.evidence import EVIDENCE_ROOT, check_evidence
from aisim_core.data.fpm_layout import PHYSICAL_PREFIX, storage_path
from aisim_core.data.fpm_library import LARGE_JSON_ROLES
from aisim_core.data.hygiene import (
    MANIFEST_SUFFIXES,
    CandidateFile,
    CandidatePolicy,
    Finding,
    bounded_json_bytes,
    check_content,
    check_listing,
    checked_path,
    is_snapshot_path,
    json_sidecar_value,
)
from aisim_core.data.loaders import LoaderError
from aisim_core.data.names_check import _is_aisim_envelope
from aisim_core.data.schemas import check_snapshots, render_all

VALIDATOR_VERSION = "38"
INTERNAL_REPO = "ai-dynamo/aisim-data-internal"
INFX_CACHE_REPO = "ai-dynamo/aisim-infx-cache"
# Never a promotion source: private caches whose terms forbid public export.
NEVER_PROMOTED = frozenset({INFX_CACHE_REPO})
MIRROR_CONTROL_DIR = "mirror"  # private-only control files; absent from the public layout
DATA_ROOTS = ("catalog/", "eval/", "data/", "systems/")
ROOT_METADATA_FILES = frozenset(
    {
        ".gitattributes",
        "AGENTS.md",
        "CODE_OF_CONDUCT.md",
        "COMPLIANCE.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "README.md",
        "SECURITY.md",
        "THIRD_PARTY_NOTICES.md",
    }
)
# Only the reviewed attribution document is metadata. Other files under docs/ still go through the payload rules.
METADATA_FILES = ROOT_METADATA_FILES | {"docs/dsv41-pr304.md"}
REPOSITORY_FILES = METADATA_FILES | {".github/workflows/validate.yml"}
MAX_METADATA_BYTES = 4 * 1024 * 1024
OP_YAML_SIDECARS = {
    "collection_meta.yaml": ("collection-meta", "aisim-collection-meta/v"),
    "reuse.yaml": ("reuse-declaration", "aisim-reuse-declaration/v"),
}
Profile = Literal["mirror", "public"]


def validator_fingerprint() -> str:
    """Hash of the rule set: validator version plus every generated schema snapshot."""
    digest = hashlib.sha256(VALIDATOR_VERSION.encode())
    for name, text in sorted(render_all().items()):
        digest.update(name.encode())
        digest.update(text.encode())
    return digest.hexdigest()


@dataclass
class TreeReport:
    repo: str | None
    profile: str
    fingerprint: str = field(default_factory=validator_fingerprint)
    files: int = 0
    configurations: int = 0
    eval_records: int = 0
    findings: list[Finding] = field(default_factory=list)
    manifests: dict[str, Manifest] = field(default_factory=dict, repr=False)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(self, code: str, message: str, path: str | None = None, severity: str = "error") -> None:
        self.findings.append(Finding(code, message, path, severity))  # type: ignore[arg-type]

    def to_json(self) -> dict:
        return {
            "repo": self.repo,
            "profile": self.profile,
            "validator_fingerprint": self.fingerprint,
            "ok": self.ok,
            "files": self.files,
            "configurations": self.configurations,
            "eval_records": self.eval_records,
            "findings": [vars(f) for f in self.findings],
        }


def _tree_policy(extra_roots: tuple[str, ...]) -> CandidatePolicy:
    # Whole-tree limits are the host's business; candidate size limits stay in hygiene.
    return CandidatePolicy(
        max_files=10**9,
        max_total_bytes=1 << 62,
        max_file_bytes=1 << 40,
        allowed_roots=DATA_ROOTS + extra_roots,
        allowed_suffixes=frozenset({".parquet", ".json", ".gz", ".yaml"}),
    )


_CARD_OPENING = re.compile(r"\s*---[ \t]*(?:\r\n|\n|\r|\Z)")
# The Hub's closing delimiter: an unindented ``---`` alone on its line (an indented one is YAML block-scalar text).
_CARD_CLOSING = re.compile(r"(?:^|(?<=[\r\n]))---(?=\r\n|\n|\Z)")


def _card_front_matter(text: str) -> str | None:
    """The YAML front matter of a dataset card, with the Hub parser's delimiter rules; None without any.

    Leading whitespace may precede the opening ``---``. Raises ``ValueError`` for an opening delimiter with no
    closing one, so a card never hides metadata from the structured scan.
    """
    opening = _CARD_OPENING.match(text)
    if opening is None:
        return None
    rest = text[opening.end() :]
    closing = _CARD_CLOSING.search(rest)
    if closing is None:
        raise ValueError("dataset card front matter has no closing delimiter")
    return rest[: closing.start()]


def _check_repository_metadata(root: Path, tree: list[CandidateFile], profile: Profile, report: TreeReport) -> None:
    for file in tree:
        if file.path not in METADATA_FILES:
            continue
        if file.size > MAX_METADATA_BYTES:
            report.add("metadata-too-large", f"repository metadata exceeds {MAX_METADATA_BYTES} bytes", file.path)
            continue
        try:
            data = (root / file.path).read_bytes()
        except OSError as exc:
            report.add("metadata-unreadable", str(exc).splitlines()[0], file.path)
            continue
        report.findings.extend(check_content(_tree_policy(()), file, data))
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            report.add("metadata-invalid", "repository metadata must be UTF-8 text", file.path)
            continue
        if profile == "public":
            from aisim_core.data.redaction import DEFAULT_POLICY, scan_value, scan_yaml

            report.findings.extend(scan_value(text, DEFAULT_POLICY, file.path, "repository metadata"))
            try:
                front_matter = _card_front_matter(text) if file.path == "README.md" else None
                if front_matter is not None:
                    report.findings.extend(
                        scan_yaml(front_matter.encode(), DEFAULT_POLICY, file.path, "dataset card front matter")
                    )
            except ValueError as exc:
                report.add("metadata-invalid", str(exc).splitlines()[0], file.path)


def list_tree(root: Path) -> list[CandidateFile]:
    """Every file under ``root`` (symlinks are listed, never followed), skipping ``.git``."""
    out = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel == ".git" or rel.startswith(".git/") or (path.is_dir() and not path.is_symlink()):
            continue
        out.append(CandidateFile(rel, 0 if path.is_symlink() else path.stat().st_size, is_symlink=path.is_symlink()))
    return out


def _read_document(path: Path, model):
    """Read bounded, unambiguous index or manifest bytes before using their declarations."""
    return _parse_document(bounded_json_bytes(path), model)


def _parse_document(data: bytes, model):
    json_sidecar_value(data)
    return model.model_validate_json(data)


def _check_manifest_any(root: Path, rel: str, category: str, manifest: Manifest):
    """Check a pinned, strictly parsed manifest against its category's artifact contract."""
    if category == "e2e":
        return load_e2e(root, rel).manifest
    if category in ("op-latency", "fpm"):
        return _check_manifest(root, manifest)
    if category == "host-cost":
        from aisim_core.data.host_cost import check_entry

        return check_entry(root, rel)
    if manifest.configuration_id != configuration_id(manifest.category, manifest.purpose, manifest.identity):
        raise ValueError("configuration identity hash mismatch")
    for artifact in manifest.artifacts:
        _verify(root, artifact)
    return manifest


def _check_index_identity(category: str, entry: Entry, manifest: Manifest) -> None:
    if (manifest.category, manifest.configuration_id, manifest.identity, manifest.purpose) != (
        category,
        entry.configuration_id,
        entry.identity,
        entry.purpose,
    ):
        raise ValueError("catalog and manifest identity mismatch")


def _is_payload_path(path: str) -> bool:
    return (
        path.startswith(PHYSICAL_PREFIX)
        and path.lower().endswith(".json")
        and not path.endswith(MANIFEST_SUFFIXES)
        and not is_snapshot_path(path)
    )


def _large_json_payloads(
    root: Path,
    manifests: Mapping[str, Manifest],
    category_roots: Mapping[str, str],
    documents: set[str],
    available: set[str],
    oversized: set[str] | frozenset[str],
    *,
    verified_owners: set[str],
    document_pins: dict[str, tuple[int, str]] | None = None,
) -> dict[str, tuple[int, str]]:
    """Return size and digest pins for the payloads allowed by every declaration."""
    if not oversized:
        return {}
    payloads: set[str] = set()
    owners = {storage_path(rel, category_roots) for rel in manifests}
    restricted = documents | owners
    pins: dict[str, tuple[int, str]] = {}

    def classify(manifest: Manifest, *, can_grant: bool) -> None:
        valid_owner = manifest.category == "fpm"
        if valid_owner:
            # Standalone disclosure can receive a provenance-only owner without an index or library check.
            try:
                _check_manifest_fields(manifest)
            except ValueError:
                valid_owner = False
        for artifact in manifest.artifacts:
            path = storage_path(artifact.path, category_roots)
            if path not in oversized:
                continue
            # A second owner must name the same verified bytes, including through a legacy key.
            pin = (artifact.bytes, artifact.sha256)
            if (
                pins.setdefault(path, pin) != pin
                or not valid_owner
                or artifact.format != "json"
                or artifact.role not in LARGE_JSON_ROLES
            ):
                restricted.add(path)
            elif can_grant:
                payloads.add(path)

    for rel, manifest in manifests.items():
        classify(manifest, can_grant=storage_path(rel, category_roots) in verified_owners)
    if payloads - restricted:
        # Publication discovers conventional names too. An unindexed owner can narrow an existing
        # exception, but cannot authorize a large payload that no verified owner declared.
        for rel in available:
            if not rel.endswith(MANIFEST_SUFFIXES) or rel in owners:
                continue
            try:
                data = bounded_json_bytes(checked_path(root, rel))
                # Even a legacy file could be replaced by a restrictive owner before the content pass.
                if document_pins is not None:
                    document_pins.setdefault(rel, (len(data), hashlib.sha256(data).hexdigest()))
                value = json_sidecar_value(data)
                # Ignore legacy files, but require a supported version for every AISim manifest.
                if not _is_aisim_envelope(value):
                    continue
                owner = Manifest.model_validate_json(data)
            except (OSError, ValueError, RecursionError):
                return {}  # An unreadable owner could restrict any shared payload.
            classify(owner, can_grant=False)
    return {path: pins[path] for path in payloads - restricted}


def _check_indexes(
    root: Path,
    report: TreeReport,
    declared: set[str],
    eligible: set[str],
    oversized: frozenset[str] = frozenset(),
    *,
    document_pins: dict[str, tuple[int, str]],
) -> tuple[dict[str, Manifest], dict[str, tuple[int, str]], bool]:
    """Return manifests, eligible JSON payload pins, and whether all indexes were verified and parsed.

    Indexed documents are reserved even when their validation fails; another entry cannot turn a manifest
    into an oversized payload. Resolve every reference by the same catalog rule as the manifest readers.
    """
    index_rel = f"{CATALOG_DIR}/dataset.json"
    if not (root / index_rel).is_file():
        report.add("dataset-index-missing", "catalog/dataset.json is missing", index_rel)
        return {}, {}, False
    try:
        data = bounded_json_bytes(checked_path(root, index_rel))
        dataset = _parse_document(data, DatasetIndex)
    except (OSError, ValueError, RecursionError) as exc:
        report.add("document-invalid", f"DatasetIndex: {str(exc).splitlines()[0]}", index_rel)
        return {}, {}, False
    # When granting a larger limit, retain the exact declarations that justified it.
    if oversized:
        document_pins[index_rel] = (len(data), hashlib.sha256(data).hexdigest())
    if report.repo is not None and dataset.dataset_id != report.repo:
        report.add("dataset-id-mismatch", f"dataset_id {dataset.dataset_id!r} is not {report.repo!r}", index_rel)
    declared.add(index_rel)
    manifests: dict[str, Manifest] = {}
    category_roots = {name: ref.root for name, ref in dataset.categories.items()}
    documents = {index_rel}
    indexes_valid = True
    owners_known = True
    invalid_payloads: set[str] = set()
    for category, ref in dataset.categories.items():
        index_path = storage_path(ref.index.path, category_roots)
        documents.add(index_path)
        try:
            if index_path not in eligible:
                raise ValueError("category index must be a listed dataset payload file")
            try:
                data = bounded_json_bytes(checked_path(root, index_path))
            except ValueError as exc:
                report.add("document-invalid", f"CategoryIndex: {str(exc).splitlines()[0]}", index_path)
                indexes_valid = False
                continue
            _verify(root, ref.index, data=data)
            if oversized:
                document_pins[index_path] = (ref.index.bytes, ref.index.sha256)
        except (ValueError, OSError) as exc:
            report.add("index-integrity", str(exc), ref.index.path)
            indexes_valid = False
            continue
        declared.add(index_path)
        try:
            entries = _parse_document(data, CategoryIndex)
        except (ValueError, RecursionError) as exc:
            report.add("document-invalid", f"CategoryIndex: {str(exc).splitlines()[0]}", index_path)
            indexes_valid = False
            continue
        if entries.category != category:
            report.add("index-category", "category index identity mismatch", ref.index.path)
            indexes_valid = False
        declarations: dict[str, tuple] = {}

        def check_declaration(artifact: Artifact) -> None:
            path = storage_path(artifact.path, category_roots)
            # Match fetch._Planner._add, including aliases too small to need the FPM size exception.
            fields = (artifact.sha256, artifact.bytes, artifact.format, artifact.artifact_schema, artifact.rows)
            if declarations.setdefault(path, fields) != fields:
                raise ValueError(f"conflicting digests or verification fields for {path}")

        check_declaration(ref.index)
        for artifact in entries.support:  # files every selection of the category needs, pinned by this index
            artifact_path = storage_path(artifact.path, category_roots)
            documents.add(artifact_path)
            try:
                if artifact_path not in eligible:
                    raise ValueError(f"support artifact {artifact.path} must be a listed dataset payload file")
                check_declaration(artifact)
                _verify(root, artifact)
            except (ValueError, OSError) as exc:
                report.add("index-integrity", str(exc).splitlines()[0], artifact.path)
                continue
            declared.add(artifact_path)
        seen: set[str] = set()
        for entry in entries.entries:
            path = storage_path(entry.manifest.path, category_roots)
            documents.add(path)
            if entry.configuration_id in seen:
                report.add("duplicate-configuration", entry.configuration_id, path)
            seen.add(entry.configuration_id)
            owner = None
            try:
                if path not in eligible:
                    raise ValueError("manifest must be a listed dataset payload file")
                if category == "host-cost" and path != entry.manifest.path:
                    raise ValueError("host-cost manifest must use a physical path in the category index")
                if path in oversized or entry.manifest.bytes > CandidatePolicy().max_json_bytes:
                    raise ValueError("manifest exceeds the structured-content size limit")
                check_declaration(entry.manifest)
                data = bounded_json_bytes(checked_path(root, path))
                _verify(root, entry.manifest, data=data)
                if oversized:
                    document_pins[path] = (entry.manifest.bytes, entry.manifest.sha256)
                owner = _parse_document(data, Manifest)
                manifest = _check_manifest_any(root, path, category, owner)
                if manifest != owner:
                    raise ValueError("category loader returned a different manifest from the pinned owner")
                _check_index_identity(category, entry, manifest)
                for artifact in manifest.artifacts:
                    if storage_path(artifact.path, category_roots) not in eligible:
                        raise ValueError(f"artifact {artifact.path} must be a listed dataset payload file")
                    check_declaration(artifact)
            except (ValueError, LoaderError, ValidationError, OSError, RecursionError) as exc:
                report.add("manifest-invalid", str(exc).splitlines()[0], path)
                # An unknown owner could restrict any payload. Once its pinned declarations are
                # known, an artifact failure can only disqualify files declared by that owner.
                if owner is None:
                    owners_known = False
                elif oversized:
                    invalid_payloads.update(storage_path(a.path, category_roots) for a in owner.artifacts)
                continue
            manifests[path] = manifest
            report.configurations += 1
            declared.add(path)
            declared.update(storage_path(a.path, category_roots) for a in manifest.artifacts)
    payloads = {}
    if indexes_valid and owners_known:
        payloads = _large_json_payloads(
            root,
            manifests,
            category_roots,
            documents | invalid_payloads,
            eligible,
            oversized,
            verified_owners=set(manifests),
            document_pins=document_pins,
        )
    return manifests, payloads, indexes_valid


def _check_eval(root: Path, report: TreeReport, declared: set[str]) -> None:
    eval_root = root / "eval"
    if not eval_root.is_dir():
        return
    verified = {}
    for path in record_paths(eval_root, recursive=True):
        rel = path.relative_to(root).as_posix()
        try:
            record = load_record(path)
            expected = record_dir(root, record.truth.identity)
            if path.parent != expected:
                raise ValueError(f"record is not at its identity path {expected.relative_to(root).as_posix()}")
            for artifact in record.truth.artifacts:
                _verify(path.parent, artifact)
                declared.add((path.parent / artifact.path).relative_to(root).as_posix())
            for artifact in record.findings:
                _verify(path.parent, artifact)
                declared.add((path.parent / artifact.path).relative_to(root).as_posix())
        except (ValueError, ValidationError, OSError) as exc:
            report.add("eval-record-invalid", str(exc).splitlines()[0], rel)
            continue
        verified[(path.parent, record.record_id)] = (rel, record)
        declared.add(rel)
        report.eval_records += 1
    successors: dict[tuple[Path, str], list[tuple[str, str]]] = {}
    for (directory, _), (rel, record) in verified.items():
        if record.supersedes is not None and (directory, record.supersedes) not in verified:
            report.add("eval-predecessor-missing", "superseded record must be verified in the same directory", rel)
        elif record.supersedes is not None:
            # The successor hides its predecessor from the current view, so it must not rank below it (attest
            # enforces the same order). A same-tier retry and an upgrade stay valid.
            _, predecessor = verified[(directory, record.supersedes)]
            if TIER_RANK[record.tier] < TIER_RANK[predecessor.tier]:
                report.add(
                    "eval-tier-downgrade",
                    f"a {record.tier} record cannot supersede the {predecessor.tier} record {predecessor.record_id}",
                    rel,
                )
        if record.supersedes is not None:
            successors.setdefault((directory, record.supersedes), []).append((rel, record.record_id))
    # Two branches can each publish a valid successor of one record and then merge: both files stay, because their
    # names differ, and the catalog would count the same evaluation twice. A linear history has one per record.
    for (_, predecessor), found in successors.items():
        if len(found) > 1:
            ids = ", ".join(sorted(record_id for _, record_id in found))
            for rel, _ in sorted(found):
                report.add("eval-competing-successors", f"record {predecessor} has competing successors: {ids}", rel)


def snapshot_documents(root: Path, paths: Iterable[str]) -> set[str]:
    """Find snapshot schemas, preserving custom filenames without misclassifying JSON sidecars."""
    category_roots = {}
    index_path = root / CATALOG_DIR / "dataset.json"
    if index_path.is_file():
        try:
            dataset = _read_document(index_path, DatasetIndex)
            category_roots = {name: ref.root for name, ref in dataset.categories.items()}
        except (OSError, ValueError, RecursionError):
            return set()  # The index checks report an invalid layout; no snapshot can be resolved safely.
    found = set()
    for rel in paths:
        if not rel.startswith("data/") or Path(rel).suffix.lower() != ".json":
            continue
        # Snapshot readers resolve legacy FPM keys. Credit only the physical document they actually read,
        # leaving a second on-disk file at the logical key to its own checks (or the orphan-file gate).
        rel = storage_path(rel, category_roots)
        if is_snapshot_path(rel):
            found.add(rel)  # a malformed document at the conventional path must fail validation too
            continue
        try:
            limit = CandidatePolicy().max_json_bytes
            with checked_path(root, rel).open("rb") as handle:
                data = handle.read(limit + 1)
            if len(data) > limit:
                continue  # leave oversized sidecars to the bounded content check
            document = json.loads(data)
        except (OSError, ValueError, RecursionError):
            continue  # the content and integrity checks report unreadable or invalid JSON
        if isinstance(document, dict) and document.get("schema_version") == SNAPSHOT_SCHEMA:
            found.add(rel)
    return found


def _check_snapshots(
    root: Path, report: TreeReport, declared: set[str], manifests: dict[str, Manifest], eligible: set[str]
) -> None:
    candidates = (p.relative_to(root).as_posix() for p in (root / "data").rglob("*") if p.suffix.lower() == ".json")
    for rel in sorted(snapshot_documents(root, candidates)):
        try:
            bounded_json_bytes(checked_path(root, rel))
            # A fresh checkout only has the dataset payload: tables outside it (e.g. under .git) cannot be loaded.
            snapshot, members = read_snapshot(root, rel, payload=eligible)
            for member in members:
                physical = _file(root, member.manifest_path).relative_to(root).as_posix()
                manifest = manifests.get(physical)
                if manifest is None or manifest.configuration_id != member.configuration_id:
                    raise ValueError(f"snapshot member is not a verified configuration: {member.manifest_path}")
            verify_snapshot_members(root, members)
            verified = {rel} | {
                _file(root, a.path).relative_to(root).as_posix()
                for a in (snapshot.members, snapshot.acquisition)
                if a is not None
            }
        except (ValueError, ValidationError, OSError) as exc:
            report.add("snapshot-invalid", str(exc).splitlines()[0], rel)
            continue
        declared.update(verified)


def _check_schema_snapshots(root: Path, report: TreeReport, declared: set[str]) -> None:
    directory = root / CATALOG_DIR / "schemas"
    if not directory.is_dir():
        return
    try:
        for problem in check_snapshots(directory):
            report.add("schema-drift", problem, f"{CATALOG_DIR}/schemas")
    except (OSError, UnicodeError) as exc:
        report.add("schema-unreadable", str(exc).splitlines()[0], f"{CATALOG_DIR}/schemas")
    declared.update(p.relative_to(root).as_posix() for p in directory.glob("*.json"))


def _check_catalog_drift(root: Path, report: TreeReport, existing: list[Path]) -> None:
    if not existing:
        report.add("catalog-missing", "no catalog shards; regenerate with build_catalog", f"{CATALOG_DIR}/")
        return
    try:
        rows = build_catalog(root, write=False)
        with tempfile.TemporaryDirectory() as tmp:
            fresh = Path(tmp)
            _write(fresh, rows, known_system_specs())
            want = {p.relative_to(fresh).as_posix(): pq.read_table(p) for p in catalog_files(fresh)}
    except (ValueError, ValidationError, OSError) as exc:
        report.add("catalog-unbuildable", str(exc).splitlines()[0], f"{CATALOG_DIR}/")
        return
    have = {}
    for path in existing:
        name = path.relative_to(root).as_posix()
        try:
            have[name] = pq.read_table(path)
        except ValueError as exc:
            report.add("catalog-drift", f"invalid catalog shard: {str(exc).splitlines()[0]}", name)
        except (OSError, NotImplementedError) as exc:  # NotImplementedError: unsupported Parquet codec
            report.add("catalog-unreadable", str(exc).splitlines()[0], name)
    existing_names = {p.relative_to(root).as_posix() for p in existing}
    for name in sorted(set(want) | existing_names):
        if name not in existing_names:
            report.add("catalog-drift", "catalog shard is missing; regenerate the catalog", name)
        elif name not in want:
            report.add("catalog-drift", "stale catalog shard; regenerate the catalog", name)
        elif name in have and not want[name].equals(have[name], check_metadata=True):
            report.add("catalog-drift", "catalog shard differs from the data; regenerate the catalog", name)


def _check_file_content(
    root: Path,
    file: CandidateFile,
    policy: CandidatePolicy,
    payload_pin: tuple[int, str] | None,
    document_pin: tuple[int, str] | None,
) -> list[Finding]:
    """Recheck the bytes about to be parsed. The checkout can change after listing and verification."""
    suffix = Path(file.path).suffix.lower()
    pin = document_pin or payload_pin
    large_payload = document_pin is None and payload_pin is not None
    try:
        path = checked_path(root, file.path)
        if document_pin is not None or suffix in {".json", ".yaml"}:
            limit = policy.max_payload_json_bytes if large_payload else policy.max_json_bytes
            try:
                head = bounded_json_bytes(path, limit)
            except ValueError:
                kind = "json" if document_pin is not None else suffix[1:]
                return [Finding(f"{kind}-too-large", f"{kind.upper()} over {limit} bytes", file.path)]
            if len(head) != file.size:
                return [Finding("content-changed", "file size changed since listing", file.path)]
            if pin is not None and (len(head), hashlib.sha256(head).hexdigest()) != pin:
                message = (
                    "payload differs from the verified manifest pin"
                    if large_payload
                    else "index or manifest changed since verification"
                )
                return [Finding("hash-mismatch", message, file.path)]
            tail = head[-4:]
        else:
            with path.open("rb") as handle:
                head = handle.read(file.size if file.size <= policy.max_json_bytes else 16)
                tail = head[-4:]
                if suffix == ".parquet" and file.size > len(head):
                    handle.seek(-4, 2)
                    tail = handle.read(4)
    except (OSError, ValueError) as exc:
        return [Finding("content-unreadable", str(exc).splitlines()[0], file.path)]
    return check_content(policy, file, head, tail, allow_large_json=large_payload)


def validate_tree(
    root: str | Path,
    *,
    repo: str | None = None,
    profile: Profile = "mirror",
    allow_empty: bool = False,
) -> TreeReport:
    """Validate a dataset checkout. ``repo`` (when given) must equal ``dataset.json``'s ``dataset_id``.

    ``allow_empty`` accepts a tree with no dataset payload files, for a freshly created mirror.
    """
    if profile not in ("mirror", "public"):
        raise ValueError(f"unsupported validation profile: {profile!r}")
    root = Path(root)
    report = TreeReport(repo=repo, profile=profile)
    if not root.is_dir():
        report.add("root-missing", f"{root} is not a directory")
        return report
    tree = list_tree(root)
    # Reject the complete unsafe tree before indexes, references or redaction can read it.
    for f in tree:
        if f.is_symlink:
            report.add("symlink", "symbolic links are not allowed", f.path)
    if root.is_symlink():
        report.add("symlink", "dataset root must not be a symbolic link")
    if report.errors:
        return report
    _check_repository_metadata(root, tree, profile, report)
    listing = [
        f
        for f in tree
        if f.path not in REPOSITORY_FILES and not (profile == "mirror" and f.path.startswith(f"{MIRROR_CONTROL_DIR}/"))
    ]
    evidence: list[CandidateFile] = []
    if profile == "mirror":  # internal-only root: hash-checked blobs, never loaded; the public profile rejects it
        evidence = [f for f in listing if f.path.startswith(EVIDENCE_ROOT)]
        listing = [f for f in listing if not f.path.startswith(EVIDENCE_ROOT)]
        for f in evidence:
            if f.is_symlink:
                report.add("symlink", "symbolic links are not allowed", f.path)
    if profile == "mirror":
        control = [f for f in tree if f.path.startswith(f"{MIRROR_CONTROL_DIR}/")]
        for f in control:
            if f.is_symlink or not f.path.endswith(".json"):
                report.add("control-file", "mirror/ may hold plain .json files only", f.path)
        from aisim_core.data.redaction import LEDGER_PATH, load_ledger

        try:
            load_ledger(root)
        except (OSError, ValueError, RecursionError) as exc:
            report.add("document-invalid", f"VisibilityLedger: {str(exc).splitlines()[0]}", LEDGER_PATH)
    report.files = len(listing) + len(evidence)
    if not listing and not evidence and allow_empty:
        return report
    # Preflight before index/system loaders and catalog rebuilding consume structured data.
    # Evidence blobs are exempt, but their manifests use bounded_json_bytes.
    limits = CandidatePolicy()
    oversized = [
        file
        for file in listing
        if Path(file.path).suffix.lower() in (".json", ".yaml") and file.size > limits.max_json_bytes
    ]
    # JSON in the FPM area may be a declared sidecar or provenance artifact with the wider payload limit. Only a
    # verified manifest can say so, so these files wait for the indexes, which never parse them as documents.
    pending = frozenset(
        file.path for file in oversized if _is_payload_path(file.path) and file.size <= limits.max_payload_json_bytes
    )
    blocking = [file for file in oversized if file.path not in pending]
    for file in blocking:
        kind = Path(file.path).suffix.lower()[1:]
        report.add(f"{kind}-too-large", f"{kind.upper()} exceeds the structured-content size limit", file.path)
    if blocking:
        return report

    declared: set[str] = set()
    eligible = {f.path for f in listing if not check_listing(_tree_policy(()), [f])}
    document_pins: dict[str, tuple[int, str]] = {}
    manifests, payloads, indexes_valid = _check_indexes(
        root, report, declared, eligible, pending, document_pins=document_pins
    )
    report.manifests = manifests
    # Second half of the preflight: any other oversized JSON stops validation, as it did before the indexes loaded.
    undeclared = sorted(pending - payloads.keys())
    for path in undeclared:
        report.add(
            "json-too-large",
            "JSON exceeds the structured-content size limit and does not qualify for the FPM payload limit",
            path,
        )
    if undeclared:
        return report
    system_files = _check_system_bundles(root, report)
    declared.update(system_files)
    yaml_sidecars = {
        _file(root, artifact.path).relative_to(root).as_posix()
        for manifest in manifests.values()
        if manifest.category == "op-latency"
        for artifact in manifest.artifacts
        for name, (role, schema_prefix) in OP_YAML_SIDECARS.items()
        if Path(artifact.path).name == name
        and artifact.format == "yaml"
        and artifact.role == role
        and artifact.artifact_schema.startswith(schema_prefix)
    }
    for f in listing:
        if Path(f.path).suffix.lower() == ".yaml" and f.path not in yaml_sidecars | system_files:
            report.add("yaml-sidecar", "YAML must be a declared operation collection/reuse sidecar", f.path)
    _check_eval(root, report, declared)
    _check_snapshots(root, report, declared, manifests, eligible)
    _check_schema_snapshots(root, report, declared)
    # Catalog files are declared even when a rejected index or manifest makes rebuilding unsafe.
    coverage_rel = f"{CATALOG_DIR}/{COVERAGE_FILE}"
    if (root / coverage_rel).is_file():
        declared.add(coverage_rel)
    existing = catalog_files(root)
    declared.update(p.relative_to(root).as_posix() for p in existing)
    if indexes_valid and not any(f.code in {"index-integrity", "manifest-invalid"} for f in report.errors):
        _check_catalog_drift(root, report, existing)

    evidence_findings, _ = check_evidence(root, [f.path for f in evidence if not f.is_symlink], manifests=manifests)
    report.findings.extend(evidence_findings)

    gz_declared = {p for p in declared if p.lower().endswith(".gz")}
    for finding in check_listing(_tree_policy(()), listing):
        report.findings.append(finding)
    skip = report_paths_with_errors(report, "path-", "symlink")
    tree_policy = _tree_policy(())
    for f in listing:
        if f.is_symlink or f.path in skip:
            continue
        report.findings.extend(
            _check_file_content(root, f, tree_policy, payloads.get(f.path), document_pins.get(f.path))
        )
    for f in listing:
        if f.path.lower().endswith(".gz") and f.path not in gz_declared:
            report.add("undeclared-archive", "gzip file is not a declared provenance artifact", f.path)
        elif f.path not in declared and not f.path.lower().endswith(".gz"):
            # Unreferenced files escape the content checks, so the public profile rejects them.
            severity = "error" if profile == "public" else "warning"
            report.add("orphan-file", "file is not referenced by any manifest, index or record", f.path, severity)

    if profile == "public":
        from aisim_core.data.redaction import check_publishable

        for f in listing:
            if f.path.startswith(f"{MIRROR_CONTROL_DIR}/"):
                report.add("control-file", "mirror/ control files must not exist in the public dataset", f.path)
        report.findings.extend(check_publishable(root, [f.path for f in listing], manifests=manifests))
    return report


def _check_system_bundles(root: Path, report: TreeReport) -> set[str]:
    from aisim_core.data.hygiene import yaml_sidecar_value
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR, check_published_system, copy_filename, read_manifest

    declared = set()
    for path in sorted((root / "systems").glob("*/manifest.yaml")):
        rel = path.relative_to(root).as_posix()
        system = path.parent.name
        try:
            yaml_sidecar_value(bounded_json_bytes(checked_path(root, rel)))
            manifest = read_manifest(path)
            for entry in manifest.history:
                copy_rel = f"systems/{system}/{copy_filename(system, entry.spec_sha256)}"
                yaml_sidecar_value(bounded_json_bytes(checked_path(root, copy_rel)))
            problems = check_published_system(system, root, PACKAGED_SYSTEMS_DIR / f"{system}.yaml")
            if problems:
                raise ValueError("; ".join(problems))
        except (ValueError, OSError) as exc:
            report.add("system-spec-invalid", str(exc).splitlines()[0], rel)
            continue
        declared.add(rel)
        declared.update(f"systems/{system}/{copy_filename(system, h.spec_sha256)}" for h in manifest.history)
    return declared


def report_paths_with_errors(report: TreeReport, *prefixes: str) -> set[str]:
    return {f.path for f in report.errors if f.path and f.code.startswith(prefixes)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    val = sub.add_parser("validate", help="validate a dataset checkout")
    val.add_argument("--root", type=Path, required=True)
    val.add_argument("--repo", default=INTERNAL_REPO, help="expected dataset_id (default: the internal mirror)")
    val.add_argument("--profile", choices=("mirror", "public"), default="mirror")
    val.add_argument(
        "--allow-empty", action="store_true", help="accept a tree with no dataset payload files (new mirror)"
    )
    val.add_argument("--output", type=Path, help="write the JSON report here")
    sub.add_parser("fingerprint", help="print the validator fingerprint")
    args = parser.parse_args(argv)
    if args.command == "fingerprint":
        print(validator_fingerprint())
        return 0
    report = validate_tree(args.root, repo=args.repo, profile=args.profile, allow_empty=args.allow_empty)
    if args.output:
        args.output.write_text(json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n")
    print(f"validator {report.fingerprint[:12]} profile={report.profile} repo={report.repo}")
    for f in report.findings:
        print(f"{f.severity.upper()} {f.code} {f.path or ''}: {f.message}", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
