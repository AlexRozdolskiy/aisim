# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Promotion from ``aisim-data-internal`` to the public dataset (DEP #435, Phase 7).

Promotion is a path-identical copy of selected configuration and evaluation
directories. It never rewrites bytes: redaction happens first and is checked
(:mod:`aisim_core.data.redaction`), so what is copied is exactly what was
reviewed. The steps, all enforced by :func:`plan_promotion` and
:func:`apply_promotion`:

1. the source is a mirror, never a :data:`~aisim_core.data.mirror.NEVER_PROMOTED`
   cache (``aisim-infx-cache``), and its tree passes the shared validator;
2. every selected file is labeled ``public`` in ``mirror/visibility.json``;
3. the selection is closed: each manifest's artifacts, each evaluation record's truth
   inputs and each snapshot's members are inside the selection, so a snapshot never
   spans private and public membership;
4. the content check finds nothing to redact;
5. named reviewers, from a trusted allow-list and not the requester, approve the exact
   content digest; any change to a selected byte invalidates the approvals;
6. files are copied verbatim, the category indexes and the catalog in the target are
   regenerated, and the target must then pass the ``public`` profile of the validator;
   otherwise the target is restored.

The private promotion ledger (``.<source-name>.promotion-ledger/promotions/<digest>.json``
beside the source checkout) keeps the lineage without changing the reviewed source:
the source commit, every promoted file hash and the hash of each unredacted original.
It never reaches the public dataset.

CLI: ``python -m aisim_core.data.promote plan|apply``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aisim_core.data import Artifact, CategoryIndex, CategoryReference, DatasetIndex, Entry, Manifest, _verify
from aisim_core.data.catalog import CATALOG_DIR, build_catalog
from aisim_core.data.e2e import read_snapshot
from aisim_core.data.eval import load_record, record_paths
from aisim_core.data.fpm_layout import storage_path
from aisim_core.data.hygiene import CandidatePolicy, Finding, bounded_json_bytes, checked_path, json_sidecar_value
from aisim_core.data.mirror import (
    INTERNAL_REPO,
    NEVER_PROMOTED,
    _parse_document,
    _read_document,
    list_tree,
    snapshot_documents,
    validate_tree,
)
from aisim_core.data.redaction import (
    DEFAULT_POLICY,
    LEDGER_PATH,
    RedactionPolicy,
    check_publishable,
    load_ledger,
)

REQUEST_SCHEMA = "aisim-promotion/v1"
PROMOTABLE_ROOTS = ("data/", "eval/")
_SHA40 = r"^[0-9a-f]{40}$"
_SHA64 = r"^[0-9a-f]{64}$"


class PromotionError(Exception):
    """Promotion refused or rolled back."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Approval(_Model):
    reviewer: str = Field(min_length=1)
    approved_at: str = Field(min_length=1)
    content_digest: str = Field(pattern=_SHA64)


class PromotionRequest(_Model):
    schema_version: Literal["aisim-promotion/v1"] = REQUEST_SCHEMA
    source_repo: str = Field(default=INTERNAL_REPO, pattern=r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
    target_repo: str = Field(pattern=r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
    source_commit: str = Field(pattern=_SHA40)  # internal commit the reviewers looked at
    directories: list[str] = Field(min_length=1)
    requested_by: str = Field(min_length=1)
    approvals: list[Approval] = Field(default_factory=list)


@dataclass(frozen=True)
class PromotionPolicy:
    """Trusted configuration. Load it from the default branch, never from the tree being promoted."""

    reviewers: frozenset[str] = frozenset()  # empty means nobody may approve (fail closed)
    min_approvals: int = 1
    redaction: RedactionPolicy = DEFAULT_POLICY

    @classmethod
    def from_file(cls, path: str | Path) -> PromotionPolicy:
        raw = json_sidecar_value(bounded_json_bytes(Path(path)))
        if not isinstance(raw, dict) or not isinstance(raw.get("reviewers"), list):
            raise ValueError("reviewers must be a list of non-empty strings")
        if unknown := set(raw) - {"reviewers", "min_approvals"}:
            raise ValueError(f"unknown approval-policy keys: {sorted(unknown)}")
        reviewers = raw["reviewers"]
        if any(not isinstance(name, str) or not name.strip() for name in reviewers):
            raise ValueError("reviewers must be a list of non-empty strings")
        threshold = raw.get("min_approvals", 1)
        if type(threshold) is not int or threshold < 1:
            raise ValueError("min_approvals must be a positive integer")
        return cls(reviewers=frozenset(reviewers), min_approvals=threshold)


@dataclass
class PromotionPlan:
    request: PromotionRequest
    files: dict[str, str] = field(default_factory=dict)  # path -> sha256 of the bytes to copy
    manifests: list[str] = field(default_factory=list)
    lineage: dict[str, str] = field(default_factory=dict)  # promoted path -> unredacted original sha256
    findings: list[Finding] = field(default_factory=list)
    approved_by: list[str] = field(default_factory=list)
    approved_digest: str | None = None

    @property
    def digest(self) -> str:
        """What reviewers approve: target, source commit, files and catalog registrations."""
        payload = {
            "target_repo": self.request.target_repo,
            "source_commit": self.request.source_commit,
            "files": sorted(self.files.items()),
            "manifests": sorted(self.manifests),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def content_ok(self) -> bool:
        return not [f for f in self.findings if f.severity == "error" and not f.code.startswith("approval-")]

    @property
    def ok(self) -> bool:
        return not [f for f in self.findings if f.severity == "error"]


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_git(source: Path, *args: str) -> str:
    """Run Git in ``source`` without inheriting a foreign repository selected through the environment."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_COMMON_DIR",
            "GIT_INDEX_FILE",
            "GIT_OBJECT_DIRECTORY",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES",
            "GIT_PREFIX",
            "GIT_SHALLOW_FILE",
            "GIT_GRAFT_FILE",
            "GIT_IMPLICIT_WORK_TREE",
            "GIT_REPLACE_REF_BASE",
            "GIT_NO_REPLACE_OBJECTS",
            "GIT_CONFIG",
            "GIT_CONFIG_PARAMETERS",
            "GIT_CONFIG_COUNT",
        }
        and not key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    }
    result = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True, check=True, env=env)
    return result.stdout.strip()


def _check_source_checkout(source: Path, commit: str) -> None:
    """Bind provenance to a clean checkout at the exact reviewed revision."""

    def git(*args: str) -> str:
        return _source_git(source, *args)

    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != source.resolve():
            raise PromotionError("source root must be the Git checkout root")
        if git("rev-parse", "HEAD") != commit:
            raise PromotionError("source HEAD differs from request.source_commit")
        if git("status", "--porcelain", "--untracked-files=all", "--ignored"):
            raise PromotionError("source changed: checkout has uncommitted or ignored files")
        # Status omits assume-unchanged/skip-worktree paths. The visibility used
        # by both gates must still be the ledger in the recorded source revision.
        committed = git("ls-tree", "--format=%(objectname)", commit, "--", LEDGER_PATH)
        ledger = source / LEDGER_PATH
        actual = git("hash-object", "--no-filters", LEDGER_PATH) if ledger.is_file() else ""
        if actual != committed:
            raise PromotionError("source visibility ledger differs from the reviewed revision")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PromotionError("source must be a readable Git checkout") from exc


def _blob_id(path: Path) -> str:
    """The Git object ID of the file's bytes, as ``git hash-object --no-filters`` computes it (SHA-1 object format)."""
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_selected_files(source: Path, commit: str, files: Iterable[str]) -> None:
    """Every selected file must be byte-identical to its blob in the recorded revision.

    ``git status`` omits assume-unchanged and skip-worktree paths, so an edited tracked file could otherwise
    be promoted under a source commit that never contained it.
    """
    selected = sorted(files)
    if not selected:
        return
    directories = sorted({PurePosixPath(rel).parent.as_posix() for rel in selected})
    try:
        listing = _source_git(
            source, "ls-tree", "-r", "-z", "--format=%(objectname)%x09%(path)", commit, "--", *directories
        )
        committed = dict(
            reversed(entry.split("\t", 1)) for entry in listing.split("\0") if "\t" in entry
        )  # path -> blob ID
        for rel in selected:
            if not (source / rel).is_file() or committed.get(rel) != _blob_id(source / rel):
                raise PromotionError(f"selected file differs from the reviewed revision: {rel}")
    except (OSError, UnicodeDecodeError, subprocess.CalledProcessError) as exc:
        raise PromotionError("source must be a readable Git checkout") from exc


def _read_category_index(
    root: Path, category: str, relative: str, reference: CategoryReference | None
) -> CategoryIndex:
    """Verify the same bounded bytes we parse, including indexes outside the catalog directory."""
    try:
        data = bounded_json_bytes(checked_path(root, relative))
        if reference is not None:
            _verify(root, reference.index, data=data)
        index = _parse_document(data, CategoryIndex)
        if index.category != category:
            raise ValueError(f"expected category {category}, got {index.category}")
        return index
    except (OSError, ValueError, RecursionError) as exc:
        raise PromotionError(f"invalid category index {relative}: {str(exc).splitlines()[0]}") from exc


def _category_support(source: Path, categories: Iterable[str]) -> dict[str, list[Artifact]]:
    """The digest-pinned ``support`` files of the categories' source indexes.

    Every selection of a category needs them (op-latency: the lookup tables), so a promotion carries them
    with its manifests and registers them in the target's category index.
    """
    wanted = sorted(set(categories))
    if not wanted:
        return {}
    try:
        dataset = _read_document(source / CATALOG_DIR / "dataset.json", DatasetIndex)
        out: dict[str, list[Artifact]] = {}
        for category in wanted:
            reference = dataset.categories.get(category)
            if reference is None:
                continue
            relative = _category_index_path(category, dataset.categories)
            index = _read_category_index(source, category, relative, reference)
            support: dict[str, Artifact] = {}
            for artifact in index.support:
                path = _verify(source, artifact).relative_to(source).as_posix()
                # Target registration keys support by physical path. Never discard a conflicting descriptor.
                normalized = artifact.model_copy(update={"path": path})
                if support.setdefault(path, normalized) != normalized:
                    raise ValueError(f"conflicting support declarations for {path}")
            if support:
                out[category] = list(support.values())
        return out
    except (OSError, ValueError, RecursionError) as exc:
        raise PromotionError(f"category support is invalid: {str(exc).splitlines()[0]}") from exc


def _select(source: Path, directories: list[str], plan: PromotionPlan) -> None:
    for raw in directories:
        d = raw.rstrip("/")
        parts = PurePosixPath(d).parts
        if not d or d.startswith("/") or ".." in parts or "." in parts or "\\" in d:
            plan.findings.append(Finding("selection-path", "directory must be a normalized relative path", raw))
        elif not (d + "/").startswith(PROMOTABLE_ROOTS):
            plan.findings.append(
                Finding("selection-root", f"only {list(PROMOTABLE_ROOTS)} directories are promoted", raw)
            )
        elif not (source / d).is_dir() or (source / d).is_symlink():
            plan.findings.append(Finding("selection-missing", "directory does not exist in the source", raw))
        else:
            for f in list_tree(source / d):
                rel = f"{d}/{f.path}"
                if f.is_symlink:
                    plan.findings.append(Finding("symlink", "symbolic links are not promoted", rel))
                else:
                    try:
                        plan.files[rel] = _sha(source / rel)
                    except OSError as exc:
                        plan.findings.append(Finding("unreadable", f"selected file cannot be read: {exc}", rel))


def _check_closure(source: Path, plan: PromotionPlan, manifests: Mapping[str, Manifest]) -> None:
    chosen = set(plan.files)
    snapshots = snapshot_documents(source, chosen)
    eval_records = {p.relative_to(source).as_posix() for p in record_paths(source / "eval", recursive=True)}
    configs: set[str] = set()
    for rel in sorted(chosen):
        if rel in manifests:
            manifest = manifests[rel]
            plan.manifests.append(rel)
            configs.add(manifest.configuration_id)
            for a in manifest.artifacts:
                if a.path not in chosen:
                    plan.findings.append(Finding("closure", f"artifact {a.path} is outside the selection", rel))
    for rel in sorted(chosen):
        if rel in snapshots:
            try:
                snapshot, members = read_snapshot(source, rel)
            except (ValueError, ValidationError, OSError) as exc:
                plan.findings.append(Finding("snapshot-invalid", str(exc).splitlines()[0], rel))
                continue
            for artifact in (snapshot.members, snapshot.acquisition):
                if artifact is not None and artifact.path not in chosen:
                    plan.findings.append(Finding("closure", f"artifact {artifact.path} is outside the selection", rel))
            outside = sorted({m.manifest_path for m in members} - chosen)
            if outside:
                plan.findings.append(
                    Finding("snapshot-spans", f"snapshot has members outside the selection: {outside[:3]}", rel)
                )
        if rel in eval_records:
            try:
                record = load_record(source / rel)
            except (ValueError, ValidationError, OSError) as exc:
                plan.findings.append(Finding("document-invalid", str(exc).splitlines()[0], rel))
                continue
            base = rel.rsplit("/", 1)[0]
            for a in [*record.truth.artifacts, *record.findings]:
                if f"{base}/{a.path}" not in chosen:
                    plan.findings.append(Finding("closure", f"artifact {a.path} is outside the selection", rel))
    eval_needs = set()
    for rel in chosen:
        if rel in eval_records:
            try:
                eval_needs |= set(load_record(source / rel).truth.configuration_ids)
            except (ValueError, ValidationError, OSError):
                continue
    missing = sorted(eval_needs - configs)
    if missing:
        plan.findings.append(
            Finding(
                "eval-truth-not-selected",
                f"evaluated configurations are not promoted with the record: {missing[:3]}",
                None,
            )
        )


def plan_promotion(
    source_root: str | Path, request: PromotionRequest, policy: PromotionPolicy | None = None
) -> PromotionPlan:
    """Check everything that does not change the target. Approvals are checked last."""
    policy = policy or PromotionPolicy()
    source = Path(source_root)
    plan = PromotionPlan(request)
    try:
        _check_source_checkout(source, request.source_commit)
    except PromotionError as exc:
        plan.findings.append(Finding("source-checkout", str(exc)))
    if policy.redaction != DEFAULT_POLICY:
        plan.findings.append(
            Finding("redaction-policy", "public promotion requires the authoritative default disclosure policy")
        )
    if request.source_repo in NEVER_PROMOTED:
        plan.findings.append(Finding("never-promoted", f"{request.source_repo} is never a promotion source"))
        return plan
    if request.source_repo == request.target_repo:
        plan.findings.append(Finding("same-repo", "source and target must differ"))
        return plan
    shared = validate_tree(source, repo=request.source_repo, profile="mirror")
    plan.findings.extend(Finding(f"source-{f.code}", f.message, f.path, f.severity) for f in shared.errors)
    if any(
        f.code in ("source-symlink", "source-document-invalid", "source-json-too-large", "source-yaml-too-large")
        for f in plan.findings
    ):
        return plan
    _select(source, request.directories, plan)
    if not plan.files:
        plan.findings.append(Finding("selection-empty", "selection contains no files"))
    try:  # the category's lookup tables travel with its manifests and pass every gate the selection passes
        categories = {shared.manifests[rel].category for rel in plan.files if rel in shared.manifests}
        for artifacts in _category_support(source, categories).values():
            for artifact in artifacts:
                if not artifact.path.startswith(PROMOTABLE_ROOTS):
                    plan.findings.append(
                        Finding("selection-root", f"only {list(PROMOTABLE_ROOTS)} files are promoted", artifact.path)
                    )
                else:
                    plan.files[artifact.path] = _sha(source / artifact.path)
    except (PromotionError, OSError) as exc:
        plan.findings.append(Finding("support-invalid", str(exc)))
    try:
        _check_selected_files(source, request.source_commit, plan.files)
    except PromotionError as exc:
        plan.findings.append(Finding("source-checkout", str(exc)))

    ledger = load_ledger(source)
    for rel in sorted(plan.files):
        entry = ledger.entry_for(rel)
        label = entry.label if entry else "internal"
        if label != "public":
            plan.findings.append(Finding("not-public", f"labeled {label!r}; only 'public' is promoted", rel))
        if any(
            e.origin and any(marker in e.origin.casefold() for marker in ("inferencex", "infx"))
            for e in ledger.entries_for(rel)
        ):
            plan.findings.append(
                Finding(
                    "infx-aggregates-only", "visibility ledger marks InferenceX-derived data; publish aggregates", rel
                )
            )
        if entry and rel in entry.original_sha256:
            plan.lineage[rel] = entry.original_sha256[rel]
    _check_closure(source, plan, shared.manifests)
    for f in shared.findings:  # unreferenced files would be copied without any content check
        if f.code == "orphan-file" and f.path in plan.files:
            plan.findings.append(Finding("orphan-file", f.message, f.path))
    plan.findings.extend(check_publishable(source, plan.files, manifests=shared.manifests, policy=policy.redaction))
    _check_approvals(plan, policy)
    return plan


def _check_approvals(plan: PromotionPlan, policy: PromotionPolicy) -> None:
    allowed = {r.casefold() for r in policy.reviewers}  # approvals count by normalized identity
    requester = plan.request.requested_by.casefold()
    names: set[str] = set()
    for approval in plan.request.approvals:
        who = approval.reviewer.casefold()
        if who not in allowed:
            plan.findings.append(Finding("approval-reviewer", f"{approval.reviewer!r} is not a named reviewer"))
        elif who == requester:
            plan.findings.append(Finding("approval-self", "the requester cannot approve their own promotion"))
        elif approval.content_digest != plan.digest:
            plan.findings.append(Finding("approval-stale", f"{approval.reviewer!r} approved different content"))
        else:
            names.add(who)
    plan.approved_by = sorted(names)
    if len(names) < max(1, policy.min_approvals):
        plan.findings.append(
            Finding("approval-missing", f"{len(names)} valid approval(s); {max(1, policy.min_approvals)} required")
        )
    elif plan.ok:
        plan.approved_digest = plan.digest


# --------------------------------------------------------------------------- apply


def _artifact(root: Path, rel: str, schema: str) -> Artifact:
    path = root / rel
    return Artifact(
        artifact_id=rel, path=rel, role="manifest" if schema.startswith("aisim-artifact") else "index",
        format="json", schema=schema, sha256=_sha(path), bytes=path.stat().st_size,
    )  # fmt: skip


def _dump(model: BaseModel) -> str:
    return json.dumps(model.model_dump(mode="json", by_alias=True), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _merge_support(artifacts: Iterable[Artifact], category_roots: Mapping[str, str]) -> list[Artifact]:
    pinned: dict[str, Artifact] = {}
    for artifact in artifacts:
        path = storage_path(artifact.path, category_roots)
        normalized = artifact.model_copy(update={"path": path})
        if pinned.setdefault(path, normalized) != normalized:
            raise PromotionError(f"conflicting support declarations for {path}")
    return [pinned[k] for k in sorted(pinned)]


def _promotion_roots(categories: Mapping[str, CategoryReference], promoted: Iterable[str]) -> dict[str, str]:
    current = {name: ref.root for name, ref in categories.items()}
    roots = {**current, **{name: f"data/{name}" for name in promoted if name not in current}}
    # Adding the first moved FPM category can change the physical path of another category's index.
    # Registration and rollback must address the same files throughout the transaction.
    for ref in categories.values():
        if storage_path(ref.index.path, current) != storage_path(ref.index.path, roots):
            raise PromotionError(f"promotion would remap existing category index: {ref.index.path}")
    return roots


def _category_index_path(category: str, categories: Mapping[str, CategoryReference]) -> str:
    roots = {name: ref.root for name, ref in categories.items()}
    if category in categories:
        return storage_path(categories[category].index.path, roots)
    reserved = {storage_path(ref.index.path, roots) for ref in categories.values()}
    rel = f"{CATALOG_DIR}/{category}.json"
    return f"{CATALOG_DIR}/{category}-index.json" if rel in reserved else rel


def register_manifests(
    target: Path,
    manifest_paths: list[str],
    dataset_id: str,
    support: Mapping[str, Iterable[Artifact]] | None = None,
) -> None:
    """Add manifests to ``catalog/dataset.json`` and their category indexes (idempotent).

    An existing category index keeps its ``support`` files; ``support`` adds the promoted categories' own.
    """
    index_path = target / CATALOG_DIR / "dataset.json"
    dataset = (
        _read_document(index_path, DatasetIndex)
        if index_path.is_file()
        else DatasetIndex(schema_version="aisim-dataset-index/v1", dataset_id=dataset_id, categories={})
    )
    by_category: dict[str, list[tuple[str, Manifest]]] = {}
    for rel in manifest_paths:
        manifest = Manifest.model_validate_json((target / rel).read_bytes())
        by_category.setdefault(manifest.category, []).append((rel, manifest))
    categories = dict(dataset.categories)
    category_roots = _promotion_roots(categories, by_category)
    for category, items in sorted(by_category.items()):
        index_rel = _category_index_path(category, categories)
        current = (
            _read_category_index(target, category, index_rel, categories.get(category))
            if category in categories or (target / index_rel).is_file()
            else None
        )
        existing = {e.configuration_id: e for e in current.entries} if current else {}
        pinned = _merge_support(
            [*(current.support if current else []), *(support or {}).get(category, [])], category_roots
        )
        for rel, manifest in items:
            existing[manifest.configuration_id] = Entry(
                configuration_id=manifest.configuration_id,
                purpose=manifest.purpose,
                identity=manifest.identity,
                manifest=_artifact(target, rel, "aisim-artifact-manifest/v1"),
            )
        index = CategoryIndex(
            schema_version="aisim-category-index/v1",
            category=category,  # type: ignore[arg-type]
            entries=[existing[k] for k in sorted(existing)],
            support=pinned,
        )
        (target / index_rel).parent.mkdir(parents=True, exist_ok=True)
        (target / index_rel).write_text(_dump(index), encoding="utf-8")
        ref = _artifact(target, index_rel, "aisim-category-index/v1")
        root = categories[category].root if category in categories else f"data/{category}"  # type: ignore[index]
        # A typed reference on every iteration: the next new category reads ``.index`` from this mapping.
        categories[category] = CategoryReference(root=root, index=ref, layout="category")  # type: ignore[index,assignment]
    updated = DatasetIndex.model_validate(
        {**dataset.model_dump(mode="json", by_alias=True), "categories": {
            k: v.model_dump(mode="json", by_alias=True) for k, v in categories.items()
        }}
    )  # fmt: skip
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(_dump(updated), encoding="utf-8")


def _index_paths(target: Path, index_paths: Iterable[str] = ()) -> set[Path]:
    base = target / CATALOG_DIR
    paths = {p for p in base.rglob("*") if p.is_file()} if base.is_dir() else set()
    paths.update(target / rel for rel in index_paths if (target / rel).is_file())
    return paths


def _snapshot(target: Path, index_paths: Iterable[str] = ()) -> dict[str, bytes]:
    indexes = {*index_paths, f"{CATALOG_DIR}/dataset.json"}
    return {
        p.relative_to(target).as_posix(): (
            bounded_json_bytes(p) if p.relative_to(target).as_posix() in indexes else p.read_bytes()
        )
        for p in _index_paths(target, indexes)
    }


def apply_promotion(
    plan: PromotionPlan, source_root: str | Path, target_root: str | Path, *, write_ledger: bool = True
) -> Path | None:
    """Apply with one writer per target, including validation and rollback.

    A competing writer fails before reading the target snapshot. The adjacent
    lock is removed on exit; after a process crash an operator must verify no
    writer remains before removing its lock.
    """
    target = Path(target_root).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.parent / f".{target.name}.promotion.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise PromotionError(f"another promotion holds the target lock: {lock}") from exc
    try:
        return _apply_promotion(plan, source_root, target_root, write_ledger=write_ledger)
    finally:
        os.close(fd)
        lock.unlink()


def _apply_promotion(
    plan: PromotionPlan, source_root: str | Path, target_root: str | Path, *, write_ledger: bool = True
) -> Path | None:
    """Copy the approved files, regenerate indexes and catalog, and prove the target is valid.

    On failure, attempts every independent rollback step and reports any paths it cannot clean up or restore.
    Returns the ledger path on success.
    """
    source, target = Path(source_root), Path(target_root)
    if not plan.ok:
        raise PromotionError(
            "plan is not approved: " + "; ".join(f"{f.code} {f.path or ''}" for f in plan.findings[:5])
        )
    if plan.approved_digest is None or plan.digest != plan.approved_digest:
        raise PromotionError("plan content differs from the approved digest")
    if any(rel not in plan.files for rel in plan.manifests):
        raise PromotionError("manifest registration is outside the approved file selection")
    ledger_now = load_ledger(source)
    for rel in plan.files:
        if ledger_now.label_for(rel) != "public":
            raise PromotionError(f"source visibility is no longer public: {rel}")
    _check_source_checkout(source, plan.request.source_commit)
    for rel, digest in plan.files.items():  # the reviewed bytes must still be the bytes on disk
        if not (source / rel).is_file() or _sha(source / rel) != digest:
            raise PromotionError(f"source changed since planning: {rel}")
        if (target / rel).exists() and _sha(target / rel) != digest:
            raise PromotionError(f"target already has different content at {rel}; promotion never overwrites")
    _check_selected_files(source, plan.request.source_commit, plan.files)  # and the bytes of the recorded commit
    promoted = {Manifest.model_validate_json((source / rel).read_bytes()).category for rel in plan.manifests}
    support = _category_support(source, promoted)
    for artifacts in support.values():
        for artifact in artifacts:
            if artifact.path not in plan.files:
                raise PromotionError(f"category support is outside the approved file selection: {artifact.path}")
    index_path = target / CATALOG_DIR / "dataset.json"
    _check_contained(target, list(plan.files) + [f"{CATALOG_DIR}/dataset.json"])
    categories = _read_document(index_path, DatasetIndex).categories if index_path.is_file() else {}
    category_roots = _promotion_roots(categories, promoted)
    current_support = _category_support(target, promoted) if index_path.is_file() else {}
    for category in promoted:
        _merge_support([*current_support.get(category, []), *support.get(category, [])], category_roots)
    index_paths = {storage_path(ref.index.path, category_roots) for ref in categories.values()}
    generated_indexes = {f"{CATALOG_DIR}/dataset.json"}
    for rel in plan.manifests:
        category = Manifest.model_validate_json((source / rel).read_bytes()).category
        generated_indexes.add(_category_index_path(category, categories))
    if overlap := generated_indexes & set(plan.files):
        raise PromotionError(f"generated indexes overlap approved files: {sorted(overlap)}")
    _check_contained(target, list(index_paths))
    _check_catalog_unlinked(target)  # before any write: a link into an outside directory must stay untouched
    limit = CandidatePolicy().max_json_bytes
    for rel in sorted(index_paths):
        path = checked_path(target, rel)
        if path.is_file() and path.stat().st_size > limit:
            raise PromotionError(f"invalid category index {rel}: JSON exceeds the {limit}-byte limit")
    before = _snapshot(target, index_paths)
    added: list[Path] = []
    created_dirs: list[Path] = []
    preexisting_catalog_dirs = (
        {d for d in (target / CATALOG_DIR).rglob("*") if d.is_dir()} if (target / CATALOG_DIR).is_dir() else None
    )
    ledger: Path | None = None
    ledger_created = False  # only a ledger this attempt created is removed on failure
    try:
        for rel in sorted(plan.files):
            dest = target / rel
            if not dest.exists():
                missing = [p for p in (dest.parent, *dest.parent.parents) if not p.exists() and target in p.parents]
                created_dirs.extend(reversed(missing))
                dest.parent.mkdir(parents=True, exist_ok=True)
                added.append(dest)  # registered first so a partial copy is rolled back too
                shutil.copyfile(source / rel, dest)
        for rel, digest in plan.files.items():
            if _sha(target / rel) != digest:
                raise PromotionError(f"copied bytes differ from the reviewed bytes: {rel}")
        register_manifests(target, plan.manifests, plan.request.target_repo, support)
        build_catalog(target)
        report = validate_tree(target, repo=plan.request.target_repo, profile="public")
        if not report.ok:
            first = report.errors[0]
            raise PromotionError(
                f"public validator rejects the result: {first.code} {first.path or ''}: {first.message}"
            )
        if write_ledger:  # lineage is part of the promotion: a target without its record is rolled back
            path = (
                source.resolve().parent
                / f".{source.resolve().name}.promotion-ledger"
                / "promotions"
                / f"{plan.digest}.json"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            existed = path.exists()  # retrying an applied plan reuses this path: keep the earlier record on failure
            fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(_ledger_text(plan, report.fingerprint))
                os.replace(temporary, path)
            finally:
                Path(temporary).unlink(missing_ok=True)
            ledger, ledger_created = path, not existed
    except BaseException as failure:
        cleanup_failures: list[str] = []

        @contextmanager
        def cleanup_step(path: Path) -> Iterator[None]:
            try:
                yield
            except OSError as exc:
                cleanup_failures.append(f"{path}: {exc}")

        if ledger is not None and ledger_created:
            with cleanup_step(ledger):
                ledger.unlink(missing_ok=True)
        for path in added:
            with cleanup_step(path):
                path.unlink(missing_ok=True)
        for directory in sorted(set(created_dirs), key=lambda d: len(d.parts), reverse=True):
            with cleanup_step(directory):
                if directory.is_dir() and not any(directory.iterdir()):  # only directories this promotion created
                    directory.rmdir()
        new_indexes: set[str] = set()
        with cleanup_step(target / CATALOG_DIR):
            new_indexes = {p.relative_to(target).as_posix() for p in _index_paths(target, index_paths)} - set(before)
        for rel in sorted(new_indexes):
            with cleanup_step(target / rel):
                (target / rel).unlink(missing_ok=True)
        catalog_dirs: list[Path] = []
        with cleanup_step(target / CATALOG_DIR):
            catalog_dirs = sorted((target / CATALOG_DIR).rglob("*"), reverse=True)
        for directory in catalog_dirs:
            with cleanup_step(directory):
                if (
                    directory.is_dir()
                    and not any(directory.iterdir())
                    and (preexisting_catalog_dirs is None or directory not in preexisting_catalog_dirs)
                ):
                    directory.rmdir()
        with cleanup_step(target / CATALOG_DIR):
            if (
                preexisting_catalog_dirs is None
                and (target / CATALOG_DIR).is_dir()
                and not any((target / CATALOG_DIR).iterdir())
            ):
                (target / CATALOG_DIR).rmdir()
        # Restore only what this attempt changed (an untouched, possibly read-only file is left alone), and keep
        # going when one restore fails: a stopped loop would leave the remaining files out of step with the payload.
        unrestored: list[str] = []
        for rel, data in sorted(before.items()):
            restored = target / rel
            try:
                if restored.is_file() and _sha(restored) == hashlib.sha256(data).hexdigest():
                    continue
                restored.parent.mkdir(parents=True, exist_ok=True)
                restored.write_bytes(data)
            except OSError:
                unrestored.append(rel)
        problems = []
        if cleanup_failures:
            problems.append(f"clean up: {'; '.join(cleanup_failures)}")
        if unrestored:
            problems.append(f"restore: {', '.join(unrestored)}")
        if problems:
            raise PromotionError(
                "promotion failed and rollback could not " + "; could not ".join(problems)
            ) from failure
        raise
    return ledger


def _ledger_text(plan: PromotionPlan, fingerprint: str) -> str:
    return (
        json.dumps(
            {
                "schema_version": "aisim-promotion-ledger/v1",
                "digest": plan.digest,
                "source_repo": plan.request.source_repo,
                "source_commit": plan.request.source_commit,
                "target_repo": plan.request.target_repo,
                "requested_by": plan.request.requested_by,
                "approved_by": plan.approved_by,
                "files": plan.files,
                "original_sha256": plan.lineage,
                "validator_fingerprint": fingerprint,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def _check_catalog_unlinked(target: Path) -> None:
    """Refuse a catalog tree with a symlink: generated shards would be written through it, past the target."""
    base = target / CATALOG_DIR
    if base.is_symlink():
        raise PromotionError(f"target catalog is a symlink: {CATALOG_DIR}")
    for directory, names, files in os.walk(base):  # symlinks are listed but never followed
        for name in (*names, *files):
            link = Path(directory) / name
            if link.is_symlink():
                raise PromotionError(f"target catalog contains a symlink: {link.relative_to(target).as_posix()}")


def _check_contained(target: Path, rels: list[str]) -> None:
    """Refuse symlinks at the destination or its ancestors, including dangling links."""
    root = target.resolve()
    for rel in rels:
        current = target
        for part in Path(rel).parts:
            current = current / part
            if current.is_symlink() or (current.exists() and not current.resolve().is_relative_to(root)):
                raise PromotionError(f"target path escapes the target root through a symlink: {rel}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "apply"):
        p = sub.add_parser(name)
        p.add_argument("--source-root", type=Path, required=True)
        p.add_argument("--request", type=Path, required=True)
        p.add_argument("--policy", type=Path, required=True, help="trusted reviewers file (not from the source tree)")
        if name == "apply":
            p.add_argument("--target-root", type=Path, required=True)
    args = parser.parse_args(argv)
    request = PromotionRequest.model_validate_json(args.request.read_bytes())
    plan = plan_promotion(args.source_root, request, PromotionPolicy.from_file(args.policy))
    print(f"content digest {plan.digest}")
    for f in plan.findings:
        print(f"{f.severity.upper()} {f.code} {f.path or ''}: {f.message}", file=sys.stderr)
    if args.command == "plan":
        return 0 if plan.ok else 1
    try:
        apply_promotion(plan, args.source_root, args.target_root)
    except PromotionError as exc:
        print(f"ERROR promotion refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
