# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve, plan and fetch dataset files from a pinned Hugging Face revision.

This is the internal library behind ``aisim data fetch`` (DEP #435,
"Selective access and download size"). It has four guarantees:

* A branch or tag is resolved to a full commit SHA exactly once per call; every
  later read uses that SHA, so a moving ref can never mix revisions.
* A selection is required. It must name configuration IDs or a hardware filter
  (plus a model for fpm/e2e/eval) and must match at least one catalog entry;
  an empty selection is an error, never a whole-repository download (``select_all`` is the
  explicit, opt-in whole-category exception).
* Files are verified (size, SHA-256, Parquet schema ID and row count) before
  they enter the cache. The cache is keyed by repo + commit + path and entries
  are renamed into place atomically, so an interrupted transfer leaves nothing
  at the final path.
* ``offline=True`` never touches the transport. Missing files are reported.

Network access goes through the injectable :class:`Transport`; tests use fakes.
:class:`HfTransport` is the real implementation and imports ``huggingface_hub``
lazily. Credentials are taken from the caller (``token``) or the standard
Hugging Face environment and are never stored or printed here.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import pyarrow.parquet as pq
from pydantic import ValidationError

from aisim_core.data import (
    Artifact,
    Category,
    CategoryIndex,
    DatasetIndex,
    Entry,
    Manifest,
    _relative,
    configuration_id,
)
from aisim_core.data._external_materials import show_external_materials_notice
from aisim_core.data.fpm_layout import storage_path
from aisim_core.data.parquet import SCHEMA_METADATA_KEY
from aisim_core.data.repos import resolve_ref


class _AliasTransport:
    """Rewrite moved FPM paths only at the transport boundary; cache and identity paths stay logical."""

    def __init__(self, transport, reference):
        self.transport, self.reference = transport, reference

    def resolve_revision(self, repo, revision):
        return self.transport.resolve_revision(repo, revision)

    def open_file(self, repo, sha, path):
        return self.transport.open_file(repo, sha, self.reference.path(path))

    def file_size(self, repo, sha, path):
        probe = getattr(self.transport, "file_size", None)
        return None if probe is None else probe(repo, sha, self.reference.path(path))

    @property
    def received_bytes(self):
        return getattr(self.transport, "received_bytes", None)


def _resolve_source(repo, revision, transport, category=None):
    # An ensure call can share the aliased transport across categories. Only FPM artifacts moved under data/fpm/.
    if isinstance(transport, _AliasTransport) and category not in (None, "fpm"):
        transport = transport.transport
    reference = resolve_ref(repo, revision)
    if reference.via == "successor-alias" and transport is not None and category in (None, "fpm"):
        transport = _AliasTransport(transport, reference)
    return reference.repo, reference.revision, transport


_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
_CHUNK = 1 << 20
DATASET_INDEX_PATH = "catalog/dataset.json"
_MODEL_REQUIRED = {"fpm", "e2e", "eval"}


# --------------------------------------------------------------------------- errors


class DataFetchError(Exception):
    """Base class; ``to_dict`` gives agents a typed, JSON-serializable error."""

    code = "data-fetch-error"

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code, "message": str(self)}


class SelectionError(DataFetchError):
    code = "invalid-selection"


class RevisionError(DataFetchError):
    code = "revision-unresolved"


class IntegrityError(DataFetchError):
    code = "integrity"

    def __init__(self, path: str, reason: str):
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "path": self.path, "reason": self.reason}


class TransferError(DataFetchError):
    code = "transfer-failed"


class BudgetExceededError(DataFetchError):
    code = "over-budget"

    def __init__(self, plan: FetchPlan, max_bytes: int, *, downloaded_bytes: int = 0):
        self.required_bytes = plan.uncached_bytes + plan.metadata_bytes + downloaded_bytes
        super().__init__(
            f"plan needs {self.required_bytes} uncached bytes ({plan.total_bytes} total) "
            f"which exceeds max_bytes={max_bytes}; pass allow_over_budget=True to proceed"
        )
        self.plan = plan
        self.max_bytes = max_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "max_bytes": self.max_bytes,
            "total_bytes": self.plan.total_bytes,
            "uncached_bytes": self.required_bytes,
        }


class OfflineMissingError(DataFetchError):
    code = "offline-missing"

    def __init__(self, missing: Sequence[str]):
        super().__init__(f"offline: {len(missing)} file(s) not in the cache: {', '.join(missing)}")
        self.missing = list(missing)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "missing": self.missing}


# --------------------------------------------------------------------------- transport


_HTTP_RESPONSES: ContextVar[list[Any] | None] = ContextVar("aisim_http_responses", default=None)
_HTTP_HOOK_LOCK = threading.Lock()


def _count_http_body(response):
    """Keep each response's raw-byte counter, including discarded retry tails."""
    responses = _HTTP_RESPONSES.get()
    if responses is not None:
        responses.append(response)
        _hook_http_client()


def _attach_http_hook(client):
    with _HTTP_HOOK_LOCK:
        hooks = client.event_hooks["response"]
        if _count_http_body not in hooks:
            hooks.append(_count_http_body)
    return client


class _AccountingClientFactory:
    def __init__(self, factory):
        self.factory = factory

    def __call__(self):
        return _attach_http_hook(self.factory())


def _hook_http_client():
    """Hook both the existing client and replacements before their first response."""
    from huggingface_hub.utils import _http, get_session

    # Preserve the caller's factory and live client. set_client_factory closes
    # the shared client, which could interrupt another in-flight download.
    # Hub 2.x creates retry clients under this same lock.
    with _http._CLIENT_LOCK:
        if not isinstance(_http._GLOBAL_CLIENT_FACTORY, _AccountingClientFactory):
            _http._GLOBAL_CLIENT_FACTORY = _AccountingClientFactory(_http._GLOBAL_CLIENT_FACTORY)
    return _attach_http_hook(get_session())


@contextmanager
def _http_responses():
    # Keep one inert hook on the shared client rather than adding/removing
    # per-download hooks while other threads iterate the same hook list.
    # ContextVar confines accounting to this download, including its retries.
    _hook_http_client()
    responses = []
    token = _HTTP_RESPONSES.set(responses)
    try:
        yield responses
    finally:
        _HTTP_RESPONSES.reset(token)


def _has_artifact_get(responses, artifact_url: str) -> bool:
    """Recognize file GETs, including redirects, without treating Hub API GETs as file transfers."""
    locations = {artifact_url}
    for response in responses:
        url = response.request.url
        if str(url) not in locations:
            continue
        if location := response.headers.get("location"):
            locations.add(str(url.join(location)))
        if response.request.method == "GET":
            return True
    return False


class Transport(Protocol):
    """The only network surface. Both calls may be slow and may raise."""

    def resolve_revision(self, repo: str, revision: str) -> str:
        """Return the full 40-hex commit SHA for a branch, tag or SHA."""

    def open_file(self, repo: str, sha: str, path: str) -> Iterator[bytes]:
        """Yield the content of ``path`` at commit ``sha`` in chunks.

        A transport that cannot stop an oversized transfer while receiving it (it finishes the whole download before
        yielding) may also offer ``file_size(repo, sha, path) -> int | None``: the planner asks it for the size of a
        file that declares none, before any transfer starts.

        The returned iterator may expose a transfer-local ``received_bytes``
        count for concurrent accounting. Otherwise, a buffered transport may
        expose a monotonic ``received_bytes`` counter
        to account for bytes received before yielding, including conservative
        charges when a failed buffered transfer cannot be measured.
        """


class _ReceivedStream:
    """One buffered download's network count, independent of concurrent transfers."""

    def __init__(self):
        self.progress = SimpleNamespace(received_bytes=0)
        self.iterator = None

    @property
    def received_bytes(self):
        return self.progress.received_bytes

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iterator)

    def close(self):
        if close := getattr(self.iterator, "close", None):
            close()


def _received_bytes(transport, stream, before, yielded):
    """Prefer a transfer-local counter; legacy transports expose only an aggregate."""
    received = getattr(stream, "received_bytes", None)
    if received is None:
        received = transport.received_bytes - before if before is not None else yielded
    return max(yielded, received)


_TRANSFER_LOCKS = {}
_TRANSFER_LOCKS_GUARD = threading.Lock()


def _acquire_transfer_lock(source):
    # Keep one lock per live underlying transport, including slotted and
    # unhashable transports. Callers hold the source alive until release, so
    # its identity cannot be reused while a holder or waiter owns this entry.
    key = id(source)
    with _TRANSFER_LOCKS_GUARD:
        entry = _TRANSFER_LOCKS.get(key)
        if entry is None:
            entry = _TRANSFER_LOCKS[key] = [threading.RLock(), 0]
        entry[1] += 1

    def forget():
        with _TRANSFER_LOCKS_GUARD:
            entry[1] -= 1
            if entry[1] == 0:
                del _TRANSFER_LOCKS[key]

    try:
        entry[0].acquire()
    except BaseException:
        forget()
        raise

    def release():
        entry[0].release()
        forget()

    return release


def _open_accounted_stream(transport, repo, sha, path, *, before_open=None):
    """Make legacy aggregate counters transfer-local, including eager failures.

    Coordinate on the underlying transport across wrappers and independent
    callers. Stream-local transports hold the lock only while opening, so
    their downloads remain concurrent. Idle transports retain no lock state.
    """
    counted = _ReceivedStream()

    def transfer():
        source = transport
        while getattr(source, "transport", None) is not None:
            source = source.transport
        release = _acquire_transfer_lock(source) if getattr(transport, "received_bytes", None) is not None else None
        before = getattr(transport, "received_bytes", None)
        stream = None
        yielded = 0
        opened = False

        def charge():
            counted.progress.received_bytes = _received_bytes(transport, stream, before, yielded) if opened else 0

        try:
            if before_open is not None:
                before_open()
            opened = True
            stream = transport.open_file(repo, sha, path)
            if release is not None and getattr(stream, "received_bytes", None) is not None:
                release()
                release = None
            for chunk in stream:
                yielded += len(chunk)
                charge()
                yield chunk
        finally:
            try:
                if close := getattr(stream, "close", None):
                    close()
            finally:
                try:
                    charge()
                finally:
                    if release is not None:
                        release()

    counted.iterator = transfer()
    return counted


class HfTransport:
    """Hugging Face dataset transport (``huggingface_hub`` is imported lazily).

    ``token=None`` lets ``huggingface_hub`` pick up a saved login; ``token=False`` sends no credential.
    """

    def __init__(self, token: str | bool | None = None):
        self._token = token
        self.received_bytes = 0
        self._received_lock = threading.Lock()

    def resolve_revision(self, repo: str, revision: str) -> str:
        from huggingface_hub import HfApi

        show_external_materials_notice()
        return HfApi(token=self._token).repo_info(repo, repo_type="dataset", revision=revision).sha

    def file_size(self, repo: str, sha: str, path: str) -> int | None:
        """Size of ``path`` at ``sha`` from the Hub's metadata, before any bytes move; ``None`` when it is unknown."""
        from huggingface_hub import HfApi

        show_external_materials_notice()
        try:
            (info,) = HfApi(token=self._token).get_paths_info(repo, [path], repo_type="dataset", revision=sha)
        except Exception:  # a failed probe only loses the early check; the transfer checks run as before
            return None
        size = getattr(info, "size", None)
        return size if isinstance(size, int) else None

    def open_file(self, repo: str, sha: str, path: str) -> Iterator[bytes]:
        stream = _ReceivedStream()
        stream.iterator = self._open_file(repo, sha, path, stream.progress)
        return stream

    def _open_file(self, repo: str, sha: str, path: str, measured: SimpleNamespace) -> Iterator[bytes]:
        from huggingface_hub import hf_hub_download, hf_hub_url
        from huggingface_hub.utils import tqdm

        transport = self
        progress_bytes = 0
        transfer_bytes = 0
        has_transfer_progress = False
        transfer_started = False
        http_transfer = False

        class TransferProgress(tqdm):
            # tqdm starts one monitor thread per class, and this class is made for each transfer. Without this
            # every downloaded file leaves a thread behind until the process runs out of them.
            monitor_interval = 0

            def __init__(self, *args, **kwargs):
                nonlocal http_transfer, transfer_started
                transfer_started = True
                http_transfer |= kwargs.get("name") == "huggingface_hub.http_get"
                super().__init__(*args, **kwargs)

            def update(self, n=1):
                nonlocal progress_bytes
                progress_bytes += max(n, 0)
                return super().update(n)

            def update_transfer(self, n):
                nonlocal has_transfer_progress, transfer_bytes
                has_transfer_progress = True
                with transport._received_lock:
                    transfer_bytes += max(n, 0)

            def set_transfer_postfix_str(self, value, refresh=True):
                self.set_postfix_str(value, refresh=refresh)

        # hf_hub_download handles auth, retries and resumable transfer; the
        # temporary copy is streamed into our own cache and removed.
        with tempfile.TemporaryDirectory(prefix="aisim-hf-") as scratch, _http_responses() as responses:
            failure_charge = 0
            try:
                show_external_materials_notice()
                local = hf_hub_download(
                    repo_id=repo,
                    filename=path,
                    repo_type="dataset",
                    revision=sha,
                    token=self._token,
                    local_dir=scratch,
                    tqdm_class=TransferProgress,
                )
            except Exception:
                # HTTP can fail on the GET status before creating its bar.
                # Metadata and Xet credential GETs cannot leave an unmeasured
                # artifact tail. Match the file URL and its redirect chain.
                http_transfer |= _has_artifact_get(responses, hf_hub_url(repo, path, repo_type="dataset", revision=sha))
                if http_transfer or (transfer_started and not has_transfer_progress):
                    # Retain the conservative terminal-failure charge: HTTP
                    # progress cannot bound discarded tails if a custom client
                    # bypasses body accounting. Xet's separate network-byte
                    # callback remains measurable. Metadata failures before
                    # transfer setup have no unmeasured artifact body to charge.
                    failure_charge = sys.maxsize
                raise
            finally:
                # Xet reports reconstruction and network traffic separately.
                # Plain HTTP (and older Hub clients) only report file progress.
                # Count failed attempts too, without charging reconstruction
                # again when Xet has already reported the network bytes.
                received = transfer_bytes if has_transfer_progress else progress_bytes
                if http_transfer:
                    # Both HTTP callbacks report completed file chunks. A
                    # successful resume can still discard raw bytes before
                    # either callback; count the body, without charging twice.
                    # A successful reconnect is bounded by observed progress
                    # and hooked bodies, not an unlimited terminal-failure
                    # charge. Hook the replacement for subsequent responses.
                    _hook_http_client()
                    received = max(received, sum(response.num_bytes_downloaded for response in responses))
                measured.received_bytes = failure_charge + received
                with transport._received_lock:
                    transport.received_bytes += measured.received_bytes
            with open(local, "rb") as stream:
                while chunk := stream.read(_CHUNK):
                    yield chunk


def resolve_revision(transport: Transport | None, repo: str, revision: str, *, offline: bool = False) -> str:
    """Resolve ``revision`` to a full commit SHA. A full SHA needs no network."""
    _check_repo(repo)
    if _FULL_SHA.fullmatch(revision):
        return revision
    if offline or transport is None:
        raise RevisionError(
            f"offline: {repo}@{revision} is not a full commit SHA and cannot be resolved without network"
        )
    sha = transport.resolve_revision(repo, revision)
    if not isinstance(sha, str) or not _FULL_SHA.fullmatch(sha):
        raise RevisionError(f"{repo}@{revision} did not resolve to a full commit SHA")
    return sha


# --------------------------------------------------------------------------- selection and plan


@dataclass(frozen=True)
class Selection:
    """What to fetch. Selectors are required; see the module docstring."""

    category: Category
    configuration_ids: tuple[str, ...] = ()
    model: str | None = None
    hardware: str | None = None
    framework: str | None = None
    framework_version: str | None = None
    operation_family: str | None = None
    purpose: str | None = None
    # Artifact roles to leave out of the plan (for example ``fpm-provenance``,
    # 75 % of the FPM bytes, which no evaluation reads). Manifests are still read.
    exclude_roles: tuple[str, ...] = ()
    # Parallelism dimensions (degree 1 omitted), e.g. ``(("dp", 4), ("ep", 4))``; matches any worker role of an
    # entry that declares parallelism. Parallelism is part of an FPM identity: ``dep4`` and ``tep4`` differ.
    parallelism: tuple[tuple[str, int], ...] | None = None
    # Additional exclusions only for published FPM library entries. Legacy execution-profile preparation
    # verifies every declared artifact, so it must fetch its auxiliary files too.
    library_exclude_roles: tuple[str, ...] = ()
    # Whole-category selection (every matching entry, no identity filter required). The command line
    # allows it for op-latency only; FPM, e2e and eval stay selective.
    select_all: bool = False

    def validate(self) -> None:
        if self.select_all:
            return
        if not self.configuration_ids:
            if self.hardware is None:
                raise SelectionError("selection needs configuration_ids or a hardware filter")
            if self.category in _MODEL_REQUIRED and self.model is None:
                raise SelectionError(f"{self.category} selection needs a model or configuration_ids")

    def matches(self, entry: Entry) -> bool:
        if self.configuration_ids and entry.configuration_id not in self.configuration_ids:
            return False
        if self.purpose is not None and entry.purpose != self.purpose:
            return False
        identity = entry.identity
        for want, have in (
            (self.model, identity.model),
            (self.hardware, identity.hardware),
            (self.framework, identity.framework),
            (self.framework_version, identity.framework_version),
            (self.operation_family, identity.operation_family),
        ):
            if want is not None and want != have:
                return False
        if self.parallelism is not None and identity.parallelism is not None:
            wanted = dict(self.parallelism)
            if not any(dims == wanted for dims in identity.parallelism.values()):
                return False
        return True


@dataclass
class PlannedFile:
    path: str
    bytes: int | None  # None for catalog files whose size is not declared
    sha256: str | None
    role: str  # catalog | index | manifest | artifact
    cached: bool
    format: str | None = None
    schema: str | None = None
    rows: int | None = None


@dataclass
class FetchPlan:
    repo: str
    revision: str  # full commit SHA
    requested_revision: str
    offline: bool
    files: list[PlannedFile] = field(default_factory=list)
    # Offline only: files that are needed but absent, including files whose
    # content (a manifest) could not be read so the closure is incomplete.
    missing: list[str] = field(default_factory=list)
    # Bytes of catalog, index and manifest files downloaded while planning; they count against ``max_bytes``.
    metadata_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return sum(f.bytes or 0 for f in self.files)

    @property
    def uncached_bytes(self) -> int:
        return sum(f.bytes or 0 for f in self.files if not f.cached)

    @property
    def uncached(self) -> list[PlannedFile]:
        return [f for f in self.files if not f.cached]

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "revision": self.revision,
            "requested_revision": self.requested_revision,
            "offline": self.offline,
            "files": [asdict(f) for f in self.files],
            "missing": list(self.missing),
            "total_bytes": self.total_bytes,
            "uncached_bytes": self.uncached_bytes,
            "metadata_bytes": self.metadata_bytes,
        }


@dataclass
class FetchResult:
    plan: FetchPlan
    root: Path  # cache root for this repo + commit
    paths: dict[str, Path]
    downloaded_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "root": str(self.root),
            "paths": {k: str(v) for k, v in self.paths.items()},
            "downloaded_bytes": self.downloaded_bytes,
        }


# --------------------------------------------------------------------------- cache


def _check_repo(repo: str) -> None:
    if not _REPO.fullmatch(repo):
        raise SelectionError(f"invalid repository id: {repo!r}")


def default_cache_dir() -> Path:
    override = os.environ.get("AISIM_DATA_CACHE")
    if override:
        return Path(override)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "aisim" / "data"


class Cache:
    """Files live at ``<root>/<owner>__<name>/<sha>/<path>``; writes are atomic."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else default_cache_dir()

    def commit_root(self, repo: str, sha: str) -> Path:
        _check_repo(repo)
        if not _FULL_SHA.fullmatch(sha):
            raise RevisionError("cache is keyed by a full commit SHA")
        return self.root / repo.replace("/", "__") / sha

    def path_for(self, repo: str, sha: str, path: str) -> Path:
        _relative(path)
        return self.commit_root(repo, sha).joinpath(*path.split("/"))

    def valid(self, repo: str, sha: str, path: str, expected: PlannedFile | None) -> bool:
        """True if the file exists and (when declared) matches size and digest."""
        target = self.path_for(repo, sha, path)
        if target.is_symlink() or not target.is_file():
            return False
        if expected is None or expected.sha256 is None:
            return True
        try:
            if _digest(target) != (expected.sha256, expected.bytes):
                return False
            _verify_parquet(target, path, expected)
            return True
        except OSError:
            return False

    def store(
        self, repo: str, sha: str, path: str, chunks: Iterable[bytes], expected: PlannedFile | None
    ) -> tuple[Path, int]:
        """Stream ``chunks`` to a temp file, verify, then rename into place."""
        target = self.path_for(repo, sha, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
        tmp = Path(tmp_name)
        written = 0
        try:
            with os.fdopen(fd, "wb") as out:
                for chunk in chunks:
                    written += len(chunk)
                    if expected is not None and expected.bytes is not None and written > expected.bytes:
                        raise IntegrityError(path, f"transfer exceeds declared size {expected.bytes}")
                    out.write(chunk)
            if expected is not None:
                _verify_file(tmp, path, expected)
            os.replace(tmp, target)
        except DataFetchError:
            tmp.unlink(missing_ok=True)
            raise
        except BaseException as exc:
            tmp.unlink(missing_ok=True)
            if isinstance(exc, Exception):
                raise TransferError(f"{path}: transfer interrupted: {exc}") from exc
            raise
        finally:
            # Validation can stop a generator while it owns a transport lock.
            # Tracebacks may retain it indefinitely, so release it explicitly.
            if close := getattr(chunks, "close", None):
                close()
        return target, written

    def discard(self, repo: str, sha: str, path: str) -> None:
        self.path_for(repo, sha, path).unlink(missing_ok=True)


def _digest(path: Path) -> tuple[str, int]:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest(), path.stat().st_size


def _verify_file(local: Path, path: str, expected: PlannedFile) -> None:
    digest, size = _digest(local)
    if expected.bytes is not None and size != expected.bytes:
        raise IntegrityError(path, f"size {size} != declared {expected.bytes}")
    if expected.sha256 is not None and digest != expected.sha256:
        raise IntegrityError(path, "SHA-256 mismatch")
    _verify_parquet(local, path, expected)


def _verify_parquet(local: Path, path: str, expected: PlannedFile) -> None:
    if expected.format == "parquet":
        try:
            metadata = pq.read_metadata(local)
            value = (metadata.metadata or {}).get(SCHEMA_METADATA_KEY)
            schema_id = None if value is None else value.decode()
            rows = metadata.num_rows
        except Exception as exc:
            raise IntegrityError(path, f"unreadable Parquet: {exc}") from exc
        # A file published before schema stamping (the byte-identical FPM libraries) has no embedded ID;
        # it can only declare an external schema, never an aisim-* one.
        unstamped_external = (
            schema_id is None and expected.schema is not None and not expected.schema.startswith("aisim-")
        )
        if expected.schema is not None and schema_id != expected.schema and not unstamped_external:
            raise IntegrityError(path, f"schema ID {schema_id!r} != declared {expected.schema!r}")
        if expected.rows is not None and rows != expected.rows:
            raise IntegrityError(path, f"row count {rows} != declared {expected.rows}")


# --------------------------------------------------------------------------- plan


def _ref(artifact: Artifact, role: str, category_roots: Mapping[str, str] | None = None) -> PlannedFile:
    return PlannedFile(
        path=storage_path(artifact.path, category_roots or {}),
        bytes=artifact.bytes,
        sha256=artifact.sha256,
        role=role,
        cached=False,
        format=artifact.format,
        schema=artifact.artifact_schema,
        rows=artifact.rows,
    )


# Every metadata file is refused past this many bytes, independently of its declaration.
_METADATA_CAP_BYTES = 16 * 1024 * 1024


def _check_manifest(manifest: Manifest, entry: Entry, path: str) -> None:
    """The manifest must hash to its own ID and describe exactly the catalog entry that selected it.

    A digest-correct manifest of another hardware or model can carry a copied ID, so its identity and purpose must
    be the entry's before any of its artifacts is planned. The category stamp is not compared: legacy stamps are
    valid where the loader permits them.
    """
    if manifest.configuration_id != configuration_id(manifest.category, manifest.purpose, manifest.identity):
        raise IntegrityError(path, "manifest configuration identity hash mismatch")
    if manifest.configuration_id != entry.configuration_id:
        raise IntegrityError(path, "manifest configuration ID differs from the catalog entry")
    if (manifest.purpose, manifest.identity) != (entry.purpose, entry.identity):
        raise IntegrityError(path, "manifest identity or purpose differs from the catalog entry")


class _Planner:
    def __init__(self, transport: Transport | None, cache: Cache, plan: FetchPlan, budget: int | None = None):
        self.transport, self.cache, self.plan = transport, cache, plan
        self.budget = budget  # what the whole fetch may still download; metadata is charged against it
        self._seen: dict[str, PlannedFile] = {}

    def _add(self, ref: PlannedFile) -> None:
        prior = self._seen.get(ref.path)
        if prior is not None:
            # Every declared fact that is verified after download must agree, or the first declaration would
            # silently decide what the second one was supposed to check.
            fields = ("sha256", "bytes", "format", "schema", "rows")
            if any(getattr(prior, f) != getattr(ref, f) for f in fields):
                raise IntegrityError(ref.path, "declared with conflicting digests or verification fields")
            return
        ref.cached = self.cache.valid(self.plan.repo, self.plan.revision, ref.path, ref)
        self._seen[ref.path] = ref
        self.plan.files.append(ref)

    def read(self, ref: PlannedFile, validate: Callable[[bytes], Any] | None = None) -> bytes | None:
        """Bytes of a metadata file (catalog/index/manifest), fetching if online.

        Metadata is small and needed to expand the closure, so it is downloaded
        during planning (and counted as cached afterwards). Offline, a missing
        file is recorded and None is returned. ``validate`` (raising
        :class:`IntegrityError`) checks a file that has no declared digest before it is installed; an online
        call replaces a cached copy that fails it, and an invalid transfer is never cached.
        """
        plan = self.plan
        if ref.bytes is not None and ref.bytes > _METADATA_CAP_BYTES:
            raise IntegrityError(ref.path, f"metadata declaration exceeds {_METADATA_CAP_BYTES} bytes")
        online = not plan.offline and self.transport is not None
        if self.cache.valid(plan.repo, plan.revision, ref.path, ref):
            with self.cache.path_for(plan.repo, plan.revision, ref.path).open("rb") as handle:
                data = handle.read(_METADATA_CAP_BYTES + 1)  # bounded: an oversized file is never read whole
            try:
                # An oversized cached copy fails like any other invalid one: an online call repairs it.
                if len(data) > _METADATA_CAP_BYTES:
                    raise IntegrityError(ref.path, f"metadata exceeds {_METADATA_CAP_BYTES} bytes")
                if validate is not None:
                    validate(data)
            except IntegrityError:
                if not online:
                    raise
            else:
                self._add(ref)
                return data
        if not online:
            self._add(ref)
            plan.missing.append(ref.path)
            return None
        # Bounded while it is received: the declared size (or a fixed cap when none is declared) and the remaining
        # budget stop an oversized stream before it is held in memory. A transport that finishes the whole
        # download before yielding (Hugging Face) can only be checked once its bytes arrive.
        limit = ref.bytes if ref.bytes is not None else _METADATA_CAP_BYTES
        size = ref.bytes
        if size is None and (probe := getattr(self.transport, "file_size", None)) is not None:
            # No declared size, and a transport that cannot be stopped mid-transfer: ask for it before any byte moves.
            size = probe(plan.repo, plan.revision, ref.path)
            if size is not None and size > _METADATA_CAP_BYTES:
                raise IntegrityError(ref.path, f"metadata is {size} bytes, over the {_METADATA_CAP_BYTES}-byte cap")
        if self.budget is not None and plan.metadata_bytes + (size or 1) > self.budget:
            self._add(ref)
            raise BudgetExceededError(plan, self.budget)
        chunks: list[bytes] = []
        before = getattr(self.transport, "received_bytes", None)
        yielded = charged = 0
        stream = None

        def charge():
            nonlocal charged
            received = _received_bytes(self.transport, stream, before, yielded)
            plan.metadata_bytes += received - charged
            charged = received

        try:
            stream = _open_accounted_stream(self.transport, plan.repo, plan.revision, ref.path)
            for chunk in stream:
                yielded += len(chunk)
                charge()
                if yielded > limit:
                    raise IntegrityError(ref.path, f"metadata transfer exceeds {limit} bytes")
                if self.budget is not None and plan.metadata_bytes > self.budget:
                    raise BudgetExceededError(plan, self.budget)
                chunks.append(chunk)
        finally:
            # Buffered transports can receive more than they yield, including
            # transfers interrupted before their first chunk. Charge now so
            # every subsequent metadata/support/artifact admission sees it.
            try:
                if close := getattr(stream, "close", None):
                    close()
            finally:
                charge()
        if self.budget is not None and plan.metadata_bytes > self.budget:
            raise BudgetExceededError(plan, self.budget)
        if validate is not None:
            validate(b"".join(chunks))
        # ``store`` verifies a temporary file and atomically replaces the destination, so an existing entry
        # (possibly another reader's verified download) is never removed ahead of a transfer that may fail.
        self.cache.store(plan.repo, plan.revision, ref.path, chunks, ref)
        self._add(ref)
        return self.cache.path_for(plan.repo, plan.revision, ref.path).read_bytes()


def plan(
    selection: Selection,
    *,
    repo: str,
    revision: str,
    transport: Transport | None = None,
    cache: Cache | None = None,
    offline: bool = False,
    max_bytes: int | None = None,
    _resolved: str | None = None,
) -> FetchPlan:
    """List the files a selection needs: catalog, index, manifests and artifacts.

    ``revision`` is resolved to a SHA once. Online, small metadata files are
    downloaded to expand the dependency closure; artifacts are never downloaded
    here. Offline, nothing is downloaded and absent files go in ``missing``.
    """
    selection.validate()
    repo, revision, transport = _resolve_source(repo, revision, transport, selection.category)
    cache = cache or Cache()
    sha = _resolved or resolve_revision(transport, repo, revision, offline=offline)
    out = FetchPlan(repo=repo, revision=sha, requested_revision=revision, offline=offline)
    planner = _Planner(transport, cache, out, budget=max_bytes)

    def parse(model, raw: bytes, path: str):
        try:
            return model.model_validate_json(raw)
        except ValidationError as exc:
            raise IntegrityError(path, f"invalid {model.__name__}: {exc.error_count()} error(s)") from exc

    raw = planner.read(
        PlannedFile(DATASET_INDEX_PATH, None, None, "catalog", False),
        validate=lambda data: parse(DatasetIndex, data, DATASET_INDEX_PATH),
    )
    if raw is None:
        return out
    dataset = parse(DatasetIndex, raw, DATASET_INDEX_PATH)
    category_roots = {name: ref.root for name, ref in dataset.categories.items()}

    reference = dataset.categories.get(selection.category)
    if reference is None:
        raise SelectionError(f"dataset has no {selection.category!r} category")
    raw = planner.read(_ref(reference.index, "index", category_roots))
    if raw is None:
        return out
    index = parse(CategoryIndex, raw, reference.index.path)
    if index.category != selection.category:
        raise IntegrityError(reference.index.path, f"category index names {index.category!r}, not the requested one")
    entries = [e for e in index.entries if selection.matches(e)]
    if not entries:
        raise SelectionError("selection matched no catalog entries")
    for artifact in index.support:  # files every selection of the category needs, e.g. the op-latency lookups
        planner._add(_ref(artifact, "artifact", category_roots))
    for entry in entries:
        raw = planner.read(_ref(entry.manifest, "manifest", category_roots))
        if raw is None:
            continue
        manifest = parse(Manifest, raw, entry.manifest.path)
        _check_manifest(manifest, entry, entry.manifest.path)
        excluded = selection.exclude_roles
        prediction_only = selection.library_exclude_roles and any(a.role == "fpm-library" for a in manifest.artifacts)
        if prediction_only:
            excluded = (*excluded, *selection.library_exclude_roles)
        for artifact in manifest.artifacts:
            if artifact.role not in excluded and (
                not prediction_only or artifact.role in ("fpm-library", "fpm-library-metadata")
            ):
                planner._add(_ref(artifact, "artifact", category_roots))
    out.files.sort(key=lambda f: f.path)
    if offline:
        out.missing = sorted({*out.missing, *(f.path for f in out.files if not f.cached)})
    return out


# --------------------------------------------------------------------------- fetch


def fetch(
    selection: Selection,
    *,
    repo: str,
    revision: str = "main",
    transport: Transport | None = None,
    cache: Cache | None = None,
    max_bytes: int | None = None,
    allow_over_budget: bool = False,
    offline: bool = False,
    pinned_sha: str | None = None,
) -> FetchResult:
    """Resolve once, plan, enforce the budget, then download and verify.

    ``max_bytes`` bounds the bytes still to download (cached files cost
    nothing); a larger plan raises :class:`BudgetExceededError` before any
    artifact transfer unless ``allow_over_budget`` is set. Offline with any
    file missing raises :class:`OfflineMissingError` listing every such file.
    ``pinned_sha`` is a commit an earlier plan already resolved for ``revision``: it is used instead of resolving
    the revision again, while ``repo`` and ``revision`` still select the source, so a retired repository's alias and
    its path mapping apply to a commit that belongs to the successor.
    """
    if max_bytes is not None and max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    if pinned_sha is not None and not _FULL_SHA.fullmatch(pinned_sha):
        raise RevisionError(f"pinned_sha must be a full 40-hex commit SHA, got {pinned_sha!r}")
    repo, revision, transport = _resolve_source(repo, revision, transport, selection.category)
    cache = cache or Cache()
    sha = pinned_sha or resolve_revision(transport, repo, revision, offline=offline)
    result_plan = plan(
        selection,
        repo=repo,
        revision=revision,
        transport=transport,
        cache=cache,
        offline=offline,
        max_bytes=None if allow_over_budget else max_bytes,
        _resolved=sha,
    )
    if offline or transport is None:
        # Without a transport the cache is all there is: a miss is a typed error, never an assertion.
        absent = sorted({*result_plan.missing, *(f.path for f in result_plan.files if not f.cached)})
        if absent:
            raise OfflineMissingError(absent)
    elif (
        max_bytes is not None
        and result_plan.metadata_bytes + result_plan.uncached_bytes > max_bytes
        and not allow_over_budget
    ):
        raise BudgetExceededError(result_plan, max_bytes)

    downloaded = 0
    for f in result_plan.files:
        if f.cached:
            continue
        if (
            max_bytes is not None
            and not allow_over_budget
            and result_plan.metadata_bytes + downloaded + (f.bytes or 0) > max_bytes
        ):
            raise BudgetExceededError(result_plan, max_bytes, downloaded_bytes=downloaded)
        before = getattr(transport, "received_bytes", None)
        stream = _open_accounted_stream(transport, repo, sha, f.path)
        _, size = cache.store(repo, sha, f.path, stream, f)
        downloaded += _received_bytes(transport, stream, before, size)
        f.cached = True
        if max_bytes is not None and not allow_over_budget and result_plan.metadata_bytes + downloaded > max_bytes:
            raise BudgetExceededError(result_plan, max_bytes, downloaded_bytes=downloaded)
    paths = {f.path: cache.path_for(repo, sha, f.path) for f in result_plan.files}
    return FetchResult(plan=result_plan, root=cache.commit_root(repo, sha), paths=paths, downloaded_bytes=downloaded)


def load_category_index(
    category: Category,
    *,
    repo: str,
    revision: str,
    transport: Transport | None = None,
    cache: Cache | None = None,
    offline: bool = False,
    max_bytes: int | None = None,
    _accounting: FetchPlan | None = None,
) -> tuple[str, CategoryIndex, DatasetIndex]:
    """Resolve ``revision`` once and read the dataset and category indexes (a few KB).

    Returns ``(full_sha, category_index, dataset_index)``. Use it to choose
    configuration IDs before any artifact is planned or downloaded.
    """
    repo, revision, transport = _resolve_source(repo, revision, transport, category)
    cache = cache or Cache()
    sha = resolve_revision(transport, repo, revision, offline=offline)
    out = (
        _accounting
        if _accounting is not None
        else FetchPlan(repo=repo, revision=sha, requested_revision=revision, offline=offline)
    )
    planner = _Planner(transport, cache, out, budget=max_bytes)

    def parse(model, raw: bytes | None, path: str):
        if raw is None:
            raise OfflineMissingError([path])
        try:
            return model.model_validate_json(raw)
        except ValidationError as exc:
            raise IntegrityError(path, f"invalid {model.__name__}: {exc.error_count()} error(s)") from exc

    dataset = parse(
        DatasetIndex,
        planner.read(
            PlannedFile(DATASET_INDEX_PATH, None, None, "catalog", False),
            validate=lambda data: parse(DatasetIndex, data, DATASET_INDEX_PATH),
        ),
        DATASET_INDEX_PATH,
    )
    reference = dataset.categories.get(category)
    if reference is None:
        raise SelectionError(f"dataset has no {category!r} category")
    category_roots = {name: ref.root for name, ref in dataset.categories.items()}
    index = parse(CategoryIndex, planner.read(_ref(reference.index, "index", category_roots)), reference.index.path)
    if index.category != category:
        raise IntegrityError(reference.index.path, f"category index names {index.category!r}, not {category!r}")
    return sha, index, dataset


def _load_entry_manifests(
    category: Category,
    *,
    selection: Selection,
    repo: str,
    revision: str,
    transport: Transport | None = None,
    cache: Cache | None = None,
    offline: bool = False,
    max_bytes: int | None = None,
    _accounting: FetchPlan | None = None,
    allow_missing: bool = False,
) -> list[Manifest]:
    """Read verified selected manifests without planning or fetching their artifacts."""
    if allow_missing and not offline:
        raise ValueError("allow_missing requires offline manifest discovery")
    selection.validate()
    if selection.category != category:
        raise SelectionError("manifest selection must name the requested category")
    repo, revision, transport = _resolve_source(repo, revision, transport, category)
    cache = cache or Cache()
    sha = resolve_revision(transport, repo, revision, offline=offline)
    accounting = (
        _accounting
        if _accounting is not None
        else FetchPlan(repo=repo, revision=sha, requested_revision=revision, offline=offline)
    )
    _, index, dataset = load_category_index(
        category,
        repo=repo,
        revision=sha,
        transport=transport,
        cache=cache,
        offline=offline,
        max_bytes=max_bytes,
        _accounting=accounting,
    )
    planner = _Planner(transport, cache, accounting, budget=max_bytes)
    category_roots = {name: ref.root for name, ref in dataset.categories.items()}
    manifests = []
    for entry in index.entries:
        if not selection.matches(entry):
            continue
        ref = _ref(entry.manifest, "manifest", category_roots)
        raw = planner.read(ref)
        if raw is None:
            if os.path.lexists(cache.path_for(repo, sha, ref.path)):
                raise IntegrityError(ref.path, "cached manifest failed verification")
            if allow_missing:
                continue
            raise OfflineMissingError([ref.path])
        try:
            manifest = Manifest.model_validate_json(raw)
        except ValidationError as exc:
            raise IntegrityError(ref.path, f"invalid Manifest: {exc.error_count()} error(s)") from exc
        _check_manifest(manifest, entry, ref.path)
        manifests.append(manifest)
    return manifests


def fetch_support(
    category: Category,
    *,
    repo: str,
    revision: str,
    transport: Transport | None = None,
    cache: Cache | None = None,
    offline: bool = False,
    max_bytes: int | None = None,
    _accounting: FetchPlan | None = None,
) -> tuple[str, CategoryIndex, dict[str, Path]]:
    """Read a category index and fetch only its ``support`` files (a few KB), verified.

    Returns ``(full_sha, category_index, {dataset path: local file})``. Use it for policy a selection depends on
    (the op-latency version slots) before any entry is chosen.
    """
    repo, revision, transport = _resolve_source(repo, revision, transport, category)
    cache = cache or Cache()
    sha = resolve_revision(transport, repo, revision, offline=offline)
    accounting = (
        _accounting
        if _accounting is not None
        else FetchPlan(repo=repo, revision=sha, requested_revision=revision, offline=offline)
    )
    sha, index, dataset = load_category_index(
        category,
        repo=repo,
        revision=sha,
        transport=transport,
        cache=cache,
        offline=offline,
        max_bytes=max_bytes,
        _accounting=accounting,
    )
    planner = _Planner(transport, cache, accounting, budget=max_bytes)
    paths: dict[str, Path] = {}
    category_roots = {name: ref.root for name, ref in dataset.categories.items()}
    for artifact in index.support:
        ref = _ref(artifact, "artifact", category_roots)
        if planner.read(ref) is None:
            raise OfflineMissingError([ref.path])
        paths[ref.path] = cache.path_for(repo, sha, ref.path)
    return sha, index, paths


def clear_cache(cache: Cache, repo: str, sha: str) -> None:
    """Remove one commit's cached files."""
    shutil.rmtree(cache.commit_root(repo, sha), ignore_errors=True)
