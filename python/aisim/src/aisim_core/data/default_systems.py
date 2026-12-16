# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The default ``systems/`` root: packaged specs plus op-latency data from the pinned dataset.

Operation tables are no longer packaged. The default systems root is composed on first use from the
``ai-dynamo/aisim-data`` revision named in ``op_latency_pin.json`` (a full commit SHA that ships in the wheel):

1. fetch every ``op-latency`` entry of that revision into the data cache (``AISIM_DATA_CACHE``; a warm cache
   makes no network call, a cold one downloads and hash-verifies),
2. write one ``systems/`` root next to it with :func:`~aisim_core.data.op_tree.load_op_latency_tree`, which
   also copies the packaged specs, profiles and version tables,
3. return that root; later processes reuse it without reading the dataset cache again.

Overrides, all explicit and never silently replaced by other data:

* ``systems_paths`` / ``AICONFIGURATOR_SYSTEMS_PATH`` name a root directly and skip this module.
* ``AISIM_OP_LATENCY_DATASET=<repo>@<full commit SHA>`` selects another revision.
* ``AISIM_OP_LATENCY_LOCAL=<dir>`` uses a local dataset-layout directory (no network).
* ``AISIM_DATA_OFFLINE=1`` forbids any download; ``AISIM_DATA_CACHE`` and ``AISIM_DATA_MAX_BYTES`` apply as for
  :func:`~aisim_core.data.ensure.pin_from_environment`.

Missing, unverifiable or offline-uncached data raises :class:`~aisim_core.data.ensure.MissingDataError`;
there is no packaged fallback.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

from aisim_core.data.ensure import (
    DEFAULT_MAX_BYTES,
    DataPin,
    DataTooLargeError,
    EnsuredData,
    MissingDataError,
    _local_catalog_revision,
    _pin_download_budget,
    _resolved_pin,
)
from aisim_core.data.fetch import (
    BudgetExceededError,
    Cache,
    DataFetchError,
    OfflineMissingError,
    PlannedFile,
    RevisionError,
    Selection,
    SelectionError,
    Transport,
    _open_accounted_stream,
    _received_bytes,
    _ReceivedStream,
    _resolve_source,
    fetch,
    plan,
    resolve_revision,
)
from aisim_core.data.op_schema import DATA_PREFIX, QUERY_VERSIONS_NAME, REUSE_MANIFEST_NAME
from aisim_core.data.op_tree import load_op_latency_tree
from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

PIN_FILE = Path(__file__).with_name("op_latency_pin.json")
DATASET_ENV = "AISIM_OP_LATENCY_DATASET"
LOCAL_ENV = "AISIM_OP_LATENCY_LOCAL"
# A supervising process names a file here; it exists for as long as a first-use download runs.
DOWNLOAD_MARKER_ENV = "_AISIM_DOWNLOAD_MARKER"
MARKER = ".aisim-default-systems.json"
_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
_LOOKUP_FILES = tuple(f"{DATA_PREFIX}/{name}.parquet" for name in (REUSE_MANIFEST_NAME, QUERY_VERSIONS_NAME))
_WORKERS = 16
_resolved: dict[tuple, tuple[str, str]] = {}
_resolved_roots: dict[tuple, set[str]] = {}


def op_latency_pin() -> tuple[str, str]:
    """``(repo, full commit SHA)`` this release reads op-latency data from (``op_latency_pin.json``)."""
    pin = json.loads(PIN_FILE.read_text(encoding="utf-8"))
    repo, revision = pin["repo_id"], pin["revision"]
    if not _FULL_SHA.fullmatch(revision):
        raise ValueError(f"{PIN_FILE.name} must pin a full commit SHA, got {revision!r}")
    return repo, revision


def _settings(env: Mapping[str, str]) -> tuple:
    local = env.get(LOCAL_ENV)
    repo, revision = op_latency_pin()
    spec = env.get(DATASET_ENV)
    if spec:
        repo, sep, revision = spec.partition("@")
        if not sep or not repo or not revision:
            raise ValueError(f"{DATASET_ENV} must be <owner>/<name>@<revision>")
    return (
        repo,
        revision,
        str(Path(local).absolute()) if local else None,
        env.get("AISIM_DATA_OFFLINE", "").lower() in {"1", "true", "yes"},
        env.get("AISIM_DATA_CACHE") or None,
        int(env.get("AISIM_DATA_MAX_BYTES") or DEFAULT_MAX_BYTES),
    )


def default_systems_path(*, transport: Transport | None = None) -> str:
    """The composed default ``systems/`` root (built on first use, then reused). Raises, never falls back."""
    settings = _settings(os.environ)
    key = (*settings, id(transport) if transport is not None else None)
    from aisim_core.data.ensure import _download_budgets

    # Outside an immutable request, reuse the already composed default even
    # when a symbolic revision endpoint is temporarily unavailable.
    if settings[2] is None and _download_budgets.get() is None:
        cached = _resolved.get(key)
        if cached is not None:
            return cached[1]
    pin, transport = _resolved_pin(_default_pin(settings), transport)
    # Capture the cache entry after pinning this request, so an interleaved
    # request cannot replace either the release or the root we return.
    cached = _resolved.get(key)
    if cached is not None and cached[0] == pin.revision:
        if pin.local_root is not None:
            _check_local_lookup_binding(pin.local_root, Path(cached[1]), pin.revision)
        return cached[1]
    out = EnsuredData(config={})
    _, _, transport = _resolve_source(pin.repo, pin.revision, transport, "op-latency")
    with _pin_download_budget(out, pin):
        counted = _FleetCountingTransport(transport, out._reserve_download) if transport is not None else None
        try:
            root = _compose(
                pin.repo,
                pin.revision,
                settings[2],
                pin.offline,
                settings[4],
                max(pin.max_bytes - out.downloaded_bytes, 0),
                transport=counted,
            )
        except DataTooLargeError as exc:
            raise DataTooLargeError(
                out.downloaded_bytes + exc.uncached_bytes,
                pin.max_bytes,
                exc.command,
                already_downloaded=out.downloaded_bytes + (counted.downloaded_bytes if counted else 0),
            ) from exc
        finally:
            if counted is not None:
                out.downloaded_bytes += counted.downloaded_bytes
    _resolved_roots.setdefault(key, set()).add(str(root))
    _resolved[key] = pin.revision, str(root)
    return str(root)


def _default_pin(settings: tuple) -> DataPin:
    repo, revision, local, offline, cache_dir, max_bytes = settings
    return DataPin(
        repo=repo,
        revision=_local_catalog_revision(Path(local)) if local is not None else revision,
        local_root=Path(local) if local is not None else None,
        offline=offline,
        cache_dir=Path(cache_dir) if cache_dir is not None else None,
        max_bytes=max_bytes,
    )


def default_backend_version(
    system: str,
    backend: str,
    requested: str,
    *,
    extra_roots: tuple[str, ...] = (),
    policy: Mapping | None = None,
) -> str:
    """Resolve fitted aliases from policy/catalog inputs, including mixed-root fleet ``next``."""
    from aisim_core.data.ensure import _backend_version_from_pin

    pin = _default_pin(_settings(os.environ))
    if not extra_roots and policy is None:
        return _backend_version_from_pin(
            pin, system, backend, requested, catalog_revision=pin.revision if pin.local_root is not None else None
        )
    from aisim_core.data.ensure import _measurement_versions, _slot_version, _version_policy
    from aisim_core.sdk.perf_database import _derive_fleet_next, _version_sort_tuple

    pin, transport = _resolved_pin(pin, None)
    out = EnsuredData(config={})
    with _pin_download_budget(out, pin):
        index, default_policy = _version_policy(
            pin,
            transport,
            out,
            allow_legacy_local=True,
            catalog_revision=pin.revision if pin.local_root is not None else None,
        )
        document = default_policy if policy is None else policy
        explicit_next = None
        current = (document.get("defaults") or {}).get(backend, {}).get("current")
        overrides = document.get("overrides") or {}
        if requested == "next" and current and overrides.get(system, {}).get(backend) is None:
            # Explicit measurements establish a lower bound. Older default
            # releases and the same literal cannot change next, even when cold
            # or unavailable offline. Frozen systems do not advertise next.
            frozen = frozenset(hw for hw, settings in overrides.items() if settings.get(backend))
            explicit_next = _derive_fleet_next(extra_roots, backend, current, frozen)
        next_versions = (
            _measurement_versions(index, pin, transport, out, system, backend, document, lower_bound=explicit_next)
            if requested == "next"
            else None
        )
    versions = {
        (entry.identity.hardware, entry.identity.framework, entry.identity.framework_version) for entry in index.entries
    }
    version = _slot_version(
        system, backend, requested, versions, document, snapshot_backed=True, next_versions=next_versions
    )
    if explicit_next is not None:
        version = max(version, explicit_next, key=_version_sort_tuple)
    return version


def resolved_default_systems_path() -> str | None:
    """The default root if already composed in this process (never builds or downloads)."""
    from aisim_core.data.ensure import _download_budgets, resolved_data_revisions

    try:
        settings = _settings(os.environ)
        cached = _resolved.get((*settings, None))
        if cached is None:
            return None
        # Normalize repository aliases locally, just as the composing loader
        # does, without resolving a remote branch or tag.
        repo, revision, _ = _resolve_source(*settings[:2], None)
        # A probe must not refresh a moving ref. Match a revision already pinned
        # by this request, or reuse the last composed root outside a request.
        pinned = (
            _local_catalog_revision(Path(settings[2]))
            if settings[2] is not None
            else next(
                (sha for source, ref, sha in resolved_data_revisions() or () if (source, ref) == (repo, revision)),
                revision if _FULL_SHA.fullmatch(revision) else None,
            )
        )
        if pinned is None and _download_budgets.get() is not None:
            return None  # this request has not resolved the symbolic ref yet
        if pinned is not None and cached[0] != pinned:
            return None
        if settings[2] is not None:
            _check_local_lookup_binding(Path(settings[2]), Path(cached[1]), pinned)
        return cached[1]
    except (ValueError, OSError):
        return None


def is_resolved_default_systems_path(root: str) -> bool:
    """Recognize earlier default expansions even after a symbolic ref advances; never fetch data."""
    try:
        return root in _resolved_roots.get((*_settings(os.environ), None), ())
    except (ValueError, OSError):
        return False


def clear_default_systems_cache() -> None:
    """Forget composed roots held by this process (tests); the on-disk cache is untouched."""
    _resolved.clear()
    _resolved_roots.clear()


def _specs_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in sorted(PACKAGED_SYSTEMS_DIR.rglob("*")):
        if path.is_file() and path.relative_to(PACKAGED_SYSTEMS_DIR).parts[0] != "data":
            stat = path.stat()
            digest.update(f"{path.relative_to(PACKAGED_SYSTEMS_DIR)}\0{stat.st_size}\0{stat.st_mtime_ns}\0".encode())
    return digest.hexdigest()[:12]


def _check_local_lookup_binding(tree: Path, systems: Path, revision: str) -> None:
    """Legacy catalogs do not pin their lookup tables; compare them before reusing a root."""
    from aisim_core.data.op_tree import _op_latency_index, lookup_yaml

    try:
        index = _op_latency_index(tree, catalog_revision=revision)
        if "support" in index.model_fields_set:
            return
        for name in (QUERY_VERSIONS_NAME, REUSE_MANIFEST_NAME):
            expected = lookup_yaml(tree / DATA_PREFIX / f"{name}.parquet")
            if (systems / f"{name}.yaml").read_bytes() != expected:
                raise ValueError(f"legacy local {name} differs from the composed root; clear the data cache and retry")
    except (OSError, ValueError) as exc:
        raise MissingDataError(f"op-latency data at {tree} failed verification: {exc}") from exc


def _compose(
    repo: str,
    revision: str,
    local: str | None,
    offline: bool,
    cache_dir: str | None,
    max_bytes: int,
    *,
    transport: Transport | None,
) -> Path:
    cache = Cache(cache_dir)
    tree: Path | None = None
    if local is not None:
        tree = Path(local)
        index = tree / "catalog" / "dataset.json"
        if not index.is_file():
            raise MissingDataError(f"{LOCAL_ENV}={local} is not a dataset-layout directory (no catalog/dataset.json)")
        name = "local-" + revision[:16]
        source = {"source": "local", "root": local}
    else:
        sha = revision
        if not _FULL_SHA.fullmatch(revision):  # a branch or tag: only the dataset knows its commit
            tree, sha = _ensure_tree(repo, revision, cache, offline, max_bytes, transport)
        name = f"{repo.replace('/', '__')}-{sha}"
        source = {"source": "hf", "repo": repo, "revision": sha}
    destination = cache.root / "systems" / f"{name}-{_specs_fingerprint()}"
    if (destination / MARKER).is_file():
        if local is not None:
            _check_local_lookup_binding(tree, destination, revision)
        return destination
    if tree is None:  # a full commit SHA names its root, so the dataset is fetched and verified only to build it
        tree, _ = _ensure_tree(repo, revision, cache, offline, max_bytes, transport)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=destination.parent, prefix=".compose-")) / "systems"
    try:
        load_op_latency_tree(tree, staging, catalog_revision=revision if local is not None else None)
        (staging / MARKER).write_text(json.dumps(source, sort_keys=True) + "\n")
        try:
            os.rename(staging, destination)  # atomic; a concurrent process may have won
        except OSError:
            if not (destination / MARKER).is_file():
                raise
            if local is not None:
                _check_local_lookup_binding(tree, destination, revision)
    except DataFetchError:
        raise
    except Exception as exc:
        raise MissingDataError(f"op-latency data at {tree} failed verification: {exc}") from exc
    finally:
        shutil.rmtree(staging.parent, ignore_errors=True)
    return destination


def _ensure_tree(
    repo: str, revision: str, cache: Cache, offline: bool, max_bytes: int, transport: Transport | None
) -> tuple[Path, str]:
    where = f"{repo}@{revision}"
    try:
        return _fetch_all(repo, revision, cache, offline=True, max_bytes=max_bytes, transport=None)
    except (OfflineMissingError, RevisionError) as exc:
        if offline:
            raise MissingDataError(
                f"offline: op-latency data {where} is not fully cached ({exc}); there is no fallback to other "
                f"data. Unset AISIM_DATA_OFFLINE once to download it, or set {LOCAL_ENV}."
            ) from exc
    if transport is None:
        from aisim_core.data.fetch import HfTransport

        transport = HfTransport()
    print(f"aisim: fetching op-latency data {where} into {cache.root}; a first use can take minutes", file=sys.stderr)
    try:
        with _download_marker():
            return _fetch_all(repo, revision, cache, offline=False, max_bytes=max_bytes, transport=transport)
    except DataTooLargeError:
        raise
    except BudgetExceededError as exc:
        raise DataTooLargeError(
            exc.plan.uncached_bytes + exc.plan.metadata_bytes,
            max_bytes,
            f"aisim data fetch --category op-latency --repo {repo}",
        ) from exc
    except (DataFetchError, SelectionError, OSError) as exc:
        raise MissingDataError(f"cannot obtain op-latency data {where}: {exc}", source=where) from exc


@contextmanager
def _download_marker() -> Iterator[None]:
    """Hold the supervisor's marker file, when one is named, while a fetch from the Hub runs."""
    marker = os.environ.get(DOWNLOAD_MARKER_ENV)
    if marker:
        with suppress(OSError):  # a signal to the supervisor only: the download never depends on it
            Path(marker).touch()
    try:
        yield
    finally:
        if marker:
            with suppress(OSError):
                Path(marker).unlink()


def _download(transport: Transport, cache: Cache, repo: str, sha: str, f: PlannedFile) -> None:
    cache.store(repo, sha, f.path, transport.open_file(repo, sha, f.path), f)


class _FleetCountingTransport:
    """Count concurrent fleet downloads once, including a buffered transfer that fails before yielding."""

    def __init__(self, transport: Transport, reserve=None):
        self.transport = transport
        self._downloaded = 0
        self._lock = threading.Lock()
        self._reserve = reserve
        self._max_bytes = None
        self._sizes = {}
        self._reserved = 0

    def limit(self, max_bytes, files):
        """Reserve declared bytes as each queued file starts, beside completed charges."""
        with self._lock:
            self._max_bytes = max_bytes
            self._sizes = {f.path: f.bytes or 0 for f in files}

    def __getattr__(self, name):
        return getattr(self.transport, name)

    @property
    def downloaded_bytes(self):
        with self._lock:
            return self._downloaded

    def open_file(self, repo, sha, path):
        counted = _ReceivedStream()
        counted.iterator = self._open_file(repo, sha, path, counted.progress)
        return counted

    def _open_file(self, repo, sha, path, progress):
        reservation = 0
        with self._lock:
            reservation = self._sizes.get(path, 0)
            required = self._downloaded + self._reserved + reservation
            if self._max_bytes is not None and required > self._max_bytes:
                raise DataTooLargeError(
                    required,
                    self._max_bytes,
                    f"aisim data fetch --category op-latency --repo {repo}",
                    already_downloaded=self._downloaded,
                )
            if self._reserve is not None:
                # Fleet transfers run in parallel threads. Persist the shared
                # reservation once, before any thread opens the transport.
                self._reserve()
                self._reserve = None
            self._reserved += reservation
        stream = None
        yielded = charged = 0

        def charge():
            nonlocal charged, reservation
            received = _received_bytes(self.transport, stream, None, yielded)
            progress.received_bytes = received
            with self._lock:
                delta = received - charged
                self._downloaded += delta
                released = min(reservation, delta)
                reservation -= released
                self._reserved -= released
            charged = received

        def check_budget():
            # Legacy transfers waiting on the serialization lock may have
            # been admitted before a preceding retry exhausted the allowance.
            with self._lock:
                required = self._downloaded + self._reserved
                if self._max_bytes is not None and required > self._max_bytes:
                    raise DataTooLargeError(
                        required,
                        self._max_bytes,
                        f"aisim data fetch --category op-latency --repo {repo}",
                        already_downloaded=self._downloaded,
                    )

        try:
            stream = _open_accounted_stream(self.transport, repo, sha, path, before_open=check_budget)
            iterator = iter(stream)
            done = object()
            while True:
                check_budget()
                chunk = next(iterator, done)
                if chunk is done:
                    break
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
                    with self._lock:
                        self._reserved -= reservation


def _fetch_all(
    repo: str, revision: str, cache: Cache, *, offline: bool, max_bytes: int, transport: Transport | None
) -> tuple[Path, str]:
    sha = resolve_revision(transport, repo, revision, offline=offline)
    selection = Selection(category="op-latency", select_all=True)
    common = {"repo": repo, "revision": sha, "transport": transport, "cache": cache}
    if not offline:
        if not isinstance(transport, _FleetCountingTransport):
            transport = _FleetCountingTransport(transport)
            common["transport"] = transport
        # One fleet plan avoids re-reading shared metadata per hardware and
        # charges that metadata before admitting the concurrent table transfer.
        fleet = plan(selection, **common, max_bytes=max_bytes)
        fleet.metadata_bytes = max(fleet.metadata_bytes, getattr(transport, "downloaded_bytes", 0))
        if fleet.metadata_bytes + fleet.uncached_bytes > max_bytes:
            raise BudgetExceededError(fleet, max_bytes)
        transport.limit(max_bytes, fleet.uncached)
        try:
            with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
                list(pool.map(lambda f: _download(transport, cache, repo, sha, f), fleet.uncached))
        except DataTooLargeError as exc:
            # Workers that were already receiving must drain before reporting
            # the actual charge; rejected reservations did not transfer bytes.
            observed = transport.downloaded_bytes
            raise DataTooLargeError(
                observed if observed > max_bytes else exc.uncached_bytes,
                max_bytes,
                exc.command,
                already_downloaded=observed,
            ) from exc
        observed = getattr(transport, "downloaded_bytes", 0)
        if observed > max_bytes:
            raise DataTooLargeError(
                observed,
                max_bytes,
                f"aisim data fetch --category op-latency --repo {repo}",
                already_downloaded=observed,
            )
    # Verify the complete fleet again without allowing another transfer.
    fetch(selection, repo=repo, revision=sha, transport=None, cache=cache, offline=True)
    for path in _LOOKUP_FILES:
        if cache.valid(repo, sha, path, None):
            continue
        if offline or transport is None:
            raise OfflineMissingError([path])
        probe = getattr(transport, "file_size", None)
        size = probe(repo, sha, path) if probe is not None else None
        observed = transport.downloaded_bytes
        if size is not None and observed + size > max_bytes:
            raise DataTooLargeError(
                observed + size,
                max_bytes,
                f"aisim data fetch --category op-latency --repo {repo}",
                already_downloaded=observed,
            )
        # A probe reserves budget; it is not an integrity declaration. Legacy
        # lookup contents still authenticate themselves via embedded checksums.
        transport.limit(max_bytes, [PlannedFile(path, size, None, "catalog", False)])
        lookup = PlannedFile(path, None, None, "catalog", False)
        cache.store(repo, sha, path, transport.open_file(repo, sha, path), lookup)
        observed = transport.downloaded_bytes
        if observed > max_bytes:
            raise DataTooLargeError(
                observed,
                max_bytes,
                f"aisim data fetch --category op-latency --repo {repo}",
                already_downloaded=observed,
            )
    return cache.commit_root(repo, sha), sha
