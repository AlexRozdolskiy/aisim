# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generator-driven Kubernetes execution for an immutable FPM plan."""

from __future__ import annotations

import copy
import fnmatch
import gzip
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from aisim.fpm_contract import (
    FPM_AUXILIARY_KINDS,
    FPM_BENCHMARK_RESULT_GLOB,
    FPM_CELL_LABEL,
    FPM_ENGINE_BENCHMARK_OUTPUT_ENV,
    FPM_ENV_FILENAME,
    FPM_MANIFEST_FILENAME,
    FPM_POWER_MIN_WINDOW_S,
    FPM_POWER_WINDOW_FLAG,
    FPM_RESULTS_DIR,
    FPM_RUN_ID_ENV,
    FPM_RUN_SCRIPT_FILENAME,
    FPM_WORKLOAD_KINDS,
    fpm_workload_node_count,
)

from .config import (
    PREFILL_CONTENT_ENV,
    archive_generator_overrides,
    bind_generator_environment,
    resolve_archived_generator_overrides,
    with_kv_warmup_defaults,
)
from .glm53flash_points import (
    GLM_ARCHITECTURE,
    GLM_POINTS_ORIGIN,
    GLM_SMOKE_MANIFEST,
    glm_measured_context,
    glm_smoke_subset,
)
from .measurement_evidence import extract_measurement_evidence
from .native_artifact import (
    COLLECTOR_PROVENANCE_FILENAME,
    PRODUCER_RECEIPT_FILENAME,
    KvWarmProtocolError,
    SglangPointsSource,
    _InvalidGlmMeasurement,
    plan_is_moe,
    plan_points_source,
    validate_native_collection,
    write_producer_receipt,
)
from .planner import FPMCell, FPMCollectionPlan
from .private_inputs import (
    RECEIPT,
    discard_diagnostics,
    is_native_result,
    private_delivery_path,
    private_temporary_directory,
    private_values,
    publish_private_diagnostics,
    reclaim_delivery,
    redact,
    redact_diagnostics,
    sanitize_recovered_diagnostics,
)
from .private_inputs import delivery_directory as new_delivery_directory
from .runtime.fpm_memory_observer import (
    EXECUTION_SUPPORTED_VERSIONS,
    MEMORY_SUPPORTED_VERSIONS,
    audited_release,
)
from .types import KVWARM_STRATEGIES

logger = logging.getLogger(__name__)

CHECKPOINT_SCHEMA = "aic-fpm-collector-checkpoint-v3"
RUNTIME_ENV_FILENAME = "collector-runtime-env.sh"
READINESS_TIMEOUT_ENV = "FPM_READINESS_TIMEOUT_SECONDS"
# Dynamo's environment spelling of --benchmark-power-window-s, and the marker
# that makes runtime/preflight.py require a power-capable self-benchmark.
POWER_WINDOW_ENV = "DYN_BENCHMARK_POWER_WINDOW_S"
POWER_WINDOW_REQUIRED_ENV = "FPM_POWER_WINDOW_REQUIRED"
# Slurm may pass the collector's vLLM batch-invariant setting into the step.
BATCH_INVARIANT_ENV = "VLLM_BATCH_INVARIANT"
DEFAULT_READINESS_TIMEOUT_SECONDS = 900
# KV warm-up dominates a decode cell's wall clock (~80 min for a tep4 decode
# sweep on MiniMax M2.7); one hour would kill the engine mid-warm-up. 10800
# matches the r15 parity protocol's budget.
DEFAULT_BENCHMARK_TIMEOUT_SECONDS = 10800
RESULT_COPY_ATTEMPTS = 3
RESULT_COPY_TIMEOUT_SECONDS = 300
# Convergence budget for the background-delete escalation in cleanup(); the
# escalated parent vanishes immediately, but the GC still needs a moment to
# collect the orphaned children.
CLEANUP_ESCALATION_TIMEOUT_SECONDS = 120.0
CLEANUP_PROBE_INTERVAL_SECONDS = 5.0
# kubectl-cp truncation has only been observed on multi-MB files; smaller
# files skip the in-pod gzip and its extra proxied round-trips entirely.
RESULT_COMPRESSION_MIN_BYTES = 1024 * 1024
_FPM_VLLM_RUNTIME_ARGS = (
    "--distributed-executor-backend",
    "mp",
    "--distributed-timeout-seconds",
    "1800",
    "--no-enable-log-requests",
)
# Prefill and decode cells need opposite engine policies.
#
# Prefill keeps vLLM's defaults (prefix caching on, synchronous scheduling):
# points with total_kv_read_tokens > 0 are staged through the fake prefix
# cache, and `_bench_cached_kv_read_tokens` reads `Request.block_hashes`,
# which only exists while prefix caching builds a block hasher. Disabling it
# would fail every cached-prefill point's seed validation. Prefill is also
# insensitive to both flags (measured 100-108 ms across all four combinations
# at 8192 new tokens, M2.7 tp4+EP).
_FPM_VLLM_PREFILL_ARGS = ("--no-async-scheduling",)
# Ordinary decode leaves scheduling to the runtime default. Memory observation
# explicitly requests synchronous scheduling in both phases to establish one
# compatible memory profile; execution evidence records the effective choice.
# The steady-state second step models a production decode iteration, and
# production overlaps scheduler CPU work with the GPU. Against real traffic
# at (256, 2.1M KV): async 26.5 ms (1.03x of the 25.8 ms measured), sync
# 31.3 ms (1.21x).
#
# Decode's prefix-caching flag is regime-conditional, matching the
# engine-side KV warm-up eligibility predicate (_kvwarm_warm_eligible):
#
#   * kvwarm regime (tep/dep/pure_tp) -- prefix caching stays ON.
#     Warm-depth reuse requires it (the engine skips warming with
#     skip_reason="prefix_caching_disabled", collapsing every point into the
#     fake-KV fallback convicted of underestimating capture-mode decode);
#     full-context block hashing happens at seed time, outside the measured
#     step, and points borrow warmed chains without re-admission. r15 parity:
#     MAPE 1.61/1.70% with prefix ON + kvwarm, 2.1M-KV points included.
#   * fake-KV regime (single/tp -- kvwarm exempts these) -- prefix
#     caching stays OFF. Each point re-admits batch_size synthetic
#     full-context requests; with prefix caching on, `Request.__init__`
#     hashes the whole prompt through the block hasher INSIDE the measured
#     step (26.5 ms -> 121 ms at (batch 256, 2.1M KV) on M2.7 tp4+EP), while
#     production steady-state decode has no such per-step hash (requests stay
#     resident). Disabling is the serving-faithful choice here.
#   * Exception: GLM-5.3-Flash (every strategy, single included) -- prefix
#     caching stays ON, in its runtime probes too: the GLM producer seeds real
#     KV through prefix caching in every strategy, and readiness and
#     finalization compare each phase's prefix-caching evidence with the
#     accepted probe.
#   * Dense Qwen3.5 on vLLM 0.33.0 keeps prefix caching ON for aggregated
#     workers so both phases share the native Mamba cache layout. Standalone
#     roles retain the strategy policy of their accepted single-phase probe.
_FPM_VLLM_DECODE_FAKE_KV_ARGS = ("--no-enable-prefix-caching",)
# Must stay in sync with the engine's _kvwarm_warm_eligible strategy set.
# pure_tp added the "moe_tp balanced by construction" immunity
# assumption only covers cross-GPU balance; expert-activation dispersion is
# still content-driven (same-pod fake/warm pairing measured -15.3% mid-band,
# full-grid re-collection 10.43%->4.80%). Requires the engine image with the
# matching _kvwarm_warm_eligible change (gc-warmtp-20260820 or later).
REMOTE_EXIT_MARKER = "__FPM_REMOTE_EXIT_CODE__="
REMOTE_FILES_MARKER = "__FPM_REMOTE_FILES__="
REMOTE_WORKDIR = "/tmp/fpm-bench"
_MEMORY_OBSERVER_FILES = ("fpm_memory_observer.py", "fpm_memory_worker.py", "fpm_memory_scheduler.py")
# The source-pinned runtime adapters under runtime/, by model architecture.
_ADAPTER_DIRS = {"DeepseekV41ForCausalLM": "dsv41", GLM_ARCHITECTURE: "glm53flash"}
# The name of each adapter in messages.
_ADAPTER_NAMES = {"dsv41": "V4.1", "glm53flash": "GLM-5.3-Flash"}
# What an SGLang cell stages from runtime/ in the place of preflight.py: the flat modules of the launcher and its own
# preflight. A pattern and not a list of names, so a module added to the launcher is staged with it.
_SGLANG_RUNTIME_GLOB = "sglbench_*.py"
# The distribution whose installed version a pod records as its runtime, by plan backend.
_PROVENANCE_DISTRIBUTIONS = {"vllm": "vllm", "sglang": "sglang"}


def _observe_runtime_memory(plan: FPMCollectionPlan, cell: FPMCell) -> bool:
    # Instrumentation exists for vLLM plans only: the planner refuses it for another backend.
    if getattr(plan, "runtime_instrumentation", None) is not None:
        return True
    # The observers are vLLM worker and scheduler classes. Without this guard only the version string keeps another
    # backend out: an SGLang release numbered like an audited vLLM release would switch them on.
    if getattr(plan, "backend", "vllm") != "vllm":
        return False
    if getattr(plan, "fpm_profile", None) is None:
        return False
    deployment = plan.deployment_profile(cell)
    return (
        deployment is not None
        and deployment.resources.memory_source == "pending"
        and audited_release(getattr(plan, "runtime_backend_version", None), MEMORY_SUPPORTED_VERSIONS) is not None
    )


def _observe_runtime_execution(plan: FPMCollectionPlan, cell: FPMCell) -> bool:
    if getattr(plan, "runtime_instrumentation", None) is not None:
        return False
    if getattr(plan, "backend", "vllm") != "vllm":
        return False
    return (
        audited_release(getattr(plan, "runtime_backend_version", None), EXECUTION_SUPPORTED_VERSIONS) is not None
        and not cell.execution_identity[0]
    )


def _glm_collection(plan: FPMCollectionPlan) -> bool:
    """Whether the cells of a plan run the GLM-5.3-Flash producer.

    A runtime probe measures Dynamo's generic grid, so only collection cells run the producer.
    """
    architecture = getattr(getattr(plan, "capability", None), "architecture", None)
    return architecture == GLM_ARCHITECTURE and getattr(plan, "probe_sampling", None) is None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _deep_merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _file_metadata(path: Path) -> dict[str, int | str]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return {
        "size": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _file_manifest(root: Path) -> dict[str, dict[str, int | str]]:
    manifest: dict[str, dict[str, int | str]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        manifest[str(path.relative_to(root))] = _file_metadata(path)
    return manifest


def _command_env() -> dict[str, str]:
    env = os.environ.copy()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(name, None)
    return env


def _kubectl_command() -> list[str]:
    override = os.environ.get("FPM_KUBECTL")
    if override:
        return override.split()
    if shutil.which("kubectl"):
        return ["kubectl"]
    if shutil.which("tsh"):
        return ["tsh", "kubectl"]
    raise RuntimeError("neither kubectl nor tsh is available")


# Live transport children, registered so an interrupt can terminate them: a
# worker thread blocked in a subprocess wait cannot be interrupted by the main
# thread's signal, so without this a detached campaign stopped with SIGINT or
# SIGTERM would sit in ThreadPoolExecutor joins for up to the full exec
# timeout before salvage/teardown could start.
_ACTIVE_COMMANDS: set[subprocess.Popen[str]] = set()
_ACTIVE_COMMANDS_LOCK = threading.Lock()
_COMMAND_TERMINATION_GRACE_SECONDS = 10.0


_COMMAND_SCOPE = threading.local()


class _CommandCancelled(RuntimeError):
    """An execution closed admission before this transport could run."""


class CommandScope:
    """One execute invocation's launch admission and owned transport groups.

    Workers reserve before Popen. Cancellation closes admission under the same
    lock used by registration, so a child returned by an in-flight Popen is
    stopped by its launching worker even if it missed the cancellation snapshot.
    Pool shutdown then joins those in-flight launch owners. Salvage and later
    execute invocations have independent scopes.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cancelled = False
        self.inflight = 0
        self.processes: set[subprocess.Popen[str]] = set()

    def run(self, function, *args):
        previous = getattr(_COMMAND_SCOPE, "current", None)
        _COMMAND_SCOPE.current = self
        try:
            with self.lock:
                if self.cancelled:
                    raise _CommandCancelled("FPM execution was cancelled before worker launch")
            return function(*args)
        finally:
            _COMMAND_SCOPE.current = previous

    def reserve(self) -> None:
        with self.lock:
            if self.cancelled:
                raise _CommandCancelled("FPM execution was cancelled before command launch")
            self.inflight += 1

    def register(self, process: subprocess.Popen[str]) -> bool:
        with self.lock:
            self.processes.add(process)
            return self.cancelled

    def finish(self, process: subprocess.Popen[str] | None) -> None:
        with self.lock:
            self.inflight -= 1
            if process is not None:
                self.processes.discard(process)

    def cancel(self) -> None:
        with self.lock:
            self.cancelled = True
            processes = list(self.processes)
        _stop_commands(processes)


def _cancel_preserving_interrupt(scope: CommandScope, error: BaseException) -> None:
    try:
        scope.cancel()
    except Exception as cleanup_error:
        error.add_note(f"FPM transport cleanup failed: {cleanup_error!r}")
        logger.error("FPM transport cleanup failed during interruption", exc_info=True)


def _darwin_group_gone_after_reap(process: subprocess.Popen[str]) -> bool:
    # Darwin may report EPERM for a group containing only an unreaped zombie.
    # Reap our direct child, then require ESRCH: its exit alone says nothing
    # about surviving descendants, and EPERM can also mean genuine denial.
    if sys.platform != "darwin" or process.poll() is None:
        return False
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _signal_command(process: subprocess.Popen[str], *, force: bool) -> None:
    with suppress(ProcessLookupError):
        if os.name == "posix":
            # _run_command starts each transport in its own session. Include
            # pipe-sharing descendants even when the direct child has exited.
            try:
                os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
            except PermissionError:
                if not _darwin_group_gone_after_reap(process):
                    raise
        elif force:
            process.kill()
        else:
            process.terminate()


def _command_group_running(process: subprocess.Popen[str]) -> bool:
    direct_running = process.poll() is None
    if os.name != "posix":
        return direct_running
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        if _darwin_group_gone_after_reap(process):
            return False
        raise
    return True


def _stop_commands(processes: list[subprocess.Popen[str]]) -> None:
    errors: list[Exception] = []

    def send(process, *, force):
        try:
            _signal_command(process, force=force)
        except OSError as error:
            # On Darwin the owner may still be reaping a zombie while holding
            # Popen's wait lock. Defer TERM EPERM to the group grace probes;
            # persistent denial still fails, and KILL failures are never hidden.
            if force or sys.platform != "darwin" or not isinstance(error, PermissionError):
                errors.append(error)

    for process in processes:
        send(process, force=False)
    deadline = time.monotonic() + _COMMAND_TERMINATION_GRACE_SECONDS
    pending = list(processes)
    while pending:
        running = []
        for process in pending:
            try:
                if _command_group_running(process):
                    running.append(process)
            except OSError as error:
                # EPERM is not evidence of disappearance. Give Darwin's
                # communicate owner the grace period to reap; persistent denial
                # is reported before escalation, without skipping other groups.
                if sys.platform != "darwin" or not isinstance(error, PermissionError) or time.monotonic() >= deadline:
                    errors.append(error)
                running.append(process)
        pending = running
        remaining = deadline - time.monotonic()
        if not pending or remaining <= 0 or errors:
            break
        time.sleep(min(0.05, remaining))
    for process in pending:
        send(process, force=True)
    for process in processes:
        try:
            process.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired) as error:
            errors.append(error)
    if errors:
        raise ExceptionGroup("FPM transport groups could not be fully cleaned up", errors)


def terminate_active_commands() -> int:
    """Stop registered transport groups with bounded TERM-to-KILL escalation."""

    with _ACTIVE_COMMANDS_LOCK:
        processes = list(_ACTIVE_COMMANDS)
    _stop_commands(processes)
    return len(processes)


def _manifest_documents(manifest: Path, *, raw: bytes | None = None) -> list[dict[str, Any]]:
    documents = list(yaml.safe_load_all(manifest.read_bytes() if raw is None else raw))
    if not documents or any(not isinstance(document, dict) for document in documents):
        raise TypeError("generated k8s_deploy.yaml must contain only YAML mappings")
    unsupported = {
        str(document.get("kind"))
        for document in documents
        if document.get("kind") not in FPM_WORKLOAD_KINDS | FPM_AUXILIARY_KINDS
    }
    if unsupported:
        raise ValueError(f"unsupported generated FPM resource kinds: {sorted(unsupported)}")
    return documents


def _workload_document(documents: list[dict[str, Any]]) -> dict[str, Any]:
    workloads = [document for document in documents if document.get("kind") in FPM_WORKLOAD_KINDS]
    if len(workloads) != 1:
        raise ValueError("generated k8s_deploy.yaml must contain exactly one Pod, LeaderWorkerSet, or PodCliqueSet")
    workload = workloads[0]
    compute_domains = [document for document in documents if document.get("kind") in FPM_AUXILIARY_KINDS]
    if len(compute_domains) > 1:
        raise ValueError("generated k8s_deploy.yaml supports at most one ComputeDomain")
    if compute_domains and workload.get("kind") not in {"LeaderWorkerSet", "PodCliqueSet"}:
        raise ValueError("generated ComputeDomain requires a multi-node workload")
    workload_namespace = str((workload.get("metadata") or {}).get("namespace") or "default")
    for document in documents:
        namespace = str((document.get("metadata") or {}).get("namespace") or "default")
        if namespace != workload_namespace:
            raise ValueError("all generated FPM resources must use the workload namespace")
    return workload


def _resource_identity(document: dict[str, Any]) -> tuple[str, str, str]:
    metadata = document.get("metadata")
    if not isinstance(metadata, dict):
        raise TypeError("generated FPM resources require metadata mappings")
    kind = document.get("kind")
    name = metadata.get("name")
    if not isinstance(kind, str) or not kind or not isinstance(name, str) or not name:
        raise ValueError("generated FPM resources require non-empty kind and metadata.name")
    return kind, name, str(metadata.get("namespace") or "default")


def _run_command(
    args: list[str],
    *,
    check: bool = True,
    timeout: int | None = None,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    scope = getattr(_COMMAND_SCOPE, "current", None)
    if scope is not None:
        scope.reserve()
    process = None
    try:
        process = subprocess.Popen(
            args,
            stdin=subprocess.PIPE if stdin_text is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_command_env(),
            start_new_session=os.name == "posix",
        )
        with _ACTIVE_COMMANDS_LOCK:
            _ACTIVE_COMMANDS.add(process)
        if scope is not None and scope.register(process):
            raise _CommandCancelled("FPM execution was cancelled during command launch")
        stdout, stderr = process.communicate(input=stdin_text, timeout=timeout)
    except BaseException as error:
        if process is not None:
            try:
                _stop_commands([process])
            except Exception as cleanup_error:
                error.add_note(f"FPM transport cleanup failed: {cleanup_error!r}")
                logger.error("FPM transport cleanup failed", exc_info=True)
        raise
    finally:
        if process is not None:
            with _ACTIVE_COMMANDS_LOCK:
                _ACTIVE_COMMANDS.discard(process)
            for stream in (getattr(process, "stdin", None), process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        if scope is not None:
            scope.finish(process)
    if check and process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, args, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(args, process.returncode, stdout, stderr)


def _attempt_provenance_command(
    *,
    cell_id: str,
    plan_sha256: str,
    attempt_id: str,
    expected_backend_version: str | None = None,
    dynamo_version: str | None = None,
    runtime_backend_version: str | None = None,
    backend: str = "vllm",
) -> list[str]:
    """Record runtime versions independently of the user-selected data label."""

    # The name goes into the text of a program, so it comes from this closed table and never from a caller.
    distribution = _PROVENANCE_DISTRIBUTIONS.get(backend)
    if distribution is None:
        raise ValueError(f"FPM provenance knows no runtime distribution for backend {backend!r}")
    payload = json.dumps(
        {
            "schema_name": "aic_fpm_collector_provenance",
            "schema_version": 1,
            "cell_id": cell_id,
            "plan_sha256": plan_sha256,
            "attempt_id": attempt_id,
            **({"backend_version": expected_backend_version} if expected_backend_version is not None else {}),
            **({"dynamo_version": dynamo_version} if dynamo_version is not None else {}),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    script = (
        "import importlib.metadata, json, pathlib, sys; "
        "payload = json.loads(sys.argv[1]); "
        f"payload['runtime'] = {{'backend': '{backend}', "
        f"'backend_version': importlib.metadata.version('{distribution}')}}; "
        f"path = pathlib.Path('{FPM_RESULTS_DIR}') / sys.argv[2]; "
        "\ntry:\n"
        "    payload['runtime']['dynamo_version'] = importlib.metadata.version('ai-dynamo')\n"
        "except importlib.metadata.PackageNotFoundError:\n"
        "    pass\n"
        "path.write_text(json.dumps(payload, sort_keys=True) + '\\n')"
    )
    version_args = []
    if runtime_backend_version is not None:
        script += (
            "\nactual = payload['runtime']['backend_version']\n"
            "if actual != sys.argv[3]:\n"
            "    raise RuntimeError("
            "f'FPM observed runtime changed: actual={actual!r}, expected={sys.argv[3]!r}. '"
            "'Resolve the collection runtime again in a new output directory.')\n"
        )
        version_args.append(runtime_backend_version)
    return ["python3", "-c", script, payload, COLLECTOR_PROVENANCE_FILENAME, *version_args]


class KubernetesCellRunner:
    """Own one generated Pod/LWS/PCS and auxiliary resources through deletion."""

    def __init__(self, manifest: Path, cell_dir: Path) -> None:
        self.manifest = manifest
        self.cell_dir = cell_dir
        self.output_dir = cell_dir
        documents = _manifest_documents(manifest)
        workload = _workload_document(documents)
        metadata = workload.get("metadata") or {}
        self.name = str(metadata["name"])
        self.namespace = str(metadata.get("namespace") or "default")
        self.kind = str(workload["kind"])
        self.expected_labels = dict(metadata.get("labels") or {})
        # Pods are selected exclusively through the collector-owned identity
        # label the Generator propagates to every pod template; the collector
        # never depends on Generator-chosen labels or on the workload kind.
        cell_label = self.expected_labels.get(FPM_CELL_LABEL)
        if not isinstance(cell_label, str) or not cell_label:
            raise ValueError(
                f"generated FPM workload {self.kind}/{self.name} does not carry the collector cell "
                f"label {FPM_CELL_LABEL!r}; the Generator must apply K8sConfig.fpm_resource_labels "
                "to workload metadata and every pod template"
            )
        self.selector = f"{FPM_CELL_LABEL}={cell_label}"
        self.resources = [_resource_identity(document) for document in documents]
        if len(set(self.resources)) != len(self.resources):
            raise ValueError("generated k8s_deploy.yaml contains duplicate resources")
        self.kubectl = _kubectl_command()

    def _owned_resources(self) -> list[tuple[str, str, str]]:
        resources = getattr(self, "resources", None)
        if resources is not None:
            return resources
        return [(self.kind, self.name, self.namespace)]

    def _kubectl(self, *args: str, check: bool = True, timeout: int | None = None, stdin_text: str | None = None):
        return _run_command([*self.kubectl, *args], check=check, timeout=timeout, stdin_text=stdin_text)

    def _exec_checked(
        self, pod: str, command: list[str], *, timeout: int, worker_environment: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run a pod command without trusting the local kubectl wrapper's exit code.

        ``tsh kubectl exec`` can return zero after printing a non-zero remote
        exit status.  Emit and parse an explicit marker from inside the pod so
        staging and benchmark failures remain fail-closed.
        """

        wrapped, stdin_args = _worker_command(command, worker_environment)
        remote_command = shlex.join(wrapped)
        script = f"{remote_command}; rc=$?; printf '\\n{REMOTE_EXIT_MARKER}%s\\n' \"$rc\"; exit 0"
        completed = self._kubectl(
            "exec",
            *(["-i"] if stdin_args else []),
            "-n",
            self.namespace,
            pod,
            "--",
            "bash",
            "-lc",
            script,
            check=False,
            timeout=timeout,
            **stdin_args,
        )
        matches = re.findall(rf"{re.escape(REMOTE_EXIT_MARKER)}(\d+)", completed.stdout + completed.stderr)
        remote_exit = int(matches[-1]) if matches else None
        if completed.returncode != 0 or remote_exit != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                f"pod command failed for {pod}: local_exit={completed.returncode}, "
                f"remote_exit={remote_exit}, command={command!r}, output={detail!r}"
            )
        return completed

    def apply(self) -> None:
        applied = self._kubectl(
            "apply",
            "--validate=false",
            "-f",
            str(self.manifest),
            check=False,
            timeout=120,
        )
        if applied.returncode != 0:
            detail = (applied.stderr or applied.stdout).strip()
            raise RuntimeError(
                f"kubectl apply failed for {self.kind}/{self.name}: apply_exit={applied.returncode}, output={detail!r}"
            )
        for kind, name, namespace in self._owned_resources():
            observed = self._kubectl(
                "get",
                f"{kind}/{name}",
                "-n",
                namespace,
                "-o",
                "json",
                check=False,
                timeout=60,
            )
            try:
                payload = json.loads(observed.stdout)
            except json.JSONDecodeError as error:
                detail = (observed.stderr or observed.stdout).strip()
                raise RuntimeError(
                    f"kubectl apply returned no verifiable object for {kind}/{name}: output={detail!r}"
                ) from error
            metadata = payload.get("metadata") if isinstance(payload, dict) else None
            labels = metadata.get("labels") if isinstance(metadata, dict) else None
            verify_labels = kind == self.kind and name == self.name
            if (
                observed.returncode != 0
                or not isinstance(payload, dict)
                or payload.get("kind") != kind
                or not isinstance(metadata, dict)
                or metadata.get("name") != name
                or (
                    verify_labels
                    and (
                        not isinstance(labels, dict)
                        or any(labels.get(key) != value for key, value in self.expected_labels.items())
                    )
                )
            ):
                raise RuntimeError(f"kubectl apply returned the wrong object for {kind}/{name}: {payload!r}")

    def pods(self, *, include_terminating: bool = True) -> list[str]:
        result = self._kubectl(
            "get",
            "pods",
            "-n",
            self.namespace,
            "-l",
            self.selector,
            "-o",
            "json",
            timeout=60,
        )
        payload = json.loads(result.stdout)
        items = payload.get("items", [])
        if not include_terminating:
            items = [
                item
                for item in items
                if not isinstance(item.get("metadata"), dict) or not item["metadata"].get("deletionTimestamp")
            ]
        return sorted(item["metadata"]["name"] for item in items)

    def wait_ready(self, expected_nodes: int, timeout_seconds: int = 900) -> list[str]:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            result = self._kubectl(
                "get",
                "pods",
                "-n",
                self.namespace,
                "-l",
                self.selector,
                "-o",
                "json",
                check=False,
                timeout=60,
            )
            if result.returncode == 0:
                payload = json.loads(result.stdout)
                items = payload.get("items", [])
                ready = [
                    item
                    for item in items
                    if item.get("status", {}).get("phase") == "Running"
                    and any(
                        condition.get("type") == "Ready" and condition.get("status") == "True"
                        for condition in item.get("status", {}).get("conditions", [])
                    )
                ]
                if len(ready) == expected_nodes:
                    return sorted(item["metadata"]["name"] for item in ready)
                failed = [item for item in items if item.get("status", {}).get("phase") in {"Failed", "Succeeded"}]
                if failed:
                    raise RuntimeError(f"FPM resource pods terminated before readiness: {failed}")
            time.sleep(5)
        raise TimeoutError(f"timed out waiting for {expected_nodes} FPM pods for {self.name}")

    def stage(self, pods: list[str], files: list[Path]) -> None:
        for pod in pods:
            self._exec_checked(pod, ["mkdir", "-p", REMOTE_WORKDIR, FPM_RESULTS_DIR], timeout=60)
            for path in files:
                copied = self._kubectl(
                    "cp",
                    str(path),
                    f"{self.namespace}/{pod}:{REMOTE_WORKDIR}/{path.name}",
                    check=False,
                    timeout=180,
                )
                remote_path = f"{REMOTE_WORKDIR}/{path.name}"
                expected_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
                verifier = (
                    "import hashlib, pathlib, sys; "
                    "path = pathlib.Path(sys.argv[1]); "
                    "actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None; "
                    "raise SystemExit(0 if actual == sys.argv[2] else 1)"
                )
                try:
                    self._exec_checked(
                        pod,
                        ["python3", "-c", verifier, remote_path, expected_sha256],
                        timeout=60,
                    )
                except RuntimeError as error:
                    raise RuntimeError(
                        f"failed to stage an exact copy of {path.name} to {pod}: "
                        f"local_exit={copied.returncode}, "
                        f"output={(copied.stderr or copied.stdout).strip()!r}"
                    ) from error

    def prepare_attempt(
        self,
        pods: list[str],
        *,
        cell_id: str,
        plan_sha256: str,
        attempt_id: str,
        expected_backend_version: str | None = None,
        runtime_backend_version: str | None = None,
        backend: str = "vllm",
    ) -> None:
        """Clear stale results and bind every Pod to this Collector attempt."""

        command = _attempt_provenance_command(
            cell_id=cell_id,
            plan_sha256=plan_sha256,
            attempt_id=attempt_id,
            expected_backend_version=expected_backend_version,
            runtime_backend_version=runtime_backend_version,
            backend=backend,
        )
        # The keepalive Pod has no engine environment. Apply the staged
        # startup inputs before Python observes metadata, as fpm_exec.sh does.
        runtime_env = shlex.quote(f"{REMOTE_WORKDIR}/{RUNTIME_ENV_FILENAME}")
        command = [
            "bash",
            "-c",
            f'set -e; if [[ -f {runtime_env} ]]; then source {runtime_env}; fi; exec "$@"',
            "fpm-attempt-provenance",
            *command,
        ]
        for pod in pods:
            self._exec_checked(
                pod,
                [
                    "find",
                    FPM_RESULTS_DIR,
                    "-mindepth",
                    "1",
                    "-maxdepth",
                    "1",
                    "-exec",
                    "rm",
                    "-rf",
                    "--",
                    "{}",
                    "+",
                ],
                timeout=60,
            )
            delivery = getattr(self, "_worker_environment", None)
            self._exec_checked(pod, command, timeout=60, **({"worker_environment": delivery} if delivery else {}))

    def _remote_result_manifest(self, pod: str) -> dict[str, dict[str, int | str]]:
        script = (
            "import hashlib, json, pathlib; "
            f"root = pathlib.Path('{FPM_RESULTS_DIR}'); "
            "files = {str(path.relative_to(root)): "
            "{'size': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} "
            "for path in sorted(root.rglob('*')) if path.is_file()}; "
            f"print('{REMOTE_FILES_MARKER}' + json.dumps(files, sort_keys=True))"
        )
        completed = self._exec_checked(pod, ["python3", "-c", script], timeout=120)
        matches = re.findall(
            rf"^{re.escape(REMOTE_FILES_MARKER)}(.+)$",
            completed.stdout,
            flags=re.MULTILINE,
        )
        if not matches:
            raise RuntimeError(f"pod {pod} did not return a /results file manifest")
        payload = json.loads(matches[-1])
        if not isinstance(payload, dict):
            raise TypeError(f"pod {pod} returned a non-object /results file manifest")
        return payload

    def _run_pod(self, pod: str, timeout_seconds: int) -> tuple[str, subprocess.CompletedProcess[str]]:
        delivery = getattr(self, "_worker_environment", None)
        completed = self._exec_checked(
            pod,
            ["bash", f"{REMOTE_WORKDIR}/fpm_exec.sh"],
            timeout=timeout_seconds,
            **({"worker_environment": delivery} if delivery else {}),
        )
        return pod, completed

    def _compress_remote_result(self, pod: str, remote_path: str, remote_gz: str) -> bool:
        """Best-effort in-pod gzip of a result file before transfer.

        kubectl cp through proxied clusters silently truncates large files
        (observed repeatedly at 18-148 MB); shipping a ~10x smaller archive
        shrinks the truncation window and the sha check below still verifies
        the decompressed bytes against the pod-side manifest. The probe is
        retried once so a transient proxy hiccup is not mistaken for a missing
        gzip binary. Returns False when compression is unavailable so the
        caller falls back to the raw copy path.
        """
        last_error: Exception | None = None
        for _probe_attempt in range(2):
            try:
                self._exec_checked(
                    pod,
                    ["sh", "-c", f"gzip -cf {shlex.quote(remote_path)} > {shlex.quote(remote_gz)}"],
                    timeout=RESULT_COPY_TIMEOUT_SECONDS,
                )
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                last_error = error
                continue
            return True
        logger.warning(
            "in-pod gzip unavailable for %s on %s (%s); falling back to raw copy",
            remote_path,
            pod,
            last_error,
        )
        return False

    def _remove_remote_file(self, pod: str, remote_path: str) -> None:
        try:
            self._exec_checked(pod, ["rm", "-f", remote_path], timeout=RESULT_COPY_TIMEOUT_SECONDS)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            logger.warning("failed to remove transfer temp %s on %s: %s", remote_path, pod, error)

    def _copy_result_file(
        self,
        pod: str,
        remote_name: str,
        expected: dict[str, int | str],
        pod_root: Path,
    ) -> None:
        relative = PurePosixPath(remote_name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"pod {pod} returned an unsafe /results path: {remote_name!r}")
        target = pod_root.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and _file_metadata(target) == expected:
            return

        remote_path = f"{FPM_RESULTS_DIR}/{relative.as_posix()}"
        # The transfer temp must live outside /results: the pod-side result
        # manifest rglobs /results, so a temp leaked there would enter a later
        # salvage manifest as a phantom result file and abort the salvage.
        remote_gz = f"{REMOTE_WORKDIR}/{relative.as_posix().replace('/', '__')}.__xfer.gz"
        should_compress = int(expected.get("size", 0)) >= RESULT_COMPRESSION_MIN_BYTES
        compressed = should_compress and self._compress_remote_result(pod, remote_path, remote_gz)

        partial = target.with_name(f".{target.name}.part")
        partial_gz = target.with_name(f".{target.name}.part.gz")
        failures = []
        try:
            for attempt in range(1, RESULT_COPY_ATTEMPTS + 1):
                partial.unlink(missing_ok=True)
                partial_gz.unlink(missing_ok=True)
                source = remote_gz if compressed else remote_path
                destination = partial_gz if compressed else partial
                try:
                    copied = self._kubectl(
                        "cp",
                        f"{self.namespace}/{pod}:{source}",
                        str(destination),
                        check=False,
                        timeout=RESULT_COPY_TIMEOUT_SECONDS,
                    )
                except (OSError, subprocess.TimeoutExpired) as error:
                    failures.append(
                        {
                            "attempt": attempt,
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
                    continue
                if compressed and destination.is_file():
                    try:
                        with gzip.open(partial_gz, "rb") as src, open(partial, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    except (OSError, EOFError, zlib.error) as error:
                        failures.append(
                            {
                                "attempt": attempt,
                                "local_exit": copied.returncode,
                                "gz_size": partial_gz.stat().st_size,
                                "error_type": type(error).__name__,
                                "error": str(error),
                            }
                        )
                        continue
                actual = _file_metadata(partial) if partial.is_file() else None
                if actual == expected:
                    os.replace(partial, target)
                    return
                failures.append(
                    {
                        "attempt": attempt,
                        "local_exit": copied.returncode,
                        "actual": actual,
                        "gz_size": partial_gz.stat().st_size if partial_gz.is_file() else None,
                        "output": (copied.stderr or copied.stdout).strip(),
                    }
                )
        finally:
            partial.unlink(missing_ok=True)
            partial_gz.unlink(missing_ok=True)
            if should_compress:
                # Success or failure alike: `gzip -cf X > Y` pre-creates Y via
                # shell redirection even when gzip itself fails, so the temp
                # must be removed on every path.
                self._remove_remote_file(pod, remote_gz)
        raise RuntimeError(
            f"failed to collect exact result file {remote_name!r} from {pod} "
            f"after {RESULT_COPY_ATTEMPTS} attempts: expected={expected!r}, "
            f"failures={failures!r}"
        )

    def execute(self, pods: list[str], timeout_seconds: int = 14400) -> None:
        logs_dir = self.output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        failures = []
        scope = CommandScope()
        pool = ThreadPoolExecutor(max_workers=len(pods))
        try:
            futures = {pool.submit(scope.run, self._run_pod, pod, timeout_seconds): pod for pod in pods}
            for future in as_completed(futures):
                pod = futures[future]
                try:
                    _, completed = future.result()
                except Exception as error:
                    diagnostic = redact(str(error), getattr(self, "_private_values", ()))
                    (logs_dir / f"{pod}.run.stderr.log").write_text(diagnostic + "\n")
                    failures.append((pod, diagnostic))
                    continue
                (logs_dir / f"{pod}.run.stdout.log").write_text(
                    redact(completed.stdout, getattr(self, "_private_values", ()))
                )
                (logs_dir / f"{pod}.run.stderr.log").write_text(
                    redact(completed.stderr, getattr(self, "_private_values", ()))
                )
        except BaseException as error:
            # An interrupt lands here while worker threads sit in kubectl
            # waits they cannot be signalled out of; kill the children first
            # so the pool join below returns promptly and salvage/teardown
            # can start.
            _cancel_preserving_interrupt(scope, error)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        if failures:
            raise RuntimeError(f"staged FPM fpm_exec.sh failed: {failures}")

    def _collect_pod_results(self, pod: str, remote_manifest: dict, pod_root: Path) -> None:
        values = getattr(self, "_private_values", ())
        # kubectl cp and decompression can stop at any instruction. Keep the
        # original diagnostic bytes and all transfer partials outside the archive.
        staging = (
            private_temporary_directory(
                getattr(self, "_campaign_root", self.output_dir), prefix="aisimulate-pod-results-"
            )
            if values
            else nullcontext(None)
        )
        with staging as temporary:
            staged_raw = Path(temporary) / "raw" if temporary else None
            for remote_name, expected in sorted(remote_manifest.items()):
                if not isinstance(expected, dict):
                    raise TypeError(f"pod {pod} returned invalid metadata for {remote_name!r}: {expected!r}")
                copy_root = (
                    staged_raw if staged_raw is not None and not is_native_result(Path(remote_name)) else pod_root
                )
                self._copy_result_file(pod, remote_name, expected, copy_root)
            local_manifest = _file_manifest(pod_root)
            staged_manifest = _file_manifest(staged_raw) if staged_raw is not None else {}
            local_manifest.update(staged_manifest)
            if local_manifest != remote_manifest:
                missing = sorted(set(remote_manifest) - set(local_manifest))
                unexpected = sorted(set(local_manifest) - set(remote_manifest))
                mismatched = sorted(
                    name
                    for name in set(remote_manifest) & set(local_manifest)
                    if remote_manifest[name] != local_manifest[name]
                )
                raise RuntimeError(
                    f"failed to collect an exact /results copy from {pod}: "
                    f"missing={missing!r}, unexpected={unexpected!r}, "
                    f"mismatched={mismatched!r}"
                )

            if not staged_manifest:
                return
            redact_diagnostics(
                Path(temporary), values, cell=getattr(self, "_diagnostic_cell", None), phase_dir=self.cell_dir
            )
            # The private staging and output filesystems can differ. Publish
            # already sanitized files atomically from the output filesystem;
            # an interrupted copy cannot leave a partial file in the pod tree.
            with tempfile.TemporaryDirectory(prefix=".sanitized-results-", dir=self.output_dir) as ready:
                partial = Path(ready) / "result"
                for name in staged_manifest:
                    source, target = staged_raw / name, pod_root / name
                    if not source.exists():
                        target.unlink(missing_ok=True)
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, partial)
                    os.replace(partial, target)

    def collect(
        self,
        pods: list[str],
        *,
        destination: str = "raw",
        require_benchmark: bool = True,
    ) -> None:
        results_root = self.output_dir / destination
        results_root.mkdir(parents=True, exist_ok=True)
        logs_dir = self.output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        benchmark_observed = False
        for pod in pods:
            remote_manifest = self._remote_result_manifest(pod)
            pod_has_benchmark = any(
                fnmatch.fnmatch(Path(name).name, FPM_BENCHMARK_RESULT_GLOB)
                and isinstance(metadata, dict)
                and int(metadata.get("size", 0)) > 0
                for name, metadata in remote_manifest.items()
            )
            benchmark_observed = benchmark_observed or pod_has_benchmark
            pod_root = results_root / pod
            pod_root.mkdir(parents=True, exist_ok=True)
            self._collect_pod_results(pod, remote_manifest, pod_root)
            logs = self._kubectl(
                "logs",
                "-n",
                self.namespace,
                pod,
                check=False,
                timeout=120,
            )
            (logs_dir / f"{pod}.container.log").write_text(
                redact(logs.stdout + logs.stderr, getattr(self, "_private_values", ()))
            )
        if require_benchmark and not benchmark_observed:
            raise RuntimeError("FPM cell result manifests contain no benchmark JSON files")

    def _resource_remains(self, kind: str, name: str, namespace: str, *, delete_exit: int) -> bool:
        """Fail-closed deletion probe: False only on a verified NotFound."""
        observed = self._kubectl(
            "get",
            f"{kind}/{name}",
            "-n",
            namespace,
            "-o",
            "json",
            check=False,
            timeout=60,
        )
        detail = (observed.stderr or observed.stdout).strip()
        if observed.returncode == 0:
            try:
                payload = json.loads(observed.stdout)
            except json.JSONDecodeError as error:
                if "notfound" not in detail.replace(" ", "").lower():
                    raise RuntimeError(
                        f"could not verify deletion of {kind}/{name}: delete_exit={delete_exit}, output={detail!r}"
                    ) from error
                return False
            metadata = payload.get("metadata") if isinstance(payload, dict) else None
            if isinstance(metadata, dict) and metadata.get("name") == name:
                return True
            raise RuntimeError(f"kubectl returned an unexpected deletion probe for {kind}/{name}: {payload!r}")
        if "notfound" not in detail.replace(" ", "").lower():
            raise RuntimeError(
                f"could not verify deletion of {kind}/{name}: "
                f"delete_exit={delete_exit}, get_exit={observed.returncode}, output={detail!r}"
            )
        return False

    def cleanup(self) -> None:
        deleted = self._kubectl(
            "delete",
            "-f",
            str(self.manifest),
            "--ignore-not-found=true",
            "--cascade=foreground",
            "--wait=true",
            "--timeout=180s",
            check=False,
            timeout=240,
        )
        stuck = [
            (kind, name, namespace)
            for kind, name, namespace in self._owned_resources()
            if self._resource_remains(kind, name, namespace, delete_exit=deleted.returncode)
        ]
        if stuck:
            # A controller that keeps reconciling children of a terminating
            # parent can stall a foreground cascade forever (observed live:
            # LWS v0.6.0 recreated its child StatefulSet against the GC for
            # 40+ minutes while the workload was still unscheduled). Switch
            # the stuck parents to a background delete: the parent object goes
            # away immediately, the controller loses its reconcile target, and
            # the GC collects the orphans. Deliberately no finalizer stripping
            # here — when even this cannot converge, fail loudly below.
            for kind, name, namespace in stuck:
                self._kubectl(
                    "delete",
                    f"{kind}/{name}",
                    "-n",
                    namespace,
                    "--ignore-not-found=true",
                    "--cascade=background",
                    "--wait=false",
                    check=False,
                    timeout=60,
                )
            deadline = time.monotonic() + CLEANUP_ESCALATION_TIMEOUT_SECONDS
            while True:
                stuck = [
                    (kind, name, namespace)
                    for kind, name, namespace in stuck
                    if self._resource_remains(kind, name, namespace, delete_exit=deleted.returncode)
                ]
                if not stuck or time.monotonic() >= deadline:
                    break
                time.sleep(CLEANUP_PROBE_INTERVAL_SECONDS)
            if stuck:
                names = ", ".join(f"{kind}/{name}" for kind, name, _namespace in stuck)
                raise RuntimeError(f"owned FPM resource remains after cleanup: {names}")
        # Foreground cascading keeps the parent alive until its dependants are
        # deleted.  An eventually-consistent list may still expose Pod objects
        # that already carry deletionTimestamp; those no longer represent a
        # live reservation and must not downgrade a successful cell. After a
        # background escalation the orphaned children may outlive the parent
        # for a moment, so give the GC the same bounded window.
        deadline = time.monotonic() + CLEANUP_ESCALATION_TIMEOUT_SECONDS
        while True:
            remaining = self.pods(include_terminating=False)
            if not remaining:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"owned FPM pods remain after cleanup: {remaining}")
            time.sleep(CLEANUP_PROBE_INTERVAL_SECONDS)


POINTS_FILENAME = "benchmark-points.json"
POINTS_RECEIPT_FILENAME = "point_manifest_receipt.json"


def _frozen_points(plan: FPMCollectionPlan) -> str | None:
    canonical = getattr(plan.options, "benchmark_points_json", None)
    if canonical is None:
        return None
    expected = getattr(plan.options, "benchmark_points_sha256", None)
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != expected:
        raise ValueError("frozen benchmark-points payload and SHA256 disagree")
    return canonical


def _cell_points(plan: FPMCollectionPlan, cell: FPMCell, *, smoke: bool) -> tuple[str, str] | None:
    """Return the canonical JSON and the SHA-256 of the point list that a cell measures, or None for the native grid."""
    canonical = _frozen_points(plan)
    if canonical is None:
        if _glm_collection(plan):
            raise ValueError(
                "GLM-5.3-Flash collection requires a frozen point list; plan with the accepted runtime probe"
            )
        return None
    if smoke and getattr(plan.options, "benchmark_points_origin", None) != GLM_POINTS_ORIGIN:
        raise ValueError("--fpm-benchmark-points-file cannot be combined with --smoke")
    if not smoke:
        return canonical, plan.options.benchmark_points_sha256
    # The smoke measures points of the generated list, so it runs under the plan hash of formal collection. Every cell
    # of the plan stages the same subset, which holds the points of the phases that the plan collects.
    hash_block_size = plan.deployment_profile(cell).resources.runtime_memory.hash_block_size_tokens
    _, subset, subset_sha256 = glm_smoke_subset(json.loads(canonical), hash_block_size, plan.options.workload_kinds)
    return subset, subset_sha256


def _stage_points_file(plan: FPMCollectionPlan, cell_dir: Path, *, cell: FPMCell, smoke: bool = False) -> list[Path]:
    points = _cell_points(plan, cell, smoke=smoke)
    if points is None:
        return []
    path = cell_dir / POINTS_FILENAME
    path.write_bytes(points[0].encode("utf-8"))
    return [path]


def _record_points_receipts(resource, pods, plan, cell, attempt_id: str, *, phase: str, smoke: bool = False) -> None:
    points = _cell_points(plan, cell, smoke=smoke)
    if points is None:
        return
    payload = json.dumps(
        {
            "plan_sha256": plan.sha256,
            "cell_id": cell.cell_id,
            "attempt_id": attempt_id,
            "sha256": points[1],
            "phase": phase,
        },
        sort_keys=True,
    )
    # The same check runs inside Kubernetes and Slurm containers, before and
    # after native execution. It does not modify Generator's emitted scripts.
    script = (
        "import hashlib,json,pathlib,sys; receipt=json.loads(sys.argv[1]); "
        "actual=hashlib.sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest()\n"
        "if actual != receipt['sha256']: raise ValueError('runtime benchmark-points SHA256 mismatch')\n"
        "pathlib.Path(sys.argv[3]).write_text(json.dumps(receipt,sort_keys=True))"
    )
    execute = getattr(resource, "_exec_checked", None) or resource._exec
    for pod in pods:
        execute(
            pod,
            [
                "python3",
                "-c",
                script,
                payload,
                f"{REMOTE_WORKDIR}/{POINTS_FILENAME}",
                f"{FPM_RESULTS_DIR}/{POINTS_RECEIPT_FILENAME}",
            ],
            timeout=300,
        )


def _validate_points_receipts(plan, cell, raw_root: Path, attempt_id: str, *, smoke: bool = False) -> None:
    points = _cell_points(plan, cell, smoke=smoke)
    if points is None:
        return
    owners = sorted(raw_root.rglob(COLLECTOR_PROVENANCE_FILENAME))
    if not owners:
        raise ValueError("explicit benchmark points have no runtime receipt owners")
    expected = {
        "plan_sha256": plan.sha256,
        "cell_id": cell.cell_id,
        "attempt_id": attempt_id,
        "sha256": points[1],
        "phase": "after",
    }
    for owner in owners:
        path = owner.parent / POINTS_RECEIPT_FILENAME
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"runtime benchmark-points receipt mismatch: {path}")


def _adapter_python_path(architecture: str | None, resolved_env: dict[str, dict[str, Any]]) -> dict[str, str] | None:
    """Return the PYTHONPATH entry of the runtime adapter of an architecture, or None for one without an adapter."""
    adapter = _ADAPTER_DIRS.get(architecture)
    if adapter is None:
        return None
    # Image layout belongs to this source-pinned adapter. An explicitly
    # configured path uses the existing deployment environment interface;
    # both preflight and generated run.sh receive the same resolved value.
    configured = resolved_env.get("PYTHONPATH")
    if configured is None:
        paths_file = Path(__file__).parent / "runtime" / adapter / "runtime-paths.json"
        python_path = json.loads(paths_file.read_text())["python_path"]
    else:
        python_path = configured.get("value")
    model = _ADAPTER_NAMES[adapter]
    if not isinstance(python_path, str) or not python_path:
        raise ValueError(f"{model} PYTHONPATH must name explicit absolute runtime paths")
    paths = python_path.split(":")
    if any(not part or not PurePosixPath(part).is_absolute() or "\n" in part or "\r" in part for part in paths):
        raise ValueError(f"{model} PYTHONPATH must name explicit absolute runtime paths")
    python_path = ":".join([REMOTE_WORKDIR, *(part for part in paths if part != REMOTE_WORKDIR)])
    return {"name": "PYTHONPATH", "value": python_path}


def _cell_generator_overrides(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    base: dict[str, Any],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    points = _cell_points(plan, cell, smoke=smoke)
    k31_native_state = _kimi_k31_native_state(plan)
    # Dynamo 17628144, InstrumentedScheduler._bench_materialize_prefill_candidate:
    # nonzero historical KV requires prefix lookup. This source-bound
    # baseline retains private Mamba state with prefix caching disabled.
    if (
        k31_native_state
        and cell.workload_kind == "prefill"
        and points is not None
        and any(point["total_kv_read_tokens"] != 0 for point in json.loads(points[0]).get("prefill", []))
    ):
        raise ValueError("K3.1 mamba none prefill requires total_kv_read_tokens=0 in every explicit point")
    enforce_eager = bool(getattr(plan.options, "enforce_eager", False))
    unsupported_base = set(base) - {"K8sConfig", "generator_dynamo_version"}
    if unsupported_base:
        raise ValueError(f"FPM runner accepts deployment-only Generator inputs, got {sorted(unsupported_base)}")
    service = {"include_frontend": False}
    deployment = base.get("K8sConfig") or {}
    mount_path = deployment.get("k8s_pvc_mount_path")
    model_path_in_pvc = deployment.get("k8s_model_path_in_pvc")
    if mount_path is not None or model_path_in_pvc is not None:
        if not mount_path or not model_path_in_pvc:
            raise ValueError("K8sConfig.k8s_pvc_mount_path and k8s_model_path_in_pvc must be provided together")
        relative_model_path = PurePosixPath(str(model_path_in_pvc))
        if relative_model_path.is_absolute() or ".." in relative_model_path.parts:
            raise ValueError("K8sConfig.k8s_model_path_in_pvc must be a relative path without '..'")
        deployed_model_path = str(PurePosixPath(str(mount_path)) / relative_model_path)
        service.update(
            {
                "model_path": deployed_model_path,
                "served_model_path": deployed_model_path,
                "served_model_name": plan.model_path,
            }
        )
    scheduler_args = [
        "--benchmark-mode",
        cell.workload_kind,
        "--benchmark-warmup-iterations",
        str(plan.options.warmup_iterations),
        "--max-model-len",
        str(plan.options.vllm_max_model_len),
    ]
    if enforce_eager:
        scheduler_args.append("--enforce-eager")
    if points is not None:
        payload = json.loads(points[0])
        if not payload[cell.workload_kind]:
            raise ValueError(f"benchmark-points manifest has no {cell.workload_kind} points for this cell")
        scheduler_args.extend(["--benchmark-points-file", f"{REMOTE_WORKDIR}/{POINTS_FILENAME}"])
    max_num_tokens = getattr(plan.options, "max_num_batched_tokens", None)
    max_num_seqs = getattr(plan.options, "max_num_seqs", None)
    compilation_config = dict(getattr(plan.options, "compilation_config", {}))
    if getattr(plan, "fpm_profile", None) is not None:
        deployment_profile = plan.deployment_profile(cell)
        assert deployment_profile is not None
        resources = deployment_profile.resources
        max_num_tokens = resources.max_num_tokens if max_num_tokens is None else max_num_tokens
        max_num_seqs = resources.max_batch_size if max_num_seqs is None else max_num_seqs
    if cell.workload_kind == "decode" and getattr(plan.options, "max_decode_batch_size", None):
        max_num_seqs = plan.options.max_decode_batch_size
    if cell.workload_kind == "prefill":
        profile = plan.options.prefill_sampling
        if not smoke or getattr(plan.options, "max_prefill_isl", None) is not None:
            max_num_tokens = profile.max_total_prefill_tokens
        if profile.max_batch_size is not None:
            max_num_seqs = profile.max_batch_size
    # A declared serving role owns one engine configuration. Aggregated probes
    # exercise both workloads without changing that configuration. Untagged
    # historical plans retain their original prefill-only override.
    if cell.workload_kind == "prefill" or getattr(plan.options, "worker_type", None) is not None:
        captures = plan.options.prefill_sampling
        if captures.cudagraph_capture_sizes is not None and not enforce_eager:
            compilation_config.update(
                cudagraph_capture_sizes=list(captures.cudagraph_capture_sizes),
                max_cudagraph_capture_size=captures.max_cudagraph_capture_size,
            )
    if compilation_config and not enforce_eager:
        scheduler_args.extend(
            ["--compilation-config", json.dumps(compilation_config, sort_keys=True, separators=(",", ":"))]
        )
    if cell.workload_kind == "prefill" and not smoke:
        if profile.cudagraph_capture_sizes is not None:
            scheduler_args.extend(["--prefill-max-new-token-samples", str(profile.max_new_token_samples)])
        # This cap depends only on scheduler bounds, not the runtime's graph
        # choices. The new-token axis remains Dynamo-owned in runtime mode.
        scheduler_args.extend(
            [
                "--prefill-max-kv-read-token-samples",
                str(profile.max_kv_read_token_samples),
            ]
        )
    elif smoke:
        if cell.workload_kind == "prefill":
            scheduler_args.extend(
                [
                    "--prefill-max-new-token-samples",
                    "2",
                    "--prefill-max-kv-read-token-samples",
                    "2",
                    "--prefix-max-batch-size-samples",
                    "1",
                ]
            )
        else:
            scheduler_args.extend(
                [
                    "--decode-max-kv-read-token-samples",
                    "2",
                    "--decode-max-batch-size-samples",
                    "2",
                ]
            )
    probe_sampling = getattr(plan, "probe_sampling", None)
    if probe_sampling is not None:
        sampling_flags = (
            {
                "--prefill-max-new-token-samples": probe_sampling["max_new_token_samples"],
                "--prefill-max-kv-read-token-samples": probe_sampling["max_kv_read_token_samples"],
                "--prefix-max-batch-size-samples": probe_sampling["max_batch_size_samples"],
            }
            if cell.workload_kind == "prefill"
            else {
                "--decode-max-kv-read-token-samples": probe_sampling["max_kv_read_token_samples"],
                "--decode-max-batch-size-samples": probe_sampling["max_batch_size_samples"],
            }
        )
        for flag, value in sampling_flags.items():
            if flag in scheduler_args:
                scheduler_args[scheduler_args.index(flag) + 1] = str(value)
            else:
                scheduler_args.extend([flag, str(value)])
    # Native point generation sees the runtime bounds before any cases are
    # queued. Each flag is emitted once, after resolving the phase's bounds.
    if max_num_tokens is not None:
        scheduler_args.extend(["--max-num-batched-tokens", str(max_num_tokens)])
    if max_num_seqs is not None:
        scheduler_args.extend(["--max-num-seqs", str(max_num_seqs)])
    model_args = []
    architecture = getattr(getattr(plan, "capability", None), "architecture", None)
    if k31_native_state:
        role = getattr(plan.options, "worker_type", None)
        if role not in {"prefill", "decode"} or cell.workload_kind != role:
            raise ValueError("K3.1 native state collection requires an independent prefill or decode worker")
        # vLLM image 88175ddf (amd64) / 52b79356 (arm64), KimiK3DeltaAttention
        # and MambaSpec: none retention owns one private state per request.
        # Dynamo 17628144 InstrumentedScheduler._kvwarm_warm_eligible computes
        # that state through native_exact_context without a prefix-cache hit.
        # Its _bench_prefill_kv_read_points returns [0] when prefix caching is
        # disabled; _bench_step_prefill injects ordinary new requests at KV=0.
        model_args.extend(
            [
                "--trust-remote-code",
                "--language-model-only",
                "--mamba-cache-mode",
                "none",
                "--mamba-ssm-cache-dtype",
                "float32",
            ]
        )
    if architecture == "DeepseekV41ForCausalLM":
        if plan.options.decoder_replay:
            raise NotImplementedError("vLLM DeepSeek-V4.1 true decoder replay is not verified")
        model_args.extend(
            ["--language-model-only", "--tokenizer-mode=deepseek_v41", '--engram-config={"cpu_offload":false}']
        )
        if (cell.workload_kind == "decode" or smoke) and max_num_tokens is None:
            model_args.extend(["--max-num-batched-tokens", str(plan.options.prefill_sampling.max_total_prefill_tokens)])
        if cell.workload_kind == "prefill" and smoke and plan.options.max_prefill_batch_size and max_num_seqs is None:
            model_args.extend(["--max-num-seqs", str(plan.options.max_prefill_batch_size)])
    if architecture == "GlmMoeDsaForCausalLM":
        # This is the serving path validated by the pinned GLM-5.2 vLLM image.
        # The parser does not alter FPM scheduling, but keeping the model's
        # native runtime initialization avoids measuring a different engine.
        model_args.extend(["--trust-remote-code", "--reasoning-parser=glm45"])
    if architecture == "Glm5NextForConditionalGeneration":
        # The GLM-5.3-Flash FPM producer loads the text decoder only (see the engine arguments of the vLLM producer
        # section in docs/glm53flash-fpm.md), so a runtime probe measures the cache capacity of the deployment that
        # collection uses.
        model_args.append("--language-model-only")
    env = [
        {"name": FPM_ENGINE_BENCHMARK_OUTPUT_ENV, "value": f"{FPM_RESULTS_DIR}/benchmark.json"},
        {"name": FPM_RUN_ID_ENV, "value": cell.cell_id},
    ]
    observe_memory = _observe_runtime_memory(plan, cell)
    observe_execution = _observe_runtime_execution(plan, cell)
    instrumentation = getattr(plan, "runtime_instrumentation", None)
    if instrumentation is not None:
        # Pass the selected pin to native model construction for both probes and
        # later formal collection. Local checkpoints otherwise resolve revision
        # to None; loaded config bytes remain independently verified on import.
        model_args.extend(["--revision", plan.runtime_launch["identity"]["model_revision"]])
    if observe_memory:
        if cell.workload_kind == "decode":
            # Use the prefill collection requirement for both phases when
            # deriving one serving memory profile. Existing declared profiles
            # retain their established phase-specific scheduling policies.
            model_args.append("--no-async-scheduling")
        model_args.extend(
            [
                "--worker-cls",
                "fpm_runtime_instrumentation.ObservedWorker"
                if instrumentation is not None
                else "fpm_memory_worker.FpmResourceWorker",
                "--scheduler-cls",
                "fpm_runtime_instrumentation.ObservedInstrumentedScheduler"
                if instrumentation is not None
                else "fpm_memory_scheduler.FpmResourceInstrumentedScheduler",
            ]
        )
    elif observe_execution:
        model_args.extend(
            [
                "--worker-cls",
                "fpm_memory_worker.FpmExecutionWorker",
                "--scheduler-cls",
                "fpm_memory_scheduler.FpmExecutionInstrumentedScheduler",
            ]
        )
    if instrumentation is not None:
        env.extend(
            {"name": name, "value": value}
            for name, value in {
                "AISIMULATE_RUNTIME_CONTEXT": f"{REMOTE_WORKDIR}/runtime-probe-context.json",
                "AISIMULATE_RUNTIME_INSTRUMENTATION": f"{REMOTE_WORKDIR}/runtime-instrumentation/manifest.json",
                "AISIMULATE_RUNTIME_OBSERVATION_DIR": FPM_RESULTS_DIR,
            }.items()
        )
    if architecture == "DeepseekV41ForCausalLM":
        from aisim_core.sdk.deepseek_v41 import MODEL_REVISION

        env.extend(
            [
                {"name": "DYN_FPM_DSV41_REAL_KV", "value": "1"},
                {"name": "DYN_FPM_INPUT_TEXT", "value": "/tmp/fpm-bench/fpm_text.txt"},
                {"name": "DYN_FPM_TOKENIZER_REVISION", "value": MODEL_REVISION},
            ]
        )
    glm_collection = _glm_collection(plan)
    if glm_collection:
        # The producer runs five warm-ups per point and refuses the global warm-up of Dynamo.
        if plan.options.warmup_iterations != 0:
            raise ValueError(
                "GLM-5.3-Flash collection requires warmup_iterations 0. The producer runs its own warm-ups"
            )
        # The producer records the actual CUDA graph dispatch of every measured step and requires synchronous
        # scheduling. Prefill always runs synchronously, and memory observation requests it for decode already.
        model_args.append("--cudagraph-metrics")
        if cell.workload_kind == "decode" and "--no-async-scheduling" not in model_args:
            model_args.append("--no-async-scheduling")
        # The first two values activate the source-checked producer. It measures every point of the frozen list as
        # given, reads the tokenizer and the configuration of the checkpoint at the revision that the engine loads,
        # and measures up to the context that the list was generated for.
        launch = getattr(plan, "runtime_launch", None)
        fpm_profile = getattr(plan, "fpm_profile", None)
        if launch is None and fpm_profile is None:
            raise ValueError(
                "GLM-5.3-Flash collection requires a probe launch or an FPM profile that names the model revision"
            )
        revision = launch["identity"]["model_revision"] if launch is not None else fpm_profile.model_revision
        # vLLM loads the weights of this revision, and the producer reads the configuration and the tokenizer of the
        # same revision. Without the flag, vLLM loads the default branch of a Hub ID. The probe launch passes it above.
        if "--revision" not in model_args:
            model_args.extend(["--revision", revision])
        env.extend(
            {"name": name, "value": value}
            for name, value in {
                "DYN_FPM_GLM53FLASH_REAL_KV": "1",
                "DYN_FPM_GLM53FLASH_PREFIX_SEED": "1",
                "DYN_FPM_BENCH_COLLECT_IMBALANCED": "1",
                "DYN_FPM_TOKENIZER_REVISION": revision,
                "DYN_FPM_GLM53FLASH_MEASURED_CONTEXT": str(glm_measured_context(plan.options)),
            }.items()
        )
    total_gpus = cell.topology.total_gpus
    generated = {
        "ServiceConfig": service,
        "DynConfig": {"mode": "agg"},
        "WorkerConfig": {"agg_workers": 1, "agg_gpus_per_worker": total_gpus},
        "K8sConfig": {
            "name_prefix": cell.cell_id,
            "extra_env": env,
            "fpm_resource_labels": {
                "aiconfigurator.nvidia.com/owned-by": "fpm-forward-collector",
                "aiconfigurator.nvidia.com/plan": plan.sha256[:16],
                FPM_CELL_LABEL: cell.cell_id,
            },
        },
        "params": {
            "agg": {
                "tensor_parallel_size": cell.topology.tp,
                "pipeline_parallel_size": cell.topology.pp,
                "data_parallel_size": cell.topology.dp,
                "moe_tensor_parallel_size": cell.topology.moe_tp,
                "moe_expert_parallel_size": cell.topology.moe_ep,
                "gpus_per_worker": total_gpus,
                "kv_cache_dtype": cell.kv_cache_dtype,
                "extra_cli_args": [],
            }
        },
    }
    gpu_memory_utilization = getattr(plan.options, "gpu_memory_utilization", None)
    if gpu_memory_utilization is not None:
        # Use the existing backend mapping to --gpu-memory-utilization. The
        # Generator preserves explicitly supplied values of this common key.
        generated["params"]["agg"]["kv_cache_free_gpu_memory_fraction"] = gpu_memory_utilization
    policy = cell.backend_policy.generator_overrides
    merged = _deep_merge(_deep_merge(base, generated), policy)

    # Pod-selection isolation rests on this label equaling the cell id; a
    # policy override that changed it would make the runner adopt (or miss)
    # another cell's pods, so re-assert the invariant after the merge.
    merged_labels = (merged.get("K8sConfig") or {}).get("fpm_resource_labels") or {}
    if merged_labels.get(FPM_CELL_LABEL) != cell.cell_id:
        raise ValueError(f"FPM resource label {FPM_CELL_LABEL} must equal the cell id after overrides")

    # User-supplied entries (the declared K8sConfig.extra_env input) resolve
    # first, then backend-policy entries, then Collector-owned identities; a
    # name claimed twice with different values fails closed rather than
    # silently overriding.
    base_env = (base.get("K8sConfig") or {}).get("extra_env") or []
    policy_env = (policy.get("K8sConfig") or {}).get("extra_env") or []
    resolved_env: dict[str, dict[str, str]] = {}
    for item in [*base_env, *policy_env, *env]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise TypeError("K8sConfig.extra_env entries must be {name, value} mappings")
        name = item["name"]
        if (
            name
            in {
                "FPM_SLURM_CPUS_PER_TASK",
                "FPM_SLURM_CPU_BIND",
                "FPM_NODE_RANK",
                "FPM_MASTER_ADDR",
                "FPM_LOCAL_GPU_COUNT",
            }
            and getattr(plan.options, "executor", None) == "slurm"
        ):
            raise ValueError(f"{name} is owned by the Slurm launcher")
        if name == "PYTHONHOME":
            raise ValueError("K8sConfig.extra_env does not support PYTHONHOME; use the image's Python prefix")
        existing = resolved_env.get(name)
        if existing is not None and existing != item:
            raise ValueError(f"conflicting FPM environment value for {name}")
        resolved_env[name] = copy.deepcopy(item)
    # A deployment input or the backend policy wins over the plan's default content.
    default_content = getattr(plan.options, "default_prefill_content", None)
    if default_content is not None and PREFILL_CONTENT_ENV not in resolved_env:
        resolved_env[PREFILL_CONTENT_ENV] = {"name": PREFILL_CONTENT_ENV, "value": default_content}
    # Only the frozen plan decides the power window; Dynamo would otherwise read
    # DYN_BENCHMARK_POWER_WINDOW_S as the flag.
    if {POWER_WINDOW_ENV, POWER_WINDOW_REQUIRED_ENV} & set(resolved_env):
        raise ValueError("the power window must be supplied through --fpm-measure-power")
    # vLLM 0.33.0 parses this as bool(int(value)) (vllm/envs.py:638). Probes use automatic attention dispatch;
    # import checks whether the selected backend actually disabled prefix caching in a worker.
    if (
        probe_sampling is not None
        and getattr(plan.options, "executor", "kubernetes") == "slurm"
        and getattr(plan, "runtime_backend_version", None) == "0.33.0"
        and (value := _command_env().get(BATCH_INVARIANT_ENV)) is not None
    ):
        try:
            int(value)
        except ValueError as error:
            raise ValueError(
                f"vLLM 0.33.0 requires an integer {BATCH_INVARIANT_ENV}; Slurm would pass {value!r}"
            ) from error
    # The V4.1 real-KV and GLM-5.3-Flash prefix-seed adapters run their pinned
    # pre-power Dynamo overlay, which has no power window (AISIM-1973 P2).
    pinned_adapter = any(
        resolved_env.get(name, {}).get("value") == "1"
        for name in ("DYN_FPM_DSV41_REAL_KV", "DYN_FPM_GLM53FLASH_REAL_KV")
    )
    measure_power = bool(getattr(plan.options, "measure_power", False)) and not pinned_adapter
    if measure_power:
        # Every pod of the plan, smoke included, preflights the image for the window.
        resolved_env[POWER_WINDOW_REQUIRED_ENV] = {"name": POWER_WINDOW_REQUIRED_ENV, "value": "1"}
    if architecture == "DeepseekV41ForCausalLM" or glm_collection:
        # A GLM-5.3-Flash runtime probe runs without the producer and keeps the import path of the image.
        resolved_env["PYTHONPATH"] = _adapter_python_path(architecture, resolved_env)
    readiness = resolved_env.get(READINESS_TIMEOUT_ENV, {}).get("value", DEFAULT_READINESS_TIMEOUT_SECONDS)
    if isinstance(readiness, bool) or not re.fullmatch(r"[1-9][0-9]*", str(readiness)) or int(readiness) > 3600:
        raise ValueError(f"{READINESS_TIMEOUT_ENV} must be an integer from 1 through 3600")
    resolved_env[READINESS_TIMEOUT_ENV] = {"name": READINESS_TIMEOUT_ENV, "value": str(readiness)}
    if (
        k31_native_state
        and cell.workload_kind == "decode"
        and resolved_env.get("DYN_BENCH_KV_WARMUP", {}).get("value", "on").lower() in {"off", "0", "false"}
    ):
        raise ValueError("formal K3.1 decode requires DYN_BENCH_KV_WARMUP enabled")
    merged.setdefault("K8sConfig", {})["extra_env"] = list(resolved_env.values())
    merged = with_kv_warmup_defaults(merged)

    policy_args = ((policy.get("params") or {}).get("agg") or {}).get("extra_cli_args") or []
    # vLLM's FlexibleArgumentParser accepts underscores in option names too.
    policy_flags = {str(argument).split("=", 1)[0].split(" ", 1)[0].replace("_", "-") for argument in policy_args}
    if _qwen_native_cache_layout(plan) and "--no-enable-prefix-caching" in policy_flags:
        raise ValueError(f"{architecture} requires prefix caching in both phases to keep the native cache layout")
    if k31_native_state and policy_flags & {
        "--mamba-cache-mode",
        "--mamba-ssm-cache-dtype",
        "--mamba-cache-dtype",
        "--speculative-config",
        "--no-language-model-only",
        "--enable-prefix-caching",
    }:
        raise ValueError(
            "backend policy cannot change K3.1 observed private state, prefix caching or speculation settings"
        )
    if instrumentation is not None and "--revision" in policy_flags:
        raise ValueError("backend policy cannot override the runtime probe's selected model revision")
    if (observe_memory or observe_execution) and "--worker-cls" in policy_flags:
        raise ValueError("backend policy cannot replace the runtime execution/memory observer worker class")
    if (observe_memory or observe_execution) and "--scheduler-cls" in policy_flags:
        raise ValueError("backend policy cannot replace runtime execution/memory observer scheduler class")
    if observe_memory and policy_flags & {"--kv-cache-memory-bytes", "--num-gpu-blocks-override"}:
        raise ValueError("backend policy cannot replace runtime memory observer classes or automatic cache sizing")
    if observe_memory and "--mamba-cache-mode" in policy_flags:
        # The prefix-caching setting selects the Mamba mode (vLLM 0.33.0 models/config.py:763-787).
        raise ValueError("backend policy cannot select the Mamba cache mode for runtime memory observation")
    if observe_memory and "--async-scheduling" in policy_flags:
        raise ValueError("runtime memory collection requires synchronous scheduling in both phases")
    if gpu_memory_utilization is not None and "--gpu-memory-utilization" in policy_flags:
        raise ValueError("backend policy cannot override --fpm-gpu-memory-utilization with extra CLI arguments")
    if cell.workload_kind == "prefill" and profile.cudagraph_policy == "runtime":
        graph_options = ("--compilation-config", "--cudagraph-capture-sizes", "--max-cudagraph-capture-size")
        if policy_flags.intersection(graph_options):
            raise ValueError("runtime prefill CUDA-graph policy cannot use backend capture overrides")
    if policy_flags & {"--enforce-eager", "--no-enforce-eager"}:
        raise ValueError("eager execution must be supplied through --fpm-enforce-eager")
    if "--benchmark-points-file" in policy_flags:
        raise ValueError("benchmark points must be supplied through --fpm-benchmark-points-file")
    if any(str(arg).split("=", 1)[0] == FPM_POWER_WINDOW_FLAG for arg in policy_args):
        raise ValueError("the power window must be supplied through --fpm-measure-power")
    # Smoke runs share the formal plan but never measure power.
    if measure_power and not smoke:
        scheduler_args.extend([FPM_POWER_WINDOW_FLAG, str(FPM_POWER_MIN_WINDOW_S)])
    if cell.workload_kind == "decode":
        prefix_caching = _decode_prefix_caching_mode(plan, cell, native_state=k31_native_state)
        policy_disables = "--no-enable-prefix-caching" in policy_flags
        policy_enables = "--enable-prefix-caching" in policy_flags
        if prefix_caching == "enabled" and policy_disables:
            if cell.parallel_strategy in KVWARM_STRATEGIES:
                raise ValueError(
                    f"FPM decode strategy {cell.parallel_strategy!r} requires prefix caching for KV warm-up"
                )
            raise ValueError(
                "GLM-5.3-Flash decode requires prefix caching in every strategy. The producer seeds real KV through it"
            )
        if prefix_caching == "disabled" and policy_enables:
            raise ValueError(
                f"FPM decode strategy {cell.parallel_strategy!r} requires prefix caching disabled for fake-KV"
            )
        workload_args = () if prefix_caching == "enabled" else _FPM_VLLM_DECODE_FAKE_KV_ARGS
    else:
        workload_args = _FPM_VLLM_PREFILL_ARGS
        if k31_native_state:
            workload_args = (*workload_args, "--no-enable-prefix-caching")
    resolved_args = [*_FPM_VLLM_RUNTIME_ARGS, *workload_args, *model_args, *policy_args]
    has_benchmark_timeout = any(
        str(argument) == "--benchmark-timeout" or str(argument).startswith("--benchmark-timeout=")
        for argument in resolved_args
    )
    if not has_benchmark_timeout:
        # Dynamo's engine-side default is 300 seconds. A formal native grid
        # can legitimately run longer even though the outer Kubernetes exec
        # timeout is four hours, so make the inner deadline campaign-safe.
        resolved_args.extend(["--benchmark-timeout", str(DEFAULT_BENCHMARK_TIMEOUT_SECONDS)])
    resolved_args.extend(scheduler_args)
    merged_agg = merged.setdefault("params", {}).setdefault("agg", {})
    if (
        gpu_memory_utilization is not None
        and merged_agg.get("kv_cache_free_gpu_memory_fraction") != gpu_memory_utilization
    ):
        raise ValueError("backend policy cannot change --fpm-gpu-memory-utilization")
    merged_agg.update({"extra_cli_args": resolved_args})
    return merged


_UNRESOLVED_BUNDLE = object()


def _kimi_k31_native_state(plan, bundle=_UNRESOLVED_BUNDLE) -> bool:
    capability = getattr(plan, "capability", None)
    config = getattr(getattr(capability, "model_config", None), "payload", {})
    if getattr(capability, "architecture", None) != "KimiK31ForConditionalGeneration" and (
        config.get("architectures") or []
    )[:1] != ["KimiK31ForConditionalGeneration"]:
        return False
    if bundle is _UNRESOLVED_BUNDLE:
        bundle = getattr(plan, "runtime_instrumentation", None)
    if bundle is None:
        return False
    from .runtime_k31 import is_audited_runtime

    return is_audited_runtime(bundle.manifest["runtime"])


def _require_k31_execution_inputs(plan: FPMCollectionPlan) -> None:
    from .database import _is_k31

    if _is_k31(plan) and (not _kimi_k31_native_state(plan) or plan.runtime_launch is None):
        raise ValueError("K3.1 execution requires an audited instrumentation bundle and accepted runtime launch")


def _qwen_native_cache_layout(plan: FPMCollectionPlan) -> bool:
    architecture = getattr(getattr(plan, "capability", None), "architecture", None)
    return (
        architecture in {"Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"}
        and getattr(plan, "runtime_backend_version", None) == "0.33.0"
        and getattr(plan.options, "worker_type", None) in (None, "aggregated")
    )


def _decode_prefix_caching_mode(
    plan: FPMCollectionPlan, cell: FPMCell, *, bundle=_UNRESOLVED_BUNDLE, native_state: bool | None = None
) -> str:
    """Return the rendering/checkpoint policy for one decode cell of a probe or collection plan.

    A GLM-5.3-Flash plan keeps prefix caching in every strategy, because its producer seeds real KV through it.
    Aggregated dense Qwen3.5 on the audited vLLM 0.33 runtime uses native
    exact-context warm-up for its recurrent layers. The same prefix policy in
    both phases keeps the Mamba mode and physical cache layout compatible.
    Standalone roles retain their single-phase strategy policy.
    """

    if native_state is None:
        native_state = _kimi_k31_native_state(plan, bundle)
    if native_state:
        return "disabled"
    architecture = getattr(getattr(plan, "capability", None), "architecture", None)
    if _qwen_native_cache_layout(plan):
        return "enabled"
    if architecture == GLM_ARCHITECTURE or cell.parallel_strategy in KVWARM_STRATEGIES:
        return "enabled"
    return "disabled"


def _sglang_sampling_metadata(plan: FPMCollectionPlan, cell: FPMCell, *, smoke: bool) -> dict[str, int | str | None]:
    """Record what an SGLang cell was given.

    An SGLang engine captures its own CUDA graph sizes and the launcher reads them from it, so the record holds no
    vLLM capture count and no host-side axis count.
    """
    points = _cell_points(plan, cell, smoke=smoke)
    metadata: dict[str, int | str | None] = {}
    if points is not None:
        metadata["benchmark_points_sha256"] = points[1]
        metadata["requested_point_count"] = len(json.loads(points[0])[cell.workload_kind])
    if cell.workload_kind != "prefill":
        # The launcher seeds every decode context through SGLang's radix cache and refuses a run without it. The
        # cell's command never switches it off.
        metadata["decode_radix_cache"] = "enabled"
    elif points is None:
        sampling = plan.options.prefill_sampling
        # The two caps of the cell's command. The new-token cap is the cell's token budget
        # (sglang_fpm_builder.py): the axis holds distinct values up to that budget, so the cap cuts nothing. A
        # smoke cell keeps the 2 and 2 of _cell_generator_overrides.
        metadata["prefill_max_new_token_samples"] = 2 if smoke else sampling.max_total_prefill_tokens
        metadata["prefill_max_kv_read_token_samples"] = 2 if smoke else sampling.max_kv_read_token_samples
        metadata["prefill_new_token_axis_source"] = "sglang_engine_cuda_graph_sizes"
    return metadata


def _configured_sampling_metadata(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    *,
    smoke: bool,
    bundle=_UNRESOLVED_BUNDLE,
) -> dict[str, int | str | None]:
    if getattr(plan, "backend", "vllm") == "sglang":
        return _sglang_sampling_metadata(plan, cell, smoke=smoke)
    points = _cell_points(plan, cell, smoke=smoke)
    if points is not None:
        metadata: dict[str, int | str | None] = {
            "benchmark_points_sha256": points[1],
            "requested_point_count": len(json.loads(points[0])[cell.workload_kind]),
        }
        # A generated list names its generator, and its smoke names the subset that it measured.
        if getattr(plan.options, "benchmark_points_origin", None) == GLM_POINTS_ORIGIN:
            if smoke:
                metadata["smoke_manifest"] = GLM_SMOKE_MANIFEST
            else:
                metadata["benchmark_points_origin"] = GLM_POINTS_ORIGIN
        # Every GLM-5.3-Flash collection cell measures a frozen list, so its decode cells record their prefix-caching
        # policy here. The cells of other lists keep the metadata that they have always had.
        if cell.workload_kind == "decode" and _glm_collection(plan):
            metadata["decode_prefix_caching"] = _decode_prefix_caching_mode(plan, cell)
        return metadata
    if cell.workload_kind != "prefill":
        # Derive checkpoint evidence from the same predicate used to
        # render the engine flags. _cell_generator_overrides rejects policy
        # arguments that conflict with this resolved protocol.
        return {"decode_prefix_caching": _decode_prefix_caching_mode(plan, cell, bundle=bundle)}
    if smoke:
        payload: dict[str, int | str | None] = {"prefill_max_new_token_samples": 2}
        if plan.options.prefill_sampling.cudagraph_policy == "runtime":
            payload["prefill_cudagraph_policy"] = "runtime"
        return payload
    profile = plan.options.prefill_sampling
    payload = {
        "prefill_cudagraph_capture_size_count": len(profile.cudagraph_capture_sizes)
        if profile.cudagraph_capture_sizes is not None
        else None,
        "prefill_requested_new_token_axis_count": len(profile.new_token_axis_points)
        if profile.new_token_axis_points is not None
        else None,
        "prefill_max_new_token_samples": profile.max_new_token_samples,
    }
    if profile.cudagraph_policy == "runtime":
        payload["prefill_cudagraph_policy"] = "runtime"
    return payload


def _worker_command(command: list[str], environment: dict[str, str] | None):
    """Deliver the private environment over the command's stdin for the lifetime of this worker."""
    if not environment:
        return command, {}
    bootstrap = (
        "import json,os,sys; env={**os.environ, **json.load(sys.stdin)}; os.execvpe(sys.argv[1], sys.argv[1:], env)"
    )
    return ["python3", "-I", "-S", "-c", bootstrap, *command], {"stdin_text": json.dumps(environment)}


_RUN_SCRIPT_ASSIGNMENT_RE = re.compile(r"^(?:export )?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.MULTILINE)
_RUN_SCRIPT_INHERITED_RE = re.compile(
    r'"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)(:-(?:[^{}"]|\$\{[^{}"]*\})*)?\}|([A-Za-z_][A-Za-z0-9_]*))"'
)


def _reject_shadowed_worker_environment(
    run_script: str, names: set[str], empty: set[str] | frozenset[str] = frozenset()
) -> None:
    """Fail closed when run.sh would overwrite a worker-delivered environment value.

    Private ``extra_env`` entries reach the engine through the worker process
    environment, before run.sh runs. Track the origin of values through the
    generated script's assignments, including saved copies used by SGLang.
    Only whole-value, double-quoted references (with an optional default) can
    preserve an inherited value. Literals, including quoted dollar signs, and
    other expressions count as overwrites. A later reference to an already
    overwritten variable cannot restore the caller's value.

    ``empty`` names the private entries whose delivered value is the empty
    string. Bash applies a ``${NAME:-default}`` default to an empty value as
    well as an unset one, so such a default overwrites those entries.
    """
    origins: dict[str, str | None] = {name: name for name in names}
    for name, value in _RUN_SCRIPT_ASSIGNMENT_RE.findall(run_script):
        inherited = _RUN_SCRIPT_INHERITED_RE.fullmatch(value)
        source = (inherited[1] or inherited[3]) if inherited else None
        origin = origins.get(source)
        if origin in empty and inherited[2] is not None:
            origin = None
        origins[name] = origin
    shadowed = sorted(name for name in names if origins[name] != name)
    if shadowed:
        raise ValueError(
            "extra_env cannot override "
            + ", ".join(shadowed)
            + ": the generated run.sh sets it from the target hardware/deployment facts after the "
            "worker environment is applied. Remove the entry, or change the rendered deployment "
            "(for example the topology) that sets it"
        )


def _write_runtime_environment(cell_dir: Path, overrides: dict[str, Any]) -> None:
    # This script is sourced before version detection and preflight as well as by the gate.
    lines = ["# Generated Collector deployment environment."]
    for item in overrides["K8sConfig"]["extra_env"]:
        value = item.get("value")
        if not isinstance(value, str):
            raise ValueError(f"Collector startup environment {item['name']} requires a literal string")
        lines.append(f"export {item['name']}={shlex.quote(value)}")
    (cell_dir / RUNTIME_ENV_FILENAME).write_text("\n".join(lines) + "\n")


def _public_startup_overrides(plan, cell, cell_dir, *, expected_environment, declared, private, smoke):
    """Reconstruct preflight settings from the frozen public request and the Collector's own plan.

    The execution environment is a separate worker-only input. A generated setting archived by
    digest (for example the adapter path) must reproduce that digest before it can be exported.
    """
    request = json.loads((cell_dir / "generator-request.json").read_bytes())
    stored = request["K8sConfig"]["extra_env"]
    if stored != expected_environment:
        raise ValueError("public startup environment changed after the generator request was archived")
    saved = {item["name"]: item for item in stored}
    controls = [item for name, item in saved.items() if name in declared and name not in private and "value" in item]
    # Reapply the public control contract independently of worker delivery.
    public_deployment = {"K8sConfig": {"extra_env": controls}}
    validated = archive_generator_overrides(public_deployment)
    if any("value_from_env" in item for item in validated["K8sConfig"]["extra_env"]):
        raise ValueError("public startup contains a private deployment input")
    generated = _cell_generator_overrides(plan, cell, public_deployment, smoke=smoke)
    exports = []
    for item in generated["K8sConfig"]["extra_env"]:
        name, value = item["name"], item["value"]
        if name in private:
            continue
        recorded = saved.get(name)
        if recorded is None or (
            recorded.get("value") != value
            and recorded.get("value_sha256") != hashlib.sha256(value.encode()).hexdigest()
        ):
            raise ValueError(f"public startup {name} disagrees with the frozen generator request")
        exports.append(item)
    return {"K8sConfig": {"extra_env": exports}}


def _profile_free_system_spec(system: str) -> dict:
    from aisim.generator.naive import _DEFAULT_GPUS_PER_NODE, _DEFAULT_VRAM_BYTES
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk.perf_database import explicit_systems_paths
    from aisim_core.sdk.system_spec import parse_system_spec_yaml

    # Historical profile-free renders used SDK roots, ignoring the environment
    # hardware override. Fall back to packaged hardware for operation-only roots,
    # and read afresh: these plans do not freeze hardware between attempts.
    for root in [*(explicit_systems_paths() or []), PACKAGED_SYSTEMS_DIR]:
        path = Path(root) / f"{system}.yaml"
        if path.is_file():
            spec = parse_system_spec_yaml(path.read_bytes())
            if not isinstance(spec, dict) or not spec:
                raise ValueError(f"invalid hardware specification for system {system!r}: gpu.mem_capacity is required")
            return spec
    # Only a genuinely absent file retains the Generator's historical defaults.
    return {"gpu": {"mem_capacity": _DEFAULT_VRAM_BYTES}, "node": {"num_gpus_per_node": _DEFAULT_GPUS_PER_NODE}}


def _render_cell(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    cell_dir: Path,
    generator_overrides: dict[str, Any],
    *,
    smoke: bool = False,
    resolve_environment: bool = True,
    worker_environment: dict[str, str] | None = None,
    check_worker_environment: bool = True,
    system_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if getattr(plan, "backend", "vllm") == "sglang":
        # The Generator's FPM target renders Dynamo vLLM cells only. The SGLang builder asks this function for the
        # vLLM render of the same cell and translates it.
        from . import sglang_fpm_builder

        # Collect the delivered private values to check them against the translated launcher.
        delivered: dict[str, str] = {}
        artifacts = sglang_fpm_builder.render_cell(
            plan,
            cell,
            cell_dir,
            generator_overrides,
            smoke=smoke,
            render_vllm_cell=partial(
                _render_cell,
                resolve_environment=resolve_environment,
                worker_environment=delivered,
                check_worker_environment=False,
                system_spec=system_spec,
            ),
        )
        if worker_environment is not None:
            worker_environment.update(delivered)
        # Check the translated launcher: it may restore a worker-delivered value after its exports.
        archive = archive_generator_overrides(generator_overrides)
        _reject_shadowed_worker_environment(
            (cell_dir / FPM_RUN_SCRIPT_FILENAME).read_text(),
            {item["name"] for item in archive["K8sConfig"]["extra_env"] if "value_from_env" in item},
            {name for name, value in delivered.items() if value == ""},
        )
        return artifacts
    from aisim.generator.api import generate_from_request
    from aisim.generator.naive import build_naive_generator_params
    from aisim.generator.request import from_legacy_params

    archive = archive_generator_overrides(generator_overrides)
    references = {item["name"]: item for item in archive["K8sConfig"]["extra_env"] if "value_from_env" in item}
    rendering = (
        resolve_archived_generator_overrides(generator_overrides) if resolve_environment else copy.deepcopy(archive)
    )
    if not resolve_environment:
        for item in rendering["K8sConfig"]["extra_env"]:
            if "value_from_env" in item:
                name = item["name"]
                item.clear()
                item.update(
                    name=name, value=f"/__aisimulate_environment_reference__/{name}/{references[name]['value_sha256']}"
                )
    overrides = _cell_generator_overrides(
        plan,
        cell,
        rendering,
        smoke=smoke,
    )
    # Private entries are omitted before generating any Pod, script or
    # staged file. Keep the effective values (including adapter PYTHONPATH)
    # solely for the already-verified worker process.
    entries = overrides["K8sConfig"]["extra_env"]
    empty = (
        {item["name"] for item in entries if item["name"] in references and item.get("value") == ""}
        if resolve_environment
        else set()
    )
    if worker_environment is not None and resolve_environment:
        worker_environment.update({item["name"]: item["value"] for item in entries if item["name"] in references})
    overrides["K8sConfig"]["extra_env"] = [item for item in entries if item["name"] not in references]
    # A Dynamo release is provenance, not collection compatibility or template
    # intent. Strip it before schema defaults can derive an image/backend from it.
    overrides.pop("generator_dynamo_version", None)
    if system_spec is None:
        system_spec = getattr(plan, "system_spec", None)
    if system_spec is None and getattr(plan, "fpm_profile", None) is None:
        system_spec = _profile_free_system_spec(plan.system)
    # The Generator owns deployment rendering, but its naive serving defaults
    # intentionally synthesize max batch/token/sequence limits from an SLA.
    # Native self-benchmarking must instead observe the limits resolved by the
    # target vLLM image, so declare preserve_engine_limits: the Generator
    # strips those optional engine-policy fields and keeps its rule plugin
    # from reintroducing them; topology, dtype, model identity, and Pod
    # rendering continue through the normal typed request path.
    params = build_naive_generator_params(
        model_name=plan.model_path,
        total_gpus=cell.topology.total_gpus,
        system_name=plan.system,
        backend_name=plan.backend,
        mode="agg",
        generator_overrides=overrides,
        preserve_engine_limits=True,
        # Render is a pure function of the frozen plan: model metadata comes
        # from the plan's resolved config evidence, never from re-resolving
        # plan.model_path — which may identify a checkpoint reachable only
        # inside the cluster (--fpm-model-config campaigns).
        model_config=plan.capability.model_config.parsed_payload(),
        system_spec=system_spec,
    )
    request = from_legacy_params(params, plan.backend)
    request = replace(
        request,
        emit=replace(request.emit, deployment_target="fpm", output_dir=str(cell_dir)),
        backend=replace(
            request.backend,
            generated_config_version=overrides.get("generated_config_version"),
        ),
    )
    errors = request.validate()
    if errors:
        raise ValueError(f"invalid GeneratorRequest for {cell.cell_id}: {errors}")
    artifacts = generate_from_request(request, output_dir=str(cell_dir))
    if check_worker_environment:
        _reject_shadowed_worker_environment((cell_dir / FPM_RUN_SCRIPT_FILENAME).read_text(), set(references), empty)
    # Both renderings retain the same digest-bound launch evidence.
    archived = archive_generator_overrides(params)
    if references:
        archived_entries = {item["name"]: item for item in archived["K8sConfig"]["extra_env"]}
        archived_entries.update(references)
        ordered = [archived_entries.pop(item["name"]) for item in entries]
        archived["K8sConfig"]["extra_env"] = [*ordered, *archived_entries.values()]
    _atomic_json(cell_dir / "generator-request.json", archived)
    startup = _public_startup_overrides(
        plan,
        cell,
        cell_dir,
        expected_environment=archived["K8sConfig"]["extra_env"],
        declared={item["name"] for item in archive["K8sConfig"]["extra_env"]},
        private=set(references),
        smoke=smoke,
    )
    _write_runtime_environment(cell_dir, startup)
    return artifacts


def _expected_nodes(manifest: Path) -> int:
    return fpm_workload_node_count(_workload_document(_manifest_documents(manifest)))


def _validate_runtime_collection(
    cell: FPMCell,
    raw_root: Path,
    *,
    expected_plan_sha256: str | None = None,
    expected_attempt_id: str | None = None,
) -> int:
    """Validate PR11509 native rank artifacts and return the runtime point count."""
    return _runtime_collection_summary(
        cell,
        raw_root,
        expected_plan_sha256=expected_plan_sha256,
        expected_attempt_id=expected_attempt_id,
    )["measured_point_count"]


def _runtime_collection_summary(
    cell: FPMCell,
    raw_root: Path,
    *,
    expected_plan_sha256: str | None = None,
    expected_attempt_id: str | None = None,
    backend: str = "vllm",
    is_moe: bool | None = None,
    points_source: SglangPointsSource | None = None,
    plan: FPMCollectionPlan | None = None,
) -> dict[str, Any]:
    """Return auditable unique-axis counts from a validated native grid.

    ``backend``, ``is_moe`` and ``points_source`` are those of the plan the cell belongs to
    (``validate_native_collection``).
    """

    collection = validate_native_collection(
        cell,
        raw_root,
        expected_plan_sha256=expected_plan_sha256,
        expected_attempt_id=expected_attempt_id,
        expected_backend=backend,
        expected_moe=is_moe,
        expected_points=points_source,
        deployment=plan.deployment_profile(cell) if getattr(plan, "fpm_profile", None) is not None else None,
    )
    if plan is not None:
        from .database import require_kda_real_kv

        require_kda_real_kv(plan, cell, collection)
    if collection.execution_mode == "native_graph_policy":
        try:
            extract_measurement_evidence(raw_root, collection)
        except ValueError as error:
            raise _InvalidGlmMeasurement(str(error)) from error
    points = tuple(measurement.point for measurement in collection.points)
    summary = {
        "measured_point_count": len(points),
        "measured_batch_size_axis_count": len({int(point["batch_size"]) for point in points}),
        "measured_kv_read_axis_count": len({int(point["total_kv_read_tokens"]) for point in points}),
        "native_kv_seed_regime_counts": dict(
            Counter(measurement.kv_seed_regime or "unreported" for measurement in collection.points)
        ),
    }
    if collection.kvwarm_meta is not None:
        summary["native_kvwarm"] = collection.kvwarm_meta
    if cell.workload_kind == "prefill":
        summary["measured_new_token_axis_count"] = len({int(point["total_prefill_tokens"]) for point in points})
    return summary


def _validated_terminal_database(plan: FPMCollectionPlan, checkpoint: dict[str, Any]) -> bool:
    """A validated publication can outlive all raw cell artifacts."""
    database_entry = checkpoint.get("database")
    if (
        isinstance(database_entry, dict)
        and database_entry.get("status") == "passed"
        and database_entry.get("plan_cells") == len(plan.cells)
        and database_entry.get("missing_cells") == []
    ):
        try:
            from .database import validate_formal_database_commit

            validate_formal_database_commit(
                Path(str(database_entry.get("parquet", ""))).expanduser(),
                Path(str(database_entry.get("metadata", ""))).expanduser(),
                plan,
                expected_attempt_ids={
                    cell.cell_id: _required_attempt_id(checkpoint["cells"].get(cell.cell_id, {}), cell.cell_id)
                    for cell in plan.cells
                },
                reused_cell_ids=tuple(database_entry.get("skipped_first_publisher_wins", ())),
                expected_cell_rows=database_entry.get("cell_rows"),
            )
        except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
            logger.warning("Completed FPM database checkpoint failed validation; rebuilding: %s", error)
        else:
            logger.info("Validated completed FPM database; resume has no publication work")
            return True

    return False


def _validate_legacy_cell_placement(cell: FPMCell, manifest: Path, system_spec: dict[str, Any]) -> None:
    from .runtime_probe import _node_layout, _rendered_node_layout

    try:
        layout = _rendered_node_layout(cell.topology.total_gpus, manifest)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        raise ValueError(
            f"legacy retained cell {cell.cell_id!r} node layout cannot be verified; use a fresh collection directory"
        ) from error
    if layout != _node_layout(cell.topology.total_gpus, system_spec):
        raise ValueError(
            f"legacy retained cell {cell.cell_id!r} node layout differs from selected hardware;"
            " use a fresh collection directory"
        )


def resume_legacy_profile_plan(
    plan: FPMCollectionPlan,
    checkpoint_path: Path,
    artifact_root: str | Path,
    *,
    smoke: bool,
    generator_overrides: dict[str, Any],
    publish_database: bool = False,
    publish_partial: bool = False,
    placement_cell_ids: set[str] | None = None,
    warn_missing_archive: bool = False,
) -> FPMCollectionPlan:
    """Keep historical identity while binding the newly verified hardware and probe evidence."""
    if checkpoint_path.is_file():
        previous = json.loads(checkpoint_path.read_text())
        digest = previous.get("plan_sha256")
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) and digest != plan.sha256:
            # Only additive hardware and probe-context fields may differ. Verify
            # the original plan, keeping its hash, completed cells and artifact root.
            archived = Path(artifact_root).expanduser().resolve() / digest[:16]
            if smoke:
                archived /= "smoke"
            source = archived / "collection-plan.json"
            if not source.is_file():
                if warn_missing_archive:
                    logger.warning(
                        "If you are resuming the same FPM campaign, restore its archived plan at %s.", source
                    )
            elif plan.fpm_profile is not None:
                from .repeatability import load_repeatability_source

                saved = json.loads(source.read_text())
                if "system_spec" not in saved and saved.get("sha256") == digest:
                    historical = load_repeatability_source(archived, saved_plan=saved)
                    candidate = plan.to_dict()
                    candidate.pop("system_spec", None)
                    observation = candidate.get("runtime_observation")
                    if isinstance(observation, dict) and "probe_context" not in saved.get("runtime_observation", {}):
                        from .runtime_probe import validate_collection_probe_launch

                        # The old plan did not serialize probe placement. Verify
                        # the additive context against its unchanged collection
                        # inputs before excluding it from the legacy comparison.
                        validate_collection_probe_launch(
                            plan.runtime_launch,
                            plan.runtime_instrumentation,
                            model_path=plan.model_path,
                            system=plan.system,
                            backend=plan.backend,
                            backend_version=plan.capability.aic_database_version,
                            cells=plan.cells,
                            options=plan.options,
                            profile=plan.fpm_profile,
                            generator_overrides=generator_overrides,
                            system_spec=plan.system_spec,
                            probe_context=observation.pop("probe_context", None),
                        )
                    candidate["sha256"] = digest
                    if candidate == saved:
                        if publish_database and not smoke and _validated_terminal_database(historical, previous):
                            # The committed database binds identity and attempts;
                            # pruning cell manifests does not reopen collection.
                            return replace(
                                historical,
                                _execution_system_spec_json=json.dumps(plan.system_spec),
                                _resume_comparison_plan=plan,
                            )
                        # The legacy hash did not bind hardware. Retained cells
                        # may have run with a different node count even when
                        # memory admission and every other plan input match.
                        for cell in historical.cells:
                            reused_for_publication = (
                                publish_database
                                and publish_partial
                                and not smoke
                                and previous.get("cells", {}).get(cell.cell_id, {}).get("status") == "passed"
                            )
                            if (
                                placement_cell_ids is not None
                                and cell.cell_id not in placement_cell_ids
                                and not reused_for_publication
                            ):
                                continue
                            if cell.cell_id not in previous.get("cells", {}):
                                continue
                            manifest = archived / "cells" / cell.cell_id / FPM_MANIFEST_FILENAME
                            if previous["cells"][cell.cell_id].get("status") != "passed" and not manifest.exists():
                                # A checkpoint is written before rendering. An
                                # unrendered attempt can retry; recovery below
                                # still requires placement proof to reuse data.
                                continue
                            _validate_legacy_cell_placement(cell, manifest, plan.system_spec)
                        return replace(
                            historical,
                            _execution_system_spec_json=json.dumps(plan.system_spec),
                            _resume_comparison_plan=plan,
                        )
    return plan


def _load_checkpoint(path: Path, plan: FPMCollectionPlan, resume: bool) -> dict[str, Any]:
    if resume and path.exists():
        payload = json.loads(path.read_text())
        if payload.get("schema") != CHECKPOINT_SCHEMA or payload.get("plan_sha256") != plan.sha256:
            raise ValueError("FPM checkpoint does not match the current frozen plan")
        return payload
    return {"schema": CHECKPOINT_SCHEMA, "plan_sha256": plan.sha256, "cells": {}}


def _required_attempt_id(entry: dict[str, Any], cell_id: str) -> str:
    attempt_id = entry.get("attempt_id")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise ValueError(f"passed FPM checkpoint cell {cell_id!r} has no attempt identity")
    return attempt_id


def _runtime_timing_summary(raw_root: Path) -> dict[str, int | float]:
    """Summarize validated rank timing without treating merged artifacts as ranks."""

    rank_timings = []
    for path in sorted(raw_root.glob(f"**/{FPM_BENCHMARK_RESULT_GLOB}")):
        payload = json.loads(path.read_text())
        if payload.get("artifact_type") == "merged" or path.stem.endswith("_merged"):
            continue
        timing = payload.get("timing")
        if not isinstance(timing, dict):
            continue
        benchmark_elapsed = timing.get("benchmark_elapsed_seconds")
        measured_iterations = timing.get("measured_iteration_seconds")
        if not isinstance(benchmark_elapsed, (int, float)) or benchmark_elapsed < 0:
            continue
        if not isinstance(measured_iterations, (int, float)) or measured_iterations < 0:
            continue
        rank_timings.append((float(benchmark_elapsed), float(measured_iterations)))
    if not rank_timings:
        return {}
    return {
        "runtime_rank_count": len(rank_timings),
        "benchmark_elapsed_seconds": max(value[0] for value in rank_timings),
        "measured_iteration_seconds": max(value[1] for value in rank_timings),
    }


def _cell_runner(plan: FPMCollectionPlan, cell: FPMCell, manifest: Path, cell_dir: Path):
    executor = getattr(plan.options, "executor", "kubernetes")
    if executor == "slurm":
        from .slurm import SlurmCellRunner

        return SlurmCellRunner(
            manifest,
            cell_dir,
            image=plan.options.slurm_container_image,
            mounts=plan.options.slurm_container_mounts,
            total_gpus=cell.topology.total_gpus,
            cpus_per_task=plan.options.slurm_cpus_per_task,
            cpu_bind=plan.options.slurm_cpu_bind,
            attention_tp=cell.topology.tp,
        )
    if executor != "kubernetes":
        raise ValueError(f"unknown FPM executor {executor!r}")
    return KubernetesCellRunner(manifest, cell_dir)


def _publish_slurm_results(delivery, cell_dir, cell, generator_overrides, campaign_root, *, publish_snapshot=None):
    source = delivery / "diagnostics"
    if source.exists():
        publish_private_diagnostics(
            source,
            cell_dir,
            lambda snapshot: sanitize_recovered_diagnostics(
                snapshot, generator_overrides, cell=cell, phase_dir=cell_dir
            ),
            campaign_root=campaign_root,
            runtime_dir=delivery / "slurm-runtime",
            publish_snapshot=publish_snapshot,
        )


def _sweep_slurm_delivery(plan, cell, cell_dir, generator_overrides, campaign_root, *, publish_snapshot=None):
    delivery = private_delivery_path(cell_dir)
    resource = _cell_runner(plan, cell, cell_dir / FPM_MANIFEST_FILENAME, cell_dir)
    if delivery is not None and (delivery / "diagnostics").is_dir():
        resource.output_dir = delivery / "diagnostics"
    try:
        resource._private_values = private_values(generator_overrides, verify=True)
    except ValueError:
        resource._private_values = None
    resource.cleanup()
    if delivery is not None:
        _publish_slurm_results(
            delivery, cell_dir, cell, generator_overrides, campaign_root, publish_snapshot=publish_snapshot
        )
    reclaim_delivery(cell_dir)


def _salvage_artifacts(resource, cell_id: str) -> None:
    """Best-effort artifact salvage after a failed or interrupted attempt.

    kubectl-exec disconnects do not stop pod processes, so the runtime may
    still be writing when the failure handler runs; a file that grows between
    the manifest snapshot and the copy can never match its size/sha entry and
    would abort the whole salvage. Wait for two consecutive identical result
    manifests per pod before collecting, and log every failure — salvage runs
    inside failure handling and must never raise or fall silent.
    """

    try:
        pods = resource.pods()
    except Exception as error:
        logger.warning("FPM salvage for %s could not list pods: %s", cell_id, error)
        return
    for pod in pods:
        try:
            previous = None
            for _ in range(6):
                current = resource._remote_result_manifest(pod)
                if current == previous:
                    break
                previous = current
                time.sleep(3)
            else:
                logger.warning(
                    "FPM salvage for %s: results on %s were still changing after the settle window",
                    cell_id,
                    pod,
                )
        except Exception as error:
            logger.warning("FPM salvage for %s could not settle %s: %s", cell_id, pod, error)
    try:
        resource.collect(pods, require_benchmark=False)
    except Exception as error:
        logger.warning("FPM salvage for %s did not capture a complete artifact set: %s", cell_id, error)


# Statuses whose salvaged artifacts may be acknowledged without a rerun. A
# cell that failed, was interrupted, or lost its host process can leave a
# complete, attempt-matched artifact set behind; "cleanup_failed" is excluded
# until verified teardown and delivery reclamation restore a recoverable status.
FPM_RECOVERABLE_STATUSES = frozenset({"failed", "interrupted", "running"})


def _recover_completed_attempt(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    root: Path,
    entry: dict[str, Any],
    *,
    smoke: bool = False,
    generator_overrides: dict | None = None,
    diagnostic_update=None,
    replacing_private_attempt=False,
) -> dict[str, Any] | None:
    """Recover a non-passed checkpoint cell whose salvaged artifacts are complete.

    Recovery flips identity fields of the checkpoint entry; the passed-entry
    refresh loop that follows in ``run_collection`` owns the metadata of every
    passed record. Recovery finalizes diagnostics and writes a missing
    producer receipt for a GLM-5.3-Flash cell folder: the validation then
    compared the artifacts with the producer files of this checkout. A
    receipt that exists has just passed that validation for this plan, cell
    and attempt, and its digests are the ones that the comparison used, so
    recovery keeps it. A receipt that the validation refuses leaves the cell
    unrecovered.
    Entries carrying ``cleanup_error`` are never recovered, whatever their
    status: teardown was not verified. A Slurm resume sweep can clear it
    after verified teardown and private delivery reclamation; Kubernetes
    requires a rerun to re-apply and re-delete the resource. ``running`` entries carry
    the same unverified-teardown hazard implicitly (the status is only
    overwritten after cleanup runs), so recovering one requires a verified
    delete of the abandoned workload first.
    """

    cell_dir = root / "cells" / cell.cell_id
    status = entry.get("status")

    def sanitize() -> bool:
        try:
            sanitize_recovered_diagnostics(cell_dir, generator_overrides or {}, cell=cell, update=diagnostic_update)
        except Exception as error:
            logger.warning(
                "Diagnostic sanitization failed during recovery for %s (%s)", cell.cell_id, type(error).__name__
            )
            return False
        return True

    # Old Kubernetes attempts could copy private diagnostics to the retained
    # tree before a host interruption. Its local copy is never a live mount.
    # Clean it even if the evidence or teardown later refuses recovery. A
    # repeatability sample instead journals edits after validating its evidence.
    # An explicit private retry must retain the failed attempt until either its
    # measurements qualify for CPU-only recovery or its replacement is authorized.
    sanitize_early = (
        status != "passed"
        and not replacing_private_attempt
        and diagnostic_update is None
        and getattr(plan.options, "executor", "kubernetes") == "kubernetes"
    )
    if sanitize_early and not sanitize():
        try:
            discard_diagnostics(cell_dir)
        except OSError as error:
            logger.warning("Cannot discard diagnostics for %s (%s)", cell.cell_id, type(error).__name__)
        return None
    if (
        status not in FPM_RECOVERABLE_STATUSES
        or "cleanup_error" in entry
        or "private_cleanup_error" in entry
        or "private_sweep_cleanup_error" in entry
    ):
        return None
    try:
        if getattr(plan, "_execution_system_spec_json", None) is not None:
            from .runtime_probe import _node_layout, _rendered_node_layout

            if _rendered_node_layout(cell.topology.total_gpus, cell_dir / FPM_MANIFEST_FILENAME) != _node_layout(
                cell.topology.total_gpus, plan.system_spec
            ):
                raise ValueError("legacy recovery node layout differs from selected hardware")
        attempt_id = _required_attempt_id(entry, cell.cell_id)
        _validate_points_receipts(plan, cell, cell_dir / "raw", attempt_id, smoke=smoke)
        _runtime_collection_summary(
            cell,
            cell_dir / "raw",
            expected_plan_sha256=plan.sha256,
            plan=plan,
            expected_attempt_id=attempt_id,
            backend=getattr(plan, "backend", "vllm"),
            is_moe=plan_is_moe(plan),
            points_source=plan_points_source(plan),
        )
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        logger.info(
            "FPM cell %s (status=%s) is not recoverable from local artifacts: %s",
            cell.cell_id,
            status,
            error,
        )
        return None

    private_receipt = (cell_dir / RECEIPT).exists()
    if status == "running" or private_receipt:
        # A persistent "running" status means the attempt's finally block
        # never ran: its Kubernetes teardown is unverified by construction
        # (the checkpoint is only rewritten AFTER cleanup), and once this
        # entry flips to passed the cell is skipped forever, so no later
        # rerun would re-drive the delete. Verify the teardown now or refuse
        # recovery — the un-recovered cell then reruns, and the rerun's
        # unconditional pre-apply cleanup owns the leak.
        manifest = cell_dir / FPM_MANIFEST_FILENAME
        if not manifest.exists():
            logger.info(
                "FPM cell %s (status=running) has no manifest to verify teardown against; not recovering",
                cell.cell_id,
            )
            return None
        try:
            resource = _cell_runner(plan, cell, manifest, cell_dir)
            from .slurm import SlurmCellRunner

            if isinstance(resource, SlurmCellRunner):
                resource._diagnostic_update = diagnostic_update
                try:
                    resource._private_values = private_values(generator_overrides or {}, verify=True)
                except ValueError:
                    # Keep structured failure metadata when the original private
                    # inputs needed to redact command output are unavailable.
                    resource._private_values = None
            if private_receipt and not isinstance(resource, SlurmCellRunner):
                raise ValueError("private Slurm receipt requires verified Slurm teardown")
            resource.cleanup()
            if private_receipt:
                reclaim_delivery(cell_dir, update=diagnostic_update)
        except Exception as error:
            logger.warning(
                "FPM cell %s recovery refused: teardown of the abandoned workload failed: %s",
                cell.cell_id,
                error,
            )
            return None

    if not sanitize_early and not sanitize():
        return None
    receipt = cell_dir / PRODUCER_RECEIPT_FILENAME
    try:
        if not receipt.exists() and not receipt.is_symlink():
            write_producer_receipt(
                cell,
                cell_dir,
                plan_sha256=plan.sha256,
                attempt_id=attempt_id,
                **({"update": diagnostic_update} if diagnostic_update is not None else {}),
            )
    except OSError as error:
        logger.info(
            "FPM cell %s (status=%s) is not recoverable from local artifacts: %s",
            cell.cell_id,
            status,
            error,
        )
        return None

    recovered = dict(entry)
    recovered.pop("diagnostic_error", None)
    recovered.pop("diagnostic_cleanup_error", None)
    original_error = {key: recovered.pop(key) for key in ("error_type", "error") if key in recovered}
    recovered.update(
        {
            "status": "passed",
            "artifact_dir": str(cell_dir),
            "artifact_recovery": {
                "recovered_at": _utc_now(),
                "validation": "native_collection_plan_and_attempt_identity",
                "original_status": status,
                **original_error,
            },
        }
    )
    return recovered


@contextmanager
def _sigterm_as_interrupt():
    """Route SIGTERM through the same salvage -> interrupted-checkpoint ->
    verified-cleanup path as Ctrl-C. Detached campaigns are stopped with plain
    ``kill``; the default handler would skip every finally block and leave a
    live workload behind a checkpoint stuck at status=running. No-op off the
    main thread, where signal handlers cannot be installed (e.g. tests driving
    the runner from a worker thread)."""

    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle(signum: int, frame: object) -> None:
        # Raise only — no work in signal context. Acquiring the (non-reentrant)
        # command-registry lock here could deadlock against the main thread's
        # own critical section. Child termination is owned by the exception
        # paths: _run_command kills its child on any abandonment, and
        # execute() terminates all registered children before joining workers.
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, _handle)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _run_manifest_attempt(cell: FPMCell, entry: dict[str, Any]) -> dict[str, Any]:
    """Project one current-invocation checkpoint record into timing evidence."""

    return {
        "cell_id": cell.cell_id,
        "attempt_id": entry.get("attempt_id"),
        "started_at": entry.get("started_at"),
        "completed_at": entry.get("completed_at"),
        "status": entry.get("status"),
        "topology": cell.topology.to_dict(),
        "workload_kind": cell.workload_kind,
        "cell_total_s": float(entry.get("duration_seconds") or 0.0),
        "collector_phase_seconds": entry.get("collector_phase_seconds") or {},
        "engine_timing": {
            "benchmark_elapsed_seconds": entry.get("benchmark_elapsed_seconds"),
            "measured_iteration_seconds": entry.get("measured_iteration_seconds"),
        },
        "engine_phase_seconds": {
            "engine_launch_s": None,
            "kvwarm_warmup_s": None,
            "seeding_s": None,
            "inference_s": entry.get("measured_iteration_seconds"),
            "note": "pending dynamo-fpm phase instrumentation; interface per R16 §3",
        },
    }


def run_collection(
    plan: FPMCollectionPlan,
    *,
    generator_overrides: dict[str, Any],
    checkpoint_dir: str,
    artifact_root: str,
    resume: bool,
    retry_failed: bool,
    smoke: bool = False,
    cell_limit: int | None = None,
    database_root: str | None = None,
    publish_partial: bool = False,
    publish_database: bool = True,
    diagnostic_publication_root: Path | None = None,
) -> list[dict[str, object]]:
    """Render and run every cell, always tearing down owned resources."""

    with _sigterm_as_interrupt():
        return _run_collection_impl(
            plan,
            generator_overrides=generator_overrides,
            checkpoint_dir=checkpoint_dir,
            artifact_root=artifact_root,
            resume=resume,
            retry_failed=retry_failed,
            smoke=smoke,
            cell_limit=cell_limit,
            database_root=database_root,
            publish_partial=publish_partial,
            publish_database=publish_database,
            diagnostic_publication_root=diagnostic_publication_root,
        )


def _target_cells(plan: FPMCollectionPlan, *, smoke: bool, cell_limit: int | None) -> tuple[FPMCell, ...]:
    """Select the same execution and retained-placement scope at every entry point."""
    if cell_limit:
        return plan.cells[:cell_limit]
    if smoke:
        first_cells: dict[str, FPMCell] = {}
        for cell in plan.cells:
            first_cells.setdefault(cell.workload_kind, cell)
        return tuple(first_cells.values())
    return plan.cells


def _run_collection_impl(
    plan: FPMCollectionPlan,
    *,
    generator_overrides: dict[str, Any],
    checkpoint_dir: str,
    artifact_root: str,
    resume: bool,
    retry_failed: bool,
    smoke: bool = False,
    cell_limit: int | None = None,
    database_root: str | None = None,
    publish_partial: bool = False,
    publish_database: bool = True,
    diagnostic_publication_root: Path | None = None,
) -> list[dict[str, object]]:
    from .execution_evidence import _deployment_hashes

    if (expected := getattr(plan, "generator_config_sha256", None)) is not None and expected not in _deployment_hashes(
        generator_overrides
    ):
        raise ValueError("execution deployment inputs differ from the frozen collection plan")
    _require_k31_execution_inputs(plan)
    # A user list has no smoke subset. A generated list has one, under the same plan hash.
    if (
        smoke
        and _frozen_points(plan) is not None
        and getattr(plan.options, "benchmark_points_origin", None) != GLM_POINTS_ORIGIN
    ):
        raise ValueError("--fpm-benchmark-points-file cannot be combined with --smoke")
    run_started_at = _utc_now()
    publication_root = diagnostic_publication_root or Path(artifact_root).expanduser().resolve()
    root = Path(artifact_root).expanduser().resolve() / plan.sha256[:16]
    if smoke:
        root /= "smoke"
    checkpoint_name = "fpm_forward_smoke.json" if smoke else "fpm_forward.json"
    checkpoint_path = Path(checkpoint_dir).expanduser().resolve() / checkpoint_name
    if resume:
        plan = resume_legacy_profile_plan(
            plan,
            checkpoint_path,
            artifact_root,
            smoke=smoke,
            generator_overrides=generator_overrides,
            publish_database=publish_database,
            publish_partial=publish_partial,
            placement_cell_ids={cell.cell_id for cell in _target_cells(plan, smoke=smoke, cell_limit=cell_limit)},
            # Report the missing file only at execution, where the checkpoint mismatch is raised.
            warn_missing_archive=True,
        )
        root = Path(artifact_root).expanduser().resolve() / plan.sha256[:16]
        if smoke:
            root /= "smoke"
    checkpoint = _load_checkpoint(checkpoint_path, plan, resume)
    root.mkdir(parents=True, exist_ok=True)
    _atomic_json(root / "collection-plan.json", plan.to_dict())
    archived_overrides = archive_generator_overrides(generator_overrides)
    sensitive_values = private_values(generator_overrides)
    _atomic_json(root / "generator-overrides.json", archived_overrides)
    private_delivery = any("value_from_env" in item for item in archived_overrides["K8sConfig"]["extra_env"])
    instrumentation = getattr(plan, "runtime_instrumentation", None)
    observation_attempt_id = None
    if instrumentation is not None:
        from .runtime_probe import prepare_collection_observations

        observation_attempt_id = checkpoint.setdefault("runtime_observation_attempt_id", uuid.uuid4().hex)
        instrumentation = prepare_collection_observations(plan, root, observation_attempt_id)
        _atomic_json(checkpoint_path, checkpoint)
    errors: list[dict[str, object]] = []
    run_attempts: list[dict[str, Any]] = []
    observation_archive_failed: set[str] = set()

    def archive_observations(cell, record) -> bool:
        if instrumentation is None or formal_database_terminal:
            # Publication already validated this attempt. Retention can reclaim
            # any part of its raw tree independently of the committed database.
            return True
        from .runtime_probe import record_collection_observations

        try:
            from .database import _is_k31, _validate_backend_markers, require_k31_worker_evidence, require_kda_real_kv

            sanitize_recovered_diagnostics(root / "cells" / cell.cell_id, generator_overrides, cell=cell)
            validate_worker = record["status"] == "passed" and _is_k31(plan)
            rejected = False
            if validate_worker:
                try:
                    _validate_backend_markers(cell, root / "cells" / cell.cell_id)
                except (OSError, KeyError, TypeError, ValueError) as error:
                    record.update(status="failed", error_type=type(error).__name__, error=str(error))
                    rejected = True
            observation_index = record_collection_observations(
                plan,
                root,
                observation_attempt_id,
                cell,
                record["attempt_id"],
                root / "cells" / cell.cell_id,
                "validating" if validate_worker and not rejected else record["status"],
            )
            checkpoint["runtime_observations"] = str(observation_index)
            record.pop("observation_error", None)
            if rejected:
                return False
            if validate_worker:
                try:
                    raw_root = root / "cells" / cell.cell_id / "raw"
                    collection = validate_native_collection(
                        cell, raw_root, expected_plan_sha256=plan.sha256, expected_attempt_id=record["attempt_id"]
                    )
                    require_kda_real_kv(plan, cell, collection)
                    require_k31_worker_evidence(plan, cell, raw_root, collection, allow_staged=True)
                except (OSError, KeyError, TypeError, ValueError) as error:
                    record.update(status="failed", error_type=type(error).__name__, error=str(error))
                    record_collection_observations(
                        plan, root, observation_attempt_id, cell, record["attempt_id"], raw_root.parent, "failed"
                    )
                    logger.warning("Rejecting archived K3.1 worker evidence for %s: %s", cell.cell_id, error)
                    return False
                record_collection_observations(
                    plan, root, observation_attempt_id, cell, record["attempt_id"], raw_root.parent, "passed"
                )
        except Exception as error:
            record["status"] = "failed"
            record["observation_error"] = str(error)
            observation_archive_failed.add(cell.cell_id)
            errors.append(
                {
                    "module": "fpm_forward",
                    "cell_id": cell.cell_id,
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "classification": "runtime_observation_archive_failed",
                }
            )
            return False
        return True

    runtime_exec = Path(__file__).resolve().parent / "runtime" / "fpm_exec.sh"
    runtime_preflight = Path(__file__).resolve().parent / "runtime" / "preflight.py"
    # An SGLang cell runs under the same gate, which then starts sglbench_preflight.py and no etcd. preflight.py
    # checks a Dynamo vLLM image and is not staged for it.
    sglang_plan = getattr(plan, "backend", "vllm") == "sglang"
    sglang_runtime = sorted(runtime_exec.parent.glob(_SGLANG_RUNTIME_GLOB)) if sglang_plan else []
    adapter = _ADAPTER_DIRS.get(getattr(getattr(plan, "capability", None), "architecture", None))
    target_cells = _target_cells(plan, smoke=smoke, cell_limit=cell_limit)

    def all_target_cells_passed() -> bool:
        return all(checkpoint["cells"].get(cell.cell_id, {}).get("status") == "passed" for cell in target_cells)

    if getattr(plan.options, "executor", "kubernetes") == "slurm":
        for cell in target_cells:
            cell_dir = root / "cells" / cell.cell_id
            entry = checkpoint["cells"].get(cell.cell_id, {})
            if (
                not (cell_dir / RECEIPT).exists()
                and not {"cleanup_error", "private_cleanup_error", "private_sweep_cleanup_error"} & entry.keys()
            ):
                continue
            try:
                _sweep_slurm_delivery(plan, cell, cell_dir, generator_overrides, publication_root)
                if {"cleanup_error", "private_cleanup_error", "private_sweep_cleanup_error"} & entry.keys():
                    entry.pop("cleanup_error", None)
                    entry.pop("private_cleanup_error", None)
                    entry.pop("private_sweep_cleanup_error", None)
                    previous_status = entry.pop("private_sweep_previous_status", "failed")
                    if entry.get("status") == "cleanup_failed":
                        if previous_status == "cleanup_failed" or "diagnostic_error" in entry:
                            previous_status = "failed"
                        entry["status"] = previous_status
                    _atomic_json(checkpoint_path, checkpoint)
            except Exception as error:
                previous = checkpoint["cells"].get(cell.cell_id, {})
                checkpoint["cells"][cell.cell_id] = {
                    **previous,
                    "private_sweep_previous_status": previous.get(
                        "private_sweep_previous_status", previous.get("status", "failed")
                    ),
                    "status": "cleanup_failed",
                    "private_sweep_cleanup_error": redact(str(error), sensitive_values),
                    "artifact_dir": str(cell_dir),
                }
                errors.append(
                    {
                        "module": "fpm_forward",
                        "cell_id": cell.cell_id,
                        "error_type": type(error).__name__,
                        "error_message": redact(str(error), sensitive_values),
                        "classification": "resource_cleanup_failed",
                    }
                )
                observation_archive_failed.add(cell.cell_id)
                _atomic_json(checkpoint_path, checkpoint)

    formal_database_terminal = (
        publish_database and resume and not smoke and _validated_terminal_database(plan, checkpoint)
    )

    checkpoint_changed = False
    # Recovery starts no workload, so it runs on every resume: it acknowledges
    # only strictly validated, attempt-matched artifacts that already exist on
    # disk. For an entry with status running it first stops the
    # abandoned workload on the cluster and waits until it is gone; a failed
    # teardown leaves the cell unrecovered. For a recovered GLM-5.3-Flash cell
    # whose folder holds no producer receipt it writes one; a cell of another
    # model gets none. When the plan holds runtime instrumentation, it archives
    # the observations of each recovered cell (a copy of the cell folder and
    # the index runtime-observations.json). After the loop it writes the
    # checkpoint if it recovered a cell. Only a rerun schedules cluster work.
    # A plain resume reruns a cell that has no entry, or that is interrupted
    # or running and was not recovered; --resume-retry-failed also reruns a
    # cell that is failed and was not recovered, or whose cleanup failed. A
    # cell whose observation archive fails becomes failed and is not rerun in
    # the same resume.
    if resume:
        for cell in target_cells:
            entry = checkpoint["cells"].get(cell.cell_id)
            if not isinstance(entry, dict):
                continue
            recovered = _recover_completed_attempt(
                plan,
                cell,
                root,
                entry,
                smoke=smoke,
                generator_overrides=generator_overrides,
                replacing_private_attempt=private_delivery
                and retry_failed
                and entry.get("status") in {"failed", "cleanup_failed"},
            )
            if recovered is None:
                continue
            archived = archive_observations(cell, recovered)
            checkpoint["cells"][cell.cell_id] = recovered
            checkpoint_changed = True
            if not archived:
                continue
            logger.info(
                "Recovered completed FPM cell %s from strictly validated artifacts for attempt %s",
                cell.cell_id,
                recovered["attempt_id"],
            )
        if checkpoint_changed:
            _atomic_json(checkpoint_path, checkpoint)
            checkpoint_changed = False

    for cell in target_cells:
        entry = checkpoint["cells"].get(cell.cell_id)
        if not isinstance(entry, dict) or entry.get("status") != "passed":
            continue
        if instrumentation is not None:
            # Native recovery and older checkpoints can precede observation
            # archival. Repair the index before this passed cell is skipped.
            checkpoint_changed = True
            if not archive_observations(cell, entry):
                continue
        # A validated terminal database no longer depends on retained raw
        # receipts. Unpublished cells still need them before publication.
        if not formal_database_terminal and _frozen_points(plan) is not None:
            _validate_points_receipts(
                plan,
                cell,
                root / "cells" / cell.cell_id / "raw",
                _required_attempt_id(entry, cell.cell_id),
                smoke=smoke,
            )
        # This refresh only polishes checkpoint metadata for cells whose
        # results were already validated. An unavailable raw file can be due
        # to disk reclamation. A retained measurement that contradicts its
        # samples needs a new attempt if the cell still awaits publication.
        try:
            metadata = {
                "total_gpus": cell.topology.total_gpus,
                "point_source": "dynamo_native_self_benchmark",
                "global_warmup_iterations": plan.options.warmup_iterations,
                **_configured_sampling_metadata(plan, cell, smoke=smoke, bundle=instrumentation),
                **_runtime_timing_summary(root / "cells" / cell.cell_id / "raw"),
            }
            metadata.update(
                _runtime_collection_summary(
                    cell,
                    root / "cells" / cell.cell_id / "raw",
                    expected_plan_sha256=plan.sha256,
                    plan=plan,
                    expected_attempt_id=_required_attempt_id(entry, cell.cell_id),
                    backend=getattr(plan, "backend", "vllm"),
                    is_moe=plan_is_moe(plan),
                    points_source=plan_points_source(plan),
                )
            )
        except (OSError, TypeError, ValueError) as error:
            from .database import KdaSeedError, is_kda_decode

            if not formal_database_terminal and (
                isinstance(error, (KdaSeedError, _InvalidGlmMeasurement))
                or (isinstance(error, KvWarmProtocolError) and is_kda_decode(plan, cell))
            ):
                entry.update(status="failed", error_type=type(error).__name__, error=str(error))
                checkpoint_changed = True
            logger.warning(
                "Skipping metadata refresh for passed FPM cell %s: %s",
                cell.cell_id,
                error,
            )
            continue
        for key, value in metadata.items():
            if entry.get(key) != value:
                entry[key] = value
                checkpoint_changed = True
    # Older checkpoints can already contain a passed smoke summary for a failed cell.
    if smoke and "smoke" in checkpoint and not all_target_cells_passed():
        del checkpoint["smoke"]
        checkpoint_changed = True
    if checkpoint_changed:
        _atomic_json(checkpoint_path, checkpoint)

    for cell in target_cells:
        previous = checkpoint["cells"].get(cell.cell_id, {})
        if cell.cell_id in observation_archive_failed:
            continue
        if resume and previous.get("status") == "passed":
            continue
        if resume and previous.get("status") in {"failed", "cleanup_failed"} and not retry_failed:
            continue

        if getattr(plan.options, "executor", "kubernetes") == "slurm" and plan.options.slurm_cpus_per_task is None:
            # Do not discard retained raw/log evidence on an old campaign in
            # an attempt to launch with unrecorded CPU defaults.
            raise ValueError(
                "saved Slurm campaign has no frozen CPU policy; preserve its artifacts for CPU-only recovery "
                "and use a fresh campaign and smoke for new workers"
            )

        # Only a new launch needs credentials. Verify them before replacing
        # the previous attempt, then deliver these verified values at render time.
        if private_delivery:
            sensitive_values = private_values(generator_overrides, verify=True)
        cell_dir = root / "cells" / cell.cell_id
        if getattr(plan.options, "executor", "kubernetes") == "slurm":
            abandoned_manifest = cell_dir / FPM_MANIFEST_FILENAME
            if abandoned_manifest.exists():
                # Shared result mounts stay writable until the old step exits.
                # Verify teardown before replacing any part of that directory.
                try:
                    _cell_runner(plan, cell, abandoned_manifest, cell_dir).cleanup()
                except Exception as error:
                    checkpoint["cells"][cell.cell_id] = {
                        **previous,
                        "status": "cleanup_failed",
                        "cleanup_error": redact(str(error), sensitive_values),
                        "artifact_dir": str(cell_dir),
                    }
                    errors.append(
                        {
                            "module": "fpm_forward",
                            "cell_id": cell.cell_id,
                            "error_type": type(error).__name__,
                            "error_message": str(error),
                            "classification": "resource_cleanup_failed",
                        }
                    )
                    _atomic_json(checkpoint_path, checkpoint)
                    continue
        if cell_dir.exists() and not resume:
            shutil.rmtree(cell_dir)
        cell_dir.mkdir(parents=True, exist_ok=True)
        # Preserve abruptly interrupted attempts before replacing raw files.
        if instrumentation is not None and previous.get("attempt_id") and not archive_observations(cell, previous):
            _atomic_json(checkpoint_path, checkpoint)
            continue
        if instrumentation is not None:
            from .runtime_probe import CONTEXT_FILENAME

            (cell_dir / CONTEXT_FILENAME).unlink(missing_ok=True)
        # A producer receipt vouches only for the attempt that wrote it. Invalidate it
        # before discarding that attempt's evidence, including when unlink fails.
        receipt = cell_dir / PRODUCER_RECEIPT_FILENAME
        try:
            receipt.unlink(missing_ok=True)
        except OSError as error:
            raise OSError(f"Cannot remove {receipt}. Please move the stale receipt aside before retrying") from error
        for stale_dir in (cell_dir / "raw", cell_dir / "logs"):
            if stale_dir.exists():
                shutil.rmtree(stale_dir)
        _atomic_json(cell_dir / "cell.json", cell.to_dict())
        cell_started = time.monotonic()
        # Collector-side phase segmentation for the run manifest (R16 §3):
        # external segments only - engine-internal phases (kvwarm, seeding)
        # come from the engine's own artifact fields once dynamo-fpm phase
        # instrumentation lands. Plain monotonic marks; nothing is written
        # on the measurement path.
        phase_marks: dict[str, float] = {}
        started_at = _utc_now()
        attempt_id = uuid.uuid4().hex
        base_record = {
            "status": "running",
            "started_at": started_at,
            "attempt_id": attempt_id,
            "total_gpus": cell.topology.total_gpus,
            "point_source": "dynamo_native_self_benchmark",
            "global_warmup_iterations": plan.options.warmup_iterations,
        }
        checkpoint["cells"][cell.cell_id] = base_record
        _atomic_json(checkpoint_path, checkpoint)
        resource = None
        delivery_directory = None
        slurm_results = None
        slurm_results_published = False
        try:
            base_record.update(_configured_sampling_metadata(plan, cell, smoke=smoke, bundle=instrumentation))
            _atomic_json(checkpoint_path, checkpoint)
            # Public evidence and private delivery belong to one allocation.
            # Profile-free plans resolve afresh per attempt without changing their hash.
            system_spec = getattr(plan, "system_spec", None)
            if system_spec is None and getattr(plan, "fpm_profile", None) is None:
                system_spec = _profile_free_system_spec(plan.system)
            worker_dir = cell_dir
            if private_delivery:
                _render_cell(
                    plan,
                    cell,
                    cell_dir,
                    generator_overrides,
                    smoke=smoke,
                    resolve_environment=False,
                    system_spec=system_spec,
                )
                # Retain only digest references. Pyxis staging must share the
                # campaign filesystem, while the directory remains private.
                delivery_directory = new_delivery_directory(
                    Path(artifact_root), cell_dir, getattr(plan.options, "executor", "kubernetes")
                )
                worker_dir = Path(delivery_directory.name)
            worker_environment = {}
            with bind_generator_environment(generator_overrides, sensitive_values):
                _render_cell(
                    plan,
                    cell,
                    worker_dir,
                    generator_overrides,
                    smoke=smoke,
                    system_spec=system_spec,
                    **({"worker_environment": worker_environment} if private_delivery else {}),
                )
            manifest = worker_dir / FPM_MANIFEST_FILENAME
            run_script = worker_dir / FPM_RUN_SCRIPT_FILENAME
            env_script = worker_dir / FPM_ENV_FILENAME
            runtime_env = worker_dir / RUNTIME_ENV_FILENAME
            if not manifest.exists() or not run_script.exists() or not env_script.exists() or not runtime_env.exists():
                raise RuntimeError(
                    f"Generator FPM target did not emit {FPM_MANIFEST_FILENAME}, "
                    f"{FPM_ENV_FILENAME}, {FPM_RUN_SCRIPT_FILENAME}, and {RUNTIME_ENV_FILENAME}"
                )
            execute_options = {}
            if sglang_plan:
                from .sglang_fpm_builder import gate_wait_seconds

                # The host starts its clock before preflight. Give the gate its rendered budget plus
                # time for preflight and teardown, including when the caller sets a longer benchmark timeout.
                execute_options["timeout_seconds"] = max(4 * 3600, gate_wait_seconds(env_script.read_text()) + 3600)
            resource = _cell_runner(plan, cell, manifest, cell_dir)
            resource._private_values = sensitive_values
            resource._worker_environment = worker_environment
            resource._diagnostic_cell = cell
            resource._campaign_root = Path(artifact_root)
            if private_delivery and getattr(plan.options, "executor", "kubernetes") == "slurm":
                resource.runtime_dir = worker_dir / "slurm-runtime"
                slurm_results = worker_dir
                resource.output_dir = worker_dir / "diagnostics"
                resource.output_dir.mkdir()
            # A prior invocation may have left the same-named workload alive
            # (cleanup timeout, killed collector host) even when THIS
            # checkpoint has no record of the cell: workload names derive
            # deterministically from the cell_id, so a fresh checkpoint dir
            # proves nothing about the cluster. apply() would adopt such pods
            # and let the stale engine write into this attempt's freshly wiped
            # /results, so always drive a verified ignore-not-found delete
            # before applying.
            phase_marks["render_s"] = round(time.monotonic() - cell_started, 3)
            resource.cleanup()
            resource.apply()
            mark = time.monotonic()
            pods = resource.wait_ready(_expected_nodes(manifest))
            phase_marks["schedule_s"] = round(time.monotonic() - mark, 3)
            mark = time.monotonic()
            instrumentation_files = []
            if instrumentation is not None:
                from .runtime_probe import launch_context, stage_runtime_instrumentation

                context = launch_context(
                    plan,
                    cell,
                    configuration=plan.runtime_configuration,
                    attempt_id=observation_attempt_id,
                    resource_manifest=manifest,
                )
                context["collector_attempt_id"] = attempt_id
                context["cell_id"] = cell.cell_id
                instrumentation_files = stage_runtime_instrumentation(instrumentation, cell_dir, context)
                if private_delivery:
                    instrumentation_files = stage_runtime_instrumentation(instrumentation, worker_dir, context)
            resource.stage(
                pods,
                [
                    run_script,
                    env_script,
                    runtime_env,
                    runtime_exec,
                    *([] if sglang_plan else [runtime_preflight]),
                    *[
                        runtime_exec.parent / filename
                        for filename in _MEMORY_OBSERVER_FILES
                        if (
                            instrumentation is None
                            and (_observe_runtime_memory(plan, cell) or _observe_runtime_execution(plan, cell))
                        )
                        or (
                            getattr(plan.options, "executor", "kubernetes") == "slurm"
                            and filename == "fpm_memory_observer.py"
                        )
                    ],
                    *instrumentation_files,
                    *_stage_points_file(plan, cell_dir, cell=cell, smoke=smoke),
                    # Only V4.1 reads the shared input text.
                    *([runtime_preflight.parent / "fpm_text.txt"] if adapter == "dsv41" else []),
                    # A GLM-5.3-Flash probe runs without the producer, so only a collection stages its adapter files.
                    *(
                        sorted(p for p in (runtime_preflight.parent / adapter).iterdir() if p.is_file())
                        if adapter == "dsv41" or _glm_collection(plan)
                        else []
                    ),
                    *sglang_runtime,
                ],
            )
            profile_version = (
                {"expected_backend_version": plan.capability.aic_database_version}
                if getattr(plan, "fpm_profile", None) is not None
                else {}
            )
            if getattr(plan, "backend_version", None) is not None:
                profile_version["expected_backend_version"] = plan.backend_version
            if getattr(plan, "runtime_backend_version", None) is not None:
                profile_version["runtime_backend_version"] = plan.runtime_backend_version
            resource.prepare_attempt(
                pods,
                cell_id=cell.cell_id,
                plan_sha256=plan.sha256,
                attempt_id=attempt_id,
                **profile_version,
                # The pod records vLLM unless told otherwise, so only an SGLang plan passes the keyword.
                **({"backend": "sglang"} if sglang_plan else {}),
            )
            _record_points_receipts(resource, pods, plan, cell, attempt_id, phase="before", smoke=smoke)
            phase_marks["stage_s"] = round(time.monotonic() - mark, 3)
            mark = time.monotonic()
            resource.execute(pods, **execute_options)
            _record_points_receipts(resource, pods, plan, cell, attempt_id, phase="after", smoke=smoke)
            phase_marks["execute_wall_s"] = round(time.monotonic() - mark, 3)
            mark = time.monotonic()
            resource.collect(pods)
            if slurm_results is not None:
                _publish_slurm_results(slurm_results, cell_dir, cell, generator_overrides, publication_root)
                slurm_results_published = True
            redact_diagnostics(cell_dir, sensitive_values, cell=cell)
            phase_marks["collect_s"] = round(time.monotonic() - mark, 3)
            _validate_points_receipts(plan, cell, cell_dir / "raw", attempt_id, smoke=smoke)
            runtime_collection = _runtime_collection_summary(
                cell,
                cell_dir / "raw",
                plan=plan,
                expected_plan_sha256=plan.sha256,
                expected_attempt_id=attempt_id,
                backend=getattr(plan, "backend", "vllm"),
                is_moe=plan_is_moe(plan),
                points_source=plan_points_source(plan),
            )
            write_producer_receipt(cell, cell_dir, plan_sha256=plan.sha256, attempt_id=attempt_id)
            checkpoint["cells"][cell.cell_id] = {
                **base_record,
                "status": "passed",
                "artifact_dir": str(cell_dir),
                "pods": pods,
                **runtime_collection,
                **_runtime_timing_summary(cell_dir / "raw"),
                "collector_phase_seconds": dict(phase_marks),
            }
        except KeyboardInterrupt:
            if resource is not None:
                _salvage_artifacts(resource, cell.cell_id)
            checkpoint["cells"][cell.cell_id] = {
                **base_record,
                "status": "interrupted",
                "artifact_dir": str(cell_dir),
            }
            raise
        except Exception as error:
            if resource is not None:
                _salvage_artifacts(resource, cell.cell_id)
            checkpoint["cells"][cell.cell_id] = {
                **base_record,
                "status": "failed",
                "artifact_dir": str(cell_dir),
                "error_type": type(error).__name__,
                "error": redact(str(error), sensitive_values),
            }
            errors.append(
                {
                    "module": "fpm_forward",
                    "cell_id": cell.cell_id,
                    "error_type": type(error).__name__,
                    "error_message": redact(str(error), sensitive_values),
                    "classification": "campaign_cell_failed",
                }
            )
        finally:
            teardown_ok = resource is None
            if resource is not None:
                try:
                    resource.cleanup()
                    teardown_ok = True
                except Exception as cleanup_error:
                    record = checkpoint["cells"][cell.cell_id]
                    if record.get("status") == "passed":
                        record["status"] = "cleanup_failed"
                    checkpoint["cells"][cell.cell_id]["cleanup_error"] = redact(str(cleanup_error), sensitive_values)
                    errors.append(
                        {
                            "module": "fpm_forward",
                            "cell_id": cell.cell_id,
                            "error_type": type(cleanup_error).__name__,
                            "error_message": redact(str(cleanup_error), sensitive_values),
                            "classification": "resource_cleanup_failed",
                        }
                    )
            publication_error = None
            if slurm_results is not None and not slurm_results_published:
                try:
                    _publish_slurm_results(slurm_results, cell_dir, cell, generator_overrides, publication_root)
                except Exception as error:
                    # Keep the private mount and its receipt for plain resume.
                    publication_error = error
            if delivery_directory is not None and teardown_ok and publication_error is None:
                try:
                    delivery_directory.cleanup()
                except Exception as cleanup_error:
                    record = checkpoint["cells"][cell.cell_id]
                    if record.get("status") == "passed":
                        record["status"] = "cleanup_failed"
                    record["private_cleanup_error"] = redact(str(cleanup_error), sensitive_values)
                    errors.append(
                        {
                            "module": "fpm_forward",
                            "cell_id": cell.cell_id,
                            "error_type": type(cleanup_error).__name__,
                            "error_message": redact(str(cleanup_error), sensitive_values),
                            "classification": "private_cleanup_failed",
                        }
                    )
            diagnostics_ok = True
            try:
                if publication_error is not None:
                    raise publication_error
                redact_diagnostics(cell_dir, sensitive_values, cell=cell)
            except Exception as error:
                diagnostics_ok = False
                record = checkpoint["cells"][cell.cell_id]
                try:
                    discard_diagnostics(cell_dir)
                except OSError as cleanup_error:
                    record["diagnostic_cleanup_error"] = redact(str(cleanup_error), sensitive_values)
                if record.get("status") == "passed":
                    record["status"] = "failed"
                record["diagnostic_error"] = redact(str(error), sensitive_values)
                observation_archive_failed.add(cell.cell_id)
                errors.append(
                    {
                        "module": "fpm_forward",
                        "cell_id": cell.cell_id,
                        "error_type": type(error).__name__,
                        "error_message": record["diagnostic_error"],
                        "classification": "diagnostic_sanitization_failed",
                    }
                )
            record = checkpoint["cells"][cell.cell_id]
            record["collector_phase_seconds"] = dict(phase_marks)
            record["completed_at"] = _utc_now()
            record["duration_seconds"] = round(time.monotonic() - cell_started, 3)
            if instrumentation is not None and diagnostics_ok:
                archive_observations(cell, record)
            run_attempts.append(_run_manifest_attempt(cell, record))
            _atomic_json(checkpoint_path, checkpoint)
    # R16 §3 run manifest: the machine-readable timing map for the speed-up
    # campaign. Collector-observable segments land now; engine-internal
    # phases (kvwarm/seeding splits) are declared interface fields sourced
    # from the engine artifact once dynamo-fpm phase instrumentation exists.
    manifest_cells = {attempt["cell_id"]: attempt for attempt in run_attempts}
    run_total = sum(float(attempt["cell_total_s"]) for attempt in run_attempts)
    _atomic_json(
        root / "run-manifest.json",
        {
            "schema_name": "aic_fpm_run_manifest",
            "schema_version": 2,
            "plan_sha256": plan.sha256,
            "smoke": smoke,
            "run_started_at": run_started_at,
            "run_completed_at": _utc_now(),
            "run_total_s": round(run_total, 3),
            "attempts": run_attempts,
            "cells": manifest_cells,
        },
    )
    if formal_database_terminal:
        return errors
    all_passed = all_target_cells_passed()
    if not publish_database:
        if not all_passed and not errors:
            errors.append(
                {
                    "module": "fpm_forward",
                    "error_type": "IncompleteCampaign",
                    "error_message": "validation collection has incomplete cells",
                    "classification": "campaign_incomplete",
                }
            )
        return errors
    # Formal publication eligibility must agree with completion: a deliberate
    # partial run (cell_limit below the frozen plan) can pass every targeted
    # cell yet cannot publish, and deserves the honest campaign_incomplete
    # classification rather than a formal_database_failed error.
    covers_full_plan = len(target_cells) == len(plan.cells)
    if smoke and not errors and all_passed:
        checkpoint["smoke"] = {
            "status": "passed",
            "cell_count": len(target_cells),
            "sampling_profile": "dynamo_native_minimal_axes",
            "formal_database_written": False,
        }
        _atomic_json(checkpoint_path, checkpoint)
    elif (not errors and all_passed and covers_full_plan) or (
        # Smoke rows must never reach the formal database, no matter which
        # publication escape hatches are set.
        not smoke
        and publish_partial
        and any(
            isinstance(checkpoint["cells"].get(cell.cell_id), dict)
            and checkpoint["cells"][cell.cell_id].get("status") == "passed"
            for cell in plan.cells
        )
    ):
        from .database import aggregate_cell, validate_formal_database_commit, write_formal_database

        # Explicit partial publication: rows from passed cells only; the
        # missing cells are recorded so coverage is auditable, never implied.
        publishable_cells = [
            cell
            for cell in plan.cells
            if isinstance(checkpoint["cells"].get(cell.cell_id), dict)
            and checkpoint["cells"][cell.cell_id].get("status") == "passed"
        ]
        missing_cells = [cell.cell_id for cell in plan.cells if cell not in publishable_cells]
        partial = bool(missing_cells)
        try:
            if partial and not publish_partial:
                raise ValueError("internal: partial publication reached without --fpm-publish-partial")
            if getattr(plan, "_execution_system_spec_json", None) is not None:
                # Entry-point validation may have accepted a terminal database
                # that failed the runner's second read. Its legacy hash never
                # bound placement: check every reused cell before rebuilding.
                for cell in publishable_cells:
                    _validate_legacy_cell_placement(
                        cell, root / "cells" / cell.cell_id / FPM_MANIFEST_FILENAME, plan.system_spec
                    )
            formal_rows = []
            for cell in publishable_cells:
                entry = checkpoint["cells"].get(cell.cell_id)
                formal_rows.extend(
                    aggregate_cell(
                        plan,
                        cell,
                        root / "cells" / cell.cell_id,
                        expected_attempt_id=_required_attempt_id(entry, cell.cell_id),
                    )
                )
            systems_root = Path(database_root).expanduser().resolve() if database_root else None
            parquet_path, metadata_path, first_wins_skipped = write_formal_database(
                plan, formal_rows, systems_root=systems_root
            )
            committed = validate_formal_database_commit(
                parquet_path,
                metadata_path,
                plan,
                reused_cell_ids=first_wins_skipped,
                required_cells=tuple(publishable_cells),
            )
            checkpoint["database"] = {
                "status": "passed",
                "parquet": str(parquet_path),
                "metadata": str(metadata_path),
                "row_count": len(formal_rows),
                "published_cells": len(publishable_cells) - len(first_wins_skipped),
                "plan_cells": len(plan.cells),
                "missing_cells": missing_cells,
                "skipped_first_publisher_wins": list(first_wins_skipped),
                "cell_rows": committed["cell_rows"],
            }
            if partial:
                logger.warning(
                    "fpm_forward: PARTIAL publication (--fpm-publish-partial): %d/%d cells published, missing: %s",
                    len(publishable_cells),
                    len(plan.cells),
                    ", ".join(missing_cells),
                )
                # Publication succeeded, but the run must still exit nonzero:
                # a resumed run skips previously-failed cells without re-adding
                # their execution errors, and a clean exit would hide them.
                errors.append(
                    {
                        "module": "fpm_forward",
                        "error_type": "IncompleteCampaign",
                        "error_message": (
                            "partial publication: "
                            f"{len(missing_cells)} of {len(plan.cells)} plan cells are not in the "
                            f"formal database: {', '.join(missing_cells)}"
                        ),
                        "classification": "campaign_incomplete",
                    }
                )
        except Exception as error:
            checkpoint["database"] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
            errors.append(
                {
                    "module": "fpm_forward.database",
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "classification": "formal_database_failed",
                }
            )
        _atomic_json(checkpoint_path, checkpoint)
    elif not errors:
        errors.append(
            {
                "module": "fpm_forward",
                "error_type": "IncompleteCampaign",
                "error_message": "not every frozen FPM cell is passed; formal database was not written",
                "classification": "campaign_incomplete",
            }
        )
    return errors
