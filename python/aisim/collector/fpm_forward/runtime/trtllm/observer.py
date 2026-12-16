# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Passive TP2 observer for the pinned non-overlap TRT-LLM PyExecutor."""

from __future__ import annotations

import fcntl
import hashlib
import itertools
import json
import logging
import math
import os
import re
import shutil
import statistics
import time
from dataclasses import asdict, dataclass

VERSION = "1.3.0rc29"
BOUNDARY = "trtllm_pyexecutor_completion_interval"
# The plan's serving image pin: bare lowercase SHA-256 hex. Provenance records
# it as runtime.image_digest "sha256:<hex>", next to the wheel version.
CONTAINER_SHA256 = re.compile(r"[0-9a-f]{64}")
# At shutdown the leader waits this long for the peer's record before it
# publishes without it.
PEER_WAIT_S = 30.0
PEER_POLL_S = 0.05
# Limit checkpoint, final-record and publication I/O failures separately,
# including retries in later hooks for final records and publication.
PUBLICATION_ATTEMPTS = 3
LOGGER = logging.getLogger(__name__)
# Both ranks meet at the anchor and closing completions so that rank 0 reads
# NVML only after both ranks complete the boundary iteration, and rank 1 does
# not schedule its next step before the read returns. A missing peer is a
# named reason after this bound, never a hang.
BOUNDARY_WAIT_S = 5.0
BOUNDARY_POLL_S = 0.0001
SCHEDULED_KEYS = (
    "num_prefill_requests",
    "sum_prefill_tokens",
    "sum_prefill_kv_tokens",
    "num_decode_requests",
    "sum_decode_kv_tokens",
)
SETTINGS = {
    "enable_iter_perf_stats": True,
    "disable_overlap_scheduler": True,
    "cuda_graph_config": None,
    "enable_block_reuse": False,
    "enable_chunked_prefill": False,
    "max_num_tokens": 8192,
    "beam_width": 1,
    "speculation_enabled": False,
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    """Atomically write canonical JSON and return the SHA-256 of the exact bytes written."""
    data = (canonical(value) + "\n").encode()
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return hashlib.sha256(data).hexdigest()


def link(path, target):
    """Atomically point the symlink ``path`` at the relative ``target``."""
    if os.path.islink(path) and os.readlink(path) == target:
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    os.symlink(target, temporary)
    os.replace(temporary, path)


# The published pair lives in one generation directory. The collector reads
# benchmark.json and collector-provenance.json, which are fixed symlinks
# through PUBLISHED/current, so one atomic rename of that link switches both
# files: an interrupted publication leaves the previous valid pair in place.
# The staged names do not match the collector's benchmark*.json glob.
PUBLISHED = ".aisim-published"
PAIR = {"benchmark.json": "rank.json", "collector-provenance.json": "provenance.json"}
GENERATIONS = itertools.count()


def invalid_timing(walls, outsides=()):
    """True unless every wall time is finite and positive and every out-of-span time is finite."""
    return any(type(wall) not in (float, int) or not math.isfinite(wall) or wall <= 0 for wall in walls) or any(
        type(outside) not in (float, int) or not math.isfinite(outside) for outside in outsides
    )


def latency_gate(walls, repeats):
    # Same contract as the collector's _decode_latency_gate. This module also runs
    # in the serving image, where the collector and its dependencies are absent.
    if len(walls) != repeats or invalid_timing(walls):
        return "latency_evidence_invalid"
    if repeats < 10:
        return "latency_evidence_insufficient"
    first, last = statistics.median(walls[:5]), statistics.median(walls[-5:])
    change, bound = abs(last - first), 0.10 * first
    if change > bound and not math.isclose(change, bound, rel_tol=1e-9):
        return "latency_drift"
    return None


def unavailable(reason):
    return dict(
        status="unavailable",
        unavailable_reason=reason,
        gpu_energy=[],
        window_s=None,
        window_iterations=None,
        kv_drift_tokens=None,
        step_wall_times_s=None,
    )


class EnergyError(Exception):
    pass


def device_uuid(executor):
    import torch

    value = getattr(torch.cuda.get_device_properties(executor.device_id), "uuid", None)
    if value is None:
        return None
    value = str(value)
    return value if value.startswith("GPU-") else f"GPU-{value}"


def nvml_reader(uuids):
    """Open NVML once for the two rank-reported UUIDs; each read only samples the counters.

    Initialization and handle lookup stay outside the energy window, so neither
    their idle time nor their latency enters the measured interval.
    """
    try:
        import pynvml as nvml
    except ImportError:
        raise EnergyError("nvml_error") from None

    def translate(error):
        return EnergyError("nvml_permission" if isinstance(error, nvml.NVMLError_NoPermission) else "nvml_error")

    try:
        nvml.nvmlInit()
    except nvml.NVMLError as error:
        raise translate(error) from None
    try:
        handles = {uuid: nvml.nvmlDeviceGetHandleByUUID(uuid) for uuid in uuids}
    except nvml.NVMLError as error:
        nvml.nvmlShutdown()
        raise translate(error) from None

    def read():
        try:
            return {uuid: nvml.nvmlDeviceGetTotalEnergyConsumption(handle) for uuid, handle in handles.items()}
        except nvml.NVMLError as error:
            raise translate(error) from None

    def close():
        try:
            nvml.nvmlShutdown()
        except nvml.NVMLError:
            pass

    read.close = close
    return read


def effective_settings(executor):
    args = executor.llm_args
    return {
        "enable_iter_perf_stats": executor.enable_iter_perf_stats,
        "disable_overlap_scheduler": executor.disable_overlap_scheduler,
        "cuda_graph_config": args.cuda_graph_config,
        "enable_block_reuse": args.kv_cache_config.enable_block_reuse,
        "enable_chunked_prefill": executor.model_engine.attn_runtime_features.chunked_prefill,
        "max_num_tokens": executor.max_num_tokens,
        "max_batch_size": executor.max_batch_size,
        "beam_width": args.max_beam_width,
        "speculation_enabled": executor.model_engine.spec_config is not None,
    }


@dataclass
class Step:
    iteration: int
    completed_s: float
    wall_s: float
    outside_s: float
    scheduled: tuple[int, ...]


class Observer:
    def __init__(
        self, context, directory, rank, uuid, settings, *, clock=time.monotonic, energy=nvml_reader, sleep=time.sleep
    ):
        self.context, self.directory, self.rank, self.clock = context, directory, rank, clock
        self.energy, self.sleep = energy, sleep
        self.settings = settings
        for name, expected in SETTINGS.items():
            actual = settings[name]
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(f"TRT-LLM FPM pinned serving setting {name}: expected {expected!r}, got {actual!r}")
        if type(settings["max_batch_size"]) is not int or settings["max_batch_size"] < 4:
            raise ValueError("TRT-LLM FPM requires max_batch_size >= 4")
        self.phase = context["phase"]
        self.target_kv = context["decode_total_kv_read_tokens"] if self.phase == "decode" else 0
        self.window_s = context.get("power_window_s", 2.0)
        self.target_kv_tolerance = context.get("decode_kv_tolerance", 0)
        if type(self.target_kv_tolerance) is not int or not 0 <= self.target_kv_tolerance <= 128:
            raise ValueError("invalid TRT-LLM FPM decode KV tolerance")
        if (
            self.phase not in ("prefill", "decode")
            or rank not in (0, 1)
            or not math.isfinite(self.window_s)
            or self.window_s < 2
        ):
            raise ValueError("invalid TRT-LLM FPM phase, rank or window")
        container = context.get("container_sha256")
        if not isinstance(container, str) or not CONTAINER_SHA256.fullmatch(container):
            raise ValueError(f"TRT-LLM FPM context requires the image digest container_sha256, got {container!r}")
        for key in ("run_id", "grid_digest"):
            if not isinstance(context.get(key), str) or not context[key]:
                raise ValueError(f"TRT-LLM FPM context requires the attempt's {key}, got {context.get(key)!r}")
        self.scope = self.directory / f"trtllm-{hashlib.sha256(canonical(context).encode()).hexdigest()}"
        self.steps = []
        self.anchor = self.sample = self.previous = self.snapshot = None
        self.reading = self.finish_reading = None
        self.reader = None
        self.reason = None
        self.closing = None
        self.finished = False
        self.record = None
        self.record_written = False
        self.record_failures = 0
        self.published = False
        self.publication_failures = 0
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.scope.mkdir(exist_ok=True)
            write_json(self.scope / f"device-{rank}.json", {"gpu_uuid": uuid, "serving_config": settings})
        except OSError as error:
            # Setup runs in the schedule hook, before complete() can contain
            # optional observation I/O. Keep validation errors above fatal.
            LOGGER.warning("TRT-LLM FPM observation setup failed: %s", error)
            self.reason = "observation_io_error"

    def schedule(self, iteration, stamp):
        self.scheduled = (iteration, stamp)
        self.snapshot = None

    def snapshot_stats(self, stats):
        self.snapshot = (
            stats.num_ctx_requests,
            stats.num_ctx_tokens,
            stats.num_ctx_kv_tokens,
            stats.num_gen_requests,
            stats.num_gen_kv_tokens,
        )

    def matches(self, shape):
        if self.phase == "prefill":
            return shape == (4, 8192, 0, 0, 0)
        return shape is not None and shape[:4] == (0, 0, 0, 4)

    def complete(self, stamp):
        try:
            self._complete(stamp)
        except OSError as error:
            # Coordination is optional observation I/O, never a serving error.
            # Freeze the window and release NVML; final-record/publication I/O
            # still has its own bounded retries in finish()/publish().
            LOGGER.warning("TRT-LLM FPM observation coordination failed: %s", error)
            self.reason = self.reason or "observation_io_error"
            self.finish(self.reason)

    def _complete(self, stamp):
        if self.finished:
            self.publish()
            return
        if self.snapshot is None:
            return
        iteration, scheduled = self.scheduled
        previous = self.previous
        self.previous = (iteration, stamp, self.snapshot)
        shape = self.snapshot
        contiguous = (
            previous is not None
            and iteration == previous[0] + 1
            and self.matches(shape)
            and self.matches(previous[2])
            and (self.phase == "prefill" or shape[-1] == previous[2][-1] + 4)
        )
        if not contiguous:
            if self.sample is not None:
                self.finish("window_shape_mismatch")
            return
        step = Step(iteration, stamp, stamp - previous[1], scheduled - previous[1], shape)
        if self.sample is None:
            if self.phase == "decode" and abs(shape[-1] - self.target_kv) > self.target_kv_tolerance:
                return
            if math.isfinite(step.wall_s) and step.wall_s > 0:
                self.sample = step
                if self.rank == 0:
                    # Open NVML in the pass before the anchor: its stall stays out
                    # of the latency sample, the energy window and its step times.
                    self.prepare_energy()
                    # Persist latency before attempting a power window, even if shutdown never runs.
                    checkpoint = unavailable(self.reason or "window_below_minimum")
                    for attempt in range(PUBLICATION_ATTEMPTS):
                        try:
                            self.write_artifact({"sample": asdict(step), "steps": []}, checkpoint, self.settings)
                        except OSError as error:
                            LOGGER.warning(
                                "TRT-LLM FPM latency checkpoint failed (%s/%s): %s",
                                attempt + 1,
                                PUBLICATION_ATTEMPTS,
                                error,
                            )
                        else:
                            break
                    if self.reason:
                        self.finish(self.reason)
            return
        if invalid_timing([step.wall_s], [step.outside_s]):
            # Every window step on every rank needs a finite positive time; a
            # non-finite one would also make the rank record invalid JSON.
            self.finish("latency_evidence_invalid")
            return
        if self.anchor is None:
            self.anchor = step
            if self.rank == 0:
                self.reading = self.boundary_read(iteration)
                if self.reason:
                    # An energy failure ends the window; the peer follows on rank-0.json.
                    self.finish(self.reason)
            elif not self.boundary_wait(iteration, stamp):
                self.finish("rank_boundary_timeout")
            return
        self.steps.append(step)
        if self.rank == 0:
            if iteration == self.closing:
                self.finish_reading = self.boundary_read(iteration)
                self.finish(self.reason)
                return
            start = self.reading["after_s"] if self.reading else self.anchor.completed_s
            if self.closing is None and stamp - start >= self.window_s:
                # Close at the next completion. The peer learns the closing
                # iteration before it can complete that iteration, because
                # rank 0 announces it before the next pass's TP collectives.
                self.closing = iteration + 1
                write_json(self.scope / "closing.json", {"iteration": self.closing})
            return
        if self.closing is None and (self.scope / "closing.json").exists():
            self.closing = json.loads((self.scope / "closing.json").read_text())["iteration"]
        if iteration == self.closing:
            self.finish(None if self.boundary_wait(iteration, stamp) else "rank_boundary_timeout")
        elif (self.scope / "rank-0.json").exists():
            self.finish(None)
        elif len(self.steps) >= 4096:
            self.finish("window_below_minimum")

    def boundary_files(self, iteration):
        return self.scope / f"boundary-{iteration}-rank1.json", self.scope / f"boundary-{iteration}-read.json"

    def wait_for(self, path, peer_record):
        """Poll until ``path`` exists (True), the peer finished (None), or the bound expires (False)."""
        deadline = self.clock() + BOUNDARY_WAIT_S
        while not path.exists():
            if peer_record.exists():
                return None
            if self.clock() >= deadline:
                return False
            self.sleep(BOUNDARY_POLL_S)
        return True

    def boundary_wait(self, iteration, stamp):
        """Rank 1: publish this completion, then hold until rank 0 has read the counters."""
        completed, read = self.boundary_files(iteration)
        write_json(completed, {"completed_s": stamp})
        return self.wait_for(read, self.scope / "rank-0.json") is not False

    def boundary_read(self, iteration):
        """Rank 0: read the counters once rank 1 has completed this iteration, then release it."""
        completed, read = self.boundary_files(iteration)
        arrived = self.wait_for(completed, self.scope / "rank-1.json")
        if arrived is False and not self.reason:
            self.reason = "rank_boundary_timeout"
        # A finished peer leaves the rank records to show the mismatch.
        reading = self.read_energy()
        write_json(read, {"status": "read" if reading else "abandoned"})
        return reading

    def prepare_energy(self):
        if self.reader is not None or self.reason:
            return
        try:
            devices = [json.loads((self.scope / f"device-{rank}.json").read_text()) for rank in (0, 1)]
            uuids = [device["gpu_uuid"] for device in devices]
            if len(set(uuids)) != 2 or any(not isinstance(uuid, str) or not uuid.startswith("GPU-") for uuid in uuids):
                raise EnergyError("gpu_mapping_unavailable")
            if any(device["serving_config"] != self.settings for device in devices):
                raise EnergyError("rank_settings_mismatch")
            self.reader = self.energy(uuids)
        except EnergyError as error:
            self.reason = str(error)
        except FileNotFoundError:
            self.reason = "gpu_mapping_unavailable"

    def read_energy(self):
        self.prepare_energy()
        if self.reason or self.reader is None:
            return None
        try:
            # The bracket covers only the counter reads.
            before = self.clock()
            values = self.reader()
            return {"before_s": before, "after_s": self.clock(), "energy_mj": values}
        except EnergyError as error:
            self.reason = str(error)
        return None

    def close_energy(self):
        reader, self.reader = self.reader, None
        if close := getattr(reader, "close", None):
            close()

    def finish(self, reason):
        if not self.finished:
            self.finished = True
            self.close_energy()
            # Freeze the completed window once. A record-write retry must not
            # reopen NVML, resample counters or change the terminal reason.
            self.record = {
                "rank": self.rank,
                "sample": asdict(self.sample) if self.sample else None,
                "anchor": asdict(self.anchor) if self.anchor else None,
                "steps": [asdict(step) for step in self.steps],
                "window_out_of_span_s": sum(step.outside_s for step in self.steps),
                # The first recorded reason wins: an energy failure stays the reason
                # even when the window later breaks or shutdown cuts it short.
                "reason": self.reason or reason,
                "energy_start": self.reading,
                "energy_end": self.finish_reading,
            }
        self.publish()

    def publish(self, *, force=False):
        """Retry failed publication without turning an observation error into a worker crash."""
        if not self.finished or self.published:
            return
        while not self.record_written and self.record_failures < PUBLICATION_ATTEMPTS:
            try:
                write_json(self.scope / f"rank-{self.rank}.json", self.record)
            except OSError as error:
                self.record_failures += 1
                LOGGER.warning(
                    "TRT-LLM FPM final rank record write failed (%s/%s): %s",
                    self.record_failures,
                    PUBLICATION_ATTEMPTS,
                    error,
                )
            else:
                self.record_written = True
                self.record = None
        if not self.record_written:
            return
        while self.publication_failures < PUBLICATION_ATTEMPTS:
            try:
                self.try_publish(force=force)
            except OSError as error:
                self.publication_failures += 1
                LOGGER.warning(
                    "TRT-LLM FPM publication failed (%s/%s): %s", self.publication_failures, PUBLICATION_ATTEMPTS, error
                )
            else:
                return

    def publication_committed(self):
        # This receipt switches with the artifact pair; publish.lock only guards
        # ownership, and the separate published.json is diagnostic, not a commit.
        try:
            receipt = json.loads((self.directory / PUBLISHED / "current" / "publication.json").read_text())
        except FileNotFoundError:
            return False
        return receipt["scope"] == self.scope.name

    def try_publish(self, *, force=False):
        """Publish once both rank records exist, from whichever rank finishes second.

        The leader also publishes without the peer when its own record carries a
        reason, or when ``force`` is set at shutdown. Rank records are final once
        written, and a descriptor-held exclusive lock lets exactly one rank publish.
        """
        lead_path, peer_path = (self.scope / f"rank-{rank}.json" for rank in (0, 1))
        if not lead_path.exists():
            return
        # Keep one stable inode: unlinking a held lock can split ownership
        # between the old inode and a newly created file. Closing the descriptor
        # releases ownership even after failed staging or process termination.
        with (self.scope / "publish.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            # The other rank may have committed between our first check and
            # acquiring ownership. Never replace that generation on a retry.
            if self.publication_committed():
                # A committed generation can still lack the collector's public
                # links when the initial checkpoint exhausted its retries.
                self.install_public_links()
                self.published = True
                return
            leader = json.loads(lead_path.read_text())
            if leader["sample"] is None:
                # No latency sample, so there is nothing to publish now or later.
                self.published = True
                return
            if not peer_path.exists() and not leader["reason"] and not (force and self.rank == 0):
                return
            peer = json.loads(peer_path.read_text()) if peer_path.exists() else None
            power = qualify(self.phase, leader, peer)
            settings = json.loads((self.scope / "device-0.json").read_text())["serving_config"]
            publication = {"scope": self.scope.name, "power": power, "publisher_rank": self.rank}
            self.write_artifact(leader, power, settings, publication=publication)
            self.published = True
            for attempt in range(PUBLICATION_ATTEMPTS):
                try:
                    write_json(self.scope / "published.json", {"power": power, "publisher_rank": self.rank})
                except OSError as error:
                    LOGGER.warning(
                        "TRT-LLM FPM generation committed but diagnostic write failed (%s/%s): %s",
                        attempt + 1,
                        PUBLICATION_ATTEMPTS,
                        error,
                    )
                else:
                    break

    def shutdown(self):
        self.finish("window_below_minimum")
        if self.rank == 0:
            # The peer may still be writing its record in its own shutdown.
            deadline = self.clock() + PEER_WAIT_S
            self.publish()
            while (
                not self.published
                and self.record_written
                and self.publication_failures < PUBLICATION_ATTEMPTS
                and self.clock() < deadline
            ):
                self.sleep(PEER_POLL_S)
                self.publish()
        self.publish(force=self.rank == 0)

    def write_artifact(self, leader, power, settings, *, publication=None):
        """Stage the rank file and its provenance together, then switch both in at once."""
        root = self.directory / PUBLISHED
        root.mkdir(exist_ok=True)
        name = f"{os.getpid()}-{next(GENERATIONS)}"
        staged = root / name
        staged.mkdir()
        # The provenance records the hash of the exact rank-file bytes.
        rank_sha256 = write_json(staged / PAIR["benchmark.json"], artifact(self.context, settings, leader, power))
        write_json(
            staged / PAIR["collector-provenance.json"],
            {
                "schema_name": "aic_fpm_collector_provenance",
                "schema_version": 1,
                "cell_id": self.context["cell_id"],
                "plan_sha256": self.context["plan_sha256"],
                "attempt_id": self.context["collector_attempt_id"],
                "run_id": self.context["run_id"],
                "grid_digest": self.context["grid_digest"],
                "runtime": {
                    "backend": "trtllm",
                    "backend_version": VERSION,
                    "image_digest": f"sha256:{self.context['container_sha256']}",
                },
                "rank_artifacts": {"benchmark.json": rank_sha256},
            },
        )
        if publication is not None:
            write_json(staged / "publication.json", publication)
        # The commit point: one rename switches both files to the new generation.
        link(root / "current", name)
        # Required for collector discovery, even after the generation commits.
        # A failure remains retryable without staging another generation.
        self.install_public_links()
        try:
            for old in root.iterdir():
                if old.name != name and not old.is_symlink() and old.is_dir():
                    shutil.rmtree(old, ignore_errors=True)
        except OSError as error:
            if publication is None:
                raise
            LOGGER.warning("TRT-LLM FPM generation committed but publication housekeeping failed: %s", error)

    def install_public_links(self):
        # The rank file appears last, so the collector never finds a rank file
        # without its provenance. The publication lock also serializes repairs.
        for public in ("collector-provenance.json", "benchmark.json"):
            link(self.directory / public, f"{PUBLISHED}/current/{PAIR[public]}")


def qualify(phase, leader, peer):
    if leader["reason"]:
        return unavailable(leader["reason"])
    if peer and peer["reason"] in ("latency_evidence_invalid", "rank_boundary_timeout", "observation_io_error"):
        return unavailable(peer["reason"])
    steps = leader["steps"]
    anchor = leader["anchor"]
    if not anchor or not steps or not leader["energy_start"] or not leader["energy_end"]:
        return unavailable("window_below_minimum")
    if (
        not peer
        or not peer["anchor"]
        or peer["anchor"]["iteration"] != anchor["iteration"]
        or peer["anchor"]["scheduled"] != anchor["scheduled"]
        or not peer["sample"]
        or peer["sample"]["iteration"] != leader["sample"]["iteration"]
        or peer["sample"]["scheduled"] != leader["sample"]["scheduled"]
    ):
        return unavailable("rank_boundary_mismatch")
    repeats = len(steps)
    peer_steps = peer["steps"][:repeats]
    if len(peer_steps) != repeats or any(
        a["iteration"] != b["iteration"] or a["scheduled"] != b["scheduled"]
        for a, b in zip(steps, peer_steps, strict=True)
    ):
        return unavailable("rank_boundary_mismatch")
    for rank_steps in (steps, peer_steps):
        walls = [step["wall_s"] for step in rank_steps]
        # Both phases need finite positive times on every rank; decode also
        # applies the stability gate to each rank separately.
        if invalid_timing(walls, [step["outside_s"] for step in rank_steps]):
            return unavailable("latency_evidence_invalid")
        if phase == "decode" and (reason := latency_gate(walls, repeats)):
            return unavailable(reason)
    start, end = leader["energy_start"], leader["energy_end"]
    duration = end["before_s"] - start["before_s"]
    if end["before_s"] - start["after_s"] < 2:
        return unavailable("window_below_minimum")
    if len(start["energy_mj"]) != 2 or start["energy_mj"].keys() != end["energy_mj"].keys():
        return unavailable("gpu_mapping_unavailable")
    energy = []
    for uuid, begin in start["energy_mj"].items():
        delta = end["energy_mj"][uuid] - begin
        if delta <= 0:
            return unavailable("counter_wrap" if delta < 0 else "counter_not_advancing")
        energy.append({"gpu_uuid": uuid, "energy_wms": delta})
    return dict(
        status="measured",
        unavailable_reason=None,
        gpu_energy=energy,
        window_s=duration,
        window_iterations=repeats,
        kv_drift_tokens=steps[-1]["scheduled"][-1] - anchor["scheduled"][-1],
        step_wall_times_s=[step["wall_s"] for step in steps],
    )


def artifact(context, settings, leader, power):
    phase, sample = context["phase"], leader["sample"]
    scheduled = dict(zip(SCHEDULED_KEYS, sample["scheduled"], strict=True))
    point = dict(
        benchmark_id=1,
        point_type=phase,
        batch_size=4,
        total_prefill_tokens=scheduled["sum_prefill_tokens"],
        total_kv_read_tokens=scheduled["sum_decode_kv_tokens"] + scheduled["sum_prefill_kv_tokens"],
        sample_reasons=[],
    )
    wall = sample["wall_s"]
    fpm = dict(counter_id=1, dp_rank=0, wall_time=wall, scheduled_requests=scheduled, power=power)
    return dict(
        schema_version=3,
        artifact_type="rank",
        status="complete",
        valid=True,
        usable=True,
        timing_valid=True,
        stop_reason=None,
        error=None,
        run_id=context["run_id"],
        grid_digest=context["grid_digest"],
        timing_boundary=BOUNDARY,
        producer={"trtllm_package_version": VERSION, "bundle_sha256": context["bundle_sha256"]},
        serving_config=settings,
        config={"mode": phase, "power_window_s": context.get("power_window_s", 2.0)},
        coverage={"expected_points": 1, "completed_points": 1, "skipped_points": 0},
        dp={"rank": 0, "size": 1},
        results=[{"point": point, "fpms": [fpm]}],
        iteration_groups=[
            dict(
                benchmark_id=1,
                point=point,
                expected_dp_ranks=[0],
                complete=True,
                wall_time=wall,
                rank_results=[{"dp_rank": 0, "fpms": [fpm]}],
            )
        ],
        skipped_points=[],
        missing_phases=[],
        timing={
            "benchmark_elapsed_seconds": leader["steps"][-1]["completed_s"] - sample["completed_s"] + wall
            if leader["steps"]
            else wall,
            "measured_iteration_seconds": wall,
        },
    )


def install_hooks(executor_class, context, directory):
    schedule = executor_class._prepare_and_schedule_batch
    snapshot = executor_class._collect_scheduled_batch_stats
    complete = executor_class._handle_responses
    shutdown = executor_class.shutdown

    def schedule_hook(self, *args, **kwargs):
        result = schedule(self, *args, **kwargs)
        # py_executor_creator._create_py_executor_impl labels the final engine
        # after tearing down the temporary executor used for KV-cache profiling.
        if not self.is_warmup and self.model_engine._warmup_timer.purpose == "final_executor":
            observer = getattr(self, "_aisim_trtllm_observer", None)
            if observer is None:
                if (self.dist.tp_size, self.dist.pp_size, self.enable_attention_dp) != (2, 1, False):
                    raise ValueError("TRT-LLM FPM requires TP2/DP1")
                observer = self._aisim_trtllm_observer = Observer(
                    context, directory, self.global_rank, device_uuid(self), effective_settings(self)
                )
            observer.schedule(self.iter_counter, time.monotonic())
        return result

    def snapshot_hook(self, *args, **kwargs):
        result = snapshot(self, *args, **kwargs)
        if observer := getattr(self, "_aisim_trtllm_observer", None):
            observer.snapshot_stats(result)
        return result

    def complete_hook(self, *args, **kwargs):
        result = complete(self, *args, **kwargs)
        if observer := getattr(self, "_aisim_trtllm_observer", None):
            observer.complete(time.monotonic())
        return result

    def shutdown_hook(self, *args, **kwargs):
        result = shutdown(self, *args, **kwargs)
        if observer := getattr(self, "_aisim_trtllm_observer", None):
            observer.shutdown()
        return result

    executor_class._prepare_and_schedule_batch = schedule_hook
    executor_class._collect_scheduled_batch_stats = snapshot_hook
    executor_class._handle_responses = complete_hook
    executor_class.shutdown = shutdown_hook
