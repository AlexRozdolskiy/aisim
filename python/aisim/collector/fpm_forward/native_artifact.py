# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict reader for Dynamo PR11509 native self-benchmark rank artifacts."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import re
import secrets
import stat
import statistics
import sys
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, islice, product
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from aisim.fpm_contract import (
    FPM_BENCHMARK_RESULT_GLOB,
    FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION,
    FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSION,
    FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSIONS,
    FPM_POWER_LATENCY_GATE_EDGE_STEPS,
    FPM_POWER_LATENCY_GATE_MIN_STEPS,
    FPM_POWER_MAX_LATENCY_DRIFT_FRAC,
    FPM_POWER_MIN_WINDOW_S,
    FPM_POWER_WINDOW_REL_TOL,
)
from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS
from collector import glm53flash_attention_tokens
from collector.glm53flash_runtime_identity import BASELINE_VERSIONS

from .glm53flash_points import CHUNK_ALIGN, CONTEXT_HEADROOM, MAX_BATCH, MAX_CONTEXT, MAX_NEW
from .planner import FPMCell, GlmProducerDigests
from .types import KVWARM_STRATEGIES

if TYPE_CHECKING:
    from aisim_core.sdk.fpm_profile import FpmDeploymentProfile

logger = logging.getLogger(__name__)

COLLECTOR_PROVENANCE_FILENAME = "collector-provenance.json"
# The record, beside cell.json and raw/ of a cell folder, of the producer files that the collecting run compared the
# rank artifacts of the cell with.
PRODUCER_RECEIPT_FILENAME = "producer-receipt.json"


class _InvalidGlmMeasurement(ValueError):
    """The retained measurement contradicts its raw evidence, frozen plan, or accepted deployment."""


@dataclass(frozen=True, slots=True)
class NativePointMeasurement:
    point: dict[str, Any]
    rank_wall_times: tuple[tuple[int, float], ...]
    # Keep native row provenance for diagnostics, without reinterpreting the
    # formal database's historical prefill kv_seed_regime contract.
    kv_seed_regime: str | None = None
    # Mean power per GPU (W) over the point's power window; None when the
    # window is unavailable, gated, or absent (schema-2 artifacts).
    power_w: float | None = None


# Distinguishes "no artifact seen yet" from a legitimately absent (legacy)
# kvwarm block during cross-rank consistency checking.
_KVWARM_UNSEEN = object()
# The value of a rank whose serving configuration holds no checkpoint evidence, so that it differs from any record.
_NO_CHECKPOINT_EVIDENCE = object()
# What the SGLang launcher writes as ``producer.content.source`` when every prompt of the run was dataset text
# (runtime/sglbench_content.py, CONTENT_TEXT_CHAINS). The runtime modules are staged into the pod and are not
# imported here; a test holds the two values together.
_SGLANG_TEXT_CONTENT_SOURCE = "dataset_text_chains"


def _validate_seed_regime(row: dict[str, Any], path: Path) -> str | None:
    regime = row.get("kv_seed_regime")
    if regime is None:
        return None  # Historical artifacts did not report a row-level regime.
    if not isinstance(regime, str) or not regime:
        raise ValueError(f"native kv_seed_regime must be a non-empty string: {path}")
    # Dynamo's _kvwarm_seed_regime reports these point-injection stamps:
    # https://github.com/ai-dynamo/dynamo/blob/b83b1d9304ebfc624709ac46db32b1b6f1ff1615/components/src/dynamo/vllm/instrumented_scheduler.py#L4721
    stamps = {
        "real_prefix": "prefill_real_seed",
        "fake_prefix": "prefill_fake_prefix",
        "real_kv": "kvwarm_real_kv",
        "fake_fallback": "kvwarm_fake_fallback",
    }
    reasons = set(row["point"].get("sample_reasons") or [])
    observed_stamps = reasons.intersection(stamps.values())
    mismatch = KvWarmProtocolError if row["point"]["point_type"] == "decode" else ValueError
    if regime in stamps and observed_stamps != {stamps[regime]}:
        raise mismatch(f"native kv_seed_regime disagrees with point injection stamps: {path}")
    if regime in {"real_prefix", "fake_prefix"} and row["point"]["point_type"] != "prefill":
        raise ValueError(f"native prefix seed regime requires prefill: {path}")
    # Real-seed staging stamps the path before checking whether any KV needs
    # seeding; an uncached prefill can therefore retain real_prefix provenance.
    # https://github.com/ai-dynamo/dynamo/blob/b83b1d9304ebfc624709ac46db32b1b6f1ff1615/components/src/dynamo/vllm/instrumented_scheduler.py#L4298
    if regime == "fake_prefix" and row["point"]["total_kv_read_tokens"] <= 0:
        raise ValueError(f"native fake prefix seed regime requires cached prefill: {path}")
    if regime not in stamps and observed_stamps:
        raise mismatch(f"native kv_seed_regime disagrees with point injection stamps: {path}")
    return regime


class KvWarmProtocolError(ValueError):
    """The native decode receipt contradicts its required warm-up protocol."""


def _validate_kvwarm_contract(cell: FPMCell, kvwarm: object, path: Path) -> dict[str, Any] | None:
    """Validate that engine protocol evidence matches the rendered strategy."""

    if cell.workload_kind != "decode":
        if kvwarm is not None and not isinstance(kvwarm, dict):
            raise TypeError(f"native kvwarm block is not a mapping: {path}")
        return kvwarm
    requires_warm = cell.parallel_strategy in KVWARM_STRATEGIES
    if kvwarm is None:
        if requires_warm:
            raise KvWarmProtocolError(
                f"native decode result lacks required KV warm-up metadata for strategy "
                f"{cell.parallel_strategy!r}: {path}"
            )
        return None
    if not isinstance(kvwarm, dict):
        raise KvWarmProtocolError(f"native kvwarm block is not a mapping: {path}")
    enabled = kvwarm.get("enabled")
    warm_eligible = kvwarm.get("warm_eligible")
    skip_reason = kvwarm.get("skip_reason")
    if not isinstance(enabled, bool):
        raise KvWarmProtocolError(f"native kvwarm.enabled must be a boolean: {path}")
    if not isinstance(warm_eligible, bool):
        raise KvWarmProtocolError(f"native kvwarm.warm_eligible must be a boolean: {path}")
    if warm_eligible and skip_reason is not None:
        raise KvWarmProtocolError(f"native warm-eligible result must not declare kvwarm.skip_reason: {path}")
    if not warm_eligible and (not isinstance(skip_reason, str) or not skip_reason):
        raise KvWarmProtocolError(f"native warm-ineligible result must declare a non-empty kvwarm.skip_reason: {path}")
    if requires_warm and (not enabled or not warm_eligible):
        raise KvWarmProtocolError(
            f"native KV warm-up protocol mismatch for strategy {cell.parallel_strategy!r}: "
            f"enabled={enabled!r}, skip_reason={skip_reason!r}: {path}"
        )
    return kvwarm


@dataclass(frozen=True, slots=True)
class NativeCollection:
    points: tuple[NativePointMeasurement, ...]
    rank_timings: tuple[tuple[int, float, float], ...]
    backend_version: str
    collector_attempt_id: str
    runtime_run_id: str
    runtime_grid_digest: str
    # Engine-reported KV warm-up envelope (warm_eligible/skip_reason/...);
    # None only for artifacts predating the kvwarm-enabled runtime.
    kvwarm_meta: dict[str, Any] | None = None
    input_provenance: dict[str, Any] | None = None
    # Retain every rank's strategy: the first envelope cannot attest its peers.
    kvwarm_initialization_strategies: tuple[str | None, ...] = ()
    # Envelope schema shared by every rank artifact; 3 carries power blocks.
    artifact_schema_version: int = FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSION
    # The execution mode of the producer contract that the frozen cell selected: "eager" for DeepSeek V4.1,
    # "native_graph_policy" for GLM-5.3-Flash, None for a cell without an execution identity. Readers of the
    # measurement records apply the contract's rules by this value, never by the artifact's own fields.
    execution_mode: str | None = None


def _zero_kv_prefill_sample(measurements: list[NativePointMeasurement]) -> NativePointMeasurement | None:
    """Prefer the unique ordinary sample over equivalent real-prefix path samples."""
    ordinary = [m for m in measurements if m.kv_seed_regime == "not_applicable"]
    if len(ordinary) != 1:
        return None
    sample = ordinary[0]
    if sample.point["point_type"] != "prefill" or sample.point["total_kv_read_tokens"] != 0:
        return None
    expected = {key: value for key, value in sample.point.items() if key != "benchmark_id"}
    expected["sample_reasons"] = list(expected.get("sample_reasons") or [])
    for measurement in measurements:
        if measurement is sample:
            continue
        if measurement.kv_seed_regime != "real_prefix":
            return None
        point = {key: value for key, value in measurement.point.items() if key != "benchmark_id"}
        point["sample_reasons"] = [
            reason for reason in (point.get("sample_reasons") or []) if reason != "prefill_real_seed"
        ]
        if point != expected:
            return None
    return sample


def select_native_measurements(collection: NativeCollection, *, cell_id: str) -> list[NativePointMeasurement]:
    """Select the formal per-coordinate samples from one validated attempt.

    Used by publication and by repeatability source selection, so the original
    reference timing is identical. Never combine independent repeat attempts.
    """
    # The steady-state decode policy clamps every per-sequence context below
    # the measurable minimum up to it, so several requested plan points can
    # collapse onto one achieved physical coordinate (e.g. batch=3 with
    # requested total-kv 3/4/5/6 all measure total-kv 6). Repeated samples of
    # one coordinate would violate the database's unique-key contract, so keep
    # exactly one per coordinate: the native (unclamped) sample when present,
    # otherwise the clamped sample with the lowest benchmark_id.
    # Real-prefix staging can also emit zero-KV prefill samples beside the
    # ordinary sample of the same work. Only this provenance difference is
    # consolidatable: keep the unique ordinary sample with identical remaining
    # point metadata. Other native collisions remain a hard error. Raw samples
    # stay intact; neither reduction averages timings nor selects by latency.
    grouped: dict[tuple[str, int, int, int], list[NativePointMeasurement]] = {}
    for measurement in collection.points:
        point = measurement.point
        key = (
            str(point["point_type"]),
            int(point["batch_size"]),
            int(point["total_prefill_tokens"]),
            int(point["total_kv_read_tokens"]),
        )
        grouped.setdefault(key, []).append(measurement)
    selected: list[NativePointMeasurement] = []
    dropped_clamped = 0
    dropped_zero_kv = 0
    for key, measurements in grouped.items():
        natives = [m for m in measurements if "context_clamped" not in (m.point.get("sample_reasons") or ())]
        if len(natives) > 1:
            sample = _zero_kv_prefill_sample(measurements)
            if sample is not None:
                selected.append(sample)
                dropped_zero_kv += len(measurements) - 1
                continue
            raise ValueError(
                f"conflicting FPM measurements for physical coordinate {key} in "
                f"{cell_id}: {len(natives)} unclamped samples share one key"
            )
        if natives:
            selected.append(natives[0])
        else:
            selected.append(min(measurements, key=lambda m: int(m.point["benchmark_id"])))
        dropped_clamped += len(measurements) - 1
    if dropped_clamped:
        logger.info(
            "FPM %s: consolidated %d context-clamped duplicate sample(s) onto their achieved physical coordinates",
            cell_id,
            dropped_clamped,
        )
    if dropped_zero_kv:
        logger.info(
            "FPM %s: consolidated %d zero-KV prefill provenance duplicate sample(s) onto their ordinary samples",
            cell_id,
            dropped_zero_kv,
        )

    return selected


def _validate_execution_provenance(
    cell: FPMCell,
    payload: dict[str, Any],
    path: Path,
    *,
    producer_digests: dict[str, str] | None = None,
    expected_hash_block: int | None = None,
) -> dict[str, Any] | None:
    """Config-bound curves require engine evidence for execution and real input.

    The frozen cell selects the producer contract, never the artifact. The planner computes the cell's execution
    identity from the model configuration, and the cell ID and the plan hash cover it. A DeepSeek V4.1 cell accepts
    only the ``eager`` mode of its producer and a GLM-5.3-Flash cell only ``native_graph_policy``. A mode that no
    contract audits is refused, never read as one of them. ``producer_digests`` goes to the GLM-5.3-Flash check.
    """
    if not cell.execution_identity[0]:
        return None
    # The execution mode of each contract, by the Engram residency of the cell's execution identity.
    # aisim_core.sdk.fpm_identity.execution_identity gives DeepSeek V4.1 "hbm_tp_sharded" and GLM-5.3-Flash
    # "none", and every other model the legacy identity, which has no configuration hash and returned above.
    contract_modes = {"hbm_tp_sharded": "eager", "none": "native_graph_policy"}
    mode = payload.get("execution_mode")
    if mode not in contract_modes.values():
        raise ValueError(f"native execution identity cell has an unaudited execution mode: {mode!r}: {path}")
    residency = dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))["engram_residency"]
    expected_mode = contract_modes.get(residency)
    if expected_mode is None:
        raise ValueError(f"native execution identity cell has no audited producer contract: {residency!r}: {path}")
    if mode != expected_mode:
        raise ValueError(
            f"native execution identity cell expects execution mode {expected_mode!r}, found {mode!r}: {path}"
        )
    if mode == "native_graph_policy":
        serving = payload.get("serving_config")
        observed = serving.get("hash_block_size") if isinstance(serving, dict) else None
        if (
            expected_hash_block is not None
            and type(observed) is int
            and observed > 0
            and observed != expected_hash_block
        ):
            mismatch = (
                f"native GLM-5.3-Flash serving_config.hash_block_size differs from the accepted deployment: "
                f"expected {expected_hash_block}, found {observed}: {path}"
            )
            # The deployment mismatch already invalidates the measurement. Keep any other evidence diagnostic with it.
            try:
                _validate_glm_provenance(cell, payload, path, producer_digests=producer_digests)
            except (OSError, TypeError, ValueError) as error:
                raise _InvalidGlmMeasurement(f"{mismatch}. {error}") from error
            raise _InvalidGlmMeasurement(mismatch)
        return _validate_glm_provenance(cell, payload, path, producer_digests=producer_digests)
    expected = dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))
    if payload.get("execution_identity") != expected:
        raise ValueError(f"native execution identity differs from the frozen V4.1 cell: {path}")
    evidence = payload.get("input_provenance")
    if not isinstance(evidence, dict) or evidence.get("source") != "tokenizer_text":
        raise ValueError(f"V4.1 native result requires tokenizer-generated text provenance: {path}")
    for field in ("text_sha256", "token_ids_sha256"):
        value = evidence.get(field)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"V4.1 native result has invalid {field}: {path}")
    if cell.input_text_sha256 and evidence["text_sha256"] != cell.input_text_sha256:
        raise ValueError(f"V4.1 native input text differs from the frozen corpus: {path}")
    if not isinstance(evidence.get("tokenizer_revision"), str) or not evidence["tokenizer_revision"]:
        raise ValueError(f"V4.1 native result has no tokenizer revision: {path}")
    counts = [evidence.get(field) for field in ("token_count", "unique_token_count")]
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 2 for value in counts):
        raise ValueError(f"V4.1 native input corpus must contain multiple tokenizer-generated tokens: {path}")
    if counts[1] > counts[0]:
        raise ValueError(f"V4.1 native input corpus token counts are inconsistent: {path}")
    return evidence


def _same(value: object, expected: object) -> bool:
    """Equality that does not let 1, 1.0 and True stand in for one another."""
    return type(value) is type(expected) and value == expected


def _is_hex(value: object, digits: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{digits}}}", value) is not None


_GLM_RUNTIME = Path(__file__).parent / "runtime" / "glm53flash"
# The GLM producer aborts a point on its eleventh rejected repetition.
_GLM_MAX_REJECTED_REPETITIONS = 10
# The timing boundary that the GLM-5.3-Flash producer records in its rank artifacts and that its published rows carry.
GLM_TIMING_BOUNDARY = "dynamo_vllm_instrumented_scheduler_fpm_wall_time"


@functools.cache
def _glm_producer_record() -> dict[str, Any]:
    """The ``producer`` record that the supported GLM-5.3-Flash vLLM producer writes.

    The producer (``_glm_enrich`` of runtime/glm53flash/glm53flash_prefix_scheduler.py) imports Dynamo and vLLM, so the
    reader cannot import its constants. The reader keeps them here, and a test keeps them equal to the record that the
    producer writes. The vLLM version is the exact supported runtime. The two digests are those of the pin manifest and
    of the producer file that this collector ships and that a launch of this collector mounts; the producer computes
    both the same way. A receipt must match the producer files frozen before launch, or the independently pinned
    pair for receipt-v1 campaigns that predate that plan field.
    """
    return {
        "instrumentation_revision": "54960177085413259859c88bd34ed0734d4c2ea9",
        "runtime_scheduler_revision": "9abd2ef0d908c4bb323e1b8956ea76a5772a1d41",
        "runtime_distribution": "ai-dynamo 1.7.0.dev20261109",
        "real_seed_port_source": (
            "ai-dynamo/dynamo@99dae1f53e5a0534c274223ff9daa97f0b1fc2ea instrumented_scheduler._bench_realseed_*"
        ),
        "queued_metrics_port_source": (
            "ai-dynamo/dynamo@9abd2ef0d908c4bb323e1b8956ea76a5772a1d41 instrumented_scheduler._compute_queued"
        ),
        "vllm_package_version": BASELINE_VERSIONS["vllm"],
        "reviewed_scheduler_api_revision": "4ba787ec9959e566d3b587a796dff07673324da5",
        **GlmProducerDigests.from_runtime(_GLM_RUNTIME)._asdict(),
        # Version 1 names the shape of the context_policy record. Its rule is a lower bound: the runtime context is at
        # least the measured context plus the producer's headroom. The reader only requires the number to be 1; nothing
        # chooses a rule by it.
        "context_policy_version": 1,
        "warmup_repeats": 5,
        "measurement_repeats": 10,
    }


@functools.cache
def _glm_input_record(generator_version: int) -> Mapping[str, Any] | None:
    """The seeded input fields that the producer of ``generator_version`` writes, as a read-only mapping.

    This collector can draw the stream of one version only, ``GENERATOR_VERSION`` of
    collector/glm53flash_attention_tokens.py, and None is returned for any other version. The fields come in the order
    in which the reader compares them. Every caller gets the one cached mapping, which no caller can change. The
    producer draws ``MAX_CONTEXT + MAX_BATCH * REQUEST_STRIDE`` tokens with that generator, and records the digest of
    their compact JSON list and the number of distinct tokens; this function draws the same stream once in a process.
    A later generator version must keep the function of every version that a stored campaign names, or the reader
    refuses that campaign with ``input_provenance.generator_version``.
    """
    seeded = glm53flash_attention_tokens
    if generator_version != seeded.GENERATOR_VERSION:
        return None
    count = MAX_CONTEXT + MAX_BATCH * seeded.REQUEST_STRIDE
    tokens = seeded.generate(seeded.SEED, count, seeded.VOCAB_LOW, seeded.VOCAB_HIGH)
    record = {
        "generator": seeded.GENERATOR,
        "seed": seeded.SEED,
        "count": count,
        "vocab_low": seeded.VOCAB_LOW,
        "vocab_high_exclusive": seeded.VOCAB_HIGH,
        "tokenizer_json_sha256": seeded.TOKENIZER_JSON_SHA256,
        "token_ids_sha256": hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
        "unique_token_count": len(set(tokens)),
    }
    return MappingProxyType(record)


_PRODUCER_DIGEST_FIELDS = GlmProducerDigests._fields
# PR #1005's receipt-v1 producer, before collector plans recorded the producer files.
_LEGACY_GLM_RECEIPT_DIGESTS = GlmProducerDigests(
    "8255d36806bfbcd757d0265eb507b2d8e3267a348acaafcba3be0226cfeebb10",
    "848f0826e4984e573f457cfa4b3fa8277ca38152949f880c951243a97920a9de",
)
_PRODUCER_RECEIPT_SCHEMA = "aic_fpm_producer_receipt"


def _glm_contract(cell: FPMCell) -> bool:
    """Whether the cell's execution identity selects the GLM-5.3-Flash producer contract.

    The rule of ``_validate_execution_provenance``: a configuration hash, and the Engram residency ``none``.
    """
    if not cell.execution_identity[0]:
        return False
    return dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))["engram_residency"] == "none"


def write_producer_receipt(
    cell: FPMCell, cell_dir: Path, *, plan_sha256: str, attempt_id: str, update=None
) -> Path | None:
    """Write the producer receipt of a cell whose rank artifacts passed the strict comparison of this checkout.

    A new or recovered attempt without a receipt must match the running producer. Its digests must also match the
    plan frozen before launch. Older plans used the receipt-v1 producer. Readers can validate both after an upgrade.
    """
    if not _glm_contract(cell):
        return None
    record = _glm_producer_record()
    digests = {field: record[field] for field in _PRODUCER_DIGEST_FIELDS}
    if digests != (cell.glm_producer_digests or _LEGACY_GLM_RECEIPT_DIGESTS)._asdict():
        raise ValueError("GLM producer files differ from the producer expected for this collection plan")
    receipt = {
        "attempt_id": attempt_id,
        "cell_id": cell.cell_id,
        "plan_sha256": plan_sha256,
        "producer": digests,
        "schema_name": _PRODUCER_RECEIPT_SCHEMA,
        "schema_version": 1,
    }
    path = cell_dir / PRODUCER_RECEIPT_FILENAME
    content = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    if update is not None:
        update(path, content)
        return path
    _replace_producer_receipt(path, content, staging_dir=cell_dir)
    return path


def _replace_producer_receipt(path: Path, content: bytes, *, staging_dir: Path) -> None:
    temporary = staging_dir / f".{path.name}.{secrets.token_hex(16)}"
    # Shared campaigns use the umask to grant read and group write access to these provenance identifiers and digests.
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 & ~stat.S_IWOTH)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _producer_receipt(cell: FPMCell, raw_root: Path, *, plan_sha256: str, attempt_id: str) -> dict[str, str] | None:
    """The two producer digests of the receipt in the cell folder of ``raw_root``, or None when it holds none.

    A receipt that is no regular file, is malformed, or names another plan, cell or attempt is refused. The refusal
    names the rule that the file breaks, or the binding that differs with its actual and expected value.
    """
    path = raw_root.parent / PRODUCER_RECEIPT_FILENAME
    if not path.exists() and not path.is_symlink():
        return None

    def invalid(rule: str) -> ValueError:
        return ValueError(f"invalid producer receipt: {rule}: {path}")

    if path.is_symlink():
        raise invalid("it must be a regular file, not a symbolic link")
    if not path.is_file():
        raise invalid("it must be a regular file")
    try:
        receipt = json.loads(path.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise invalid("it must be JSON text in UTF-8") from None
    keys = ["attempt_id", "cell_id", "plan_sha256", "producer", "schema_name", "schema_version"]
    if not isinstance(receipt, dict) or sorted(receipt) != keys:
        raise invalid(f"it must be a JSON object with exactly the keys {keys}")
    if receipt["schema_name"] != _PRODUCER_RECEIPT_SCHEMA:
        raise invalid(f"schema_name must be {_PRODUCER_RECEIPT_SCHEMA!r}")
    if type(receipt["schema_version"]) is not int or receipt["schema_version"] != 1:
        raise invalid("schema_version must be the integer 1")
    producer = receipt["producer"]
    if not isinstance(producer, dict) or sorted(producer) != sorted(_PRODUCER_DIGEST_FIELDS):
        raise invalid(f"producer must be a JSON object with exactly the keys {sorted(_PRODUCER_DIGEST_FIELDS)}")
    for field in _PRODUCER_DIGEST_FIELDS:
        if not _is_hex(producer[field], 64):
            raise invalid(f"producer.{field} must be 64 lowercase hexadecimal characters")
    for key, name, expected in (
        ("plan_sha256", "plan", plan_sha256),
        ("cell_id", "cell", cell.cell_id),
        ("attempt_id", "attempt", attempt_id),
    ):
        if receipt[key] != expected:
            raise ValueError(
                f"producer receipt names another {name}: {key} actual={receipt[key]!r} expected={expected!r}: {path}"
            )
    expected = cell.glm_producer_digests or _LEGACY_GLM_RECEIPT_DIGESTS
    if producer != expected._asdict():
        raise invalid("producer digests differ from the producer expected for this collection plan")
    return expected._asdict()


_DISPATCH_FIELDS = ("runtime_mode", "num_unpadded_tokens", "num_padded_tokens", "num_paddings")


def _valid_dispatch(receipt: object) -> bool:
    if not isinstance(receipt, dict) or receipt.get("runtime_mode") not in ("NONE", "PIECEWISE", "FULL"):
        return False
    raw, padded, extra = (receipt.get(key) for key in ("num_unpadded_tokens", "num_padded_tokens", "num_paddings"))
    return all(type(value) is int and value >= 0 for value in (raw, padded, extra)) and padded - raw == extra


def _forward_interval(timing: object, wall_time: float) -> tuple[float | None, float]:
    """Check the recorded interval in the clock domain of this rank."""
    if not isinstance(timing, dict) or timing.get("basis") not in {"schedule_to_output", "inter_output"}:
        raise ValueError("benchmark_sample has invalid timing basis")
    start, end = timing.get("start_monotonic"), timing.get("end_monotonic")
    try:
        valid = type(end) in {int, float} and math.isfinite(end)
        if valid and start is not None:
            valid = (
                type(start) in {int, float}
                and math.isfinite(start)
                and start <= end
                and math.isclose(end - start, wall_time, rel_tol=1e-9, abs_tol=1e-9)
            )
    except OverflowError:
        # A JSON integer or the difference of two integer timestamps can exceed the range of a float.
        valid = False
    if not valid:
        raise ValueError("benchmark_sample contradicts its local timing interval")
    return start, end


def _observed_forward(sample: dict, wall_time: float, *, glm: bool, path: Path) -> tuple[str, dict, list[str]]:
    """Validate one process-local timing interval and its recorded graph dispatch."""
    reasons = []
    timing, graph = sample.get("timing"), sample.get("cudagraph")
    start, _ = _forward_interval(timing, wall_time)
    if start is None:
        if glm:
            raise ValueError(
                f"benchmark_sample.timing.start_monotonic of a GLM-5.3-Flash producer sample must be recorded: "
                f"expected a number, found None: {path}"
            )
        reasons.append("sample timing start is unavailable")
    if not isinstance(graph, dict) or graph.get("status") not in {"observed", "unavailable"}:
        raise ValueError("benchmark_sample has invalid graph observation status")
    if glm and graph["status"] != "observed":
        raise ValueError(
            "benchmark_sample.cudagraph.status of a GLM-5.3-Flash producer sample must be observed: "
            f"expected 'observed', found {graph['status']!r}: {path}"
        )
    values = [graph.get(name) for name in _DISPATCH_FIELDS]
    if graph["status"] == "unavailable":
        if any(value is not None for value in values):
            raise ValueError("unavailable graph observation contains observed values")
        reasons.append("per-sample CUDA graph dispatch is unavailable")
    elif not _valid_dispatch(graph):
        raise ValueError("benchmark_sample has invalid observed graph dispatch or padding")
    return timing["basis"], graph, reasons


def _same_glm_dispatch(graph: dict, receipt: dict) -> bool:
    return all(_same(graph.get(key), receipt.get(key)) for key in _DISPATCH_FIELDS)


def _glm_scheduled_counts(stage: dict, path: Path) -> list[int]:
    """The producer records every positive output, even when the graph receipt is unavailable."""
    counts, receipts = stage.get("scheduled_token_counts"), stage.get("dispatches")
    if not isinstance(counts, list) or any(type(count) is not int or count <= 0 for count in counts):
        raise ValueError(f"invalid GLM scheduled token counts: {path}")
    if not isinstance(receipts, list) or len(counts) != len(receipts):
        raise ValueError(f"GLM scheduled token counts must align with dispatch receipts: {path}")
    for count, receipt in zip(counts, receipts, strict=True):
        if receipt is None:
            continue
        if not _valid_dispatch(receipt) or receipt["num_unpadded_tokens"] <= 0:
            raise ValueError(f"invalid GLM preparation dispatch receipt or padding: {path}")
        if count != receipt["num_unpadded_tokens"]:
            raise ValueError(f"GLM dispatch contradicts its scheduled token count: {path}")
    return counts


def _glm_spec_lengths(specs: object, path: Path) -> list[list[int]]:
    if not isinstance(specs, list) or any(
        not isinstance(parts, list)
        or not parts
        or any(
            not isinstance(part, list)
            or len(part) != 2
            or type(part[0]) is not int
            or part[0] < 0
            or type(part[1]) is not int
            or part[1] <= 0
            for part in parts
        )
        for parts in specs
    ):
        raise ValueError(f"invalid GLM per-request prompt specs: {path}")
    return [[part[1] for part in parts] for parts in specs]


def _glm_request_lengths(
    record: dict,
    point: dict,
    seed: dict,
    block: int | None,
    path: Path,
    balanced_decode: bool,
    context_limit: int | None,
) -> tuple[list[list[int]], list[int] | None]:
    """Reconcile the per-slot lengths the producer writes before running the seed and repetitions."""
    batch = point["batch_size"]
    decode = point["point_type"] == "decode"
    if batch > MAX_BATCH:
        raise ValueError(f"GLM request batch exceeds the producer limit of {MAX_BATCH}: {path}")
    if decode:
        if point["total_kv_read_tokens"] < 3 * batch or (
            context_limit and point["total_kv_read_tokens"] > batch * context_limit
        ):
            raise ValueError(f"GLM decode contexts exceed the producer's per-request limits: {path}")
    elif (
        not CHUNK_ALIGN * batch <= point["total_prefill_tokens"] <= MAX_NEW
        or (context_limit and point["total_kv_read_tokens"] + point["total_prefill_tokens"] > batch * context_limit)
        or point["total_prefill_tokens"] % CHUNK_ALIGN
        or point["total_kv_read_tokens"] % (block or CHUNK_ALIGN)
    ):
        raise ValueError(f"GLM prefill point exceeds the producer's size or alignment limits: {path}")
    rows = record.get("rows")
    if not isinstance(rows, dict):
        raise ValueError(f"invalid GLM per-request rows: {path}")

    def lengths(value: object, minimum: int) -> list[int]:
        if not isinstance(value, list) or len(value) != batch or any(type(n) is not int or n < minimum for n in value):
            raise ValueError(f"invalid GLM per-request lengths: {path}")
        return value

    def balanced(total: int) -> list[int]:
        common, remainder = divmod(total, batch)
        return [common + int(slot < remainder) for slot in range(batch)]

    if decode:
        contexts = lengths(rows.get("context"), 3)
        prompts = lengths(rows.get("prompt"), 2)
        if sum(contexts) != point["total_kv_read_tokens"] or prompts != [n - 1 for n in contexts]:
            raise ValueError(f"GLM decode contexts disagree with the recorded prompts or point: {path}")
        if context_limit and max(contexts) > context_limit:
            raise ValueError(f"GLM request exceeds the producer's measured context limit: {path}")
        if balanced_decode and contexts != balanced(point["total_kv_read_tokens"]):
            raise ValueError(f"GLM decode prompts disagree with the producer's default context split: {path}")
        if not _same(rows.get("measured_decode_step"), 2):
            raise ValueError(f"GLM measured decode step must follow the first lockstep decode: {path}")
        expected = [[n] for n in prompts]
        seeds = [(n - 1) // block * block for n in prompts] if block is not None else None
    else:
        prefixes = lengths(rows.get("prefix"), 0)
        fresh = lengths(rows.get("new"), 1)
        if point.get("rows") is not None:
            pairs = point["rows"]
            if not isinstance(pairs, list) or any(not isinstance(pair, list) or len(pair) != 2 for pair in pairs):
                raise ValueError(f"invalid GLM prefill point rows: {path}")
            if lengths([p[0] for p in pairs], 1) != fresh or lengths([p[1] for p in pairs], 0) != prefixes:
                raise ValueError(f"GLM request lengths disagree with the explicit prefill point rows: {path}")
        elif point.get("partition") is not None:
            raise ValueError(f"GLM prefill partition requires explicit executed rows: {path}")
        if sum(prefixes) != point["total_kv_read_tokens"] or sum(fresh) != point["total_prefill_tokens"]:
            raise ValueError(f"GLM prefill rows disagree with the point's prefix or new token totals: {path}")
        if any(n % CHUNK_ALIGN for n in fresh) or any(p % (block or CHUNK_ALIGN) for p in prefixes):
            raise ValueError(f"GLM prefill prompt specs violate the producer's request alignment: {path}")
        if point.get("rows") is None and (
            fresh != balanced(point["total_prefill_tokens"]) or prefixes != balanced(point["total_kv_read_tokens"])
        ):
            raise ValueError(f"GLM request lengths disagree with the producer's default prefill split: {path}")
        if context_limit and any(n + p > context_limit for n, p in zip(fresh, prefixes, strict=True)):
            raise ValueError(f"GLM request exceeds the producer's measured context limit: {path}")
        seeds = prefixes
        expected = [[prefix, n] if prefix else [n] for prefix, n in zip(prefixes, fresh, strict=True)]
    if "lengths" in seed:
        supplied = lengths(seed["lengths"], 0)
        if seeds is not None and seeds != supplied:
            raise ValueError(f"GLM seed lengths disagree with the recorded requests: {path}")
        seeds = supplied
    if seeds is not None and block is not None and any(n % block for n in seeds):
        raise ValueError(f"GLM seed lengths must be aligned to the hash block: {path}")
    if "specs" in seed:
        segments = _glm_spec_lengths(seed["specs"], path)
        if any(len(parts) != 1 for parts in segments) or (
            seeds is not None
            and seed["specs"] != [[[131 * slot + 17 * point["benchmark_id"], n]] for slot, n in enumerate(seeds) if n]
        ):
            raise ValueError(f"GLM seed prompt specs disagree with the seed lengths or slot offsets: {path}")
    return expected, seeds


def _glm_attempt_specs(
    stage: dict,
    point: dict,
    expected: list[list[int]],
    seed: dict,
    seeds: list[int] | None,
    path: Path,
) -> None:
    parts = stage.get("prompt_specs")
    if _glm_spec_lengths(parts, path) != expected:
        raise ValueError(f"GLM prompt specs disagree with the recorded per-request lengths: {path}")
    salts = stage.get("salts")
    if not isinstance(salts, list) or len(salts) != len(expected) or not all(isinstance(salt, str) for salt in salts):
        raise ValueError(f"GLM cache salts do not match the recorded request slots: {path}")
    if point["point_type"] == "decode" and any(
        segments[0][0] != 131 * slot + 17 * point["benchmark_id"] for slot, segments in enumerate(parts)
    ):
        raise ValueError(f"GLM decode prompt rotation disagrees with its recorded slot offset: {path}")
    if point["point_type"] == "prefill" and type(stage.get("attempt")) is int:
        attempt = stage["attempt"]
        for slot, segments in enumerate(parts):
            if len(segments) == 2:
                (base, prefix), (suffix, _) = segments
                if suffix != base + prefix + 1 + 7 * (attempt + 1):
                    raise ValueError(f"GLM prefill suffix rotation disagrees with its recorded attempt: {path}")
            else:
                # The producer rotates an unseeded prompt and gives it a slot- and attempt-specific cache salt.
                base = 131 * slot + 17 * point["benchmark_id"]
                salt_suffix = f"-p{point['benchmark_id']}-s{slot}-r{attempt}"
                namespace = salts[slot].removesuffix(salt_suffix)
                if segments[0][0] != base + 53 * attempt or not namespace or namespace == salts[slot]:
                    raise ValueError(
                        f"GLM cold prefill rotation or cache salt disagrees with its recorded attempt: {path}"
                    )
                if "request_ids" in stage:
                    ids = stage["request_ids"]
                    stem = f"{namespace}-r{attempt}-"
                    if not (
                        isinstance(ids, list)
                        and len(ids) == len(parts)
                        and isinstance(ids[slot], str)
                        and ids[slot].startswith(stem)
                        and ids[slot][len(stem) :].isdecimal()
                    ):
                        raise ValueError(f"GLM cold prefill cache salt disagrees with its recorded request: {path}")
    if seeds is None:
        return
    slots = [i for i, n in enumerate(seeds) if n]
    if "specs" in seed and any(
        parts[slot][0][0] != seeded[0][0] for slot, seeded in zip(slots, seed["specs"], strict=True)
    ):
        raise ValueError(f"GLM prompt rotation disagrees with its seeded prefix: {path}")
    if "request_ids" not in seed:
        return
    ids = seed["request_ids"]
    if not isinstance(ids, list) or len(ids) != len(slots):
        raise ValueError(f"GLM cache salts do not match the seeded request slots: {path}")
    if not ids:
        return
    namespace, _, sequence = ids[0].rpartition("-seed-") if isinstance(ids[0], str) else ("", "", "")
    if not namespace or not sequence.isascii() or not sequence.isdecimal():
        raise ValueError(f"invalid GLM seed request IDs: {path}")
    # One injector allocates consecutive request IDs, first for the seed and then for each full attempt.
    first = int(sequence)
    if ids != [f"{namespace}-seed-{first + index}" for index in range(len(ids))]:
        raise ValueError(f"GLM seed request IDs disagree with the injected slot order: {path}")
    attempt = stage.get("attempt")
    for slot, length in enumerate(seeds):
        salt = f"{namespace}-p{point['benchmark_id']}-s{slot}"
        if point["point_type"] == "prefill" and not length:
            salt += f"-r{attempt}"
        if salts[slot] != salt:
            raise ValueError(f"GLM cache salt disagrees with its seeded prefix: {path}")
    if "request_ids" in stage and type(attempt) is int:
        start = first + len(ids) + attempt * len(seeds)
        if stage["request_ids"] != [f"{namespace}-r{attempt}-{start + slot}" for slot in range(len(seeds))]:
            raise ValueError(f"GLM repetition request IDs disagree with its seed and slot order: {path}")
    if "started_unix_ns" in stage and (
        type(stage["started_unix_ns"]) is not int or stage["started_unix_ns"] < seed["completed_unix_ns"]
    ):
        raise ValueError(f"GLM repetition start contradicts its recorded seed completion: {path}")


def _glm_prefill_route_count(parents: list[Counter[int]], available: dict[int, int], destinations: list[int]) -> int:
    """Count destinations reachable from eligible starts on distinct recorded chunks."""
    matched = 0
    remaining = [edges.copy() for edges in parents]
    for destination in destinations:
        # A reverse edge lets a previous prompt use a different route to free a slot for this one.
        queue = [destination]
        previous: dict[int, int | None] = {destination: None}
        for node in queue:
            if available.get(node, 0):
                available[node] -= 1
                break
            for parent, count in remaining[node].items():
                if count and parent not in previous:
                    previous[parent] = node
                    queue.append(parent)
        else:
            continue
        matched += 1
        while (child := previous[node]) is not None:
            remaining[child][node] -= 1
            remaining[node][child] += 1
            node = child
    return matched


def _glm_slot_matching(candidates: Sequence[Iterable[int]]) -> dict[int, int]:
    matched = {}

    def assign(slot: int, seen: set[int]) -> bool:
        for index in candidates[slot]:
            if index in seen:
                continue
            seen.add(index)
            if index not in matched or assign(matched[index], seen):
                matched[index] = slot
                return True
        return False

    for slot in range(len(candidates)):
        assign(slot, set())
    return matched


def _glm_matched_slots(choices: list[set[int]], values: Sequence[int]) -> int:
    """Maximum number of choices that can take distinct slots, including slots with equal values."""
    return len(_glm_slot_matching([[i for i, value in enumerate(values) if value in group] for group in choices]))


def _glm_supported_slots(candidates: list[set[int]]) -> list[set[int]] | None:
    """Keep every edge that occurs in a matching covering all the choices."""
    if not candidates:
        return []
    if all(group == candidates[0] for group in candidates[1:]):
        return candidates if len(candidates[0]) >= len(candidates) else None
    owners = _glm_slot_matching(candidates)
    if len(owners) < len(candidates):
        return None
    # To give a choice an occupied slot, its owner must be able to move along an
    # alternating path to a free slot (-1) or back to the first choice's slot.
    paths = [{owners.get(slot, -1) for slot in group} for group in candidates]
    for i, following in enumerate(paths):
        for reachable in paths:
            if i in reachable:
                reachable.update(following)
    return [
        {slot for slot in group if slot not in owners or i in paths[owners[slot]] or -1 in paths[owners[slot]]}
        for i, group in enumerate(candidates)
    ]


def _glm_prefill_routes(
    chunks: list[list[list[int]]], initial: Counter[int]
) -> tuple[dict[int, list[int]], list[Counter[int]], list[set[int]], list[list[int]]]:
    # A node identifies a starting offset or a meeting of previously distinct routes. A single route
    # may continue through any number of chunks. Only a meeting introduces another choice of origin.
    live = {start: [node] * count for node, (start, count) in enumerate(initial.items())}
    origins = [{start} for start in initial]
    parents: list[Counter[int]] = [Counter() for _ in initial]
    by_step = []
    for step in chunks:
        selected = []
        arrivals: dict[int, list[int]] = {}
        for start, size in step:
            node = live[start].pop()
            selected.append(node)
            arrivals.setdefault(start + size, []).append(node)
            if not live[start]:
                del live[start]
        by_step.append(selected)
        # Chunks recorded in the same scheduler step cannot continue each other.
        for end, arriving in arrivals.items():
            routes = live.setdefault(end, [])
            routes.extend(arriving)
            if any(route != routes[0] for route in routes[1:]):
                incoming = Counter(routes)
                live[end] = [len(parents)] * len(routes)
                parents.append(incoming)
                origins.append(set().union(*(origins[node] for node in incoming)))

    return live, parents, origins, by_step


def _glm_prefill_starts_match(
    chunks: list[list[list[int]]], initial: Counter[int], requests: list[tuple[int, int]]
) -> bool:
    """Each recorded prompt must have its own reachable start within its cached prefix."""
    if all(start <= prefix or start >= end for end, prefix in requests for start in initial):
        return True

    live, parents, origins, _ = _glm_prefill_routes(chunks, initial)
    # Match individual starts, including repeated offsets, to the at-most-32 prompt slots.
    choices = [{start for start in origins[live[end][0]] if start <= prefix} for end, prefix in requests]
    if _glm_matched_slots(choices, list(initial.elements())) != len(requests):
        return False
    # Several eligible starts can reach an endpoint through the same single chunk. For each prefix
    # limit, the prompts requiring it must also fit on distinct routes from starts within that limit.
    # Check the limits independently because the archived chunks omit request identities.
    if len(parents) > len(initial):
        for limit in {prefix for _, prefix in requests if prefix < max(initial)}:
            destinations = [live[end][0] for end, prefix in requests if prefix <= limit]
            available = {node: count for node, (start, count) in enumerate(initial.items()) if start <= limit}
            if len(destinations) > 1 and _glm_prefill_route_count(parents, available, destinations) < len(destinations):
                return False
    return True


def _validate_glm_chunks(
    stage: dict,
    path: Path,
    point: dict,
    *,
    counts: list[int] | None = None,
    seed: bool = False,
    expected: list[list[int]],
    seeds: list[int] | None = None,
    block: int | None = None,
) -> list[tuple[int, int]]:
    if "prefill_chunks" not in stage:
        raise ValueError(f"native GLM-5.3-Flash completed stage lacks prefill_chunks: {path}")
    chunks = stage["prefill_chunks"]
    if not isinstance(chunks, list) or any(
        not isinstance(step, list)
        or not step
        or any(
            not isinstance(chunk, list)
            or len(chunk) != 2
            or type(chunk[0]) is not int
            or chunk[0] < 0
            or chunk[0] % CHUNK_ALIGN
            or type(chunk[1]) is not int
            or chunk[1] <= 0
            for chunk in step
        )
        for step in chunks
    ):
        raise ValueError(f"native GLM-5.3-Flash prefill_chunks require aligned starts and positive lengths: {path}")

    # The compact records omit request IDs and empty scheduler steps.
    limits = sorted((seeds or []) if seed else (sum(parts) for parts in expected), reverse=True)
    accepted_decode = point["point_type"] == "decode" and "repetition" in stage
    chunk_totals = []
    for step in chunks:
        ends = sorted((start + tokens for start, tokens in step), reverse=True)
        if len(step) > len(limits) or any(end > limit for end, limit in zip(ends, limits, strict=False)):
            raise ValueError(f"native GLM-5.3-Flash prefill chunk exceeds the recorded prompt: {path}")
        chunk_totals.append(sum(tokens for _, tokens in step))

    minimums = chunk_totals.copy()
    maximums = (
        chunk_totals
        if accepted_decode
        else [total + point["batch_size"] - len(step) for total, step in zip(chunk_totals, chunks, strict=True)]
    )
    if point["point_type"] == "prefill" and "fpms" in stage:
        # The producer records one FPM for every forward with prefill requests, including rejected attempts.
        fpms = stage["fpms"]
        if not isinstance(fpms, list) or len(fpms) != len(chunks):
            raise ValueError(f"GLM prefill chunk steps must match the recorded prefill forwards: {path}")
        for pos, (step, total, fpm) in enumerate(zip(chunks, chunk_totals, fpms, strict=True)):
            scheduled = fpm.get("scheduled_requests") if isinstance(fpm, dict) else None
            if not isinstance(scheduled, dict) or not all(
                (
                    _same(scheduled.get("num_prefill_requests"), len(step)),
                    _same(scheduled.get("sum_prefill_kv_tokens"), sum(start for start, _ in step)),
                    _same(scheduled.get("sum_prefill_tokens"), total),
                )
            ):
                raise ValueError(
                    f"GLM prefill chunks disagree with the prefix or new tokens read by that forward: {path}"
                )
            decodes = scheduled.get("num_decode_requests")
            if type(decodes) is not int or not 0 <= decodes <= point["batch_size"] - len(step):
                raise ValueError(f"GLM prefill forward has an invalid count of decode requests: {path}")
            minimums[pos] = maximums[pos] = total + decodes

    bounds = list(zip(minimums, maximums, strict=True))
    # The caller removed both pure-decode outputs of an accepted decode attempt.
    if (
        counts is not None
        and (point["point_type"] == "prefill" or "repetition" in stage)
        and (
            len(counts) != len(chunks)
            or any(not low <= count <= high for count, (low, high) in zip(counts, bounds, strict=False))
        )
    ):
        raise ValueError(f"native GLM-5.3-Flash prefill chunk contradicts the scheduled token counts: {path}")

    if accepted_decode or "rejection_reason" in stage or seed:
        # Offsets are anonymous. At each offset count how many ends could continue in a later step.
        # A matching start can also be another request's cache hit at a completed prompt length.
        ends: Counter[int] = Counter()
        initial: Counter[int] = Counter()
        continuations: Counter[int] = Counter()
        for step in chunks:
            starts = Counter(start for start, _ in step)
            initial.update(starts - ends)
            continuations.update(starts & ends)
            ends -= starts
            ends.update(start + count for start, count in step)
        terminals = Counter(n for n in limits if n)
        if not ends <= terminals <= ends + continuations:
            raise ValueError(f"GLM preparation chunks must finish the prompts recorded for this stage: {path}")
        initial.update(terminals - ends)
        if seed and any(initial):
            raise ValueError(f"GLM seed chunks must start each fresh prompt at zero and continue it: {path}")
        if not seed and (
            (block is not None and any(start % block for start in initial))
            or (
                seeds is not None
                and any(
                    start > available
                    for start, available in zip(
                        sorted(initial.elements(), reverse=True), sorted(seeds, reverse=True), strict=False
                    )
                )
            )
        ):
            raise ValueError(f"GLM initial chunk exceeds or misaligns the available cached prefix: {path}")
        if not seed and seeds is not None and point["point_type"] == "prefill":
            requests = [(sum(parts), prefix) for parts, prefix in zip(expected, seeds, strict=True)]
            if not _glm_prefill_starts_match(chunks, initial, requests):
                raise ValueError(f"GLM prefill chunks cannot match each prompt to its available cached prefix: {path}")
    elif point["point_type"] == "prefill" and "repetition" in stage:
        requested = Counter((parts[-2] if len(parts) > 1 else 0, parts[-1]) for parts in expected)
        if len(chunks) != 1 or Counter(tuple(part) for part in chunks[0]) != requested:
            raise ValueError(f"GLM prefill chunks disagree with the recorded per-request prefix or new tokens: {path}")

    return bounds


def _glm_decode_context_possible(prompts: list[int], count: int, total: int, *, first_step: bool = False) -> bool:
    """Each of these distinct requests reads its prompt length or that length plus one."""
    return _glm_subset_sum_possible(prompts, count, total if first_step else total - count, total)


def _glm_subset_sum_possible(prompts: list[int], count: int, low: int, high: int) -> bool:
    if high < sum(prompts[:count]) or low > sum(prompts[-count:]):
        return False
    if count == len(prompts) or prompts[-1] - prompts[0] <= 1:
        return True
    if count == 1:
        return any(low <= prompt <= high for prompt in prompts)
    # Match subset sums on two halves of the producer's at-most-32-request batch.
    middle = len(prompts) // 2
    for left_count in range(max(0, count - (len(prompts) - middle)), min(count, middle) + 1):
        right = sorted(map(sum, combinations(prompts[middle:], count - left_count)))
        for left in combinations(prompts[:middle], left_count):
            subtotal = sum(left)
            position = bisect_left(right, low - subtotal)
            if position < len(right) and right[position] <= high - subtotal:
                return True
    return False


def _glm_observed_variances(fpm: dict, path: Path) -> None:
    """The scheduled metrics are native evidence. Older records can omit queue observations."""
    for name in ("scheduled_requests", "queued_requests"):
        if name == "queued_requests" and name not in fpm:
            continue
        metrics = fpm.get(name)
        if not isinstance(metrics, dict):
            raise ValueError(f"invalid GLM {name} observations: {path}")
        for count_key, field in (
            ("num_prefill_requests", "var_prefill_length"),
            ("num_decode_requests", "var_decode_kv_tokens"),
        ):
            if name == "queued_requests" and field not in metrics:
                continue
            count, value = metrics.get(count_key), metrics.get(field)
            if (
                type(value) not in (int, float)
                or not 0 <= value <= sys.float_info.max
                or (count_key in metrics and (type(count) is not int or count < 0 or (count <= 1 and value != 0)))
            ):
                raise ValueError(f"GLM {name}.{field} contradicts its request count or population variance: {path}")


def _glm_prompt_subsets(prompts: list[int], count: int) -> Iterable[tuple[int, ...]] | None:
    """Enumerate small subsets or at most three distinct lengths without assigning request identities."""
    if min(count, len(prompts) - count) <= 2:
        return combinations(prompts, count)
    sizes = Counter(prompts)
    if len(sizes) > 3:
        return None
    low, high = prompts[0], prompts[-1]
    middle = next((p for p in sizes if low < p < high), low)
    middle_count = sizes[middle] if low < middle < high else 0
    return (
        (low,) * (count - m - h) + (middle,) * m + (high,) * h
        for m in range(min(count, middle_count) + 1)
        for h in range(max(0, count - m - sizes[low]), min(count - m, sizes[high] if low != high else 0) + 1)
    )


def _glm_chunk_prompt_lengths(
    chunks: list[list[list[int]]], prompts: list[int], requests: list[tuple[int, int]] | None = None
) -> list[list[set[int]]]:
    """For each chunk, follow later continuations back from the completed prompt lengths they can reach."""
    available = Counter(prompts)
    lengths = {p: {p} for p in available}
    history = []
    for step in reversed(chunks):
        choices = [lengths[start + size] for start, size in step]
        history.append(choices)
        # No chunk can continue another chunk from the same dispatch.
        available.subtract(start + size for start, size in step)
        for start, size in step:
            if not available[start + size]:
                lengths.pop(start + size, None)
        for (start, _), destinations in zip(step, choices, strict=True):
            available[start] += 1
            lengths[start] = lengths.get(start, set()) | destinations
    history.reverse()
    initial = list(available.elements())
    if requests is None or all(start <= prefix or start >= end for start in initial for end, prefix in requests):
        return history

    # The reverse pass left the possible endpoints of each initial chunk. Bind each starting offset
    # to a distinct request that both reaches that endpoint and has enough cached tokens to start there.
    slots = list(range(len(requests)))
    eligible = [
        {slot for slot, (end, prefix) in enumerate(requests) if start <= prefix and end in lengths[start]}
        for start in initial
    ]
    possible = {}
    for i, start in enumerate(initial):
        if start not in possible:
            other = eligible[:i] + eligible[i + 1 :]
            possible[start] = {
                requests[slot][0]
                for slot in eligible[i]
                if _glm_matched_slots(other, slots[:slot] + slots[slot + 1 :]) == len(other)
            }
    for step, choices in zip(chunks, history, strict=True):
        for i, (start, _) in enumerate(step):
            choices[i] = choices[i] & possible[start]
        available.subtract(start for start, _ in step)
        for (start, n), group in zip(step, choices, strict=True):
            end = start + n
            possible[end] = possible[end] | group if available[end] else group
            available[end] += 1
    return history


def _glm_population_variance(lengths: Sequence[int]) -> float:
    n = len(lengths)
    return (n * sum(p * p for p in lengths) - sum(lengths) ** 2) / n**2


def _glm_bounded_prompt_subsets(prompts: list[int], count: int) -> Iterable[tuple[int, ...]] | None:
    limit = math.comb(MAX_BATCH, 2)
    if len(set(prompts)) == len(prompts):
        return combinations(prompts, count) if math.comb(len(prompts), count) <= limit else None

    def distinct(start: int, needed: int) -> Iterable[tuple[int, ...]]:
        if needed == 0:
            yield ()
            return
        for i in range(start, len(prompts) - needed + 1):
            if i == start or prompts[i] != prompts[i - 1]:
                for tail in distinct(i + 1, needed - 1):
                    yield (prompts[i], *tail)

    # Count each multiset of lengths once, even if many request slots have the same length.
    groups = list(islice(distinct(0, count), limit + 1))
    return groups if len(groups) <= limit else None


def _glm_prefill_subsets(
    prompts: list[int], choices: list[set[int]]
) -> tuple[list[int], list[int], Iterable[tuple[int, ...]] | None]:
    count = len(choices)
    known = [next(iter(group)) for group in choices if len(group) == 1]
    if count > len(prompts) or not Counter(known) <= Counter(prompts):
        return [], [], ()
    optional = sorted((Counter(prompts) - Counter(known)).elements()) if known else prompts
    groups = _glm_bounded_prompt_subsets(optional, count - len(known))
    if groups is None and any(group != choices[0] for group in choices[1:]):
        if _glm_matched_slots(choices, prompts) != count:
            return [], [], ()
        # Removing all slots of a length exposes the number of chunks that must use it.
        required = {
            p: count - _glm_matched_slots(choices, [other for other in prompts if other != p]) for p in set(prompts)
        }
        known = sorted(Counter(required).elements())
        optional = sorted((Counter(prompts) - Counter(required)).elements())
        groups = _glm_bounded_prompt_subsets(optional, count - len(known))
    return known, optional, groups


def _glm_matching_prefill_groups(
    groups: Iterable[tuple[int, ...]], known: list[int], choices: list[set[int]], variance: float
) -> Iterable[tuple[int, ...]]:
    for group in groups:
        if known:
            group = tuple(sorted((*group, *known)))
        if math.isclose(variance, _glm_population_variance(group), rel_tol=1e-9) and (
            _glm_matched_slots(choices, group) == len(choices)
        ):
            yield group


def _glm_variance_residue_fits(
    prompts: list[int], count: int, variance: float, total: int | None, advance: bool
) -> bool:
    # Translate and divide by the spacing to obtain integer values y. If their sum is s, then
    # n² * variance / spacing² = n * sum(y²) - s² is congruent to n*s - s² modulo 2*n.
    spacing = 1 if advance else math.gcd(*(p - prompts[0] for p in prompts)) or 1
    if total is None:
        sums = range(count)
    else:
        normalized, remainder = divmod(total - count * prompts[0], spacing)
        if remainder:
            return False
        sums = (normalized,)
    target = variance * count**2 / spacing**2
    period = 2 * count
    for subtotal in sums:
        residue = (count * subtotal - subtotal**2) % period
        below = residue + period * math.floor((target - residue) / period)
        if any(
            n >= 0 and math.isclose(variance, n * spacing**2 / count**2, rel_tol=1e-9) for n in (below, below + period)
        ):
            return True
    return False


def _glm_variance_possible(
    prompts: list[int],
    count: int,
    variance: float,
    *,
    total: int | None = None,
    advance: bool = False,
    choices: list[set[int]] | None = None,
) -> bool:
    """Prefill measures full prompts. Each decode request reads its prompt or one additional token."""
    if not 0 < count <= len(prompts):
        return False
    span = prompts[-1] - prompts[0] + int(advance)
    upper_bound = span**2 / 4
    if total is not None:
        upper_bound = (count * (prompts[-1] + int(advance)) - total) * (total - count * prompts[0]) / count**2
    if variance > upper_bound * (1 + 1e-9):
        return False
    if variance == 0:
        if total is None:
            return any(n >= count and all(p in group for group in choices or ()) for p, n in Counter(prompts).items())
        value, remainder = divmod(total, count)
        return remainder == 0 and prompts.count(value) + (prompts.count(value - 1) if advance else 0) >= count
    if count == 1:
        return False
    if choices:
        known, optional, groups = _glm_prefill_subsets(prompts, choices)
        if groups is not None:
            return any(_glm_matching_prefill_groups(groups, known, choices, variance))
    else:
        known, optional, groups = [], prompts, _glm_prompt_subsets(prompts, count)
    if groups is None:
        if not _glm_variance_residue_fits(prompts, count, variance, total, advance):
            return False
        # For a fixed mean the closest lengths form a consecutive group. A maximum takes
        # values from the two ends. Including both decode ages relaxes unknown advances.
        pool = sorted(optional + [p + 1 for p in optional]) if advance else optional
        k = count - len(known)
        # Slide the optional lengths past the fixed ones with exact integer moments.
        window = [*known, *pool[:k]]
        window_sum = sum(window)
        window_squares = sum(p * p for p in window)
        minimum = count * window_squares - window_sum**2
        for previous, following in zip(pool, pool[k:], strict=False):
            window_sum += following - previous
            window_squares += following**2 - previous**2
            minimum = min(minimum, count * window_squares - window_sum**2)
        low = minimum / count**2
        high = max(_glm_population_variance((*known, *pool[:i], *pool[len(pool) - (k - i) :])) for i in range(k + 1))
        if choices:
            # Population variance equals the sum of squared pairwise differences divided by count squared.
            # Each chunk's reachable endpoints bound those differences without enumerating request assignments.
            ranges = [(min(group), max(group)) for group in choices]
            min_pairs = max_pairs = 0
            for (lo1, hi1), (lo2, hi2) in combinations(ranges, 2):
                min_pairs += max(0, lo1 - hi2, lo2 - hi1) ** 2
                max_pairs += max(hi1 - lo2, hi2 - lo1) ** 2
            low = max(low, min_pairs / count**2)
            high = min(high, max_pairs / count**2)
        return (variance >= low or math.isclose(variance, low, rel_tol=1e-9)) and (
            variance <= high or math.isclose(variance, high, rel_tol=1e-9)
        )
    for group in groups:
        original = sum(group)
        observed_total = original if total is None else total
        advanced = observed_total - original
        if not 0 <= advanced <= (count if advance else 0):
            continue
        # Advancing a request of length p adds 2*p + 1 to the sum of squares.
        base = count * (sum(p * p for p in group) + advanced) - observed_total**2
        lower, upper = sum(group[:advanced]), sum(group[count - advanced :])
        if lower == upper:
            shifts = (lower,)
        elif len(set(group)) == 2:
            shifts = range(lower, upper + 1, group[-1] - group[0])
        elif min(advanced, count - advanced) <= 2:
            shifts = map(sum, combinations(group, advanced))
        elif count == len(prompts):
            # For a known full batch the reported variance determines the sum of the advanced prompts.
            target = (variance * count**2 - base) / (2 * count)
            margin = variance * 1e-9 * count
            nearby = range(max(lower, math.floor(target - margin) - 1), min(upper, math.ceil(target + margin) + 1) + 1)
            sums = [s for s in nearby if math.isclose(variance, (base + 2 * count * s) / count**2, rel_tol=1e-9)]
            if sums and _glm_subset_sum_possible(prompts, advanced, sums[0], sums[-1]):
                return True
            continue
        else:
            # Which requests advanced is also anonymous. Their smallest and largest sums bound the variance.
            low_var, high_var = ((base + 2 * count * s) / count**2 for s in (lower, upper))
            if low_var <= variance <= high_var or any(
                math.isclose(variance, v, rel_tol=1e-9) for v in (low_var, high_var)
            ):
                return True
            continue
        if any(math.isclose(variance, (base + 2 * count * shift) / count**2, rel_tol=1e-9) for shift in shifts):
            return True
    return False


def _glm_common_lengths(groups: set[tuple[int, ...]]) -> Counter[int]:
    common = Counter(next(iter(groups)))
    for group in groups:
        common &= Counter(group)
        if not common:
            break
    return common


def _glm_disjoint_prefill_groups_fit(population: Counter[int], candidates: list[set[tuple[int, ...]]]) -> bool:
    if any(not options for options in candidates):
        return False
    fixed = Counter(p for options in candidates if len(options) == 1 for p in next(iter(options)))
    if not fixed <= population:
        return False
    alternatives = [options for options in candidates if len(options) > 1]
    if not alternatives:
        return True
    available = population - fixed
    uniform: dict[int, list[set[int]]] = {}
    for options in alternatives:
        size = len(next(iter(options)))
        if all(group.count(group[0]) == size for group in options):
            uniform.setdefault(size, []).append({group[0] for group in options})
    for size, choices in uniform.items():
        # Each same-length group needs a whole bundle of copies, including when many lengths are eligible.
        bundles = [p for p, n in available.items() for _ in range(n // size)]
        if _glm_matched_slots(choices, bundles) < len(choices):
            return False
        if len(choices) == len(alternatives):
            return True

    # Small alternatives are checked first so a measured pair still constrains larger batches.
    remaining = {tuple(available.elements())}
    for options in sorted(alternatives, key=len):
        if len(remaining) * len(options) > math.comb(MAX_BATCH, 2):
            break
        following = set()
        for group in options:
            used = Counter(group)
            for unused in remaining:
                supply = Counter(unused)
                if used <= supply:
                    following.add(tuple((supply - used).elements()))
        if not following:
            return False
        remaining = following
    return True


def _glm_disjoint_prefill_forwards_fit(
    steps: list[tuple[list[list[int]], list[set[int]], float]],
    initial: Counter[int],
    population: Counter[int],
    groups: Callable[[int], set[tuple[int, ...]] | None],
) -> bool:
    limit = math.comb(MAX_BATCH, 2)
    batch = population.total()
    waiting = initial.copy()
    reached: dict[int, int] = {}
    selections = {0}
    for i, (chunks, _, _) in enumerate(steps):
        # A request can recur only along later chunks that reach its next start. Read all starts
        # before adding arrivals, and forget predecessors when the last request at an offset leaves.
        predecessors = [reached.get(start, 0) for start, _ in chunks]
        waiting.subtract(start for start, _ in chunks)
        for start, _ in chunks:
            if not waiting[start]:
                reached.pop(start, None)
        if 1 < len(chunks) < batch:
            forward = 1 << i
            overlaps = functools.reduce(int.__or__, predecessors)
            # Keep either the earlier measurements or this one with all earlier forwards that it
            # cannot share a request with. Every retained set is pairwise disjoint.
            following = {(chosen & ~overlaps) | forward for chosen in selections}
            following.update(chosen for chosen in selections if chosen & overlaps)
            if len(following) > limit:
                # Larger sets constrain more forwards. Dropping alternatives only weakens this check.
                following = set(sorted(following, key=lambda mask: (mask.bit_count(), mask), reverse=True)[:limit])
            selections = following
            predecessors = [mask | forward for mask in predecessors]
        for (start, size), mask in zip(chunks, predecessors, strict=True):
            end = start + size
            reached[end] = reached.get(end, 0) | mask
            waiting[end] += 1

    for chosen in selections:
        if chosen.bit_count() < 2:
            continue
        candidates = []
        while chosen:
            bit = chosen & -chosen
            if (options := groups(bit.bit_length() - 1)) is not None:
                candidates.append(options)
            chosen ^= bit
        if not _glm_disjoint_prefill_groups_fit(population, candidates):
            return False
    return True


def _glm_project_prefill_groups(
    groups: set[tuple[int, ...]], covered: list[set[int]], other: list[set[int]]
) -> set[tuple[int, ...]] | None:
    """Which full-prompt lengths could belong to the chunks covering this offset?"""
    if not other:
        return groups
    options = set()
    examined = 0
    for group in groups:
        subsets = _glm_bounded_prompt_subsets(list(group), len(covered))
        if subsets is None:
            return None
        lengths = Counter(group)
        for subset in subsets:
            examined += 1
            if examined > math.comb(MAX_BATCH, 2):
                return None
            if subset in options or _glm_matched_slots(covered, subset) != len(covered):
                continue
            remaining = list((lengths - Counter(subset)).elements())
            if _glm_matched_slots(other, remaining) == len(other):
                options.add(subset)
    return options


def _glm_measured_prefill_groups(
    population: Counter[int], choices: list[set[int]], variance: float
) -> tuple[list[int], set[tuple[int, ...]] | None]:
    if variance == 0:
        return [], {
            (p,) * len(choices)
            for p, n in population.items()
            if n >= len(choices) and all(p in group for group in choices)
        }
    pool = sorted((population & Counter(p for group in choices for p in group)).elements())
    known, _, subsets = _glm_prefill_subsets(pool, choices)
    return known, None if subsets is None else set(_glm_matching_prefill_groups(subsets, known, choices, variance))


def _glm_prefill_slot_lengths(options: set[tuple[int, ...]], choice: set[int], other: list[set[int]]) -> set[int]:
    if all(peer == choice for peer in other):
        return {p for group in options if all(p in choice for p in group) for p in group}
    projected = _glm_project_prefill_groups(options, [choice], other)
    return choice if projected is None else {p for (p,) in projected}


@dataclass
class _GlmPrefillOffset:
    sources: list[set[int]]
    targets: list[set[int]]
    edges: list[set[int]]
    parents: list[set[int]]
    arriving: dict[int, int]
    departing: dict[int, int]


def _glm_routed_prefill_variance_fits(
    choices: list[set[int]], variance: float, population: Counter[int], offsets: list[_GlmPrefillOffset]
) -> bool:
    """Each measured slot inherits and passes on its length through distinct requests at both offsets."""
    count = len(choices)
    directions: list[list[tuple[set[int], set[int]]]] = [[], []]
    covered: list[set[int]] = [set(), set()]
    next_exit = MAX_BATCH
    for offset in offsets:
        for side, (sources, edges, inside) in enumerate(
            ((offset.sources, offset.edges, offset.departing), (offset.targets, offset.parents, offset.arriving))
        ):
            if not inside:
                continue
            covered[side].update(inside.values())
            for lengths, candidates in zip(sources, edges, strict=True):
                reachable = set().union(*(choices[inside[k]] for k in candidates if k in inside))
                directions[side].append((lengths & reachable, {next_exit + k for k in candidates - inside.keys()}))
        next_exit += len(offset.sources)
    for routes, slots in zip(directions, covered, strict=True):
        if routes:
            routes.extend((group, set()) for j, group in enumerate(choices) if j not in slots)
    _, groups = _glm_measured_prefill_groups(population, choices, variance)
    budget = math.comb(MAX_BATCH, 2)

    def fits(group: tuple[int, ...]) -> bool:
        # This relaxation forgets which physical slot supplied a length, but still
        # reserves one distinct measured copy or one distinct outside exit per arrival.
        for routes in directions:
            copies = [exits | {j for j, p in enumerate(group) if p in allowed} for allowed, exits in routes]
            if len(_glm_slot_matching(copies)) != len(routes):
                return False
        remaining = Counter(group)
        order = sorted(range(count), key=lambda j: len(choices[j] & remaining.keys()))
        assigned: dict[int, int] = {}

        def place(index: int) -> bool:
            nonlocal budget
            unused = {p for p in remaining if remaining[p]}
            options = [{assigned[j]} if j in assigned else allowed & unused for j, allowed in enumerate(choices)]
            for offset in offsets:
                # If both sides touch this forward, they must use the same offset
                # matching. Other measured slots may belong to different offsets.
                left = [
                    options[offset.arriving[r]] if r in offset.arriving else src for r, src in enumerate(offset.sources)
                ]
                right = [
                    options[offset.departing[k]] if k in offset.departing else dst
                    for k, dst in enumerate(offset.targets)
                ]
                edges = [
                    {k for k in candidates if not source.isdisjoint(right[k])}
                    for source, candidates in zip(left, offset.edges, strict=True)
                ]
                if len(_glm_slot_matching(edges)) != len(left):
                    return False
            if index == count:
                return True
            j = order[index]
            available = sorted(options[j])
            for p in available:
                if len(available) > 1:
                    if not budget:
                        return True  # Still ambiguous within the bounded forward search.
                    budget -= 1
                assigned[j] = p
                remaining[p] -= 1
                possible = place(index + 1)
                remaining[p] += 1
                del assigned[j]
                if possible:
                    return True
            return False

        return place(0)

    if groups is not None:
        return any(fits(group) for group in groups)

    # An arrival whose reachable lengths all belong to a set must use one of
    # those lengths unless it takes an outside exit. Other arrivals can share
    # the same possible exit, but only one of them can actually depart there.
    pool = set.union(*choices)
    scopes = {frozenset(group) for routes in directions for group, _ in routes if group and group != pool}
    minimum = {}
    for scope in scopes:
        for routes in directions:
            restricted = [exits for group, exits in routes if group <= scope]
            needed = len(restricted) - len(_glm_slot_matching(restricted))
            if needed:
                minimum[scope] = max(needed, minimum.get(scope, 0))
    fixed = [{next(iter(scope))} for scope, n in minimum.items() if len(scope) == 1 for _ in range(n)]
    combined = fixed.copy()
    bounds_to_check = [combined]
    for scope, n in sorted(minimum.items(), key=lambda item: len(item[0])):
        if len(scope) > 1:
            # Disjoint demands need different copies. For overlapping length
            # sets, credit every copy that could already satisfy this demand.
            separate = fixed.copy()
            for required in (combined, separate):
                credited = sum(not scope.isdisjoint(group) for group in required)
                required.extend([set(scope)] * max(0, n - credited))
            bounds_to_check.append(separate)
    for required in bounds_to_check:
        if len(required) > count:
            return False
        bounds = required + [pool] * (count - len(required))
        _, narrow = _glm_measured_prefill_groups(population, bounds, variance)
        if narrow is not None:
            # The narrowed choices give a superset of every genuine assignment.
            return any(fits(group) for group in narrow)
        if not _glm_variance_possible(sorted(population.elements()), count, variance, choices=bounds):
            return False
    return True


def _glm_prefill_request_spans(
    steps: list[tuple[list[list[int]], list[set[int]], float]],
    domains: list[list[set[int]]],
    arrivals: dict[int, list[tuple[int, int]]],
    departures: dict[int, list[tuple[int, int]]],
    initial: Counter[int],
    population: Counter[int],
) -> tuple[list[list[int]], list[set[int]], list[range], list[list[int]]] | None:
    domains = [row.copy() for row in domains]
    previous = {}
    starts = {}
    stops = {}
    measured_offsets: dict[int, list[_GlmPrefillOffset]] = {}
    for offset in arrivals.keys() | departures.keys():
        incoming = arrivals.get(offset, [])
        outgoing = departures.get(offset, [])
        # Each visit to this offset has one source and one destination. A cached
        # start can supply any later chunk. A request may stop only at its full length.
        sources = [domains[i][j] for i, j in incoming] + [set(population)] * initial[offset]
        targets = [domains[i][j] for i, j in outgoing] + [{offset}] * population[offset]
        if len(sources) != len(targets):
            return None
        source_steps = [i for i, _ in incoming] + [-1] * initial[offset]
        target_steps = [i for i, _ in outgoing] + [len(steps)] * population[offset]
        edges = [
            {
                k
                for k, target in enumerate(targets)
                if source_steps[r] < target_steps[k] and not source.isdisjoint(target)
            }
            for r, source in enumerate(sources)
        ]
        supported = _glm_supported_slots(edges)
        if supported is None:
            return None
        parents: list[set[int]] = [set() for _ in targets]
        for r, options in enumerate(supported):
            for k in options:
                parents[k].add(r)
            if r < len(incoming):
                i, j = incoming[r]
                domains[i][j] = sources[r].intersection(set.union(*(targets[k] for k in options)))
                # Until the earliest possible departure this copy is distinct from
                # every other request. A completed prompt cannot be used again.
                stops[i, j] = min(target_steps[k] for k in options)
                if len(options) == 1 and (k := next(iter(options))) < len(outgoing):
                    previous[outgoing[k]] = incoming[r]
        for (i, j), origins in zip(outgoing, parents, strict=False):
            domains[i][j] = domains[i][j].intersection(set.union(*(sources[r] for r in origins)))
            starts[i, j] = 0 if all(r >= len(incoming) for r in origins) else i

        measured = {
            i
            for positions, owners, peers in ((outgoing, parents, sources), (incoming, supported, targets))
            for (i, j), candidates in zip(positions, owners, strict=False)
            if len(steps[i][0]) > 1 and any(not domains[i][j] <= peers[k] for k in candidates)
        }
        for i in measured:
            arriving = {r: j for r, (step, j) in enumerate(incoming) if step == i}
            departing = {k: j for k, (step, j) in enumerate(outgoing) if step == i}
            measured_offsets.setdefault(i, []).append(
                _GlmPrefillOffset(sources, targets, supported, parents, arriving, departing)
            )

    for i, offsets in measured_offsets.items():
        if not _glm_routed_prefill_variance_fits(domains[i], steps[i][2], population, offsets):
            return None

    lengths: list[set[int]] = []
    spans: list[range] = []
    forwards: list[list[int]] = []
    slots: list[list[int]] = []
    for i, (chunks, _, _) in enumerate(steps):
        active = []
        for j, choice in enumerate(domains[i]):
            if (parent := previous.get((i, j))) is None:
                request = len(lengths)
                lengths.append(choice)
                spans.append(range(starts[i, j], stops[i, j]))
                forwards.append([])
            else:
                h, k = parent
                request = slots[h][k]
                spans[request] = range(spans[request].start, stops[i, j])
                lengths[request] = lengths[request] & choice
            if not lengths[request]:
                return None
            if len(chunks) > 1:
                forwards[request].append(i)
            active.append(request)
        slots.append(active)
    return slots, lengths, spans, forwards


def _glm_linked_prefill_lengths_fit(
    steps: list[tuple[list[list[int]], list[set[int]], float]], initial: Counter[int], population: Counter[int]
) -> bool:
    """A request with a known continuation keeps its prompt length across those forwards."""
    arrivals: dict[int, list[tuple[int, int]]] = {}
    departures: dict[int, list[tuple[int, int]]] = {}
    for i, (chunks, _, _) in enumerate(steps):
        for slot, (start, size) in enumerate(chunks):
            departures.setdefault(start, []).append((i, slot))
            arrivals.setdefault(start + size, []).append((i, slot))

    pool = list(population.elements())

    @functools.lru_cache(maxsize=MAX_BATCH)
    def available_lengths(choices: tuple[frozenset[int], ...]) -> list[set[int]] | None:
        supported = _glm_supported_slots([{k for k, p in enumerate(pool) if p in group} for group in choices])
        return None if supported is None else [{pool[k] for k in options} for options in supported]

    def available(request: int, p: int) -> bool:
        return all(occupied[i][p] < population[p] for i in spans[request])

    def reserve(request: int, p: int, count: int) -> None:
        for i in spans[request]:
            occupied[i][p] += count

    domains = [choices for _, choices, _ in steps]
    while True:
        runs = _glm_prefill_request_spans(steps, domains, arrivals, departures, initial, population)
        if runs is None:
            return False
        slots, lengths, spans, forwards = runs
        for i, active in enumerate(slots):
            if len(active) == 1:
                continue
            row = [lengths[r] for r in active]
            _, options = _glm_measured_prefill_groups(population, row, steps[i][2])
            if options == set():
                return False
            if options is not None:
                # Slots with the same domain are interchangeable within this measurement.
                projected = {}
                for j, r in enumerate(active):
                    if len(row[j]) > 1:
                        key = frozenset(row[j])
                        if key not in projected:
                            projected[key] = _glm_prefill_slot_lengths(options, row[j], row[:j] + row[j + 1 :])
                        lengths[r] = projected[key]

        # Overlapping chains occupy distinct requests even when their measurements
        # only narrow them to several lengths sharing a limited number of copies.
        live: list[list[int]] = [[] for _ in steps]
        for request, span in enumerate(spans):
            for i in span:
                live[i].append(request)
        for active in live:
            choices = tuple(frozenset(lengths[r]) for r in active)
            possible_lengths = available_lengths(choices)
            if possible_lengths is None:
                return False
            for r, options in zip(active, possible_lengths, strict=True):
                lengths[r] = options

        narrowed = [[lengths[r] for r in active] for active in slots]
        if narrowed == domains:
            break
        # Each pass removes lengths. A newly forced length can identify the next chunk
        # at a shared offset, including after an intervening singleton forward.
        domains = narrowed

    @functools.lru_cache(maxsize=MAX_BATCH)
    def groups(i: int) -> set[tuple[int, ...]] | None:
        return _glm_measured_prefill_groups(population, [lengths[r] for r in slots[i]], steps[i][2])[1]

    if not _glm_disjoint_prefill_forwards_fit(steps, initial, population, groups):
        return False

    occupied: list[Counter[int]] = [Counter() for _ in steps]
    for request, choices in enumerate(lengths):
        if len(choices) == 1:
            reserve(request, next(iter(choices)), 1)

    assigned: dict[int, set[int]] = {}

    def possible(request: int) -> set[int]:
        choices = lengths[request]
        for i in forwards[request]:
            if (options := groups(i)) is not None:
                other = [assigned.get(r, lengths[r]) for r in slots[i] if r != request]
                choices = _glm_prefill_slot_lengths(options, choices, other)
                if not choices:
                    break
        return choices

    # Only requests shared by measurements still need a joint assignment. Each
    # measured component has its own search budget and uses the remaining prompt copies.
    pending = {r for r in range(len(lengths)) if len(lengths[r]) > 1 and len(forwards[r]) > 1}
    while pending:
        component = [pending.pop()]
        for request in component:
            for i in forwards[request]:
                neighbours = pending.intersection(slots[i])
                component.extend(neighbours)
                pending.difference_update(neighbours)
        component.sort(key=lambda r: len(possible(r)))
        remaining = math.comb(MAX_BATCH, 2)

        def fits(index: int) -> bool:
            nonlocal remaining
            if index == len(component):
                return True
            request = component[index]
            for p in possible(request):
                if not remaining:
                    return True  # The larger anonymous component remains ambiguous.
                remaining -= 1
                if not available(request, p):
                    continue
                assigned[request] = {p}
                reserve(request, p, 1)
                compatible = fits(index + 1)
                reserve(request, p, -1)
                if compatible:
                    return True
            assigned.pop(request, None)
            return False

        if not fits(0):
            return False
        assigned.clear()
    return True


def _glm_continuing_prefill_variances_fit(
    steps: list[tuple[list[list[int]], list[set[int]], float]],
    initial: Counter[int],
    measured: Callable[[int], tuple[Counter[int], set[tuple[int, ...]] | None]],
) -> bool:
    waiting = initial.copy()
    remaining = Counter(start for chunks, _, _ in steps for start, _ in chunks)
    # Keep only earlier forwards that every request waiting at an offset is known to have taken.
    # For each such forward retain the chunk slots that could have reached this offset.
    earlier: dict[int, dict[int, set[int]]] = {}
    ranges: dict[int, tuple[float, float]] = {}
    survivors: dict[int, tuple[list[set[int]], set[tuple[int, ...]]]] = {}

    def continuing_groups(i: int) -> set[tuple[int, ...]] | None:
        return survivors[i][1] if i in survivors else measured(i)[1]

    for index, (chunks, choices, variance) in enumerate(steps):
        remaining.subtract(start for start, _ in chunks)
        ends = [start + width for start, width in chunks]
        # A chunk can finish at another request's continuation offset. Reserve only lengths
        # forced by its reachable prompts or by too few later starts for all arrivals to continue.
        finished = Counter(end for end, lengths in zip(ends, choices, strict=True) if lengths == {end})
        for end, count in Counter(ends).items():
            if count > remaining[end]:
                finished[end] = max(finished[end], count - remaining[end])
        parents = [earlier.get(start, {}) for start, _ in chunks]
        same = {i for i in set(parents[0]).intersection(*parents[1:]) if len(steps[i][0]) == len(chunks)}
        if same:
            low = min(variance, *(ranges[i][0] for i in same))
            high = max(variance, *(ranges[i][1] for i in same))
            # Both independent Welford measurements can differ from the same true variance by 1e-9.
            if not math.isclose(low, high, rel_tol=2e-9):
                return False
            for i in same:
                ranges[i] = low, high
            if finished:
                ranges[index] = low, high
        else:
            ranges[index] = variance, variance

        origins = set().union(*parents) - same
        if origins:
            _, current = measured(index)
            if current is not None:
                previous = {i: groups for i in origins if (groups := continuing_groups(i)) is not None}
                origins_for_chunk = [
                    {
                        i: (slots, steps[i][1], survivors[i][0] if i in survivors else [])
                        for i, slots in route.items()
                        if i in previous
                    }
                    for route in parents
                ]
                if not _glm_prefill_origins_fit(current, choices, origins_for_chunk, previous):
                    return False

        waiting.subtract(start for start, _ in chunks)
        for slot, (end, route) in enumerate(zip(ends, parents, strict=True)):
            lineage = route if same and not finished else {**route, index: {slot}}
            if waiting[end]:
                old = earlier.get(end, {})
                lineage = {i: old[i] | lineage[i] for i in old.keys() & lineage.keys()}
            earlier[end] = lineage
            waiting[end] += 1
        earlier = {end: sources for end, sources in earlier.items() if waiting[end] and remaining[end] and sources}

        # Earlier forwards that now cover the same live offsets remain together in every later chunk.
        # When their sizes and possible prompt lengths agree, one representative can carry both variance extrema.
        offsets: dict[int, list[int]] = {}
        for end, sources in earlier.items():
            for i in sources:
                offsets.setdefault(i, []).append(end)
        if finished and index in offsets and (groups := measured(index)[1]) is not None:
            reserved = [
                {j for j, end in enumerate(ends) if end == p and p in choices[j]} for p in sorted(finished.elements())
            ]
            survivors[index] = (
                reserved,
                {tuple((counts - finished).elements()) for counts in map(Counter, groups) if finished <= counts},
            )
        peers = {}
        for i, live in offsets.items():
            peers.setdefault((tuple(live), len(steps[i][0])), []).append(i)
        redundant = set()
        for candidates in peers.values():
            if len(candidates) > 1:
                observed = {}
                for i in candidates:
                    groups = continuing_groups(i)
                    lengths = None if groups is None else frozenset(groups)
                    # Equal-length slots may be reordered between forwards. Compare the choices
                    # and live destinations of each slot without assigning request identities.
                    live = offsets[i]
                    reserved = survivors[i][0] if i in survivors else []
                    slots = Counter(
                        (
                            frozenset(choice),
                            tuple(end for end in live if j in earlier[end][i]),
                            tuple(k for k, allowed in enumerate(reserved) if j in allowed),
                        )
                        for j, choice in enumerate(steps[i][1])
                    )
                    representative = observed.setdefault((lengths, frozenset(slots.items())), i)
                    if representative != i:
                        low, high = ranges[representative]
                        ranges[representative] = min(low, ranges[i][0]), max(high, ranges[i][1])
                        redundant.add(i)
        if redundant:
            for sources in earlier.values():
                for i in sources.keys() & redundant:
                    del sources[i]
    return True


def _glm_prefill_origin_matcher(
    groups: list[Counter[int]],
    origin: list[set[int]],
    reserved: list[set[int]],
    routes: list[set[int]],
) -> Callable[[tuple[int, ...]], bool]:
    """Can the shared lengths and their earlier peers occupy distinct slots in one measured group?"""
    slots = range(len(origin))
    restricted = bool(reserved) or (
        any(len(route) < len(slots) for route in routes) and any(c != origin[0] for c in origin)
    )
    by_length = {p: {j for j in slots if p in origin[j]} for p in set.union(*origin)} if restricted else {}
    budget = math.comb(MAX_BATCH, 2)

    @functools.lru_cache(maxsize=MAX_BATCH)
    def fits(selected: tuple[int, ...]) -> bool:
        nonlocal budget
        shared = Counter(selected)
        for group in groups:
            if shared <= group:
                if not restricted or not budget:
                    return True
                budget -= 1
                # Mark the copies used by the continuations. The other measured lengths and
                # the guaranteed completions must still fit in the unoccupied origin slots.
                assigned = [route & by_length[p] for route, p in zip(routes, selected, strict=True)]
                other = [by_length[p] for p in (group - shared).elements()]
                if _glm_matched_slots(assigned + other + reserved, slots) == len(slots):
                    return True
        return False

    return fits


def _glm_prefill_origins_fit(
    current: set[tuple[int, ...]],
    choices: list[set[int]],
    parents: list[dict[int, tuple[set[int], list[set[int]], list[set[int]]]]],
    previous: dict[int, set[tuple[int, ...]]],
) -> bool:
    """Each continuing chunk keeps one prompt length across all the earlier forwards it must have taken."""
    limit = math.comb(MAX_BATCH, 2)
    constraints = []
    eligible = choices.copy()
    current_lengths = {p for group in current for p in group}
    for origin, groups in previous.items():
        slots = [i for i, sources in enumerate(parents) if origin in sources]
        covered = [choices[i] for i in slots]
        other = [group for group, sources in zip(choices, parents, strict=True) if origin not in sources]
        selected = _glm_project_prefill_groups(current, covered, other)
        prior = list(map(Counter, groups))
        if (
            selected is not None
            and len(selected) * len(prior) <= limit
            and not any(Counter(part) <= whole for whole in prior for part in selected)
        ):
            return False
        routes = [parents[i][origin][0] for i in slots]
        _, origin_choices, reserved = parents[slots[0]][origin]
        fits = _glm_prefill_origin_matcher(prior, origin_choices, reserved, routes)
        constraints.append((slots, fits))
        allowed = {p for group in groups for p in group}
        for i, route in zip(slots, routes, strict=True):
            reachable = set().union(*(origin_choices[j] for j in route))
            eligible[i] = eligible[i] & allowed & reachable & current_lengths
        if len(slots) == 1:
            (i,) = slots
            eligible[i] = {p for p in eligible[i] if fits((p,))}
    if not constraints:
        return True

    # A length that occurs once in the current multiset can serve only one of its chunks.
    examined = 0
    for group in current:
        if _glm_matched_slots(eligible, group) != len(eligible):
            continue
        if all(len(slots) == 1 for slots, _ in constraints):
            return True
        lengths = Counter(group)
        for assignment in product(*(choice & lengths.keys() for choice in eligible)):
            examined += 1
            if examined > limit:
                return True  # Larger anonymous assignments remain ambiguous.
            if Counter(assignment) != lengths:
                continue
            if all(fits(tuple(assignment[i] for i in slots)) for slots, fits in constraints):
                return True
    return False


def _glm_distinct_slots(
    slots: list[int], count: int, identity: Callable[[int], tuple[int, int]], start: int = 0
) -> Iterable[tuple[int, ...]]:
    """Choose one representative per multiset. Callers keep interchangeable slots adjacent."""
    if not count:
        yield ()
    elif len(slots) - start == count:
        yield tuple(slots[start:])
    else:
        for i in range(start, len(slots) - count + 1):
            if i == start or identity(slots[i]) != identity(slots[i - 1]):
                for rest in _glm_distinct_slots(slots, count - 1, identity, i + 1):
                    yield (slots[i], *rest)


def _glm_prefill_history_fits(
    steps: list[tuple[list[list[int]], list[set[int]], float]], requests: list[tuple[int, int]]
) -> bool:
    # A forward's variance couples all its reachable prompt lengths. Disjoint sets have no
    # request in common, even when their chunks visit the same offset in different forwards.
    groups = {prompt: prompt for prompt, _ in requests}
    count = len(groups)
    for _, choices, _ in steps:
        touched = {groups[p] for group in choices for p in group}
        if len(touched) == count:
            return _glm_prefill_group_history_fits(steps, requests)
        if len(touched) > 1:
            representative = min(touched)
            groups = {p: representative if group in touched else group for p, group in groups.items()}
            count -= len(touched) - 1

    by_group = {group: [] for group in groups.values()}
    for step in steps:
        by_group[groups[next(iter(step[1][0]))]].append(step)
    return all(
        _glm_prefill_group_history_fits(part, [request for request in requests if groups[request[0]] == group])
        for group, part in by_group.items()
    )


def _glm_prefill_group_history_fits(
    steps: list[tuple[list[list[int]], list[set[int]], float]], requests: list[tuple[int, int]]
) -> bool:
    exact = _glm_trace_prefill_history(steps, requests)
    if exact is not None:
        return exact

    # Flow conservation determines the occupied offsets before the first forward, even without request IDs.
    population = Counter(prompt for prompt, _ in requests)
    initial = population.copy()
    for chunks, _, _ in steps:
        initial.update(start for start, _ in chunks)
        initial.subtract(start + size for start, size in chunks)
    if any(n < 0 for n in initial.values()) or not _glm_linked_prefill_lengths_fit(steps, initial, population):
        return False
    waiting: dict[int, list[int]] = {}
    for slot, start in enumerate(initial.elements()):
        waiting.setdefault(start, []).append(slot)
    groups = list(range(len(requests)))

    def join(slots: list[int]) -> None:
        linked = {groups[i] for i in slots}
        if len(linked) > 1:
            representative = min(linked)
            groups[:] = [representative if g in linked else g for g in groups]

    used = set()
    forwards = []
    for chunks, choices, _ in steps:
        for start, count in Counter(start for start, _ in chunks).items():
            waiting_here = waiting.get(start, [])
            if len(waiting_here) < count:
                return False
            if not used.isdisjoint(waiting_here):
                # Any waiting request can continue the earlier history. A fresh start at this offset
                # is also interchangeable with those requests until the forward consumes all of them.
                join(waiting_here)
                used.update(waiting_here)
        active = [waiting[start].pop() for start, _ in chunks]
        used.update(active)
        for (start, size), slot in zip(chunks, active, strict=True):
            waiting.setdefault(start + size, []).append(slot)
        # A chunk with a known final length contributes a constant to both measured moments.
        join([i for i, lengths in zip(active, choices, strict=True) if len(lengths) > 1])
        forwards.append(active)

    if len(set(groups)) == 1:
        return True
    for group in set(groups):
        part = []
        fixed = {}
        for (chunks, choices, variance), active in zip(steps, forwards, strict=True):
            own = [j for j, i in enumerate(active) if groups[i] == group]
            if not own:
                continue
            possible = [choices[j] for j in own]
            if len(own) != len(active):
                if all(len(lengths) == 1 for lengths in possible):
                    variance = _glm_population_variance([next(iter(lengths)) for lengths in possible])
                else:
                    fixed[len(part)] = [next(iter(choices[j])) for j in range(len(active)) if j not in own]
            part.append(([chunks[j] for j in own], possible, variance))
        if part:
            local = []
            for end, slots in waiting.items():
                count = sum(groups[i] == group for i in slots)
                # Equal terminal lengths can have different stored prefixes. Give this part the most
                # permissive eligible copies; a refusal then holds under every global allocation.
                peers = sorted((item for item in requests if item[0] == end), reverse=True)
                local.extend(peers[:count])
            if _glm_trace_prefill_history(part, local, fixed) is False:
                return False
    return True


def _glm_trace_prefill_history(
    steps: list[tuple[list[list[int]], list[set[int]], float]],
    requests: list[tuple[int, int]],
    fixed: dict[int, list[int]] | None = None,
) -> bool | None:
    """Trace complete prompts back to their cached prefixes, returning None when ownership is ambiguous."""
    requests = sorted(requests)
    prompts, prefixes = zip(*requests, strict=True)
    peers: dict[tuple[int, int], list[int]] = {}
    for i, request in enumerate(requests):
        peers.setdefault(request, []).append(i)

    def rewind(state: tuple[int, ...], before: list[int], move: int, active: tuple[int, ...]):
        if move == len(moves):
            yield active, before
            return
        (end, start), count = moves[move]
        # Only offsets present before rewinding this forward can supply its chunks.
        slots = [i for i, offset in enumerate(state) if offset == end and before[i] == end]
        for selected in _glm_distinct_slots(slots, count, requests.__getitem__):
            for i in selected:
                before[i] = start
            yield from rewind(state, before, move + 1, active + selected)
            for i in selected:
                before[i] = end

    positions = {prompts}
    alternatives = math.comb(MAX_BATCH, 2) - 1
    skipped = 0
    for index in reversed(range(len(steps))):
        chunks, _, variance = steps[index]
        # Identical chunks have no order within a forward. Choose all requests taking the same move together.
        moves = list(Counter((start + size, start) for start, size in chunks).items())
        needed = Counter(start + size for start, size in chunks)

        following = set()
        for state in positions:
            if not needed <= Counter(state):
                continue
            for active, before in rewind(state, list(state), 0, ()):
                lengths = [prompts[i] for i in active]
                if fixed:
                    lengths.extend(fixed.get(index, ()))
                if math.isclose(variance, _glm_population_variance(lengths), rel_tol=1e-9):
                    predecessor = tuple(p for group in peers.values() for p in sorted(before[i] for i in group))
                    if predecessor not in following:
                        following.add(predecessor)
                        if len(following) > alternatives + 1:
                            return None
                        continue
                # Cap unsuccessful work across the history even when most choices fail the variance.
                skipped += 1
                if skipped > math.comb(MAX_BATCH, 2):
                    return None
        if not following:
            return False
        positions = following
        # Only distinct predecessors compatible with the measurement cost an alternative.
        alternatives -= len(following) - 1
    return any(all(start <= prefix for start, prefix in zip(state, prefixes, strict=True)) for state in positions)


def _glm_prefill_partition_error(
    steps: list[tuple[list[list[int]], list[set[int]], float]],
    prompts: list[int],
    requests: list[tuple[int, int]] | None = None,
) -> str | None:
    """Check distinct prompts at each offset and their lengths across continuing chunks."""
    if len(steps) <= 1:
        return None
    population = Counter(prompts)
    maximum = len(prompts) * _glm_population_variance(prompts)
    # Flow conservation fixes how many requests started at each offset, including initial cache hits.
    initial = population.copy()
    for chunks, _, _ in steps:
        initial.update(start for start, _ in chunks)
        initial.subtract(start + n for start, n in chunks)
    initial = +initial
    seed_limits: dict[int, list[tuple[Counter[int], int]]] = {}
    if requests and any(prefix < max(initial) for _, prefix in requests):
        _, parents, origins, routes = _glm_prefill_routes([step[0] for step in steps], initial)
        for limit in {prefix for _, prefix in requests if prefix < max(initial)}:
            longer = Counter(end for end, prefix in requests if prefix > limit)
            sources = {i: n for i, (start, n) in enumerate(initial.items()) if start <= limit}
            eligible_starts = {start for start in initial if start <= limit}
            counts = {}
            for i, nodes in enumerate(routes):
                at = tuple(sorted(nodes))
                if at not in counts:
                    # A single route needs reachability only. Its recorded origins already answer that query.
                    if len(nodes) == 1:
                        counts[at] = int(not origins[nodes[0]].isdisjoint(eligible_starts))
                    else:
                        counts[at] = _glm_prefill_route_count(parents, sources.copy(), nodes)
                if counts[at] < len(nodes):
                    seed_limits.setdefault(i, []).append((longer, counts[at]))

    def fits_prefixes(step: int, group: Counter[int]) -> bool:
        # A forward can contain only as many short-seeded requests as its incoming routes could carry.
        return all((group - longer).total() <= capacity for longer, capacity in seed_limits.get(step, ()))

    @functools.lru_cache(maxsize=MAX_BATCH)
    def measured(step: int) -> tuple[Counter[int], set[tuple[int, ...]] | None]:
        _, choices, variance = steps[step]
        known, possible = _glm_measured_prefill_groups(population, choices, variance)
        if possible is None:
            return (Counter(known), None) if fits_prefixes(step, Counter(known)) else (Counter(), set())
        if seed_limits:
            possible = {group for group in possible if fits_prefixes(step, Counter(group))}
        return _glm_common_lengths(possible) if possible else Counter(), possible

    if any(measured(i)[1] == set() for i in seed_limits):
        return "GLM rejected prefill variances cannot match the recorded cached prefixes"

    def fits(active: dict[int, set[int]]) -> bool:
        if sum(map(len, active.values())) > len(prompts):
            return False
        if all(len(steps[i][0]) == 1 for i in active):
            # Each complete singleton has zero variance. Assign each one a distinct reachable prompt.
            choices = [{group[0] for group in measured(i)[1] or ()} for i in active]
            return _glm_matched_slots(choices, prompts) == len(choices)
        # Only a complete forward contributes its measured sum of squared deviations to this bound.
        observed = math.fsum(len(slots) * steps[i][2] for i, slots in active.items() if len(slots) == len(steps[i][1]))
        if observed > maximum and not math.isclose(observed, maximum, rel_tol=1e-9):
            return False
        required: Counter[int] = Counter()
        candidates = []
        for i, slots in active.items():
            _, choices, _ = steps[i]
            covered = [choices[j] for j in slots]
            other = [group for j, group in enumerate(choices) if j not in slots]
            minimum, full = measured(i)
            options = None if full is None else _glm_project_prefill_groups(full, covered, other)
            if options is None:
                # An unexamined population can still require more copies than the other chunks can take.
                outside = Counter(p for group in other for p in group)
                singletons = Counter(next(iter(group)) for group in covered if len(group) == 1)
                required.update(singletons | (minimum - outside))
            elif options:
                required.update(_glm_common_lengths(options))
                candidates.append(options)
            else:
                return False
        return required <= population and _glm_disjoint_prefill_groups_fit(population, candidates)

    starts: dict[int, list[tuple[int, int]]] = {}
    ends: dict[int, list[tuple[int, int]]] = {}
    for i, (chunks, _, _) in enumerate(steps):
        for slot, (start, size) in enumerate(chunks):
            chunk = (i, slot)
            starts.setdefault(start, []).append(chunk)
            ends.setdefault(start + size, []).append(chunk)
    active: dict[int, set[int]] = {}
    for offset in sorted(starts.keys() | ends.keys()):
        if len(active) > 1 and not fits(active):
            return "GLM rejected prefill variances require the same prompt twice at one offset"
        # Half-open chunk intervals allow a request to resume exactly at its previous end.
        for i, slot in ends.get(offset, ()):
            active[i].remove(slot)
            if not active[i]:
                del active[i]
        for i, slot in starts.get(offset, ()):
            active.setdefault(i, set()).add(slot)
    if not _glm_continuing_prefill_variances_fit(steps, initial, measured):
        return "GLM rejected prefill variances contradict the prompt lengths of continuing chunks"
    return None


def _glm_decode_slots_after(
    available: Counter[tuple[int, int]],
    population: Counter[int],
    count: int,
    observed: dict | None,
    *,
    first_age: int,
    read_slots: list[list[tuple[set[int], set[int]]]] | None = None,
) -> Counter[tuple[int, int]] | None:
    """Consume distinct first or second reads, retaining all possibilities allowed by the observations."""
    contexts: Counter[int] = Counter()
    for (prompt, advance), n in available.items():
        contexts[prompt + advance] += n
    slots = contexts.total()
    if count > slots:
        return None
    lower = Counter({p: max(0, count - (slots - n)) for p, n in contexts.items()})
    upper = Counter({p: min(n, count) for p, n in contexts.items()})
    if observed is not None:
        lengths = sorted(contexts.elements())
        total, variance = observed["sum_decode_kv_tokens"], observed["var_decode_kv_tokens"]
        groups = _glm_prompt_subsets(lengths, count)
        if groups is not None:
            # These two moments determine the context histogram for up to three lengths,
            # including all first/second steps of a balanced decode batch.
            matched = False
            for group in groups:
                if sum(group) == total and math.isclose(_glm_population_variance(group), variance, rel_tol=1e-9):
                    frequencies = Counter(group)
                    lower = lower & frequencies if matched else frequencies
                    upper = upper | frequencies if matched else frequencies
                    matched = True
            if not matched:
                return None
        elif not _glm_variance_possible(lengths, count, variance, total=total):
            return None
    if read_slots is not None:
        # Every feasible histogram contains the lower counts. The remaining slots can use
        # any context whose upper count exceeds its lower count.
        choices = [{p} for p in lower.elements()] + [set(upper - lower)] * (count - lower.total())
        read_slots.append(
            [
                (
                    {p for p, age in available if age == 0 and p in group},
                    {p for p, age in available if age == 1 and p + 1 in group},
                )
                for group in choices
            ]
        )
    # A first and a second decode can have the same context. Preserve either assignment
    # unless the recorded output forces consumption of that particular state.
    following = available.copy()
    for (prompt, advance), n in available.items():
        context = prompt + advance
        following[prompt, advance] -= max(0, lower[context] - (contexts[context] - n))
        if advance == first_age:
            following[prompt, 1 - first_age] += min(n, upper[context])
    return Counter({state: min(n, population[state[0]]) for state, n in following.items() if n > 0})


def _glm_decode_successors_fit(reads: list[tuple[int, dict | None]], population: Counter[int]) -> bool:
    # At the end all requests have finished. An earlier first read can use only a request whose
    # second read was possible in a strictly later output, including any unobserved mixed decodes.
    available = Counter({(p, 1): n for p, n in population.items()})
    for count, observed in reversed(reads):
        following = _glm_decode_slots_after(available, population, count, observed, first_age=1)
        if following is None:
            return False
        available = following
    return True


def _glm_decode_reads_have_partners(read_slots: list[list[tuple[set[int], set[int]]]]) -> bool:
    """Every first read needs a distinct later second read of the same prompt length, and vice versa."""
    partners: list[set[int]] = []
    earlier: list[set[int]] = []
    for step in read_slots:
        for _, second in step:
            candidates = {i for i, first in enumerate(earlier) if not first.isdisjoint(second)}
            for i in candidates:
                partners[i].add(len(partners))
            partners.append(candidates)
        earlier.extend(first for first, _ in step)
    # Any real assignment pairs all slots. Anonymous overlapping contexts can admit other matchings.
    return _glm_matched_slots(partners, range(len(partners))) == len(partners)


def _glm_balanced_decode_extremes(count: int, observed: dict, low: int) -> tuple[int, int] | None:
    # Balanced prompts read low, low+1 or low+2 tokens. The two moments fix all three counts.
    excess = observed["sum_decode_kv_tokens"] - count * low
    for highest in range(max(0, excess - count), min(count, excess // 2) + 1):
        variance = (count * (excess + 2 * highest) - excess**2) / count**2
        if math.isclose(variance, observed["var_decode_kv_tokens"], rel_tol=1e-9):
            return count - excess + highest, highest
    return None


def _glm_balanced_decode_reads_fit(reads: list[tuple[int, dict | None, int, int]], low: int) -> bool:
    """Follow first and second read counts for the two prompt lengths. Requests of one length are interchangeable."""
    states = {(0, 0, 0, 0)}
    for count, observed, short_ready, long_ready in reads:
        extremes = _glm_balanced_decode_extremes(count, observed, low) if observed is not None else None
        if observed is not None and extremes is None:
            return False
        following = set()
        for first_short, second_short, first_long, second_long in states:
            new_short, old_short = short_ready - first_short, first_short - second_short
            new_long, old_long = long_ready - first_long, first_long - second_long
            # Short first reads and long second reads have unique contexts. In a mixed step both are unknown.
            short_counts = (
                (extremes[0],)
                if extremes
                else range(max(0, count - old_short - new_long - old_long), min(count, new_short) + 1)
            )
            for short in short_counts:
                left = count - short
                long_counts = (
                    (extremes[1],) if extremes else range(max(0, left - old_short - new_long), min(left, old_long) + 1)
                )
                for long in long_counts:
                    if short > new_short or long > old_long:
                        continue
                    middle = left - long
                    # The middle context can be a short second read or a long first read. Only earlier steps
                    # can supply the first read of a request that finishes in this step.
                    for second in range(max(0, middle - new_long), min(middle, old_short) + 1):
                        following.add(
                            (
                                first_short + short,
                                second_short + second,
                                first_long + middle - second,
                                second_long + long,
                            )
                        )
        if not following:
            return False
        states = following
    return True


def _glm_completed_prompts(
    chunks: list[list[list[int]]], lengths_by_chunk: list[list[set[int]]], population: Counter[int]
) -> list[Counter[int]]:
    """Upper bound on completed prompts of each length after each preparation forward."""
    waiting = population.copy()
    limits = [population.copy()]
    for step in reversed(chunks):
        # A completed prompt stays at its terminal offset. Later departures need requests that
        # have not finished, and the arrivals in that same forward cannot supply those departures.
        waiting.subtract(start + n for start, n in step)
        limits.append(limits[-1] & waiting)
        waiting.update(start for start, _ in step)
    limits.reverse()

    limits[0] = Counter()
    for i, (step, choices) in enumerate(zip(chunks, lengths_by_chunk, strict=True)):
        ends = (start + n for start, n in step)
        arrivals = Counter(end for end, possible in zip(ends, choices, strict=True) if end in possible)
        limits[i + 1] &= limits[i] + arrivals
    return limits


def _glm_decode_member_range(values: list[int], count: int, total: int) -> range:
    # Any member and its count - 1 partners must reach total, even with the largest or smallest partners.
    partners = count - 1
    return range(total - sum(values[len(values) - partners :]), total - sum(values[:partners]) + 1)


def _glm_split_decode_sum_possible(values: list[int], count: int, total: int) -> bool:
    """Bound the sum for every number of selected contexts above the largest gap in sorted values."""
    if not count or count == len(values):
        return total == (sum(values) if count else 0)
    split = max(range(1, len(values)), key=lambda i: values[i] - values[i - 1])
    low, high = values[:split], values[split:]
    for n in range(max(0, count - len(high)), min(count, len(low)) + 1):
        m = count - n
        if sum(low[:n]) + sum(high[:m]) <= total <= sum(low[len(low) - n :]) + sum(high[len(high) - m :]):
            return True
    return False


def _glm_unbalanced_decode_reads_fit(reads: list[tuple[int, dict | None, Counter[int]]], prompts: list[int]) -> bool:
    """Keep first and second reads on the same request across small unbalanced dispatches."""
    prompts = sorted(prompts)
    slots: dict[int, list[int]] = {}
    for i, prompt in enumerate(prompts):
        slots.setdefault(prompt, []).append(i)
    states = {(0,) * len(prompts)}
    uncertain = set()
    for count, observed, ready in reads:
        prepared = [i for p, group in slots.items() for i in group[: ready[p]]]
        allowed_contexts = None
        if observed is not None:
            # One context's squared distance from the mean is at most (count - 1) times
            # the population variance. In particular, zero variance fixes every read.
            total = observed["sum_decode_kv_tokens"]
            max_squared = count**2 * (count - 1) * observed["var_decode_kv_tokens"]
            allowed_contexts = {
                p + age
                for p in slots
                for age in (0, 1)
                if (squared := (count * (p + age) - total) ** 2) <= max_squared
                or math.isclose(squared, max_squared, rel_tol=1e-9)
            }
        possible = {
            p
            for p in slots
            if ready[p] and (allowed_contexts is None or p in allowed_contexts or p + 1 in allowed_contexts)
        }
        if uncertain.isdisjoint(possible):
            following = _glm_decode_step_states(states, prepared, slots, prompts, count, observed, allowed_contexts)
            if following is not None:
                if not following:
                    return False
                states = following
                continue

        # This forward exceeded the search bound or can use a request with unknown age. Only those
        # requests lose their exact history. Disjoint later reads still start from their known ages.
        uncertain.update(possible)
        if len(uncertain) == len(slots):
            return True
        states = {tuple(0 if p in uncertain else a for p, a in zip(prompts, ages, strict=True)) for ages in states}
    return True


def _glm_decode_step_states(
    states: set[tuple[int, ...]],
    prepared: list[int],
    slots: dict[int, list[int]],
    prompts: list[int],
    count: int,
    observed: dict | None,
    allowed_contexts: set[int] | None,
) -> set[tuple[int, ...]] | None:
    following = set()
    examined = 0
    for ages in states:
        eligible = [
            i
            for i in prepared
            if ages[i] < 2 and (allowed_contexts is None or prompts[i] + ages[i] in allowed_contexts)
        ]
        if len(eligible) < count:
            continue
        required = ()
        if observed is not None:
            total = observed["sum_decode_kv_tokens"]
            values = sorted(prompts[i] + ages[i] for i in eligible)
            if not sum(values[:count]) <= total <= sum(values[-count:]):
                continue
            if count < len(values):
                # Both the selected and unselected slots have a known sum. At an extremum
                # only ties can belong to either set, and their request ages still matter.
                read = _glm_decode_member_range(values, count, total)
                unused = _glm_decode_member_range(values, len(values) - count, sum(values) - total)
                if math.comb(len(values), count) > math.comb(MAX_BATCH, 2):
                    # An isolated outlier can leave a hole between the minimum and maximum attainable sums.
                    read, unused = {v for v in values if v in read}, {v for v in values if v in unused}
                    for value in set(values):
                        others = values.copy()
                        others.remove(value)
                        if not _glm_split_decode_sum_possible(others, count - 1, total - value):
                            read.discard(value)
                        if not _glm_split_decode_sum_possible(others, count, total):
                            unused.discard(value)
                required = tuple(i for i in eligible if prompts[i] + ages[i] not in unused)
                if len(required) > count or any(prompts[i] + ages[i] not in read for i in required):
                    continue
                eligible = [i for i in eligible if prompts[i] + ages[i] in read and prompts[i] + ages[i] in unused]
        for selected in _glm_distinct_slots(eligible, count - len(required), lambda i: (prompts[i], ages[i])):
            active = required + selected
            examined += 1
            if examined > math.comb(MAX_BATCH, 2):
                return None
            if observed is not None:
                contexts = [prompts[i] + ages[i] for i in active]
                if sum(contexts) != observed["sum_decode_kv_tokens"] or not math.isclose(
                    _glm_population_variance(contexts), observed["var_decode_kv_tokens"], rel_tol=1e-9
                ):
                    continue
            after = list(ages)
            for i in active:
                after[i] += 1
            # Ready counts refer to the earliest slots of each length. Keep progressed peers first.
            following.add(
                tuple(age for group in slots.values() for age in sorted((after[i] for i in group), reverse=True))
            )
    return following


def _glm_decode_steps_fit(
    stage: dict,
    counts: list[int],
    prompts: list[int],
    lengths_by_chunk: list[list[set[int]]],
    completed_prompts: list[int],
    offset: int,
    *,
    completed: list[Counter[int]] | None = None,
) -> bool:
    """Bound the first and second decodes available at each actual dispatch in this alignment."""
    population = Counter(prompts)
    if completed is None:
        completed = _glm_completed_prompts(stage["prefill_chunks"], lengths_by_chunk, population)
    consumed = 0
    prepared = 0
    available: Counter[tuple[int, int]] = Counter()
    reads = []
    read_slots = [] if prompts[-1] - prompts[0] > 1 else None
    pure = {f["benchmark_sample"]["forward_index"] - offset: f["scheduled_requests"] for f in stage["fpms"]}
    for output, tokens in enumerate(counts):
        observed = pure.get(output)
        step = [] if observed is not None else stage["prefill_chunks"][prepared]
        ready = completed[prepared]
        count = tokens - sum(n for _, n in step)
        if count + consumed > 2 * min(ready.total(), completed_prompts[prepared]):
            return False
        consumed += count
        if count:
            reads.append((count, observed, ready))
            following = _glm_decode_slots_after(
                available, population, count, observed, first_age=0, read_slots=read_slots
            )
            if following is None:
                return False
            available = following
        if observed is None:
            prepared += 1
            for end, n in (completed[prepared] - ready).items():
                available[end, 0] += n
    if not _glm_decode_successors_fit([(count, observed) for count, observed, _ in reads], population):
        return False
    if read_slots is None:
        low = prompts[0]
        return _glm_balanced_decode_reads_fit([(n, obs, ready[low], ready[low + 1]) for n, obs, ready in reads], low)
    return _glm_decode_reads_have_partners(read_slots) and _glm_unbalanced_decode_reads_fit(reads, prompts)


def _validate_glm_rejected_outputs(
    stage: dict,
    path: Path,
    point: dict,
    counts: list[int],
    chunks: list[tuple[int, int]],
    specs: list[list[int]],
    seeds: list[int] | None = None,
) -> set[int | None]:
    """Match the producer's ordered FPMs and prefill chunks to the same positive scheduler outputs."""
    events = []
    decode = point["point_type"] == "decode"
    prompts = sorted(sum(parts) for parts in specs)
    population = Counter(prompts)
    requests = [(sum(parts), prefix) for parts, prefix in zip(specs, seeds, strict=True)] if seeds is not None else None
    lengths_by_chunk = _glm_chunk_prompt_lengths(stage["prefill_chunks"], prompts, requests)
    if any(not group for step in lengths_by_chunk for group in step):
        raise ValueError(f"GLM rejected chunks cannot reach their prompts from the recorded cached prefixes: {path}")
    available_contexts = Counter(p + step for p in prompts for step in (0, 1)) if decode else Counter()
    remaining = 2 * point["batch_size"]
    if decode and sum(counts) - sum(low for low, _ in chunks) != remaining:
        raise ValueError(
            f"GLM rejected decode must contain two decode tokens per request across all dispatches: {path}"
        )
    if not isinstance(stage.get("fpms"), list):
        raise ValueError(f"invalid GLM rejected forwards: {path}")
    all_advanced = False
    prefill_steps = []
    for index, fpm in enumerate(stage["fpms"]):
        scheduled = fpm.get("scheduled_requests") if isinstance(fpm, dict) else None
        if not isinstance(scheduled, dict):
            raise ValueError(f"GLM rejected forward lacks its scheduled requests: {path}")
        prefills, decodes, fresh = (
            scheduled.get(k) for k in ("num_prefill_requests", "num_decode_requests", "sum_prefill_tokens")
        )
        if (
            any(type(n) is not int or n < 0 for n in (prefills, decodes, fresh))
            or not 0 < prefills + decodes <= point["batch_size"]
            or (prefills == 0) != decode
            or (fresh == 0) != decode
        ):
            raise ValueError(f"GLM rejected forward contradicts its recorded phase or scheduled requests: {path}")
        _glm_observed_variances(fpm, path)
        remaining -= decodes
        if decode:
            if remaining < 0:
                raise ValueError(f"GLM rejected forward contradicts its request count: {path}")
            # Each request gets two pure or mixed decode steps, reading p or p+1 cached tokens.
            context = scheduled.get("sum_decode_kv_tokens")
            if type(context) is not int:
                raise ValueError(f"GLM rejected decode context contradicts the recorded prompts: {path}")
            # When all reads are visible, the final forward can contain only terminal (p+1) reads.
            terminal = all_advanced or remaining == 0
            base_total = context - decodes if terminal else context
            if not _glm_decode_context_possible(prompts, decodes, base_total, first_step=terminal):
                raise ValueError(f"GLM rejected decode context contradicts the recorded prompts: {path}")
            if not _glm_variance_possible(
                prompts, decodes, scheduled["var_decode_kv_tokens"], total=base_total, advance=not terminal
            ):
                raise ValueError(f"GLM rejected decode variance contradicts its recorded prompts and context: {path}")
            # After a full-batch decode, every request that can still run is on its second decode step.
            all_advanced = all_advanced or decodes == len(prompts)
            if prompts[0] == prompts[-1]:
                advanced = context - decodes * prompts[0]
                available_contexts[prompts[0]] -= decodes - advanced
                available_contexts[prompts[0] + 1] -= advanced
            elif decodes == 1:
                available_contexts[context] -= 1
            elif decodes == len(prompts) and context in (sum(prompts), sum(prompts) + decodes):
                offset = int(context != sum(prompts))
                available_contexts.subtract(p + offset for p in prompts)
            if any(value < 0 for value in available_contexts.values()):
                raise ValueError(f"GLM rejected decode contexts contradict the remaining request steps: {path}")
        else:
            # _glm_start_repetition sets max_tokens=1 for prefill. Each request finishes with its first sampled token.
            if decodes:
                raise ValueError(f"GLM discarded one-token prefill contains decode requests: {path}")
            choices = lengths_by_chunk[index]
            possible = Counter(p for group in choices for p in group) & population
            variance = scheduled["var_prefill_length"]
            if not _glm_variance_possible(sorted(possible.elements()), prefills, variance, choices=choices):
                raise ValueError(f"GLM rejected prefill variance contradicts the recorded prompt lengths: {path}")
            prefill_steps.append((stage["prefill_chunks"][index], choices, variance))
        tokens = fresh + decodes
        sample = fpm.get("benchmark_sample")
        graph = sample.get("cudagraph") if isinstance(sample, dict) else None
        if graph is not None and (
            not isinstance(graph, dict) or graph.get("status") not in ("observed", "unavailable")
        ):
            raise ValueError(f"invalid GLM rejected forward graph observation: {path}")
        observed = graph if graph is not None and graph["status"] == "observed" else None
        if graph is not None and observed is None and any(graph.get(key) is not None for key in _DISPATCH_FIELDS):
            raise ValueError(f"GLM unavailable rejected forward dispatch contains observed values: {path}")
        if observed is not None and (not _valid_dispatch(observed) or observed["num_unpadded_tokens"] != tokens):
            raise ValueError(f"GLM rejected forward contradicts its dispatch or scheduled token count: {path}")
        forward = sample.get("forward_index") if isinstance(sample, dict) else None
        events.append((tokens, graph, forward))
    if decode and remaining == 0:
        # Every request reads p and p+1 once. Mixed forwards omit their decode observations.
        metrics = [fpm["scheduled_requests"] for fpm in stage["fpms"]]
        if sum(m["sum_decode_kv_tokens"] for m in metrics) != 2 * sum(prompts) + len(prompts):
            raise ValueError(f"GLM rejected decode contexts contradict the two reads of each prompt: {path}")
        # Subtract the reported means exactly. Apply the Welford tolerance only to the within-forward variances.
        expected = sum(p**2 + (p + 1) ** 2 for p in prompts) - sum(
            Fraction(m["sum_decode_kv_tokens"] ** 2, m["num_decode_requests"]) for m in metrics
        )
        observed = math.fsum(m["num_decode_requests"] * m["var_decode_kv_tokens"] for m in metrics)
        if not math.isclose(observed, expected, rel_tol=1e-9):
            raise ValueError(f"GLM rejected decode variance contradicts the two context reads of each prompt: {path}")
        if any(type(forward) is not int for _, _, forward in events) and not _glm_decode_successors_fit(
            [(m["num_decode_requests"], m) for m in metrics], population
        ):
            raise ValueError(f"GLM rejected decode contexts lack their later scheduler steps: {path}")
    receipts = stage["dispatches"]
    last_full = max((i for i, (tokens, _, _) in enumerate(events) if tokens == len(prompts)), default=-1)
    completed = _glm_completed_prompts(stage["prefill_chunks"], lengths_by_chunk, population) if decode else []
    completed_prompts = [ready.total() for ready in completed]

    def matches(event: int, output: int) -> bool:
        if event >= len(events):
            return False
        tokens, graph, _ = events[event]
        if counts[output] != tokens:
            return False
        if decode and tokens > completed_prompts[output - event]:
            return False
        # A later full batch needs every request alive. Earlier decodes, or a first pure forward after
        # preparation without mixed decodes, contain only first reads. The final output contains only second reads.
        terminal = output == len(counts) - 1
        if decode and (
            terminal
            or event < last_full
            or (event == 0 and all(count == low for count, (low, _) in zip(counts[:output], chunks, strict=False)))
        ):
            scheduled = stage["fpms"][event]["scheduled_requests"]
            context = scheduled["sum_decode_kv_tokens"] - (tokens if terminal else 0)
            if not _glm_decode_context_possible(
                prompts, tokens, context, first_step=True
            ) or not _glm_variance_possible(prompts, tokens, scheduled["var_decode_kv_tokens"], total=context):
                return False
        if graph is None:
            return True
        receipt = receipts[output]
        if graph["status"] == "unavailable":
            return receipt is None
        return receipt is not None and _same_glm_dispatch(graph, receipt)

    if not decode:
        # A one-token prefill request has one FPM for every positive scheduler output.
        indices = {forward - i for i, (_, _, forward) in enumerate(events) if type(forward) is int}
        if (
            len(events) != len(counts)
            or any(not matches(i, i) for i in range(len(counts)))
            or (len(indices) > 1 or any(start < 0 for start in indices))
        ):
            raise ValueError(f"GLM rejected prefill forward contradicts its dispatch: {path}")
        if error := _glm_prefill_partition_error(prefill_steps, prompts, requests):
            raise ValueError(f"{error}: {path}")
        if requests is not None and not _glm_prefill_history_fits(prefill_steps, requests):
            raise ValueError(f"GLM rejected prefill variances cannot match one chunk history per request: {path}")
        return indices or {None}

    # Each positive output is either a prefill/mixed step (one chunk list), or pure decode
    # (one FPM). Equal token counts can make the ordering ambiguous, especially with a missing receipt.
    positions = {(0, None)}
    for output, count in enumerate(counts):
        following = set()
        for chunk, offset in positions:
            event = output - chunk
            if matches(event, output):
                forward = events[event][2]
                base = forward - output if type(forward) is int else offset
                if (base is None or base >= 0) and (offset is None or base == offset):
                    following.add((chunk, base))
            if (
                chunk < len(chunks)
                and chunks[chunk][0] <= count <= chunks[chunk][1]
                and count - chunks[chunk][0] <= completed_prompts[chunk]
            ):
                following.add((chunk + 1, offset))
        positions = following
    starts = {offset for chunk, offset in positions if chunk == len(chunks)}
    if len(counts) != len(chunks) + len(events) or not starts:
        raise ValueError(
            f"GLM rejected decode forwards or chunks contradict their dispatches or scheduled token counts: {path}"
        )
    if all(type(forward) is int for _, _, forward in events):
        starts = {
            offset
            for offset in starts
            if _glm_decode_steps_fit(
                stage, counts, prompts, lengths_by_chunk, completed_prompts, offset or 0, completed=completed
            )
        }
        if not starts:
            raise ValueError(
                f"GLM rejected decode variance or context contradicts the recorded scheduler steps: {path}"
            )
    return starts


def _glm_rejection_reason(attempt: dict, point: dict) -> str | None:
    """Replay the sealed scheduler's rejection of real-KV forwards in its original order."""
    forwards = attempt["fpms"]
    prefill = point["point_type"] == "prefill"
    wanted = 1 if prefill else 2
    if len(forwards) != wanted:
        return f"recorded {len(forwards)} native FPMs, expected {wanted}"
    last = forwards[-1]["scheduled_requests"]
    if last.get("num_prefill_requests" if prefill else "num_decode_requests") != point["batch_size"]:
        return "measured_batch_size_mismatch"
    if prefill:
        if last.get("sum_prefill_tokens") != point["total_prefill_tokens"]:
            return "measured_prefill_tokens_mismatch"
        if type(last.get("sum_prefill_kv_tokens")) is not int or last["sum_prefill_kv_tokens"] < 0:
            raise ValueError("GLM rejected forward lacks its measured prefill KV token count")
        if last["sum_prefill_kv_tokens"] != point["total_kv_read_tokens"]:
            return "measured_kv_read_mismatch"
        if last["num_decode_requests"]:
            return "measured prefill step is mixed with decode"
    else:
        if type(last.get("sum_decode_kv_tokens")) is not int or last["sum_decode_kv_tokens"] < 0:
            raise ValueError("GLM rejected forward lacks its measured decode context")
        if last["sum_decode_kv_tokens"] != point["total_kv_read_tokens"]:
            return "measured_decode_context_mismatch"
        first = forwards[0]["scheduled_requests"]
        if type(first.get("sum_decode_kv_tokens")) is not int or first["sum_decode_kv_tokens"] < 0:
            raise ValueError("GLM rejected forward lacks its first decode context")
        if (
            first.get("num_decode_requests") != point["batch_size"]
            or first.get("sum_decode_kv_tokens") != point["total_kv_read_tokens"] - point["batch_size"]
        ):
            return "first decode step is not the all-B lockstep step"
    if any(receipt is None for receipt in attempt["dispatches"][-wanted:]):
        return "missing actual graph dispatch receipt"
    return None


def _glm_discarded_forwards(
    attempt: dict, point: dict, rank: object, path: Path
) -> list[tuple[int, float | None, float, str]]:
    """Collect each discarded model-runner output in its rank's sequence and monotonic clock."""
    benchmark_id = point["benchmark_id"]
    error = f"native GLM-5.3-Flash result lacks valid repetition_evidence for benchmark_id={benchmark_id}"
    observations = []
    for step, fpm in enumerate(attempt.get("fpms", [])):
        sample = fpm.get("benchmark_sample")
        if not (
            isinstance(sample, dict)
            and {"dp_rank", "counter_id", "wall_time"} <= fpm.keys()
            and {"forward_index", "sample_index", "timing", "cudagraph"} <= sample.keys()
            and isinstance(sample["timing"], dict)
            and "start_monotonic" in sample["timing"]
        ):
            raise ValueError(f"{error}: discarded forward lacks its recorded identity or timing: {path}")
        if (
            not _same(fpm["dp_rank"], rank)
            or not _same(fpm["counter_id"], benchmark_id)
            or not _same(sample["sample_index"], step)
            or type(sample["forward_index"]) is not int
            or not isinstance(sample["cudagraph"], dict)
        ):
            raise ValueError(f"{error}: discarded forward disagrees with its rank, point or sample index: {path}")
        wall = fpm["wall_time"]
        if type(wall) not in (int, float) or not 0 <= wall <= sys.float_info.max:
            raise ValueError(f"{error}: discarded forward lacks a valid wall time: {path}")
        timing = sample["timing"]
        start, completion = _forward_interval(timing, wall)
        if start is None and (timing["basis"] != "schedule_to_output" or wall != 0):
            raise ValueError(f"{error}: discarded forward lacks the clock required by its measured interval: {path}")
        if timing["basis"] == "inter_output" and (point["point_type"] == "prefill" or step == 0):
            raise ValueError(f"{error}: discarded forward has an invalid timing basis for its phase or step: {path}")
        observations.append((sample["forward_index"], start, completion, timing["basis"]))
    return observations


def _validate_glm_repetitions(
    record: dict[str, Any],
    row: dict[str, Any],
    rank: object,
    producer: dict[str, Any],
    path: Path,
    previous: tuple[int, float] = (-1, -math.inf),
    block: int | None = None,
    *,
    balanced_decode: bool = False,
    context_limit: int | None = None,
) -> tuple[int, float]:
    """Verify the accepted forwards and match the measured forwards to the saved rank samples."""
    point = row["point"]
    repetitions = record.get("repetitions")
    warmups, measured = producer["warmup_repeats"], producer["measurement_repeats"]
    error = f"native GLM-5.3-Flash result lacks valid repetition_evidence for benchmark_id={point['benchmark_id']}"
    if (
        record.get("point_type") != point.get("point_type")
        or not isinstance(repetitions, list)
        or len(repetitions) != warmups + measured
    ):
        raise ValueError(f"{error}: expected {warmups} warmups and {measured} measurements: {path}")
    retained = row.get("fpms")
    measurement = (
        retained[0].get("benchmark_measurement")
        if isinstance(retained, list) and len(retained) == 1 and isinstance(retained[0], dict)
        else None
    )
    raw = measurement.get("raw_fpms") if isinstance(measurement, dict) else None
    if not isinstance(raw, list) or len(raw) != measured:
        raise ValueError(f"{error}: expected {measured} saved raw samples: {path}")
    scheduled = _expected_scheduled(point)
    steps = [scheduled]
    if point["point_type"] == "decode":
        # The first decode advances every request by one token before the measured step.
        steps.insert(0, {**scheduled, "sum_decode_kv_tokens": scheduled["sum_decode_kv_tokens"] - point["batch_size"]})
    seed = record.get("seed", {})
    if not isinstance(seed, dict):
        raise ValueError(f"{error}: invalid prefix seed evidence: {path}")
    try:
        expected_specs, seeds = _glm_request_lengths(record, point, seed, block, path, balanced_decode, context_limit)
    except ValueError as cause:
        raise ValueError(f"{error}: {cause}") from cause
    # The writer skips the seed stage when no request has a prefix to seed.
    start = seed.get("started_unix_ns")
    if "started_unix_ns" in seed and (type(start) is not int or start <= 0):
        raise ValueError(f"{error}: invalid prefix seed start: {path}")
    if seeds and any(seeds):
        end = seed.get("completed_unix_ns")
        if (
            not {"lengths", "specs", "request_ids", "prefill_chunks"} <= seed.keys()
            or start is None
            or type(end) is not int
            or end < start
        ):
            raise ValueError(f"{error}: positive prefix seed lacks its recorded requests or completion: {path}")
    if "prefill_chunks" in seed or "completed_unix_ns" in seed:
        if seeds is not None and not any(seeds):
            raise ValueError(f"{error}: zero-length prefix seed claims a completed preparation stage: {path}")
        _validate_glm_chunks(seed, path, point, expected=expected_specs, seed=True, seeds=seeds)
    rejected = record.get("rejected_repetitions", [])
    if not isinstance(rejected, list) or any(not isinstance(attempt, dict) for attempt in rejected):
        raise ValueError(f"{error}: invalid rejected repetitions: {path}")
    if len(rejected) > _GLM_MAX_REJECTED_REPETITIONS:
        raise ValueError(
            f"{error}: exceeds the producer limit of {_GLM_MAX_REJECTED_REPETITIONS} rejected repetitions: {path}"
        )
    discarded_forwards = {}
    for attempt in rejected:
        if not isinstance(attempt.get("rejection_reason"), str) or not attempt["rejection_reason"].strip():
            raise ValueError(f"{error}: discarded attempt lacks its rejection reason: {path}")
        counts = _glm_scheduled_counts(attempt, path)
        _glm_attempt_specs(attempt, point, expected_specs, seed, seeds, path)
        chunks = _validate_glm_chunks(
            attempt, path, point, counts=counts, expected=expected_specs, seeds=seeds, block=block
        )
        starts = _validate_glm_rejected_outputs(attempt, path, point, counts, chunks, expected_specs, seeds)
        attempt_id = attempt.get("attempt")
        if type(attempt_id) is not int or attempt_id < 0 or attempt_id in discarded_forwards:
            raise ValueError(f"{error}: invalid or duplicate rejected attempt ID: {path}")
        if attempt["rejection_reason"] != _glm_rejection_reason(attempt, point):
            raise ValueError(f"{error}: the recorded forwards do not support the rejection reason: {path}")
        discarded_forwards[attempt_id] = (starts, len(counts), _glm_discarded_forwards(attempt, point, rank, path))
    previous_forward, previous_output = previous
    last_dispatch = previous_forward
    # The GLM scheduler drains the preceding attempt before starting the next one.
    previous_attempt = -1
    variance_field = "var_decode_kv_tokens" if point["point_type"] == "decode" else "var_prefill_length"
    # The producer fixes each request length for the point. Advancing every decode by one preserves variance.
    variance = statistics.pvariance(sum(parts) for parts in expected_specs)
    for index, repetition in enumerate(repetitions):
        role = "warmup" if index < warmups else "measurement"
        if (
            not isinstance(repetition, dict)
            or not _same(repetition.get("repetition"), index)
            or repetition.get("role") != role
            or type(repetition.get("attempt")) is not int
            or repetition["attempt"] <= previous_attempt
            or repetition["attempt"] in discarded_forwards
            or "rejection_reason" in repetition
        ):
            raise ValueError(f"{error}: invalid accepted {role} at repetition {index}: {path}")
        for attempt_id in sorted(discarded_forwards):
            if previous_attempt < attempt_id < repetition["attempt"]:
                starts, count, observations = discarded_forwards[attempt_id]
                # A discarded decode can include preparation before, between, or after its observed forwards.
                # Keep the earliest feasible full dispatch interval when equal counts leave its position ambiguous.
                if None in starts:
                    last_dispatch += count
                else:
                    first = min((index for index in starts if index > last_dispatch), default=None)
                    if first is None:
                        raise ValueError(
                            f"{error}: repeated or unordered discarded forward or preparation dispatch: {path}"
                        )
                    last_dispatch = first + count - 1
                for forward, start, completion, basis in observations:
                    overlaps = start is not None and start < previous_output
                    if basis == "inter_output" and (
                        overlaps
                        or (
                            forward == previous_forward + 1
                            and math.isfinite(previous_output)
                            and start != previous_output
                        )
                    ):
                        raise ValueError(
                            f"{error}: discarded inter-output interval disagrees with the preceding output: {path}"
                        )
                    if forward <= previous_forward:
                        raise ValueError(f"{error}: repeated or unordered discarded forward: {path}")
                    if completion < previous_output:
                        raise ValueError(f"{error}: discarded completion precedes an earlier forward: {path}")
                    if overlaps:
                        raise ValueError(f"{error}: discarded forward starts before the preceding output: {path}")
                    previous_forward, previous_output = forward, completion
        previous_attempt = repetition["attempt"]
        fpms = repetition.get("fpms")
        if not isinstance(fpms, list) or len(fpms) != len(steps):
            raise ValueError(f"{error}: missing or invalid forward for {role} {index}: {path}")
        dispatches = repetition.get("dispatches")
        if (
            not isinstance(dispatches, list)
            or len(dispatches) < len(steps)
            or (point["point_type"] == "prefill" and len(dispatches) != len(steps))
        ):
            raise ValueError(f"{error}: missing dispatch receipt for {role} {index}: {path}")
        # Earlier dispatches can build the prefix. Only the final ones are the forwards of this repetition.
        receipts = dispatches[-len(steps) :]
        counts = _glm_scheduled_counts(repetition, path)
        chunk_counts = counts
        if point["point_type"] == "decode":
            chunk_counts = chunk_counts[: -len(steps)]
            if not chunk_counts:
                raise ValueError(f"{error}: seeded decode lacks a preparation dispatch for the uncached suffix: {path}")
        _glm_attempt_specs(repetition, point, expected_specs, seed, seeds, path)
        _validate_glm_chunks(
            repetition, path, point, counts=chunk_counts, expected=expected_specs, seeds=seeds, block=block
        )
        for step, (fpm, expected) in enumerate(zip(fpms, steps, strict=True)):
            if (
                not isinstance(fpm, dict)
                or not _same(fpm.get("dp_rank"), rank)
                or not _same(fpm.get("counter_id"), point["benchmark_id"])
                or type(fpm.get("wall_time")) not in {int, float}
                or not 0 < fpm["wall_time"] <= sys.float_info.max
                or not isinstance(fpm.get("scheduled_requests"), dict)
                or any(not _same(fpm["scheduled_requests"].get(key), value) for key, value in expected.items())
            ):
                raise ValueError(f"{error}: missing or invalid forward for {role} {index}: {path}")
            _glm_observed_variances(fpm, path)
            observed = fpm["scheduled_requests"][variance_field]
            if not math.isclose(observed, variance, rel_tol=1e-9):
                raise ValueError(f"{error}: {variance_field} contradicts the recorded per-request lengths: {path}")
            if index == len(repetitions) - 1 and step == len(steps) - 1:
                _glm_observed_variances(retained[0], path)
                for group in ("scheduled_requests", "queued_requests"):
                    saved, last = retained[0].get(group, {}), fpm.get(group, {})
                    for field in ("var_prefill_length", "var_decode_kv_tokens"):
                        if field in saved and field in last and not _same(saved[field], last[field]):
                            raise ValueError(f"{error}: retained {field} differs from the final measurement: {path}")
            sample = fpm.get("benchmark_sample")
            forward = sample.get("forward_index") if isinstance(sample, dict) else None
            if type(forward) is not int or forward <= previous_forward or not _same(sample.get("sample_index"), step):
                raise ValueError(f"{error}: missing, repeated or unordered forward at repetition {index}: {path}")
            if step == 0 and forward - last_dispatch <= len(dispatches) - len(steps):
                raise ValueError(f"{error}: forward indices do not account for the preparation dispatches: {path}")
            if step and forward != previous_forward + 1:
                raise ValueError(f"{error}: lockstep decode forwards must have consecutive indices: {path}")
            if index >= warmups and step == len(steps) - 1:
                position = index - warmups
                expected_raw = {**fpm, "benchmark_sample": {**sample, "sample_index": position}}
                if json.dumps(raw[position], sort_keys=True) != json.dumps(expected_raw, sort_keys=True):
                    raise ValueError(f"{error}: measurement {position} differs from its saved raw sample: {path}")
            basis, graph, _ = _observed_forward(sample, fpm["wall_time"], glm=True, path=path)
            timing = sample["timing"]
            if not step and timing["start_monotonic"] < previous_output:
                raise ValueError(f"{error}: accepted forward starts before the preceding output: {path}")
            if step and timing["start_monotonic"] != previous_output:
                raise ValueError(f"{error}: inter-output interval must start at the preceding output: {path}")
            previous_output = timing["end_monotonic"]
            receipt = receipts[step]
            if (
                basis != ("schedule_to_output" if step == 0 else "inter_output")
                or not isinstance(receipt, dict)
                or not _same_glm_dispatch(graph, receipt)
            ):
                raise ValueError(f"{error}: invalid timing basis or dispatch receipt for {role} {index}: {path}")
            # Only newly scheduled tokens reach the GPU. The first decode step and the steady step each
            # schedule one token per request, independent of the amount of prefix KV they read.
            tokens = expected["sum_prefill_tokens"] + expected["num_decode_requests"]
            if graph["num_unpadded_tokens"] != tokens or (counts[step - len(steps)] != tokens):
                raise ValueError(
                    f"{error}: dispatch differs from the scheduled token count {tokens} for {role} {index}: {path}"
                )
            previous_forward = forward
            last_dispatch = forward
    # Attempt IDs include every rejection.
    if previous_attempt + 1 - len(repetitions) > _GLM_MAX_REJECTED_REPETITIONS:
        raise ValueError(
            f"{error}: exceeds the producer limit of {_GLM_MAX_REJECTED_REPETITIONS} rejected repetitions: {path}"
        )
    if (
        "rejected_repetitions" not in record
        or previous_attempt != len(repetitions) + len(discarded_forwards) - 1
        or any(attempt > previous_attempt for attempt in discarded_forwards)
    ):
        raise ValueError(f"{error}: the complete attempt history must end at the last accepted repetition: {path}")
    return previous_forward, previous_output


def _validate_glm_provenance(
    cell: FPMCell,
    payload: dict[str, Any],
    path: Path,
    *,
    producer_digests: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Require the evidence that the GLM-5.3-Flash vLLM producer writes beside its graph-timed measurements.

    The producer builds every prefix and decode state from seeded tokens through vLLM's own scheduler, repeats each
    point and keeps the evidence of the repetitions in a sidecar file next to the artifact. Its ``producer`` record
    must equal the record of the supported producer (``_glm_producer_record``). A refusal names the first item that is
    absent or malformed. ``producer_digests``, the two digests of the cell's producer receipt, replace the two digests
    of that record. The digest of a row whose benchmark_id is an integer (and not a bool) must be that of the sidecar
    line with that benchmark_id; a row with any other ID is left to the check of the row IDs. The seeded input must be
    the record of a generator version that this collector can draw. The caller has already checked that
    the rows are mappings with mapping points.
    """

    def lacks(field: str) -> ValueError:
        return ValueError(f"native GLM-5.3-Flash result lacks valid {field}: {path}")

    if payload.get("execution_identity") != dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True)):
        raise lacks("execution_identity")
    evidence = payload.get("input_provenance")
    if not isinstance(evidence, dict):
        raise lacks("input_provenance")
    if not _same(evidence.get("source"), "seeded_tokens"):
        raise lacks("input_provenance.source")
    if evidence.get("decode_contexts_sha256") is not None and not _is_hex(evidence["decode_contexts_sha256"], 64):
        raise lacks("input_provenance.decode_contexts_sha256")
    for key in ("generator", "sampling"):
        if not isinstance(evidence.get(key), str) or not evidence[key]:
            raise lacks(f"input_provenance.{key}")
    # The generator version is an integer in the producer's record, like the seed and the token count.
    for key in ("generator_version", "seed", "count"):
        if type(evidence.get(key)) is not int:
            raise lacks(f"input_provenance.{key}")
    # The producer draws a nonempty token stream, so a count below 1 contradicts the input that it records.
    if evidence["count"] < 1:
        raise lacks("input_provenance.count")
    # The generator encodes the seed with int(seed).to_bytes(8, "big") (collector/glm53flash_attention_tokens.py:72), so
    # an unsigned 64-bit integer is the only seed that can have drawn the stream.
    if not 0 <= evidence["seed"] < 2**64:
        raise lacks("input_provenance.seed")
    # The generator draws ids from the half-open range [vocab_low, vocab_high_exclusive). It requires
    # 0 <= vocab_low < vocab_high_exclusive and at most 2**63 ids in the range
    # (collector/glm53flash_attention_tokens.py:68, 80), so the range holds vocab_high_exclusive - vocab_low ids. The
    # producer records both bounds in every artifact.
    low, high = evidence.get("vocab_low"), evidence.get("vocab_high_exclusive")
    if type(low) is not int or low < 0:
        raise lacks("input_provenance.vocab_low")
    if type(high) is not int or not 0 < high - low <= 2**63:
        raise lacks("input_provenance.vocab_high_exclusive")
    # A stream holds at most as many distinct tokens as tokens and as ids to draw from, and a nonempty one holds at
    # least one. The producer records this number in every artifact, so a record without it is refused like any other
    # absent item.
    unique = evidence.get("unique_token_count")
    if type(unique) is not int or not 1 <= unique <= min(evidence["count"], high - low):
        raise lacks("input_provenance.unique_token_count")
    for key in ("tokenizer_json_sha256", "token_ids_sha256"):
        if not _is_hex(evidence.get(key), 64):
            raise lacks(f"input_provenance.{key}")
    if not _is_hex(evidence.get("tokenizer_revision"), 40):
        raise lacks("input_provenance.tokenizer_revision")
    if not _same(evidence.get("chunk_start_alignment"), 4):
        raise lacks("input_provenance.chunk_start_alignment")

    # The sidecar is bound by its name, its digest and its record count, one record per measured point, and each row
    # whose benchmark_id is an integer by the digest of the line with that ID.
    sidecar = path.with_name(f"{path.stem}.repetitions.jsonl")
    manifest = evidence.get("repetition_evidence_manifest")
    raw = sidecar.read_bytes() if sidecar.is_file() else None
    if (
        not isinstance(manifest, dict)
        or raw is None
        or not _same(manifest.get("schema_version"), 1)
        or manifest.get("file") != sidecar.name
        or manifest.get("sha256") != hashlib.sha256(raw).hexdigest()
        or type(manifest.get("records")) is not int
        or manifest.get("records") != len(raw.splitlines())
        or manifest.get("records") != len(payload["results"])
    ):
        raise lacks("repetition_evidence_manifest")

    kvwarm = payload.get("kvwarm")
    kvwarm = kvwarm if isinstance(kvwarm, dict) else {}
    expected_kvwarm = (
        ("enabled", True),
        ("warm_eligible", True),
        ("skip_reason", None),
        ("method", "native_prefix_cache_real_seed"),
        ("state_protocol", "glm53flash_prefix_cache_real_seed_v1"),
    )
    for key, value in expected_kvwarm:
        if not _same(kvwarm.get(key), value):
            raise lacks(f"kvwarm.{key}")
    context_limit = kvwarm.get("max_context")
    if context_limit is not None and (type(context_limit) is not int or not 0 < context_limit <= MAX_CONTEXT):
        raise lacks("kvwarm.max_context")
    for document in (evidence, payload):
        policy = document.get("context_policy")
        if isinstance(policy, dict) and "measured_context_limit" in policy:
            measured_limit = policy["measured_context_limit"]
            if (
                type(measured_limit) is not int
                or not 0 < measured_limit <= MAX_CONTEXT
                or context_limit not in (None, measured_limit)
            ):
                raise lacks("context_policy.measured_context_limit")
            context_limit = measured_limit
            runtime = policy.get("runtime_context_length")
            if "runtime_context_length" in policy and (
                type(runtime) is not int or runtime < measured_limit + CONTEXT_HEADROOM
            ):
                raise lacks("context_policy.runtime_context_length")
            if "native_admission_headroom" in policy and not _same(
                policy["native_admission_headroom"], CONTEXT_HEADROOM
            ):
                raise lacks("context_policy.native_admission_headroom")
    if not _same(payload.get("timing_boundary"), GLM_TIMING_BOUNDARY):
        raise lacks("timing_boundary")
    serving = payload.get("serving_config")
    serving = serving if isinstance(serving, dict) else {}
    for key, value in (("enable_prefix_caching", True), ("async_scheduling", False)):
        if not _same(serving.get(key), value):
            raise lacks(f"serving_config.{key}")
    # The producer's point rules assume Mamba state in align mode, a scheduler block that is the hash block, and
    # prefill chunks that the scheduler splits at block boundaries.
    if not _same(serving.get("mamba_cache_mode"), "align"):
        raise lacks("serving_config.mamba_cache_mode")
    block = serving.get("block_size")
    if type(block) is not int or block <= 0 or block % CHUNK_ALIGN or not _same(serving.get("hash_block_size"), block):
        raise lacks("serving_config.block_size")
    if serving.get("need_mamba_block_aligned_split") is not True:
        raise lacks("serving_config.need_mamba_block_aligned_split")
    # The producer record must be the one that the supported producer writes, field by field and with the same JSON
    # types. A field that the record lacks or adds is refused too.
    producer = payload.get("producer")
    if not isinstance(producer, dict):
        raise ValueError(
            f"native GLM-5.3-Flash result lacks valid producer: expected a mapping, found {producer!r}: {path}"
        )
    expected_producer = {**_glm_producer_record(), **(producer_digests or {})}
    for key, value in expected_producer.items():
        if not _same(producer.get(key), value):
            source = " (the value of the producer receipt of the cell)" if key in (producer_digests or {}) else ""
            raise ValueError(
                f"native GLM-5.3-Flash result lacks valid producer.{key}: expected {value!r}{source}, "
                f"found {producer.get(key)!r}: {path}"
            )
    if (
        producer_digests is None
        and cell.glm_producer_digests is not None
        and any(producer[key] != value for key, value in cell.glm_producer_digests._asdict().items())
    ):
        raise lacks("producer digests of the frozen collection plan")
    # Both receipt-v1 and plan-bound producers use this Dynamo 1.7 evidence format.
    if "decode_contexts_sha256" not in evidence:
        raise lacks("input_provenance.decode_contexts_sha256")
    added = sorted(set(producer) - set(expected_producer))
    if added:
        raise ValueError(
            f"native GLM-5.3-Flash result lacks valid producer.{added[0]}: expected no such field, "
            f"found {producer[added[0]]!r}: {path}"
        )

    # The producer hashes each sidecar line without its line break and stores the digest in the row of the point with
    # the line's benchmark_id. The lines follow the order in which the points ran. A row whose benchmark_id is no
    # integer is left to the check of the row IDs in validate_native_collection.
    rows_by_id = {
        row["point"]["benchmark_id"]: row for row in payload["results"] if type(row["point"].get("benchmark_id")) is int
    }
    rank = payload.get("dp")
    rank = rank.get("rank") if isinstance(rank, dict) else None
    line_digests: dict[int, str] = {}
    previous = (-1, -math.inf)
    for line in raw.splitlines():
        try:
            record = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise lacks("repetition_evidence") from None
        benchmark_id = record.get("benchmark_id") if isinstance(record, dict) else None
        if type(benchmark_id) is not int or benchmark_id in line_digests:
            raise lacks("repetition_evidence")
        line_digests[benchmark_id] = hashlib.sha256(line).hexdigest()
        row = rows_by_id.get(benchmark_id)
        if row is not None and row.get("repetition_evidence_sha256") == line_digests[benchmark_id]:
            try:
                previous = _validate_glm_repetitions(
                    record,
                    row,
                    rank,
                    expected_producer,
                    path,
                    previous,
                    block,
                    balanced_decode=(
                        "decode_contexts_sha256" in evidence and evidence["decode_contexts_sha256"] is None
                    ),
                    context_limit=context_limit or MAX_CONTEXT,
                )
            except ValueError as error:
                raise _InvalidGlmMeasurement(str(error)) from error
    for row in payload["results"]:
        point = row["point"]
        if not _is_hex(row.get("repetition_evidence_sha256"), 64):
            raise lacks("repetition_evidence_sha256")
        benchmark_id = point.get("benchmark_id")
        if type(benchmark_id) is int and row["repetition_evidence_sha256"] != line_digests.get(benchmark_id):
            raise lacks("repetition_evidence_sha256")
        if point.get("point_type") == "decode":
            regime = "real_kv"
        elif _require_int(point, "total_kv_read_tokens") > 0:
            regime = "real_prefix"
        else:
            regime = "not_applicable"
        if row.get("kv_seed_regime") != regime:
            raise lacks("kv_seed_regime")

    # The seeded input must be the one that the producer of the recorded generator version draws, field by field and
    # with the same JSON types.
    expected_input = _glm_input_record(evidence["generator_version"])
    if expected_input is None:
        raise lacks("input_provenance.generator_version")
    for key, value in expected_input.items():
        if not _same(evidence.get(key), value):
            raise lacks(f"input_provenance.{key}")
    return evidence


def _validate_token_streams(payload: dict[str, Any], path: Path) -> None:
    """Verify archived real request histories and completed-forward witnesses."""
    manifest = payload["input_provenance"].get("token_stream_manifest")
    if not isinstance(manifest, dict):
        raise ValueError(f"V4.1 native result lacks token-stream manifest: {path}")
    name = manifest.get("file")
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".token-streams.jsonl"):
        raise ValueError(f"V4.1 token-stream path must be an adjacent JSONL file: {path}")
    raw = path.with_name(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.get("sha256"):
        raise ValueError(f"V4.1 token-stream manifest SHA mismatch: {path}")
    lines = raw.splitlines()
    schema = manifest.get("schema_version", 1)
    if type(schema) is not int or schema not in (1, 2):
        raise ValueError(f"V4.1 token-stream schema is unsupported: {path}")
    warmups = payload.get("warmup_results", [])
    if not isinstance(warmups, list) or (schema == 1 and warmups):
        raise ValueError(f"V4.1 warmup histories require token-stream schema 2: {path}")
    measured = payload["results"]
    if any(
        not isinstance(row, dict)
        or not isinstance(row.get("point"), dict)
        or type(row["point"].get("benchmark_id")) is not int
        or row["point"].get("point_type") not in ("prefill", "decode")
        or not isinstance(row["point"].get("sample_reasons", []), list)
        for row in measured + warmups
    ):
        raise ValueError(f"V4.1 native result has malformed token-stream points: {path}")
    warmup_ids = set()
    for row in warmups:
        point = row.get("point", {})
        benchmark_id = point.get("benchmark_id")
        if (
            type(benchmark_id) is not int
            or benchmark_id <= len(measured)
            or benchmark_id in warmup_ids
            or "eager_warmup" not in point.get("sample_reasons", [])
        ):
            raise ValueError(f"V4.1 warmup point is not a distinct native eager replica: {path}")
        warmup_ids.add(benchmark_id)
    if schema == 2 and manifest.get("warmup_benchmark_ids") != sorted(warmup_ids):
        raise ValueError(f"V4.1 native eager warmup coverage mismatch: {path}")
    if any("eager_warmup" in row["point"].get("sample_reasons", []) for row in measured):
        raise ValueError(f"V4.1 warmup timing cannot enter measured results: {path}")
    all_results = measured + warmups
    if manifest.get("records") != len(lines) or len(lines) != len(all_results):
        raise ValueError(f"V4.1 token-stream coverage mismatch: {path}")
    streams = {}
    for line in lines:
        stream = json.loads(line)
        if not isinstance(stream, dict):
            raise ValueError(f"V4.1 token-stream record must be an object: {path}")
        benchmark_id = stream.get("benchmark_id")
        if type(benchmark_id) is not int or benchmark_id in streams:
            raise ValueError(f"V4.1 token-stream benchmark ID is invalid or duplicated: {path}")
        expected_role = "warmup" if benchmark_id in warmup_ids else "measurement"
        if schema == 2 and stream.get("sampling_role") != expected_role:
            raise ValueError(f"V4.1 token-stream sampling role mismatch: {path}")
        streams[benchmark_id] = (stream, hashlib.sha256(line).hexdigest())
    if set(streams) != {row["point"]["benchmark_id"] for row in all_results}:
        raise ValueError(f"V4.1 token-stream point identity coverage mismatch: {path}")
    for row in all_results:
        point = row["point"]
        witness = row.get("real_kv_witness")
        stream, digest = streams.get(point["benchmark_id"], ({}, None))
        batch = _require_int(point, "batch_size")
        decode = point["point_type"] == "decode"
        expected_seed = _require_int(point, "total_kv_read_tokens") - (batch if decode else 0)
        if (
            not isinstance(witness, dict)
            or witness.get("same_request") is not True
            or witness.get("allocated_fake_tokens") != 0
            or witness.get("completed_seed_tokens") != expected_seed
            or witness.get("token_stream_sha256") != digest
        ):
            raise ValueError(f"V4.1 native result has invalid completed real-KV witness: {path}")
        requests = stream.get("requests")
        if not isinstance(requests, list) or len(requests) != batch:
            raise ValueError(f"V4.1 token-stream request count mismatch: {path}")
        prompt_total = 0
        for index, request in enumerate(requests):
            if not isinstance(request, dict) or request.get("request_index") != index:
                raise ValueError(f"V4.1 token-stream request order mismatch: {path}")
            for field in ("prompt_token_ids", "output_token_ids"):
                ids = request.get(field)
                if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
                    raise ValueError(f"V4.1 token-stream has invalid real token IDs: {path}")
            prompt_length = len(request["prompt_token_ids"])
            prompt_total += prompt_length
            if request.get("computed_tokens") != prompt_length + (2 if decode else 0):
                raise ValueError(f"V4.1 token-stream computed-token witness mismatch: {path}")
        expected_prompt = expected_seed + (0 if decode else _require_int(point, "total_prefill_tokens"))
        if prompt_total != expected_prompt:
            raise ValueError(f"V4.1 token-stream prompt history differs from the measured point: {path}")


def _without_sidecar_names(evidence: dict[str, Any]) -> dict[str, Any]:
    """Input evidence without the file names of its sidecar manifests, which differ per rank.

    Each rank's repetition file contains its own timings. Its digest is checked against its own artifact; the
    seeded inputs, the record counts and the token-stream digest must agree across ranks.
    """
    sidecar_manifests = ("token_stream_manifest", "repetition_evidence_manifest")
    for key in sidecar_manifests:
        if key in evidence and not isinstance(evidence[key], dict):
            raise ValueError(f"native input provenance {key} must be a mapping, found {evidence[key]!r}")
    return {
        key: {
            name: item
            for name, item in value.items()
            if name != "file" and not (key == "repetition_evidence_manifest" and name == "sha256")
        }
        if key in sidecar_manifests
        else value
        for key, value in evidence.items()
    }


TRTLLM_RUNTIME_VERSION = "1.3.0rc29"
TRTLLM_TIMING_BOUNDARY = "trtllm_pyexecutor_completion_interval"
# Native rank-artifact schemas admitted per backend. Dynamo's vLLM producer
# writes schema 2 (latency) or 3 (power); the pinned TRT-LLM observer writes
# schema 3 only. Any other backend has no native producer this reader trusts.
_NATIVE_SCHEMAS_BY_BACKEND = {
    "vllm": frozenset({FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSION, FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION}),
    "trtllm": frozenset({FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION}),
    # The SGLang producer writes latency-only rank artifacts (sglang_native_fpm.py, "schema_version": 2).
    "sglang": frozenset({FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSION}),
}
_TRTLLM_SETTINGS = {
    "enable_iter_perf_stats": True,
    "disable_overlap_scheduler": True,
    "cuda_graph_config": None,
    "enable_block_reuse": False,
    "enable_chunked_prefill": False,
    "max_num_tokens": 8192,
    "beam_width": 1,
    "speculation_enabled": False,
}


def _validate_trtllm_producer(cell: FPMCell, payload: dict[str, Any], path: Path, bundle_sha256: str | None) -> None:
    """Bind the observer's schema-3 artifact to the frozen collector attempt."""
    topology = cell.topology
    if (topology.tp, topology.dp, topology.pp, topology.cp, topology.total_gpus) != (2, 1, 1, 1, 2):
        raise ValueError(f"TRT-LLM FPM requires TP2/DP1 on two GPUs: {path}")
    if payload.get("timing_boundary") != TRTLLM_TIMING_BOUNDARY:
        raise ValueError(f"TRT-LLM FPM timing boundary mismatch: {path}")
    if not _is_hex(bundle_sha256, 64) or payload.get("producer") != {
        "trtllm_package_version": TRTLLM_RUNTIME_VERSION,
        "bundle_sha256": bundle_sha256,
    }:
        raise ValueError(f"TRT-LLM FPM producer does not match the frozen runtime bundle: {path}")
    settings = payload.get("serving_config")
    if not isinstance(settings, dict) or any(
        key not in settings or not _same(settings[key], value) for key, value in _TRTLLM_SETTINGS.items()
    ):
        raise ValueError(f"TRT-LLM FPM pinned serving settings mismatch: {path}")
    batch_size = settings.get("max_batch_size")
    if type(batch_size) is not int or batch_size < 4:
        raise ValueError(f"TRT-LLM FPM requires max_batch_size >= 4: {path}")


def _validate_trtllm_attempt(
    raw_root: Path,
    rank_payloads: list[tuple[Path, dict[str, Any]]],
    *,
    container_sha256: str | None,
    grid_digest: str | None,
) -> None:
    """Bind each TRT-LLM rank file to the attempt that its pod's Collector provenance records.

    The observer copies ``run_id``, ``grid_digest`` and the image digest from the runner's frozen attempt context
    into ``collector-provenance.json`` and records the SHA-256 of every rank file that it publishes beside it.
    A rank file from another attempt of the same cell therefore fails here even when its observer bundle matches.
    """
    if not _is_hex(container_sha256, 64):
        raise ValueError("TRT-LLM FPM aggregation requires the plan's pinned container SHA-256")
    if not isinstance(grid_digest, str) or not grid_digest:
        raise ValueError("TRT-LLM FPM aggregation requires the plan's frozen benchmark-point digest")
    by_pod: dict[str, dict[str, dict[str, Any]]] = {}
    for path, payload in rank_payloads:
        relative = path.relative_to(raw_root)
        by_pod.setdefault(relative.parts[0], {})["/".join(relative.parts[1:])] = payload
    for pod_name, ranks in sorted(by_pod.items()):
        pod_dir = raw_root / pod_name
        provenance_path = pod_dir / COLLECTOR_PROVENANCE_FILENAME
        provenance = json.loads(provenance_path.read_text())
        if provenance["runtime"].get("image_digest") != f"sha256:{container_sha256}":
            raise ValueError(
                "TRT-LLM Collector provenance image digest differs from the plan's container pin: "
                f"actual={provenance['runtime'].get('image_digest')!r} expected={'sha256:' + container_sha256!r}: "
                f"{provenance_path}"
            )
        run_id, recorded_grid = provenance.get("run_id"), provenance.get("grid_digest")
        if not isinstance(run_id, str) or not run_id or recorded_grid != grid_digest:
            raise ValueError(
                f"TRT-LLM Collector provenance does not record this attempt's run and grid: {provenance_path}"
            )
        recorded = provenance.get("rank_artifacts")
        if not isinstance(recorded, dict) or set(recorded) != set(ranks):
            raise ValueError(
                f"TRT-LLM Collector provenance rank_artifacts must name exactly the published rank files: "
                f"actual={sorted(recorded) if isinstance(recorded, dict) else recorded!r} "
                f"expected={sorted(ranks)}: {provenance_path}"
            )
        for name, payload in sorted(ranks.items()):
            path = pod_dir / name
            if not _is_hex(recorded[name], 64) or hashlib.sha256(path.read_bytes()).hexdigest() != recorded[name]:
                raise ValueError(f"TRT-LLM rank artifact is not the file its attempt recorded: {path}")
            if (payload.get("run_id"), payload.get("grid_digest")) != (run_id, grid_digest):
                raise ValueError(
                    "TRT-LLM rank run identity differs from its attempt: "
                    f"actual={(payload.get('run_id'), payload.get('grid_digest'))!r} "
                    f"expected={(run_id, grid_digest)!r}: {path}"
                )


def _validate_collector_provenance(
    cell: FPMCell,
    raw_root: Path,
    rank_payloads: list[tuple[Path, dict[str, Any]]],
    *,
    expected_backend: str,
    expected_plan_sha256: str | None,
    expected_attempt_id: str | None,
) -> tuple[str, str, str]:
    pod_names = set()
    for path, _payload in rank_payloads:
        relative = path.relative_to(raw_root)
        if len(relative.parts) < 2:
            raise ValueError(f"native rank artifact is not scoped to a collected pod: {path}")
        pod_names.add(relative.parts[0])

    canonical: dict[str, Any] | None = None
    for pod_name in sorted(pod_names):
        path = raw_root / pod_name / COLLECTOR_PROVENANCE_FILENAME
        if not path.is_file():
            raise ValueError(f"native result is missing Collector provenance: {path}")
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise TypeError(f"Collector provenance must be a mapping: {path}")
        if payload.get("schema_name") != "aic_fpm_collector_provenance" or payload.get("schema_version") != 1:
            raise ValueError(f"unsupported Collector provenance schema: {path}")
        if payload.get("cell_id") != cell.cell_id:
            raise ValueError(
                f"Collector provenance cell mismatch: actual={payload.get('cell_id')!r} expected={cell.cell_id!r}"
            )
        plan_sha256 = payload.get("plan_sha256")
        attempt_id = payload.get("attempt_id")
        if not isinstance(plan_sha256, str) or not plan_sha256:
            raise ValueError(f"Collector provenance has no plan identity: {path}")
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError(f"Collector provenance has no attempt identity: {path}")
        if expected_plan_sha256 is not None and plan_sha256 != expected_plan_sha256:
            raise ValueError(
                f"Collector provenance plan mismatch: actual={plan_sha256!r} expected={expected_plan_sha256!r}"
            )
        if expected_attempt_id is not None and attempt_id != expected_attempt_id:
            raise ValueError(
                f"Collector provenance attempt mismatch: actual={attempt_id!r} expected={expected_attempt_id!r}"
            )
        runtime = payload.get("runtime")
        if (
            not isinstance(runtime, dict)
            or runtime.get("backend") != expected_backend
            or not isinstance(runtime.get("backend_version"), str)
            or not runtime["backend_version"]
        ):
            raise ValueError(f"Collector provenance has invalid runtime identity: {path}")
        # Dynamo package/release strings are provenance only. Backend identity
        # and every attempt binding still have to agree across all ranks. The
        # rank-file digests are per pod and are checked against each pod's files.
        comparable = {
            **{key: value for key, value in payload.items() if key not in {"dynamo_version", "rank_artifacts"}},
            "runtime": {key: value for key, value in runtime.items() if key != "dynamo_version"},
        }
        if canonical is None:
            canonical = comparable
        elif comparable != canonical:
            raise ValueError(f"Collector provenance differs across pods: {path}")

    assert canonical is not None
    version = str(canonical["runtime"]["backend_version"])
    if expected_backend == "trtllm" and version != TRTLLM_RUNTIME_VERSION:
        raise ValueError(f"TRT-LLM FPM requires runtime version {TRTLLM_RUNTIME_VERSION}: found {version!r}")
    return version, str(canonical["attempt_id"]), str(canonical["plan_sha256"])


def _require_int(point: dict[str, Any], key: str) -> int:
    """Native grid coordinates are integers by contract (PR11509 declares int
    fields); a float or bool here means a noncompliant engine build or a
    tampered artifact, and silent truncation would publish a wrong-coordinate
    database row."""

    value = point.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        # ValueError, matching the module's other point-contract violations.
        raise ValueError(f"native point field {key!r} must be an integer, got {value!r}")
    return value


def _expected_scheduled(point: dict[str, Any]) -> dict[str, int]:
    phase = str(point["point_type"])
    batch = _require_int(point, "batch_size")
    total_prefill = _require_int(point, "total_prefill_tokens")
    total_kv = _require_int(point, "total_kv_read_tokens")
    if batch < 1 or min(total_prefill, total_kv) < 0:
        raise ValueError(f"native point has invalid totals: {point}")
    if phase == "prefill":
        # Every scheduled prefill request contributes at least one token, so a
        # total below the request count is a physically impossible coordinate.
        if total_prefill < batch:
            raise ValueError(f"native prefill point schedules fewer tokens than requests: {point}")
        return {
            "num_prefill_requests": batch,
            "sum_prefill_tokens": total_prefill,
            "sum_prefill_kv_tokens": total_kv,
            "num_decode_requests": 0,
            "sum_decode_kv_tokens": 0,
        }
    if phase == "decode":
        if total_prefill != 0:
            raise ValueError(f"native decode point carries prefill tokens: {point}")
        # Every decode request reads at least one KV token of context.
        if total_kv < batch:
            raise ValueError(f"native decode point reads fewer KV tokens than requests: {point}")
        return {
            "num_prefill_requests": 0,
            "sum_prefill_tokens": 0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": batch,
            "sum_decode_kv_tokens": total_kv,
        }
    raise ValueError(f"unknown native point type: {phase!r}")


_POWER_KEYS = frozenset(
    {
        "status",
        "unavailable_reason",
        "gpu_energy",
        "window_s",
        "window_iterations",
        "kv_drift_tokens",
        "step_wall_times_s",
    }
)


def _validate_power(point: dict[str, Any], power: object) -> dict[str, Any] | None:
    """Validate one rank's schema-3 power block; None is a well-formed failure report.

    The step timings are checked by the decode latency gate, which leaves the
    point unpowered instead of failing the cell.
    """
    if not isinstance(power, dict) or set(power) != _POWER_KEYS:
        raise ValueError(f"native FPM power block must have exactly the keys {sorted(_POWER_KEYS)}: {power!r}")
    window = (power["window_s"], power["window_iterations"], power["kv_drift_tokens"], power["step_wall_times_s"])
    if power["status"] == "unavailable":
        reason = power["unavailable_reason"]
        if not isinstance(reason, str) or not reason.strip() or power["gpu_energy"] != [] or window != (None,) * 4:
            raise ValueError(f"native FPM power block is a malformed unavailable report: {power!r}")
        return None
    if power["status"] != "measured" or power["unavailable_reason"] is not None:
        raise ValueError(f"native FPM power block has an invalid status: {power!r}")
    energy = power["gpu_energy"]
    if not isinstance(energy, list) or not energy:
        raise ValueError(f"native FPM measured power has no GPU energy: {power!r}")
    for entry in energy:
        value = entry.get("energy_wms") if isinstance(entry, dict) else None
        if (
            not isinstance(entry, dict)
            or set(entry) != {"gpu_uuid", "energy_wms"}
            or not isinstance(entry["gpu_uuid"], str)
            or not entry["gpu_uuid"]
            or isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"native FPM power has an invalid GPU energy entry: {entry!r}")
    window_s, iterations, drift, _step_wall_times = window
    if (
        isinstance(window_s, bool)
        or not isinstance(window_s, int | float)
        or not math.isfinite(window_s)
        or window_s < FPM_POWER_MIN_WINDOW_S
    ):
        raise ValueError(f"native FPM measured power window must be at least {FPM_POWER_MIN_WINDOW_S}s: {power!r}")
    if type(iterations) is not int or iterations < 1:
        raise ValueError(f"native FPM power window_iterations must be a positive integer: {power!r}")
    if type(drift) is not int or drift < 0 or (point["point_type"] == "prefill" and drift != 0):
        raise ValueError(f"native FPM power kv_drift_tokens is invalid for {point['point_type']}: {power!r}")
    return power


def _decode_latency_gate(step_wall_times: object, window_iterations: int) -> str | None:
    """Decode power gate on one rank's window step wall times.

    Accepts (None) when the median of the last FPM_POWER_LATENCY_GATE_EDGE_STEPS
    steps is within FPM_POWER_MAX_LATENCY_DRIFT_FRAC of the median of the first
    ones, inclusive; otherwise returns why the point keeps latency without
    power. A decode window completes one step per repeat, so a list whose
    length differs from ``window_iterations`` is invalid evidence. Latency
    stability is a proxy: a power change at constant latency, or an excursion
    that recovers before the window ends, is not detected.
    """
    if (
        not isinstance(step_wall_times, list)
        or len(step_wall_times) != window_iterations
        or any(
            isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0
            for value in step_wall_times
        )
    ):
        return "latency_evidence_invalid"
    if len(step_wall_times) < FPM_POWER_LATENCY_GATE_MIN_STEPS:
        return "latency_evidence_insufficient"
    first = statistics.median(step_wall_times[:FPM_POWER_LATENCY_GATE_EDGE_STEPS])
    last = statistics.median(step_wall_times[-FPM_POWER_LATENCY_GATE_EDGE_STEPS:])
    change, bound = abs(last - first), FPM_POWER_MAX_LATENCY_DRIFT_FRAC * first
    # Exactly the bound passes; isclose keeps that true under float rounding.
    if change > bound and not math.isclose(change, bound, rel_tol=1e-9):
        return "latency_drift"
    return None


def _point_power_w(
    cell: FPMCell, point: dict[str, Any], powers: list[dict[str, Any] | None]
) -> tuple[float | None, str]:
    """Combine every rank's power block of one synchronized point.

    Returns ``(power_w, status)``: W per GPU averaged over all GPUs, or None
    with the reason. Malformed cross-rank evidence raises.
    """
    benchmark_id = point["benchmark_id"]
    measured = [power for power in powers if power is not None]
    if len(measured) < len(powers):
        if measured:
            logger.warning(
                "FPM %s benchmark_id=%s: %d of %d ranks measured power; the point has no power",
                cell.cell_id,
                benchmark_id,
                len(measured),
                len(powers),
            )
        return None, "unavailable"
    uuids = [entry["gpu_uuid"] for power in measured for entry in power["gpu_energy"]]
    if len(set(uuids)) != len(uuids):
        raise ValueError(f"native power reports a GPU twice for benchmark_id={benchmark_id}: {sorted(uuids)}")
    if len(uuids) != cell.topology.total_gpus:
        raise ValueError(
            f"native power covers {len(uuids)} GPUs, expected {cell.topology.total_gpus} "
            f"for benchmark_id={benchmark_id}"
        )
    # Every rank ran the same synchronized window (D1); disagreement is a
    # broken contract, never averaged away.
    if len({power["window_iterations"] for power in measured}) != 1:
        raise ValueError(f"native power window_iterations differ across ranks for benchmark_id={benchmark_id}")
    window_s = max(power["window_s"] for power in measured)
    if any(not math.isclose(power["window_s"], window_s, rel_tol=FPM_POWER_WINDOW_REL_TOL) for power in measured):
        raise ValueError(f"native power window_s differs across ranks for benchmark_id={benchmark_id}")
    # Decode repeats append KV (D2); the window qualifies by its measured step
    # latency on every rank, and the KV growth stays a diagnostic. Prefill
    # repeats are identical requests.
    if point["point_type"] == "decode":
        for power in measured:
            reason = _decode_latency_gate(power["step_wall_times_s"], power["window_iterations"])
            if reason is not None:
                return None, reason
    energy_wms = sum(entry["energy_wms"] for power in measured for entry in power["gpu_energy"])
    return energy_wms / cell.topology.total_gpus / (window_s * 1000.0), "measured"


def _validate_fpm(
    point: dict[str, Any], fpm: object, *, rank: int, schema_version: int
) -> tuple[float, dict[str, Any] | None]:
    """Return the FPM's wall time and, for schema 3, its measured power block."""
    if not isinstance(fpm, dict):
        raise TypeError("native FPM sample must be a mapping")
    benchmark_id = _require_int(point, "benchmark_id")
    if int(fpm.get("counter_id", -1)) != benchmark_id:
        raise ValueError(
            f"native FPM counter mismatch: counter_id={fpm.get('counter_id')!r}, benchmark_id={benchmark_id}"
        )
    if int(fpm.get("dp_rank", -1)) != rank:
        raise ValueError(f"native FPM rank mismatch: fpm={fpm.get('dp_rank')!r}, artifact={rank}")
    wall_time = float(fpm.get("wall_time", 0.0))
    if not math.isfinite(wall_time) or wall_time <= 0:
        raise ValueError(f"native FPM has invalid wall_time={wall_time}")
    scheduled = fpm.get("scheduled_requests")
    if not isinstance(scheduled, dict):
        raise TypeError("native FPM scheduled_requests must be a mapping")
    expected = _expected_scheduled(point)
    mismatches = {key: (scheduled.get(key), value) for key, value in expected.items() if scheduled.get(key) != value}
    if mismatches:
        raise ValueError(f"native FPM workload mismatch: {mismatches}")
    if schema_version != FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION:
        if "power" in fpm:
            raise ValueError(f"native FPM carries power in a schema-{schema_version} artifact")
        return wall_time, None
    if "power" not in fpm:
        raise ValueError("native FPM lacks its power block in a schema-3 artifact")
    return wall_time, _validate_power(point, fpm["power"])


def _rank_artifacts(raw_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    artifacts = []
    for path in sorted(raw_root.glob(f"**/{FPM_BENCHMARK_RESULT_GLOB}")):
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise TypeError(f"native benchmark artifact is not a mapping: {path}")
        if path.stem.endswith("_merged_worker_probe"):
            # Dynamo retains post-run RPC evidence separately from timing rows.
            if payload.get("schema") != "dynamo.fpm.benchmark_worker_probe" or payload.get("schema_version") != 1:
                raise ValueError(f"unsupported native worker probe sidecar: {path}")
            continue
        if payload.get("artifact_type") == "merged" or path.stem.endswith("_merged"):
            continue
        artifacts.append((path, payload))
    return artifacts


def plan_is_moe(plan: object) -> bool | None:
    """Whether the model of ``plan`` has expert layers, for ``expected_moe`` of ``validate_native_collection``.

    None for a plan that does not say: the capability record of a plan is optional for the callers that hand
    over a stand-in.
    """
    is_moe = getattr(getattr(plan, "capability", None), "is_moe", None)
    return is_moe if isinstance(is_moe, bool) else None


@dataclass(frozen=True)
class SglangPointsSource:
    """The source identity and frozen coordinates an SGLang plan requires."""

    source: str
    sha256: str | None = None
    manifest: dict[str, Any] | None = None


def plan_points_source(plan: object) -> SglangPointsSource | None:
    """Where the points of an SGLang cell of ``plan`` come from, for ``expected_points`` of the validator.

    Includes the manifest and the digest of the file the runner stages (runner.py ``_stage_points_file``)
    for a plan with a frozen points file, and names ``generated`` for a plan without one. This
    holds for every cell of an SGLang plan and for a smoke of it: a plan with a points file runs no smoke
    (runner.py ``_cell_points``), and the list a plan generates for itself belongs to a vLLM architecture.

    None for a plan of another backend, whose rank files are not held against it, and for a plan that does
    not say: the options of a plan are optional for the callers that hand over a stand-in.

    A saved plan keeps the points and the frozen digest (runtime_memory.py ``saved_plan_identity``). For a
    stand-in without a digest, it is made here as the freezer makes it (config.py ``_freeze_benchmark_points``):
    of the canonical text of the points, which is the text the runner stages.
    """
    options = getattr(plan, "options", None)
    if getattr(plan, "backend", None) != "sglang" or not hasattr(options, "benchmark_points_json"):
        return None
    points_json = options.benchmark_points_json
    if points_json is None:
        return SglangPointsSource("generated")
    manifest = json.loads(points_json)
    digest = getattr(options, "benchmark_points_sha256", None)
    if not isinstance(digest, str) or not digest:
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return SglangPointsSource("manifest", digest, manifest)


def _validate_sglang_points_source(
    expected: SglangPointsSource, payload: dict, path: Path, *, phase: str, points: list[dict[str, Any]]
) -> None:
    """Refuse an SGLang rank artifact whose pod did not measure the points its plan names.

    The points of a cell are those of its plan: the launcher's generated grid, or the points file the plan
    froze. The cell says which in its command (sglang_fpm_builder.py ``_POINTS_SOURCE_FLAG``), and the
    launcher then reads no points file from its environment. A launcher that was started without the flag
    reads ``DYN_BENCHMARK_POINTS_FILE``, which a pod can inherit: with a valid one-point file in it, a cell
    of a plan without a points file runs that one point, completes, and passes every other rule of this
    module, which count the points a file says it expected. Its one row would be published as the cell.

    The launcher records what it measured in every rank file: ``config.points_source``, ``generated`` or
    ``manifest`` (runtime/sglbench_launcher.py ``_benchmark_config``), and ``producer.points_file``, None or
    the name and the SHA256 of the file it read. Both are held against ``expected``, which is
    ``plan_points_source`` of the plan. The name of the file is not compared: it is a place in the pod.

    A matching digest alone does not prove which points were measured. For a manifest, also compare the
    validated coordinates of this rank with the active phase of the frozen plan. Count coordinates rather
    than comparing execution order: KV warm-up can reorder the work, but cannot drop or duplicate it.

    Run in the unit tests only, on the files the launcher writes there with a FAKE in the place of SGLang.
    """
    source, digest = expected.source, expected.sha256
    config = payload.get("config")
    producer = payload.get("producer")
    found_source = config.get("points_source") if isinstance(config, dict) else None
    found_file = producer.get("points_file") if isinstance(producer, dict) else None
    found_digest = found_file.get("sha256") if isinstance(found_file, dict) else None
    if source == "generated":
        wanted = "the generated grid (config.points_source 'generated', producer.points_file None)"
        matches = found_source == "generated" and found_file is None
    else:
        wanted = (
            f"the points file of the plan (config.points_source 'manifest', producer.points_file.sha256 {digest!r})"
        )
        matches = found_source == "manifest" and found_digest == digest
    if not matches:
        raise _InvalidGlmMeasurement(
            f"native SGLang rank artifact did not measure the points of its plan: the plan names {wanted}, "
            f"found config.points_source {found_source!r} and producer.points_file {found_file!r}: {path}"
        )
    if source == "manifest":
        if expected.manifest is None:
            raise ValueError("SGLang manifest validation requires the frozen points, not only their digest")

        def coordinates(entries):
            return Counter(
                (point["batch_size"], point.get("total_prefill_tokens", 0), point["total_kv_read_tokens"])
                for point in entries
            )

        wanted_points = coordinates(expected.manifest[phase])
        found_points = coordinates(points)
        if found_points != wanted_points:
            raise _InvalidGlmMeasurement(
                f"native SGLang rank artifact coordinates differ from the frozen manifest's {phase} phase "
                f"(batch_size, total_prefill_tokens, total_kv_read_tokens): "
                f"missing {dict(wanted_points - found_points)}, unexpected {dict(found_points - wanted_points)}: {path}"
            )


# The dtypes of the engine's KV pool that each KV-cache label of an SGLang cell stands for, as the pod records
# them: the text of a torch dtype. ``_validate_sglang_kv_cache_dtype`` says why each is there and which label
# has no entry.
_SGLANG_STORED_KV_DTYPES = {
    "bfloat16": ("torch.bfloat16",),
    "fp8": ("torch.float8_e4m3fn",),
    "nvfp4": ("torch.float4_e2m1fn_x2",),
}
# The argument SGLang must have resolved, for a label whose stored dtype does not say which KV cache it is.
# SGLang stores its two FP4 recipes, ``nvfp4`` and ``fp4_mx_block16``, in one torch dtype, and the pool of a
# model without MLA attention takes its recipe from the argument. ``fp8`` has no entry, although SGLang stores
# its ``mxfp8`` pool in the dtype of ``fp8_e4m3`` as well: ``_validate_sglang_kv_cache_dtype`` says so.
_SGLANG_KV_CACHE_ARGUMENTS = {"nvfp4": "nvfp4"}


def _validate_sglang_kv_cache_dtype(cell: FPMCell, producer: object, path: Path) -> None:
    """Refuse an SGLang rank artifact whose engine did not store the KV cache its cell is labelled with.

    Every row of a cell carries the cell's ``kv_cache_dtype`` as its KV-cache mode, and AISim's reader matches
    that label exactly. The cell builder writes the label ``bfloat16`` as ``--kv-cache-dtype auto`` and the
    label ``fp8`` as ``fp8_e4m3`` (sglang_fpm_builder.py, ``_KV_CACHE_DTYPES``). SGLang makes its own choice
    of ``auto``, at two moments (read in its source at v0.5.22 and v0.5.23, under ``python/sglang/srt``; the
    collector README, "KV cache of a bfloat16 cell", names the rules):

    - when it resolves its arguments, where its overrides turn ``auto`` into ``fp8_e4m3`` for some
      architectures (``arg_groups/overrides.py``). The launcher records what resolution left as
      ``producer.kv_cache_dtype`` (runtime/sglbench_launcher.py, ``_resolved_settings``);
    - when the engine is built, in every scheduler process once it has loaded the model: with ``auto`` the
      pool gets the dtype of the model, or an FP8 dtype when the quantization config of the model asks for an
      FP8 KV cache (``mem_cache/kv_cache_dtype.py``, ``configure_kv_cache_dtype``). The recorder reads the
      dtype the pool was built with, ``ModelRunner.kv_cache_dtype`` (``model_executor/model_runner.py``), in
      every scheduler process, the driver requires all of them to report the same one, and writes its text
      as ``producer.kv_cache_stored_dtype`` (runtime/sglbench_recorder.py, runtime/sglbench_driver.py).

    A ``bfloat16`` cell of such a checkpoint completes and passes every other rule of this module, and its
    times, measured with an FP8 KV cache, would be published under the label ``bfloat16``. This rule holds
    the stored dtype against the label, for every rank file of every SGLang cell, whatever the plan says of
    expert layers and also for a caller without a plan.

    AISim has four KV-cache labels: the three that ``--fpm-kv-cache-dtypes`` can name (capabilities.py,
    ``_normalize_kv_dtype``: ``bfloat16``, ``fp8`` and ``int8``), and ``nvfp4``, which it infers for a
    checkpoint whose quantization config declares an NVFP4 KV cache. A plan made today carries one of the
    first three. Planning refuses a checkpoint whose own KV cache is NVFP4, unless the option names another
    dtype for its cells (capabilities.py, ``checkpoint_fmha_quant_mode``, with the text ``unsupported FPM
    KV-cache dtype 'nvfp4'``). The rule of ``nvfp4`` is there for a caller that hands this function a cell
    with that label, and for a plan once planning admits it. What each label stands for:

    - ``bfloat16`` stands for ``torch.bfloat16`` only. A float16 pool is refused, although its values are
      as wide: AISim has no KV-cache mode for float16, so its rows would carry ``bfloat16`` as their
      KV-cache mode and as their attention mode, and a lookup for a bfloat16 engine would match a time
      measured with a float16 pool. SGLang loads many checkpoints in float16: one whose config names
      float16, and one whose config names float32 or no dtype unless the model is a Gemma
      (``configs/model_config.py``, ``_get_and_verify_dtype``). A ``bfloat16`` cell of such a checkpoint
      runs to the end in its pod and publishes no row, until the writer and the reader carry a mode of
      their own for float16;
    - ``fp8`` stands for ``torch.float8_e4m3fn`` only, the dtype SGLang stores for ``fp8_e4m3`` on an NVIDIA
      GPU. Its other FP8 dtypes are the one of ``fp8_e5m2``, which no cell asks for, and the one of an AMD
      GPU, which the launcher refuses. SGLang stores ``torch.float8_e4m3fn`` for its argument ``mxfp8`` as
      well, which builds another pool. No cell asks for that argument and no override of SGLang read at
      either tag gives it, and the argument of an ``fp8`` cell is not compared: the files of a pod that ran
      ``mxfp8`` would pass for an ``fp8`` cell;
    - ``nvfp4`` stands for ``torch.float4_e2m1fn_x2`` together with a resolved argument of ``nvfp4``. The
      cell builder passes the label on to SGLang under the same name, and SGLang stores that dtype for it
      (``mem_cache/kv_cache_dtype.py``). It stores the same dtype for its other FP4 recipe, the argument
      ``fp4_mx_block16``. For a model without MLA attention the pool takes its recipe from the argument:
      SGLang's resolver of the recipe takes the argument and refuses the dtype, which names no recipe
      (``layers/quantization/fp4_kv_cache_quant_method.py``, ``resolve_kv_cache_quant``). So for this label
      ``producer.kv_cache_dtype`` is compared as well, and a block without it is refused. For a model with
      MLA attention SGLang builds no engine with ``nvfp4``: the argument makes ``trtllm_mha`` the decode
      backend (``arg_groups/kv_cache_hook.py``), and that backend refuses such a model
      (``layers/attention/attention_registry.py``);
    - ``int8``, which only ``--fpm-kv-cache-dtypes`` gives, has no rule. The cell builder refuses such a cell
      when it is rendered, so no pod writes a file for it.

    A label without a rule is refused, whatever the file records, so that no row is published with a
    KV-cache mode that nothing compared.

    ``producer.kv_cache_stored_dtype`` must be there as a string: a file without the key, or with another
    value, is refused. For the labels ``bfloat16`` and ``fp8``, ``producer.kv_cache_dtype`` is named in the
    refusal and compared with nothing: the resolved argument is not the stored dtype, and a block without it
    is not refused for that. The launcher writes its key before it builds the engine, and the driver writes
    the stored dtype once every recorder header was accepted, so the result files of every run that
    completed hold both. A launcher of an earlier revision wrote neither. Its result files belong to a plan
    of that source revision, and the revision is part of the plan hash (planner.py, ``aic_revision``), so
    under a plan made from this source such a file is refused for its plan before this rule
    (``_validate_collector_provenance``). Where ``FPM_COLLECTOR_SOURCE_REVISION`` holds the revision at one
    value, such a file reaches this rule and is refused by it for the missing key.

    Not covered: a pool whose dtype is not the model runner's. The unified KV pool of DeepSeek V4, which
    ``SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton`` selects on an AMD GPU, does not follow
    ``--kv-cache-dtype`` in either direction: it stores bfloat16, and FP8 under
    ``SGLANG_DSV4_UNIFIED_KV_FP8`` (``model_executor/pool_configurator.py``, ``DSV4PoolConfigurator``), so
    the recorded dtype would not be that pool's. The launcher refuses an AMD GPU, and the cells of DeepSeek
    V4 are refused today, when they are rendered or in the pod. The README section named above says where
    the two variables take effect. And at v0.5.23 the pool of a MiniMax-M3 checkpoint with NVFP4 packed
    experts, on a Blackwell GPU, packs its keys and values as NVFP4 while the argument must be ``fp8_e4m3``
    and the runner holds the FP8 dtype (``mem_cache/minimax_m3_nvfp4_pool.py``, ``MiniMaxM3Nvfp4KVPool``),
    so an ``fp8`` cell of such a checkpoint would pass over an NVFP4 pool. The cells of MiniMax-M3 are
    refused when they are rendered.

    What ran: on 2026-11-25 this rule accepted the rank files of five smoke cells of a dense model
    (``Qwen/Qwen3-0.6B``) that the launcher wrote on H200 GPUs, collected through AISim's collector. With
    SGLang 0.5.23: a prefill cell on one GPU for each of the labels ``bfloat16`` and ``fp8``, and a
    ``bfloat16`` prefill cell at a tensor-parallel size of 2. With SGLang 0.5.22: a decode cell on one GPU
    for each of the two labels. The ``bfloat16`` cells recorded the stored dtype ``torch.bfloat16`` and the
    resolved argument ``auto``, the ``fp8`` cells ``torch.float8_e4m3fn`` and ``fp8_e4m3``. The files of
    each cell were then held against every other label, by a call of ``validate_native_collection`` with
    the label of the cell replaced, and each was refused with a text of this rule (``nvfp4`` had no rule
    then). The files of the runs are not kept in this repository.

    Not run on an engine: a checkpoint for which SGLang makes an FP8 pool of ``auto``, which is the case
    this rule is there for; a model that SGLang loads in float16; a cell of a MoE plan and a cell under DP
    attention with the two keys; a refusal inside a collection; a cell labelled ``nvfp4``. These have run
    in the tests only, on typed-in files and on the files the launcher writes there with a FAKE in the
    place of SGLang, whose FAKE scheduler holds a FAKE dtype. The rule of ``nvfp4`` was read in SGLang's
    source at v0.5.22 and v0.5.23: no model config packaged with AISim gives a cell that label, and SGLang
    accepts the argument on a Blackwell GPU only (``arg_groups/kv_cache_hook.py``,
    ``handle_kv4_compatibility``).
    """
    label = cell.kv_cache_dtype
    block = producer if isinstance(producer, dict) else {}
    resolved = block.get("kv_cache_dtype")
    if "kv_cache_stored_dtype" in block:
        stored = block["kv_cache_stored_dtype"]
        found = repr(stored)
    else:
        stored = None
        found = "no producer.kv_cache_stored_dtype"
    allowed = _SGLANG_STORED_KV_DTYPES.get(label)
    if allowed is None:
        raise ValueError(
            "native SGLang rank artifact cannot be held against the KV cache of its cell: no rule says which "
            f"producer.kv_cache_stored_dtype the cell's kv_cache_dtype {label!r} stands for, found {found} "
            f"(producer.kv_cache_dtype {resolved!r}): {path}"
        )
    stands_for = " or ".join(repr(name) for name in allowed)
    argument = _SGLANG_KV_CACHE_ARGUMENTS.get(label)
    if argument is not None:
        stands_for += f" with producer.kv_cache_dtype {argument!r}"
    if not isinstance(stored, str) or stored not in allowed or (argument is not None and resolved != argument):
        raise _InvalidGlmMeasurement(
            "native SGLang rank artifact did not store the KV cache of its cell: the cell's kv_cache_dtype "
            f"{label!r} stands for producer.kv_cache_stored_dtype {stands_for}, "
            f"found {found} (producer.kv_cache_dtype {resolved!r}): {path}"
        )


def _validate_sglang_moe_producer(cell: FPMCell, producer: object, path: Path) -> None:
    """Refuse an SGLang rank artifact whose pod did not run a MoE cell the way its plan describes it.

    The rows of a cell take their labels from the plan: the parallel strategy and the tensor-parallel,
    data-parallel and expert-parallel sizes are the cell's. The pod decides two things by itself
    (runtime/sglbench_launcher.py) and records them in the producer block: the sizes SGLang resolved
    (``tp_size``, ``attn_dp_size`` and the ``moe`` block) are written by the launcher, ``content`` by
    runtime/sglbench_driver.py, ``_own_producer_facts``:

    - the content. Without a content word the launcher sends dataset text only when the model config it loaded
      shows expert layers. A pod that finds none sends seeded token ids, whose routing to the experts is not
      that of text;
    - the layout. Without DP attention the launcher accepts two expert-parallel sizes at any tensor-parallel
      size: 1, and the tensor-parallel size itself. The first is the layout of a pure TP cell, where every
      rank holds a slice of every expert, and the second that of a TEP cell. The launcher is not told
      which of the two its cell is, so a command whose ``--ep-size`` does not fit the cell (a TEP command that
      reached the pod without the flag, a pure TP command with it) runs the other layout. (Under DP attention
      the launcher requires ``ep_size == tp_size``.)

    Each such run completes and passes every other rule of this module. This rule holds them against the cell:
    the content source must be dataset text, and the three recorded sizes must be the ones SGLang resolves for
    the cell. A pod that found no expert layers records no ``moe`` block and is refused here as well.

    The mapping, for the cells planning admits for this backend (planner.py,
    ``_require_sglang_launcher_cells``). SGLang's ``tp_size`` counts every rank of the engine, so it is the
    cell's ``tp`` times its ``dp``; its ``ep_size`` is the cell's ``moe_ep``; its ``attn_dp_size`` is the
    cell's ``dp``. For the one-GPU cell, a pure TP cell and a TEP cell that is ``tp``, ``moe_ep`` and 1: N, 1
    and 1 for a pure TP cell of N GPUs and N, N and 1 for its TEP cell, so the second size alone tells the
    two apart. For a DEP cell of D ranks it is D, D and D.

    A pod that ran a DEP cell without ``--attn-dp-size``, or with the sizes of another GPU count, writes
    another number of rank files and is refused before this rule, by the ``dp`` block rule of
    ``validate_native_collection`` (``native DP metadata mismatch``). The third size is compared all the same,
    so that the labels the launcher writes itself are not the only evidence: the ``dp`` block and the rank of
    every forward-pass record are such labels, a pod that ran two tensor-parallel ranks under the labels of two
    data-parallel ranks would pass every other rule, and ``attn_dp_size`` is what SGLang resolved.

    Each of the three sizes must be there as an int, and a bool is not one. A producer block without
    ``attn_dp_size`` is refused like a block without one of the other two sizes. The launcher writes the key
    before it builds the engine, with 1 for a run without DP attention (runtime/sglbench_launcher.py,
    ``_resolved_settings``), so the result files of every run that completed hold it. The launcher wrote no such
    key before it ran DP attention. A result file of that time belongs to a plan of that source revision. The
    revision is part of the plan hash (planner.py, ``aic_revision``), so under a plan made from this source such
    a file is refused for its plan before this rule (``_validate_collector_provenance``). Where
    ``FPM_COLLECTOR_SOURCE_REVISION`` holds the revision at one value, such a file gets past that rule. It
    holds no ``kv_cache_stored_dtype`` either, so the KV-cache rule, which is made for every rank file before
    this one, refuses it (``_validate_sglang_kv_cache_dtype``). A block that holds the KV-cache keys and no
    ``attn_dp_size`` is refused by this rule.

    What ran (the collector README, "DEP cells", has the whole account): the mapping was read in SGLang's
    source at v0.5.22 and v0.5.23 (``python/sglang/srt/runtime_context.py``, ``derive_attn_tp_size`` and
    ``num_dp_ranks_of``). On 2026-11-18 this rule accepted the rank files of the DEP cells of two ranks that
    the launcher wrote on H200 GPUs, the cells of a smoke grid at each release and the cells of the default
    grid at v0.5.23, with the recorded sizes 2, 2 and 2. On 2026-11-23 it accepted the rank files of the pure TP
    cells of two GPUs with the recorded sizes 2, 1 and 1: the cells of a smoke grid at each release and the cells
    of the default grid at v0.5.23. Inside a collection its refusals have run in the tests only, on typed-in
    files. Called by hand on the rank files of one smoke campaign of the default preset at v0.5.23, it refused
    each of the DEP, pure TP and TEP results for the cells of the other two layouts.
    """
    content = producer.get("content") if isinstance(producer, dict) else None
    source = content.get("source") if isinstance(content, dict) else None
    if source != _SGLANG_TEXT_CONTENT_SOURCE:
        raise _InvalidGlmMeasurement(
            "native SGLang rank artifact of a MoE plan did not send dataset text: "
            f"expected producer.content.source {_SGLANG_TEXT_CONTENT_SOURCE!r}, found {source!r}: {path}"
        )
    moe = producer.get("moe")
    found = (
        producer.get("tp_size"),
        moe.get("ep_size") if isinstance(moe, dict) else None,
        producer.get("attn_dp_size"),
    )
    expected = (cell.topology.tp * cell.topology.dp, cell.topology.moe_ep, cell.topology.dp)
    # ``type`` and not ``isinstance``: True equals 1, and a size is never a bool.
    if any(type(size) is not int for size in found) or found != expected:
        raise _InvalidGlmMeasurement(
            "native SGLang rank artifact of a MoE plan did not run the layout of its cell: "
            f"expected producer.tp_size {expected[0]}, producer.moe.ep_size {expected[1]} and "
            f"producer.attn_dp_size {expected[2]}, found {found[0]!r}, {found[1]!r} and {found[2]!r}: {path}"
        )


def _validate_sglang_dense_producer(cell: FPMCell, producer: object, path: Path) -> None:
    """Refuse an SGLang rank artifact whose pod did not run a cell of a dense plan in the layout of the cell.

    The plan of a model without expert layers holds tensor-parallel cells only (planner.py,
    ``_require_sglang_launcher_cells``): the one-GPU cell and a cell for each larger tensor-parallel size,
    each with one data-parallel rank. The rows of a cell take the tensor-parallel size from the plan. The
    launcher is not told it (runtime/sglbench_launcher.py): it records the ``tp_size`` SGLang resolved and
    has the driver wait for that many scheduler processes (``_resolved_settings``). So a command that reached
    the pod with another ``--tp-size``, or without one, runs, completes and passes every other rule of this
    module, and its times would be published under the tensor-parallel size of the cell.

    This rule holds three keys of the producer block against the cell:

    - ``tp_size`` must be the cell's ``tp``;
    - ``attn_dp_size`` must be 1, for the one data-parallel rank of the cell. The launcher admits DP attention
      only for a model in which it finds expert layers (``_check_dp_attention``). Such a run writes a rank
      file for each of its ranks and is refused before this rule for their number, by the ``dp`` block rule
      of ``validate_native_collection`` (``native DP metadata mismatch``). The size is compared all the same,
      for the reason ``_validate_sglang_moe_producer`` gives;
    - ``moe`` must be null or a block whose ``ep_size`` is 1. The launcher's test for expert layers
      (runtime/sglbench_compat.py, ``EXPERT_KEYS``: a truthy value of one of six config keys) is wider than
      the plan's (capabilities.py, ``_is_moe``: a count above 1 in one of three of them), so a model the plan
      takes for dense can be one the launcher takes for a MoE model. For such a model the launcher records a
      ``moe`` block and accepts two expert-parallel sizes (``_check_expert_parallel``). With 1 every
      tensor-parallel rank holds a slice of every expert, which is tensor parallelism alone and the layout
      of the cell, so that block is accepted. With the tensor-parallel size every rank holds whole experts,
      the TEP layout, which no cell of a dense plan describes, so that block is refused. For a model in
      which the launcher finds no expert layers it records null and refuses every expert-parallel size but
      1.

    Each of the two sizes must be there as an int, and a bool is not one; so must the ``ep_size`` of a
    ``moe`` block. A producer block without the ``moe`` key is refused like a block without one of the two
    sizes: it is no record of a model without expert layers. The launcher writes all three keys before it
    builds the engine (``_start_up_checks`` writes ``moe``, ``_resolved_settings`` the two sizes), so the
    result files of every run that completed hold them. A launcher of an earlier revision wrote no
    ``attn_dp_size``, and one before it no ``moe`` either. Its files are refused before this rule, for
    their plan or for the dtype of the KV pool, which they do not hold (``_validate_sglang_moe_producer`` has
    the account). A block that holds the KV-cache keys and lacks one of the three keys is refused by this
    rule.

    The content source is not compared. The rows of a dense cell say nothing of the content, and a pod of
    such a cell sends seeded token ids or dataset text: text when it is asked for by name, and when the
    launcher finds expert layers in the model (the collector README, "MoE cells").

    What ran: on 2026-11-25 this rule accepted the rank files of five smoke cells of a dense model
    (``Qwen/Qwen3-0.6B``) that the launcher wrote on H200 GPUs, collected through AISim's collector: with
    SGLang 0.5.23 two prefill cells on one GPU and a prefill cell at a tensor-parallel size of 2, with SGLang
    0.5.22 two decode cells on one GPU. Each recorded the ``tp_size`` of its cell, an ``attn_dp_size`` of 1
    and a null ``moe``. Called by hand on those files, the rule refused the files of the one-GPU cell for
    the cell of two GPUs and the reverse. The files of the runs are not kept in this repository.

    Not run on an engine: a tensor-parallel size above 2, which no test runs either; a model in which the
    launcher finds expert layers and the plan none, so a ``moe`` block under this rule; a refusal inside a
    collection. The last two have run in the tests only, on typed-in files and on the files the launcher
    writes there with a FAKE in the place of SGLang.
    """
    block = producer if isinstance(producer, dict) else {}
    found = (block.get("tp_size"), block.get("attn_dp_size"))
    expected = (cell.topology.tp, 1)
    # ``type`` and not ``isinstance``: True equals 1, and a size is never a bool.
    if any(type(size) is not int for size in found) or found != expected:
        raise _InvalidGlmMeasurement(
            "native SGLang rank artifact of a dense plan did not run the layout of its cell: "
            f"expected producer.tp_size {expected[0]} and producer.attn_dp_size {expected[1]}, "
            f"found {found[0]!r} and {found[1]!r}: {path}"
        )
    if "moe" not in block:
        found_moe = "no producer.moe"
    elif block["moe"] is None:
        return
    else:
        moe = block["moe"]
        ep_size = moe.get("ep_size") if isinstance(moe, dict) else None
        if type(ep_size) is int and ep_size == 1:
            return
        found_moe = f"producer.moe.ep_size {ep_size!r}"
    raise _InvalidGlmMeasurement(
        "native SGLang rank artifact of a dense plan did not run the layout of its cell: "
        f"expected producer.moe null or producer.moe.ep_size 1, found {found_moe}: {path}"
    )


def validate_native_collection(
    cell: FPMCell,
    raw_root: Path,
    *,
    expected_backend: str = "vllm",
    expected_bundle_sha256: str | None = None,
    expected_container_sha256: str | None = None,
    expected_grid_digest: str | None = None,
    expected_plan_sha256: str | None = None,
    expected_attempt_id: str | None = None,
    expected_moe: bool | None = None,
    expected_points: SglangPointsSource | None = None,
    deployment: FpmDeploymentProfile | None = None,
) -> NativeCollection:
    """Validate a complete native rank set and return synchronized measurements.

    ``expected_backend`` is the backend of the plan the cell belongs to. A cell carries none, so a caller without
    a plan validates a vLLM collection.

    ``expected_moe`` says whether the model of that plan has expert layers (``plan_is_moe``). A cell does not
    carry that either: the one-GPU cell of a plan has the strategy ``single`` for a dense and for a MoE model.
    When the backend is ``sglang``, what the pod recorded is held against the cell: for True the content and the
    layout (``_validate_sglang_moe_producer``), for False the layout (``_validate_sglang_dense_producer``). A
    caller without a plan passes nothing, and neither comparison is then made.

    ``expected_points`` says where the points of the cell come from under that plan (``plan_points_source``):
    the launcher's generated grid, or the points file the plan froze. When the backend is ``sglang``, what
    every rank file records about its points is held against it (``_validate_sglang_points_source``). A caller
    without a plan passes nothing, and the comparison is then not made.

    Two comparisons are made for every rank file of the backend ``sglang``, with or without a plan: the release
    the launcher checked against the pod's provenance file, and the dtype of the engine's KV pool against the
    KV-cache label of the cell (``_validate_sglang_kv_cache_dtype``).
    """

    admitted_schemas = _NATIVE_SCHEMAS_BY_BACKEND.get(expected_backend)
    if admitted_schemas is None:
        raise ValueError(f"no native FPM producer is admitted for backend {expected_backend!r}")
    rank_payloads = _rank_artifacts(raw_root)
    if not rank_payloads:
        raise ValueError(f"integrated runtime emitted no benchmark results for {cell.cell_id}")
    backend_version, collector_attempt_id, collector_plan_sha256 = _validate_collector_provenance(
        cell,
        raw_root,
        rank_payloads,
        expected_backend=expected_backend,
        expected_plan_sha256=expected_plan_sha256,
        expected_attempt_id=expected_attempt_id,
    )
    producer_digests = None
    expected_hash_block = None
    if _glm_contract(cell):
        producer_digests = _producer_receipt(
            cell, raw_root, plan_sha256=collector_plan_sha256, attempt_id=collector_attempt_id
        )
        memory = deployment.resources.runtime_memory if deployment is not None else None
        expected_hash_block = memory.hash_block_size_tokens if memory is not None else None
    if expected_backend == "trtllm":
        _validate_trtllm_attempt(
            raw_root,
            rank_payloads,
            container_sha256=expected_container_sha256,
            grid_digest=expected_grid_digest,
        )
    expected_ranks = list(range(cell.topology.dp))
    seen_ranks: set[int] = set()
    canonical_points: list[dict[str, Any]] | None = None
    canonical_groups: list[dict[str, Any]] | None = None
    run_identity: tuple[str, str] | None = None
    kvwarm_meta: dict[str, Any] | None = None
    kvwarm_seen: object = _KVWARM_UNSEEN
    initialization_strategies = []
    checkpoint_evidence: list[object] = []
    input_provenance: dict[str, Any] | None = None
    execution_mode: str | None = None
    local_fpms: dict[tuple[int, int], dict[str, Any]] = {}
    seed_regimes: dict[int, str | None] = {}
    rank_timings: list[tuple[int, float, float]] = []
    schema_version: int | None = None

    for path, payload in rank_payloads:
        version = payload.get("schema_version")
        if (
            type(version) is not int
            or version not in FPM_NATIVE_BENCHMARK_RESULT_SCHEMA_VERSIONS
            or payload.get("artifact_type") != "rank"
        ):
            raise ValueError(f"result is not a PR11509 native rank artifact: {path}")
        if version not in admitted_schemas:
            raise ValueError(
                f"native schema-{version} artifacts are not admitted for backend {expected_backend!r}: {path}"
            )
        if schema_version is None:
            schema_version = version
        elif version != schema_version:
            raise ValueError(f"native DP ranks have different artifact schema versions: {path}")
        if (
            payload.get("status") != "complete"
            or payload.get("valid") is not True
            or payload.get("usable") is not True
            or payload.get("timing_valid") is not True
            or payload.get("stop_reason") is not None
            or payload.get("error") is not None
        ):
            raise ValueError(f"invalid native terminal result envelope: {path}")
        if payload.get("skipped_points") != [] or payload.get("missing_phases") != []:
            raise ValueError(f"native result skipped work: {path}")

        config = payload.get("config")
        if not isinstance(config, dict) or config.get("mode") != cell.workload_kind:
            raise ValueError(f"native benchmark mode mismatch: {path}")
        coverage = payload.get("coverage")
        rows = payload.get("results")
        groups = payload.get("iteration_groups")
        if not isinstance(coverage, dict) or not isinstance(rows, list) or not isinstance(groups, list):
            raise ValueError(f"native result is missing coverage/results/iteration_groups: {path}")
        if any(not isinstance(row, dict) or not isinstance(row.get("point"), dict) for row in rows):
            raise ValueError(f"native result has malformed result points: {path}")
        if expected_backend == "trtllm":
            _validate_trtllm_producer(cell, payload, path, expected_bundle_sha256)
        evidence = _validate_execution_provenance(
            cell, payload, path, producer_digests=producer_digests, expected_hash_block=expected_hash_block
        )
        # The validation above has proven that the artifact's mode is the mode of the cell's contract.
        execution_mode = payload.get("execution_mode") if evidence is not None else None
        if execution_mode == "eager":
            _validate_token_streams(payload, path)
        elif execution_mode == "native_graph_policy" and payload["producer"]["vllm_package_version"] != backend_version:
            # The producer reports the vLLM that it ran on. The Collector provenance binds the launch to its runtime.
            raise ValueError(
                "native GLM-5.3-Flash producer.vllm_package_version differs from the Collector provenance runtime: "
                f"expected {backend_version!r}, found {payload['producer']['vllm_package_version']!r}: {path}"
            )
        if expected_backend == "sglang":
            # The launcher writes the release it checked, sglang.__version__, into the producer block of every rank
            # artifact (runtime/sglbench_launcher.py, _start_up_checks). The Collector provenance holds the version
            # of the installed sglang distribution. A pod where the two differ did not run the release the plan
            # names.
            producer = payload.get("producer")
            launcher_version = producer.get("sglang_version") if isinstance(producer, dict) else None
            if not isinstance(launcher_version, str) or not launcher_version:
                raise _InvalidGlmMeasurement(f"native SGLang rank artifact has no producer.sglang_version: {path}")
            if launcher_version != backend_version:
                raise _InvalidGlmMeasurement(
                    "native SGLang producer.sglang_version differs from the Collector provenance runtime: "
                    f"expected {backend_version!r}, found {launcher_version!r}: {path}"
                )
            # The rows of the cell carry its KV-cache label, and SGLang chooses the dtype of an ``auto`` pool
            # itself. The pod records the dtype every scheduler process stored.
            _validate_sglang_kv_cache_dtype(cell, producer, path)
        if input_provenance is None:
            input_provenance = evidence
        elif _without_sidecar_names(evidence) != _without_sidecar_names(input_provenance):
            raise ValueError(f"native DP ranks disagree on input provenance: {path}")
        # One launch shares one scheduler configuration, so the ranks must agree on the checkpoint evidence of it.
        serving = payload.get("serving_config")
        checkpoint = (
            serving.get("mamba_prefill_checkpoint", _NO_CHECKPOINT_EVIDENCE)
            if isinstance(serving, dict)
            else _NO_CHECKPOINT_EVIDENCE
        )
        checkpoint_evidence.append(checkpoint)
        if checkpoint != checkpoint_evidence[0]:
            raise ValueError(f"native ranks disagree on serving_config.mamba_prefill_checkpoint: {path}")
        expected = coverage.get("expected_points")
        if (
            not isinstance(expected, int)
            or expected < 1
            or coverage.get("completed_points") != expected
            or coverage.get("skipped_points") != 0
            or len(rows) != expected
            or len(groups) != expected
        ):
            raise ValueError(f"native benchmark coverage is incomplete: {path}")

        dp = payload.get("dp")
        if not isinstance(dp, dict) or dp.get("size") != cell.topology.dp or not isinstance(dp.get("rank"), int):
            raise ValueError(f"native DP metadata mismatch: {path}")
        rank = int(dp["rank"])
        if rank in seen_ranks:
            raise ValueError(f"duplicate native dp_rank={rank}: {path}")
        seen_ranks.add(rank)

        identity = (payload.get("run_id"), payload.get("grid_digest"))
        if not all(isinstance(value, str) and value for value in identity):
            raise ValueError(f"native run identity is missing: {path}")
        typed_identity = (str(identity[0]), str(identity[1]))
        if run_identity is None:
            run_identity = typed_identity
        elif typed_identity != run_identity:
            raise ValueError(f"native DP ranks have different run identities: {path}")

        # Engine-reported KV warm-up envelope. Absent on artifacts predating
        # the kvwarm-enabled runtime (legacy); when present, the regime facts
        # (warm_eligible/skip_reason) must agree across DP ranks -- they
        # describe one shared measurement protocol, not per-rank state.
        kvwarm = _validate_kvwarm_contract(cell, payload.get("kvwarm"), path)
        initialization_strategies.append(kvwarm.get("initialization_strategy") if kvwarm else None)
        kvwarm_regime = (
            None if kvwarm is None else (kvwarm.get("enabled"), kvwarm.get("warm_eligible"), kvwarm.get("skip_reason"))
        )
        if kvwarm_seen is _KVWARM_UNSEEN:
            kvwarm_seen = kvwarm_regime
            kvwarm_meta = kvwarm
        elif kvwarm_regime != kvwarm_seen:
            raise ValueError(f"native DP ranks disagree on the KV warm-up regime (warm_eligible/skip_reason): {path}")

        timing = payload.get("timing")
        if not isinstance(timing, dict):
            raise TypeError(f"native result has no timing object: {path}")
        elapsed = float(timing.get("benchmark_elapsed_seconds", -1))
        measured = float(timing.get("measured_iteration_seconds", -1))
        if (
            not math.isfinite(elapsed)
            or not math.isfinite(measured)
            or min(elapsed, measured) < 0
            or measured > elapsed + 1e-12
        ):
            raise ValueError(f"native result has invalid timing: {path}")
        rank_timings.append((rank, elapsed, measured))

        points = []
        seen_ids = set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("point"), dict):
                raise TypeError(f"native result entry is malformed: {path}")
            point = row["point"]
            required = {
                "point_type",
                "benchmark_id",
                "total_prefill_tokens",
                "total_kv_read_tokens",
                "batch_size",
            }
            if not required.issubset(point) or point["point_type"] != cell.workload_kind:
                raise ValueError(f"native point contract mismatch: {point}")
            benchmark_id = int(point["benchmark_id"])
            if benchmark_id in seen_ids:
                raise ValueError(f"native benchmark IDs are duplicated: {path}")
            seen_ids.add(benchmark_id)
            _expected_scheduled(point)
            fpms = row.get("fpms")
            if not isinstance(fpms, list) or len(fpms) != 1:
                raise ValueError(f"native point must contain exactly one local FPM: {path}")
            _validate_fpm(point, fpms[0], rank=rank, schema_version=version)
            seed_regime = _validate_seed_regime(row, path)
            if (
                seed_regime == "real_kv"
                and cell.workload_kind == "decode"
                and kvwarm is not None
                and (not kvwarm["enabled"] or not kvwarm["warm_eligible"])
            ):
                raise KvWarmProtocolError(f"native real KV seed regime disagrees with warm-up eligibility: {path}")
            if benchmark_id in seed_regimes and seed_regimes[benchmark_id] != seed_regime:
                raise ValueError(f"native DP ranks disagree on per-point KV seed regime: {path}")
            seed_regimes[benchmark_id] = seed_regime
            local_fpms[(benchmark_id, rank)] = fpms[0]
            points.append(point)
        # The engine writes results in execution order, and KV warm-up's
        # point reordering (batch/kv-depth descending for warm-chain reuse,
        # fake points last) deliberately decouples that order from
        # benchmark_id -- so validate the ID set, not file positions, then
        # canonicalize by ID.
        if seen_ids != set(range(1, expected + 1)):
            raise ValueError(f"native benchmark IDs are not contiguous: {path}")
        points.sort(key=lambda item: int(item["benchmark_id"]))
        if expected_backend == "sglang" and expected_points is not None:
            _validate_sglang_points_source(expected_points, payload, path, phase=cell.workload_kind, points=points)
        if canonical_points is None:
            canonical_points = points
        elif points != canonical_points:
            raise ValueError(f"native DP ranks generated different grids: {path}")
        if canonical_groups is None:
            canonical_groups = groups
        elif groups != canonical_groups:
            raise ValueError(f"native DP ranks have different synchronized iteration groups: {path}")

    if seen_ranks != set(expected_ranks):
        raise ValueError(f"native DP rank set mismatch: actual={sorted(seen_ranks)} expected={expected_ranks}")
    assert canonical_points is not None and canonical_groups is not None and run_identity is not None
    assert schema_version is not None

    measurements = []
    measured_iteration_seconds = 0.0
    power_statuses: dict[str, int] = {}
    # iteration_groups are written in execution order too; canonicalize by
    # benchmark_id so the positional pairing with the ID-sorted points holds.
    for group in canonical_groups:
        if not isinstance(group, dict):
            raise TypeError("native iteration group is not a mapping")
    try:
        canonical_groups = sorted(canonical_groups, key=lambda group: int(group["benchmark_id"]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"native iteration group benchmark_id is invalid: {error}") from error
    for benchmark_id, (point, group) in enumerate(zip(canonical_points, canonical_groups, strict=True), start=1):
        if (
            group.get("benchmark_id") != benchmark_id
            or group.get("point") != point
            or group.get("expected_dp_ranks") != expected_ranks
            or group.get("complete") is not True
        ):
            raise ValueError(f"native iteration group contract mismatch for benchmark_id={benchmark_id}")
        rank_results = group.get("rank_results")
        if (
            not isinstance(rank_results, list)
            or not all(isinstance(item, dict) for item in rank_results)
            or [item.get("dp_rank") for item in rank_results] != expected_ranks
        ):
            raise ValueError(f"native iteration group rank mismatch for benchmark_id={benchmark_id}")
        wall_times = []
        powers = []
        for rank_result in rank_results:
            rank = int(rank_result["dp_rank"])
            fpms = rank_result.get("fpms")
            if not isinstance(fpms, list) or len(fpms) != 1:
                raise ValueError(f"native iteration group has invalid FPM count for rank={rank}")
            wall_time, power = _validate_fpm(point, fpms[0], rank=rank, schema_version=schema_version)
            if fpms[0] != local_fpms[(benchmark_id, rank)]:
                raise ValueError(f"native local result differs from synchronized group for rank={rank}")
            wall_times.append((rank, wall_time))
            powers.append(power)
        power_w = None
        if schema_version == FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION:
            power_w, power_status = _point_power_w(cell, point, powers)
            power_statuses[power_status] = power_statuses.get(power_status, 0) + 1
        group_wall_time = float(group.get("wall_time", -1))
        expected_wall_time = max(value for _, value in wall_times)
        if not math.isfinite(group_wall_time) or not math.isclose(
            group_wall_time, expected_wall_time, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(f"native iteration wall_time mismatch for benchmark_id={benchmark_id}")
        measured_iteration_seconds += group_wall_time
        measurements.append(
            NativePointMeasurement(
                point=dict(point),
                rank_wall_times=tuple(wall_times),
                kv_seed_regime=seed_regimes[benchmark_id],
                power_w=power_w,
            )
        )

    # Power-window iterations are not latency samples: each rank's measured
    # time must still be exactly the sum of the latency-sample group walls.
    for rank, _elapsed, measured in rank_timings:
        if not math.isclose(measured, measured_iteration_seconds, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"native measured timing mismatch for rank={rank}")
    if expected_backend == "sglang" and expected_moe is True:
        # The last rule, so that a file set another rule refuses keeps the refusal it had.
        for path, payload in rank_payloads:
            _validate_sglang_moe_producer(cell, payload.get("producer"), path)
    if expected_backend == "sglang" and expected_moe is False:
        # In the place of the rule above, for the plan of a model without expert layers.
        for path, payload in rank_payloads:
            _validate_sglang_dense_producer(cell, payload.get("producer"), path)
    if power_statuses:
        skipped = {status: count for status, count in sorted(power_statuses.items()) if status != "measured"}
        logger.info(
            "FPM %s: power measured for %d of %d points (without power: %s)",
            cell.cell_id,
            power_statuses.get("measured", 0),
            len(measurements),
            ", ".join(f"{count} {status}" for status, count in skipped.items()) or "none",
        )
    return NativeCollection(
        points=tuple(measurements),
        rank_timings=tuple(sorted(rank_timings)),
        backend_version=backend_version,
        collector_attempt_id=collector_attempt_id,
        runtime_run_id=run_identity[0],
        runtime_grid_digest=run_identity[1],
        kvwarm_meta=kvwarm_meta,
        input_provenance=input_provenance,
        kvwarm_initialization_strategies=tuple(initialization_strategies),
        artifact_schema_version=schema_version,
        execution_mode=execution_mode,
    )
